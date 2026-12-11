"""Paired training counterfactuals: more sources versus more queries per source."""

from run_hierarchy_rl import configure_scoring, configure_training, verify_result

import argparse
from copy import deepcopy
from dataclasses import asdict, replace
import hashlib
import json
import math
from pathlib import Path
import shutil

import numpy as np
import torch

from hierarchy_atomic import AtomicEpisode, Queries, load_atomic, score_queries
from hierarchy_atomic_training import restore_transition, save_feedback
from placer.learning.hierarchy_data import ROOT
from hierarchy_rl import api_candidate_legal
from macro_place.objective import compute_proxy_cost
from macro_place.utils import validate_placement
from placer.scoring.exact import exact_proxy_components
import replay_cluster_tiles
from run_hierarchy_atomic import install_fixture_loader, write_json
from run_hierarchy_generator import sha
from run_hierarchy_global import audit_hierarchy
from utils import constants as const


def position_key(positions):
    return hashlib.sha256(positions.astype(np.float32).tobytes()).digest()


class ComponentEpisode(AtomicEpisode):
    """Use the canonical exact scorer while retaining its component labels."""

    def __init__(self, *args):
        self.components = {}
        super().__init__(*args)

    def score(self, positions, category):
        self.plc._last_pos_cache = None
        values = exact_proxy_components(positions, self.benchmark, self.plc)
        value = float(values["proxy"])
        self.counts[category] += 1
        if not np.isfinite(value):
            raise ValueError("nonfinite exact placement reward")
        self.components[position_key(positions)] = np.array(
            [values["wirelength"], 0.5 * values["density"], 0.5 * values["congestion"]]
        )
        return value


def scalar_reference_rows(outcomes, *, all_legal):
    """Audit all admitted outcomes and a deterministic spread of legal negatives."""
    if all_legal:
        return [i for i, o in enumerate(outcomes) if o["legal"]]
    positive = [i for i, o in enumerate(outcomes) if o["improved"]]
    negative = [i for i, o in enumerate(outcomes) if o["legal"] and not o["improved"]]
    count = min(len(negative), math.isqrt(const.HIER_RL_FIX_PROPOSALS))
    sampled = (
        [negative[i] for i in np.linspace(0, len(negative) - 1, count, dtype=int)] if count else []
    )
    return sorted(positive + sampled)


def panel_queries(obs, rng):
    """Match local modes and row counts while changing source reuse."""
    valid = torch.all(obs.boxes[:, 2:] >= obs.boxes[:, :2], dim=1).nonzero().flatten().numpy()
    if not len(valid):
        raise ValueError("a panel requires at least one eligible complete unit")
    modes = min(const.HIER_RL_GEN_GRID**2, math.isqrt(const.HIER_RL_FIX_PROPOSALS), len(valid))
    sources = min(const.HIER_RL_FIX_PROPOSALS // modes, len(valid) // modes)
    order = rng.permutation(valid)
    slots = rng.permutation(const.HIER_RL_GEN_GRID**2)[:modes]
    result = {}
    for arm, selected in (
        ("wide", order[: sources * modes]),
        ("dense", np.repeat(order[:sources], modes)),
    ):
        group = obs.local.unit_group.numpy()[selected]
        index = np.column_stack(
            [
                selected,
                np.full(len(selected), -1),
                group,
                np.tile(slots, sources),
                np.zeros(len(selected), dtype=int),
            ]
        )
        result[arm] = Queries(torch.from_numpy(index))
    return result


def merge_panel(original, queries, outcomes, component_gains):
    """Add counterfactual rows without changing the recorded state or trajectory."""
    count = len(queries.index)
    if queries.point is None or len(outcomes) != count or component_gains.shape != (count, 3):
        raise ValueError("each panel query requires its point, outcome and component gains")
    details = deepcopy(original.details)
    before = len(original.queries.index)
    details["panel"] = dict(
        supervised_only=True,
        original_queries=before,
        added_queries=count,
        component_order=["wirelength", "half_density", "half_congestion"],
        component_gains=torch.from_numpy(component_gains),
        component_eligible=torch.tensor([o["legal"] for o in outcomes]),
    )
    details["proposals"] += [
        dict(
            query=row.tolist(),
            gain=o["gain"],
            legal=o["legal"],
            admitted=o["improved"],
            repair=o["repair"],
        )
        for row, o in zip(queries.index, outcomes)
    ]
    return replace(
        original,
        queries=Queries(
            torch.cat([original.queries.index, queries.index]),
            torch.cat([original.queries.point, queries.point]),
        ),
        gains=torch.cat(
            [original.gains, torch.tensor([o["gain"] for o in outcomes], dtype=torch.float64)]
        ),
        legal=torch.cat([original.legal, torch.tensor([o["legal"] for o in outcomes])]),
        improved=torch.cat([original.improved, torch.tensor([o["improved"] for o in outcomes])]),
        applied=torch.cat(
            [
                original.applied,
                torch.tensor(np.array([o["point"] for o in outcomes]), dtype=torch.float64),
            ]
        ),
        details=details,
    )


def component_values(cost):
    return np.array(
        [cost["wirelength_cost"], 0.5 * cost["density_cost"], 0.5 * cost["congestion_cost"]]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--protocol", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise ValueError("use a new collection directory")
    configure_training()
    configure_scoring()
    root = ROOT / "ml_data/hierarchy_repair/20261128"
    protocol_path = args.protocol or root / "query_panels_protocol.json"
    protocol = json.loads(protocol_path.read_text())
    fixture_paths = [ROOT / path for path in protocol["fixture_manifests"]]
    fixtures = [json.loads(p.read_text()) for p in fixture_paths]
    designs = protocol["designs"]
    if (
        set(designs) != set(protocol["training"])
        or len(protocol["training"]) != len(set(protocol["training"]))
        or const.HIER_RL_FIX_PROPOSALS != 64
        or const.HIER_RL_GEN_GRID != 5
        or const.HIER_RL_STEPS != 4
        or const.HIER_RL_GLOBAL_TRANSFER_GAIN != 0.005
    ):
        raise ValueError("the frozen training cohort and unchanged budgets/gates are required")
    install_fixture_loader(
        dict(sources={name: str(ROOT / d["source"]) for name, d in designs.items()})
    )
    parents = {
        seed: ROOT / path for seed, path in ((int(k), v) for k, v in protocol["parents"].items())
    }
    inputs = [protocol_path, *fixture_paths, *parents.values()]
    for seed in parents:
        for name, design in designs.items():
            directory = ROOT / design["feedback"][str(seed)]
            inputs += [directory / "collection.json", directory / f"{name}.pt"]
            if (directory / "positions" / f"{name}.npy").exists():
                inputs.append(directory / "positions" / f"{name}.npy")
    for name, design in designs.items():
        inputs += [ROOT / design["captures"] / f"{name}{s}" for s in (".npy", "_final.pkl")]
        for filename in ("netlist.pb.txt", "initial.plc"):
            path = ROOT / design["source"] / filename
            if sha(path) != protocol["raw_input_sha256"][str(path.relative_to(ROOT))]:
                raise ValueError("training fixture changed")
            inputs.append(path)
    sources = list((ROOT / "src").rglob("*.py")) + list((ROOT / "test/diagnostic").glob("*.py"))
    hashes = {str(p): sha(p) for p in sources + inputs}
    args.out.mkdir(parents=True)
    for path in sources:
        target = args.out / "source_snapshot" / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    write_json(
        args.out / "manifest.json", dict(protocol=protocol, sources_and_inputs_sha256=hashes)
    )
    rows = []
    for seed, parent in parents.items():
        if sha(parent) != protocol["parent_sha256"][str(parent.relative_to(ROOT))]:
            raise ValueError("only the original selected parents may generate panels")
        saved = torch.load(parent, weights_only=True, map_location="cpu")
        if set(saved["train"] + saved["encoder_train"]) & set(protocol["excluded"]):
            raise ValueError("historical evaluation exclusions changed")
        allowed = set(saved["train"]) | {n for f in fixtures[1:] for n in f["training"]}
        if (
            set(designs) - allowed
            or set(designs) & set(protocol["excluded"])
            or (not protocol["pilot"] and set(designs) != allowed)
        ):
            raise ValueError("only the declared training cohort may provide teacher states")
        policy = load_atomic(saved, "cuda:0").eval()
        rng = np.random.default_rng(protocol["sampling_seed"] + seed)
        for name, design in designs.items():
            old_directory = ROOT / design["feedback"][str(seed)]
            archived = torch.load(
                old_directory / f"{name}.pt", weights_only=True, map_location="cpu"
            )
            if archived["transfer_gain"] != 0.005:
                raise ValueError("source feedback must carry the unchanged gate")
            old_history = [restore_transition(t) for t in archived["transitions"]]
            env = ComponentEpisode(ROOT / design["captures"], name)
            benchmark, reference_plc = replay_cluster_tiles.load(name)
            reference_plc.soft_macro_pin_indices = set(reference_plc.soft_macro_pin_indices)
            reference_plc.hard_macro_pin_indices = set(reference_plc.hard_macro_pin_indices)
            env.reset()
            expected = env.initial.copy()
            policy.clear_layout()
            merged, history = {a: [] for a in ("wide", "dense")}, []
            for step, old in enumerate(old_history):
                obs = env.observe()
                if old.observation.routing is not None:
                    from hierarchy_cross_net import routing_observation

                    obs.routing = routing_observation(env, obs.local.batch.group.numpy())
                torch.testing.assert_close(asdict(obs), asdict(old.observation), rtol=0, atol=0)
                before = env.positions.copy()
                digest = hashlib.sha256(before.astype(np.float32).tobytes()).hexdigest()
                assert digest == old.details["state_sha256"]
                baseline = compute_proxy_cost(
                    torch.from_numpy(before).float(), benchmark, reference_plc
                )
                assert abs(baseline["proxy_cost"] - env.current_score) < 1e-12
                baseline_components = env.components[position_key(before)]
                np.testing.assert_allclose(
                    baseline_components, component_values(baseline), rtol=0, atol=1e-10
                )
                allowed = replay_cluster_tiles.contract_for(deepcopy(env.data), benchmark)
                with torch.no_grad():
                    encoded = policy.encode(obs)
                paired = panel_queries(obs, rng)
                assert len(paired["wide"].index) == len(paired["dense"].index)
                for arm, queries in paired.items():
                    _, points = score_queries(policy, obs, queries, encoded)
                    queries = Queries(queries.index, torch.from_numpy(points))
                    outcomes, gains, cache = [], [], {}
                    for index, point in zip(queries.index.numpy(), points):
                        outcome = env.evaluate(obs, index, point, cache)
                        delta = np.zeros(3)
                        if outcome["legal"]:
                            trial = outcome.get("trial", before)
                            assert api_candidate_legal(
                                trial, benchmark, np.arange(env.n)
                            ), validate_placement(torch.from_numpy(trial).float(), benchmark)[1]
                            assert allowed(trial[: env.n], trial[env.n :])
                            delta = baseline_components - env.components[position_key(trial)]
                            assert abs(delta.sum() - outcome["gain"]) < 1e-10
                        outcomes.append(outcome)
                        gains.append(delta)
                    audited = scalar_reference_rows(
                        outcomes, all_legal=protocol.get("audit_all_legal", True)
                    )
                    for i in audited:
                        outcome = outcomes[i]
                        trial = outcome.get("trial", before)
                        reference = compute_proxy_cost(
                            torch.from_numpy(trial).float(), benchmark, reference_plc
                        )
                        assert reference["overlap_count"] == 0
                        np.testing.assert_allclose(
                            component_values(reference),
                            env.components[position_key(trial)],
                            rtol=0,
                            atol=1e-10,
                        )
                        assert (
                            abs(baseline["proxy_cost"] - reference["proxy_cost"] - outcome["gain"])
                            < 1e-10
                        )
                    np.testing.assert_array_equal(env.positions, before)
                    np.testing.assert_array_equal(env.positions[env.fixed], env.initial[env.fixed])
                    assert (
                        env.data["hierarchy"].location_graph.active_edges
                        is env.data["hierarchy"].edges
                    )
                    merged[arm].append(merge_panel(old, queries, outcomes, np.array(gains)))
                    rows.append(
                        dict(
                            seed=seed,
                            benchmark=name,
                            step=step,
                            arm=arm,
                            state_sha256=digest,
                            queries=len(points),
                            sources=len(torch.unique(queries.index[:, 0])),
                            legal=sum(o["legal"] for o in outcomes),
                            positive=sum(o["improved"] for o in outcomes),
                            repairs=sum(o["legal"] and 0 < o["repair"] < 1 for o in outcomes),
                            oracle_gain=max(
                                (o["gain"] for o in outcomes if o["improved"]), default=0
                            ),
                            scalar_references=len(audited),
                            all_admitted_scalar_verified=True,
                            all_legal_api_contracts_verified=True,
                        )
                    )
                    print("PANEL " + json.dumps(rows[-1]), flush=True)
                actual = env.step(obs, old.queries, old.queries.point.numpy())
                for key in ("gains", "legal", "improved", "applied"):
                    torch.testing.assert_close(
                        getattr(actual, key), getattr(old, key), rtol=0, atol=1e-12
                    )
                for key in ("indices", "targets", "kind", "after", "assignments"):
                    assert actual.details.get(key) == old.details.get(key), (name, step, key)
                if old.details.get("indices"):
                    expected[old.details["indices"]] = old.details["targets"]
                history.append(actual)
                write_json(args.out / "collection.json", rows)
            env.finish()
            directory = args.out / f"seed_{seed}"
            directory.mkdir(exist_ok=True)
            verified = verify_result(env, history, directory / "positions", "paired_query_teacher")
            verified.update(audit_hierarchy(env))
            returned = np.load(directory / "positions" / f"{name}.npy")
            np.testing.assert_array_equal(expected.astype(np.float32), returned)
            if (old_directory / "positions" / f"{name}.npy").exists():
                np.testing.assert_array_equal(
                    np.load(old_directory / "positions" / f"{name}.npy"), returned
                )
            for arm in merged:
                target = directory / arm
                target.mkdir(exist_ok=True)
                save_feedback(target / f"{name}.pt", merged[arm], transfer_gain=0.005)
            write_json(directory / f"{name}_audit.json", verified)
            print(
                "COLLECTED " + json.dumps(dict(seed=seed, benchmark=name, states=len(history))),
                flush=True,
            )
        del policy
    for path, digest in hashes.items():
        if sha(Path(path)) != digest:
            raise ValueError(f"source or input changed: {path}")
    outputs = [args.out / "collection.json"] + list(args.out.glob("seed_*/*/*.pt"))
    outputs += list(args.out.glob("seed_*/positions/*.npy")) + list(
        args.out.glob("seed_*/*_audit.json")
    )
    write_json(
        args.out / "artifact_audit.json",
        dict(
            all_hashes_verified=True,
            sources=len(sources),
            inputs=len(set(inputs)),
            original_trajectories_bitwise=True,
            all_legal_labels_exact_scored=True,
            all_legal_api_contracts_passed=True,
            all_admitted_labels_independently_scored=True,
            all_legal_labels_independently_scored=protocol.get("audit_all_legal", True),
            scalar_references=sum(r["scalar_references"] for r in rows),
            output_sha256={str(p): sha(p) for p in outputs},
            new_placement_outputs_selected=False,
            fitting=False,
            reserved_test_runs=0,
            production_promoted=False,
        ),
    )
    print("COMPLETE paired query teacher", flush=True)


if __name__ == "__main__":
    main()
