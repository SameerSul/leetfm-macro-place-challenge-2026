"""Compare read-only endpoint pressure with recorded training counterfactuals."""

from run_hierarchy_rl import configure_scoring, configure_training

import argparse
import hashlib
import json
from pathlib import Path
import pickle
import shutil
import time

import numpy as np
import torch

from diagnose_hierarchy_atomic import ranking_metrics
from hierarchy_atomic import AtomicEpisode, choose_queries
from hierarchy_atomic_training import restore_transition
from hierarchy_endpoint import EndpointPressure
from placer.learning.hierarchy_data import ROOT
from hierarchy_rl import api_candidate_legal
from placer.plc.placement import _ensure_pos_cache
from placer.scoring.incremental import IncrementalScorer
from run_hierarchy_atomic import install_fixture_loader, write_json
from run_hierarchy_generator import sha
from utils import constants as const


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise ValueError("use a new diagnostic directory")
    configure_training()
    configure_scoring()
    root = ROOT / "ml_data/hierarchy_repair/20261128"
    protocol = json.loads(args.protocol.read_text())
    if (
        const.HIER_RL_FIX_PROPOSALS != protocol["proposals"]
        or const.HIER_RL_FIX_EXPLORE != protocol["coverage"]
        or const.HIER_RL_GLOBAL_TRANSFER_GAIN != protocol["transfer_gain"]
    ):
        raise ValueError("the original query budget and ownership gate are required")
    collection_path = root / protocol["collection_protocol"]
    collection = json.loads(collection_path.read_text())
    if (
        len(set(protocol["designs"])) != len(protocol["designs"])
        or not set(protocol["designs"]) <= set(collection["training"])
        or set(protocol["designs"]) & set(collection["excluded"])
    ):
        raise ValueError("only the declared training cohort may enter the pressure probe")
    install_fixture_loader(
        dict(
            sources={n: str(ROOT / collection["designs"][n]["source"]) for n in protocol["designs"]}
        )
    )
    reference_path = root / protocol["reference"]
    if sha(reference_path) != protocol["reference_sha256"]:
        raise ValueError("the frozen component comparison changed")
    reference = json.loads(reference_path.read_text())
    prior_manifest = root / "endpoint_component_probe/manifest.json"
    hashes = dict(json.loads(prior_manifest.read_text())["sources_and_inputs_sha256"])
    for path, digest in hashes.items():
        if sha(Path(path)) != digest:
            raise ValueError(f"oracle comparison source or input changed: {path}")
    sources = list((ROOT / "src").rglob("*.py")) + list((ROOT / "test/diagnostic").glob("*.py"))
    inputs = [
        args.protocol,
        collection_path,
        reference_path,
        prior_manifest,
        root / "endpoint_component_checked.json",
        root / "endpoint_pressure_verification.json",
        root / protocol["execution"],
        ROOT / "test/verification/test_hierarchy_endpoint.py",
    ]
    for name in protocol["designs"]:
        design = collection["designs"][name]
        inputs += [ROOT / design["captures"] / f"{name}{s}" for s in (".npy", "_final.pkl")]
        for filename in ("netlist.pb.txt", "initial.plc"):
            path = ROOT / design["source"] / filename
            if sha(path) != collection["raw_input_sha256"][str(path.relative_to(ROOT))]:
                raise ValueError("the frozen training netlist changed")
            inputs.append(path)
    hashes.update({str(p): sha(p) for p in sources + inputs})
    args.out.mkdir(parents=True)
    for path in sources:
        target = args.out / "source_snapshot" / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    write_json(
        args.out / "manifest.json", dict(protocol=protocol, sources_and_inputs_sha256=hashes)
    )
    result = dict(seeds={}, training_only=True, fitting=False)
    checked_wire, feature_calls = 0, 0
    for seed in protocol["seeds"]:
        rows, feature_seconds = [], 0.0
        for name in protocol["designs"]:
            design = collection["designs"][name]
            env = AtomicEpisode(ROOT / design["captures"], name)
            env.reset()
            path = root / protocol["feedback"] / f"seed_{seed}/dense/{name}.pt"
            saved = torch.load(path, weights_only=True, map_location="cpu")
            assert saved["transfer_gain"] == 0.005 and len(saved["transitions"]) == 4
            features = []
            for step, record in enumerate(saved["transitions"]):
                t = restore_transition(record)
                assert t.details["benchmark"] == name
                assert not t.details.get("assignments")
                state = hashlib.sha256(env.positions.astype(np.float32).tobytes()).hexdigest()
                assert state == t.details["state_sha256"]
                canvas = np.array([env.benchmark.canvas_width, env.benchmark.canvas_height])
                np.testing.assert_array_equal(
                    (env.positions / canvas).astype(np.float32),
                    t.observation.local.batch.x[:, :2].numpy(),
                )
                assert api_candidate_legal(env.positions, env.benchmark, np.arange(env.n))
                assert env.allowed(env.positions[: env.n], env.positions[env.n :])
                scorer = IncrementalScorer(env.plc, env.benchmark, env.positions)
                pressure = EndpointPressure(scorer, env.positions)
                np.testing.assert_array_equal(
                    pressure.view["field"].astype(np.float32), t.observation.field.numpy()
                )
                arrays = [
                    getattr(scorer, key)
                    for key in (
                        "H_flat",
                        "V_flat",
                        "H_macro_flat",
                        "V_macro_flat",
                        "H_smoothed",
                        "V_smoothed",
                        "grid_occupied",
                        "committed_hard_pos",
                        "committed_soft_pos",
                    )
                ]
                arrays += [_ensure_pos_cache(env.plc), env.plc._last_pos_cache, env.positions]
                copies = [np.array(a, copy=True) for a in arrays]
                hierarchy = pickle.dumps(env.data["hierarchy"])
                panel = t.details["panel"]
                start = panel["original_queries"]
                queries = t.queries.subset(slice(start, None))
                index, points = queries.index.numpy(), queries.point.numpy()
                legal, admitted = t.legal.numpy()[start:], t.improved.numpy()[start:]
                gains = t.gains.numpy()[start:]
                component = panel["component_gains"].numpy()
                raw, applied = np.zeros((len(index), 3)), np.zeros((len(index), 3))
                tick = time.perf_counter()
                for i, (query, point) in enumerate(zip(index, points)):
                    assert query[1] == -1 and query[4] == 0
                    assert query[2] == t.observation.local.unit_group[query[0]]
                    proposal = env.proposal(t.observation, query, point).candidate
                    raw[i] = pressure(proposal.indices, proposal.targets)
                    feature_calls += 1
                    if legal[i]:
                        trace = t.details["proposals"][start + i]
                        assert trace["query"] == query.tolist() and 0 <= trace["repair"] <= 1
                        if trace["repair"] == 0:
                            assert not admitted[i] and abs(gains[i]) < 1e-10
                            np.testing.assert_allclose(component[i], 0, rtol=0, atol=1e-10)
                        if trace["repair"] != 1:
                            unit = t.observation.local.units[int(query[0])].numpy()
                            center = env.positions[unit].mean(0)
                            repaired = (
                                center + trace["repair"] * (point * canvas - center)
                            ) / canvas
                            proposal = env.proposal(t.observation, query, repaired).candidate
                        applied[i] = pressure(proposal.indices, proposal.targets)
                        feature_calls += 1
                        np.testing.assert_allclose(
                            proposal.targets.mean(0) / canvas,
                            t.applied[start + i].numpy(),
                            rtol=0,
                            atol=1e-15,
                        )
                        assert abs(applied[i, 0] - component[i, 0]) < 1e-10
                        checked_wire += 1
                feature_seconds += time.perf_counter() - tick
                for a, b in zip(arrays, copies):
                    np.testing.assert_array_equal(a, b)
                assert pickle.dumps(env.data["hierarchy"]) == hierarchy
                assert (
                    env.data["hierarchy"].location_graph.active_edges is env.data["hierarchy"].edges
                )
                np.testing.assert_array_equal(pressure.positions, env.positions)
                np.testing.assert_array_equal(
                    _ensure_pos_cache(pressure.scorer.plc), _ensure_pos_cache(env.plc)
                )
                scores = dict(
                    tail_raw=raw.sum(1),
                    tail_density_congestion_raw=raw[:, 1:].sum(1),
                    tail_raw_legal=np.where(legal, raw.sum(1), -1e30),
                    tail_density_congestion_raw_legal=np.where(legal, raw[:, 1:].sum(1), -1e30),
                    tail_density_raw_legal=np.where(legal, raw[:, 1], -1e30),
                    tail_congestion_raw_legal=np.where(legal, raw[:, 2], -1e30),
                    tail_applied_oracle_legal=np.where(legal, applied.sum(1), -1e30),
                    tail_density_congestion_applied_oracle_legal=np.where(
                        legal, applied[:, 1:].sum(1), -1e30
                    ),
                )
                reward = np.where(admitted, gains, 0.0)
                units = np.unique(index[:, 0])
                oracle = float(sum(reward[index[:, 0] == u].max() for u in units))
                for method in protocol["methods"]:
                    if method not in scores:
                        previous = next(
                            r
                            for r in reference["seeds"][str(seed)]["rows"]
                            if r["benchmark"] == name
                            and r["step"] == step
                            and r["method"] == method
                        )
                        rows.append(dict(previous))
                        continue
                    selected = choose_queries(
                        t.observation, queries, scores[method], np.random.default_rng(0), set()
                    )
                    np.testing.assert_array_equal(np.sort(index[selected, 0]), units)
                    metric = ranking_metrics(scores[method], gains, legal, admitted, selected)
                    selected_sum = float(reward[selected].sum())
                    metric.update(
                        conditional_oracle_sum=oracle,
                        conditional_selected_sum=selected_sum,
                        conditional_regret_sum=oracle - selected_sum,
                        selected_queries=selected.tolist(),
                    )
                    assert metric["conditional_regret_sum"] >= -1e-12
                    rows.append(dict(benchmark=name, step=step, method=method, **metric))
                features.append(
                    dict(
                        state_sha256=state,
                        raw=torch.from_numpy(raw),
                        applied_oracle=torch.from_numpy(applied),
                    )
                )
                moved = t.details.get("indices", [])
                if moved:
                    env.positions[moved] = t.details["targets"]
            directory = args.out / f"seed_{seed}"
            directory.mkdir(exist_ok=True)
            torch.save(features, directory / f"{name}_features.pt")
            print("MEASURED " + json.dumps(dict(seed=seed, benchmark=name, states=4)), flush=True)
        summary = {}
        for method in protocol["methods"]:
            selected = [r for r in rows if r["method"] == method]
            keys = [
                k
                for k in selected[0]
                if k not in ("benchmark", "step", "method", "selected_queries")
            ]
            by_design = {
                name: {
                    k: float(np.mean([r[k] for r in selected if r["benchmark"] == name]))
                    for k in keys
                }
                for name in protocol["designs"]
            }
            summary[method] = dict(
                design_mean={k: float(np.mean([v[k] for v in by_design.values()])) for k in keys},
                by_design=by_design,
            )
        result["seeds"][str(seed)] = dict(
            rows=rows, summary=summary, feature_component_s=feature_seconds
        )
        write_json(args.out / "results.json", result)
        print(
            "SEED_COMPLETE "
            + json.dumps(
                dict(seed=seed, metrics={m: v["design_mean"] for m, v in summary.items()})
            ),
            flush=True,
        )
    for path, digest in hashes.items():
        assert sha(Path(path)) == digest, path
    write_json(
        args.out / "artifact_audit.json",
        dict(
            all_hashes_verified=True,
            source_input_hashes=len(hashes),
            sources=len(sources),
            applied_wire_labels_reproduced=checked_wire,
            feature_calls=feature_calls,
            all_source_scoring_arrays_unchanged=True,
            all_hierarchy_metadata_unchanged=True,
            all_recorded_states_reconstructed=True,
            new_placements=False,
            fitting=False,
            checkpoint_selected=False,
            reserved_test_model_runs=0,
            production_promoted=False,
        ),
    )
    print("COMPLETE endpoint pressure diagnostic", flush=True)


if __name__ == "__main__":
    main()
