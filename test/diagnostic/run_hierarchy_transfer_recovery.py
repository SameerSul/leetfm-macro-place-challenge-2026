"""Measure guarded ownership recovery on legal private states of training netlists."""

from run_hierarchy_rl import configure_scoring, configure_training, verify_result

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import pickle
import shutil

import numpy as np
import torch

from hierarchy_atomic import AtomicEpisode, Queries, action_pool, query_boxes
from hierarchy_atomic_training import mode_for, save_feedback
from hierarchy_global import Proposal
from placer.learning.hierarchy_data import ROOT
from run_hierarchy_atomic import install_fixture_loader, write_json
from run_hierarchy_generator import sha
from run_hierarchy_global import audit_hierarchy
from run_hierarchy_transfer_coverage import transfer_queries
from utils import constants as const


def worst_regression(env, obs):
    """Scan every local grid mode of eligible singleton units without committing a move."""
    index = action_pool(obs).index
    src, partner, dest, _, own = index.T
    eligible = obs.transfer.any(1)
    index = index[(partner < 0) & (own == 0) & (dest == obs.local.unit_group[src]) & eligible[src]]
    boxes = query_boxes(obs, index, "cpu").numpy()
    grid = const.HIER_RL_GEN_GRID
    modes = index[:, 3].numpy()
    xy = np.column_stack([modes % grid, modes // grid])
    points = boxes[:, :2] + (xy + 0.5) * (boxes[:, 2:] - boxes[:, :2]) / grid
    winner, cache = None, {}
    stats = dict(queries=len(index), legal=0, regressions=0)
    for row, point in zip(index.numpy(), points):
        result = env.evaluate(obs, row, point, cache)
        stats["legal"] += int(result["legal"])
        if not result["legal"] or result["gain"] >= -const.HIER_RL_TRIAL_MIN_GAIN:
            continue
        stats["regressions"] += 1
        if winner is None or result["gain"] < winner["gain"] - 1e-12:
            winner = dict(result, query=row.copy(), raw_point=point.copy())
    return winner, stats


def prepare_private(env, positions):
    """Replace only a fresh private episode's start; keep source limits and ownership."""
    positions = np.asarray(positions, dtype=np.float64)
    if (
        positions.shape != env.initial.shape
        or not np.isfinite(positions).all()
        or not np.array_equal(positions, positions.astype(np.float32).astype(np.float64))
        or not np.array_equal(positions[env.fixed], env.initial[env.fixed])
    ):
        raise ValueError("private baseline must preserve fixed macros and float32 API positions")
    env.initial = positions.copy()
    env.reset()
    h = env.data["hierarchy"]
    h.location_graph.synchronize(env.positions[: env.n], env.positions[env.n :])
    env.best_hierarchy = deepcopy(h)
    if not env.original_allowed(env.positions[: env.n], env.positions[env.n :]):
        raise ValueError("private perturbation changed the original numeric contract")


def undo_query(obs, indices, original, canvas):
    members = set(map(int, indices))
    unit = next(i for i, values in enumerate(obs.local.units) if set(values.tolist()) == members)
    index = torch.tensor([[unit, -1, int(obs.local.unit_group[unit]), 0, 0]])
    point = torch.from_numpy(original[sorted(members)].mean(0, keepdims=True) / canvas)
    index[:, 3] = mode_for(point, query_boxes(obs, index, "cpu"))
    return Queries(index), point.numpy()


def numeric_limits(env):
    return hashlib.sha256(
        pickle.dumps((env.data["limits"], env.data["hard_quality_limit"]))
    ).hexdigest()


def capture(env, path, positions):
    with path.open("wb") as handle:
        pickle.dump(
            dict(
                env.data,
                hard=positions[: env.n],
                soft=positions[env.n :],
                hard_region=env.regions[: env.n],
                region=env.regions[env.n :],
            ),
            handle,
        )


def scalar_state(env, positions):
    from macro_place.objective import compute_proxy_cost
    from macro_place.utils import validate_placement
    from replay_cluster_tiles import load

    benchmark, reference = load(env.name)
    if reference is env.plc or getattr(reference, "_wl_vec_installed", False):
        raise ValueError("independent scalar verification requires fresh unpatched PLC state")
    valid, issues = validate_placement(torch.from_numpy(positions).float(), benchmark)
    if not valid:
        raise ValueError(f"private scalar check failed: {issues}")
    np.testing.assert_array_equal(positions[env.fixed], env.initial[env.fixed])
    value = compute_proxy_cost(torch.from_numpy(positions).double(), benchmark, reference)
    assert value["overlap_count"] == 0
    return float(value["proxy_cost"])


def classify_positives(env, transition, original_score):
    """Verify every positive independently and distinguish ownership-enabled positions."""
    counts = dict(positive=0, ownership_enabling=0, redundant_assignment=0, beats_undo=0)
    before = scalar_state(env, env.initial)
    for i in torch.nonzero(transition.improved & (transition.queries.index[:, 4] == 1)).flatten():
        proposal = env.proposal(
            transition.observation, transition.queries.index[i], transition.queries.point[i].numpy()
        )
        assert env.proposal_legal(proposal)
        trial = env.positions.copy()
        trial[proposal.candidate.indices] = proposal.candidate.targets
        after = scalar_state(env, trial)
        gain = before - after
        assert abs(gain - float(transition.gains[i])) < 1e-9
        assert gain >= const.HIER_RL_GLOBAL_TRANSFER_GAIN * before
        plain = Proposal(proposal.candidate, {}, {})
        legal_plain = env.proposal_legal(plain)
        counts["positive"] += 1
        counts["redundant_assignment"] += int(legal_plain)
        counts["ownership_enabling"] += int(not legal_plain)
        counts["beats_undo"] += int(after < original_score - const.HIER_RL_TRIAL_MIN_GAIN)
    env.finish()
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--designs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise ValueError("use a new diagnostic directory")
    configure_training()
    configure_scoring()
    manifest = json.loads((args.designs / "manifest.json").read_text())
    names = manifest["training"]
    if (
        not names
        or len(set(names)) != len(names)
        or set(names) & set(manifest["validation"] + manifest["test_family"])
    ):
        raise ValueError("unique training names disjoint from evaluation are required")
    install_fixture_loader(manifest)
    inputs = [args.designs / "manifest.json"]
    for name in names:
        inputs += [args.designs / "captures" / f"{name}{s}" for s in (".npy", "_final.pkl")]
        inputs += [Path(manifest["sources"][name]) / s for s in ("netlist.pb.txt", "initial.plc")]
    sources = list((ROOT / "src").rglob("*.py")) + list((ROOT / "test/diagnostic").glob("*.py"))
    hashes = {str(p): sha(p) for p in sources + inputs}
    args.out.mkdir(parents=True)
    for path in sources:
        target = args.out / "source_snapshot" / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    for name in ("private_initial", "revised_captures", "feedback"):
        (args.out / name).mkdir()
    write_json(
        args.out / "manifest.json",
        dict(
            training=names,
            method="One maximum-cost legal local regression per eligible floor; all transfer modes plus exact undo first.",
            model_used=False,
            weights_updated=False,
            evaluation_runs=0,
            transfer_gain=const.HIER_RL_GLOBAL_TRANSFER_GAIN,
            original_numeric_limits_unchanged=True,
            interpretation="Additional private states on existing training netlists; recovery gain is not production gain. Old-partition metrics are descriptive after an admitted ownership revision.",
            production_promoted=False,
            sources_and_inputs_sha256=hashes,
        ),
    )
    rows = []
    for name in names:
        source = AtomicEpisode(args.designs / "captures", name)
        source.reset()
        baseline = source.initial.copy()
        signature = numeric_limits(source)
        original_labels = source.data["hierarchy"].labels.copy()
        winner, stats = worst_regression(source, source.observe())
        np.testing.assert_array_equal(source.positions, baseline)
        np.testing.assert_array_equal(source.data["hierarchy"].labels, original_labels)
        assert numeric_limits(source) == signature
        source.finish()
        retained = verify_result(source, [], args.out / "source_positions", "unchanged_source")
        retained.update(audit_hierarchy(source))
        np.testing.assert_array_equal(
            np.load(args.out / "source_positions" / f"{name}.npy"), baseline.astype(np.float32)
        )
        row = dict(benchmark=name, perturbations=stats, source=retained, recovery=None)
        if winner is not None:
            private = AtomicEpisode(args.designs / "captures", name)
            prepare_private(private, winner["trial"])
            assert numeric_limits(private) == signature
            assert private.initial_score > source.initial_score + const.HIER_RL_TRIAL_MIN_GAIN
            before = verify_result(
                private, [], args.out / "private_baseline_positions", "legal_private_baseline"
            )
            before.update(audit_hierarchy(private))
            assert before["original_contract_passed"] and before["revised_contract_passed"]
            capture(private, args.out / "private_initial" / f"{name}_final.pkl", private.initial)
            np.save(
                args.out / "private_initial" / f"{name}.npy", private.initial.astype(np.float32)
            )
            obs = private.observe()
            canvas = np.array([private.benchmark.canvas_width, private.benchmark.canvas_height])
            undo, original_point = undo_query(
                obs, winner["proposal"].candidate.indices, baseline, canvas
            )
            control = private.evaluate(obs, undo.index[0].numpy(), original_point[0], {})
            assert control["legal"]
            np.testing.assert_array_equal(control["trial"], baseline)
            transfers, points = transfer_queries(obs)
            queries = Queries(torch.cat([undo.index, transfers.index]))
            points = np.vstack([original_point, points])
            transition = private.step(obs, queries, points)
            transition.details.update(
                recovery=True,
                source_score=source.initial_score,
                source_state_sha256=hashlib.sha256(
                    baseline.astype(np.float32).tobytes()
                ).hexdigest(),
            )
            private.finish()
            recovered = verify_result(
                private, [transition], args.out / "recovery_positions", "ownership_recovery_oracle"
            )
            recovered.update(audit_hierarchy(private))
            assert private.best_score <= source.initial_score + 1e-9
            assert numeric_limits(private) == signature
            recovered["original_numeric_limits_unchanged"] = True
            recovered["gain_from_source"] = source.initial_score - recovered["after"]
            capture(private, args.out / "revised_captures" / f"{name}_final.pkl", private.best)
            checker = AtomicEpisode(args.designs / "captures", name)
            prepare_private(checker, winner["trial"])
            positive = classify_positives(checker, transition, source.initial_score)
            assert numeric_limits(checker) == signature
            save_feedback(
                args.out / "feedback" / f"{name}.pt",
                [transition],
                transfer_gain=const.HIER_RL_GLOBAL_TRANSFER_GAIN,
            )
            row["recovery"] = dict(
                baseline=before,
                final=recovered,
                queries=len(queries.index),
                legal_queries=int(transition.legal.sum()),
                required_gain=const.HIER_RL_GLOBAL_TRANSFER_GAIN * private.initial_score,
                max_legal_gain=float(transition.gains[transition.legal].max()),
                **positive,
            )
        rows.append(row)
        write_json(args.out / "results.json", rows)
        print(
            "RECOVERY "
            + json.dumps(
                dict(
                    benchmark=name,
                    perturbations=stats,
                    positive=0 if row["recovery"] is None else row["recovery"]["positive"],
                    enabling=(
                        0 if row["recovery"] is None else row["recovery"]["ownership_enabling"]
                    ),
                )
            ),
            flush=True,
        )
    for path, digest in hashes.items():
        if sha(Path(path)) != digest:
            raise ValueError(f"source or input changed: {path}")
    write_json(
        args.out / "artifact_audit.json",
        dict(all_hashes_verified=True, sources=len(sources), inputs=len(inputs)),
    )
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    main()
