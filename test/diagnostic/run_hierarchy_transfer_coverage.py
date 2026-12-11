"""Measure every transfer grid mode on new training floors without fitting a model."""

from run_hierarchy_rl import configure_scoring, configure_training, verify_result

import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import torch

from hierarchy_atomic import AtomicEpisode, Queries, action_pool, query_boxes
from hierarchy_atomic_training import save_feedback
from placer.learning.hierarchy_data import ROOT
from run_hierarchy_atomic import install_fixture_loader, write_json
from run_hierarchy_generator import sha
from run_hierarchy_global import audit_hierarchy
from utils import constants as const


def transfer_queries(obs):
    index = action_pool(obs).index
    index = index[index[:, 4] != 0]
    grid = const.HIER_RL_GEN_GRID
    reloc = index[index[:, 1] < 0].repeat_interleave(grid**2, dim=0)
    reloc[:, 3] = torch.arange(grid**2).repeat(len(reloc) // grid**2)
    index = torch.cat([index[index[:, 1] >= 0], reloc])
    boxes = query_boxes(obs, index, "cpu").numpy()
    mode = index[:, 3].numpy()
    xy = np.column_stack([mode % grid, mode // grid])
    points = boxes[:, :2] + (xy + 0.5) * (boxes[:, 2:] - boxes[:, :2]) / grid
    swaps = index[:, 1].numpy() >= 0
    points[swaps] = obs.centers[index[swaps, 1]].numpy()
    return Queries(index), points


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
    training = manifest["training"]
    if (
        not training
        or len(set(training)) != len(training)
        or set(training) & set(manifest["validation"] + manifest["test_family"])
    ):
        raise ValueError("unique training designs disjoint from evaluation are required")
    install_fixture_loader(manifest)
    inputs = [args.designs / "manifest.json"]
    for name in training:
        inputs += [args.designs / "captures" / f"{name}{s}" for s in (".npy", "_final.pkl")]
        inputs += [Path(manifest["sources"][name]) / s for s in ("netlist.pb.txt", "initial.plc")]
    sources = list((ROOT / "src").rglob("*.py")) + list((ROOT / "test/diagnostic").glob("*.py"))
    hashes = {str(p): sha(p) for p in sources + inputs}
    args.out.mkdir(parents=True)
    for path in sources:
        target = args.out / "source_snapshot" / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    write_json(
        args.out / "manifest.json",
        dict(
            training=training,
            evaluation_model_runs=0,
            method="all structurally eligible swap queries and all 25 relocation cell centers",
            proposal_budget="complete bounded transfer-mode pool from one unchanged baseline",
            transfer_gain=const.HIER_RL_GLOBAL_TRANSFER_GAIN,
            model_used=False,
            production_promoted=False,
            sources_and_inputs_sha256=hashes,
        ),
    )
    rows = []
    feedback = args.out / "feedback"
    feedback.mkdir()
    for name in training:
        env = AtomicEpisode(args.designs / "captures", name)
        env.reset()
        obs = env.observe()
        queries, points = transfer_queries(obs)
        baseline = env.positions.copy()
        transition = env.step(obs, queries, points)
        assert transition.gains.shape == (len(queries.index),)
        assert not torch.any(transition.improved & ~transition.legal)
        if transition.improved.any():
            assert np.array_equal(env.positions, env.best)
        else:
            np.testing.assert_array_equal(env.positions, baseline)
        env.finish()
        row = verify_result(env, [transition], args.out / "positions", "transfer_mode_coverage")
        legal = transition.gains[transition.legal]
        row.update(
            audit_hierarchy(env),
            queries=len(queries.index),
            positive=int(transition.improved.sum()),
            legal_queries=int(transition.legal.sum()),
            max_legal_gain=float(legal.max()) if len(legal) else None,
            required_gain=const.HIER_RL_GLOBAL_TRANSFER_GAIN * env.initial_score,
        )
        save_feedback(
            feedback / f"{name}.pt", [transition], transfer_gain=const.HIER_RL_GLOBAL_TRANSFER_GAIN
        )
        rows.append(row)
        write_json(args.out / "results.json", rows)
        print(
            "COVERAGE "
            + json.dumps(
                {
                    k: row[k]
                    for k in (
                        "benchmark",
                        "queries",
                        "positive",
                        "legal_queries",
                        "max_legal_gain",
                        "required_gain",
                    )
                }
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


if __name__ == "__main__":
    main()
