"""Collect native-verified counterfactuals on new training floors, keeping test splits sealed."""

from run_hierarchy_rl import configure_scoring, configure_training, verify_result

import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import torch

from hierarchy_atomic import AtomicEpisode, atomic_rollout, load_atomic
from hierarchy_atomic_training import save_feedback
from placer.learning.hierarchy_data import ROOT
from run_hierarchy_atomic import install_fixture_loader, write_json
from run_hierarchy_generator import sha
from run_hierarchy_global import audit_hierarchy
from utils import constants as const


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--designs", type=Path, required=True)
    parser.add_argument("--parents", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.out.exists():
        raise ValueError("use a new feedback directory")
    configure_training()
    configure_scoring()
    manifest = json.loads((args.designs / "manifest.json").read_text())
    training = manifest["training"]
    evaluation = set(manifest["validation"] + manifest["test_family"])
    if not training or len(set(training)) != len(training) or set(training) & evaluation:
        raise ValueError("unique training designs disjoint from evaluation are required")
    parents = {
        seed: args.parents / f"seed_{seed}" / "policy.pt" for seed in const.HIER_RL_TRIAL_SEEDS
    }
    for path in parents.values():
        saved = torch.load(path, weights_only=True, map_location="cpu")
        if saved.get("schema") != 6 or evaluation & set(saved["train"] + saved["encoder_train"]):
            raise ValueError("the parent must exclude every new evaluation design")
    install_fixture_loader(manifest)
    inputs = [args.designs / "manifest.json", *parents.values()]
    for name in training:
        inputs.extend(args.designs / "captures" / f"{name}{s}" for s in (".npy", "_final.pkl"))
        inputs.extend(
            Path(manifest["sources"][name]) / s for s in ("netlist.pb.txt", "initial.plc")
        )
    sources = list((ROOT / "src").rglob("*.py")) + [
        ROOT / "test/diagnostic" / name
        for name in (
            "collect_hierarchy_repair_feedback.py",
            "hierarchy_atomic.py",
            "hierarchy_atomic_training.py",
            "hierarchy_generator.py",
            "hierarchy_global.py",
            "hierarchy_rl.py",
            "run_hierarchy_atomic.py",
            "run_hierarchy_rl.py",
            "run_hierarchy_global.py",
            "run_hierarchy_generator.py",
            "run_hierarchy_gnn.py",
            "replay_cluster_tiles.py",
        )
    ]
    sources.extend([ROOT / "src/placer/learning/hierarchy_data.py",
                    ROOT / "src/placer/learning/hierarchy_transformer.py"])
    hashes = {str(p): sha(p) for p in [*sources, *inputs]}
    args.out.mkdir(parents=True)
    for path in sources:
        target = args.out / "source_snapshot" / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    write_json(
        args.out / "manifest.json",
        dict(
            training=training,
            validation=manifest["validation"],
            reserved_test=manifest["test_family"],
            evaluation_model_runs=0,
            source_seed=const.HIER_RL_CROSS_FRESH_SEED,
            transfer_gain=const.HIER_RL_GLOBAL_TRANSFER_GAIN,
            sources_and_inputs_sha256=hashes,
        ),
    )
    results = {}
    for seed, path in parents.items():
        policy = load_atomic(torch.load(path, weights_only=True, map_location="cpu"), args.device)
        directory = args.out / f"seed_{seed}"
        directory.mkdir()
        rows = []
        for i, name in enumerate(training):
            env = AtomicEpisode(args.designs / "captures", name)
            history = atomic_rollout(
                env,
                policy,
                np.random.default_rng((const.HIER_RL_CROSS_FRESH_SEED + seed) * 1000 + i),
                explore=True,
            )
            row = verify_result(env, history, directory / "positions", "atomic_training_data")
            row.update(
                audit_hierarchy(env),
                positive=sum(int(t.improved.sum()) for t in history),
                ownership_positive=sum(
                    int((t.improved & (t.queries.index[:, 4] != 0)).sum()) for t in history
                ),
            )
            save_feedback(
                directory / f"{name}.pt", history, transfer_gain=const.HIER_RL_GLOBAL_TRANSFER_GAIN
            )
            rows.append(row)
            write_json(directory / "collection.json", rows)
            print(
                "COLLECT "
                + json.dumps(
                    {k: row[k] for k in ("benchmark", "positive", "ownership_positive", "after")}
                ),
                flush=True,
            )
        results[str(seed)] = dict(
            designs=len(rows),
            positive=sum(r["positive"] for r in rows),
            ownership_positive=sum(r["ownership_positive"] for r in rows),
            rows=rows,
        )
        write_json(args.out / "results.json", results)
        del policy
    for path, digest in hashes.items():
        if sha(Path(path)) != digest:
            raise ValueError(f"original source or input changed: {path}")
    print(
        "COMPLETE "
        + json.dumps(
            {
                k: {n: v[n] for n in ("designs", "positive", "ownership_positive")}
                for k, v in results.items()
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
