"""Compare admitted-gain priority training with matched offline head continuation."""

from run_hierarchy_rl import configure_scoring, configure_training

import argparse
from copy import deepcopy
import json
from pathlib import Path
import shutil

import numpy as np
import torch

from hierarchy_atomic import load_atomic
from hierarchy_atomic_training import fit_feedback, restore_transition
from placer.learning.hierarchy_data import ROOT
from run_hierarchy_atomic import (
    VALIDATION,
    evaluate,
    install_fixture_loader,
    training_gate,
    write_json,
)
from run_hierarchy_generator import sha
from utils import constants as const


def training_feedback(directories, training):
    """Reuse fingerprinted exact outcomes without changing their recorded trajectories."""
    examples, files = [], []
    for directory in directories:
        paths = sorted(directory.glob("*.pt"))
        if not paths:
            raise ValueError(f"missing training feedback: {directory}")
        for path in paths:
            saved = torch.load(path, weights_only=True, map_location="cpu")
            files.append(path)
            for row in saved["transitions"]:
                t = restore_transition(row)
                if t.details["benchmark"] != path.stem or path.stem not in training:
                    raise ValueError("feedback must belong to declared training designs")
                before = t.details.get("before", t.details.get("baseline"))
                if before is None or not np.isfinite(before) or before <= 0:
                    raise ValueError("feedback requires a finite positive source baseline")
                if not torch.isfinite(t.gains).all():
                    raise ValueError("feedback gains must be finite")
                own = t.queries.index[:, 4] != 0
                t.improved = (
                    t.legal
                    & (t.gains > const.HIER_RL_TRIAL_MIN_GAIN)
                    & (~own | (t.gains >= const.HIER_RL_GLOBAL_TRANSFER_GAIN * before))
                )
                examples.append(t)
    if {t.details["benchmark"] for t in examples} != set(training):
        raise ValueError("feedback omits declared training designs")
    return examples, files


def run(args):
    configure_training()
    configure_scoring()
    if args.out.exists():
        raise ValueError("use a new experiment directory")
    fixture = json.loads((args.designs / "manifest.json").read_text())
    install_fixture_loader(fixture)
    parents = {
        seed: args.parent / "online_feedback" / f"seed_{seed}" / "policy.pt"
        for seed in const.HIER_RL_TRIAL_SEEDS
    }
    sources = [
        ROOT / "test/diagnostic" / name
        for name in (
            "run_hierarchy_repair.py",
            "diagnose_hierarchy_atomic.py",
            "hierarchy_atomic.py",
            "hierarchy_atomic_training.py",
            "run_hierarchy_gnn.py",
            "hierarchy_generator.py",
            "hierarchy_global.py",
            "hierarchy_rl.py",
            "run_hierarchy_rl.py",
            "run_hierarchy_atomic.py",
            "run_hierarchy_global.py",
            "run_hierarchy_generator.py",
            "replay_cluster_tiles.py",
        )
    ] + [ROOT / "src/utils/constants.py", (args.designs / "manifest.json").resolve()]
    sources.extend([ROOT / "src/placer/learning/hierarchy_data.py",
                    ROOT / "src/placer/learning/hierarchy_transformer.py"])
    args.out.mkdir(parents=True)
    hashes = {str(p): sha(p) for p in [*sources, *parents.values()]}
    for path in sources:
        target = args.out / "source_snapshot" / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    manifest = dict(
        purpose="One-change admitted-gain ranking trial; shared encoder frozen in both arms.",
        seeds=list(parents),
        validation=VALIDATION,
        validation_is_reused=True,
        updates_per_arm=160,
        rank_weights=dict(continuation=0.0, ranking=1.0),
        transfer_gain=const.HIER_RL_GLOBAL_TRANSFER_GAIN,
        production_promoted=False,
        sources_and_inputs_sha256=hashes,
    )
    write_json(args.out / "manifest.json", manifest)
    results = dict(seeds={}, production_promoted=False)
    original_weight = const.HIER_RL_FIX_RANK_WEIGHT
    try:
        for seed, parent_path in parents.items():
            saved = torch.load(parent_path, weights_only=True, map_location="cpu")
            if saved.get("schema") != 6 or set(saved["train"]) & set(VALIDATION):
                raise ValueError("a retained schema-6 parent with disjoint validation is required")
            if set(saved["encoder_train"]) & set(VALIDATION):
                raise ValueError("the inherited encoder has seen validation designs")
            examples, files = training_feedback(
                [
                    args.parent / "feedback",
                    args.parent / "fresh_feedback",
                    args.parent / "online_feedback" / f"seed_{seed}" / "experience",
                    args.fresh / f"seed_{seed}" / "fresh_feedback",
                ],
                saved["train"],
            )
            for p in files:
                hashes[str(p)] = sha(p)
            for name in saved["train"] + VALIDATION:
                directory = args.inputs if name.startswith("ibm") else args.designs / "captures"
                for suffix in (".npy", "_final.pkl"):
                    p = directory / f"{name}{suffix}"
                    hashes[str(p)] = sha(p)
            write_json(args.out / "manifest.json", manifest)
            parent = load_atomic(saved, args.device)
            frozen = evaluate(args, parent, VALIDATION, args.out / f"seed_{seed}" / "frozen")
            del parent
            entry = dict(frozen=frozen, observations=len(examples), arms={})
            for arm, weight in manifest["rank_weights"].items():
                const.HIER_RL_FIX_RANK_WEIGHT = weight
                policy = load_atomic(saved, args.device)
                history, optimizer = fit_feedback(
                    policy, examples, seed=seed, updates=160, frozen=True
                )
                directory = args.out / f"seed_{seed}" / arm
                directory.mkdir(parents=True)
                metadata = dict(
                    saved,
                    policy=deepcopy(policy.state_dict()),
                    optimizer=optimizer,
                    parent_sha256=sha(parent_path),
                    training_method="guarded head continuation with admitted-gain priority ranking",
                    training_updates=160,
                    settings={
                        k: getattr(const, k)
                        for k in dir(const)
                        if k.startswith(("HIER_RL_", "HIER_GNN_", "HIER_TRANSFORMER_"))
                    },
                )
                torch.save(metadata, directory / "policy.pt")
                write_json(directory / "training.json", history)
                del policy
                policy = load_atomic(
                    torch.load(directory / "policy.pt", weights_only=True, map_location="cpu"),
                    args.device,
                )
                evaluated = evaluate(args, policy, VALIDATION, directory / "validation")
                entry["arms"][arm] = dict(
                    **evaluated,
                    accepted_updates=sum(row["accepted"] for row in history),
                    checkpoint=str(directory / "policy.pt"),
                    checkpoint_sha256=sha(directory / "policy.pt"),
                )
                results["seeds"][str(seed)] = entry
                write_json(args.out / "results.json", results)
                del policy
            del examples
    finally:
        const.HIER_RL_FIX_RANK_WEIGHT = original_weight
    previous = [
        min(v["frozen"]["mean_proxy"], v["arms"]["continuation"]["mean_proxy"])
        for v in results["seeds"].values()
    ]
    values = [v["arms"]["ranking"]["mean_proxy"] for v in results["seeds"].values()]
    results["gate"] = training_gate(previous, values)
    results["decision"] = "keep offline for further tests" if results["gate"]["keep"] else "drop"
    for path, digest in hashes.items():
        if sha(Path(path)) != digest:
            raise ValueError(f"source or original artifact changed: {path}")
    results["originals_unchanged"] = True
    write_json(args.out / "selection.json", results)
    write_json(args.out / "results.json", results)
    print("RESULT " + json.dumps(results["gate"]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--designs", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--fresh", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
