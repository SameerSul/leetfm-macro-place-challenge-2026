"""Compare extra atomic queries with coordinated proposals on training-only floors."""

from run_hierarchy_rl import configure_scoring, configure_training, verify_result

import argparse
from copy import deepcopy
import json
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from hierarchy_atomic import (
    AtomicEpisode,
    Queries,
    action_pool,
    choose_queries,
    load_atomic,
    refine_destinations,
    score_queries,
)
from placer.learning.hierarchy_data import ROOT
from hierarchy_joint import joint_proposals
from run_hierarchy_atomic import install_fixture_loader, write_json
from run_hierarchy_generator import sha
from run_hierarchy_global import audit_hierarchy
from utils import constants as const


def rollout(env, policy, rng, search):
    env.reset()
    policy.clear_layout()
    policy.eval()
    history = []
    try:
        for _ in range(const.HIER_RL_STEPS):
            obs = env.observe()
            if not len(obs.local.units):
                break
            with torch.no_grad():
                encoded = policy.encode(obs)
            pool = action_pool(obs)
            scores, points = score_queries(policy, obs, pool, encoded)
            pool, scores, extra = refine_destinations(policy, obs, pool, scores, encoded)
            if extra is not None:
                points = np.vstack([points, extra])
            chosen = choose_queries(obs, pool, scores, rng, env.tested)
            selected, targets = pool.subset(chosen), points[chosen]
            extra_proposals = []
            if search == "joint":
                extra_proposals = joint_proposals(env, obs, selected, targets, scores[chosen])
            elif search == "atomic":
                budget, coverage = const.HIER_RL_FIX_PROPOSALS, const.HIER_RL_FIX_EXPLORE
                try:
                    const.HIER_RL_FIX_PROPOSALS = const.HIER_RL_FIX_JOINT_PROPOSALS
                    const.HIER_RL_FIX_EXPLORE = const.HIER_RL_FIX_JOINT_PROPOSALS // 2
                    additional = choose_queries(obs, pool, scores, deepcopy(rng), env.tested)
                finally:
                    const.HIER_RL_FIX_PROPOSALS, const.HIER_RL_FIX_EXPLORE = budget, coverage
                selected = Queries(torch.cat([selected.index, pool.index[additional]]))
                targets = np.vstack([targets, points[additional]])
            else:
                raise ValueError("search must be atomic or joint")
            history.append(env.step(obs, selected, targets, extra_proposals=extra_proposals))
            if history[-1].details.get("assignments"):
                policy.clear_layout()
            if env.done:
                break
    finally:
        env.finish()
    return history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--designs", type=Path, required=True)
    parser.add_argument("--parents", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.out.exists():
        raise ValueError("use a new experiment directory")
    configure_training()
    configure_scoring()
    fixture = json.loads((args.designs / "manifest.json").read_text())
    training, evaluation = fixture["training"], fixture["validation"] + fixture["test_family"]
    if not training or len(set(training)) != len(training) or set(training) & set(evaluation):
        raise ValueError("unique training designs disjoint from evaluation are required")
    parents = {s: args.parents / f"seed_{s}" / "policy.pt" for s in const.HIER_RL_TRIAL_SEEDS}
    for path in parents.values():
        saved = torch.load(path, weights_only=True, map_location="cpu")
        if saved.get("schema") != 6 or set(evaluation) & set(
            saved["train"] + saved["encoder_train"]
        ):
            raise ValueError("retained schema-6 parents must exclude evaluation designs")
    install_fixture_loader(fixture)
    inputs = [args.designs / "manifest.json", *parents.values()]
    for name in training:
        inputs += [args.designs / "captures" / f"{name}{s}" for s in (".npy", "_final.pkl")]
        inputs += [Path(fixture["sources"][name]) / s for s in ("netlist.pb.txt", "initial.plc")]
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
            steps=const.HIER_RL_STEPS,
            primary_budget=const.HIER_RL_FIX_PROPOSALS,
            additional_budget=const.HIER_RL_FIX_JOINT_PROPOSALS,
            control="same primary 64 queries plus up to 16 additional atomic queries",
            variant="same primary 64 queries plus up to 16 compound/cycle proposals",
            attribution="common first floor; later scans follow each retained winner",
            transfer_gain=const.HIER_RL_GLOBAL_TRANSFER_GAIN,
            weights_updated=False,
            production_promoted=False,
            sources_and_inputs_sha256=hashes,
        ),
    )
    results = {}
    for seed, path in parents.items():
        policy = load_atomic(torch.load(path, weights_only=True, map_location="cpu"), args.device)
        arms = {}
        for search in ("atomic", "joint"):
            directory = args.out / f"seed_{seed}" / search
            directory.mkdir(parents=True)
            rows = []
            for i, name in enumerate(training):
                env = AtomicEpisode(args.designs / "captures", name)
                tick = time.perf_counter()
                history = rollout(env, policy, np.random.default_rng(10000 + i), search)
                elapsed = time.perf_counter() - tick
                row = verify_result(env, history, directory / "positions", f"{search}_coverage")
                row.update(audit_hierarchy(env), rollout_s=elapsed)
                rows.append(row)
                write_json(directory / "results.json", rows)
                print(
                    "JOINT "
                    + json.dumps({k: row[k] for k in ("benchmark", "model", "after", "rollout_s")}),
                    flush=True,
                )
            arms[search] = dict(mean_proxy=float(np.mean([r["after"] for r in rows])), rows=rows)
            results[str(seed)] = arms
            write_json(args.out / "results.json", results)
        del policy
    for path, digest in hashes.items():
        if sha(Path(path)) != digest:
            raise ValueError(f"original source or input changed: {path}")
    write_json(
        args.out / "artifact_audit.json",
        dict(all_hashes_verified=True, sources=len(sources), inputs=len(inputs)),
    )
    print(
        "COMPLETE "
        + json.dumps({s: {k: a["mean_proxy"] for k, a in v.items()} for s, v in results.items()}),
        flush=True,
    )


if __name__ == "__main__":
    main()
