"""Separate global search, guarded transfers, and additional joint-action PPO training."""

from run_hierarchy_rl import configure_scoring, configure_training, verify_result

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import pickle
import shutil

import numpy as np
import torch

from hierarchy_generator import generator_ppo_update
from hierarchy_global import GlobalEpisode, GlobalGenerator, global_rollout
from placer.learning.hierarchy_data import ROOT
from run_hierarchy_generator import sha
from utils import constants as const


def audit_hierarchy(env):
    """The ownership exception never changes ancestors or numeric contract limits."""
    from replay_cluster_tiles import contract_for

    h = env.data["hierarchy"]
    original = env.original_hierarchy
    graph = h.location_graph
    for index, node in graph.macros.items():
        np.testing.assert_array_equal(node.position, env.best[index])
    if graph.active_edges is not h.edges:
        raise ValueError("the canonical hierarchy edge alias was lost")
    np.testing.assert_array_equal(h.subcluster_labels, original.subcluster_labels)
    np.testing.assert_array_equal(h.parent_labels, original.parent_labels)
    for key in ("subclusters", "subcluster_softs", "parent_clusters", "parent_cluster_softs"):
        left, right = getattr(h, key), getattr(original, key)
        if left.keys() != right.keys():
            raise ValueError("retained ancestor membership changed")
        for cid in left:
            np.testing.assert_array_equal(left[cid], right[cid])
    for cid, members in h.clusters.items():
        np.testing.assert_array_equal(np.sort(members), np.flatnonzero(h.labels == cid))
        if set(map(int, members)) != set(graph.clusters[cid].hard_members):
            raise ValueError("hard graph and hierarchy ownership disagree")
        if set(map(int, h.cluster_softs.get(cid, []))) != set(graph.clusters[cid].soft_members):
            raise ValueError("soft graph and hierarchy ownership disagree")
        for i in (*graph.clusters[cid].hard_members, *graph.clusters[cid].soft_members):
            if graph.macros[i].cluster_id != cid:
                raise ValueError("macro graph and hierarchy ownership disagree")
    for transfer in env.transfers:
        if (
            transfer["before"] - transfer["after"]
            < const.HIER_RL_GLOBAL_TRANSFER_GAIN * transfer["before"]
        ):
            raise ValueError("ownership changed without the required whole-floor proxy gain")
    fresh = dict(env.data, hierarchy=pickle.loads(pickle.dumps(h)))
    if not contract_for(fresh, env.benchmark)(env.best[: env.n], env.best[env.n :]):
        raise ValueError("independently reconstructed final hierarchy contract failed")
    return dict(
        original_contract_passed=bool(env.original_allowed(env.best[: env.n], env.best[env.n :])),
        revised_contract_passed=True,
        ancestor_membership_unchanged=True,
        ownership_transfers=list(env.transfers),
    )


def evaluate(policy, args, directory, *, cross):
    directory.mkdir(parents=True)
    rows = []
    for i, name in enumerate(args.held_out):
        env = GlobalEpisode(args.inputs, name, cross=cross)
        history, timings = global_rollout(
            env, policy, np.random.default_rng(10000 + i), explore=False
        )
        audit = audit_hierarchy(env)
        row = verify_result(env, history, directory / "positions", "global_generator")
        row.update(audit, timings=timings)
        with (directory / f"{name}_final.pkl").open("wb") as handle:
            pickle.dump(
                dict(
                    env.data,
                    hard=env.best[: env.n],
                    soft=env.best[env.n :],
                    hard_region=env.regions[: env.n],
                    region=env.regions[env.n :],
                ),
                handle,
            )
        rows.append(row)
        (directory / "evaluation.json").write_text(json.dumps(rows, indent=2) + "\n")
        print(
            "EVALUATED "
            + json.dumps(
                dict(
                    stage=directory.name,
                    benchmark=name,
                    after=row["after"],
                    gain=row["gain"],
                    candidate_scores=env.counts["candidate_scores"],
                    transfer_accepts=env.counts["transfer_accepts"],
                    total_s=timings["total_s"],
                )
            ),
            flush=True,
        )
    return dict(mean_proxy=float(np.mean([r["after"] for r in rows])), rows=rows)


def train(saved, args, directory, seed):
    configure_training()
    torch.manual_seed(seed)
    policy = GlobalGenerator(saved).to(args.device)
    value_ids = {id(p) for p in policy.value_head.parameters()}
    optimizer = torch.optim.Adam(
        [
            dict(
                params=[p for p in policy.parameters() if id(p) not in value_ids],
                lr=const.HIER_RL_LEARNING_RATE,
            ),
            dict(params=list(policy.value_head.parameters()), lr=const.HIER_RL_CRITIC_LR),
        ]
    )
    envs = {name: GlobalEpisode(args.inputs, name) for name in args.train}
    rng = np.random.default_rng(seed)
    schedule = [
        str(name)
        for _ in range(const.HIER_RL_TRIAL_EPISODES)
        for name in rng.permutation(args.train)
    ]
    (directory / "experience").mkdir(parents=True)
    rows = []
    for i, name in enumerate(schedule):
        env = envs[name]
        history, timings = global_rollout(
            env, policy, np.random.default_rng(seed * 1000 + i), explore=True
        )
        audit_hierarchy(env)
        updated = generator_ppo_update(policy, optimizer, history)
        rows.append(
            dict(
                benchmark=name,
                episode=i,
                retained_return=sum(t.reward for t in history),
                decisions=len(history),
                counts=dict(env.counts),
                timings=timings,
                update=updated,
            )
        )
        torch.save(
            dict(schema=5, benchmark=name, transitions=[asdict(t) for t in history]),
            directory / "experience" / f"{i:03d}_{name}.pt",
        )
        torch.save(
            dict(
                schema=5,
                policy=policy.state_dict(),
                optimizer=optimizer.state_dict(),
                completed_episodes=i + 1,
                next_seed=seed * 1000 + i + 1,
                parent_sha256=args.parent_sha,
                train=sorted(set(saved["train"]) | set(args.train)),
                seed=seed,
                settings={k: getattr(const, k) for k in dir(const) if k.startswith("HIER_RL_")},
            ),
            directory / "policy.tmp",
        )
        (directory / "policy.tmp").replace(directory / "policy.pt")
        (directory / "training.json").write_text(json.dumps(rows, indent=2) + "\n")
        print("EPISODE " + json.dumps(rows[-1]), flush=True)
    # Evaluate the independently loadable artifact, rather than relying on live training state.
    reloaded = GlobalGenerator(
        torch.load(directory / "policy.pt", map_location="cpu", weights_only=True)
    ).to(args.device)
    result = evaluate(reloaded, args, directory / "validation", cross=True)
    result.update(
        training_episodes=len(rows),
        positive_episodes=sum(r["retained_return"] > 1e-3 for r in rows),
    )
    return result


def training_gate(frozen, reference, means):
    if (
        len(means) != len(const.HIER_RL_TRIAL_SEEDS)
        or not np.isfinite([frozen, reference, *means]).all()
    ):
        raise ValueError("every training seed and finite comparison proxies are required")
    gains = [min(frozen, reference) - value for value in means]
    return dict(
        keep=all(gain > const.HIER_RL_TRIAL_MIN_GAIN for gain in gains),
        gains_over_frozen_and_ppo=gains,
    )


def run(args):
    configure_training()
    configure_scoring()
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if (
        saved.get("schema") != 4
        or not args.train
        or not args.held_out
        or len(set(args.train)) != len(args.train)
        or len(set(args.held_out)) != len(args.held_out)
        or set(args.held_out) & (set(saved["train"]) | set(args.train))
    ):
        raise ValueError(
            "a compatible generator and disjoint design-level training/validation split are required"
        )
    if args.out.exists():
        raise ValueError("use a new output directory")
    reference = json.loads(args.reference.read_text())
    parent = reference["parent"]
    if [r["benchmark"] for r in parent["rows"]] != args.held_out:
        raise ValueError(
            "the retained PPO reference must use the identical ordered validation fold"
        )
    args.out.mkdir(parents=True)
    args.parent_sha = sha(args.checkpoint)
    sources = [
        ROOT / p
        for p in (
            "test/diagnostic/hierarchy_global.py",
            "test/diagnostic/run_hierarchy_global.py",
            "test/diagnostic/hierarchy_generator.py",
            "src/placer/learning/hierarchy_data.py",
            "src/placer/learning/hierarchy_transformer.py",
            "test/diagnostic/hierarchy_rl.py",
            "test/diagnostic/hierarchy_rl_learners.py",
            "test/diagnostic/run_hierarchy_rl.py",
            "test/diagnostic/replay_cluster_tiles.py",
            "src/utils/constants.py",
        )
    ]
    files = {str(p): sha(p) for p in sources}
    inputs = {
        str(args.inputs / f"{name}{suffix}"): sha(args.inputs / f"{name}{suffix}")
        for name in sorted(set(saved["train"]) | set(args.train) | set(args.held_out))
        for suffix in ("_final.pkl", ".npy")
    }
    manifest = dict(
        schema=5,
        parent=str(args.checkpoint),
        parent_sha256=args.parent_sha,
        reference=str(args.reference),
        reference_sha256=sha(args.reference),
        train=args.train,
        validation=args.held_out,
        historical_train=saved["train"],
        source_sha256=files,
        input_sha256=inputs,
        settings={
            k: getattr(const, k)
            for k in dir(const)
            if k.startswith(("HIER_RL_", "HIER_TRANSFORMER_", "HIER_GNN_"))
        },
        torch=torch.__version__,
        device=args.device,
        protocol="four whole-floor scans; all legal proposed candidates exact-scored; joint latent PPO",
    )
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for p in sources:
        target = args.out / "source_snapshot" / p.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, target)
    frozen = GlobalGenerator(saved).to(args.device)
    result = dict(reference=parent)
    result["local_global_scan"] = evaluate(frozen, args, args.out / "frozen_local", cross=False)
    result["guarded_global_scan"] = evaluate(frozen, args, args.out / "frozen_cross", cross=True)
    (args.out / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    result["trained"] = {}
    for seed in const.HIER_RL_TRIAL_SEEDS:
        result["trained"][str(seed)] = train(saved, args, args.out / f"trained_{seed}", seed)
        (args.out / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    result["training_gate"] = training_gate(
        result["guarded_global_scan"]["mean_proxy"],
        parent["mean_proxy"],
        [r["mean_proxy"] for r in result["trained"].values()],
    )
    result["decision"] = "keep_offline" if result["training_gate"]["keep"] else "drop_training"
    for path, digest in {**files, **inputs, str(args.checkpoint): args.parent_sha}.items():
        if sha(Path(path)) != digest:
            raise ValueError(
                "source, parent checkpoint or original input changed during the experiment"
            )
    result["originals_unchanged"] = True
    (args.out / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        "RESULT "
        + json.dumps(
            dict(
                decision=result["decision"],
                gate=result["training_gate"],
                local=result["local_global_scan"]["mean_proxy"],
                guarded=result["guarded_global_scan"]["mean_proxy"],
            )
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train", nargs="+", required=True)
    parser.add_argument("--held-out", nargs="+", required=True)
    parser.add_argument("--device", default="cuda:0")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
