"""Train and compare direct hierarchy placements with the retained categorical PPO."""

from run_hierarchy_rl import configure_scoring, configure_training, verify_result

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch

from hierarchy_generator import (
    GeneratorEpisode,
    HierarchyGenerator,
    generate_rollout,
    generator_ppo_update,
)
from placer.learning.hierarchy_data import Candidate, ROOT
from hierarchy_rl import PlacementEpisode, rollout
from run_hierarchy_rl_trials import make_policy, train_arm
from utils import constants as const


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def backbone(saved):
    if saved.get("schema") != 3 or saved.get("context", False):
        raise ValueError("the direct generator needs the retained 16-feature PPO parent")
    return {
        key.removeprefix("model."): value
        for key, value in saved["policy"].items()
        if key.startswith("model.")
    }


def collect_teacher(args, saved):
    examples, rows = [], []
    out = args.out / "teacher"
    out.mkdir()
    for name in sorted(saved["train"]):
        sample = torch.load(args.labels / f"{name}.pt", map_location="cpu", weights_only=True)
        if (
            sha(args.inputs / f"{name}_final.pkl") != sample["capture_sha256"]
            or sha(args.inputs / f"{name}.npy") != sample["final_placement_sha256"]
        ):
            raise ValueError("teacher labels and placement capture differ")
        env = GeneratorEpisode(args.inputs, name)
        env.reset()
        canvas = np.array([env.benchmark.canvas_width, env.benchmark.canvas_height])
        old = sample["batch"]
        improving = np.flatnonzero(sample["eligible"].numpy() & (sample["gains"].numpy() > 1e-6))
        order = improving[np.argsort(-sample["gains"].numpy()[improving], kind="stable")]
        for view in range(const.HIER_RL_GEN_VIEWS):
            obs = env.observe(np.random.default_rng(view))
            torch.testing.assert_close(obs.batch.group, old["group"], rtol=0, atol=0)
            macro_unit = np.full(len(env.positions), -1)
            for i, unit in enumerate(obs.units):
                macro_unit[unit.numpy()] = i
            targets = np.zeros((len(obs.units), 2))
            group_gain = np.zeros(obs.batch.num_groups + 1)
            queried = 0
            for candidate_id in order:
                mask = old["move_candidate"].numpy() == candidate_id
                indices = old["move_index"].numpy()[mask]
                selected_units = np.unique(macro_unit[indices])
                if np.any(selected_units < 0):
                    continue
                gid = int(obs.unit_group[int(selected_units[0])])
                if group_gain[gid] > 0:
                    continue
                moved = np.concatenate([obs.units[int(i)].numpy() for i in selected_units])
                if set(map(int, moved)) != set(map(int, indices)):
                    continue
                proposed = (
                    (old["move_attr"].numpy()[mask, 2:4].astype(np.float64) * canvas)
                    .astype(np.float32)
                    .astype(np.float64)
                )
                unit_delta = []
                for i in selected_units:
                    member = np.isin(indices, obs.units[int(i)].numpy())
                    delta = np.mean(proposed[member] - env.positions[indices[member]], axis=0)
                    proposed[member] = (env.positions[indices[member]] + delta).astype(np.float32)
                    unit_delta.append(delta / canvas)
                candidate = Candidate(indices, proposed, "teacher", 0.0)
                if not env.is_legal(candidate):
                    continue
                trial = env.positions.copy()
                trial[indices] = proposed
                gain = env.current_score - env.score(trial, "candidate_scores")
                queried += 1
                if gain > 1e-6:
                    group_gain[gid] = gain
                    for uid, delta in zip(selected_units, unit_delta):
                        bound = obs.bounds.numpy()[int(uid)]
                        room = np.where(delta >= 0, bound[2:], -bound[:2])
                        targets[int(uid)] = np.clip(
                            np.divide(delta, room, out=np.zeros(2), where=room > 0),
                            -0.99999,
                            0.99999,
                        )
                if queried >= const.HIER_RL_GEN_TEACHER_GROUPS:
                    break
            restored = env.score(env.positions, "restore_scores")
            if abs(restored - env.current_score) > 1e-9:
                raise ValueError("teacher scoring restore differs")
            if not group_gain.sum():
                continue
            probabilities = group_gain / group_gain.sum()
            unit_weight = probabilities[obs.unit_group.numpy()]
            counts = np.bincount(obs.unit_group.numpy(), minlength=obs.batch.num_groups)
            unit_weight /= np.maximum(1, counts[obs.unit_group.numpy()])
            example = dict(
                benchmark=name,
                observation=obs,
                target=torch.from_numpy(targets).float(),
                group_target=torch.from_numpy(probabilities).float(),
                unit_weight=torch.from_numpy(unit_weight).float(),
            )
            examples.append(example)
            torch.save(
                dict(
                    benchmark=name,
                    observation=asdict(obs),
                    target=example["target"],
                    group_target=example["group_target"],
                    unit_weight=example["unit_weight"],
                ),
                out / f"{name}_{view}.pt",
            )
            rows.append(
                dict(
                    benchmark=name,
                    view=view,
                    groups=int((group_gain > 0).sum()),
                    queries=queried,
                    best_gain=float(group_gain.max()),
                )
            )
            print("TEACHER " + json.dumps(rows[-1]), flush=True)
        (out / f"{name}_counts.json").write_text(json.dumps(env.counts, indent=2) + "\n")
    if not examples:
        raise ValueError("no legal improving placement targets in the training split")
    (out / "summary.json").write_text(json.dumps(rows, indent=2) + "\n")
    return examples


def fit_decoder(saved, examples, args):
    policy = HierarchyGenerator(backbone(saved), saved["policy"]["stop_logit"]).to(args.device)
    policy.model.requires_grad_(False)
    cache, cached_inputs = {}, {}
    for example in examples:
        if example["benchmark"] not in cache:
            policy.clear_layout()
            with torch.no_grad():
                cache[example["benchmark"]] = policy.model.encode(
                    policy.bind(example["observation"].batch)
                ).detach()
            cached_inputs[example["benchmark"]] = example["observation"].batch.x.clone()
        else:
            torch.testing.assert_close(
                cached_inputs[example["benchmark"]], example["observation"].batch.x, rtol=0, atol=0
            )
    optimizer = torch.optim.Adam(
        [p for p in policy.parameters() if p.requires_grad], lr=const.HIER_RL_GEN_PRETRAIN_LR
    )
    losses = []
    for epoch in range(const.HIER_RL_GEN_EPOCHS):
        values = []
        for example in examples:
            distribution, coordinates, _ = policy.decode(
                example["observation"], cache[example["benchmark"]]
            )
            target = example["target"].to(args.device)
            weight = example["unit_weight"].to(args.device)
            group_target = example["group_target"].to(args.device)
            mask = group_target > 0
            group_loss = -(group_target[mask] * distribution.logits[mask]).sum()
            coordinate_loss = ((coordinates.loc.tanh() - target).square().mean(1) * weight).sum()
            loss = group_loss + coordinate_loss
            if not torch.isfinite(loss):
                raise ValueError("nonfinite coordinate imitation loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                policy.parameters(), const.HIER_RL_GRAD_NORM, error_if_nonfinite=True
            )
            optimizer.step()
            values.append(float(loss.detach()))
        losses.append(float(np.mean(values)))
        if (epoch + 1) % 10 == 0:
            print(
                f"PRETRAINED {epoch+1}/{const.HIER_RL_GEN_EPOCHS} loss={losses[-1]:.6f}", flush=True
            )
    policy.model.requires_grad_(True)
    policy.clear_layout()
    torch.save(
        dict(
            schema=4,
            policy=policy.state_dict(),
            train=saved["train"],
            parent_sha256=args.parent_sha,
            loss=losses,
        ),
        args.out / "warm.pt",
    )
    (args.out / "pretraining.json").write_text(
        json.dumps(dict(loss=losses, states=len(examples), designs=sorted(cache)), indent=2) + "\n"
    )
    return {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}


def evaluate_generator(policy, args, directory):
    rows = []
    for i, name in enumerate(args.held_out):
        env = GeneratorEpisode(args.inputs, name)
        history, timings = generate_rollout(
            env, policy, np.random.default_rng(10000 + i), explore=False
        )
        row = verify_result(env, history, directory / "positions", "direct_generator")
        row["timings"] = timings
        rows.append(row)
        (directory / "evaluation.json").write_text(json.dumps(rows, indent=2) + "\n")
        print(
            "EVALUATED " + json.dumps({k: row[k] for k in ("benchmark", "after", "gain")}),
            flush=True,
        )
    return dict(mean_proxy=float(np.mean([r["after"] for r in rows])), rows=rows)


def train_generator(warm, saved, args, directory, seed):
    configure_training()
    policy = HierarchyGenerator(backbone(saved), saved["policy"]["stop_logit"]).to(args.device)
    policy.load_state_dict(warm, strict=True)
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
    environments = {name: GeneratorEpisode(args.inputs, name) for name in args.train}
    rng = np.random.default_rng(seed)
    schedule = [
        str(name)
        for _ in range(const.HIER_RL_TRIAL_EPISODES)
        for name in rng.permutation(args.train)
    ]
    rows = []
    (directory / "experience").mkdir()
    for i, name in enumerate(schedule):
        env = environments[name]
        history, timings = generate_rollout(
            env, policy, np.random.default_rng(seed * 1000 + i), explore=True
        )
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
            dict(schema=4, benchmark=name, transitions=[asdict(t) for t in history]),
            directory / "experience" / f"{i:03d}_{name}.pt",
        )
        torch.save(
            dict(
                schema=4,
                policy=policy.state_dict(),
                optimizer=optimizer.state_dict(),
                completed_episodes=i + 1,
                next_seed=seed * 1000 + i + 1,
                parent_sha256=args.parent_sha,
                train=sorted(set(saved["train"]) | set(args.train)),
                seed=seed,
            ),
            directory / "policy.tmp",
        )
        (directory / "policy.tmp").replace(directory / "policy.pt")
        (directory / "training.json").write_text(json.dumps(rows, indent=2) + "\n")
        print("EPISODE " + json.dumps(rows[-1]), flush=True)
    evaluated = evaluate_generator(policy, args, directory)
    evaluated.update(
        training_episodes=len(rows),
        positive_episodes=sum(r["retained_return"] > 1e-3 for r in rows),
        training_decisions=sum(r["decisions"] for r in rows),
    )
    return evaluated, policy


class TimedRanker(torch.nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.policy = policy
        self.inference_s = 0.0

    def clear_layout(self):
        self.policy.clear_layout()

    def forward(self, batch, legal):
        device = self.policy.stop_logit.device
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        value = self.policy(batch, legal)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        self.inference_s += time.perf_counter() - start
        return value


def paired_latency(saved, generator, args, expected, training_seed):
    baseline = TimedRanker(make_policy(saved, args.device))
    rows = []
    for i, name in enumerate(args.held_out):
        for repeat in range(2):
            for kind in (("ranker", "generator") if repeat == 0 else ("generator", "ranker")):
                seed = np.random.default_rng(10000 + i)
                if kind == "ranker":
                    env = PlacementEpisode(args.inputs, name)
                    baseline.inference_s = 0.0
                    started = time.perf_counter()
                    history = rollout(env, baseline, seed, explore=False)
                    timings = dict(
                        total_s=time.perf_counter() - started, inference_s=baseline.inference_s
                    )
                    source = expected["parent"]
                else:
                    env = GeneratorEpisode(args.inputs, name)
                    history, timings = generate_rollout(env, generator, seed, explore=False)
                    source = expected["generator"]
                np.testing.assert_array_equal(
                    env.best.astype(np.float32), np.load(source / f"{name}.npy")
                )
                rows.append(
                    dict(
                        benchmark=name, repeat=repeat, kind=kind, counts=dict(env.counts), **timings
                    )
                )
    ratios = []
    for name in args.held_out:
        times = {
            kind: np.median(
                [r["total_s"] for r in rows if r["benchmark"] == name and r["kind"] == kind]
            )
            for kind in ("ranker", "generator")
        }
        ratios.append(float(times["generator"] / times["ranker"]))
    result = dict(median_design_ratio=float(np.median(ratios)), ratios=ratios, rows=rows)
    (args.out / f"latency_{training_seed}.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def promotion_gates(parent, controls, variants, ratios):
    if (
        len(controls) != len(variants)
        or len(variants) != len(const.HIER_RL_TRIAL_SEEDS)
        or len(ratios) != len(variants)
    ):
        raise ValueError("every training seed needs quality controls and paired timing")
    if not np.isfinite([parent, *controls, *variants, *ratios]).all() or any(
        r <= 0 for r in ratios
    ):
        raise ValueError("finite proxy scores and positive timing ratios are required")
    gains = [min(parent, c) - v for c, v in zip(controls, variants)]
    growth = all(g > const.HIER_RL_TRIAL_MIN_GAIN for g in gains)
    nonregression = all(g >= -1e-9 for g in gains)
    faster = all(r < const.HIER_RL_GEN_LATENCY_RATIO for r in ratios)
    return dict(
        keep=growth or (nonregression and faster),
        proxy_growth=growth,
        quality_nonregression=nonregression,
        faster=faster,
        gains_over_both_controls=gains,
    )


def run(args):
    configure_training()
    configure_scoring()
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    backbone(saved)
    if (
        not args.train
        or not args.held_out
        or len(set(args.train)) != len(args.train)
        or len(set(args.held_out)) != len(args.held_out)
        or set(args.held_out) & (set(saved["train"]) | set(args.train))
    ):
        raise ValueError("historical fitting and new training must exclude validation designs")
    args.parent_sha = sha(args.checkpoint)
    args.out.mkdir(parents=True, exist_ok=False)
    paths = [
        Path(__file__),
        Path(__file__).with_name("hierarchy_generator.py"),
        ROOT / "src/utils/constants.py",
    ] + [
        Path(__file__).with_name(name + ".py")
        for name in (
            "hierarchy_rl",
            "hierarchy_rl_learners",
            "run_hierarchy_rl",
            "run_hierarchy_rl_trials",
        )
    ]
    paths.extend([ROOT / "src/placer/learning/hierarchy_data.py",
                  ROOT / "src/placer/learning/hierarchy_transformer.py"])
    manifest = dict(
        argv=sys.argv,
        checkpoint=str(args.checkpoint),
        parent_sha256=args.parent_sha,
        train=args.train,
        teacher_train=sorted(saved["train"]),
        validation=args.held_out,
        device=args.device,
        torch_version=torch.__version__,
        settings={
            name: getattr(const, name)
            for name in dir(const)
            if name.startswith(("HIER_RL_", "HIER_TRANSFORMER_"))
        },
        source_sha256={str(p.relative_to(ROOT)): sha(p) for p in paths},
        input_sha256={
            p.name: sha(p)
            for name in sorted(set(saved["train"] + args.train + args.held_out))
            for p in (args.inputs / f"{name}.npy", args.inputs / f"{name}_final.pkl")
        },
    )
    for path in paths:
        target = args.out / "source_snapshot" / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    parent_dir = args.out / "parent"
    parent_dir.mkdir()
    parent_rows = []
    baseline = TimedRanker(make_policy(saved, args.device))
    for i, name in enumerate(args.held_out):
        env = PlacementEpisode(args.inputs, name)
        started = time.perf_counter()
        history = rollout(env, baseline, np.random.default_rng(10000 + i), explore=False)
        elapsed = time.perf_counter() - started
        row = verify_result(env, history, parent_dir / "positions", "retained_ppo")
        row["total_s"] = elapsed
        parent_rows.append(row)
    (parent_dir / "evaluation.json").write_text(json.dumps(parent_rows, indent=2) + "\n")
    report = dict(
        parent=dict(mean_proxy=float(np.mean([r["after"] for r in parent_rows])), rows=parent_rows),
        arms={},
    )
    examples = collect_teacher(args, saved)
    warm = fit_decoder(saved, examples, args)
    warm_dir = args.out / "warm"
    warm_dir.mkdir()
    policy = HierarchyGenerator(backbone(saved), saved["policy"]["stop_logit"]).to(args.device)
    policy.load_state_dict(warm)
    report["warm"] = evaluate_generator(policy, args, warm_dir)
    policies = {}
    for seed in const.HIER_RL_TRIAL_SEEDS:
        for label in ("control", "generator"):
            directory = args.out / f"{label}_{seed}"
            directory.mkdir()
            if label == "control":
                report["arms"][f"{label}_{seed}"] = train_arm(
                    saved, args, directory, seed, context=False, algorithm="ppo"
                )
            else:
                report["arms"][f"{label}_{seed}"], policies[seed] = train_generator(
                    warm, saved, args, directory, seed
                )
            (args.out / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    gains = [
        min(report["parent"]["mean_proxy"], report["arms"][f"control_{s}"]["mean_proxy"])
        - report["arms"][f"generator_{s}"]["mean_proxy"]
        for s in const.HIER_RL_TRIAL_SEEDS
    ]
    chosen = min(
        const.HIER_RL_TRIAL_SEEDS, key=lambda s: report["arms"][f"generator_{s}"]["mean_proxy"]
    )
    latency = {}
    for seed in const.HIER_RL_TRIAL_SEEDS:
        latency[str(seed)] = paired_latency(
            saved,
            policies[seed],
            args,
            dict(
                parent=parent_dir / "positions", generator=args.out / f"generator_{seed}/positions"
            ),
            seed,
        )
    gate = promotion_gates(
        report["parent"]["mean_proxy"],
        [report["arms"][f"control_{s}"]["mean_proxy"] for s in const.HIER_RL_TRIAL_SEEDS],
        [report["arms"][f"generator_{s}"]["mean_proxy"] for s in const.HIER_RL_TRIAL_SEEDS],
        [latency[str(s)]["median_design_ratio"] for s in const.HIER_RL_TRIAL_SEEDS],
    )
    report.update(
        gains_over_both_controls=gains,
        latency=latency,
        gate=gate,
        decision="keep" if gate["keep"] else "drop",
    )
    report["retained_checkpoint"] = (
        str(args.out / f"generator_{chosen}/policy.pt")
        if report["decision"] == "keep"
        else str(args.checkpoint)
    )
    (args.out / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        "DECISION "
        + json.dumps(
            {
                key: report[key]
                for key in ("decision", "gains_over_both_controls", "retained_checkpoint")
            }
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "checkpoint", "labels", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--train", nargs="+", required=True)
    parser.add_argument("--held-out", nargs="+", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default=const.HIER_GNN_DEVICE)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
