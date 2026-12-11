"""Serial native-proxy trials of episode context and reinforcement learners."""

from run_hierarchy_rl import (
    configure_scoring,
    configure_training,
    validate_split,
    verify_result,
)

import argparse
import ast
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from torch.nn import functional as F

from placer.learning.hierarchy_data import ROOT
from hierarchy_rl import PlacementEpisode, PlacementPolicy, reinforce_update, rollout
from hierarchy_rl_learners import PPO, SAC, make_replay
from run_hierarchy_training_trials import gate_results
from utils import constants as const

CONTEXT = ["current_proxy", "scaled_best_gap", "scaled_retained_gain", "remaining_fraction"]


class ContextEpisode(PlacementEpisode):
    def observe(self, rng):
        observation = super().observe(rng)
        context = observation.batch.x.new_tensor(
            [
                self.current_score,
                const.HIER_RL_REWARD_SCALE * (self.current_score - self.best_score),
                const.HIER_RL_REWARD_SCALE * (self.initial_score - self.best_score),
                (const.HIER_RL_STEPS - self.version) / const.HIER_RL_STEPS,
            ]
        )
        if not torch.isfinite(context).all():
            raise ValueError("nonfinite episode context")
        observation.batch.x = torch.cat(
            [observation.batch.x, context.expand(len(observation.batch.x), -1)], dim=1
        )
        return observation


class ContextPolicy(PlacementPolicy):
    def __init__(self, state):
        state = dict(state)
        if state["input.weight"].shape[1] == 16:
            state["input.weight"] = F.pad(state["input.weight"], (0, len(CONTEXT)))
        super().__init__(state, 16 + len(CONTEXT))
        self.stop_context = nn.Parameter(torch.zeros(len(CONTEXT)))

    def forward(self, batch, legal):
        distribution = super().forward(batch, legal)
        context = batch.x[0, -len(CONTEXT) :].to(self.stop_context.device)
        offset = self.stop_context.dot(context)
        return Categorical(
            logits=torch.cat([distribution.logits[:-1], distribution.logits[-1:] + offset])
        )


def make_policy(saved, device, *, context=None):
    inherited = bool(saved.get("context", False))
    context = inherited if context is None else context
    if inherited and not context:
        raise ValueError("a retained context policy cannot silently lose its inputs")
    state = (
        saved["models"]["transformer"]
        if saved["schema"] == 1
        else {
            k.removeprefix("model."): v
            for k, v in saved["policy"].items()
            if k.startswith("model.")
        }
    )
    policy = ContextPolicy(state) if context else PlacementPolicy(state)
    if saved["schema"] != 1 and context == inherited:
        policy.load_state_dict(saved["policy"], strict=True)
    else:
        with torch.no_grad():
            stop = (
                saved.get("stop_logit", const.HIER_RL_STOP_LOGIT)
                if saved["schema"] == 1
                else saved["policy"]["stop_logit"]
            )
            policy.stop_logit.fill_(float(stop))
    if not all(torch.isfinite(value).all() for value in policy.state_dict().values()):
        raise ValueError("nonfinite parent policy")
    return policy.to(device)


def evaluate(policy, inputs, names, out):
    rows = []
    for i, name in enumerate(names):
        episode_type = ContextEpisode if isinstance(policy, ContextPolicy) else PlacementEpisode
        env = episode_type(inputs, name)
        history = rollout(env, policy, np.random.default_rng(10000 + i), explore=False)
        row = verify_result(env, history, out / "positions", "transformer")
        rows.append(row)
        (out / "evaluation.json").write_text(json.dumps(rows, indent=2) + "\n")
        print(
            "EVALUATED " + json.dumps({k: row[k] for k in ("benchmark", "after", "gain")}),
            flush=True,
        )
    return dict(mean_proxy=float(np.mean([r["after"] for r in rows])), rows=rows)


def read_controls(path, manifest):
    donor = json.loads((path / "manifest.json").read_text())
    for key in (
        "parent_sha256",
        "train",
        "validation",
        "seeds",
        "episodes_per_training_design",
        "steps",
        "actions",
    ):
        if donor[key] != manifest[key]:
            raise ValueError(f"cached REINFORCE controls differ in {key}")
    for relative in ("src/placer/learning/hierarchy_data.py",
                     "src/placer/learning/hierarchy_transformer.py",
                     "test/diagnostic/run_hierarchy_rl.py"):
        if donor["source_sha256"].get(relative) != manifest["source_sha256"][relative]:
            raise ValueError(f"cached controls use different {relative} code")
    settings = path / "source_snapshot/src/utils/constants.py"
    if (
        hashlib.sha256(settings.read_bytes()).hexdigest()
        != donor["source_sha256"]["src/utils/constants.py"]
    ):
        raise ValueError("cached control settings do not match their source hash")
    names = {
        "HIER_RL_" + suffix
        for suffix in (
            "ACTIONS",
            "STEPS",
            "LEARNING_RATE",
            "REWARD_SCALE",
            "ENTROPY_WEIGHT",
            "GRAD_NORM",
            "STOP_LOGIT",
            "BASELINE_RATE",
            "SEED",
            "TRIAL_EPISODES",
        )
    }
    names |= {"HIER_GNN_COLD_TARGETS", "HIER_GNN_SWAP_NEIGHBORS"}
    old = {
        node.targets[0].id: ast.literal_eval(node.value)
        for node in ast.parse(settings.read_bytes()).body
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id in names
    }
    if set(old) != names or any(value != getattr(const, name) for name, value in old.items()):
        raise ValueError("cached controls use different REINFORCE settings")
    report = json.loads((path / "results.json").read_text())
    if "decision" not in report:
        raise ValueError("reuse requires a completed control trial")
    for arm in [
        report["parent"],
        *[value for key, value in report["arms"].items() if key.startswith("control_")],
    ]:
        if sorted(r["benchmark"] for r in arm["rows"]) != sorted(manifest["validation"]) or not all(
            r["valid"] and r["contract_passed"] and r["scalar_verified"] and r["overlaps"] == 0
            for r in arm["rows"]
        ):
            raise ValueError("cached native controls lack validation or complete contracts")
        if (
            not np.isfinite(arm["mean_proxy"])
            or abs(arm["mean_proxy"] - np.mean([r["after"] for r in arm["rows"]])) > 1e-12
        ):
            raise ValueError("cached native means do not match their rows")
    return report


def train_arm(saved, args, out, seed, *, context, algorithm="reinforce"):
    if algorithm not in ("reinforce", "sac", "ppo"):
        raise ValueError("unsupported reinforcement learner")
    configure_training()
    policy = make_policy(saved, args.device, context=context)
    optimizer = (
        torch.optim.Adam(policy.parameters(), lr=const.HIER_RL_LEARNING_RATE)
        if algorithm == "reinforce"
        else None
    )
    learner = SAC(policy) if algorithm == "sac" else PPO(policy) if algorithm == "ppo" else None
    replay, replay_rng = [], np.random.default_rng(17 + seed)
    baselines = {name: 0.0 for name in args.train}
    episode_type = ContextEpisode if context else PlacementEpisode
    environments = {name: episode_type(args.inputs, name) for name in args.train}
    schedule_rng = np.random.default_rng(seed)
    schedule = [
        str(name)
        for _ in range(const.HIER_RL_TRIAL_EPISODES)
        for name in schedule_rng.permutation(args.train)
    ]
    rows = []
    experience = out / "experience"
    experience.mkdir()
    for i, name in enumerate(schedule):
        env = environments[name]
        history = rollout(env, policy, np.random.default_rng(seed * 1000 + i), explore=True)
        retained = sum(t.reward for t in history)
        before = baselines[name]
        updates = []
        records = []
        if learner is None:
            loss = reinforce_update(policy, optimizer, history, before)
            rate = const.HIER_RL_BASELINE_RATE
            baselines[name] += rate * (retained - baselines[name])
        else:
            records = make_replay(history, env.initial_score)
            if algorithm == "ppo":
                updates.append(learner.update(records))
            else:
                replay.extend(records)
                for _ in range(const.HIER_RL_REPLAY_UPDATES * len(history)):
                    indices = replay_rng.choice(
                        len(replay),
                        size=min(len(replay), const.HIER_RL_REPLAY_BATCH),
                        replace=False,
                    )
                    updates.append(learner.update([replay[int(j)] for j in indices]))
            loss = float(np.mean([u["actor_loss"] for u in updates]))
            if algorithm == "sac":
                torch.save(
                    dict(
                        schema=2,
                        proposal_version="raw-float32-proposals-v1",
                        transitions=[asdict(t) for t in replay],
                        rng_state=replay_rng.bit_generator.state,
                    ),
                    out / "replay.pt",
                )
        rows.append(
            dict(
                benchmark=name,
                episode=i,
                retained_return=retained,
                advantage=retained - before if learner is None else None,
                loss=loss,
                decisions=len(history),
                counts=dict(env.counts),
                updates=updates,
                replay_transitions=len(replay),
                positive_replay=sum(t.reward > 1e-3 for t in replay),
            )
        )
        torch.save(
            dict(
                schema=1,
                benchmark=name,
                transitions=[asdict(t) for t in history],
                records=[asdict(t) for t in records],
            ),
            experience / f"{i:03d}_{name}.pt",
        )
        torch.save(
            dict(
                schema=3,
                context=context,
                context_features=CONTEXT if context else [],
                policy={k: v.detach().cpu() for k, v in policy.state_dict().items()},
                optimizer=optimizer.state_dict() if optimizer is not None else None,
                learner_state=learner.state_dict() if learner is not None else None,
                baselines=baselines,
                completed_episodes=i + 1,
                next_seed=seed * 1000 + i + 1,
                train=sorted(set(saved["train"]) | set(args.train)),
                transformer=saved["transformer"],
                parent_sha256=args.parent_sha,
                algorithm=algorithm,
                training_seed=seed,
            ),
            out / "policy.pt",
        )
        (out / "training.json").write_text(json.dumps(rows, indent=2) + "\n")
        print("EPISODE " + json.dumps(rows[-1]), flush=True)
    evaluated = evaluate(policy, args.inputs, args.held_out, out)
    evaluated.update(
        training_episodes=len(rows),
        positive_episodes=sum(r["retained_return"] > 1e-3 for r in rows),
        training_decisions=sum(r["decisions"] for r in rows),
    )
    policy.clear_layout()
    return evaluated


def run(args):
    configure_training()
    configure_scoring()
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if saved.get("schema") == 1:
        validate_split(saved, args.train, args.held_out)
    elif (
        saved.get("schema") != 3
        or not args.train
        or not args.held_out
        or set(args.held_out) & (set(saved["train"]) | set(args.train))
    ):
        raise ValueError("invalid checkpoint or contaminated validation split")
    if args.stage == "context" and saved.get("context", False):
        raise ValueError("the context trial requires a parent without episode inputs")
    args.out.mkdir(parents=True, exist_ok=False)
    args.parent_sha = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    paths = [Path(__file__), ROOT / "src/utils/constants.py"] + [
        Path(__file__).with_name(name + ".py")
        for name in (
            "hierarchy_rl",
            "run_hierarchy_rl",
            "run_hierarchy_gnn",
            "run_hierarchy_training_trials",
            "hierarchy_rl_learners",
        )
    ]
    paths.extend([ROOT / "src/placer/learning/hierarchy_data.py",
                  ROOT / "src/placer/learning/hierarchy_transformer.py"])
    manifest = dict(
        stage=args.stage,
        argv=sys.argv,
        device=args.device,
        torch_version=torch.__version__,
        inputs=str(args.inputs),
        parent=str(args.checkpoint),
        parent_sha256=args.parent_sha,
        train=args.train,
        validation=args.held_out,
        seeds=list(const.HIER_RL_TRIAL_SEEDS),
        episodes_per_training_design=const.HIER_RL_TRIAL_EPISODES,
        steps=const.HIER_RL_STEPS,
        actions=const.HIER_RL_ACTIONS,
        context_features=CONTEXT,
        min_mean_proxy_gain=const.HIER_RL_TRIAL_MIN_GAIN,
        learner_settings={
            name: getattr(const, name) for name in dir(const) if name.startswith("HIER_RL_")
        },
        source_sha256={
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths
        },
    )
    reused = None
    if args.controls_from is not None:
        reused = read_controls(args.controls_from, manifest)
        manifest["controls_from"] = str(args.controls_from)
        manifest["control_results_sha256"] = hashlib.sha256(
            (args.controls_from / "results.json").read_bytes()
        ).hexdigest()
    for path in paths:
        target = args.out / "source_snapshot" / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    baseline_out = args.out / "parent"
    baseline_out.mkdir()
    report = dict(
        parent=(
            reused["parent"]
            if reused
            else evaluate(make_policy(saved, args.device), args.inputs, args.held_out, baseline_out)
        ),
        arms={},
    )
    tested = []
    for seed in const.HIER_RL_TRIAL_SEEDS:
        for label in ("control", "variant"):
            context = bool(saved.get("context", False)) or (
                label == "variant" and args.stage == "context"
            )
            directory = args.out / f"{label}_{seed}"
            directory.mkdir()
            key = f"{label}_{seed}"
            if label == "control" and reused and key in reused["arms"]:
                report["arms"][key] = dict(
                    reused["arms"][key],
                    reused_from=reused["arms"][key].get(
                        "reused_from", str(args.controls_from / key)
                    ),
                )
            else:
                report["arms"][key] = train_arm(
                    saved,
                    args,
                    directory,
                    seed,
                    context=context,
                    algorithm=(
                        args.stage
                        if label == "variant" and args.stage in ("sac", "ppo")
                        else "reinforce"
                    ),
                )
            (args.out / "results.json").write_text(json.dumps(report, indent=2) + "\n")
        tested.append(seed)
        control = report["arms"][f"control_{seed}"]["mean_proxy"]
        variant = report["arms"][f"variant_{seed}"]["mean_proxy"]
        parent = report["parent"]["mean_proxy"]
        if (
            min(parent, control) - variant <= const.HIER_RL_TRIAL_MIN_GAIN
            and parent - control <= const.HIER_RL_TRIAL_MIN_GAIN
        ):
            report["early_stop"] = (
                f"seed {seed} fails the required gate; its training control also has no parent gain"
            )
            break
    report["gate"] = gate_results(
        report["parent"]["mean_proxy"],
        [report["arms"][f"control_{s}"]["mean_proxy"] for s in tested],
        [report["arms"][f"variant_{s}"]["mean_proxy"] for s in tested],
        const.HIER_RL_TRIAL_MIN_GAIN,
    )
    report["decision"] = "keep" if report["gate"]["keep"] else "drop"
    if report["gate"]["keep"] and tested != list(const.HIER_RL_TRIAL_SEEDS):
        raise ValueError("retention requires every predeclared training seed")
    chosen = min(tested, key=lambda s: report["arms"][f"variant_{s}"]["mean_proxy"])
    report["retained_checkpoint"] = (
        str(args.out / f"variant_{chosen}/policy.pt")
        if report["gate"]["keep"]
        else str(args.checkpoint)
    )
    (args.out / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        "DECISION "
        + json.dumps({k: report[k] for k in ("decision", "gate", "retained_checkpoint")}),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("context", "sac", "ppo"), default="context")
    parser.add_argument("--controls-from", type=Path)
    for name in ("inputs", "checkpoint", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--train", nargs="+", required=True)
    parser.add_argument("--held-out", nargs="+", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default=const.HIER_GNN_DEVICE)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
