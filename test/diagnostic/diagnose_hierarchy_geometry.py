"""Native placement counterfactuals for the archived global generator."""

from run_hierarchy_rl import configure_scoring, configure_training, verify_result

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

from hierarchy_global import GlobalEpisode, GlobalGenerator, global_rollout
from placer.learning.hierarchy_data import Candidate
from diagnose_hierarchy_global import write
from utils import constants as const


class TemplatesEpisode(GlobalEpisode):
    def proposals(self, observation, raw):
        for proposal in super().proposals(observation, raw):
            if proposal.candidate.kind.startswith("swap_"):
                yield proposal


class TemplatesPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.stop_logit = nn.Parameter(torch.zeros(()))

    def clear_layout(self):
        pass

    def forward(self, observation):
        mean = torch.zeros((len(observation.local.units) + len(observation.cross_units), 2))
        return Normal(mean, torch.ones_like(mean)), mean.new_tensor(0.0)

    def action_statistics(self, observation, action, raw, prediction=None):
        zero = self.stop_logit.detach() * 0
        return zero, zero, zero


class NoCoordination(nn.Module):
    def forward(self, h, relations, bucket):
        return h


def evaluate(args, directory, names, policy, *, templates=False):
    manifest = json.loads((args.experiment / "manifest.json").read_text())
    directory.mkdir(parents=True)
    rows = []
    for name in names:
        i = manifest["validation"].index(name)
        env = (TemplatesEpisode if templates else GlobalEpisode)(args.inputs, name)
        history, timings = global_rollout(
            env, policy, np.random.default_rng(10000 + i), explore=False
        )
        row = verify_result(env, history, directory / "positions", directory.name)
        row.update(
            timings=timings,
            original_contract_passed=bool(
                env.original_allowed(env.best[: env.n], env.best[env.n :])
            ),
        )
        if not row["original_contract_passed"]:
            raise ValueError("counterfactual broke original hierarchy")
        rows.append(row)
        write(directory / "evaluation.json", rows)
        print(
            "NATIVE "
            + json.dumps(
                dict(mode=directory.name, benchmark=name, after=row["after"], gain=row["gain"])
            ),
            flush=True,
        )
    return dict(mean_proxy=float(np.mean([r["after"] for r in rows])), rows=rows)


def geometry(args):
    """Compare known successful sampled patches with means at the identical saved state."""
    captures = torch.load(args.out / "old_distributions.pt", map_location="cpu", weights_only=True)
    rows = []
    envs = {}
    for seed in const.HIER_RL_TRIAL_SEEDS:
        for episode in captures[str(seed)]:
            name = episode["benchmark"]
            if name not in envs:
                envs[name] = GlobalEpisode(args.inputs, name)
                envs[name].reset()
                envs[name].counts["diagnostic_scores"] = 0
            env = envs[name]
            positions = env.initial.copy()
            for item in episode["transitions"]:
                from diagnose_hierarchy_global import restore_transition

                t = restore_transition(item["transition"])
                obs = t.observation.local
                env.positions = positions.copy()
                env.current_score = t.details["before"]
                env.data["hierarchy"].location_graph.synchronize(
                    positions[: env.n], positions[env.n :]
                )
                if t.details.get("kind") == "generated":
                    moved = set(t.details["indices"])
                    group = next(
                        int(obs.unit_group[i])
                        for i, u in enumerate(obs.units)
                        if set(u.tolist()) <= moved
                    )
                    selected = np.flatnonzero(obs.unit_group.numpy() == group)

                    def repaired(raw):
                        for scale in const.HIER_RL_GEN_REPAIR:
                            c = env.generated_candidate(obs, group, raw[selected].numpy(), scale)
                            if env.is_legal(c):
                                trial = positions.copy()
                                trial[c.indices] = c.targets
                                score = (
                                    env.current_score
                                    if np.array_equal(trial, positions)
                                    else env.score(trial, "diagnostic_scores")
                                )
                                return c, scale, env.current_score - score
                        raise ValueError("original state cannot be restored")

                    sampled, ss, sg = repaired(t.raw)
                    if abs(sg - (t.details["before"] - t.details["after"])) > 1e-9:
                        raise ValueError("sampled winner did not replay exactly")
                    mean, ms, mg = repaired(item["mean"])
                    fit_gain = fit_scale = None
                    if "memorized_raw" in item:
                        _, fit_scale, fit_gain = repaired(item["memorized_raw"])
                    raw_full = env.generated_candidate(obs, group, item["mean"][selected].numpy())
                    by_index = dict(zip(raw_full.indices, raw_full.targets))
                    individual = []
                    for uid in selected:
                        unit = obs.units[int(uid)].numpy()
                        c = Candidate(
                            unit, np.array([by_index[int(i)] for i in unit]), "single_unit", 0
                        )
                        if env.is_legal(c):
                            trial = positions.copy()
                            trial[c.indices] = c.targets
                            score = (
                                env.current_score
                                if np.array_equal(trial, positions)
                                else env.score(trial, "diagnostic_scores")
                            )
                            individual.append(env.current_score - score)
                    rows.append(
                        dict(
                            seed=seed,
                            benchmark=name,
                            version=obs.version,
                            sampled_gain=sg,
                            sampled_repair=ss,
                            mean_gain=mg,
                            mean_repair=ms,
                            mean_keeps_improvement=mg > const.HIER_RL_TRIAL_MIN_GAIN,
                            best_single_unit_mean_gain=max([0.0, *individual]),
                            active_units=len(selected),
                            memorized_gain=fit_gain,
                            memorized_repair=fit_scale,
                        )
                    )
                    write(args.out / "sample_vs_mean.json", rows)
                if t.details["indices"]:
                    positions[np.array(t.details["indices"])] = np.array(t.details["targets"])
    print(
        "GEOMETRY "
        + json.dumps(
            dict(
                examples=len(rows),
                mean_positive=sum(r["mean_keeps_improvement"] for r in rows),
                mean_noop=sum(r["mean_repair"] == 0 for r in rows),
                single_better_than_patch=sum(
                    r["best_single_unit_mean_gain"] > r["mean_gain"] + 1e-6 for r in rows
                ),
            )
        ),
        flush=True,
    )


def coverage(args):
    """Vary proposal sampling on the unchanged stalled IBM06 floor."""
    manifest = json.loads((args.experiment / "manifest.json").read_text())
    parent = torch.load(manifest["parent"], map_location="cpu", weights_only=True)
    policy = GlobalGenerator(parent).to(args.device)
    name = "ibm06"
    env = GlobalEpisode(args.inputs, name)
    sizes = env.benchmark.macro_sizes.numpy()
    canvas = np.array([env.benchmark.canvas_width, env.benchmark.canvas_height])
    regions = env.regions.copy()
    regions[:, :2] = np.maximum(regions[:, :2], sizes / 2)
    regions[:, 2:] = np.minimum(regions[:, 2:], canvas - sizes / 2)
    reachable = sum(
        np.all(np.max(regions[u, :2] - env.initial[u], axis=0) <= 0)
        and np.all(np.min(regions[u, 2:] - env.initial[u], axis=0) >= 0)
        and np.any(
            np.min(regions[u, 2:] - env.initial[u], axis=0)
            > np.max(regions[u, :2] - env.initial[u], axis=0)
        )
        for units in env.units.values()
        for u in units
    )
    rows = []
    old_steps = const.HIER_RL_STEPS
    try:
        const.HIER_RL_STEPS = 1
        for i in range(const.HIER_RL_ACTIONS):
            seed = 10001 + i
            history, timings = global_rollout(
                env, policy, np.random.default_rng(seed), explore=False
            )
            directory = args.out / "coverage" / str(seed)
            directory.mkdir(parents=True)
            row = verify_result(env, history, directory / "positions", "window_probe")
            row.update(
                seed=seed,
                selected_units=len(history[0].observation.local.units),
                reachable_units=int(reachable),
            )
            rows.append(row)
            write(args.out / "coverage.json", rows)
            print(
                "WINDOW "
                + json.dumps(
                    dict(
                        seed=seed,
                        gain=row["gain"],
                        selected=row["selected_units"],
                        reachable=int(reachable),
                    )
                ),
                flush=True,
            )
    finally:
        const.HIER_RL_STEPS = old_steps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["templates", "coordination", "geometry", "coverage"])
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    configure_training()
    configure_scoring()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.phase == "templates":
        names = json.loads((args.experiment / "manifest.json").read_text())["validation"]
        result = evaluate(
            args, args.out / "templates_only", names, TemplatesPolicy(), templates=True
        )
        write(args.out / "templates_only.json", result)
    elif args.phase == "coordination":
        result = {}
        for seed in const.HIER_RL_TRIAL_SEEDS:
            policy = GlobalGenerator(
                torch.load(
                    args.experiment / f"trained_{seed}/policy.pt",
                    map_location="cpu",
                    weights_only=True,
                )
            ).to(args.device)
            policy.global_block = NoCoordination()
            result[str(seed)] = evaluate(args, args.out / f"no_global_{seed}", ["ibm14"], policy)
            write(args.out / "no_global.json", result)
    elif args.phase == "geometry":
        geometry(args)
    else:
        coverage(args)


if __name__ == "__main__":
    main()
