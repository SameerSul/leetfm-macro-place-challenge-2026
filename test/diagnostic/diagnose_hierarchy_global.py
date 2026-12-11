"""Read-only model diagnosis using archived transitions and isolated counterfactuals."""

from run_hierarchy_rl import configure_scoring, configure_training, verify_result

import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch

from hierarchy_generator import GeneratedTransition, GeneratorObservation, generator_ppo_update
from hierarchy_global import GlobalEpisode, GlobalGenerator, GlobalObservation, global_rollout
from placer.learning.hierarchy_data import HierarchyBatch
from hierarchy_rl_learners import clipped_policy_loss, generalized_advantage
from utils import constants as const


def restore_transition(saved):
    observation = dict(saved["observation"])
    local = dict(observation["local"])
    local["batch"] = HierarchyBatch(**local["batch"])
    observation["local"] = GeneratorObservation(**local)
    return GeneratedTransition(**dict(saved, observation=GlobalObservation(**observation)))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def trace_summary(rows):
    result = dict(
        decisions=0,
        exact_scores=0,
        template_wins=0,
        learned_wins=0,
        immediate_gain=0.0,
        marginal_learned_gain=0.0,
        kinds={},
    )
    kinds = Counter()
    for row in rows:
        for step in row["trace"]:
            proposals = step["proposals"]
            static = [
                p["score"] for p in proposals if p["admitted"] and p["kind"].startswith("swap_")
            ]
            fallback = min([step["before"], *static])
            expected = min([step["before"], *[p["score"] for p in proposals if p["admitted"]]])
            if abs(expected - step["after"]) > 1e-9:
                raise ValueError("trace winner is not minimal among admitted proposals")
            kind = step.get("kind", "stop")
            result["decisions"] += 1
            result["exact_scores"] += len(proposals)
            result["template_wins"] += kind.startswith("swap_")
            result["learned_wins"] += kind in (
                "generated",
                "relocation_external",
                "relocation_transfer",
            )
            result["immediate_gain"] += step["before"] - step["after"]
            result["marginal_learned_gain"] += max(0.0, fallback - step["after"])
            kinds[kind] += 1
    result["kinds"] = dict(kinds)
    return result


def traces(args):
    result = dict(training={}, validation={})
    for directory in sorted(args.experiment.glob("trained_*")):
        rows, dimensions, winning_dimensions, fractions = [], [], [], []
        for path in sorted((directory / "experience").glob("*.pt")):
            saved = torch.load(path, map_location="cpu", weights_only=True)
            rows.append(dict(trace=[t["details"] for t in saved["transitions"]]))
            for saved_t in saved["transitions"]:
                t = restore_transition(saved_t)
                obs = t.observation
                bounds = torch.cat([obs.local.bounds, obs.cross_bounds])
                active = int((bounds[:, 2:] > bounds[:, :2]).sum())
                affected = 0
                if t.details.get("kind") == "generated":
                    moved = set(t.details["indices"])
                    affected = sum(
                        int((obs.local.bounds[i, 2:] > obs.local.bounds[i, :2]).sum())
                        for i, unit in enumerate(obs.local.units)
                        if set(unit.tolist()) <= moved
                    )
                elif t.details.get("kind") in ("relocation_external", "relocation_transfer"):
                    affected = 2
                dimensions.append(active)
                winning_dimensions.append(affected)
                fractions.append(affected / max(1, active))
        summary = trace_summary(rows)
        summary.update(
            active_dimensions=dict(
                min=min(dimensions), median=float(np.median(dimensions)), max=max(dimensions)
            ),
            winning_dimensions_median=float(np.median(winning_dimensions)),
            mean_winning_fraction=float(np.mean(fractions)),
        )
        result["training"][directory.name] = summary
    root = args.experiment
    for directory in [
        root / "frozen_local",
        root / "frozen_cross",
        *[p / "validation" for p in sorted(root.glob("trained_*"))],
    ]:
        rows = json.loads((directory / "evaluation.json").read_text())
        result["validation"][str(directory.relative_to(root))] = trace_summary(rows)
    write(args.out / "traces.json", result)
    print(json.dumps(result), flush=True)


def make_optimizer(policy):
    value_ids = {id(p) for p in policy.value_head.parameters()}
    return torch.optim.Adam(
        [
            dict(
                params=[p for p in policy.parameters() if id(p) not in value_ids],
                lr=const.HIER_RL_LEARNING_RATE,
            ),
            dict(params=list(policy.value_head.parameters()), lr=const.HIER_RL_CRITIC_LR),
        ]
    )


def axes(observation, device):
    bounds = torch.cat([observation.local.bounds, observation.cross_bounds]).to(device)
    return bounds[:, 2:] > bounds[:, :2]


def predictions(policy, history):
    result = []
    with torch.no_grad():
        for t in history:
            normal, value = policy(t.observation)
            result.append(
                (normal.loc.detach().clone(), normal.scale.detach().clone(), float(value))
            )
    return result


def gaussian_kl(old_mean, old_std, new_mean, new_std, mask):
    per_axis = (
        torch.log(new_std / old_std)
        + (old_std.square() + (old_mean - new_mean).square()) / (2 * new_std.square())
        - 0.5
    )
    return per_axis[mask].sum()


def distribution_metrics(policy, history, old):
    metrics = []
    with torch.no_grad():
        for t, (old_mean, old_std, _) in zip(history, old):
            normal, value = policy(t.observation)
            mask = axes(t.observation, normal.loc.device)
            logp, _, _ = policy.action_statistics(t.observation, t.action, t.raw, (normal, value))
            ratio = float((logp - t.old_logp).exp())
            kl = float(gaussian_kl(old_mean, old_std, normal.loc, normal.scale, mask))
            metrics.append(
                dict(
                    kl=kl,
                    kl_per_axis=kl / max(1, int(mask.sum())),
                    ratio=ratio,
                    outside_clip=not 1 - const.HIER_RL_PPO_CLIP
                    <= ratio
                    <= 1 + const.HIER_RL_PPO_CLIP,
                    mean_shift_std=float(
                        (((normal.loc - old_mean) / old_std)[mask].square().mean()).sqrt()
                    ),
                )
            )
    return dict(
        mean_joint_kl=float(np.mean([m["kl"] for m in metrics])),
        max_joint_kl=max(m["kl"] for m in metrics),
        mean_axis_kl=float(np.mean([m["kl_per_axis"] for m in metrics])),
        outside_clip_fraction=float(np.mean([m["outside_clip"] for m in metrics])),
        rows=metrics,
    )


def advantages_for(policy, history):
    device = policy.stop_logit.device
    values = torch.tensor([t.old_value for t in history], device=device)
    return generalized_advantage(
        values.new_tensor([t.reward for t in history]),
        values,
        torch.tensor([i == len(history) - 1 for i in range(len(history))], device=device),
        const.HIER_RL_GAE_LAMBDA,
    )


def gradient_metrics(policy, history):
    advantages, targets = advantages_for(policy, history)
    params = [
        p for name, p in policy.named_parameters() if name.startswith(("model.", "global_block."))
    ]
    actor = [torch.zeros_like(p) for p in params]
    critic = [torch.zeros_like(p) for p in params]
    for i, t in enumerate(history):
        logp, entropy, value = policy.action_statistics(t.observation, t.action, t.raw)
        actor_loss = (
            clipped_policy_loss(logp - t.old_logp, advantages[i], const.HIER_RL_PPO_CLIP)
            - const.HIER_RL_ENTROPY_WEIGHT * entropy
        ) / len(history)
        critic_loss = 0.5 * (value - targets[i]).square() / len(history)
        for acc, grad in zip(
            actor, torch.autograd.grad(actor_loss, params, retain_graph=True, allow_unused=True)
        ):
            if grad is not None:
                acc.add_(grad.detach())
        for acc, grad in zip(critic, torch.autograd.grad(critic_loss, params, allow_unused=True)):
            if grad is not None:
                acc.add_(grad.detach())
    a = torch.cat([g.flatten() for g in actor])
    c = torch.cat([g.flatten() for g in critic])
    return dict(
        actor_norm=float(a.norm()),
        critic_norm=float(c.norm()),
        cosine=float(torch.dot(a, c) / (a.norm() * c.norm()).clamp_min(1e-20)),
    )


def component_update(policy, optimizer, history, mode):
    advantages, targets = advantages_for(policy, history)
    old = predictions(policy, history)
    epochs = []
    policy.train()
    policy.clear_layout()
    for _ in range(const.HIER_RL_PPO_EPOCHS):
        optimizer.zero_grad(set_to_none=True)
        for i, t in enumerate(history):
            logp, entropy, value = policy.action_statistics(t.observation, t.action, t.raw)
            actor = (
                clipped_policy_loss(logp - t.old_logp, advantages[i], const.HIER_RL_PPO_CLIP)
                - const.HIER_RL_ENTROPY_WEIGHT * entropy
            )
            critic = 0.5 * (value - targets[i]).square()
            loss = (
                actor if mode == "actor" else critic if mode == "critic" else actor + critic
            ) / len(history)
            loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            policy.parameters(), const.HIER_RL_GRAD_NORM, error_if_nonfinite=True
        )
        optimizer.step()
        metrics = distribution_metrics(policy, history, old)
        metrics["preclip_gradient_norm"] = float(norm)
        epochs.append(metrics)
    policy.clear_layout()
    return epochs


def updates(args):
    manifest = json.loads((args.experiment / "manifest.json").read_text())
    parent = torch.load(manifest["parent"], map_location="cpu", weights_only=True)
    results = []
    for seed in const.HIER_RL_TRIAL_SEEDS:
        configure_training()
        torch.manual_seed(seed)
        policy = GlobalGenerator(parent).to(args.device)
        optimizer = make_optimizer(policy)
        files = sorted((args.experiment / f"trained_{seed}/experience").glob("*.pt"))
        rows = []
        for episode, path in enumerate(files):
            data = torch.load(path, map_location="cpu", weights_only=True)
            history = [restore_transition(t) for t in data["transitions"]]
            policy.clear_layout()
            old = predictions(policy, history)
            log_errors = []
            value_errors = []
            with torch.no_grad():
                for t, prediction in zip(history, old):
                    logp, _, value = policy.action_statistics(t.observation, t.action, t.raw)
                    log_errors.append(abs(float(logp) - t.old_logp))
                    value_errors.append(abs(float(value) - t.old_value))
            row = dict(
                seed=seed,
                episode=episode,
                benchmark=data["benchmark"],
                old_logp_error=max(log_errors),
                old_value_error=max(value_errors),
            )
            if episode in (0, 7, 15):
                row["gradients"] = gradient_metrics(policy, history)
                state = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}
                optim = deepcopy(optimizer.state_dict())
                row["components"] = {}
                for mode in ("actor", "critic", "full"):
                    branch = GlobalGenerator(dict(schema=5, policy=state)).to(args.device)
                    branch_optimizer = make_optimizer(branch)
                    branch_optimizer.load_state_dict(deepcopy(optim))
                    row["components"][mode] = component_update(
                        branch, branch_optimizer, history, mode
                    )
                    if mode == "full":
                        full_state = {
                            k: v.detach().cpu().clone() for k, v in branch.state_dict().items()
                        }
                    branch.clear_layout()
                    del branch, branch_optimizer
            generator_ppo_update(policy, optimizer, history)
            row["after"] = distribution_metrics(policy, history, old)
            if episode in (0, 7, 15):
                row["instrumented_update_error"] = max(
                    float((v.detach().cpu() - full_state[k]).abs().max())
                    for k, v in policy.state_dict().items()
                )
            rows.append(row)
            write(args.out / f"updates_{seed}.json", rows)
            print(
                "UPDATE "
                + json.dumps({k: v for k, v in row.items() if k not in ("components", "after")}),
                flush=True,
            )
        saved = torch.load(
            args.experiment / f"trained_{seed}/policy.pt", map_location="cpu", weights_only=True
        )
        error = max(
            float((v.detach().cpu() - saved["policy"][k]).abs().max())
            for k, v in policy.state_dict().items()
        )
        results.append(
            dict(
                seed=seed,
                replayed_episodes=len(rows),
                final_weight_max_error=error,
                max_old_logp_error=max(r["old_logp_error"] for r in rows),
                final_joint_kl=[r["after"]["mean_joint_kl"] for r in rows],
            )
        )
        write(args.out / "update_replay.json", results)
        print("REPLAY " + json.dumps(results[-1]), flush=True)


def capture(args):
    """Recover behavior means without rescoring or changing any archived policy."""
    manifest = json.loads((args.experiment / "manifest.json").read_text())
    parent = torch.load(manifest["parent"], map_location="cpu", weights_only=True)
    captures = {}
    for seed in const.HIER_RL_TRIAL_SEEDS:
        configure_training()
        torch.manual_seed(seed)
        policy = GlobalGenerator(parent).to(args.device)
        optimizer = make_optimizer(policy)
        episodes = []
        for path in sorted((args.experiment / f"trained_{seed}/experience").glob("*.pt")):
            saved = torch.load(path, map_location="cpu", weights_only=True)
            history = [restore_transition(t) for t in saved["transitions"]]
            old = predictions(policy, history)
            episodes.append(
                dict(
                    benchmark=saved["benchmark"],
                    transitions=[
                        dict(transition=t, mean=p[0].cpu(), std=p[1].cpu())
                        for t, p in zip(saved["transitions"], old)
                    ],
                )
            )
            generator_ppo_update(policy, optimizer, history)
        final = torch.load(
            args.experiment / f"trained_{seed}/policy.pt", map_location="cpu", weights_only=True
        )["policy"]
        for key, value in policy.state_dict().items():
            torch.testing.assert_close(value.cpu(), final[key], rtol=0, atol=0)
        captures[str(seed)] = episodes
    torch.save(captures, args.out / "old_distributions.pt")
    print(
        "CAPTURED "
        + json.dumps(
            dict(
                seeds=len(captures),
                transitions=sum(len(e["transitions"]) for es in captures.values() for e in es),
            )
        ),
        flush=True,
    )


def capacity(args):
    """An in-sample head-fit diagnostic, never a model-selection experiment."""
    manifest = json.loads((args.experiment / "manifest.json").read_text())
    parent = torch.load(manifest["parent"], map_location="cpu", weights_only=True)
    policy = GlobalGenerator(parent).to(args.device).eval()
    captures = torch.load(args.out / "old_distributions.pt", map_location="cpu", weights_only=True)
    feature = {}
    examples = []
    hook = policy.coordinate_head.register_forward_pre_hook(
        lambda module, values: feature.update(x=values[0].detach().cpu())
    )
    for seed, episodes in captures.items():
        for episode in episodes:
            if episode["benchmark"] in manifest["validation"]:
                raise ValueError("memorization probe must exclude validation designs")
            for item in episode["transitions"]:
                t = restore_transition(item["transition"])
                if t.details.get("kind") != "generated":
                    continue
                obs = t.observation.local
                moved = set(t.details["indices"])
                group = next(
                    int(obs.unit_group[i])
                    for i, unit in enumerate(obs.units)
                    if set(unit.tolist()) <= moved
                )
                selected = obs.unit_group == group
                with torch.no_grad():
                    policy(t.observation)
                examples.append(
                    dict(
                        x=feature["x"][selected].clone(),
                        target=t.raw[: len(obs.units)][selected].clone(),
                        item=item,
                        selected=selected,
                    )
                )
    hook.remove()
    head = deepcopy(policy.coordinate_head).cpu()
    optimizer = torch.optim.Adam(head.parameters(), lr=const.HIER_RL_GEN_PRETRAIN_LR)

    def mse():
        with torch.no_grad():
            return float(
                torch.stack([(head(e["x"]) - e["target"]).square().mean() for e in examples]).mean()
            )

    losses = [mse()]
    rng = np.random.default_rng(const.HIER_RL_SEED)
    for _ in range(const.HIER_RL_GEN_EPOCHS):
        for i in rng.permutation(len(examples)):
            e = examples[int(i)]
            optimizer.zero_grad(set_to_none=True)
            (head(e["x"]) - e["target"]).square().mean().backward()
            optimizer.step()
        losses.append(mse())
    with torch.no_grad():
        for e in examples:
            raw = e["item"]["mean"].clone()
            raw[: len(e["selected"])][e["selected"]] = head(e["x"])
            e["item"]["memorized_raw"] = raw
    torch.save(captures, args.out / "old_distributions.pt")
    torch.save(
        dict(
            head=head.state_dict(), examples=[dict(x=e["x"], target=e["target"]) for e in examples]
        ),
        args.out / "memorization.pt",
    )
    result = dict(
        examples=len(examples),
        coordinate_rows=sum(len(e["x"]) for e in examples),
        epochs=const.HIER_RL_GEN_EPOCHS,
        optimizer_updates=const.HIER_RL_GEN_EPOCHS * len(examples),
        initial_mse=losses[0],
        final_mse=losses[-1],
        loss=losses,
        purpose="In-sample capacity check on training-only successes, not a retained policy.",
    )
    write(args.out / "capacity.json", result)
    print("CAPACITY " + json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["traces", "updates", "capture", "capacity"])
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    configure_training()
    configure_scoring()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.phase == "traces":
        traces(args)
    elif args.phase == "updates":
        updates(args)
    elif args.phase == "capture":
        capture(args)
    else:
        capacity(args)


if __name__ == "__main__":
    main()
