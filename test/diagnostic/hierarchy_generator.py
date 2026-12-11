"""Hierarchy-local coordinate generation without a handwritten position catalog."""

from dataclasses import dataclass
import hashlib
import math
import time

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical, Normal

from placer.learning.hierarchy_data import Candidate, HierarchyBatch, mean_pool, pack, sample_field
from hierarchy_rl import PlacementEpisode, PlacementPolicy
from hierarchy_rl_learners import clipped_policy_loss, episode_context, generalized_advantage
from placer.learning.hierarchy_transformer import HierarchyTransformer
from utils import constants as const


@dataclass
class GeneratorObservation:
    batch: HierarchyBatch
    units: list
    members: torch.Tensor
    member_unit: torch.Tensor
    unit_group: torch.Tensor
    bounds: torch.Tensor
    spatial: torch.Tensor
    context: torch.Tensor
    legal: torch.Tensor
    version: int


def placement_observation(environment, field, rng, *, max_units=None, include_reentry=False):
    """Select complete unit windows, retaining every macro as encoder context."""
    env = environment
    canvas = np.array([env.benchmark.canvas_width, env.benchmark.canvas_height])
    sizes = env.benchmark.macro_sizes.numpy().astype(np.float64)
    regions = env.regions.copy()
    regions[:, :2] = np.maximum(regions[:, :2], sizes / 2)
    regions[:, 2:] = np.minimum(regions[:, 2:], canvas - sizes / 2)
    batch = pack(env.data["hierarchy"], env.benchmark, env.positions, regions, field, [])
    units, groups, bounds, spatial = [], [], [], []
    limit = const.HIER_RL_GEN_UNITS if max_units is None else max_units
    if limit < 1:
        raise ValueError("the generator needs a positive unit allowance")
    for key in sorted(env.units):
        eligible = []
        for unit in env.units[key]:
            lo = np.max(regions[unit, :2] - env.positions[unit], axis=0)
            hi = np.min(regions[unit, 2:] - env.positions[unit], axis=0)
            reachable = np.all(hi >= lo) and np.any(hi > lo)
            if reachable and (include_reentry or (np.all(lo <= 0) and np.all(hi >= 0))):
                eligible.append((unit, np.concatenate([lo, hi]) / np.tile(canvas, 2)))
        selected = np.sort(rng.choice(len(eligible), min(len(eligible), limit), replace=False))
        for index in selected:
            unit, bound = eligible[int(index)]
            units.append(torch.as_tensor(unit.copy(), dtype=torch.long))
            groups.append(int(batch.group[int(unit[0])]))
            bounds.append(bound)
            lo, hi = bound[:2] * canvas, bound[2:] * canvas
            axis = np.linspace(0.0, 1.0, const.HIER_RL_GEN_GRID)
            xx, yy = np.meshgrid(axis, axis)
            offsets = lo + np.column_stack([xx.ravel(), yy.ravel()]) * (hi - lo)
            heat = sample_field(field, env.positions[unit].mean(0) + offsets, canvas)
            spatial.append(np.log1p(np.maximum(heat, 0)))
    members = torch.cat(units) if units else torch.empty(0, dtype=torch.long)
    member_unit = torch.repeat_interleave(
        torch.arange(len(units)), torch.tensor([len(u) for u in units], dtype=torch.long)
    )
    group = torch.tensor(groups, dtype=torch.long)
    legal = torch.zeros(batch.num_groups + 1, dtype=torch.bool)
    legal[group] = True
    legal[-1] = True
    return GeneratorObservation(
        batch,
        units,
        members,
        member_unit,
        group,
        torch.as_tensor(np.array(bounds).reshape(-1, 4), dtype=torch.float64),
        torch.as_tensor(
            np.array(spatial).reshape(-1, const.HIER_RL_GEN_GRID**2), dtype=torch.float32
        ),
        episode_context(env.initial_score, env.current_score, env.best_score, env.version),
        legal,
        env.version,
    )


class HierarchyGenerator(PlacementPolicy):
    """Encode all components once and predict one continuous patch per component."""

    def __init__(self, state, stop_logit=-2.0):
        nn.Module.__init__(self)
        self.model = HierarchyTransformer()
        loaded = self.model.load_state_dict(state, strict=False)
        if loaded.unexpected_keys or any(
            not key.startswith(("move.", "head.")) for key in loaded.missing_keys
        ):
            raise ValueError("a complete compatible transformer encoder is required")
        self.stop_logit = nn.Parameter(torch.tensor(float(stop_logit)))
        self.template = None
        del self.model.move, self.model.head
        width = const.HIER_GNN_WIDTH
        grid = const.HIER_RL_GEN_GRID**2
        self.coordinate_head = nn.Sequential(
            nn.Linear(3 * width + 8 + grid, width), nn.GELU(), nn.Linear(width, 2)
        )
        self.group_head = nn.Sequential(
            nn.Linear(2 * width + 4 + grid, width), nn.GELU(), nn.Linear(width, 1)
        )
        self.value_head = nn.Sequential(
            nn.Linear(2 * width + 4 + grid, width), nn.GELU(), nn.Linear(width, 1)
        )
        for head in (self.coordinate_head, self.group_head, self.value_head):
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)
        self.log_std = nn.Parameter(torch.full((2,), math.log(const.HIER_RL_GEN_STD)))
        with torch.no_grad():
            self.stop_logit.fill_(float(stop_logit))

    def decode(self, observation, encoded):
        obs, device = observation, encoded.device
        context = obs.context.to(device)
        group = obs.unit_group.to(device)
        count = obs.batch.num_groups
        units = mean_pool(
            encoded[obs.members.to(device)], obs.member_unit.to(device), len(obs.units)
        )
        groups = mean_pool(encoded, obs.batch.group.to(device), count)
        patches = mean_pool(units, group, count)
        bounds = obs.bounds.to(device=device, dtype=encoded.dtype)
        spatial = obs.spatial.to(device)
        mean_spatial = mean_pool(spatial, group, count)
        means = self.coordinate_head(
            torch.cat(
                [
                    units,
                    groups[group],
                    patches[group],
                    bounds,
                    spatial,
                    context.expand(len(units), -1),
                ],
                dim=1,
            )
        )
        group_logits = self.group_head(
            torch.cat([groups, patches, mean_spatial, context.expand(count, -1)], dim=1)
        ).flatten()
        value_input = torch.cat(
            [
                encoded.mean(0),
                units.mean(0) if len(units) else encoded.new_zeros(encoded.shape[1]),
                spatial.mean(0) if len(units) else encoded.new_zeros(const.HIER_RL_GEN_GRID**2),
                context,
            ]
        )
        value = self.value_head(value_input).squeeze()
        logits = torch.cat([group_logits, self.stop_logit[None]])
        if (
            not torch.isfinite(means).all()
            or not torch.isfinite(logits).all()
            or not torch.isfinite(value)
        ):
            raise ValueError("nonfinite coordinate-policy output")
        distribution = Categorical(logits=logits.masked_fill(~obs.legal.to(device), -float("inf")))
        coordinates = Normal(means, self.log_std.clamp(-5.0, 0.0).exp().expand_as(means))
        return distribution, coordinates, value

    def forward(self, observation):
        return self.decode(observation, self.model.encode(self.bind(observation.batch)))

    def action_statistics(self, observation, group, raw, prediction=None):
        distribution, coordinates, value = (
            prediction if prediction is not None else self(observation)
        )
        device = value.device
        selected = observation.unit_group.to(device) == group
        axes = (observation.bounds[:, 2:] > observation.bounds[:, :2]).to(device)
        logp = distribution.log_prob(torch.tensor(group, device=device))
        if group != observation.batch.num_groups:
            raw = raw.to(device)
            if raw.shape != coordinates.loc[selected].shape or not torch.isfinite(raw).all():
                raise ValueError("a finite latent coordinate action is required")
            logp = (
                logp
                + Normal(coordinates.loc[selected], coordinates.scale[selected])
                .log_prob(raw)[axes[selected]]
                .sum()
            )
        per_unit = (coordinates.entropy() * axes).sum(1)
        per_group = value.new_zeros(observation.batch.num_groups).index_add_(
            0, observation.unit_group.to(device), per_unit
        )
        entropy = distribution.entropy() + (distribution.probs[:-1] * per_group).sum()
        return logp, entropy, value


def load_generator(checkpoint, device="cpu"):
    """Load a schema-4 policy without its original candidate-ranking checkpoint."""
    if checkpoint.get("schema") != 4 or not isinstance(checkpoint.get("policy"), dict):
        raise ValueError("a schema-4 coordinate-policy checkpoint is required")
    state = checkpoint["policy"]
    encoder = {
        key.removeprefix("model."): value
        for key, value in state.items()
        if key.startswith("model.")
    }
    policy = HierarchyGenerator(encoder, state["stop_logit"])
    policy.load_state_dict(state, strict=True)
    if not all(torch.isfinite(value).all() for value in policy.state_dict().values()):
        raise ValueError("nonfinite coordinate-policy weights")
    return policy.to(device)


class GeneratorEpisode(PlacementEpisode):
    def reset(self):
        super().reset()
        self.counts.update(
            generated=0, repair_trials=0, repaired=0, noops=0, decoded_groups=0, decoded_units=0
        )

    def observe(self, rng):
        from placer.local_search.cluster_tile_rearrange import _tail_view
        from placer.scoring.incremental import IncrementalScorer

        if self.done:
            raise ValueError("the placement episode has finished")
        synchronized = self.score(self.positions, "synchronization_scores")
        if abs(synchronized - self.current_score) > 1e-9:
            raise ValueError("generator scoring state changed unexpectedly")
        field = _tail_view(IncrementalScorer(self.plc, self.benchmark, self.positions))["field"]
        self.counts["field_rebuilds"] += 1
        self.latest = placement_observation(self, field, rng)
        self.counts["decoded_groups"] += int(self.latest.legal[:-1].sum())
        self.counts["decoded_units"] += len(self.latest.units)
        return self.latest

    def generated_candidate(self, observation, group, raw, scale=1.0):
        selected = np.flatnonzero(observation.unit_group.numpy() == group)
        raw = np.asarray(raw, dtype=np.float64)
        if raw.shape != (len(selected), 2) or not np.isfinite(raw).all() or not 0 <= scale <= 1:
            raise ValueError("invalid generated coordinate action")
        canvas = np.array([self.benchmark.canvas_width, self.benchmark.canvas_height])
        bound = observation.bounds.numpy()[selected]
        squashed = np.tanh(raw)
        delta = squashed * np.where(squashed >= 0, bound[:, 2:], -bound[:, :2]) * canvas
        indices = np.concatenate([observation.units[int(i)].numpy() for i in selected])
        offsets = np.concatenate(
            [
                np.repeat(delta[j : j + 1], len(observation.units[int(i)]), axis=0)
                for j, i in enumerate(selected)
            ]
        )
        order = np.argsort(indices, kind="stable")
        targets = (self.positions[indices] + scale * offsets).astype(np.float32).astype(np.float64)
        return Candidate(indices[order], targets[order], "generated", 0.0)

    def step(self, observation, group, raw):
        if self.done or observation is not self.latest or observation.version != self.version:
            raise ValueError("stale or finished generator observation")
        if not 0 <= group < len(observation.legal) or not observation.legal[group]:
            raise ValueError("the generated hierarchy is masked")
        before, best_before = self.current_score, self.best_score
        details = dict(
            before=before,
            best_before=best_before,
            indices=[],
            targets=[],
            raw=raw.tolist(),
            state_sha256=hashlib.sha256(self.positions.astype(np.float32).tobytes()).hexdigest(),
            repair_scale=1.0,
            repair_distance=0.0,
        )
        if group == observation.batch.num_groups:
            self.done = True
        else:
            fractions = const.HIER_RL_GEN_REPAIR
            if (
                not fractions
                or fractions[0] != 1
                or fractions[-1] != 0
                or tuple(sorted(fractions, reverse=True)) != fractions
                or any(not 0 <= f <= 1 for f in fractions)
            ):
                raise ValueError("repair must include the prediction and the original placement")
            original = self.generated_candidate(observation, group, raw.numpy())
            self.counts["generated"] += 1
            for scale in fractions:
                candidate = self.generated_candidate(observation, group, raw.numpy(), scale)
                self.counts["repair_trials"] += 1
                if self.is_legal(candidate):
                    break
            else:
                raise ValueError("the original placement cannot be restored legally")
            self.counts["repaired"] += scale != 1
            trial = self.positions.copy()
            trial[candidate.indices] = candidate.targets
            if np.array_equal(trial, self.positions):
                self.counts["noops"] += 1
            else:
                self.current_score = self.score(trial, "candidate_scores")
                self.positions = trial
                if self.current_score < self.best_score - 1e-6:
                    self.best_score, self.best = self.current_score, trial.copy()
            canvas = np.array([self.benchmark.canvas_width, self.benchmark.canvas_height])
            details.update(
                indices=candidate.indices.tolist(),
                targets=candidate.targets.tolist(),
                repair_scale=scale,
                repair_distance=float(
                    np.linalg.norm((candidate.targets - original.targets) / canvas, axis=1).mean()
                ),
            )
        self.version += 1
        details.update(after=self.current_score, best=self.best_score, stopped=self.done)
        return const.HIER_RL_REWARD_SCALE * (best_before - self.best_score), self.done, details


@dataclass
class GeneratedTransition:
    observation: GeneratorObservation
    action: int
    raw: torch.Tensor
    reward: float
    old_logp: float
    old_value: float
    details: dict


def generate_rollout(env, policy, rng, *, explore):
    started = time.perf_counter()
    env.reset()
    policy.clear_layout()
    policy.eval()
    history, phases = [], dict(observe_s=0.0, inference_s=0.0, repair_and_score_s=0.0)
    device = policy.stop_logit.device

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    try:
        for _ in range(const.HIER_RL_STEPS):
            tick = time.perf_counter()
            observation = env.observe(rng)
            phases["observe_s"] += time.perf_counter() - tick
            sync()
            tick = time.perf_counter()
            with torch.no_grad():
                prediction = policy(observation)
                distribution, coordinates, value = prediction
                probabilities = distribution.probs.cpu().numpy().astype(np.float64)
                probabilities /= probabilities.sum()
                action = (
                    int(rng.choice(len(probabilities), p=probabilities))
                    if explore
                    else int(distribution.logits.argmax())
                )
                selected = observation.unit_group.to(device) == action
                means, std = (
                    coordinates.loc[selected].cpu().numpy(),
                    coordinates.scale[selected].cpu().numpy(),
                )
                raw = torch.from_numpy(
                    (rng.normal(means, std) if explore else means).astype(np.float32)
                )
                logp, _, value = policy.action_statistics(observation, action, raw, prediction)
            sync()
            phases["inference_s"] += time.perf_counter() - tick
            tick = time.perf_counter()
            reward, done, details = env.step(observation, action, raw)
            phases["repair_and_score_s"] += time.perf_counter() - tick
            history.append(
                GeneratedTransition(
                    observation, action, raw, reward, float(logp), float(value), details
                )
            )
            if done:
                break
    finally:
        # Rewards already telescope retained-best gains; restoration adds no second bonus.
        env.finish()
    expected = const.HIER_RL_REWARD_SCALE * (env.initial_score - env.best_score)
    if abs(sum(t.reward for t in history) - expected) > 1e-7:
        raise ValueError("generated reward differs from retained placement gain")
    phases["total_s"] = time.perf_counter() - started
    return history, phases


def generator_ppo_update(policy, optimizer, history):
    if not history:
        raise ValueError("a generated episode is required")
    device = policy.stop_logit.device
    values = torch.tensor([t.old_value for t in history], device=device)
    advantages, targets = generalized_advantage(
        values.new_tensor([t.reward for t in history]),
        values,
        torch.tensor([i == len(history) - 1 for i in range(len(history))], device=device),
        const.HIER_RL_GAE_LAMBDA,
    )
    old_logp = values.new_tensor([t.old_logp for t in history])
    losses, kls = [], []
    policy.train()
    policy.clear_layout()
    for _ in range(const.HIER_RL_PPO_EPOCHS):
        optimizer.zero_grad(set_to_none=True)
        for i, transition in enumerate(history):
            logp, entropy, value = policy.action_statistics(
                transition.observation, transition.action, transition.raw
            )
            log_ratio = logp - old_logp[i]
            loss = (
                clipped_policy_loss(log_ratio, advantages[i], const.HIER_RL_PPO_CLIP)
                - const.HIER_RL_ENTROPY_WEIGHT * entropy
                + 0.5 * (value - targets[i]).square()
            ) / len(history)
            if not torch.isfinite(loss):
                raise ValueError("nonfinite continuous PPO loss")
            loss.backward()
            losses.append(float(loss.detach()))
            kls.append(float((log_ratio.exp() - 1 - log_ratio).detach()))
        nn.utils.clip_grad_norm_(
            policy.parameters(), const.HIER_RL_GRAD_NORM, error_if_nonfinite=True
        )
        optimizer.step()
    policy.clear_layout()
    return dict(
        loss=sum(losses) / const.HIER_RL_PPO_EPOCHS,
        approximate_kl=float(np.mean(kls)),
        advantage_mean=float(advantages.mean()),
    )
