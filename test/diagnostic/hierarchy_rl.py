"""Offline policy-gradient fine-tuning through legal placement rollouts."""

from dataclasses import dataclass
import hashlib

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from placer.learning.hierarchy_data import HierarchyBatch, pack, partition_keys, propose
from placer.learning.hierarchy_transformer import HierarchyTransformer
from placer.shared.geometry import hard_api_legal
from utils import constants as const


def api_candidate_legal(positions, benchmark, moved_hard):
    """On a legal source, only pairs incident to moved hard macros can change."""
    from macro_place.utils import validate_placement

    api = torch.from_numpy(positions).float()
    valid, _ = validate_placement(api, benchmark, check_overlaps=False)
    if not valid or not len(moved_hard):
        return valid
    return hard_api_legal(
        api[: benchmark.num_hard_macros].numpy(),
        benchmark.macro_sizes[: benchmark.num_hard_macros].numpy(),
        (benchmark.canvas_width, benchmark.canvas_height),
        moved_hard,
    )


def select_menu(candidates, rng, required=None):
    """Keep the existing menu rule, optionally reserving a training recovery move."""
    k = min(const.HIER_RL_ACTIONS, len(candidates))
    if k < 0 or (required is not None and k == 0):
        raise ValueError("a nonnegative action allowance is required")
    ranked = np.argsort([c.heuristic for c in candidates], kind="stable")
    preferred = ranked[: k // 2]
    remaining = np.setdiff1d(np.arange(len(candidates)), preferred)
    random = rng.choice(remaining, size=k - len(preferred), replace=False)
    selected = np.sort(np.concatenate([preferred, random]))
    if required is not None:
        # Float32 translation and its inverse can differ by a couple of ulps.
        tolerance = 2 * np.spacing(np.abs(required.targets).astype(np.float32)).astype(float)
        matches = [
            i
            for i, c in enumerate(candidates)
            if np.array_equal(c.indices, required.indices)
            and np.all(np.abs(c.targets - required.targets) <= tolerance)
        ]
        if not matches:
            raise ValueError("the proposal catalog has no recovery move")
        index = min(matches, key=lambda i: np.abs(candidates[i].targets - required.targets).max())
        if index not in selected:
            selected[-1] = index
            selected.sort()
    return selected


@dataclass
class Observation:
    batch: HierarchyBatch
    candidates: list
    legal: torch.Tensor
    version: int


@dataclass
class Transition:
    batch: HierarchyBatch
    legal: torch.Tensor
    action: int
    reward: float
    details: dict


class PlacementPolicy(nn.Module):
    """Keep the pretrained transformer and add an explicit stop action."""

    def __init__(self, state, node_features=16):
        super().__init__()
        self.model = HierarchyTransformer(node_features)
        self.model.load_state_dict(state, strict=True)
        self.stop_logit = nn.Parameter(torch.tensor(float(const.HIER_RL_STOP_LOGIT)))
        self.template = None

    def clear_layout(self):
        self.model._layouts.clear()
        self.template = None

    def bind(self, batch):
        incoming = batch.to(self.stop_logit.device)
        if self.template is None:
            self.template = incoming
        else:
            if self.template.num_groups != incoming.num_groups or any(
                not torch.equal(getattr(self.template, name), getattr(incoming, name))
                for name in ("group", "edge_index", "edge_weight")
            ):
                raise ValueError("reset the policy layout when hierarchy topology changes")
            for name in (
                "x",
                "candidate_group",
                "move_index",
                "move_candidate",
                "move_attr",
                "candidate_attr",
            ):
                setattr(self.template, name, getattr(incoming, name))
        return self.template

    def forward(self, batch, legal):
        logits = torch.cat([self.model(self.bind(batch)), self.stop_logit[None]])
        legal = legal.to(logits.device)
        if legal.shape != logits.shape or legal.dtype != torch.bool or not legal[-1]:
            raise ValueError("a legal mask with an always-available stop action is required")
        if not torch.isfinite(logits).all():
            raise ValueError("nonfinite placement-policy logits")
        return Categorical(logits=logits.masked_fill(~legal, float("-inf")))


class PlacementEpisode:
    """Explore legal moves in private scoring state and return only the best placement."""

    def __init__(self, inputs, name):
        from replay_cluster_tiles import contract_for, load
        from run_hierarchy_gnn import read_snapshot, snapshot_positions
        from placer.local_search.cluster_tile_rearrange import _leaf_units

        self.name = name
        self.data = read_snapshot(inputs / f"{name}_final.pkl", final=True)
        self.benchmark, self.plc = load(name)
        _, self.initial = snapshot_positions(self.data, self.benchmark)
        self.n = self.benchmark.num_hard_macros
        self.allowed = contract_for(self.data, self.benchmark)
        self.regions = np.vstack([self.data["hard_region"], self.data["region"]])
        self.fixed = self.benchmark.macro_fixed.numpy()
        self.units = _leaf_units(self.data["hierarchy"], ~self.fixed, self.n, min_units=1)
        self.unit_for = {
            int(index): set(map(int, unit))
            for units in self.units.values()
            for unit in units
            for index in unit
        }
        self.groups = partition_keys(self.data["hierarchy"], len(self.initial), self.n)
        sizes = self.benchmark.macro_sizes.numpy().astype(np.float64)
        self.hw, self.hh = sizes[: self.n, 0] / 2, sizes[: self.n, 1] / 2

    def score(self, positions, category):
        from placer.scoring.exact import _exact_proxy

        # Each private transaction starts fresh; the production rollback-cache defect remains open.
        self.plc._last_pos_cache = None
        value = float(_exact_proxy(torch.from_numpy(positions), self.benchmark, self.plc))
        self.counts[category] += 1
        if not np.isfinite(value):
            raise ValueError("nonfinite exact placement reward")
        return value

    def reset(self):
        from macro_place.utils import validate_placement

        self.positions = self.initial.copy()
        self.counts = dict(
            baseline_scores=0,
            synchronization_scores=0,
            candidate_scores=0,
            restore_scores=0,
            field_rebuilds=0,
            proposed=0,
            gated=0,
        )
        valid, issues = validate_placement(torch.from_numpy(self.positions).float(), self.benchmark)
        if not valid or not self.allowed(self.positions[: self.n], self.positions[self.n :]):
            raise ValueError(f"{self.name}: invalid rollout baseline: {issues}")
        self.current_score = self.initial_score = self.score(self.positions, "baseline_scores")
        self.best_score, self.best = self.current_score, self.positions.copy()
        self.version, self.done, self.latest = 0, False, None

    def is_legal(self, candidate, *, within_group=True):
        from placer.local_search.subcluster_relocation import (
            _hard_group_is_legal,
            _hard_state_is_legal,
        )

        indices, targets = candidate.indices, candidate.targets
        if (
            not len(indices)
            or not np.issubdtype(indices.dtype, np.integer)
            or len(np.unique(indices)) != len(indices)
            or np.any(indices < 0)
            or np.any(indices >= len(self.positions))
            or np.shape(targets) != (len(indices), 2)
            or not np.isfinite(targets).all()
            or not np.array_equal(targets, targets.astype(np.float32).astype(np.float64))
        ):
            return False
        moved = set(map(int, indices))
        if any(i not in self.unit_for or not self.unit_for[i] <= moved for i in moved):
            return False
        if within_group and len({self.groups[i] for i in moved}) != 1:
            return False
        if not np.all(
            (targets >= self.regions[indices, :2]) & (targets <= self.regions[indices, 2:])
        ):
            return False
        trial = self.positions.copy()
        trial[indices] = targets
        hard = indices[indices < self.n]
        valid = api_candidate_legal(trial, self.benchmark, hard)
        return (
            valid
            and np.array_equal(trial[self.fixed], self.initial[self.fixed])
            and _hard_group_is_legal(trial[: self.n], hard, trial[hard], self.hw, self.hh)
            and _hard_state_is_legal(trial[hard], self.hw[hard], self.hh[hard])
            and self.allowed(trial[: self.n], trial[self.n :])
        )

    def observe(self, rng, *, required=None):
        from placer.local_search.cluster_tile_rearrange import _tail_view
        from placer.scoring.incremental import IncrementalScorer

        if self.done:
            raise ValueError("the placement episode has finished")
        synchronized = self.score(self.positions, "synchronization_scores")
        if abs(synchronized - self.current_score) > 1e-9:
            raise ValueError("rollout scoring state changed unexpectedly")
        field = _tail_view(IncrementalScorer(self.plc, self.benchmark, self.positions))["field"]
        self.counts["field_rebuilds"] += 1
        candidates, self.regions = propose(
            self.data["hierarchy"], self.benchmark, self.positions, self.regions, field, self.units
        )
        self.counts["proposed"] += len(candidates)
        selected = select_menu(candidates, rng, required)
        candidates = [candidates[int(i)] for i in selected]
        legal = torch.tensor([self.is_legal(c) for c in candidates] + [True], dtype=torch.bool)
        self.counts["gated"] += len(candidates)
        batch = pack(
            self.data["hierarchy"], self.benchmark, self.positions, self.regions, field, candidates
        )
        self.latest = Observation(batch, candidates, legal, self.version)
        return self.latest

    def step(self, observation, action):
        if self.done or observation is not self.latest or observation.version != self.version:
            raise ValueError("stale or finished placement observation")
        if not 0 <= action < len(observation.legal) or not observation.legal[action]:
            raise ValueError("the placement action is masked")
        before = self.current_score
        details = dict(
            before=before,
            indices=[],
            targets=[],
            state_sha256=hashlib.sha256(self.positions.astype(np.float32).tobytes()).hexdigest(),
        )
        if action == len(observation.candidates):
            self.done = True
        else:
            candidate = observation.candidates[action]
            if not self.is_legal(candidate):
                raise ValueError("the placement action no longer passes its gates")
            trial = self.positions.copy()
            trial[candidate.indices] = candidate.targets
            self.current_score = self.score(trial, "candidate_scores")
            self.positions = trial
            if self.current_score < self.best_score - 1e-6:
                self.best_score, self.best = self.current_score, trial.copy()
            details.update(indices=candidate.indices.tolist(), targets=candidate.targets.tolist())
        self.version += 1
        details.update(after=self.current_score, best=self.best_score, stopped=self.done)
        return const.HIER_RL_REWARD_SCALE * (before - self.current_score), self.done, details

    def finish(self):
        bonus = const.HIER_RL_REWARD_SCALE * (self.current_score - self.best_score)
        self.positions = self.best.copy()
        restored = self.score(self.positions, "restore_scores")
        if abs(restored - self.best_score) > 1e-9:
            raise ValueError("best-state restore changed the exact proxy")
        self.current_score, self.done = restored, True
        return bonus


def returns_to_go(rewards):
    result, total = [], 0.0
    for reward in reversed(rewards):
        total += float(reward)
        if not np.isfinite(total):
            raise ValueError("nonfinite reinforcement return")
        result.append(total)
    return list(reversed(result))


def rollout(environment, policy, rng, *, explore):
    """Collect an on-policy trajectory; legal temporary regressions stay private."""
    if const.HIER_RL_STEPS < 1:
        raise ValueError("a rollout needs at least one decision")
    environment.reset()
    if policy is not None:
        policy.clear_layout()
        policy.eval()
    history = []
    try:
        for _ in range(const.HIER_RL_STEPS):
            observation = environment.observe(rng)
            if policy is None:
                valid = np.flatnonzero(observation.legal[:-1].numpy())
                action = (
                    min(valid, key=lambda i: observation.candidates[i].heuristic)
                    if len(valid)
                    else len(observation.candidates)
                )
                action = int(action)
            else:
                with torch.no_grad():
                    distribution = policy(observation.batch, observation.legal)
                    if explore:
                        probabilities = distribution.probs.cpu().numpy().astype(np.float64)
                        probabilities /= probabilities.sum()
                        action = int(rng.choice(len(probabilities), p=probabilities))
                    else:
                        action = int(distribution.logits.argmax())
            reward, done, details = environment.step(observation, action)
            if isinstance(environment, PlacementEpisode):
                details["catalog"] = [
                    dict(
                        indices=c.indices.tolist(),
                        targets=c.targets.tolist(),
                        kind=c.kind,
                        heuristic=c.heuristic,
                    )
                    for c in observation.candidates
                ]
            history.append(
                Transition(observation.batch, observation.legal, action, reward, details)
            )
            if done:
                break
    finally:
        bonus = environment.finish()
        if history:
            history[-1].reward += bonus
    expected = const.HIER_RL_REWARD_SCALE * (environment.initial_score - environment.best_score)
    if abs(sum(t.reward for t in history) - expected) > 1e-7:
        raise ValueError("episode reward does not match the retained best proxy")
    return history


def reinforce_update(policy, optimizer, history, baseline):
    """Center retained episode gain using the prior-episode baseline."""
    if not history:
        return 0.0
    # Full return cancels the known state offset in returns-to-go after best-state restore.
    advantage = returns_to_go([t.reward for t in history])[0] - baseline
    if not np.isfinite(advantage):
        raise ValueError("nonfinite policy advantage")
    policy.clear_layout()
    policy.train()
    optimizer.zero_grad(set_to_none=True)
    total = 0.0
    for transition in history:
        distribution = policy(transition.batch, transition.legal)
        action = torch.tensor(transition.action, device=distribution.logits.device)
        loss = -advantage * distribution.log_prob(action)
        loss -= const.HIER_RL_ENTROPY_WEIGHT * distribution.entropy()
        if not torch.isfinite(loss):
            raise ValueError("nonfinite policy-gradient loss")
        loss.backward()
        total += float(loss.detach())
    nn.utils.clip_grad_norm_(policy.parameters(), const.HIER_RL_GRAD_NORM, error_if_nonfinite=True)
    optimizer.step()
    policy.clear_layout()
    return total
