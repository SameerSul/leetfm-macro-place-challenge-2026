"""Bounded learned replay of the phase-closed offline refinements."""

import numpy as np
import torch

from hierarchy_atomic import AtomicPolicy, Queries
from hierarchy_geometry_mask import hard_geometry_mask
from hierarchy_refinement import combined_refill
from hierarchy_stream import select_streamed
from utils import constants as const


class OwnerPool:
    def __init__(self, env, obs, attempted):
        self.env, self.obs = env, obs
        self.blocked = set(env.tested) | attempted
        # At most one baseline budget is excluded after the full scored scan.
        self.limit = 2 * const.HIER_RL_FIX_PROPOSALS
        self.rows = {}
        self.scanned = self.checked = self.peak_rows = 0

    def collect(self, module, args, output):
        obs, queries, _ = args
        assert obs is self.obs
        index = queries.index.cpu().numpy()
        scores = output["priority"].detach().cpu().numpy()
        points = output["point"].detach().double().cpu().numpy()
        if not np.isfinite(scores).all() or not np.isfinite(points).all():
            raise ValueError("finite streamed scores and points are required")
        self.scanned += len(index)
        cutoff = (
            max(self.rows.values(), key=lambda row: row[0])[0]
            if len(self.rows) == self.limit
            else None
        )
        candidates = []
        for i in np.flatnonzero(index[:, 4] == 1):
            query = tuple(map(int, index[i]))
            if query in self.blocked or query in self.rows:
                continue
            key = (-float(scores[i]), *query)
            if cutoff is None or key < cutoff:
                candidates.append((int(i), key, query))
        if not candidates:
            return
        selected = np.array([row[0] for row in candidates], dtype=np.int64)
        feasible = hard_geometry_mask(self.env, obs, queries.subset(selected), points[selected])
        self.checked += len(selected)
        self.peak_rows = max(self.peak_rows, len(self.rows) + len(selected))
        for (i, key, query), valid in zip(candidates, feasible):
            if valid:
                self.rows[query] = (key, index[i].copy(), float(scores[i]), points[i].copy())
        self.rows = dict(sorted(self.rows.items(), key=lambda item: item[1][0])[: self.limit])
        assert len(self.rows) <= self.limit

    def remaining(self):
        return [row for key, row in self.rows.items() if key not in self.env.tested]


def select_refined_streamed(env, obs, policy, encoded, rng, attempted, phase_closed):
    if type(policy) is AtomicPolicy:
        raise TypeError(
            "use the endpoint wrapper so every scored chunk reaches the owner collector"
        )
    owners = OwnerPool(env, obs, attempted)
    hook = policy.register_forward_hook(owners.collect)
    try:
        queries, points, stats = select_streamed(policy, obs, encoded, rng, env.tested)
    finally:
        hook.remove()
    count = len(queries.index)
    extra = owners.remaining()
    values = np.zeros(count, dtype=np.float64)
    if extra:
        queries = Queries(
            torch.cat([queries.index, torch.tensor(np.array([row[1] for row in extra]))])
        )
        points = np.vstack([points, np.array([row[3] for row in extra])])
        values = np.r_[values, [row[2] for row in extra]]
    selected, proposals, refined = combined_refill(
        env,
        obs,
        policy,
        encoded,
        queries,
        values,
        points,
        np.arange(count),
        rng,
        attempted,
        phase_closed,
        learned=True,
    )
    stats.update(
        refinement=refined,
        owner_rows_scanned=owners.scanned,
        owner_geometry_rows=owners.checked,
        owner_peak_scratch_rows=owners.peak_rows,
        owner_retained_rows=len(owners.rows),
        combined_pool_rows=len(queries.index),
    )
    assert len(queries.index) <= 3 * const.HIER_RL_FIX_PROPOSALS
    assert len(selected) + len(proposals) == count
    return queries.subset(selected), points[selected].copy(), proposals, stats


def refined_streamed_rollout(env, policy, rng):
    # shortcut: learned frozen replay only; uniform and exploratory fitting keep the checked materialized path.
    env.reset()
    policy.clear_layout()
    policy.eval()
    attempted, history, work = set(), [], []
    phase_closed = False
    env.counts.update(
        refinement_unusable_slots=0,
        ownership_refills=0,
        refinement_components=0,
        ownership_auxiliary_max=0,
    )
    try:
        for _ in range(const.HIER_RL_STEPS):
            obs = env.observe()
            if not len(obs.local.units):
                break
            with torch.no_grad():
                encoded = policy.encode(obs)
            queries, points, proposals, stats = select_refined_streamed(
                env, obs, policy, encoded, rng, attempted, phase_closed
            )
            env.counts["refinement_unusable_slots"] += stats["refinement"]["unusable_slots"]
            env.counts["ownership_refills"] += stats["refinement"]["owners"]
            env.counts["refinement_components"] += stats["refinement"]["components"]
            env.counts["ownership_auxiliary_max"] = max(
                env.counts["ownership_auxiliary_max"], len(attempted)
            )
            transition = env.step(obs, queries, points, extra_proposals=proposals)
            history.append(transition)
            work.append(stats)
            phase_closed |= transition.details.get("kind") == "swap_component" or bool(
                transition.details.get("assignments")
            )
            if transition.details["indices"]:
                attempted.clear()
            if transition.details.get("assignments"):
                policy.clear_layout()
            if env.done:
                break
    finally:
        env.finish()
    return history, work
