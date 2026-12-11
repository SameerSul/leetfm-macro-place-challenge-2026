"""Offline ownership refill over the existing grid, independent of midpoint nomination."""

import numpy as np
import torch

import hierarchy_endpoint_replay as replay
from hierarchy_atomic import AtomicPolicy, Queries, score_queries
from hierarchy_refinement import combined_refill, usable_queries
from hierarchy_refinement_stream import OwnerPool
from hierarchy_stream import select_streamed
from utils import constants as const


def owner_mode_masks(index):
    """Inherit eligible families from the canonical pool; retain their observed grid modes."""
    modes = {}
    for source, partner, destination, mode, ownership in index.tolist():
        if partner >= 0 or ownership != 1:
            continue
        if (
            partner != -1
            or source < 0
            or destination < 0
            or not 0 <= mode < const.HIER_RL_GEN_GRID**2
        ):
            raise ValueError("eligible ownership relocation rows require valid grid modes")
        family = source, destination
        modes[family] = modes.get(family, 0) | (1 << mode)
    return modes


def missing_owner_queries(modes):
    """Yield each missing mode once, in source/destination/mode order."""
    rows = []
    limit = const.HIER_RL_FIX_QUERY_CHUNK
    if limit < 1:
        raise ValueError("positive query chunks are required")
    for source, destination in sorted(modes):
        mask = modes[source, destination]
        for mode in range(const.HIER_RL_GEN_GRID**2):
            if mask & (1 << mode):
                continue
            rows.append([source, -1, destination, mode, 1])
            if len(rows) == limit:
                yield Queries(torch.tensor(rows, dtype=torch.long))
                rows = []
    if rows:
        yield Queries(torch.tensor(rows, dtype=torch.long))


def augment_owner_modes(obs, policy, encoded, queries, scores, points):
    if queries.point is not None:
        raise ValueError("native decoded queries are required")
    indices, values, positions = [queries.index], [scores], [points]
    for extra in missing_owner_queries(owner_mode_masks(queries.index)):
        value, point = score_queries(policy, obs, extra, encoded)
        indices.append(extra.index)
        values.append(value)
        positions.append(point)
    if len(indices) == 1:
        return queries, scores, points
    return Queries(torch.cat(indices)), np.concatenate(values), np.vstack(positions)


def select_owner_materialized(env, obs, policy, encoded, rng, attempted, phase_closed, *, learned):
    queries = replay.action_pool(obs)
    scores, points = score_queries(policy, obs, queries, encoded)
    queries, scores, extra = replay.refine_destinations(policy, obs, queries, scores, encoded)
    if extra is not None:
        points = np.vstack([points, extra])
    chosen = replay.choose_queries(obs, queries, scores, rng, env.tested, learned=learned)
    original_count = len(queries.index)
    if not usable_queries(env, obs, queries.subset(chosen), points[chosen]).all():
        queries, scores, points = augment_owner_modes(obs, policy, encoded, queries, scores, points)
    selected, proposals, refined = combined_refill(
        env,
        obs,
        policy,
        encoded,
        queries,
        scores,
        points,
        chosen,
        rng,
        attempted,
        phase_closed,
        learned=learned,
    )
    return (
        queries.subset(selected),
        points[selected].copy(),
        proposals,
        dict(
            refinement=refined,
            owner_extra_mode_rows=len(queries.index) - original_count,
            combined_pool_rows=len(queries.index),
        ),
    )


def select_owner_streamed(env, obs, policy, encoded, rng, attempted, phase_closed):
    if type(policy) is AtomicPolicy:
        raise TypeError("the endpoint wrapper is required for owner collection")
    owners = OwnerPool(env, obs, attempted)
    modes = {}

    def collect(module, args, output):
        owners.collect(module, args, output)
        for family, mask in owner_mode_masks(args[1].index).items():
            modes[family] = modes.get(family, 0) | mask

    extra_rows = 0
    hook = policy.register_forward_hook(collect)
    try:
        queries, points, stats = select_streamed(policy, obs, encoded, rng, env.tested)
        if not usable_queries(env, obs, queries, points).all():
            for extra in missing_owner_queries(modes):
                score_queries(policy, obs, extra, encoded)
                extra_rows += len(extra.index)
    finally:
        hook.remove()
    count = len(queries.index)
    extra = owners.remaining()
    # Only retained owner scores can affect refill; other primary rows stay outside its top budget.
    values = np.full(count, -np.finfo(np.float64).max)
    for i, query in enumerate(queries.index.tolist()):
        row = owners.rows.get(tuple(query))
        if row is not None:
            values[i] = row[2]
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
        owner_extra_mode_rows=extra_rows,
        owner_families=len(modes),
        owner_rows_scanned=owners.scanned,
        owner_geometry_rows=owners.checked,
        owner_peak_scratch_rows=owners.peak_rows,
        owner_retained_rows=len(owners.rows),
        combined_pool_rows=len(queries.index),
    )
    assert len(queries.index) <= 3 * const.HIER_RL_FIX_PROPOSALS
    assert len(selected) + len(proposals) == count
    return queries.subset(selected), points[selected].copy(), proposals, stats


def _rollout(env, policy, rng, selector):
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
            queries, points, proposals, stats = selector(
                env, obs, policy, encoded, rng, attempted, phase_closed
            )
            assert len(queries.index) + len(proposals) <= const.HIER_RL_FIX_PROPOSALS
            assert len(attempted) <= const.HIER_RL_STEPS * const.HIER_RL_FIX_PROPOSALS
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
    policy.owner_mode_work = work
    return history, work


def full_owner_rollout(env, policy, rng, *, learned=True, explore=False):
    if explore:
        raise ValueError("full-owner replay is frozen; exploratory fitting uses its own runner")

    def select(*args):
        return select_owner_materialized(*args, learned=learned)

    return _rollout(env, policy, rng, select)[0]


def full_owner_streamed_rollout(env, policy, rng):
    return _rollout(env, policy, rng, select_owner_streamed)
