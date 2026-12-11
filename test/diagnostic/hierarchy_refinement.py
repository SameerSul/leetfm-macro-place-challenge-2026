"""Combine bounded owner queries and complete-unit components in unusable slots."""

from copy import deepcopy
import numpy as np
import torch
from hierarchy_atomic import Queries, score_queries
from hierarchy_geometry_mask import hard_geometry_mask, selection_geometry_mask
from hierarchy_global import Proposal
from placer.learning.hierarchy_data import Candidate
from utils import constants as const


def usable_queries(env, obs, queries, points):
    usable = selection_geometry_mask(env, obs, queries, points)
    groups = obs.local.unit_group.numpy()
    for row in np.flatnonzero(usable):
        query = queries.index[row].numpy()
        if query[1] < 0 and (not query[4]) and (query[2] == groups[query[0]]):
            continue
        usable[row] = env.proposal_legal(env.proposal(obs, query, points[row]))
    return usable


def _owner_refill(env, obs, queries, scores, points, chosen, rng, attempted, *, learned):
    valid = usable_queries(env, obs, queries.subset(chosen), points[chosen])
    holes = np.flatnonzero(~valid)
    if not len(holes):
        return (chosen, dict(unusable_slots=0, replacements=0, geometry_checked=0))
    index = queries.index.numpy()
    available = np.array(
        [
            i
            for i in np.flatnonzero(index[:, 4] == 1)
            if tuple(index[i]) not in env.tested and tuple(index[i]) not in attempted
        ],
        dtype=np.int64,
    )
    rows = index[available]
    order = (
        available[
            np.lexsort(
                (rows[:, 4], rows[:, 3], rows[:, 2], rows[:, 1], rows[:, 0], -scores[available])
            )
        ]
        if learned
        else deepcopy(rng).permutation(available)
    )
    extras, checked = ([], 0)
    for start in range(0, len(order), const.HIER_RL_FIX_QUERY_CHUNK):
        batch = order[start : start + const.HIER_RL_FIX_QUERY_CHUNK]
        feasible = hard_geometry_mask(env, obs, queries.subset(batch), points[batch])
        checked += len(batch)
        for row in batch[feasible]:
            key = tuple(index[row])
            if key in attempted:
                continue
            extras.append(int(row))
            attempted.add(key)
            if len(extras) == len(holes):
                break
        if len(extras) == len(holes):
            break
    kept = np.ones(len(chosen), dtype=bool)
    kept[holes[: len(extras)]] = False
    result = np.r_[chosen[kept], extras].astype(np.int64)
    assert len(result) == len(chosen) and set(chosen[valid]) <= set(result)
    return (
        result,
        dict(unusable_slots=len(holes), replacements=len(extras), geometry_checked=checked),
    )


def _component_refill(env, obs, policy, encoded, queries, points, chosen, rng, *, learned):
    valid = usable_queries(env, obs, queries.subset(chosen), points[chosen])
    holes = np.flatnonzero(~valid)
    stats = dict(
        unusable_slots=len(holes), component_candidates=0, replacements=0, roundtrip_rejected=0
    )
    if not len(holes):
        return (chosen, [], stats)
    proposals, component_queries, component_points = ([], [], [])
    seen = set()
    canvas = np.array([env.benchmark.canvas_width, env.benchmark.canvas_height])
    for row in chosen:
        query = queries.index[row].numpy()
        if query[1] < 0 or query[4]:
            continue
        joint = env.proposal(obs, query, points[row]).candidate
        for unit, other in [(int(query[0]), int(query[1])), (int(query[1]), int(query[0]))]:
            members = obs.local.units[unit].numpy()
            mask = np.isin(joint.indices, members)
            assert set(joint.indices[mask]) == set(members)
            candidate = Candidate(joint.indices[mask], joint.targets[mask], "swap_component", 0.0)
            if not np.all(
                (candidate.targets >= env.regions[candidate.indices, :2])
                & (candidate.targets <= env.regions[candidate.indices, 2:])
            ):
                continue
            key = (tuple(candidate.indices), candidate.targets.tobytes())
            if key in seen or np.array_equal(env.positions[candidate.indices], candidate.targets):
                continue
            point = env.positions[obs.local.units[other].numpy()].mean(0) / canvas
            component_query = [
                unit,
                -1,
                int(obs.local.unit_group[unit]),
                const.HIER_RL_GEN_GRID**2 // 2,
                0,
            ]
            decoded = env.proposal(obs, component_query, point).candidate
            if not np.array_equal(decoded.indices, candidate.indices) or not np.array_equal(
                decoded.targets, candidate.targets
            ):
                stats["roundtrip_rejected"] += 1
                continue
            seen.add(key)
            proposals.append(Proposal(candidate, {}, {}))
            component_queries.append(component_query)
            component_points.append(point)
    if not proposals:
        return (chosen, [], stats)
    explicit = Queries(
        torch.tensor(component_queries, dtype=torch.long),
        torch.tensor(np.array(component_points), dtype=torch.float64),
    )
    scores, actual_points = score_queries(policy, obs, explicit, encoded)
    np.testing.assert_array_equal(actual_points, component_points)
    scores = np.asarray(
        policy.endpoint(explicit.index, torch.tensor(actual_points, dtype=torch.float64))
    ).sum(axis=1)
    assert scores.shape == (len(proposals),) and np.isfinite(scores).all()
    feasible = np.flatnonzero(hard_geometry_mask(env, obs, explicit, actual_points))
    order = (
        feasible[np.argsort(-scores[feasible], kind="stable")]
        if learned
        else deepcopy(rng).permutation(feasible)
    )
    extras = [proposals[int(i)] for i in order[: len(holes)]]
    retained = np.ones(len(chosen), dtype=bool)
    retained[holes[: len(extras)]] = False
    selected = chosen[retained]
    assert len(selected) + len(extras) == len(chosen)
    assert set(chosen[valid]) <= set(selected)
    assert len(proposals) <= 2 * len(chosen) <= 2 * const.HIER_RL_FIX_PROPOSALS
    stats.update(component_candidates=len(proposals), replacements=len(extras))
    return (selected, extras, stats)


def combined_refill(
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
    component_used,
    *,
    learned,
):
    usable = usable_queries(env, obs, queries.subset(chosen), points[chosen])
    holes = np.flatnonzero(~usable)
    if not len(holes):
        return (chosen, [], dict(unusable_slots=0, owners=0, components=0))
    owner_rows, owner_stats = _owner_refill(
        env,
        obs,
        queries,
        scores=scores,
        points=points,
        chosen=chosen,
        rng=rng,
        attempted=set(attempted),
        learned=learned,
    )
    count = owner_stats["replacements"]
    owner_rows = owner_rows[-count:].tolist() if count else []
    components = []
    if not component_used:
        _, components, _ = _component_refill(
            env, obs, policy, encoded, queries, points, chosen, rng, learned=learned
        )
    selected_owners, selected_components = ([], [])
    owner_iter, component_iter = (iter(owner_rows), iter(components))
    while len(selected_owners) + len(selected_components) < len(holes):
        added = False
        for stream, selected in [
            (component_iter, selected_components),
            (owner_iter, selected_owners),
        ]:
            item = next(stream, None)
            if item is None:
                continue
            selected.append(item)
            added = True
            if len(selected_owners) + len(selected_components) == len(holes):
                break
        if not added:
            break
    keep = np.ones(len(chosen), dtype=bool)
    keep[holes[: len(selected_owners) + len(selected_components)]] = False
    selected = np.r_[chosen[keep], selected_owners].astype(np.int64)
    attempted.update((tuple(queries.index[i].numpy()) for i in selected_owners))
    assert set(chosen[usable]) <= set(selected)
    assert len(selected) + len(selected_components) == len(chosen)
    return (
        selected,
        selected_components,
        dict(
            unusable_slots=len(holes),
            owners=len(selected_owners),
            components=len(selected_components),
        ),
    )
