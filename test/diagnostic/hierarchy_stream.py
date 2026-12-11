"""Offline bounded-memory equivalent of the learned atomic query selector."""

from itertools import chain

import numpy as np
import torch
from torch.nn import functional as F

from hierarchy_atomic import AtomicPolicy, Queries, query_boxes, score_queries
from utils import constants as const


def chunks(parts):
    limit = const.HIER_RL_FIX_QUERY_CHUNK
    if limit < 1:
        raise ValueError("a positive query chunk size is required")
    pending, count = [], 0
    for rows in parts:
        for start in range(0, len(rows), limit):
            piece = rows[start : start + limit]
            while len(piece):
                take = min(limit - count, len(piece))
                pending.append(piece[:take])
                piece = piece[take:]
                count += take
                if count == limit:
                    yield np.concatenate(pending)
                    pending, count = [], 0
    if pending:
        yield np.concatenate(pending)


def base_rows(obs):
    n, grid = len(obs.local.units), const.HIER_RL_GEN_GRID
    groups, token = obs.local.unit_group.numpy(), obs.unit_token.numpy()
    centers, boxes = obs.centers.numpy(), obs.boxes.numpy()
    weights, transfer = obs.weights.numpy(), obs.transfer.numpy()
    for start in range(0, n, max(1, const.HIER_RL_FIX_QUERY_CHUNK // grid**2)):
        source = np.repeat(
            np.arange(start, min(n, start + max(1, const.HIER_RL_FIX_QUERY_CHUNK // grid**2))),
            grid**2,
        )
        yield np.column_stack(
            [
                source,
                np.full(len(source), -1),
                groups[source],
                np.tile(np.arange(grid**2), len(source) // grid**2),
                np.zeros(len(source), int),
            ]
        )
    for ownership in (False, True):
        for source in range(n):
            partner = np.arange(source + 1, n)
            same = groups[source] == groups[partner]
            connected = weights[token[source], token[partner]] > 0
            if ownership:
                good = (
                    (~same)
                    & connected
                    & transfer[source, groups[partner]]
                    & transfer[partner, groups[source]]
                )
            else:
                fit = np.all(
                    (centers[partner] >= boxes[source, :2])
                    & (centers[partner] <= boxes[source, 2:])
                    & (centers[source] >= boxes[partner, :2])
                    & (centers[source] <= boxes[partner, 2:]),
                    axis=1,
                )
                good = fit & (same | connected)
            partner = partner[good]
            yield np.column_stack(
                [
                    np.full(len(partner), source),
                    partner,
                    groups[partner],
                    np.full(len(partner), -1),
                    np.full(len(partner), int(ownership)),
                ]
            )
    active = np.unique(groups)
    mapping = np.array([token[np.flatnonzero(groups == group)[0]] for group in active])
    for ownership in (False, True):
        for source in range(n):
            good = (active != groups[source]) & (weights[token[source], mapping] > 0)
            if ownership:
                good &= transfer[source, active]
            destination = active[good]
            yield np.column_stack(
                [
                    np.full(len(destination), source),
                    np.full(len(destination), -1),
                    destination,
                    np.full(len(destination), grid**2 // 2),
                    np.full(len(destination), int(ownership)),
                ]
            )


def action_chunks(obs):
    def valid_rows():
        for index in chunks(base_rows(obs)):
            boxes = query_boxes(obs, torch.from_numpy(index), "cpu").numpy()
            yield index[np.all(boxes[:, 2:] >= boxes[:, :2], axis=1)]

    yield from chunks(valid_rows())


def kinds(index, groups):
    return (index[:, 1] >= 0) * 4 + (index[:, 2] != groups[index[:, 0]]) * 2 + index[:, 4]


def available(index, tested):
    if not tested:
        return np.ones(len(index), dtype=bool)
    rows = np.ascontiguousarray(index, dtype=np.int64)
    blocked = np.asarray(list(tested), dtype=np.int64).reshape(-1, 5)
    row_type = np.dtype((np.void, rows.dtype.itemsize * 5))
    return ~np.isin(rows.view(row_type).ravel(), blocked.view(row_type).ravel())


@torch.no_grad()
def score_swap_queries(policy, obs, queries, encoded):
    """AtomicPolicy's all-swap value path; its discarded coordinate head has no effect."""
    units, groups = encoded
    device = units.device
    if not torch.all(queries.index[:, 1] >= 0):
        raise ValueError("the direct swap scorer requires only swap queries")
    src, partner, dest, _, ownership = queries.index.to(device).T
    centers = obs.centers.to(device, dtype=units.dtype)
    extents = obs.extents.to(device, dtype=units.dtype)
    point = obs.centers.to(device).double()[partner]
    net = obs.net.to(device)
    field = obs.field.to(device)
    nr, nc = field.shape
    x = (point[:, 0] * nc).long().clamp(0, nc - 1)
    y = (point[:, 1] * nr).long().clamp(0, nr - 1)
    heat = field[y, x].clamp_min(0).log1p()[:, None]
    context = obs.local.context.to(device).expand(len(src), -1)
    geometry = torch.cat(
        [
            centers[src],
            extents[src],
            point.to(units.dtype) - centers[src],
            extents[partner],
            (partner >= 0)[:, None],
            (dest != obs.local.unit_group.to(device)[src])[:, None],
            heat,
            context,
            ownership[:, None],
        ],
        -1,
    )
    output = policy.value(
        torch.cat(
            [
                units[src],
                groups[obs.unit_token.to(device)[src]],
                units[partner],
                net[src],
                net[partner],
                geometry,
            ],
            -1,
        )
    )
    priority = output[:, 2] + torch.tanh(output[:, 0]) + F.logsigmoid(output[:, 1])
    return priority.cpu().numpy(), point.cpu().numpy()


def select_streamed(policy, obs, encoded, rng, tested):
    """Keep per-source maxima/counts and replay only uncached points at identical batch shapes."""
    budget, coverage = const.HIER_RL_FIX_PROPOSALS, const.HIER_RL_FIX_EXPLORE
    if budget < 1 or not 0 <= coverage < budget:
        raise ValueError("a positive global budget and smaller coverage budget are required")
    n = len(obs.local.units)
    grid = const.HIER_RL_GEN_GRID
    groups = obs.local.unit_group.numpy()
    centers = obs.centers.numpy()
    local_points = np.empty((n, grid**2, 2), dtype=np.float64)
    counts = np.zeros((n, 8), dtype=np.int64)
    best = [None] * n
    refinement = [[] for _ in range(n)]
    stats = dict(
        pool_rows=0,
        head_rows=0,
        coverage_rescore_rows=0,
        max_chunk_rows=0,
        coverage_cached_points=0,
        coverage_rescored_points=0,
        coordinate_rows_skipped=0,
    )

    def measure(index):
        queries = Queries(torch.from_numpy(index))
        # Custom policies may override point or priority semantics.
        if type(policy) is AtomicPolicy and np.all(index[:, 1] >= 0):
            values, points = score_swap_queries(policy, obs, queries, encoded)
            stats["coordinate_rows_skipped"] += len(index)
        else:
            values, points = score_queries(policy, obs, queries, encoded)
        if values.shape != (len(index),) or not np.isfinite(values).all():
            raise ValueError("finite scores for every atomic query are required")
        swap = index[:, 1] >= 0
        if not np.array_equal(points[swap], centers[index[swap, 1]]):
            raise ValueError("atomic swap points must equal the exact partner centers")
        stats["head_rows"] += len(index)
        stats["max_chunk_rows"] = max(stats["max_chunk_rows"], len(index))
        return values, points

    def collect(index, offset, *, refine):
        values, points = measure(index)
        valid = np.flatnonzero(available(index, tested))
        rows, scores = index[valid], values[valid]
        counts[:] += np.bincount(rows[:, 0] * 8 + kinds(rows, groups), minlength=n * 8).reshape(
            n, 8
        )
        if len(valid):
            starts = np.r_[0, np.flatnonzero(rows[1:, 0] != rows[:-1, 0]) + 1, len(rows)]
            maxima = np.maximum.reduceat(scores, starts[:-1])
            for begin, end, maximum in zip(starts[:-1], starts[1:], maxima):
                tied = valid[begin:end][scores[begin:end] == maximum]
                if len(tied) > 1:
                    q = index[tied]
                    tied = tied[np.lexsort((q[:, 4], q[:, 3], q[:, 2], q[:, 1]))]
                local = int(tied[0])
                unit = int(index[local, 0])
                key = (-float(values[local]), *map(int, index[local]))
                if best[unit] is None or key < best[unit][0]:
                    best[unit] = (key, index[local].copy(), points[local].copy(), offset + local)
        if refine:
            local = (index[:, 1] < 0) & (index[:, 2] == groups[index[:, 0]])
            local_points[index[local, 0], index[local, 3]] = points[local]
            external = (index[:, 1] < 0) & (index[:, 2] != groups[index[:, 0]])
            for unit in np.unique(index[external, 0]):
                rows = np.flatnonzero(external & (index[:, 0] == unit))
                selected = rows[
                    np.argsort(-values[rows], kind="stable")[: const.HIER_RL_GLOBAL_DESTINATIONS]
                ]
                candidates = refinement[unit] + [
                    (float(values[i]), offset + int(i), index[i].copy(), points[i].copy())
                    for i in selected
                ]
                refinement[unit] = sorted(candidates, key=lambda row: (-row[0], row[1]))[
                    : const.HIER_RL_GLOBAL_DESTINATIONS
                ]
        else:
            extra_points[offset - base_count : offset - base_count + len(index)] = points
        stats["pool_rows"] += len(index)

    for index in action_chunks(obs):
        collect(index, stats["pool_rows"], refine=True)
    base_count = stats["pool_rows"]
    extra_count = sum(map(len, refinement)) * (grid**2 - 1)
    extra = np.empty((extra_count, 5), dtype=np.int64)
    extra_points = np.empty((extra_count, 2), dtype=np.float64)
    midpoint_points = {
        row_id: point for candidates in refinement for _, row_id, _, point in candidates
    }
    cursor = 0
    for candidates in refinement:
        for _, _, row, _ in candidates:
            modes = np.arange(grid**2)
            modes = modes[modes != row[3]]
            extra[cursor : cursor + len(modes)] = row
            extra[cursor : cursor + len(modes), 3] = modes
            cursor += len(modes)
    assert cursor == extra_count
    for index in chunks([extra]):
        collect(index, stats["pool_rows"], refine=False)
    stats.update(
        base_rows=base_count,
        refined_rows=extra_count,
        point_cache_rows=n * grid**2 + extra_count + len(midpoint_points),
    )
    units = np.flatnonzero(counts.sum(1)).tolist()
    if not units:
        stats["selected_ids"] = []
        return Queries(torch.empty((0, 5), dtype=torch.long)), np.empty((0, 2)), stats
    greedy = sorted(units, key=lambda unit: best[unit][0])[: budget - coverage]
    selected = [best[unit][1] for unit in greedy]
    targets = [best[unit][2] for unit in greedy]
    ids = [best[unit][3] for unit in greedy]
    used = set(greedy)
    tested_counts = {unit: sum(row[0] == unit for row in tested) for unit in units}
    group_counts = {
        int(group): sum(groups[row[0]] == group for row in tested) for group in np.unique(groups)
    }
    for unit in used:
        group_counts[int(groups[unit])] += 1
    unit_jitter = {unit: float(rng.random()) for unit in units}
    group_jitter = {group: float(rng.random()) for group in group_counts}
    plans = []
    while len(selected) + len(plans) < budget:
        remaining = [unit for unit in units if unit not in used]
        if not remaining:
            break
        group = min(
            {int(groups[unit]) for unit in remaining},
            key=lambda g: (group_counts[g], group_jitter[g], g),
        )
        unit = min(
            (u for u in remaining if groups[u] == group),
            key=lambda u: (tested_counts[u], unit_jitter[u], u),
        )
        options = np.flatnonzero(counts[unit])
        kind = int(options[int(rng.integers(len(options)))])
        plans.append((unit, kind, int(rng.choice(int(counts[unit, kind])))))
        used.add(unit)
        group_counts[group] += 1
    found = {}
    seen = np.zeros(len(plans), dtype=np.int64)
    offset = 0
    if plans:
        for index in chain(action_chunks(obs), chunks([extra])):
            valid, kind = available(index, tested), kinds(index, groups)
            matches = []
            for i, (unit, category, rank) in enumerate(plans):
                if i in found:
                    continue
                rows = np.flatnonzero(valid & (index[:, 0] == unit) & (kind == category))
                if seen[i] <= rank < seen[i] + len(rows):
                    matches.append((i, int(rows[rank - seen[i]])))
                seen[i] += len(rows)
            if matches:
                uncached = []
                for i, local in matches:
                    row, row_id = index[local], offset + local
                    if row[1] >= 0:
                        point = centers[row[1]]
                    elif row_id >= base_count:
                        point = extra_points[row_id - base_count]
                    elif row[2] == groups[row[0]]:
                        point = local_points[row[0], row[3]]
                    else:
                        point = midpoint_points.get(row_id)
                    if point is None:
                        uncached.append((i, local))
                    else:
                        found[i] = (row.copy(), point.copy(), row_id)
                        stats["coverage_cached_points"] += 1
                if uncached:
                    _, points = measure(index)
                    stats["coverage_rescore_rows"] += len(index)
                    stats["coverage_rescored_points"] += len(uncached)
                    for i, local in uncached:
                        found[i] = (index[local].copy(), points[local].copy(), offset + local)
            offset += len(index)
            if len(found) == len(plans):
                break
        if len(found) != len(plans):
            raise ValueError("streamed coverage query was lost")
    for i in range(len(plans)):
        row, point, row_id = found[i]
        selected.append(row)
        targets.append(point)
        ids.append(row_id)
    index = np.asarray(selected, dtype=np.int64).reshape(-1, 5)
    for row in index:
        tested.add(tuple(row))
    stats["selected_ids"] = ids
    return Queries(torch.from_numpy(index)), np.asarray(targets).reshape(-1, 2), stats


def streamed_rollout(env, policy, rng):
    """Frozen learned-policy replay; uniform selection and exploratory fitting stay separate."""
    # shortcut: learned frozen replay only, add uniform/exploration equivalence before sharing this path.
    env.reset()
    policy.clear_layout()
    policy.eval()
    history, work = [], []
    try:
        for _ in range(const.HIER_RL_STEPS):
            obs = env.observe()
            if not len(obs.local.units):
                break
            with torch.no_grad():
                encoded = policy.encode(obs)
            queries, points, stats = select_streamed(policy, obs, encoded, rng, env.tested)
            history.append(env.step(obs, queries, points))
            work.append(stats)
            if history[-1].details.get("assignments"):
                policy.clear_layout()
            if env.done:
                break
    finally:
        env.finish()
    return history, work
