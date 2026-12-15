"""Eight spatially ranked sweeps with soft margins and exact contract checks."""

from time import perf_counter

import numpy as np
import torch

from placer.learning.spatial import rank_candidates
from placer.learning.hierarchy_data import pack, propose, partition_keys
from placer.local_search.cluster_tile_rearrange import _leaf_units, _tail_view
from placer.scoring.exact import _exact_proxy
from placer.scoring.incremental import IncrementalScorer
from placer.shared.geometry import hard_api_legal
from macro_place.utils import validate_placement
from utils import constants as const


def excess(xy, boxes, cell):
    """Distance outside each original margin in routing cells."""
    return (np.maximum(0, np.maximum(boxes[..., :2] - xy, xy - boxes[..., 2:])) / cell).sum(-1)


def search_units(hierarchy, movable, n, scorer):
    """Add unowned singletons, preserving every bridge, bundle and hard-linked free soft."""
    units = _leaf_units(hierarchy, movable, n, min_units=1)
    free = movable.copy()
    free[:n] &= (hierarchy.labels < 0) & (hierarchy.subcluster_labels < 0)
    for mapping in (
        hierarchy.cluster_softs,
        hierarchy.subcluster_softs,
        hierarchy.parent_cluster_softs,
    ):
        for members in mapping.values():
            free[np.asarray(members, dtype=int)] = False
    unprotected = movable.copy()
    for mapping in (
        hierarchy.bridge_softs,
        hierarchy.subcluster_bridge_softs,
        hierarchy.parent_bridge_softs,
    ):
        unprotected[n + np.asarray(list(mapping), dtype=int)] = False
    free &= unprotected
    hard_nets = scorer._touched_nets_many(scorer.hard_indices)
    for i in np.flatnonzero(free[n:]):
        if np.intersect1d(hard_nets, scorer._touched_nets_only(scorer.soft_indices[i])).size:
            free[i + n] = unprotected[i + n] = False
    bundles_seen = set()
    for bundles in (
        hierarchy.soft_bundles,
        hierarchy.soft_connectivity_bundles,
        hierarchy.soft_bundle_evidence,
        hierarchy.active_soft_bundles,
        hierarchy.soft_only_bundles,
    ):
        for bundle in bundles:
            indices = n + np.asarray(bundle.members, dtype=int)
            free[indices] = False
            if len(indices) > 1:
                bundles_seen.add(tuple(sorted(indices)))
    keys = partition_keys(hierarchy, len(free), n)
    occupied = {i for rows in units.values() for u in rows for i in u}
    counts = np.zeros(len(free), dtype=int)
    for group in bundles_seen:
        counts[list(group)] += 1
    for group in sorted(bundles_seen):
        idx = np.array(group)
        key = keys[idx[0]]
        if (
            len(group) <= 32
            and not occupied.intersection(group)
            and unprotected[idx].all()
            and (counts[idx] == 1).all()
            and key[0] >= 0
            and all(keys[i] == key for i in group)
        ):
            units.setdefault(key, []).append(idx)
    for i in np.flatnonzero(free):
        units[(-1, int(i))] = [np.array([i])]
    return units


def ranked(model, hierarchy, benchmark, xy, boxes, field, units, cell, canvas):
    """Generate across the canvas but keep original margins in the learned features."""
    bounds = np.tile([0, 0, *canvas], (len(xy), 1))
    moves, _ = propose(hierarchy, benchmark, xy, bounds, field, units)
    if not moves:
        return []
    batch = pack(hierarchy, benchmark, xy, boxes, field, moves)
    scores = rank_candidates(model, batch, canvas, hierarchy.location_graph)
    cost = np.array([excess(m.targets, boxes[m.indices], cell).sum() for m in moves])
    return [
        moves[i] for i in np.argsort(const.HIER_MARGIN_LOGIT_PENALTY * cost - scores, kind="stable")
    ]


def sweep(
    scorer,
    xy,
    moves,
    boxes,
    cell,
    canvas,
    sizes,
    radius,
):
    """Visit disjoint sources in model order and evaluate their targets against live routing."""
    n = scorer.n_hard
    positions = xy.copy()
    score = scorer.visualizer_metrics()["proxy"]
    groups = {}
    single = set()
    for move in moves:
        if move.kind == "relocate":
            single.add(tuple(move.indices))
        groups.setdefault(tuple(move.indices), []).append(move.targets)
    used = np.zeros(len(xy), dtype=bool)
    changes = []
    tested = 0
    directions = np.array([(x, y) for x in (-1, 0, 1) for y in (-1, 0, 1) if x or y])
    for key, proposals in groups.items():
        idx = np.asarray(key)
        if used[idx].any():
            continue
        targets = np.asarray(proposals)
        if key in single:
            scales = (
                (radius, radius * 0.125)
                if idx[0] < n or len(idx) > 1
                else (radius, radius * 0.25, radius * 3)
            )
            offsets = np.vstack([directions * r for r in scales])
            local = xy[idx] + offsets[:, None, :] * cell
            if len(idx) == 1:
                # Approach the nearest cell boundary from both sides at API precision.
                nearest = np.round(xy[idx] / cell) * cell
                shifts = np.where(directions != 0, nearest - xy[idx] + directions * 0.002 * cell, 0)
                local = np.vstack((local, xy[idx] + shifts[:, None, :]))
            targets = np.vstack((targets, local.astype(np.float32).astype(float)))
        valid = np.all(
            (targets >= sizes[idx] / 2) & (targets <= canvas - sizes[idx] / 2), axis=(1, 2)
        )
        outside = excess(targets, boxes[idx], cell).sum(1)
        hard = idx < n
        if len(idx) == 1 and hard[0]:
            half = sizes[:n].astype(np.float32) / 2
            hard_xy = positions[:n].astype(np.float32)
            points = targets.astype(np.float32)
            collision = np.all(
                (points - half[idx] < hard_xy + half) & (points + half[idx] > hard_xy - half),
                axis=-1,
            )
            collision[:, idx] = False
            valid &= ~collision.any(axis=1)
        elif hard.any():
            for j in np.flatnonzero(valid):
                positions[idx] = targets[j]
                valid[j] = hard_api_legal(positions[:n], sizes[:n], canvas, idx[hard])
            positions[idx] = xy[idx]
        if not valid.any():
            continue
        targets = targets[valid]
        tested += len(targets)
        if len(idx) == 1 and hard[0]:
            prep = scorer._prepare_move(int(idx[0]))
            try:
                scores = scorer._trial_many_at(prep, targets[:, 0])
            finally:
                scorer._revert_prep(prep)
        elif len(idx) == 1:
            prep = scorer._prepare_move_soft(int(idx[0] - n))
            try:
                scores = scorer._trial_many_at_soft(prep, targets[:, 0])
            finally:
                scorer._revert_prep_soft(prep)
        else:
            scores = np.array(
                [
                    scorer.score_move_group(idx[hard], t[hard], idx[~hard] - n, t[~hard])
                    for t in targets
                ]
            )
        if not np.isfinite(scores).all():
            raise ValueError("nonfinite incremental scores")
        penalty = const.HIER_MARGIN_WEIGHT * np.maximum(
            0, outside[valid] ** 2 - excess(xy[idx], boxes[idx], cell).sum() ** 2
        )
        costs = np.where(scores + penalty < score - 1e-6, scores + penalty, np.inf)
        j = int(costs.argmin())
        if not np.isfinite(costs[j]):
            continue
        target = targets[j]
        scorer.commit_move_group(idx[hard], target[hard], idx[~hard] - n, target[~hard])
        changes.append((idx, target, float(score - scores[j])))
        positions[idx] = target
        used[idx] = True
        score = scores[j]
    return changes, tested


def retain(xy, changes, n, allowed, exact, score, centers):
    """Keep high-gain moves per unit of additional owner distance first."""
    soft, hard = [], []
    for idx, target, gain in changes:
        if np.all(idx >= n):
            center = centers[idx]
            delta = (
                np.linalg.norm(target - center, axis=1) - np.linalg.norm(xy[idx] - center, axis=1)
            ).sum()
            soft.append((delta / gain, idx, target))
        else:
            hard.append((np.linalg.norm(target - xy[idx]) / gain, idx, target))
    soft.sort(key=lambda row: row[0])
    hard.sort(key=lambda row: row[0])
    best, kept = xy, 0
    for group in (soft, hard):
        queue = [group] if group else []
        for _ in range(const.HIER_MARGIN_PATCH_LIMIT):
            if not queue:
                break
            subset = queue.pop(0)
            trial = best.copy()
            for _, idx, target in subset:
                trial[idx] = target
            if allowed(trial):
                value = exact(trial)
                if value < score - 1e-6:
                    best, score, kept = trial, value, kept + len(subset)
                    continue
            mid = len(subset) // 2
            if mid:
                queue.extend((subset[:mid], subset[mid:]))
    return best, score, kept


def separate_contacts(xy, sizes, canvas, movable):
    """Resolve contacts accepted by rounded box corners but rejected by center subtraction."""
    hard = xy.astype(np.float32)
    size = sizes.astype(np.float32)
    sep = (size[:, None] + size[None, :]) / 2
    gaps = sep - np.abs(hard[:, None] - hard[None, :])
    for i, j in zip(*np.nonzero(np.triu((gaps > 0).all(axis=2), 1))):
        if not np.all(np.abs(hard[i] - hard[j]) < sep[i, j]):
            continue
        axis = int(gaps[i, j].argmin())
        for a, b in ((i, j), (j, i)):
            if not movable[a]:
                continue
            old = hard[a, axis]
            sign = 1 if old > hard[b, axis] else -1
            boundary = float(hard[b, axis]) + sign * float(sep[a, b, axis])
            hard[a, axis] = np.nextafter(np.float32(boundary), np.float32(sign * np.inf))
            hits = (np.abs(hard - hard[a]) < sep[a]).all(axis=1)
            hits[a] = False
            if not hits.any() and hard_api_legal(hard, size, canvas, [a]):
                break
            hard[a, axis] = old
        else:
            return None
    return hard.astype(float)


def finalize(initial, xy, benchmark, allowed, exact):
    from macro_place.objective import compute_overlap_metrics

    n = benchmark.num_hard_macros
    movable = ~benchmark.macro_fixed.numpy()[:n] & np.any(xy[:n] != initial[:n], axis=1)
    hard = separate_contacts(
        xy[:n],
        benchmark.macro_sizes.numpy()[:n],
        [benchmark.canvas_width, benchmark.canvas_height],
        movable,
    )
    if hard is None:
        # A moved macro can be wedged between two otherwise stationary movable neighbors.
        hard = separate_contacts(
            xy[:n],
            benchmark.macro_sizes.numpy()[:n],
            [benchmark.canvas_width, benchmark.canvas_height],
            ~benchmark.macro_fixed.numpy()[:n],
        )
    best = initial
    before = exact(initial)
    if hard is not None:
        candidate = np.vstack((hard, xy[n:]))
        if allowed(candidate) and exact(candidate) < before - 1e-6:
            best = candidate
    tensor = torch.from_numpy(best.astype(np.float32))
    if (
        not allowed(best)
        or not validate_placement(tensor, benchmark)[0]
        or compute_overlap_metrics(tensor, benchmark)["overlap_count"]
    ):
        raise ValueError("no legal refinement checkpoint")
    return best, exact(best)


def refine_margins(
    model, hard, soft, benchmark, plc, hierarchy, contract, *, hard_region, soft_region
):
    """Start at the validated post-ranking floor and return a fresh float32 score."""
    canvas = np.array([benchmark.canvas_width, benchmark.canvas_height])
    sizes = benchmark.macro_sizes.numpy().astype(float)
    n = benchmark.num_hard_macros
    fixed = benchmark.macro_fixed.numpy()
    boxes = np.vstack([hard_region, soft_region])
    boxes[:, :2] = np.maximum(boxes[:, :2], sizes / 2)
    boxes[:, 2:] = np.minimum(boxes[:, 2:], canvas - sizes / 2)
    initial = np.vstack([hard, soft]).astype(np.float32).astype(float)
    full_exact_scored = 0

    def allowed(xy):
        return (
            np.array_equal(xy[fixed], benchmark.macro_positions.numpy()[fixed])
            and hard_api_legal(xy[:n], sizes[:n], canvas)
            and validate_placement(
                torch.from_numpy(xy.astype(np.float32)), benchmark, check_overlaps=False
            )[0]
            and contract(xy[:n], xy[n:])
        )

    def exact(xy):
        nonlocal full_exact_scored
        full_exact_scored += 1
        plc._last_pos_cache = None
        value = float(_exact_proxy(torch.from_numpy(xy.astype(np.float32)), benchmark, plc))
        if not np.isfinite(value):
            raise ValueError("nonfinite exact proxy")
        return value

    if not allowed(initial):
        raise ValueError("requires a legal contract-passing production output")
    xy = initial
    score = before = exact(xy)
    history = []
    initial_excess = None
    for step, radius in enumerate(const.HIER_MARGIN_RADII):
        start = perf_counter()
        hierarchy.location_graph.synchronize(xy[:n], xy[n:])
        if step:
            exact(xy)
        scorer = IncrementalScorer(plc, benchmark, xy.astype(np.float32))
        if step == 0:
            units = search_units(hierarchy, ~fixed, n, scorer)
        field = _tail_view(scorer)["field"]
        cell = canvas / field.shape[::-1]
        if initial_excess is None:
            initial_excess = excess(initial, boxes, cell)
        moves = ranked(model, hierarchy, benchmark, xy, boxes, field, units, cell, canvas)
        ranked_at = perf_counter()
        changes, tested = sweep(scorer, xy, moves, boxes, cell, canvas, sizes, radius)
        scored_at = perf_counter()
        centers = xy.copy()
        for cid, members in hierarchy.cluster_softs.items():
            if cid in hierarchy.clusters:
                centers[np.asarray(members, dtype=int)] = xy[
                    np.asarray(hierarchy.clusters[cid], dtype=int)
                ].mean(axis=0)
        xy, score, kept = retain(xy, changes, n, allowed, exact, score, centers)
        contacts = 0
        if step + 1 == len(const.HIER_MARGIN_RADII):
            corrected, score = finalize(initial, xy, benchmark, allowed, exact)
            contacts = int(np.any(corrected != xy, axis=1).sum())
            xy = corrected
        outside = excess(xy, boxes, cell)
        row = dict(
            step=step,
            radius=radius,
            penalty=const.HIER_MARGIN_WEIGHT,
            corrected=contacts,
            ranked=len(moves),
            tested=tested,
            proposed=len(changes),
            retained=kept,
            predicted=sum(c[2] for c in changes),
            score=score,
            gain=1 - score / before if before else 0.0,
            outside=int(np.count_nonzero(outside)),
            max_extra_cells=float(np.maximum(0, outside - initial_excess).max()),
            rank_s=ranked_at - start,
            search_s=scored_at - ranked_at,
            audit_s=perf_counter() - scored_at,
        )
        history.append(row)
    xy = xy.astype(np.float32).astype(float)
    verified = exact(xy)
    if not allowed(xy) or abs(verified - score) > 1e-7 or verified > before:
        raise ValueError("final sweep verification failed")
    hierarchy.location_graph.synchronize(xy[:n], xy[n:])
    return xy[:n], xy[n:], before, verified, history, full_exact_scored
