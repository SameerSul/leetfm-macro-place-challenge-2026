"""Eight spatially ranked sweeps with soft margins and exact contract checks."""

from time import perf_counter

import numpy as np
from numba import njit
import torch

from macro_place.utils import validate_placement
from placer.learning.cuda_ranking import cuda_ranking
from placer.learning.spatial import rank_candidates
from placer.learning.hierarchy_data import pack, propose, partition_keys
from placer.local_search.cluster_tile_rearrange import _leaf_units, _tail_view
from placer.scoring.exact import _exact_proxy, checkpoint_scores
from placer.scoring.incremental import IncrementalScorer
from placer.shared.geometry import hard_api_legal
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


def ranked(model, hierarchy, benchmark, xy, boxes, field, units, cell, canvas, gpu=None):
    """Generate across the canvas but keep original margins in the learned features."""
    bounds = np.tile([0, 0, *canvas], (len(xy), 1))
    moves, _ = propose(hierarchy, benchmark, xy, bounds, field, units, gpu)
    if not moves:
        return []
    if gpu is not None:
        order = gpu.order(model, hierarchy, benchmark, xy, boxes, field, moves, cell)
        return [moves[i] for i in order]
    batch = pack(hierarchy, benchmark, xy, boxes, field, moves)
    scores = rank_candidates(model, batch, canvas, hierarchy.location_graph)
    cost = np.array([excess(m.targets, boxes[m.indices], cell).sum() for m in moves])
    return [
        moves[i] for i in np.argsort(const.HIER_MARGIN_LOGIT_PENALTY * cost - scores, kind="stable")
    ]


@njit(cache=True)
def _small_target_filter(idx, targets, xy, sizes, canvas, boxes, cell, weight, skip):
    """Fuse bounds, stationary checks and margin costs for singles and pairs."""
    valid = np.ones(len(targets), dtype=np.bool_)
    penalty = np.empty(len(targets))
    before = 0.0
    for i in idx:
        distance = 0.0
        for axis in range(2):
            x = xy[i, axis]
            distance += max(0.0, boxes[i, axis] - x, x - boxes[i, axis + 2]) / cell[axis]
        before += distance
    for k in range(len(targets)):
        after = 0.0
        moved = False
        for j, i in enumerate(idx):
            distance = 0.0
            for axis in range(2):
                x = targets[k, j, axis]
                half = sizes[i, axis] / 2
                if not (half <= x <= canvas[axis] - half):
                    valid[k] = False
                moved |= x != xy[i, axis]
                distance += max(0.0, boxes[i, axis] - x, x - boxes[i, axis + 2]) / cell[axis]
            after += distance
        if skip and not moved:
            valid[k] = False
        penalty[k] = weight * max(0.0, after * after - before * before)
    return valid, penalty


@njit(cache=True)
def _exclude_collisions(valid, targets, i, half, hard_xy):
    """Check the same float32 corners without allocating a target-by-macro grid."""
    for k, (x, y) in enumerate(targets):
        if not valid[k]:
            continue
        for j, (cx, cy) in enumerate(hard_xy):
            if (
                i != j
                and x - half[i, 0] < cx + half[j, 0]
                and x + half[i, 0] > cx - half[j, 0]
                and y - half[i, 1] < cy + half[j, 1]
                and y + half[i, 1] > cy - half[j, 1]
            ):
                valid[k] = False
                break


@njit(cache=True)
def _exclude_group_collisions(valid, targets, indices, half, hard_xy, canvas):
    """Check all members at their trial positions, including pairs within the unit."""
    old = hard_xy[indices]
    for k in range(len(targets)):
        if not valid[k]:
            continue
        for j, i in enumerate(indices):
            hard_xy[i] = targets[k, j]
        for j, i in enumerate(indices):
            for axis in range(2):
                if (
                    hard_xy[i, axis] - half[i, axis] < 0
                    or hard_xy[i, axis] + half[i, axis] > canvas[axis]
                ):
                    valid[k] = False
            _exclude_collisions(valid[k : k + 1], targets[k : k + 1, j], i, half, hard_xy)
            if not valid[k]:
                break
    for j, i in enumerate(indices):
        hard_xy[i] = old[j]


def sweep(
    scorer,
    xy,
    moves,
    boxes,
    cell,
    canvas,
    sizes,
    radius,
    skip_stationary=False,
):
    """Visit disjoint sources in model order and evaluate their targets against live routing."""
    n = scorer.n_hard
    half = sizes[:n].astype(np.float32) / 2
    hard_xy = xy[:n].astype(np.float32)
    api_canvas = np.asarray(canvas, dtype=np.float32)
    use_cuda = (
        hasattr(scorer, "trial_engine") and scorer.dens_n_cells >= const.CUDA_SWEEP_MIN_GRID_CELLS
    )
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
    offsets_hard = np.vstack([directions * r for r in (radius, radius * 0.125)])
    offsets_soft = np.vstack([directions * r for r in (radius, radius * 0.25, radius * 3)])
    for key, proposals in groups.items():
        idx = np.asarray(key)
        if used[idx].any():
            continue
        targets = np.asarray(proposals)
        if key in single:
            offsets = offsets_hard if idx[0] < n or len(idx) > 1 else offsets_soft
            local = xy[idx] + offsets[:, None, :] * cell
            if len(idx) == 1:
                # Approach the nearest cell boundary from both sides at API precision.
                nearest = np.round(xy[idx] / cell) * cell
                shifts = np.where(directions != 0, nearest - xy[idx] + directions * 0.002 * cell, 0)
                local = np.vstack((local, xy[idx] + shifts[:, None, :]))
            targets = np.vstack((targets, local.astype(np.float32).astype(float)))
        if len(idx) <= 2:
            valid, penalty = _small_target_filter(
                idx,
                targets,
                xy,
                sizes,
                canvas,
                boxes,
                cell,
                const.HIER_MARGIN_WEIGHT,
                skip_stationary and len(idx) == 1,
            )
        else:
            valid = np.all(
                (targets >= sizes[idx] / 2) & (targets <= canvas - sizes[idx] / 2), axis=(1, 2)
            )
            outside = excess(targets, boxes[idx], cell).sum(1)
            penalty = const.HIER_MARGIN_WEIGHT * np.maximum(
                0, outside**2 - excess(xy[idx], boxes[idx], cell).sum() ** 2
            )
        hard = idx < n
        if len(idx) == 1 and hard[0]:
            _exclude_collisions(valid, targets[:, 0].astype(np.float32), idx[0], half, hard_xy)
        elif hard.any():
            _exclude_group_collisions(
                valid, targets[:, hard].astype(np.float32), idx[hard], half, hard_xy, api_canvas
            )
        if not valid.any():
            continue
        targets = targets[valid]
        tested += len(targets)
        penalty = penalty[valid]
        engine = scorer.trial_engine(len(targets)) if use_cuda else None
        pending = engine.start(scorer, idx, targets) if engine is not None else None
        # Prepare the CPU reference while the GPU scores the committed baseline.
        if len(idx) == 1:
            if hard[0]:
                prep = scorer._prepare_move(int(idx[0]))
                trial, revert = scorer._trial_many_at, scorer._revert_prep
            else:
                prep = scorer._prepare_move_soft(int(idx[0] - n))
                trial, revert = scorer._trial_many_at_soft, scorer._revert_prep_soft
        try:
            scores = None
            if engine is not None:
                scores = engine.finish(scorer, pending)
            elif (
                len(idx) == 1
                and not hard[0]
                and len(targets) >= 3
                and hasattr(scorer, "_trial_batch")
                and prep["struct"] is not None
            ):
                scores = scorer._trial_batch(
                    prep, targets[:, 0], prep["s_module"], hard=False, shortlist=True
                )
            if scores is not None:
                # Resolve near-ties and gate boundaries in the reference reduction order.
                values = scores + penalty
                winner = int(values.argmin())
                best = values[winner]
                threshold = score - 1e-6
                if abs(best - threshold) <= 1e-10 or (
                    best < threshold and (values <= best + 1e-10).sum() > 1
                ):
                    scores = None
            if len(idx) == 1:
                if scores is None:
                    scores = trial(prep, targets[:, 0])
                elif best >= threshold:
                    if engine is not None:
                        scorer.preserve_trial_state(prep, targets[:, 0])
                elif not hard[0] and prep["struct"] is not None:
                    # Patch ordering uses the exact gain. Two rows retain the batched soft reducer.
                    first = min(winner, len(targets) - 2)
                    scores[winner] = trial(prep, targets[first : first + 2, 0])[winner - first]
                else:
                    scorer.preserve_trial_state(prep, targets[:winner, 0])
                    scores[winner] = trial(prep, targets[winner : winner + 1, 0])[0]
                    scorer.preserve_trial_state(prep, targets[winner + 1 :, 0])
            elif scores is None:
                scores = scorer.score_move_group_many(idx, targets)
            elif best < threshold:
                t = targets[winner]
                scores[winner] = scorer.score_move_group(
                    idx[hard], t[hard], idx[~hard] - n, t[~hard]
                )
        finally:
            if len(idx) == 1:
                revert(prep)
        if not np.isfinite(scores).all():
            raise ValueError("nonfinite incremental scores")
        costs = np.where(scores + penalty < score - 1e-6, scores + penalty, np.inf)
        j = int(costs.argmin())
        if not np.isfinite(costs[j]):
            continue
        target = targets[j]
        scorer.commit_move_group(idx[hard], target[hard], idx[~hard] - n, target[~hard])
        changes.append((idx, target, float(score - scores[j])))
        if hard.any():
            hard_xy[idx[hard]] = target[hard]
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


def _checkpoint_legal(xy, benchmark):
    tensor = torch.from_numpy(xy.astype(np.float32))
    n = benchmark.num_hard_macros
    return validate_placement(tensor, benchmark, check_overlaps=False)[0] and hard_api_legal(
        tensor.numpy()[:n],
        benchmark.macro_sizes.numpy()[:n],
        (benchmark.canvas_width, benchmark.canvas_height),
        centers=True,
    )


def finalize(initial, xy, benchmark, allowed, exact, *, required=True):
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
    if not allowed(best) or not _checkpoint_legal(best, benchmark):
        if not required:
            return None, None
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
    checkpoints = []
    gpu = cuda_ranking(model)
    initial_excess = None
    for step, radius in enumerate(const.HIER_MARGIN_RADII):
        start = perf_counter()
        hierarchy.location_graph.synchronize(xy[:n], xy[n:])
        if step:
            exact(xy)
        fresh = IncrementalScorer(plc, benchmark, xy.astype(np.float32))
        if step and hasattr(fresh, "take_routing_tables"):
            fresh.take_routing_tables(scorer)
        scorer = fresh
        if step == 0:
            units = search_units(hierarchy, ~fixed, n, scorer)
        field = _tail_view(scorer)["field"]
        cell = canvas / field.shape[::-1]
        if initial_excess is None:
            initial_excess = excess(initial, boxes, cell)
        moves = ranked(model, hierarchy, benchmark, xy, boxes, field, units, cell, canvas, gpu)
        ranked_at = perf_counter()
        late = step >= len(const.HIER_MARGIN_RADII) - 2
        changes, tested = sweep(scorer, xy, moves, boxes, cell, canvas, sizes, radius, late)
        scored_at = perf_counter()
        centers = xy.copy()
        for cid, members in hierarchy.cluster_softs.items():
            if cid in hierarchy.clusters:
                centers[np.asarray(members, dtype=int)] = xy[
                    np.asarray(hierarchy.clusters[cid], dtype=int)
                ].mean(axis=0)
        xy, score, kept = retain(xy, changes, n, allowed, exact, score, centers)
        contacts = 0
        final = step + 1 == len(const.HIER_MARGIN_RADII)
        if final or step + 1 in const.HIER_MARGIN_CHECKPOINTS:
            # Contact corrections are local to the checkpoint. Later sweeps use the live floor.
            corrected, value = finalize(initial, xy, benchmark, allowed, exact, required=False)
            if corrected is not None:
                contacts = int(np.any(corrected != xy, axis=1).sum())
                checkpoints.append((step + 1, corrected, value))
                if final:
                    xy, score = corrected, value
        outside = excess(xy, boxes, cell)
        row = dict(
            step=step,
            radius=radius,
            penalty=const.HIER_MARGIN_WEIGHT,
            corrected=contacts,
            ranked=len(moves),
            tested=tested,
            cuda_ranking=gpu is not None,
            cuda_trials=getattr(scorer, "cuda_trials_scored", 0),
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
    selection_start = perf_counter()
    if _checkpoint_legal(initial, benchmark):
        checkpoints.insert(0, (0, initial, before))
    if not checkpoints:
        raise ValueError("no legal refinement checkpoint")
    costs = checkpoint_scores(benchmark, [pos for _, pos, _ in checkpoints])
    winner = 0
    for i, cost in enumerate(costs):
        if cost < costs[winner] - 1e-6:
            winner = i
    selected, xy, score = checkpoints[winner]
    history[-1].update(
        checkpoint_scores={str(c[0]): cost for c, cost in zip(checkpoints, costs)},
        selected_sweep=selected,
        checkpoint_s=perf_counter() - selection_start,
    )
    xy = xy.astype(np.float32).astype(float)
    verified = exact(xy)
    if not allowed(xy) or abs(verified - score) > 1e-7 or verified > before:
        raise ValueError("final sweep verification failed")
    hierarchy.location_graph.synchronize(xy[:n], xy[n:])
    return xy[:n], xy[n:], before, verified, history, full_exact_scored
