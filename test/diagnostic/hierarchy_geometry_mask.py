"""Offline hard-geometry screening after destination refinement, before selection."""

import numpy as np
from numba import njit


@njit(cache=True)
def _hard_mask(positions, half, base_lo, base_hi, canvas, offsets, members, centers, index, points):
    lo, hi = base_lo.copy(), base_hi.copy()
    result = np.ones(len(index), dtype=np.bool_)
    for q in range(len(index)):
        source, partner = index[q, 0], index[q, 1]
        sides = 1 if partner < 0 else 2
        for side in range(sides):
            unit = source if side == 0 else partner
            for k in range(offsets[unit], offsets[unit + 1]):
                macro = members[k]
                for axis in range(2):
                    target = (
                        points[q, axis] * canvas[axis]
                        if partner < 0
                        else centers[partner if side == 0 else source, axis]
                    )
                    coordinate = np.float32(positions[macro, axis] + target - centers[unit, axis])
                    lo[macro, axis] = np.float32(coordinate - half[macro, axis])
                    hi[macro, axis] = np.float32(coordinate + half[macro, axis])
        valid = True
        for side in range(sides):
            unit = source if side == 0 else partner
            for k in range(offsets[unit], offsets[unit + 1]):
                macro = members[k]
                for axis in range(2):
                    if (
                        not np.isfinite(lo[macro, axis])
                        or not np.isfinite(hi[macro, axis])
                        or lo[macro, axis] < 0
                        or hi[macro, axis] > np.float32(canvas[axis])
                    ):
                        valid = False
                for other in range(len(positions)):
                    if (
                        other != macro
                        and lo[macro, 0] < hi[other, 0]
                        and hi[macro, 0] > lo[other, 0]
                        and lo[macro, 1] < hi[other, 1]
                        and hi[macro, 1] > lo[other, 1]
                    ):
                        valid = False
                        break
        result[q] = valid
        for side in range(sides):
            unit = source if side == 0 else partner
            for k in range(offsets[unit], offsets[unit + 1]):
                macro = members[k]
                lo[macro] = base_lo[macro]
                hi[macro] = base_hi[macro]
    return result


def hard_geometry_mask(env, obs, queries, points):
    """Check moved hard boxes only; soft bounds and complete contracts remain native gates."""
    index = queries.index.numpy()
    points = np.asarray(points, dtype=np.float64)
    units = [unit.numpy() for unit in obs.local.units]
    if (
        index.ndim != 2
        or index.shape[1] != 5
        or not np.issubdtype(index.dtype, np.integer)
        or points.shape != (len(index), 2)
        or not np.isfinite(points).all()
    ):
        raise ValueError("integer queries and finite matching [N, 2] points are required")
    if len(index) and (
        np.any((index[:, 0] < 0) | (index[:, 0] >= len(units)))
        or np.any((index[:, 1] < -1) | (index[:, 1] >= len(units)))
        or np.any(index[:, 0] == index[:, 1])
    ):
        raise ValueError("invalid complete-unit source or partner")
    if not len(index):
        return np.ones(0, dtype=bool)
    hard_units = [unit[unit < env.n] for unit in units]
    offsets = np.r_[0, np.cumsum([len(unit) for unit in hard_units])].astype(np.int64)
    if not offsets[-1]:
        return np.ones(len(index), dtype=bool)
    members = np.concatenate(hard_units).astype(np.int64)
    centers = np.array([env.positions[unit].mean(0) for unit in units])
    positions = env.positions[: env.n]
    hard = positions.astype(np.float32)
    half = env.benchmark.macro_sizes[: env.n].numpy() / np.float32(2)
    canvas = np.array([env.benchmark.canvas_width, env.benchmark.canvas_height])
    # shortcut: incident checks require a legal source; audit unaudited sources in full first.
    return _hard_mask(
        positions,
        half,
        hard - half,
        hard + half,
        canvas,
        offsets,
        members,
        centers,
        index,
        points,
    )


def selection_geometry_mask(env, obs, queries, points):
    """Preserve local queries whose original target may be rescued by native repair."""
    valid = hard_geometry_mask(env, obs, queries, points)
    index = queries.index.numpy()
    groups = obs.local.unit_group.numpy()
    repairable = (index[:, 1] < 0) & (index[:, 4] == 0) & (index[:, 2] == groups[index[:, 0]])
    return valid | repairable
