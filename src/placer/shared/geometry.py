"""Small shared geometry helpers for placement math."""

import numpy as np

from utils.config import HAS_NUMBA, _numba_njit


def _pairs_clear(hard, sizes, lo, hi, indices, complete, centers):
    for i in indices:
        for j in range(i if complete else len(hard)):
            if i == j:
                continue
            if (
                lo[i, 0] < hi[j, 0]
                and hi[i, 0] > lo[j, 0]
                and lo[i, 1] < hi[j, 1]
                and hi[i, 1] > lo[j, 1]
            ):
                return False
            if centers and (
                abs(hard[i, 0] - hard[j, 0]) < (sizes[i, 0] + sizes[j, 0]) * np.float32(0.5)
                and abs(hard[i, 1] - hard[j, 1]) < (sizes[i, 1] + sizes[j, 1]) * np.float32(0.5)
            ):
                return False
    return True


def hard_api_legal(positions, sizes, canvas, moved=None, *, centers=False):
    """Match evaluator float32 boxes for complete audits or incident hard pairs."""
    hard = np.asarray(positions, dtype=np.float32)
    sizes = np.asarray(sizes, dtype=np.float32)
    if hard.ndim != 2 or hard.shape[1] != 2 or sizes.shape != hard.shape:
        raise ValueError("hard positions and sizes must have matching [N, 2] shapes")
    lo, hi = hard - sizes / np.float32(2), hard + sizes / np.float32(2)
    if (
        not np.isfinite(hard).all()
        or not np.isfinite(sizes).all()
        or np.any(lo < 0)
        or np.any(hi > np.asarray(canvas, dtype=np.float32))
    ):
        return False
    # shortcut: incident checks require a legal baseline; use moved=None for complete audits.
    indices = np.arange(len(hard)) if moved is None else np.asarray(moved, dtype=np.int64)
    if moved is not None and (np.any(indices < 0) or np.any(indices >= len(hard))):
        raise IndexError("invalid hard macro index")
    return _pairs_clear(hard, sizes, lo, hi, indices, moved is None, centers)


def separation_matrices(sizes: np.ndarray):
    """Pairwise minimum center separations for non-overlap, as two [n, n] grids.

    ``sep_*[i, j]`` is the half-sum of macro i and j's extent on that axis: two
    macros overlap iff ``|cx_i - cx_j| < sep_x[i, j]`` and likewise on y. Used by
    the legalizer and the 2-opt / relocation passes for conflict checks.
    """
    sep_x_mat = (sizes[:, 0:1] + sizes[:, 0:1].T) / 2  # [n, n]
    sep_y_mat = (sizes[:, 1:2] + sizes[:, 1:2].T) / 2
    return sep_x_mat, sep_y_mat


def _hard_group_is_legal(
    hard_pos: np.ndarray,
    members: np.ndarray,
    targets: np.ndarray,
    hw: np.ndarray,
    hh: np.ndarray,
    *,
    tolerance: float = 1.0e-9,
) -> bool:
    """Check a group against hard macros outside the group."""
    outside = np.ones(hard_pos.shape[0], dtype=bool)
    outside[members] = False
    if not bool(np.any(outside)):
        return True
    other = hard_pos[outside]
    other_hw = hw[outside]
    other_hh = hh[outside]
    dx = np.abs(targets[:, None, 0] - other[None, :, 0])
    dy = np.abs(targets[:, None, 1] - other[None, :, 1])
    separate = (dx + tolerance >= hw[members, None] + other_hw[None, :]) | (
        dy + tolerance >= hh[members, None] + other_hh[None, :]
    )
    return bool(np.all(separate))


def _hard_state_is_legal(
    hard_pos: np.ndarray,
    hw: np.ndarray,
    hh: np.ndarray,
    tolerance: float = 1.0e-9,
) -> bool:
    """Check hard-hard legality for a complete candidate state."""
    for i in range(len(hard_pos)):
        for j in range(i):
            if not (
                abs(hard_pos[i, 0] - hard_pos[j, 0]) + tolerance >= hw[i] + hw[j]
                or abs(hard_pos[i, 1] - hard_pos[j, 1]) + tolerance >= hh[i] + hh[j]
            ):
                return False
    return True


if HAS_NUMBA:
    _pairs_clear = _numba_njit(cache=True)(_pairs_clear)
    _hard_state_is_legal = _numba_njit(cache=True)(_hard_state_is_legal)
