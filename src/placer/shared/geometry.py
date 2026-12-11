"""Small shared geometry helpers for placement math."""

import numpy as np


def hard_api_legal(positions, sizes, canvas, moved=None):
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
    overlap = np.all((lo[indices, None] < hi[None]) & (hi[indices, None] > lo[None]), axis=2)
    overlap[np.arange(len(indices)), indices] = False
    return not bool(overlap.any())


def separation_matrices(sizes: np.ndarray):
    """Pairwise minimum center separations for non-overlap, as two [n, n] grids.

    ``sep_*[i, j]`` is the half-sum of macro i and j's extent on that axis: two
    macros overlap iff ``|cx_i - cx_j| < sep_x[i, j]`` and likewise on y. Used by
    the legalizer and the 2-opt / relocation passes for conflict checks.
    """
    sep_x_mat = (sizes[:, 0:1] + sizes[:, 0:1].T) / 2  # [n, n]
    sep_y_mat = (sizes[:, 1:2] + sizes[:, 1:2].T) / 2
    return sep_x_mat, sep_y_mat
