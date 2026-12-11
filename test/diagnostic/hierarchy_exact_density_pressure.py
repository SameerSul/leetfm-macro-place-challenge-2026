"""Offline endpoint pressure with the changing density tail computed exactly."""

import numpy as np
import torch

from hierarchy_endpoint_cached import CachedEndpointPressure
from placer.scoring.incremental import _group_density_cost_jit


class ExactDensityEndpointPressure(CachedEndpointPressure):
    """Replace only density, using private scratch for one immutable floor snapshot."""

    @torch.no_grad()
    def __init__(self, scorer, positions, units, *, device="cpu"):
        super().__init__(scorer, positions, units, device=device)
        self.density_base = np.array(scorer.grid_occupied, dtype=np.float64, copy=True)
        self.density_order = np.argsort(self.density_base)[::-1].copy()
        self.density_half = np.array(
            [scorer._dens_half[int(m)] for m in scorer.hard_indices + scorer.soft_indices]
        )
        self.density_shape = (scorer.dens_grid_row, scorer.dens_grid_col)
        self.density_cell = (scorer.dens_grid_w, scorer.dens_grid_h, scorer.dens_grid_area)
        cells = len(self.density_base)
        self.density_count = cells if cells < 10 else cells // 10
        occupied = self.density_base[self.density_base != 0]
        if not len(occupied):
            self.density_baseline = 0.0
        elif cells < 10:
            self.density_baseline = 0.5 * float(occupied.mean() / scorer.dens_grid_area)
        else:
            count = min(self.density_count, len(occupied))
            top = np.partition(occupied, len(occupied) - count)[-count:]
            self.density_baseline = (
                0.5 * float(top.sum()) / scorer.dens_grid_area / self.density_count
            )
        self.density_scratch = (
            np.zeros(cells, dtype=np.int64),
            np.empty(cells, dtype=np.float64),
            np.empty(cells, dtype=np.int64),
            np.empty(2 * cells, dtype=np.float64),
        )
        for value in [self.density_base, self.density_order, self.density_half]:
            value.setflags(write=False)
        self.stats.update(
            density_query_rows=0,
            density_scratch_bytes=sum(value.nbytes for value in self.density_scratch),
            density_grid_cells=cells,
        )

    @torch.no_grad()
    def __call__(self, index, points):
        output = super().__call__(index, points)
        index = np.asarray(index)
        points = torch.as_tensor(points, dtype=torch.float64, device="cpu").numpy()
        positions, centers, canvas = (
            self.macro_position.numpy(),
            self.centers.numpy(),
            self.canvas.numpy(),
        )
        width, height, area = self.density_cell
        rows, columns = self.density_shape
        for row, (query, point) in enumerate(zip(index, points)):
            source, partner = map(int, query[:2])
            first = self.units[source]
            if partner >= 0:
                second = self.units[partner]
                indices = np.r_[first, second]
                targets = np.vstack(
                    [
                        positions[first] + centers[partner] - centers[source],
                        positions[second] + centers[source] - centers[partner],
                    ]
                )
            else:
                indices = first
                targets = positions[first] + point * canvas - centers[source]
            order = np.argsort(indices, kind="stable")
            indices = indices[order]
            targets = targets.astype(np.float32).astype(np.float64)[order]
            value = float(
                _group_density_cost_jit(
                    positions[indices],
                    targets,
                    self.density_half[indices],
                    self.density_base,
                    self.density_base,
                    self.density_order,
                    self.density_count,
                    area,
                    width,
                    height,
                    rows,
                    columns,
                    *self.density_scratch,
                )
            )
            if len(self.density_base) < 10:
                nonzero = np.count_nonzero(self.density_scratch[1])
                value = value * len(self.density_base) / nonzero if nonzero else 0.0
            output[row, 1] = 0.5 * (self.density_baseline - value)
        if not torch.isfinite(output).all():
            raise ValueError("nonfinite exact-density endpoint features")
        self.stats["density_query_rows"] += len(index)
        return output
