"""Read-only endpoint pressure features for offline hierarchy diagnostics."""

from copy import copy

import numpy as np

from placer.local_search.cluster_tile_rearrange import _tail_view, _unit_pressure
from placer.plc.placement import _ensure_pos_cache


class EndpointPressure:
    """Compare exact wirelength and frozen-tail density/congestion contributions."""

    def __init__(self, scorer, positions):
        self.modules = np.asarray(scorer.hard_indices + scorer.soft_indices, dtype=np.int64)
        self.positions = np.asarray(positions, dtype=np.float64).copy()
        if self.positions.shape != (len(self.modules), 2) or not np.isfinite(self.positions).all():
            raise ValueError("finite baseline positions are required for every macro")
        if not np.array_equal(_ensure_pos_cache(scorer.plc)[self.modules], self.positions):
            raise ValueError("the prepared scorer must match the baseline positions")
        self.scorer = copy(scorer)
        self.scorer.plc = copy(scorer.plc)
        self.scorer.plc._global_pos_cache = _ensure_pos_cache(scorer.plc).copy()
        self.scorer.plc._cong_cache = dict(scorer.plc._cong_cache)
        self.scorer._touched_cache_many = dict(scorer._touched_cache_many)
        self.view = _tail_view(self.scorer)
        self.baseline = {}
        # shortcut: one immutable floor snapshot; rebuild after a committed move.

    def _components(self, indices):
        scorer = self.scorer
        modules = self.modules[indices]
        nets = scorer._touched_nets_many(modules)
        wirelength = (
            float(scorer._compute_per_net_hpwl_subset(nets) @ scorer.net_weights[nets])
            / scorer.wl_normalizer
        )
        density = 0.0
        for index, module in zip(indices, modules):
            cells, area = scorer._macro_occ(int(module), *self.positions[index])
            density += float(area @ self.view["density"][cells])
        pressure = _unit_pressure(scorer, indices, self.positions, self.view)
        return np.array([wirelength, density, pressure - density])

    def __call__(self, indices, targets):
        indices = np.asarray(indices)
        targets = np.asarray(targets, dtype=np.float64)
        if (
            indices.ndim != 1
            or not len(indices)
            or not np.issubdtype(indices.dtype, np.integer)
            or len(np.unique(indices)) != len(indices)
            or np.any((indices < 0) | (indices >= len(self.positions)))
            or targets.shape != (len(indices), 2)
            or not np.isfinite(targets).all()
            or not np.array_equal(targets, targets.astype(np.float32).astype(np.float64))
        ):
            raise ValueError("unique macro indices and finite float32 API targets are required")
        key = tuple(map(int, indices))
        if key not in self.baseline:
            self.baseline[key] = self._components(indices)
        modules = self.modules[indices]
        positions = self.positions[indices].copy()
        cache = _ensure_pos_cache(self.scorer.plc)
        self.positions[indices] = targets
        cache[modules] = targets
        try:
            result = self.baseline[key] - self._components(indices)
            if not np.isfinite(result).all():
                raise ValueError("nonfinite endpoint pressure features")
            return result
        finally:
            self.positions[indices] = positions
            cache[modules] = positions
