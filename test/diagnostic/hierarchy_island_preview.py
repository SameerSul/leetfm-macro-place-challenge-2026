"""Exact island-metric reuse for offline previews of one immutable floor."""

from types import FunctionType

import numpy as np

from placer.local_search.hierarchy_quality import hierarchy_island_metrics


def _nearest(values, count):
    """Keep the scalar reference's stable ties without sorting a whole distance row."""
    boundary = np.partition(values, count - 1)[count - 1]
    lower = np.flatnonzero(values < boundary)
    lower = lower[np.argsort(values[lower], kind="stable")]
    tied = np.flatnonzero(values == boundary)[: count - len(lower)]
    return np.r_[lower, tied]


def _signature(clusters):
    return tuple(
        (int(cid), tuple(np.asarray(members, dtype=np.int64).reshape(-1)))
        for cid, members in clusters.items()
    )


class CachedIslandMetrics:
    """Reuse unchanged geometric neighbors; these never create hierarchy edges."""

    def __init__(self, hard_xy, clusters, hard_sizes, canvas_width, canvas_height):
        self.hard = np.array(hard_xy, dtype=np.float64, copy=True)
        self.sizes = np.array(hard_sizes, dtype=np.float64, copy=True)
        if self.hard.ndim != 2 or self.hard.shape[1] != 2 or self.sizes.shape != self.hard.shape:
            raise ValueError("matching hard position and size arrays are required")
        self.canvas = (float(canvas_width), float(canvas_height))
        self.diagonal = max(float(np.hypot(*self.canvas)), 1e-12)
        self.signature = _signature(clusters)
        self.baseline = hierarchy_island_metrics(
            self.hard,
            np.empty((0, 2)),
            clusters,
            {},
            self.sizes,
            *self.canvas,
            diagnostics=False,
        )
        count = len(self.hard)
        self.labels = np.full(count, -1, dtype=np.int64)
        self.members = {}
        disjoint = True
        for cid, values in self.signature:
            members = np.asarray(values, dtype=np.int64)
            members = members[(members >= 0) & (members < count)]
            if len(members):
                disjoint &= len(np.unique(members)) == len(members) and np.all(
                    self.labels[members] < 0
                )
                self.members[cid] = members
                self.labels[members] = cid
        self.clustered = np.flatnonzero(self.labels >= 0)
        self.neighbors = np.full((count, 4), -1, dtype=np.int64)
        self.boundary = np.full(count, np.inf)
        self.last_neighbor = np.full(count, -1, dtype=np.int64)
        self.counts = np.zeros(count, dtype=np.int64)
        self.impurity = np.zeros(count)
        self.safe_radius = np.sqrt(np.finfo(np.float64).max) / 4
        self.enabled = bool(
            disjoint
            and np.isfinite(self.hard).all()
            and np.all(np.abs(self.hard) <= self.safe_radius)
        )
        if self.enabled:
            for macro in self.clustered:
                cid = int(self.labels[macro])
                k = min(4, len(self.members[cid]) - 1, len(self.clustered) - 1)
                self.counts[macro] = k
                if k <= 0:
                    continue
                delta = self.hard[self.clustered] - self.hard[macro]
                distance = np.sum(delta * delta, axis=1)
                distance[self.clustered == macro] = np.inf
                selected = _nearest(distance, k)
                neighbors = self.clustered[selected]
                self.neighbors[macro, :k] = neighbors
                self.boundary[macro] = distance[selected[-1]]
                self.last_neighbor[macro] = neighbors[-1]
                self.impurity[macro] = float(np.mean(self.labels[neighbors] != cid))
            for cid, members in self.members.items():
                assert (
                    float(self.impurity[members].max()) == self.baseline[cid]["neighbor_impurity"]
                )
        arrays = [
            self.hard,
            self.sizes,
            self.labels,
            self.clustered,
            self.neighbors,
            self.boundary,
            self.last_neighbor,
            self.counts,
            self.impurity,
            *self.members.values(),
        ]
        for value in arrays:
            value.setflags(write=False)
        self.stats = dict(
            calls=0,
            fallback_calls=0,
            cache_bytes=sum(a.nbytes for a in arrays),
            max_recomputed_neighborhoods=0,
            max_distance_elements=len(self.clustered),
        )

    def __call__(
        self,
        hard_xy,
        soft_xy,
        clusters,
        cluster_softs,
        hard_sizes,
        canvas_width,
        canvas_height,
        cluster_ids=None,
        *,
        diagnostics=True,
    ):
        hard = np.asarray(hard_xy, dtype=np.float64)
        self.stats["calls"] += 1
        if (
            diagnostics
            or not self.enabled
            or hard.shape != self.hard.shape
            or _signature(clusters) != self.signature
            or not np.array_equal(np.asarray(hard_sizes, dtype=np.float64), self.sizes)
            or (float(canvas_width), float(canvas_height)) != self.canvas
            or not np.isfinite(hard).all()
            or np.any(np.abs(hard) > self.safe_radius)
        ):
            self.stats["fallback_calls"] += 1
            return hierarchy_island_metrics(
                hard_xy,
                soft_xy,
                clusters,
                cluster_softs,
                hard_sizes,
                canvas_width,
                canvas_height,
                cluster_ids,
                diagnostics=diagnostics,
            )
        moved = np.flatnonzero(np.any(hard != self.hard, axis=1))
        moved = moved[self.labels[moved] >= 0]
        affected = np.isin(self.neighbors, moved).any(axis=1)
        affected[moved] = True
        for macro in moved:
            delta = self.hard[self.clustered] - hard[macro]
            distance = np.sum(delta * delta, axis=1)
            rows = self.clustered
            better = (distance < self.boundary[rows]) | (
                (distance == self.boundary[rows]) & (macro < self.last_neighbor[rows])
            )
            affected[rows] |= better & (self.counts[rows] > 0)
        values = self.impurity.copy()
        recompute = np.flatnonzero(affected & (self.counts > 0))
        self.stats["max_recomputed_neighborhoods"] = max(
            self.stats["max_recomputed_neighborhoods"], len(recompute)
        )
        for macro in recompute:
            delta = hard[self.clustered] - hard[macro]
            distance = np.sum(delta * delta, axis=1)
            distance[self.clustered == macro] = np.inf
            nearest = self.clustered[_nearest(distance, int(self.counts[macro]))]
            values[macro] = float(np.mean(self.labels[nearest] != self.labels[macro]))
        selected = None if cluster_ids is None else set(map(int, cluster_ids))
        changed = set(map(int, self.labels[moved]))
        result = {}
        for cid, members in self.members.items():
            if selected is not None and cid not in selected:
                continue
            row = dict(self.baseline[cid])
            if cid in changed:
                points = hard[members]
                distances = np.linalg.norm(points - np.mean(points, axis=0), axis=1)
                lo = np.min(points - 0.5 * self.sizes[members], axis=0)
                hi = np.max(points + 0.5 * self.sizes[members], axis=0)
                row["spread"] = float(np.max(distances)) / self.diagonal
                row["bbox_span"] = float(np.linalg.norm(hi - lo)) / self.diagonal
            row["neighbor_impurity"] = float(values[members].max())
            result[cid] = row
        return result


def cached_contract(data, benchmark, hard_xy):
    """Keep the original contract's code/closure and replace one private global."""
    from replay_cluster_tiles import contract_for

    original = contract_for(data, benchmark)
    cache = CachedIslandMetrics(
        hard_xy,
        data["hierarchy"].clusters,
        benchmark.macro_sizes.numpy()[: benchmark.num_hard_macros],
        benchmark.canvas_width,
        benchmark.canvas_height,
    )
    namespace = dict(original.__globals__, hierarchy_island_metrics=cache)
    return FunctionType(
        original.__code__, namespace, original.__name__, original.__defaults__, original.__closure__
    )
