"""Shared transformer proposal and batch data inside immutable leaf/child regions."""

from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
from utils import constants as const


@dataclass
class Candidate:
    indices: np.ndarray
    targets: np.ndarray
    kind: str
    heuristic: float


@dataclass
class HierarchyBatch:
    x: torch.Tensor
    edge_index: torch.Tensor
    edge_weight: torch.Tensor
    group: torch.Tensor
    candidate_group: torch.Tensor
    move_index: torch.Tensor
    move_candidate: torch.Tensor
    move_attr: torch.Tensor
    candidate_attr: torch.Tensor
    num_groups: int

    def to(self, device):
        return HierarchyBatch(
            **{
                f.name: (
                    getattr(self, f.name).to(device) if f.name != "num_groups" else self.num_groups
                )
                for f in fields(self)
            }
        )


def partition_keys(hierarchy, count, n_hard):
    """Assign every macro once; unowned macros get independent context-only graphs."""
    owner = np.full(count, -1, dtype=np.int64)
    child = owner.copy()
    owner[:n_hard] = hierarchy.labels
    child[:n_hard] = hierarchy.subcluster_labels
    for cid, members in hierarchy.cluster_softs.items():
        owner[np.asarray(members, dtype=np.int64)] = cid
    for cid, members in hierarchy.subcluster_softs.items():
        child[np.asarray(members, dtype=np.int64)] = cid
    return [(int(cid), int(child[i])) if cid >= 0 else (-1, i) for i, cid in enumerate(owner)]


def sample_field(field, xy, canvas):
    rows, cols = field.shape
    cells = np.floor(xy / canvas * [cols, rows]).astype(np.int64)
    cells = np.clip(cells, 0, [cols - 1, rows - 1])
    return field[cells[:, 1], cells[:, 0]]


def propose(hierarchy, benchmark, positions, regions, field, units_by_group, gpu=None):
    """Reuse tile-unit eligibility; translate bundles rigidly within existing margins."""
    if hierarchy.location_graph is None:
        raise ValueError("a captured canonical location graph is required")
    canvas = np.array([benchmark.canvas_width, benchmark.canvas_height])
    sizes = benchmark.macro_sizes.numpy().astype(np.float64)
    regions = np.asarray(regions, dtype=np.float64).copy()
    regions[:, :2] = np.maximum(regions[:, :2], sizes / 2)
    regions[:, 2:] = np.minimum(regions[:, 2:], canvas - sizes / 2)
    rows, cols = field.shape
    cell = canvas / [cols, rows]
    yy, xx = np.indices(field.shape)
    cells = np.column_stack(((xx.ravel() + 0.5) * cell[0], (yy.ravel() + 0.5) * cell[1]))
    if gpu is not None:
        return (
            gpu.proposals(units_by_group.values(), positions, regions, cells, field, cell),
            regions,
        )
    graph = hierarchy.location_graph
    result, seen = [], set()

    def add(indices, targets, kind):
        targets = np.asarray(targets, dtype=np.float32).astype(np.float64)
        order = np.argsort(indices, kind="stable")
        indices = np.asarray(indices, dtype=np.int64)[order]
        targets = targets[order]
        if (
            not np.isfinite(targets).all()
            or np.array_equal(targets, positions[indices])
            or not np.all((targets >= regions[indices, :2]) & (targets <= regions[indices, 2:]))
        ):
            return
        key = (tuple(indices), targets.tobytes())
        if key in seen:
            return
        seen.add(key)
        trial = positions.copy()
        trial[indices] = targets
        heuristic = float(
            (
                sample_field(field, targets, canvas)
                - sample_field(field, positions[indices], canvas)
            ).sum()
        )
        for i in indices:
            for j, weight in graph.neighbors(int(i)).items():
                heuristic += (
                    float(weight)
                    * (
                        np.abs(trial[i] - trial[j]).sum()
                        - np.abs(positions[i] - positions[j]).sum()
                    )
                    / canvas.sum()
                )
        result.append(Candidate(indices, targets, kind, heuristic))

    for units in units_by_group.values():
        if not units:
            continue
        centers = np.array([positions[u].mean(axis=0) for u in units])
        for i, unit in enumerate(units):
            lo = centers[i] + np.max(regions[unit, :2] - positions[unit], axis=0)
            hi = centers[i] + np.min(regions[unit, 2:] - positions[unit], axis=0)
            inside = np.flatnonzero(np.all((cells >= lo) & (cells <= hi), axis=1))
            distance = np.sum((cells[inside] - centers[i]) ** 2, axis=1)
            order = np.lexsort((inside, distance, field.ravel()[inside]))
            anchors = cells[inside[order[: const.HIER_GNN_COLD_TARGETS]]]
            shifts = np.array([[cell[0], 0], [-cell[0], 0], [0, cell[1]], [0, -cell[1]]])
            for anchor in np.vstack([anchors, centers[i] + shifts]):
                add(unit, positions[unit] + anchor - centers[i], "relocate")
        pairs = set()
        for i in range(len(units)):
            distance = np.sum((centers - centers[i]) ** 2, axis=1)
            nearest = [j for j in np.argsort(distance, kind="stable") if j != i]
            pairs.update(
                tuple(sorted((i, int(j)))) for j in nearest[: const.HIER_GNN_SWAP_NEIGHBORS]
            )
        for i, j in sorted(pairs):
            delta = centers[j] - centers[i]
            add(
                np.concatenate([units[i], units[j]]),
                np.vstack([positions[units[i]] + delta, positions[units[j]] - delta]),
                "swap",
            )
    return result, regions


def pack(hierarchy, benchmark, positions, regions, field, candidates):
    """Pack all macros without cross-component messages or changes to the source graph."""
    graph = hierarchy.location_graph
    if graph is None:
        raise ValueError("a captured canonical location graph is required")
    count, n_hard = len(positions), benchmark.num_hard_macros
    canvas = np.array([benchmark.canvas_width, benchmark.canvas_height])
    sizes = benchmark.macro_sizes.numpy()
    if (
        np.shape(positions) != (count, 2)
        or np.shape(regions) != (count, 4)
        or np.shape(sizes) != (count, 2)
        or not count
        or np.any(canvas <= 0)
        or np.ndim(field) != 2
        or not np.size(field)
        or not all(np.isfinite(a).all() for a in (positions, regions, field, sizes))
    ):
        raise ValueError("finite macro arrays, regions, and a nonempty field are required")
    keys = partition_keys(hierarchy, count, n_hard)
    lookup = {key: i for i, key in enumerate(sorted(set(keys)))}
    group = np.array([lookup[key] for key in keys], dtype=np.int64)
    bridge = np.zeros(count)
    for roles in (
        hierarchy.bridge_softs,
        hierarchy.subcluster_bridge_softs,
        hierarchy.parent_bridge_softs,
    ):
        bridge[n_hard + np.asarray(list(roles), dtype=np.int64)] = 1
    confidence = np.array([hierarchy.cluster_confidence.get(key[0], 0.0) for key in keys])
    heat = sample_field(field, positions, canvas)
    external = np.zeros((count, 3))
    edges, weights = [], []
    for i in range(count):
        for j, weight in sorted(graph.neighbors(i).items()):
            if not 0 <= j < count or not np.isfinite(weight) or weight < 0:
                raise ValueError("invalid canonical macro adjacency")
            if group[i] == group[j]:
                edges.append((j, i))
                weights.append(weight)
            else:
                external[i, 0] += weight
                external[i, 1:] += weight * (positions[j] - positions[i]) / canvas
    external[:, 1:] /= np.maximum(external[:, :1], 1e-12)
    external[:, 0] = np.log1p(external[:, 0])
    x = np.column_stack(
        [
            positions / canvas,
            sizes / canvas,
            np.arange(count) < n_hard,
            benchmark.macro_fixed.numpy(),
            bridge,
            confidence,
            heat,
            (positions - regions[:, :2]) / canvas,
            (regions[:, 2:] - positions) / canvas,
            external,
        ]
    )
    move_index, move_candidate, move_attr, candidate_group, candidate_attr = [], [], [], [], []
    for c, candidate in enumerate(candidates):
        indices, targets = candidate.indices, candidate.targets
        if (
            not len(indices)
            or len(np.unique(indices)) != len(indices)
            or np.any(indices < 0)
            or np.any(indices >= count)
            or np.shape(targets) != (len(indices), 2)
            or not np.isfinite(targets).all()
            or np.any(group[indices] != group[indices[0]])
        ):
            raise ValueError("each candidate must stay inside one leaf/child partition")
        candidate_group.append(group[indices[0]])
        candidate_attr.append(
            [
                candidate.kind == "relocate",
                candidate.kind == "swap",
                candidate.heuristic,
                np.log1p(len(indices)),
            ]
        )
        move_index.extend(indices)
        move_candidate.extend([c] * len(indices))
        move_attr.extend(
            np.column_stack(
                [
                    (targets - positions[indices]) / canvas,
                    targets / canvas,
                    sample_field(field, targets, canvas),
                ]
            )
        )

    def tensor(value, dtype=torch.float32):
        return torch.as_tensor(np.asarray(value), dtype=dtype)

    return HierarchyBatch(
        tensor(x),
        tensor(edges, torch.long).reshape(-1, 2).T.contiguous(),
        tensor(weights),
        tensor(group, torch.long),
        tensor(candidate_group, torch.long),
        tensor(move_index, torch.long),
        tensor(move_candidate, torch.long),
        tensor(move_attr).reshape(-1, 5),
        tensor(candidate_attr).reshape(-1, 4),
        len(lookup),
    )


def mean_pool(values, index, count):
    weight = values.new_ones(len(index))
    total = values.new_zeros((count, values.shape[1])).index_add_(
        0, index, values * weight[:, None]
    )
    divisor = values.new_zeros(count).index_add_(0, index, weight).clamp_min(1e-12)
    return total / divisor[:, None]
