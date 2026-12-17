"""CUDA proposal features and spatial attention for one immutable hierarchy."""

from pathlib import Path

import numpy as np
import torch

from placer.learning.hierarchy_data import Candidate, pack
from placer.learning.hierarchy_transformer import attention_buckets
from placer.learning.spatial import SpatialTransformer, incident_nets
from placer.shared.cuda import CudaReplay, available, launch
from utils import constants as const

SOURCE = Path(__file__).with_name("spatial.cu")


def cuda_ranking(model):
    if not isinstance(model, SpatialTransformer):
        return None
    device = next(model.parameters()).device
    if (
        available(device)
        and const.HIER_SPATIAL_NEIGHBORS == 16
        and 0 < const.HIER_GNN_COLD_TARGETS <= 4
        and 0 < const.HIER_GNN_SWAP_NEIGHBORS <= 4
    ):
        return CudaRanking(device)
    return None


class CudaRanking:
    def __init__(self, device):
        self.device = device
        self.batch = None
        self.encoder = CudaReplay(device)

    def attention(self, model, batch, ids, shared, queries, nodes):
        count = ids.numel()
        features = queries.new_empty((*ids.shape, 20))
        dot = queries.new_empty((*ids.shape, 2))
        launch(
            SOURCE,
            "relations",
            (count + 127) // 128,
            128,
            batch.x,
            batch.group,
            batch.move_index,
            batch.move_attr,
            ids,
            shared,
            queries,
            nodes,
            features,
            dot,
            count,
        )
        logits = dot + model.geometry(features)
        logits.masked_fill_((ids < 0)[..., None], torch.finfo(logits.dtype).min)
        null = torch.zeros_like(logits[:, :, :1])
        weights = torch.cat([logits, null], dim=2).softmax(dim=2)
        context = queries.new_empty((*ids.shape[:2], 32))
        launch(
            SOURCE,
            "context",
            (context.numel() + 127) // 128,
            128,
            ids,
            nodes,
            weights,
            context,
            context.numel(),
        )
        return context, weights[:, :, :-1]

    def tensor(self, array, dtype=torch.float64):
        return torch.as_tensor(array, device=self.device, dtype=dtype).contiguous()

    def proposals(self, groups, xy, regions, cells, field, cell):
        """Pack relocations then unique swaps within each partition in source order."""
        units = [u for group in groups for u in group]
        if not units:
            return []
        sizes = np.array(list(map(len, units)))
        starts = sizes.cumsum() - sizes
        members = np.concatenate(units)
        centers = xy[members[starts]].copy()
        for i in np.flatnonzero(sizes > 1):
            centers[i] = xy[units[i]].mean(0)
        lo = centers + np.maximum.reduceat(regions[members, :2] - xy[members], starts, axis=0)
        hi = centers + np.minimum.reduceat(regions[members, 2:] - xy[members], starts, axis=0)
        lengths = np.array(list(map(len, groups)))
        ends = lengths.cumsum()
        spans = np.repeat(np.column_stack((ends - lengths, ends)), lengths, axis=0)
        chosen = self.destinations(centers, lo, hi, spans, cells, field)
        cold = const.HIER_GNN_COLD_TARGETS
        shifts = np.array([[cell[0], 0], [-cell[0], 0], [0, cell[1]], [0, -cell[1]]])
        anchors = np.concatenate((cells[chosen[:, :cold]], centers[:, None] + shifts), axis=1)
        src, slot = np.nonzero(np.column_stack((chosen[:, :cold] >= 0, np.ones((len(units), 4)))))
        a, k = np.nonzero(chosen[:, cold:] >= 0)
        pairs = np.column_stack((a, chosen[a, cold + k]))
        pairs.sort(axis=1)
        left, right = np.unique(pairs, axis=0).T
        first = np.r_[src, left]
        second = np.r_[src, right]
        swap = first != second
        order = np.argsort(spans[first, 0], kind="stable")
        first, second, swap = first[order], second[order], swap[order]
        lengths = sizes[first] + swap * sizes[second]
        offsets = np.r_[0, lengths.cumsum()]
        rows = np.repeat(np.arange(len(first)), lengths)
        local = np.arange(len(rows)) - offsets[rows]
        other = local >= sizes[first[rows]]
        unit = np.where(other, second[rows], first[rows])
        idx = members[starts[unit] + local - other * sizes[first[rows]]]
        delta = centers[second] - centers[first]
        targets = xy[idx] + np.where(other[:, None], -delta[rows], delta[rows])
        reloc = ~swap[rows]
        anchor = anchors[src, slot][order[rows[reloc]]]
        targets[reloc] = xy[idx[reloc]] + anchor - centers[unit[reloc]]
        targets = targets.astype(np.float32).astype(np.float64)
        valid = np.all((targets >= regions[idx, :2]) & (targets <= regions[idx, 2:]), axis=1)
        valid &= np.isfinite(targets).all(axis=1)
        keep = np.logical_and.reduceat(valid, offsets[:-1])
        keep &= np.logical_or.reduceat(np.any(targets != xy[idx], axis=1), offsets[:-1])
        by_member = np.lexsort((idx, rows))
        idx, targets = idx[by_member], targets[by_member]
        seen, result = set(), []
        for i in np.flatnonzero(keep):
            part = slice(offsets[i], offsets[i + 1])
            key = (idx[part].tobytes(), targets[part].tobytes())
            if key not in seen:
                seen.add(key)
                result.append(
                    Candidate(idx[part], targets[part], "swap" if swap[i] else "relocate", 0.0)
                )
        return result

    def destinations(self, centers, lo, hi, spans, cells, field):
        count = len(centers)
        cold, swaps = const.HIER_GNN_COLD_TARGETS, const.HIER_GNN_SWAP_NEIGHBORS
        out = torch.empty((count, cold + swaps), dtype=torch.int32, device=self.device)
        launch(
            SOURCE,
            "destinations",
            (count + 127) // 128,
            128,
            self.tensor(centers),
            self.tensor(lo),
            self.tensor(hi),
            self.tensor(spans, torch.int32),
            self.tensor(cells),
            self.tensor(field),
            out,
            count,
            len(cells),
            cold,
            swaps,
        )
        return out.cpu().numpy()

    def initialize(self, hierarchy, benchmark, xy, boxes, field):
        base = pack(hierarchy, benchmark, xy, boxes, field, [])
        graph = hierarchy.location_graph
        edges = [graph.neighbors(i) for i in range(len(xy))]
        nets = incident_nets(graph)
        if len(nets) != len(xy):
            raise ValueError("capture and batch must have identical macro counts")

        def offsets(rows):
            return self.tensor(np.cumsum([0, *map(len, rows)]), torch.long)

        self.offsets = offsets(edges)
        self.neighbors = self.tensor([j for row in edges for j in row], torch.long)
        self.weights = self.tensor([v for row in edges for v in row.values()])
        self.net_starts = offsets(nets)
        self.nets = self.tensor([j for row in nets for j in sorted(row)], torch.long)
        self.batch = base.to(self.device)
        self.buckets = attention_buckets(self.batch)
        self.canvas = self.tensor([benchmark.canvas_width, benchmark.canvas_height])
        self.boxes = self.tensor(boxes)
        self.groups = base.group.numpy()
        self.group_order = self.tensor(np.argsort(self.groups, kind="stable"), torch.long)
        self.group_starts = self.tensor(np.r_[0, np.bincount(self.groups).cumsum()], torch.long)
        external = [
            (i, j, w)
            for i, row in enumerate(edges)
            for j, w in sorted(row.items())
            if self.groups[i] != self.groups[j]
        ]
        if external:
            i, j, w = zip(*external)
            self.src = self.tensor(i, torch.long)
            self.dst = self.tensor(j, torch.long)
            self.weight = self.tensor(w)
            self.lengths = self.tensor(np.bincount(i, minlength=len(xy)), torch.long)
            self.total = torch.segment_reduce(self.weight, "sum", lengths=self.lengths).clamp_min(
                1e-12
            )
        else:
            self.src = None

    @torch.inference_mode()
    def order(self, model, hierarchy, benchmark, xy, boxes, field, moves, cell=None):
        if self.batch is None:
            self.initialize(hierarchy, benchmark, xy, boxes, field)
        batch = self.batch
        count = len(moves)
        lengths = np.array([len(m.indices) for m in moves])
        member = np.concatenate([m.indices for m in moves])
        starts = np.r_[0, lengths.cumsum()]
        rows = np.repeat(np.arange(count), lengths)
        targets = np.concatenate([m.targets for m in moves])
        if (
            not lengths.all()
            or np.any(member < 0)
            or np.any(member >= len(xy))
            or targets.shape != (len(member), 2)
            or not np.isfinite(targets).all()
            or np.any((np.diff(rows) == 0) & (np.diff(member) <= 0))
            or np.any(self.groups[member] != self.groups[member[starts[:-1]]][rows])
        ):
            raise ValueError("invalid CUDA candidate or partition")
        self.move_starts = starts = self.tensor(starts, torch.long)
        pos, target, heat = self.tensor(xy), self.tensor(targets), self.tensor(field)
        canvas, bounds = self.canvas, self.boxes
        grid = self.tensor(field.shape[::-1])

        def sample(points):
            idx = (points / canvas * grid).floor().clamp_min_(0).minimum(grid - 1).long()
            return heat[idx[:, 1], idx[:, 0]]

        batch.move_index = idx = self.tensor(member, torch.long)
        batch.move_candidate = self.tensor(rows, torch.long)
        batch.candidate_group = batch.group[idx[starts[:-1]]]
        current, future = sample(pos), sample(target)
        batch.x[:, :2] = pos / canvas
        batch.x[:, 8] = current
        batch.x[:, 9:11] = (pos - bounds[:, :2]) / canvas
        batch.x[:, 11:13] = (bounds[:, 2:] - pos) / canvas
        if self.src is not None:
            shift = self.weight[:, None] * (pos[self.dst] - pos[self.src]) / canvas
            batch.x[:, 14:] = (
                torch.segment_reduce(shift, "sum", lengths=self.lengths) / self.total[:, None]
            )
        batch.move_attr = torch.cat(
            ((target - pos[idx]) / canvas, target / canvas, future[:, None]), 1
        ).float()
        swap = np.array([m.kind == "swap" for m in moves])
        batch.candidate_attr = self.tensor(
            np.column_stack((~swap, swap, np.zeros(count), np.log1p(lengths))), torch.float32
        )
        launch(
            SOURCE,
            "features",
            (count + 127) // 128,
            128,
            starts,
            idx,
            target,
            pos,
            self.offsets,
            self.neighbors,
            self.weights,
            future - current[idx],
            batch.candidate_attr,
            count,
            float(benchmark.canvas_width + benchmark.canvas_height),
        )
        ids = torch.empty((len(idx), 2, 16), device=self.device, dtype=torch.long)
        shared = torch.empty_like(ids, dtype=torch.bool)
        launch(
            SOURCE,
            "nearest",
            (2 * len(idx) + 127) // 128,
            128,
            batch.x[:, :2].double() * canvas,
            batch.x[:, 2:4].double() * canvas,
            batch.move_attr[:, 2:4].double() * canvas,
            idx,
            batch.move_candidate,
            starts,
            self.net_starts,
            self.nets,
            ids,
            shared,
            len(xy),
            len(idx),
        )
        model._layouts[id(batch)] = (batch, self.buckets)
        try:
            # The one-shot exact pass cannot amortize graph capture.
            fused = (
                cell is not None
                and not model.training
                and model.heads == 2
                and model.qkv.in_features == 32
                and model.qkv.weight.dtype == torch.float32
                and not torch.is_autocast_enabled()
                and const.HIER_SPATIAL_FREQUENCIES == (1, 4, 16)
            )
            cost = -model(batch, ids, shared, cuda=self if fused else None)
        finally:
            model._layouts.pop(id(batch), None)
        if cell is not None:
            gap = torch.maximum(bounds[idx, :2] - target, target - bounds[idx, 2:])
            outside = (gap.clamp_min(0) / self.tensor(cell)).sum(1)
            cost = cost + const.HIER_MARGIN_LOGIT_PENALTY * torch.segment_reduce(
                outside, "sum", offsets=starts
            )
        if cost.shape != (count,) or not torch.isfinite(cost).all():
            raise ValueError("invalid CUDA transformer scores")
        return cost.argsort(stable=True).cpu().numpy()
