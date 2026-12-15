"""Offline endpoint attention over physical neighbors, independent of hierarchy edges."""

import numpy as np
from numba import njit
import torch
from torch import nn
from torch.nn import functional as F

from placer.learning.hierarchy_data import mean_pool
from placer.learning.hierarchy_transformer import HierarchyTransformer
from utils import constants as const


@njit(cache=True)
def _nearest(xy, size, endpoints, moved, candidates, count, k):
    """Scan rectangles with bounded storage. Equal clearances keep macro index order."""
    result = np.full((len(moved), 2, k), -1, dtype=np.int64)
    excluded = np.full(len(xy), -1, dtype=np.int64)
    order = np.argsort(candidates)
    start = 0
    for c in range(count):
        stop = start
        while stop < len(order) and candidates[order[stop]] == c:
            excluded[moved[order[stop]]] = c
            stop += 1
        for row in order[start:stop]:
            for side in range(2):
                best = np.full(k, np.inf)
                ids = result[row, side]
                for j in range(len(xy)):
                    if excluded[j] == c:
                        continue
                    distance = 0.0
                    for axis in range(2):
                        delta = abs(xy[j, axis] - endpoints[row, side, axis])
                        gap = delta - (size[j, axis] + size[moved[row], axis]) / 2
                        distance += max(gap, 0.0) ** 2
                    if distance >= best[-1]:
                        continue
                    at = k - 1
                    while at and distance < best[at - 1]:
                        best[at], ids[at] = best[at - 1], ids[at - 1]
                        at -= 1
                    best[at], ids[at] = distance, j
        start = stop
    return result


def incident_nets(graph):
    """Include high-fanout nets and repeated pins without expanding cliques."""
    nets = [set() for _ in graph.macros]
    cache = graph.wl_cache
    for ref, net in zip(cache["ref_idx"], cache["pin_to_net"], strict=True):
        macro = graph.module_to_placement.get(int(ref))
        if macro is not None:
            nets[macro].add(int(net))
    return nets


def neighborhoods(batch, canvas):
    """Use physical distances on the archived normalized snapshot, including rectangular dies."""
    canvas = np.asarray(canvas, dtype=np.float64)
    x = batch.x.detach().cpu().double().numpy()
    attr = batch.move_attr.detach().cpu().double().numpy()
    moved = batch.move_index.cpu().numpy()
    candidates = batch.move_candidate.cpu().numpy()
    count = len(batch.candidate_group)
    k = const.HIER_SPATIAL_NEIGHBORS
    if (
        canvas.shape != (2,)
        or not np.isfinite(canvas).all()
        or np.any(canvas <= 0)
        or x.shape != (len(x), 16)
        or not np.isfinite(x).all()
        or np.any(x[:, 2:4] <= 0)
        or attr.shape != (len(moved), 5)
        or not np.isfinite(attr).all()
        or moved.shape != (len(moved),)
        or candidates.shape != moved.shape
        or moved.dtype != np.int64
        or candidates.dtype != np.int64
        or np.any((moved < 0) | (moved >= len(x)))
        or np.any((candidates < 0) | (candidates >= count))
        or k < 1
    ):
        raise ValueError("invalid spatial geometry or candidate indices")
    xy, size = x[:, :2] * canvas, x[:, 2:4] * canvas
    endpoints = np.stack([xy[moved], attr[:, 2:4] * canvas], axis=1)
    ids = _nearest(xy, size, endpoints, moved, candidates, count, k)
    return torch.as_tensor(ids, device=batch.x.device)


def shared_nets(batch, ids, graph):
    """Flag each moved-member/neighbor pair independently, even in swaps."""
    nets = incident_nets(graph)
    if len(nets) != len(batch.x):
        raise ValueError("capture and batch must have identical macro counts")
    flags = np.fromiter(
        (
            j >= 0 and not nets[i].isdisjoint(nets[j])
            for i, neighbors in zip(batch.move_index.tolist(), ids.flatten(1).tolist(), strict=True)
            for j in neighbors
        ),
        dtype=np.bool_,
    )
    return torch.as_tensor(flags, device=ids.device).reshape_as(ids)


class SpatialTransformer(HierarchyTransformer):
    """Train a separate cross-attention block on top of the hierarchy encoder."""

    def __init__(self):
        super().__init__()
        width = const.HIER_GNN_WIDTH
        self.heads = const.HIER_TRANSFORMER_HEADS
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.geometry = nn.Linear(8 + 4 * len(const.HIER_SPATIAL_FREQUENCIES), self.heads)
        self.output = nn.Linear(width, width, bias=False)
        nn.init.zeros_(self.output.weight)

    def forward(self, batch, ids, shared):
        h = self.encode(batch)
        change, _ = spatial_attention(self, batch, h, ids, shared)
        return score(self, batch, h, change)


def spatial_attention(model, batch, h, ids, shared=None):
    """The frozen reference borrows projections. The learned model owns its projections."""
    learned = isinstance(model, SpatialTransformer)
    if learned and (shared is None or shared.shape != ids.shape or shared.dtype != torch.bool):
        raise ValueError("a Boolean shared-net flag is required for each neighbor")
    block = model if learned else model.blocks[-1]
    moved = batch.move_index
    source = batch.x[moved]
    target = source.clone()
    target[:, :2] = batch.move_attr[:, 2:4]
    target[:, 8] = batch.move_attr[:, 4]
    target[:, 9:11] += batch.move_attr[:, :2]
    target[:, 11:13] -= batch.move_attr[:, :2]
    shift = model.input(target).relu() - model.input(source).relu()
    endpoints = torch.stack([h[moved], h[moved] + shift], dim=1)
    q = block.qkv(block.norm(endpoints)).chunk(3, dim=-1)[0]
    _, key, value = block.qkv(block.norm(h)).chunk(3, dim=-1)
    width = h.shape[-1] // block.heads
    q = q.unflatten(-1, (block.heads, width))
    keys = ids.clamp_min(0)
    k = key.unflatten(-1, (block.heads, width))[keys]
    logits = (q[:, :, None] * k).sum(-1) / width**0.5

    xy = torch.stack([source[:, :2], target[:, :2]], dim=1)
    other = batch.x[keys]
    delta = other[..., :2] - xy[:, :, None]
    extent = (source[:, None, None, 2:4] + other[..., 2:4]) / 2
    gap = delta.abs() / extent.clamp_min(1e-12) - 1
    overlap = (-gap).relu()
    frequencies = delta.new_tensor(const.HIER_SPATIAL_FREQUENCIES)
    phase = 2 * torch.pi * delta[..., None] * frequencies
    same = batch.group[keys] == batch.group[moved, None, None]
    if learned:
        relations = torch.cat(
            [
                delta,
                gap.relu().log1p(),
                overlap,
                same[..., None],
                shared[..., None],
                phase.cos().flatten(-2),
                phase.sin().flatten(-2),
            ],
            dim=-1,
        )
        logits = logits + model.geometry(relations)
    else:
        proximity = phase.cos().mean((-1, -2)) - gap.relu().sum(-1).log1p()
        prior = proximity + overlap.mean(-1) + same * np.log(2.0)
        logits = logits + prior[..., None]
    valid = ids >= 0
    logits = logits.masked_fill(~valid[..., None], torch.finfo(logits.dtype).min)
    # A zero-value key lets a single neighbor's influence vary with distance.
    null = torch.zeros_like(logits[:, :, :1])
    weights = torch.cat([logits, null], dim=2).softmax(dim=2)[:, :, :-1]
    v = value.unflatten(-1, (block.heads, width))[keys]
    context = (weights[..., None] * v).sum(2).flatten(-2)
    change = F.linear(context[:, 1] - context[:, 0], block.output.weight)
    return change, weights


def score(model, batch, h, change):
    """Apply the spatial residual before pooling complete moves. Ownership stays immutable."""
    context = mean_pool(h, batch.group, batch.num_groups)
    moves = model.move(torch.cat([h[batch.move_index] + change, batch.move_attr], dim=1))
    moves = mean_pool(moves, batch.move_candidate, len(batch.candidate_group))
    features = torch.cat([moves, context[batch.candidate_group], batch.candidate_attr], dim=1)
    return model.head(features).squeeze(1)


@torch.no_grad()
def explain(model, batch, h, ids, graph, canvas, shared=None):
    """Mask one neighbor in both endpoint lists for every constituent of one candidate."""
    if len(batch.candidate_group) != 1:
        raise ValueError("select exactly one candidate to explain")
    change, weights = spatial_attention(model, batch, h, ids, shared)
    full = score(model, batch, h, change).item()
    moved = batch.move_index.tolist()
    nets = incident_nets(graph)
    endpoints = torch.stack([batch.x[moved, :2], batch.move_attr[:, 2:4]], dim=1).double()
    scale = endpoints.new_tensor(canvas)
    rows = []
    for neighbor in ids[ids >= 0].unique().tolist():
        mask = ids == neighbor
        without, _ = spatial_attention(model, batch, h, ids.masked_fill(mask, -1), shared)
        masked = score(model, batch, h, without).item()
        mass = (weights.mean(-1) * mask).sum(2).mean(0)
        extent = (batch.x[moved, 2:4].double() + batch.x[neighbor, 2:4].double()) / 2
        gaps = ((endpoints - batch.x[neighbor, :2]).abs() - extent[:, None]).relu()
        nearest = (gaps * scale).norm(dim=-1).amin(0)
        rows.append(
            dict(
                index=neighbor,
                name=graph.macros[neighbor].name,
                same_partition=bool(batch.group[neighbor] == batch.candidate_group[0]),
                shares_net_with=[i for i in moved if not nets[i].isdisjoint(nets[neighbor])],
                source_gap_um=nearest[0].item(),
                destination_gap_um=nearest[1].item(),
                source_attention=mass[0].item(),
                destination_attention=mass[1].item(),
                logit_delta=full - masked,
            )
        )
    return dict(
        moved=moved,
        moved_names=[graph.macros[i].name for i in moved],
        targets_normalized=batch.move_attr[:, 2:4].tolist(),
        logit=full,
        neighbors=sorted(rows, key=lambda row: -abs(row["logit_delta"])),
    )
