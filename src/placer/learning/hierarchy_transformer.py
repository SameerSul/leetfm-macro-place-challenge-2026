"""Graph-aware attention inside immutable hierarchy components."""

from dataclasses import dataclass

import numpy as np
from numba import njit
import torch
from torch import nn
from torch.nn import functional as F

from .hierarchy_data import mean_pool
from utils import constants as const


@dataclass
class AttentionBucket:
    indices: torch.Tensor
    valid: torch.Tensor
    hops: torch.Tensor
    weight: torch.Tensor
    valid_rows: torch.Tensor


@njit(cache=True)
def _hop_distances(count, starts, targets):
    distance = np.full((count, count), -1, dtype=np.int32)
    queue = np.empty(count, dtype=np.int64)
    for source in range(count):
        distance[source, source] = 0
        queue[0] = source
        head, tail = 0, 1
        while head < tail:
            node = queue[head]
            head += 1
            for index in range(starts[node], starts[node + 1]):
                target = targets[index]
                if distance[source, target] < 0:
                    distance[source, target] = distance[source, node] + 1
                    queue[tail] = target
                    tail += 1
    return distance


def attention_buckets(batch):
    """Group similar component sizes without building a whole-floor attention matrix."""
    group = batch.group.cpu().numpy()
    edges = batch.edge_index.cpu().numpy()
    weights = batch.edge_weight.cpu().numpy()
    count = len(batch.x)
    if (
        group.shape != (count,)
        or not count
        or not np.issubdtype(group.dtype, np.integer)
        or np.any((group < 0) | (group >= batch.num_groups))
        or edges.ndim != 2
        or edges.shape[0] != 2
        or not np.issubdtype(edges.dtype, np.integer)
        or weights.shape != (edges.shape[1],)
        or not np.isfinite(weights).all()
        or np.any(weights < 0)
        or np.any((edges < 0) | (edges >= count))
    ):
        raise ValueError("invalid component membership or canonical adjacency")
    if np.any(group[edges[0]] != group[edges[1]]):
        raise ValueError("attention edges must stay within one hierarchy component")
    exact = const.HIER_TRANSFORMER_EXACT_HOPS
    bins = const.HIER_TRANSFORMER_HOP_BUCKETS
    limit = const.HIER_TRANSFORMER_PAIR_LIMIT
    if exact < 1 or bins < exact + 3 or limit < 1:
        raise ValueError("invalid transformer distance buckets or pair limit")
    grouped = {}
    for gid in range(batch.num_groups):
        nodes = np.flatnonzero(group == gid)
        if not len(nodes):
            continue
        if len(nodes) ** 2 > limit:
            # shortcut: dense attention has a pair quota; use sparse attention for larger groups.
            raise ValueError("hierarchy component exceeds the dense attention pair limit")
        grouped.setdefault(1 << (len(nodes) - 1).bit_length(), []).append(nodes)

    result = []
    local = np.empty(count, dtype=np.int64)
    for _, components in sorted(grouped.items()):
        chunk = max(1, limit // max(len(nodes) for nodes in components) ** 2)
        for start in range(0, len(components), chunk):
            members = components[start : start + chunk]
            size = max(map(len, members))
            indices = np.zeros((len(members), size), dtype=np.int64)
            valid = np.zeros_like(indices, dtype=bool)
            hops = np.zeros((len(members), size, size), dtype=np.int64)
            weight = np.zeros_like(hops, dtype=np.float32)
            for row, nodes in enumerate(members):
                n = len(nodes)
                indices[row, :n], valid[row, :n] = nodes, True
                local[nodes] = np.arange(n)
                mask = group[edges[0]] == group[nodes[0]]
                src, dst = local[edges[:, mask]]
                starts = np.concatenate([[0], np.cumsum(np.bincount(src, minlength=n))])
                distance = _hop_distances(n, starts, dst[np.argsort(src, kind="stable")])
                reachable = distance >= 0
                d = distance[reachable]
                bucket = np.where(
                    d <= exact,
                    d + 1,
                    exact + 1 + np.ceil(np.log2(np.maximum(d, exact) / exact)),
                )
                encoded = np.zeros_like(distance, dtype=np.int64)
                encoded[reachable] = np.minimum(bucket, bins - 1).astype(np.int64)
                # Query receivers attend to source keys, preserving cached edge orientation.
                hops[row, :n, :n] = encoded.T
                np.add.at(weight[row], (dst, src), weights[mask])
            result.append(
                AttentionBucket(
                    *(
                        torch.as_tensor(a, device=batch.x.device)
                        for a in (indices, valid, hops, weight, np.flatnonzero(valid))
                    )
                )
            )
    return result


class GraphAttentionBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.output = nn.Linear(width, width)
        self.hop_bias = nn.Embedding(const.HIER_TRANSFORMER_HOP_BUCKETS, heads)
        nn.init.normal_(self.hop_bias.weight, std=0.02)
        self.geometry_bias = nn.Linear(5, heads, bias=False)
        self.feedforward = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width)
        )

    def forward(self, h, relations, bucket):
        count, size, width = h.shape
        q, k, v = (
            self.qkv(self.norm(h))
            .reshape(count, size, 3, self.heads, width // self.heads)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        bias = (self.hop_bias(bucket.hops) + self.geometry_bias(relations)).permute(0, 3, 1, 2)
        # Mask keys only: padding queries are discarded, and no query has an all-masked row.
        bias = bias.masked_fill(~bucket.valid[:, None, None, :], float("-inf"))
        attention = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, dropout_p=0.0)
        h = h + self.output(attention.transpose(1, 2).reshape(count, size, width))
        return h + self.feedforward(h)


class HierarchyTransformer(nn.Module):
    """Use the existing move head with global attention confined to each component."""

    def __init__(self, node_features=16):
        super().__init__()
        width, heads = const.HIER_GNN_WIDTH, const.HIER_TRANSFORMER_HEADS
        if heads < 1 or width % heads:
            raise ValueError("transformer width must be divisible by its head count")
        self.input = nn.Linear(node_features, width)
        self.move = nn.Sequential(nn.Linear(width + 5, width), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(2 * width + 4, width), nn.ReLU(), nn.Linear(width, 1))
        self.blocks = nn.ModuleList(GraphAttentionBlock(width, heads) for _ in range(2))
        self.output_norm = nn.LayerNorm(width)
        self._layouts = {}

    def prepare(self, batch):
        # shortcut: cached batches have immutable topology; use a new batch when edges/groups change.
        key = id(batch)
        if key not in self._layouts:
            self._layouts[key] = (batch, attention_buckets(batch))
        return self._layouts[key][1]

    def encode(self, batch):
        h = self.input(batch.x).relu()
        encoded = h.new_zeros(h.shape)
        for bucket in self.prepare(batch):
            state = h[bucket.indices]
            xy = batch.x[bucket.indices, :2]
            delta = xy[:, None, :, :] - xy[:, :, None, :]
            relations = torch.cat([delta, delta.abs(), bucket.weight.log1p()[..., None]], dim=-1)
            for block in self.blocks:
                state = block(state, relations, bucket)
            # Static row counts avoid CUDA synchronization during graph capture.
            rows = bucket.valid_rows
            encoded.index_copy_(0, bucket.indices.flatten()[rows], state.flatten(0, 1)[rows])
        return self.output_norm(encoded)

    def forward(self, batch):
        h = self.encode(batch)
        context = mean_pool(h, batch.group, batch.num_groups)
        moves = self.move(torch.cat([h[batch.move_index], batch.move_attr], dim=1))
        moves = mean_pool(moves, batch.move_candidate, len(batch.candidate_group))
        return self.head(
            torch.cat([moves, context[batch.candidate_group], batch.candidate_attr], dim=1)
        ).squeeze(1)
