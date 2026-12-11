"""Mode-conditioned atomic placement with learned unit and operation selection."""

from copy import deepcopy
from dataclasses import dataclass
import hashlib
from functools import partial

import numpy as np
from numba import njit
import torch
from torch import nn
from torch.nn import functional as F

from hierarchy_generator import placement_observation
from hierarchy_global import GlobalEpisode, Proposal, complete_net_weights
from placer.learning.hierarchy_data import Candidate, mean_pool
from placer.learning.hierarchy_transformer import AttentionBucket, GraphAttentionBlock, HierarchyTransformer
from utils import constants as const


@njit(cache=True)
def query_distances(count, starts, targets, begin, end):
    distance = np.full((end - begin, count), -1, dtype=np.int32)
    queue = np.empty(count, dtype=np.int64)
    for source in range(begin, end):
        row = source - begin
        distance[row, source] = 0
        queue[0] = source
        head, tail = 0, 1
        while head < tail:
            node = queue[head]
            head += 1
            for j in range(starts[node], starts[node + 1]):
                target = targets[j]
                if distance[row, target] < 0:
                    distance[row, target] = distance[row, node] + 1
                    queue[tail] = target
                    tail += 1
    return distance


def attention_tile(block, q, k, v, query_xy, key_xy, hops, weight):
    hops, weight = hops.to(q.device), weight.to(q.device)
    delta = key_xy[None] - query_xy[:, None]
    relations = torch.cat([delta, delta.abs(), weight.log1p()[..., None]], -1)
    bias = (block.hop_bias(hops) + block.geometry_bias(relations)).permute(2, 0, 1)[None]
    attention = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, dropout_p=0.0)
    return attention.transpose(1, 2).reshape(1, len(query_xy), -1)


def tiled_encode(model, batch):
    """Bound GPU attention tiles while retaining every key in each hierarchy."""
    from torch.utils.checkpoint import checkpoint

    key = ("atomic_tiled", id(batch))
    if key not in model._layouts:
        group = batch.group.cpu().numpy()
        edges, weights = batch.edge_index.cpu().numpy(), batch.edge_weight.cpu().numpy()
        if (
            group.shape != (len(batch.x),)
            or not len(group)
            or np.any((group < 0) | (group >= batch.num_groups))
            or edges.ndim != 2
            or edges.shape[0] != 2
            or not np.issubdtype(edges.dtype, np.integer)
            or np.any((edges < 0) | (edges >= len(group)))
            or weights.shape != (edges.shape[1],)
            or not np.isfinite(weights).all()
            or np.any(weights < 0)
            or const.HIER_TRANSFORMER_EXACT_HOPS < 1
            or const.HIER_TRANSFORMER_HOP_BUCKETS < const.HIER_TRANSFORMER_EXACT_HOPS + 3
            or const.HIER_TRANSFORMER_PAIR_LIMIT < 1
        ):
            raise ValueError("invalid tiled hierarchy membership, adjacency or quotas")
        if np.any(group[edges[0]] != group[edges[1]]):
            raise ValueError("tiled attention edges cross a hierarchy")
        layouts = []
        local = np.empty(len(group), dtype=np.int64)
        for gid in np.unique(group):
            nodes = np.flatnonzero(group == gid)
            n = len(nodes)
            if n * n > const.HIER_RL_FIX_TOPOLOGY_PAIRS or n > const.HIER_TRANSFORMER_PAIR_LIMIT:
                raise ValueError("atomic CPU topology or GPU key quota exceeded")
            local[nodes] = np.arange(n)
            selected = group[edges[0]] == gid
            src, dst = local[edges[:, selected]]
            edge_weights = weights[selected]
            # Reverse BFS matches the existing receiver-query/source-key orientation.
            starts = np.r_[0, np.cumsum(np.bincount(dst, minlength=n))]
            targets = src[np.argsort(dst, kind="stable")]
            chunks = []
            size = max(1, const.HIER_TRANSFORMER_PAIR_LIMIT // n)
            for begin in range(0, n, size):
                end = min(n, begin + size)
                distance = query_distances(n, starts, targets, begin, end)
                reachable = distance >= 0
                d = distance[reachable]
                exact = const.HIER_TRANSFORMER_EXACT_HOPS
                bucket = np.where(
                    d <= exact, d + 1, exact + 1 + np.ceil(np.log2(np.maximum(d, exact) / exact))
                )
                encoded = np.zeros_like(distance, dtype=np.int64)
                encoded[reachable] = np.minimum(bucket, const.HIER_TRANSFORMER_HOP_BUCKETS - 1)
                weight = np.zeros_like(distance, dtype=np.float32)
                mask = (dst >= begin) & (dst < end)
                np.add.at(weight, (dst[mask] - begin, src[mask]), edge_weights[mask])
                chunks.append((begin, end, torch.from_numpy(encoded), torch.from_numpy(weight)))
            layouts.append((torch.tensor(nodes, device=batch.x.device), chunks))
        model._layouts[key] = (batch, layouts)
    layouts = model._layouts[key][1]
    h = model.input(batch.x).relu()
    encoded = torch.zeros_like(h)
    for nodes, chunks in layouts:
        state = h[nodes][None]
        xy = batch.x[nodes, :2]
        for block in model.blocks:
            n, width = len(nodes), state.shape[-1]
            q, k, v = (
                block.qkv(block.norm(state))
                .reshape(1, n, 3, block.heads, width // block.heads)
                .permute(2, 0, 3, 1, 4)
                .unbind(0)
            )
            outputs = []
            for begin, end, hops, weight in chunks:
                arguments = (q[:, :, begin:end], k, v, xy[begin:end], xy, hops, weight)
                call = partial(attention_tile, block)
                out = (
                    checkpoint(call, *arguments, use_reentrant=False)
                    if torch.is_grad_enabled() and q.requires_grad
                    else call(*arguments)
                )
                outputs.append(out)
            state = state + block.output(torch.cat(outputs, 1))
            state = state + block.feedforward(state)
        encoded = encoded.index_copy(0, nodes, state[0])
    return model.output_norm(encoded)


@dataclass
class AtomicObservation:
    local: object
    token: torch.Tensor
    unit_token: torch.Tensor
    weights: torch.Tensor
    net: torch.Tensor
    centers: torch.Tensor
    extents: torch.Tensor
    boxes: torch.Tensor
    canvas_boxes: torch.Tensor
    group_boxes: torch.Tensor
    field: torch.Tensor
    transfer: torch.Tensor
    version: int
    routing: dict | None = None


@dataclass
class Queries:
    # Columns: source unit, swap partner, destination group, mode, ownership change.
    index: torch.Tensor
    point: torch.Tensor | None = None

    def subset(self, selected):
        return Queries(self.index[selected], None if self.point is None else self.point[selected])


def incident_net_features(environment):
    """Preserve per-macro fanout, pin extrema and driver identity, including ports."""
    env = environment
    graph = env.data["hierarchy"].location_graph
    cache = graph.wl_cache
    from placer.plc.placement import _ensure_pos_cache

    positions_cache = _ensure_pos_cache(env.plc).copy()
    x, y = positions_cache.T
    placement = np.full(len(x), -1, dtype=np.int64)
    for module, index in graph.module_to_placement.items():
        x[module], y[module] = env.positions[index]
        placement[module] = index
    refs = cache["ref_idx"]
    net = cache["pin_to_net"]
    starts = cache["net_starts"]
    length = cache["net_lengths"]
    xy = np.column_stack([x[refs] + cache["x_off"], y[refs] + cache["y_off"]])
    lo = np.minimum.reduceat(xy, starts)
    hi = np.maximum.reduceat(xy, starts)
    center = np.add.reduceat(xy, starts) / length[:, None]
    canvas = np.array([env.benchmark.canvas_width, env.benchmark.canvas_height])
    macro = placement[refs]
    mask = macro >= 0
    count = len(env.positions)
    result = np.zeros((count, const.HIER_RL_FIX_NET_FEATURES))
    pairs = np.unique(macro[mask] * cache["n_nets"] + net[mask])
    owner = pairs // cache["n_nets"]
    nets = pairs % cache["n_nets"]
    weight = np.maximum(cache["net_weights"][nets], 0)
    np.add.at(result[:, 0], owner, weight)
    np.add.at(result[:, 1], owner, weight * np.log1p(length[nets]))
    span = (hi[nets] - lo[nets]) / canvas
    np.add.at(result[:, 2:4], owner, weight[:, None] * span)
    np.add.at(
        result[:, 8:10], owner, weight[:, None] * (center[nets] - env.positions[owner]) / canvas
    )
    np.add.at(result[:, 11], owner, weight * (length[nets] > graph.max_fanout))
    drivers = placement[refs[starts]]
    valid = drivers >= 0
    np.add.at(result[:, 10], drivers[valid], cache["net_weights"][valid])
    for axis in range(2):
        low = np.isclose(xy[:, axis], lo[net, axis], rtol=0, atol=1e-9)
        high = np.isclose(xy[:, axis], hi[net, axis], rtol=0, atol=1e-9)
        nlow = np.bincount(net, weights=low, minlength=cache["n_nets"])
        nhigh = np.bincount(net, weights=high, minlength=cache["n_nets"])
        share = high / np.maximum(nhigh[net], 1) - low / np.maximum(nlow[net], 1)
        pinweight = cache["net_weights"][net]
        np.add.at(result[:, 4 + axis], macro[mask], (pinweight * share)[mask])
        critical = high / np.maximum(nhigh[net], 1) + low / np.maximum(nlow[net], 1)
        np.add.at(result[:, 6 + axis], macro[mask], (pinweight * critical)[mask])
    degree = result[:, 0].copy()
    result[:, 1:] /= np.maximum(degree[:, None], 1e-12)
    result[:, 0] = np.log1p(degree)
    if not np.isfinite(result).all():
        raise ValueError("nonfinite complete incident-net features")
    return result


def atomic_observation(env, field):
    local = placement_observation(
        env, field, np.random.default_rng(0), max_units=len(env.positions), include_reentry=True
    )
    groups = local.batch.group.numpy()
    count = local.batch.num_groups
    # Unowned macros remain encoder context; their global token is routing-only.
    owned = {int(groups[i]) for i, key in enumerate(env.groups) if key[0] >= 0}
    mapping = np.full(count, len(owned), dtype=np.int64)
    for token, gid in enumerate(sorted(owned)):
        mapping[gid] = token
    token = mapping[groups]
    ntokens = len(owned) + int(np.any(mapping == len(owned)))
    weights = complete_net_weights(env.data["hierarchy"].location_graph, token, ntokens)
    canvas = np.array([env.benchmark.canvas_width, env.benchmark.canvas_height])
    sizes = env.benchmark.macro_sizes.numpy() / canvas
    positions = env.positions / canvas
    centers = []
    extents = []
    canvas_boxes = []
    for unit in local.units:
        u = unit.numpy()
        center = positions[u].mean(0)
        lo = (positions[u] - sizes[u] / 2).min(0)
        hi = (positions[u] + sizes[u] / 2).max(0)
        centers.append(center)
        extents.append(hi - lo)
        canvas_boxes.append(np.r_[center - lo, 1 - (hi - center)])
    centers = np.asarray(centers).reshape(-1, 2)
    boxes = local.bounds.numpy() + np.tile(centers, (1, 2))
    group_boxes = np.zeros((count, 4))
    for gid in sorted(owned):
        members = np.flatnonzero(groups == gid)
        group_boxes[gid] = np.r_[
            env.regions[members, :2].min(0) / canvas, env.regions[members, 2:].max(0) / canvas
        ]
    node_net = incident_net_features(env)
    net = np.array([node_net[u.numpy()].mean(0) for u in local.units]).reshape(
        -1, const.HIER_RL_FIX_NET_FEATURES
    )
    transfer = np.zeros((len(local.units), count), dtype=bool)
    representatives = {gid: int(np.flatnonzero(groups == gid)[0]) for gid in owned}
    for uid, unit in enumerate(local.units):
        if len(unit) != 1:
            continue
        for gid, index in representatives.items():
            transfer[uid, gid] = env.transferable(int(unit[0]), env.groups[index][0])
    return AtomicObservation(
        local,
        torch.from_numpy(token),
        torch.from_numpy(mapping[local.unit_group.numpy()]),
        torch.from_numpy(weights),
        torch.tensor(net, dtype=torch.float32),
        torch.tensor(centers, dtype=torch.float64),
        torch.tensor(np.asarray(extents).reshape(-1, 2), dtype=torch.float64),
        torch.tensor(boxes, dtype=torch.float64),
        torch.tensor(np.asarray(canvas_boxes).reshape(-1, 4), dtype=torch.float64),
        torch.tensor(group_boxes, dtype=torch.float64),
        torch.tensor(field, dtype=torch.float32),
        torch.from_numpy(transfer),
        env.version,
    )


def query_boxes(obs, index, device):
    src, partner, dest, _, ownership = index.T
    boxes = obs.boxes.to(device)[src].clone()
    external = (partner < 0) & (dest != obs.local.unit_group.to(device)[src])
    if external.any():
        uid = src[external]
        gid = dest[external]
        candidate = obs.group_boxes.to(device)[gid].clone()
        canvas = obs.canvas_boxes.to(device)[uid]
        candidate[:, :2] = torch.maximum(candidate[:, :2], canvas[:, :2])
        candidate[:, 2:] = torch.minimum(candidate[:, 2:], canvas[:, 2:])
        restricted = ownership[external] == 0
        candidate[restricted, :2] = torch.maximum(
            candidate[restricted, :2], boxes[external][restricted, :2]
        )
        candidate[restricted, 2:] = torch.minimum(
            candidate[restricted, 2:], boxes[external][restricted, 2:]
        )
        boxes[external] = candidate
    return boxes


class AtomicPolicy(nn.Module):
    def __init__(self, parent):
        super().__init__()
        state = parent["policy"]
        self.model = HierarchyTransformer()
        encoder = {k.removeprefix("model."): v for k, v in state.items() if k.startswith("model.")}
        loaded = self.model.load_state_dict(encoder, strict=False)
        if loaded.unexpected_keys or any(
            not k.startswith(("move.", "head.")) for k in loaded.missing_keys
        ):
            raise ValueError("a compatible pretrained transformer encoder is required")
        del self.model.move, self.model.head
        width = const.HIER_GNN_WIDTH
        self.global_block = GraphAttentionBlock(width, const.HIER_TRANSFORMER_HEADS)
        for layer in (self.global_block.output, self.global_block.feedforward[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        self.coordinate = nn.Sequential(
            nn.Linear(3 * width + const.HIER_RL_FIX_NET_FEATURES + 16, width),
            nn.GELU(),
            nn.Linear(width, 2),
        )
        self.value = nn.Sequential(
            nn.Linear(3 * width + 2 * const.HIER_RL_FIX_NET_FEATURES + 16, width),
            nn.GELU(),
            nn.Linear(width, 3),
        )
        for layer in (self.coordinate[-1], self.value[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        self.template = None
        self.training_layouts = None

    @property
    def device(self):
        return self.model.input.weight.device

    def clear_layout(self):
        self.model._layouts.clear()
        self.template = None

    def encode_nodes(self, obs):
        cache = self.training_layouts
        key = None
        if cache is not None:
            original = obs.local.batch
            digest = hashlib.sha256(str(original.num_groups).encode())
            for value in (original.group, original.edge_index, original.edge_weight):
                digest.update(value.cpu().numpy().tobytes())
            key = digest.digest()
            saved = cache.pop(key, None)
            if saved is not None:
                self.template, layouts, _ = saved
                self.model._layouts = dict(layouts)
                cache[key] = saved
        batch = obs.local.batch.to(self.device)
        if (
            self.template is None
            or self.template.num_groups != batch.num_groups
            or any(
                not torch.equal(getattr(self.template, k), getattr(batch, k))
                for k in ("group", "edge_index", "edge_weight")
            )
        ):
            self.clear_layout()
            self.template = batch
        else:
            self.template.x = batch.x
        sizes = torch.bincount(batch.group)
        h = (
            tiled_encode(self.model, self.template)
            if int(sizes.max()) ** 2 > const.HIER_TRANSFORMER_PAIR_LIMIT
            else self.model.encode(self.template)
        )
        if cache is not None and key not in cache:
            pairs = 0
            for layout_key, (_, layouts) in self.model._layouts.items():
                if isinstance(layout_key, int):
                    pairs += sum(bucket.hops.numel() for bucket in layouts)
                else:
                    pairs += sum(hops.numel() for _, chunks in layouts for _, _, hops, _ in chunks)
            if pairs <= const.HIER_RL_FIX_TOPOLOGY_PAIRS:
                while (
                    cache
                    and pairs + sum(v[2] for v in cache.values()) > const.HIER_RL_FIX_TOPOLOGY_PAIRS
                ):
                    cache.pop(next(iter(cache)))
                cache[key] = (self.template, dict(self.model._layouts), pairs)
        return h, batch

    def encode(self, obs):
        h, batch = self.encode_nodes(obs)
        token = obs.token.to(self.device)
        count = len(obs.weights)
        if count * count > const.HIER_TRANSFORMER_PAIR_LIMIT:
            raise ValueError("global token pair quota exceeded")
        groups = mean_pool(h, token, count)
        xy = mean_pool(batch.x[:, :2], token, count)
        weights = obs.weights.to(self.device)
        hops = (weights > 0).long() * 2
        hops.fill_diagonal_(1)
        bucket = AttentionBucket(
            torch.arange(count, device=self.device)[None],
            torch.ones((1, count), dtype=torch.bool, device=self.device),
            hops[None],
            weights[None],
        )
        delta = xy[None] - xy[:, None]
        relations = torch.cat([delta, delta.abs(), weights.log1p()[..., None]], -1)
        coordinated = self.global_block(groups[None], relations[None], bucket)[0]
        h = h + (coordinated - groups)[token]
        units = mean_pool(
            h[obs.local.members.to(self.device)],
            obs.local.member_unit.to(self.device),
            len(obs.local.units),
        )
        return units, coordinated

    def forward(self, obs, queries, encoded=None):
        units, groups = self.encode(obs) if encoded is None else encoded
        device = units.device
        index = queries.index.to(device)
        src, partner, dest, mode, ownership = index.T
        local_group = obs.local.unit_group.to(device)
        unit_token = obs.unit_token.to(device)
        dest_token = obs.token.new_zeros(obs.local.batch.num_groups).to(device)
        dest_token[local_group] = unit_token
        centers = obs.centers.to(device, dtype=units.dtype)
        extents = obs.extents.to(device, dtype=units.dtype)
        precise_boxes = query_boxes(obs, index, device)
        boxes = precise_boxes.to(units.dtype)
        grid = const.HIER_RL_GEN_GRID
        cell = torch.stack(
            [(mode.clamp_min(0) % grid + 0.5) / grid, (mode.clamp_min(0) // grid + 0.5) / grid], -1
        )
        span = (boxes[:, 2:] - boxes[:, :2]).clamp_min(0)
        anchor = boxes[:, :2] + cell * span
        field = obs.field.to(device)
        nr, nc = field.shape

        def heat(point):
            x = (point[:, 0] * nc).long().clamp(0, nc - 1)
            y = (point[:, 1] * nr).long().clamp(0, nr - 1)
            return field[y, x].clamp_min(0).log1p()[:, None]

        net = obs.net.to(device)
        context = obs.local.context.to(device).expand(len(src), -1)
        src_h = units[src]
        src_group = groups[unit_token[src]]
        dest_h = groups[dest_token[dest]]
        geometry = torch.cat(
            [centers[src], extents[src], boxes, cell, heat(anchor), context, ownership[:, None]], -1
        )
        residual = torch.tanh(
            self.coordinate(torch.cat([src_h, src_group, dest_h, net[src], geometry], -1))
        )
        precise_span = (precise_boxes[:, 2:] - precise_boxes[:, :2]).clamp_min(0)
        precise_cell = (
            torch.stack(
                [
                    (mode.clamp_min(0) % grid).double() + 0.5,
                    (mode.clamp_min(0) // grid).double() + 0.5,
                ],
                -1,
            )
            / grid
        )
        point = (
            precise_boxes[:, :2]
            + precise_cell * precise_span
            + residual.double() * precise_span / (2 * grid)
        )
        swap = partner >= 0
        safe_partner = partner.clamp_min(0)
        if queries.point is not None:
            point = queries.point.to(device, dtype=torch.float64)
        point = torch.where(swap[:, None], obs.centers.to(device)[safe_partner], point)
        other_h = torch.where(swap[:, None], units[safe_partner], dest_h)
        other_net = torch.where(swap[:, None], net[safe_partner], torch.zeros_like(net[src]))
        other_size = torch.where(
            swap[:, None], extents[safe_partner], torch.zeros_like(extents[src])
        )
        external = dest != local_group[src]
        qgeom = torch.cat(
            [
                centers[src],
                extents[src],
                point.to(units.dtype) - centers[src],
                other_size,
                swap[:, None],
                external[:, None],
                heat(point),
                context,
                ownership[:, None],
            ],
            -1,
        )
        output = self.value(torch.cat([src_h, src_group, other_h, net[src], other_net, qgeom], -1))
        priority = output[:, 2] + torch.tanh(output[:, 0]) + F.logsigmoid(output[:, 1])
        return dict(
            gain=output[:, 0],
            legal=output[:, 1],
            improve=output[:, 2],
            priority=priority,
            point=point,
            residual=residual,
            boxes=boxes,
            span=span,
        )


def load_atomic(saved, device="cpu"):
    if saved.get("schema") != 6:
        raise ValueError("a schema-6 atomic policy is required")
    policy = AtomicPolicy(dict(policy=saved["policy"]))
    policy.load_state_dict(saved["policy"], strict=True)
    if not all(torch.isfinite(v).all() for v in policy.state_dict().values()):
        raise ValueError("nonfinite atomic policy")
    return policy.to(device)


def action_pool(obs):
    """All local modes and structurally eligible swap pairs precede learned selection."""
    n = len(obs.local.units)
    grid = const.HIER_RL_GEN_GRID
    groups = obs.local.unit_group.numpy()
    src = np.repeat(np.arange(n), grid * grid)
    local = np.column_stack(
        [
            src,
            np.full(len(src), -1),
            groups[src],
            np.tile(np.arange(grid * grid), n),
            np.zeros(len(src), int),
        ]
    )
    left, right = np.triu_indices(n, 1)
    centers = obs.centers.numpy()
    boxes = obs.boxes.numpy()
    token = obs.unit_token.numpy()
    same = groups[left] == groups[right]
    connected = obs.weights.numpy()[token[left], token[right]] > 0
    fit = np.all(
        (centers[right] >= boxes[left, :2])
        & (centers[right] <= boxes[left, 2:])
        & (centers[left] >= boxes[right, :2])
        & (centers[left] <= boxes[right, 2:]),
        axis=1,
    )
    plain = fit & (same | connected)
    swaps = np.column_stack(
        [
            left[plain],
            right[plain],
            groups[right[plain]],
            np.full(plain.sum(), -1),
            np.zeros(plain.sum(), int),
        ]
    )
    own = (
        (~same)
        & connected
        & obs.transfer.numpy()[left, groups[right]]
        & obs.transfer.numpy()[right, groups[left]]
    )
    transfers = np.column_stack(
        [left[own], right[own], groups[right[own]], np.full(own.sum(), -1), np.ones(own.sum(), int)]
    )
    active = np.unique(groups)
    source = np.repeat(np.arange(n), len(active))
    dest = np.tile(active, n)
    mapping = {int(g): int(token[np.flatnonzero(groups == g)[0]]) for g in active}
    target_token = np.array([mapping[int(g)] for g in dest])
    external = (dest != groups[source]) & (obs.weights.numpy()[token[source], target_token] > 0)
    source, dest = source[external], dest[external]
    mid = grid * grid // 2
    cross0 = np.column_stack(
        [
            source,
            np.full(len(source), -1),
            dest,
            np.full(len(source), mid),
            np.zeros(len(source), int),
        ]
    )
    mask = obs.transfer.numpy()[source, dest]
    cross1 = np.column_stack(
        [
            source[mask],
            np.full(mask.sum(), -1),
            dest[mask],
            np.full(mask.sum(), mid),
            np.ones(mask.sum(), int),
        ]
    )
    index = torch.as_tensor(
        np.concatenate([local, swaps, transfers, cross0, cross1]), dtype=torch.long
    )
    if not len(index):
        return Queries(index.reshape(0, 5))
    boxes = query_boxes(obs, index, "cpu")
    good = torch.all(boxes[:, 2:] >= boxes[:, :2], dim=1)
    return Queries(index[good])


def score_queries(policy, obs, queries, encoded):
    values = []
    points = []
    with torch.no_grad():
        for start in range(0, len(queries.index), const.HIER_RL_FIX_QUERY_CHUNK):
            q = queries.subset(slice(start, start + const.HIER_RL_FIX_QUERY_CHUNK))
            result = policy(obs, q, encoded)
            values.append(result["priority"].cpu())
            points.append(result["point"].double().cpu())
    return (
        (torch.cat(values).numpy(), torch.cat(points).numpy())
        if values
        else (np.empty(0), np.empty((0, 2)))
    )


def refine_destinations(policy, obs, queries, scores, encoded):
    index = queries.index.numpy()
    groups = obs.local.unit_group.numpy()
    external = (index[:, 1] < 0) & (index[:, 2] != groups[index[:, 0]])
    extras = []
    grid = const.HIER_RL_GEN_GRID
    external_rows = np.flatnonzero(external)
    if not len(external_rows):
        return queries, scores, None
    order = np.argsort(index[external_rows, 0], kind="stable")
    grouped = external_rows[order]
    sources = index[grouped, 0]
    starts = np.r_[0, np.flatnonzero(sources[1:] != sources[:-1]) + 1, len(grouped)]
    for begin, end in zip(starts[:-1], starts[1:]):
        rows = grouped[begin:end]
        selected = rows[
            np.argsort(-scores[rows], kind="stable")[: const.HIER_RL_GLOBAL_DESTINATIONS]
        ]
        for row in selected:
            for mode in range(grid * grid):
                if mode == index[row, 3]:
                    continue
                q = index[row].copy()
                q[3] = mode
                extras.append(q)
    if not extras:
        return queries, scores, None
    extra = Queries(torch.tensor(np.array(extras), dtype=torch.long))
    values, points = score_queries(policy, obs, extra, encoded)
    return Queries(torch.cat([queries.index, extra.index])), np.r_[scores, values], points


def choose_queries(obs, queries, scores, rng, tested, *, learned=True):
    """Rank globally and reserve a floor-wide budget for hierarchy coverage."""
    index = queries.index.numpy()
    groups = obs.local.unit_group.numpy()
    budget, coverage = const.HIER_RL_FIX_PROPOSALS, const.HIER_RL_FIX_EXPLORE
    if budget < 1 or not 0 <= coverage < budget:
        raise ValueError("a positive global budget and smaller coverage budget are required")
    if scores.shape != (len(index),) or not np.isfinite(scores).all():
        raise ValueError("finite scores for every atomic query are required")
    available = (
        np.array([i for i, row in enumerate(index) if tuple(row) not in tested], dtype=np.int64)
        if tested
        else np.arange(len(index), dtype=np.int64)
    )
    if not len(available):
        return available
    rows = index[available]
    order = (
        available[
            np.lexsort(
                (rows[:, 4], rows[:, 3], rows[:, 2], rows[:, 1], rows[:, 0], -scores[available])
            )
        ]
        if learned
        else rng.permutation(available)
    )
    selected, used = [], set()
    for row in order:
        unit = int(index[row, 0])
        if unit in used:
            continue
        selected.append(int(row))
        used.add(unit)
        if len(selected) >= budget - coverage:
            break
    units = np.unique(rows[:, 0]).tolist()
    counts = {u: sum(key[0] == u for key in tested) for u in units}
    group_counts = {int(g): sum(groups[key[0]] == g for key in tested) for g in np.unique(groups)}
    for u in used:
        group_counts[int(groups[u])] += 1
    unit_jitter = {u: float(rng.random()) for u in units}
    group_jitter = {g: float(rng.random()) for g in group_counts}
    while len(selected) < budget:
        remaining = [u for u in units if u not in used]
        if not remaining:
            break
        eligible_groups = {int(groups[u]) for u in remaining}
        group = min(eligible_groups, key=lambda g: (group_counts[g], group_jitter[g], g))
        unit = min(
            (u for u in remaining if groups[u] == group),
            key=lambda u: (counts[u], unit_jitter[u], u),
        )
        options = available[rows[:, 0] == unit]
        kinds = {}
        for i in options:
            kind = (index[i, 1] >= 0, index[i, 2] != group, index[i, 4])
            kinds.setdefault(kind, []).append(int(i))
        key = sorted(kinds)[int(rng.integers(len(kinds)))]
        selected.append(int(rng.choice(kinds[key])))
        used.add(unit)
        group_counts[group] += 1
    for row in selected:
        tested.add(tuple(index[row]))
    return np.array(selected, dtype=np.int64)


@dataclass
class AtomicTransition:
    observation: AtomicObservation
    queries: Queries
    gains: torch.Tensor
    legal: torch.Tensor
    improved: torch.Tensor
    applied: torch.Tensor
    action: int
    reward: float
    details: dict


class AtomicEpisode(GlobalEpisode):
    def reset(self):
        super().reset()
        self.tested = set()
        self.counts.update(
            counterfactual_queries=0, invalid_queries=0, repair_queries=0, score_cache_hits=0
        )

    def observe(self):
        from placer.local_search.cluster_tile_rearrange import _tail_view
        from placer.scoring.incremental import IncrementalScorer

        if self.done:
            raise ValueError("the atomic episode is finished")
        synchronized = self.score(self.positions, "synchronization_scores")
        if abs(synchronized - self.current_score) > 1e-9:
            raise ValueError("atomic scoring state changed")
        field = _tail_view(IncrementalScorer(self.plc, self.benchmark, self.positions))["field"]
        self.counts["field_rebuilds"] += 1
        self.latest = atomic_observation(self, field)
        self.counts["decoded_groups"] += len(torch.unique(self.latest.local.unit_group))
        self.counts["decoded_units"] += len(self.latest.local.units)
        return self.latest

    def proposal(self, obs, index, point):
        src, partner, dest, mode, ownership = map(int, index)
        if not 0 <= src < len(obs.local.units):
            raise ValueError("invalid source unit")
        first = obs.local.units[src].numpy()
        canvas = np.array([self.benchmark.canvas_width, self.benchmark.canvas_height])
        if partner >= 0:
            if not 0 <= partner < len(obs.local.units) or partner == src:
                raise ValueError("invalid swap partner")
            second = obs.local.units[partner].numpy()
            indices = np.r_[first, second]
            a, b = self.positions[first].mean(0), self.positions[second].mean(0)
            targets = np.vstack([self.positions[first] + b - a, self.positions[second] + a - b])
        else:
            indices = first
            targets = (
                self.positions[first] + np.asarray(point) * canvas - self.positions[first].mean(0)
            )
        order = np.argsort(indices, kind="stable")
        indices = indices[order]
        targets = targets.astype(np.float32).astype(np.float64)[order]
        assignments = {}
        regions = {}
        if ownership:
            if len(first) != 1 or (partner >= 0 and len(second) != 1):
                raise ValueError("ownership requires singleton units")
            dest_members = np.flatnonzero(obs.local.batch.group.numpy() == dest)
            if not len(dest_members):
                raise ValueError("empty destination hierarchy")
            assignments[int(first[0])] = self.groups[int(dest_members[0])][0]
            regions[int(first[0])] = obs.group_boxes[dest].numpy() * np.tile(canvas, 2)
            if partner >= 0:
                assignments[int(second[0])] = self.groups[int(first[0])][0]
                regions[int(second[0])] = self.regions[int(first[0])].copy()
        kind = ("swap" if partner >= 0 else "relocate") + (
            "_transfer"
            if ownership
            else "_external" if dest != int(obs.local.unit_group[src]) else "_local"
        )
        return Proposal(Candidate(indices, targets, kind, 0.0), assignments, regions)

    def evaluate(self, obs, index, point, cache):
        original = self.proposal(obs, index, point)
        proposal = original
        src, partner, dest, mode, ownership = map(int, index)
        scales = (
            const.HIER_RL_GEN_REPAIR
            if partner < 0 and not ownership and dest == int(obs.local.unit_group[src])
            else (1.0,)
        )
        baseline_center = self.positions[obs.local.units[src].numpy()].mean(0)
        canvas = np.array([self.benchmark.canvas_width, self.benchmark.canvas_height])
        for scale in scales:
            if scale != 1:
                self.counts["repair_queries"] += 1
                target = (
                    baseline_center + scale * (np.asarray(point) * canvas - baseline_center)
                ) / canvas
                proposal = self.proposal(obs, index, target)
            outcome = self.evaluate_proposal(proposal, cache)
            if outcome["legal"]:
                break
        else:
            return dict(
                legal=False,
                gain=0.0,
                improved=False,
                proposal=original,
                point=np.asarray(point),
                repair=0.0,
            )
        applied = self.positions[obs.local.units[src].numpy()].mean(0) / canvas
        if partner < 0:
            applied = (
                outcome.get("trial", self.positions)[obs.local.units[src].numpy()].mean(0) / canvas
            )
        outcome.update(point=applied, repair=scale)
        return outcome

    def evaluate_proposal(self, proposal, cache):
        if not self.proposal_legal(proposal):
            return dict(legal=False, gain=0.0, improved=False, proposal=proposal)
        c = proposal.candidate
        trial = self.positions.copy()
        trial[c.indices] = c.targets
        if np.array_equal(trial, self.positions):
            return dict(legal=True, gain=0.0, improved=False, proposal=proposal)
        key = (tuple(map(int, c.indices)), c.targets.tobytes())
        if key in cache:
            self.counts["score_cache_hits"] += 1
            score = cache[key]
        else:
            score = self.score(trial, "candidate_scores")
            cache[key] = score
        gain = self.current_score - score
        ownership = bool(proposal.assignments)
        improved = gain > const.HIER_RL_TRIAL_MIN_GAIN and (
            not ownership or gain >= const.HIER_RL_GLOBAL_TRANSFER_GAIN * self.current_score
        )
        self.counts["transfer_legal"] += bool(ownership)
        self.counts["transfer_threshold_rejects"] += bool(ownership) and not improved
        return dict(
            legal=True,
            gain=gain,
            improved=improved,
            proposal=proposal,
            trial=trial,
            score=score,
        )

    def step(self, obs, queries, points, *, extra_proposals=()):
        from placer.local_search.adjacent_cluster_transfer import _transfer_ownership

        if self.done or obs is not self.latest or obs.version != self.version:
            raise ValueError("stale atomic observation")
        index = queries.index
        if index.ndim != 2 or index.shape[1] != 5 or index.dtype != torch.long:
            raise ValueError("atomic queries require five integer columns")
        if len(index):
            src, partner, dest, mode, owner = index.T
            n = len(obs.local.units)
            if (
                torch.any((src < 0) | (src >= n))
                or torch.any((partner < -1) | (partner >= n) | (partner == src))
                or torch.any((dest < 0) | (dest >= obs.local.batch.num_groups))
                or torch.any((owner < 0) | (owner > 1))
                or torch.any((partner < 0) & ((mode < 0) | (mode >= const.HIER_RL_GEN_GRID**2)))
                or torch.any((partner >= 0) & (mode != -1))
            ):
                raise ValueError("atomic query index is out of range")
        points = np.asarray(points, dtype=np.float64)
        if points.shape != (len(queries.index), 2) or not np.isfinite(points).all():
            raise ValueError("invalid atomic query points")
        before = self.current_score
        outcomes = []
        cache = {}
        best = None
        winner = None
        details = dict(
            benchmark=self.name,
            before=before,
            indices=[],
            targets=[],
            proposals=[],
            state_sha256=hashlib.sha256(self.positions.astype(np.float32).tobytes()).hexdigest(),
        )
        for i, (index, point) in enumerate(zip(queries.index.numpy(), points)):
            self.counts["counterfactual_queries"] += 1
            self.counts["scan_proposals"] += 1
            self.counts["transfer_proposals"] += int(index[4])
            outcome = self.evaluate(obs, index, point, cache)
            outcomes.append(outcome)
            self.counts["scan_legal"] += int(outcome["legal"])
            self.counts["invalid_queries"] += not outcome["legal"]
            details["proposals"].append(
                dict(
                    query=index.tolist(),
                    gain=outcome["gain"],
                    legal=outcome["legal"],
                    admitted=outcome["improved"],
                    repair=outcome["repair"],
                )
            )
            if outcome["improved"] and (
                best is None or outcome["score"] < outcomes[best]["score"] - 1e-12
            ):
                best = i
                winner = outcome
        extra_rows = []
        for i, proposal in enumerate(extra_proposals):
            self.counts["counterfactual_queries"] += 1
            self.counts["scan_proposals"] += 1
            self.counts["transfer_proposals"] += bool(proposal.assignments)
            outcome = self.evaluate_proposal(proposal, cache)
            self.counts["scan_legal"] += int(outcome["legal"])
            self.counts["invalid_queries"] += not outcome["legal"]
            extra_rows.append(
                dict(
                    kind=proposal.candidate.kind,
                    indices=proposal.candidate.indices.tolist(),
                    targets=proposal.candidate.targets.tolist(),
                    assignments=proposal.assignments,
                    gain=outcome["gain"],
                    legal=outcome["legal"],
                    admitted=outcome["improved"],
                )
            )
            if outcome["improved"] and (
                winner is None or outcome["score"] < winner["score"] - 1e-12
            ):
                winner = outcome
                best = None
                details["extra_action"] = i
        if extra_rows:
            details["extra_proposals"] = extra_rows
        if winner is not None:
            proposal = winner["proposal"]
            checked = self.score(winner["trial"], "commit_scores")
            if abs(checked - winner["score"]) > 1e-9:
                raise ValueError("fresh atomic winner score changed")
            if proposal.assignments:
                _transfer_ownership(self.data["hierarchy"], proposal.assignments, self.n)
                for i, region in proposal.destination_regions.items():
                    self.regions[int(i)] = region
                self.refresh_partition()
                self.counts["transfer_accepts"] += 1
                self.transfers.append(
                    dict(before=before, after=checked, assignments=proposal.assignments)
                )
            self.positions = self.best = winner["trial"].copy()
            self.current_score = self.best_score = checked
            self.data["hierarchy"].location_graph.synchronize(
                self.positions[: self.n], self.positions[self.n :]
            )
            self.best_hierarchy = deepcopy(self.data["hierarchy"])
            self.best_regions = self.regions.copy()
            self.tested.clear()
            self.counts["scan_accepts"] += 1
            details.update(
                indices=proposal.candidate.indices.tolist(),
                targets=proposal.candidate.targets.tolist(),
                kind=proposal.candidate.kind,
                assignments=proposal.assignments,
            )
        self.version += 1
        self.done = len(queries.index) == 0 and not extra_rows
        details.update(after=self.current_score, best=self.best_score, stopped=self.done)
        return AtomicTransition(
            obs,
            Queries(queries.index.clone(), torch.tensor(points, dtype=torch.float64)),
            torch.tensor([o["gain"] for o in outcomes], dtype=torch.float64),
            torch.tensor([o["legal"] for o in outcomes], dtype=torch.bool),
            torch.tensor([o["improved"] for o in outcomes], dtype=torch.bool),
            torch.tensor(
                np.array([o["point"] for o in outcomes]).reshape(-1, 2), dtype=torch.float64
            ),
            -1 if best is None else best,
            const.HIER_RL_REWARD_SCALE * (before - self.current_score),
            details,
        )


def atomic_rollout(env, policy, rng, *, learned=True, explore=False):
    env.reset()
    policy.clear_layout()
    policy.eval()
    history = []
    try:
        for _ in range(const.HIER_RL_STEPS):
            obs = env.observe()
            if not len(obs.local.units):
                break
            with torch.no_grad():
                encoded = policy.encode(obs)
            queries = action_pool(obs)
            scores, points = score_queries(policy, obs, queries, encoded)
            queries, scores, extra = refine_destinations(policy, obs, queries, scores, encoded)
            if extra is not None:
                points = np.vstack([points, extra])
            chosen = choose_queries(obs, queries, scores, rng, env.tested, learned=learned)
            selected = queries.subset(chosen)
            targets = points[chosen].copy()
            if explore:
                bounds = query_boxes(obs, selected.index, "cpu").numpy()
                src = selected.index[:, 0].numpy()
                mode = selected.index[:, 3].numpy()
                reloc = selected.index[:, 1].numpy() < 0
                cell = (bounds[:, 2:] - bounds[:, :2]) / const.HIER_RL_GEN_GRID
                noise = const.HIER_RL_FIX_NOISE * np.minimum(obs.extents.numpy()[src], cell)
                targets[reloc] += rng.normal(size=(int(reloc.sum()), 2)) * noise[reloc]
                anchors = (
                    bounds[:, :2]
                    + np.column_stack(
                        [mode % const.HIER_RL_GEN_GRID, mode // const.HIER_RL_GEN_GRID]
                    )
                    * cell
                )
                targets[reloc] = np.clip(targets[reloc], anchors[reloc], (anchors + cell)[reloc])
            transition = env.step(obs, selected, targets)
            history.append(transition)
            if transition.details.get("assignments"):
                policy.clear_layout()
            if env.done:
                break
    finally:
        env.finish()
    return history
