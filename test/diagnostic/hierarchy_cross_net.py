"""Sparse routing context across protected hierarchy partitions, offline only."""

import numpy as np
import torch
from torch import nn

from hierarchy_atomic import AtomicEpisode, AtomicPolicy
from utils import constants as const


def routing_observation(env, group):
    """Keep every pin of shared nets and port nets without creating hierarchy edges."""
    from placer.plc.placement import _ensure_pos_cache

    graph = env.data["hierarchy"].location_graph
    cache = graph.wl_cache
    refs = np.asarray(cache["ref_idx"])
    starts = np.asarray(cache["net_starts"])
    lengths = np.asarray(cache["net_lengths"])
    weights = np.asarray(cache["net_weights"])
    offsets = np.column_stack([cache["x_off"], cache["y_off"]])
    group = np.asarray(group)
    canvas = np.array([env.benchmark.canvas_width, env.benchmark.canvas_height])
    positions = _ensure_pos_cache(env.plc).copy()
    if (
        group.shape != (len(env.positions),)
        or not np.issubdtype(group.dtype, np.integer)
        or np.any(group < 0)
        or refs.ndim != 1
        or not np.issubdtype(refs.dtype, np.integer)
        or np.any((refs < 0) | (refs >= len(positions)))
        or starts.shape != lengths.shape
        or weights.shape != starts.shape
        or not np.issubdtype(starts.dtype, np.integer)
        or not np.issubdtype(lengths.dtype, np.integer)
        or np.any(lengths < 1)
        or not np.array_equal(starts, np.r_[0, np.cumsum(lengths)[:-1]][: len(starts)])
        or lengths.sum() != len(refs)
        or offsets.shape != (len(refs), 2)
        or np.any(canvas <= 0)
        or np.any(weights < 0)
        or not all(
            np.isfinite(x).all() for x in (positions, env.positions, offsets, weights, canvas)
        )
    ):
        raise ValueError("invalid pin incidence, hierarchy membership or routing geometry")
    placement = np.full(len(positions), -1, dtype=np.int64)
    for module, macro in graph.module_to_placement.items():
        if not 0 <= module < len(positions) or not 0 <= macro < len(env.positions):
            raise ValueError("invalid routing module-to-macro mapping")
        placement[module] = macro
        positions[module] = env.positions[macro]
    macro = placement[refs]
    port = macro < 0
    owners = np.full(len(refs), -1, dtype=np.int64)
    owners[~port] = group[macro[~port]]
    keep = np.zeros(len(starts), dtype=bool)
    if len(starts):
        low = np.minimum.reduceat(owners, starts)
        high = np.maximum.reduceat(owners, starts)
        # A port is external context even when all macro endpoints share one hierarchy.
        keep = (low != high) & (high >= 0) & (weights > 0)
    pin_net = np.repeat(np.arange(len(starts)), lengths)
    selected = keep[pin_net]
    mapping = np.cumsum(keep) - 1
    net = mapping[pin_net[selected]]
    macro = macro[selected]
    port = port[selected]
    xy = (positions[refs] + offsets)[selected] / canvas
    offsets = offsets[selected] / canvas
    lengths = lengths[keep]
    starts_selected = np.r_[0, np.cumsum(lengths)[:-1]][: len(lengths)]
    center = np.add.reduceat(xy, starts_selected) / lengths[:, None] if len(lengths) else xy
    span = (
        np.maximum.reduceat(xy, starts_selected) - np.minimum.reduceat(xy, starts_selected)
        if len(lengths)
        else xy
    )
    driver = (np.arange(len(refs)) == starts[pin_net])[selected]
    fixed = np.ones(len(macro), dtype=bool)
    fixed[~port] = env.benchmark.macro_fixed.numpy()[macro[~port]]
    pin_attr = np.column_stack([xy, offsets, driver, port, fixed, xy - center[net]])
    net_attr = np.column_stack(
        [np.log1p(weights[keep]), np.log1p(lengths), center, span, xy[starts_selected]]
    )
    receive = np.flatnonzero(~port)
    receive = receive[np.argsort(macro[receive], kind="stable")]
    values = dict(
        macro=macro,
        net=net,
        pin_attr=pin_attr.astype(np.float32),
        net_attr=net_attr.astype(np.float32),
        net_lengths=lengths,
        receive=receive,
        macro_lengths=np.bincount(macro[receive], minlength=len(env.positions)),
    )
    return {key: torch.from_numpy(value) for key, value in values.items()}


def segment_attention(query, key, value, index, lengths):
    """Sorted incidence reductions avoid dense pin pairs and CUDA atomic sums."""
    score = (query[index] * key).sum(-1) / (key.shape[-1] ** 0.5)
    maximum = torch.segment_reduce(score, "max", lengths=lengths).detach()
    weight = (score - torch.repeat_interleave(maximum, lengths, dim=0)).exp()
    denominator = torch.segment_reduce(weight, "sum", lengths=lengths)
    normalized = weight / torch.repeat_interleave(denominator, lengths, dim=0).clamp_min(1e-12)
    return torch.segment_reduce(normalized[..., None] * value, "sum", lengths=lengths)


class CrossNetBlock(nn.Module):
    def __init__(self):
        super().__init__()
        width = const.HIER_GNN_WIDTH
        self.heads = const.HIER_TRANSFORMER_HEADS
        self.node_norm = nn.LayerNorm(width)
        self.pin_input = nn.Linear(9, width)
        self.net_input = nn.Linear(8, width)
        self.net_query = nn.Linear(width, width)
        self.pin_kv = nn.Linear(width, 2 * width)
        self.net_output = nn.Linear(width, width)
        self.net_norm = nn.LayerNorm(width)
        self.node_query = nn.Linear(width, width)
        self.net_kv = nn.Linear(width, 2 * width)
        self.output = nn.Linear(width, width)
        # The new context starts as an exact identity on the complete trained parent.
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, h, routing):
        if routing is None:
            raise ValueError("cross-net attention requires a fresh routing observation")
        if not len(routing["net_attr"]):
            return h
        r = {k: v.to(h.device) for k, v in routing.items()}
        macro, net, receive = r["macro"], r["net"], r["receive"]
        width = h.shape[-1]

        def heads(x):
            return x.reshape(-1, self.heads, width // self.heads)

        node = self.node_norm(h)
        pin = self.pin_input(r["pin_attr"])
        # The extra zero row supplies fixed-port context without inventing movable macros.
        pin = pin + torch.cat([node, torch.zeros_like(node[:1])])[macro.where(macro >= 0, len(h))]
        token = self.net_input(r["net_attr"])
        k, v = self.pin_kv(pin).chunk(2, -1)
        token = token + self.net_output(
            segment_attention(
                heads(self.net_query(token)), heads(k), heads(v), net, r["net_lengths"]
            ).flatten(1)
        )
        endpoint = self.net_norm(token)[net[receive]] + self.pin_input(r["pin_attr"][receive])
        k, v = self.net_kv(endpoint).chunk(2, -1)
        message = segment_attention(
            heads(self.node_query(node)),
            heads(k),
            heads(v),
            macro[receive],
            r["macro_lengths"],
        ).flatten(1)
        return h + self.output(message) * (r["macro_lengths"] > 0)[:, None]


class CrossNetPolicy(AtomicPolicy):
    def __init__(self, parent):
        if parent.get("schema") not in (6, 7):
            raise ValueError("a complete schema-6 or schema-7 atomic parent is required")
        super().__init__(parent)
        if parent["schema"] == 6:
            self.load_state_dict(parent["policy"], strict=True)
        self.cross_net = CrossNetBlock()
        if parent["schema"] == 7:
            self.load_state_dict(parent["policy"], strict=True)
        if not all(torch.isfinite(v).all() for v in self.state_dict().values()):
            raise ValueError("nonfinite cross-net policy")

    def encode_nodes(self, obs):
        h, batch = super().encode_nodes(obs)
        return self.cross_net(h, obs.routing), batch


def load_cross_net(saved, device="cpu"):
    if saved.get("schema") != 7:
        raise ValueError("a schema-7 cross-net policy is required")
    return CrossNetPolicy(saved).to(device)


class CrossNetEpisode(AtomicEpisode):
    def observe(self):
        obs = super().observe()
        obs.routing = routing_observation(self, obs.local.batch.group.numpy())
        return obs
