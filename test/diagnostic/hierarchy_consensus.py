"""Offline GPU ensemble and candidate-dependent mixture of frozen rankers."""

import torch
from torch import nn
from torch.func import functional_call, stack_module_state

from hierarchy_spatial import neighborhoods, shared_nets
from placer.learning.hierarchy_data import mean_pool
from placer.learning.hierarchy_transformer import attention_buckets, AttentionBucket


def features(batch, scores):
    """Candidate features use the original floor only. Labels never enter the gate."""
    a, b, c = scores
    disagreement = torch.stack([(a - b).abs(), (a - c).abs(), (b - c).abs()], dim=1)
    members = torch.cat(
        [batch.x[batch.move_index, 8:9], batch.move_attr[:, :2].abs(), batch.move_attr[:, 2:]],
        dim=1,
    )
    pooled = mean_pool(members, batch.move_candidate, len(batch.candidate_group))
    return torch.cat(
        [scores.T, scores.mean(0)[:, None], disagreement, pooled, batch.candidate_attr], dim=1
    )


class Consensus(nn.Module):
    """A zero-context control learns only design-independent ensemble weights."""

    def __init__(self, contextual=True):
        super().__init__()
        self.contextual = contextual
        self.gate = nn.Sequential(nn.Linear(17, 16), nn.ReLU(), nn.Linear(16, 3))
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

    def forward(self, x):
        weights = self.gate(x if self.contextual else torch.zeros_like(x)).softmax(-1)
        return (weights * x[:, :3]).sum(-1), weights


def prepare(batch, canvas, graph):
    """Create a bounded cache for one immutable floor and its complete candidate menu."""
    ids = neighborhoods(batch, canvas)
    return batch, ids, shared_nets(batch, ids, graph), attention_buckets(batch)


def stage(prepared, device):
    batch, ids, flags, buckets = prepared
    layout = [
        AttentionBucket(*(t.to(device) for t in (b.indices, b.valid, b.hops, b.weight)))
        for b in buckets
    ]
    return batch.to(device), ids.to(device), flags.to(device), layout


class Ensemble:
    def __init__(self, trials, device):
        self.pair = [trials[f"spatial_{i}"][1].to(device).eval() for i in (0, 1)]
        self.third = trials["spatial_0"][0].to(device).eval()
        self.state = stack_module_state(self.pair)

    @torch.no_grad()
    def predict(self, prepared, *, serial=False):
        batch, ids, flags, layout = prepared
        for model in (*self.pair, self.third):
            model._layouts[id(batch)] = (batch, layout)
        try:
            if serial:
                spatial = torch.stack([m(batch, ids, flags) for m in self.pair])
            else:

                def one(params, buffers):
                    return functional_call(self.pair[0], (params, buffers), (batch, ids, flags))

                spatial = torch.vmap(one)(*self.state)
            return torch.cat([spatial, self.third(batch)[None]])
        finally:
            for model in (*self.pair, self.third):
                model._layouts.clear()


def vote(batch, scores, gates):
    """Return stable ranking scores. Interleaving keeps each candidate's first appearance."""
    ranks = scores[:2].argsort(descending=True, stable=True).argsort()
    logits = dict(
        spatial_0=scores[0],
        spatial_1=scores[1],
        hierarchy=scores[2],
        average=scores[:2].mean(0),
        average_three=scores.mean(0),
        rank=-ranks.sum(0),
        interleave=-torch.minimum(2 * ranks[0], 2 * ranks[1] + 1),
    )
    x = features(batch, scores)
    weights = {}
    for label, gate in gates.items():
        logits[label], weights[label] = gate(x)
    return logits, weights
