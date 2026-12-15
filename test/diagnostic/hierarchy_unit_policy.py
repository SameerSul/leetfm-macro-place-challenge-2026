"""Offline source selection and rigid destination proposals over a frozen spatial ranker."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from placer.learning.hierarchy_data import Candidate, mean_pool
from utils import constants as const


def menus(batch, logits):
    """Group relocation slots by complete member tuple. Swaps have no single source."""
    count = len(batch.candidate_group)
    members = batch.move_index.tolist()
    lengths = torch.bincount(batch.move_candidate, minlength=count).tolist()
    groups = {}
    start = 0
    for j, (size, relocation) in enumerate(
        zip(lengths, batch.candidate_attr[:, 0].tolist(), strict=True)
    ):
        if relocation:
            key = tuple(members[start : start + size])
            groups.setdefault(key, []).append(j)
        start += size
    if not groups:
        return None
    slots = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(g) for g in groups.values()], batch_first=True, padding_value=-1
    )
    pooled = mean_pool(
        torch.cat([batch.x[batch.move_index], batch.move_attr], 1), batch.move_candidate, count
    )
    features = torch.cat([pooled, logits[:, None]], 1)
    return slots, features[slots.clamp_min(0)]


class UnitPolicy(nn.Module):
    """Attend across a unit's candidate endpoints, then predict move value and direction."""

    def __init__(self):
        super().__init__()
        self.control = False
        width = const.HIER_GNN_WIDTH
        self.input = nn.Linear(16 + 5 + 1, width)
        self.block = nn.TransformerEncoderLayer(
            width,
            const.HIER_TRANSFORMER_HEADS,
            dim_feedforward=2 * width,
            dropout=0,
            batch_first=True,
        )
        self.value = nn.Linear(width, 1)
        self.destination = nn.Linear(width, 1)

    def forward(self, features, valid):
        if self.control:
            features = torch.zeros_like(features)
        h = self.block(self.input(features), src_key_padding_mask=~valid)
        pooled = (h * valid[..., None]).sum(1) / valid.sum(1, keepdim=True)
        scores = self.destination(h).squeeze(-1).masked_fill(~valid, -torch.inf)
        return self.value(pooled).squeeze(-1), scores


def targets(slots, eligible, gains):
    """Train only on units with an individually scored action."""
    usable = (slots >= 0) & eligible[slots.clamp_min(0)]
    best, index = gains[slots.clamp_min(0)].masked_fill(~usable, -torch.inf).max(1)
    return usable.any(1), best > 1e-6, index


def loss(outputs, labels):
    values, destinations = outputs
    known, improved, index = labels
    if not known.any():
        raise ValueError("no scored relocation sources")
    result = F.binary_cross_entropy_with_logits(values[known], improved[known].float())
    if improved.any():
        result = result + F.cross_entropy(destinations[improved], index[improved])
    return result


@torch.no_grad()
def generate(model, batch, moves, logits, xy, canvas):
    """Blend endpoints with one common displacement per unit, keeping the full original pool."""
    data = menus(batch, logits)
    if data is None:
        return moves, logits.numpy()
    slots, features = data
    device = next(model.parameters()).device
    values, destinations = model(features.to(device), (slots >= 0).to(device))
    if (
        not torch.isfinite(values).all()
        or not torch.isfinite(destinations[slots.to(device) >= 0]).all()
    ):
        raise ValueError("nonfinite unit prediction")
    weights = destinations.softmax(1).cpu()
    offsets = (weights[..., None] * features[:, :, 16:18]).sum(1).double().numpy() * canvas
    scores = logits.numpy().copy()
    extras, priorities = [], []
    for row, value, shift in zip(slots.numpy(), values.cpu().numpy(), offsets, strict=True):
        ids = row[row >= 0]
        scores[ids] += value
        if value <= 0 or len(ids) < 2:
            continue
        members = moves[ids[0]].indices
        target = (xy[members] + shift).astype(np.float32).astype(float)
        if np.array_equal(target, xy[members]) or any(
            np.array_equal(target, moves[i].targets) for i in ids
        ):
            continue
        extras.append(Candidate(members, target, "relocate", 0.0))
        priorities.append(scores[ids].max())
    return moves + extras, np.concatenate([scores, np.asarray(priorities, dtype=scores.dtype)])
