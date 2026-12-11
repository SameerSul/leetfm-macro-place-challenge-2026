"""Offline ranking by complete source unit, with the existing calibration loss."""

import math

import torch
from torch.nn import functional as F

from hierarchy_atomic_training import feedback_loss as _calibration_loss
from run_hierarchy_gnn import gain_ranking_loss
from utils import constants as const


def source_unit_ranking_loss(scores, gains, sources):
    if (
        scores.ndim != 1
        or not scores.is_floating_point()
        or gains.shape != scores.shape
        or sources.shape != scores.shape
        or sources.dtype not in (torch.int32, torch.int64)
        or not torch.isfinite(scores).all()
        or not torch.isfinite(gains).all()
        or (sources < 0).any()
        or len(scores) > const.HIER_RL_FIX_BATCH
        or const.HIER_GNN_RANK_ANCHORS < 1
    ):
        raise ValueError(
            "finite sampled scores/gains and matching nonnegative source units required"
        )
    retained = gains.to(scores).detach()
    retained = torch.where(retained > 1e-6, retained, 0.0)
    groups = {}
    for row, source in enumerate(sources.detach().cpu().tolist()):
        groups.setdefault(source, []).append(row)
    if len(groups) == len(scores):
        return gain_ranking_loss(scores, retained)
    labels = retained.cpu()
    source_scores, source_gains, query_losses = [], [], []
    for rows in groups.values():
        index = torch.tensor(rows, device=scores.device, dtype=torch.long)
        unit_scores = scores[index]
        unit_gains = labels[rows]
        source_scores.append(unit_scores.max())
        source_gains.append(unit_gains.max())
        if len(rows) > 1 and unit_gains.max() > unit_gains.min():
            unit_gains = unit_gains.to(scores)
            # Full within-unit pairs keep repeated mode catalogs from changing a unit's weight.
            weights = (unit_gains[:, None] - unit_gains[None, :]).clamp_min(0)
            penalties = F.softplus(unit_scores[None, :] - unit_scores[:, None])
            query_losses.append((weights * penalties).sum() / weights.sum())
    terms = []
    source_gains = torch.stack(source_gains).to(scores)
    if source_gains.max() > source_gains.min():
        terms.append(gain_ranking_loss(torch.stack(source_scores), source_gains))
    if query_losses:
        terms.append(torch.stack(query_losses).mean())
    return torch.stack(terms).mean() if terms else scores.sum() * 0


def source_unit_feedback_loss(policy, transition, selected, encoded):
    weight = const.HIER_RL_FIX_RANK_WEIGHT
    if not weight:
        return _calibration_loss(policy, transition, selected, encoded)
    if not math.isfinite(weight) or weight < 0:
        raise ValueError("atomic ranking weight must be finite and nonnegative")
    priorities = []

    def capture(module, args, output):
        if not priorities:
            priorities.append(output["priority"])

    # Reuse the actual calibration forward; later actor-imitation calls stay unchanged.
    handle = policy.register_forward_hook(capture)
    const.HIER_RL_FIX_RANK_WEIGHT = 0
    try:
        calibration, parts = _calibration_loss(policy, transition, selected, encoded)
    finally:
        const.HIER_RL_FIX_RANK_WEIGHT = weight
        handle.remove()
    if len(priorities) != 1:
        raise ValueError("one feedback priority output is required")
    admitted = torch.where(transition.improved[selected], transition.gains[selected], 0.0)
    ranking = source_unit_ranking_loss(
        priorities[0], admitted, transition.queries.index[selected, 0]
    )
    loss = calibration + weight * ranking
    if not torch.isfinite(loss):
        raise ValueError("nonfinite atomic feedback loss")
    return loss, dict(parts, ranking=float(ranking.detach()))
