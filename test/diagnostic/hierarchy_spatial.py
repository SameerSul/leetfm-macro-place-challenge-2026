"""Offline spatial influence reports for individual moves."""

import torch

from placer.learning.spatial import incident_nets, score, spatial_attention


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
