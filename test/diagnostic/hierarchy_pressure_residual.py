"""Limit a calibration residual to its three pressure features during fitting."""

import torch


def freeze_residual_context(policy):
    weight = policy.value[0].weight
    if weight.ndim != 2 or weight.shape[1] < 3 or not weight.requires_grad:
        raise ValueError("a trainable context-plus-pressure input layer is required")
    with torch.no_grad():
        weight[:, :-3].zero_()

    def pressure_gradient(gradient):
        return torch.cat([torch.zeros_like(gradient[:, :-3]), gradient[:, -3:]], dim=1)

    return weight.register_hook(pressure_gradient)
