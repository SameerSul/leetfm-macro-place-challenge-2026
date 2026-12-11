"""Offline value calibration with a frozen atomic encoder and coordinate decoder."""

import torch
from torch import nn
from torch.nn import functional as F

from utils import constants as const


class EndpointPolicy(nn.Module):
    def __init__(self, parent, pressure, *, use_pressure):
        super().__init__()
        self.parent = parent
        self.pressure = pressure
        self.use_pressure = use_pressure
        self.value = nn.Sequential(
            nn.Linear(parent.value[0].in_features + 3, parent.value[0].out_features),
            nn.GELU(),
            nn.Linear(parent.value[0].out_features, 3),
        )
        nn.init.zeros_(self.value[-1].weight)
        nn.init.zeros_(self.value[-1].bias)
        self.value.to(parent.device)
        self.parent.requires_grad_(False)

    @property
    def device(self):
        return self.parent.device

    @property
    def coordinate(self):
        return self.parent.coordinate

    def clear_layout(self):
        self.parent.clear_layout()

    @torch.no_grad()
    def encode(self, obs):
        return self.parent.encode(obs)

    def forward(self, obs, queries, encoded=None):
        context = []
        hook = self.parent.value.register_forward_pre_hook(
            lambda module, args: context.append(args[0].detach())
        )
        try:
            with torch.no_grad():
                result = self.parent(obs, queries, encoded)
        finally:
            hook.remove()
        if len(context) != 1:
            raise ValueError("one parent query context is required")
        raw = torch.as_tensor(
            self.pressure(obs, queries, result["point"].detach()),
            device=self.device,
            dtype=torch.float64,
        )
        if raw.shape != (len(queries.index), 3) or not torch.isfinite(raw).all():
            raise ValueError("finite wire/density/congestion query features are required")
        # Match the existing exact-gain target scale without fitting normalization on evaluation.
        features = (raw * const.HIER_RL_REWARD_SCALE).clamp(-10, 10).to(context[0].dtype)
        if not self.use_pressure:
            features = torch.zeros_like(features)
        correction = self.value(torch.cat([context[0], features], -1))
        for column, name in enumerate(("gain", "legal", "improve")):
            result[name] = result[name] + correction[:, column]
        result["priority"] = (
            result["improve"] + result["gain"].tanh() + F.logsigmoid(result["legal"])
        )
        return result
