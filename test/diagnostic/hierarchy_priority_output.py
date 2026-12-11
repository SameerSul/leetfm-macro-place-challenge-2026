"""Offline priority residual with auxiliary gain, legality and admission outputs."""

import hashlib
from pathlib import Path

import torch
from torch import nn

from hierarchy_asinh_pressure import asinh_pressure
from hierarchy_atomic import load_atomic
from hierarchy_endpoint_policy import EndpointPolicy
from utils import constants as const


class PriorityOutputPolicy(EndpointPolicy):
    def __init__(self, parent, pressure, *, use_pressure):
        super().__init__(parent, pressure, use_pressure=use_pressure)
        # Keep the original hidden initialization; only the final output routing changes.
        self.value[-1] = nn.Linear(self.value[-1].in_features, 4).to(self.device)
        nn.init.zeros_(self.value[-1].weight)
        nn.init.zeros_(self.value[-1].bias)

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
        features = (raw * const.HIER_RL_REWARD_SCALE).clamp(-10, 10).to(context[0].dtype)
        if not self.use_pressure:
            features = torch.zeros_like(features)
        correction = self.value(torch.cat([context[0], features], -1))
        priority = result["priority"] + correction[:, 3]
        for column, name in enumerate(("gain", "legal", "improve")):
            result[name] = result[name] + correction[:, column]
        result["priority"] = priority
        return result


def load_priority_policy(checkpoint, root, device):
    saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if (
        saved.get("schema") != 10
        or saved.get("priority_output") != "separate_residual_v1"
        or saved.get("pressure_transform") != "asinh_reward_scaled_v1"
        or saved.get("training_method") not in {"zero_head", "pressure_head"}
        or saved.get("pressure_scale") != const.HIER_RL_REWARD_SCALE
        or saved.get("transfer_gain") != const.HIER_RL_GLOBAL_TRANSFER_GAIN
    ):
        raise ValueError("a matching schema-10 separate-priority checkpoint is required")
    parent_path = Path(root) / saved["parent"]["path"]
    if hashlib.sha256(parent_path.read_bytes()).hexdigest() != saved["parent"]["sha256"]:
        raise ValueError("the frozen parent checkpoint hash differs")
    parent = torch.load(parent_path, weights_only=True, map_location="cpu")
    for key, expected in parent["policy"].items():
        embedded = saved["policy"].get("parent." + key)
        if (
            embedded is None
            or embedded.shape != expected.shape
            or embedded.dtype != expected.dtype
            or not torch.equal(
                embedded.reshape(-1).contiguous().view(torch.uint8),
                expected.reshape(-1).contiguous().view(torch.uint8),
            )
        ):
            raise ValueError(f"calibration changed frozen parent tensor {key}")

    def pressure(obs, queries, points):
        if obs is not policy.endpoint_observation or policy.endpoint is None:
            raise ValueError("a current private endpoint observation is required")
        raw = policy.endpoint(queries.index, points)
        policy.endpoint_rows[-1]["head_calls"] += 1
        policy.endpoint_rows[-1]["head_rows"] += len(queries.index)
        return asinh_pressure(raw)

    policy = PriorityOutputPolicy(
        load_atomic(parent, device),
        pressure,
        use_pressure=saved["training_method"] == "pressure_head",
    ).eval()
    policy.load_state_dict(saved["policy"], strict=True)
    if not all(torch.isfinite(value).all() for value in policy.state_dict().values()):
        raise ValueError("nonfinite separate-priority policy")
    policy.endpoint = policy.endpoint_observation = None
    policy.endpoint_rows = []
    return policy
