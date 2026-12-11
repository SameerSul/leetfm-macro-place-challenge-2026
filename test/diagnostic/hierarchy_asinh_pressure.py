"""Offline pressure scaling with a checkpoint format that fixes its interpretation."""

import hashlib
from pathlib import Path

import torch

from hierarchy_atomic import load_atomic
from hierarchy_endpoint_policy import EndpointPolicy
from utils import constants as const


def asinh_pressure(raw):
    raw = torch.as_tensor(raw, dtype=torch.float64)
    if raw.ndim != 2 or raw.shape[1] != 3 or not torch.isfinite(raw).all():
        raise ValueError("finite wire/density/congestion rows are required")
    result = (raw * const.HIER_RL_REWARD_SCALE).asinh() / const.HIER_RL_REWARD_SCALE
    if not torch.isfinite(result).all():
        raise ValueError("pressure scaling overflowed")
    return result


def load_asinh_policy(checkpoint, root, device):
    saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if (
        saved.get("schema") != 9
        or saved.get("pressure_transform") != "asinh_reward_scaled_v1"
        or saved.get("training_method") not in {"zero_head", "pressure_head"}
        or saved.get("pressure_scale") != const.HIER_RL_REWARD_SCALE
        or saved.get("transfer_gain") != const.HIER_RL_GLOBAL_TRANSFER_GAIN
    ):
        raise ValueError("a matching schema-9 asinh-pressure checkpoint is required")
    parent_path = Path(root) / saved["parent"]["path"]
    if hashlib.sha256(parent_path.read_bytes()).hexdigest() != saved["parent"]["sha256"]:
        raise ValueError("the frozen parent checkpoint hash differs")
    parent = torch.load(parent_path, weights_only=True, map_location="cpu")

    def pressure(obs, queries, points):
        if obs is not policy.endpoint_observation or policy.endpoint is None:
            raise ValueError("a current private endpoint observation is required")
        raw = policy.endpoint(queries.index, points)
        policy.endpoint_rows[-1]["head_calls"] += 1
        policy.endpoint_rows[-1]["head_rows"] += len(queries.index)
        return asinh_pressure(raw)

    policy = EndpointPolicy(
        load_atomic(parent, device),
        pressure,
        use_pressure=saved["training_method"] == "pressure_head",
    ).eval()
    policy.load_state_dict(saved["policy"], strict=True)
    if not all(torch.isfinite(v).all() for v in policy.state_dict().values()):
        raise ValueError("nonfinite asinh-pressure policy")
    for key, value in policy.parent.state_dict().items():
        if not torch.equal(value.cpu(), parent["policy"][key]):
            raise ValueError(f"calibration changed frozen parent tensor {key}")
    policy.endpoint = policy.endpoint_observation = None
    policy.endpoint_rows = []
    return policy
