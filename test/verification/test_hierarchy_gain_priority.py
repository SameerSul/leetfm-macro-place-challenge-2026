"""Changing priority must leave weights, raw predictions and coordinates untouched."""

import pytest
import torch
from torch.nn import functional as F

from hierarchy_gain_priority import linear_gain_priority, use_linear_gain_priority


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_gain_magnitude_survives_the_priority_formula(device):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    result = dict(
        gain=torch.tensor([2.0, 5.0], device=device),
        improve=torch.tensor([1.0, 0.0], device=device),
        legal=torch.zeros(2, device=device),
    )
    original = result["improve"] + result["gain"].tanh() + F.logsigmoid(result["legal"])
    assert original.argmax().item() == 0
    assert linear_gain_priority(result).argmax().item() == 1


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_hook_preserves_raw_outputs_weights_and_collector_order(device):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    class Policy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.value = torch.nn.Parameter(torch.tensor([2.0, 5.0], device=device))

        def forward(self):
            output = dict(
                gain=self.value,
                improve=torch.tensor([1.0, 0.0], device=device),
                legal=torch.zeros(2, device=device),
                point=torch.tensor([[0.1, 0.2], [0.3, 0.4]], dtype=torch.float64, device=device),
            )
            output["priority"] = (
                output["improve"] + output["gain"].tanh() + F.logsigmoid(output["legal"])
            )
            return output

    policy = Policy()
    before = {key: value.clone() for key, value in policy.state_dict().items()}
    original = policy()
    handle = use_linear_gain_priority(policy)
    collected = []
    collector = policy.register_forward_hook(
        lambda module, args, result: collected.append(result["priority"].clone())
    )
    output = policy()
    torch.testing.assert_close(output["priority"], linear_gain_priority(original), rtol=0, atol=0)
    torch.testing.assert_close(collected[0], output["priority"], rtol=0, atol=0)
    for key in ("gain", "legal", "improve", "point"):
        torch.testing.assert_close(output[key], original[key], rtol=0, atol=0)
    for key, value in before.items():
        torch.testing.assert_close(policy.state_dict()[key], value, rtol=0, atol=0)
    handle.remove()
    collector.remove()
    torch.testing.assert_close(policy()["priority"], original["priority"], rtol=0, atol=0)
    assert not policy._forward_hooks
