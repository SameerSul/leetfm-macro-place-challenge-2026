"""Context constraints must survive Adam while the original transformer stays fixed."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from hierarchy_atomic import AtomicPolicy, action_pool
from hierarchy_endpoint_policy import EndpointPolicy
from hierarchy_pressure_residual import freeze_residual_context
from test_hierarchy_atomic import checkpoint, fixture


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_only_pressure_columns_and_their_adam_moments_can_change(device):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.manual_seed(17)
    value = torch.nn.Sequential(torch.nn.Linear(7, 4), torch.nn.GELU(), torch.nn.Linear(4, 3)).to(
        device
    )
    policy = SimpleNamespace(value=value)
    handle = freeze_residual_context(policy)
    initial = value[0].weight.detach().clone()
    optimizer = torch.optim.Adam(value.parameters(), lr=0.05)
    x = torch.randn(12, 7, device=device)
    target = x[:, -3:].square()
    for _ in range(10):
        optimizer.zero_grad(set_to_none=True)
        (value(x) - target).square().mean().backward()
        optimizer.step()
        assert torch.count_nonzero(value[0].weight[:, :-3]) == 0
    state = optimizer.state[value[0].weight]
    assert torch.count_nonzero(state["exp_avg"][:, :-3]) == 0
    assert torch.count_nonzero(state["exp_avg_sq"][:, :-3]) == 0
    assert not torch.equal(value[0].weight[:, -3:], initial[:, -3:])
    other = x.clone()
    other[:, :-3] = torch.randn_like(other[:, :-3]) * 100
    torch.testing.assert_close(value(x), value(other), rtol=0, atol=0)
    handle.remove()


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_endpoint_parent_identity_then_fixed_coordinates_and_backbone(device):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.set_num_threads(1)
    _, _, obs = fixture()
    policy = EndpointPolicy(
        AtomicPolicy(checkpoint()).to(device).eval(),
        lambda obs, q, points: np.tile([0.001, 0.002, -0.001], (len(q.index), 1)),
        use_pressure=True,
    ).eval()
    original = {key: value.clone() for key, value in policy.parent.state_dict().items()}
    handle = freeze_residual_context(policy)
    queries = action_pool(obs).subset(slice(0, 16))
    with torch.no_grad():
        encoded = policy.encode(obs)
        baseline = policy.parent(obs, queries, encoded)
        initial = policy(obs, queries, encoded)
    for key, value in baseline.items():
        torch.testing.assert_close(initial[key], value, rtol=0, atol=0)
    optimizer = torch.optim.Adam(policy.value.parameters(), lr=0.001)
    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        result = policy(obs, queries, encoded)
        (result["gain"] - 1).square().mean().backward()
        optimizer.step()
    result = policy(obs, queries, encoded)
    torch.testing.assert_close(result["point"], baseline["point"], rtol=0, atol=0)
    for key, value in original.items():
        torch.testing.assert_close(policy.parent.state_dict()[key], value, rtol=0, atol=0)
    assert torch.count_nonzero(policy.value[0].weight[:, :-3]) == 0
    handle.remove()


@pytest.mark.parametrize("bad", ["narrow", "frozen"])
def test_invalid_training_layer_is_rejected(bad):
    value = torch.nn.Sequential(torch.nn.Linear(2 if bad == "narrow" else 7, 4))
    if bad == "frozen":
        value.requires_grad_(False)
    before = value[0].weight.detach().clone()
    with pytest.raises(ValueError):
        freeze_residual_context(SimpleNamespace(value=value))
    torch.testing.assert_close(value[0].weight, before, rtol=0, atol=0)
