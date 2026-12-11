"""Pressure calibration preserves the parent actor and uses guarded value updates."""

from copy import deepcopy

import pytest
import torch

from hierarchy_atomic import AtomicPolicy, action_pool
from hierarchy_atomic_training import fit_feedback
from hierarchy_endpoint_policy import EndpointPolicy
from test_hierarchy_atomic import checkpoint, feedback, fixture


def pressure(obs, queries, points):
    return torch.cat([points, points.sum(1, keepdim=True)], 1) * 0.001


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_identity_calibration_and_frozen_actor_after_training(device):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.set_num_threads(1)
    _, _, obs = fixture()
    parent = AtomicPolicy(checkpoint()).to(device).eval()
    policy = EndpointPolicy(parent, pressure, use_pressure=True).eval()
    queries = action_pool(obs)
    with torch.no_grad():
        encoded = policy.encode(obs)
        original = parent(obs, queries, encoded)
        result = policy(obs, queries, encoded)
    for name in original:
        torch.testing.assert_close(result[name], original[name], rtol=0, atol=0)
    before_parent = deepcopy(parent.state_dict())
    before_value = deepcopy(policy.value.state_dict())
    history, _ = fit_feedback(policy, [feedback(obs)], seed=0, updates=3, train_actor=False)
    assert all(row["accepted"] and row["coordinate_kl"] == 0 for row in history)
    assert any(not torch.equal(v, policy.value.state_dict()[k]) for k, v in before_value.items())
    for name, value in before_parent.items():
        torch.testing.assert_close(parent.state_dict()[name], value, rtol=0, atol=0)
    with torch.no_grad():
        result = policy(obs, queries, encoded)
    for name in ("point", "residual", "boxes", "span"):
        torch.testing.assert_close(result[name], original[name], rtol=0, atol=0)
    assert len(parent.value._forward_pre_hooks) == 0


def test_zero_input_control_computes_features_and_context_changes_value_only():
    _, _, obs = fixture()
    parent = AtomicPolicy(checkpoint()).eval()
    calls = []

    def record(*args):
        calls.append(len(args[1].index))
        return pressure(*args)

    policy = EndpointPolicy(parent, record, use_pressure=False).eval()
    with torch.no_grad():
        policy.value[0].weight.zero_()
        policy.value[0].bias.zero_()
        policy.value[0].weight[0, -1] = 1
        policy.value[-1].weight.zero_()
        policy.value[-1].bias.zero_()
        policy.value[-1].weight[2, 0] = 1
        queries = action_pool(obs).subset(slice(0, 7))
        encoded = parent.encode(obs)
        original = parent(obs, queries, encoded)
        control = policy(obs, queries, encoded)
        policy.use_pressure = True
        context = policy(obs, queries, encoded)
    assert calls == [7, 7]
    torch.testing.assert_close(control["priority"], original["priority"], rtol=0, atol=0)
    assert not torch.equal(context["priority"], original["priority"])
    torch.testing.assert_close(context["point"], original["point"], rtol=0, atol=0)
    policy.pressure = lambda *args: torch.full((len(queries.index), 3), float("nan"))
    with pytest.raises(ValueError, match="finite"):
        policy(obs, queries, encoded)
    assert len(parent.value._forward_pre_hooks) == 0


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_default_actor_training_matches_explicit_enabled_flag(device):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.set_num_threads(1)
    _, _, obs = fixture()
    state = AtomicPolicy(checkpoint()).state_dict()
    histories, parameters, optimizers = [], [], []
    for explicit in (False, True):
        policy = AtomicPolicy(checkpoint()).to(device)
        policy.load_state_dict(state)
        history, optimizer = fit_feedback(
            policy,
            [feedback(obs)],
            seed=2,
            updates=2,
            **({"train_actor": True} if explicit else {}),
        )
        histories.append(history)
        parameters.append(deepcopy(policy.state_dict()))
        optimizers.append(optimizer)
    assert histories[0] == histories[1]
    for name in parameters[0]:
        torch.testing.assert_close(parameters[0][name], parameters[1][name], rtol=0, atol=0)
    assert optimizers[0]["param_groups"] == optimizers[1]["param_groups"]
    for key in optimizers[0]["state"]:
        for name, value in optimizers[0]["state"][key].items():
            torch.testing.assert_close(value, optimizers[1]["state"][key][name], rtol=0, atol=0)
