"""Smooth pressure inputs preserve frozen coordinates and explicit loader semantics."""

from copy import deepcopy
import hashlib
import math

import pytest
import torch

from hierarchy_asinh_pressure import asinh_pressure, load_asinh_policy
from hierarchy_atomic import AtomicPolicy, action_pool
from hierarchy_atomic_training import fit_feedback
from hierarchy_endpoint_policy import EndpointPolicy
from hierarchy_endpoint_replay import load_endpoint_policy
from test_hierarchy_atomic import checkpoint, feedback, fixture
from test_hierarchy_endpoint_policy import pressure
from utils import constants as const


@pytest.fixture(params=["cpu", "cuda:0"])
def device(request):
    if request.param.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.set_num_threads(1)
    return request.param


def test_transform_preserves_magnitude_sign_and_small_inputs(device):
    raw = torch.tensor([[0, 1e-9, -1e-9], [0.01, 0.1, 1]], device=device, dtype=torch.float64)
    before = raw.clone()
    transformed = asinh_pressure(raw)
    expected = torch.tensor(
        [[math.asinh(float(x) * 1000) / 1000 for x in row] for row in raw],
        device=device,
        dtype=torch.float64,
    )
    torch.testing.assert_close(transformed, expected, rtol=2e-15, atol=1e-18)
    torch.testing.assert_close(raw, before, rtol=0, atol=0)
    assert transformed[0, 0] == 0 and transformed[0, 1] == -transformed[0, 2]
    assert torch.all(torch.diff(transformed[1]) > 0)
    assert torch.all((raw[1] * 1000).clamp(-10, 10) == 10)
    assert torch.all(torch.diff((transformed[1] * 1000).clamp(-10, 10)) > 0)
    torch.testing.assert_close(transformed[0, 1:], raw[0, 1:], rtol=1e-12, atol=0)
    assert asinh_pressure(torch.empty(0, 3, device=device)).shape == (0, 3)


@pytest.mark.parametrize(
    "raw",
    [
        torch.zeros(3),
        torch.full((1, 3), float("nan")),
        torch.full((1, 3), float("inf")),
        torch.full((1, 3), 1e308, dtype=torch.float64),
    ],
)
def test_invalid_or_overflowing_pressure_rejected(raw):
    with pytest.raises(ValueError):
        asinh_pressure(raw)


@pytest.mark.parametrize("use_pressure", [False, True])
def test_actual_head_features_parent_identity_and_frozen_coordinates(device, use_pressure):
    _, _, obs = fixture()
    parent = AtomicPolicy(checkpoint()).to(device).eval()
    policy = EndpointPolicy(
        parent, lambda *args: asinh_pressure(pressure(*args)), use_pressure=use_pressure
    ).eval()
    before = deepcopy(parent.state_dict())
    queries = action_pool(obs)
    captured = []
    handle = policy.value[0].register_forward_pre_hook(
        lambda module, args: captured.append(args[0].detach())
    )
    try:
        with torch.no_grad():
            encoded = policy.encode(obs)
            original = parent(obs, queries, encoded)
            output = policy(obs, queries, encoded)
    finally:
        handle.remove()
    for key in original:
        torch.testing.assert_close(output[key], original[key], rtol=0, atol=0)
    expected = (
        (asinh_pressure(pressure(obs, queries, original["point"])) * 1000).clamp(-10, 10).float()
    )
    if not use_pressure:
        expected.zero_()
    torch.testing.assert_close(captured[0][:, -3:], expected, rtol=0, atol=0)
    history, _ = fit_feedback(policy, [feedback(obs)], seed=0, updates=3, train_actor=False)
    assert all(row["accepted"] and row["coordinate_kl"] == 0 for row in history)
    for key, value in before.items():
        torch.testing.assert_close(parent.state_dict()[key], value, rtol=0, atol=0)
    with torch.no_grad():
        output = policy(obs, queries, encoded)
    for key in ("point", "residual", "boxes", "span"):
        torch.testing.assert_close(output[key], original[key], rtol=0, atol=0)


def saved_policy(tmp_path):
    parent = AtomicPolicy(checkpoint()).eval()
    parent_path = tmp_path / "parent.pt"
    torch.save(dict(schema=6, policy=parent.state_dict()), parent_path)
    model = EndpointPolicy(parent, pressure, use_pressure=True).eval()
    with torch.no_grad():
        model.value[-1].weight.fill_(0.01)
    saved = dict(
        schema=9,
        pressure_transform="asinh_reward_scaled_v1",
        pressure_scale=const.HIER_RL_REWARD_SCALE,
        training_method="pressure_head",
        transfer_gain=const.HIER_RL_GLOBAL_TRANSFER_GAIN,
        policy=model.state_dict(),
        parent=dict(
            path=parent_path.name, sha256=hashlib.sha256(parent_path.read_bytes()).hexdigest()
        ),
    )
    path = tmp_path / "policy.pt"
    torch.save(saved, path)
    return path, saved


def test_loader_roundtrip_requires_current_context_and_old_loader_rejects(device, tmp_path):
    path, saved = saved_policy(tmp_path)
    model = load_asinh_policy(path, tmp_path, device)
    for key, value in saved["policy"].items():
        torch.testing.assert_close(model.state_dict()[key].cpu(), value, rtol=0, atol=0)
    _, _, obs = fixture()
    queries = action_pool(obs)
    with pytest.raises(ValueError, match="schema-8"):
        load_endpoint_policy(path, tmp_path, device)
    with pytest.raises(ValueError, match="current private"):
        model.pressure(obs, queries, queries.point)
    model.endpoint_observation = obs
    model.endpoint = lambda index, points: pressure(obs, queries, points)
    model.endpoint_rows = [dict(head_calls=0, head_rows=0)]
    with torch.no_grad():
        encoded = model.encode(obs)
        actual = model(obs, queries, encoded)
        expected_model = EndpointPolicy(
            model.parent, lambda *args: asinh_pressure(pressure(*args)), use_pressure=True
        ).eval()
        expected_model.load_state_dict(saved["policy"])
        expected = expected_model(obs, queries, encoded)
    for key in actual:
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
    assert model.endpoint_rows == [dict(head_calls=1, head_rows=len(queries.index))]


def test_loader_rejects_wrong_metadata_parent_and_nonfinite_weights(tmp_path):
    path, original = saved_policy(tmp_path)
    for key, value in [
        ("schema", 8),
        ("pressure_transform", "unknown"),
        ("pressure_scale", 999),
        ("transfer_gain", 0.01),
        ("training_method", "unknown"),
    ]:
        saved = dict(original, **{key: value})
        torch.save(saved, path)
        with pytest.raises(ValueError, match="schema-9"):
            load_asinh_policy(path, tmp_path, "cpu")
    saved = deepcopy(original)
    saved["parent"]["sha256"] = "wrong"
    torch.save(saved, path)
    with pytest.raises(ValueError, match="hash differs"):
        load_asinh_policy(path, tmp_path, "cpu")
    saved = deepcopy(original)
    saved["policy"]["value.0.weight"][0, 0] = float("nan")
    torch.save(saved, path)
    with pytest.raises(ValueError, match="nonfinite"):
        load_asinh_policy(path, tmp_path, "cpu")
    saved = deepcopy(original)
    parent_key = next(key for key in saved["policy"] if key.startswith("parent."))
    saved["policy"][parent_key].reshape(-1)[0] += 0.25
    torch.save(saved, path)
    with pytest.raises(ValueError, match="changed frozen parent"):
        load_asinh_policy(path, tmp_path, "cpu")


def test_zero_control_weights_metrics_and_adam_match_old_transform(device):
    _, _, obs = fixture()
    states, histories, optimizers = [], [], []
    for transform in (lambda x: x, asinh_pressure):
        torch.manual_seed(42)
        model = EndpointPolicy(
            AtomicPolicy(checkpoint()).to(device),
            lambda *args: transform(pressure(*args)),
            use_pressure=False,
        ).eval()
        history, optimizer = fit_feedback(
            model, [feedback(obs)], seed=1, updates=2, train_actor=False
        )
        states.append(deepcopy(model.state_dict()))
        histories.append(history)
        optimizers.append(optimizer)
    assert histories[0] == histories[1]
    assert optimizers[0]["param_groups"] == optimizers[1]["param_groups"]
    for key in states[0]:
        torch.testing.assert_close(states[0][key], states[1][key], rtol=0, atol=0)
    for parameter, values in optimizers[0]["state"].items():
        for key, value in values.items():
            torch.testing.assert_close(
                value, optimizers[1]["state"][parameter][key], rtol=0, atol=0
            )
