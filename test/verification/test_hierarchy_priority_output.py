"""Separate output routing preserves the frozen actor and existing replay semantics."""

from copy import deepcopy
import hashlib

import numpy as np
import pytest
import torch

from hierarchy_asinh_pressure import asinh_pressure, load_asinh_policy
from hierarchy_atomic import AtomicPolicy, action_pool, choose_queries
from hierarchy_atomic_training import fit_feedback
from hierarchy_endpoint_policy import EndpointPolicy
from hierarchy_endpoint_replay import load_endpoint_policy
from hierarchy_priority_output import PriorityOutputPolicy, load_priority_policy
from hierarchy_stream import select_streamed
from test_hierarchy_atomic import checkpoint, feedback, fixture
from test_hierarchy_endpoint_policy import pressure
from test_hierarchy_stream import reference
from utils import constants as const


@pytest.fixture(params=["cpu", "cuda:0"])
def device(request):
    if request.param.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.set_num_threads(1)
    return request.param


def make_policy(device, *, use_pressure=True):
    return PriorityOutputPolicy(
        AtomicPolicy(checkpoint()).to(device).eval(),
        lambda *args: asinh_pressure(pressure(*args)),
        use_pressure=use_pressure,
    ).eval()


@pytest.mark.parametrize("use_pressure", [False, True])
def test_initial_identity_hidden_initialization_and_guarded_updates(
    device, use_pressure, monkeypatch
):
    _, _, obs = fixture()
    torch.manual_seed(42)
    old = EndpointPolicy(
        AtomicPolicy(checkpoint()).to(device), pressure, use_pressure=use_pressure
    ).eval()
    torch.manual_seed(42)
    policy = make_policy(device, use_pressure=use_pressure)
    for key, value in old.value[0].state_dict().items():
        torch.testing.assert_close(policy.value[0].state_dict()[key], value, rtol=0, atol=0)
    assert policy.value[-1].out_features == 4
    queries = action_pool(obs)
    before = deepcopy(policy.parent.state_dict())
    with torch.no_grad():
        encoded = policy.encode(obs)
        original = policy.parent(obs, queries, encoded)
        output = policy(obs, queries, encoded)
    for key in original:
        torch.testing.assert_close(output[key], original[key], rtol=0, atol=0)
    monkeypatch.setattr(const, "HIER_RL_FIX_RANK_WEIGHT", 1.0)
    history, optimizer = fit_feedback(
        policy, [feedback(obs)], seed=0, updates=3, frozen=True, train_actor=False
    )
    assert all(row["accepted"] and row["coordinate_kl"] == 0 for row in history)
    assert any(row["loss"]["ranking"] > 0 for row in history)
    assert len(optimizer["state"]) == 4
    assert torch.count_nonzero(policy.value[-1].weight[3])
    for key, value in before.items():
        torch.testing.assert_close(policy.parent.state_dict()[key], value, rtol=0, atol=0)
    with torch.no_grad():
        output = policy(obs, queries, encoded)
    for key in ("point", "residual", "boxes", "span"):
        torch.testing.assert_close(output[key], original[key], rtol=0, atol=0)
    assert not policy.parent.value._forward_pre_hooks


def test_auxiliary_biases_do_not_change_priority_and_gradients_route_to_their_outputs(device):
    _, _, obs = fixture()
    policy = make_policy(device)
    queries = action_pool(obs)
    with torch.no_grad():
        encoded = policy.encode(obs)
        original = policy.parent(obs, queries, encoded)
        policy.value[-1].bias.copy_(torch.tensor([0.5, -0.5, 1.0, 0.25], device=device))
        output = policy(obs, queries, encoded)
    for column, key in enumerate(("gain", "legal", "improve")):
        torch.testing.assert_close(
            output[key], original[key] + policy.value[-1].bias[column], rtol=0, atol=0
        )
    torch.testing.assert_close(output["priority"], original["priority"] + 0.25, rtol=0, atol=0)
    with torch.no_grad():
        policy.value[-1].bias[:3].fill_(7)
    changed = policy(obs, queries, encoded)
    torch.testing.assert_close(changed["priority"], output["priority"], rtol=0, atol=0)
    gradient = torch.autograd.grad(changed["priority"].sum(), policy.value[-1].bias)[0]
    assert torch.count_nonzero(gradient[:3]) == 0 and gradient[3] == len(queries.index)
    changed = policy(obs, queries, encoded)
    gradient = torch.autograd.grad(
        sum(changed[key].sum() for key in ("gain", "legal", "improve")),
        policy.value[-1].bias,
    )[0]
    assert gradient[3] == 0 and torch.all(gradient[:3] == len(queries.index))


def test_zero_feature_control_and_invalid_pressure_cleanup(device):
    _, _, obs = fixture()
    policy = make_policy(device, use_pressure=False)
    queries = action_pool(obs)
    inputs = []
    handle = policy.value[0].register_forward_pre_hook(
        lambda module, args: inputs.append(args[0].detach())
    )
    try:
        with torch.no_grad():
            policy(obs, queries)
    finally:
        handle.remove()
    assert torch.count_nonzero(inputs[0][:, -3:]) == 0
    policy.pressure = lambda *args: torch.full((len(queries.index), 3), float("nan"))
    with pytest.raises(ValueError, match="finite"):
        policy(obs, queries)
    assert not policy.parent.value._forward_pre_hooks


def test_streamed_selection_preserves_scores_points_rng_and_tested_set(device, monkeypatch):
    monkeypatch.setattr(const, "HIER_RL_FIX_QUERY_CHUNK", 17)
    monkeypatch.setattr(const, "HIER_RL_FIX_PROPOSALS", 4)
    monkeypatch.setattr(const, "HIER_RL_FIX_EXPLORE", 2)
    _, _, obs = fixture()
    policy = make_policy(device)
    with torch.no_grad():
        policy.value[-1].weight.uniform_(-0.01, 0.01)
        encoded = policy.encode(obs)
    pool, values, points = reference(policy, obs, encoded)
    expected_rng, actual_rng = np.random.default_rng(1), np.random.default_rng(1)
    expected_tested, actual_tested = set(), set()
    selected = choose_queries(obs, pool, values, expected_rng, expected_tested)
    actual, targets, stats = select_streamed(policy, obs, encoded, actual_rng, actual_tested)
    torch.testing.assert_close(actual.index, pool.index[selected], rtol=0, atol=0)
    np.testing.assert_array_equal(targets, points[selected])
    assert actual_tested == expected_tested
    assert actual_rng.bit_generator.state == expected_rng.bit_generator.state
    assert stats["coordinate_rows_skipped"] == 0


def saved_policy(tmp_path):
    model = make_policy("cpu")
    parent_path = tmp_path / "parent.pt"
    torch.save(dict(schema=6, policy=model.parent.state_dict()), parent_path)
    with torch.no_grad():
        model.value[-1].weight.fill_(0.01)
    saved = dict(
        schema=10,
        priority_output="separate_residual_v1",
        pressure_transform="asinh_reward_scaled_v1",
        pressure_scale=const.HIER_RL_REWARD_SCALE,
        training_method="pressure_head",
        transfer_gain=const.HIER_RL_GLOBAL_TRANSFER_GAIN,
        parent=dict(
            path=parent_path.name, sha256=hashlib.sha256(parent_path.read_bytes()).hexdigest()
        ),
        policy=model.state_dict(),
    )
    path = tmp_path / "policy.pt"
    torch.save(saved, path)
    return path, saved


def test_schema10_roundtrip_context_and_legacy_loader_rejection(device, tmp_path):
    path, saved = saved_policy(tmp_path)
    model = load_priority_policy(path, tmp_path, device)
    _, _, obs = fixture()
    queries = action_pool(obs)
    for key, value in saved["policy"].items():
        torch.testing.assert_close(model.state_dict()[key].cpu(), value, rtol=0, atol=0)
    for loader in (load_endpoint_policy, load_asinh_policy):
        with pytest.raises(ValueError, match="schema-"):
            loader(path, tmp_path, device)
    with pytest.raises(ValueError, match="current private"):
        model.pressure(obs, queries, queries.point)
    model.endpoint_observation = obs
    model.endpoint = lambda index, points: pressure(obs, queries, points)
    model.endpoint_rows = [dict(head_calls=0, head_rows=0)]
    expected_model = make_policy(device)
    expected_model.load_state_dict(saved["policy"])
    with torch.no_grad():
        encoded = model.encode(obs)
        actual = model(obs, queries, encoded)
        expected = expected_model(obs, queries, encoded)
    for key in actual:
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
    assert model.endpoint_rows == [dict(head_calls=1, head_rows=len(queries.index))]


def test_loader_rejects_metadata_nonfinite_and_tampered_parent(tmp_path):
    path, original = saved_policy(tmp_path)
    for key, value in [
        ("schema", 9),
        ("priority_output", "unknown"),
        ("pressure_transform", "unknown"),
        ("pressure_scale", 999),
        ("transfer_gain", 0.01),
        ("training_method", "unknown"),
    ]:
        torch.save(dict(original, **{key: value}), path)
        with pytest.raises(ValueError, match="schema-10"):
            load_priority_policy(path, tmp_path, "cpu")
    saved = deepcopy(original)
    saved["parent"]["sha256"] = "wrong"
    torch.save(saved, path)
    with pytest.raises(ValueError, match="hash differs"):
        load_priority_policy(path, tmp_path, "cpu")
    saved = deepcopy(original)
    saved["policy"]["value.0.weight"][0, 0] = float("nan")
    torch.save(saved, path)
    with pytest.raises(ValueError, match="nonfinite"):
        load_priority_policy(path, tmp_path, "cpu")
    parent_key = next(key for key in original["policy"] if key.startswith("parent."))
    for change in ("value", "dtype"):
        saved = deepcopy(original)
        if change == "value":
            saved["policy"][parent_key].reshape(-1)[0] += 0.25
        else:
            saved["policy"][parent_key] = saved["policy"][parent_key].double()
        torch.save(saved, path)
        with pytest.raises(ValueError, match="changed frozen parent"):
            load_priority_policy(path, tmp_path, "cpu")
