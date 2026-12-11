"""Source-unit supervision preserves inference, calibration and forward counts."""

from copy import deepcopy
from dataclasses import replace

import pytest
import torch

import hierarchy_atomic_training as training
from hierarchy_asinh_pressure import asinh_pressure
from hierarchy_atomic import AtomicPolicy, Queries
from hierarchy_endpoint_policy import EndpointPolicy
from hierarchy_source_ranking import source_unit_feedback_loss, source_unit_ranking_loss
from run_hierarchy_gnn import gain_ranking_loss
from test_hierarchy_atomic import checkpoint, feedback, fixture
from test_hierarchy_endpoint_policy import pressure
from utils import constants as const


@pytest.fixture(params=["cpu", "cuda:0"])
def device(request):
    if request.param.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.set_num_threads(1)
    return request.param


def model(device):
    return EndpointPolicy(
        AtomicPolicy(checkpoint()).to(device),
        lambda *args: asinh_pressure(pressure(*args)),
        use_pressure=True,
    ).eval()


def test_distinct_sources_and_single_source_match_existing_loss(device):
    scores = torch.tensor([0.3, -0.2, 0.5, 0.1], device=device, requires_grad=True)
    gains = torch.tensor([0.2, 0.0, 0.1, 0.05], device=device)
    for sources in [torch.arange(4), torch.zeros(4, dtype=torch.long)]:
        expected = gain_ranking_loss(scores, gains)
        actual = source_unit_ranking_loss(scores, gains, sources)
        if len(torch.unique(sources)) == len(scores):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        else:
            torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)
        a = torch.autograd.grad(actual, scores)[0]
        b = torch.autograd.grad(expected, scores)[0]
        torch.testing.assert_close(a, b, rtol=1e-6, atol=1e-7)


def test_duplicate_complete_unit_catalog_preserves_loss_and_gradient(device):
    scores = torch.tensor(
        [-0.2, 0.8, 0.5, -0.4, 0.1, 0.7],
        device=device,
        dtype=torch.float64,
        requires_grad=True,
    )
    gains = torch.tensor([1.0, 0.0, 0.9, 0.0, 0.1, 0.0], device=device, dtype=torch.float64)
    sources = torch.tensor([0, 0, 1, 1, 2, 2])
    duplicate = torch.tensor([0, 1, 2, 3, 2, 3, 4, 5], device=device)
    actual = source_unit_ranking_loss(scores, gains, sources)
    repeated = source_unit_ranking_loss(
        scores[duplicate], gains[duplicate], sources[duplicate.cpu()]
    )
    torch.testing.assert_close(actual, repeated, rtol=1e-12, atol=1e-12)
    a = torch.autograd.grad(actual, scores)[0]
    b = torch.autograd.grad(repeated, scores)[0]
    torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-12)
    assert not torch.isclose(
        gain_ranking_loss(scores, gains), gain_ranking_loss(scores[duplicate], gains[duplicate])
    )


def test_best_unit_shared_bias_has_correct_direction(device):
    scores = torch.zeros(10, device=device, requires_grad=True)
    gains = torch.tensor([1.0] + [0.0] * 8 + [0.9], device=device)
    sources = torch.tensor([0] * 9 + [1])
    old = torch.autograd.grad(gain_ranking_loss(scores, gains), scores)[0]
    new = torch.autograd.grad(source_unit_ranking_loss(scores, gains, sources), scores)[0]
    assert old[:9].sum() > old[9]
    assert new[:9].sum() < new[9]
    assert new[0] < 0


def test_duplicate_unit_with_more_than_sixteen_modes_preserves_loss_and_gradient(device):
    scores = torch.linspace(-0.6, 0.8, 22, device=device, dtype=torch.float64)
    scores.requires_grad_(True)
    gains = torch.linspace(1.0, 0.0, 22, device=device, dtype=torch.float64)
    sources = torch.tensor([0] * 20 + [1] * 2)
    duplicate = torch.tensor(list(range(20)) * 2 + [20, 21], device=device)
    actual = source_unit_ranking_loss(scores, gains, sources)
    repeated = source_unit_ranking_loss(
        scores[duplicate], gains[duplicate], sources[duplicate.cpu()]
    )
    torch.testing.assert_close(actual, repeated, rtol=1e-12, atol=1e-12)
    a = torch.autograd.grad(actual, scores)[0]
    b = torch.autograd.grad(repeated, scores)[0]
    torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-12)


def test_empty_equal_and_nonpositive_targets_have_connected_zero(device):
    for values, sources in [([], []), ([0.0, -1.0], [0, 0]), ([0.2, 0.2], [0, 0])]:
        scores = torch.zeros(len(values), device=device, requires_grad=True)
        gains = torch.tensor(values, device=device)
        units = torch.tensor(sources, dtype=torch.long)
        loss = source_unit_ranking_loss(scores, gains, units)
        assert loss == 0
        assert torch.count_nonzero(torch.autograd.grad(loss, scores)[0]) == 0


@pytest.mark.parametrize("kind", ["shape", "source_shape", "negative", "fractional", "nan", "size"])
def test_invalid_inputs_rejected(kind):
    scores, gains, units = torch.zeros(3), torch.ones(3), torch.arange(3)
    if kind == "shape":
        scores = scores[:, None]
    elif kind == "source_shape":
        units = units[:2]
    elif kind == "negative":
        units[0] = -1
    elif kind == "fractional":
        units = units.float()
    elif kind == "nan":
        gains[0] = float("nan")
    else:
        scores = torch.zeros(const.HIER_RL_FIX_BATCH + 1)
        gains, units = torch.zeros_like(scores), torch.arange(len(scores))
    with pytest.raises(ValueError, match="sampled"):
        source_unit_ranking_loss(scores, gains, units)


@pytest.mark.parametrize("rank_weight", [0.0, 1.0])
def test_inactive_and_distinct_source_training_matches_old_weights_adam_and_rng(
    device, rank_weight, monkeypatch
):
    _, _, obs = fixture()
    transition = feedback(obs)
    assert len(torch.unique(transition.queries.index[:, 0])) == len(transition.gains)
    monkeypatch.setattr(const, "HIER_RL_FIX_RANK_WEIGHT", rank_weight)
    original = training.feedback_loss
    results = []
    for loss in (original, source_unit_feedback_loss):
        torch.manual_seed(42)
        policy = model(device)
        monkeypatch.setattr(training, "feedback_loss", loss)
        history, optimizer = training.fit_feedback(
            policy, [transition], seed=2, updates=2, frozen=True, train_actor=False
        )
        results.append(
            (
                history,
                deepcopy(policy.state_dict()),
                optimizer,
                torch.get_rng_state(),
                torch.cuda.get_rng_state(device) if device.startswith("cuda") else None,
            )
        )
    assert results[0][0] == results[1][0]
    for key, value in results[0][1].items():
        torch.testing.assert_close(value, results[1][1][key], rtol=0, atol=0)
    assert results[0][2]["param_groups"] == results[1][2]["param_groups"]
    for parameter, values in results[0][2]["state"].items():
        for key, value in values.items():
            torch.testing.assert_close(
                value, results[1][2]["state"][parameter][key], rtol=0, atol=0
            )
    torch.testing.assert_close(results[0][3], results[1][3], rtol=0, atol=0)
    if device.startswith("cuda"):
        torch.testing.assert_close(results[0][4], results[1][4], rtol=0, atol=0)


def test_multiple_modes_reuse_calibration_forward_and_clean_up_on_error(device, monkeypatch):
    _, _, obs = fixture()
    original = feedback(obs)
    selected = torch.tensor([0, 0, 1])
    points = original.queries.point[selected].clone()
    points[1, 0] += 0.01
    transition = replace(
        original,
        queries=Queries(original.queries.index[selected], points),
        gains=torch.tensor([0.001, 0.0, -0.002]),
        legal=torch.ones(3, dtype=torch.bool),
        improved=torch.tensor([True, False, False]),
        applied=points,
    )
    monkeypatch.setattr(const, "HIER_RL_FIX_RANK_WEIGHT", 1.0)
    policy = model(device)
    encoded = policy.encode(obs)
    forward_rows = []
    handle = policy.register_forward_hook(
        lambda module, args, output: forward_rows.append(args[1].index.clone())
    )
    try:
        _, old = training.feedback_loss(policy, transition, torch.arange(3), encoded)
        expected_calls = forward_rows[:]
        forward_rows.clear()
        total, actual = source_unit_feedback_loss(policy, transition, torch.arange(3), encoded)
        assert len(forward_rows) == len(expected_calls)
        for a, b in zip(forward_rows, expected_calls):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        for key in ("gain", "legal", "improve", "coordinate"):
            assert old[key] == actual[key]
        assert torch.isfinite(total) and actual["ranking"] > 0
        assert any(
            torch.count_nonzero(g)
            for g in torch.autograd.grad(total, tuple(policy.value.parameters()))
        )
    finally:
        handle.remove()
    assert const.HIER_RL_FIX_RANK_WEIGHT == 1 and not policy._forward_hooks
    policy.pressure = lambda *args: torch.full((3, 3), float("nan"))
    with pytest.raises(ValueError, match="finite"):
        source_unit_feedback_loss(policy, transition, torch.arange(3), encoded)
    assert const.HIER_RL_FIX_RANK_WEIGHT == 1 and not policy._forward_hooks
    assert not policy.parent.value._forward_pre_hooks
