"""Query context keeps exact decoder points and applies symmetric net projections."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from diagnose_hierarchy_query_context import (
    QueryContextPolicy,
    centroid_release,
    recorded_endpoints,
)
from hierarchy_atomic import AtomicPolicy, Queries, action_pool, score_queries
from test_hierarchy_atomic import checkpoint, fixture


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_parent_mode_preserves_complete_chunked_inference(device, monkeypatch):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from utils import constants as const

    torch.set_num_threads(1)
    monkeypatch.setattr(const, "HIER_RL_FIX_QUERY_CHUNK", 17)
    _, _, obs = fixture()
    parent = AtomicPolicy(checkpoint()).to(device).eval()
    queries = action_pool(obs)
    expected = score_queries(parent, obs, queries, parent.encode(obs))
    wrapper = QueryContextPolicy(parent).eval()
    actual = score_queries(wrapper, obs, queries, wrapper.encode(obs))
    for a, b in zip(expected, actual):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("recorded", [False, True])
def test_context_scores_actual_decoder_points_without_mutating_weights(device, recorded):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.set_num_threads(1)
    _, _, obs = fixture()
    parent = AtomicPolicy(checkpoint()).to(device).eval()
    queries = action_pool(obs)
    if recorded:
        queries = Queries(queries.index, obs.centers[queries.index[:, 0]].clone() + 0.001)
    with torch.no_grad():
        encoded = parent.encode(obs)
        original = parent(obs, queries, encoded)
    before = {k: v.clone() for k, v in parent.state_dict().items()}
    points = original["point"].cpu().numpy()
    index = queries.index.numpy()
    current = obs.centers.numpy()
    net = obs.net.numpy().astype(np.float64)
    expected = []
    for row, point in zip(index, points):
        src, partner = row[:2]
        delta = point - current[src]
        old = net[src, 8:10]
        value = np.expm1(net[src, 0]) * ((old * old).sum() - ((old - delta) ** 2).sum())
        if partner >= 0:
            old = net[partner, 8:10]
            value += np.expm1(net[partner, 0]) * ((old * old).sum() - ((old + delta) ** 2).sum())
        expected.append(value)
    expected = torch.tensor(expected, dtype=torch.float64, device=device)
    for mode in ("centroid", "combined"):
        result = QueryContextPolicy(parent, mode)(obs, queries, encoded)
        score = expected if mode == "centroid" else original["priority"] + expected
        torch.testing.assert_close(result["priority"], score, rtol=1e-10, atol=1e-10)
        torch.testing.assert_close(result["point"], original["point"], rtol=0, atol=0)
        assert not result["priority"].requires_grad
        for key, value in before.items():
            torch.testing.assert_close(parent.state_dict()[key], value, rtol=0, atol=0)


def test_projection_is_swap_symmetric_translation_invariant_and_handles_empty_queries():
    net = torch.zeros((2, 12), dtype=torch.float32)
    net[:, 0] = torch.tensor([2.0, 3.0]).log()
    net[:, 8:10] = torch.tensor([[0.2, 0.1], [-0.3, -0.1]])
    centers = torch.tensor([[0.2, 0.3], [0.7, 0.6]], dtype=torch.float64)
    obs = SimpleNamespace(net=net, centers=centers)
    index = torch.tensor([[0, 1, 0, -1, 1], [1, 0, 0, -1, 1]])
    points = centers.flip(0)
    result = centroid_release(obs, index, points)
    torch.testing.assert_close(result[0], result[1], rtol=0, atol=0)
    translated = SimpleNamespace(net=net, centers=centers + 0.125)
    torch.testing.assert_close(
        centroid_release(translated, index, points + 0.125), result, rtol=0, atol=1e-15
    )
    assert centroid_release(obs, index[:0], points[:0]).shape == (0,)


def test_unknown_context_mode_is_rejected():
    with pytest.raises(ValueError, match="method"):
        QueryContextPolicy(torch.nn.Identity(), "unknown")


def test_recorded_endpoints_preserve_swap_and_failed_relocation_semantics():
    centers = torch.tensor([[0.2, 0.3], [0.6, 0.7]], dtype=torch.float64)
    index = torch.tensor([[0, -1, 0, 0, 0], [0, -1, 0, 1, 0], [0, 1, 0, -1, 0], [1, 0, 0, -1, 0]])
    point = torch.tensor([[0.8, 0.8], [0.1, 0.1], [0.9, 0.9], [0.9, 0.9]], dtype=torch.float64)
    t = SimpleNamespace(
        observation=SimpleNamespace(centers=centers),
        queries=Queries(index, point),
        legal=torch.tensor([True, False, True, False]),
        applied=torch.tensor([[0.4, 0.4], [0.0, 0.0], [0.2, 0.3], [0.0, 0.0]], dtype=torch.float64),
    )
    before = point.clone()
    raw, applied = recorded_endpoints(t)
    torch.testing.assert_close(raw[:2], before[:2], rtol=0, atol=0)
    torch.testing.assert_close(raw[2:], centers.flip(0), rtol=0, atol=0)
    torch.testing.assert_close(applied[0], t.applied[0], rtol=0, atol=0)
    torch.testing.assert_close(applied[1:], raw[1:], rtol=0, atol=0)
    torch.testing.assert_close(point, before, rtol=0, atol=0)
    empty = SimpleNamespace(
        observation=t.observation,
        queries=Queries(index[:0], point[:0]),
        applied=t.applied[:0],
        legal=t.legal[:0],
    )
    assert recorded_endpoints(empty)[0].shape == (0, 2)


@pytest.mark.parametrize("bad", ["missing", "shape", "nonfinite"])
def test_recorded_endpoints_reject_invalid_feedback(bad):
    point = torch.zeros((1, 2), dtype=torch.float64)
    t = SimpleNamespace(
        observation=SimpleNamespace(centers=point),
        queries=Queries(torch.tensor([[0, -1, 0, 0, 0]]), point),
        applied=point.clone(),
        legal=torch.tensor([True]),
    )
    if bad == "missing":
        t.queries.point = None
    elif bad == "shape":
        t.applied = torch.zeros(2)
    else:
        t.applied[0, 0] = torch.nan
    with pytest.raises(ValueError, match="finite recorded"):
        recorded_endpoints(t)
