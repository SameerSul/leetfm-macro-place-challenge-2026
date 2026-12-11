"""Frozen actor/scorer counterfactuals preserve point precision and scorer ownership."""

from copy import deepcopy

import numpy as np
import pytest
import torch

from test_hierarchy_atomic import checkpoint, fixture
from diagnose_hierarchy_actor import ActorCounterfactual
from hierarchy_atomic import AtomicPolicy, Queries, action_pool, score_queries


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_same_actor_preserves_complete_chunked_inference(device, monkeypatch):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from utils import constants as const

    torch.set_num_threads(1)
    monkeypatch.setattr(const, "HIER_RL_FIX_QUERY_CHUNK", 17)
    _, _, obs = fixture()
    policy = AtomicPolicy(checkpoint()).to(device).eval()
    queries = action_pool(obs)
    expected = score_queries(policy, obs, queries, policy.encode(obs))
    replay = ActorCounterfactual(policy, policy).eval()
    actual = score_queries(replay, obs, queries, replay.encode(obs))
    for left, right in zip(expected, actual):
        np.testing.assert_array_equal(left, right)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("recorded", [False, True])
def test_crossed_actor_keeps_exact_points_and_uses_the_requested_scorer(device, recorded):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.set_num_threads(1)
    _, _, obs = fixture()
    scorer = AtomicPolicy(checkpoint()).to(device).eval()
    actor = deepcopy(scorer)
    with torch.no_grad():
        actor.coordinate[-1].bias.fill_(0.8)
        actor.value[-1].bias.add_(20)
    queries = action_pool(obs)
    if recorded:
        queries = Queries(queries.index, obs.centers[queries.index[:, 0]].clone())
    before = {k: v.clone() for k, v in actor.state_dict().items()}
    with torch.no_grad():
        encoded = scorer.encode(obs)
        actor_result = actor(obs, queries, actor.encode(obs))
        expected = scorer(obs, Queries(queries.index, actor_result["point"]), encoded)
    replay = ActorCounterfactual(scorer, actor).eval()
    result = replay(obs, queries)
    assert not result["priority"].requires_grad
    torch.testing.assert_close(result["point"], actor_result["point"], rtol=0, atol=0)
    torch.testing.assert_close(result["priority"], expected["priority"], rtol=0, atol=0)
    assert not torch.equal(result["priority"], actor_result["priority"])
    for k, v in actor.state_dict().items():
        torch.testing.assert_close(v, before[k], rtol=0, atol=0)
    swap = queries.index[:, 1] >= 0
    torch.testing.assert_close(
        result["point"][swap.to(device)],
        obs.centers[queries.index[swap, 1]].to(device),
        rtol=0,
        atol=0,
    )
