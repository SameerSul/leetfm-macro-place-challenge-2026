"""Check portable schema-8 loading and private observation boundaries."""

import hashlib

import numpy as np
import pytest
import torch

from hierarchy_atomic import AtomicPolicy, Queries
from hierarchy_endpoint_policy import EndpointPolicy
import hierarchy_endpoint_replay as replay
from test_hierarchy_atomic import checkpoint, fixture
from utils import constants as const


def saved_head(tmp_path, method="pressure_head"):
    parent = AtomicPolicy(checkpoint()).eval()
    parent_path = tmp_path / "parent.pt"
    torch.save(dict(schema=6, policy=parent.state_dict()), parent_path)
    policy = EndpointPolicy(
        parent,
        lambda obs, queries, points: np.ones((len(queries.index), 3)) * 0.001,
        use_pressure=method == "pressure_head",
    ).eval()
    with torch.no_grad():
        policy.value[-1].weight.normal_(std=0.02)
    saved = dict(
        schema=8,
        policy=policy.state_dict(),
        training_method=method,
        transfer_gain=const.HIER_RL_GLOBAL_TRANSFER_GAIN,
        parent=dict(
            path=parent_path.name, sha256=hashlib.sha256(parent_path.read_bytes()).hexdigest()
        ),
    )
    path = tmp_path / "head.pt"
    torch.save(saved, path)
    return path, saved, policy


@pytest.mark.parametrize("method", ["pressure_head", "zero_head"])
@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_loading_preserves_parent_and_full_query_outputs(tmp_path, method, device):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.set_num_threads(1)
    path, _, reference = saved_head(tmp_path, method)
    actual = replay.load_endpoint_policy(path, tmp_path, device)
    reference.to(device)
    _, _, obs = fixture()
    query = Queries(torch.tensor([[0, -1, int(obs.local.unit_group[0]), 12, 0]]))
    actual.endpoint_observation = obs
    actual.endpoint = lambda index, points: np.ones((len(index), 3)) * 0.001
    actual.endpoint_rows.append(dict(head_calls=0, head_rows=0))
    with torch.no_grad():
        expected = reference(obs, query, reference.encode(obs))
        output = actual(obs, query, actual.encode(obs))
    assert expected.keys() == output.keys()
    for key in expected:
        torch.testing.assert_close(output[key], expected[key], rtol=0, atol=0)
    assert actual.endpoint_rows[-1] == dict(head_calls=1, head_rows=1)
    assert not any(p.requires_grad for p in actual.parent.parameters())
    actual.endpoint_observation = None
    with pytest.raises(ValueError, match="current private"):
        actual(obs, query)


@pytest.mark.parametrize("corruption", ["schema", "method", "gate", "hash", "parent_weights"])
def test_loader_rejects_incompatible_or_changed_parent(tmp_path, corruption):
    path, saved, _ = saved_head(tmp_path)
    if corruption == "schema":
        saved["schema"] = 6
    elif corruption == "method":
        saved["training_method"] = "unknown"
    elif corruption == "gate":
        saved["transfer_gain"] *= 2
    elif corruption == "hash":
        saved["parent"]["sha256"] = "0" * 64
    else:
        key = next(k for k in saved["policy"] if k.startswith("parent."))
        saved["policy"][key] = saved["policy"][key] + 1
    torch.save(saved, path)
    with pytest.raises(ValueError):
        replay.load_endpoint_policy(path, tmp_path, "cpu")


def test_episode_reset_discards_prior_private_scoring_state(monkeypatch):
    calls = []
    monkeypatch.setattr(replay.AtomicEpisode, "reset", lambda self: calls.append(self))
    env = replay.EndpointEpisode.__new__(replay.EndpointEpisode)
    env.endpoint_plc = object()
    env.reset()
    assert calls == [env] and env.endpoint_plc is None


def test_replay_rejects_exploratory_fitting_before_touching_environment():
    with pytest.raises(ValueError, match="frozen"):
        replay.refined_rollout(None, None, None, explore=True)
