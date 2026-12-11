"""Cross-hierarchy pin attention, parent compatibility and immutable placement rules."""

from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "test/diagnostic"), str(ROOT / "test/verification")]

from hierarchy_atomic import AtomicPolicy, Queries, load_atomic
from hierarchy_atomic_training import (
    fit_feedback,
    guarded_update,
    restore_transition,
    save_feedback,
)
from hierarchy_cross_net import (
    CrossNetBlock,
    CrossNetEpisode,
    CrossNetPolicy,
    load_cross_net,
    routing_observation,
    segment_attention,
)
from test_hierarchy_atomic import feedback, fixture
from test_hierarchy_global import checkpoint
from utils import constants as const


def routed_fixture():
    env, field, obs = fixture()
    env.plc._global_pos_cache = np.vstack([env.positions, [0, 10]])
    graph = env.data["hierarchy"].location_graph
    graph.wl_cache = dict(
        ref_idx=np.array([0, 2, 1, 3, 2, 9, 0, 1]),
        net_starts=np.array([0, 2, 4, 6]),
        net_lengths=np.full(4, 2),
        net_weights=np.array([1.0, 2.0, 3.0, 4.0]),
        x_off=np.arange(8) / 10,
        y_off=np.zeros(8),
    )
    obs.routing = routing_observation(env, obs.local.batch.group.numpy())
    return env, obs


def test_routing_preserves_pins_ports_offsets_and_canonical_edges():
    env, obs = routed_fixture()
    r = obs.routing
    assert r["net_lengths"].tolist() == [2, 2, 2]
    assert r["macro"].tolist() == [0, 2, 1, 3, 2, -1]
    assert r["pin_attr"][:, 4].tolist() == [1, 0, 1, 0, 1, 0]
    assert r["pin_attr"][-1, 5:7].tolist() == [1, 1]
    assert r["pin_attr"][1, 2] > 0
    assert r["net_attr"][0, 1] == pytest.approx(np.log(3))
    graph = env.data["hierarchy"].location_graph
    assert graph.active_edges is env.data["hierarchy"].edges
    before = env.plc._global_pos_cache.copy()
    env.positions[2, 0] += 1
    changed = routing_observation(env, obs.local.batch.group.numpy())
    assert changed["pin_attr"][1, 0] != r["pin_attr"][1, 0]
    np.testing.assert_array_equal(env.plc._global_pos_cache, before)
    graph.wl_cache["net_weights"][0] = np.nan
    with pytest.raises(ValueError, match="invalid pin"):
        routing_observation(env, obs.local.batch.group.numpy())


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_cross_net_parent_identity_roundtrip_and_feedback(tmp_path, device, monkeypatch):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.set_num_threads(1)
    _, obs = routed_fixture()
    parent = AtomicPolicy(checkpoint()).to(device)
    torch.nn.init.normal_(parent.coordinate[-1].weight, std=0.1)
    torch.nn.init.normal_(parent.value[-1].weight, std=0.1)
    saved = dict(schema=6, policy=parent.state_dict())
    policy = CrossNetPolicy(saved).to(device)
    q = Queries(torch.tensor([[0, -1, int(obs.local.unit_group[0]), 12, 0]]))
    for key, value in parent(obs, q).items():
        torch.testing.assert_close(policy(obs, q)[key], value, rtol=0, atol=0)
    updated = dict(schema=7, policy=policy.state_dict())
    restored = load_cross_net(updated, device)
    torch.testing.assert_close(restored(obs, q)["point"], parent(obs, q)["point"], rtol=0, atol=0)
    with pytest.raises(ValueError, match="schema-6"):
        load_atomic(updated)
    transition = feedback(obs)
    path = tmp_path / "feedback.pt"
    save_feedback(path, [transition])
    row = torch.load(path, map_location="cpu", weights_only=True)["transitions"][0]
    loaded = restore_transition(row)
    assert loaded.observation.routing["macro"].tolist() == obs.routing["macro"].tolist()
    monkeypatch.setattr(const, "HIER_RL_FIX_STATES_BATCH", 1)
    updates, _ = fit_feedback(policy, [loaded], seed=0, updates=2, frozen=False)
    assert all(row["accepted"] for row in updates)
    assert policy.cross_net.output.weight.norm() > 0
    assert all(torch.isfinite(p).all() for p in policy.parameters())
    context = deepcopy(policy.cross_net.state_dict())
    fit_feedback(policy, [loaded], seed=0, updates=1, frozen=True)
    for key, value in policy.cross_net.state_dict().items():
        torch.testing.assert_close(value, context[key], rtol=0, atol=0)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_sparse_context_distinguishes_remote_endpoints_and_ports(device):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.manual_seed(12)
    env, obs = routed_fixture()
    block = CrossNetBlock().to(device)
    torch.nn.init.normal_(block.output.weight, std=0.1)
    h = torch.randn(len(env.positions), const.HIER_GNN_WIDTH, device=device, requires_grad=True)
    before = block(h, obs.routing)
    changed = h.detach().clone()
    delta = torch.randn_like(h[2])
    changed[2] += delta
    changed[3] -= delta
    torch.testing.assert_close(changed[[2, 3]].mean(0), h[[2, 3]].mean(0))
    after = block(changed, obs.routing)
    assert not torch.allclose(before[0], after[0])
    before[0].square().sum().backward()
    assert h.grad[2].abs().sum() > 0 and h.grad[3].abs().sum() == 0
    # Port context reaches its incident macro within one net hop.
    changed_routing = deepcopy(obs.routing)
    changed_routing["pin_attr"][-1, 0] += 0.4
    changed_routing["net_attr"][-1, 2] += 0.2
    assert not torch.allclose(block(h.detach(), changed_routing)[2], before[2])
    torch.testing.assert_close(before[4:], h[4:], rtol=0, atol=0)
    with pytest.raises(ValueError, match="fresh routing"):
        block(h, None)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_segment_attention_matches_dense_values_and_gradients(device):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.manual_seed(3)
    lengths = torch.tensor([2, 0, 5], device=device)
    index = torch.repeat_interleave(torch.arange(3, device=device), lengths)
    q = torch.randn(3, 2, 4, device=device, requires_grad=True)
    k = torch.randn(7, 2, 4, device=device, requires_grad=True)
    v = torch.randn(7, 2, 4, device=device, requires_grad=True)
    expected = []
    for i in range(3):
        mask = index == i
        score = (q[i] * k[mask]).sum(-1) / 2
        expected.append((score.softmax(0)[..., None] * v[mask]).sum(0))
    expected = torch.stack(expected)
    actual = segment_attention(q, k, v, index, lengths)
    torch.testing.assert_close(actual, expected)
    a = torch.autograd.grad(actual.square().sum(), (q, k, v), retain_graph=True)
    b = torch.autograd.grad(expected.square().sum(), (q, k, v))
    for x, y in zip(a, b):
        torch.testing.assert_close(x, y, atol=1e-6, rtol=1e-5)


def test_high_fanout_is_linear_and_empty_context_is_identity():
    env, obs = routed_fixture()
    graph = env.data["hierarchy"].location_graph
    count = 10003
    graph.wl_cache = dict(
        ref_idx=np.resize([0, 2, 9], count),
        net_starts=np.array([0]),
        net_lengths=np.array([count]),
        net_weights=np.ones(1),
        x_off=np.zeros(count),
        y_off=np.zeros(count),
    )
    r = routing_observation(env, obs.local.batch.group.numpy())
    assert len(r["macro"]) == count and len(r["net_attr"]) == 1
    assert sum(t.numel() for t in r.values()) < 14 * count + 50
    block = CrossNetBlock()
    h = torch.randn(len(env.positions), const.HIER_GNN_WIDTH)
    assert torch.isfinite(block(h, r)).all()
    graph.wl_cache["net_weights"][:] = 0
    empty = routing_observation(env, obs.local.batch.group.numpy())
    torch.testing.assert_close(block(h, empty), h, rtol=0, atol=0)
    assert CrossNetEpisode.step is type(env).step
    assert CrossNetEpisode.proposal is type(env).proposal
    assert CrossNetEpisode.evaluate is type(env).evaluate


def test_feedback_replay_checks_exact_state_before_attaching_context(tmp_path, monkeypatch):
    import run_hierarchy_cross_net as runner

    env, obs = routed_fixture()
    initial = env.positions.copy()
    env.reset = lambda: setattr(env, "positions", initial.copy())
    monkeypatch.setattr(runner, "environment", lambda args, name: env)
    transition = feedback(obs)
    transition.details["before"] = env.current_score
    path = tmp_path / "fixture.pt"
    save_feedback(path, [transition])
    rows = runner.replay_feedback(None, tmp_path)
    assert len(rows) == 1
    assert rows[0].observation.routing["macro"].tolist() == obs.routing["macro"].tolist()
    transition.details["state_sha256"] = "incorrect"
    save_feedback(path, [transition])
    with pytest.raises(ValueError, match="placement replay changed"):
        runner.replay_feedback(None, tmp_path)


def test_replay_relabels_gate_without_changing_recorded_actions_or_archive(tmp_path, monkeypatch):
    import run_hierarchy_cross_net as runner

    env, obs = routed_fixture()
    initial = env.positions.copy()
    env.reset = lambda: setattr(env, "positions", initial.copy())
    monkeypatch.setattr(runner, "environment", lambda args, name: env)
    transition = feedback(obs)
    transition.details["before"] = 1.0
    transition.queries.index[:, 4] = 1
    transition.gains[:] = torch.tensor([0.007, 0.004])
    transition.improved[:] = False
    transition.action, transition.reward = -1, 0.0
    path = tmp_path / "fixture.pt"
    save_feedback(path, [transition], transfer_gain=0.01)
    original = path.read_bytes()
    rows = runner.replay_feedback(None, tmp_path)
    assert rows[0].improved.tolist() == [True, False]
    assert rows[0].action == -1 and rows[0].reward == 0
    assert rows[0].details["label_transfer_gain"] == 0.005
    assert rows[0].details["source_transfer_gain"] == 0.01
    assert rows[0].details["relabelled_admissions"] == 1
    assert path.read_bytes() == original
    transition.details["before"] = float("nan")
    save_feedback(path, [transition])
    with pytest.raises(ValueError, match="positive finite baseline"):
        runner.replay_feedback(None, tmp_path)


def test_fresh_collection_requests_cross_net_observations(tmp_path, monkeypatch):
    import run_hierarchy_atomic as runner

    env, obs = routed_fixture()

    def environment(args, name, *, episode_type):
        assert episode_type is CrossNetEpisode and name == env.name
        return env

    monkeypatch.setattr(runner, "environment", environment)
    monkeypatch.setattr(runner, "atomic_rollout", lambda *args, **kwargs: [feedback(obs)])
    monkeypatch.setattr(runner, "audit_hierarchy", lambda env: {})
    directory = tmp_path / "fresh"
    rows = runner.collect(None, None, [env.name], directory, seed=0, episode_type=CrossNetEpisode)
    assert len(rows) == 1 and rows[0].observation.routing is not None
    saved = torch.load(directory / f"{env.name}.pt", weights_only=True, map_location="cpu")
    assert saved["transfer_gain"] == 0.005
    assert restore_transition(saved["transitions"][0]).observation.routing is not None


def test_complete_ibm_sweep_rejects_duplicates_and_omissions():
    from run_hierarchy_cross_net import TRAIN, VALIDATION, combine_ibm_sweep

    validation = dict(rows=[dict(benchmark=name, after=1.0) for name in VALIDATION])
    training = dict(rows=[dict(benchmark=name, after=2.0) for name in TRAIN])
    result = combine_ibm_sweep(validation, training)
    assert len(result["rows"]) == 17
    assert result["mean_proxy"] == pytest.approx((5 + 24) / 17)
    training["rows"][-1] = training["rows"][0]
    with pytest.raises(ValueError, match="17 designs exactly once"):
        combine_ibm_sweep(validation, training)
    with pytest.raises(ValueError, match="17 designs exactly once"):
        combine_ibm_sweep(validation, dict(rows=[]))


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("tiled", [False, True])
def test_training_topology_cache_preserves_updates_and_bounds_memory(device, tiled, monkeypatch):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    if tiled:
        monkeypatch.setattr(const, "HIER_TRANSFORMER_PAIR_LIMIT", 12)
    torch.set_num_threads(1)
    _, obs = routed_fixture()
    changed = deepcopy(obs)
    changed.local.batch.x[:, 0] += 0.01
    original = AtomicPolicy(checkpoint())
    torch.nn.init.normal_(original.coordinate[-1].weight, std=0.01)
    torch.nn.init.normal_(original.value[-1].weight, std=0.01)
    saved = dict(schema=6, policy=original.state_dict())
    direct, cached = CrossNetPolicy(saved).to(device), CrossNetPolicy(saved).to(device)
    cached.load_state_dict(direct.state_dict())
    cached.training_layouts = {}
    optimizers = [torch.optim.Adam(p.parameters(), lr=0.0001) for p in (direct, cached)]
    examples = [feedback(obs), feedback(changed)]
    values = [
        guarded_update(p, opt, examples, np.random.default_rng(4))
        for p, opt in zip((direct, cached), optimizers)
    ]
    assert values[0] == values[1]
    for key, value in direct.state_dict().items():
        torch.testing.assert_close(value, cached.state_dict()[key], rtol=0, atol=0)
    for state_a, state_b in zip(optimizers[0].state.values(), optimizers[1].state.values()):
        for key in state_a:
            torch.testing.assert_close(state_a[key], state_b[key], rtol=0, atol=0)
    assert len(cached.training_layouts) == 1
    cost = next(iter(cached.training_layouts.values()))[2]
    monkeypatch.setattr(const, "HIER_RL_FIX_TOPOLOGY_PAIRS", cost)
    other = deepcopy(obs)
    other.local.batch.group = (other.local.batch.group + 1) % other.local.batch.num_groups
    cached.encode(other)
    assert len(cached.training_layouts) == 1
    assert sum(v[2] for v in cached.training_layouts.values()) <= cost
    torch.testing.assert_close(cached.encode(obs)[0], direct.encode(obs)[0], rtol=0, atol=0)
