"""Atomic placement coverage, exact credit, mode conditioning and update rollback."""

from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "test/diagnostic"), str(ROOT / "test/verification")]
from hierarchy_atomic import (
    AtomicEpisode,
    AtomicPolicy,
    AtomicTransition,
    Queries,
    action_pool,
    atomic_observation,
    choose_queries,
    incident_net_features,
    load_atomic,
    tiled_encode,
)
from hierarchy_global import complete_net_weights
from hierarchy_atomic_training import feedback_loss, fit_feedback, guarded_update, measured_drift
from run_hierarchy_gnn import gain_ranking_loss
from hierarchy_generator import placement_observation
from run_hierarchy_atomic import training_gate
from test_hierarchy_global import checkpoint, global_environment
from utils import constants as const


def fixture():
    old, field = global_environment()
    env = AtomicEpisode.__new__(AtomicEpisode)
    env.__dict__.update(old.__dict__)
    env.name = "fixture"
    env.plc = SimpleNamespace(_global_pos_cache=env.positions.copy())
    env.tested = set()
    cache = env.data["hierarchy"].location_graph.wl_cache
    cache.update(
        x_off=np.zeros(5),
        y_off=np.zeros(5),
        pin_to_net=np.zeros(5, int),
        n_nets=1,
        n_pins=5,
        net_ends=np.array([5]),
    )
    env.counts.update(
        counterfactual_queries=0, invalid_queries=0, repair_queries=0, score_cache_hits=0
    )
    env.latest = atomic_observation(env, field)
    return env, field, env.latest


def feedback(obs):
    index = torch.tensor(
        [[0, -1, int(obs.local.unit_group[0]), 12, 0], [1, -1, int(obs.local.unit_group[1]), 18, 0]]
    )
    points = (obs.boxes[index[:, 0], :2] + obs.boxes[index[:, 0], 2:]) / 2
    return AtomicTransition(
        obs,
        Queries(index, points),
        torch.tensor([0.001, -0.002]),
        torch.tensor([True, True]),
        torch.tensor([True, False]),
        points,
        0,
        1.0,
        dict(benchmark="fixture"),
    )


def test_full_unit_scan_preserves_legacy_window_and_includes_region_reentry(monkeypatch):
    env, field, obs = fixture()
    monkeypatch.setattr(const, "HIER_RL_GEN_UNITS", 1)
    old = placement_observation(env, field, np.random.default_rng(0))
    new = atomic_observation(env, field)
    assert len(old.units) == 2 and len(new.local.units) == 5
    env.positions[0, 0] = 9
    bounded = placement_observation(env, field, np.random.default_rng(0), max_units=100)
    reentry = atomic_observation(env, field)
    assert not any(0 in unit for unit in bounded.units)
    assert any(0 in unit for unit in reentry.local.units)
    assert not any(int(m) in (4, 7, 8) for unit in obs.local.units for m in unit)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_modes_reach_distinct_regions_and_roundtrip_preserves_points(device):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.set_num_threads(1)
    _, _, obs = fixture()
    policy = AtomicPolicy(checkpoint()).to(device)
    gid = int(obs.local.unit_group[0])
    q = Queries(torch.tensor([[0, -1, gid, 0, 0], [0, -1, gid, 24, 0]]))
    result = policy(obs, q)
    assert torch.all(result["point"][0] < result["point"][1])
    obs.boxes[0, 0] = obs.boxes[0, 2] = 0.123456789123
    locked = policy(obs, q)["point"]
    assert locked[0, 0].item() == 0.123456789123
    restored = load_atomic(dict(schema=6, policy=policy.state_dict()), device)
    torch.testing.assert_close(restored(obs, q)["point"], locked, rtol=0, atol=0)


def test_net_features_retain_ports_fanout_and_pin_extrema():
    env, _, _ = fixture()
    before = incident_net_features(env)
    graph = env.data["hierarchy"].location_graph
    assert graph.wl_cache["net_lengths"][0] > graph.max_fanout
    assert before[0, 10] == 1 and before[1, 10] == 0
    assert before[0, 11] == 1 and before[0, 4] < 0
    graph.wl_cache["x_off"][0] = 100
    after = incident_net_features(env)
    assert after[0, 4] > 0 and not np.array_equal(before, after)
    np.testing.assert_array_equal(env.plc._global_pos_cache, env.positions)


def test_incident_features_distinguish_nets_with_identical_pairwise_projection():
    from itertools import combinations

    env, _, _ = fixture()
    graph = env.data["hierarchy"].location_graph
    graph.wl_cache = dict(
        ref_idx=np.arange(4),
        net_starts=np.array([0]),
        net_lengths=np.array([4]),
        pin_to_net=np.zeros(4, int),
        net_weights=np.array([3.0]),
        x_off=np.zeros(4),
        y_off=np.zeros(4),
        n_nets=1,
    )
    hyper_weights = complete_net_weights(graph, np.arange(9), 9)
    hyper_features = incident_net_features(env)
    pairs = np.array(list(combinations(range(4), 2)))
    graph.wl_cache = dict(
        ref_idx=pairs.ravel(),
        net_starts=np.arange(6) * 2,
        net_lengths=np.full(6, 2),
        pin_to_net=np.repeat(np.arange(6), 2),
        net_weights=np.ones(6),
        x_off=np.zeros(12),
        y_off=np.zeros(12),
        n_nets=6,
    )
    np.testing.assert_array_equal(complete_net_weights(graph, np.arange(9), 9), hyper_weights)
    assert not np.array_equal(incident_net_features(env), hyper_features)


def test_learned_selection_sees_every_source_and_coverage_avoids_repeated_queries(monkeypatch):
    _, _, obs = fixture()
    pool = action_pool(obs)
    assert set(pool.index[:, 0].tolist()) == set(range(len(obs.local.units)))
    scores = np.zeros(len(pool.index))
    row = int(torch.nonzero((pool.index[:, 0] == 2) & (pool.index[:, 1] == -1))[0])
    scores[row] = 100
    tested = set()
    chosen = choose_queries(obs, pool, scores, np.random.default_rng(0), tested)
    assert row in chosen
    first = set(tested)
    second = choose_queries(obs, pool, scores, np.random.default_rng(0), tested)
    assert not first & {tuple(pool.index[i].tolist()) for i in second}


def test_proposal_budget_applies_to_the_whole_floor(monkeypatch):
    _, _, obs = fixture()
    monkeypatch.setattr(const, "HIER_RL_FIX_PROPOSALS", 4)
    monkeypatch.setattr(const, "HIER_RL_FIX_EXPLORE", 2)
    pool = action_pool(obs)
    chosen = choose_queries(obs, pool, np.zeros(len(pool.index)), np.random.default_rng(0), set())
    assert len(chosen) == 4
    assert len(set(obs.local.unit_group[pool.index[chosen, 0]].tolist())) == 2


def test_atomic_relocation_bundle_swap_and_per_proposal_credit():
    env, _, obs = fixture()
    bundle = next(i for i, unit in enumerate(obs.local.units) if len(unit) == 2)
    move = env.proposal(obs, [bundle, -1, int(obs.local.unit_group[bundle]), 12, 0], [0.2, 0.2])
    np.testing.assert_allclose(
        np.diff(move.candidate.targets, axis=0),
        np.diff(env.positions[move.candidate.indices], axis=0),
    )
    env.score = lambda pos, category: 1.0 - (
        0.01 if pos[0, 0] == 3 else 0.02 if pos[2, 0] == 13 else 0
    )
    uid = {int(unit[0]): i for i, unit in enumerate(obs.local.units)}
    q = Queries(
        torch.tensor(
            [
                [uid[0], -1, int(obs.local.unit_group[uid[0]]), 12, 0],
                [uid[2], -1, int(obs.local.unit_group[uid[2]]), 12, 0],
            ]
        )
    )
    transition = env.step(obs, q, [[0.15, 0.1], [0.65, 0.6]])
    torch.testing.assert_close(transition.gains, torch.tensor([0.01, 0.02], dtype=torch.float64))
    assert transition.action == 1 and transition.details["indices"] == [2]
    assert transition.details["benchmark"] == "fixture"
    policy = AtomicPolicy(checkpoint())
    update, _ = fit_feedback(policy, [transition], seed=0, updates=1)
    assert update[0]["accepted"]
    assert env.counts["scan_proposals"] == env.counts["scan_legal"] == 2
    np.testing.assert_array_equal(env.positions[0], env.initial[0])
    assert not env.done
    with pytest.raises(ValueError, match="stale"):
        env.step(obs, q, [[0.15, 0.1], [0.65, 0.6]])


def test_no_gain_does_not_stop_and_invalid_queries_do_not_reach_scoring():
    env, _, obs = fixture()
    env.score = lambda pos, category: 1.0
    q = Queries(torch.tensor([[0, -1, int(obs.local.unit_group[0]), 12, 0]]))
    transition = env.step(obs, q, [obs.centers[0].numpy()])
    assert transition.reward == 0 and not env.done
    env.latest.version = env.version
    with pytest.raises(ValueError, match="out of range"):
        env.step(obs, Queries(torch.tensor([[-1, -1, 0, 0, 0]])), [[0.1, 0.1]])


@pytest.mark.parametrize("score, accepted", [(0.996, False), (0.995, True), (0.994, True)])
def test_atomic_transfer_requires_half_percent_gain(score, accepted):
    env, _, obs = fixture()
    uid = {int(unit[0]): i for i, unit in enumerate(obs.local.units)}
    src, partner = uid[0], uid[2]
    q = Queries(torch.tensor([[src, partner, int(obs.local.unit_group[partner]), -1, 1]]))
    env.score = lambda positions, category: score
    env.step(obs, q, [obs.centers[partner].numpy()])
    assert env.counts["transfer_proposals"] == 1
    assert bool(env.counts["transfer_accepts"]) == accepted
    assert int(env.data["hierarchy"].labels[0]) == (20 if accepted else 10)


def test_training_uses_proposal_labels_independent_of_global_reward():
    torch.set_num_threads(1)
    _, _, obs = fixture()
    policy = AtomicPolicy(checkpoint())
    t = feedback(obs)
    selected = torch.arange(2)
    loss, _ = feedback_loss(policy, t, selected, policy.encode(obs))
    t.reward = -10000
    changed, _ = feedback_loss(policy, t, selected, policy.encode(obs))
    torch.testing.assert_close(loss, changed, rtol=0, atol=0)
    t.gains[0] = 0.005
    different, _ = feedback_loss(policy, t, selected, policy.encode(obs))
    assert not torch.isclose(loss, different)


def test_admitted_gain_target_ignores_losses_and_unadmitted_positive_transfers(monkeypatch):
    torch.set_num_threads(1)
    _, _, obs = fixture()
    policy = AtomicPolicy(checkpoint())
    t = feedback(obs)
    selected = torch.arange(2)
    encoded = policy.encode(obs)
    default_loss, default_metrics = feedback_loss(policy, t, selected, encoded)
    output = policy(obs, t.queries, encoded)
    expected = torch.nn.functional.smooth_l1_loss(
        output["gain"], t.gains.float() * const.HIER_RL_REWARD_SCALE
    )
    assert default_metrics["gain"] == float(expected.detach())
    monkeypatch.setattr(const, "HIER_RL_FIX_ADMITTED_GAIN", True)
    admitted_loss, admitted_metrics = feedback_loss(policy, t, selected, encoded)
    assert not torch.isclose(default_loss, admitted_loss)
    for k in ("legal", "improve", "coordinate", "ranking"):
        assert admitted_metrics[k] == default_metrics[k]
    # A below-gate ownership gain is still unadmitted, even though it is positive.
    t.queries.index[1, 4] = 1
    t.gains[1] = 0.004
    below_gate, _ = feedback_loss(policy, t, selected, encoded)
    t.gains[1] = -0.002
    negative, _ = feedback_loss(policy, t, selected, encoded)
    torch.testing.assert_close(below_gate, negative, rtol=0, atol=0)
    t.gains[0] = 0.005
    changed, _ = feedback_loss(policy, t, selected, encoded)
    assert not torch.isclose(negative, changed)


def test_priority_ranking_uses_admitted_magnitude_and_trains_shared_features(monkeypatch):
    torch.set_num_threads(1)
    _, _, obs = fixture()
    policy = AtomicPolicy(checkpoint())
    # Retained parents have a trained value head; a zero head blocks encoder gradients.
    with torch.no_grad():
        policy.value[-1].weight.fill_(0.1)
    t = feedback(obs)
    t.queries.index[1, 4] = 1
    t.gains[1] = 0.004  # Positive ownership gain below the unchanged admission threshold.
    selected = torch.arange(2)
    encoded = policy.encode(obs)
    baseline, metrics = feedback_loss(policy, t, selected, encoded)
    output = policy(obs, t.queries, encoded)
    expected = gain_ranking_loss(output["priority"], torch.where(t.improved, t.gains, 0.0))
    expected.backward(retain_graph=True)
    assert any(
        p.grad is not None and torch.count_nonzero(p.grad) for p in policy.model.parameters()
    )
    monkeypatch.setattr(const, "HIER_RL_FIX_RANK_WEIGHT", 1.0)
    ranked, ranked_metrics = feedback_loss(policy, t, selected, encoded)
    torch.testing.assert_close(ranked, baseline + expected, rtol=0, atol=0)
    assert ranked_metrics["ranking"] == float(expected.detach())
    assert expected > 0
    for k in ("gain", "legal", "improve", "coordinate"):
        assert metrics[k] == ranked_metrics[k]


def test_guard_restores_weights_and_adam_state_when_drift_is_rejected(monkeypatch):
    torch.set_num_threads(1)
    _, _, obs = fixture()
    policy = AtomicPolicy(checkpoint())
    optimizer = torch.optim.Adam(policy.parameters(), lr=0.001)
    t = feedback(obs)
    accepted = guarded_update(policy, optimizer, [t], np.random.default_rng(0))
    assert accepted["accepted"] and accepted["drift"] <= const.HIER_RL_FIX_KL
    weights = deepcopy(policy.state_dict())
    state = deepcopy(optimizer.state_dict())
    monkeypatch.setattr(const, "HIER_RL_FIX_KL", -1)
    rejected = guarded_update(policy, optimizer, [t], np.random.default_rng(1))
    assert not rejected["accepted"]
    for k, value in weights.items():
        torch.testing.assert_close(policy.state_dict()[k], value, rtol=0, atol=0)
    actual = optimizer.state_dict()
    assert actual["param_groups"] == state["param_groups"]
    for k in state["state"]:
        for name, value in state["state"][k].items():
            torch.testing.assert_close(actual["state"][k][name], value, rtol=0, atol=0)


def test_large_update_is_retried_at_a_smaller_learning_rate():
    torch.set_num_threads(1)
    _, _, obs = fixture()
    policy = AtomicPolicy(checkpoint())
    optimizer = torch.optim.Adam(policy.parameters(), lr=0.03)
    t = feedback(obs)
    t.applied[0] += (obs.boxes[0, 2:] - obs.boxes[0, :2]) * 0.4 / const.HIER_RL_GEN_GRID
    result = guarded_update(policy, optimizer, [t], np.random.default_rng(0))
    assert result["accepted"] and result["backtracks"] > 0
    assert result["drift"] <= const.HIER_RL_FIX_KL
    assert optimizer.param_groups[0]["lr"] == 0.03


def test_each_training_seed_must_improve_its_retained_parent():
    assert training_gate([1.0, 1.0], [0.99, 0.98])["keep"]
    assert not training_gate([1.0, 1.0], [0.99, 1.0])["keep"]


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_tiled_attention_preserves_full_key_outputs_and_gradients(monkeypatch, device):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.set_num_threads(1)
    _, _, obs = fixture()
    model = AtomicPolicy(checkpoint()).to(device).model
    batch = obs.local.batch.to(device)
    directed = batch.edge_index[0] < batch.edge_index[1]
    batch.edge_index, batch.edge_weight = batch.edge_index[:, directed], batch.edge_weight[directed]
    dense = model.encode(batch)
    weights = torch.arange(dense.numel(), device=device).reshape_as(dense) / dense.numel()
    (dense * weights).sum().backward()
    gradients = {k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)
    monkeypatch.setattr(const, "HIER_TRANSFORMER_PAIR_LIMIT", 8)
    tiled = tiled_encode(model, batch)
    torch.testing.assert_close(tiled, dense, rtol=3e-5, atol=3e-6)
    (tiled * weights).sum().backward()
    for name, p in model.named_parameters():
        if name in gradients:
            torch.testing.assert_close(p.grad, gradients[name], rtol=3e-4, atol=3e-5)


def test_guard_detects_priority_shifts_between_hierarchies():
    _, _, obs = fixture()
    t = feedback(obs)
    t.queries = Queries(
        torch.tensor([[0, -1, 0, 0, 0], [1, -1, 0, 0, 0], [3, -1, 1, 0, 0], [4, -1, 1, 0, 0]])
    )
    point, span = torch.zeros(4, 2), torch.ones(4, 2)
    old = (torch.zeros(4), point, span)
    new = (torch.tensor([10.0, 10.0, -10.0, -10.0]), point, span)
    drift, categorical, coordinate = measured_drift(old, new, t, torch.arange(4))
    assert drift > const.HIER_RL_FIX_KL and categorical > 1 and coordinate == 0


def test_tiled_attention_rejects_invalid_weights():
    _, _, obs = fixture()
    model = AtomicPolicy(checkpoint()).model
    batch = deepcopy(obs.local.batch)
    batch.edge_weight[0] = -1
    with pytest.raises(ValueError, match="invalid tiled"):
        tiled_encode(model, batch)


@pytest.mark.parametrize("case", ["ties", "random", "none"])
def test_destination_refinement_matches_scalar_reference(monkeypatch, case):
    import hierarchy_atomic as atomic

    env, field, _ = fixture()
    env.regions[:] = [0.5, 0.5, 19.5, 19.5]
    obs = atomic_observation(env, field)
    pool = action_pool(obs)
    rng = np.random.default_rng(4)
    pool = pool.subset(torch.tensor(rng.permutation(len(pool.index))))
    index = pool.index.numpy()
    external = (index[:, 1] < 0) & (index[:, 2] != obs.local.unit_group.numpy()[index[:, 0]])
    assert external.any()
    if case == "none":
        pool = pool.subset(torch.from_numpy(~external))
        index = pool.index.numpy()
        external = np.zeros(len(index), dtype=bool)
    scores = np.zeros(len(index)) if case != "random" else rng.normal(size=len(index))
    expected = []
    for unit in range(len(obs.local.units)):
        rows = np.flatnonzero(external & (index[:, 0] == unit))
        for row in rows[
            np.argsort(-scores[rows], kind="stable")[: const.HIER_RL_GLOBAL_DESTINATIONS]
        ]:
            for mode in range(const.HIER_RL_GEN_GRID**2):
                if mode != index[row, 3]:
                    q = index[row].copy()
                    q[3] = mode
                    expected.append(q)

    def score_stub(policy, observation, queries, encoded):
        q = queries.index.numpy()
        return q.sum(1).astype(float), q[:, [0, 3]].astype(float)

    monkeypatch.setattr(atomic, "score_queries", score_stub)
    actual, values, points = atomic.refine_destinations(None, obs, pool, scores, None)
    if not expected:
        assert actual is pool and values is scores and points is None
    else:
        expected = torch.tensor(np.array(expected), dtype=torch.long)
        torch.testing.assert_close(actual.index, torch.cat([pool.index, expected]), rtol=0, atol=0)
        extra_values, extra_points = score_stub(None, obs, Queries(expected), None)
        np.testing.assert_array_equal(values, np.r_[scores, extra_values])
        np.testing.assert_array_equal(points, extra_points)
