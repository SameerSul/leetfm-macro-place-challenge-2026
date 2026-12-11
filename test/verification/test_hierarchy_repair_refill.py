"""Check native first-legal repair, complete-unit movement and scoped operator cleanup."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from hierarchy_atomic import AtomicEpisode, Queries
import hierarchy_owner_modes
import hierarchy_refinement
import hierarchy_repair_refill as refill


def fixture(monkeypatch, *, fail=False):
    env = SimpleNamespace(
        positions=np.array([[2.0, 2.0], [3.0, 2.0], [6.0, 2.0]]),
        benchmark=SimpleNamespace(canvas_width=10.0, canvas_height=10.0),
        n=3,
        data={},
        allowed=lambda hard, soft: True,
        counts={},
    )
    obs = SimpleNamespace(
        local=SimpleNamespace(
            units=[torch.tensor([0, 1]), torch.tensor([2])], unit_group=torch.tensor([0, 1])
        )
    )
    env.proposal = lambda obs, query, point: AtomicEpisode.proposal(env, obs, query, point)
    calls = []

    def legal(proposal):
        calls.append(proposal.candidate.targets.copy())
        if fail:
            raise RuntimeError("preview failure")
        c = proposal.candidate
        trial = env.positions.copy()
        trial[c.indices] = c.targets
        return bool(
            np.all((trial >= 0.5) & (trial <= 9.5))
            and np.all(np.abs(trial[:2, 0] - trial[2, 0]) >= 1)
            and env.allowed(trial, np.empty((0, 2)))
        )

    env.proposal_legal = legal
    monkeypatch.setattr(
        hierarchy_refinement,
        "usable_queries",
        lambda env, obs, queries, points: np.ones(len(queries.index), bool),
    )
    monkeypatch.setattr(refill, "cached_contract", lambda *args: env.allowed)
    return env, obs, calls


def test_moving_first_legal_repair_preserves_a_complete_bundle_and_is_memoized(monkeypatch):
    env, obs, calls = fixture(monkeypatch)
    q = Queries(torch.tensor([[0, -1, 0, 0, 0]]))
    mask = refill.LocalRepairMask()
    before, allowed = env.positions.copy(), env.allowed
    assert mask(env, obs, q, [[0.6, 0.2]]).tolist() == [True]
    assert len(calls) == 2
    np.testing.assert_array_equal(calls[1], [[3.75, 2], [4.75, 2]])
    assert mask(env, obs, q, [[0.6, 0.2]]).tolist() == [True]
    assert len(calls) == 2 and mask.checked == 1 and mask.peak_entries == 1
    np.testing.assert_array_equal(env.positions, before)
    assert env.allowed is allowed and env.counts == {}


def test_only_baseline_repair_is_offered_for_refill(monkeypatch):
    env, obs, calls = fixture(monkeypatch)
    q = Queries(torch.tensor([[0, -1, 0, 0, 0]]))
    mask = refill.LocalRepairMask()
    assert mask(env, obs, q, [[10, 0.2]]).tolist() == [False]
    assert len(calls) == 5 and mask.baseline_returns == 1
    np.testing.assert_array_equal(calls[-1], env.positions[:2])
    assert env.counts == {}


def test_nonlocal_queries_keep_original_mask_without_preview(monkeypatch):
    env, obs, calls = fixture(monkeypatch)
    monkeypatch.setattr(
        hierarchy_refinement, "usable_queries", lambda *args: np.array([True, False, True])
    )
    q = Queries(torch.tensor([[0, -1, 1, 0, 0], [1, -1, 0, 0, 1], [0, 1, 1, -1, 0]]))
    assert refill.LocalRepairMask()(env, obs, q, np.zeros((3, 2))).tolist() == [True, False, True]
    assert calls == []


def test_preview_restores_native_contract_after_an_exception(monkeypatch):
    env, obs, calls = fixture(monkeypatch, fail=True)
    allowed = env.allowed
    with pytest.raises(RuntimeError, match="preview failure"):
        refill.LocalRepairMask()(env, obs, Queries(torch.tensor([[0, -1, 0, 0, 0]])), [[0.6, 0.2]])
    assert env.allowed is allowed and env.counts == {}


def test_scope_restores_both_module_bindings(monkeypatch):
    fixture(monkeypatch)
    original = hierarchy_refinement.usable_queries, hierarchy_owner_modes.usable_queries
    with pytest.raises(RuntimeError):
        with refill.repair_refill() as mask:
            assert hierarchy_refinement.usable_queries is mask
            assert hierarchy_owner_modes.usable_queries is mask
            raise RuntimeError("rollout failure")
    assert (hierarchy_refinement.usable_queries, hierarchy_owner_modes.usable_queries) == original


def test_a_new_observation_rebuilds_the_preview(monkeypatch):
    env, obs, calls = fixture(monkeypatch)
    q = Queries(torch.tensor([[0, -1, 0, 0, 0]]))
    mask = refill.LocalRepairMask()
    mask(env, obs, q, [[0.6, 0.2]])
    mask(env, SimpleNamespace(local=obs.local), q, [[0.6, 0.2]])
    assert len(calls) == 4 and mask.checked == 2 and mask.peak_entries == 1


def test_an_existing_target_is_refillable_without_searching_later_scales(monkeypatch):
    env, obs, calls = fixture(monkeypatch)
    q = Queries(torch.tensor([[0, -1, 0, 0, 0]]))
    assert refill.LocalRepairMask()(env, obs, q, [[0.25, 0.2]]).tolist() == [False]
    assert len(calls) == 1
    np.testing.assert_array_equal(calls[0], env.positions[:2])


def test_the_cache_rejects_overflow_before_storing_another_query(monkeypatch):
    env, obs, calls = fixture(monkeypatch)
    monkeypatch.setattr(refill.const, "HIER_RL_FIX_PROPOSALS", 1)
    q = Queries(torch.tensor([[0, -1, 0, 0, 0], [0, -1, 0, 1, 0]]))
    mask = refill.LocalRepairMask()
    original = env.allowed
    with pytest.raises(ValueError, match="bounded selected query"):
        mask(env, obs, q, [[0.6, 0.2], [0.25, 0.2]])
    assert len(mask.memo) == mask.peak_entries == 1
    assert len(calls) == 2 and env.allowed is original


def test_rejected_source_contract_never_fabricates_a_legal_fallback(monkeypatch):
    env, obs, calls = fixture(monkeypatch)
    env.allowed = lambda *args: False
    q = Queries(torch.tensor([[0, -1, 0, 0, 0]]))
    assert refill.LocalRepairMask()(env, obs, q, [[0.25, 0.2]]).tolist() == [False]
    assert len(calls) == 5
