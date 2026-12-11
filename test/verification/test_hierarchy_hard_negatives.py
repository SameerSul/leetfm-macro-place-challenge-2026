"""Targeted negatives preserve positives, admission thresholds and atomic rollback."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path[:0] = [
    str(Path(__file__).resolve().parents[1] / p) for p in ("diagnostic", "verification")
]
from hierarchy_atomic import AtomicPolicy, Queries
from hierarchy_atomic_training import guarded_update, hard_negative_rows
from test_hierarchy_atomic import checkpoint, feedback, fixture
from utils import constants as const


def recorded_rows():
    index = torch.tensor([[i // 2, -1, 0, i, 1] for i in range(20)])
    improved = torch.zeros(20, dtype=torch.bool)
    improved[[1, 10]] = True
    gains = torch.full((20,), -0.01)
    gains[[1, 10]] = 0.02
    gains[19] = 0.004  # Positive gain remains a negative admission target below 0.5%.
    return SimpleNamespace(queries=Queries(index), improved=improved, gains=gains)


def test_targeted_rows_preserve_positives_counts_and_unique_source_hard_examples():
    t = recorded_rows()
    chosen = torch.tensor([1, 10, 0, 2, 4, 6, 8, 12])
    original = chosen.clone()
    scores = np.arange(20, dtype=float)
    scores[19], scores[18], scores[17], scores[15] = 100, 99, 98, 97
    selected, replaced = hard_negative_rows(t, chosen, scores, quota=32)
    assert replaced == 3  # At most half of the six originally sampled negatives.
    assert len(selected) == len(torch.unique(selected)) == len(chosen)
    assert selected[:2].tolist() == [1, 10] and torch.equal(chosen, original)
    assert {19, 17, 15} <= set(selected.tolist()) and 18 not in selected
    assert not t.improved[19] and t.gains[19] > 0


def test_existing_hard_rows_and_all_positive_batches_do_not_duplicate_or_replace():
    t = recorded_rows()
    chosen = torch.tensor([1, 10, 19, 0])
    selected, replaced = hard_negative_rows(t, chosen, np.arange(20), quota=32)
    assert torch.equal(selected, chosen) and replaced == 0
    for selected in (torch.tensor([1, 10]), chosen):
        result, replaced = hard_negative_rows(t, selected, np.arange(20), quota=0)
        assert result is selected and replaced == 0
    positives = torch.tensor([1, 10])
    result, replaced = hard_negative_rows(t, positives, np.arange(20), quota=32)
    assert result is positives and replaced == 0


@pytest.mark.parametrize("bad", ["nonfinite", "shape", "quota", "duplicate", "outside"])
def test_bad_sampling_inputs_are_rejected_before_mutating_rows(bad):
    t = recorded_rows()
    selected, scores, quota = torch.tensor([1, 10, 0, 2]), np.arange(20, dtype=float), 2
    if bad == "nonfinite":
        scores[0] = np.nan
    elif bad == "shape":
        scores = scores[:-1]
    elif bad == "quota":
        quota = -1
    elif bad == "duplicate":
        selected[2] = selected[0]
    else:
        selected[2] = 20
    original = selected.clone()
    with pytest.raises(ValueError, match="scores"):
        hard_negative_rows(t, selected, scores, quota)
    assert torch.equal(selected, original)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_mining_scores_complete_recorded_pool_and_keeps_full_adam_rollback(device, monkeypatch):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.set_num_threads(1)
    _, _, obs = fixture()
    original = feedback(obs)
    t = replace(
        original,
        queries=Queries(
            original.queries.index.repeat_interleave(8, 0),
            original.queries.point.repeat_interleave(8, 0),
        ),
        gains=original.gains.repeat_interleave(8),
        legal=original.legal.repeat_interleave(8),
        improved=original.improved.repeat_interleave(8),
        applied=original.applied.repeat_interleave(8, 0),
    )
    policy = AtomicPolicy(checkpoint()).to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=0.001)
    monkeypatch.setattr(const, "HIER_RL_FIX_HARD_NEGATIVES", 4)
    monkeypatch.setattr(const, "HIER_RL_FIX_BATCH", 8)
    monkeypatch.setattr(const, "HIER_RL_FIX_QUERY_CHUNK", 3)
    accepted = guarded_update(policy, optimizer, [t], np.random.default_rng(0))
    assert accepted["accepted"] and accepted["hard_negative_scored_queries"] == 16
    weights, state = deepcopy(policy.state_dict()), deepcopy(optimizer.state_dict())
    monkeypatch.setattr(const, "HIER_RL_FIX_KL", -1)
    rejected = guarded_update(policy, optimizer, [t], np.random.default_rng(1))
    assert not rejected["accepted"] and rejected["hard_negative_scored_queries"] == 16
    for key, value in weights.items():
        torch.testing.assert_close(policy.state_dict()[key], value, rtol=0, atol=0)
    actual = optimizer.state_dict()
    assert actual["param_groups"] == state["param_groups"]
    for key in state["state"]:
        for name, value in state["state"][key].items():
            torch.testing.assert_close(actual["state"][key][name], value, rtol=0, atol=0)
