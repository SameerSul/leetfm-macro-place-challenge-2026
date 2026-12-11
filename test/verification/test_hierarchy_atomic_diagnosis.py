"""Recorded proposal diagnostics preserve admission gates and design weighting."""

from pathlib import Path
import sys
from dataclasses import asdict

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "diagnostic"))
from diagnose_hierarchy_atomic import ranking_metrics, summarize


def test_ranking_regret_uses_admitted_gains_and_includes_unchanged_floor():
    result = ranking_metrics(
        [4, 3, 2, 1],
        [0.1, 0.004, -0.2, 0.003],
        [False, True, True, True],
        [False, False, False, True],
        np.array([0, 1, 2]),
    )
    assert result["oracle_gain"] == 0.003
    assert result["selected_gain"] == 0
    assert result["top1_positive"] == result["top1_legal"] == 0
    assert result["top4_gain"] == 0.003
    with pytest.raises(ValueError, match="counterfactuals"):
        ranking_metrics([0], [0.1], [False], [True], np.array([0]))


def test_summary_weights_designs_instead_of_duplicate_observations():
    rows = []
    for name, gain in [("a", 1), ("a", 1), ("a", 1), ("b", 3)]:
        metrics = ranking_metrics([0], [gain], [True], [True], np.array([0]))
        rows.append(dict(benchmark=name, learned=metrics, uniform=metrics))
    assert summarize(rows)["learned"]["design_mean"]["selected_gain"] == 2


def test_priority_training_only_ranks_admitted_outcomes(monkeypatch):
    from hierarchy_atomic import AtomicPolicy
    from hierarchy_atomic_training import feedback_loss
    from test_hierarchy_atomic import checkpoint, feedback, fixture
    from utils import constants as const

    torch.set_num_threads(1)
    _, _, obs = fixture()
    t = feedback(obs)
    t.gains[:] = torch.tensor([0.004, 0.003])
    t.improved[:] = False
    policy = AtomicPolicy(checkpoint())
    selected = torch.arange(2)
    monkeypatch.setattr(const, "HIER_RL_FIX_RANK_WEIGHT", 1.0)
    _, metrics = feedback_loss(policy, t, selected, policy.encode(obs))
    assert metrics["ranking"] == 0
    t.gains[0] = 0.006
    t.improved[0] = True
    loss, metrics = feedback_loss(policy, t, selected, policy.encode(obs))
    assert metrics["ranking"] > 0
    loss.backward()
    assert policy.value[-1].weight.grad.abs().sum() > 0
    monkeypatch.setattr(const, "HIER_RL_FIX_RANK_WEIGHT", -1)
    with pytest.raises(ValueError, match="ranking weight"):
        feedback_loss(policy, t, selected, policy.encode(obs))


def test_repair_feedback_preserves_archive_and_current_transfer_gate(tmp_path):
    from run_hierarchy_repair import training_feedback
    from test_hierarchy_atomic import feedback, fixture

    _, _, obs = fixture()
    t = feedback(obs)
    t.details["before"] = 1.0
    t.queries.index[:, 4] = 1
    t.gains[:] = torch.tensor([0.004, 0.005], dtype=torch.float64)
    t.improved[:] = False
    path = tmp_path / "fixture.pt"
    torch.save(dict(transfer_gain=0.01, transitions=[asdict(t)]), path)
    original = path.read_bytes()
    examples, files = training_feedback([tmp_path], ["fixture"])
    assert examples[0].improved.tolist() == [False, True]
    assert files == [path] and path.read_bytes() == original
    with pytest.raises(ValueError, match="training designs"):
        training_feedback([tmp_path], ["held_out"])


def test_native_capture_refuses_to_overwrite_existing_baselines(tmp_path):
    from capture_hierarchy_training_designs import capture_sources

    captures = tmp_path / "captures"
    captures.mkdir()
    existing = captures / "fixture.npy"
    existing.write_bytes(b"kept")
    baseline = tmp_path / "baselines.json"
    baseline.write_text('[{"benchmark":"fixture"}]\n')
    with pytest.raises(ValueError, match="already exist"):
        capture_sources(tmp_path, {"fixture": "unused"})
    assert existing.read_bytes() == b"kept"
    assert baseline.read_text() == '[{"benchmark":"fixture"}]\n'
