"""Fixed-catalog and keep/drop checks for serial learning experiments."""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "test/diagnostic"), str(ROOT / "test/verification")]
from placer.learning.hierarchy_transformer import HierarchyTransformer
from placer.learning.hierarchy_data import Candidate
from hierarchy_rl import select_menu
from run_hierarchy_training_trials import gate_results, original_menu, subset_candidates
from test_hierarchy_gnn import fixture


def test_candidate_subsets_preserve_every_macro_and_prediction():
    torch.manual_seed(0)
    torch.set_num_threads(1)
    batch = fixture()[-1]
    selected = np.array([4, 0, 2])
    subset = subset_candidates(batch, selected)
    assert subset.x is batch.x and subset.edge_index is batch.edge_index
    assert len(subset.x) == len(batch.x)
    assert subset.num_groups == batch.num_groups
    assert set(subset.move_candidate.tolist()) == {0, 1, 2}
    model = HierarchyTransformer().eval()
    with torch.no_grad():
        torch.testing.assert_close(model(subset), model(batch)[selected])
    with pytest.raises(ValueError, match="distinct"):
        subset_candidates(batch, [0, 0])
    sample = dict(
        batch=dict(candidate_attr=batch.candidate_attr),
        gains=torch.zeros(len(batch.candidate_group)),
    )
    first = original_menu(sample, np.random.default_rng(1))
    second = original_menu(sample, np.random.default_rng(1))
    np.testing.assert_array_equal(first, second)
    assert len(first) == len(set(first))


def test_keep_requires_repeated_proxy_growth_over_both_controls():
    assert gate_results(1.1, [1.2, 1.3], [1.09, 1.095], 1e-6)["keep"]
    assert not gate_results(1.1, [1.08, 1.09], [1.085, 1.085], 1e-6)["keep"]
    assert not gate_results(1.1, [1.2, 1.2], [1.09, 1.1], 1e-6)["keep"]
    with pytest.raises(ValueError, match="matched"):
        gate_results(1.1, [1.2], [1.0, 1.0], 1e-6)
    with pytest.raises(ValueError, match="finite"):
        gate_results(float("nan"), [1.2], [1.0], 1e-6)


def test_recovery_menu_keeps_existing_proposals_and_the_deployment_rule(monkeypatch):
    from utils import constants as const

    monkeypatch.setattr(const, "HIER_RL_ACTIONS", 4)
    candidates = [
        Candidate(np.array([i]), np.array([[float(i + 1), 1.0]]), "relocate", float(i))
        for i in range(12)
    ]
    sample = dict(
        batch=dict(candidate_attr=torch.tensor([[0.0, 0.0, c.heuristic] for c in candidates])),
        gains=torch.zeros(12),
    )
    normal = select_menu(candidates, np.random.default_rng(0))
    np.testing.assert_array_equal(normal, original_menu(sample, np.random.default_rng(0)))
    missing = next(i for i in reversed(range(12)) if i not in normal)
    recovery = select_menu(candidates, np.random.default_rng(0), candidates[missing])
    assert missing in recovery and len(set(recovery)) == 4
    rounded = Candidate(
        candidates[missing].indices,
        np.nextafter(candidates[missing].targets.astype(np.float32), np.float32(0.0)).astype(float),
        "relocate",
        0.0,
    )
    assert missing in select_menu(candidates, np.random.default_rng(0), rounded)
    with pytest.raises(ValueError, match="no recovery"):
        select_menu(
            candidates,
            np.random.default_rng(0),
            Candidate(np.array([100]), np.ones((1, 2)), "relocate", 0.0),
        )
