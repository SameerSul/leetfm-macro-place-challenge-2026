"""Production ranking keeps exact quotas, protections and transactional score state."""

from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from placer.learning.hierarchy_data import Candidate
from placer.learning import refinement
from utils import constants as const


@pytest.fixture
def transaction(monkeypatch):
    positions = np.array([[2, 2], [8, 8], [5, 5]], dtype=np.float32)
    benchmark = SimpleNamespace(
        num_macros=3,
        num_hard_macros=2,
        canvas_width=10,
        canvas_height=10,
        macro_sizes=torch.ones(3, 2),
        macro_positions=torch.from_numpy(positions),
        macro_fixed=torch.tensor([False, True, False]),
    )
    benchmark.get_movable_mask = lambda: ~benchmark.macro_fixed
    regions = np.tile([0.5, 0.5, 9.5, 9.5], (3, 1))
    candidates = [
        Candidate(np.array([index]), np.array([xy]), "relocate", 0)
        for index, xy in [
            (0, [8, 8]),
            (1, [9, 9]),
            (0, [1, 1]),
            (0, [3, 2]),
            (0, [4, 2]),
            (0, [6, 2]),
        ]
    ]
    model = SimpleNamespace()

    graph = SimpleNamespace(synchronize=lambda h, s: synchronized.append(np.vstack([h, s])))
    synchronized, scored = [], []
    plc = SimpleNamespace(_last_pos_cache="stale", positions=positions.copy())

    def exact(tensor, _benchmark, state):
        assert state._last_pos_cache is None
        state.positions = tensor.numpy().copy()
        state._last_pos_cache = state.positions.copy()
        scored.append(state.positions.copy())
        return 10 - float(state.positions[0, 0])

    monkeypatch.setattr(
        refinement, "rank_candidates", lambda *args: np.arange(len(candidates), 0, -1, dtype=float)
    )
    monkeypatch.setattr(refinement, "_leaf_units", lambda *a, **kw: {0: [np.array([0])]})
    monkeypatch.setattr(refinement, "IncrementalScorer", lambda *a: None)
    monkeypatch.setattr(refinement, "_tail_view", lambda scorer: {"field": np.ones((2, 2))})
    monkeypatch.setattr(refinement, "propose", lambda *a: (candidates, regions))
    monkeypatch.setattr(refinement, "pack", lambda *a: None)
    monkeypatch.setattr(refinement, "_exact_proxy", exact)
    monkeypatch.setattr(const, "HIER_TRANSFORMER_EXACT_K", 2)

    def run(allowed=lambda h, s: h[0, 0] >= 2, fallback_seed=None, limits=None):
        return refinement.final_transformer_relief(
            positions[:2].astype(np.float64),
            positions[2:].astype(np.float64),
            benchmark,
            plc,
            SimpleNamespace(location_graph=graph, clusters={0: [0, 1]}, cluster_softs={}),
            allowed,
            model=model,
            hard_region=regions[:2],
            soft_region=regions[2:],
            fallback_seed=fallback_seed,
            island_limits=limits,
        )

    return SimpleNamespace(
        run=run,
        plc=plc,
        positions=positions,
        scored=scored,
        candidates=candidates,
        synchronized=synchronized,
        model=model,
    )


def test_exact_best_wins_after_protection_rejections_without_spending_quota(transaction):
    t = transaction
    hard, soft, before, after, stats = t.run()
    assert before == 8 and after == 6
    assert stats["scored"] == 2 and stats["hierarchy_rejects"] == 3
    assert stats["accepts"] == 1 and stats["full_exact_scored"] == 5
    assert hard[0, 0] == 4
    assert stats["retained_indices"] == [0]
    assert stats["retained_before"] == [[2, 2]] and stats["retained_after"] == [[4, 2]]
    np.testing.assert_array_equal(hard[1], t.positions[1])
    np.testing.assert_array_equal(t.plc.positions, np.vstack([hard, soft]))
    assert len(t.synchronized) == 1


def test_unmoved_failed_island_skips_only_impossible_trials(transaction):
    t = transaction
    t.candidates.insert(0, Candidate(np.array([2]), np.array([[6, 6]]), "relocate", 0))
    limits = {0: dict(spread=0.25, bbox_span=1.0, neighbor_impurity=1.0)}
    visited = []

    def allowed(h, s):
        visited.append(s.copy())
        return h[0, 0] >= 5

    h, _, _, _, stats = t.run(allowed, limits=limits)
    assert stats["unchanged_island_rejects"] == 1
    assert all(row[0, 0] == 5 for row in visited)
    assert stats["scored"] == 1 and h[0, 0] == 6
    # A different island moving can repair impurity.
    limits[0].update(spread=1.0, neighbor_impurity=-0.1)
    assert t.run(limits=limits)[-1]["unchanged_island_rejects"] == 0


def test_no_improving_candidate_restores_original_scoring_state(transaction):
    t = transaction
    t.candidates[:] = [Candidate(np.array([0]), np.array([[1.5, 2]]), "relocate", 0)]
    hard, soft, before, after, stats = t.run(lambda h, s: True)
    assert before == after == 8 and stats["accepts"] == 0
    np.testing.assert_array_equal(np.vstack([hard, soft]), t.positions)
    np.testing.assert_array_equal(t.plc.positions, t.positions)
    assert not t.synchronized


def test_no_winner_returns_the_clamped_floor_that_passed_validation(transaction):
    t = transaction
    t.candidates.clear()
    t.positions[0, 0] = 0.49999
    hard, soft, before, after, stats = t.run(lambda h, s: h[0, 0] >= 0.5)
    assert hard[0, 0] == 0.5 and before == after == 9.5
    assert not stats["accepts"] and not stats["restored_seed"]
    np.testing.assert_array_equal(np.vstack([hard, soft]), t.plc.positions)


def test_exception_after_candidate_scoring_restores_baseline(transaction, monkeypatch):
    t = transaction
    t.candidates[:] = [Candidate(np.array([0]), np.array([[3, 2]]), "relocate", 0)]
    monkeypatch.setattr(
        refinement, "validate_placement", lambda *a, **kw: (False, ["audit failed"])
    )
    with pytest.raises(RuntimeError, match="final legality/contract"):
        t.run(lambda h, s: True)
    np.testing.assert_array_equal(t.plc.positions, t.positions)
    assert not t.synchronized


def test_retained_checkpoint_load_preserves_rng_and_freezes_parameters():
    refinement.load_ranker.cache_clear()
    state = torch.random.get_rng_state().clone()
    model, digest, training = refinement.load_ranker()
    assert torch.equal(state, torch.random.get_rng_state())
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    assert isinstance(model, refinement.SpatialTransformer)
    assert digest == "da2e14fa8f3ffadd195f766150f52cfb7eee7b68e6efda0b0c162f0a5a6a1c87"
    assert len(set(training)) == 12
    assert not set(training).intersection({"ibm01", "ibm06", "ibm10", "ibm14", "ibm18"})


def test_failed_repair_restores_only_a_revalidated_seed(transaction):
    t = transaction
    t.candidates.clear()
    seed = t.positions.copy()
    seed[0, 0] = 1
    hard, soft, before, after, stats = t.run(lambda h, s: h[0, 0] == 1, (seed[:2], seed[2:]))
    assert before == 8 and after == 9 and stats["restored_seed"] and not stats["accepts"]
    np.testing.assert_array_equal(np.vstack([hard, soft]), seed)
    np.testing.assert_array_equal(t.plc.positions, seed)
    np.testing.assert_array_equal(t.synchronized[-1], seed)
    with pytest.raises(RuntimeError, match="no legal contract-passing seed"):
        t.run(lambda h, s: False, (seed[:2], seed[2:]))
    seed[1, 0] -= 1
    with pytest.raises(RuntimeError, match="no legal contract-passing seed"):
        t.run(lambda h, s: h[0, 0] == 1, (seed[:2], seed[2:]))


def test_valid_repair_precedes_fallback(transaction):
    t = transaction
    hard, _, _, after, stats = t.run(lambda h, s: h[0, 0] == 4, (t.positions[:2], t.positions[2:]))
    assert after == 6 and hard[0, 0] == 4 and not stats["restored_seed"]
