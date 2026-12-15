"""Safety checks for the production spatial sweeps."""

from types import SimpleNamespace
import numpy as np
import pytest

from test_hierarchy_gnn import fixture
from placer.learning.hierarchy_data import Candidate
from utils import constants as const
from placer.learning.margins import (
    excess,
    ranked,
    retain,
    search_units,
    sweep,
)


def test_zero_logits_keeps_margin_penalty_and_stable_ties(monkeypatch):
    xy = np.array([[1.0, 1.0]])
    boxes = np.array([[0, 0, 2, 2]])
    moves = [Candidate(np.array([0]), np.array([[x, 1.0]]), "relocate", 0) for x in (4, 2, 1, 3)]
    monkeypatch.setattr("placer.learning.margins.propose", lambda *args: (moves, None))
    monkeypatch.setattr("placer.learning.margins.pack", lambda *args: None)
    monkeypatch.setattr("placer.learning.margins.rank_candidates", lambda *args: np.zeros(4))
    ordered = ranked(
        None, SimpleNamespace(location_graph=None), None, xy, boxes, None, None, np.ones(2), [5, 5]
    )
    assert [move.targets[0, 0] for move in ordered] == [2, 1, 3, 4]


def test_complete_units_and_protected_roles():
    hierarchy, benchmark, *_ = fixture()
    hierarchy.labels[-1] = -1
    hierarchy.subcluster_labels[-1] = -1
    hierarchy.parent_cluster_softs = {}
    hierarchy.soft_bundles = hierarchy.active_soft_bundles = hierarchy.soft_only_bundles = []
    bundle = SimpleNamespace(members=[0, 1])
    hierarchy.soft_connectivity_bundles = hierarchy.soft_bundle_evidence = [bundle]
    scorer = SimpleNamespace(
        hard_indices=list(range(5)),
        soft_indices=list(range(5, 9)),
        _touched_nets_many=lambda modules: np.array([2]),
        _touched_nets_only=lambda module: np.array([2]),
    )
    movable = ~benchmark.macro_fixed.numpy()
    movable[4] = True

    def groups():
        return [
            u.tolist()
            for rows in search_units(hierarchy, movable, 5, scorer).values()
            for u in rows
        ]

    assert groups() == [[0], [1], [5, 6], [2], [3], [4]]
    scorer._touched_nets_only = lambda module: np.array([3])
    assert [8] in groups()
    hierarchy.parent_bridge_softs = {0: (10, 20)}
    assert [5, 6] not in groups()
    hierarchy.parent_bridge_softs = {}
    hierarchy.subcluster_softs = {100: [5], 200: [6]}
    assert [5, 6] not in groups()
    hierarchy.subcluster_softs = {100: [5, 6]}
    movable[6] = False
    assert [5, 6] not in groups()
    movable[6] = True
    hierarchy.soft_only_bundles = [SimpleNamespace(members=[1, 3])]
    assert all(not set(unit).intersection({5, 6, 7, 8}) for unit in groups())


def test_soft_excess_penalizes_without_fencing():
    xy = np.array([[1.0, 1.0], [4.0, 4.0]])
    boxes = np.array([[0, 0, 2, 2], [3, 3, 5, 5]])
    np.testing.assert_allclose(excess([[1, 1], [7, 1]], boxes, [2, 1]), [0, 3])
    moves = [Candidate(np.array([1]), np.array([[6.0, 4.0]]), "relocate", 0)]
    committed, reverted = [], []
    scorer = SimpleNamespace(
        n_hard=1,
        visualizer_metrics=lambda: dict(proxy=1.0),
        _prepare_move_soft=lambda k: k,
        _revert_prep_soft=reverted.append,
        _trial_many_at_soft=lambda k, targets: np.where(targets[:, 0] == 6, 0.99, 1.0),
        commit_move_group=lambda *a: committed.append(a),
    )

    def search():
        return sweep(
            scorer,
            xy,
            moves,
            boxes,
            np.ones(2),
            np.array([10.0, 10.0]),
            np.ones_like(xy),
            0.5,
        )

    changes, count = search()
    assert len(changes) == len(committed) == 1 and count > 1
    np.testing.assert_array_equal(changes[0][1], [[6, 4]])
    assert reverted == [0]
    scorer._trial_many_at_soft = lambda *args: np.array([np.nan])
    with pytest.raises(ValueError, match="nonfinite"):
        search()
    assert reverted == [0, 0]


def test_split_rechecks_interactions_and_never_partially_applies_a_bundle():
    xy = np.zeros((5, 2))
    changes = [
        (np.array([1, 2]), np.ones((2, 2)), 0.02),
        (np.array([3]), np.ones((1, 2)), 0.01),
        (np.array([0]), np.ones((1, 2)), 0.05),
    ]

    def allowed(trial):
        assert np.array_equal(trial[1], trial[2])
        return trial[3, 0] == 0

    def exact(trial):
        assert allowed(trial)
        return 1.0 - 0.02 * trial[1, 0] + 0.01 * trial[0, 0]

    result, score, kept = retain(xy, changes, 1, allowed, exact, 1.0, xy)
    assert kept == 1 and score == 0.98 and not xy.any()
    np.testing.assert_array_equal(result[:, 0], [0, 1, 1, 0, 0])
    original, score, kept = retain(xy, changes, 1, lambda _: False, exact, 1.0, xy)
    assert original is xy and score == 1 and kept == 0


def test_rounded_corner_contact_must_pass_center_check():
    from placer.learning.margins import separate_contacts
    from placer.shared.geometry import hard_api_legal

    xy = np.array([[12.0, 23.12], [12.0, 24.0]], dtype=np.float32)
    sizes = np.array([[1.0, 0.8], [1.0, 0.96]], dtype=np.float32)
    canvas = [40, 40]
    assert hard_api_legal(xy, sizes, canvas)
    assert np.diff(xy[:, 1])[0] < sizes[:, 1].sum() / 2
    assert separate_contacts(xy, sizes, canvas, [False, False]) is None
    legal = separate_contacts(xy, sizes, canvas, [False, True])
    np.testing.assert_array_equal(legal[0], xy[0])
    assert hard_api_legal(legal, sizes, canvas)
    assert np.diff(legal.astype(np.float32)[:, 1])[0] >= sizes[:, 1].sum() / 2


def test_production_sweep_order():
    assert const.HIER_MARGIN_RADII == (2, 0.5, 4, 0.25, 1.5, 0.125, 3, 0.0625)


def test_guided_targets_preserve_bundle_offsets():
    xy = np.array([[1.0, 1.0], [7.0, 7.0], [7.0, 8.0]])
    boxes = np.tile([0, 0, 14, 14], (3, 1))
    moves = [Candidate(np.array([1, 2]), np.array([[8.0, 7.0], [8.0, 8.0]]), "relocate", 0)]

    def score(h, hard, s, soft):
        np.testing.assert_allclose(soft[1] - soft[0], [0, 1], atol=1e-6)
        return 1.0

    scorer = SimpleNamespace(
        n_hard=1, visualizer_metrics=lambda: dict(proxy=1.0), score_move_group=score
    )

    _, tested = sweep(
        scorer, xy, moves, boxes, np.ones(2), np.array([14.0, 14.0]), np.ones_like(xy), 1.0
    )
    assert tested == 17


def test_eight_live_sweeps_share_one_model_and_preserve_the_last_valid_floor(monkeypatch):
    import torch
    from placer.learning import margins

    xy = np.array([[2.0, 2.0], [3.0, 3.0]])
    benchmark = SimpleNamespace(
        num_macros=2,
        num_hard_macros=1,
        canvas_width=15,
        canvas_height=15,
        macro_fixed=torch.tensor([True, False]),
        macro_positions=torch.tensor(xy).float(),
        macro_sizes=torch.ones(2, 2),
    )
    calls, scores, synchronized = [], [], []
    graph = SimpleNamespace(synchronize=lambda h, s: synchronized.append(np.vstack([h, s])))
    hierarchy = SimpleNamespace(location_graph=graph, cluster_softs={})
    model = object()

    def exact(api, _, plc):
        assert plc._last_pos_cache is None
        plc._last_pos_cache = api.numpy().copy()
        scores.append(plc._last_pos_cache)
        return 20 - float(api[1, 0])

    def proposals(engine, _, bench, current, *args):
        assert engine is model and bench is benchmark
        calls.append(current.copy())
        return []

    def propose_shift(scorer, floor, *args):
        target = floor[1:] + [1.0, 0.0]
        return [(np.array([1]), target, 1.0)], 1

    monkeypatch.setattr(margins, "_exact_proxy", exact)
    monkeypatch.setattr(margins, "IncrementalScorer", lambda *args: None)
    monkeypatch.setattr(margins, "_tail_view", lambda _: {"field": np.ones((3, 3))})
    monkeypatch.setattr(margins, "search_units", lambda *args: {})
    monkeypatch.setattr(margins, "ranked", proposals)
    monkeypatch.setattr(margins, "sweep", propose_shift)
    # The soft macro may leave its guide, but its active contract stops it at x=8.
    region = np.array([[0.0, 0.0, 4.0, 4.0]])
    hard, soft, before, after, history, count = margins.refine_margins(
        model,
        xy[:1],
        xy[1:],
        benchmark,
        SimpleNamespace(),
        hierarchy,
        lambda h, s: s[0, 0] <= 8,
        hard_region=region,
        soft_region=region,
    )
    assert [row["radius"] for row in history] == list(const.HIER_MARGIN_RADII)
    assert [floor[1, 0] for floor in calls] == [3, 4, 5, 6, 7, 8, 8, 8]
    assert before == 17 and after == 12 and count == len(scores)
    np.testing.assert_array_equal(hard, xy[:1])
    np.testing.assert_array_equal(soft, [[8.0, 3.0]])
    for floor in (scores[-1], synchronized[-1]):
        np.testing.assert_array_equal(floor, np.vstack([hard, soft]))
