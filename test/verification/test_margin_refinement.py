"""Safety checks for the production spatial sweeps."""

from types import SimpleNamespace
import numpy as np
import pytest

from test_hierarchy_gnn import fixture
from placer.learning.hierarchy_data import Candidate
from utils import constants as const
from placer.learning.margins import (
    _exclude_collisions,
    _exclude_group_collisions,
    _small_target_filter,
    excess,
    ranked,
    retain,
    search_units,
    sweep,
)


def test_sweep_mask_matches_float32_corners_and_keeps_prior_rejections():
    rng = np.random.default_rng(42)
    xy = rng.uniform(1, 20, (30, 2)).astype(np.float32)
    half = rng.uniform(0.1, 2, xy.shape).astype(np.float32)
    targets = rng.uniform(1, 20, (100, 2)).astype(np.float32)
    targets[:3] = [xy[0], xy[1], xy[1] + [half[0, 0] + half[1, 0], 0]]
    valid = np.arange(len(targets)) % 4 != 3
    hits = np.all(
        (targets[:, None] - half[0] < xy + half) & (targets[:, None] + half[0] > xy - half),
        axis=-1,
    )
    expected = valid & ~hits[:, 1:].any(axis=1)
    _exclude_collisions(valid, targets, 0, half, xy)
    np.testing.assert_array_equal(valid, expected)


def test_group_mask_checks_simultaneous_targets_and_restores_live_floor():
    xy = np.array([[1, 2], [3, 2], [7, 2]], dtype=np.float32)
    targets = np.array(
        [[[3, 2], [1, 2]], [[1, 2], [2, 2]], [[1, 2], [7, 2]], [[0, 2], [3, 2]]], dtype=np.float32
    )
    valid = np.ones(len(targets), dtype=bool)
    original = xy.copy()
    _exclude_group_collisions(
        valid, targets, np.arange(2), np.ones_like(xy), xy, np.float32([8, 4])
    )
    np.testing.assert_array_equal(valid, [True, False, False, False])
    np.testing.assert_array_equal(xy, original)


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


def test_late_sweep_skips_only_stationary_targets():
    xy = np.array([[4.0, 4.0]])
    moves = [Candidate(np.array([0]), np.array([[x, 4.0]]), "relocate", 0) for x in (4, 6)]
    trials = []

    def score(_, targets):
        trials.append(targets)
        return np.ones(len(targets))

    scorer = SimpleNamespace(
        n_hard=0,
        visualizer_metrics=lambda: dict(proxy=1.0),
        _prepare_move_soft=lambda k: k,
        _revert_prep_soft=lambda _: None,
        _trial_many_at_soft=score,
    )
    for late in (False, True):
        sweep(
            scorer,
            xy,
            moves,
            np.array([[0, 0, 10, 10]]),
            np.ones(2),
            np.array([10, 10]),
            np.ones_like(xy),
            0.5,
            skip_stationary=late,
        )
    np.testing.assert_array_equal(trials[0][1:], trials[1])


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
    assert not hard_api_legal(xy, sizes, canvas, centers=True)
    assert np.diff(xy[:, 1])[0] < sizes[:, 1].sum() / 2
    assert separate_contacts(xy, sizes, canvas, [False, False]) is None
    legal = separate_contacts(xy, sizes, canvas, [False, True])
    np.testing.assert_array_equal(legal[0], xy[0])
    assert hard_api_legal(legal, sizes, canvas)
    assert hard_api_legal(legal, sizes, canvas, centers=True)
    assert np.diff(legal.astype(np.float32)[:, 1])[0] >= sizes[:, 1].sum() / 2


def test_production_sweep_order():
    assert const.HIER_MARGIN_RADII == (2, 0.5, 4, 0.25, 1.5, 0.125, 3, 0.0625)


def test_guided_targets_preserve_bundle_offsets():
    xy = np.array([[1.0, 1.0], [7.0, 7.0], [7.0, 8.0]])
    boxes = np.tile([0, 0, 14, 14], (3, 1))
    moves = [Candidate(np.array([1, 2]), np.array([[8.0, 7.0], [8.0, 8.0]]), "relocate", 0)]

    def score(indices, targets):
        np.testing.assert_array_equal(indices, [1, 2])
        for soft in targets:
            np.testing.assert_allclose(soft[1] - soft[0], [0, 1], atol=1e-6)
        return np.ones(len(targets))

    scorer = SimpleNamespace(
        n_hard=1, visualizer_metrics=lambda: dict(proxy=1.0), score_move_group_many=score
    )

    _, tested = sweep(
        scorer, xy, moves, boxes, np.ones(2), np.array([14.0, 14.0]), np.ones_like(xy), 1.0
    )
    assert tested == 17


@pytest.mark.parametrize(
    "limit,costs,selected,x",
    [
        (8, [1, 0.9, 0.9], 6, 8),
        (12, [1, 0.8, 0.9], 6, 9),
        (12, [1, 0.9, 0.8], 8, 11),
        (12, [1, 0.9999999, 1.1], 0, 3),
    ],
)
def test_live_sweeps_restore_the_evaluator_winner(monkeypatch, limit, costs, selected, x):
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
    monkeypatch.setattr(margins, "checkpoint_scores", lambda b, placements: costs)
    region = np.array([[0.0, 0.0, 4.0, 4.0]])
    hard, soft, before, after, history, count = margins.refine_margins(
        model,
        xy[:1],
        xy[1:],
        benchmark,
        SimpleNamespace(),
        hierarchy,
        lambda h, s: s[0, 0] <= limit,
        hard_region=region,
        soft_region=region,
    )
    assert [row["radius"] for row in history] == list(const.HIER_MARGIN_RADII)
    assert [floor[1, 0] for floor in calls] == [min(i, limit) for i in range(3, 11)]
    assert history[-1]["selected_sweep"] == selected
    assert history[-1]["checkpoint_scores"] == dict(zip(["0", "6", "8"], costs))
    assert before == 17 and after == 20 - x and count == len(scores)
    np.testing.assert_array_equal(hard, xy[:1])
    np.testing.assert_array_equal(soft, [[float(x), 3.0]])
    for floor in (scores[-1], synchronized[-1]):
        np.testing.assert_array_equal(floor, np.vstack([hard, soft]))


@pytest.mark.parametrize("mode", ["cuda", "shortlist", "reference"])
@pytest.mark.parametrize("decision", ["winner", "tie", "threshold"])
def test_patch_gain_uses_reference_order(mode, decision):
    xy = np.array([[4.0, 4.0]])
    moves = [Candidate(np.array([0]), np.array([[6.0, 4.0]]), "relocate", 0)]
    batches = []

    def preview(targets):
        assert mode != "reference"
        values = np.ones(len(targets))
        values[0] = np.nextafter(0.99, 0)
        if decision == "tie":
            values[1] = np.nextafter(values[0], 0)
        if decision == "threshold":
            values[0] = 1.0 - 1e-6 + 1e-12
        return values

    def reference(prep, targets):
        batches.append(len(targets))
        return np.where(targets[:, 0] == 6, 0.99, 1.0)

    scorer = SimpleNamespace(
        n_hard=0,
        dens_n_cells=const.CUDA_SWEEP_MIN_GRID_CELLS - int(mode != "cuda"),
        visualizer_metrics=lambda: dict(proxy=1.0),
        trial_engine=lambda _: SimpleNamespace(
            start=lambda _, idx, targets: preview(targets), finish=lambda _, result: result
        ),
        _prepare_move_soft=lambda _: dict(struct={}, s_module=0),
        _trial_many_at_soft=reference,
        _revert_prep_soft=lambda _: None,
        commit_move_group=lambda *args: None,
    )
    if mode == "shortlist":
        scorer._trial_batch = lambda prep, targets, module, **kw: preview(targets)
    changes, count = sweep(
        scorer,
        xy,
        moves,
        np.array([[0, 0, 10, 10]]),
        np.ones(2),
        np.array([10, 10]),
        np.ones_like(xy),
        0.5,
    )
    assert batches == [count if decision != "winner" or mode == "reference" else 2]
    assert len(changes) == 1
    assert changes[0][2] == 1.0 - 0.99
    np.testing.assert_array_equal(changes[0][1], moves[0].targets)


@pytest.mark.parametrize("count", [1, 2])
def test_bounds_and_margins_match_vector_reference(count):
    rng = np.random.default_rng(42)
    idx = np.array([2, 0])[:count]
    sizes = np.array([[1.0, 2.0], [3.0, 4.0], [2.0, 1.0]])
    xy = rng.uniform(2, 8, sizes.shape)
    boxes = np.tile([3.0, 4.0, 5.0, 6.0], (len(xy), 1))
    cell = np.array([0.37, 0.76])
    canvas = np.array([10.0, 9.0])
    targets = rng.uniform(-1, 11, (150, count, 2))
    targets[:3] = [xy[idx], sizes[idx] / 2, canvas - sizes[idx] / 2]
    valid, penalty = _small_target_filter(
        idx, targets, xy, sizes, canvas, boxes, cell, 0.2, count == 1
    )
    expected = ((targets >= sizes[idx] / 2) & (targets <= canvas - sizes[idx] / 2)).all((1, 2))
    if count == 1:
        expected &= (targets[:, 0] != xy[idx[0]]).any(1)
    np.testing.assert_array_equal(valid, expected)
    before = excess(xy[idx], boxes[idx], cell).sum()
    after = excess(targets, boxes[idx], cell).sum(1)
    np.testing.assert_allclose(penalty, 0.2 * np.maximum(0, after**2 - before**2), rtol=1e-15)
