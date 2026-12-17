"""Compare CUDA refinement with the original CPU candidate and scoring paths."""

import numpy as np
import pytest
import torch

from test_hierarchy_gnn import fixture
from test_hierarchy_spatial import graph_for
from placer.learning.cuda_ranking import cuda_ranking
from placer.learning.hierarchy_data import pack, propose
from placer.learning.refinement import load_ranker
from placer.learning.spatial import neighborhoods, shared_nets, rank_candidates, spatial_attention
from placer.shared.cuda import available

pytestmark = [
    pytest.mark.cuda,
    pytest.mark.skipif(
        not torch.cuda.is_available() or not available(torch.device("cuda")),
        reason="CUDA bindings required",
    ),
]


def test_ranker_matches_reference_across_snapshots():
    h, b, xy, boxes, field, _, batch = fixture()
    h.location_graph.__dict__.update(vars(graph_for(batch)))
    units = {1: [np.array([0]), np.array([1]), np.array([5, 6])], 2: [np.array([2]), np.array([3])]}
    model = load_ranker()[0]
    gpu = cuda_ranking(model)
    for step in range(2):
        xy[0, 0] += step
        field[0, 1] -= step
        moves, _ = propose(h, b, xy, boxes, field, units)
        trial, _ = propose(h, b, xy, boxes, field, units, gpu)
        for m, t in zip(moves, trial, strict=True):
            assert m.kind == t.kind
            np.testing.assert_array_equal(m.indices, t.indices)
            np.testing.assert_array_equal(m.targets, t.targets)
        batch = pack(h, b, xy, boxes, field, moves)
        ids = neighborhoods(batch, [20, 20])
        flags = shared_nets(batch, ids, h.location_graph)
        scores = rank_candidates(model, batch, [20, 20], h.location_graph)
        seen = []
        handle = model.register_forward_pre_hook(lambda _, args: seen.append(args))
        try:
            order = gpu.order(model, h, b, xy, boxes, field, trial)
        finally:
            handle.remove()
        np.testing.assert_array_equal(order, np.argsort(-scores, kind="stable"))
        assert not model._layouts
        actual, neighbors, shared = seen[0]
        assert torch.equal(neighbors.cpu(), ids)
        assert torch.equal(shared.cpu(), flags)
        for k in ("x", "move_index", "move_attr", "candidate_attr", "candidate_group"):
            assert torch.equal(getattr(actual, k).cpu(), getattr(batch, k)), k


@torch.inference_mode()
def test_sweep_graph_reads_live_geometry_and_variable_candidate_counts():
    h, b, xy, boxes, field, _, batch = fixture()
    units = {1: [np.array([0]), np.array([1]), np.array([5, 6])], 2: [np.array([2]), np.array([3])]}
    h.location_graph.__dict__.update(vars(graph_for(batch)))
    model = load_ranker()[0]
    gpu = cuda_ranking(model)
    for step in range(3):
        xy[0, 0] += 0.125
        field[0, 1] -= 0.5
        moves, _ = propose(h, b, xy, boxes, field, units, gpu)
        moves = moves[: len(moves) - step]
        seen = []
        with model.register_forward_pre_hook(lambda _, args: seen.append(args)):
            order = gpu.order(model, h, b, xy, boxes, field, moves, cell=np.ones(2))
        batch, ids, shared = seen[0]
        model._layouts[id(batch)] = (batch, gpu.buckets)
        try:
            encoded = model.encode(batch)
            if step:
                assert gpu.encoder.graph is not None
                assert torch.equal(gpu.encoder.result, encoded)
            expected = spatial_attention(model, batch, encoded, ids, shared)
            actual = spatial_attention(model, batch, encoded, ids, shared, cuda=gpu)
            for a, e in zip(actual, expected, strict=True):
                torch.testing.assert_close(a, e, rtol=0, atol=0)
            scores = model(batch, ids, shared)
            np.testing.assert_array_equal(order, (-scores).argsort(stable=True).cpu().numpy())
        finally:
            model._layouts.pop(id(batch))


@pytest.mark.integration
def test_trials_match_all_reference_moves_before_and_after_commit():
    from _verify_score_region_swaps import ROOT, _setup, IncrementalScorer

    if not (ROOT / "external/MacroPlacement/Testcases/ICCAD04/ibm04/netlist.pb.txt").is_file():
        pytest.skip("requires the MacroPlacement submodule")
    b, plc, xy = _setup("ibm04")
    scorer = IncrementalScorer(plc, b, xy)
    n = b.num_hard_macros
    rng = np.random.default_rng(456)
    assert scorer.trial_engine(4) is None
    engine = scorer.trial_engine(32)
    assert engine is not None
    for count, members in (
        (32, [2]),
        (35, [n + 3]),
        (24, [n + 5]),
        (17, [n + 6]),
        (32, [4, n + 1, n + 2]),
        (38, [n + 4]),
    ):
        idx = np.asarray(members)
        targets = xy[idx] + rng.uniform(-0.25, 0.25, (count, len(idx), 2))
        hard = idx < n
        scores = engine.scores(scorer, idx, targets)
        expected = [
            scorer.score_move_group(idx[hard], t[hard], idx[~hard] - n, t[~hard]) for t in targets
        ]
        np.testing.assert_allclose(scores, expected, atol=1e-11, rtol=0)
        np.testing.assert_array_equal(scores, engine.scores(scorer, idx, targets))
        assert not engine.dirty
        scorer.commit_move_group(idx[hard], targets[0, hard], idx[~hard] - n, targets[0, ~hard])
        assert engine.dirty
        xy[idx] = targets[0]
    assert engine.replay.graph is not None
    assert engine.short_replay.graph is not None
    fresh = IncrementalScorer(plc, b, xy)
    fresh.take_routing_tables(scorer)
    assert fresh.trial_engine(32) is engine and engine.dirty
    assert scorer._cuda_trials is None
    scorer = fresh
    scores = engine.scores(scorer, idx, targets)
    expected = [scorer.score_move_group([], [], idx - n, t) for t in targets]
    np.testing.assert_allclose(scores, expected, atol=1e-11, rtol=0)
    # A missed add/subtract can change a later equal-score choice.
    targets = xy[2] + rng.uniform(-0.1, 0.1, (32, 2))
    prep = scorer._prepare_move(2)
    before = scorer.grid_occupied.copy()
    scorer._trial_many_at(prep, targets)
    reference = scorer.grid_occupied.copy()
    scorer.grid_occupied[:] = before
    scorer.preserve_trial_state(prep, targets)
    np.testing.assert_array_equal(scorer.grid_occupied, reference)
    scorer._revert_prep(prep)

    for kind in ("hard_hard", "soft_soft", "hard_soft"):
        cand = np.arange(1, 41)
        prepare = getattr(scorer, "prepare_swap_" + kind + "_source")
        prepared = prepare(0, cand)
        cpu = getattr(scorer, "score_swap_" + kind + "_many")
        score = getattr(scorer, "score_prepared_swap_" + kind)
        for first, last in ((0, 4), (4, 40)):
            previous = scorer.cuda_trials_scored
            expected = cpu(0, cand[first:last])
            np.testing.assert_allclose(score(prepared, first, last), expected, atol=1e-11, rtol=0)
            assert scorer.cuda_trials_scored - previous == (0 if first == 0 else last - first)
    with pytest.raises(ValueError, match="invalid CUDA"):
        engine.scores(scorer, np.array([0, 0]), xy[None, :2])


@pytest.mark.parametrize("n", [10, 930, 2255, 2304])
def test_cuda_tails_preserve_ties_and_partial_blocks(n):
    from placer.scoring.cuda_trials import SOURCE, launch

    k = n // 10
    rng = np.random.default_rng(71)
    c, d = [torch.tensor(rng.normal(size=(8, width)), device="cuda") for width in (2 * n, n)]
    for values in (c, d):
        values[0].zero_()
        values[1].round_()
        values[2].fill_(-1.0)
        values[2, : k // 2] = 2.0
    wl = torch.arange(8, dtype=torch.float64, device="cuda")
    scores = torch.empty_like(wl)
    launch(SOURCE, "tails", 8, 256, c, d, wl, scores, n, k, 2.0)
    expected = wl + 0.25 * d.topk(k).values.mean(1) / 2 + 0.5 * c.topk(k).values.mean(1)
    torch.testing.assert_close(scores, expected, rtol=0, atol=1e-12)
