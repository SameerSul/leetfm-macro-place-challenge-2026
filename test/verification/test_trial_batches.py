"""Check prepared CPU trials against independent scalar moves on the same floor."""

import numpy as np
import pytest


@pytest.mark.integration
def test_batches_preserve_scores_and_committed_state():
    from _verify_score_region_swaps import ROOT, _setup, IncrementalScorer

    if not (ROOT / "external/MacroPlacement/Testcases/ICCAD04/ibm04/netlist.pb.txt").is_file():
        pytest.skip("requires the MacroPlacement submodule")
    b, plc, xy = _setup("ibm04")
    scorer = IncrementalScorer(plc, b, xy)
    rng = np.random.default_rng(42)
    n = b.num_hard_macros
    for i in (2, 5):
        prep = scorer._prepare_move(i)
        targets = xy[i] + rng.uniform(-0.25, 0.25, (32, 2))
        before = scorer.grid_occupied.copy()
        expected = [scorer._trial_at(prep, t) for t in targets]
        after = scorer.grid_occupied.copy()
        scorer.grid_occupied[:] = before
        scores = scorer._trial_many_at(prep, targets)
        np.testing.assert_allclose(scores, expected, atol=1e-12, rtol=0)
        np.testing.assert_array_equal(after, scorer.grid_occupied)
        scorer._revert_prep(prep)

    for group in ([1, 2], [2, n + 3, n + 5], [n + 4, n + 5]):
        idx = np.array(group)
        hard = idx < n
        targets = xy[idx] + rng.uniform(-0.25, 0.25, (17, len(idx), 2))
        expected = [
            scorer.score_move_group(idx[hard], t[hard], idx[~hard] - n, t[~hard]) for t in targets
        ]
        before = scorer.visualizer_metrics()
        scores = scorer.score_move_group_many(idx, targets)
        np.testing.assert_allclose(scores, expected, atol=1e-12, rtol=0)
        assert scorer.visualizer_metrics() == before

    prep = scorer._prepare_move_soft(2)
    try:
        targets = xy[n + 2] + rng.uniform(-0.25, 0.25, (32, 2))
        full = scorer._trial_many_at_soft(prep, targets)
        preview = scorer._trial_batch(prep, targets, prep["s_module"], hard=False, shortlist=True)
        np.testing.assert_allclose(preview, full, atol=1e-12, rtol=0)
    finally:
        scorer._revert_prep_soft(prep)

    for kind, start, end in (
        ("hard_hard", 0, 0),
        ("hard_soft", 0, n),
        ("soft_soft", n, n),
    ):
        candidates = np.arange(1, 13)
        scalar = getattr(scorer, f"score_swap_{kind}")
        batch = getattr(scorer, f"score_swap_{kind}_many")
        expected = [scalar(0, k) for k in candidates]
        before = scorer.visualizer_metrics()
        scores = batch(0, candidates)
        np.testing.assert_allclose(scores, expected, atol=1e-12, rtol=0)
        pair = np.array([start, end + 1])
        assert scorer.score_move_group_many(pair, xy[pair[::-1]][None])[0] == expected[0]
        assert scorer.visualizer_metrics() == before

    module = scorer.hard_indices[2]
    table = scorer._route_struct(module)
    fresh = IncrementalScorer(plc, b, xy)
    fresh.take_routing_tables(scorer)
    assert fresh._route_struct_many([module]) is table
    assert not scorer._route_struct_cache
    assert fresh.grid_occupied is not scorer.grid_occupied


def test_checkpoint_scorer_consumes_a_pristine_copy_once(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from macro_place import loader
    from placer.plc import loader as search_loader
    from placer.scoring import exact

    b = SimpleNamespace(name="test")
    original = SimpleNamespace(
        modules_w_pins=[dict(x=1.0)],
        soft_macro_pin_indices=[],
        hard_macro_pin_indices=[],
        get_ref_node_id=int,
    )
    monkeypatch.setattr(search_loader, "_resolve_benchmark_dir", lambda *a: tmp_path)
    monkeypatch.setattr(loader, "load_benchmark", lambda *a: (b, original))
    search = search_loader._load_plc(b.name, b)
    search.modules_w_pins[0]["x"] = 8.0
    seen = []

    def evaluate(xy, benchmark, plc):
        assert plc is not search and plc.modules_w_pins[0]["x"] == 1.0
        assert benchmark is b and xy.numpy().dtype == np.float32
        seen.append(plc)
        return dict(proxy_cost=1.0, overlap_count=0)

    monkeypatch.setattr(exact, "compute_proxy_cost", evaluate)
    monkeypatch.setattr(exact, "_load_plc", lambda *a, **kw: None)
    assert exact.checkpoint_scores(b, [np.ones((1, 2))] * 3) == [1.0] * 3
    assert seen[0] is seen[1] is seen[2]
    with pytest.raises(RuntimeError, match="checkpoint evaluator"):
        exact.checkpoint_scores(b, [np.ones((1, 2))])


def test_route_packing_preserves_pin_and_fanout_order():
    from placer.routing.apply import _pack_route_nets_jit

    lengths = np.array([1, 2, 3, 4, 5, 2])
    starts = lengths.cumsum() - lengths
    weights = np.arange(len(lengths), dtype=float) + 0.5
    refs = np.arange(lengths.sum())
    nets = np.array([4, 5, 0, 3, 2, 1])
    pins = np.concatenate([refs[starts[i] : starts[i] + lengths[i]] for i in nets])
    actual = _pack_route_nets_jit(nets, starts, lengths, weights, refs, refs + 0.2, refs - 0.2)
    expected = (
        pins,
        pins + 0.2,
        pins - 0.2,
        [5, 15],
        weights[[5, 1]],
        [12],
        weights[[2]],
        [0, 8],
        [5, 4],
        weights[[4, 3]],
        5,
    )
    for packed, reference in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(packed, reference)
