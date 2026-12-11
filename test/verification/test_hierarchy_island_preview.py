"""Frozen-floor island reuse preserves the complete scalar metric dictionary."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from hierarchy_island_preview import CachedIslandMetrics, _nearest, cached_contract
from placer.local_search.hierarchy_quality import hierarchy_island_metrics


@pytest.mark.parametrize("ties", [False, True])
def test_stable_partial_neighbors_match_full_sort(ties):
    rng = np.random.default_rng(731)
    for count in [2, 3, 9, 128]:
        for _ in range(20):
            values = rng.integers(0, 5, count).astype(float) if ties else rng.random(count)
            values[rng.integers(count)] = np.inf
            for k in range(1, min(count, 4) + 1):
                np.testing.assert_array_equal(
                    _nearest(values, k), np.argsort(values, kind="stable")[:k]
                )


@pytest.mark.parametrize("count", [2, 7, 32, 128])
def test_local_moves_swaps_and_ties_equal_full_metrics(count):
    rng = np.random.default_rng(991 + count)
    hard = rng.integers(0, 12, (count, 2)).astype(float)
    sizes = rng.uniform(0.1, 2, (count, 2))
    clusters = {i: np.arange(count)[np.arange(count) % 3 == i] for i in range(3)}
    cache = CachedIslandMetrics(hard, clusters, sizes, 30, 30)
    frozen = cache.neighbors.copy(), cache.impurity.copy(), cache.hard.copy()
    for iteration in range(100):
        changed = hard.copy()
        moved = rng.choice(count, min(count, 1 + iteration % 5), replace=False)
        if iteration % 3:
            changed[moved] += rng.integers(-8, 9, (len(moved), 2))
        else:
            changed[moved] = changed[moved[::-1]]
        kwargs = dict(diagnostics=False, cluster_ids=None if iteration % 2 else [0, 2])
        expected = hierarchy_island_metrics(
            changed, np.empty((0, 2)), clusters, {}, sizes, 30, 30, **kwargs
        )
        assert cache(changed, np.empty((0, 2)), clusters, {}, sizes, 30, 30, **kwargs) == expected
    for actual, before in zip([cache.neighbors, cache.impurity, cache.hard], frozen):
        np.testing.assert_array_equal(actual, before)
        assert not actual.flags.writeable
    assert cache.stats["max_distance_elements"] <= count


def test_moved_singleton_can_change_foreign_neighbors():
    hard = np.array([[0, 0], [1, 0], [20, 0]], float)
    sizes, clusters = np.ones_like(hard), {0: [0, 1], 1: [2]}
    cache = CachedIslandMetrics(hard, clusters, sizes, 30, 30)
    changed = hard.copy()
    changed[2] = [0.1, 0]
    actual = cache(changed, np.empty((0, 2)), clusters, {}, sizes, 30, 30, diagnostics=False)
    assert actual[0]["neighbor_impurity"] == 1
    assert actual == hierarchy_island_metrics(
        changed, np.empty((0, 2)), clusters, {}, sizes, 30, 30, diagnostics=False
    )


@pytest.mark.parametrize("lower_id", [True, False])
def test_arriving_neighbor_at_exact_boundary_keeps_stable_macro_order(lower_id):
    hard = np.array([[10, 0], [0, 0], [1, 0]] if lower_id else [[0, 0], [1, 0], [10, 0]], float)
    clusters = {0: [1, 2], 1: [0]} if lower_id else {0: [0, 1], 1: [2]}
    sizes = np.ones_like(hard)
    cache = CachedIslandMetrics(hard, clusters, sizes, 30, 30)
    changed = hard.copy()
    changed[0 if lower_id else 2] = [-1, 0]
    result = cache(changed, np.empty((0, 2)), clusters, {}, sizes, 30, 30, diagnostics=False)
    assert result == hierarchy_island_metrics(
        changed, np.empty((0, 2)), clusters, {}, sizes, 30, 30, diagnostics=False
    )
    assert result[0]["neighbor_impurity"] == float(lower_id)


def test_separated_leaves_preserve_fractional_impurity_and_empty_context():
    hard = np.column_stack([np.r_[np.arange(8), np.arange(8) + 30], np.zeros(16)])
    clusters, sizes = {0: list(range(8)), 1: list(range(8, 16))}, np.ones_like(hard)
    cache = CachedIslandMetrics(hard, clusters, sizes, 50, 50)
    for moved in range(1, 7):
        changed = hard.copy()
        changed[8 : 8 + moved, 0] -= 28.5
        assert cache(
            changed, np.empty((0, 2)), clusters, {}, sizes, 50, 50, diagnostics=False
        ) == hierarchy_island_metrics(
            changed, np.empty((0, 2)), clusters, {}, sizes, 50, 50, diagnostics=False
        )
    empty = np.empty((0, 2))
    empty_cache = CachedIslandMetrics(empty, {}, empty, 50, 50)
    assert empty_cache(empty, empty, {}, {}, empty, 50, 50, diagnostics=False) == {}


@pytest.mark.parametrize("case", ["report", "membership", "size", "canvas", "overlap"])
def test_unsupported_contexts_use_original_reference(case):
    hard = np.array([[0, 0], [1, 0], [20, 0]], float)
    sizes, clusters = np.ones_like(hard), {0: [0, 1], 1: [2]}
    if case == "overlap":
        clusters[1] = [1, 2]
    cache = CachedIslandMetrics(hard, clusters, sizes, 30, 30)
    diagnostics = case == "report"
    width = 40 if case == "canvas" else 30
    if case == "membership":
        clusters = {0: [0], 1: [1, 2]}
    if case == "size":
        sizes = sizes * 2
    expected = hierarchy_island_metrics(
        hard, np.empty((0, 2)), clusters, {}, sizes, width, 30, diagnostics=diagnostics
    )
    assert (
        cache(hard, np.empty((0, 2)), clusters, {}, sizes, width, 30, diagnostics=diagnostics)
        == expected
    )
    assert cache.stats["fallback_calls"] == 1


def test_soft_only_and_unclustered_moves_leave_candidate_islands_unchanged():
    hard = np.array([[0, 0], [1, 0], [20, 0]], float)
    sizes, clusters = np.ones_like(hard), {0: [0, 1]}
    cache = CachedIslandMetrics(hard, clusters, sizes, 30, 30)
    changed = hard.copy()
    changed[2] = [0.1, 0]
    assert (
        cache(changed, np.ones((2, 2)), clusters, {}, sizes, 30, 30, diagnostics=False)
        == cache.baseline
    )
    result = cache(hard, np.empty((0, 2)), clusters, {}, sizes, 30, 30, diagnostics=False)
    result[0]["spread"] = 100
    assert cache.baseline[0]["spread"] != 100


def test_private_contract_clone_keeps_code_closure_and_shared_globals(monkeypatch):
    import replay_cluster_tiles

    def factory(data, benchmark):
        def allowed(hard, soft):
            metrics = hierarchy_island_metrics(
                hard,
                soft,
                data["hierarchy"].clusters,
                {},
                benchmark.macro_sizes.numpy(),
                30,
                30,
                diagnostics=False,
            )
            return all(row["neighbor_impurity"] <= data["limit"] for row in metrics.values())

        return allowed

    monkeypatch.setattr(replay_cluster_tiles, "contract_for", factory)
    hard = np.array([[0, 0], [1, 0], [20, 0]], float)
    data = dict(hierarchy=SimpleNamespace(clusters={0: [0, 1], 1: [2]}), limit=0.0)
    benchmark = SimpleNamespace(
        macro_sizes=torch.ones((3, 2)), num_hard_macros=3, canvas_width=30, canvas_height=30
    )
    original, private = factory(data, benchmark), cached_contract(data, benchmark, hard)
    assert original.__code__ is private.__code__
    assert original.__globals__["hierarchy_island_metrics"] is hierarchy_island_metrics
    assert isinstance(private.__globals__["hierarchy_island_metrics"], CachedIslandMetrics)
    assert original(hard, np.empty((0, 2))) == private(hard, np.empty((0, 2)))
    changed = hard.copy()
    changed[2] = [0.1, 0]
    assert original(changed, np.empty((0, 2))) == private(changed, np.empty((0, 2))) == False
    assert original.__globals__["hierarchy_island_metrics"] is hierarchy_island_metrics
