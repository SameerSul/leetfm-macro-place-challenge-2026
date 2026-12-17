"""Parity checks for the retained CPU hierarchy-split experiment."""

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from test.diagnostic import profile_hierarchy_splits as diagnostic


def test_compiled_split_respects_ties_isolates_and_minimum_size():
    for edges in (
        {},
        {(0, 1): 2.0, (2, 3): 2.0, (1, 2): 0.25},
        {(i, j): 1.0 for i in range(6) for j in range(i + 1, 6)},
    ):
        for minimum in (2, 4):
            members = np.array([5, 0, 3, 1, 4, 2])
            areas = np.ones(6)
            expected = diagnostic.clustering._balanced_graph_split(
                members, edges, areas, min_size=minimum
            )
            actual = diagnostic.compiled_split(members, edges, areas, min_size=minimum)
            assert diagnostic.split_equal(expected, actual)


def test_measure_reports_first_call_and_requested_warm_samples():
    calls = []
    result = diagnostic.measure(lambda: calls.append(1), 3)
    assert len(calls) == 5
    assert len(result["samples_ms"]) == 3
    assert result["median_ms"] >= 0


def test_production_split_matches_python_on_shuffled_sparse_members():
    rng = np.random.default_rng(117)
    areas = rng.uniform(1.0, 10.0, size=200)
    members = rng.choice(len(areas), size=72, replace=False)
    weights = {
        (int(i), int(j)): float(rng.choice([1e16, 1.0, 0.1, 0.33]))
        for i in members
        for j in members
        if i < j and rng.random() < 0.4
    }
    expected = diagnostic.compiled_split(members, weights, areas, min_size=3, scalar=True)
    actual = diagnostic.clustering._balanced_graph_split(members, weights, areas, min_size=3)
    assert diagnostic.split_equal(expected, actual)
    values = np.array([[1e16, 1.0, 1.0, 1.0, 1.0]])
    result = diagnostic.clustering._split_sums(values, np.array([0]), np.arange(5))
    assert result[0] == sum(map(float, values[0]))
