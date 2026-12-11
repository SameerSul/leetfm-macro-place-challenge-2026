"""Check safe native-slot detection and bounded merging of both refinements."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from hierarchy_atomic import Queries
import hierarchy_refinement as refinement


def test_native_mask_keeps_local_repair_and_checks_every_unrepairable_kind(monkeypatch):
    queries = Queries(
        torch.tensor(
            [
                [0, -1, 0, 12, 0],
                [0, -1, 1, 12, 0],
                [0, 1, 0, -1, 0],
                [0, -1, 1, 12, 1],
                [1, -1, 0, 12, 1],
            ]
        )
    )
    points = np.zeros((5, 2))
    obs = SimpleNamespace(local=SimpleNamespace(unit_group=torch.tensor([0, 1])))
    calls = []

    def legal(query):
        calls.append(tuple(query))
        return int(query[1]) >= 0

    env = SimpleNamespace(proposal=lambda obs, query, point: query, proposal_legal=legal)
    monkeypatch.setattr(
        refinement,
        "selection_geometry_mask",
        lambda *args: np.array([True, True, True, True, False]),
    )
    result = refinement.usable_queries(env, obs, queries, points)
    np.testing.assert_array_equal(result, [True, False, True, False, False])
    assert calls == [tuple(row) for row in queries.index[1:4].numpy()]


@pytest.mark.parametrize(
    "owners,components,used,expected_queries,expected_components",
    [
        ([4, 5, 6], ["a", "b", "c"], False, [0, 4], ["a", "b"]),
        ([4, 5, 6], ["a", "b", "c"], True, [0, 4, 5, 6], []),
        ([], ["a", "b", "c"], False, [0], ["a", "b", "c"]),
        ([4], [], False, [0, 2, 3, 4], []),
        ([], [], False, [0, 1, 2, 3], []),
    ],
)
def test_merge_preserves_baseline_capacity_and_only_records_used_owners(
    monkeypatch, owners, components, used, expected_queries, expected_components
):
    index = np.column_stack(
        [np.arange(8), np.full(8, -1), np.zeros(8), np.full(8, 12), np.r_[np.zeros(4), np.ones(4)]]
    ).astype(np.int64)
    queries = Queries(torch.tensor(index))
    points = np.zeros((8, 2))
    chosen = np.arange(4)
    rng = np.random.default_rng(11)
    rng_before = repr(rng.bit_generator.state)
    attempted = {tuple(index[7])}
    previous = set(attempted)
    monkeypatch.setattr(
        refinement, "usable_queries", lambda *args: np.array([True, False, False, False])
    )

    def owner_helper(*args, **kwargs):
        assert kwargs["attempted"] is not attempted
        kwargs["attempted"].update(tuple(index[i]) for i in owners)
        return np.r_[chosen[: len(chosen) - len(owners)], owners].astype(np.int64), dict(
            replacements=len(owners)
        )

    def component_helper(*args, **kwargs):
        assert not used
        return chosen, list(components), {}

    monkeypatch.setattr(refinement, "_owner_refill", owner_helper)
    monkeypatch.setattr(refinement, "_component_refill", component_helper)
    selected, extras, stats = refinement.combined_refill(
        None,
        None,
        None,
        None,
        queries,
        np.zeros(8),
        points,
        chosen,
        rng,
        attempted,
        used,
        learned=True,
    )
    np.testing.assert_array_equal(selected, expected_queries)
    assert extras == expected_components
    assert len(selected) + len(extras) == len(chosen)
    assert selected[0] == chosen[0]
    actual_owners = [i for i in selected if index[i, 4]]
    assert attempted == previous | {tuple(index[i]) for i in actual_owners}
    assert stats["owners"] == len(actual_owners)
    assert stats["components"] == len(extras)
    assert repr(rng.bit_generator.state) == rng_before


def test_all_usable_shortlist_returns_without_generating_alternatives(monkeypatch):
    chosen = np.arange(4)
    queries = Queries(torch.tensor([[0, -1, 0, 12, 0]] * 4))
    monkeypatch.setattr(refinement, "usable_queries", lambda *args: np.ones(4, bool))
    selected, extras, stats = refinement.combined_refill(
        None,
        None,
        None,
        None,
        queries,
        np.zeros(4),
        np.zeros((4, 2)),
        chosen,
        None,
        set(),
        False,
        learned=True,
    )
    np.testing.assert_array_equal(selected, chosen)
    assert not extras and not stats["unusable_slots"]
