"""Owner-first arbitration preserves quotas, primary choices and phase closure."""

import ast
import inspect

import numpy as np
import pytest
import torch

from hierarchy_atomic import Queries
import hierarchy_refinement as baseline
import hierarchy_owner_first as refinement


def test_only_function_name_and_stream_order_change():
    old = ast.parse(inspect.getsource(baseline.combined_refill)).body[0]
    new = ast.parse(inspect.getsource(refinement.owner_first_refill)).body[0]
    new.name = old.name
    loops = [
        node
        for node in ast.walk(new)
        if isinstance(node, ast.For)
        and isinstance(node.target, ast.Tuple)
        and [item.id for item in node.target.elts if isinstance(item, ast.Name)]
        == ["stream", "selected"]
    ]
    assert len(loops) == 1 and isinstance(loops[0].iter, ast.List)
    assert len(loops[0].iter.elts) == 2
    loops[0].iter.elts.reverse()
    assert ast.dump(new, include_attributes=False) == ast.dump(old, include_attributes=False)


@pytest.mark.parametrize("holes", [0, 1, 2, 3])
def test_even_refills_match_and_single_slot_can_reach_owner(monkeypatch, holes):
    index = np.column_stack(
        [np.arange(8), np.full(8, -1), np.zeros(8), np.full(8, 12), np.r_[np.zeros(4), np.ones(4)]]
    ).astype(np.int64)
    queries, chosen = Queries(torch.tensor(index)), np.arange(4)
    valid = np.arange(4) < 4 - holes
    owners = np.arange(4, 4 + holes)
    outputs = []
    for module, function in [
        (baseline, baseline.combined_refill),
        (refinement, refinement.owner_first_refill),
    ]:
        calls = []
        monkeypatch.setattr(module, "usable_queries", lambda *args: valid)

        def owner(*args, **kwargs):
            calls.append("owner")
            return np.r_[chosen[: 4 - holes], owners], dict(replacements=holes)

        def component(*args, **kwargs):
            calls.append("component")
            return chosen, list(range(holes)), {}

        monkeypatch.setattr(module, "_owner_refill", owner)
        monkeypatch.setattr(module, "_component_refill", component)
        attempted = set()
        selected, extras, stats = function(
            None,
            None,
            None,
            None,
            queries,
            np.zeros(8),
            np.zeros((8, 2)),
            chosen,
            np.random.default_rng(0),
            attempted,
            False,
            learned=True,
        )
        assert len(selected) + len(extras) == 4
        assert set(chosen[valid]) <= set(selected)
        assert attempted == {tuple(index[i]) for i in selected if index[i, 4]}
        assert calls == (["owner", "component"] if holes else [])
        outputs.append((selected, extras, stats))
    if holes % 2 == 0:
        np.testing.assert_array_equal(outputs[0][0], outputs[1][0])
        assert outputs[0][1:] == outputs[1][1:]
    else:
        assert outputs[1][2]["owners"] == outputs[0][2]["owners"] + 1
        assert outputs[1][2]["components"] == outputs[0][2]["components"] - 1
    if holes == 1:
        assert outputs[1][2]["owners"] == 1 and outputs[1][2]["components"] == 0


@pytest.mark.parametrize(
    "owners,components,used,expected_queries,expected_components",
    [
        ([4, 5, 6], ["a", "b", "c"], False, [0, 4, 5], ["a"]),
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
    selected, extras, stats = refinement.owner_first_refill(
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
    selected, extras, stats = refinement.owner_first_refill(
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
