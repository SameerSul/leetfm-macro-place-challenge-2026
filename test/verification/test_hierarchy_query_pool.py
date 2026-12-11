"""Pooling must remove fragmentation effects while preserving labels and context."""

from dataclasses import dataclass, replace

import numpy as np
import pytest
import torch

from hierarchy_atomic import AtomicTransition, Queries
from hierarchy_atomic_training import subset_rows
from hierarchy_query_pool import observation_fingerprint, pool_feedback, query_keys


@dataclass
class Observation:
    centers: torch.Tensor
    roles: torch.Tensor
    version: int = 0


def example(count=256, *, version=0):
    obs = Observation(
        torch.tensor([[0.25, 0.25], [0.75, 0.75]], dtype=torch.float64),
        torch.tensor([0, 1]),
        version,
    )
    index = torch.tensor([[i % 2, -1, 0, i % 25, 0] for i in range(count)])
    points = torch.linspace(0.1, 0.9, count * 2, dtype=torch.float64).reshape(count, 2)
    gains = torch.linspace(-0.005, 0.005, count, dtype=torch.float64)
    return AtomicTransition(
        obs,
        Queries(index, points),
        gains,
        torch.ones(count, dtype=torch.bool),
        gains > 1e-6,
        points.clone(),
        -1,
        0.0,
        dict(benchmark="training", state_sha256="same-floor", before=1.25),
    )


def tables_for(examples, *, offset=0.0):
    tables = {}
    for t in examples:
        keys = query_keys(vars(t.observation), t.queries.index, t.queries.point)
        tables[id(t.observation)] = t.observation, {
            key: np.array([point[0] * 0.001 + offset, 0.0, 0.0])
            for key, point in zip(keys, t.queries.point.numpy())
        }
    return tables


def fragment(t, selected, version):
    return replace(
        t,
        observation=replace(t.observation, version=version),
        queries=t.queries.subset(selected),
        gains=t.gains[selected],
        legal=t.legal[selected],
        improved=t.improved[selected],
        applied=t.applied[selected],
    )


def test_contiguous_fragmentation_preserves_rows_and_balanced_sampling():
    full = example()
    pieces = [fragment(full, slice(0, 79), 1), fragment(full, slice(79, None), 2)]
    original_point = full.queries.point.clone()
    a, _, _ = pool_feedback([full], tables_for([full]))
    b, _, lineage = pool_feedback(pieces, tables_for(pieces))
    assert len(a) == len(b) == 1
    for key in ("gains", "legal", "improved", "applied"):
        torch.testing.assert_close(getattr(a[0], key), getattr(b[0], key), rtol=0, atol=0)
    torch.testing.assert_close(a[0].queries.index, b[0].queries.index, rtol=0, atol=0)
    torch.testing.assert_close(a[0].queries.point, b[0].queries.point, rtol=0, atol=0)
    for seed in (0, 1, 9):
        torch.testing.assert_close(
            subset_rows(a[0], np.random.default_rng(seed)),
            subset_rows(b[0], np.random.default_rng(seed)),
            rtol=0,
            atol=0,
        )
    assert lineage[0]["record_indices"] == [0, 1]
    assert lineage[0]["record_rows"] == [79, 177]
    assert b[0].action == -1 and b[0].reward == 0
    assert b[0].observation is not pieces[0].observation
    torch.testing.assert_close(full.queries.point, original_point, rtol=0, atol=0)


def test_empty_fragment_keeps_all_rows_and_empty_only_states():
    full = example(2)
    empty = fragment(full, slice(0, 0), 1)
    pooled, _, lineage = pool_feedback([empty, full], tables_for([empty, full]))
    assert len(pooled) == 1 and len(pooled[0].gains) == 2
    assert lineage[0]["record_rows"] == [0, 2]
    pooled, _, _ = pool_feedback([empty], tables_for([empty]))
    assert len(pooled) == 1 and len(pooled[0].gains) == 0


@pytest.mark.parametrize("change", ["roles", "centers", "before", "positions", "design"])
def test_different_floor_or_hierarchy_context_never_pools(change):
    a, b = example(2), example(2, version=2)
    if change == "roles":
        b.observation.roles = torch.tensor([1, 0])
    elif change == "centers":
        b.observation.centers = b.observation.centers + 0.01
    elif change == "before":
        b.details = dict(b.details, before=1.26)
    elif change == "positions":
        b.details = dict(b.details, state_sha256="another-floor")
    else:
        b.details = dict(b.details, benchmark="another-training-design")
    pooled, _, _ = pool_feedback([a, b], tables_for([a, b]))
    assert len(pooled) == 2


def test_incompatible_targets_split_without_averaging_or_losing_rows():
    a, b = example(2), example(2, version=1)
    b.gains = b.gains + 1e-4
    pooled, tables, lineage = pool_feedback([a, b], tables_for([a, b]))
    assert len(pooled) == len(tables) == len(lineage) == 2
    torch.testing.assert_close(pooled[0].gains, a.gains, rtol=0, atol=0)
    torch.testing.assert_close(pooled[1].gains, b.gains, rtol=0, atol=0)
    assert len({t.details["state_id"] for t in pooled}) == 2


def test_incompatible_pressure_features_split_and_keep_both_tables():
    a, b = example(2), example(2, version=1)
    tables = tables_for([a])
    tables.update(tables_for([b], offset=0.01))
    pooled, pooled_tables, _ = pool_feedback([a, b], tables)
    assert len(pooled) == len(pooled_tables) == 2
    for original, grouped in zip((a, b), pooled):
        old = tables[id(original.observation)][1]
        new = pooled_tables[id(grouped.observation)][1]
        for key in old:
            np.testing.assert_array_equal(old[key], new[key])


def test_pressure_roundoff_pools_only_when_actual_float32_features_are_equal():
    a, b = example(2), example(2, version=1)
    tables = tables_for([a])
    tables.update(tables_for([b], offset=1e-18))
    pooled, _, _ = pool_feedback([a, b], tables)
    assert len(pooled) == 1 and len(pooled[0].gains) == 4


@pytest.mark.parametrize("bad", ["gains", "points", "pressure", "baseline", "missing"])
def test_invalid_or_incomplete_feedback_is_rejected(bad):
    t = example(2)
    tables = tables_for([t])
    if bad == "gains":
        t.gains[0] = float("nan")
    elif bad == "points":
        t.queries.point[0, 0] = float("nan")
    elif bad == "pressure":
        next(iter(tables[id(t.observation)][1].values()))[0] = float("inf")
    elif bad == "baseline":
        t.details["before"] = 0.0
    else:
        tables[id(t.observation)][1].clear()
    with pytest.raises(ValueError):
        pool_feedback([t], tables)


def test_transaction_version_is_the_only_ignored_observation_field():
    a, b = example(2), example(2, version=4)
    assert observation_fingerprint(vars(a.observation)) == observation_fingerprint(
        vars(b.observation)
    )
    b.observation.roles = torch.tensor([1, 1])
    assert observation_fingerprint(vars(a.observation)) != observation_fingerprint(
        vars(b.observation)
    )
