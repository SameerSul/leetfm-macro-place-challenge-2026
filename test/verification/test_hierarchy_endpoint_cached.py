"""Exact cached pin reuse against scalar and both existing device implementations."""

from itertools import permutations

import numpy as np
import pytest
import torch

import test_hierarchy_endpoint_batched as existing
from hierarchy_endpoint import EndpointPressure
from hierarchy_endpoint_batched import BatchedEndpointPressure
from hierarchy_endpoint_cached import CachedEndpointPressure, _three
from utils import constants as const


@pytest.mark.parametrize("budget", [3, 16, 262144])
def test_cached_features_preserve_complete_pins_ports_and_repeated_queries(budget, monkeypatch):
    torch.set_num_threads(1)
    monkeypatch.setattr(const, "HIER_RL_ENDPOINT_PIN_PAIRS", budget)
    scorer, positions = existing.fixture()
    existing.high_fanout(scorer)
    units = [np.array(u) for u in [[0], [1, 2], [3], [4]]]
    before = scorer.plc._global_pos_cache.copy()
    engine = CachedEndpointPressure(scorer, positions, units)
    arrays = [value.copy() for value in engine.cache_args if isinstance(value, np.ndarray)]
    rng = np.random.default_rng(331)
    index = np.column_stack(
        [np.arange(400) % 4, np.full(400, -1), np.zeros((400, 3), dtype=int)]
    ).astype(np.int64)
    index[::3, 1] = (index[::3, 0] + 1) % 4
    index[::3, 3] = -1
    points = rng.uniform(-0.1, 1.1, (len(index), 2))
    scalar = EndpointPressure(scorer, positions)
    expected = np.array(
        [scalar(*existing.targets(positions, units, row, p)) for row, p in zip(index, points)]
    )
    actual = engine(index, points)
    np.testing.assert_allclose(actual.numpy(), expected, rtol=0, atol=1e-11)
    torch.testing.assert_close(engine(index, points), actual, rtol=0, atol=0)
    for device in existing.DEVICES:
        reference = BatchedEndpointPressure(scorer, positions, units, device=device)
        query_points = torch.tensor(points, dtype=torch.float64, device=device)
        np.testing.assert_allclose(
            actual.numpy(), reference(index, query_points).cpu().numpy(), rtol=0, atol=1e-11
        )
        torch.testing.assert_close(engine(index, query_points), actual, rtol=0, atol=0)
    for before_array, after_array in zip(
        arrays, [v for v in engine.cache_args if isinstance(v, np.ndarray)]
    ):
        np.testing.assert_array_equal(before_array, after_array)
    np.testing.assert_array_equal(scorer.plc._global_pos_cache, before)
    assert engine.stats["cached_net_rows"] > 0
    assert engine.stats["max_pin_pairs"] <= budget
    assert engine.stats["max_macro_rows"] <= budget
    assert engine(np.empty((0, 5), int), np.empty((0, 2))).shape == (0, 3)


def test_compiled_three_pin_rule_covers_all_distinct_small_grid_cells():
    scorer, positions = existing.fixture()
    reference = BatchedEndpointPressure(scorer, positions, [np.array([0])])
    assert reference.nr == reference.nc == 4
    rng = np.random.default_rng(423)
    h, v = rng.uniform(0, 1, (2, 4, 4))
    hp = np.pad(h.cumsum(1), ((0, 0), (1, 0)))
    vp = np.pad(v.cumsum(0), ((1, 0), (0, 0)))
    reference.hp = torch.from_numpy(hp)
    reference.vp = torch.from_numpy(vp)
    cells = np.array(list(permutations(range(16), 3)), dtype=np.int64)
    expected = reference._three(torch.from_numpy(cells)).numpy()
    actual = np.array([_three(a, b, c, 4, 4, hp, vp) for a, b, c in cells])
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-15)


def test_cached_updates_keep_api_half_ulp_rounding_for_complete_bundles():
    scorer, positions = existing.fixture()
    rng = np.random.default_rng(519)
    positions[:] = rng.uniform(3, 36, positions.shape).astype(np.float32).astype(float)
    scorer.plc._global_pos_cache[:5] = positions
    units = [np.array(u) for u in [[0], [1, 2], [3], [4]]]
    engine = CachedEndpointPressure(scorer, positions, units)
    reference = BatchedEndpointPressure(scorer, positions, units)
    middle = rng.uniform(5, 30, (128, 2)).astype(np.float32)
    points = (middle.astype(float) + np.spacing(middle).astype(float) / 2) / 40
    index = np.tile([1, -1, 0, 0, 0], (len(points), 1))
    np.testing.assert_allclose(engine(index, points), reference(index, points), rtol=0, atol=1e-11)


@pytest.mark.parametrize(
    "name",
    [
        "test_pin_updates_follow_native_add_subtract_order_before_api_rounding",
        "test_blockage_cell_boundaries_keep_float64_on_noninteger_grids",
        "test_invalid_budget_units_and_queries_are_rejected",
    ],
)
def test_existing_boundary_and_input_guards_are_retained(name, monkeypatch):
    monkeypatch.setattr(existing, "BatchedEndpointPressure", CachedEndpointPressure)
    if name.endswith("are_rejected"):
        getattr(existing, name)(monkeypatch)
    else:
        getattr(existing, name)("cpu")


def test_cpu_prototype_rejects_unsupported_device():
    scorer, positions = existing.fixture()
    with pytest.raises(ValueError, match="CPU"):
        CachedEndpointPressure(scorer, positions, [np.array([0])], device="cuda:0")
