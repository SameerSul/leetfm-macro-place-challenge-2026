"""Changing-tail density matches independent rectangle rebuilds at API precision."""

import numpy as np
import pytest
import torch

import hierarchy_exact_density_pressure as implementation
from hierarchy_endpoint_cached import CachedEndpointPressure
from hierarchy_exact_density_pressure import ExactDensityEndpointPressure
from placer.routing.apply import _build_cong_cache
from test_hierarchy_endpoint_batched import DEVICES, fixture, targets
from utils import constants as const


def occupancy(scorer, positions):
    rows, columns = scorer.dens_grid_row, scorer.dens_grid_col
    result = np.zeros(rows * columns)
    for macro, (x, y) in enumerate(positions):
        hx, hy = scorer._dens_half[macro]
        for row in range(rows):
            for col in range(columns):
                dx = max(
                    0,
                    min(x + hx, (col + 1) * scorer.dens_grid_w)
                    - max(x - hx, col * scorer.dens_grid_w),
                )
                dy = max(
                    0,
                    min(y + hy, (row + 1) * scorer.dens_grid_h)
                    - max(y - hy, row * scorer.dens_grid_h),
                )
                result[row * columns + col] += dx * dy
    return result


def density(scorer, values):
    nonzero = sorted(float(x) for x in values if x != 0)
    if not nonzero:
        return 0.0
    if len(values) < 10:
        return 0.5 * sum(nonzero) / len(nonzero) / scorer.dens_grid_area
    count = len(values) // 10
    return 0.5 * sum(nonzero[-count:]) / scorer.dens_grid_area / count


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("budget", [3, 262144])
def test_exact_density_matches_full_rebuild_and_preserves_other_features(
    device, budget, monkeypatch
):
    torch.set_num_threads(1)
    monkeypatch.setattr(const, "HIER_RL_ENDPOINT_PIN_PAIRS", budget)
    scorer, positions = fixture()
    scorer.grid_occupied = occupancy(scorer, positions)
    units = [np.array(u) for u in [[0], [1, 2], [3], [4]]]
    original = scorer.grid_occupied.copy()
    cache, last = scorer.plc._global_pos_cache.copy(), scorer.plc._last_pos_cache.copy()
    engine = ExactDensityEndpointPressure(scorer, positions, units)
    reference = CachedEndpointPressure(scorer, positions, units)
    rng = np.random.default_rng(907)
    index = np.tile([0, -1, 0, 0, 0], (80, 1))
    index[:, 0] = np.arange(len(index)) % len(units)
    index[::3, 1] = (index[::3, 0] + 1) % len(units)
    points = rng.uniform(-0.1, 1.1, (len(index), 2))
    midpoint = rng.uniform(5, 30, (16, 2)).astype(np.float32)
    points[:16] = (midpoint.astype(float) + np.spacing(midpoint).astype(float) / 2) / 40
    actual = engine(index, torch.tensor(points, dtype=torch.float64, device=device))
    old = reference(index, points)
    torch.testing.assert_close(actual[:, [0, 2]], old[:, [0, 2]], rtol=0, atol=0)
    expected = []
    for query, point in zip(index, points):
        indices, moved = targets(positions, units, query, point)
        changed = positions.copy()
        changed[indices] = moved
        expected.append(
            0.5 * (density(scorer, original) - density(scorer, occupancy(scorer, changed)))
        )
    np.testing.assert_allclose(actual[:, 1].numpy(), expected, rtol=0, atol=1e-12)
    assert np.any(np.abs(actual[:, 1].numpy() - old[:, 1].numpy()) > 1e-6)
    torch.testing.assert_close(engine(index, points), actual, rtol=0, atol=0)
    np.testing.assert_array_equal(scorer.grid_occupied, original)
    np.testing.assert_array_equal(scorer.plc._global_pos_cache, cache)
    np.testing.assert_array_equal(scorer.plc._last_pos_cache, last)
    assert scorer._swap_tail_baseline_cache is None and scorer._touched_cache_many == {}
    assert engine.stats["density_scratch_bytes"] == 40 * len(original)
    assert engine.stats["max_pin_pairs"] <= budget
    assert engine(np.empty((0, 5), int), np.empty((0, 2))).shape == (0, 3)


@pytest.mark.parametrize("grid", [(1, 1), (2, 2), (2, 3)])
def test_small_grid_nonzero_denominator_and_empty_density(grid):
    scorer, positions = fixture()
    scorer.dens_grid_row, scorer.dens_grid_col = grid
    scorer.dens_grid_w, scorer.dens_grid_h = 40 / grid[1], 40 / grid[0]
    scorer.dens_grid_area = scorer.dens_grid_w * scorer.dens_grid_h
    scorer.grid_row, scorer.grid_col = scorer.plc.grid_row, scorer.plc.grid_col = grid
    scorer.H_smoothed = np.zeros(grid)
    scorer.V_smoothed = np.zeros(grid)
    scorer.H_macro_flat = np.zeros(grid[0] * grid[1])
    scorer.V_macro_flat = np.zeros(grid[0] * grid[1])
    del scorer.plc._cong_cache
    _build_cong_cache(scorer.plc)
    scorer.grid_occupied = occupancy(scorer, positions)
    units = [np.array([i]) for i in range(len(positions))]
    engine = ExactDensityEndpointPressure(scorer, positions, units)
    index = np.tile([4, -1, 0, 0, 0], (3, 1))
    points = np.array([[0.125, 0.125], [0.99, 0.99], [-1, -1]])
    actual = engine(index, points)[:, 1].numpy()
    for i, point in enumerate(points):
        changed = positions.copy()
        changed[4] = (point * 40).astype(np.float32).astype(float)
        expected = 0.5 * (
            density(scorer, scorer.grid_occupied) - density(scorer, occupancy(scorer, changed))
        )
        assert abs(actual[i] - expected) < 1e-12


def test_failure_never_changes_source_and_next_call_recovers(monkeypatch):
    scorer, positions = fixture()
    scorer.grid_occupied = occupancy(scorer, positions)
    engine = ExactDensityEndpointPressure(scorer, positions, [np.array([0])])
    original = scorer.grid_occupied.copy()
    index, points = np.array([[0, -1, 0, 0, 0]]), np.array([[0.5, 0.5]])
    expected = engine(index, points)
    kernel = implementation._group_density_cost_jit

    def fail(*args):
        raise RuntimeError("injected density failure")

    monkeypatch.setattr(implementation, "_group_density_cost_jit", fail)
    with pytest.raises(RuntimeError, match="injected"):
        engine(index, points)
    np.testing.assert_array_equal(scorer.grid_occupied, original)
    monkeypatch.setattr(implementation, "_group_density_cost_jit", kernel)
    torch.testing.assert_close(engine(index, points), expected, rtol=0, atol=0)


def test_original_query_guards_are_preserved():
    scorer, positions = fixture()
    engine = ExactDensityEndpointPressure(scorer, positions, [np.array([0])])
    for index, point in [
        ([0, 0, 0, -1, 0], [0.5, 0.5]),
        ([1, -1, 0, 0, 0], [0.5, 0.5]),
        ([0, -1, 0, 0, 0], [np.nan, 0.5]),
    ]:
        with pytest.raises(ValueError):
            engine(np.array([index]), np.array([point]))
