"""Endpoint features preserve source state and account for complete incident nets."""

from copy import copy
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "test/diagnostic")]
import hierarchy_endpoint
from hierarchy_endpoint import EndpointPressure
from placer.routing.apply import (
    _apply_macro_routing_subset,
    _apply_net_routing_struct,
    _build_cong_cache,
    _build_net_routing_struct,
)
from placer.scoring.incremental import IncrementalScorer


def fixture():
    positions = np.array([[5.0, 5.0], [25.0, 5.0], [25.0, 25.0], [5.0, 25.0], [15.0, 15.0]])
    pins = np.array([0, 1, 0, 1, 2, 0, 1, 2, 3, 5])
    starts = np.array([0, 2, 5])
    lengths = np.array([2, 3, 5])
    cache = dict(
        ref_idx=pins,
        ref_inv=pins,
        unique_ref=np.arange(6),
        x_off=np.array([1.0, -1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
        y_off=np.zeros(10),
        net_starts=starts,
        net_lengths=lengths,
        net_weights=np.array([1.0, 2.0, 3.0]),
        n_pins=10,
        n_nets=3,
        pin_to_net=np.repeat(np.arange(3), lengths),
    )
    modules = [SimpleNamespace(get_width=lambda: 4.0, get_height=lambda: 4.0) for _ in range(6)]
    plc = SimpleNamespace(
        _global_pos_cache=np.vstack([positions, [35.0, 35.0]]),
        _last_pos_cache=positions.copy(),
        _wl_vec_cache=cache,
        width=40.0,
        height=40.0,
        grid_row=4,
        grid_col=4,
        hard_macro_indices=[0],
        modules_w_pins=modules,
        vrouting_alloc=2.0,
        hrouting_alloc=3.0,
    )
    _build_cong_cache(plc)
    scorer = IncrementalScorer.__new__(IncrementalScorer)
    scorer.plc, scorer.wl_cache = plc, cache
    scorer.hard_indices, scorer.soft_indices, scorer.n_hard = [0], [1, 2, 3, 4], 1
    for key in (
        "net_starts",
        "net_lengths",
        "net_weights",
        "ref_inv",
        "unique_ref",
        "x_off",
        "y_off",
    ):
        setattr(scorer, key, cache[key])
    scorer.wl_normalizer = 240.0
    scorer.grid_row = scorer.grid_col = scorer.dens_grid_row = scorer.dens_grid_col = 4
    scorer.dens_grid_w = scorer.dens_grid_h = 10.0
    scorer.dens_grid_area = 100.0
    scorer._dens_half = {i: (2.0, 2.0) for i in range(5)}
    scorer._dens_empty_idx, scorer._dens_empty_area = np.array([], int), np.array([])
    scorer._module_to_hard_slot, scorer._touched_cache_many = {0: 0}, {}
    scorer._build_macro_to_nets()
    scorer._swap_tail_baseline_cache = None
    scorer.smooth_range = 1
    scorer.grid_h_routes, scorer.grid_v_routes = 7.0, 11.0
    scorer.H_smoothed = np.arange(16).reshape(4, 4).astype(float)
    scorer.V_smoothed = np.arange(16)[::-1].reshape(4, 4).astype(float)
    scorer.H_macro_flat, scorer.V_macro_flat = np.zeros(16), np.zeros(16)
    scorer.grid_occupied = np.arange(16).astype(float) + 1
    return scorer, positions


def full_components(scorer, positions, view):
    plc = copy(scorer.plc)
    plc._global_pos_cache = scorer.plc._global_pos_cache.copy()
    plc._global_pos_cache[: len(positions)] = positions
    plc._cong_cache = dict(plc._cong_cache)
    cache = scorer.wl_cache
    pins = plc._global_pos_cache[cache["ref_idx"]] + np.column_stack(
        [cache["x_off"], cache["y_off"]]
    )
    wl = (
        sum(
            np.ptp(pins[start : start + length], axis=0).sum() * weight
            for start, length, weight in zip(
                cache["net_starts"], cache["net_lengths"], cache["net_weights"]
            )
        )
        / scorer.wl_normalizer
    )
    h, v = np.zeros(16), np.zeros(16)
    _apply_net_routing_struct(plc, _build_net_routing_struct(plc, np.arange(3)), 1.0, h, v)
    congestion = h @ view["route_h"] + v @ view["route_v"]
    h.fill(0)
    v.fill(0)
    _apply_macro_routing_subset(plc, np.array([0]), 1.0, v, h)
    congestion += h @ view["h"] + v @ view["v"]
    density = 0.0
    for x, y in positions:
        for row in range(4):
            for col in range(4):
                dx = max(0.0, min(x + 2, (col + 1) * 10) - max(x - 2, col * 10))
                dy = max(0.0, min(y + 2, (row + 1) * 10) - max(y - 2, row * 10))
                density += dx * dy * view["density"][row * 4 + col]
    return np.array([wl, density, congestion])


@pytest.mark.parametrize(
    "indices,targets",
    [
        ([0], [[15.0, 15.0]]),
        ([1, 2], [[27.0, 8.0], [27.0, 28.0]]),
        ([0, 3], [[5.0, 25.0], [5.0, 5.0]]),
        ([4], [[35.0, 35.0]]),
    ],
)
def test_endpoint_components_match_full_floor_difference_without_source_writes(indices, targets):
    scorer, positions = fixture()
    original_cache = scorer.plc._global_pos_cache.copy()
    original_last = scorer.plc._last_pos_cache.copy()
    feature = EndpointPressure(scorer, positions)
    changed = positions.copy()
    changed[indices] = targets
    expected = full_components(scorer, positions, feature.view) - full_components(
        scorer, changed, feature.view
    )
    actual = feature(np.array(indices), np.array(targets))
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(feature(np.array(indices), positions[indices]), np.zeros(3))
    np.testing.assert_array_equal(feature(np.array(indices), np.array(targets)), actual)
    np.testing.assert_array_equal(scorer.plc._global_pos_cache, original_cache)
    np.testing.assert_array_equal(scorer.plc._last_pos_cache, original_last)
    np.testing.assert_array_equal(feature.positions, positions)
    np.testing.assert_array_equal(feature.scorer.plc._global_pos_cache, original_cache)
    assert scorer._touched_cache_many == {} and scorer._swap_tail_baseline_cache is None
    assert "hard_indices_arr" not in scorer.plc._cong_cache


@pytest.mark.parametrize(
    "indices,targets",
    [
        ([0, 0], [[5.0, 5.0], [5.0, 5.0]]),
        ([5], [[5.0, 5.0]]),
        ([-1], [[5.0, 5.0]]),
        ([0.5], [[5.0, 5.0]]),
        ([0], [[float("nan"), 5.0]]),
        ([0], [[0.123456789, 5.0]]),
        ([0], [5.0, 5.0]),
    ],
)
def test_endpoint_rejects_invalid_indices_or_api_targets(indices, targets):
    scorer, positions = fixture()
    feature = EndpointPressure(scorer, positions)
    with pytest.raises(ValueError):
        feature(indices, targets)
    np.testing.assert_array_equal(feature.positions, positions)


def test_endpoint_restores_private_positions_after_a_failed_calculation(monkeypatch):
    scorer, positions = fixture()
    feature = EndpointPressure(scorer, positions)
    feature(np.array([0]), positions[[0]])

    def fail(*args):
        raise RuntimeError("injected pressure failure")

    monkeypatch.setattr(hierarchy_endpoint, "_unit_pressure", fail)
    with pytest.raises(RuntimeError, match="injected"):
        feature(np.array([0]), np.array([[15.0, 15.0]]))
    np.testing.assert_array_equal(feature.positions, positions)
    np.testing.assert_array_equal(
        feature.scorer.plc._global_pos_cache, scorer.plc._global_pos_cache
    )


def test_endpoint_rejects_a_scorer_from_another_floor_snapshot():
    scorer, positions = fixture()
    positions[0] += 1
    with pytest.raises(ValueError, match="baseline"):
        EndpointPressure(scorer, positions)
