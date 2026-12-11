"""Batched endpoint projection preserves native routing, API rounding and memory bounds."""

from itertools import permutations
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "test/diagnostic"), str(ROOT / "test/verification")]
from hierarchy_endpoint import EndpointPressure
from hierarchy_endpoint_batched import BatchedEndpointPressure, GridIntegral
from placer.routing.apply import _apply_3pin_routing_vec, _apply_macro_routing, _build_cong_cache
from test_hierarchy_endpoint import fixture
from utils import constants as const

DEVICES = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])


@pytest.fixture(scope="module", autouse=True)
def deterministic():
    previous, threads = torch.are_deterministic_algorithms_enabled(), torch.get_num_threads()
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    yield
    torch.use_deterministic_algorithms(previous)
    torch.set_num_threads(threads)


def high_fanout(scorer):
    cache = dict(scorer.wl_cache)
    pins = np.r_[cache["ref_idx"][:5], np.tile([0, 1, 2, 3, 5], 17)]
    rng = np.random.default_rng(23)
    cache.update(
        ref_idx=pins,
        ref_inv=pins,
        net_lengths=np.array([2, 3, 85]),
        pin_to_net=np.repeat(np.arange(3), [2, 3, 85]),
        n_pins=len(pins),
        x_off=rng.uniform(-2, 2, len(pins)),
        y_off=rng.uniform(-2, 2, len(pins)),
    )
    scorer.wl_cache = scorer.plc._wl_vec_cache = cache
    for name in (
        "net_starts",
        "net_lengths",
        "net_weights",
        "ref_inv",
        "unique_ref",
        "x_off",
        "y_off",
    ):
        setattr(scorer, name, cache[name])
    del scorer.plc._cong_cache
    _build_cong_cache(scorer.plc)
    scorer._build_macro_to_nets()


def targets(positions, units, row, point):
    first = units[row[0]]
    a = positions[first].mean(0)
    if row[1] >= 0:
        second = units[row[1]]
        b = positions[second].mean(0)
        indices = np.r_[first, second]
        moved = np.vstack([positions[first] + b - a, positions[second] + a - b])
    else:
        indices = first
        moved = positions[first] + point * 40 - a
    order = np.argsort(indices, kind="stable")
    return indices[order], moved.astype(np.float32).astype(np.float64)[order]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("budget", [3, 16, 262144])
def test_features_match_complete_incident_cpu_reference_and_bound_every_pin_tile(
    device, budget, monkeypatch
):
    monkeypatch.setattr(const, "HIER_RL_ENDPOINT_PIN_PAIRS", budget)
    scorer, positions = fixture()
    high_fanout(scorer)
    units = [np.array(u) for u in [[0], [1, 2], [3], [4]]]
    before = scorer.plc._global_pos_cache.copy()
    engine = BatchedEndpointPressure(scorer, positions, units, device=device)
    reference = EndpointPressure(scorer, positions)
    rng = np.random.default_rng(31)
    index = np.column_stack(
        [np.arange(40) % 4, np.full(40, -1), np.zeros(40), np.zeros(40), np.zeros(40)]
    ).astype(int)
    index[::3, 1] = (index[::3, 0] + 1) % 4
    index[::3, 3] = -1
    points = rng.uniform(-0.1, 1.1, (40, 2))
    expected = np.array(
        [reference(*targets(positions, units, row, point)) for row, point in zip(index, points)]
    )
    actual = engine(
        torch.from_numpy(index), torch.tensor(points, dtype=torch.float64, device=device)
    )
    np.testing.assert_allclose(actual.cpu().numpy(), expected, rtol=0, atol=1e-11)
    torch.testing.assert_close(engine(index, points), actual, rtol=0, atol=0)
    assert engine.stats["max_pin_pairs"] <= budget and engine.stats["max_macro_rows"] <= budget
    if budget < 85:
        assert engine.stats["long_net_rows"] > 0
    np.testing.assert_array_equal(scorer.plc._global_pos_cache, before)
    assert scorer._touched_cache_many == {} and scorer._swap_tail_baseline_cache is None
    assert "hard_indices_arr" not in scorer.plc._cong_cache
    assert engine(np.empty((0, 5), int), np.empty((0, 2))).shape == (0, 3)


@pytest.mark.parametrize("device", DEVICES)
def test_three_pin_projection_covers_every_distinct_small_grid_configuration(device):
    scorer, positions = fixture()
    engine = BatchedEndpointPressure(
        scorer, positions, [np.array([i]) for i in range(5)], device=device
    )
    rng = np.random.default_rng(53)
    h, v = rng.uniform(0, 1, (2, 4, 4))
    engine.hp = torch.tensor(np.pad(h.cumsum(1), ((0, 0), (1, 0))), device=device)
    engine.vp = torch.tensor(np.pad(v.cumsum(0), ((1, 0), (0, 0))), device=device)
    cells = np.array(list(permutations(range(16), 3)))
    expected = []
    for a, b, c in cells:
        hr, vr = np.zeros(16), np.zeros(16)
        _apply_3pin_routing_vec(
            hr, vr, np.array([a]), np.array([b]), np.array([c]), np.ones(1), 4, 4
        )
        expected.append(hr @ h.ravel() + vr @ v.ravel())
    actual = engine._three(torch.tensor(cells, device=device)).cpu().numpy()
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize("device", DEVICES)
def test_grid_integral_handles_partial_edge_and_outside_rectangles(device):
    field = np.arange(12).reshape(3, 4).astype(float) + 1
    integral = GridIntegral(field, [2.0, 3.0], device)
    rng = np.random.default_rng(71)
    rectangles = rng.uniform([-2, -3], [10, 12], (120, 2, 2))
    lower, upper = rectangles.min(1), rectangles.max(1)
    expected = []
    for lo, hi in zip(lower, upper):
        total = 0.0
        for row in range(3):
            for col in range(4):
                total += (
                    max(0, min(hi[0], 2 * (col + 1)) - max(lo[0], 2 * col))
                    * max(0, min(hi[1], 3 * (row + 1)) - max(lo[1], 3 * row))
                    * field[row, col]
                )
        expected.append(total)
    actual = (
        integral(torch.tensor(lower, device=device), torch.tensor(upper, device=device))
        .cpu()
        .numpy()
    )
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize("device", DEVICES)
def test_pin_updates_follow_native_add_subtract_order_before_api_rounding(device):
    scorer, positions = fixture()
    rng = np.random.default_rng(97)
    positions[:] = rng.uniform(3, 36, positions.shape).astype(np.float32).astype(np.float64)
    scorer.plc._global_pos_cache[:5] = positions
    units = [np.array([0]), np.array([1, 2]), np.array([3]), np.array([4])]
    engine = BatchedEndpointPressure(scorer, positions, units, device=device)
    mid = rng.uniform(5, 30, (128, 2)).astype(np.float32)
    physical = mid.astype(float) + np.spacing(mid).astype(float) / 2
    points = physical / 40
    center = torch.tensor(points, device=device) * engine.canvas
    src = torch.ones((128, 1), dtype=torch.long, device=device)
    partner = torch.full_like(src, -1)
    pin = torch.arange(10, device=device)[None, :].expand(128, -1)
    actual = engine._pins(pin, src, partner, center[:, None, :], engine.centers[src]).cpu().numpy()
    expected = []
    for point in points:
        moved = scorer.plc._global_pos_cache.copy()
        moved[units[1]] = (
            (positions[units[1]] + point * 40 - positions[units[1]].mean(0))
            .astype(np.float32)
            .astype(float)
        )
        expected.append(
            moved[scorer.wl_cache["ref_idx"]] + np.column_stack([scorer.x_off, scorer.y_off])
        )
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("device", DEVICES)
def test_blockage_cell_boundaries_keep_float64_on_noninteger_grids(device):
    scorer, positions = fixture()
    engine = BatchedEndpointPressure(scorer, positions, [np.array([0])], device=device)
    engine.nr = engine.nc = 36
    engine.gw = engine.gh = 55.0 / 36
    rng = np.random.default_rng(101)
    h, v = rng.uniform(0, 1, (2, 36, 36))
    engine.block_h = GridIntegral(h, [engine.gw, engine.gh], device)
    engine.block_v = GridIntegral(v, [engine.gw, engine.gh], device)
    engine.block_half[0] = torch.tensor([3.8663, 1.5465], device=device)
    samples = rng.uniform(-5, 60, (128, 2)).astype(np.float32).astype(float)
    samples[0] = [36.59454345703125, 29.681076049804688]
    half = engine.block_half[0].cpu().numpy()
    expected = []
    for x, y in samples:
        hr, vr = np.zeros(1296), np.zeros(1296)
        _apply_macro_routing(
            vr,
            hr,
            np.array([x]),
            np.array([y]),
            half[:1],
            half[1:],
            engine.gw,
            engine.gh,
            36,
            36,
            engine.valloc,
            engine.halloc,
        )
        expected.append(hr @ h.ravel() + vr @ v.ravel())
    actual = (
        engine._macro_values(
            torch.tensor(samples, device=device), torch.zeros(128, dtype=torch.long, device=device)
        )[:, 1]
        .cpu()
        .numpy()
    )
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-10)


def test_invalid_budget_units_and_queries_are_rejected(monkeypatch):
    scorer, positions = fixture()
    monkeypatch.setattr(const, "HIER_RL_ENDPOINT_PIN_PAIRS", 2)
    with pytest.raises(ValueError, match="budget"):
        BatchedEndpointPressure(scorer, positions, [np.array([0])])
    monkeypatch.setattr(const, "HIER_RL_ENDPOINT_PIN_PAIRS", 16)
    with pytest.raises(ValueError, match="distinct"):
        BatchedEndpointPressure(scorer, positions, [np.array([0]), np.array([0])])
    with pytest.raises(ValueError, match="units"):
        BatchedEndpointPressure(scorer, positions, [np.array([0.5])])
    engine = BatchedEndpointPressure(scorer, positions, [np.array([0])])
    for row, point in [
        ([0, 0, 0, -1, 0], [0.5, 0.5]),
        ([1, -1, 0, 0, 0], [0.5, 0.5]),
        ([0, -1, 0, 0, 0], [np.nan, 0.5]),
    ]:
        with pytest.raises(ValueError):
            engine(np.array([row]), np.array([point]))
