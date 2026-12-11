"""The offline prefilter must match the API's float32 hard boxes."""

from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "test/diagnostic"), str(ROOT / "test/verification")]

from hierarchy_atomic import AtomicEpisode, Queries
from hierarchy_geometry_mask import hard_geometry_mask, selection_geometry_mask
from placer.shared.geometry import hard_api_legal


def fixture(units=None):
    positions = np.array([[2, 2], [5, 2], [8, 2], [2, 6], [5, 6], [8, 6]], dtype=float)
    sizes = torch.tensor([[2, 2], [1, 2], [2, 1], [1, 1], [3, 1], [1, 1]]).float()
    units = [[0], [1], [2], [3], [4], [5]] if units is None else units
    env = SimpleNamespace(
        positions=positions,
        n=4,
        benchmark=SimpleNamespace(canvas_width=11.0, canvas_height=10.0, macro_sizes=sizes),
    )
    obs = SimpleNamespace(
        local=SimpleNamespace(
            units=[torch.tensor(unit) for unit in units], unit_group=torch.zeros(len(units))
        )
    )
    assert hard_api_legal(positions[: env.n], sizes[: env.n], (11, 10))
    return env, obs


def reference(env, obs, index, points):
    result = []
    for row, point in zip(index, points):
        proposal = AtomicEpisode.proposal(env, obs, row, point)
        trial = env.positions.copy()
        trial[proposal.candidate.indices] = proposal.candidate.targets
        result.append(hard_api_legal(trial[: env.n], env.benchmark.macro_sizes[: env.n], (11, 10)))
    return np.array(result, dtype=bool)


@pytest.mark.parametrize("units", [None, [[0, 1], [2], [3], [4, 5]], [[1], [2], [4, 5]]])
def test_relocations_and_swaps_match_actual_proposals(units):
    env, obs = fixture(units)
    rng = np.random.default_rng(17)
    count, n = 192, len(obs.local.units)
    source = rng.integers(n, size=count)
    partner = rng.integers(-1, n, size=count)
    partner[partner == source] = -1
    index = np.column_stack([source, partner, np.zeros((count, 3), dtype=int)])
    points = rng.uniform(-0.1, 1.1, (count, 2))
    initial = env.positions.copy()
    actual = hard_geometry_mask(env, obs, Queries(torch.from_numpy(index)), points)
    np.testing.assert_array_equal(actual, reference(env, obs, index, points))
    reverse = hard_geometry_mask(
        env, obs, Queries(torch.from_numpy(index[::-1].copy())), points[::-1].copy()
    )
    np.testing.assert_array_equal(actual, reverse[::-1])
    np.testing.assert_array_equal(env.positions, initial)


def test_float32_contact_and_canvas_boundaries():
    env, obs = fixture()
    values = []
    for edge in [1.0, 3.5, 6.5, 10.0]:
        center = np.float32(edge)
        for _ in range(16):
            center = np.nextafter(center, np.float32(-np.inf))
            values.append(float(center))
        center = np.float32(edge)
        for _ in range(16):
            center = np.nextafter(center, np.float32(np.inf))
            values.append(float(center))
    index = np.tile([0, -1, 0, 0, 0], (len(values), 1))
    points = np.column_stack([np.array(values) / 11, np.full(len(values), 0.2)])
    actual = hard_geometry_mask(env, obs, Queries(torch.from_numpy(index)), points)
    np.testing.assert_array_equal(actual, reference(env, obs, index, points))


def test_soft_queries_leave_hard_geometry_to_the_unchanged_source():
    env, obs = fixture([[4], [5]])
    queries = Queries(torch.tensor([[0, -1, 0, 0, 0], [0, 1, 0, -1, 0]]))
    assert hard_geometry_mask(env, obs, queries, [[-2, 5], [0, 0]]).all()


def test_selection_preserves_a_local_target_with_a_legal_repair():
    env, obs = fixture()
    queries = Queries(torch.tensor([[0, -1, 0, 0, 0], [0, -1, 1, 0, 0], [0, -1, 1, 0, 1]]))
    points = np.tile([5 / 11, 0.2], (3, 1))
    assert not hard_geometry_mask(env, obs, queries, points).any()
    np.testing.assert_array_equal(selection_geometry_mask(env, obs, queries, points), [1, 0, 0])
    np.testing.assert_array_equal(
        reference(env, obs, queries.index[:1].numpy(), [[3.5 / 11, 0.2]]), [1]
    )


def test_empty_and_invalid_queries():
    env, obs = fixture()
    assert (
        hard_geometry_mask(
            env, obs, Queries(torch.empty((0, 5), dtype=torch.long)), np.empty((0, 2))
        ).size
        == 0
    )
    for index, points in [([[6, -1, 0, 0, 0]], [[0, 0]]), ([[0, 0, 0, 0, 0]], [[0, 0]])]:
        with pytest.raises(ValueError):
            hard_geometry_mask(env, obs, Queries(torch.tensor(index)), points)
    with pytest.raises(ValueError):
        hard_geometry_mask(env, obs, Queries(torch.tensor([[0, -1, 0, 0, 0]])), [[np.nan, 0]])
