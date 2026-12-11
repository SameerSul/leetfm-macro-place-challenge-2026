"""Stream the full query pool without changing learned selection or RNG state."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from test_hierarchy_atomic import fixture, checkpoint
from hierarchy_atomic import (
    AtomicPolicy,
    action_pool,
    choose_queries,
    query_boxes,
    refine_destinations,
    score_queries,
)
from hierarchy_stream import action_chunks, score_swap_queries, select_streamed
from utils import constants as const


def observation(seed, count=37):
    rng = np.random.default_rng(seed)
    group = rng.integers(0, 4, count) * 2
    centers = rng.uniform(0.1, 0.9, (count, 2))
    boxes = np.column_stack([rng.uniform(0, 0.3, (count, 2)), rng.uniform(0.7, 1, (count, 2))])
    if count:
        boxes[0, 0] = boxes[0, 2] + 0.1
    weights = rng.integers(0, 3, (4, 4)).astype(float)
    transfer = rng.random((count, 7)) > 0.5
    group_boxes = np.tile([0, 0, 1, 1], (7, 1))
    return SimpleNamespace(
        local=SimpleNamespace(units=list(range(count)), unit_group=torch.from_numpy(group)),
        unit_token=torch.from_numpy(group // 2),
        boxes=torch.tensor(boxes),
        centers=torch.tensor(centers),
        weights=torch.tensor(weights),
        transfer=torch.from_numpy(transfer),
        group_boxes=torch.tensor(group_boxes, dtype=torch.float64),
        canvas_boxes=torch.tensor(np.tile([0, 0, 1, 1], (count, 1)), dtype=torch.float64),
    )


class Prediction:
    def __init__(self, ties=False):
        self.ties, self.rows = ties, 0

    def __call__(self, obs, queries, encoded):
        index = queries.index
        self.rows += len(index)
        priority = ((index * torch.tensor([23, 7, 3, 11, 19])).sum(1) % 17 - 8).float()
        if self.ties:
            priority[:] = 0
        boxes = query_boxes(obs, index, "cpu")
        # Batch size affects the point deliberately, exposing incorrect replay chunk boundaries.
        fraction = ((index[:, 0] + index[:, 3]) % 7).double() / 8 + len(index) * 1e-9
        point = boxes[:, :2] + fraction[:, None] * (boxes[:, 2:] - boxes[:, :2])
        swap = index[:, 1] >= 0
        point[swap] = obs.centers[index[swap, 1]]
        return dict(priority=priority, point=point)


def reference(policy, obs, encoded):
    pool = action_pool(obs)
    values, points = score_queries(policy, obs, pool, encoded)
    pool, values, extra = refine_destinations(policy, obs, pool, values, encoded)
    if extra is not None:
        points = np.vstack([points, extra])
    return pool, values, points


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("limit", [1, 17, 8192])
def test_streamed_generation_preserves_every_ordered_row_and_bounds(monkeypatch, seed, limit):
    monkeypatch.setattr(const, "HIER_RL_FIX_QUERY_CHUNK", limit)
    obs = observation(seed)
    expected = action_pool(obs).index.numpy()
    pieces = list(action_chunks(obs))
    assert pieces and max(map(len, pieces)) <= limit
    np.testing.assert_array_equal(np.concatenate(pieces), expected)


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("ties", [False, True])
@pytest.mark.parametrize("tested_case", ["empty", "partial", "all"])
def test_streamed_selection_matches_indices_points_rng_and_tested_set(
    monkeypatch, seed, ties, tested_case
):
    monkeypatch.setattr(const, "HIER_RL_FIX_QUERY_CHUNK", 43)
    monkeypatch.setattr(const, "HIER_RL_FIX_PROPOSALS", 11)
    monkeypatch.setattr(const, "HIER_RL_FIX_EXPLORE", 6)
    obs = observation(seed)
    pool, values, points = reference(Prediction(ties), obs, None)
    tested = set()
    if tested_case != "empty":
        rows = pool.index if tested_case == "all" else pool.index[::7]
        tested = {tuple(row.tolist()) for row in rows}
    expected_tested = deepcopy(tested)
    expected_rng, actual_rng = np.random.default_rng(10 + seed), np.random.default_rng(10 + seed)
    ids = choose_queries(obs, pool, values, expected_rng, expected_tested)
    predictor = Prediction(ties)
    selected, targets, stats = select_streamed(predictor, obs, None, actual_rng, tested)
    torch.testing.assert_close(selected.index, pool.index[ids], rtol=0, atol=0)
    np.testing.assert_array_equal(targets, points[ids])
    assert stats["selected_ids"] == ids.tolist()
    assert (
        tested == expected_tested
        and actual_rng.bit_generator.state == expected_rng.bit_generator.state
    )
    assert stats["pool_rows"] == len(pool.index)
    assert (
        predictor.rows == stats["head_rows"] == stats["pool_rows"] + stats["coverage_rescore_rows"]
    )
    assert stats["max_chunk_rows"] <= 43


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_actual_policy_chunk_arithmetic_is_preserved(monkeypatch, device):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.set_num_threads(1)
    monkeypatch.setattr(const, "HIER_RL_FIX_QUERY_CHUNK", 17)
    monkeypatch.setattr(const, "HIER_RL_FIX_PROPOSALS", 4)
    monkeypatch.setattr(const, "HIER_RL_FIX_EXPLORE", 2)
    _, _, obs = fixture()
    policy = AtomicPolicy(checkpoint()).to(device).eval()
    with torch.no_grad():
        encoded = policy.encode(obs)
    pool, values, points = reference(policy, obs, encoded)
    expected_rng, actual_rng = np.random.default_rng(1), np.random.default_rng(1)
    expected_tested, tested = set(), set()
    ids = choose_queries(obs, pool, values, expected_rng, expected_tested)
    selected, targets, stats = select_streamed(policy, obs, encoded, actual_rng, tested)
    torch.testing.assert_close(selected.index, pool.index[ids], rtol=0, atol=0)
    np.testing.assert_array_equal(targets, points[ids])
    assert (
        tested == expected_tested
        and actual_rng.bit_generator.state == expected_rng.bit_generator.state
    )


def test_empty_pool_and_invalid_scores(monkeypatch):
    obs = observation(0, count=0)
    predictor = Prediction()
    rng = np.random.default_rng(0)
    before = deepcopy(rng.bit_generator.state)
    selected, targets, stats = select_streamed(predictor, obs, None, rng, set())
    assert selected.index.shape == (0, 5) and targets.shape == (0, 2)
    assert stats["pool_rows"] == predictor.rows == 0 and rng.bit_generator.state == before

    def nonfinite(policy, obs, queries, encoded):
        return np.full(len(queries.index), np.nan), np.zeros((len(queries.index), 2))

    monkeypatch.setattr("hierarchy_stream.score_queries", nonfinite)
    with pytest.raises(ValueError, match="finite scores"):
        select_streamed(predictor, observation(1), None, rng, set())


@pytest.mark.parametrize("coverage", [0, 3])
def test_late_source_is_kept_with_lexical_ties_and_zero_coverage(monkeypatch, coverage):
    monkeypatch.setattr(const, "HIER_RL_FIX_QUERY_CHUNK", 31)
    monkeypatch.setattr(const, "HIER_RL_FIX_PROPOSALS", 5)
    monkeypatch.setattr(const, "HIER_RL_FIX_EXPLORE", coverage)
    obs = observation(5, count=47)

    class Tail(Prediction):
        def __call__(self, obs, queries, encoded):
            result = super().__call__(obs, queries, encoded)
            index = queries.index
            result["priority"] = (index[:, 0] == 46).float() * 1000 + index[:, 3].float()
            return result

    pool, values, points = reference(Tail(), obs, None)
    expected_rng, actual_rng = np.random.default_rng(5), np.random.default_rng(5)
    expected_tested, tested = set(), set()
    ids = choose_queries(obs, pool, values, expected_rng, expected_tested)
    selected, targets, stats = select_streamed(Tail(), obs, None, actual_rng, tested)
    assert selected.index[0, 0] == 46
    torch.testing.assert_close(selected.index, pool.index[ids], rtol=0, atol=0)
    np.testing.assert_array_equal(targets, points[ids])
    assert stats["selected_ids"] == ids.tolist()
    assert (
        tested == expected_tested
        and actual_rng.bit_generator.state == expected_rng.bit_generator.state
    )


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_swap_decoder_returns_exact_partner_centers(device):
    from hierarchy_atomic import Queries

    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    _, _, obs = fixture()
    obs.centers[1] = torch.tensor([0.123456789123, 0.812345678912], dtype=torch.float64)
    policy = AtomicPolicy(checkpoint()).to(device).eval()
    queries = Queries(torch.tensor([[0, 1, int(obs.local.unit_group[1]), -1, 0]]))
    with torch.no_grad():
        point = policy(obs, queries)["point"].cpu()
    torch.testing.assert_close(point, obs.centers[[1]], rtol=0, atol=0)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("count", [1, 17, 8192])
def test_direct_swap_scorer_matches_full_forward_without_coordinate_work(device, count):
    from hierarchy_atomic import Queries

    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.set_num_threads(1)
    _, _, obs = fixture()
    policy = AtomicPolicy(checkpoint()).to(device).eval()
    with torch.no_grad():
        torch.nn.init.normal_(policy.coordinate[-1].weight, std=0.2)
        torch.nn.init.normal_(policy.value[-1].weight, std=0.2)
        encoded = policy.encode(obs)
        source = torch.arange(count) % len(obs.local.units)
        partner = (source + 1) % len(obs.local.units)
        queries = Queries(
            torch.stack(
                [
                    source,
                    partner,
                    obs.local.unit_group[partner],
                    torch.full_like(source, -1),
                    source % 2,
                ],
                dim=1,
            )
        )
        expected = policy(obs, queries, encoded)
    hook = policy.coordinate.register_forward_hook(
        lambda *args: pytest.fail("discarded coordinate head was evaluated")
    )
    try:
        priority, point = score_swap_queries(policy, obs, queries, encoded)
    finally:
        hook.remove()
    np.testing.assert_array_equal(priority, expected["priority"].cpu().numpy())
    np.testing.assert_array_equal(point, expected["point"].cpu().numpy())
    with pytest.raises(ValueError, match="only swap"):
        queries.index[0, 1] = -1
        score_swap_queries(policy, obs, queries, encoded)
