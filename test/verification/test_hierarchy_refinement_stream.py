"""Check full-pool equivalence, late owner coverage and bounded collection."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from hierarchy_atomic import AtomicPolicy, Queries, choose_queries
from hierarchy_endpoint_policy import EndpointPolicy
import hierarchy_refinement as refinement
import hierarchy_refinement_stream as stream
from test_hierarchy_atomic import checkpoint, fixture
from test_hierarchy_stream import Prediction, observation, reference
from utils import constants as const


class Predictor(torch.nn.Module):
    def __init__(self, ties):
        super().__init__()
        self.prediction = Prediction(ties)

    def forward(self, obs, queries, encoded):
        return self.prediction(obs, queries, encoded)


def hard_mask(env, obs, queries, points):
    return queries.index.numpy().sum(1) % 5 != 0


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("ties", [False, True])
@pytest.mark.parametrize("phase_closed", [False, True])
def test_full_refill_matches_streamed_queries_points_history_and_rng(
    monkeypatch, seed, ties, phase_closed
):
    monkeypatch.setattr(const, "HIER_RL_FIX_QUERY_CHUNK", 43)
    monkeypatch.setattr(const, "HIER_RL_FIX_PROPOSALS", 11)
    monkeypatch.setattr(const, "HIER_RL_FIX_EXPLORE", 6)
    monkeypatch.setattr(refinement, "hard_geometry_mask", hard_mask)
    monkeypatch.setattr(stream, "hard_geometry_mask", hard_mask)
    monkeypatch.setattr(
        refinement,
        "usable_queries",
        lambda env, obs, queries, points: queries.index.numpy()[:, 0] % 3 == 0,
    )

    def components(env, obs, policy, encoded, queries, points, chosen, rng, *, learned):
        swaps = [tuple(queries.index[i].tolist()) for i in chosen if queries.index[i, 1] >= 0]
        return chosen, swaps[:3], {}

    monkeypatch.setattr(refinement, "_component_refill", components)
    obs = observation(seed)
    pool, values, points = reference(Predictor(ties), obs, None)
    tested = {tuple(row.tolist()) for row in pool.index[::31]}
    attempted = {tuple(row.tolist()) for row in pool.index[pool.index[:, 4] == 1][::17]}
    expected = SimpleNamespace(tested=set(tested))
    actual = SimpleNamespace(tested=set(tested))
    expected_attempted, actual_attempted = set(attempted), set(attempted)
    expected_rng, actual_rng = np.random.default_rng(seed + 10), np.random.default_rng(seed + 10)
    chosen = choose_queries(obs, pool, values, expected_rng, expected.tested)
    selected, extras, _ = refinement.combined_refill(
        expected,
        obs,
        None,
        None,
        pool,
        values,
        points,
        chosen,
        expected_rng,
        expected_attempted,
        phase_closed,
        learned=True,
    )
    predictor = Predictor(ties)
    queries, targets, proposals, stats = stream.select_refined_streamed(
        actual, obs, predictor, None, actual_rng, actual_attempted, phase_closed
    )
    torch.testing.assert_close(queries.index, pool.index[selected], rtol=0, atol=0)
    np.testing.assert_array_equal(targets, points[selected])
    assert proposals == extras and actual.tested == expected.tested
    assert actual_attempted == expected_attempted
    assert actual_rng.bit_generator.state == expected_rng.bit_generator.state
    assert stats["max_chunk_rows"] <= 43 and stats["owner_peak_scratch_rows"] <= 43 + 22
    assert stats["owner_retained_rows"] <= 22 and stats["combined_pool_rows"] <= 33
    assert not predictor._forward_hooks


def test_owner_pool_retains_late_feasible_tail_and_excludes_new_baseline(monkeypatch):
    monkeypatch.setattr(const, "HIER_RL_FIX_PROPOSALS", 4)
    monkeypatch.setattr(stream, "hard_geometry_mask", hard_mask)
    env = SimpleNamespace(tested=set())
    obs = object()
    collector = stream.OwnerPool(env, obs, set())
    index = np.column_stack(
        [np.arange(100), np.full(100, -1), np.ones(100), np.full(100, 12), np.ones(100)]
    ).astype(np.int64)
    values = np.arange(100, dtype=float)
    for start in range(0, 100, 7):
        rows = index[start : start + 7]
        collector.collect(
            None,
            (obs, Queries(torch.tensor(rows)), None),
            dict(
                priority=torch.tensor(values[start : start + 7]),
                point=torch.tensor(rows[:, :2].astype(float)),
            ),
        )
    valid = np.flatnonzero(hard_mask(env, obs, Queries(torch.tensor(index)), None))
    expected = valid[np.argsort(-values[valid])][:8]
    assert [row[1][0] for row in collector.rows.values()] == expected.tolist()
    for row in list(collector.rows)[:4]:
        env.tested.add(row)
    assert [row[1][0] for row in collector.remaining()] == expected[4:].tolist()
    assert collector.peak_rows <= 8 + 7


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_actual_endpoint_wrapper_preserves_full_gate_and_coordinate_arithmetic(monkeypatch, device):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.set_num_threads(1)
    monkeypatch.setattr(const, "HIER_RL_FIX_QUERY_CHUNK", 17)
    monkeypatch.setattr(const, "HIER_RL_FIX_PROPOSALS", 4)
    monkeypatch.setattr(const, "HIER_RL_FIX_EXPLORE", 2)
    env, _, obs = fixture()
    policy = EndpointPolicy(
        AtomicPolicy(checkpoint()).to(device).eval(),
        lambda obs, queries, points: np.zeros((len(queries.index), 3)),
        use_pressure=True,
    ).eval()
    policy.endpoint = lambda index, points: np.zeros((len(index), 3))
    with torch.no_grad():
        encoded = policy.encode(obs)
    pool, values, points = reference(policy, obs, encoded)
    expected_rng, actual_rng = np.random.default_rng(1), np.random.default_rng(1)
    expected_attempted, attempted = set(), set()
    chosen = choose_queries(obs, pool, values, expected_rng, env.tested)
    selected, proposals, _ = refinement.combined_refill(
        env,
        obs,
        policy,
        encoded,
        pool,
        values,
        points,
        chosen,
        expected_rng,
        expected_attempted,
        False,
        learned=True,
    )
    expected_tested = set(env.tested)
    env.tested.clear()
    queries, targets, extras, _ = stream.select_refined_streamed(
        env, obs, policy, encoded, actual_rng, attempted, False
    )
    torch.testing.assert_close(queries.index, pool.index[selected], rtol=0, atol=0)
    np.testing.assert_array_equal(targets, points[selected])
    assert len(extras) == len(proposals)
    for actual, expected in zip(extras, proposals):
        np.testing.assert_array_equal(actual.candidate.indices, expected.candidate.indices)
        np.testing.assert_array_equal(actual.candidate.targets, expected.candidate.targets)
    assert expected_tested == env.tested and attempted == expected_attempted
    assert actual_rng.bit_generator.state == expected_rng.bit_generator.state


def test_forward_hook_is_removed_on_selection_failure(monkeypatch):
    predictor = Predictor(False)

    def fail(*args):
        raise RuntimeError("selection failed")

    monkeypatch.setattr(stream, "select_streamed", fail)
    with pytest.raises(RuntimeError, match="selection failed"):
        stream.select_refined_streamed(
            SimpleNamespace(tested=set()),
            object(),
            predictor,
            None,
            np.random.default_rng(0),
            set(),
            False,
        )
    assert not predictor._forward_hooks


@pytest.mark.parametrize(
    "kind,assignments", [("move", {1: 2}), ("swap_component", {}), ("move", {})]
)
def test_rollout_closes_component_phase_and_preserves_auxiliary_history(
    monkeypatch, kind, assignments
):
    env = SimpleNamespace(counts={}, done=False)
    env.reset = lambda: None
    env.observe = lambda: SimpleNamespace(local=SimpleNamespace(units=[0]))
    finished, phases, clear = [], [], []
    env.finish = lambda: finished.append(True)
    policy = SimpleNamespace(
        clear_layout=lambda: clear.append(True), eval=lambda: None, encode=lambda obs: None
    )

    def select(env, obs, policy, encoded, rng, attempted, phase_closed):
        phases.append(phase_closed)
        assert not attempted
        attempted.add((0, -1, 1, 12, 1))
        return None, None, [], dict(refinement=dict(unusable_slots=1, owners=1, components=0))

    steps = []

    def step(*args, **kwargs):
        steps.append(True)
        env.done = len(steps) == 2
        return SimpleNamespace(details=dict(kind=kind, assignments=assignments, indices=[1]))

    env.step = step
    monkeypatch.setattr(stream, "select_refined_streamed", select)
    history, work = stream.refined_streamed_rollout(env, policy, np.random.default_rng(0))
    assert phases == [False, bool(assignments) or kind == "swap_component"]
    assert len(history) == len(work) == 2 and finished == [True]
    assert len(clear) == 1 + 2 * bool(assignments)
    assert env.counts == dict(
        refinement_unusable_slots=2,
        ownership_refills=2,
        refinement_components=0,
        ownership_auxiliary_max=1,
    )
