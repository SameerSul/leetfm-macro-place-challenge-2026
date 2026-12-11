"""Full ownership-mode coverage must preserve primary choices and bounded replay."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from hierarchy_atomic import AtomicPolicy, Queries, choose_queries
from hierarchy_endpoint_policy import EndpointPolicy
import hierarchy_owner_modes as modes
import hierarchy_refinement as refinement
import hierarchy_refinement_stream as stream
from test_hierarchy_refinement_stream import Predictor, hard_mask
from test_hierarchy_atomic import checkpoint, fixture
from test_hierarchy_stream import observation, reference
from utils import constants as const


def test_missing_modes_ignore_nonowners_swaps_and_duplicates(monkeypatch):
    monkeypatch.setattr(const, "HIER_RL_FIX_QUERY_CHUNK", 7)
    index = torch.tensor(
        [
            [4, -1, 3, 12, 1],
            [4, -1, 3, 12, 1],
            [4, -1, 3, 14, 1],
            [1, -1, 2, 12, 0],
            [1, 2, 3, -1, 1],
            [2, -1, 5, 12, 1],
        ]
    )
    before = index.clone()
    chunks = list(modes.missing_owner_queries(modes.owner_mode_masks(index)))
    actual = torch.cat([q.index for q in chunks]).tolist()
    expected = [
        [s, -1, d, mode, 1]
        for s, d, used in [(2, 5, {12}), (4, 3, {12, 14})]
        for mode in range(25)
        if mode not in used
    ]
    assert actual == expected and all(len(q.index) <= 7 for q in chunks)
    torch.testing.assert_close(index, before, rtol=0, atol=0)


@pytest.mark.parametrize(
    "row", [[-1, -1, 0, 12, 1], [0, -2, 1, 12, 1], [0, -1, -1, 12, 1], [0, -1, 1, 25, 1]]
)
def test_invalid_ownership_modes_are_rejected(row):
    with pytest.raises(ValueError):
        modes.owner_mode_masks(torch.tensor([row]))


def test_existing_full_grid_keeps_the_original_catalog_objects():
    queries = Queries(torch.tensor([[0, -1, 1, mode, 1] for mode in range(25)]))
    values, points = np.zeros(25), np.zeros((25, 2))
    actual = modes.augment_owner_modes(None, None, None, queries, values, points)
    assert actual[0] is queries and actual[1] is values and actual[2] is points


def test_new_coordinates_do_not_change_the_existing_prefix(monkeypatch):
    queries = Queries(torch.tensor([[0, -1, 1, 12, 1], [1, -1, 0, 3, 0]]))
    scores = np.array([1.0, 2.0])
    points = np.array([[0.4, 0.5], [0.7, 0.8]])

    def score(policy, obs, q, encoded):
        return q.index[:, 3].numpy().astype(float), q.index[:, [0, 3]].numpy().astype(float)

    monkeypatch.setattr(modes, "score_queries", score)
    q, values, positions = modes.augment_owner_modes(None, None, None, queries, scores, points)
    assert len(q.index) == 26
    torch.testing.assert_close(q.index[:2], queries.index, rtol=0, atol=0)
    np.testing.assert_array_equal(values[:2], scores)
    np.testing.assert_array_equal(positions[:2], points)
    assert len({tuple(row) for row in q.index.tolist()}) == 26


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("ties", [False, True])
@pytest.mark.parametrize("phase_closed", [False, True])
def test_full_owner_modes_match_bounded_stream_and_keep_usable_primary(
    monkeypatch, seed, ties, phase_closed
):
    monkeypatch.setattr(const, "HIER_RL_FIX_QUERY_CHUNK", 43)
    monkeypatch.setattr(const, "HIER_RL_FIX_PROPOSALS", 11)
    monkeypatch.setattr(const, "HIER_RL_FIX_EXPLORE", 6)
    monkeypatch.setattr(refinement, "hard_geometry_mask", hard_mask)
    monkeypatch.setattr(stream, "hard_geometry_mask", hard_mask)

    def usable(env, obs, queries, points):
        return queries.index.numpy()[:, 0] % 3 == 0

    monkeypatch.setattr(refinement, "usable_queries", usable)
    monkeypatch.setattr(modes, "usable_queries", usable)

    def components(env, obs, policy, encoded, queries, points, chosen, rng, *, learned):
        swaps = [tuple(queries.index[i].tolist()) for i in chosen if queries.index[i, 1] >= 0]
        return chosen, swaps[:3], {}

    monkeypatch.setattr(refinement, "_component_refill", components)
    obs = observation(seed)
    pool, values, points = reference(Predictor(ties), obs, None)
    tested = {tuple(row.tolist()) for row in pool.index[::31]}
    attempted = {tuple(row.tolist()) for row in pool.index[pool.index[:, 4] == 1][::17]}
    a, b = SimpleNamespace(tested=set(tested)), SimpleNamespace(tested=set(tested))
    rng_a, rng_b = np.random.default_rng(seed + 10), np.random.default_rng(seed + 10)
    used_a, used_b = set(attempted), set(attempted)
    expected = modes.select_owner_materialized(
        a, obs, Predictor(ties), None, rng_a, used_a, phase_closed, learned=True
    )
    predictor = Predictor(ties)
    actual = modes.select_owner_streamed(b, obs, predictor, None, rng_b, used_b, phase_closed)
    torch.testing.assert_close(actual[0].index, expected[0].index, rtol=0, atol=0)
    np.testing.assert_array_equal(actual[1], expected[1])
    assert actual[2] == expected[2] and used_a == used_b and a.tested == b.tested
    assert rng_a.bit_generator.state == rng_b.bit_generator.state
    assert actual[3]["owner_extra_mode_rows"] == expected[3]["owner_extra_mode_rows"] > 0
    assert actual[3]["owner_retained_rows"] <= 22
    assert actual[3]["owner_peak_scratch_rows"] <= 43 + 22
    assert actual[3]["combined_pool_rows"] <= 33
    assert not predictor._forward_hooks
    chosen = choose_queries(obs, pool, values, np.random.default_rng(seed + 10), set(tested))
    valid = usable(a, obs, pool.subset(chosen), points[chosen])
    retained = {tuple(row) for row in actual[0].index.tolist()}
    assert {tuple(row) for row in pool.index[chosen[valid]].tolist()} <= retained


def test_no_holes_does_not_score_any_extra_modes(monkeypatch):
    monkeypatch.setattr(const, "HIER_RL_FIX_PROPOSALS", 11)
    monkeypatch.setattr(const, "HIER_RL_FIX_EXPLORE", 6)
    monkeypatch.setattr(stream, "hard_geometry_mask", hard_mask)
    monkeypatch.setattr(
        refinement, "usable_queries", lambda env, obs, q, p: np.ones(len(q.index), bool)
    )
    monkeypatch.setattr(modes, "usable_queries", lambda env, obs, q, p: np.ones(len(q.index), bool))

    def fail(*args):
        raise AssertionError("no full-mode scan is needed")

    monkeypatch.setattr(modes, "augment_owner_modes", fail)
    monkeypatch.setattr(modes, "missing_owner_queries", fail)
    env_a, env_b = SimpleNamespace(tested=set()), SimpleNamespace(tested=set())
    obs = observation(0)
    a = modes.select_owner_materialized(
        env_a, obs, Predictor(False), None, np.random.default_rng(2), set(), False, learned=True
    )
    b = modes.select_owner_streamed(
        env_b, obs, Predictor(False), None, np.random.default_rng(2), set(), False
    )
    torch.testing.assert_close(a[0].index, b[0].index, rtol=0, atol=0)
    np.testing.assert_array_equal(a[1], b[1])
    assert a[3]["owner_extra_mode_rows"] == b[3]["owner_extra_mode_rows"] == 0


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_nonzero_endpoint_head_matches_with_unexposed_owner_modes(monkeypatch, device):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.set_num_threads(1)
    monkeypatch.setattr(const, "HIER_RL_FIX_QUERY_CHUNK", 17)
    monkeypatch.setattr(const, "HIER_RL_FIX_PROPOSALS", 4)
    monkeypatch.setattr(const, "HIER_RL_FIX_EXPLORE", 2)
    monkeypatch.setattr(const, "HIER_RL_GLOBAL_DESTINATIONS", 0)
    monkeypatch.setattr(
        refinement, "usable_queries", lambda env, obs, q, p: np.zeros(len(q.index), bool)
    )
    monkeypatch.setattr(
        modes, "usable_queries", lambda env, obs, q, p: np.zeros(len(q.index), bool)
    )
    env, _, obs = fixture()
    policy = EndpointPolicy(
        AtomicPolicy(checkpoint()).to(device).eval(),
        lambda obs, queries, points: np.zeros((len(queries.index), 3)),
        use_pressure=True,
    ).eval()
    policy.endpoint = lambda index, points: np.zeros((len(index), 3))
    with torch.no_grad():
        torch.manual_seed(23)
        policy.value[-1].weight.uniform_(-0.02, 0.02)
        encoded = policy.encode(obs)
    rng_a, rng_b = np.random.default_rng(1), np.random.default_rng(1)
    used_a, used_b = set(), set()
    initial_tested = set(env.tested)
    a = modes.select_owner_materialized(
        env, obs, policy, encoded, rng_a, used_a, False, learned=True
    )
    expected_tested = set(env.tested)
    env.tested.clear()
    env.tested.update(initial_tested)
    b = modes.select_owner_streamed(env, obs, policy, encoded, rng_b, used_b, False)
    torch.testing.assert_close(a[0].index, b[0].index, rtol=0, atol=0)
    np.testing.assert_array_equal(a[1], b[1])
    assert len(a[2]) == len(b[2])
    for x, y in zip(a[2], b[2]):
        np.testing.assert_array_equal(x.candidate.indices, y.candidate.indices)
        np.testing.assert_array_equal(x.candidate.targets, y.candidate.targets)
    assert used_a == used_b and rng_a.bit_generator.state == rng_b.bit_generator.state
    assert env.tested == expected_tested
    assert a[3]["owner_extra_mode_rows"] == b[3]["owner_extra_mode_rows"] > 0
    assert not policy._forward_hooks


def test_owner_hook_removed_when_extra_mode_scoring_fails(monkeypatch):
    monkeypatch.setattr(stream, "hard_geometry_mask", hard_mask)
    monkeypatch.setattr(
        modes, "usable_queries", lambda env, obs, q, p: np.zeros(len(q.index), bool)
    )

    def fail(*args):
        raise RuntimeError("extra mode scoring failed")

    monkeypatch.setattr(modes, "score_queries", fail)
    predictor = Predictor(False)
    with pytest.raises(RuntimeError, match="extra mode scoring failed"):
        modes.select_owner_streamed(
            SimpleNamespace(tested=set()),
            observation(0),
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
def test_rollout_preserves_phase_history_and_finish(monkeypatch, kind, assignments):
    env = SimpleNamespace(counts={}, done=False, reset=lambda: None)
    env.observe = lambda: SimpleNamespace(local=SimpleNamespace(units=[0]))
    finished, phases, clears = [], [], []
    env.finish = lambda: finished.append(True)
    policy = SimpleNamespace(
        clear_layout=lambda: clears.append(True), eval=lambda: None, encode=lambda obs: None
    )

    def select(env, obs, policy, encoded, rng, attempted, phase_closed):
        phases.append(phase_closed)
        assert not attempted
        attempted.add((0, -1, 1, 12, 1))
        return (
            Queries(torch.tensor([[0, -1, 0, 12, 0]])),
            np.zeros((1, 2)),
            [],
            dict(refinement=dict(unusable_slots=1, owners=1, components=0)),
        )

    steps = []

    def step(*args, **kwargs):
        steps.append(True)
        env.done = len(steps) == 2
        return SimpleNamespace(details=dict(kind=kind, assignments=assignments, indices=[1]))

    env.step = step
    monkeypatch.setattr(modes, "select_owner_streamed", select)
    history, work = modes.full_owner_streamed_rollout(env, policy, np.random.default_rng(0))
    assert phases == [False, bool(assignments) or kind == "swap_component"]
    assert len(history) == len(work) == 2 and finished == [True]
    assert len(clears) == 1 + 2 * bool(assignments)
    assert env.counts["ownership_auxiliary_max"] == 1
    assert policy.owner_mode_work is work
