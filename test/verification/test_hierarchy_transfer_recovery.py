"""Recovery probes keep complete units, source floors and exact undo controls."""

import numpy as np
import pytest

from test_hierarchy_atomic import fixture
from hierarchy_atomic import atomic_observation
from run_hierarchy_transfer_recovery import prepare_private, undo_query, worst_regression
from run_hierarchy_transfer_recovery import scalar_state


def test_worst_regression_scans_local_modes_and_preserves_source():
    env, _, obs = fixture()
    before, best = env.positions.copy(), env.best.copy()
    labels, regions = env.data["hierarchy"].labels.copy(), env.regions.copy()
    env.score = lambda pos, category: 1.0 + 0.01 * abs(pos[0, 0] - before[0, 0])
    winner, stats = worst_regression(env, obs)
    assert stats["queries"] > 0 and stats["queries"] % 25 == 0
    assert stats["regressions"] > 0 and winner["gain"] < 0
    assert winner["query"][1] == -1 and winner["query"][4] == 0
    assert winner["query"][2] == obs.local.unit_group[winner["query"][0]]
    assert obs.transfer[winner["query"][0]].any()
    for actual, expected in (
        (env.positions, before),
        (env.best, best),
        (env.data["hierarchy"].labels, labels),
        (env.regions, regions),
    ):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("eligible", [False, True])
def test_no_qualifying_private_regression_keeps_the_source(eligible):
    env, _, obs = fixture()
    if not eligible:
        obs.transfer[:] = False
    env.score = lambda pos, category: 1.0
    winner, stats = worst_regression(env, obs)
    assert winner is None and stats["regressions"] == 0
    if not eligible:
        assert stats["queries"] == stats["legal"] == 0


def test_undo_recovers_exact_original_coordinates_and_fixed_changes_are_rejected():
    env, field, obs = fixture()
    before = env.positions.copy()
    env.score = lambda pos, category: 1.0 + 0.01 * abs(pos[0, 0] - before[0, 0])
    winner, _ = worst_regression(env, obs)
    env.positions = winner["trial"].copy()
    env.current_score = winner["score"]
    env.data["hierarchy"].location_graph.synchronize(env.positions[: env.n], env.positions[env.n :])
    obs = atomic_observation(env, field)
    query, point = undo_query(
        obs, winner["proposal"].candidate.indices, before, np.array([20.0, 20.0])
    )
    outcome = env.evaluate(obs, query.index[0].numpy(), point[0], {})
    assert outcome["legal"] and outcome["gain"] > 0
    np.testing.assert_array_equal(outcome["trial"], before)
    bad = env.initial.copy()
    bad[np.flatnonzero(env.fixed)[0], 0] += 1
    with pytest.raises(ValueError, match="fixed macros"):
        prepare_private(env, bad)


def test_scalar_verification_uses_new_unpatched_plc_each_time(monkeypatch):
    from types import SimpleNamespace
    import macro_place.objective
    import macro_place.utils
    import replay_cluster_tiles

    env, _, _ = fixture()
    fresh = []

    def load(name):
        assert name == env.name
        reference = SimpleNamespace()
        fresh.append(reference)
        return env.benchmark, reference

    def cost(positions, benchmark, plc):
        assert plc is fresh[-1] and plc is not env.plc
        return dict(proxy_cost=float(positions.sum()), overlap_count=0)

    monkeypatch.setattr(replay_cluster_tiles, "load", load)
    monkeypatch.setattr(macro_place.objective, "compute_proxy_cost", cost)
    monkeypatch.setattr(macro_place.utils, "validate_placement", lambda *args: (True, []))
    assert scalar_state(env, env.positions) == float(env.positions.sum())
    assert scalar_state(env, env.positions) == float(env.positions.sum())
    assert len(fresh) == 2 and fresh[0] is not fresh[1]
    monkeypatch.setattr(replay_cluster_tiles, "load", lambda name: (env.benchmark, env.plc))
    with pytest.raises(ValueError, match="fresh unpatched"):
        scalar_state(env, env.positions)
    patched = SimpleNamespace(_wl_vec_installed=True)
    monkeypatch.setattr(replay_cluster_tiles, "load", lambda name: (env.benchmark, patched))
    with pytest.raises(ValueError, match="fresh unpatched"):
        scalar_state(env, env.positions)
