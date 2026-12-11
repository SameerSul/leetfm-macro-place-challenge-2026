"""Coordinated exact credit, transfer admission and immutable complete units."""

from copy import deepcopy

import numpy as np
import pytest
import torch

from test_hierarchy_atomic import fixture
from hierarchy_atomic import Queries
from hierarchy_atomic_training import save_feedback
from hierarchy_joint import combine_proposals, joint_proposals
from run_hierarchy_transfer_coverage import transfer_queries
from utils import constants as const


def relocations(env, obs):
    uid = {int(unit[0]): i for i, unit in enumerate(obs.local.units)}
    index = torch.tensor([[uid[i], -1, int(obs.local.unit_group[uid[i]]), 12, 0] for i in (0, 1)])
    return Queries(index), np.array([[0.15, 0.1], [0.25, 0.1]])


def test_joint_gain_is_not_assigned_to_individual_atoms(tmp_path):
    env, _, obs = fixture()
    queries, points = relocations(env, obs)
    atoms = [env.proposal(obs, q, p) for q, p in zip(queries.index, points)]
    joint = combine_proposals(env, atoms)
    env.score = lambda pos, category: 0.98 if pos[0, 0] == 3 and pos[1, 0] == 5 else 1.0
    transition = env.step(obs, queries, points, extra_proposals=[joint])
    assert transition.gains.tolist() == [0, 0]
    assert not transition.improved.any() and transition.action == -1
    assert transition.details["extra_action"] == 0
    assert transition.details["extra_proposals"][0]["gain"] == pytest.approx(0.02)
    assert env.best_score == 0.98
    with pytest.raises(ValueError, match="separate credit"):
        save_feedback(tmp_path / "feedback.pt", [transition])
    assert not (tmp_path / "feedback.pt").exists()


@pytest.mark.parametrize("per_macro_gain, accepted", [(0.001, False), (0.0015, True)])
def test_compound_transfer_obeys_whole_floor_half_percent_gate(per_macro_gain, accepted):
    env, _, obs = fixture()
    uid = {int(unit[0]): i for i, unit in enumerate(obs.local.units)}
    queries = Queries(
        torch.tensor(
            [
                [uid[a], uid[b], int(obs.local.unit_group[uid[b]]), -1, 1]
                for a, b in ((0, 2), (1, 3))
            ]
        )
    )
    points = obs.centers[queries.index[:, 1]].numpy()
    atoms = [env.proposal(obs, q, p) for q, p in zip(queries.index, points)]
    joint = combine_proposals(env, atoms)
    before = env.positions.copy()
    env.score = lambda pos, category: 1.0 - per_macro_gain * int(
        np.any(pos[:4] != before[:4], axis=1).sum()
    )
    transition = env.step(obs, queries, points, extra_proposals=[joint])
    assert not transition.improved.any()
    assert bool(env.transfers) == accepted
    assert transition.details["extra_proposals"][0]["admitted"] == accepted
    if accepted:
        np.testing.assert_array_equal(env.data["hierarchy"].labels[:4], [20, 20, 10, 10])
    else:
        np.testing.assert_array_equal(env.positions, before)
    np.testing.assert_array_equal(env.positions[env.fixed], env.initial[env.fixed])


def test_composition_rejects_conflicts_and_partial_assignment_patches():
    env, _, obs = fixture()
    queries, points = relocations(env, obs)
    atoms = [env.proposal(obs, q, p) for q, p in zip(queries.index, points)]
    assert combine_proposals(env, [atoms[0], atoms[0]]) is None
    mixed = deepcopy(atoms[1])
    mixed.assignments = {1: 20}
    assert combine_proposals(env, [atoms[0], mixed]) is None
    invalid = combine_proposals(env, atoms)
    invalid.candidate.targets[:] = env.positions[4]
    env.score = lambda *args: pytest.fail("invalid joint proposal reached exact scoring")
    result = env.evaluate_proposal(invalid, {})
    assert not result["legal"] and not result["improved"]


def test_bounded_pool_is_deterministic_and_cycles_keep_complete_bundles():
    env, _, obs = fixture()
    queries, points = relocations(env, obs)
    bundle = next(i for i, unit in enumerate(obs.local.units) if len(unit) > 1)
    queries = Queries(
        torch.cat(
            [queries.index, torch.tensor([[bundle, -1, int(obs.local.unit_group[bundle]), 12, 0]])]
        )
    )
    points = np.vstack([points, obs.centers[bundle].numpy()])
    priorities = np.array([3.0, 2.0, 1.0])
    first = joint_proposals(env, obs, queries, points, priorities)
    second = joint_proposals(env, obs, queries, points, priorities)
    assert 0 < len(first) == len(second) <= const.HIER_RL_FIX_JOINT_PROPOSALS
    cycles = [p for p in first if p.candidate.kind == "slot_cycle_3"]
    assert cycles
    for a, b in zip(first, second):
        np.testing.assert_array_equal(a.candidate.targets, b.candidate.targets)
        assert not set(a.candidate.indices) & {4, 7, 8}
        units = {tuple(sorted(env.unit_for[int(i)])) for i in a.candidate.indices}
        assert 2 <= len(units) <= 4
        targets = dict(zip(a.candidate.indices, a.candidate.targets))
        for unit in units:
            delta = np.array([targets[i] - env.positions[i] for i in unit])
            np.testing.assert_allclose(delta, np.broadcast_to(delta[0], delta.shape), atol=1e-6)
    with pytest.raises(ValueError, match="finite"):
        joint_proposals(env, obs, queries, points, [np.nan, 2, 1])


def test_transfer_mode_probe_preserves_structural_masks_and_covers_each_cell():
    env, _, obs = fixture()
    queries, points = transfer_queries(obs)
    index = queries.index.numpy()
    assert len(index) and np.all(index[:, 4] == 1)
    assert np.isfinite(points).all() and np.all((points >= 0) & (points <= 1))
    modes = {}
    for source, partner, dest, mode, _ in index:
        assert obs.transfer[source, dest]
        assert len(obs.local.units[source]) == 1
        if partner < 0:
            modes.setdefault((source, dest), []).append(mode)
        else:
            assert mode == -1 and obs.transfer[partner, obs.local.unit_group[source]]
    assert modes and all(sorted(rows) == list(range(25)) for rows in modes.values())
    obs.transfer[:] = False
    empty, empty_points = transfer_queries(obs)
    assert empty.index.shape == (0, 5) and empty_points.shape == (0, 2)
