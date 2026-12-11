"""Continuous placement, component isolation, rigid repair and PPO checks."""

from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "test/diagnostic"), str(ROOT / "test/verification")]
from hierarchy_generator import (
    GeneratedTransition,
    GeneratorEpisode,
    HierarchyGenerator,
    generator_ppo_update,
    load_generator,
    placement_observation,
)
from placer.learning.hierarchy_transformer import HierarchyTransformer
from run_hierarchy_generator import promotion_gates
from test_hierarchy_gnn import fixture
from test_hierarchy_rl import constraint_episode
from utils import constants as const


def environment():
    hierarchy, _, _, _, field, _, _ = fixture()
    env = GeneratorEpisode.__new__(GeneratorEpisode)
    env.__dict__.update(constraint_episode().__dict__)
    env.data = dict(hierarchy=hierarchy)
    env.units = {
        (10, 100): [np.array([0]), np.array([1]), np.array([5, 6])],
        (20, 200): [np.array([2]), np.array([3])],
    }
    env.current_score = env.initial_score = env.best_score = 1.0
    env.best = env.positions.copy()
    env.version, env.done = 0, False
    env.counts = dict(
        generated=0,
        repair_trials=0,
        repaired=0,
        noops=0,
        candidate_scores=0,
        restore_scores=0,
        synchronization_scores=0,
        field_rebuilds=0,
        decoded_groups=0,
        decoded_units=0,
    )

    def score(positions, category):
        env.counts[category] += 1
        return float(np.square(positions[0] - [3.0, 2.0]).sum())

    env.score = score
    return env, field


def observation(env, field):
    env.latest = placement_observation(env, field, np.random.default_rng(0))
    return env.latest


def latent_for_targets(env, obs, group, targets):
    selected = np.flatnonzero(obs.unit_group.numpy() == group)
    raw = np.zeros((len(selected), 2))
    for j, uid in enumerate(selected):
        unit = obs.units[int(uid)].numpy()
        if int(unit[0]) not in targets:
            continue
        delta = (np.array(targets[int(unit[0])]) - env.positions[int(unit[0])]) / 20.0
        bound = obs.bounds.numpy()[int(uid)]
        room = np.where(delta >= 0, bound[2:], -bound[:2])
        raw[j] = np.arctanh(np.divide(delta, room, out=np.zeros(2), where=room > 0))
    return torch.tensor(raw, dtype=torch.float32)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_generator_has_no_position_catalog_and_starts_at_identity(device):
    if device == "cuda:0" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.set_num_threads(1)
    env, field = environment()
    obs = observation(env, field)
    policy = HierarchyGenerator(HierarchyTransformer().state_dict()).to(device)
    distribution, coordinates, value = policy(obs)
    assert len(obs.batch.candidate_group) == 0 and len(obs.batch.x) == len(env.positions)
    assert len(obs.units) == 5 and len(torch.unique(obs.unit_group)) == 2
    assert not any(int(i) in (4, 7, 8) for unit in obs.units for i in unit)
    assert torch.count_nonzero(coordinates.loc) == 0
    assert torch.isfinite(value) and distribution.probs[-1] > 0
    group = int(obs.unit_group[0])
    raw = torch.zeros((int((obs.unit_group == group).sum()), 2))
    candidate = env.generated_candidate(obs, group, raw.numpy())
    np.testing.assert_array_equal(candidate.targets, env.positions[candidate.indices])


def test_joint_decoder_can_swap_units_and_translate_a_complete_bundle():
    env, field = environment()
    obs = observation(env, field)
    group = int(obs.unit_group[0])
    raw = latent_for_targets(env, obs, group, {0: [4.0, 2.0], 1: [2.0, 2.0], 5: [3.25, 3.5]})
    candidate = env.generated_candidate(obs, group, raw.numpy())
    assert env.is_legal(candidate)
    by_index = dict(zip(candidate.indices, candidate.targets))
    np.testing.assert_allclose(by_index[0], [4.0, 2.0], atol=1e-6)
    np.testing.assert_allclose(by_index[1], [2.0, 2.0], atol=1e-6)
    np.testing.assert_allclose(
        by_index[6] - by_index[5], env.positions[6] - env.positions[5], atol=1e-6
    )


def test_repair_backs_off_joint_motion_before_scoring_and_credits_repaired_gain():
    env, field = environment()
    obs = observation(env, field)
    group = int(obs.unit_group[0])
    raw = latent_for_targets(env, obs, group, {0: [4.0, 2.0]})
    assert not env.is_legal(env.generated_candidate(obs, group, raw.numpy()))
    reward, done, details = env.step(obs, group, raw)
    assert not done and details["repair_scale"] == 0.5
    assert env.counts["repair_trials"] == 2 and env.counts["candidate_scores"] == 1
    assert reward == pytest.approx(const.HIER_RL_REWARD_SCALE)
    np.testing.assert_array_equal(env.positions[env.fixed], env.initial[env.fixed])
    with pytest.raises(ValueError, match="stale"):
        env.step(obs, group, raw)


def test_repaired_noop_gets_zero_reward_and_no_extra_exact_call():
    env, field = environment()
    obs = observation(env, field)
    group = int(obs.unit_group[0])
    env.allowed = lambda hard, soft: np.array_equal(np.vstack([hard, soft]), env.initial)
    raw = latent_for_targets(env, obs, group, {0: [3.25, 2.0]})
    reward, _, details = env.step(obs, group, raw)
    assert reward == 0 and details["repair_scale"] == 0.0
    assert env.counts["candidate_scores"] == 0 and env.counts["noops"] == 1
    np.testing.assert_array_equal(env.positions, env.initial)


def test_empty_movable_components_leave_only_stop():
    env, field = environment()
    env.units = {}
    obs = observation(env, field)
    policy = HierarchyGenerator(HierarchyTransformer().state_dict())
    distribution, coordinates, _ = policy(obs)
    assert len(coordinates.loc) == 0 and distribution.probs[-1] == 1
    reward, done, _ = env.step(obs, obs.batch.num_groups, torch.empty(0, 2))
    assert done and reward == 0


def test_conditional_coordinate_generation_is_isolated_between_components():
    torch.manual_seed(3)
    torch.set_num_threads(1)
    env, field = environment()
    obs = observation(env, field)
    policy = HierarchyGenerator(HierarchyTransformer().state_dict()).eval()
    torch.nn.init.normal_(policy.coordinate_head[-1].weight, std=0.1)
    before = policy(obs)[1].loc.detach()
    updated = deepcopy(obs)
    other = int(obs.unit_group[-1])
    updated.batch.x[updated.batch.group == other, 0] += 0.1
    after = policy(updated)[1].loc.detach()
    torch.testing.assert_close(
        before[obs.unit_group != other], after[obs.unit_group != other], rtol=1e-5, atol=1e-6
    )
    assert not torch.allclose(before[obs.unit_group == other], after[obs.unit_group == other])


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_continuous_ppo_keeps_latent_actions_when_projection_changes_coordinates(device):
    if device == "cuda:0" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.set_num_threads(1)
    torch.manual_seed(0)
    env, field = environment()
    obs = observation(env, field)
    group = int(obs.unit_group[0])
    policy = HierarchyGenerator(HierarchyTransformer().state_dict()).to(device)
    raw = torch.full((int((obs.unit_group == group).sum()), 2), 0.1)
    with torch.no_grad():
        logp, _, value = policy.action_statistics(obs, group, raw)
    history = [
        GeneratedTransition(
            obs, group, raw, 0.02, float(logp), float(value), dict(repair_scale=0.5)
        )
    ]
    before = policy.coordinate_head[-1].weight.detach().clone()
    optimizer = torch.optim.Adam(policy.parameters(), lr=1e-4)
    result = generator_ppo_update(policy, optimizer, history)
    assert all(np.isfinite(v) for v in result.values())
    assert not torch.equal(before, policy.coordinate_head[-1].weight)
    torch.testing.assert_close(history[0].raw, raw, rtol=0, atol=0)
    assert policy.model.input.weight.grad is not None


def test_observation_never_invokes_the_handwritten_proposer(monkeypatch):
    from placer.learning import hierarchy_data
    import hierarchy_rl
    from placer.local_search import cluster_tile_rearrange as tile
    from placer.scoring import incremental

    env, field = environment()
    env.plc = object()

    def forbidden(*args, **kwargs):
        raise AssertionError("position catalogs are forbidden here")

    monkeypatch.setattr(hierarchy_data, "propose", forbidden)
    monkeypatch.setattr(hierarchy_rl, "propose", forbidden)
    monkeypatch.setattr(incremental, "IncrementalScorer", lambda *args: None)
    monkeypatch.setattr(tile, "_tail_view", lambda scorer: dict(field=field))
    obs = env.observe(np.random.default_rng(0))
    assert not len(obs.batch.candidate_group) and env.counts["field_rebuilds"] == 1


def test_generator_requires_quality_growth_or_nonregression_with_repeated_latency_gain():
    assert promotion_gates(1.0, [1.0, 1.0], [0.99, 0.98], [1.2, 1.5])["keep"]
    assert promotion_gates(1.0, [1.0, 1.0], [1.0, 1.0], [0.7, 0.75])["keep"]
    assert not promotion_gates(1.0, [1.0, 1.0], [1.001, 1.001], [0.2, 0.3])["keep"]
    assert not promotion_gates(1.0, [1.0, 1.0], [1.0, 1.0], [0.7, 0.9])["keep"]
    with pytest.raises(ValueError, match="every training seed"):
        promotion_gates(1.0, [1.0], [0.9], [0.6])
    with pytest.raises(ValueError, match="finite"):
        promotion_gates(1.0, [1.0, 1.0], [1.0, float("nan")], [0.7, 0.7])


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_generator_checkpoint_loads_without_the_original_ranker(tmp_path, device):
    if device == "cuda:0" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.set_num_threads(1)
    env, field = environment()
    obs = observation(env, field)
    policy = HierarchyGenerator(HierarchyTransformer().state_dict()).to(device).eval()
    torch.nn.init.normal_(policy.coordinate_head[-1].weight, std=0.1)
    before = policy(obs)
    path = tmp_path / "generator.pt"
    torch.save(dict(schema=4, policy=policy.state_dict()), path)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    restored = load_generator(checkpoint, device).eval()
    after = restored(obs)
    for key, value in policy.state_dict().items():
        torch.testing.assert_close(value, restored.state_dict()[key], rtol=0, atol=0)
    torch.testing.assert_close(before[0].probs, after[0].probs)
    torch.testing.assert_close(before[1].loc, after[1].loc)
    with pytest.raises(ValueError, match="schema-4"):
        load_generator(dict(schema=3))
