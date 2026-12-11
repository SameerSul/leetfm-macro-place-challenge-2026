"""Reward, constraint, and policy-gradient checks for offline hierarchy RL."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import subprocess
import sys

import numpy as np
import pytest
import torch
from torch import nn
from torch.distributions import Categorical

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "test/diagnostic"), str(ROOT / "test/verification")]
from placer.learning.hierarchy_data import Candidate, partition_keys
from hierarchy_rl import (
    PlacementEpisode,
    PlacementPolicy,
    Transition,
    api_candidate_legal,
    reinforce_update,
    returns_to_go,
    rollout,
)
from placer.learning.hierarchy_transformer import HierarchyTransformer
from run_hierarchy_rl import configure_scoring, restore_training, validate_split
from test_hierarchy_gnn import fixture
from utils import constants as const


class DetourEpisode:
    """A legal detour costs one unit before unlocking a three-unit improvement."""

    def reset(self):
        self.stage = 0
        self.current_score = self.initial_score = self.best_score = 2.0

    def observe(self, rng):
        return SimpleNamespace(
            batch=self.stage,
            legal=torch.tensor([True, True]),
            candidates=[SimpleNamespace(heuristic=0.0)],
        )

    def step(self, observation, action):
        before = self.current_score
        if action == 1:
            return 0.0, True, {}
        if self.stage == 0:
            self.current_score, self.stage = 3.0, 1
            return const.HIER_RL_REWARD_SCALE * (before - 3.0), False, {}
        self.current_score = self.best_score = 0.0
        return const.HIER_RL_REWARD_SCALE * before, True, {}

    def finish(self):
        bonus = const.HIER_RL_REWARD_SCALE * (self.current_score - self.best_score)
        self.current_score = self.best_score
        return bonus


class TinyPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.logits = nn.Parameter(torch.zeros(2, 2))

    def clear_layout(self):
        pass

    def forward(self, batch, legal):
        return Categorical(logits=self.logits[batch].masked_fill(~legal, float("-inf")))


def test_delayed_reward_and_best_restore_telescope(monkeypatch):
    monkeypatch.setattr(const, "HIER_RL_STEPS", 2)
    monkeypatch.setattr(const, "HIER_RL_REWARD_SCALE", 1.0)
    policy = TinyPolicy()
    with torch.no_grad():
        policy.logits[:, 0] = 5
    env = DetourEpisode()
    history = rollout(env, policy, np.random.default_rng(0), explore=False)
    assert [t.reward for t in history] == [-1.0, 3.0]
    assert returns_to_go([t.reward for t in history]) == [2.0, 3.0]
    assert env.current_score == env.best_score == 0
    with torch.no_grad():
        policy.logits[1, 1] = 10
    history = rollout(env, policy, np.random.default_rng(0), explore=False)
    assert [t.reward for t in history] == [-1.0, 1.0]
    assert sum(t.reward for t in history) == 0
    assert env.current_score == env.best_score == 2
    with pytest.raises(ValueError, match="nonfinite"):
        returns_to_go([float("nan")])


def test_reinforce_learns_a_sequence_with_a_negative_first_reward(monkeypatch):
    monkeypatch.setattr(const, "HIER_RL_STEPS", 2)
    monkeypatch.setattr(const, "HIER_RL_REWARD_SCALE", 1.0)
    torch.manual_seed(0)
    policy = TinyPolicy()
    optimizer = torch.optim.Adam(policy.parameters(), lr=0.1)
    rng, baseline = np.random.default_rng(0), 0.0
    for _ in range(60):
        history = rollout(DetourEpisode(), policy, rng, explore=True)
        reinforce_update(policy, optimizer, history, baseline)
        baseline += 0.2 * (sum(t.reward for t in history) - baseline)
    assert torch.all(policy.logits.softmax(dim=1)[:, 0] > 0.9)


def test_policy_update_ignores_repaid_detour_cost(monkeypatch):
    monkeypatch.setattr(const, "HIER_RL_ENTROPY_WEIGHT", 0.0)
    states = []
    for rewards in ((-1.0, 3.0), (-100.0, 102.0)):
        policy = TinyPolicy()
        optimizer = torch.optim.SGD(policy.parameters(), lr=0.1)
        history = [
            Transition(i, torch.ones(2, dtype=torch.bool), 0, reward, {})
            for i, reward in enumerate(rewards)
        ]
        reinforce_update(policy, optimizer, history, 0.2)
        states.append(policy.logits.detach().clone())
    torch.testing.assert_close(states[0], states[1], rtol=0, atol=0)
    assert torch.all(states[0][:, 0] > states[0][:, 1])


def test_zero_gain_restore_supplies_no_policy_credit(monkeypatch):
    monkeypatch.setattr(const, "HIER_RL_ENTROPY_WEIGHT", 0.0)
    policy = TinyPolicy()
    optimizer = torch.optim.SGD(policy.parameters(), lr=0.1)
    history = [
        Transition(i, torch.ones(2, dtype=torch.bool), 0, reward, {})
        for i, reward in enumerate((-5.0, 5.0))
    ]
    reinforce_update(policy, optimizer, history, 0.0)
    assert torch.count_nonzero(policy.logits) == 0
    with pytest.raises(ValueError, match="nonfinite policy advantage"):
        reinforce_update(policy, optimizer, history, float("nan"))


def test_policy_masks_and_reuses_topology_without_reusing_features():
    torch.manual_seed(0)
    torch.set_num_threads(1)
    batch = fixture()[-1]
    state = HierarchyTransformer().state_dict()
    policy = PlacementPolicy(state)
    legal = torch.ones(len(batch.candidate_group) + 1, dtype=torch.bool)
    legal[0] = False
    distribution = policy(batch, legal)
    assert distribution.probs[0] == 0 and distribution.probs[-1] > 0
    template = policy.template
    updated = deepcopy(batch)
    updated.x[:, 8] += 0.1
    policy(updated, legal)
    assert policy.template is template
    assert len(policy.model._layouts) == 1
    torch.testing.assert_close(policy.template.x, updated.x, rtol=0, atol=0)
    invalid = deepcopy(batch)
    invalid.edge_index, invalid.edge_weight = invalid.edge_index[:, 1:], invalid.edge_weight[1:]
    with pytest.raises(ValueError, match="topology changes"):
        policy(invalid, legal)
    stopped = torch.zeros_like(legal)
    stopped[-1] = True
    distribution = policy(batch, stopped)
    assert distribution.probs[-1] == 1 and torch.isfinite(distribution.entropy())
    with pytest.raises(ValueError, match="stop action"):
        policy(batch, torch.zeros_like(legal))
    assert all(torch.equal(value, state[key]) for key, value in policy.model.state_dict().items())


def constraint_episode():
    hierarchy, benchmark, positions, regions, _, _, _ = fixture()
    benchmark.num_macros = len(positions)
    benchmark.macro_positions = torch.from_numpy(positions).float()
    benchmark.get_movable_mask = lambda: ~benchmark.macro_fixed
    env = PlacementEpisode.__new__(PlacementEpisode)
    env.initial = env.positions = positions.copy()
    env.benchmark, env.n, env.regions = benchmark, 5, regions
    env.fixed = benchmark.macro_fixed.numpy()
    env.groups = partition_keys(hierarchy, len(positions), 5)
    env.unit_for = {i: {i} for i in range(4)}
    env.unit_for.update({5: {5, 6}, 6: {5, 6}})
    env.hw = env.hh = np.full(5, 0.5)
    env.allowed = lambda hard, soft: True
    return env


def test_rollout_gates_freeze_roles_bundles_ownership_and_limits():
    env = constraint_episode()
    assert env.is_legal(Candidate(np.array([0]), np.array([[6.0, 2.0]]), "relocate", 0.0))
    for candidate in (
        Candidate(np.array([4]), np.array([[6.0, 5.0]]), "relocate", 0.0),
        Candidate(np.array([7]), np.array([[6.0, 5.0]]), "relocate", 0.0),
        Candidate(np.array([8]), np.array([[6.0, 5.0]]), "relocate", 0.0),
        Candidate(np.array([5]), np.array([[6.0, 5.0]]), "relocate", 0.0),
        Candidate(np.array([0, 2]), env.positions[[2, 0]], "swap", 0.0),
        Candidate(np.array([0]), np.array([[20.0, 2.0]]), "relocate", 0.0),
        Candidate(np.array([1]), env.positions[[0]], "relocate", 0.0),
        Candidate(np.array([0.0]), np.array([[6.0, 2.0]]), "relocate", 0.0),
    ):
        assert not env.is_legal(candidate)
    env.allowed = lambda hard, soft: False
    assert not env.is_legal(Candidate(np.array([0]), np.array([[6.0, 2.0]]), "relocate", 0.0))


def test_affected_api_overlap_gate_matches_full_float32_validation():
    from macro_place.utils import validate_placement

    env = constraint_episode()
    assert validate_placement(torch.from_numpy(env.initial).float(), env.benchmark)[0]
    rng = np.random.default_rng(10)
    for _ in range(100):
        indices = rng.choice(len(env.initial), size=int(rng.integers(1, 4)), replace=False)
        trial = env.initial.copy()
        trial[indices] = rng.uniform(-1.0, 11.0, size=(len(indices), 2)).astype(np.float32)
        moved = indices[indices < env.n]
        expected = validate_placement(torch.from_numpy(trial).float(), env.benchmark)[0]
        assert api_candidate_legal(trial, env.benchmark, moved) == expected
    for x in (
        np.nextafter(np.float32(3.0), np.float32(0.0)),
        np.float32(3.0),
        np.nextafter(np.float32(3.0), np.float32(4.0)),
    ):
        trial = env.initial.copy()
        trial[0] = [x, 2.0]
        assert (
            api_candidate_legal(trial, env.benchmark, np.array([0]))
            == validate_placement(torch.from_numpy(trial).float(), env.benchmark)[0]
        )


def test_stale_and_masked_actions_never_reach_scoring():
    env = constraint_episode()
    env.done, env.version = False, 0
    env.current_score = env.best_score = 2.0
    observation = SimpleNamespace(version=0, legal=torch.tensor([False, True]), candidates=[None])
    env.latest = observation

    def forbidden(*args):
        raise AssertionError("masked or stop actions must not invoke the scorer")

    env.score = forbidden
    with pytest.raises(ValueError, match="masked"):
        env.step(observation, 0)
    with pytest.raises(ValueError, match="stale"):
        env.step(SimpleNamespace(version=0), 1)
    reward, done, _ = env.step(observation, 1)
    assert reward == 0 and done
    with pytest.raises(ValueError, match="stale"):
        env.step(observation, 1)


def test_warm_start_split_rejects_pretraining_leakage():
    checkpoint = dict(
        schema=1,
        width=const.HIER_GNN_WIDTH,
        train=["train"],
        models={"transformer": {}},
        transformer=dict(
            heads=const.HIER_TRANSFORMER_HEADS,
            exact_hops=const.HIER_TRANSFORMER_EXACT_HOPS,
            hop_buckets=const.HIER_TRANSFORMER_HOP_BUCKETS,
            pair_limit=const.HIER_TRANSFORMER_PAIR_LIMIT,
            geometry_bias_inputs=["dx", "dy", "abs_dx", "abs_dy", "log_edge_weight"],
        ),
    )
    validate_split(checkpoint, ["train"], ["test"])
    with pytest.raises(ValueError, match="absent"):
        validate_split(checkpoint, ["new"], ["train"])
    with pytest.raises(ValueError, match="absent"):
        validate_split(checkpoint, ["test"], ["test"])
    with pytest.raises(ValueError, match="nonempty"):
        validate_split(checkpoint, [], ["test"])
    with pytest.raises(ValueError, match="unsupported"):
        validate_split({}, ["train"], ["test"])
    checkpoint["transformer"]["geometry_bias_inputs"] = ["dx", "dy", "weight"]
    with pytest.raises(ValueError, match="corrected"):
        validate_split(checkpoint, ["train"], ["test"])


def continuation_fixture():
    torch.manual_seed(0)
    torch.set_num_threads(1)
    weights = HierarchyTransformer().state_dict()
    policy = PlacementPolicy(weights)
    with torch.no_grad():
        policy.stop_logit.fill_(-1.7)
    warm = dict(train=["pretrained"], transformer=dict(heads=2))
    resume = dict(
        schema=1,
        policy=deepcopy(policy.state_dict()),
        pretrain=warm["train"],
        train=["train_a", "train_b"],
        transformer=warm["transformer"],
        settings=dict(HIER_RL_EPISODES=3, HIER_RL_SEED=const.HIER_RL_SEED),
    )
    return weights, policy, warm, resume


def test_legacy_continuation_keeps_all_weights_and_advances_sampling_seeds():
    weights, saved, warm, resume = continuation_fixture()
    policy = PlacementPolicy(weights)
    optimizer = torch.optim.Adam(policy.parameters(), lr=const.HIER_RL_LEARNING_RATE)
    training = restore_training(
        policy, optimizer, resume, warm, ["train_a", "train_b"], ["test"], "warm_sha"
    )
    assert all(torch.equal(v, saved.state_dict()[k]) for k, v in policy.state_dict().items())
    assert training["completed"] == dict(train_a=3, train_b=3)
    assert training["next_seed"] == const.HIER_RL_SEED + 6
    assert training["baselines"] == dict(train_a=0.0, train_b=0.0)
    assert training["legacy"] and not training["optimizer_restored"]
    assert not optimizer.state


def test_continuation_rejects_prior_training_leakage_and_corrupt_weights():
    weights, policy, warm, resume = continuation_fixture()
    optimizer = torch.optim.Adam(policy.parameters(), lr=const.HIER_RL_LEARNING_RATE)
    with pytest.raises(ValueError, match="prior RL training"):
        restore_training(policy, optimizer, resume, warm, ["train_a"], ["train_b"], "sha")
    invalid = deepcopy(resume)
    invalid["policy"]["stop_logit"].fill_(float("nan"))
    with pytest.raises(ValueError, match="nonfinite"):
        restore_training(policy, optimizer, invalid, warm, ["train_a"], ["test"], "sha")
    invalid = deepcopy(resume)
    invalid["settings"]["HIER_RL_SEED"] += 1
    with pytest.raises(ValueError, match="seed sequence"):
        restore_training(policy, optimizer, invalid, warm, ["train_a"], ["test"], "sha")
    invalid = deepcopy(resume)
    invalid["transformer"] = {}
    with pytest.raises(ValueError, match="incompatible"):
        restore_training(policy, optimizer, invalid, warm, ["train_a"], ["test"], "sha")


def test_full_continuation_reproduces_the_next_adam_update(tmp_path):
    weights, policy, warm, resume = continuation_fixture()
    optimizer = torch.optim.Adam(policy.parameters(), lr=const.HIER_RL_LEARNING_RATE)
    batch = fixture()[-1]
    legal = torch.ones(len(batch.candidate_group) + 1, dtype=torch.bool)
    from hierarchy_rl import Transition

    history = [Transition(batch, legal, 0, 0.3, {})]
    reinforce_update(policy, optimizer, history, 0.1)
    resume.update(
        schema=2,
        policy=deepcopy(policy.state_dict()),
        warm_start_sha256="warm_sha",
        training_state=dict(
            optimizer=deepcopy(optimizer.state_dict()),
            completed=dict(train_a=4, train_b=3),
            baselines=dict(train_a=0.12, train_b=0.03),
            next_seed=const.HIER_RL_SEED + 7,
        ),
    )
    resume["settings"]["HIER_RL_REWARD_SCALE"] = const.HIER_RL_REWARD_SCALE
    torch.save(resume, tmp_path / "policy.pt")
    resume = torch.load(tmp_path / "policy.pt", weights_only=True)
    restored = PlacementPolicy(weights)
    restored_optimizer = torch.optim.Adam(restored.parameters(), lr=const.HIER_RL_LEARNING_RATE)
    training = restore_training(
        restored, restored_optimizer, resume, warm, ["train_a", "train_b"], ["test"], "warm_sha"
    )
    assert training["optimizer_restored"] and not training["legacy"]
    assert training["completed"] == dict(train_a=4, train_b=3)
    assert training["baselines"] == dict(train_a=0.12, train_b=0.03)
    assert training["next_seed"] == const.HIER_RL_SEED + 7
    for actor, adam in ((policy, optimizer), (restored, restored_optimizer)):
        reinforce_update(actor, adam, history, training["baselines"]["train_a"])
    assert all(torch.equal(v, restored.state_dict()[k]) for k, v in policy.state_dict().items())
    invalid = deepcopy(resume)
    invalid["training_state"]["next_seed"] = 0
    with pytest.raises(ValueError, match="counters"):
        restore_training(
            restored, restored_optimizer, invalid, warm, ["train_a"], ["test"], "warm_sha"
        )
    with pytest.raises(ValueError, match="original supervised"):
        restore_training(restored, restored_optimizer, resume, warm, ["train_a"], ["test"], "other")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_cuda_policy_gradient_repeats_bitwise_in_a_fresh_process():
    code = """
from pathlib import Path
import sys
sys.path[:0] = [str(Path('test/diagnostic').resolve()), str(Path('test/verification').resolve())]
from run_hierarchy_rl import configure_training
from hierarchy_rl import PlacementPolicy, Transition, reinforce_update
from placer.learning.hierarchy_transformer import HierarchyTransformer
from test_hierarchy_gnn import fixture
import torch
configure_training()
state = HierarchyTransformer().state_dict()
batch = fixture()[-1]
legal = torch.ones(len(batch.candidate_group)+1, dtype=torch.bool)
outputs=[]
for _ in range(2):
    configure_training()
    policy=PlacementPolicy(state).to('cuda:0')
    optimizer=torch.optim.Adam(policy.parameters(), lr=.001)
    reinforce_update(policy, optimizer, [Transition(batch,legal,0,1.0,{})],0.0)
    assert any(not torch.equal(v.detach().cpu(),state[k]) for k,v in policy.model.state_dict().items())
    outputs.append({k:v.detach().cpu().clone() for k,v in policy.state_dict().items()})
assert all(torch.equal(outputs[0][k],outputs[1][k]) for k in outputs[0])
"""
    result = subprocess.run(
        ["rtk", "proxy", sys.executable, "-c", code],
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_reward_smoothing_uses_the_cpu_path_under_strict_determinism(monkeypatch):
    from placer.routing import apply as routing

    monkeypatch.setattr(routing, "_USE_GPU", True)
    previous = torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        configure_scoring()
        assert not routing._USE_GPU and torch.are_deterministic_algorithms_enabled()
        grid = np.arange(1.0, 13.0).reshape(3, 4)
        for horizontal in (False, True):
            expected = np.zeros_like(grid)
            for row in range(3):
                for col in range(4):
                    if horizontal:
                        neighbors = [(r, col) for r in range(max(0, row - 1), min(3, row + 2))]
                    else:
                        neighbors = [(row, c) for c in range(max(0, col - 1), min(4, col + 2))]
                    for target in neighbors:
                        expected[target] += grid[row, col] / len(neighbors)
            actual = routing._smooth_routing_cong_vec(grid.ravel(), 3, 4, 1, horizontal)
            np.testing.assert_allclose(actual.reshape(grid.shape), expected, rtol=0, atol=1e-12)
    finally:
        torch.use_deterministic_algorithms(previous)
