"""Replay boundaries, retained rewards, masks and discrete SAC updates."""

from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pytest
import torch
from torch.distributions import Categorical

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "test/diagnostic"), str(ROOT / "test/verification")]
from hierarchy_rl import PlacementPolicy, Transition
from hierarchy_rl_learners import (
    PPO,
    ReplayTransition,
    SAC,
    clipped_policy_loss,
    generalized_advantage,
    make_replay,
    soft_value,
)
from placer.learning.hierarchy_transformer import HierarchyTransformer
from test_hierarchy_gnn import fixture


def test_replay_retained_rewards_and_terminal_catalog_are_explicit():
    batch = fixture()[-1]
    mask = torch.ones(len(batch.candidate_group) + 1, dtype=torch.bool)
    history = [
        Transition(batch, mask, 0, -10.0, dict(before=1.0, after=1.01, best=1.0, stopped=False)),
        Transition(
            batch, mask, len(mask) - 1, 10.0, dict(before=1.01, after=1.01, best=1.0, stopped=True)
        ),
    ]
    replay = make_replay(history, 1.0)
    assert [r.reward for r in replay] == [0.0, 0.0]
    assert replay[0].next_batch is batch and replay[0].next_legal is mask
    assert not replay[0].terminal and replay[1].terminal and replay[1].next_batch is None
    assert replay[1].next_context is None
    torch.testing.assert_close(replay[1].context, torch.tensor([1.01, 10.0, 0.0, 0.75]))
    history[0] = replace(
        history[0], details=dict(before=1.0, after=0.99, best=0.99, stopped=False), reward=10.0
    )
    history[1] = replace(
        history[1], details=dict(before=0.99, after=0.99, best=0.99, stopped=True), reward=0.0
    )
    assert sum(t.reward for t in make_replay(history, 1.0)) == pytest.approx(10.0)
    with pytest.raises(ValueError, match="incomplete"):
        make_replay(history[:1], 1.0)
    history[1].details["before"] = 1.1
    with pytest.raises(ValueError, match="inconsistent"):
        make_replay(history, 1.0)


def test_soft_value_masks_invalid_values_without_nan():
    legal = torch.tensor([True, False, True])
    distribution = Categorical(logits=torch.tensor([0.0, -float("inf"), 0.0]))
    value = soft_value(distribution, torch.tensor([2.0, float("nan"), 4.0]), legal, 0.1)
    assert float(value) == pytest.approx(3.0 + 0.1 * np.log(2))
    assert torch.isfinite(value)
    with pytest.raises(ValueError):
        soft_value(distribution, torch.zeros(3), legal, -1.0)


def test_gae_propagates_delayed_gain_without_bootstrapping_past_terminal():
    reward = torch.tensor([0.0, 0.0, 1.0])
    terminal = torch.tensor([False, False, True])
    advantage, targets = generalized_advantage(reward, torch.zeros(3), terminal, 1.0)
    torch.testing.assert_close(advantage, torch.ones(3))
    torch.testing.assert_close(targets, torch.ones(3))
    advantage, _ = generalized_advantage(reward, torch.zeros(3), terminal, 0.0)
    torch.testing.assert_close(advantage, reward)
    advantage, _ = generalized_advantage(
        torch.tensor([1.0, 2.0]), torch.zeros(2), torch.ones(2, dtype=torch.bool), 1.0
    )
    torch.testing.assert_close(advantage, torch.tensor([1.0, 2.0]))
    with pytest.raises(ValueError, match="complete"):
        generalized_advantage(reward, torch.zeros(3), torch.zeros(3, dtype=torch.bool), 0.95)


def test_ppo_clipping_handles_both_advantage_signs():
    loss = clipped_policy_loss(
        torch.tensor([1.5, 0.5, 1.5, 0.5]).log(), torch.tensor([1.0, 1.0, -1.0, -1.0]), 0.2
    )
    torch.testing.assert_close(loss, torch.tensor([-1.2, -0.5, 1.5, 0.8]))


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_ppo_uses_saved_catalogs_and_updates_from_delayed_retained_gain(device):
    if device == "cuda:0" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.set_num_threads(1)
    torch.manual_seed(0)
    actor = PlacementPolicy(HierarchyTransformer().state_dict()).to(device)
    learner = PPO(actor)
    batch = fixture()[-1]
    legal = torch.ones(len(batch.candidate_group) + 1, dtype=torch.bool)
    legal[1] = False
    context = torch.tensor([1.0, 0.0, 0.0, 1.0])
    records = [
        ReplayTransition(batch, legal, context, 0, 0.0, batch, legal, context, False, {}),
        ReplayTransition(batch, legal, context, 0, 0.2, None, None, None, True, {}),
    ]
    before = actor.model.head[-1].weight.detach().clone()
    result = learner.update(records)
    assert all(np.isfinite(v) for v in result.values())
    assert not torch.equal(before, actor.model.head[-1].weight)
    assert records[0].details["advantage"] > 0
    assert "old_log_probability" in records[0].details
    assert learner.state_value(records[0]).item() > 0
    assert records[0].next_batch is batch and records[0].legal is legal


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_sac_uses_terminal_targets_and_updates_actor_and_independent_critics(device):
    if device == "cuda:0" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.set_num_threads(1)
    torch.manual_seed(0)
    actor = PlacementPolicy(HierarchyTransformer().state_dict()).to(device)
    learner = SAC(actor)
    batch = fixture()[-1]
    legal = torch.ones(len(batch.candidate_group) + 1, dtype=torch.bool)
    legal[1] = False
    context = torch.tensor([1.0, 0.0, 0.0, 1.0])
    record = ReplayTransition(batch, legal, context, 0, 0.2, None, None, None, True, {})
    with torch.no_grad():
        assert learner.q1(batch, context)[-1].item() == 0.0
    before_actor = {k: v.detach().clone() for k, v in actor.state_dict().items()}
    before_target = learner.target1.model.head[-1].weight.detach().clone()
    result = learner.update([record])
    assert result["mean_target"] == pytest.approx(0.2)
    assert result["critic_td_rmse"] == pytest.approx(0.2)
    assert all(np.isfinite(v) for v in result.values())
    assert any(
        not torch.equal(value, before_actor[key]) for key, value in actor.state_dict().items()
    )
    assert not torch.equal(learner.q1.model.head[0].weight, learner.q2.model.head[0].weight)
    assert not torch.equal(learner.target1.model.head[-1].weight, before_target)
    assert all(p.grad is None for p in learner.target1.parameters())
    next_record = replace(
        record, terminal=False, reward=0.0, next_batch=batch, next_legal=legal, next_context=context
    )
    assert all(np.isfinite(v) for v in learner.update([next_record]).values())
