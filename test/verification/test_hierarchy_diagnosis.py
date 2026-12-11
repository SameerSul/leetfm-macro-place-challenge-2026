"""Check diagnostic attribution, replay math and controlled update ablations."""

from copy import deepcopy
from dataclasses import asdict
from itertools import combinations
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal, kl_divergence

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "test/diagnostic"), str(ROOT / "test/verification")]
from diagnose_hierarchy_global import (
    component_update,
    gaussian_kl,
    make_optimizer,
    restore_transition,
    trace_summary,
)
from diagnose_hierarchy_geometry import TemplatesEpisode
from hierarchy_generator import GeneratedTransition, generator_ppo_update
from hierarchy_global import GlobalEpisode, Proposal, complete_net_weights
from placer.learning.hierarchy_data import Candidate
from test_hierarchy_global import global_environment, global_observation


def test_saved_observation_roundtrip_restores_runtime_types():
    env, field = global_environment()
    obs = global_observation(env, field)
    t = GeneratedTransition(obs, 0, torch.zeros((len(obs.local.units), 2)), 0.1, 0.0, 0.0, {})
    restored = restore_transition(asdict(t))
    assert type(restored.observation) is type(obs)
    assert type(restored.observation.local.batch) is type(obs.local.batch)
    torch.testing.assert_close(restored.observation.weights, obs.weights)
    torch.testing.assert_close(restored.raw, t.raw)


def test_reward_attribution_uses_the_best_remaining_template_at_the_same_state():
    rows = [
        dict(
            trace=[
                dict(
                    before=1.0,
                    after=0.99,
                    kind="swap_local",
                    proposals=[
                        dict(score=0.99, admitted=True, kind="swap_local"),
                        dict(score=0.995, admitted=True, kind="generated"),
                    ],
                ),
                dict(
                    before=0.99,
                    after=0.97,
                    kind="generated",
                    proposals=[
                        dict(score=0.98, admitted=True, kind="swap_local"),
                        dict(score=0.97, admitted=True, kind="generated"),
                    ],
                ),
            ]
        )
    ]
    result = trace_summary(rows)
    np.testing.assert_allclose(result["immediate_gain"], 0.03)
    np.testing.assert_allclose(result["marginal_learned_gain"], 0.01)
    assert result["template_wins"] == result["learned_wins"] == 1 and result["exact_scores"] == 4


def test_analytic_joint_gaussian_kl_matches_distribution_reference():
    old_mean = torch.tensor([[0.0, 0.1], [0.2, 0.3]])
    old_std = torch.full((2, 2), 0.15)
    new_mean = old_mean + 0.02
    new_std = old_std * 1.1
    mask = torch.tensor([[True, False], [True, True]])
    expected = kl_divergence(Normal(old_mean, old_std), Normal(new_mean, new_std))[mask].sum()
    torch.testing.assert_close(gaussian_kl(old_mean, old_std, new_mean, new_std, mask), expected)


class TinyPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.stop_logit = nn.Parameter(torch.zeros(()))
        self.model = nn.Linear(1, 2)
        self.coordinate_head = nn.Linear(2, 2)
        self.value_head = nn.Linear(2, 1)

    def clear_layout(self):
        pass

    def forward(self, observation):
        h = self.model(observation.x)
        mean = self.coordinate_head(h).reshape(1, 2)
        return Normal(mean, torch.ones_like(mean)), self.value_head(h).squeeze()

    def action_statistics(self, observation, action, raw, prediction=None):
        normal, value = self(observation) if prediction is None else prediction
        return normal.log_prob(raw).sum(), normal.entropy().mean(), value


def toy_history(policy):
    obs = SimpleNamespace(
        x=torch.ones(1),
        local=SimpleNamespace(bounds=torch.tensor([[-1.0, -1.0, 1.0, 1.0]])),
        cross_bounds=torch.empty((0, 4)),
    )
    with torch.no_grad():
        prediction = policy(obs)
        raw = prediction[0].loc + 0.1
        logp, _, value = policy.action_statistics(obs, 0, raw, prediction)
    return [GeneratedTransition(obs, 0, raw, 0.1, float(logp), float(value), {})]


def test_instrumented_full_update_matches_the_actual_training_helper():
    torch.manual_seed(4)
    original = TinyPolicy()
    instrumented = deepcopy(original)
    history = toy_history(original)
    generator_ppo_update(original, make_optimizer(original), history)
    metrics = component_update(instrumented, make_optimizer(instrumented), history, "full")
    for key, value in original.state_dict().items():
        torch.testing.assert_close(value, instrumented.state_dict()[key], rtol=0, atol=0)
    assert metrics[-1]["mean_joint_kl"] > 0


def test_critic_only_update_can_change_policy_through_the_shared_encoder():
    torch.manual_seed(4)
    policy = TinyPolicy()
    history = toy_history(policy)
    head = deepcopy(policy.coordinate_head.state_dict())
    metrics = component_update(policy, make_optimizer(policy), history, "critic")
    for key, value in head.items():
        torch.testing.assert_close(value, policy.coordinate_head.state_dict()[key], rtol=0, atol=0)
    assert metrics[-1]["mean_joint_kl"] > 0


def test_pairwise_routing_bias_can_alias_different_hypernets():
    def graph(nets, weights):
        lengths = np.array([len(n) for n in nets])
        return SimpleNamespace(
            module_to_placement={i: i for i in range(4)},
            wl_cache=dict(
                net_starts=np.r_[0, np.cumsum(lengths[:-1])],
                net_lengths=lengths,
                ref_idx=np.concatenate(nets),
                net_weights=np.array(weights),
            ),
        )

    hyper = graph([[0, 1, 2, 3]], [3.0])
    pairs = list(combinations(range(4), 2))
    pairwise = graph(pairs, [1.0] * len(pairs))
    np.testing.assert_array_equal(
        complete_net_weights(hyper, np.arange(4), 4),
        complete_net_weights(pairwise, np.arange(4), 4),
    )
    x = np.arange(4, dtype=float)
    hyper_hpwl = 3 * (x.max() - x.min())
    pair_hpwl = sum(abs(x[i] - x[j]) for i, j in pairs)
    assert hyper_hpwl == 9 and pair_hpwl == 10


def test_template_control_excludes_every_generated_coordinate_proposal(monkeypatch):
    kinds = [
        "generated",
        "swap_local",
        "relocation_external",
        "swap_external",
        "relocation_transfer",
        "swap_transfer",
    ]
    proposals = [
        Proposal(Candidate(np.array([0]), np.array([[1.0, 1.0]]), kind, 0), {}, {})
        for kind in kinds
    ]
    monkeypatch.setattr(GlobalEpisode, "proposals", lambda *args: iter(proposals))
    env = TemplatesEpisode.__new__(TemplatesEpisode)
    assert [p.candidate.kind for p in env.proposals(None, None)] == [
        "swap_local",
        "swap_external",
        "swap_transfer",
    ]
