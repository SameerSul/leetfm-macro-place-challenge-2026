"""Masked finite-horizon learners on saved placement action catalogs."""

from copy import deepcopy
from dataclasses import dataclass, replace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from hierarchy_rl import PlacementPolicy
from utils import constants as const


def episode_context(initial, current, best, step):
    values = [
        current,
        const.HIER_RL_REWARD_SCALE * (current - best),
        const.HIER_RL_REWARD_SCALE * (initial - best),
        (const.HIER_RL_STEPS - step) / const.HIER_RL_STEPS,
    ]
    if not np.isfinite(values).all() or not 0 <= step < const.HIER_RL_STEPS:
        raise ValueError("finite context inside the episode horizon is required")
    return torch.tensor(values, dtype=torch.float32)


@dataclass
class ReplayTransition:
    batch: object
    legal: torch.Tensor
    context: torch.Tensor
    action: int
    reward: float
    next_batch: object
    next_legal: object
    next_context: object
    terminal: bool
    details: dict


def make_replay(history, initial):
    """Retained-best increments telescope; the restore bonus is not added twice."""
    records, best, previous = [], initial, initial
    if not history or len(history) > const.HIER_RL_STEPS:
        raise ValueError("a complete nonempty finite-horizon episode is required")
    for i, transition in enumerate(history):
        details = transition.details
        if (
            not np.isfinite(
                [initial, details["before"], details["after"], details["best"], transition.reward]
            ).all()
            or abs(details["before"] - previous) > 1e-9
            or details["best"] > best + 1e-9
            or not transition.legal[transition.action]
            or not transition.legal[-1]
            or (details["stopped"] and i != len(history) - 1)
        ):
            raise ValueError("inconsistent saved trajectory")
        context = episode_context(initial, details["before"], best, i)
        reward = const.HIER_RL_REWARD_SCALE * (best - details["best"])
        terminal = i == len(history) - 1
        if terminal and not details["stopped"] and len(history) != const.HIER_RL_STEPS:
            raise ValueError("an incomplete trajectory cannot be marked terminal")
        records.append(
            ReplayTransition(
                transition.batch,
                transition.legal,
                context,
                transition.action,
                reward,
                None if terminal else history[i + 1].batch,
                None if terminal else history[i + 1].legal,
                (
                    None
                    if terminal
                    else episode_context(initial, details["after"], details["best"], i + 1)
                ),
                terminal,
                dict(
                    details,
                    next_catalog=None if terminal else history[i + 1].details.get("catalog"),
                ),
            )
        )
        best, previous = details["best"], details["after"]
    expected = const.HIER_RL_REWARD_SCALE * (initial - best)
    if (
        abs(sum(t.reward for t in records) - expected) > 1e-7
        or abs(sum(t.reward for t in history) - expected) > 1e-7
    ):
        raise ValueError("retained replay reward differs from the episode objective")
    return records


def add_context(batch, context):
    context = context.to(batch.x.device)
    if batch.x.shape[1] == 20:
        torch.testing.assert_close(batch.x[:, -4:], context.expand(len(batch.x), -1))
        return batch
    if batch.x.shape[1] != 16:
        raise ValueError("expected the original macro features and optional episode context")
    return replace(batch, x=torch.cat([batch.x, context.expand(len(batch.x), -1)], dim=1))


class CandidateQ(PlacementPolicy):
    def __init__(self, state):
        state = dict(state)
        if state["input.weight"].shape[1] == 16:
            state["input.weight"] = F.pad(state["input.weight"], (0, 4))
        super().__init__(state, 20)
        self.model.head[0].reset_parameters()
        nn.init.zeros_(self.model.head[-1].weight)
        nn.init.zeros_(self.model.head[-1].bias)
        with torch.no_grad():
            self.stop_logit.zero_()
        self.stop_logit.requires_grad_(False)

    def forward(self, batch, context):
        self.clear_layout()
        values = self.model(self.bind(add_context(batch, context)))
        # Stop yields zero additional retained gain under the undiscounted finite horizon.
        return torch.cat([values, values.new_zeros(1)])


def soft_value(distribution, q, legal, temperature):
    legal = legal.to(q.device)
    if (
        q.shape != distribution.logits.shape
        or legal.shape != q.shape
        or legal.dtype != torch.bool
        or not legal[-1]
        or not np.isfinite(temperature)
        or temperature < 0
    ):
        raise ValueError("matching Q values and a legal stop mask are required")
    return (distribution.probs[legal] * (q[legal] - temperature * distribution.logits[legal])).sum()


class SAC:
    """Discrete SAC with twin candidate critics, exact masks and target networks."""

    def __init__(self, actor):
        self.actor = actor
        state = actor.model.state_dict()
        device = actor.stop_logit.device
        self.q1, self.q2 = (CandidateQ(state).to(device) for _ in range(2))
        self.target1, self.target2 = deepcopy(self.q1), deepcopy(self.q2)
        for model in (self.target1, self.target2):
            model.requires_grad_(False)
        self.critic_parameters = list(self.q1.parameters()) + list(self.q2.parameters())
        self.critic_optimizer = torch.optim.Adam(self.critic_parameters, lr=const.HIER_RL_CRITIC_LR)
        self.actor_optimizer = torch.optim.Adam(actor.parameters(), lr=const.HIER_RL_LEARNING_RATE)

    def update(self, records):
        if not records:
            raise ValueError("SAC needs saved transitions")
        actor_loss, critic_loss, errors, targets = [], [], [], []
        alpha = const.HIER_RL_ENTROPY_WEIGHT
        self.critic_optimizer.zero_grad(set_to_none=True)
        for record in records:
            target = self.actor.stop_logit.new_tensor(record.reward)
            if not record.terminal:
                with torch.no_grad():
                    self.actor.clear_layout()
                    distribution = self.actor(record.next_batch, record.next_legal)
                    q = torch.minimum(
                        self.target1(record.next_batch, record.next_context),
                        self.target2(record.next_batch, record.next_context),
                    )
                    target = target + soft_value(distribution, q, record.next_legal, alpha)
            q1 = self.q1(record.batch, record.context)[record.action]
            q2 = self.q2(record.batch, record.context)[record.action]
            loss = ((q1 - target).square() + (q2 - target).square()) / len(records)
            if not torch.isfinite(loss):
                raise ValueError("nonfinite critic loss")
            loss.backward()
            critic_loss.append(float(loss.detach()))
            errors.extend([float((q1 - target).detach()), float((q2 - target).detach())])
            targets.append(float(target))
        nn.utils.clip_grad_norm_(
            self.critic_parameters, const.HIER_RL_GRAD_NORM, error_if_nonfinite=True
        )
        self.critic_optimizer.step()
        self.actor_optimizer.zero_grad(set_to_none=True)
        for record in records:
            with torch.no_grad():
                q = torch.minimum(
                    self.q1(record.batch, record.context), self.q2(record.batch, record.context)
                )
            self.actor.clear_layout()
            distribution = self.actor(record.batch, record.legal)
            loss = -soft_value(distribution, q, record.legal, alpha) / len(records)
            if not torch.isfinite(loss):
                raise ValueError("nonfinite actor loss")
            loss.backward()
            actor_loss.append(float(loss.detach()))
        nn.utils.clip_grad_norm_(
            self.actor.parameters(), const.HIER_RL_GRAD_NORM, error_if_nonfinite=True
        )
        self.actor_optimizer.step()
        with torch.no_grad():
            for target_model, model in ((self.target1, self.q1), (self.target2, self.q2)):
                for target, parameter in zip(target_model.parameters(), model.parameters()):
                    target.lerp_(parameter, const.HIER_RL_TARGET_RATE)
        for model in (self.actor, self.q1, self.q2, self.target1, self.target2):
            model.clear_layout()
        return dict(
            actor_loss=sum(actor_loss),
            critic_loss=sum(critic_loss),
            critic_td_rmse=float(np.sqrt(np.mean(np.square(errors)))),
            mean_target=float(np.mean(targets)),
        )

    def state_dict(self):
        return dict(
            q1=self.q1.state_dict(),
            q2=self.q2.state_dict(),
            target1=self.target1.state_dict(),
            target2=self.target2.state_dict(),
            critic_optimizer=self.critic_optimizer.state_dict(),
            actor_optimizer=self.actor_optimizer.state_dict(),
        )


def generalized_advantage(rewards, values, terminal, lam):
    if (
        rewards.ndim != 1
        or values.shape != rewards.shape
        or terminal.shape != rewards.shape
        or terminal.dtype != torch.bool
        or not len(rewards)
        or not terminal[-1]
        or not 0 <= lam <= 1
        or not torch.isfinite(rewards).all()
        or not torch.isfinite(values).all()
    ):
        raise ValueError("finite complete trajectories and lambda in [0,1] are required")
    advantages = torch.zeros_like(values)
    running = values.new_zeros(())
    for i in reversed(range(len(values))):
        next_value = values[i + 1] if i + 1 < len(values) and not terminal[i] else 0.0
        delta = rewards[i] + next_value - values[i]
        running = delta + lam * (~terminal[i]) * running
        advantages[i] = running
    return advantages, advantages + values


def clipped_policy_loss(log_ratio, advantages, epsilon):
    ratio = log_ratio.exp()
    return -torch.minimum(ratio * advantages, ratio.clamp(1 - epsilon, 1 + epsilon) * advantages)


class PPO:
    """Clipped on-policy updates use the exact saved menus and finite-horizon GAE."""

    def __init__(self, actor):
        self.actor = actor
        self.value = CandidateQ(actor.model.state_dict()).to(actor.stop_logit.device)
        self.actor_optimizer = torch.optim.Adam(actor.parameters(), lr=const.HIER_RL_LEARNING_RATE)
        self.value_optimizer = torch.optim.Adam(self.value.parameters(), lr=const.HIER_RL_CRITIC_LR)

    def state_value(self, record):
        values = self.value(record.batch, record.context)
        return values[record.legal.to(values.device)].mean()

    def update(self, records):
        old_logp, old_values = [], []
        with torch.no_grad():
            for record in records:
                self.actor.clear_layout()
                distribution = self.actor(record.batch, record.legal)
                old_logp.append(
                    distribution.log_prob(
                        torch.tensor(record.action, device=distribution.logits.device)
                    )
                )
                old_values.append(self.state_value(record))
        old_logp, old_values = torch.stack(old_logp), torch.stack(old_values)
        rewards = old_values.new_tensor([r.reward for r in records])
        terminal = torch.tensor(
            [r.terminal for r in records], dtype=torch.bool, device=old_values.device
        )
        advantages, targets = generalized_advantage(
            rewards, old_values, terminal, const.HIER_RL_GAE_LAMBDA
        )
        for i, record in enumerate(records):
            record.details.update(
                old_log_probability=float(old_logp[i]),
                old_value=float(old_values[i]),
                advantage=float(advantages[i]),
                return_target=float(targets[i]),
            )
        actor_losses, value_losses, kls, clipped = [], [], [], []
        for _ in range(const.HIER_RL_PPO_EPOCHS):
            self.actor_optimizer.zero_grad(set_to_none=True)
            self.value_optimizer.zero_grad(set_to_none=True)
            for i, record in enumerate(records):
                self.actor.clear_layout()
                distribution = self.actor(record.batch, record.legal)
                logp = distribution.log_prob(
                    torch.tensor(record.action, device=distribution.logits.device)
                )
                log_ratio = logp - old_logp[i]
                actor_loss = (
                    clipped_policy_loss(log_ratio, advantages[i], const.HIER_RL_PPO_CLIP)
                    - const.HIER_RL_ENTROPY_WEIGHT * distribution.entropy()
                ) / len(records)
                value_loss = 0.5 * (self.state_value(record) - targets[i]).square() / len(records)
                if not torch.isfinite(actor_loss + value_loss):
                    raise ValueError("nonfinite PPO update")
                actor_loss.backward()
                value_loss.backward()
                actor_losses.append(float(actor_loss.detach()))
                value_losses.append(float(value_loss.detach()))
                kls.append(float((log_ratio.exp() - 1 - log_ratio).detach()))
                clipped.append(abs(float(log_ratio.detach().exp()) - 1) > const.HIER_RL_PPO_CLIP)
            nn.utils.clip_grad_norm_(
                self.actor.parameters(), const.HIER_RL_GRAD_NORM, error_if_nonfinite=True
            )
            nn.utils.clip_grad_norm_(
                self.value.parameters(), const.HIER_RL_GRAD_NORM, error_if_nonfinite=True
            )
            self.actor_optimizer.step()
            self.value_optimizer.step()
        self.actor.clear_layout()
        self.value.clear_layout()
        return dict(
            actor_loss=sum(actor_losses) / const.HIER_RL_PPO_EPOCHS,
            value_loss=sum(value_losses) / const.HIER_RL_PPO_EPOCHS,
            approximate_kl=float(np.mean(kls)),
            clip_fraction=float(np.mean(clipped)),
            advantage_mean=float(advantages.mean()),
        )

    def state_dict(self):
        return dict(
            value=self.value.state_dict(),
            value_optimizer=self.value_optimizer.state_dict(),
            actor_optimizer=self.actor_optimizer.state_dict(),
        )
