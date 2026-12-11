"""Paired training must preserve observations and isolate data from state ordering."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

import hierarchy_atomic_training as training
from hierarchy_atomic import AtomicTransition, Queries
from run_hierarchy_ownership_trial import panel_feedback_arms
from run_hierarchy_query_panels import merge_panel
from test_hierarchy_atomic import fixture


@pytest.mark.parametrize("separate", [False, True])
def test_state_order_can_be_independent_of_label_dependent_row_draws(monkeypatch, separate):
    class Policy(nn.Module):
        def __init__(self):
            super().__init__()
            self.coordinate = nn.Linear(1, 1)
            self.value = nn.Linear(1, 1)

        def clear_layout(self):
            pass

    examples = [
        SimpleNamespace(details=dict(benchmark=f"train_{n}", state=j))
        for n in range(6)
        for j in range(3)
    ]
    monkeypatch.setattr(training.const, "HIER_RL_FIX_STATES_BATCH", 2)
    histories = []
    for draws in [0, 73]:

        def update(policy, optimizer, batch, rng, **kwargs):
            rng.random(draws)
            return dict(
                accepted=True,
                drift=0.0,
                states=[(t.details["benchmark"], t.details["state"]) for t in batch],
            )

        monkeypatch.setattr(training, "guarded_update", update)
        history, _ = training.fit_feedback(
            Policy(),
            examples,
            seed=7,
            updates=8,
            frozen=False,
            state_rng=np.random.default_rng(7) if separate else None,
        )
        histories.append([r["states"] for r in history])
        assert all(("state_order" in r) == separate for r in history)
    assert (histories[0] == histories[1]) is separate


@pytest.mark.parametrize("bad", [None, "rows", "mode", "state", "action", "prefix"])
def test_panel_training_checks_original_rows_trajectories_and_paired_modes(bad):
    _, _, obs = fixture()
    group = int(obs.local.unit_group[0])
    q = Queries(torch.tensor([[0, -1, group, 0, 0]]), obs.centers[:1].clone())
    old = AtomicTransition(
        obs,
        q,
        torch.tensor([0.01], dtype=torch.float64),
        torch.tensor([True]),
        torch.tensor([True]),
        q.point.clone(),
        0,
        0.2,
        dict(benchmark="train", proposals=[dict(query=q.index[0].tolist())]),
    )
    private = deepcopy(old)
    private.details = dict(benchmark="train", recovery=True)
    private.observation.local.batch.x[:, :2] += 1
    panel = Queries(torch.tensor([[0, -1, group, 1, 0]]), obs.centers[:1].clone() + 0.01)
    outcomes = [
        dict(legal=True, gain=0.001, improved=True, repair=1.0, point=panel.point[0].numpy())
    ]
    wide = merge_panel(old, panel, outcomes, np.array([[0.001, 0.0, 0.0]]))
    dense = deepcopy(wide)
    if bad == "rows":
        dense.queries = Queries(dense.queries.index[:1], dense.queries.point[:1])
    elif bad == "mode":
        dense.queries.index[-1, 3] = 2
    elif bad == "state":
        dense.observation.local.context += 0.5
    elif bad == "action":
        dense.action = -1
    elif bad == "prefix":
        dense.gains[0] = 0.02
    call = lambda: panel_feedback_arms(
        dict(train=["train"], encoder_train=["past"]),
        [old],
        [private],
        [wide],
        [dense],
        ["train"],
        ["held", "sealed"],
    )
    if bad is None:
        result = call()
        assert result["wide_panels"][-1] is private and result["dense_panels"][-1] is private
        assert result["wide_panels"][0] is wide
        assert wide.details["panel"]["supervised_only"] is True
    else:
        with pytest.raises((ValueError, AssertionError)):
            call()
