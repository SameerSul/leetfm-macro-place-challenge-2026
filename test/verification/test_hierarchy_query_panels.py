"""Paired local panels preserve budgets, original observations and trajectories."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from hierarchy_atomic import AtomicTransition, Queries
import run_hierarchy_query_panels as panels_module
from run_hierarchy_query_panels import (
    ComponentEpisode,
    merge_panel,
    panel_queries,
    position_key,
    scalar_reference_rows,
)


@pytest.mark.parametrize("count", [1, 7, 8, 63, 64, 129])
def test_panels_match_modes_and_budget_with_distinct_source_patterns(count):
    obs = SimpleNamespace(
        boxes=torch.tensor([[0.0, 0.0, 1.0, 1.0]] * count),
        local=SimpleNamespace(unit_group=torch.arange(count) % 3),
    )
    panels = panel_queries(obs, np.random.default_rng(0))
    wide, dense = [panels[a].index for a in ("wide", "dense")]
    assert 0 < len(wide) == len(dense) <= 64
    assert len(torch.unique(wide[:, 0])) == len(wide)
    assert len(torch.unique(dense, dim=0)) == len(dense)
    torch.testing.assert_close(wide[:, 3].sort().values, dense[:, 3].sort().values)
    assert torch.all(wide[:, 1] == -1) and torch.all(dense[:, 1] == -1)
    assert torch.all(wide[:, 4] == 0) and torch.all(dense[:, 4] == 0)
    assert torch.all(wide[:, 2] == obs.local.unit_group[wide[:, 0]])
    assert torch.all(dense[:, 2] == obs.local.unit_group[dense[:, 0]])
    again = panel_queries(obs, np.random.default_rng(0))
    torch.testing.assert_close(again["dense"].index, dense, rtol=0, atol=0)


def test_panels_exclude_invalid_local_boxes_and_reject_empty_pools():
    obs = SimpleNamespace(
        boxes=torch.tensor([[1.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]]),
        local=SimpleNamespace(unit_group=torch.tensor([0, 1])),
    )
    panels = panel_queries(obs, np.random.default_rng(0))
    assert all(torch.all(q.index[:, 0] == 1) for q in panels.values())
    obs.boxes[1] = obs.boxes[0]
    with pytest.raises(ValueError, match="eligible complete"):
        panel_queries(obs, np.random.default_rng(0))


def test_merging_adds_supervision_without_replacing_original_trajectory():
    q = Queries(torch.tensor([[0, -1, 0, 0, 0]]), torch.tensor([[0.2, 0.3]], dtype=torch.float64))
    old = AtomicTransition(
        SimpleNamespace(version=2),
        q,
        torch.tensor([0.01], dtype=torch.float64),
        torch.tensor([True]),
        torch.tensor([True]),
        q.point.clone(),
        0,
        0.2,
        dict(
            benchmark="training",
            before=1.0,
            after=0.99,
            indices=[7],
            targets=[[2.0, 3.0]],
            proposals=[dict(query=q.index[0].tolist())],
        ),
    )
    panel = Queries(
        torch.tensor([[0, -1, 0, 1, 0], [1, -1, 0, 2, 0]]),
        torch.tensor([[0.4, 0.5], [0.6, 0.7]], dtype=torch.float64),
    )
    outcomes = [
        dict(gain=0.02, legal=True, improved=True, repair=0.5, point=np.array([0.3, 0.4])),
        dict(gain=0.0, legal=False, improved=False, repair=0.0, point=np.array([0.6, 0.7])),
    ]
    added = merge_panel(old, panel, outcomes, np.array([[0.01, 0.02, -0.01], [0, 0, 0]]))
    assert (
        added.observation is old.observation
        and added.action == old.action
        and added.reward == old.reward
    )
    for key in ["benchmark", "before", "after", "indices", "targets"]:
        assert added.details[key] == old.details[key]
    assert len(old.queries.index) == len(old.details["proposals"]) == 1
    assert len(added.queries.index) == len(added.details["proposals"]) == 3
    torch.testing.assert_close(added.queries.point[0], old.queries.point[0], rtol=0, atol=0)
    assert added.details["panel"]["original_queries"] == 1
    assert added.details["panel"]["component_eligible"].tolist() == [True, False]
    with pytest.raises(ValueError, match="component gains"):
        merge_panel(old, panel, outcomes, np.zeros((1, 3)))


def test_scalar_audit_covers_every_admission_and_spreads_negative_checks():
    outcomes = [dict(legal=i % 5 != 0, improved=i in [1, 11, 31]) for i in range(64)]
    chosen = scalar_reference_rows(outcomes, all_legal=False)
    assert {1, 11, 31} <= set(chosen)
    assert all(outcomes[i]["legal"] for i in chosen)
    assert len([i for i in chosen if not outcomes[i]["improved"]]) == 8
    assert chosen == scalar_reference_rows(outcomes, all_legal=False)
    assert scalar_reference_rows(outcomes, all_legal=True) == [
        i for i, o in enumerate(outcomes) if o["legal"]
    ]
    assert scalar_reference_rows([dict(legal=False, improved=False)], all_legal=False) == []


def test_component_episode_resets_private_scoring_state_and_caches_canonical_terms(monkeypatch):
    episode = ComponentEpisode.__new__(ComponentEpisode)
    episode.plc = SimpleNamespace(_last_pos_cache=object())
    episode.benchmark = object()
    episode.counts = {"candidate_scores": 0}
    episode.components = {}

    def score(positions, benchmark, plc):
        assert plc._last_pos_cache is None and benchmark is episode.benchmark
        wire = float(positions.sum())
        return dict(wirelength=wire, density=2.0, congestion=3.0, proxy=wire + 2.5)

    monkeypatch.setattr(panels_module, "exact_proxy_components", score)
    for value in [0.25, 0.5]:
        positions = np.array([[value, value]], dtype=np.float64)
        actual = episode.score(positions, "candidate_scores")
        np.testing.assert_array_equal(
            episode.components[position_key(positions)], [2 * value, 1.0, 1.5]
        )
        assert actual == episode.components[position_key(positions)].sum()
    assert episode.counts["candidate_scores"] == 2 and len(episode.components) == 2
    monkeypatch.setattr(
        panels_module, "exact_proxy_components", lambda *args: dict(proxy=float("nan"))
    )
    with pytest.raises(ValueError, match="nonfinite"):
        episode.score(positions, "candidate_scores")


@pytest.mark.parametrize(
    "kind",
    [
        "soft_overlap",
        "unmoved_hard_overlap",
        "touch",
        "rounding_overlap",
        "fixed",
        "nonfinite",
        "shape",
        "bounds",
    ],
)
def test_complete_panel_api_check_matches_scalar_validation(kind):
    from macro_place.utils import validate_placement

    initial = torch.tensor([[1.0, 1.0], [3.0, 1.0], [5.0, 1.0], [7.0, 1.0]])
    benchmark = SimpleNamespace(
        num_macros=4,
        num_hard_macros=3,
        macro_sizes=torch.ones((4, 2)),
        macro_positions=initial,
        macro_fixed=torch.tensor([False, False, False, kind == "fixed"]),
        canvas_width=10.0,
        canvas_height=3.0,
    )
    trial = initial.numpy().copy()
    if kind == "soft_overlap":
        trial[3] = trial[0]
    elif kind == "unmoved_hard_overlap":
        trial[3, 0] += 0.25
        trial[2] = trial[1]
    elif kind in ("touch", "rounding_overlap"):
        trial[1, 0] = 2.0
        if kind == "rounding_overlap":
            trial[1, 0] = np.nextafter(np.float32(2), np.float32(0))
    elif kind == "fixed":
        trial[3, 0] += 0.01
    elif kind == "nonfinite":
        trial[3, 0] = np.nan
    elif kind == "shape":
        trial = trial[:-1]
    elif kind == "bounds":
        trial[3, 0] = np.nextafter(np.float32(0.5), np.float32(0))
    expected = validate_placement(torch.from_numpy(trial).float(), benchmark)[0]
    assert expected == (kind in ("soft_overlap", "touch"))
    assert panels_module.api_candidate_legal(trial, benchmark, np.arange(3)) == expected
