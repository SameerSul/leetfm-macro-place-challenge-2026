"""Episode-context compatibility and learning checks."""

from pathlib import Path
import hashlib
import json
import sys
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "test/diagnostic"), str(ROOT / "test/verification")]
from hierarchy_rl import PlacementEpisode, PlacementPolicy
from placer.learning.hierarchy_transformer import HierarchyTransformer
from run_hierarchy_rl_trials import (
    CONTEXT,
    ContextEpisode,
    ContextPolicy,
    make_policy,
    read_controls,
)
from test_hierarchy_gnn import fixture
from utils import constants as const


def test_episode_context_exposes_score_best_and_remaining_budget(monkeypatch):
    batch = fixture()[-1]
    original = batch.x.clone()
    monkeypatch.setattr(PlacementEpisode, "observe", lambda self, rng: SimpleNamespace(batch=batch))
    env = ContextEpisode.__new__(ContextEpisode)
    env.current_score, env.best_score, env.initial_score, env.version = 1.2002, 1.2, 1.2001, 2
    result = env.observe(None).batch.x
    torch.testing.assert_close(result[:, :16], original)
    expected = torch.tensor([1.2002, 0.2, 0.1, (const.HIER_RL_STEPS - 2) / const.HIER_RL_STEPS])
    torch.testing.assert_close(result[:, -4:], expected.expand(len(result), -1))


def test_context_starts_from_parent_and_can_learn_state_dependent_stop():
    torch.manual_seed(0)
    torch.set_num_threads(1)
    state = HierarchyTransformer().state_dict()
    base = PlacementPolicy(state)
    policy = ContextPolicy(state)
    batch = fixture()[-1]
    legal = torch.ones(len(batch.candidate_group) + 1, dtype=torch.bool)
    original = base(batch, legal).probs.detach()
    batch.x = torch.cat(
        [batch.x, torch.tensor([[1.2, 0.2, 0.1, 0.5]]).expand(len(batch.x), -1)], dim=1
    )
    torch.testing.assert_close(policy(batch, legal).probs, original, atol=1e-6, rtol=1e-5)
    loss = -policy(batch, legal).log_prob(torch.tensor(0))
    loss.backward()
    assert policy.model.input.weight.grad[:, -len(CONTEXT) :].abs().sum() > 0
    assert policy.stop_context.grad.abs().sum() > 0
    before = policy(batch, legal).probs[-1].item()
    with torch.no_grad():
        policy.stop_context[1] = 1.0
    assert policy(batch, legal).probs[-1].item() > before


def test_context_conversion_preserves_a_retained_stop_scalar():
    policy = PlacementPolicy(HierarchyTransformer().state_dict())
    with torch.no_grad():
        policy.stop_logit.fill_(0.7)
    saved = dict(schema=3, context=False, policy=policy.state_dict())
    upgraded = make_policy(saved, "cpu", context=True)
    assert float(upgraded.stop_logit) == pytest.approx(0.7)
    with pytest.raises(ValueError, match="silently lose"):
        make_policy(dict(schema=3, context=True), "cpu", context=False)


def test_cached_controls_require_the_same_parent_settings_and_native_cohort(tmp_path):
    data = (ROOT / "src/utils/constants.py").read_bytes()
    settings = tmp_path / "source_snapshot/src/utils/constants.py"
    settings.parent.mkdir(parents=True)
    settings.write_bytes(data)
    manifest = dict(
        parent_sha256="parent",
        train=["train"],
        validation=["held"],
        seeds=[0, 1],
        episodes_per_training_design=4,
        steps=4,
        actions=16,
        source_sha256={
            "src/utils/constants.py": hashlib.sha256(data).hexdigest(),
            **{
                relative: "same"
                for relative in ("src/placer/learning/hierarchy_data.py",
                                 "src/placer/learning/hierarchy_transformer.py",
                                 "test/diagnostic/run_hierarchy_rl.py")
            },
        },
    )
    row = dict(
        benchmark="held",
        after=1.0,
        valid=True,
        contract_passed=True,
        scalar_verified=True,
        overlaps=0,
    )
    arm = dict(mean_proxy=1.0, rows=[row])
    report = dict(decision="drop", parent=arm, arms=dict(control_0=arm))
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    (tmp_path / "results.json").write_text(json.dumps(report))
    assert read_controls(tmp_path, manifest)["parent"] == arm
    (tmp_path / "results.json").write_text(
        json.dumps(dict(report, parent=dict(arm, mean_proxy=0.9)))
    )
    with pytest.raises(ValueError, match="native means"):
        read_controls(tmp_path, manifest)
    (tmp_path / "results.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="parent_sha256"):
        read_controls(tmp_path, dict(manifest, parent_sha256="different"))
    settings.write_bytes(
        data.replace(b"HIER_RL_LEARNING_RATE = 0.0001", b"HIER_RL_LEARNING_RATE = 0.0002")
    )
    changed = dict(manifest, source_sha256=dict(manifest["source_sha256"]))
    changed["source_sha256"]["src/utils/constants.py"] = hashlib.sha256(
        settings.read_bytes()
    ).hexdigest()
    (tmp_path / "manifest.json").write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="different REINFORCE settings"):
        read_controls(tmp_path, changed)
