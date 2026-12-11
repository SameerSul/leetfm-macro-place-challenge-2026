"""The recovery-data comparison must preserve baseline coverage and sealed splits."""

from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "diagnostic"))
from run_hierarchy_ownership_trial import copy_recovery_control, feedback_arms


def transition(name, x, *, recovery=False):
    return SimpleNamespace(
        details=dict(benchmark=name, recovery=recovery),
        observation=SimpleNamespace(
            local=SimpleNamespace(batch=SimpleNamespace(x=torch.full((2, 4), float(x))))
        ),
        improved=torch.tensor([False]),
    )


def test_both_arms_keep_identical_baseline_and_variant_keeps_zero_positive_private_state():
    baseline = [transition("old", 0), transition("new", 1)]
    private = [transition("new", 2, recovery=True)]
    saved = dict(train=["old"], encoder_train=["past"])
    arms = feedback_arms(saved, baseline, private, ["old", "new"], ["validation", "sealed"])
    assert arms["matched_baseline"] is baseline
    assert all(a is b for a, b in zip(baseline, arms["private_recovery"][:2]))
    assert arms["private_recovery"][-1] is private[0] and not private[0].improved.any()


@pytest.mark.parametrize(
    "bad",
    [
        "historical_encoder",
        "current_training",
        "missing_design",
        "duplicate_private",
        "old_state",
        "not_recovery",
        "heldout_private",
    ],
)
def test_data_boundary_rejects_leakage_missing_coverage_and_repeated_states(bad):
    saved = dict(train=["old"], encoder_train=["past"])
    baseline = [transition("old", 0), transition("new", 1)]
    private = [transition("new", 2, recovery=True)]
    training, evaluation = ["old", "new"], ["validation", "sealed"]
    if bad == "historical_encoder":
        saved["encoder_train"].append("sealed")
    elif bad == "current_training":
        evaluation.append("new")
    elif bad == "missing_design":
        baseline.pop()
    elif bad == "duplicate_private":
        private.append(transition("new", 2, recovery=True))
    elif bad == "old_state":
        private = [transition("new", 1, recovery=True)]
    elif bad == "not_recovery":
        private[0].details["recovery"] = False
    else:
        private = [transition("sealed", 2, recovery=True)]
    with pytest.raises(ValueError):
        feedback_arms(saved, baseline, private, training, evaluation)


@pytest.mark.parametrize("bad", [None, "hash", "parent", "settings", "updates", "sampling"])
def test_reference_control_requires_exact_frozen_lineage_and_preserves_bytes(tmp_path, bad):
    import json
    from run_hierarchy_generator import sha

    source, target = tmp_path / "source", tmp_path / "target"
    source.mkdir()
    expected = dict(
        parent_sha256="original", train=["train"], encoder_train=["train"], settings={"rank": 0}
    )
    saved = dict(
        schema=6,
        training_method="private_recovery",
        private_recovery_states=7,
        training_updates=160,
        **expected,
    )
    if bad == "parent":
        saved["parent_sha256"] = "rejected"
    elif bad == "settings":
        saved["settings"] = {"rank": 1}
    elif bad == "updates":
        saved["training_updates"] = 159
    elif bad == "sampling":
        saved["settings"] = {"rank": 0, "HIER_RL_FIX_HARD_NEGATIVES": 32}
    torch.save(saved, source / "policy.pt")
    (source / "training.json").write_text(json.dumps([dict(accepted=True)] * 160))
    digest = "wrong" if bad == "hash" else sha(source / "policy.pt")
    if bad is None:
        copy_recovery_control(source, target, expected, digest)
        for name in ("policy.pt", "training.json"):
            assert (source / name).read_bytes() == (target / name).read_bytes()
    else:
        with pytest.raises(ValueError, match="reference"):
            copy_recovery_control(source, target, expected, digest)
        assert not target.exists()
