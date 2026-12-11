"""Archived matched controls must retain their exact training lineage before reuse."""

import json
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "diagnostic"))
from run_hierarchy_data_trial import copy_reference_control
from utils import constants as const


@pytest.mark.parametrize(
    "mismatch", [None, "parent_sha256", "train", "encoder_train", "settings", "updates"]
)
def test_control_copy_preserves_bytes_and_rejects_stale_lineage(tmp_path, monkeypatch, mismatch):
    monkeypatch.setattr(const, "HIER_RL_FIX_DATA_UPDATES", 2)
    expected = dict(
        parent_sha256="selected-parent",
        train=["training"],
        encoder_train=["training"],
        settings={"rank": 0.0},
    )
    saved = dict(schema=6, training_method="signed_gain", training_updates=2, **expected)
    if mismatch == "updates":
        saved["training_updates"] = 3
    elif mismatch is not None:
        saved[mismatch] = "stale"
    source, target = tmp_path / "reference", tmp_path / "control"
    source.mkdir()
    torch.save(saved, source / "policy.pt")
    (source / "training.json").write_text(json.dumps([dict(accepted=True)] * 2))
    if mismatch is not None:
        with pytest.raises(ValueError, match="signed reference"):
            copy_reference_control(source, target, expected)
        assert not target.exists()
    else:
        copy_reference_control(source, target, expected)
        for name in ("policy.pt", "training.json"):
            assert (source / name).read_bytes() == (target / name).read_bytes()
        reference = json.loads((target / "reference.json").read_text())
        assert not reference["fitted_in_this_trial"] and not reference["candidate_initialization"]
