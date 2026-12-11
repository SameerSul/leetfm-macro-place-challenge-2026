"""Ownership draw splits freeze before capture and keep test sources out of placement."""

from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "diagnostic"))
import prepare_hierarchy_repair_designs as prepare


def test_ownership_draws_are_deterministic_disjoint_and_cover_fixed_obstacles():
    rows = prepare.ownership_configurations()
    assert rows == prepare.ownership_configurations()
    assert Counter(role for role, _ in rows) == dict(training=8, validation=4, test=4)
    assert len({cfg.name for _, cfg in rows}) == len({cfg.rng_seed for _, cfg in rows}) == 16
    original = prepare.configurations()
    assert not {cfg.name for _, cfg in rows} & {cfg.name for _, cfg in original}
    assert not {cfg.rng_seed for _, cfg in rows} & {cfg.rng_seed for _, cfg in original}
    for role in ("training", "validation", "test"):
        assert {cfg.n_fixed for r, cfg in rows if r == role} == {0, 2}


def test_all_splits_and_configs_are_saved_before_generation_and_tests_never_capture(
    tmp_path, monkeypatch
):
    output = tmp_path / "draws"
    monkeypatch.setattr(sys, "argv", ["prepare", "--ownership", "--out", str(output)])
    monkeypatch.setattr(prepare, "configure_training", lambda: None)
    monkeypatch.setattr(prepare, "configure_scoring", lambda: None)
    monkeypatch.setattr(prepare.generator, "OUT", prepare.generator.OUT)
    captured = []

    def generate(cfg):
        manifest = json.loads((output / "manifest.json").read_text())
        assert manifest["status"] == "generating" and len(manifest["configs"]) == 16
        assert (
            len(manifest["training"]) == 8
            and len(manifest["validation"]) == len(manifest["test_family"]) == 4
        )
        source = prepare.generator.OUT / "testcases" / cfg.name
        source.mkdir(parents=True)
        (source / "netlist.pb.txt").write_text(f"graph {cfg.name} seed {cfg.rng_seed}")
        (source / "initial.plc").write_text(f"positions {cfg.name}")

    def capture(out, sources):
        manifest = json.loads((out / "manifest.json").read_text())
        assert manifest["status"] == "generated_splits_frozen"
        assert len(manifest["input_sha256"]) == 32
        assert set(sources) == set(manifest["training"] + manifest["validation"])
        assert not set(sources) & set(manifest["test_family"])
        captured.extend(sources)

    monkeypatch.setattr(prepare.generator, "generate", generate)
    monkeypatch.setattr(prepare, "capture_sources", capture)
    prepare.main()
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["status"] == "baselines_captured" and len(captured) == 12
    assert manifest["learned_model_evaluations"] == 0
    assert not set(manifest["captured_names"]) & set(manifest["test_family"])
