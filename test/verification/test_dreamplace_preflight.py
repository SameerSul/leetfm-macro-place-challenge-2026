import sys
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "dreamplace"))
sys.path.insert(0, str(ROOT / "src"))

import dreamplace_bridge.run_bridge as bridge
from dreamplace_bridge.run_bridge import (
    _cache_key,
    _default_dreamplace_config,
    _temporary_fixed_sig,
    _write_cache,
    dreamplace_design_name,
    run_dreamplace,
)
from dreamplace_bridge.pb_to_bookshelf import extract_bookshelf_data
from preflight import DEFAULT_BUILD_ROOT, RUNTIME_FILES, probe, verify_runtime, verify_toolchain


def test_toolchain_archive_drift_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr("preflight.ROOT", tmp_path)
    lock = tmp_path / "scripts/dreamplace/environment-linux-64.lock"
    lock.parent.mkdir(parents=True)
    package = {"url": "https://conda.anaconda.org/conda-forge/linux-64/example.conda", "md5": "abc"}
    lock.write_text(f"@EXPLICIT\n{package['url']}#{package['md5']}\n")
    build = tmp_path / "build"
    metadata = build / "mamba/envs/dptool/conda-meta/example.json"
    metadata.parent.mkdir(parents=True)
    metadata.write_text(json.dumps(package))
    verify_toolchain(build)
    package["md5"] = "changed"
    metadata.write_text(json.dumps(package))
    with pytest.raises(RuntimeError, match="toolchain differs"):
        verify_toolchain(build)


def test_preflight_rejects_install_only_runtime_changes(tmp_path):
    source, build = tmp_path / "source", tmp_path / "build"
    for rel in RUNTIME_FILES:
        for root in (source, build / "install"):
            path = root / "dreamplace" / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("# matching runtime\n")
    verify_runtime(source, build)
    installed = build / "install/dreamplace/PlaceObj.py"
    installed.write_text("# untracked install edit\n")
    with pytest.raises(RuntimeError, match="source/install mismatch: PlaceObj.py"):
        verify_runtime(source, build)
    installed.unlink()
    with pytest.raises(FileNotFoundError):
        verify_runtime(source, build)


def test_install_import_patch_uses_explicit_directory_and_checks_without_writing(tmp_path):
    from scripts.patch_dreamplace_install import main, PATCHES

    rel, bad, good = PATCHES[0]
    path = tmp_path / "dreamplace" / rel
    path.parent.mkdir(parents=True)
    path.write_text(bad + "\n")
    args = ["--install-dir", str(tmp_path)]
    with pytest.raises(RuntimeError, match="stale"):
        main([*args, "--check"])
    assert path.read_text() == bad + "\n"
    assert main(args) == main([*args, "--check"]) == 0
    assert path.read_text() == good + "\n"
    path.unlink()
    with pytest.raises(FileNotFoundError):
        main([*args, "--check"])


def test_legacy_env_cannot_disable_iccad2023_bb_nesterov(monkeypatch):
    monkeypatch.setenv("HIER_DREAMPLACE_BB", "0")
    cfg = _default_dreamplace_config("design.aux", "results")

    assert cfg["macro_place_flag"] == 1
    assert cfg["use_bb"] == 1
    assert cfg["global_place_stages"][0]["optimizer"] == "nesterov"


@pytest.mark.parametrize("gpu", [False, True])
def test_legacy_env_cannot_disable_dreamplace_cache_reads(tmp_path, monkeypatch, gpu):
    benchmark_dir = tmp_path / "benchmark"
    benchmark_dir.mkdir()
    scratch_root = tmp_path / "scratch"
    design = dreamplace_design_name(benchmark_dir)
    work_dir = scratch_root / design
    work_dir.mkdir(parents=True)
    key = _cache_key(
        benchmark_dir.resolve(),
        iterations=200,
        random_seed=1000,
        num_threads=4,
        soft_macros_movable=False,
        random_center_init=False,
        gpu=gpu,
    )
    expected_hard = np.array([[1.0, 2.0]], dtype=np.float64)
    expected_soft = np.array([[3.0, 4.0]], dtype=np.float64)
    _write_cache(work_dir, key, expected_hard, expected_soft)
    monkeypatch.setenv("HIER_DREAMPLACE_CACHE", "0")
    monkeypatch.setenv("DREAMPLACE_GPU", str(int(not gpu)))
    monkeypatch.setattr(bridge.const, "DREAMPLACE_GPU", gpu)
    monkeypatch.setattr(bridge, "is_available", lambda: True)

    hard, soft = run_dreamplace(
        str(benchmark_dir),
        scratch_root=str(scratch_root),
        return_full=True,
    )

    np.testing.assert_array_equal(hard, expected_hard)
    np.testing.assert_array_equal(soft, expected_soft)


def test_grouped_cache_only_reuses_the_same_bookshelf_groups(tmp_path, monkeypatch):
    groups = [["a", "b"], ["c", "d"]]
    work_dir = tmp_path / "scratch" / tmp_path.name
    work_dir.mkdir(parents=True)
    key = _cache_key(tmp_path, 200, 1000, 4, False, False, group_sig=bridge._group_sig(groups, 4))
    expected = np.arange(8, dtype=np.float64).reshape(4, 2)
    _write_cache(work_dir, key, expected, np.empty((0, 2)))
    monkeypatch.setattr(bridge, "is_available", lambda: True)
    monkeypatch.setattr(bridge.const, "DREAMPLACE_GPU", False)

    def stop_at_conversion(*args, **kwargs):
        raise RuntimeError("cache miss")

    monkeypatch.setattr(bridge, "convert", stop_at_conversion)
    options = {"benchmark_dir": tmp_path, "scratch_root": work_dir.parent, "plc": object()}
    np.testing.assert_array_equal(run_dreamplace(**options, cluster_groups=groups, group_weight=4), expected)
    for changed_groups, weight in (
        ([["a", "c"], ["b", "d"]], 4),
        ([["b", "a"], ["c", "d"]], 4),
        (groups[::-1], 4),
        (groups, 8),
    ):
        with pytest.raises(RuntimeError, match="cache miss"):
            run_dreamplace(**options, cluster_groups=changed_groups, group_weight=weight)


def test_dreamplace_gpu_config_and_cache_are_separate(tmp_path):
    common = dict(
        benchmark_dir=tmp_path,
        iterations=300,
        random_seed=1000,
        num_threads=2,
        soft_macros_movable=True,
        random_center_init=False,
    )
    cpu = _cache_key(**common)
    assert cpu == _cache_key(**common, gpu=False)
    assert cpu != _cache_key(**common, gpu=True)
    for gpu in (False, True):
        config = _default_dreamplace_config("design.aux", "results", gpu=gpu)
        assert config["gpu"] == int(gpu)
        assert config["deterministic_flag"] == config["use_bb"] == 1


def test_dreamplace_rejects_invalid_gpu_setting(monkeypatch):
    monkeypatch.setattr(bridge.const, "DREAMPLACE_GPU", "auto")
    with pytest.raises(ValueError, match="DREAMPLACE_GPU must be"):
        run_dreamplace("unused")


def test_recursive_prototype_cache_signature_covers_fixed_state_and_grouping():
    fixed = {"hard/a": (10.0, 20.0)}
    base = _temporary_fixed_sig(fixed, [["hard/a", "soft/b"]], 8)

    assert base != _temporary_fixed_sig({"hard/a": (11.0, 20.0)}, [["hard/a", "soft/b"]], 8)
    assert base != _temporary_fixed_sig(fixed, [["hard/a", "soft/c"]], 8)
    assert base != _temporary_fixed_sig(fixed, [["hard/a", "soft/b"]], 9)
    assert base == _temporary_fixed_sig(fixed, [["soft/b", "hard/a"]], 8)


def test_dreamplace_cache_key_covers_target_density(tmp_path):
    common = dict(
        benchmark_dir=tmp_path,
        iterations=300,
        random_seed=1000,
        num_threads=2,
        soft_macros_movable=True,
        random_center_init=False,
    )

    assert _cache_key(**common, target_density=0.70) != _cache_key(**common, target_density=0.75)


def test_bookshelf_temporary_fixed_position_makes_movable_hard_a_terminal():
    class Node:
        macro_name = None

        def __init__(self, name, pos, size=(4.0, 2.0), fixed=False):
            self._name = name
            self._pos = pos
            self._size = size
            self._fixed = fixed

        def get_name(self):
            return self._name

        def get_pos(self):
            return self._pos

        def get_width(self):
            return self._size[0]

        def get_height(self):
            return self._size[1]

        def get_fix_flag(self):
            return self._fixed

    class Plc:
        hard_macro_indices = [0, 1]
        soft_macro_indices = []
        port_indices = []
        modules_w_pins = [Node("a", (5.0, 5.0)), Node("b", (8.0, 8.0))]
        nets = {}
        mod_name_to_indices = {}

        @staticmethod
        def get_canvas_width_height():
            return 100.0, 80.0

    nodes, _nets, _cw, _ch, scale = extract_bookshelf_data(
        Plc(),
        temporary_fixed_positions={"a": (20.0, 30.0)},
    )
    by_name = {node.name: node for node in nodes}

    assert by_name["a"].is_terminal
    assert by_name["a"].fixed
    assert by_name["a"].x_ll == (20.0 - 2.0) * scale
    assert by_name["a"].y_ll == (30.0 - 1.0) * scale
    assert not by_name["b"].is_terminal


@pytest.mark.integration
@pytest.mark.cuda
@pytest.mark.skipif(
    not (DEFAULT_BUILD_ROOT / "install" / "dreamplace" / "Placer.py").exists(),
    reason="run scripts/dreamplace/bootstrap.sh all to install DREAMPlace",
)
def test_dreamplace_native_extensions_match_pinned_python_abi():
    ok, detail = probe(DEFAULT_BUILD_ROOT)

    assert ok, detail
