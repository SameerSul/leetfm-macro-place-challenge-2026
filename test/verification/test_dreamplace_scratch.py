"""Solver scratch and final-coordinate cache isolation across concurrent runs."""

import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import dreamplace_bridge.run_bridge as bridge


def test_parallel_solves_use_their_own_solver_files(tmp_path, monkeypatch):
    benchmark = tmp_path / "inputs" / "design"
    benchmark.mkdir(parents=True)
    scratch = tmp_path / "scratch"
    config_ready = threading.Barrier(2, timeout=10)
    outputs_ready = threading.Barrier(2, timeout=10)
    calls = []
    monkeypatch.setattr(bridge, "is_available", lambda: True)
    monkeypatch.setattr(bridge, "convert", lambda *args, **kwargs: None)

    def run_solver(cmd, **kwargs):
        cfg_path = Path(cmd[-1])
        calls.append(cfg_path)
        config_ready.wait()
        cfg = json.loads(cfg_path.read_text())
        (Path(cfg["result_dir"]) / "output").write_text(str(cfg["random_seed"]))
        outputs_ready.wait()

    def read_positions(plc, work_dir, design):
        seed = int((Path(work_dir) / "results" / "output").read_text())
        return np.full((1, 2), seed), np.empty((0, 2))

    monkeypatch.setattr(bridge.subprocess, "run", run_solver)
    monkeypatch.setattr(bridge, "read_dreamplace_positions_full", read_positions)

    def solve(seed):
        return bridge.run_dreamplace(str(benchmark), plc=object(), scratch_root=str(scratch),
                                     random_seed=seed, keep_log=(seed == 12))

    with ThreadPoolExecutor(max_workers=2) as pool:
        for seed, output in zip((11, 12), pool.map(solve, (11, 12))):
            np.testing.assert_array_equal(output, [[seed, seed]])

    assert len(set(calls)) == 2
    assert len(list(scratch.rglob("dreamplace.log"))) == 1
    assert len(list(scratch.rglob("run-*"))) == 1
    for seed in (11, 12):
        np.testing.assert_array_equal(solve(seed), [[seed, seed]])
    assert len(calls) == 2


def test_partial_cache_write_keeps_previous_archive(tmp_path, monkeypatch):
    original = np.array([[3.0, 5.0]])
    bridge._write_cache(tmp_path, "seed", original, original)
    writing = threading.Event()
    finish = threading.Event()

    def broken_save(path, **kwargs):
        Path(path).write_bytes(b"partial archive")
        writing.set()
        assert finish.wait(10)
        raise OSError("simulated full disk")

    monkeypatch.setattr(bridge.np, "savez_compressed", broken_save)
    with ThreadPoolExecutor(max_workers=1) as pool:
        publish = pool.submit(bridge._write_cache, tmp_path, "seed", original, original)
        try:
            assert writing.wait(10)
            for array in bridge._try_load_cache(tmp_path, "seed"):
                np.testing.assert_array_equal(array, original)
        finally:
            finish.set()
        publish.result()
    assert list(tmp_path.iterdir()) == [tmp_path / "cached_seed.npz"]


def test_failed_solve_releases_temporary_directory(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("conversion failed")

    monkeypatch.setattr(bridge, "is_available", lambda: True)
    monkeypatch.setattr(bridge, "convert", fail)
    scratch = tmp_path / "scratch"
    with pytest.raises(RuntimeError, match="conversion failed"):
        bridge.run_dreamplace(str(tmp_path / "design"), plc=object(), scratch_root=str(scratch))
    assert not list((scratch / "design").iterdir())
    with pytest.raises(FileNotFoundError, match="netlist.pb.txt"):
        bridge.run_dreamplace(str(tmp_path / "missing"), scratch_root=str(scratch))
