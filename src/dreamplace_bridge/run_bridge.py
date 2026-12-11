"""Run DREAMPlace through a TILOS-to-Bookshelf bridge."""

from __future__ import annotations

import hashlib
import json
import base64
import os
import subprocess
import tempfile
import threading
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Mapping, Optional

import numpy as np

HERE = Path(__file__).resolve()
REPO_ROOT = next(
    p for p in HERE.parents if (p / "pyproject.toml").exists() and (p / "macro_place").is_dir()
)
for path in (REPO_ROOT, REPO_ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from macro_place._plc import PlacementCost  # noqa: E402
from utils import constants as const  # noqa: E402

# Disk cache keyed by input files and DREAMPlace settings.
CACHE_VERSION = "v5"


def dreamplace_design_name(benchmark_dir: str | Path) -> str:
    """Return a stable, unique Bookshelf design name for a benchmark source dir."""
    benchmark_dir = Path(benchmark_dir).resolve()
    if benchmark_dir.name == "output_CT_Grouping" and benchmark_dir.parent.name == "netlist":
        return f"{benchmark_dir.parent.parent.name}_{benchmark_dir.name}"
    return benchmark_dir.name


def _file_fingerprint(p: Path) -> str:
    try:
        st = p.stat()
    except FileNotFoundError:
        return "missing"
    return f"{st.st_size}:{st.st_mtime_ns}"


def _cache_key(
    benchmark_dir: Path,
    iterations: int,
    random_seed: int,
    num_threads: int,
    soft_macros_movable: bool,
    random_center_init: bool,
    group_sig: str = "",
    temporary_fixed_sig: str = "",
    target_density: float = 0.75,
    gpu: bool = False,
) -> str:
    netlist_fp = _file_fingerprint(benchmark_dir / "netlist.pb.txt")
    init_fp = _file_fingerprint(benchmark_dir / "initial.plc")
    design = dreamplace_design_name(benchmark_dir)
    raw = (
        f"{CACHE_VERSION}|{design}|path={benchmark_dir.as_posix()}|netlist={netlist_fp}|"
        f"init={init_fp}|iter={iterations}|seed={random_seed}|"
        f"threads={num_threads}|soft={int(soft_macros_movable)}|"
        f"rci={int(random_center_init)}|density={float(target_density):.12g}|"
        f"grp={group_sig}|tmpfix={temporary_fixed_sig}"
    )
    # CUDA and CPU produce distinct trajectories.
    if gpu:
        raw += "|backend=cuda"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _group_sig(cluster_groups, group_weight) -> str:
    """Stable fingerprint of grouping config for the cache key."""
    if not cluster_groups or group_weight <= 0:
        return ""
    # Bookshelf uses group order for net names and the first member as the driver.
    payload = json.dumps([int(group_weight), cluster_groups], separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _temporary_fixed_sig(
    temporary_fixed_positions: "Optional[Mapping[str, tuple[float, float]]]",
    cluster_groups=None,
    group_weight: int = 0,
) -> str:
    """Fingerprint a recursive prototype's exact fixed state and grouping."""
    if not temporary_fixed_positions:
        return ""
    payload = {
        "fixed": [
            [str(name), float(xy[0]), float(xy[1])]
            for name, xy in sorted(temporary_fixed_positions.items())
        ],
        "groups": [sorted(str(name) for name in group) for group in (cluster_groups or [])],
        "group_weight": int(group_weight),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _try_load_cache(work_dir: Path, key: str) -> "Optional[tuple[np.ndarray, np.ndarray]]":
    npz_path = work_dir / f"cached_{key}.npz"
    if not npz_path.exists():
        return None
    try:
        with np.load(npz_path) as data:
            hard = data["hard_pos"]
            soft = data["soft_pos"]
        return (np.ascontiguousarray(hard), np.ascontiguousarray(soft))
    except Exception:
        return None


def _write_cache(work_dir: Path, key: str, hard: np.ndarray, soft: np.ndarray) -> None:
    # Stage on the same filesystem; readers can only open complete archives.
    try:
        with tempfile.TemporaryDirectory(dir=work_dir) as staging:
            archive = Path(staging) / "placement.npz"
            np.savez_compressed(archive, hard_pos=hard, soft_pos=soft)
            archive.replace(work_dir / f"cached_{key}.npz")
    except Exception:
        # Cache write is best-effort; never fail the placer because of it.
        pass


# Support package and script-style imports.
try:
    from .pb_to_bookshelf import convert
    from .bookshelf_to_pb import read_dreamplace_positions, read_dreamplace_positions_full
except ImportError:
    from pb_to_bookshelf import convert  # type: ignore
    from bookshelf_to_pb import read_dreamplace_positions, read_dreamplace_positions_full  # type: ignore


# Where DREAMPlace is installed.
DREAMPLACE_INSTALL = REPO_ROOT / "dreamplace_build" / "install"
DREAMPLACE_PLACER = DREAMPLACE_INSTALL / "dreamplace" / "Placer.py"

# DREAMPlace extensions must run with the Python used to build them.
_DP_BUILD_PYTHON = REPO_ROOT / "dreamplace_build" / "dpenv" / "bin" / "python"
_REPO_VENV_PYTHON = REPO_ROOT / ".venv" / "bin" / "python"
VENV_PYTHON = _DP_BUILD_PYTHON if _DP_BUILD_PYTHON.exists() else _REPO_VENV_PYTHON
_AVAILABILITY_CACHE: Optional[tuple[bool, str]] = None


def _use_final_cache(event_sink) -> bool:
    """Use production cache normally, with an explicit visualizer replay override."""
    return event_sink is None or const.HIER_VISUALIZER_USE_CACHE


def _decode_progress_payload(line: str) -> tuple[int, np.ndarray]:
    """Validate and decode one compact DREAMPlace progress record."""
    if not line.startswith("VIVAPLACE_PROGRESS "):
        raise ValueError("not a DREAMPlace progress record")
    payload = json.loads(line.split(" ", 1)[1])
    if int(payload.get("protocol", 1)) != 1:
        raise ValueError("unsupported DREAMPlace progress protocol")
    if payload.get("dtype") != "float32":
        raise ValueError("unsupported DREAMPlace progress dtype")
    raw = base64.b64decode(payload["coordinates"], validate=True)
    lower_left = np.frombuffer(raw, dtype=np.float32).reshape((-1, 2))
    if lower_left.shape[0] != int(payload["count"]):
        raise ValueError("DREAMPlace progress count mismatch")
    return int(payload["iteration"]), lower_left


def _probe_install(timeout_s: float = 30.0) -> tuple[bool, str]:
    """Import DREAMPlace and representative native ops in its build Python."""
    missing = [str(path) for path in (DREAMPLACE_PLACER, VENV_PYTHON) if not path.exists()]
    if missing:
        return False, "missing required path(s): " + ", ".join(missing)

    env = os.environ.copy()
    paths = [str(DREAMPLACE_INSTALL), str(DREAMPLACE_INSTALL / "dreamplace")]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    code = """
import dreamplace.configure as configure
import dreamplace.NonLinearPlace
from dreamplace.NesterovAcceleratedGradientOptimizer import NesterovAcceleratedGradientOptimizer
from dreamplace.ops.density_map import density_map
from dreamplace.ops.hpwl import hpwl
from dreamplace.ops.move_boundary import move_boundary
assert configure.compile_configurations
assert callable(getattr(NesterovAcceleratedGradientOptimizer, "step_bb", None))
"""
    try:
        proc = subprocess.run(
            [str(VENV_PYTHON), "-c", code],
            cwd=DREAMPLACE_INSTALL,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, f"native import probe failed: {exc}"
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()
        return False, f"native import probe exited {proc.returncode}: {detail}"
    return True, "native imports passed"


def _default_dreamplace_config(
    aux_input: str,
    result_dir: str,
    random_seed: int = 1000,
    iterations: int = 200,
    num_threads: int = 4,
    random_center_init: bool = False,
    target_density: float = 0.75,
    gpu: bool = False,
) -> dict:
    """Build the DREAMPlace config used for fast global placement."""
    cfg = {
        "aux_input": aux_input,
        "gpu": int(gpu),
        "num_bins_x": 64,
        "num_bins_y": 64,
        "global_place_stages": [
            {
                "num_bins_x": 64,
                "num_bins_y": 64,
                "iteration": iterations,
                "learning_rate": 0.01,
                "wirelength": "weighted_average",
                "optimizer": "nesterov",
                "Llambda_density_weight_iteration": 1,
                "Lsub_iteration": 1,
            }
        ],
        "target_density": target_density,
        "density_weight": 5e-3,
        "gamma": 4.0,
        "random_seed": random_seed,
        "scale_factor": 1.0,
        "ignore_net_degree": 100,
        "enable_fillers": 0,
        "gp_noise_ratio": 0.025,
        "global_place_flag": 1,
        "legalize_flag": 0,
        "detailed_place_flag": 0,
        "detailed_place_engine": "",
        "detailed_place_command": "",
        "stop_overflow": 0.10,
        "dtype": "float32",
        "plot_flag": 0,
        "random_center_init_flag": 1 if random_center_init else 0,
        "gift_init_flag": 0,
        "sort_nets_by_degree": 0,
        "num_threads": num_threads,
        "deterministic_flag": 1,
        "macro_place_flag": 1,
        "use_bb": 1,
        "result_dir": result_dir,
    }
    return cfg


def is_available(refresh: bool = False) -> bool:
    """Return whether the required DREAMPlace install actually imports."""
    global _AVAILABILITY_CACHE
    if refresh or _AVAILABILITY_CACHE is None:
        _AVAILABILITY_CACHE = _probe_install()
    return _AVAILABILITY_CACHE[0]


def availability_error(refresh: bool = False) -> str:
    """Return actionable detail from the DREAMPlace availability probe."""
    is_available(refresh=refresh)
    assert _AVAILABILITY_CACHE is not None
    if _AVAILABILITY_CACHE[0]:
        return ""
    return (
        f"{_AVAILABILITY_CACHE[1]}. Run scripts/dreamplace/bootstrap.sh all "
        "to build and verify the pinned toolchain."
    )


def run_dreamplace(
    benchmark_dir: str,
    plc: Optional[PlacementCost] = None,
    scratch_root: str = "/tmp/dreamplace_v1",
    timeout_s: float = 120.0,
    iterations: int = 200,
    random_seed: int = 1000,
    num_threads: int = 4,
    soft_macros_movable: bool = False,
    random_center_init: bool = False,
    keep_log: bool = False,
    target_density: float = 0.75,
    cluster_groups: "Optional[list]" = None,
    group_weight: int = 0,
    return_full: bool = False,
    event_sink=None,
    sample_every: int = 10,
    seed_name: str | None = None,
    temporary_fixed_positions: "Optional[Mapping[str, tuple[float, float]]]" = None,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Run DREAMPlace and return hard-macro center positions."""
    if const.DREAMPLACE_GPU not in (False, True):
        raise ValueError("DREAMPLACE_GPU must be False (CPU) or True (CUDA)")
    gpu = bool(const.DREAMPLACE_GPU)
    backend = "cuda" if gpu else "cpu"
    if not is_available():
        raise RuntimeError(f"DREAMPlace unavailable: {availability_error()}")

    benchmark_dir = Path(benchmark_dir).resolve()
    design = dreamplace_design_name(benchmark_dir)
    cache_dir = Path(scratch_root).resolve() / design
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Disk-cache fast path.
    cache_key = _cache_key(
        benchmark_dir,
        iterations,
        random_seed,
        num_threads,
        soft_macros_movable,
        random_center_init,
        group_sig=_group_sig(cluster_groups, group_weight),
        temporary_fixed_sig=_temporary_fixed_sig(
            temporary_fixed_positions,
            cluster_groups,
            group_weight,
        ),
        target_density=target_density,
        gpu=gpu,
    )
    cached = _try_load_cache(cache_dir, cache_key) if _use_final_cache(event_sink) else None
    if cached is not None:
        hard_pos, soft_pos = cached
        print(
            f"  [dreamplace] {design}: {hard_pos.shape[0]} hard macros "
            f"(backend={backend}, cache hit, skipped subprocess)"
        )
        if return_full:
            return hard_pos, soft_pos
        return hard_pos

    if keep_log:
        run_directory = nullcontext(tempfile.mkdtemp(prefix="run-", dir=cache_dir))
    else:
        run_directory = tempfile.TemporaryDirectory(prefix="run-", dir=cache_dir)
    with run_directory as directory:
        work_dir = Path(directory)
        if keep_log:
            print(f"  [dreamplace] {design}: solver files in {work_dir}")
        # Convert to Bookshelf.
        if plc is None:
            netlist = benchmark_dir / "netlist.pb.txt"
            if not netlist.is_file():
                raise FileNotFoundError(f"netlist not found: {netlist}")
            plc = PlacementCost(str(netlist))
            init_plc = benchmark_dir / "initial.plc"
            if init_plc.exists():
                plc.restore_placement(str(init_plc), ifInital=True, ifReadComment=True)

        convert(
            str(benchmark_dir),
            str(work_dir),
            design=design,
            soft_macros_movable=soft_macros_movable,
            plc=plc,
            cluster_groups=cluster_groups,
            group_weight=group_weight,
            temporary_fixed_positions=temporary_fixed_positions,
        )

        # Write DREAMPlace config.
        result_dir = work_dir / "results"
        result_dir.mkdir(parents=True, exist_ok=True)
        cfg = _default_dreamplace_config(
            aux_input=str(work_dir / f"{design}.aux"),
            result_dir=str(result_dir),
            random_seed=random_seed,
            iterations=iterations,
            num_threads=num_threads,
            random_center_init=random_center_init,
            target_density=target_density,
            gpu=gpu,
        )
        cfg["vivaplace_sample_every"] = max(1, int(sample_every)) if event_sink is not None else 0
        cfg_path = work_dir / f"{design}.json"
        cfg_path.write_text(json.dumps(cfg, indent=2))

        # Run DREAMPlace.
        env = os.environ.copy()
        pythonpath = f"{DREAMPLACE_INSTALL}:{DREAMPLACE_INSTALL / 'dreamplace'}"
        if env.get("PYTHONPATH"):
            pythonpath = pythonpath + ":" + env["PYTHONPATH"]
        env["PYTHONPATH"] = pythonpath
        # Cap DREAMPlace CPU pools to the requested thread count.
        nt = str(max(1, int(num_threads)))
        env["OMP_NUM_THREADS"] = nt
        env["MKL_NUM_THREADS"] = nt
        env["OPENBLAS_NUM_THREADS"] = nt
        env["NUMEXPR_NUM_THREADS"] = nt

        output_by_name = {}
        if event_sink is not None:
            from .bookshelf_to_pb import _read_names

            names = _read_names(plc, work_dir, design)
            for out_idx, idx in enumerate([*plc.hard_macro_indices, *plc.soft_macro_indices]):
                output_by_name[names[plc.modules_w_pins[idx].get_name()]] = out_idx

        def emit_progress(line: str) -> None:
            """Decode one DREAMPlace lower-left frame into VivaPlace centers."""
            from visualizer.events import emit_event
            from .bookshelf_to_pb import _read_node_sizes

            iteration, lower_left = _decode_progress_payload(line)
            nodes = []
            with (work_dir / f"{design}.nodes").open() as stream:
                for raw_line in stream:
                    parts = raw_line.split()
                    if len(parts) >= 3 and parts[0] not in {"UCLA", "NumNodes", "NumTerminals"}:
                        is_terminal = len(parts) >= 4 and parts[3].lower().startswith("terminal")
                        if not is_terminal:
                            nodes.append(parts[0])
            if len(nodes) != lower_left.shape[0]:
                raise ValueError("DREAMPlace movable-node ordering mismatch")
            scale = float((work_dir / f"{design}.scale").read_text().strip())
            sizes = _read_node_sizes(work_dir / f"{design}.nodes")
            indices = []
            centers = []
            for name, xy in zip(nodes, lower_left):
                if name not in output_by_name or name not in sizes:
                    continue
                size = sizes[name]
                indices.append(int(output_by_name[name]))
                centers.append(
                    [
                        (float(xy[0]) + size.width / 2.0) / scale,
                        (float(xy[1]) + size.height / 2.0) / scale,
                    ]
                )
            emit_event(
                event_sink,
                "dreamplace_progress",
                seed_name=seed_name,
                iteration=iteration,
                indices=indices,
                new_positions=centers,
                metrics_stale=True,
            )

        log_target = (work_dir / "dreamplace.log").open("w") if keep_log else subprocess.DEVNULL
        t0 = time.time()
        try:
            if event_sink is None:
                subprocess.run(
                    [str(VENV_PYTHON), str(DREAMPLACE_PLACER), str(cfg_path)],
                    cwd=str(DREAMPLACE_INSTALL),
                    env=env,
                    stdout=log_target,
                    stderr=subprocess.STDOUT,
                    check=True,
                    timeout=timeout_s,
                )
            else:
                proc = subprocess.Popen(
                    [str(VENV_PYTHON), str(DREAMPLACE_PLACER), str(cfg_path)],
                    cwd=str(DREAMPLACE_INSTALL),
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                )
                progress_enabled = True
                timed_out = False

                def kill_on_timeout():
                    nonlocal timed_out
                    timed_out = True
                    proc.kill()

                timeout_timer = threading.Timer(float(timeout_s), kill_on_timeout)
                timeout_timer.daemon = True
                timeout_timer.start()
                try:
                    assert proc.stdout is not None
                    for line in proc.stdout:
                        if keep_log and hasattr(log_target, "write"):
                            log_target.write(line)
                        if progress_enabled and line.startswith("VIVAPLACE_PROGRESS "):
                            try:
                                emit_progress(line)
                            except Exception:
                                progress_enabled = False
                    return_code = proc.wait()
                except BaseException:
                    proc.kill()
                    proc.wait()
                    raise
                finally:
                    timeout_timer.cancel()
                if timed_out:
                    raise subprocess.TimeoutExpired(proc.args, timeout_s)
                if return_code:
                    raise subprocess.CalledProcessError(return_code, proc.args)
        finally:
            if hasattr(log_target, "close"):
                log_target.close()
        dp_time = time.time() - t0

        # Cache hard and soft positions; return only hard positions.
        try:
            hard_pos, soft_pos = read_dreamplace_positions_full(plc, str(work_dir), design)
            if _use_final_cache(event_sink):
                _write_cache(cache_dir, cache_key, hard_pos, soft_pos)
            if return_full:
                print(
                    f"  [dreamplace] {design}: {hard_pos.shape[0]} hard macros placed "
                    f"(backend={backend}, global-place {dp_time:.1f}s)"
                )
                return hard_pos, soft_pos
            pos = hard_pos
        except Exception:
            pos = read_dreamplace_positions(plc, str(work_dir), design)
        print(
            f"  [dreamplace] {design}: {pos.shape[0]} hard macros placed "
            f"(backend={backend}, global-place {dp_time:.1f}s)"
        )
        return pos


def _main():
    """Quick CLI smoke test."""
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", required=True)
    ap.add_argument("--scratch", default="/tmp/dreamplace_v1")
    ap.add_argument("--keep-log", action="store_true")
    args = ap.parse_args()

    pos = run_dreamplace(args.benchmark, scratch_root=args.scratch, keep_log=args.keep_log)
    print(f"Got positions: shape={pos.shape}, dtype={pos.dtype}")
    print(f"  x range: [{pos[:, 0].min():.2f}, {pos[:, 0].max():.2f}]")
    print(f"  y range: [{pos[:, 1].min():.2f}, {pos[:, 1].max():.2f}]")


if __name__ == "__main__":
    _main()
