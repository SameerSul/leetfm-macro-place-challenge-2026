"""Run IBM retests with independent designs in persistent, spawned workers."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import gc
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import time
from unittest.mock import patch

import run_speed_comparison


def run_design(out, cache, start, name):
    started = time.monotonic()
    import numpy as np
    import torch
    from dreamplace_bridge import run_bridge
    from placer.learning import margins
    from placer.local_search.plateau_telemetry import flush_plateau_events

    dest = out / name
    dest.mkdir()
    if cache:
        for source in (cache / name / "dreamplace").glob("*/*/cached_*"):
            target = dest / source.relative_to(cache / name)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
    solve = run_bridge.run_dreamplace
    refine = margins.refine_margins

    def isolated(*args, **kwargs):
        kwargs["scratch_root"] = str(
            dest / "dreamplace" / (kwargs.get("seed_name") or "dreamplace")
        )
        return solve(*args, **kwargs)

    def record(model, hard, soft, *args, **kwargs):
        np.save(dest / "pre.npy", np.vstack([hard, soft]).astype(np.float32))
        return refine(model, hard, soft, *args, **kwargs)

    with (
        patch.object(run_bridge, "run_dreamplace", isolated),
        patch.object(margins, "refine_margins", record),
    ):
        run_speed_comparison.main(["--out", str(dest), name])
        flush_plateau_events()
    gc.collect()
    (row,) = json.loads((dest / "results.json").read_text())
    row.update(
        pid=os.getpid(),
        start=started - start,
        end=time.monotonic() - start,
        peak_cuda_bytes=torch.cuda.max_memory_allocated() if torch.cuda.is_initialized() else 0,
    )
    (out / f"{name}.timing.json").write_text(json.dumps(row, indent=2))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, help="Prior run with per-design DREAMPlace caches")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("names", nargs="*")
    args = parser.parse_args()
    from macro_place.evaluate import IBM_BENCHMARKS

    names = args.names or IBM_BENCHMARKS
    if len(set(names)) != len(names) or not set(names).issubset(IBM_BENCHMARKS):
        parser.error("expected distinct IBM benchmark names")
    if args.cache and not args.cache.is_dir():
        parser.error("cache directory does not exist")
    args.out.mkdir(parents=True)
    start = time.monotonic()
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = [pool.submit(run_design, args.out, args.cache, start, name) for name in names]
        rows = [future.result() for future in futures]
    report = dict(workers=args.workers, order=names, wall_s=time.monotonic() - start, results=rows)
    (args.out / "run.json").write_text(json.dumps(report, indent=2))
    print(f"Completed {len(rows)} designs in {report['wall_s']:.2f} s")


if __name__ == "__main__":
    main()
