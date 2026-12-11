"""One isolated warmed replay for bounded-memory versus materialized atomic search."""

from run_hierarchy_rl import configure_scoring, configure_training, verify_result

import argparse
import json
from pathlib import Path
import resource
import shutil
import time

import numpy as np
import torch

from hierarchy_atomic import AtomicEpisode, atomic_rollout, load_atomic
from placer.learning.hierarchy_data import ROOT
from hierarchy_stream import streamed_rollout
from run_hierarchy_atomic import install_fixture_loader, write_json
from run_hierarchy_generator import sha
from run_hierarchy_global import audit_hierarchy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--benchmark", required=True)
    parser.add_argument("--fixture-manifest", type=Path)
    parser.add_argument("--arm", choices=("materialized", "streamed"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.out.exists():
        raise ValueError("use a new replay directory")
    configure_training()
    configure_scoring()
    inputs = [args.checkpoint]
    if args.fixture_manifest:
        manifest = json.loads(args.fixture_manifest.read_text())
        if args.benchmark not in manifest["training"]:
            raise ValueError("fixture scaling replays must stay on declared training designs")
        install_fixture_loader(manifest)
        source = Path(manifest["sources"][args.benchmark])
        inputs.append(args.fixture_manifest)
    else:
        source = ROOT / "external/MacroPlacement/Testcases/ICCAD04" / args.benchmark
    inputs.extend(source / suffix for suffix in ("netlist.pb.txt", "initial.plc"))
    inputs.extend(args.inputs / f"{args.benchmark}{s}" for s in (".npy", "_final.pkl"))
    sources = list((ROOT / "src").rglob("*.py")) + list((ROOT / "test/diagnostic").glob("*.py"))
    hashes = {str(p): sha(p) for p in sources + inputs}
    args.out.mkdir(parents=True)
    for path in sources:
        target = args.out / "source_snapshot" / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    write_json(
        args.out / "manifest.json",
        dict(
            arm=args.arm,
            benchmark=args.benchmark,
            device=args.device,
            cohort_seed=10001,
            warmup_rollouts=1,
            measured_rollouts=1,
            comparison="Each arm runs in its own fresh process; paired ordering and source equality require a separate audit.",
            production_promoted=False,
            sources_and_inputs_sha256=hashes,
        ),
    )
    policy = load_atomic(
        torch.load(args.checkpoint, weights_only=True, map_location="cpu"), args.device
    )
    if policy.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(policy.device)
    for phase in ("warmup", "measured"):
        env = AtomicEpisode(args.inputs, args.benchmark)
        if policy.device.type == "cuda":
            torch.cuda.synchronize(policy.device)
        tick = time.perf_counter()
        if args.arm == "materialized":
            history = atomic_rollout(env, policy, np.random.default_rng(10001))
            work = []
        else:
            history, work = streamed_rollout(env, policy, np.random.default_rng(10001))
        if policy.device.type == "cuda":
            torch.cuda.synchronize(policy.device)
        elapsed = time.perf_counter() - tick
        trace = [t.details for t in history]
        if phase == "warmup":
            warm_coordinates, warm_trace, warm_counts = env.best.copy(), trace, dict(env.counts)
        else:
            np.testing.assert_array_equal(env.best, warm_coordinates)
            assert trace == warm_trace and dict(env.counts) == warm_counts
    row = verify_result(env, history, args.out / "positions", f"{args.arm}_memory_replay")
    row.update(
        audit_hierarchy(env),
        measured_rollout_s=elapsed,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        cuda_peak_bytes=(
            torch.cuda.max_memory_allocated(policy.device) if policy.device.type == "cuda" else 0
        ),
        work=work,
        warmup_coordinates_traces_counts_identical=True,
    )
    write_json(args.out / "results.json", row)
    for path, digest in hashes.items():
        if sha(Path(path)) != digest:
            raise ValueError(f"source or input changed: {path}")
    write_json(
        args.out / "artifact_audit.json",
        dict(all_hashes_verified=True, sources=len(sources), inputs=len(inputs)),
    )
    print(
        "STREAM "
        + json.dumps(
            {
                k: row[k]
                for k in ("benchmark", "model", "after", "measured_rollout_s", "peak_rss_kib")
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
