"""Create diagnostic-only training fixtures and seal a new learned-model test family."""

from run_hierarchy_rl import configure_scoring, configure_training

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from placer.learning.hierarchy_data import ROOT
from macro_place.evaluate import NG45_BENCHMARKS
from macro_place.loader import load_benchmark
from macro_place.objective import compute_proxy_cost
from macro_place.utils import validate_placement
from run_algorithm_comparison import capture_final_inputs
from utils import constants as const


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    configure_training()
    configure_scoring()
    if args.out.exists():
        raise ValueError("use a new diagnostic fixture directory")
    args.out.mkdir(parents=True)
    from test.benchmarks import generate_benchmarks as generator

    generator.OUT = args.out / "fixtures"
    generator.OUT.mkdir()
    sources = {}
    training = []
    for i, cfg in enumerate(generator.SUITE):
        fresh = replace(cfg, name="fix_" + cfg.name, rng_seed=20261127 + i)
        generator.generate(fresh)
        sources[fresh.name] = str((generator.OUT / "testcases" / fresh.name).resolve())
        training.append(fresh.name)
    for name, path in NG45_BENCHMARKS.items():
        sources[name] = str((ROOT / path).resolve())
    manifest = dict(
        training=training,
        test_family=list(NG45_BENCHMARKS),
        sources=sources,
        purpose="Fresh training fixtures; NG45 is excluded from all fitting/model selection.",
        input_sha256={
            str(Path(path) / suffix): hashlib.sha256((Path(path) / suffix).read_bytes()).hexdigest()
            for path in sources.values()
            for suffix in ("netlist.pb.txt", "initial.plc")
        },
    )
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    capture_sources(args.out, sources)


def capture_sources(out, sources):
    """Capture native legal floors for a declared subset without opening model tests."""
    captures = out / "captures"
    captures.mkdir(exist_ok=True)
    if any(
        (captures / f"{name}{suffix}").exists()
        for name in sources
        for suffix in (".npy", "_final.pkl")
    ):
        raise ValueError("baseline captures already exist; use new design names")
    capture_final_inputs(captures)
    const.HIER_PLATEAU_TRACE_PATH = str(out / "trace.jsonl")
    from main import MacroPlacer

    placer = MacroPlacer()
    baselines = out / "baselines.json"
    rows = json.loads(baselines.read_text()) if baselines.exists() else []
    for name, path in sources.items():
        benchmark, plc = load_benchmark(
            str(Path(path) / "netlist.pb.txt"), str(Path(path) / "initial.plc")
        )
        benchmark._source_dir = Path(path)
        benchmark._cached_plc = plc
        compute_proxy_cost(benchmark.macro_positions, benchmark, plc)
        tick = time.perf_counter()
        positions = placer.place(benchmark)
        valid, issues = validate_placement(positions, benchmark)
        costs = compute_proxy_cost(positions, benchmark, plc)
        if not valid or costs["overlap_count"]:
            raise ValueError(f"{name}: invalid fixture baseline: {issues}")
        np.save(captures / f"{name}.npy", positions.cpu().numpy())
        if not (captures / f"{name}_final.pkl").exists():
            raise ValueError("final hierarchy capture was not emitted")
        row = dict(
            benchmark=name,
            proxy=float(costs["proxy_cost"]),
            valid=True,
            overlaps=0,
            runtime=time.perf_counter() - tick,
        )
        rows.append(row)
        baselines.write_text(json.dumps(rows, indent=2) + "\n")
        print("CAPTURE " + json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
