"""Serial ABBA replay pairs with fresh processes and unchanged native outputs."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np


def paired_summary(rows):
    if len(rows) != 4:
        raise ValueError("four complete ABBA replays are required")
    times = [row["measured_rollout_s"] for row in rows]
    if not np.isfinite(times).all() or min(times) <= 0:
        raise ValueError("finite positive whole-rollout times are required")
    for row in rows:
        assert row["trace"] == rows[0]["trace"] and row["counts"] == rows[0]["counts"]
        assert row["valid"] and row["scalar_verified"] and row["revised_contract_passed"]
        assert row["original_contract_passed"] and row["overlaps"] == 0
    ratios = [times[1] / times[0], times[2] / times[3]]
    return dict(
        paired_streamed_over_materialized=ratios,
        median_streamed_over_materialized=float(
            np.median([times[1], times[2]]) / np.median([times[0], times[3]])
        ),
        native_outputs_identical=True,
        repeated_latency_gain=all(ratio < 1 for ratio in ratios),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--benchmark", required=True)
    parser.add_argument("--fixture-manifest", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise ValueError("use a new paired comparison directory")
    args.out.mkdir(parents=True)
    manifest = dict(
        benchmark=args.benchmark,
        checkpoint=str(args.checkpoint),
        order=["materialized", "streamed", "streamed", "materialized"],
        gate="identical coordinates/traces/counts/contracts, and both opposite-order latency ratios below one",
        scope="fresh process per arm, one complete warmup and one measured four-scan rollout per process",
        no_concurrent_research_jobs=True,
        production_promoted=False,
    )
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    rows, sources, reference = [], None, None
    for i, arm in enumerate(manifest["order"]):
        out = args.out / f"run_{i}_{arm}"
        command = [
            "rtk",
            "proxy",
            sys.executable,
            str(Path(__file__).with_name("run_hierarchy_stream.py")),
            "--inputs",
            str(args.inputs),
            "--checkpoint",
            str(args.checkpoint),
            "--benchmark",
            args.benchmark,
            "--device",
            args.device,
            "--arm",
            arm,
            "--out",
            str(out),
        ]
        if args.fixture_manifest:
            command.extend(["--fixture-manifest", str(args.fixture_manifest)])
        print(f"PAIRED start {i} {arm}", flush=True)
        with (args.out / f"run_{i}_{arm}.log").open("w", encoding="utf-8") as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        row = json.loads((out / "results.json").read_text())
        current_sources = json.loads((out / "manifest.json").read_text())[
            "sources_and_inputs_sha256"
        ]
        if sources is None:
            sources = current_sources
        assert current_sources == sources
        assert json.loads((out / "artifact_audit.json").read_text())["all_hashes_verified"]
        positions = np.load(out / "positions" / f"{args.benchmark}.npy")
        if reference is None:
            reference = positions
        np.testing.assert_array_equal(positions, reference)
        rows.append(row)
        (args.out / "results.json").write_text(json.dumps(rows, indent=2) + "\n")
        print(f"PAIRED complete {i} {arm} {row['measured_rollout_s']:.4f}s", flush=True)
    summary = paired_summary(rows)
    summary.update(coordinates_bitwise_equal=True, all_source_and_input_hashes_identical=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("COMPLETE " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
