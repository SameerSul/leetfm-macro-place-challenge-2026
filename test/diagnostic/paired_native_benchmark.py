"""Compare native placements from separate revisions, caches and Python processes."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = Path(__file__).resolve()
ARMS = ("baseline", "candidate", "compact")


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def use_checkout(checkout):
    sys.path[:0] = [str(checkout / "src"), str(checkout), str(checkout / "test/diagnostic")]
    # Some CPython distributions ship a regular 'test' package shadowing this namespace.
    import test
    test.__path__ = [str(checkout / "test"), *test.__path__]


def worker(args):
    checkout = Path.cwd()
    use_checkout(checkout)
    from numba import config
    config.CACHE_DIR = str(args.scratch / "numba")
    import run_speed_comparison as canonical
    from dreamplace_bridge import run_bridge
    from placer.local_search.plateau_telemetry import flush_plateau_events

    # Reuse the repository's actual evaluator and saved-coordinate audit for both revisions.
    # ROOT only selects read-only benchmark data in these two routines.
    canonical.ROOT = args.inputs
    raw_bridge = run_bridge.run_dreamplace
    cache_reads = {"hits": 0, "misses": 0}
    raw_load = run_bridge._try_load_cache

    def counted_load(*values, **options):
        answer = raw_load(*values, **options)
        cache_reads["hits" if answer is not None else "misses"] += 1
        return answer

    def isolated_solve(*values, **options):
        options["scratch_root"] = str(args.scratch / "seed")
        return raw_bridge(*values, **options)

    run_bridge._try_load_cache = counted_load
    run_bridge.run_dreamplace = isolated_solve
    counter = None
    if args.arm == "compact":
        from compact_split_arm import activate_compact_split
        counter = activate_compact_split()
    from macro_place.evaluate import NG45_BENCHMARKS
    name = args.names[0]
    if name in NG45_BENCHMARKS:
        source = args.inputs / NG45_BENCHMARKS[name]
    elif name.startswith("syn"):
        source = args.inputs / "test/benchmarks/testcases" / name
    else:
        source = args.inputs / "external/MacroPlacement/Testcases/ICCAD04" / name
    input_hashes = {s: digest(source / s) for s in ("netlist.pb.txt", "initial.plc")}
    sys.argv = ["run_speed_comparison", "--out", str(args.out), name]
    canonical.main()
    # Synthetic truth auditing rebuilds the hierarchy. Snapshot the placement counters first.
    splits = dict(counter) if counter is not None else None
    flush_plateau_events()
    trace = [json.loads(line) for line in (args.out / "trace.jsonl").read_text().splitlines()]
    final, = [r for r in trace if r["event"] == "hierarchy_contract_audit" and r["stage"] == "final"]
    assert final["passed"] and final["vector_passed"] and final["hard_quality_passed"] and not final["violations"], final
    canonical.audit_saved(args.out, [name])
    from utils import constants as const
    assert not const.DREAMPLACE_GPU and not const.HIER_DIAGNOSTIC_NO_DEADLINES
    row, = json.loads((args.out / "results.json").read_text())
    row.update(
        arm=args.arm, round=args.round, suite="ng45" if name in NG45_BENCHMARKS else
        ("synthetic" if name.startswith("syn") else "ibm"), cache=cache_reads, splits=splits,
        input_sha256=input_hashes, placement_sha256=digest(args.out / f"{name}.npy"),
        revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        worktree_fingerprint=final.get("worktree_fingerprint"), hierarchy_passed=True,
        independent_audit_passed=True, host=platform.node(), arch=platform.machine(),
        python=sys.version,
    )
    write_json(args.out / "measurement.json", row)
    print("Verified " + json.dumps(row), flush=True)


def summarize(directory):
    rows = [json.loads(path.read_text()) for path in sorted(directory.rglob("measurement.json"))]
    if not rows:
        raise ValueError(f"No completed placements in {directory}")
    by_key = {(r["benchmark"], r["round"], r["arm"]): r for r in rows}
    if len(rows) != len(by_key):
        raise ValueError("Duplicate measurements: summarize one sweep per design")
    for manifest in directory.rglob("planned.json"):
        plan = json.loads(manifest.read_text())
        missing = [
            (name, repeat, arm)
            for name in plan["designs"] for repeat in range(plan["warm_repeats"] + 1)
            for arm in plan["arms"] if (name, repeat, arm) not in by_key
        ]
        if missing:
            raise ValueError(f"Incomplete benchmark {manifest}: {missing}")
    comparisons = []
    for before, after in (("baseline", "candidate"), ("candidate", "compact"), ("baseline", "compact")):
        after_rows = [r for r in rows if r["arm"] == after]
        if not after_rows or not any(r["arm"] == before for r in rows):
            continue
        for new in after_rows:
            old = by_key[new["benchmark"], new["round"], before]
            if (old["input_sha256"], old["host"]) != (new["input_sha256"], new["host"]):
                raise ValueError(f"Unpaired inputs or hosts: {new['benchmark']}")
            comparisons.append(dict(
                comparison=f"{after}_vs_{before}", benchmark=new["benchmark"], suite=new["suite"],
                round=new["round"], before_s=old["runtime"], after_s=new["runtime"],
                before_proxy=old["proxy_cost"], after_proxy=new["proxy_cost"],
                delta_proxy=new["proxy_cost"] - old["proxy_cost"],
                equal_coordinates=old["placement_sha256"] == new["placement_sha256"],
                cache_misses=[old["cache"]["misses"], new["cache"]["misses"]],
            ))
    suites = []
    for comparison, suite, repeat in sorted({(r["comparison"], r["suite"], r["round"]) for r in comparisons}):
        batch = [r for r in comparisons if (r["comparison"], r["suite"], r["round"]) == (comparison, suite, repeat)]
        old = sum(r["before_s"] for r in batch)
        new = sum(r["after_s"] for r in batch)
        suites.append(dict(
            comparison=comparison, suite=suite, round=repeat, n=len(batch), before_s=old,
            after_s=new, speed_change_pct=100 * (old - new) / old,
            mean_before_proxy=statistics.mean(r["before_proxy"] for r in batch),
            mean_after_proxy=statistics.mean(r["after_proxy"] for r in batch),
            improved=sum(r["delta_proxy"] < -1e-7 for r in batch),
            regressed=sum(r["delta_proxy"] > 1e-7 for r in batch),
            same_coordinates=sum(r["equal_coordinates"] for r in batch),
        ))
    write_json(directory / "summary.json", {"suite_rounds": suites, "pairs": comparisons})
    print(json.dumps(suites, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--repeats", type=int, default=3, help="warm repetitions after the cold run")
    p.add_argument("--arms", default="baseline,candidate,compact")
    p.add_argument("--summarize", type=Path)
    p.add_argument("names", nargs="*")
    p.add_argument("--arm", choices=ARMS, help=argparse.SUPPRESS)
    p.add_argument("--inputs", type=Path, help=argparse.SUPPRESS)
    p.add_argument("--scratch", type=Path, help=argparse.SUPPRESS)
    p.add_argument("--round", type=int, help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.summarize:
        return summarize(args.summarize)
    if args.arm:
        return worker(args)
    if not args.baseline or not args.out or not args.names or args.repeats < 0:
        p.error("provide --baseline --out, design names/suites, and nonnegative repetitions")
    arms = args.arms.split(",")
    if not arms or len(set(arms)) != len(arms) or set(arms) - set(ARMS):
        p.error("invalid arm list")
    use_checkout(ROOT)
    from macro_place.evaluate import IBM_BENCHMARKS, NG45_BENCHMARKS
    from test.benchmarks import generate_benchmarks as generator
    suites = {"ibm": IBM_BENCHMARKS, "ng45": list(NG45_BENCHMARKS),
              "synthetic": [cfg.name for cfg in generator.SUITE]}
    names = [n for item in args.names for n in suites.get(item, [item])]
    if set(names) - set(sum(suites.values(), [])) or len(names) != len(set(names)):
        p.error("unknown or duplicate design")
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    baseline = args.baseline.resolve()
    write_json(args.out / "planned.json", {
        "designs": names, "arms": arms, "warm_repeats": args.repeats,
        "round_zero": "cold DREAMPlace cache", "later_rounds": "reuse the same arm's seed cache",
    })
    with tempfile.TemporaryDirectory(prefix="vivaplace-paired-") as temp:
        work = Path(temp)
        inputs = work / "inputs"
        inputs.mkdir()
        (inputs / "external").symlink_to(ROOT / "external", target_is_directory=True)
        generator.OUT = inputs / "test/benchmarks"
        for cfg in generator.SUITE:
            if cfg.name in names:
                generator.generate(cfg)
        design_order = [n for group in suites.values() for n in group]
        for name in names:
            index = design_order.index(name)
            for repeat in range(args.repeats + 1):
                # Cold starting order varies by design; warm starting order rotates each pass.
                order = (index + repeat) % len(arms)
                for arm in arms[order:] + arms[:order]:
                    target = args.out / name / f"round-{repeat}" / arm
                    target.mkdir(parents=True)
                    checkout = baseline if arm == "baseline" else ROOT
                    scratch = work / arm
                    print(f"{name} round {repeat} {arm}", flush=True)
                    with (target / "run.log").open("w") as log:
                        proc = subprocess.run([
                            sys.executable, str(SCRIPT), "--arm", arm, "--out", str(target),
                            "--inputs", str(inputs), "--scratch", str(scratch), "--round",
                            str(repeat), name,
                        ], cwd=checkout, stdout=log, stderr=subprocess.STDOUT)
                    if proc.returncode:
                        print((target / "run.log").read_text()[-14000:], flush=True)
                        raise SystemExit(proc.returncode)
    summarize(args.out)


if __name__ == "__main__":
    main()
