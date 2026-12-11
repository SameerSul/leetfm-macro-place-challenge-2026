"""Compare a post-CTS timing repair with its untouched manufacturing-grid layout."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess

from rank_gates import select_gates
from select_eco import choose


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="post-CTS OpenDB checkpoint")
    parser.add_argument("design_tcl", type=Path, help="loads Liberty, SDC, routing layers and RC")
    parser.add_argument("out", type=Path, help="new directory for reports and selected.odb")
    parser.add_argument("--openroad", default="openroad")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    checkpoint = args.checkpoint.resolve(strict=True)
    design_tcl = args.design_tcl.resolve(strict=True)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    driver = Path(__file__).with_name("timing_trial.tcl").resolve()

    def run(arm, source, dest, log, *, rank=False, changes=None):
        env = dict(os.environ, TIMING_INPUT=str(source), TIMING_OUTPUT=str(dest),
                   TIMING_DESIGN_TCL=str(design_tcl), TIMING_ARM=arm,
                   TIMING_CHANGES=str(changes or ""), TIMING_RANK=str(int(rank)))
        with log.open("w") as stream:
            subprocess.run([args.openroad, "-threads", str(args.threads), "-exit", str(driver)],
                           stdout=stream, stderr=subprocess.STDOUT, check=True, env=env)

    baseline = out / "baseline"
    control = out / "repeat"
    run("measure", checkpoint, baseline, out / "baseline.log", rank=True)
    run("noop", checkpoint, out / "noop.odb", out / "noop-placement.log")
    run("measure", out / "noop.odb", control, out / "noop.log")
    choose(baseline, control, [])
    checks = json.loads((baseline / "paths.json").read_text())["checks"]
    masters = set((baseline / "masters.txt").read_text().splitlines())
    candidates = []
    seen = set()
    for count in (1, 4, 8, 16):
        changes = tuple(select_gates(checks, masters, limit=count))
        if not changes or changes in seen:
            continue
        seen.add(changes)
        candidate = out / f"resize-{count}"
        changes_file = candidate.with_suffix(".tsv")
        with changes_file.open("w") as stream:
            for row in changes:
                print(*row, sep="\t", file=stream)
        odb = candidate.with_suffix(".odb")
        run("resize", checkpoint, odb, out / f"apply-{count}.log", changes=changes_file)
        run("measure", odb, candidate, candidate.with_suffix(".log"))
        candidates.append(candidate)
    winner = choose(baseline, control, candidates)
    shutil.copyfile(checkpoint if winner == baseline else winner.with_suffix(".odb"),
                    out / "selected.odb")
    print(f"Selected {winner.name}. Reports and selected.odb are in {out}")


if __name__ == "__main__":
    main()
