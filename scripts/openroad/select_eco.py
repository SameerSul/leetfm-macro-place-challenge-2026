"""Choose among isolated, fully measured post-CTS alternatives under setup and hold gates."""
import argparse
import json
import math
from pathlib import Path

def read(directory):
    signature = (directory / "macros.tcllist").read_bytes()
    if not signature:
        raise ValueError(f"{directory}: empty physical signature")
    lines = [r.split("\t") for r in (directory / "slack.tsv").read_text().splitlines()]
    if len(lines) != 2 or [r[0] for r in lines] != ["max", "min"] or any(len(r) != 3 for r in lines):
        raise ValueError(f"{directory}: incomplete setup/hold measurement")
    numbers = tuple(float(v) for r in lines for v in r[1:])
    if not all(math.isfinite(v) for v in numbers) or max(numbers[1::2]) > 0:
        raise ValueError(f"{directory}: invalid timing measurement")
    groups = {}
    for delay in ("max", "min"):
        checks = json.loads((directory / f"{delay}-groups.json").read_text())["checks"]
        if not checks:
            raise ValueError(f"{directory}: no constrained {delay} path groups")
        for path in checks:
            key = (delay, path["path_group"])
            slack = float(path["slack"])
            if not key[1] or path["path_type"] != delay or key in groups or not math.isfinite(slack):
                raise ValueError(f"{directory}: invalid or duplicate group {key}")
            groups[key] = slack
    return signature, numbers, groups

def choose(baseline, control, candidates):
    signature, base, baseline_groups = read(baseline)
    if (signature, base, baseline_groups) != read(control):
        raise ValueError("Control did not reproduce baseline geometry and timing")
    winner, best = baseline, base
    for path in candidates:
        physical, score, groups = read(path)
        if physical != signature:
            raise ValueError(f"{path}: hard geometry, clocks or physical floorplan differ")
        if groups.keys() != baseline_groups.keys():
            raise ValueError(f"{path}: constrained setup or hold path groups differ")
        if any(group_slack < baseline_groups[key] for key, group_slack in groups.items()):
            continue
        if all(x >= y for x, y in zip(score, base)) and score[:2] != base[:2]:
            if score > best:
                winner, best = path, score
    return winner

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline", type=Path)
    p.add_argument("control", type=Path)
    p.add_argument("candidates", type=Path, nargs="+")
    args = p.parse_args()
    print(choose(args.baseline, args.control, args.candidates))
