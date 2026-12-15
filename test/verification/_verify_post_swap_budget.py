"""Run from the repo root with the DREAMPlace environment and ordinary time guards."""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path[:0] = ["src", "test/diagnostic"]
from run_dreamplace_cuda_comparison import main
from utils import constants as const


if __name__ == "__main__":
    const.HIER_REGION_BUDGET_S = 0.0
    limits = {
        "plateau_escape_soft_relocation": 17,
        "plateau_escape_post_soft_relocation": 17,
        "strong_soft_repair": 23,
    }
    for phase, limit in limits.items():
        const.HIER_PASS_BUDGETS[phase]["exact"] = limit
    with TemporaryDirectory(dir="ml_data") as tmp:
        out = Path(tmp) / "ibm01"
        sys.argv = [__file__, "--normal", "--gpu", "0", "--out", str(out), "ibm01"]
        main()
        (row,) = json.loads((out / "results.json").read_text())
        assert row["valid"] and not row["overlaps"]
        events = [json.loads(s) for s in (out / "trace.jsonl").read_text().splitlines()]
    passes = {e["plateau_pass"]: e for e in events if "plateau_pass" in e}
    assert passes["region_swaps"]["scored"] == 0
    (escape,) = [name for name in passes if name.startswith("plateau_escape_")]
    for phase in (escape, "strong_soft_repair"):
        entry = passes[phase]
        assert not entry["diagnostic_no_deadlines"]
        assert 0 < entry["scored"] <= entry["exact_quota_limit"] == limits[phase]
        print(phase, entry["scored"], entry["exact_quota_limit"])
