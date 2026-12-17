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
    cold, = [e for e in events if e.get("stage") == "coldspot_work"]
    assert abs(cold["direct_gain"] + cold["post_micro_gain"]
               - (cold["base_proxy"] - cold["final_proxy"])) < 1e-7
    assert cold["direct_s"] >= cold["fallback_s"] >= 0 and cold["post_micro_s"] >= 0
    polish = passes["small_design_released_polish"]
    if polish["rounds_started"] > 1:
        assert polish["completed_round_gains"][0] > const.HIER_PLATEAU_PROXY_GAIN
    sweeps = passes["spatial_margin_sweeps"]
    scores = sweeps["evaluator_scores"]
    assert abs(scores[str(sweeps["selected_sweep"])] - row["proxy_cost"]) < 1e-7
    assert row["proxy_cost"] <= min(scores.values()) + 1e-6
    assert passes["region_swaps"]["scored"] == 0
    (escape,) = [name for name in passes if name.startswith("plateau_escape_")]
    for phase in (escape, "strong_soft_repair"):
        entry = passes[phase]
        assert not entry["diagnostic_no_deadlines"]
        assert 0 < entry["scored"] <= entry["exact_quota_limit"] == limits[phase]
        print(phase, entry["scored"], entry["exact_quota_limit"])
