"""Regression checks for the post-CTS timing trial's reporting and acceptance rules."""

import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "openroad"))
from rank_gates import select_gates
from select_eco import choose


def test_rank_only_failing_clock_data_arcs():
    def check(group, slack, inst):
        return {
            "path_group": group,
            "target_clock": "clk",
            "slack": slack,
            "source_path": [
                {"instance": inst, "cell": "AND2_X1", "arrival": time}
                for time in (1e-10, 5e-10)
            ],
        }

    paths = [check("asynchronous", -10, "reset"), check("clk", -2, "a"),
             check("clk", -3, "b"), check("clk", 1, "c")]
    assert select_gates(paths, {"AND2_X2"}, limit=1) == [("b", "AND2_X1", "AND2_X2")]
    assert select_gates(paths, {"AND2_X4"}) == []


def test_measurement_gates(tmp_path):
    def arm(name, *, setup=-2, hold_tns=-5, core=-0.5, geometry="same"):
        directory = tmp_path / name
        directory.mkdir()
        (directory / "macros.tcllist").write_text(geometry)
        (directory / "slack.tsv").write_text(f"max\t{setup}\t-20\nmin\t-1\t{hold_tns}\n")
        for typ, groups in [("max", {"core": core, "async": setup}), ("min", {"core": -1})]:
            rows = [{"path_type": typ, "path_group": group, "slack": value * 1e-9}
                    for group, value in groups.items()]
            (directory / f"{typ}-groups.json").write_text(json.dumps({"checks": rows}))
        return directory

    base, control = arm("base"), arm("noop")
    assert choose(base, control, [control, arm("hidden_hold_loss", setup=-1, hold_tns=-6),
                                 arm("hidden_core_loss", setup=-1, core=-0.6)]) == base
    win = arm("winner", setup=-1, core=-0.4)
    assert choose(base, control, [win]) == win
    with pytest.raises(ValueError, match="Control"):
        choose(base, win, [])
    with pytest.raises(ValueError, match="geometry"):
        choose(base, control, [arm("moved", geometry="changed")])
    with pytest.raises(ValueError, match="invalid"):
        choose(base, control, [arm("missing", setup=float("nan"))])
