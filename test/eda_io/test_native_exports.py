"""Verify EDA exports after the native production placer runs."""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))
from eda_io import build_benchmark, parse_def, read_design

FIX = Path(__file__).resolve().parent / "fixtures"
pytestmark = pytest.mark.skipif(
    not (ROOT / "dreamplace_build/install/dreamplace/Placer.py").exists(),
    reason="requires the pinned DREAMPlace build",
)


@pytest.mark.parametrize("fixed_cell", [False, True], ids=["inferred-die", "fixed-cell"])
def test_native_def_export(tmp_path, fixed_cell):
    lef = FIX / "cells.lef"
    library = FIX / "cells.lib"
    args = [sys.executable, str(SRC / "place_design.py"), "--lef", str(lef), "--lib", str(library)]
    if fixed_cell:
        source = tmp_path / "fixed.def"
        source.write_text(
            (FIX / "floorplan.def").read_text().replace("- u0 INVX1 + PLACED", "- u0 INVX1 + FIXED")
        )
        args.extend(["--def", str(source)])
        initial = parse_def(source)
        assert initial.components["u0"].status == "FIXED"
    else:
        source = FIX / "chiptop.v"
        args.extend(["--verilog", str(source)])
        design = read_design(lef=[lef], verilog=source, liberty=[library])
        benchmark = build_benchmark(design, workdir=tmp_path / "reference").benchmark

    out = tmp_path / "placed.def"
    report = tmp_path / "quality.rpt"
    subprocess.run(
        args
        + ["--workdir", str(tmp_path / "native"), "--out-def", str(out), "--report", str(report)],
        cwd=ROOT,
        check=True,
        timeout=600,
    )
    assert "evaluator validity    : PASS" in report.read_text()
    placed = parse_def(out)
    if fixed_cell:
        assert placed.components["u0"].status == "FIXED"
        assert placed.components["u0"].pos == initial.components["u0"].pos
    else:
        assert placed.die_area == pytest.approx(
            (0, 0, benchmark.canvas_width, benchmark.canvas_height), abs=0.5 / placed.dbu_per_micron
        )
