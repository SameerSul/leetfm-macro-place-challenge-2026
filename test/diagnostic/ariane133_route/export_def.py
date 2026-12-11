"""Export an Ariane133 challenge placement to the Util_51 physical test floorplan."""

import argparse
from pathlib import Path
import re
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from macro_place.loader import load_benchmark
from macro_place.utils import validate_placement


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("placement", type=Path)
    parser.add_argument("output_def", type=Path)
    args = parser.parse_args()
    design = ROOT / "external/MacroPlacement/Flows/NanGate45/ariane133"
    source = design / "netlist/output_CT_Grouping"
    benchmark, plc = load_benchmark(str(source / "netlist.pb.txt"), str(source / "initial.plc"))
    xy = np.load(args.placement)
    valid, issues = validate_placement(torch.from_numpy(xy), benchmark)
    if not valid:
        raise ValueError(issues)

    locations = {}
    for index, module in enumerate(benchmark.hard_macro_indices):
        center = xy[index].astype(float)
        corner = center - benchmark.macro_sizes[index].numpy().astype(float) / 2
        orientation = plc.modules_w_pins[module].get_orientation()
        locations[benchmark.macro_names[index]] = (corner, orientation)

    def fixed_macro(match):
        name = match[1].replace("\\", "")
        (x, y), orientation = locations.pop(name)
        return (f"- {match[1]} fakeram45_256x16 + FIXED "
                f"( {round(x * 2000)} {round(y * 2000)} ) {orientation}")

    template = (design / "def/Util_51/manual_floorplan.def").read_text()
    if "UNITS DISTANCE MICRONS 2000 ;" not in template:
        raise ValueError("Unexpected DEF coordinate units")
    result, count = re.subn(
        r"^- (\S+) fakeram45_256x16 \+ (?:PLACED|FIXED) \( \d+ \d+ \) \w+",
        fixed_macro, template, flags=re.MULTILINE,
    )
    if count != benchmark.num_hard_macros or locations:
        raise ValueError("The template and benchmark SRAM instances differ")
    args.output_def.parent.mkdir(parents=True, exist_ok=True)
    args.output_def.write_text(result)


if __name__ == "__main__":
    main()
