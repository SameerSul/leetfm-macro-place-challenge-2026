"""Export an NVDLA placement as SRAM names, OpenDB orientations, and lower-left DBUs."""

import argparse
from pathlib import Path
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
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source = ROOT / "external/MacroPlacement/Flows/NanGate45/nvdla/netlist/output_CT_Grouping"
    benchmark, plc = load_benchmark(str(source / "netlist.pb.txt"), str(source / "initial.plc"))
    positions = np.load(args.placement)
    valid, issues = validate_placement(torch.from_numpy(positions), benchmark)
    if not valid:
        raise ValueError(issues)
    orientations = {"N": "R0", "FN": "MY", "FS": "MX", "S": "R180"}
    lines = []
    for i, index in enumerate(benchmark.hard_macro_indices):
        corner = positions[i].astype(float) - benchmark.macro_sizes[i].numpy().astype(float) / 2
        x, y = np.rint(corner * 2000).astype(int)
        orientation = orientations[plc.modules_w_pins[index].get_orientation()]
        lines.append(f"{benchmark.macro_names[i]}\t{orientation}\t{x}\t{y}\n")
    args.output.write_text("".join(lines))


if __name__ == "__main__":
    main()
