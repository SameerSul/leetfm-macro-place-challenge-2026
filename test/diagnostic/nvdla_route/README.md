# NVDLA global-routing comparison

Run from the checkout root after setting up project dependencies, the MacroPlacement submodule and Docker.

```sh
export TRIAL=$(mktemp -d)
unzip -q test/diagnostic/ariane133_route/native-inputs.zip -d "$TRIAL/inputs"
uv run python test/diagnostic/replay_macro_channels.py "$TRIAL/inputs" \
  --out "$TRIAL/search" --designs nvdla
test/diagnostic/nvdla_route/run.sh \
  "$TRIAL/inputs/paired-ng45-a/pairs/nvdla/round-1/candidate/nvdla.npy" \
  "$TRIAL/search/nvdla.npy" "$TRIAL/physical"
```

The script links the mapped Verilog, then imports the placed-macro DEF into that physical netlist. All 128 original SRAM names match and their lower-left locations agree with the challenge's initial locations within 0.00013 µm. Both arms get the challenge SRAM orientations, including the 37 orientations that differ from the placed-macro DEF. The LEF dimensions agree with the challenge sizes within 0.000007 µm. The DEF die is 2353.91 × 2352.56 µm. The challenge canvas is 2127.922 µm square.

The importer preserves the net assigned to all 797 top-level pins. The resulting design has 152,764 instances and 217,089 nets. The layout uses the repository's 0.9 ns SDC, a 0.75 placement density, synthesized clock trees and global routing on metal2 through metal10. The source DEF omits routing tracks. Both arms use the tech LEF's default tracks. The router allows congestion. Timing uses estimated global-route parasitics. Standard cells are placed from scratch and soft-cluster coordinates enter only the proxy score.

OpenROAD writes each arm's estimated worst slack, total negative slack, area and wire by layer to `incumbent-route.log` and `candidate-route.log`. Sum the metal-layer wirelengths for total global wire. Each arm also leaves its clock-tree database for inspection.
