# Improving Ariane133 setup timing by opening a macro channel

**The timing gain depends on coordinate precision.** The physically grid-aligned repeat worsened both setup metrics. Use this search to generate alternatives for measurement. The data support keeping the production incumbent.

On the original challenge coordinates, translating one hierarchy leaf 0.75 µm left and 0.75 µm up improved both estimated setup timing metrics after clock-tree synthesis and global routing. The leaf contains eight SRAMs and 47 owned soft clusters. The physical flow fixes the SRAMs and places 89,088 standard cells from scratch. Both placements miss the 1.3 ns target.

| At the same post-CTS stage | Incumbent | Candidate | Difference |
|---|---:|---:|---:|
| Worst setup slack (ns) | −1.97 | −1.91 | 60 ps better |
| Total negative setup slack (ns) | −13,704.06 | −13,495.87 | 208.19 ns better (1.52%) |
| Global-route wirelength (µm) | 3,822,274.65 | 3,836,935.05 | 0.38% more |
| Design area (µm²) | 1,233,325 | 1,233,324 | −1 at report precision |
| Official float32 proxy | 0.677282095 | 0.677230716 | 0.00759% lower |

We screened five proxy-improving alternatives on one design with ideal clocks, then tested the single alternative that improved both timing estimates after clock-tree synthesis. The repeated ideal-clock baseline matched exactly. The lowest-proxy candidate regressed both ideal-clock timing metrics. This evidence supports an opt-in physical experiment. An end-to-end benchmark across independent designs is needed before promoting the search to the production placer. [All nine physical runs](benchmarks/2026-12-10-ariane133-global-route.tsv)

## Historical comparison

For a legal proxy reference, use the original bundled Ariane133 `legalized.plc` after clamping 39 soft-cluster x coordinates to remove at most 0.000025 µm of roundoff. That adjustment preserves the hard coordinates and the reported score. Its score of 0.685936093 fell to 0.677282095 with the pre-investigation placer, a 1.2616% improvement. The new reduction of 0.000051379 is **0.594% of the earlier absolute proxy gain**, about 1/168 as large. This ratio compares proxy changes only.

The repository's first team placer, commit `4e3f3b1`, scored 0.711000204 on this input, with 19 hard macros and 18 soft clusters outside the challenge canvas. The raw `initial.plc` also exceeds that canvas. Both fit the larger physical reference die. Historical physical timing uses the same clock, floorplan and route settings as the incumbent and candidate.

The packaged legalized reference routed at −2.07 ns worst slack, −14,805.74 ns total negative slack and 4,278,924.45 µm of global wire. Moving from that reference to the incumbent gained 100 ps and 1,101.68 ns on the two timing metrics. The new move adds **60% of the earlier worst-slack improvement** and **18.9% of the earlier total-slack improvement**. It gives back 14,660.40 µm of an earlier 456,649.80 µm wirelength saving (3.21%). These comparisons use printed OpenROAD precision. The two soft-coordinate versions of the reference generate byte-identical physical DEFs.

If “original” means the first team algorithm instead, its matching physical run produced −1.98 ns worst slack and −14,638.26 ns total negative slack. On that reference the pre-investigation gain was 10 ps of worst slack (one reporting increment) and 934.20 ns of total negative slack. The new gain of 208.19 ns is 22.3% of the historical total-slack improvement. The original submission's out-of-bounds hard coordinates make this a physical reference only. [Original, first-team and current physical measurements](benchmarks/2026-12-10-ariane133-history.tsv)

After setting `TRIAL` to an output directory, reproduce the legal comparison input by loading the design's bundled legalized placement and correcting boundary roundoff using the placer's clamping function. The resulting array can be passed to the same DEF exporter and Docker command below.

```sh
PYTHONPATH=.:src uv run python - <<'PYTHON'
import os
from pathlib import Path
import numpy as np
from macro_place.evaluate import NG45_BENCHMARKS
from macro_place.loader import load_benchmark
from macro_place.utils import validate_placement
from placer.plc.placement import clamp_in_bounds

design = Path(NG45_BENCHMARKS["ariane133"])
benchmark, _ = load_benchmark(str(design / "netlist.pb.txt"), str(design / "legalized.plc"))
xy = clamp_in_bounds(benchmark.macro_positions.clone(), benchmark)
assert validate_placement(xy, benchmark)[0]
np.save(Path(os.environ["TRIAL"]) / "original.npy", xy.numpy())
PYTHON
```

## Generate and verify candidates

The replay looks for hard-macro pairs less than 1 µm apart with at least 5 µm of facing edge. It moves an entire leaf and its owned soft members, skips fixed members and partial bundles, and checks legality, the archived final hierarchy limits, independent RTL tags and proxy. The source archive omits live movement windows, so replay cannot certify those windows. Benchmark identity never selects a production move. The four-design NG45 sweep using the default distances improved proxy on three designs and preserved the fourth. [NG45 sweep](benchmarks/2026-12-10-macro-channels.tsv)

Run from the repository root after installing the project dependencies and initializing the MacroPlacement submodule. The ZIP contains only the four native incumbent arrays and their final-run telemetry from the corrected arm of the [native benchmark workflow](https://github.com/AbhiByte/leetfm-macro-place-challenge-2026/actions/runs/48662867493). Its Ariane133 placement matches the pre-investigation output byte for byte. The two file types reproduce search and audit results without rerunning DREAMPlace.

```sh
export TRIAL=$(mktemp -d)
unzip -q test/diagnostic/ariane133_route/native-inputs.zip -d "$TRIAL/inputs"
uv run python test/diagnostic/replay_macro_channels.py "$TRIAL/inputs" \
  --out "$TRIAL/search" --designs ariane133 --steps 0.75 --slides 0.75 --save-candidates
```

The candidate NPY SHA-256 is `df7a1cbdff85718bc33bb6ea58f8585d25cdce18ceed7a04a7f45e5570eccaf5`. This invocation tests six proposals. One passes the geometry and hierarchy gates and lowers the official score. Other positive outward distances and signed tangential slides can be supplied together. The candidate manifest records distinct placements for physical evaluation.

## Reproduce the paired OpenROAD run

The Util_51 reference and challenge inputs match all 133 SRAM instance names and dimensions. Initial lower-left positions agree within 0.006 µm. The Util_51 die is 1599.99 × 1600.06 µm and extends beyond the 1433.406 µm square challenge canvas. Both physical runs use the same manual DEF, track grid, LEF, Liberty and SDC. The exporter replaces all SRAM positions and orientations, leaves IO pins in place and freezes the SRAMs. Timing uses propagated clocks and global-route parasitic estimates. These global-route estimates precede detailed routing and extracted timing.

```sh
export INPUT="$TRIAL/inputs/paired-ng45-a/pairs/ariane133/round-1/candidate/ariane133.npy"
for arm in incumbent candidate; do
  placement="$INPUT"
  if [ "$arm" = candidate ]; then placement="$TRIAL/search/ariane133.npy"; fi
  uv run python test/diagnostic/ariane133_route/export_def.py \
    "$placement" "$TRIAL/$arm/placement.def" || exit 1
  docker run --rm --platform linux/amd64 -e ARM="$arm" -e WITH_CTS=1 \
    -v "$PWD/external/MacroPlacement:/source:ro" -v "$TRIAL:/work" \
    -v "$PWD/test/diagnostic/ariane133_route/global_route.tcl:/trial.tcl:ro" \
    openroad/orfs@sha256:28d98a8139c5091ea04ea367f86bf49bc197ec943e0a3c72cc8c7f141e8df9a9 \
    /OpenROAD-flow-scripts/tools/install/OpenROAD/bin/openroad \
    -threads 2 -exit /trial.tcl > "$TRIAL/$arm/openroad.log" 2>&1 || exit 1
done
```

## Physical manufacturing grid

On the original exported DEF, the detailed router rejected an SRAM pin shape that lay off the 10 DBU (0.005 µm) manufacturing grid. To reproduce this comparison, add `--manufacturing-grid` to both DEF export commands. For both placements we snapped all SRAM lower-left coordinates from the exported DEF to the nearest 10 DBU (ties to even), then reran the full placement, CTS and global route on the same floorplan. Maximum SRAM center change relative to the float32 challenge coordinates was 0.00257 µm. Both rounded placements passed legality, reconstructed hierarchy limits and independent RTL tags, and the candidate continued to improve proxy.

Applying the identical grid rule to the original legalized input produced −2.20 ns worst slack and −15,209.73 ns total negative slack. The pre-investigation placer therefore gained 240 ps and 1,696.36 ns over that physical starting point. The candidate gives back 60 ps (25%) and 121.55 ns (7.17%) of those gains.

The timing result reversed. Worst slack went from −1.96 ns (incumbent) to −2.02 ns (candidate), and total negative slack went from −13,513.37 ns to −13,634.92 ns. The solver places standard cells and builds clock trees independently after the input change. This comparison measures the entire resulting layout. The original 60 ps gain does not carry over to the grid-aligned flow. [Grid-aligned physical metrics and DEF hashes](benchmarks/2026-12-10-ariane133-grid.tsv)

The two native Linux workers reproduced the grid-aligned timing and wirelength measurements. Each reached the 180-minute job limit during detailed routing. Neither produced a finished design-rule report or extracted timing. Intermediate violation counts covered partly routed layouts. [Native runs and router logs](https://github.com/AbhiByte/leetfm-macro-place-challenge-2026/actions/runs/48687712358)

## Independent NVDLA trial

We applied the same default geometric search to NVDLA before inspecting its physical timing. The selected leaf move reduced exact proxy from 0.7275852 to 0.7274827 and global-route wirelength from 12,554,033.40 to 12,519,078.15 µm (−0.28%). Worst setup slack worsened from −69.01 to −71.97 ns, and total negative slack worsened by 1.68%. Both alternatives used the same physical netlist, synthesized clocks, track assumptions and 0.9 ns clock constraint. The result supports keeping NVDLA's incumbent when timing is the objective and retaining the operator as a source of proposals requiring physical evaluation. [Paired NVDLA results](benchmarks/2026-12-10-nvdla-global-route.tsv) · [Reproduction](../test/diagnostic/nvdla_route/README.md)
