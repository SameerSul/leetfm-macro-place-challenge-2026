# Post-CTS timing on the manufacturing grid

The optional OpenROAD tool takes a placed, clocked OpenDB checkpoint and uses its
failing synchronous setup paths to choose standard cells to resize. It preserves
the fixed hard macros. It produces a physical design checkpoint with the selected
standard-cell masters and legalized positions. The challenge placer returns macro
centers and has a different interface.

## Run

Use OpenROAD 26Q4-2853 (`93e80ffb10`), a single Nangate45 Liberty corner,
and a post-CTS ODB with fixed, manufacturing-grid-aligned SRAMs. Pass a Tcl
file that loads the same timing libraries, SDC, global routing layers and wire
RC used for that design. Run from a directory where any relative paths in your
Tcl file resolve. The output directory must be new.

```sh
python3 scripts/openroad/compare_timing.py design-cts.odb timing-setup.tcl timing-results
```

For example, the setup Tcl for the tested NVDLA checkpoint reads as follows
when `/source` contains the pinned MacroPlacement repository.

```tcl
set ng /source/Enablements/NanGate45
read_liberty $ng/lib/NangateOpenCellLibrary_typical.lib
read_liberty $ng/lib/fakeram45_256x64.lib
read_sdc /source/Flows/NanGate45/nvdla/constraints/NV_NVDLA_partition_c.sdc
set_wire_rc -signal -layer metal3
set_wire_rc -clock -layer metal5
if {![llength [[ord::get_db_block] getTrackGrids]]} {make_tracks}
set_routing_layers -signal metal2-metal10 -clock metal3-metal10
```

The output includes `selected.odb`, per-candidate setup and hold measurements,
the gate substitutions proposed, routed wirelength and cell area logs, and
the measured baseline. The input checkpoint stays available. To review or use
the selected netlist and placements, load `selected.odb` and the same timing
setup in OpenROAD.

## Proposals and acceptance

OpenSTA supplies up to 128 failing setup paths per group. For clock data paths
the search ranks each combinational instance by the sum of its delay on those
paths multiplied by the magnitude of the path's negative slack. The same
instance can help several failing endpoints. The search tests the top 1, 4, 8
and 16 distinct instances per capture clock in separate copies of the original
checkpoint. Each proposal uses the next available drive strength up to twice
the original size. The tool checks Liberty equivalence and the complete
pin-to-net map. Detailed placement legalizes the affected standard cells.

Each candidate and the no-change control get a fresh global route with
propagated clocks and estimated RC. The control must reproduce baseline slack,
timed groups, and the fixed macro manifest. Every candidate must pass placement
legality, preserve macro bounds, orientation, master and manufacturing grid, and
preserve setup and hold worst slack in **each** constrained path group. It must
also preserve or improve all four design-wide setup and hold metrics and
strictly improve worst or total setup slack. The tool keeps the qualifying
candidate with the best design-wide worst setup slack, breaking ties on total
setup slack, then hold. The baseline wins when every candidate fails.

All arms use the same routing parameters, Liberty and clock constraints.
Global-route RC estimates precede detailed routing, extraction, multi-corner
timing, and fabrication. The flow permits global routing congestion and records
the congestion report for review. The screening metric does not measure power,
detailed-route DRC, or challenge proxy.

## Measured results

| Design | Placement density | Retained gates | Worst core setup slack, ns | Setup TNS recovered, ns |
| --- | ---: | ---: | ---: | ---: |
| Ariane133 | 0.75 | 16 | −1.95648 → −1.80293 | 258.018 |
| Ariane133 | 0.72 | 16 | −1.95338 → −1.81462 | 198.937 |
| NVDLA | 0.75 | 16 | −0.64801 → −0.43425 | 3.938 |
| NVDLA | 0.72 | 1 | −1.25850 → −1.25850 | 1.125 |

NVDLA’s worst design-wide setup slack comes from the asynchronous reset.
It remained unchanged at both densities. All retained checkpoints reproduced
baseline hold slack. The accepted gates added 1–14 µm² of reported cell area
and 2.85–59.85 µm of global wire. The [24 measurement rows](benchmarks/post-cts-grid-timing.tsv)
include the baseline, no-change control, all four candidates, their per-group
slacks, area and wirelength. Empty group columns indicate the group was absent
on that design.

The [earlier Ariane grid comparison](https://github.com/SameerSul/leetfm-macro-place-challenge-2026/pull/45)
measured about 240 ps of worst setup slack and 1,696 ns of total setup slack
recovered between the original legalized input and the pre-investigation
macro placement. At the same nominal density the post-CTS gate changes add
about 64% and 15% of those earlier absolute gains, respectively.

## Rebuild the comparison inputs

The [snapshot builder](https://github.com/AbhiByte/leetfm-macro-place-challenge-2026/tree/2924031/test/diagnostic/failing_path_trial)
pins the macro coordinates, public designs, cell library and OpenROAD image.
It runs standard-cell placement and synthesizes a clock tree separately at each
density. Baseline and candidate share the same resulting clock tree and SDC.
To rebuild a checkpoint after the CI artifacts expire, use a separate checkout
of that commit. Run the following once per fresh checkout, setting the design to
`ariane133` or `nvdla` and the density to `72` or `75`.

```sh
git clone https://github.com/AbhiByte/leetfm-macro-place-challenge-2026.git grid-inputs
cd grid-inputs
git checkout 2924031
PHASE=prepare DESIGN=nvdla DENSITY=75 bash test/diagnostic/failing_path_trial/ci.sh
```

The resulting input is `work/cts.odb`. The
[release verification job](https://github.com/AbhiByte/leetfm-macro-place-challenge-2026/actions/runs/48723354401)
shows the container command, mount points and setup Tcl for running the
comparison against any of these four inputs.

## Why the SRAM moves did not qualify

On Ariane133, 253 of the 300 worst setup checks involved SRAM data pins. A
12 µm shift of one implicated instruction-cache SRAM improved worst setup
slack by 30 ps and total setup slack by 211.48 ns at placement density 0.75.
A second run reproduced all 300 worst paths. At density 0.72 the same shift
lost 60 ps of worst slack and 287.27 ns of total slack, even though it still
shortened routed wire.

On NVDLA, shifting the implicated SRAM by 1.5 µm cleared all 12 failing
SRAM-input checks at density 0.75. The worst such slack moved from −29.9 ps
to +152 ps, while the core clock's worst setup slack fell from −0.648 to
−1.28 ns. A different move that cleared routing space near the reset net
improved all four aggregate metrics at 0.75 while worsening the core clock;
at 0.72 even its aggregate setup gain reversed. These comparisons motivated
checking every constrained clock group as well as the design totals.
[SRAM translations](https://github.com/AbhiByte/leetfm-macro-place-challenge-2026/actions/runs/48721353416) ·
[Guide-based moves and control](https://github.com/AbhiByte/leetfm-macro-place-challenge-2026/actions/runs/48721510359) ·
[Second density](https://github.com/AbhiByte/leetfm-macro-place-challenge-2026/actions/runs/48722423133)

## Broader timing repair

An alternative electrical repair inserted buffers and resized cells to fix
slew, fanout and capacitance violations, then repaired setup and hold. On
nominal NVDLA it cut worst setup slack from −67.652 to −0.477 ns and worst
hold slack from −16.989 to −0.009 ns. The original design-wide worst path
was an asynchronous reset; synchronous data setup improved from −0.648 to
−0.477 ns. At density 0.72, the same flow greatly reduced total violations
but made gated-clock setup 14.96 ps worse. The comparison therefore rejected
that arm at 0.72. The published command uses the smaller, pin-equivalent gate
changes. [Electrical, setup and hold experiment](https://github.com/AbhiByte/leetfm-macro-place-challenge-2026/actions/runs/48723394648)

The broader Ariane electrical runs were stopped after the two-density NVDLA
comparison ruled out promotion. A duplicate Ariane run was still in electrical
repair after more than 30 minutes and had reached OpenROAD's message limit for
single-pin net warnings. Those runs supplied no final Ariane timing result.
The four completed release comparisons above use the gate-sizing command.
