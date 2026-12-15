# Benchmark results

## Default spatial transformer · 2026-12-15

Each design uses the same [frozen ranker](HIERARCHY_EXPERIMENTS.md).
Grouped DREAMPlace and local search feed the initial ranking pass, then
eight guided sweeps refine the placement. Lower exact proxy is better.

| Suite | Designs | Mean proxy | Elapsed time |
|---|---:|---:|---:|
| IBM ICCAD04 | 17 | **1.133426533** | **9 min 19 s** |
| NG45 | 4 | **0.696520388** | **1 min 26 s** |
| Combined | 21 | 1.050206315 | 10 min 46 s |

[Per-design scores](benchmarks.csv) · [Timing records](suite_timings.csv)

The integrated placer reproduced all 21 saved coordinate arrays from the
previous standalone eight-sweep run byte for byte. The sweeps improved
all 21 starting placements. Mean proxy fell
from 1.127755460 to 1.050206315 (6.88%). The nine designs
outside the training set averaged 0.954044832. All are retests.
The 12 IBM training designs are labeled in the CSV.

### Checks

Both CSVs use the challenge evaluator (`compute_proxy_cost`, NumPy 2.4.2)
on saved float32 tensors. The starting scores use the standalone run's
pre-sweep placements. Promoting the same coordinates to float64 reproduces
the internal scores, including the final mean of 1.045764718. The precision
change affects congestion and can change the reported proxy.

All 21 final placements passed independent scalar scoring, fixed positions,
bounds, both hard-overlap tests and active hierarchy contracts. All four NG45
tag checks passed. The starting ranker used the validated seed fallback on
IBM13. IBM10 exceeded the inactive child neighbor impurity limit. IBM15
exceeded the inactive child and parent compactness limits. The CSV records
each excess.

### Timing method

NG45 ran first, followed by IBM. Each suite ran once using four workers,
a fresh process and seed cache per design, CPU DREAMPlace and CUDA ranking on
an Intel Core Ultra 9 185H and GeForce RTX 4050 Laptop GPU. The monotonic
timer includes startup, placement, all eight sweeps and evaluator scoring.
Independent rescoring ran afterward. The timing CSV also preserves UTC
timestamps. Per-design API times overlap. Combined time sums the unrounded
suite timers and the proxy mean weights each design equally.

The run used the default settings through
[`run_dreamplace_cuda_comparison.py`](../test/diagnostic/run_dreamplace_cuda_comparison.py)
with `--normal --gpu 0 --capture-final`. The GPU flag controls DREAMPlace.
The original two-process refinement workflow and the integrated placer use
different worker schedules, so these timings cannot establish a speedup.

## Historical results

The earlier matched-input comparison kept 77.31% of the 34-sweep proxy
reduction with 87.12% fewer targets. Eight sweeps raised final mean proxy
by 2.37% on those inputs. This comparison informed the default schedule.

Git revision `d9c8c74` contains the previous scorecards, CSVs, rejected
GPU and solver studies, training trials and original experiment ledger.
Use `git show d9c8c74:docs/PROGRESS.md` for that record. Archived model
and data provenance remains separate from the current benchmark.
