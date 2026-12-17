# IBM runtime experiments

The [accepted IBM run](PROGRESS.md) uses the changes in
[experiment results](#experiment-results). The later
[route reuse and swap replay trials](#route-reuse-and-swap-replay)
were rejected.

## Initial profile

The [December 16 retest](PROGRESS.md#cpu-scoring-and-hierarchy-retest--2026-12-16)
used three concurrent workers, cached CPU DREAMPlace results and the frozen
transformer. The [per-design CSV](ibm_deep_retest_20261216.csv) contains
the paired scores and stage times. The stage breakdown is the baseline for the
[experiment results](#experiment-results) below.

## Placer time

These stages are disjoint. Shares use the summed monotonic placer timer of
858.71 s across 17 designs. The last column assumes exactly half the time
in one stage and unchanged work everywhere else.

| Stage | Summed seconds | Share | Overall speedup if stage runs twice as fast |
|---|---:|---:|---:|
| Margin move search | 218.89 | 25.5% | 1.146× |
| Regional swaps | 114.10 | 13.3% | 1.071× |
| Hierarchy setup | 110.97 | 12.9% | 1.069× |
| Seed portfolio | 52.97 | 6.2% | 1.032× |
| Void relocation | 42.74 | 5.0% | 1.026× |
| Sweep ranking and setup | 31.79 | 3.7% | 1.019× |

All eight sweeps together took 301.91 s. That includes the move search
and ranking rows above. CUDA ranked all 136 sweeps. CPU kernels scored
all 3,449,222 margin targets. The regional swap stage recorded 857,793
scored candidates and 464,713 CUDA trials. These counters can include
different work because the scorer evaluates prefixes.

## Benchmark timing

The evaluator sums time inside `place()` over all designs. The two IBM
runs recorded 929.25 and 908.89 summed seconds. The stage profile above
uses internal timers for consistent percentages. Other diagnostics shared
resources during the later run, so the comparison cannot isolate the
effect of each change.

## Five papers and the experiments they suggested

1. **Batch the work inside a single decision first.**
   [ABCDPlace, Lin et al.](REFERENCES.md#ref-21) studies parallel detailed
   placement. In instrumented replays of IBM10 sweeps one and eight,
   [single-target pairs](../src/placer/scoring/incremental.py)
   accounted for 939 of 1,166 and 1,622 of 1,971 group calls, respectively.
   They cost 0.36 of 2.43 s and 0.58 of 2.81 s. Test a compiled loop that
   prepares pair indices and net unions in rank order. Use the current
   committed floor for legality and scoring. Measure time per tested target.

2. **Reduce routing-grid memory traffic.**
   [Halide, Ragan-Kelley et al.](REFERENCES.md#ref-63) explores how to
   schedule stencils and reductions for locality. IBM10 sweeps one and
   eight spent 0.27 and 0.34 s in [strip smoothing](../src/placer/scoring/incremental.py#L683).
   NumPy in-place partition took another 0.19 and 0.27 s across the sweeps
   respectively. Test smaller blocks of targets that keep the raw and
   smoothed strips in cache. Preserve the scalar reduction order for exact
   decisions. These kernel timings are nested inside search.

3. **Amortize initialization across designs in the development runner.**
   [SOCK, Oakes et al.](REFERENCES.md#ref-64) studies repeated imports.
   In three separate fresh processes the [DREAMPlace availability check](../src/dreamplace_bridge/run_bridge.py#L270)
   took 4.34 of 7.82 s of setup on IBM10, 2.46 of 6.95 s on IBM17 and
   2.39 of 3.35 s on IBM04. Its result is already cached per process.
   Compare three persistent, independently started workers against one
   process per design. Load fresh design and evaluator state every time.
   Measure peak GPU memory and summed placer runtime.

4. **Check dependencies before extending parallelism across moves.**
   [Ludwin and Betz](REFERENCES.md#ref-62) reprocess conflicting moves.
   The [earlier speculative search](REFERENCES.md#ref-22) lacked a reliable
   invalidation rule. Start by recording dependencies and measuring the
   fraction of reusable evaluations without changing the serial search.
   Disjoint macros may share nets, smoothed strips or the global density
   and congestion cutoffs. Recheck stale scores before an ordered commit.

5. **Fuse selection only on existing GPU batches.**
   [Billion-Scale Similarity Search with GPUs, Johnson et al.](REFERENCES.md#ref-65)
   describes selecting a small subset in registers. Profile the two
   [CUDA top-k reductions](../src/placer/scoring/cuda_trials.py)
   separately. If they dominate, compare a fused double-precision
   implementation against PyTorch, including launch and synchronization
   time. The earlier CPU/GPU sweep comparison favored CPU on IBM grids.

For every experiment compare fixed inputs, trial counts, gains, rankings
and returned placements. Follow with an isolated run under ordinary time
guards, independent float32 scoring and full active hierarchy checks.
Keep the external evaluator unchanged.


## Experiment results

The local tests used matching saved inputs from IBM04 and IBM10, sweeps
one and eight, on a GeForce RTX 4050 Laptop GPU and the host CPU. All
numbers below measure VivaPlace. The references motivate the experiments.

| Experiment | Decision | Evidence |
|---|---|---|
| [ABCDPlace](REFERENCES.md#ref-21) | Keep compiled packing of touched nets. Drop the separate pair filter. | Packing improved all four sweep averages over sparse density alone. The filter increased IBM10 sweep one from 1.79 to 1.89 s. |
| [Halide](REFERENCES.md#ref-63) | Keep sparse density previews. Drop row-wise smoothing. | Density ran 1.59–3.47× as fast across four sets of 200 soft batches. Maximum cost difference was below 6.67 × 10⁻¹⁶. Row-wise smoothing lost seven of eight comparisons. |
| [SOCK](REFERENCES.md#ref-64) | Reuse imports and the installation probe in the development runner. | The [suite retest](PROGRESS.md) measures three spawned workers with fresh per-design state. |
| [Deterministic parallel placement](REFERENCES.md#ref-62) | Drop GPU scoring across moves. | A 16-move window invalidated outstanding scores on commits. IBM10 sweep eight launched 6,761 GPU trials and took 4.66–5.07 s against 2.05–2.16 s. Some predicted gains differed in their last bits. |
| [GPU selection](REFERENCES.md#ref-65) | Keep one double-precision CUDA reduction per swap candidate for supported grids. | In the prototype the two tail reductions together ran 1.61–2.37× as fast. Complete scoring including transfers improved 1.15–1.37×. |

The final CPU replay alternated the original sweep, sparse density and both CPU
changes, then reversed that order. Each row averages two runs with the same
order of targets. All trial counts, proposed moves, coordinates and gains
matched. The table measures move search only. A fast kernel can have a much
smaller effect on an entire sweep.

| Design and sweep | Targets | Original seconds | Sparse density | Plus compiled packing |
|---|---:|---:|---:|---:|
| IBM04, 1 | 19,448 | 0.672 | 0.674 | 0.653 |
| IBM04, 8 | 26,990 | 0.831 | 0.809 | 0.767 |
| IBM10, 1 | 34,381 | 2.044 | 1.885 | 1.761 |
| IBM10, 8 | 46,003 | 2.299 | 2.239 | 2.135 |

Summing the eight original search runs gives 11.69 s. Sparse density alone
took 11.21 s and the combination took 10.63 s, a **1.10×** speedup. The
earlier pilot measured 11.34, 10.89 and 10.35 s respectively.

The final GPU test used swap batches of 16, 32 and 48 on the two saved
pre-sweep placements. Alternating 100-call runs included copying results
back to the CPU. Complete scoring took 759–1,105 μs per batch with
PyTorch and 581–934 μs with the fused reducer. The paired speedups
ranged from **1.13× to 1.37×**. The largest absolute score difference was below
5 × 10⁻¹⁶. The production implementation keeps the CPU sweep scoring
policy, reference checks for close calls and final float32 evaluation.

## Route reuse and swap replay

These rejected experiments extended the [batching](REFERENCES.md#ref-21) and
[locality](REFERENCES.md#ref-63) experiments. The baseline already uses
compiled pin packing, sparse density previews and the custom GPU reduction.

Soft targets frequently differ in position while sending every moving pin
to the same routing cell. Those targets can share the routing grid, smoothing
and congestion reduction within one prepared source. This saves work without
discarding targets. Each target still gets its own wirelength, density and
margin cost. Distinct offsets on the moving module disable reuse.

These are sums over two passes through each of four saved IBM04 and IBM10
searches, sweeps one and eight. Each experiment alternated execution order
and kept the proposal order, actual moves, gains and trial counts identical.

| Experiment | Baseline seconds | Candidate seconds | Time saved |
|---|---:|---:|---:|
| Share soft routes within a batch | 10.701 | 8.976 | 16.1% |
| Compile local target generation with route sharing enabled | 9.086 | 8.919 | 1.8% |
| Compact hard density grids in place with both changes enabled | 8.919 | 8.622 | 3.3% |

The first and second rows came from separate runs. The second and third
rows share the middle measurement. The density change preserves the original
nonzero order, NumPy partition and summation. Writing changed congestion
cells directly into the candidate buffer regressed both samples. Across
300 calls per sweep, each timed 12 times per variant, the totals rose from
269 to 274 ms and from 227 to 246 ms. That change was removed.

The rejected CUDA experiment replayed two-member soft swaps on the same pre-sweep inputs.
For each batch size the timing alternated six samples per version, with 100
score calls per sample and a paired score check. Timings below include
transfer and synchronization. Each row compares medians in microseconds
per call. The sizes include padded and exact-fit batches. Some small batches
bypass the GPU in production under the existing thresholds.

| Batch | IBM04 eager | IBM04 replay | IBM10 eager | IBM10 replay |
|---|---:|---:|---:|---:|
| 12 | 662 | 554 | 668 | 559 |
| 16 | 746 | 583 | 751 | 675 |
| 24 | 701 | 531 | 833 | 704 |
| 32 | 704 | 590 | 950 | 789 |
| 36 | 731 | 587 | 1,016 | 805 |
| 48 | 769 | 615 | 978 | 827 |

All 12 comparisons matched scores exactly and ran 1.11–1.32× as fast.
Paired full-placement tests below showed a regression in the swap
stage. The two-member replay code was removed.

### Combined CPU replay

A separate test used the experimental CPU code and the preceding scorer on the
same saved targets, with old, new, new, old execution order. Both versions
ran in the same process after warmup. The four pairs below show mean move
search seconds per sweep. All gains and moves matched.

| Input | Previous | New | Speedup |
|---|---:|---:|---:|
| IBM04 sweep 1 | 0.733 | 0.593 | 1.24× |
| IBM04 sweep 8 | 0.851 | 0.681 | 1.25× |
| IBM10 sweep 1 | 2.317 | 1.719 | 1.35× |
| IBM10 sweep 8 | 2.843 | 1.859 | 1.53× |

Total search time over eight measurements fell from 13.49 to 9.70 s
(1.39×). These fixed-input timings exclude proposal generation,
ranking, checkpoint selection and external evaluation. See the
[IBM suite runs](PROGRESS.md) for end-to-end timings.

The first full retest spent 25.8 s in IBM15 sweeps against 15.6 s
previously. An isolated replay started from the same saved pre-sweep
coordinates and ran all eight sweeps, including ranking, contract checks
and checkpoint selection. After one warmup, the previous version took
15.02 and 12.97 s and the new version took 12.71 and 12.18 s in the
same old, new, new, old order. Mean time fell from 14.00 to 12.44 s
(11.1%). Mean move search took 8.79 and 7.58 s. Every sweep matched
the production scores and target counts. Every replay returned identical
coordinates. The isolated test did not reproduce the slowdown.

### Paired placement calls and the replay decision

IBM04, IBM09 and IBM15 had the largest slowdowns in the first full
retest. Three workers each ran one of these designs four times with fresh
placement state and cached CPU DREAMPlace outputs. The input checks used
the earlier float32 coordinates and full active hierarchy audit. All 12
calls matched. IBM04 and IBM15 ran old, new, new, old. IBM09 used the
reverse order. Both the CPU changes and two-member CUDA Graph replay
were enabled together in the new version.

| Mean seconds | IBM04 old → new | IBM09 old → new | IBM15 old → new |
|---|---:|---:|---:|
| Move search | 6.96 → 5.98 | 6.76 → 5.40 | 9.86 → 8.16 |
| All eight sweeps | 10.08 → 9.32 | 8.84 → 7.24 | 13.64 → 12.24 |
| Regional swaps | 4.19 → 3.43 | 4.64 → 5.19 | 5.88 → 6.64 |
| Placer call | 28.65 → 28.29 | 29.00 → 26.93 | 39.16 → 40.38 |

Summed across six calls per version, move search fell from 47.16 to
39.08 s and sweeps fell from 65.11 to 57.59 s. The CPU changes were
later removed after the [full retest](ibm_route_retest_20261216.csv)
took longer with identical proxy. Regional swaps rose from 29.42 to 30.52 s, a 3.8% slowdown.
This stage uses the two-member GPU path and excludes the new CPU sweep
work. The isolated GPU advantage failed to translate into consistent
regional gains, so production keeps ordinary CUDA launches for swaps.
The earlier single-member and encoder graphs remain in place. These
three designs were selected to investigate regressions and do not
represent a suite average.
