# Benchmark results

Suite runtime is the sum of the evaluator’s per-design `place()` durations.
Every call contributes its full duration, including calls that overlap.
Loading, validation and external scoring outside the call are excluded.
Stage rows sum internal timers and can be nested within other rows.

The [IBM runner](../test/README.md#parallel-ibm-retests) can process different
designs in parallel. Each worker handles one design at a time.

## Scoring kernels and persistent IBM workers · 2026-12-16

This is the restored production version. All 84 recorded source, model and
runner fingerprints matched the saved run after rollback. The timings
below come from that run. The later experiments reduced move-search time
but increased summed placer runtime with unchanged proxy.

All [17 IBM designs](ibm_iter_retest_20261216.csv) ran faster than in the
[previous retest](ibm_deep_retest_20261216.csv). Mean proxy stayed at
**1.117058593**. Returned float32 coordinates, wirelength, density,
congestion, pre-sweep inputs, pass counts, all 136 sweep results, checkpoint
scores and hierarchy metrics matched design by design. All active contracts
passed with zero hard overlaps. The known inactive hierarchy limit violations
on IBM03, IBM10 and IBM15 remain unchanged.

| Seconds | Previous | Retest | Speedup |
|---|---:|---:|---:|
| Summed placer runtime | 908.89 | 721.51 | 1.26× |
| Hierarchy setup | 110.97 | 49.12 | 2.26× |
| Regional swaps | 114.10 | 102.21 | 1.12× |
| Eight margin sweeps | 301.91 | 255.48 | 1.18× |
| ↳ Move search | 218.89 | 181.47 | 1.21× |
| ↳ Ranking and setup | 31.79 | 28.82 | 1.10× |

Both runs used the same design order, three concurrent workers, cached
CPU DREAMPlace, normal time guards and the same frozen model. There were
49 cache hits, 3,449,222 margin targets, 857,793 regional swap candidates
and 464,713 CUDA swap trials.

IBM01 took 0.79 s longer in the sweeps. Swaps took 0.04–1.68 s longer
on IBM01, IBM02, IBM03, IBM11 and IBM14. Each still finished faster
overall. Independent rescoring on fresh netlists matched every proxy
component exactly and checked fixed positions, bounds and hard legality.
The maintained suites passed 255 tests and skipped the optional Qt module.
Its three tests passed separately with pyqtgraph size-hint errors at exit.

The [development runner](../test/diagnostic/run_ibm_workers.py) reused
three spawned processes across designs. Each design received a fresh placer,
benchmark, evaluator and private solver scratch directory. The three initial
designs spent 16.10 s on hierarchy setup versus 16.84 s previously. For
the 14 subsequent designs setup fell from 94.13 to 33.02 s. Peak PyTorch
GPU allocation ranged from 215 to 293 MiB per worker. The earlier run
overlapped other diagnostics and used a new process for each design.
The comparison combines code changes, worker reuse and system load.

The [fixed-input experiments](PERFORMANCE_RESEARCH.md#experiment-results)
retained compiled pin packing, sparse soft density previews and a fused
CUDA reduction. They rejected row-wise smoothing, the separate pair filter
and speculative scoring across moves. The [scoring rules](ARCHITECTURE.md#trial-scoring-and-audits)
and [CUDA trial policy](ARCHITECTURE.md#cuda-refinement) keep the original
candidate order, exact checks and quotas. The global checkpoint restore issue
remains open.

## Rejected CPU route reuse and density compaction · 2026-12-16

The [experimental 17-design retest](ibm_route_retest_20261216.csv) reproduced
the [previous placements](ibm_iter_retest_20261216.csv) exactly. Fresh
scoring matched all wirelength, density, congestion and proxy values.
Mean proxy was **1.117058593** with zero hard overlaps. Bounds, fixed
positions and all active hierarchy checks passed. The known inactive
hierarchy limit violations on IBM03, IBM10 and IBM15 are unchanged.
All 136 sweep results, pre-sweep inputs, work counts, checkpoint costs
and hierarchy metrics matched. The suite tested 3,449,222 margin targets
and 857,793 regional swaps, including 464,713 CUDA swap trials.

| Seconds | Previous | Experimental CPU changes |
|---|---:|---:|
| Summed placer runtime | 721.51 | 755.50 |
| Hierarchy setup | 49.12 | 56.23 |
| Regional swaps | 102.21 | 111.41 |
| Eight margin sweeps | 255.48 | 250.48 |
| ↳ Move search | 181.47 | 167.84 |

**Move search improved 7.5% on aggregate and ran faster on 14 designs.**
Full placer calls were faster on nine and slower on IBM02, IBM07, IBM10,
IBM13, IBM14, IBM15, IBM17 and IBM18. Summed placer runtime rose 4.7%.
Both measurements used the same ordered queue, three persistent workers,
ordinary guards and 49 CPU DREAMPlace cache hits.
The first three calls accounted for 31.31 s of the 33.99 s increase in
summed placer runtime. The later 14 took 566.71 versus 564.04 s. Variation
in unchanged stages makes attribution uncertain. The suite does not
establish an end-to-end speedup.

We removed same-cell route reuse, compiled local probe generation and
in-place hard density compaction. The [fixed-input measurements](PERFORMANCE_RESEARCH.md#combined-cpu-replay)
showed search gains, but the complete suite had unchanged proxy and
higher runtime. Only `margins.py` and `incremental.py` differed from the
accepted production files in this test.
The maintained suites passed 258 tests and skipped the optional Qt module.
The global checkpoint restore issue remains open.

## Two-member CUDA Graph experiment · 2026-12-16

These experimental runs combined CPU route reuse with CUDA Graph replay
for swap pairs. The pair replay has since been removed.

Two 17-design retests matched the [preceding placements](ibm_iter_retest_20261216.csv)
on every returned float32 coordinate and evaluator component. The mean proxy
remained **1.117058593**. Fresh rescoring of all 34 outputs verified fixed
positions, bounds and zero hard overlaps. All active hierarchy checks passed.
The known inactive limit violations on IBM03, IBM10 and IBM15 are unchanged.
Both runs reproduced the inputs, checkpoint costs and all 136 sweep results
from the previous retest, with 3,449,222 margin targets, 857,793 regional
swap candidates and 464,713 CUDA swap trials per suite.

| Seconds | Previous | [Run 1](ibm_fused_retest_20261216.csv) | [Run 2](ibm_fused_repeat_20261216.csv) |
|---|---:|---:|---:|
| Summed placer runtime | 721.51 | 784.59 | 797.34 |
| Hierarchy setup | 49.12 | 53.42 | 62.60 |
| Regional swaps | 102.21 | 112.00 | 117.05 |
| Eight margin sweeps | 255.48 | 259.60 | 257.03 |
| ↳ Move search | 181.47 | 172.96 | 173.68 |
| ↳ Ranking and setup | 28.82 | 31.38 | 32.22 |

Both new runs took longer overall. The move search improved 4.7% and
4.3%, while other stages including unchanged setup and ranking varied.
Nine placer calls were faster in run one and seven in run two. All three
runs used the same ordered queue, three persistent workers, 49 cached
CPU DREAMPlace calls, ordinary guards and the same model. The full runs
alone cannot isolate the cost of the changes.

[Matched tests](PERFORMANCE_RESEARCH.md#route-reuse-and-swap-replay)
compare shared soft routes, compiled local probe generation, in-place hard
density compaction and two-member CUDA Graph replay. In [paired placement
calls](PERFORMANCE_RESEARCH.md#paired-placement-calls-and-the-replay-decision)
the sweeps improved 11.5% but regional swaps slowed 3.8%. The CPU
changes were tested separately and subsequently removed. Swap replay and
direct writes to the sparse congestion buffer were also discarded.
The maintained suites passed 258 tests with one optional Qt module skipped.
The global checkpoint restore issue remains open.

## CPU scoring and hierarchy retest · 2026-12-16

All [17 IBM placements](ibm_deep_retest_20261216.csv) matched the
[preceding run](ibm_retest_20261216.csv) on evaluator scores, float32
coordinates, pre-sweep placements, pass counts, all 136 sweep results,
checkpoint costs and final hierarchy metrics. The mean proxy was
**1.117058593**. Independent rescoring verified legality, fixed positions,
bounds, zero hard overlaps and every active hierarchy contract. The known
inactive hierarchy limit violations on IBM03, IBM10 and IBM15 are unchanged.

| Summed seconds | Before | After | Speedup |
|---|---:|---:|---:|
| Summed placer runtime | 929.25 | 908.89 | 1.02× |
| Hierarchy setup | 106.13 | 110.97 | 0.96× |
| Regional swaps | 110.24 | 114.10 | 0.97× |
| Eight margin sweeps | 346.15 | 301.91 | 1.15× |
| ↳ Move search | 244.89 | 218.89 | 1.12× |
| ↳ Checkpoint selection | 44.23 | 23.44 | 1.89× |

The [scoring changes](ARCHITECTURE.md#trial-scoring-and-audits) keep the
frozen ranker and all target quotas. Both runs used three workers, cached
CPU DREAMPlace outputs and ordinary guards. They evaluated 3,449,222
margin targets and 857,793 regional swaps. Search and checkpoint selection
are included in the eight-sweep row.

Ten designs ran faster. IBM02, IBM03, IBM04, IBM08, IBM09, IBM16 and
IBM18 ran slower. Summed placer runtime fell 2.2%. Tests, split diagnostics,
swap benchmarks and independent rescoring overlapped portions of this run.
Their impact on the timers is unknown. Hierarchy setup includes copying a
pristine evaluator, which shifts some work out of checkpoint selection.

The [split replay](../test/diagnostic/profile_hierarchy_splits.py) matched
the Python partitions and cut ratios for all three IBM17 and twenty IBM10
splits. IBM04 had no eligible splits. A separate CPU comparison scored
7,680 identical hard–hard, hard–soft and soft–soft swaps on IBM04 and
IBM10. All scores matched exactly. Summing four-run medians for the three
swap types gave 320 → 305 ms on IBM04 and 599 → 602 ms on IBM10.
This comparison isolates CPU scoring. Regional search includes candidate
filtering, GPU prefixes, commits and audits.

Raw timings, placement arrays, verification results, source hashes and replay
commands are in `ml_data/cuda_refinement/ibm_deep_20261216/trial/`.
This run excludes NG45 and fresh solver timing. The shared rollback-cache
issue remains open.

## Full IBM retest · 2026-12-16

All **17 IBM designs** ran faster than in the [December 15 retest](search_yield.csv).
The [per-design results](ibm_retest_20261216.csv) show identical returned
float32 coordinates, evaluator scores, hierarchy metrics, pre-sweep floors
and pass score counts. The mean evaluator proxy stayed at **1.117058593**.
All designs passed independent rescoring, fixed-position, bounds, both hard
overlap checks and the active hierarchy contract. IBM03, IBM10 and IBM15
had the same inactive hierarchy limit violations as before.

| Summed seconds | Dec 15 | Dec 16 | Speedup |
|---|---:|---:|---:|
| Summed placer runtime | 1,833.52 | 929.25 | 1.97× |
| Initial transformer pass including exact scoring | 41.05 | 28.36 | 1.45× |
| Eight margin sweeps | 906.21 | 346.15 | 2.62× |
| ↳ Ranking and setup | 84.01 | 30.83 | 2.73× |
| ↳ Move search | 627.51 | 244.89 | 2.56× |
| ↳ Sweep audits | 105.91 | 25.18 | 4.21× |
| ↳ Checkpoint selection | 86.86 | 44.23 | 1.96× |

The pass times are included in placer time. The sweep breakdown excludes
some setup and final verification. All 136 sweeps used CUDA ranking and
matched the previous ranked counts, trial counts, proposed and retained
counts and search scores. Both runs tested 3,449,222 targets and selected
sweep eight on all designs. The [CPU batch scorer](ARCHITECTURE.md#trial-scoring-and-audits)
handled margin trials on these grids. This comparison includes the earlier
CUDA inference improvements and the CPU scoring changes.

Both runs used three workers, normal time guards and cached CPU DREAMPlace
outputs. This run had 49 cache hits and no fresh solver calls. Independent
rescoring finished separately. Raw results, saved placements, source hashes
and traces are under `ml_data/cuda_refinement/ibm_20261216/trial/`.
NG45 was outside this retest. The shared rollback-cache issue remains open.

### Further scoring experiments · 2026-12-16

The 17-design run spent 244.89 s on margin move search, 110.24 s on regional
swaps and 106.13 s on hierarchy setup. Together they took 52.7% of 875.06 s
on the internal monotonic clock. Sweep ranking and setup took 3.5%. Even
eliminating that entire 30.83 s would yield only 1.037× overall at fixed work.

Two saved inputs were replayed with the current code and two experimental
variants. Times are seconds for all eight sweeps. Each variant ran once
per design with warmed kernels. The table includes move search in each total.

| Design | Variant | Move search | Sweep total | Evaluator proxy |
|---|---|---:|---:|---:|
| IBM10 | Current | 20.66 | 29.53 | 1.096241951 |
| IBM10 | Density and blockage | 17.47 | 25.81 | 1.096241951 |
| IBM10 | Also dispatch exact swaps | 16.82 | 25.37 | 1.096241951 |
| IBM04 | Current | 7.40 | 11.21 | 0.942863345 |
| IBM04 | Density and blockage | 6.62 | 10.45 | 0.942863345 |
| IBM04 | Also dispatch exact swaps | 6.68 | 10.51 | 0.942863345 |

- Soft density took 39–40% of soft trial time on IBM10 sweeps one and
  eight. After removing the source, adding a target can only increase
  occupancy. Use the baseline top-k cutoff to skip lower cells during
  selection, keeping all ties. Fall back for nonpositive cutoffs. Changing
  reduction order changed individual density costs by up to 7.8e-16 in
  9,600 synthetic trials. Recompute winners, close ties and threshold cases
  with the original reducer before committing.
- The existing Numba blockage kernel handled one or two rectangles directly.
  All 3,000 synthetic cases matched the reference grids exactly.
- The existing endpoint swap scorers matched all 3,903 single-target
  two-member swaps checked in sweeps one and eight. The experiment dispatched
  only when both targets exactly reversed the committed centers. The extra
  dispatch showed no clear benefit on IBM04.

Each variant tested 505,289 targets and retained 5,480 moves across both
inputs. Candidate order, all 6,884 proposed moves and gains, sweep inputs,
checkpoint scores and returned float32 coordinates matched. Independent
scoring, legality and active hierarchy checks passed. IBM10 sweep one search
took 5.40 s with compilation versus 1.96 s warm for density and blockage.
These are experimental replays. Production is unchanged and a full-suite
comparison with ordinary time guards remains open. Profiles, commands and
replay files (`*_deep_control`, `*_deep_trial`, `*_deep_pair`) are under
`ml_data/cuda_refinement/inference_20261216/`.

A separate setup profile found 21.28 million `_edge_lookup` calls on IBM17.
The [existing Numba split diagnostic](../test/diagnostic/profile_hierarchy_splits.py)
reproduced all 23 captured partitions and cut ratios. Summing per-split
medians over two warm repetitions gave 2,486 → 112 ms on IBM17 (3 splits)
and 73.7 → 23.0 ms on IBM10 (20 splits). IBM04 had no qualifying splits.
Several small splits were slower. These timings cover splitting alone.
Keep the diagnostic offline until the dense scratch space, compensated
summation and small-input crossover are addressed. The raw comparison is
in `deep_splits/results.json` alongside the replays.

## Placement scoring and validation · 2026-12-16

The [scoring and audit changes](ARCHITECTURE.md#trial-scoring-and-audits)
keep the frozen ranker, move sequence, exact quotas and legality thresholds.
These paired runs replayed the same saved post-ranking floor on each design.
The control is the CUDA inference and replay version below. Times in seconds
include all eight sweeps, setup and independent checkpoint selection.

| Design | Ranking | Search | Audit | Checkpoint selection | Total | Speedup | Evaluator proxy in both |
|---|---:|---:|---:|---:|---:|---:|---:|
| IBM10 | 3.86 → 3.29 | 38.93 → 20.80 | 7.91 → 2.08 | 5.30 → 3.24 | 56.51 → 29.90 | 1.89× | 1.096241951 |
| IBM04 | 2.30 → 1.86 | 12.59 → 7.56 | 2.36 → 1.28 | 1.27 → 0.94 | 18.61 → 11.70 | 1.59× | 0.942863345 |

All 16 rankings, sweep inputs, predicted gains, search scores, checkpoint
scores and returned coordinates matched. IBM10 tested 321,789 targets and
retained 3,588 moves. IBM04 tested 183,500 and retained 1,892. Both
passed independent float32 scoring, legality and hierarchy checks.
The raw `*_replay` and `*_verified` runs are under
`ml_data/cuda_refinement/inference_20261216/`. The measurements are single
replays on an RTX 4050 Laptop GPU with warm Numba caches. GPU clocks,
contention, compilation and time guards can affect other runs.

The new Numba scorer beat CUDA trials in both alternating pairs on the
2,255-cell IBM10 grid. Sweep one took 2.50–2.52 s on CPU and 3.45–4.09 s
with CUDA trials. Sweep eight took 3.01–3.46 s and 4.59–5.00 s respectively.
Each pair produced identical target and gain sequences. We raised the
margin trial cutoff to 2,304 cells. This is a conservative cutoff above
the tested grids. The crossover on larger grids remains unmeasured.
Ranking and eligible regional swap batches still use CUDA. A separate
24- and 38-score selection probe took 53–63 µs for CPU selection after
transfer versus 87–109 µs for captured GPU top-two selection and readback.
The CPU retains ordered winner selection and the close-call checks.

The final IBM10 placement with normal deadlines and cached CPU DREAMPlace
results took **79.39 s** versus 111.82 s for the control (1.41×). An
intermediate build took 74.82 s. The control overlapped other verification
work, so the full-run comparison is indicative. The final run matched
all 19 recorded pass score counts and internal endpoint scores, all eight
rankings and sweep inputs, the returned coordinates, and the active,
child, parent and island metrics. The external evaluator reported
1.096241951 and zero overlaps. The active hierarchy contract passed.

| IBM10 stage | Control seconds | Final seconds | Work in both |
|---|---:|---:|---|
| Regional swaps | 7.82 | 7.35 | 46,698 scored |
| Strong soft repair | 2.74 | 1.77 | 30,563 scored |
| Void relocation | 5.69 | 5.16 | 96 scored |
| Initial transformer pass | 2.64 | 2.54 | 16 exact scores |
| Eight margin sweeps | 55.91 | 30.45 | 321,789 targets and 31 full search scores |

The maintained suites passed 239 tests. Three optional Qt tests passed
separately with the existing `LabelItem.sizeHint` errors at shutdown.
The IBM01 expired-region probe
used fresh CPU DREAMPlace results, completed 17 escape and 23 strong-repair
scores, and returned 0.909989953 with zero overlaps. The December 15 retest
remains the latest 21-design result. The shared rollback-cache issue remains open.

## CUDA inference and sweep replay · 2026-12-16

The [CUDA sweep path](ARCHITECTURE.md#cuda-refinement) uses the same frozen
weights, graph partitions, exact quotas and eight radii. On the RTX 4050
Laptop GPU, 31 alternating, synchronized forward calls per arm on each
first-sweep batch gave these medians after warmup. The baseline uses the
original eager encoder and spatial attention. These times exclude proposal
generation, graph capture, candidate sorting and placement search.

| Design | Candidates | Eager | Fused attention and encoder replay | Speedup |
|---|---:|---:|---:|---:|
| IBM10 | 13,893 | 40.35 ms | 5.51 ms | 7.32× |
| IBM04 | 6,641 | 26.55 ms | 3.35 ms | 7.93× |

The following single paired replays start from the same saved post-ranking
coordinates on each design. Each includes setup, graph capture, ranking,
live move scoring, audits and independent float32 checkpoint selection.
Times are elapsed seconds for the eight sweeps alone. Contention and GPU
clocks vary, particularly during the short bursts of trial scoring.

| Design | Ranking before → after | Search before → after | Total before → after | Evaluator proxy in both |
|---|---:|---:|---:|---:|
| IBM10 | 5.12 → 3.86 | 39.56 → 38.93 | 58.65 → 56.51 | 1.096241951 |
| IBM04 | 2.37 → 2.30 | 17.73 → 12.59 | 23.61 → 18.61 | 0.942863345 |

Both matched all eight sweep inputs, trial counts, proposed and retained
counts, internal scores, evaluator checkpoints and final float32 coordinates.
Both passed the hierarchy and legality checks with zero overlaps. Sweep
eight won both. IBM10 kept 292,116 CUDA trials. IBM04's 930-cell grid used
CPU trial scoring after a GPU-only change took 28.76 s overall. The 1,024-cell
cutoff is a heuristic based on these two input sizes. Its benefit on other
grids is unverified.

The fused kernels matched eager attention weights and residuals exactly on
both first-sweep batches. Repeated eager atomic pooling could change close
ranks. Ordered pooling gave identical logits in 31 repeats per design.
With the same pooling order, fused and eager attention produced identical
logits on all 16 sweep inputs. A second replay reproduced every optimized
candidate order.
Against the saved eager orders, up to six candidate positions differed per
sweep, with no effect on either measured trajectory. Other inputs could
select different moves. Raw measurements are under
`ml_data/cuda_refinement/inference_20261216/`. The latest 21-design
measurement remains the December 15 retest below.

A normal-deadline IBM10 placement with cached CPU DREAMPlace results
returned the same coordinates and 1.096241951 evaluator proxy with zero
overlaps and a passing active contract. Its 111.82 s placement time
overlapped other verification work. The maintained suites passed 237 tests.
The three optional Qt dashboard tests passed separately with the existing
`LabelItem.sizeHint` exit errors.

## Seed legality and discarded search work · 2026-12-15

The [search retest](search_yield.csv) ran placement and all eight sweeps on
17 IBM and four NG45 designs with normal deadlines, cached CPU DREAMPlace
outputs and CUDA refinement. The comparison uses the [previous checkpoint
replay](checkpoint_replays.csv). Lower float32 evaluator proxy is better.

| Suite | Prior mean | New mean | Change |
|---|---:|---:|---:|
| IBM | 1.132360746 | 1.117058593 | −0.015302153 |
| NG45 | 0.697111040 | 0.697111040 | 0 |
| Combined | 1.049456040 | 1.037068583 | −0.012387457 |

Six designs improved, fourteen were unchanged and IBM02 regressed from
1.066177 to 1.073175 despite entering the sweeps at a better score.
Every design selected sweep eight. Independent float32 rescoring matched
all 21 results. Fixed positions, bounds, both overlap checks, active
contracts and all four NG45 tag checks passed. IBM03 exceeded the inactive
child spread limit. IBM10 and IBM15 retained previously reported inactive
violations. The CSV gives the excess for each metric.

The [seed portfolio](ARCHITECTURE.md#3-seed-portfolio-selection) now
corrects movable boundary contacts before scoring and requires hard legality
at selection. On IBM02, 03, 08, 13, 17 and 18, rounding had put hard box
edges up to 0.00000763 microns off canvas. On IBM17 that made the initial
checkpoint unavailable when swaps violated island limits. The new search
restored both invalid swap rounds and kept a legal intermediate floor.
IBM17 improved from 1.428485 to 1.334297 after all sweeps.

- Ending recursion on an immutable prefilter failure reduced solver requests
  from 67 to 61 with identical seed choices. IBM07 still selected the
  second recursive seed. A rejected parent could have a winning descendant
  on a different input.
- The final density soft-soft leg skipped 22 times in 41 main swap rounds.
  All 22 skips ended in audited restores, discarding 1,102 provisional
  accepts. Physical regional swap trials fell from 1,316,748 in the earlier
  full run to 1,035,587. This includes changes to the search trajectories.
- One kick per opportunity reduced direct coldspot candidates from 95 in
  the earlier profile to 19. NVDLA retained the sole direct win. Subsequent
  micro-shifts improved 18 designs. Later kick variants may win elsewhere.
- Fixed-work checks on IBM02, 10, 13 and 17 reproduced all four measured
  pre-sweep floors after the rollback counter correction. The phase-local
  cache reused 812 of 2,013 hard-island measurements. Separate repeats
  under heavier load diverged on IBM10, 13 and 17 with normal time guards.
  IBM10 missed interleaved soft repair when region time ran low.

The CSV records each placement call in seconds. Three workers shared the
GPU and other checks ran concurrently. Summed placer runtime was 2,015.26 s.
Fresh solver time and external validation are excluded. This comparison
establishes reduced trial counts.
The first four runs preceded the final bookkeeping cleanup. Corrected counts
gave the same plateau decisions and the fixed-work checks above confirmed
the same coordinates. Logs are under
`ml_data/cuda_refinement/yield_20261215/`.

The maintained suites passed 234 tests. Three optional dashboard tests
passed separately with the existing Qt `LabelItem.sizeHint` exit errors.
The expired-region check passed with 17 escape trials and 23 strong-repair
trials. The shared position-cache restore issue remains open.

## Repeated search and checkpoint selection · 2026-12-15

The [refinement pass](ARCHITECTURE.md#spatial-transformer-refinement)
now verifies the legal starting floor and sweeps six and eight using the
float32 evaluator. All eight sweeps still run. [Matched replays](checkpoint_replays.csv)
used the 21 saved post-ranking floors from the CUDA retest below. These
measure the refinement stage alone. Earlier placement and time guards
were outside the replay.

| Suite | Designs | Previous mean | Selected mean |
|---|---:|---:|---:|
| IBM | 17 | 1.132536271 | 1.132360746 |
| NG45 | 4 | 0.697111040 | 0.697111040 |
| Combined | 21 | 1.049598132 | 1.049456040 |

The replay returned the best previously measured stopping point on all 21
inputs, with identical coordinates. IBM16 improved from 1.157228112 at
eight to 1.154244184 at six. The other 20 retained sweep eight. Checkpoint
comparison took 72.00 summed seconds across designs. Skipping
stationary singleton targets removed 15,572 trials, leaving 3,761,815.
Removing the widest extra soft targets on sweep seven instead reduced
trials to 3,719,751 but worsened mean proxy to 1.049743564. Eight designs
regressed and four improved. That reduction was rejected.

On IBM17's saved input the initial ranker rejected 9,736 of 9,758 proposals
before checking hard legality because they left an already failing island's
geometry unchanged. The remaining proposals also failed. The pass restored
the identical validated seed in 4.06 seconds versus 325.86 seconds in the
original run. The two runs had different concurrent loads. Neither this
comparison nor the sweep replay establishes a full-suite speedup.

Normal-deadline runs on IBM01, IBM02, IBM09 and IBM10 reproduced the saved
coordinates byte for byte. All four passed the final audits with zero
overlaps. IBM02 stopped after one unproductive polish round, reducing
relocation scores from 6,735 to 3,442. IBM09 retained its polish gain.
The winning void proposals on IBM01 were scores 12 and 46, and IBM09's
winner was score 43. Neither design accepted a direct coldspot move.
Follow-up micro-shifts gained 0.000266 and 0.003277 internally.

The expired-region IBM01 check passed with 17 escape and 23 strong repair
trials. The maintained suites passed 230 tests. The three optional Qt tests
passed separately with the existing `LabelItem.sizeHint` errors on exit.
Local measurements are under `ml_data/cuda_refinement/fixes_20261215/`.

## CUDA refinement

The [accelerated path](ARCHITECTURE.md#cuda-refinement) keeps the frozen ranker,
ordered search and exact acceptance gates. These retests used a GeForce RTX
4050 Laptop GPU with 6 GiB of memory.

### Full CUDA refinement retest · 2026-12-15

| Suite | Valid | Float32 mean proxy | Change from earlier run | Summed placer runtime |
|---|---:|---:|---:|---:|
| IBM ICCAD04 | 17/17 | 1.132536271 | −0.000890262 | 1,783.70 s |
| NG45 | 4/4 | 0.697111040 | +0.000590652 | 193.36 s |
| Combined | 21/21 | 1.049598132 | −0.000608183 | 1,977.06 s |

[Per-design scores and audits](cuda_refinement.csv) · [Suite timings](cuda_suite_timings.csv)

Independent evaluator scoring on the saved float32 placements reproduced all
21 scores. All fixed positions, bounds, both hard-overlap checks and active
contracts passed, with zero overlaps. All four NG45 tag checks passed.
IBM10 and IBM15 exceeded inactive hierarchy limits as detailed in the CSV.
The nine designs outside training averaged 0.952022804.

CUDA ranked all 168 sweeps and evaluated 3,090,165 of 3,777,387 move trials
and 646,431 of 1,316,748 regional swap trials. Summed sweep ranking time
fell from 418.61 to 50.66 seconds. IBM17 spent 325.86 seconds in the initial
transformer pass. Hierarchy checks rejected all 9,758 candidates, so the
placer restored the selected seed before the sweeps. IBM17 had the largest
proxy regression (+0.034796).

Both runs used four workers, fresh CPU DREAMPlace seeds and normal deadlines
with the [same timing method](#timing-method). The combined mean weights
designs equally. Twelve scores improved and nine worsened against the
[earlier run](benchmarks.csv). Summed placer runtime fell from
2,079.17 to 1,977.06 s.
Work counts differed, so this comparison cannot isolate the CUDA effect.
Local captures are under `ml_data/cuda_refinement/full_20261215/`.

### Placement comparison

The control ran before the changes with CUDA model inference, CPU feature
preparation and CPU incremental scoring. Both arms used fresh CPU DREAMPlace
seeds with deterministic quotas and search deadlines disabled. The
[comparison runner](../test/diagnostic/run_dreamplace_cuda_comparison.py)
uses `--gpu 0` for this configuration. Its GPU flag selects the solver only.

| Design | Evaluator proxy, both arms | CUDA sweep trials / total | CUDA swaps / physical scores |
|---|---:|---:|---:|
| IBM10 | 1.096241951 | 293,622 / 323,262 | 51,194 / 60,902 |
| IBM04 | 0.942863345 | 142,370 / 184,254 | 28,022 / 68,676 |

Both fixed-work runs reproduced the independently rescored control coordinates
byte for byte. All eight sweeps matched on ranked, tested, proposed and
retained counts and scores. Both designs passed the hierarchy and legality
audits with identical hierarchy vectors and zero hard overlaps. A separate
IBM10 normal-deadline check before the final gain-order correction also
matched the control. The CUDA trial totals include CPU confirmation of winners.

| Time in seconds | IBM10 control | IBM10 CUDA | IBM04 control | IBM04 CUDA |
|---|---:|---:|---:|---:|
| Sweep preparation and ranking | 38.89 | 5.56 | 18.73 | 2.70 |
| Sweep move evaluation | 42.61 | 48.55 | 13.14 | 22.18 |
| Eight sweeps including audits | 87.31 | 60.00 | 33.92 | 26.95 |
| Regional swaps | 15.03 | 8.77 | 4.13 | 7.10 |
| Evaluator-reported runtime | 190.23 | 155.68 | 70.92 | 66.01 |

Ranking accounted for the largest saving. Move evaluation took longer on
both designs and regional swaps took longer on IBM04. Across the two
fixed-work tests, summed runtime went from 261.15 s to 221.69 s. Each arm
ran once with different concurrent workloads. These observations do not
isolate kernel speed or predict summed placer runtime. The local traces and
comparison are under `ml_data/cuda_refinement/{control,final}`.

### Precision and coverage

An early IBM10 replay found two equal-gain targets whose order depended on
CPU occupancy roundoff. The final path keeps that rounding and rechecks close
decisions. A separate NVDLA replay exposed gain differences at the last bit
that affected the order in which failed patches split. After CPU reduction of
each provisional winner, the two NVDLA replays produced byte-identical float32
coordinates on the same saved input. Each tested 67,776 targets with 47 full
scores. CUDA evaluated 60,098 targets. This replay used the saved
`20261215_eight/base` input, separate from the full-suite run below.

The CPU spatial reference also needs all moved members excluded from each
neighbor query. Running the density tests before the spatial fixture exposed
a compiled sort that split a three-member move. A stable sort before the
compiled scan restored agreement with exhaustive distances.

The maintained verification, EDA I/O and visualizer suites passed 225 tests.
The optional Qt dashboard passed three more tests in a separate process
with PySide6 and pyqtgraph, which logged `LabelItem.sizeHint` errors on exit.
The IBM01 expired-region check passed with 17 escape and 23 strong repair
trials.

### DREAMPlace solver check

Each backend ran twice on the same ordinary grouped Bookshelf input for
each design, in CPU, CUDA, CUDA, CPU order. Times below sum subprocess
durations, excluding input conversion.

| Design | CPU seconds | CUDA seconds |
|---|---:|---:|
| IBM10 | 17.252 | 21.862 |
| IBM04 | 12.984 | 18.029 |
| Total | 30.236 | 39.891 |

Across those calls the solver's internal placement timers totaled 19.170 s
on CPU and 31.735 s on CUDA. The corresponding optimizer totals were
18.220 s and 26.516 s. These timers overlap. The solver remained slower on
CUDA even within the process. CPU remains the default and CUDA remains
available with separate cache keys.

## Pre-acceleration spatial transformer · 2026-12-15

Each design uses the same [frozen ranker](HIERARCHY_EXPERIMENTS.md).
Grouped DREAMPlace and local search feed the initial ranking pass, then
eight guided sweeps refine the placement. Lower exact proxy is better.

| Suite | Designs | Mean proxy | Summed placer runtime |
|---|---:|---:|---:|
| IBM ICCAD04 | 17 | **1.133426533** | 1,865.78 s |
| NG45 | 4 | **0.696520388** | 213.39 s |
| Combined | 21 | 1.050206315 | 2,079.17 s |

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
an Intel Core Ultra 9 185H and GeForce RTX 4050 Laptop GPU. The per-design
CSVs record the evaluator’s placement duration in `placer_s`. The suite
CSVs sum these unrounded values in `summed_placer_s`. This includes fresh
solver calls and all eight sweeps. The combined mean weights each design
equally.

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
