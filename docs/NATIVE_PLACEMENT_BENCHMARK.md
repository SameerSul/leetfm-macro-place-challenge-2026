# Native placement comparison, December 10, 2026

The six correctness fixes preserved the exact warm placement on every design and took roughly the same time as the clean baseline. Enabling the compact hierarchy splitter in the benchmark process reduced summed warm placement time by 2.50%, 2.75%, and 2.70% across three paired sweeps. Its cold-seed-cache run returned a worse proxy on IBM03. The compact splitter remains experimental.

## Warm placement

Seconds are medians of the three suite totals. Each suite total sums time inside the placement API across its designs. All three arms returned identical coordinate arrays and evaluator scores in every warm comparison. Lower proxy is better.

| Suite | Designs | Baseline (s) | Six fixes (s) | Fixes + compact (s) | Warm proxy, all arms | Previously published proxy |
|---|---:|---:|---:|---:|---:|---:|
| IBM | 17 | 553.98 | 554.31 | 545.38 | 1.179330889 | 1.181128351 |
| NG45 | 4 | 101.79 | 102.27 | 102.08 | 0.718057707 | 0.717060223 |
| Synthetic | 10 | 386.54 | 386.39 | 367.82 | 1.425907184 | 1.436273508 |
| All designs | 31 | 1,041.56 | 1,042.90 | 1,014.30 | | |

The clean checkout already scored lower than the published IBM and synthetic means and higher than the published NG45 mean. Those differences predate this candidate on the hosted runners. The paired clean-checkout results establish the effect of this branch. [Historical ordinary-guard results](PROGRESS.md)

The compact splitter ran on 18 of 31 designs. Its largest warm saving occurred on syn10_xl, with median placement time dropping from 66.42 s to 49.35 s. On the 17 IBM benchmarks, the paired warm time gains ranged from 1.41% to 1.77%. The four NG45 designs made zero split calls.

## Cold seed cache and legality

The first sweep started each design with an empty DREAMPlace seed cache for each arm. It took 1,680.89 s for baseline, 1,671.84 s with the fixes, and 1,653.67 s with the experimental splitter. Each arm retained its Numba compilation cache between designs on the same worker.

- **Six fixes against baseline.** Thirty of 31 coordinate arrays matched. Ariane136 improved from 0.709506631 to 0.708338141. All three versions reached 0.708338141 in the warm runs.
- **Compact against the six fixes.** Twenty-nine of 31 coordinate arrays matched. IBM03 worsened from 1.014630914 to 1.038057089 and Ariane136 from 0.708338141 to 0.709506631. On IBM03 the small-cluster seed assembly scored seven candidates and retained one with the fixes, versus one scored and none retained with compact. Ariane136 showed timing sensitivity despite making zero splitter calls. Each cold comparison has one observation per design.
- **Validation.** All 372 ordinary and 24 controlled placements passed legality with zero hard overlaps, the final hierarchy audit and fresh saved-coordinate scoring. NG45 tag checks and synthetic ground-truth audits passed where applicable. The native verification job separately passed all 176 tests, including real fixed-cell and inferred-die exports. [Verification run](https://github.com/AbhiByte/leetfm-macro-place-challenge-2026/actions/runs/48668815636)

## Controlled replay and reproducibility

The ordinary comparison ran baseline `07e4e3f`, corrected candidate `d3117c2`, and the same candidate with its experimental splitter selected in a separate process. Each design ran all arms sequentially on one x86-64 GitHub-hosted worker. Arm order rotated. Ten workers shared the design list, and each restored the same preflight-verified DREAMPlace CPU runtime. The totals exclude build, queue, artifact transfer, loading and independent re-scoring outside the placement API. Three warm repeats measure observed variability on these workers. [Ordinary workflow and artifacts](https://github.com/AbhiByte/leetfm-macro-place-challenge-2026/actions/runs/48662867493) · [Pinned native build](https://github.com/AbhiByte/leetfm-macro-place-challenge-2026/actions/runs/48662663842)

A separate replay disabled the hierarchy wall-clock guards on IBM03, IBM10, IBM13 and IBM17 while retaining bounded search and solver limits. Seed scores and choices, recorded pass counts, cache counts, exact proxy and output coordinates matched across all arms in both rounds. The four-design warm total was 181.38 s for baseline, 181.85 s with fixes and 175.05 s with compact. Compact saved 3.74% against the fixes. Its cold time rose 0.15%, from 326.18 s to 326.66 s. This control measured one warm and one cold run per arm and design. [Controlled workflow and artifacts](https://github.com/AbhiByte/leetfm-macro-place-challenge-2026/actions/runs/48670903747)

The [396 per-placement measurements](benchmarks/2026-12-10-native-placement.tsv) preserve the revision, CPU model, timing, exact score components, validity, cache counts, and input and output hashes. The [split-stage study](HIERARCHY_SPLIT_REPLAY.md) records separate time and memory measurements for the individual hierarchy operation.
