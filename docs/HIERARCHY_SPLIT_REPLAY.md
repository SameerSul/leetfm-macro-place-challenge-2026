# CPU hierarchy split replay, 2026-12-10

The hierarchy builder divides each selected group of hard macros into two children.
The production splitter scores candidate moves using Python dictionary lookups.
The existing diagnostic replaces the neighborhood sums with Numba reductions over
a square matrix indexed by every hard macro in the design. The compact variant
allocates rows and columns only for the current group and copies its edge weights
into that matrix. It uses the original macro IDs for candidate order and tie breaks.

We replayed 76 splitter calls captured from 17 IBM and four NG45 designs.
All 76 produced exactly the production partitions and cut ratios with both
compiled variants. IBM04, IBM06, and all four NG45 designs made zero calls.
The compact variant reduced peak traced allocation on every measured design.
Its aggregate split time was close to the existing compiled control, with both
improvements and regressions on individual designs. The variant remains in the
diagnostic. Promotion requires complete placement comparisons with ordinary time
guards using the pinned Linux DREAMPlace runtime.

## Measurements

Each runtime entry sums per-split medians over five warm calls. The diagnostic
rotates backend measurement order between splits. Peak memory is the largest
per-call allocation observed with Python's `tracemalloc` during a separate
warm invocation of each compiled variant. It includes the NumPy matrix and
traced temporary allocations. Process RSS, native JIT startup time, final
placement proxy, and end-to-end runtime require separate measurement.

| Design | Calls | Python (ms) | Compiled (ms) | Compact (ms) | Compiled peak (KiB) | Compact peak (KiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ibm01 | 7 | 12.38 | 2.95 | 2.41 | 483.5 | 34.5 |
| ibm02 | 1 | 0.08 | 0.12 | 0.05 | 577.2 | 5.2 |
| ibm03 | 7 | 657.51 | 36.32 | 35.25 | 701.3 | 479.7 |
| ibm07 | 5 | 45.21 | 5.70 | 4.52 | 681.5 | 92.5 |
| ibm08 | 3 | 5.05 | 1.42 | 0.91 | 728.3 | 103.8 |
| ibm09 | 2 | 117.32 | 7.45 | 7.62 | 527.2 | 201.7 |
| ibm10 | 20 | 49.95 | 15.20 | 7.33 | 4842.3 | 62.9 |
| ibm11 | 4 | 175.33 | 11.21 | 11.32 | 1126.1 | 276.5 |
| ibm12 | 11 | 128.00 | 14.53 | 12.08 | 3333.8 | 137.1 |
| ibm13 | 1 | 1541.35 | 56.06 | 64.69 | 1490.2 | 1106.6 |
| ibm14 | 4 | 391.60 | 22.82 | 22.04 | 2989.4 | 379.7 |
| ibm15 | 4 | 48.18 | 6.55 | 5.71 | 1221.8 | 60.5 |
| ibm16 | 3 | 301.20 | 18.30 | 17.64 | 1680.1 | 310.0 |
| ibm17 | 3 | 1980.69 | 81.73 | 83.04 | 4600.9 | 1073.5 |
| ibm18 | 1 | 388.80 | 19.08 | 20.42 | 677.7 | 442.5 |
| All calls | 76 | 5842.64 | 299.44 | 295.03 | 4842.3 | 1106.6 |

## Native Linux replay

Two GitHub Actions jobs ran the same five-repeat measurements on x86-64 Linux.
All 76 splits reproduced the production partition and cut ratio on both hosts.
The netlist and initial-placement hashes matched the macOS replay on all 21 designs.

| Hosted CPU | Python (ms) | Compiled (ms) | Compact (ms) | Compiled peak (MiB) | Compact peak (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Intel Xeon 6975P-C | 10,134.42 | 502.10 | 474.57 | 4.729 | 1.081 |
| AMD EPYC 9V45 | 8,836.93 | 501.78 | 493.60 | 4.729 | 1.081 |

Against the dense compiled control, compact indexing reduced the sum of warm
split medians by 5.48% on Intel and 1.63% on AMD. It increased split time on
three of the 15 active designs on Intel and six on AMD. Both jobs uploaded
per-call samples, input hashes, CPU model details and dependency versions.
[Intel run](https://github.com/AbhiByte/leetfm-macro-place-challenge-2026/actions/runs/48661580050) ·
[AMD run](https://github.com/AbhiByte/leetfm-macro-place-challenge-2026/actions/runs/48661776225)

## Reproduce

The measurement host was an Apple M5 Pro running arm64 macOS, Python 3.12.14,
NumPy 2.4.2, and Numba 0.65.1. The tracer ran separately from timing. On an
IBM10 split the largest traced allocation fell from 4.73 MiB to a design-wide
maximum of 0.061 MiB across its 20 splits. IBM13 had the largest compact
allocation and its warm split took longer than the dense control.

From a checkout with the evaluator submodule and project dependencies installed,
run the command below with a fresh output directory. The JSON includes input
hashes, raw warm samples, parity flags, and per-call peak allocations.

```bash
VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  uv run python test/diagnostic/profile_hierarchy_splits.py \
    ibm01 ibm02 ibm03 ibm04 ibm06 ibm07 ibm08 ibm09 ibm10 ibm11 \
    ibm12 ibm13 ibm14 ibm15 ibm16 ibm17 ibm18 \
    ariane133 ariane136 mempool_tile nvdla \
    --repeats 5 --out ml_data/hierarchy_splits/replay
```

For full-placement comparisons, the compact benchmark worker calls
`activate_compact_split()` from `test/diagnostic/compact_split_arm.py` before
timing the placer. It runs in its own process and records the number of split
calls and their total time, including any first-call compilation or cache load.
