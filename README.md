# VivaPlace

VivaPlace places hard macros and soft cell clusters for the
[Partcl/HRT Macro Placement Challenge](https://github.com/partcleda/macro-place-challenge-2026).
It uses grouped DREAMPlace, local search and a graph transformer to minimize
wirelength, density and congestion while preserving hierarchy. Fixed macros
stay in place and hard macros must fit on the canvas without overlapping.

[CUDA refinement](docs/ARCHITECTURE.md#cuda-refinement) accelerates candidate
ranking and batches of move and swap trials on supported devices. The
eight margin sweeps use fused spatial attention and CUDA Graph replay.
For grids below 2,304 cells the sweeps score move batches on CPU with
Numba while keeping CUDA ranking and eligible regional swaps.
See the [paired inference and sweep timings](docs/PROGRESS.md). Grouped
DREAMPlace defaults to CPU.

## Benchmark timing

**Summed placer runtime** adds the time the evaluator measures inside
`place()` for each design. Each call counts in full, even when calls overlap.
The total excludes benchmark loading, validation and scoring by the evaluator
outside `place()`.

## IBM retest · 2026-12-16

The [accepted version](docs/ibm_iter_retest_20261216.csv) ran faster on all
17 IBM designs than the [preceding version](docs/ibm_deep_retest_20261216.csv).
Mean proxy stayed at **1.117058593** with identical placements, zero hard
overlaps and passing active hierarchy checks. Summed placer runtime fell
from 908.89 to **721.51 s**. Both runs used cached CPU DREAMPlace results.
The earlier run overlapped other diagnostics. See
[timings and rejected experiments](docs/PROGRESS.md).

## IBM and NG45 benchmarks · 2026-12-15

The [search retest](docs/search_yield.csv) used cached CPU DREAMPlace outputs.
All 21 placements passed the active hierarchy and legality checks with zero
overlaps. Lower proxy is better.

| Suite | Valid designs | Mean proxy | Summed placer runtime |
|---|---:|---:|---:|
| IBM ICCAD04 | 17/17 | **1.117058593** | 1,833.52 s |
| NG45 | 4/4 | **0.697111040** | 181.74 s |
| Combined | 21/21 | **1.037068583** | 2,015.26 s |

Six IBM scores improved and IBM02 regressed by
0.006999 against the [prior checkpoint replay](docs/checkpoint_replays.csv).
See [measurement details and limitations](docs/PROGRESS.md).

### Earlier full run with fresh solver calls

This retest used CPU DREAMPlace and CUDA refinement on a GeForce RTX 4050
Laptop GPU. Summed placer runtime includes the fresh solver calls.

| Suite | Valid designs | Mean proxy | Summed placer runtime |
|---|---:|---:|---:|
| IBM ICCAD04 | 17/17 | **1.132536271** | 1,783.70 s |
| NG45 | 4/4 | **0.697111040** | 193.36 s |
| Combined | 21/21 | 1.049598132 | 1,977.06 s |

All 21 float32 placements passed legality and active hierarchy checks with
zero hard overlaps. The combined mean weights each design equally, including
12 IBM training designs. The suites ran separately.

[Per-design scores](docs/cuda_refinement.csv) · [Suite timings](docs/cuda_suite_timings.csv) ·
[Method and audit results](docs/PROGRESS.md)

## Quick start

The [spatial checkpoint](src/placer/learning/spatial_0.pt) ships with the
placer. On Linux x86-64, install Git, `uv` and `micromamba`, then run

```bash
git submodule update --init external/MacroPlacement
uv sync
scripts/dreamplace/bootstrap.sh all
uv run evaluate src/main.py -b ibm10
```

Run all IBM designs with `uv run evaluate src/main.py --all` or all NG45
designs with `uv run evaluate src/main.py --ng45`. Both run the same eight sweeps.

### Running different designs in parallel

The IBM benchmark runner supports multiple workers. Each worker places one
design at a time with its own placement and evaluator state. For example,
this command runs the suite with three workers.

```bash
uv run python test/diagnostic/run_ibm_workers.py --out ml_data/ibm_retest --workers 3
```

Use a new output directory for each run. See the [runner options](test/README.md#parallel-ibm-retests).

## Guides

- [Setup and API](SETUP.md) · [Placement pipeline](docs/ARCHITECTURE.md) · [Tests](test/README.md)
- [LEF/DEF workflow](src/eda_io/README.md) · [Live dashboard and replay](src/visualizer/README.md)
- [Transformer experiments](docs/HIERARCHY_EXPERIMENTS.md) · [Results history](docs/PROGRESS.md) · [References](docs/REFERENCES.md)
