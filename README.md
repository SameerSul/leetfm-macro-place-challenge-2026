# VivaPlace

VivaPlace places hard macros and soft cell clusters for the
[Partcl/HRT Macro Placement Challenge](https://github.com/partcleda/macro-place-challenge-2026).
It uses grouped DREAMPlace, local search and a graph transformer to minimize
wirelength, density and congestion while preserving hierarchy. Fixed macros
stay in place and hard macros must fit on the canvas without overlapping.

## Default benchmark · 2026-12-15 17:40 UTC

One frozen spatial transformer ranks proposed moves and guides eight
refinement sweeps. The initial pass scores up to 16 admitted moves exactly.
Scores use the evaluator on float32 placements. Lower proxy is better.

| Suite | Designs | Mean proxy | Elapsed time |
|---|---:|---:|---:|
| IBM ICCAD04 | 17 | **1.133426533** | **9 min 19 s** |
| NG45 | 4 | **0.696520388** | **1 min 26 s** |
| Combined | 21 | 1.050206315 | 10 min 46 s |

All 21 designs passed legality and active hierarchy checks. These are
retests, including 12 IBM training designs. Each suite ran separately
with four workers. Times include placement and all eight sweeps.

[Per-design scores](docs/benchmarks.csv) · [Suite timings](docs/suite_timings.csv) ·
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

## Guides

- [Setup and API](SETUP.md) · [Placement pipeline](docs/ARCHITECTURE.md) · [Tests](test/README.md)
- [LEF/DEF workflow](src/eda_io/README.md) · [Live dashboard and replay](src/visualizer/README.md)
- [Transformer experiments](docs/HIERARCHY_EXPERIMENTS.md) · [Results history](docs/PROGRESS.md) · [References](docs/REFERENCES.md)
