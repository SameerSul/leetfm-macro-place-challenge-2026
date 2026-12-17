# Setup and API reference

## Installation

Use Linux x86-64 with Git, `uv` and `micromamba` on `PATH`. Run commands
from the VivaPlace repository root. The frozen spatial checkpoint ships at
[`src/placer/learning/spatial_0.pt`](src/placer/learning/spatial_0.pt). The
loader verifies its SHA-256 and architecture before inference. No separate
training archive is required.

```bash
git submodule update --init external/MacroPlacement
uv sync
scripts/dreamplace/bootstrap.sh all
```

The [bootstrap](scripts/dreamplace/bootstrap.sh) builds and checks DREAMPlace
at commit `37214b40fe3837cc7d392c7d6092ccd6ff04a02c`. Its isolated toolchain
uses Python 3.10.20, PyTorch 2.4.1+cu121, CUDA 12.1, GCC 11.4 and Boost 1.85.
The [toolchain lock](scripts/dreamplace/environment-linux-64.lock) and
[Python requirements](scripts/dreamplace/requirements.txt) pin the dependencies.
The default solver runs on CPU. Its build still requires the CUDA toolchain.

### Build options and troubleshooting

- Set `DREAMPLACE_CUDA_ARCH` before building for a compute capability other
  than `8.9`. Use dotted notation. `DREAMPLACE_BUILD_JOBS` defaults to 3.
- Run `scripts/dreamplace/bootstrap.sh preflight` to verify patches, versions,
  source and install parity, progress reporting and native imports. Run
  `scripts/dreamplace/bootstrap.sh source` to apply missing source patches.
  Rerun `all` to resume an interrupted install or rebuild.
- The default bridge uses `dreamplace_src/` and `dreamplace_build/`.
  For an isolated build, set `DREAMPLACE_SOURCE_DIR` and
  `DREAMPLACE_BUILD_ROOT` to absolute paths for every bootstrap action.
  Use a fresh build root after moving a checkout because CMake stores absolute paths.
- The tracked CUDA compatibility, runtime and visualizer patches live in
  [scripts/dreamplace](scripts/dreamplace/). Keep fixes there so they survive
  a rebuild. Optional HeteroSTA timing uses separate CUDA 11 dependencies.

## Running Benchmarks

```bash
uv run evaluate src/main.py -b ibm10       # one design
uv run evaluate src/main.py -b ibm10 --vis # save a visualization
uv run evaluate src/main.py --all          # 17 IBM ICCAD04 designs
uv run evaluate src/main.py --ng45         # four NanGate45 designs
```

Every command runs the same spatial ranker and eight refinement sweeps.
Ranking uses CUDA when available and the CPU otherwise. The optional
[refinement kernels](docs/ARCHITECTURE.md#cuda-refinement) also require
`cuda.bindings`, NVRTC and a supported GPU target of compute capability 7.0
or newer. The locked Linux PyTorch environment supplies the bindings and
NVRTC. Keep both `.cu` files with the placer sources. The first use compiles
them in memory. Set `CUDA_DEVICE` in `src/utils/constants.py` to select the
main process device. `DREAMPLACE_GPU` controls the separate solver. See the
[benchmark results](docs/PROGRESS.md) for hardware and timing conditions.
The evaluator reads IBM inputs from `external/MacroPlacement/Testcases/ICCAD04/`
and NG45 inputs from `external/MacroPlacement/Flows/NanGate45/` (ariane133,
ariane136, mempool_tile and nvdla). Local NG45 scores measure proxy cost.
The challenge's OpenROAD flow separately measures timing slack and area.

## Project Structure

| Path | Purpose |
|---|---|
| [src/main.py](src/main.py) | Evaluator entrypoint |
| [src/placer](src/placer/) | Placement, legalization, learning and scoring |
| [src/dreamplace_bridge](src/dreamplace_bridge/) | Grouped DREAMPlace conversion and launch |
| [src/eda_io](src/eda_io/README.md) | LEF, DEF, Verilog, SDC and Liberty workflows |
| [src/visualizer](src/visualizer/README.md) | Dashboard, trace replay and video export |
| [macro_place](macro_place/) | Challenge loader, validator and evaluator |
| [test](test/README.md) | Verification, diagnostics and synthetic benchmarks |
| `ml_data/` | Local checkpoints, traces and run artifacts |

## API Reference

### Loading a Benchmark

```python
from macro_place.loader import load_benchmark_from_dir

benchmark, plc = load_benchmark_from_dir("external/MacroPlacement/Testcases/ICCAD04/ibm01")
```

The loader returns a tensor-backed `Benchmark` and a `PlacementCost` object
(`plc`) for net connectivity and exact scoring.

### Benchmark Object

| Field | Type | Description |
| ------- | ------ | ------------- |
| `name` | `str` | Benchmark name (e.g., "ibm01") |
| `canvas_width` | `float` | Canvas width in microns |
| `canvas_height` | `float` | Canvas height in microns |
| `num_macros` | `int` | Total macros (hard + soft) |
| `num_hard_macros` | `int` | Number of hard macros (indices `[0, num_hard)`) |
| `num_soft_macros` | `int` | Number of soft macros (indices `[num_hard, num_macros)`) |
| `macro_positions` | `Tensor [N, 2]` | (x, y) center positions (hard first, then soft) |
| `macro_sizes` | `Tensor [N, 2]` | (width, height) of each macro |
| `macro_fixed` | `Tensor [N]` | Boolean mask of fixed macros |
| `macro_names` | `List[str]` | Macro names for debugging |
| `num_nets` | `int` | Number of nets |
| `grid_rows`, `grid_cols` | `int` | Grid dimensions for density/congestion |
| `hard_macro_indices` | `List[int]` | Map tensor index → PlacementCost module index (hard) |
| `soft_macro_indices` | `List[int]` | Map tensor index → PlacementCost module index (soft) |

- `benchmark.get_movable_mask()` — returns `~macro_fixed`
- `benchmark.get_hard_macro_mask()` — True for hard macros (first `num_hard_macros` entries)
- `benchmark.get_soft_macro_mask()` — True for soft macros
- `benchmark.save(path)` / `Benchmark.load(path)` — serialize to/from `.pt` files

## Writing a Placer

Define the placer class in the module passed to `evaluate`. The evaluator
instantiates it without arguments and calls `place(benchmark)`. Return a
finite `torch.float32` tensor of shape `[num_macros, 2]` with center coordinates
in microns, hard macros first and soft clusters second. Preserve fixed
coordinates, keep all boxes inside the canvas and prevent hard macro overlaps.
Soft clusters may overlap.

The [VivaPlace adapter](src/main.py) accepts keyword-only `seed`, `event_sink`
and `dreamplace_sample_every`. Its [pipeline](docs/ARCHITECTURE.md) also
checks hierarchy limits and uses per-pass time limits and exact-score quotas.

```python
from src.main import MacroPlacer

placement = MacroPlacer().place(benchmark)
```

### Validating a Placement

```python
from macro_place.utils import validate_placement

valid, violations = validate_placement(placement, benchmark)
assert valid, violations
```

### Computing Proxy Cost

```python
from macro_place.objective import compute_proxy_cost

costs = compute_proxy_cost(placement, benchmark, plc)
```

| Key | Description |
| ----- | ------------- |
| `proxy_cost` | Wirelength + 0.5 × density + 0.5 × congestion |
| `wirelength_cost` | Normalized HPWL across all nets |
| `density_cost` | Top 10% grid cell density |
| `congestion_cost` | Top 5% routing congestion with smoothing |
| `overlap_count` | Number of overlapping hard macro pairs |
| `total_overlap_area` | Total overlap area in μm² |
| `overlap_ratio` | Fraction of macros involved in overlaps |

### Visualizing a Placement

```python
from macro_place.utils import visualize_placement

visualize_placement(placement, benchmark, save_path="output.png")
```

## Net Connectivity

The challenge loader leaves `benchmark.net_nodes` empty. Use `plc.net_cnt`
and `plc.modules_w_pins` to inspect the loaded design. See the
[TILOS PlacementCost API](https://github.com/TILOS-AI-Institute/MacroPlacement/blob/main/CodeElements/Plc_client/plc_client_os.py)
for pin and module access.
