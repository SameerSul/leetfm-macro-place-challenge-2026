# Tests and diagnostics

Run the maintained correctness suites from the repository root:

```bash
rtk uv run --with pytest python -m pytest test/verification/ -q
rtk uv run --with pytest python -m pytest test/eda_io/ test/visualizer/ -q
```

Use separate processes for the research/verification and native IO/visualizer
suites: training diagnostics enable strict Torch determinism, which the pinned
PyTorch 2.4 CUDA smoothing kernel does not implement.

- `verification/`: placement legality, exact scoring, hierarchy contracts,
  pipeline interfaces, and offline research regression checks. The `_verify_*`
  scripts provide additional benchmark-backed scalar and tag checks.
- `eda_io/`: parser and writer tests with small local fixtures.
- `visualizer/`: event, trace, DREAMPlace protocol and dashboard tests.
- `benchmarks/`: synthetic generation, evaluation and impact analysis; see its
  [README](benchmarks/README.md). Inputs and images are generated on demand.
- `diagnostic/`: offline replay, comparison and research tools. These are not
  production placement hooks. See [Hierarchy experiments](../docs/HIERARCHY_EXPERIMENTS.md)
  for research dependencies, checkpoint schemas and frozen selection gates.
  Encoder training and replay support only the transformer. Shared encoder and
  proposal code lives under `src/placer/learning/`; `test_transformer_refinement.py`
  checks the production ranker, exact quotas and rollback.
  `test_margin_refinement.py` checks the eight sweeps, soft guides, protected
  units, contact repair and final score synchronization.

Use `diagnostic/run_speed_comparison.py --out <directory> <names...>` for
full-precision evaluator results, coordinates and trace capture. Its
`--audit-only` and `--compare <control-directory>` modes audit saved outputs
and compare runs. `run_algorithm_comparison.py` adds archived-source replay;
`run_dreamplace_cuda_comparison.py` adds backend comparison and final-input
capture. All share the existing evaluation runner.
