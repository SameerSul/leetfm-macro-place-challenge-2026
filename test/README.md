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
  checks the production ranker, unchanged-island rejections, exact quotas and rollback.
  `test_margin_refinement.py` checks the eight sweeps, soft guides, protected
  units, simultaneous hard targets, stationary targets, both float32 contact
  rules, compiled margin costs and evaluator checkpoint selection.
  `test_trial_batches.py` compares hard, soft, compound and swap CPU scores
  on IBM04, checks occupancy rounding and verifies routing table transfer and
  independent evaluator copies. `test_batch_density.py` checks the soft
  occupancy cutoff on ties, sparse grids and roundoff near zero.
  `test_hierarchy_split_diagnostic.py` checks split partitions, cuts and
  summation order against the Python reference.
  `test_final_hard_audit.py` covers rounded seed boundaries and legal restores.
  `test_hierarchy_quality.py` exercises island cache invalidation, and
  `test_exact_score_quotas.py` checks the final soft-swap guard.
  `_verify_post_swap_budget.py` also checks the coldspot gain breakdown,
  small-design continuation and selected checkpoint against the final score.
  `test_cuda_refinement.py` compares CUDA proposals, features, spatial
  neighbors and ranking with the CPU reference. It checks graph replay
  after geometry changes, variable candidate counts, fused attention
  against eager PyTorch and both padded graph sizes across commits. It also exercises mixed
  moves, commit invalidation, occupancy rounding and prepared swap prefixes
  on IBM04. Synthetic grids check double-precision tail selection at ties,
  partial blocks and the largest supported grid. These checks skip without CUDA bindings or supported hardware.

Use `diagnostic/run_speed_comparison.py --out <directory> <names...>` for
full-precision evaluator results, coordinates and trace capture. Its
`--audit-only` and `--compare <control-directory>` modes audit saved outputs
and compare runs. `run_algorithm_comparison.py` adds archived-source replay;
`run_dreamplace_cuda_comparison.py` adds backend comparison and final-input
capture. It fingerprints CUDA source alongside Python and records nested
solver timings in `dreamplace_calls.json`. Its `--gpu` flag controls only
DREAMPlace. All share the existing evaluation runner.

## Parallel IBM retests

The runner can place different designs concurrently. Each worker processes
one design at a time and reuses imports across designs. Use a new output
directory for each run.

```bash
rtk uv run python test/diagnostic/run_ibm_workers.py --out ml_data/ibm_retest --workers 3
```

Omit design names to run all 17, or append a subset such as `ibm10 ibm04`.
Use `--cache <prior-run>` to copy per-design DREAMPlace cache entries into
private scratch directories. Normal cache checks and time guards apply.
Each worker constructs a new placer and loads a fresh benchmark and evaluator
for each design. Per-design directories contain the trace, pre-sweep input,
final coordinates and evaluator results. For benchmark reporting, sum the
`runtime` fields in `run.json` under `results`. Count each design once,
including calls that overlap. Peak CUDA allocation is cumulative per worker
and covers PyTorch allocations only.
