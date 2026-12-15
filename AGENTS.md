# AGENTS.md

This file gives coding agents the context to work productively in this repository on the first try. It is a living document - when something here turns out to be wrong or missing, fix it immediately rather than working around it.

## What this repo is

VivaPlace is the active hierarchy-preserving submission to the Partcl/HRT
Macro Placement Challenge. Active code is at the repository root (`src/`,
`docs/`, `test/`, `scripts/`, `ml_data/`). Treat `system/v1/`, if present, as a
frozen, read-only checkpoint.

**Production objective: minimize exact proxy subject to legality and the
existing hierarchy contract.** Lower proxy is better. `MacroPlacer.place()`
always calls `_hierarchy_floorplan()` and raises if grouped DREAMPlace is
unavailable. Select the lowest exact-proxy contract-passing seed. Do not spend
proxy quality on extra hierarchy compactness or headroom after the constraints
pass. Terminal envelope isolation and its dependent polishes are removed.

Current behavior and validation:

- User-authorized production transformer integration (2026-12-11) adds one
  final learned pass after cluster tiles. Shared data/encoder code lives under
  `src/placer/learning/`, never imported from diagnostics. One retained schema-1
  binary checkpoint ranks complete-unit in-region moves across every design;
  at most 16 admitted candidates receive fresh exact scores and only the best
  legal complete-contract gain above 1e-6 commits. Ownership stays immutable.
  The checkpoint has 12 IBM training designs; benchmark sweeps are retests.
  Record checkpoint hash/training names and retained work. Other research
  checkpoints remain offline; this authorizes no new fitting or relaxed gates.

- Keep grouped DREAMPlace, cluster-consecutive legalization, confidence-based
  leaf safeguards, and complete final active/child/parent hierarchy audits.
  The legalizer reserves every fixed obstacle before placing movable macros,
  including temporary recurrent anchors.
- Soft hierarchy is confidence-calibrated. Explicit shared instance paths may
  form rigid compound bundles. Repeated flat-net support and hard affinity are
  evidence, not confirmed IP boundaries. Retain bounded one/two-hop propagation
  and stable residual groups; routing-only cohorts never claim ownership.
- Retain exactly one additional parent/child level. Geometry may reinforce
  structural evidence but cannot create hierarchy edges. Keep the
  child and parent vectors for the final audit. Small-leaf seed assembly
  runs once before island freezing. The later consolidation replay, whole-child
  relocation with sibling swaps, and internal cluster floorplanning are removed.
- Late passes keep void and boundary relocation. Final free-soft density relief freezes all hard/fixed macros, hierarchy roles,
  bundles, and direct hard-connected softs. Final cluster-tile search uses
  complete incident-net pressure and the canonical location graph to rearrange
  2–4 units within one leaf/child partition. Ownership, confidence, fixed and
  bridge macros stay immutable; complete explicit path bundles move rigidly.
  At most four patches test 16 exact candidates each, borrowing up to three
  seconds of unused void relocation allowance. Retained output must
  pass fresh clamped float32 scoring, hard legality, and the complete contract.
- The validated tile replay improves 4/31 designs and leaves 27 unchanged.
  All outputs pass legality, complete contracts, four NG45 tag checks, and ten
  synthetic truth checks. The ordinary-guard run returns exactly the same
  coordinates. See `ml_data/algorithm_review/20260909/results.md`; these are
  paired-input gains, not an end-to-end speed claim.
- The shared `_last_pos_cache` checkpoint-restore defect remains open. Its
  global repair was reverted after per-design regressions. Final density/tile
  transactions build fresh scoring state for their own baseline and winner;
  do not describe that as a global repair. Adjacent transfer refreshes its own
  baseline and reports both phase counters. Use the fresh baseline for retained
  gain and keep the incoming proxy for restore diagnostics.
- The final audit includes hard legality as well as hierarchy quality. An
  overlapping lower-proxy state must restore its legal checkpoint; a missing
  valid checkpoint raises. If final learned repair exhausts its candidates on
  an invalid floor, revalidate the original selected seed at API precision
  against the current hierarchy before restoration. A seed rollback is never
  a transformer acceptance. If no move wins on a valid baseline, return its
  clamped API coordinates and refresh the audit on that floor. When incoming
  leaf stretch fails, admission can reject moves that still violate it using
  the same centroid calculation.
  All survivors require full contract checks. Shared `hard_api_legal` matches the evaluator's
  float32 box corners, including valid rounded contacts. Diagnostic affected-pair
  checks assume a legal baseline; complete final audits check every hard pair.
- Preserve deterministic candidate order, exact-score quotas and retained-gain
  plateau scheduling. The shared region deadline ends at regional swaps.
  Post-swap passes use their own time guards. An expired region must never
  suppress triggered strong soft repair. Check this with
  `test/verification/_verify_post_swap_budget.py` in the DREAMPlace environment.
  Keep the full ordered hot-source tail. Later sources can contain the retained
  improvements. Local time guards can still change results under contention.
  Use fixed-work or same-input comparisons alongside ordinary-guard validation.
- Telemetry records proposed versus retained work, source revision/fingerprint,
  stage timing, and complete seed/final contracts. It writes schema-v2 rows to
  `ml_data/plateau_telemetry/plateau_telemetry.jsonl`, or
  the `utils.constants.HIER_PLATEAU_TRACE_PATH` constant. Use `scripts/analyze_plateau_telemetry.py --quotas`
  and `scripts/analyze_hierarchy_contract.py`; do not relax contract limits to
  improve a score.
- Do not restore the removed proxy restart/LSMC path or learned GNN ranking
  without an explicit user change in direction. Deleted coldspot variants,
  graph prefilter/rescue, and weak/hot region reshaping have rejected or inert
  controls in the experiment ledger. Rejected CUDA overlap filtering, graph
  construction/affinity kernels, graph-corridor region bias, and RUDY seed wrappers
  are removed. Retain the promising CPU split diagnostic and exact-gated GPU
  soft-refinement replay; neither is a production promotion.
- The shared transformer/proposal code lives in `src/placer/learning/`;
  `test/diagnostic/run_hierarchy_gnn.py` remains the offline fitting/replay runner.
  Only the graph transformer ranks
  within-leaf/child relocations and swaps using existing region margins;
  ownership stays fixed. GNN/MLP encoders and the encoder
  selector are removed; shared proposal/encoder modules are now production
  code under `src/placer/learning/`. Existing constants and tensor schemas
  preserve checkpoint/data compatibility. See
  `docs/HIERARCHY_EXPERIMENTS.md` for holdouts, gates, and current limitations.
  Transformer attention uses size buckets inside each component; cached topology
  stays immutable, and existing exact labels can be reused with `replay --labels`.
  Supervised fitting supports gain-weighted pairwise ranking alongside binary
  calibration; ranking stays opt-in after a weaker matched holdout result.
  `train --warm-start` preserves weights, inherited stop state, and
  cumulative training exclusions while starting a fresh optimizer.
  The offline `run_hierarchy_training_trials.py` tests one training change at
  a time. Unique state IDs preserve design-level exclusions. Both training-order
  seeds must beat the parent and equal-update control by more than 1e-6 mean
  validation proxy, followed by native scoring and complete contracts before
  keeping a checkpoint. Training loss alone never passes this gate.
  `run_hierarchy_rl_trials.py` compares episode context and alternative learners
  with four-step native replay. A failed seed can reject a variant early;
  retention requires both seeds. Failed data/context variants stay archived.
  Diagnostic candidate overlap gates check affected pairs at float32 API
  precision; baseline and final validation still use complete scalar checks.
  Teacher-data, recovery-curriculum and actor-context variants are rejected.
  SAC improves only one seed and remains an archived candidate. PPO/GAE passes
  both seeds at mean native proxy 1.2289215617 versus 1.2289239402 in four-step
  replay and is kept offline at `ml_data/hierarchy_training_trials/20261127/ppo/variant_0/policy.pt`.
  The binary checkpoint is the production single-move ranker. PPO stays offline.
  The user authorized offline spatial training from scratch on 2026-12-14.
  `train_hierarchy_spatial.py` fits matched hierarchy and spatial models on
  the same 12 designs. `run_hierarchy_spatial.py --trial` compares both seeds,
  including an inference mask for unconnected neighbors. Without `--trial`
  it replays the frozen prototype. Preserve canonical edges, complete moves,
  the five-design validation exclusion and the production checkpoint.
  The offline consensus trial uses design-disjoint predictions for gate
  training. Keep the original fold assignments, matched constant-weight
  controls and one shared budget of 16 admitted candidates per method.
  Pipeline overlap is only across independent snapshots with private scorers.
  `run_consensus_placement.py` tests the equal three-model average in isolated
  full placements. Its `--single 0` or `--single 1` option uses one frozen
  spatial ranker and records that member’s checkpoint hash.
  `replay_consensus_placement.py` restores the incoming floor
  from production telemetry for paired comparisons. Both remain diagnostics.
  `run_margin_refinement.py` runs offline GPU refinement on validated
  final captures. Margins are soft guides in this diagnostic. Keep ownership,
  fixed and bridge protections, rigid moves, original numeric hierarchy limits
  and scalar final checks. The evaluator also computes overlap from float32
  center differences. A rounded box contact can still fail that second check.
  Require both tests before reporting an output. The repeated search uses its
  own larger work budget and does not change production quotas.
  Use the eight guided radii once. End with contact repair, fresh exact
  scoring and the complete active contract. Shorter prefixes also finalize.
  Sweeps 9–34 and their routing continuation have been removed.
  Offline margin options include a single spatial seed, adaptive thinning of
  extra targets and a matching unit policy from train_hierarchy_unit_policy.py.
  Keep every source. run_late_budget_trial.py tests
  reduced late-stage quotas on paired inputs outside production.
  The margin CLI rejects designs in the checkpoint training list. Its
  `--zero-logits` control retains the same margin penalty and proposal order
  for ties. Record which designs influenced selection separately from fitting.
  Treat the five IBM validation designs and the opened synthetic fixtures in
  `ml_data/hierarchy_margins/20261215/holdout/` as retests. Check raw
  netlist hashes for aliases before reporting independent evaluation.
  See the hierarchy experiments document for the exact protocol.
  The subsequent `hierarchy_generator.py` / `run_hierarchy_generator.py` prototype
  generates continuous coordinates for up to four complete units per component,
  with all components decoded in parallel. It builds no position catalog.
  One patch is repaired/scored at a time; fixed/bridge roles, ownership, bundles,
  margins and complete contracts remain mandatory. Continuous PPO likelihoods
  use raw latent actions, while rewards use repaired retained placements. Keep
  only repeated proxy gains or nonregressing quality with paired latency gains.
  Its first two-seed trial is rejected: native means 1.2290687326 / 1.2290393264
  lose to retained PPO 1.2289215617 despite paired rollout-time ratios 0.3412 /
  0.3191. Keep PPO selected. The generator remains a research tool; schema-4
  loading is independent of the old ranker, and its sparse patches preserve
  complete-unit rigidity. No learned generator is integrated into production.
  The user subsequently authorizes offline global proposal scans and guarded
  inferred ownership changes in `hierarchy_global.py` / `run_hierarchy_global.py`.
  Complete-net component attention includes high-fanout routing context without
  changing structural edges. Exact-compare the bounded proposed pool from one
  floor snapshot before committing its best admitted improvement. Non-reassigning
  cross-group positions must preserve existing regions and complete contracts.
  Reassignment requires >=0.5% current whole-floor proxy gain, unchanged retained
  child/parent membership and full staged contracts with original numeric limits.
  Explicit path hierarchy/bundles, fixed/bridge units and nonempty hard leaves
  stay protected. Final captures must carry revised ownership; do not audit them
  against an unrelated old partition. Compare frozen local/global search before
  attributing gains to two-seed joint-latent PPO training. Global best is within
  the bounded scan pool; this grants no production promotion or relaxed limits.
  Its completed frozen global control scores 1.2284124486 with 2,725 candidate
  exact scores over five designs; PPO's separate four-step reference uses 20.
  Global PPO seeds score 1.2283093508 / 1.2284233620, so the second seed fails
  repeatable improvement and the retrained generator is not selected. Preserve
  the promising first seed as an archived candidate, not a promoted model.
  All twenty native outputs pass original and revised contracts; no ownership
  transfer clears 1%. See `ml_data/hierarchy_global/20261127/experiment_checked/`.
  Complete scans are CPU-score-bound; do not claim better GPU efficiency.
  The subsequent `diagnose_hierarchy_global.py` and `diagnose_hierarchy_geometry.py`
  isolate proposal coverage, joint credit, update drift and coordinate decoding.
  All 32 updates replay bitwise; 23 native counterfactuals and 104 checks pass.
  Do not equate random four-unit windows with learned macro selection or claim
  that larger models/data alone fix the measured bottlenecks. IBM06's sixteen
  window probes and training-only memorization are diagnostics, not permission
  for per-design seeds or held-out data fitting. See the RL document's diagnosis;
  original models/production remain unchanged and fixes are not yet promoted.

  The schema-6 atomic follow-up is offline in `hierarchy_atomic.py`,
  `hierarchy_atomic_training.py`, and `run_hierarchy_atomic.py`. It exposes every
  eligible complete unit, learns source/operation/mode selection, trains on
  individual exact counterfactuals, and guards updates with measured post-step
  drift plus full Adam rollback. New synthetic fixtures live under
  `ml_data/hierarchy_fix/`; challenge assets stay read-only. Two-seed keep/drop
  stages and a sealed NG45 model-test family are documented in the RL experiment.
  Do not promote checkpoints based only on fitting loss or relax the 0.5%
  ownership threshold to manufacture positive examples.

  The completed atomic trial keeps only full-policy continuation on the reused
  IBM validation fold. Both commercial test means regress against the uniform
  atomic control, so these remain research checkpoints, with no production
  promotion. Oversized components use full-key query tiles; stable external-row
  grouping preserves all proposals. Final tests, source lineage and holdout
  limitations are in the RL document and `hierarchy_fix/.../experiment_complete/`.

  The schema-7 `hierarchy_cross_net.py` / `run_hierarchy_cross_net.py` extension
  adds sparse shared-net pin communication between local and pooled-global
  attention. This auxiliary routing incidence never changes canonical hierarchy
  edges, ownership, fixed/path/bundle protections, or the 0.5% transfer gate.
  Complete schema-6 parent weights are retained with an identity-initialized
  residual. Matched continuation controls use the same feedback and query budget;
  IBM validation and commercial retests are reused, not new sealed holdouts.
  See the RL document's cross-net section and `ml_data/hierarchy_cross_net/`.
  Both cross-net seeds in the preceding 1% trial regress in validation and
  commercial retests; their checkpoints are dropped from selection, while the
  prior schema-6 parents stay retained. All 54 native outputs and 130 checks pass.
  Full-policy fitting now
  memoizes immutable topology within a 32-million-pair budget, with bitwise equal
  weights/Adam updates; this does not fix the production placement rollback cache.
  The user reduced the gate from 1% to 0.5% on 2026-11-28. Archived experiments,
  feedback and checkpoints retain their recorded 1% settings and results.
  The completed 2026-11-28 retraining reconstructs/relabels archived feedback at
  0.5% and collects fresh rollouts on 22 training designs, with identical data
  for 160-update continuation/cross-net arms per seed. Five-design validation
  freezes selection before the full 17 IBM + four commercial sweep; training
  designs in the aggregate are not holdouts. Fresh feedback stores its source
  gate and hashes; original archives and executed trajectories stay unchanged.
  Cross-net improves validation on only one seed and worsens both full IBM
  means, so it fails the two-seed gate and the schema-6 parents remain selected.
  All 102 native outputs and 135 focused checks pass. The fresh 44 episodes
  produce no qualifying ownership-transfer labels; no production promotion.

  The iterative transformer repair remains offline under
  `ml_data/hierarchy_repair/20261128/`. Preserve its six requirements, immutable
  experiment archives and frozen splits; component checks or one passing seed
  never complete selection. `hierarchy_endpoint_policy.py` adds a schema-8 value
  correction with matched zero-input controls and frozen parent coordinates.
  Its broader training state mix and component-first refill pass both seeds on
  the three reused matched native folds. Original schema-6 parents remain
  intact. The frozen pressure candidate fails both reserved synthetic test seeds
  and is rejected; passing ownership tests and pooled means do not override that
  gate. All ten opened designs are now retests and must not supply fitting or
  retuning feedback. New common-pipeline paired timing remains unverified.
  Rank1 calibration also fails the two-seed reused gate. The current offline
  deployment-data follow-up must preserve all 339 original states per seed,
  initialize fits only from selected schema-6 parents, and keep individual exact
  labels separate from raw joint winner credit. Collection behavior weights
  are never fitting initializers. New final tests remain excluded until frozen
  selection; position-based deduplication does not establish observation identity.
  The completed deployment-data fits pass private recovery but fail seed 0 on
  reused ownership validation. Later folds stop and new tests stay sealed.
  Training-only comparison completes 777 observations. Expanded-data rank1
  fitting changes only the existing loss weight, with matched controls and
  original-parent initialization; native quality must still pass every gate.
  Expanded-data rank1 also fails the seed-0 reused gate. Query/point coverage
  diagnosis finds 6,489 omitted labels in records discarded by position-only
  deduplication. Fresh replay/pressure checks and an independent audit pass all
  6,489 labels. The matched471/471 data-only follow-up passes loader and fit
  integrity checks but fails seed 0 in the private native screen. Broader
  validation stops. Training-only replay confirms sampling changes with record
  fragmentation. A transient compatible exact-state pooling helper passes 16
  focused tests, full-corpus input/row integrity and complete trained-head forward
  equivalence. Four fresh original-parent paired fits pass integrity audits,
  but their private screen still fails seed 0. Broader validation stops and
  training-only same-record ranking/trace diagnosis follows.
  That diagnosis confirms a midpoint nomination miss. The versioned offline
  `hierarchy_owner_modes.py` broadens only ownership-refill grid coverage while
  retaining primary choices, component phase rules and exact-score budgets.
  It passes 52 focused/related checks and exact paired native/API replay.
  Matched private controls pass, but strict reused validation still fails both
  seeds against stronger prior controls. Later folds stop. Raw-gain priority
  also fails both seeds on that fold after passing private controls. The next
  offline ablation freezes the calibration residual's context columns at zero,
  retaining three pressure inputs and the complete frozen original transformer.
  Six CPU/CUDA checks and the independent 2,359-hash fit audit pass: all 640
  updates, 54 parent tensors and context weight/Adam zeros are verified.
  Its 28 native/API outputs and 386 hashes pass safety and exact streamed replay,
  but both private means regress; reject it and stop later folds. The next
  training-only field diagnostic passes 2,210 hashes and finds no qualifying
  partial gain/legal/improve mask. The next offline ablation changes only the
  physical pressure input scale to fixed asinh, preserving full context and all
  labels/gates. Fifteen CPU/CUDA checks and the complete 299,050-query input
  preflight pass with exact NumPy agreement. All 640 fresh updates and 2,359
  fit-audit hashes pass; zero controls reproduce prior weights/metrics/Adam,
  including 140 byte-identical tensors. All 28 paired native/API outputs and
  402 hashes pass, with exact streamed replay and both private means improved.
  All 70 private outputs and 544 hashes pass matched zero/uniform gates on both
  seeds. Strict reused validation rejects both seeds against stronger prior
  controls; all 48 outputs, 1,021 hashes and 224 parent-forward checks pass
  safety. Later folds stop. Frozen ranking attribution passes 942 observations,
  2,219 hashes and eight full-head checks, with mixed effects across seeds.
  Regret decomposition passes all 942 records: source coverage dominates
  historical cases; query choice dominates dense cases. The next offline
  ablation enables only the existing gain-weighted ranking loss on fixed asinh
  inputs. Its existing unit check and eight real-data guarded updates pass,
  including active gradients and frozen parent/coordinates. Four fresh original
  parent fits pass all 640 updates and 2,381 audit hashes, with exactly the
  registered loss-weight difference. Its 28 native/API outputs and 405 hashes
  pass safety and exact streaming. Both private means improve, but seed 1 has
  zero ownership transfers, so the trial fails its demonstration gate and stops.
  Owner-first arbitration passes 18 checks and 28 native/API outputs but is
  inert in retained means and still fails that gate; it is not selected.
  Independent literal audits then confirm four qualifying seed-1 ownership
  proposals, three from learned refill, all beaten by larger legal local gains.
  A prospectively registered study now measures proposal capability separately
  from retention, preserving every old decision and all original numeric gates.
  Fresh matched controls pass all 70 private outputs and 523 hashes on the
  original component-first operator and frozen rank1 models. Strict reused
  validation passes seed 1 but fails seed 0 against stronger priors; all 48
  outputs, 1,044 hashes and 224 parent-forward checks pass safety. Later folds
  stop and no model is selected. The training-only 2,560-draw replay finds that the 16-anchor cap omits
  1,151 / 1,844 positive source draws; distinct-source anchors recover only
  34 / 99. The matched full-128-query anchor trial fails both reused-validation
  quality gates. Training-only frozen-head ranking diagnosis follows;
  architecture, labels and production inference stay fixed.
  Its schema-9 loader fixes the transform semantics; schema-8 loading rejects it.
  No new checkpoint or production operator is selected.
  No selection follows from fitting alone. Keep complete
  observations and query/point labels together;
  repeated positions cannot prove that those labels were already covered.
  Neither fit integrity nor private recovery permits selecting checkpoints.
  Current evidence and limits are in `docs/HIERARCHY_EXPERIMENTS.md`.

  `run_hierarchy_endpoint.py` loads a schema-8 checkpoint through
  `hierarchy_endpoint_replay.py`, checks its parent hash/tensors and transfer
  gate, and performs complete literal scalar/protection/contract auditing.
  Each replay uses private scoring state; this does not repair the global
  production rollback cache. The default streamed path uses
  `hierarchy_endpoint_cached.py` and `hierarchy_refinement_stream.py`.
  `--arm materialized` is an eager reference in a separate fresh process.
  `hierarchy_refinement.py` preserves local repair and every usable baseline
  choice, refilling only unusable slots with existing owner queries and complete
  swap constituents. Components take the first alternating slot and stop after
  either their first retained movement or any ownership change. Native quotas,
  original numeric contracts and the 0.5% whole-floor transfer gate stay fixed.
  Reassignment is demonstrated on training-private recoveries, not semantic IP
  truth or a necessary final partition. Positive projected gains do not certify
  exact gains; native acceptance always remains mandatory.

  Keep full ordered query pools, lexical ties, exact decoder chunk shapes and
  original RNG/tested history. The streamed owner collector retains twice the
  proposal budget, excludes previously attempted extras, and records only
  actually submitted owner queries. Uniform and exploratory fitting keep the
  materialized path. Complete incident nets and float64 physical grid boundaries
  remain mandatory. Integer tensors multiplied by Python floats can silently
  use float32. Keep API rounding, pin-cell assignment and discrete blockage
  geometry eager; earlier full-graph coordinate compilation failed precision.
  Literal `compute_proxy_cost` audits need a separate unpatched PLC: its setter
  does not synchronize the fast scorer's numeric position cache. Keep the two
  scoring APIs isolated when collecting fresh counterfactual references.
  Private literal audits may memoize immutable `get_ref_node_id` results in a
  bounded per-PLC cache, with original coordinate/proxy routines and scalar
  component parity. Legacy exact-atomic `applied` fields hold intended targets,
  including swaps; native swap records instead hold the source center. Preserve
  each source schema when auditing labels; these are not interchangeable fields.
  Its coordinated coverage probe in `hierarchy_joint.py` / `run_hierarchy_joint.py`
  remains training-only. Compare additional atomic and compound work from the
  same snapshot, preserve the 0.5% whole-floor transfer gate, and keep joint
  credit separate from schema-6 individual counterfactual labels.
  Memory savings or component tests alone do not pass the paired whole-rollout
  latency/quality gate. Earlier cached/streamed timings do not establish the
  performance of a changed refill operator; keep native and learned gates separate.


- The separate `test/diagnostic/hierarchy_rl.py` / `run_hierarchy_rl.py` pilot
  fine-tunes that transformer with exact-reward move sequences. Mask fixed,
  bridge, partial-bundle, cross-partition, and contract-failing actions. Private
  rollouts may explore legal proxy regressions; retained outputs require best-state
  restoration and fresh scalar gain. Keep pretraining and RL train names outside
  held-outs. CPU rewards and deterministic CUDA updates run in an isolated process;
  no RL hook enters production. See `docs/HIERARCHY_EXPERIMENTS.md`.
  `--resume` preserves policy weights and advances episode seeds; schema-2
  checkpoints also restore Adam and reward baselines. Keep historical training
  names out of held-outs. Legacy weights-only checkpoints require a documented
  optimizer/baseline reset. Each completed episode writes an atomic checkpoint.
  Default policy updates use retained episode return minus the prior baseline;
  label any legacy returns-to-go ablation explicitly after best-state restoration.
- Constructor options are keyword-only: `seed`, `event_sink`, and
  `dreamplace_sample_every`. Ignored `n_restarts`, `noise_fracs`, and
  `time_budget_s` options are removed. Runtime is controlled by existing
  per-pass limits and quotas, not an overall constructor budget.

Historical scores and rejected experiments belong in `docs/PROGRESS.md`, not
this onboarding guide. Its first status entry is current; later entries are
historical. Current validation and limitations are in the first status entry.

For the full problem statement see [`README.md`](README.md). For the API contract see [`SETUP.md`](SETUP.md). For experiment history and known-good numbers see [`PROGRESS.md`](docs/PROGRESS.md). For the placement objective and hierarchy constraints, see [`Architecture and Design Flow`](docs/ARCHITECTURE.md). Do not duplicate that content here.

## Common commands

```bash
# Setup (run once - submodule is required, no-op evaluator otherwise)
git submodule update --init external/MacroPlacement
uv sync
scripts/dreamplace/bootstrap.sh all
# Existing install/ABI check without rebuilding:
scripts/dreamplace/bootstrap.sh preflight
# Optional mirror install if the environment was not created by uv sync. Numba is
# a first-class pyproject dependency; missing numba now raises unless
# utils.constants.ALLOW_NUMBA_FALLBACK is True for slow diagnostic-only runs.
uv pip install -r requirements.txt

# Single benchmark - fastest feedback loop, use this while iterating
uv run evaluate src/main.py -b ibm10

# All 17 IBM benchmarks - current hierarchy system, not the old proxy headline
uv run evaluate src/main.py --all

# NG45 commercial designs (Tier 2, OpenROAD inputs)
uv run evaluate src/main.py --ng45

# Visualize a placement
uv run evaluate src/main.py -b ibm01 --vis

# Compare active placer against the v1 checkpoint, if system/v1 is present
uv run python scripts/compare_placers.py system/v1/placer.py src/main.py

# Compare two placers head-to-head
uv run python scripts/compare_placers.py path/to/placer_a.py path/to/placer_b.py

# Maintained correctness and interface tests
uv run --with pytest python -m pytest test/verification/ test/eda_io/ test/visualizer/

# Run a diagnostic or verification script
uv run python test/verification/_verify_coldspot_kick.py ibm10

# Bytecode sanity after edits
uv run python -m compileall -q src

# Synthetic anti-overfitting suite (generate once, then run / analyze)
uv run python test/benchmarks/generate_benchmarks.py
uv run python test/benchmarks/run_synthetic.py          # synthetic designs
uv run python test/benchmarks/run_synthetic.py --ibm    # IBM cross-check
uv run python test/benchmarks/analyze_impact.py         # cost-term breakdown

# eda_io: run the placer on standard EDA inputs (LEF/DEF/Verilog/SDC/Liberty)
uv run python src/place_design.py \
    --lef tech.lef --def floorplan.def --out-def placed.def --out-tcl place.tcl --report qor.rpt

# eda_io tests (pytest is not in the project venv - use --with)
uv run --with pytest python -m pytest test/eda_io/ -v
```

If `uv` is not on PATH, fall back to `pip install -e .` and replace `uv run` with `python -m`.

## File modification scope

**IMPORTANT - active code now lives at the repository root.** Keep normal code
work inside `src/**`, `test/**`, `scripts/**`, `ml_data/**`,
`dreamplace_build/**`, and `dreamplace_src/**`. Root-level documentation,
package-management, and tool-configuration files are also writable.

Writable:

- `src/**` - evaluator entrypoint, placer package, eda_io, DREAMPlace bridge
- `docs/**` - active documentation and experiment notes
- `test/**` - diagnostics, verification scripts, synthetic benchmark tools
- `scripts/**` - active helper scripts
- `ml_data/**` - historical traces/models/logs and generated comparison data
- `dreamplace_build/**` - DREAMPlace install tree (rebuilds / patches allowed)
- `dreamplace_src/**` - DREAMPlace source (custom forks / modifications allowed)
- Root documentation: `*.md`, including `AGENTS.md`, `CLAUDE.md`, `README.md`,
  and other root-level docs.
- Root package/config/ignore files: `pyproject.toml`, `requirements*.txt`,
  `uv.lock`, `.gitignore`, `.python-version`, and similar root-level files for
  dependency management, formatting, linting, typing, tests, or tool settings.

Read-only (agents may read but must not edit, create, move, or delete):

- **`system/v1/**`**, if present - frozen v17 checkpoint, kept for comparison.
  Treat as if it lived under `external/`.
- Framework, benchmark, and challenge files outside the active submission:
  `macro_place/`, `external/`, `benchmarks/`, generated benchmark inputs, and
  challenge/evaluator assets. Root-level documentation and package/config files
  are writable under the rules above.

If a task seems to require modifying a read-only file (e.g. fixing a bug in
`macro_place/`, correcting challenge metadata, or porting/tweaking something
from `v1/`), stop and surface the proposed change to the user instead of
editing.

This rule is documented here so agents follow it. If local tool settings are needed, keep them at the repository root; do not add per-subtree agent configuration directories under `src/`.

## Submission contract (don't break these)

The evaluator requires a placer class defined in the entrypoint module
(`cls.__module__ == path.stem`); keep the local `MacroPlacer` adapter in
`src/main.py` rather than replacing it with a plain import alias.

A placer is a Python file exposing a class with `place(benchmark) -> torch.Tensor` of shape `[num_macros, 2]`, returning **center coordinates** (not corners) for both hard and soft macros. The class name does not need to be `MacroPlacer` - the harness instantiates the first placer-shaped class it finds - but callers in this repo may import by name, so prefer `MacroPlacer`.

Hard requirements enforced by the evaluator:

- **Zero hard-macro overlaps.** Soft macros may overlap; they are stand-ins for standard-cell clusters.
- **Fixed macros stay put** (`benchmark.macro_fixed`). Do not move them. The
  shared legalizer reserves all fixed obstacles before processing movable
  members, even when the supplied order lists a fixed macro later.
- **All macros within canvas bounds.**
- **<1 hour total** for all 17 IBM benchmarks combined (hard timeout in the harness).

Forbidden by the rules:

- Modifying the TILOS evaluator (`external/MacroPlacement/`).
- Hardcoding per-benchmark solutions or branching on `benchmark.name` to apply benchmark-specific tweaks.
- Calling external proprietary placement tools.

## What's actually being optimized

The current production path minimizes **exact proxy subject to hierarchy and
legality constraints**. It keeps connected subsystems together using grouped
DREAMPlace, cluster-consecutive legalization, owned/bridge soft roles,
congestion-expanded regions, region-locked hard/soft relief, exact-gated cluster
decompression, transactional graph-adjacent ownership transfer with an exact
density/congestion gate, post-transfer same-leaf repair, region-bounded swaps,
and proxy-aware coldspot tightening. The
exact proxy ranks contract-passing seeds and gates local improvements. The
old standalone spread-oriented proxy optimizer remains removed.

`HierarchyModel.edges` and `LocationAwareGraph.active_edges` share one canonical
list. Do not add per-cluster adjacency copies or rebuild hierarchy edges from
normalized macro adjacency. Hard ownership changes must use cached eligible
nets and the full-net `_cluster_graph` weighting; soft ownership changes must
not alter the hard hierarchy graph. Retained child and parent edges are distinct
hierarchy projections and should remain separate.

Historical proxy objective:

```python
proxy_cost = 1.0 × wirelength + 0.5 × density + 0.5 × congestion
```

After normalization, **wirelength ≈ 0.06**, **congestion ≈ 1.3–2.7**. Congestion dominates by ~30×. This is why the proxy path preferred spread placements and why compact hierarchy-preserving placements cost more proxy by design.

Historical `--all` scores in `docs/PROGRESS.md` are retained as
experiment history for the deleted proxy path. Do not treat them as the current
hierarchy output.

## Repo layout

```md
src/main.py         Evaluator-facing entrypoint - exposes MacroPlacer.
src/placer/        Active hierarchy placer package: pipeline, scoring, routing, legalize, local_search.
src/utils/         Runtime config, logging shim, and accepted placement constants.
src/dreamplace_bridge/  pb.txt <-> Bookshelf converters + DREAMPlace launcher.
src/eda_io/        Plug-and-play EDA I/O: LEF/DEF/Verilog/SDC/Liberty in, DEF/Tcl/QoR-report out.
src/place_design.py CLI tying eda_io together - see src/eda_io/README.md.
docs/              Current architecture/flow plus the PROGRESS experiment ledger.
test/benchmarks/   Synthetic anti-overfitting suite: generator, runner, impact analyzer.
test/diagnostic/   Maintained smoke tests plus current profiling/recall probes.
test/eda_io/       eda_io pytest suite + LEF/DEF/Verilog/SDC/Liberty fixture design.
test/verification/ Correctness checks vs scalar references.
system/v1/         Frozen v17 checkpoint if present. READ-ONLY.
external/MacroPlacement/  TILOS submodule - evaluator + ICCAD04 testcases. Read-only.
benchmarks/processed/     Pre-processed .pt files for fast loading.
scripts/                  Comparison + benchmark-conversion utilities.
```

## Things that have already burned us (read before debugging)

- **Hierarchy constrains proxy optimization.** Preserve connected subsystems,
  but reject extra hierarchy boosting that worsens proxy after the contract
  already passes. The isolation-first tradeoff is superseded.
- **DREAMPlace is required for the current production path.** `_place_impl()` raises if `_hierarchy_floorplan()` cannot run; the old proxy fallback has been deleted.
- **DREAMPlace changes must survive a rebuild.** Keep native/source changes in
  `scripts/dreamplace/` patches. Bootstrap uses the exact Linux toolchain lock
  and complete Python pins; `preflight` checks patches, source/install agreement,
  dependencies, and native imports. Build/launcher environment settings remain
  allowed. See `SETUP.md`; do not rely on edits only in the ignored install tree.
- **DREAMPlace backend selection is explicit.** Set the source constant
  `utils.constants.DREAMPLACE_GPU = True` for CUDA; the default `False` uses CPU even when the main process detects a GPU. CUDA cache
  entries are separate; existing CPU cache keys remain unchanged. See
  `ml_data/dreamplace_cuda/20260909/` for the focused backend comparison.
  The requested normal-guard CUDA IBM sweep is AVG 1.1806, 17/17 VALID, zero
  overlaps, and all final audits passing in 980.93s placer time (55 fresh CUDA
  seed calls). This is not a paired CPU comparison; the default remains CPU.
- **DREAMPlace curvature scaling is already enabled.** The grouped stage sets
  `macro_place_flag=1` and `use_bb=1`, selecting DREAMPlace 4.1's short
  Barzilai-Borwein Nesterov update. A paper-faithful Zhang-Hager Armijo trial
  regressed DREAMPlace seed quality on ibm04 and ibm10 and was removed. Do not
  restore it without a materially different integration hypothesis and a new
  cache-separated A/B.
  BB and DREAMPlace cache reads are fixed production behavior; do not re-add
  runtime feature switches for them. Legacy `HIER_DREAMPLACE_BB` and
  `HIER_DREAMPLACE_CACHE` values have no effect.
- **Scoring and deadlines need controlled measurements.** CPU contention,
  compilation, and DREAMPlace cache state can change the work completed before
  a safety guard. Compare identical inputs or deterministic work counts and
  fresh external scores; do not infer a speedup from unmatched wall times.
- **`initial.plc` is already a good seed.** It comes from a prior EDA flow with hand-tuned spread. The job of legalization is to resolve overlaps without destroying that spread. Restart from random or grid layouts has consistently lost to restarting from `initial.plc + small perturbation`.
- **Soft macros must move with hierarchy.** The current path classifies soft macros as owned or bridge, gives them region boxes, lets grouped DREAMPlace place them, and uses soft relocation plus soft-heavy region swaps after hard legalization/relief. The accepted `HIER_SOFT_SWAP_K=48` default is intentional; `24` was worse on ibm12/15/17, while `64` regressed ibm17.
- **The learned-GNN stack is retired.** It repeatedly regressed proxy and
  runtime and was removed from runtime, tooling, tests, data, and active docs.
  Do not restore learned ranking unless the user explicitly changes direction.
  Deterministic structural signals remain advisory and cannot bypass legality,
  bounds, fixed macros, hierarchy regions, hierarchy-quality gates, or exact
  proxy acceptance.

## Code style

- Placement and diagnostic settings use source constants in `src/utils/constants.py`.
  Do not add environment-variable overrides. Diagnostic runners assign constants
  directly; native library launch paths/thread pools and fixed cuBLAS workspace
  setup are separate from placement configuration.

- `black` line length 100 (configured in `pyproject.toml`).
- Numpy `float64` for placement math; convert to `torch.float32` only at the API boundary.
- Position arrays are `[N, 2]` with `(x, y)` in canvas microns. Centers, not corners.
- Avoid premature abstraction - submissions are short-lived experiments. Inline beats refactor here.
- When writing comments and docstrings, ensure simplicity with all descriptions for functions and code blocks.
- Simplicity of code first. Our code must be human readable, and as such, prioritize the simplicity of code and program structure while ensuring that simplicity does not dampen performance.

## Workflow

- Iterate on one benchmark (`-b ibm10` is the current hierarchy smoke) until the change is sound; run `--all` only when you need a full benchmark sweep.
- When a change alters hierarchy quality or proxy cost, verify it on more than one benchmark before treating it as a system improvement.
- Record concrete numbers in `docs/PROGRESS.md` when a change becomes a new accepted system result - that file is the source of truth for "what works", not commit messages.
- When a paper, technical article, or external method informs implementation or
  an experiment, add or update its numbered entry in
  `docs/REFERENCES.md`. Verify title, authors, venue/year, pages, and DOI
  or primary-author/publisher link; state whether the method is production,
  independently adapted, research-only, rejected, or future work; and link the
  relevant design/experiment document back to that entry. Keep results reported
  by the source explicitly separate from VivaPlace measurements and forecasts.
- Documentation updates are part of every system modification. If a change alters placement flow, operator order, acceptance gates, constants, default behavior, diagnostics, structural hooks, verification status, or user-facing commands, update `docs/ARCHITECTURE.md`, and all other relevant docs in the same turn. Relevant docs may include `README.md`, `docs/ISSUES.md`, `docs/PROGRESS.md`, or test/diagnostic READMEs. If no documentation needs an update, explicitly note why in the final response.
- Once a change has been accepted and verified as a new system result, record concrete numbers in `docs/PROGRESS.md` and make sure `docs/ARCHITECTURE.md`, and any related subsystem docs describe the accepted behavior instead of stale experiment behavior.
- Keep tests, diagnostics, and probes in the matching `test/` subdirectory
  (`verification/`, `diagnostic/`, `benchmarks/`, `eda_io/`, `visualizer/`).
  Target those suites directly. The former nested v2 test-tree convention is
  obsolete; the active test tree is at the repository root.
- Never commit unless asked.
- Do not push, force-push, or create PRs unless asked.

## When in doubt

- For current work, start with `docs/ARCHITECTURE.md`; it describes the hierarchy system.
- The deleted learned-GNN and proxy-path research must not be reintroduced
  unless the user explicitly changes direction.
- Do not reintroduce deleted proxy-only code unless the user explicitly asks to restore the proxy path.

The full-128-anchor offline trial fails the two-seed reused-validation quality
gate despite private gains and complete safety checks. Frozen training-only
rank0/K16/K128 inference now measures source and within-source query regret
before another fit. Original parents and production remain unchanged.

The frozen training-query comparison finds no K16-to-K128 selected-gain or
source/query-regret change across 942 records, despite changed nominations.
The frozen training-gradient probe measures calibration/ranking tension;
its unpreconditioned derivatives are not Adam updates or a generalization
explanation. A registered training-only rule now derives one shared ranking
weight of 8. Eight real guarded-update comparisons and all 640 matched
training updates pass their audits. All 70 matched private outputs pass, but
both stronger-prior validation gates fail. The lower training ranking loss
does not establish generalization. Original parents and production stay unchanged.

A subsequent offline prototype adds a separate fourth priority residual in
`test/diagnostic/hierarchy_priority_output.py`. The three auxiliary calibration
outputs keep their targets; priority uses the original S6 score plus the new
output. Hidden features remain shared. This adds 33 parameters and uses a
dedicated schema-10 loader; schema-8/9 loaders reject it. All 28 targeted
CPU/CUDA checks pass, including guarded updates and streamed parity. Actual
pooled-data preflight and all 640 fresh-fit updates pass, with 201 source
snapshots checked. All 70 matched private outputs pass, but both stronger-prior
validation gates fail; all native safety audits pass. The separate-output model
remains research-only. The training-data-only diagnostic confirms source-bias weighting inversions
from unequal mode counts. A source-unit ranking loss now has 27 passing
CPU/CUDA checks, eight real-data comparisons and all 640 matched fit updates
passed. All 70 matched private outputs pass their independent audit, but both
stronger-prior validation gates fail. All 48 validation outputs pass safety;
later families stop. It preserves the old
schema-9 architecture, features and inference; only training ranking changes. The
rank1/K16/asinh baseline,
original parents, numeric contracts, native quality gates and sealed tests stay
fixed; no checkpoint or production operator is selected.

Offline repair-alignment research retains the exact island-metric preview
cache in `test/diagnostic/hierarchy_island_preview.py`. Stable ties and every
original contract metric/limit are preserved, with fallback for changed
membership or reporting. Seventeen focused checks, 384 training panels and
eight paired component timing cases pass independent audits; whole-rollout
cold timing is still required. Legacy direct-target supervision differs from
the native local-repair task. Selection preserves repair candidates (14 checks),
and both seed copies share identical physical tasks/old targets/raw features
across 12 legacy floors. The original 384/382 training groups are reproduced;
all eight cross-record overlaps pass fresh native/literal scoring and exact
target/raw-feature comparisons. A label-only trial can retain the other records
and fixed pool membership/order. The full 1,522-query gain probe and its
independent audit must pass before registering the label-refresh/audit drafts.
Keep raw inputs, S6 fitting initializers, quotas, contracts, original archives
and the 0.5% transfer gate fixed. Recent source-unit, rank-balance and exact-density trials remain
rejected; no new model is selected, production stays unchanged and the new ten
final tests stay sealed. See `docs/HIERARCHY_EXPERIMENTS.md` for evidence.
The opt-in `hierarchy_repair_refill.py` research control remains rejected:
23 focused checks,66 paired native parity cases and42 private API outputs pass,
but both same-weight quality means and all14 final placements are unchanged
while exact scoring increases. Original proposal caps, contracts and the0.005
transfer gate remain fixed. The original operator stays selected; defaults and
the label-only fitting ablation exclude this control, with no latency claim.

<!-- code-review-graph MCP tools -->
## MCP Tools: code-review-graph

**IMPORTANT: This project has a knowledge graph. ALWAYS use the
code-review-graph MCP tools BEFORE using Grep/Glob/Read to explore
the codebase.** The graph is faster, cheaper (fewer tokens), and gives
you structural context (callers, dependents, test coverage) that file
scanning cannot.

### When to use graph tools FIRST

- **Exploring code**: `semantic_search_nodes_tool` or `query_graph_tool` instead of Grep
- **Understanding impact**: `get_impact_radius_tool` instead of manually tracing imports
- **Code review**: `detect_changes_tool` + `get_review_context_tool` instead of reading entire files
- **Finding relationships**: `query_graph_tool` with callers_of/callees_of/imports_of/tests_for
- **Architecture questions**: `get_architecture_overview_tool` + `list_communities_tool`

Fall back to Grep/Glob/Read **only** when the graph doesn't cover what you need.

### Key Tools

| Tool | Use when |
| ------ | ---------- |
| `detect_changes_tool` | Reviewing code changes — gives risk-scored analysis |
| `get_review_context_tool` | Need source snippets for review — token-efficient |
| `get_impact_radius_tool` | Understanding blast radius of a change |
| `get_affected_flows_tool` | Finding which execution paths are impacted |
| `query_graph_tool` | Tracing callers, callees, imports, tests, dependencies |
| `semantic_search_nodes_tool` | Finding functions/classes by name or keyword |
| `get_architecture_overview_tool` | Understanding high-level codebase structure |
| `refactor_tool` | Planning renames, finding dead code |

### Workflow

1. The graph auto-updates on file changes (via hooks).
2. Use `detect_changes_tool` for code review.
3. Use `get_affected_flows_tool` to understand impact.
4. Use `query_graph_tool` pattern="tests_for" to check coverage.
