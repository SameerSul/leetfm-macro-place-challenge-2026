# VivaPlace: Hierarchy-Preserving Macro Placement

The production pipeline now includes the retained graph transformer as a final
exact-gated refinement pass. It ranks complete-unit moves, tests at most 16
admitted candidates, and retains only the best legal hierarchy-preserving proxy
gain. One checkpoint trained on 12 IBM designs serves every design. These
benchmarks are retests.

The [2026-12-15 production run](ml_data/full_round/20261215_scheduled/results.md)
averaged **1.223718759** on 17 IBM designs and **0.719151331** on four NG45
designs. All 21 passed independent scoring, legality and active hierarchy
checks. Lower proxy is better. The [per-design scores](docs/production_scheduled_20261215.csv)
include the IBM13 seed fallback.

The separate [single spatial transformer benchmark](docs/SINGLE_TRANSFORMER_EIGHT_20261215.md)
used a frozen spatial checkpoint and eight offline sweeps. It averaged
**1.127984154** on IBM and **0.696371705** on NG45, with a combined mean of
**1.045772259**. The nine designs outside training averaged **0.950484859**.
[Separate timing runs](docs/SINGLE_TRANSFORMER_EIGHT_20261215.md#runtime-by-suite)
took **8 min 42 s for IBM** and **1 min 50 s for NG45** including placement
and eight sweeps.
On identical inputs, eight sweeps tested 87.12% fewer targets and finished
2.37% higher in proxy than the [previous 34 sweeps](docs/SINGLE_TRANSFORMER_SCHEDULED_20261215.md).

Macro placement is one of the hardest combinatorial problems in chip design.
A modern SoC netlist contains hundreds of hard macros (SRAMs, analog blocks,
hardened IP) and thousands of standard-cell clusters connected by tens of
thousands of nets, and the search space over their legal, non-overlapping
positions is exponential in macro count. A placement is judged not by one
number but by several that pull in different directions at once: wirelength
wants macros close together, congestion and density want them spread apart,
and routability wants clear keepout margins, grid-aligned spacing, and no
narrow notches between blocks. None of these proxies directly measures the
things that actually break chips downstream, IR drop, electromigration,
clock skew, but each one removes a structural condition that tends to cause
those failures once routing happens. Worse, a netlist also carries
hierarchical structure, RTL modules and their sub-blocks, that a purely
proxy-driven optimizer has no reason to respect: minimizing a flat wirelength
or congestion score can scatter a tightly-connected subsystem across the die
even though keeping it together would make the eventual physical design more
robust and easier to route, clock, and debug.

This repository is our submission to the [Partcl/HRT Macro Placement
Challenge](https://github.com/partcleda/macro-place-challenge-2026), built on
the ICCAD04 benchmark suite and the TILOS exact proxy evaluator. We treat
exact proxy cost as the optimization objective, subject to legality and
hierarchy preservation. Extra hierarchy compactness or headroom cannot justify
a higher-cost seed, and final envelope isolation is removed. The placer infers
a hierarchy model directly from netlist connectivity, conservatively refining a nearly all-covering flat
component from shared hard-to-soft affinity when ordinary connectivity hides
its boundaries. It also retains one non-recursive parent/child level. When no
explicit or retained connectivity parent exists, direct/shared-soft structural
relations are reinforced by initial placement proximity, local macro density,
and placed wire pressure; proximity alone cannot declare an IP. Active leaf
clusters can then relocate or exchange slots inside a larger parent region
without changing the global DREAMPlace partition. Region swaps exact-score two stable
prefixes and skip an untouched suffix only when either prefix already contains
the same first acceptable move. Disposable batched congestion grids are reduced
in place, and static hard-macro separation geometry is shared by every field
and round in one swap schedule. The model is placed with a
hierarchy-aware global solver
(DREAMPlace, seeded with synthetic clique nets per cluster), legalizes hard
macros in cluster-consecutive order, and then runs a sequence of
exact-proxy-gated local search passes, region-locked relocation, cluster
decompression, transactional graph-adjacent ownership transfer, region-bounded
swaps, and congestion-driven coldspot
tightening. A final graph-directed survivor can place a complete small leaf and
its owned soft macros into density-safe gaps between large hard macros. It also
tests hard-clear canvas-edge pockets with stable residual soft bundles,
pass-local routing cohorts, and residual singleton soft macros. These
passes improve wirelength, density, and congestion while preserving the dynamic
hierarchy contract and the legality constraints the evaluator enforces.
Exact proxy decides accepted moves within those constraints. After checkpoint
selection, a bounded density pass can move free soft macros while freezing
every hard macro, hierarchy role, and soft bundle. It verifies the proposed
float32 output through the same bounds clamp used by the API return.
The following cluster-tile search attributes directional congestion and density
pressure to complete incident nets, then jointly rearranges small connected
groups within one leaf/child partition. Ownership stays fixed, explicit soft
bundles move rigidly, and only a fresh exact gain passing the existing hierarchy
and legality gates can survive. Search is capped at 64 trials and three seconds
of unused late-pass allowance.

The current cluster-tile same-input replay improves **4/31 designs**, leaves
**27 unchanged**, and passes every hierarchy, legality, and independent tag/truth
check. The deepest-child internal search was removed after its isolated
31-design ablation preserved all coordinates and hierarchy metrics. See [PROGRESS.md](docs/PROGRESS.md) for paired controls
and the distinction between fixed-work and ordinary timed results.

The ordinary-guard run returns exactly the same 31 placements as the
independently audited replay. Its evaluator headline means are IBM
**1.181128351**, NG45 **0.717060223**, and synthetic **1.436273508**. Earlier
score histories and timing controls are in [PROGRESS.md](docs/PROGRESS.md).

`MacroPlacer` accepts keyword-only `seed`, `event_sink`, and
`dreamplace_sample_every` options. The unused restart/noise settings and overall
`time_budget_s` option are removed. VivaPlace uses per-pass time limits and
exact-score quotas; `src/place_design.py` no longer advertises the ignored
`--budget` flag.

## Setup

```bash
git submodule update --init external/MacroPlacement
uv sync
uv pip install -r requirements.txt   # numba is required, not optional
# Required on a clean checkout: pinned DREAMPlace source/toolchain/build.
scripts/dreamplace/bootstrap.sh all
# Verify source patches, runtime parity, pinned packages, and native ABI.
scripts/dreamplace/bootstrap.sh preflight
```

The bootstrap reproduces the configured runtime using tracked source patches,
an exact Linux toolchain lock, and pinned Python dependencies. See
[SETUP.md](SETUP.md) for prerequisites and isolated build directories.

## Commands

Placement and diagnostic configuration uses `src/utils/constants.py`; environment
overrides are ignored. CPU DREAMPlace and the existing search quotas remain the
defaults. Diagnostic CLIs set constants directly for their isolated runs.
Rejected GPU overlap, graph-construction/affinity, and RUDY seed experiments are
retired. The CPU split study and GPU soft-refinement replay remain offline;
fresh replay inputs use `run_dreamplace_cuda_comparison.py --capture-final`.
The [disjoint-hierarchy encoder experiment](docs/HIERARCHY_EXPERIMENTS.md)
uses only the graph transformer to rank within-group relocations and swaps.
GNN, MLP and standalone heuristic comparison arms have been removed. `full` compares captured final outputs using design-level
cross-validation and independently verified single-move proxy scores.
`replay --labels` reuses existing exact labels for that same comparison.
The transformer batches attention inside size-bucketed hierarchy components
with path-distance, direct connectivity, and relative-position biases.
The archived 17-design transformer replay scores 1.20568491 from a 1.20592810 baseline;
the fixed heuristic scores lower at 1.20567362. All 68 outputs pass legality,
complete contracts, and fresh scalar scoring. Learned-control ordering changes
on retraining; the [experiment report](docs/HIERARCHY_EXPERIMENTS.md) records
that limitation. The retained binary transformer ranker is now connected to the final production
refinement pass; the preceding comparison results remain historical.
The separate [RL fine-tuning pilot](docs/HIERARCHY_EXPERIMENTS.md) trains the
transformer through legal move sequences and exact-proxy rewards. It preserves
hierarchy ownership and region margins, restores the best state, and verifies
held-out outputs with fresh scalar scoring. Its first two held-out designs
match the frozen transformer with no retained improvement. All 51 focused
checks pass; the heuristic improves one design, and the experiment remains
outside production. The RL runner accepts `--resume` for more training from a
saved policy; new checkpoints also preserve optimizer state and sampling counters.
Forty additional RL episodes leave both held-out greedy traces and scores
unchanged; the [continuation record](ml_data/hierarchy_rl/20261126/continued_40_results.md)
contains the new training data and checkpoint provenance.
Offline training supports gain-weighted pairwise ranking alongside binary
calibration. Ranking remains opt-in after a weaker five-design held-out result;
binary calibration remains the default. RL uses retained episode gain at every
decision, removing the
known restoration offset from its policy update. Supervised `train --warm-start`
preserves existing encoder weights and the learned stop scalar. These updates
keep the candidate generator and complete acceptance gates fixed.
The latest five-design replay scores 1.22880262 after binary fine-tuning versus
1.22881892 for the prior transformer and 1.22888320 with gain ranking. The
expanded eight-episode RL pilot produces no retained training gains and no
improvement on its three evaluation designs. All 54 outputs pass fresh scoring,
legality, and complete contracts; [results and limits](docs/HIERARCHY_EXPERIMENTS.md)
keep the five- and three-design comparisons separate.
The [training-methods review](docs/HIERARCHY_EXPERIMENTS.md#training-methods-review-2026-11-27)
compares search-guided training, discrete SAC, PPO/GAE, and offline replay
alternatives. [Serial trials](docs/HIERARCHY_EXPERIMENTS.md#serial-keepdrop-trials-2026-11-27)
now test one change at a time, starting with exact labels on policy-visited
states. Keeping a change requires validation proxy improvement in two
training-order seeds over both the parent and a matched training control,
followed by fresh native scoring and full contracts. Production stays unchanged.
Both new-state data variants regress validation proxy and are dropped. Episode
context ties its parent and trained control on all five retained outputs and
is also dropped. The next trial tests masked discrete SAC with replay and
twin critics, keeping the existing actor inputs and exact acceptance gates.
SAC improves one seed's native mean from 1.22892394 to 1.22889880, but its
second seed ties the parent, so it fails the repeatability gate. The improved
checkpoint is archived; PPO/GAE is tested next from the unchanged selected parent.
PPO/GAE then passes both seeds at **1.22892156**, versus **1.22892394** for
the parent and trained controls under four-step refinement. It is kept as
the offline sequential policy, with a small repeated IBM18 gain. The binary
checkpoint remains the single-move ranker. All **68 focused checks** and
**45 new native/legal/contract outputs** pass; [final results and checkpoints](docs/HIERARCHY_EXPERIMENTS.md#final-serial-decisions)
record the comparison limits. No production model is promoted.
The subsequent [direct-placement experiment](docs/HIERARCHY_EXPERIMENTS.md#direct-hierarchy-placement-generator-2026-11-27)
replaces the menu head with a coordinate decoder for hierarchy-local patches.
It decodes all components in parallel, repairs one patch at a time and retains
the original exact/legality/contract gates. Coordinate imitation and continuous
PPO are compared with continued categorical PPO at the same scoring allowance;
quality and paired rollout latency are measured separately. This remains offline.
The first generator is **65.9–68.1% faster in paired refinement-loop timing**,
but proxy means **1.22906873 / 1.22903933** are worse than retained PPO
**1.22892156**. It is rejected by the quality gate; PPO remains selected.
All **81 checks** and **30 new native/legal/contract outputs** pass. This is a
sparse placement generator from an existing floor, with no production speedup claim.

The subsequent [global hierarchy scan](docs/HIERARCHY_EXPERIMENTS.md#global-hierarchy-scans-and-guarded-transfers-2026-11-27)
compares generated patches and slot swaps across the floor using fresh exact
proxy scores. Complete-net component attention includes high-fanout coupling.
Inferred ownership changes require a user-selected **0.5% whole-floor proxy gain**
and staged hierarchy audits; explicit paths, fixed macros and bundles remain
protected. Frozen controls and two training seeds separate broader search from
additional PPO learning. This remains an offline experiment.
Frozen global scanning reaches **1.22841245**, using **2,725 exact candidate
scores** across five designs versus retained PPO's 20. Retraining scores
**1.22830935 / 1.22842336**; the second seed regresses against frozen search,
so the retrained model is not selected. All twenty outputs and 97 checks pass.
The quality gain establishes broader-search value, with CPU scoring dominating
runtime; it does not establish GPU efficiency or a production improvement.
The [model diagnosis](docs/HIERARCHY_EXPERIMENTS.md#stagnation-diagnosis-2026-11-27)
then identifies concrete action-selection, reward-credit and decoding bottlenecks
through exact update replay and 23 native counterfactuals. The same frozen model
can improve stalled IBM06 when a different proposal window exposes useful units;
only 18/45 known sampled successes survive mean-coordinate decoding. These are
diagnostic findings, with 104 passing checks, rather than a new selected model.

The [atomic training fixes](docs/HIERARCHY_EXPERIMENTS.md#atomic-training-fixes-2026-11-27)
now provide full-unit scans, mode-conditioned individual placements, learned
source/operation selection, individual exact-score feedback, and measured
optimizer rollback. Two-seed serial trials test imitation, denser feedback,
22 training designs, and online continuation. Four commercial designs are held
outside fitting and selection. The experiment stays offline with all hierarchy
and 0.5% ownership-change gates; results and retained checkpoints are recorded
in the linked protocol.

Only full-policy continuation passes the two-seed validation gate. Its commercial
holdout means regress against the uniform control, so the new checkpoints stay
offline. Full-key query tiles handle large hierarchies, and stable grouping
removes repeated CPU query scans without changing placements. The final suite
passes 117 checks; see the linked results for exact budgets and limitations.

The [cross-net experiment](docs/HIERARCHY_EXPERIMENTS.md#cross-net-context-2026-11-27)
adds sparse pin/net communication between local hierarchy attention and pooled
global attention. It retains fixed ports, all fanouts and pin geometry while
preserving the existing placement contracts and 0.5% ownership-change gate.
`run_hierarchy_cross_net.py` compares both retained atomic parents against
equal-budget training continuations; all learned models remain offline.
Both cross-net seeds in the preceding 1% trial regress in validation and
commercial retests, so the prior checkpoints remain selected. The new
implementation passes 130 focused checks and all 54 native outputs satisfy
legality and complete hierarchy contracts.
The user lowered the transfer gate from 1% to 0.5% on 2026-11-28. The scores
above were measured at 1%. The completed [0.5% retraining and full sweep](docs/HIERARCHY_EXPERIMENTS.md#05-retraining-and-21-design-sweep-2026-11-28)
adds fresh feedback on 22 training designs and compares all 17 IBM plus four
commercial designs. Model selection uses only the reused five-design validation
gate; the aggregate sweep includes training designs and stays offline.
The new model improves validation on only one seed and worsens both full IBM
means, so the previous checkpoints remain selected. All 102 native outputs
pass legality and complete contracts; all 135 focused checks pass.

The [active transformer repair](docs/HIERARCHY_EXPERIMENTS.md#iterative-transformer-repair-2026-11-28-active)
keeps those original parents intact. A schema-8 value head now calibrates live
incident-net pressure with the encoder and coordinate decoder frozen. Its common
search preserves usable baseline choices, supports guarded ownership recovery,
and streams complete ordered pools with bounded extra proposals. Both seeds pass
all three reused matched native folds and independent API audits. The portable
offline command is `test/diagnostic/run_hierarchy_endpoint.py`; the linked record
gives its pinned runtime and replay command. Both seeds fail the reserved
synthetic test family, so the candidate is rejected despite passing the reserved
ownership family. The ten opened designs are now retests; further fitting uses
training-only evidence. Common-pipeline paired timing is unverified. All learned
work stays outside production.
An existing ranking-loss variant also fails the two-seed validation gate.
The data-only follow-up adds audited deployment states and passes private
recovery, but fails two-seed reused validation. Training-only comparison of
frozen heads motivates an existing ranking-loss ablation on the expanded corpus.
That variant also fails the two-seed validation gate. A query/point comparison across all archived training observations exposes
discarded labels at
repeated positions. Recovery and its independent data audit pass all 6,489 labels. The matched
471/471-observation data-only follow-up passes loader and fit-integrity audits.
Its private screen fails the two-seed quality gate despite passing all safety
audits. Training-only replay confirms that fragmented records change sampling
exposure. A transient exact-state pooling fix passes 16 focused tests and a full
corpus integrity audit. Full trained-head output equivalence and all four paired
fits pass integrity checks. The private screen passes safety but still regresses
on seed 0, so these heads are rejected. Training-only diagnosis continues and
ten new tests stay sealed.
Further training-only replay confirms a profitable coordinate is omitted by
midpoint destination nomination. A versioned ownership-refill coverage fix
passes 52 checks, 28 paired native/API outputs and all private controls. Strict
reused validation still fails stronger prior controls on both seeds. Raw-gain
priority also fails that gate. A pressure-only calibration ablation passes six
CPU/CUDA checks and all four fresh original-parent fit audits, but both private
native means regress. Its 28 outputs pass safety and exact streamed replay, so
the model is rejected on quality. Frozen field attribution finds no qualifying
partial correction mask. A fixed smooth pressure-input scale passes 15 CPU/CUDA
checks, full-corpus input preflight and all four fresh fit audits. All 28 paired
native/API outputs and all private zero/uniform gates pass, but both seeds fail
the stronger prior-reference validation gate. All 48 validation outputs pass
safety; later folds stop. Checked training regret motivates testing the existing
ranking loss on the smooth inputs. Real-data preflight passes; four fresh fits
pass integrity audits. Its 28 native/API outputs pass safety, but zero ownership
transfers on one seed fail the demonstration gate despite better private means.
Owner-first arbitration is inert. Independent audits find qualifying neural
ownership proposals losing to larger local gains, so a new registered study
measures proposals and retention separately while keeping every numeric
constraint and quality gate. Fresh matched private controls pass; strict reused
validation improves only one seed, so the model remains unselected. A
training-only ranking-anchor diagnostic finds that the 16-anchor cap, rather
than repeated sources alone, omits useful sampled units. The matched trial at 128
fails both stronger-prior validation gates; a frozen training-only source/query
regret diagnostic follows. No new model is selected.
Production and
selected parents remain unchanged.



```bash
# Single benchmark - fastest feedback loop
uv run evaluate src/main.py -b ibm10

# Experimental CUDA seeds: first set DREAMPLACE_GPU = True in src/utils/constants.py
uv run evaluate src/main.py -b ibm10

# Full IBM ICCAD04 suite
uv run evaluate src/main.py --all

# NG45 commercial designs (OpenROAD inputs)
uv run evaluate src/main.py --ng45

# Contract headroom and counterfactual slack calibration
uv run python scripts/analyze_hierarchy_contract.py \
  ml_data/plateau_telemetry/plateau_telemetry.jsonl

# Reconcile exclusive placer phases against the API boundary
uv run python scripts/analyze_plateau_telemetry.py \
  ml_data/plateau_telemetry/plateau_telemetry.jsonl --coverage

# Visualize a placement
uv run evaluate src/main.py -b ibm10 --vis

# Live accepted-move dashboard (optional Qt dependencies)
uv run --extra visualizer python src/visualizer/main.py --benchmark ibm10

# Evaluator-parity dashboard using the ordinary cached DREAMPlace seed
uv run --extra visualizer python src/visualizer/main.py \
  --benchmark ibm10 --use-dreamplace-cache

# Generated/custom design directory; initial.plc is optional
uv run --extra visualizer python src/visualizer/main.py \
  --benchmark-dir test/benchmarks/testcases/syn01_wide

# Replay a completed or partially written live trace
uv run --extra visualizer python src/visualizer/main.py \
  --replay ml_data/visualizer/ibm10

# Export that replay as a shareable H.264 MP4 at 10× slower speed
uv run --extra visualizer python src/visualizer/main.py \
  --replay ml_data/visualizer/ibm10 \
  --export-mp4 vivaplace-ibm10.mp4 --export-speed 0.1

# Run the standard EDA flow (LEF/DEF/Verilog/SDC/Liberty in, DEF/Tcl/QoR out)
uv run python src/place_design.py \
  --lef tech.lef --lef macros.lef --def floorplan.def \
  --out-def placed.def --out-tcl place_macros.tcl --report qor.rpt
```

Live visualization is a research diagnostic, not a runtime benchmark. It
bypasses the DREAMPlace final-position cache so optimizer motion is observable;
ordinary evaluator commands retain the production cache and Qt-free execution
path. See the [visualizer guide](src/visualizer/README.md) for controls, trace
semantics, MP4 export, custom output paths, and overhead details.

## How It Works

```mermaid
flowchart TD
    A[Benchmark netlist] --> B[Infer hierarchy<br/>hard clusters, owned/bridge soft roles,<br/>one spatial/structural parent/child level]
    B --> C[Grouped DREAMPlace global placement<br/>synthetic clique nets per cluster]
    C --> D[Cluster-consecutive hard legalization]

    D --> P[Seed portfolio: exact-scored hierarchy-aware candidates]
    P --> S0[Legalized initial.plc]
    P --> S1[Grouped DREAMPlace basin]
    P --> S2[Recurrent prototype round 1]
    P --> S3[Recurrent prototype round 2]
    P --> S4[Explicit-tag route-channel seed]
    P --> S5[Conditional initial-anchored recurrent repair]
    S0 --> E[Enforce the per-component contract,<br/>select the lowest exact-proxy<br/>contract-passing seed]
    S1 --> E
    S2 --> E
    S3 --> E
    S4 --> E
    S5 --> E
    S1 --> S7[Repair one-component mandatory near miss<br/>only when at least 95% source displacement remains]
    S7 --> E

    E --> F[Congestion-expanded hierarchy regions]
    F --> F0[Small-leaf assembly]
    F0 --> F2[Freeze confidence-calibrated<br/>colour islands]
    F2 --> G[Region-locked relocation + soft cleanup<br/>hard containment prefilter before exact scoring]
    G --> H[Exact-gated cluster decompression]
    H --> H1[Adjacent-cluster swaps and relocation<br/>transactional ownership transfer + same-leaf repair]
    H1 --> I[Region-bounded hard/soft swaps<br/>two stable exact prefixes]
    I --> I2[Explicit high-confidence soft-bundle relocation<br/>final-state exact acceptance]
    I2 --> J[Coldspot tightening<br/>congestion-driven local relief]
    J --> V[Whole-leaf void relocation<br/>and boundary expansion]
    V --> L{Final legality,<br/>bounds, and<br/>hierarchy audit}
    L -->|pass| Q[Bounded free-soft density relief]
    L -->|drift| N[Roll back to best<br/>audit-passing checkpoint]
    N --> Q
    Q --> R[Joint cluster-tile rearrangement<br/>fresh float32 exact + complete hierarchy gate]
    R --> T[Single transformer refinement with exact scoring]
    T --> M[Macro center coordinates]

    classDef seed fill:#e3f2fd,stroke:#1976d2,color:#0d47a1
    classDef cand fill:#bbdefb,stroke:#1565c0,color:#0d47a1
    classDef search fill:#fff3e0,stroke:#ef6c00,color:#e65100
    classDef audit fill:#e8f5e9,stroke:#2e7d32,color:#1b5e20
    class A,B,C,D,P,E,F0 seed
    class S0,S1,S2,S3,S4,S5,S7 cand
    class F,G,H,H1,I,I2,J,V,Q,R,T search
    class L,M,N audit
```

Blue nodes build the hierarchy-aware seed; the lighter blue row is the seed
portfolio — grouped DREAMPlace sits next to
two bounded Re²MaP-inspired recurrent prototypes, the legalized `initial.plc`,
a conditional initial-anchored recurrent repair,
and, for explicit path-tag designs, a cluster-local route-channel seed. A mandatory lower-proxy seed
that misses exactly one component may be projected toward the passing reference;
the repaired state advances to exact scoring only when it is legal and retains
at least 95% of the source displacement. Production legalizes
`initial.plc` before it builds the reference limits. Non-mandatory candidates
that already fail immutable hard components are removed before exact scoring;
the remaining candidates are checked component-by-component; production selects
the lowest exact proxy among passing candidates. The six-part
hard/soft/graph hierarchy vector covers cluster compactness, worst spread,
nearest-neighbor impurity, hierarchy-edge stretch, owned-soft distance, and
bridge-soft corridor distance. Hierarchy quality and headroom are diagnostics
once the contract passes; their former ranking modes are removed.
For single-component affinity refinement, an already legal raw `initial.plc`
can remain the immutable reference when its legalized form satisfies the raw
limits, preventing double slack. If the raw hard placement is illegal, grouped
DREAMPlace is the reference instead. This keeps seedless/random input from
defining false hierarchy geometry while preserving the exact contract and
final rollback gates.
Orange
nodes are the exact-proxy-gated local search passes; green nodes are the
final audit and the rollback to the best audit-passing checkpoint if either
the legacy hard-cluster quality or any hierarchy-vector component drifts too
far from the selected seed.

The same flow, written as a linear pipeline:

```text
benchmark -> infer hierarchy (hard clusters, owned/bridge soft roles)
          -> grouped DREAMPlace global placement (synthetic clique nets)
          -> cluster-consecutive hard legalization
          -> seed portfolio: legalized initial.plc, grouped DP basin,
             two recurrent hierarchy prototypes, a conditional initial-anchored
             recurrent repair, and an explicit-tag-only route-channel candidate
          -> exact-score all candidates, apply the per-component hierarchy
             contract relative to the topology-appropriate legal reference,
             then select the lowest exact proxy with stable candidate-name tie-breaking
          -> congestion-expanded hierarchy regions
          -> compact ordinary small leaves
          -> freeze confidence-calibrated
             per-colour hard/owned-soft island boxes and leaf-specific limits
          -> region-locked relocation + soft cleanup; reject hard candidates
             above the selected seed's containment limit before exact scoring
          -> exact-gated cluster decompression
          -> derive live frontier, cut, capacity, heat, routing-attribution,
             and boundary-pressure state from the persistent hierarchy-ID graph
          -> graph-adjacent hard/soft swaps, single relocation, and connected
             frontier-bundle migration; commit dynamic
             ownership only after exact proxy, density/congestion, and complete
             hierarchy gates, rebuild capacity-directed regions, then repair
             inside the updated leaves
          -> region-bounded hard/soft swaps with two stable exact prefixes
          -> hierarchy-bounded explicit high-confidence soft-bundle relocation;
             exact-score only after the complete group move is formed
          -> coldspot tightening (congestion-driven local relief)
          -> exact-gated void relocation and boundary expansion
          -> final legality, bounds, hard-cluster audit, and per-component
             hierarchy-vector plus per-colour island audit using graph-derived
             boundary-to-interior legalization order
          -> bounded free-soft density relief, freezing every hierarchy role
          -> bounded joint cluster-tile rearrangement inside one leaf/child;
             fresh float32 exact gain and complete hierarchy/legality gates
          -> single transformer refinement with up to 16 exact scores
          -> macro center coordinates
```

The hierarchy model and persistent location graph share one canonical active
leaf-edge list. Macro adjacency is a cached traversal projection of the same
immutable pin/net topology; retained child and parent edges are separate
hierarchy-level projections. Hard ownership changes rebuild active edges from
cached nets with the original full-net weighting, while soft-only ownership
changes leave the hard hierarchy graph unchanged.

Every pass after the initial seed is gated by the exact proxy and, where
relevant, a hierarchy-quality budget: a candidate move is only accepted if it
improves the score without drifting too far from the placement's inferred
hierarchy. See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
for the full pipeline and its structural objectives.

## Source Layout

```text
src/main.py                evaluator-facing entrypoint
src/placer/pipeline/       hierarchy orchestration
src/placer/local_search/   hierarchy metrics, relocation, swaps, and coldspot search
src/placer/scoring/        exact and incremental proxy scoring
src/placer/routing/        routing demand and congestion helpers
src/placer/legalize/       hard-macro legalization
src/utils/                 runtime config and placement constants
src/dreamplace_bridge/     pb.txt <-> Bookshelf bridge and DREAMPlace launcher
src/eda_io/                LEF/DEF/Verilog/SDC/Liberty I/O layer
test/verification/         correctness checks
test/benchmarks/           synthetic anti-overfitting suite
docs/                      architecture, design flow, objectives, issues, experiment ledger
src/visualizer/            opt-in live dashboard, event schema, traces, and replay
```

## Documentation

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) - architecture, flow diagram and module reference
- [`docs/HIERARCHY_EXPERIMENTS.md`](docs/HIERARCHY_EXPERIMENTS.md) - offline encoder and RL research, protocols and results
- [`docs/REFERENCES.md`](docs/REFERENCES.md) - research papers, technical sources, and external dependency links
- [`docs/PROGRESS.md`](docs/PROGRESS.md) - chronological experiment ledger; only its first status entry describes current production
- [`src/visualizer/README.md`](src/visualizer/README.md) - live dashboard commands, controls, events, and trace format

Offline full-anchor status: 640 accepted updates pass the independent fit
audit; all 28 materialized/streamed native API outputs pass (416 hashes).
Both seeds have five independently verified qualifying learned ownership
proposals, with actual retentions 2 / 0. All 70 matched private outputs pass.
Strict reused validation passes safety for 48 outputs, 1,057 hashes and 224
parent forwards, but quality gains against strongest priors are -0.0000887313 /
0.0; both seeds fail and later families stop. A frozen training-only ranking
diagnostic compares rank0/K16/K128 source and query regret before another fit.
Original parents and production stay unchanged.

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
