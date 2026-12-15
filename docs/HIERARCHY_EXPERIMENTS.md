# Hierarchy Experiments

Production integration (2026-12-11): the user authorized connecting the retained
schema-1 binary transformer ranker to the production pipeline. Its shared code
now lives under `src/placer/learning/`. The final pass compares at most 16
admitted within-partition proposals from one snapshot and retains only the best
fresh exact gain after full legality/protection/contract checks. Ownership never
changes in this pass. See [Architecture](ARCHITECTURE.md).

The fixed checkpoint is
`ml_data/hierarchy_training_update/20261126/experiment/binary_control/models.pt`.
Its 12 IBM training designs make a full IBM sweep a reused benchmark, not a new
held-out study. No new fit or other archived policy is promoted by integration.
The [production run with independent post-swap budgets](../ml_data/full_round/20261215_scheduled/results.md)
averaged 1.223718759 on IBM and 0.719151331 on NG45. All 21 placements passed
independent scoring, legality and active contracts. The transformer retained
17 moves across 321 exact candidate scores. IBM13 required a seed fallback.
The [December 11 run](../ml_data/full_round/20261211/results.md) had repaired
IBM13 with a retained move. The two runs also differ in the earlier placement
passes. Earlier experiment records retain their original settings and decisions.

The [eight-sweep spatial retest](SINGLE_TRANSFORMER_EIGHT_20261215.md)
used frozen spatial seed 0. The fresh 21-design mean fell from 1.127568830
to 1.045772259. Every output passed the active checks. IBM10 exceeded one
inactive child limit. On the same starting floors as the prior 34-sweep run,
eight sweeps tested 87.12% fewer targets and retained 77.31% of the gain.

The [earlier single spatial transformer retest](SINGLE_TRANSFORMER_SCHEDULED_20261215.md)
used the frozen spatial seed 0 for ranking and 34 additional offline sweeps.
The 21-design mean decreased from 1.127808684 to 1.021153109. Against the
previous 34-sweep result, five improved, four regressed and twelve tied.
The CSV records the five final exceptions to inactive child and parent limits.

- [Refinement work and seed recovery](#refinement-work-and-seed-recovery)
- [Independent refinement evaluation](#independent-refinement-evaluation)
- [Routing and exchange refinement](#routing-and-exchange-refinement)
- [Soft-margin transformer refinement](#soft-margin-transformer-refinement)
- [GPU consensus](#gpu-consensus)
- [Spatial transformer training](#spatial-transformer-training)
- [Frozen spatial attention replay](#spatial-attention-replay)
- [Reinforcement learning and iterative repair](#reinforcement-fine-tuning-of-the-hierarchy-graph-transformer)
- [Encoder representation, supervised ranking and reproduction](#disjoint-hierarchy-encoder-experiment)

## Refinement work and seed recovery

The [efficiency trial](../ml_data/hierarchy_efficiency/20261215/) uses the
previous full round's five IBM validation floors. All five are reused and
excluded from the 12 training names. No synthetic test designs supplied
feedback. The ordinary 17-design sweep includes the training designs.

### Source and destination learning

The offline unit transformer pools the original spatial logit, macro features
and proposed displacement, position and pressure for each complete relocation.
It attends over destinations for the same source. Exact individual gains supply
a binary source label and the best eligible destination for positive sources.
Sources with no eligible actions have no loss. A positive source with multiple
choices can add one weighted displacement shared by all members. Original
choices and swaps stay in the pool. The exact admission and retention checks
still decide the output.

Both seeds used 8,530 scored sources, including 1,957 positive sources, with
960 updates per arm. Each paired control zeros the inputs in training and
inference. A one-sweep screen required each policy to reduce mean exact proxy
by more than 1e-6 against both its parent and its control. All 30 placements
passed independent scalar, geometry and contract audits.

| Spatial seed | Parent | Zero-input control | Unit policy | Added targets |
|---|---:|---:|---:|---:|
| 0 | 1.200031 | 1.201229 | 1.205516 | 241 |
| 1 | 1.203777 | 1.195420 | 1.200197 | 353 |

Neither seed beat its control. Training stops at the screen and the original
production ranker stays selected. The screen tests the combined change to
ranking and destinations. It does not isolate either contribution.

### Paired work limits

`run_margin_refinement.py --single 0` runs one frozen spatial ranker.
The current schedule has eight guided sweeps. `--adaptive` reduces optional
offset scales after two consecutive retained improvements of at most 0.1%
each. A larger gain restores full expansion. Each sweep keeps every source,
original move and boundary probe. The longer schedules below are historical.

All arms use the same five starting placements at mean 1.231695. The
consensus and zero-logit rows come from the archived full round. The new
arms used 24 guided sweeps and ten routing or exchange sweeps per floor.
The 20 new intermediate and final placements passed independent scalar,
float32 geometry, fixed, bridge, rigid-bundle and complete contract audits.

| Ordering and expansion | Mean proxy | Gain from mean | Targets tested |
|---|---:|---:|---:|
| Three-model average | 1.125465 | 8.62% | 7,249,554 |
| Zero logits | 1.125478 | 8.62% | 7,324,050 |
| Spatial seed 0 | **1.122606** | **8.86%** | 7,211,147 |
| Spatial seed 0 with adaptive expansion | 1.126487 | 8.54% | 5,382,903 |

The single model won four pairs against the average and lost IBM01.
Adaptive expansion thinned 63 sweeps and cut trials by 25.35% against that
single model. Four final proxies were worse. Keep it optional. The comparison
measures search work under contention and supplies no wall-time or hardware
utilization claim. The 10% mean target remains unmet.

`run_late_budget_trial.py` previously replayed the internal floorplanner and void
relocation. It now replays only void relocation. Each replay gets a new scorer
and the same live contract. Deadlines are disabled for the 96 versus 48
comparison. Intermediate scores are diagnostic. Only the complete pipeline
can produce a validated placement.

Across 17 paired inputs, reducing the internal cap saved 54 of 460 scores
and lost a 0.000385 gain on IBM10. Reducing void relocation saved 671 of
1,343 scores and increased proxy on IBM01, IBM03, IBM07, IBM12, IBM15 and
IBM18. The remaining pairs were coordinate-identical. Six designs had intermediate hard or hierarchy
failures in both arms, so these probes cannot certify final legality. The
void relocation limit remains 96. Later work removed the internal floorplanner
and the second consolidation pass. The [post-swap schedule](ARCHITECTURE.md#9-post-swap-polish)
now gives micro-shifts and strong soft repair independent time guards.

### Production recovery

Adjacent transfer records the caller's score separately and starts its gain
measurement from freshly scored coordinates. Phase counts now contribute to
the pass total. IBM09 went from 1.284691 to 1.278152 on the original failing
path. Its incoming 1.181451 belonged to a different state. The shared restore
cache remains open.

An invalid checkpoint can no longer block a valid replacement by having a
lower proxy. When an invalid final input has no improving admissible repair,
the selected seed must pass bounds, fixed coordinates, both overlap checks and
the current complete hierarchy contract. A rollback receives no model credit.
An invalid seed still raises.

If the incoming leaf edge stretch is already out of bounds, final admission
first computes that term from the same hard centroids, edge weights and
canvas diagonal. A violation rejects the trial immediately. All other moves
still require the complete contract. This saves repeated island and neighbor
calculations while preserving proposal order, ties and exact quotas.

The [paired admission replay](../ml_data/hierarchy_efficiency/20261215/edge.json)
matched all 17 reference outputs, including score, coordinates, admission and
rejection counts and retained indices across 93,610 candidates. Only IBM13 and
IBM17 triggered the early check. In the reference experiment under contention
these floors needed the selected seed after all 6,098 and 9,591 proposals
failed. Their recovery scores were 1.444474 and 1.750613. Their final-stage
replays with early rejection took 4.10 and 7.68 seconds. CPU contention and
different measurement paths preclude a controlled speedup estimate.
Separate ordinary final runs retained legal repairs at 1.130840 and 1.465943,
matching the previous round's coordinates exactly.

## Independent refinement evaluation

On five newly generated designs, the frozen search improved every layout.
Mean proxy fell **7.21% with consensus** and **7.26% with zero logits**.
Consensus won two pairs. Its mean proxy was 0.051% higher than the
control, with 10,913,463 trials versus 11,000,225. This small sample gives
no evidence that learned ordering improves the search. The control retained
the lower mean when omitting each design in turn. Excluding the corrected
fixed-macro baseline gives reductions of 7.27% and 7.29%, respectively.

| Layout | Baseline | Consensus | Zero logits |
| --- | ---: | ---: | ---: |
| Wide | 0.995785 | 0.905665 | 0.907260 |
| Fixed, restored | 1.170397 | 1.090173 | 1.088109 |
| SRAM | 4.110569 | 3.897135 | 3.894517 |
| Dense | 1.317014 | 1.211251 | 1.209661 |
| Sparse | 0.830693 | 0.712794 | 0.713523 |
| Mean | 1.684892 | 1.563404 | 1.562614 |

The [paired summary](../ml_data/hierarchy_margins/20261215/holdout/summary.json)
uses the reduction in arithmetic mean proxy. Separate scalar scoring
verified the five baselines and both arms after 24 and 34 sweeps.
All 25 states passed both overlap conventions, fixed and bridge checks,
rigid group checks, original active contracts and generated hierarchy truth
checks. The [audit package](../ml_data/hierarchy_margins/20261215/holdout/results.zip)
includes the coordinates, per-design records and frozen protocol.

The 8.85% IBM improvement is a validation result. IBM01, IBM06, IBM10,
IBM14 and IBM18 influenced ensemble selection and search settings. All
five were excluded from weight updates. The 12 other IBM designs supplied
49,130 eligible training labels, including 5,079 positive moves. Both
training orders used the same split. The production checkpoint's original
supervised fit and continuation used those same 12 names. Its earlier 46
reinforcement learning episodes used only IBM02 and IBM07.

The [lineage audit](../ml_data/hierarchy_margins/20261215/holdout/lineage.json)
checked the saved weights, optimizer step counts, training label provenance,
the earlier production checkpoints and 20 IBM refinement manifests.
The [code-review-graph queries](../ml_data/hierarchy_margins/20261215/holdout/code_review_graph.json)
trace the fitting and inference calls on a byte-checked snapshot. The
training manifest hashes labels for both splits. Only training samples
enter class weighting and optimizer updates. At replay the label files
are checked by hash. Prediction uses the current placement and netlist.

Before generating new designs, the [protocol](../ml_data/hierarchy_margins/20261215/holdout/protocol.json)
fixed the checkpoints, search code, first five synthetic suite configurations
and new seeds 67190210–67190214. All 22 raw netlist hashes were distinct.
These are new instances of familiar synthetic families. They are now opened
retests. No fitting or retuning used their scores.

Each arm starts at the same production placement, including the production
transformer's final pass. Both run 24 guided sweeps and ten routing and
exchange sweeps. The control sets the three-model mean logit to zero, keeps
the margin penalty and breaks ties in stable candidate order. Different
trajectories can test different numbers of moves. This isolates the value
of learned ordering during refinement. It does not measure the contribution
of the initial production transformer.

The original fixed-macro capture passed evaluator tolerance but failed
the stricter equality check in both arms. Four fixed centers drifted by
up to 0.0005002 units. We kept that capture, restored only the original
fixed centers for both arms and verified legality, hierarchy and proxy
before refinement. The [correction record](../ml_data/hierarchy_margins/20261215/holdout/blind_syn02_fixed/restored/correction.json)
binds the two placements. The production path remains unchanged.

The margin CLI rejects training names, marks the five IBM validation names
as `reused_validation` and labels other inputs `unverified`. Naming alone
cannot exclude aliases or prior tuning. Use `--zero-logits` in both stages
for the control. The original experiment used the frozen runner with a
zero-valued prediction function. The new switch skips model inference in
that arm. The default reproduced IBM01's first sweep score and 17,166
trials exactly. All 66 focused checks passed in both Python environments.

## Routing and exchange refinement

The December 15 offline continuation tested a further five to ten percentage
points of improvement over the previous 7.85% on the same five IBM retests.
Mean exact proxy fell another **1.09%** from 1.1347070 to **1.1223435**.
Relative to the original 1.2313730 mean this gives **8.85%**, up 1.00
percentage point. The additional target remains unmet.

| Design | Previous proxy | After routing | Final proxy | Total reduction vs production |
| --- | ---: | ---: | ---: | ---: |
| IBM01 | 0.870527 | 0.861722 | 0.858740 | 10.74% |
| IBM06 | 1.127955 | 1.120797 | 1.118680 | 7.91% |
| IBM10 | 1.066053 | 1.051810 | 1.046334 | 12.38% |
| IBM14 | 1.204312 | 1.201253 | 1.198864 | 6.43% |
| IBM18 | 1.404689 | 1.392003 | 1.389100 | 7.67% |
| Mean | 1.134707 | 1.125517 | 1.122343 | 8.85% |

The [paired summary](../ml_data/hierarchy_margins/20261215/summary.json)
binds each input to the verified 24-sweep output and original hierarchy
capture. The [placements and per-design audits](../ml_data/hierarchy_margins/20261215/placements.zip)
include float32 macro centers. Separate scalar PLCs verified the five
intermediate and five final outputs, both overlap checks, fixed and bridge
positions, rigid offsets and complete original contracts. No ownership
changed. Some metrics worsened within their limits. IBM18 edge stretch rose
by 0.013254. Eleven macros increased their distance outside their original
region by more than five routing cells from the 24-sweep result. The largest
increase was 6.69 cells. The largest cumulative increase from production
remains about 13 cells.

The initial experiment with global targets alone left IBM10 unchanged and
allowed excursions over 20 extra cells. The retained experiment uses a
stronger quadratic penalty of 1e-4 on new distance beyond the larger of six
cells or the macro's existing excess. Both are soft guides. Complete
nonoverlapping groups with members in different encoder partitions can
translate together without changing membership. All members must be
eligible and the entire group keeps a common offset at API precision.
Directly hard-linked free softs and bridge members block these translations.
No cross-partition swap is admitted.

The GPU computes directed path costs between routing cells with horizontal
and vertical prefix sums. Per-macro incident driver and sink counts weight
these costs. The proposal estimate uses a star for multi-pin nets, stationary
remote pin offsets and a center estimate for density and blockage. The top
64 destinations per macro supply extra targets. Trial scoring uses actual
routing and footprints. The original three frozen models prioritize sources
within the soft and hard passes. Four relocation sweeps precede six more
sweeps alternating two exchange passes with four finer relocation passes.
An exchange source can score every available singleton of the same type in
its own partition. Only fresh full-score gains passing the original gates
can be retained.

The ten additional sweeps tested **3,062,187** incremental candidates.
Sweep times sum to 449 seconds under concurrent execution, excluding setup
and independent audits. This is extra offline work. It gives no evidence of
a placement speedup or generalization to new designs. The one-command
IBM06 replay matched the two-stage result byte for byte. All 64 focused
tests passed under both interpreters.

The routing and exchange continuation has been removed from the runner.
The archived measurements above retain the original schedule.

## Soft-margin transformer refinement

The 2026-12-14 offline trial targeted a 10% reduction from the mean exact
proxy of five validated December 11 production placements. These are reused
IBM validation designs. The [paired results](../ml_data/hierarchy_margins/20261214/summary.json)
show a **7.85%** reduction in mean proxy. IBM10 cleared the 10% target.
The aggregate target of 1.1082357165 remains unmet.

| Design | Production | Fenced, 16 sweeps | Guided, 16 sweeps | Guided, 24 sweeps | Final gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| IBM01 | 0.962077 | 0.907362 | 0.875388 | 0.870527 | 9.52% |
| IBM06 | 1.214767 | 1.169262 | 1.136688 | 1.127955 | 7.15% |
| IBM10 | 1.194169 | 1.105169 | 1.079631 | 1.066053 | 10.73% |
| IBM14 | 1.281305 | 1.228660 | 1.208082 | 1.204312 | 6.01% |
| IBM18 | 1.504547 | 1.418952 | 1.407863 | 1.404689 | 6.64% |
| Mean | 1.231373 | 1.165881 | 1.141531 | 1.134707 | 7.85% |

The identical 16-sweep schedule improved the production mean by 5.32%
with the original margins enforced on targets and 7.30% with soft guidance.
The number of eligible trials changes with the margins and evolving floor.
All arms use the same three frozen rankers. The comparison measures the
search policy, with no estimate of the independent contribution of learned
ordering. The extra work is substantial. The 24 sweeps tested 4,173,377
incremental targets across five designs. Concurrent runs summed to about
1,550 seconds of sweep time under contention, excluding startup, loading and
independent audits. No production time-budget claim follows.

Each sweep rebuilds the routing field and ranks proposals on the GPU.
The model still sees the original region features. The first occurrence
of a unit or swap in the stable ordering sets its search priority. A logit
penalty of 0.1 per cell outside the region discourages excursions. Local
expansion adds axial, diagonal and near-boundary targets. Incremental scoring
uses current routing, density and wirelength. Each complete unit can change
once per sweep. For each trial, the sum of positive horizontal and vertical
excesses in grid cells across the move gives the distance. Increased squared
distance costs 1e-5 per squared cell. Four additional disk sweeps bring the
mean to 1.138574. The final four reduce the distance cost to 1e-6. The
original unpenalized proxy decides retention.

Movable unowned macros are independent singletons. Directly hard-linked
unowned softs, fixed macros and bridges remain protected. Nonoverlapping
evidence groups of up to 32 movable members can translate rigidly within
one ownership partition. Overlapping or mixed-partition groups stay frozen.
No ownership, hierarchy edge or numeric contract limit changes. Soft
patches prioritize low additional distance from the owner per projected
gain. Hard patches favor low displacement per gain. Rejected patches split
in half with at most 15 attempts per class. Complete contract checks and
fresh exact gains over 1e-6 govern each accepted patch.

The first pilot exposed float32 corner contacts that fail center-distance
overlap counting. Each stage now separates those contacts by moving eligible
hard centers to the next representable value beyond contact. It rechecks
both overlap conventions, legality, the original contracts and exact gain,
restoring the stage input on failure. The original 16-sweep outputs were
processed with this same finalizer before further search. An
[independent audit](../ml_data/hierarchy_margins/20261214/audit.py) checked
20 saved outputs across the four columns of experimental results (fenced,
guided, disk and lighter penalty) using a separate scalar PLC, fixed and
bridge coordinates, rigid translations and complete contracts.
All passed. The [final placements and audits](../ml_data/hierarchy_margins/20261214/placements.zip)
contain float32 center coordinates for each design. A single invocation of
the consolidated runner reproduced the staged IBM01 coordinates byte for
byte. Sixty focused tests passed in each Python environment.
Twenty macros ended more than five **additional** cells beyond
their starting excess. The largest increase was 12.995 cells on IBM10.
The aggregate checks do not imply every individual macro stayed nearby.

Run the current eight guided sweeps from the repository root. Use
`--rounds` for a shorter prefix or `--fence` for the fenced control.
Choose a separate output directory for each run.

```bash
rtk proxy dreamplace_build/dpenv/bin/python test/diagnostic/run_margin_refinement.py \
  --single 0 --inputs ml_data/full_round/20261211/integrated_ibm \
  --trial ml_data/hierarchy_spatial/20261214/scratch --out ml_data/new_margin_replay \
  ibm01 ibm06 ibm10 ibm14 ibm18
```

## GPU consensus

On 2026-12-14 the best offline result came from averaging three logits with
equal weights. The members are the two spatial models and hierarchy control
0 from the scratch trial below. Both learned gates beat their constant-weight
controls but missed the strongest fixed rule. Keep the learned gates archived.
Production uses its original single checkpoint.

| Method | Mean exact proxy on the five reused validation designs |
| --- | ---: |
| Production ranker | 1.2288026199 |
| Spatial 0 / 1 | 1.2286776350 / 1.2287066344 |
| Hierarchy control 0 | 1.2288485529 |
| Two spatial logits averaged or interleaved | 1.2286566348 |
| Two spatial ranks averaged | 1.2286594399 |
| **Three logits averaged** | **1.2286442293** |
| Constant blend 0 / 1 | 1.2288485529 / 1.2288485529 |
| Candidate-dependent blend 0 / 1 | 1.2286659436 / 1.2287509124 |

The third member improved IBM01 relative to the two-model mean. The other
four retained scores tied. Ranking uses one stable list and the first 16
eligible scores per method and design. Interleaving takes the first occurrence
in alternating prediction lists before filtering. The 60 replay outputs all
passed fresh scalar scoring, legality, float32 hard-box and hierarchy audits.
The winner was selected on these reused designs. Its generalization is unknown.

Training uses two complementary six-design halves of the original 12 training
designs. For each half, three temporary models train for 80 epochs from
scratch and predict the other half. The consensus network learns exclusively
from these out-of-fold logits. No validation design contributes to fitting.
The 17 inputs are three logits, their mean, three absolute pair differences,
pooled source and target density-plus-congestion values, absolute movement
and target coordinates, and the four original candidate attributes. A
16-unit ReLU layer and three-way softmax yield one convex blend per move.
Constant controls feed the same network zeros while retaining the actual
expert scores to blend. The two training orders use the same binary labels,
class weights, Adam learning rate 0.003 and 240 updates apiece. Each learned
seed must beat its constant control and the best fixed rule by more than
1e-6 mean proxy for selection. The gate never sees exact labels at inference.

To reproduce, use the existing scratch checkpoints and choose fresh outputs.
The final command times both the equal blend and learned gate 0.

```bash
rtk uv run --frozen python test/diagnostic/fit_consensus_folds.py --out ml_data/new_folds
rtk uv run --frozen python test/diagnostic/train_hierarchy_consensus.py \
    --folds ml_data/new_folds --trial ml_data/hierarchy_spatial/20261214/scratch --out ml_data/new_gates
rtk uv run --frozen python test/diagnostic/run_hierarchy_consensus.py \
    --trial ml_data/hierarchy_spatial/20261214/scratch --gates ml_data/new_gates --out ml_data/new_replay
rtk uv run --frozen python test/diagnostic/benchmark_hierarchy_consensus.py \
    --trial ml_data/hierarchy_spatial/20261214/scratch --gates ml_data/new_gates --out ml_data/new_pipeline.json
```

The [training record](../ml_data/hierarchy_consensus/20261214/gates/manifest.json)
identifies all three expert hashes and the design-disjoint predictions.
[Rankings and votes](../ml_data/hierarchy_consensus/20261214/replay/rankings.json)
include individual logits and weights on each admitted learned shortlist.
See the [verified selection](../ml_data/hierarchy_consensus/20261214/replay/results.json).

### Consensus timing

For the three-model average on an RTX 4050 Laptop GPU, median warm ranking
including a stable sort and return of the order took 138.47 ms on one CPU
thread, 98.96 ms on GPU serially and 76.46 ms with the spatial pair batched.
CPU feature preparation took a separate 164.78 ms median and staging took
4.98 ms. Peak tracked GPU tensor allocation was 479.4 MiB. Each floor shared
one set of physical neighbor IDs, shared-net flags and attention buckets.

The [matched pipeline benchmark](../ml_data/hierarchy_consensus/20261214/process_pipeline.json)
starts with five packed snapshots, then rebuilds spatial features, transfers
tensors, predicts, sorts, checks admission and freshly scores 16 candidates
per floor on private CPU scorers. Input parsing, initial proposal construction,
worker startup and separate final scalar audits are outside the timing window.
After one warm-up per method, each schedule ran three times. All selected
indices and fresh scores matched exactly across schedules and agreed with
the replay shortlists and archived gains within 1e-6.

| Five-floor median | Serial | Overlapped | Wall time reduction |
| --- | ---: | ---: | ---: |
| Three-model average | 4.114 s | 2.986 s | 27.4% |
| Learned gate 0 | 4.065 s | 2.971 s | 26.9% |

The [initial thread workers](../ml_data/hierarchy_consensus/20261214/pipeline.json)
gave 4.003 s serial and 4.018 s overlapped for the average. The retained
benchmark uses a spawned preparation process, a GPU coordinator and a spawned
CPU scoring process. Average CPU consumption across these processes rose from
1.04 to 1.38 cores for the equal blend. Device-wide GPU utilization sampled
with `nvidia-smi` at 250 ms intervals averaged 11.7% and 14.6% over the two
schedules (49 and 34 samples). These short samples include unrelated device
activity. The result measures throughput across independent floors. It cannot
establish single-floor latency or a full placement speedup.

### Consensus placement integration

The integration diagnostic starts the regular placer with ordinary time
guards, CPU DREAMPlace and a fresh seed cache per design. It replaces the
final ranking call inside each isolated worker with the three-model GPU
average. The trace's checkpoint field identifies the scratch manifest.
Each summary records the individual checkpoint hashes, training names and
production reference hash. No new fitting or ownership changes are involved.

Use the pinned DREAMPlace interpreter from the repository root and fresh
output directories. The two timing commands each include worker startup,
checkpoint verification, placement, evaluator scoring and output capture.
They schedule entire designs independently, unlike the packed replay's
separate preparation and scoring processes.

```bash
rtk proxy dreamplace_build/dpenv/bin/python test/diagnostic/run_dreamplace_cuda_comparison.py \
  --normal --gpu 0 --capture-final --out ml_data/new_parent ibm10 ibm01
rtk proxy dreamplace_build/dpenv/bin/python test/diagnostic/run_consensus_placement.py \
  --workers 1 --trial ml_data/hierarchy_spatial/20261214/scratch --out ml_data/new_serial ibm10 ibm01
rtk proxy dreamplace_build/dpenv/bin/python test/diagnostic/run_consensus_placement.py \
  --workers 2 --trial ml_data/hierarchy_spatial/20261214/scratch --out ml_data/new_parallel ibm10 ibm01
rtk proxy dreamplace_build/dpenv/bin/python test/diagnostic/replay_consensus_placement.py \
  --inputs ml_data/full_round/20261211/integrated_ibm --trial ml_data/hierarchy_spatial/20261214/scratch \
  --out ml_data/new_pairs
```

The paired replay checks the production checkpoint and retained destinations
before undoing the recorded move. It synchronizes the location graph, rebuilds
the candidates, verifies the incoming proxy and score counts and runs the
same exact-gated transaction. An independent scalar PLC checks both outputs.
Use `--inputs ml_data/new_parent` to replay only the fresh production pair.

#### Fresh placement results

All six placements passed the unmodified evaluator with zero overlaps and
passed the active hierarchy audits. The incoming float32 coordinates matched
across production, both worker schedules and the December 11 captures. Both
schedules returned identical final coordinates. Each method scored 16 moves
per design.

| Design | Production proxy | Three-model proxy | Production final pass | Serial three-model final pass |
| --- | ---: | ---: | ---: | ---: |
| IBM10 | 1.1941688470 | 1.1933574341 | 4.64 s | 5.69 s |
| IBM01 | 0.9620773704 | 0.9616640707 | 1.53 s | 1.80 s |

The [single-worker run](../ml_data/hierarchy_consensus/20261214/integration/serial/summary.json)
took 170.21 s for both designs. The [two-worker run](../ml_data/hierarchy_consensus/20261214/integration/parallel/summary.json)
took 130.59 s, a 23.3% reduction in wall time. Each schedule ran once on the
RTX 4050 Laptop GPU. This compares concurrent and serial execution of the same
ensemble. Its final pass took longer than the production ranker's on both
designs. Ordinary guards changed the amount of work earlier in the flow.

Device-wide [samples](../ml_data/hierarchy_consensus/20261214/integration/utilization.csv)
at 500 ms intervals averaged 0.48% GPU activity during the sampled serial
interval (312 samples, initial startup omitted) and 0.70% during the parallel
interval (261 samples). Both peaked at 659 MiB. Sampling can miss short GPU
bursts. The pinned PyTorch 2.4.1 runtime warned that vectorized efficient
attention uses a slower fallback. There is no evidence of sustained GPU load.

#### Paired placement replay

The [paired audit](../ml_data/hierarchy_consensus/20261214/integration/audit.json)
covers the original December 11 IBM suite. These post-tile inputs differ from
the November snapshots used for voting experiments. The 12 training designs
and five reused validation designs supply no new holdout evidence.

| Retest | Production mean | Three-model mean | Better / equal / worse |
| --- | ---: | ---: | ---: |
| Five validation designs | 1.2313730183 | 1.2311210603 | 3 / 2 / 0 |
| All 17 IBM designs | 1.2035622003 | 1.2034869747 | 6 / 5 / 6 |

Consensus improved IBM01, 03, 07, 10, 14 and 17. IBM02, 04, 09, 11, 12 and
16 regressed. The largest loss was 0.0011076 on IBM04. All five ties matched
coordinates exactly. Across 93,966 proposals, both methods evaluated 263
admitted candidates. Each had 16 slots per design, with only seven admissible
moves on IBM13. Both repaired that incoming hierarchy violation with the same
move. Consensus retained 16 moves and made 314 full exact calls including
baseline, verification and restoration. All 34 outputs passed independent
scalar, fixed, hard-box, bounds and complete hierarchy checks. The
[per-design records](../ml_data/hierarchy_consensus/20261214/integration/replay/pairs/pairs.jsonl)
include the input hashes and retained coordinates.

The 55 focused tests passed under both the pinned and project interpreters.
Keep the ensemble offline given the individual regressions, longer final
pass and limited timing sample. Production continues to use the original
single checkpoint.

## Spatial transformer training

The offline trial trains a two-block hierarchy transformer from scratch with
and without an additional spatial cross-attention block. Both use width 32
and two heads. The 25,551-parameter spatial model and 21,253-parameter
control start with identical shared tensors. The spatial block has its own
normalization, query, key, value and output projections. Its bias-free output
projection starts at zero, so both models initially give identical scores.

Each member queries 16 stationary neighbors per endpoint using the rectangle
search below. Both endpoints share the same projections. Each head learns
weights for 20 pair features. These comprise signed x/y offset, log-scaled
positive clearance and projected overlap on each axis, shared partition,
shared net, and sine and cosine of offsets at 1, 4 and 16 cycles per axis.
Incidence includes high-fanout nets and repeated pins. Every member of a
complete move is excluded from both lists. The learned difference in context
enters the existing move head before member pooling. Only the frozen prototype
uses a fixed proximity bias.

Run both commands with fresh output directories. A trial uses its own
`spatial-trial-v1` checkpoints. The production loader rejects this format.

```bash
rtk uv run --frozen python test/diagnostic/train_hierarchy_spatial.py \
    --out ml_data/hierarchy_spatial/new_fit
rtk uv run --frozen python test/diagnostic/run_hierarchy_spatial.py \
    --trial ml_data/hierarchy_spatial/new_fit --out ml_data/hierarchy_spatial/new_replay
```

Append `--candidate 7230 ibm10` to the replay command for a single candidate.
Only the complete five-design replay applies the selection rule. Each seed's
default report explains its highest-ranked eligible spatial move. The masked
arm removes each member's unconnected neighbors at both endpoints, leaving
the encoder, candidate list, heat field and remaining keys unchanged. No slots
are refilled. Ranks are one-based among eligible candidates. The signed
`unconnected_logit_delta` subtracts the masked logit from the full logit.
Positive `gain_from_unconnected` means access to these neighbors lowered
mean exact proxy. This intervention measures the direct spatial path. The
encoder and heat field can still carry indirect information.

The immutable November 26 labels supply 49,130 eligible training moves,
including 5,079 gains above 1e-6. The production checkpoint supplies the
12 training names and a separate reference score. Neither fresh model uses
its weights. Training uses deterministic CUDA, initialization seed 0, fixed
training-order permutations 0 and 1, class-weighted binary cross entropy
and fresh Adam at 0.003. Each arm uses 80 epochs of 12 updates. CPU replay
compares the parent and both seeds of each arm on IBM01/06/10/14/18, a
reused validation fold. Ranking uses the same first 16 admitted exact labels
per model and design. Each retained output receives independent scalar,
fixed-position, complete contract and float32 hard-box checks. Both spatial
seeds must beat the parent and their corresponding control by more than 1e-6
mean proxy for offline selection. The masked arm measures sensitivity only.

### Scratch trial results (2026-12-14)

Both seeds passed. The lower mean selects **spatial seed 0 for offline use**.
All four fits completed 960 updates apiece. All 35 outputs passed scalar,
legality, fixed-position and hierarchy checks with zero hard overlaps. The
production reference ranked the same proposals once for both comparisons.

| Mean exact proxy on five reused designs | Order 0 | Order 1 |
| --- | ---: | ---: |
| Production reference | 1.2288026199 | 1.2288026199 |
| Fresh hierarchy control | 1.2288485529 | 1.2288413147 |
| Spatial transformer | **1.2286776350** | 1.2287066344 |
| Spatial with unconnected pairs masked | 1.2287255157 | **1.2287001812** |

Access to unconnected neighbors improved seed 0 by 0.0000478807 and worsened
seed 1 by 0.0000064531. Masking replaced 51/80 and 45/80 admitted candidate
slots respectively. On IBM10 the move of `a38808` at candidate 8522 ranked
second with full context and 22nd when masked for seed 0. Seed 1 ranked it
50th with full context and second when masked. Only the top 16 are scored.
The effect on which moves get scored is clear. The proxy benefit of this
particular input did not repeat across seeds. This comparison also leaves
the model's training exposure to unconnected neighbors intact.

Local files under `ml_data/hierarchy_spatial/20261214/` include the
[training manifest](../ml_data/hierarchy_spatial/20261214/scratch/manifest.json),
[replay scores and selection](../ml_data/hierarchy_spatial/20261214/scratch_replay/results.json)
and [candidate 8522 explanations](../ml_data/hierarchy_spatial/20261214/ibm10_candidate_8522.json).
The selected model is `scratch/spatial_0.pt` with SHA-256
`da2e14fa8f3ffadd195f766150f52cfb7eee7b68e6efda0b0c162f0a5a6a1c87`.
The training designs were IBM02/03/04/07/08/09/11/12/13/15/16/17.
The production checkpoint and its schema remain unchanged. No new holdout
or end-to-end runtime conclusion follows from this replay.

## Spatial attention replay

On 2026-12-14 the frozen spatial variant lost to the production ranker on
three of five reused validation designs. **Keep the production ranker.**
The offline diagnostic can still identify which nearby macros affect a
proposed move's spatial score.

```bash
rtk uv run --frozen python test/diagnostic/run_hierarchy_spatial.py \
    --out ml_data/hierarchy_spatial/replay ibm10 ibm01 ibm06 ibm14 ibm18
rtk uv run --frozen python test/diagnostic/run_hierarchy_spatial.py \
    --out ml_data/hierarchy_spatial/example --candidate 7230 ibm10
```

Use a new output directory. The default report explains the first eligible
spatial prediction per design. An explicit candidate is a zero-based index
in the archived proposal list. The runner uses the November 26 IBM captures
and labels, excludes all 12 checkpoint training designs, and verifies the
reconstructed features and retained placements with the existing scalar replay.

For each moved member, `test/diagnostic/hierarchy_spatial.py` finds the 16 nearest
rectangles at each endpoint by Euclidean edge clearance in microns. The search
scans all macros with bounded storage, breaks ties by index and excludes the
entire move, including swap partners. Distances use float64 arithmetic on
archived float32 normalized features. The frozen transformer's last attention
block supplies the query, key, value and output projections. The destination
query adjusts the source encoding for position, region margins and sampled
congestion plus density. Fixed attention biases combine relative Fourier
features at 1, 4 and 16 cycles per axis, size-scaled gaps, projected overlap
and a factor of two in the unnormalized weight for same-partition neighbors.
A zero-value key with zero logit allows weak attention even with a single
neighbor. The move head receives the projected difference between destination
and source contexts. No training, ownership changes or new hierarchy edges occur.

Each design JSON ranks neighbors by absolute `logit_delta`. Positive values
mean the neighbor raised the score. Masking removes every occurrence from
both endpoint lists without refilling or changing the frozen encoder, floor or
heat field. This measures sensitivity of this branch only. Attention averages
over heads and moved members, gaps take the minimum across members, and
`shares_net_with` lists moved members on common nets including high-fanout nets.
For IBM10 candidate 7230, moving `a34925` reduced its gap to `Grp_2599` from
12.29 to 1.42 µm. They share no net or partition. Masking that neighbor reduced
the score by 0.756 logits. Candidate 2121 won on exact proxy in both arms.

| Reused IBM snapshots | Mean exact proxy | Improved vs input | Legal and contract passing |
| --- | ---: | ---: | ---: |
| Frozen production ranker | 1.2288026199 | 5/5 | 5/5 |
| Spatial attention | 1.2289079211 | 3/5 | 5/5 |

Both arms used the same ordered proposals, eligibility labels and 16 admitted
exact labels per design. Fresh scalar scoring confirmed all ten outputs with
zero overlaps. IBM10 and IBM18 tied. Spatial ranking missed improvements on
IBM01 and IBM06 and retained a smaller gain on IBM14. The earlier version
without a zero-value key averaged 1.2289210573. The second replay followed
the single-neighbor correction on the same designs. Neither run tests a
newly trained branch or end-to-end speed. Local artifacts under
`ml_data/hierarchy_spatial/20261214/with_null/` include per-design explanations,
`proxy_results.json` and `results.json` with selected indices, source and label
hashes, training names and checkpoint SHA-256
`99063990532522a03e7bd6bd0b6204c1d56fbc04d1f8751d914bc09b35125ea9`.

## Reinforcement fine-tuning of the hierarchy graph transformer

The selected offline research policies remain the schema-6 atomic transformer
parents. Production uses the separate schema-1 ranker. The frozen-parent pressure heads
pass two-seed quality gates on three reused folds, but fail both seeds on the
reserved synthetic test family and are rejected. All ten reserved designs are
now opened retests. Current measured blockers are candidate
coverage, value calibration, full-rollout credit, necessary ownership changes
and generalization. Two-unit coordination is present: the completed audit of
thirty pressure-head placements finds nineteen retained swaps whose two
same-target single-unit movements are both inadmissible. Larger coordinated
patches and other coordinate paths remain separate questions. The recent repair
record below distinguishes these findings from the original pilot and archived
variants.

This user-requested experiment fine-tunes the existing graph transformer by
trying legal move sequences and receiving exact-proxy feedback. It creates
new placement states instead of training only on frozen candidate labels.
RL still learns statistical patterns; interaction supplies additional experience
and a reward tied to the placement objective.

The implementation stays in `test/diagnostic/hierarchy_rl.py` and
`run_hierarchy_rl.py`. Production imports neither module. The pretrained
[encoder](#disjoint-hierarchy-encoder-experiment) and its 16 macro features retain their
existing meanings. A policy wrapper adds one learned stop logit, giving 21,254
parameters. Hierarchy attention remains disjoint and size-bucketed; the final
categorical policy chooses one action across the floor. Moves commit sequentially
because routing and density can couple different hierarchies.

## Current transfer gate (2026-11-28)

The user reduced `HIER_RL_GLOBAL_TRANSFER_GAIN` from **0.01 to 0.005**.
New offline global, atomic and cross-net runs require an ownership-changing
move to lower the **current whole-floor exact proxy by at least 0.5%**. The
global winner audit uses the same source constant. Bounds, hard legality, fixed
macros, explicit paths, rigid bundles, bridge roles, retained ancestors and
complete hierarchy contracts remain mandatory.

The experiments through 2026-11-27 below ran at **1%**. Their results, feedback admission
labels and checkpoint settings remain historical; they are not relabeled or
promoted by this change. New cross-net checkpoints capture the effective source
settings instead of copying stale parent settings. The initial configuration
change alone included no placement sweep or training; the requested follow-up
is recorded under [0.5% retraining](#05-retraining-and-21-design-sweep-2026-11-28).
All **53 targeted global/atomic/cross-net checks** pass. Transfer tests reject
0.4% gain and accept exactly 0.5% and 0.6%, using the existing legality and
transactional ownership checks.

## Training and reward

This is on-policy episodic REINFORCE, independently adapted from
[reference 37](REFERENCES.md), with a prior-episode moving-average baseline,
entropy regularization, and gradient clipping. The transformer and candidate
head are warm-started from a supervised checkpoint, then all policy weights
are fine-tuned. It is not PPO, a learned critic, or a return-conditioned
Decision Transformer. [Reference 38](REFERENCES.md) supplies research context
for pretrained transformer placement policies with additional interactions;
its algorithm and reported results are not reproduced here.

Each rollout starts from a captured final production placement. At every
decision, the complete existing proposal generator visits the eligible units.
The default action set contains eight proposals ranked by the existing
heuristic and eight sampled uniformly from the remaining full pool, plus stop.
When fewer proposals exist, the set shrinks accordingly. This bounded proposal
mechanism is independent of the policy being trained. It visits the complete
source pool before sampling, including late sources.

Every action must preserve complete eligible units, rigid bundles, ownership,
fixed coordinates, canvas and original region margins, hard legality, and
the saved active/child/parent and island contracts. Invalid actions are masked
before sampling and rechecked before scoring. Stop is always available. The
policy never produces free coordinates. Every new state rebuilds pressure,
features, and candidates; graph topology and contracts stay immutable.

For exact proxy `C`, the immediate reward is `1000 * (C_before - C_after)`.
Legal temporary regressions are allowed inside private training/evaluation
episodes. At stop or the horizon, the best state is restored and a terminal
bonus `1000 * (C_current - C_best)` is added. Undiscounted episode reward then
telescopes to `1000 * (C_initial - C_best)`. A detour can receive credit for a
later improvement, while retained output never spends proxy on extra compactness.

Current policy updates use that complete retained episode return at every
decision, minus the prior-episode moving-average baseline. The original pilot
and 40-episode continuation used returns-to-go with the same scalar baseline.
After best-state restoration, return-to-go at a decision is
`1000 * (C_current - C_best)`, which contains the known state offset
`1000 * (C_current - C_initial)`. Subtracting that offset gives exactly the
complete episode return. This independently applies the action-independent
baseline principle in [reference 40](REFERENCES.md), without adding a critic
or changing the retained-gain objective. A costly detour followed only by a
restore now supplies zero policy credit when the prior baseline is zero;
entropy regularization remains active. The episode loss still sums decisions
before gradient clipping, without length normalization. This correction
removes the measured offset; it does not guarantee a placement-quality gain.

The default horizon is four decisions, with 20 episodes per training design.
The first pilot used three episodes per design.
Gradients are accumulated from recomputed per-state log probabilities and applied
once per episode; weights stay fixed during collection. The baseline is updated
only after the policy update. Trajectories store CPU tensor batches, masks,
chosen actions, rewards, and move coordinates in `experience/*.pt`. This is
online interaction with an evaluator inside an offline diagnostic process,
rather than fixed-dataset offline RL.

The policy reuses one prepared attention layout for an episode's immutable
topology and replaces only dynamic feature/candidate tensors. Per-state gradients
are backpropagated separately, keeping activation memory bounded. A new topology
requires clearing that layout. Settings use the `HIER_RL_*` source constants;
no dependency is added.

The runner accepts `--resume` to continue an existing RL policy, including its
learned stop action. Episode numbers and proposal/action sampling seeds advance
past the saved work. Every completed episode atomically replaces the new run's
`policy.pt` with a schema-2 checkpoint containing policy weights, Adam state,
reward baselines, completed episode counts, the next sampling seed, and the
original supervised-checkpoint hash. New checkpoints also identify the retained
episode advantage formula. Resume checks exclude all historical RL
training designs from held-outs, as well as the supervised pretraining designs.
The frozen evaluation control continues to use the original supervised weights.

The supervised runner's gain-ranking update can fine-tune an existing encoder
before a new RL stage. Its warm-start checkpoint preserves the inherited stop
logit and cumulative pretraining names. A new RL stage starts fresh Adam and
reward baselines after that supervised change; its provenance must distinguish
this from an uninterrupted `--resume` of the earlier optimizer and counters.

The original schema-1 pilot saved only weights and metadata. Continuing that
policy preserves all weights but resets Adam and reward baselines; its saved
round count determines the next episode numbers and seeds. The run manifest
records this limitation. Future schema-2 continuations restore the saved
optimizer and baselines. The final checkpoint is evaluated without selecting
an intermediate model using held-out scores.

## Scoring, validation, and determinism

Exact scoring uses private fresh position-cache transactions. Field rebuilds
also use fresh state; the shared production rollback-cache defect remains open.
Counters separately record baseline, synchronization, selected-candidate, and
restore score calls, field rebuilds, proposals, and gated pool entries. A rollout
uses at most four selected-candidate exact scores, plus its explicitly reported
state-maintenance work. This is a different protocol from the earlier
16-score, single-move replay; their proxy tables are not direct comparisons.

The RL runner requests deterministic Torch algorithms, highest float32 matmul
precision, and a fixed cuBLAS workspace before CUDA initialization
([reference 39](REFERENCES.md)). The transformer can train on CUDA while rewards
use the existing CPU smoothing path in that private process. The initial GPU
scorer attempt stopped before training because CUDA cumulative sum is not
supported under strict deterministic mode. Production backend selection is
unmodified. A fixed-stack CUDA update test repeats bitwise; full-pilot and
cross-platform repeatability are separate questions.

Pretraining names and RL training names must both exclude every held-out design.
The frozen transformer, fine-tuned transformer, and heuristic use the same
proposal strategy, maximum decision budget, and per-design proposal seed during
evaluation. No policy updates occur on held-out rollouts, and parameter equality
is checked afterward. Independent fresh scalar scoring, API legality, fixed
coordinates, and complete contracts validate each retained output; absent a
fresh gain greater than 1e-6, the baseline is saved.

## Running

Use a corrected graph-transformer checkpoint whose pretraining split excludes
the requested held-outs. Output directories must be new.

```bash
rtk uv run python test/diagnostic/run_hierarchy_rl.py \
    --inputs ml_data/hierarchy_gnn/20261126/baseline \
    --checkpoint ml_data/hierarchy_transformer/20261126/replay_geometry/fold_0/models.pt \
    --out ml_data/hierarchy_rl/fresh_pilot \
    --train ibm02 ibm07 --held-out ibm01 ibm10 --device cuda:0

# Continue the existing pilot for 20 additional episodes per training design.
rtk uv run python test/diagnostic/run_hierarchy_rl.py \
    --inputs ml_data/hierarchy_gnn/20261126/baseline \
    --checkpoint ml_data/hierarchy_transformer/20261126/replay_geometry/fold_0/models.pt \
    --resume ml_data/hierarchy_rl/20261126/pilot_cpu_score/policy.pt \
    --out ml_data/hierarchy_rl/fresh_continuation \
    --train ibm02 ibm07 --held-out ibm01 ibm10 --device cuda:0

rtk uv run --with pytest python -m pytest \
    test/verification/test_hierarchy_gnn.py \
    test/verification/test_hierarchy_rl.py \
    test/verification/test_plateau_telemetry.py -q
```

## Current evidence and limits

All **51 checks pass in 27.97 seconds**: 29 encoder checks, 13 RL checks,
and nine telemetry/isolation checks. They cover delayed rewards with a negative
first step, best-state reward conservation, policy-gradient learning on a
two-step synthetic task, masks, frozen roles and units, stale observations,
dynamic feature/layout reuse, pretraining holdouts, CPU rewards under strict
determinism, and two bitwise-identical CUDA policy updates. The three continuation
checks cover legacy weights/stop preservation, historical training leakage and
corrupt weights, and a saved Adam state reproducing the next update bitwise.
Synthetic learning checks do not measure placement quality.

The first real pilot fine-tunes on IBM02/07 and evaluates IBM01/10, which are excluded
from the warm-start checkpoint's pretraining. Its six training episodes take
24 legal moves and observe 16 distinct states, including 14 absent from the
starting captures. Eighteen moves temporarily worsen proxy. All 38 transformer
parameter tensors change, saved experiences conserve the best-state reward,
and source/checkpoint hashes match. Two episodes improve IBM07 by
0.0000230914 each; the others retain their baseline. This sparse reward signal
does not establish a shortage of data as the cause of earlier weak results.

Both transformer policies retain the original IBM01 and IBM10 coordinates,
at mean exact proxy **1.0875245226** with **0/2 improvements**. All four
outputs pass fresh scalar scoring, legality, fixed-coordinate checks, the
complete saved contracts, and zero overlaps. Their greedy action traces also
remain identical on both designs. The matched heuristic improves IBM10 by
**0.0001267404**, reaching mean **1.0874611524** with **1/2 improvements**.
All six method/design outputs pass the full checks, and both policy states
remain unchanged during held-out evaluation. No RL proxy advantage is measured.
The [result record](../ml_data/hierarchy_rl/20261126/results.md) preserves the
protocol, source/input hashes, and artifacts under
`ml_data/hierarchy_rl/20261126/pilot_cpu_score/`. Full IBM/NG45 sweeps and
production promotion remain outside this pilot.

The requested continuation completes **40 additional episodes** on IBM02/07
from that saved policy, using seeds 6–45 and keeping IBM01/10 outside all
training. It makes **152 selected moves** and observes **85 states absent from
the parent experience**. Eleven episodes retain a gain, with best training gains
of **0.0000056036 IBM02 / 0.0000316058 IBM07**. All 39 policy tensors change;
trajectory masks, state reconstruction, topology, and rewards pass checks.
The optimizer and reward baselines reset because the parent schema-1 checkpoint
lacks them. The four-decision evaluation protocol stays fixed.

Both held-out greedy traces and retained coordinate arrays remain identical
to the parent's, at mean native proxy **1.0875245226**, with **0/2 improvements**.
All six method/design outputs pass the final gates and exactly repeat the
parent's result rows and coordinates. Both model states stay unchanged during
evaluation. The heuristic again scores **1.0874611524**, improving IBM10.
Additional training produces new experience without a measured held-out
quality gain. The
[continuation record](../ml_data/hierarchy_rl/20261126/continued_40_results.md)
separates the new work from the first pilot and records checkpoint lineage
under `ml_data/hierarchy_rl/20261126/continued_40/`.

## Training-signal update (2026-11-26)

The requested update corrects policy credit using retained episode return and
adds optional gain-aware supervised ranking. It preserves the latest encoder
weights and learned stop scalar before branching into matched 40-epoch
supervised fits. The [five-design supervised comparison](#transformer-validation)
finds weaker transfer from the ranking loss, so its default source weight stays
zero. Binary fine-tuning is the best transformer branch in that comparison.
The prior transformer and both new branches are independently native-scored.

The subsequent RL branch uses the gain-ranking checkpoint selected in the
experiment script before score inspection. It expands RL training from IBM02/07
to **IBM02/04/07/09**, with two episodes per design, and evaluates **IBM01/06/10**.
All three held-outs are absent from both the 12 supervised training names and
every historical RL training name. This is a new training stage with fresh Adam,
zero reward baselines, and seeds 0–7 after supervised fine-tuning; it is not an
uninterrupted optimizer resume from the earlier 46 episodes. The bridge retains
the parent policy hash and earlier training history. The four-step horizon,
16-entry proposal menu, legal masks, exact rewards, retained-gain threshold,
immutable topology, and complete contract gates remain fixed.

All **eight episodes finish**, selecting **32 legal moves**, with **zero retained
training gains**. Their prior baselines are also zero, so the corrected
reward-based policy advantage is zero throughout this short pilot. Weight
updates come only from the existing entropy term; they do not demonstrate
learning from positive placement rewards. Broader training coverage alone does
not solve the sparse useful-action problem in this run. Candidate expansion,
remaining-step/best-so-far inputs, additional starting states, and independent
training repeats remain separate untested changes.

Source snapshots, checkpoint lineage, unchanged label hashes, both supervised
branches, and the new RL experience are under
`ml_data/hierarchy_training_update/20261126/experiment/`. The reproducible
orchestration and runtime overrides are saved alongside it. All 51 focused
checks pass, including the new gain-ordering checks and invariance to a costly
detour repaid solely by best-state restoration. No production placement hook,
hierarchy ownership change, or relaxed acceptance gate is added.

Both frozen and fine-tuned transformers retain the captured IBM01/06/10
placements, with mean native proxy **1.1304163356**, **0/3 improvements**, and
identical greedy traces on all three designs. The heuristic improves IBM10 by
**0.0001260397**, reaching mean **1.1303743224**, with **1/3 improvements**.
All nine outputs pass fresh native scoring, API legality, fixed-coordinate
checks, complete saved contracts, and zero overlaps/regressions. Evaluation
updates neither policy. The three-design mean and IBM10's proposal seed differ
from the earlier two-design pilot, so their aggregate scores are not paired.

Together with the 45 supervised/reference outputs, all **54 saved placements**
pass the checks. The
[validation record](../ml_data/hierarchy_training_update/20261126/validation.json)
covers checkpoint lineage, unchanged data, masks, trajectory reconstruction,
immutable topology, reward conservation, and final output status. The gain-aware
loss remains experimental; the corrected RL credit calculation is the default,
without a measured RL proxy advantage from this short run. The best transformer
checkpoint from the five-design replay is
`ml_data/hierarchy_training_update/20261126/experiment/binary_control/models.pt`.

## Training methods review (2026-11-27)

This is a literature review and proposed experiment plan, not an implementation
or a new score. The recommendation is to keep the disjoint graph-transformer
encoder, improve the training experience, and test a **masked discrete SAC**
learner with replay and state-action critics. PPO with GAE is the policy-gradient
control; Double DQN is a smaller value-based replay control. The existing
binary-trained checkpoint remains the starting model. Choosing SAC is an
engineering hypothesis about expensive feedback, not a measured model ranking.

### Why an algorithm swap alone is insufficient

Across the three saved RL stages there are **54 episodes, 212 decisions, and
13 positive-return episodes**. The 65,794 eligible supervised labels cover
only 17 captured placement states. They are useful one-step counterfactual
labels, not 65,794 independent trajectories. The latest eight episodes have
identical zero retained return; neither a critic nor a group-relative baseline
creates missing reward contrast by itself. The earlier continuation also finds
no improving move in 15/20 initial IBM02 menus despite improvements existing
in the full proposal pool.

The previous objective experiment improves training retrieval while worsening
held-out retrieval. It therefore supports collecting labels on new states and
checking transfer, rather than treating another loss, more epochs, or a larger
encoder as sufficient. Static candidate accuracy, retained proxy, proposal
coverage, and sequence learning are separate measurements.

### Relevant research and learner choices

| Approach | Relevance here | Required qualification |
| --- | --- | --- |
| Search-guided imitation / dataset aggregation | A quota-limited teacher can label states reached by the current policy and supply useful moves; EfficientPlace combines search and RL, while DAgger addresses policy-induced state shift. [42, 44](REFERENCES.md) | Use the actual exact proxy and legal within-group operators. A search teacher is not an optimal oracle and its evaluation cost counts. |
| Discrete SAC, with SD-SAC as a stability ablation | Replay reuses costly transitions across many updates; categorical actors and action-conditioned critics fit a variable move menu. [45–47](REFERENCES.md) | Masks, target values, stop, entropy scale, and next catalogs need explicit handling. More exploration is not positive reward. |
| PPO with a learned value function and GAE | Reuses each fresh rollout batch for several update epochs and estimates state-dependent advantages. [48, 49](REFERENCES.md) | It does not provide unrestricted reuse of old off-policy experience. Store old log probabilities and the exact sampled menu. |
| Double DQN | A scalar candidate-Q head, replay, and a target network make a smaller off-policy control. [52](REFERENCES.md) | Candidate indices have different meanings in each state; evaluate descriptors and apply next-state legal masks. Check optimistic Q error. |
| IQL / AWAC | Offline value learning and advantage-weighted policy extraction can exploit logged expert and suboptimal transitions. [50, 51](REFERENCES.md) | We first need a diverse transition dataset with successes and valid successors. Static candidate labels alone do not satisfy that requirement. |
| GRPO | Removes a learned critic through group-relative reward comparisons. [56](REFERENCES.md) | Equal-return groups provide no reward contrast. It is a lower-priority response to our all-zero pilot. |

MaskRegulate is particularly relevant because it refines an existing placement
rather than learning to place every macro from scratch [43](REFERENCES.md).
EXPlace's author implementation uses PPO and explicit placement knowledge
[55](REFERENCES.md). These support better state/action formulation; they do not
justify adopting extra regularity or compactness rewards after our contract
already passes.

There is direct 2026 placement work using discrete SAC: DSPLACE combines it
with channel attention on constructive, HPWL-driven grid placement [47](REFERENCES.md).
It ignores standard cells at that stage and uses a different action space and
objective. Its reported wirelength and time gains are not predictions for our
full proxy, hierarchy contract, or transformer. SD-SAC also documents failure
modes of vanilla discrete SAC [46](REFERENCES.md); its game results are not
evidence that an unmodified implementation will be stable here.

DiversePlace, posted **25 November 2026**, is a recent curriculum-PPO preprint
with quality-gated archives [53](REFERENCES.md). Its expanding horizons are
worth studying, but the preprint is not independently validated here. Diversity
can select training starts; retained placement must still minimize exact proxy.
ChiPFormer [38](REFERENCES.md) and chip diffusion [54](REFERENCES.md) are larger
alternatives needing trajectory or synthetic-data pipelines. They are not
drop-in replacements for the present graph encoder with a candidate head.

### Changes to the learning problem before comparing learners

1. **Improve useful-action coverage.** First measure the best gain available
   inside the sampled menu against the full catalog. Stratify by operation,
   partition, and source unit rather than spending most slots on similar moves.
   Preserve full source enumeration and deterministic order before selection.
   Reuse the existing 2–4-unit tile operator for coordinated within-partition
   proposals. A legal patch can express a coordinated move whose individual
   intermediate steps would collide. Every complete explicit bundle still
   moves rigidly; ownership, bridge/fixed roles, and saved margins stay frozen.

2. **Teach successful improvement sequences.** Start with known improving
   training candidates, then collect quota-limited search labels on states the
   current policy actually visits. Train on complete legal perturbations of
   training captures as an easier recovery curriculum, mixed with original
   polished states. Gradually expand sequence difficulty. Recovery from a
   worse training start is not evidence of improvement over the production
   placement; evaluate original starting states separately. Training menus
   and deployment menus must have compatible coverage, and held-out labels
   must never supply teacher actions during fitting.

3. **Expose omitted episode information.** Add current proxy, retained best
   proxy or their gap, and remaining decision/exact-score budget to policy
   and value inputs. Stop must depend on that state. Enrich destination and
   complete incident-net context where current heat/centroid summaries lose
   necessary information. These changes address known observation omissions;
   a few scalar features do not reconstruct every missing physical-net effect.
   Component encoders can remain batched and disjoint, with a floor-level value
   readout after encoding. Physical commits remain sequential because global
   density and routing couple different components.

4. **Create reusable transitions.** Store action descriptors, current and next
   observations/catalogs, legal masks, terminal/horizon flags, running best,
   and proposal/schema versions. Old consecutive logged observations can help
   reconstruct successors, but independent moves scored from one snapshot must
   not be concatenated as a trajectory. Existing one-step labels can pretrain
   immediate proxy-delta prediction or a contextual-bandit control. Do not
   replay old episodes through the current REINFORCE loss as though they were
   freshly on-policy. Replay should cover multiple designs and retain rare
   successes alongside failures; sampling weights and state correlation matter.

### Reward and critic targets

Keep the final objective unchanged. Let `B_t` be the retained best exact proxy
before decision `t`, using the existing gain threshold. A useful critic-target
experiment is `r_t = 1000 * (B_t - B_(t+1))`. With an undiscounted finite horizon,
the sum is exactly `1000 * (B_0 - B_T)`, the current retained-gain objective.
Physical best-state restoration remains, but its bonus must not be added again
to this learning reward. A critic can then predict future retained improvement
on its actual small scale rather than relearning the large restoration offset.
This is an algebraic proposal, not an implemented reward change.

This reward is still sparse. Add immediate exact proxy-delta prediction as an
auxiliary representation target if useful; it supplies labels even for costly
moves, without pretending that a failed episode improved placement. A critic
cannot turn equal terminal outcomes into successful examples. Do not copy an
HPWL-only paper's reward weights or entropy temperature into our score scale.
Measure reward-gradient and entropy-gradient contributions separately.

For PPO, recompute ratios on the **same saved action catalog and mask**, and
use proper terminal values and time-aware value inputs. For SAC/Double DQN,
bootstrap only over legal next actions, with terminal value zero and target
networks. Keep entropy calibration aware of the varying legal-action count.
Any discount below one changes the relative emphasis on early versus delayed
improvements; do not silently replace the finite-horizon objective with that
of a discounted constructive-placement paper.

### Proposed comparison and promotion gates

First compare useful-action coverage and a bounded deterministic search teacher
against the existing frozen heuristic/model with equal exact-work budgets.
Then compare data/curriculum changes with the current learner held fixed.
Only after successful examples exist compare masked discrete SAC, PPO+GAE,
and a value-based replay control on the same training states and feedback
allowance. Keep imitation-only and search-without-learning controls so gains
from better proposals are not attributed to RL. Freezing the encoder initially
versus cautious fine-tuning is a separate transfer ablation.

Use multiple training seeds, family-level splits, and both original and unseen
starting placements. The IBM designs repeatedly used to choose models are
validation data for future decisions; reserve an untouched test family. Report
retained native proxy and complete contracts, menu oracle coverage, successful
episode frequency, Q/value calibration, and train/validation gaps. Count all
teacher/tree expansions, exact calls, field rebuilds, gates, and gradient work.
No learned value or surrogate can replace the fresh final exact-score gate.

The review itself changed no runtime code, model defaults, dependencies, or production
flow. The serial trials below now test individual recommendations; published results use
different objectives, operators, datasets, or compute and establish no local
proxy gain or speedup.

## Serial keep/drop trials (2026-11-27)

The user requested one change per trial. Each starts from the last retained
checkpoint, with an untouched-parent reference and a matched extra-training
control. Keep requires a mean validation exact-proxy reduction greater than
`HIER_RL_TRIAL_MIN_GAIN=1e-6` against **both** references in **both** training-order
seeds `(0, 1)`, plus fresh native scoring, API legality, fixed-coordinate and
complete saved-contract checks. A tie or one-seed regression means drop.
Training loss and recovery from a worsened start cannot establish a retained gain.
The reused IBM01/06/10/14/18 fold is validation, not an untouched test family.

The first trial adds bounded exact-search labels on policy-visited training
states, following dataset aggregation [44](REFERENCES.md). It reconstructs three
distinct noninitial states per IBM02/04/07/09 from the saved eight-episode pilot,
checks their raw float32 state hashes, and labels the unchanged 16-move menu.
Every query is independently legal and contract-passing, with scoring state
restored after counterfactual scoring. Its matched control adds the same number
of menus sampled from the original captures. Both arms keep the graph transformer,
binary objective, proposal rule, 20 additional epochs, source-order permutation,
and original 16-eligible-score validation protocol fixed. This tests data on new
states, not a new RL algorithm or a sequence-planning improvement.

`run_hierarchy_training_trials.py` records input/source hashes, teacher work,
epoch losses, rankings, references and the keep/drop decision. Fitting permits
multiple uniquely identified states per design while keeping all states of a
validation design outside training. Training now always uses the transformer; the former `--encoder` option is
removed. Rejected artifacts remain available for audit;
no failed checkpoint replaces its parent and no trial changes production.
The focused encoder/RL/trial/telemetry suite passes **54 tests in 18.89 seconds**.

The first trial is **dropped**. Twelve new states yield 104 eligible labels,
including 15 improvements across seven states. Mean label-replay validation
proxy is 1.2288981422 / 1.2288615545 for the two teacher fits, versus
1.2288731806 / 1.2288371246 for equal-update controls and 1.2288026199 for
the unchanged parent. Both fits lower training loss but fail the parent/control
proxy gate. No new retained output is promoted or claimed native-verified;
the label-replay screen is sufficient to reject. See
[trial results](../ml_data/hierarchy_training_trials/20261127/teacher/results.json).

The next isolated data trial is a recovery curriculum. It labels three original
menus per training design, chooses legal negative moves spanning smaller and
larger proxy damage, and labels three perturbed states per design. One slot
of each training menu is reserved for an existing proposal that reverses the
perturbation (allowing two float32 ulps in target matching). This changes
training data and training-menu sampling only: deployment still uses the
original menu rule and proposals, with no reserved recovery slot. Both arms
retain original polished training states, the binary objective, 20 epochs,
two matched order seeds, and the original validation starts. Exact recovery
gain is not counted as an improvement over the captured production placement.
All teacher queries, including original menus and unsuccessful recovery searches,
are counted. The source constant `HIER_RL_TRIAL_STATES` bounds starts per design.
The expanded focused suite passes **55 tests in 15.12 seconds**.

The next trial tests **episode context** with the existing REINFORCE learner.
Four features give current proxy, `1000*(current-best)`,
`1000*(initial-best)` and the remaining fraction of the four-decision budget.
They are broadcast to macro nodes, with zero-initialized new input weights
preserving the parent prediction. A zero-initialized context term also makes
stop state-dependent. Attention remains confined to immutable components.
The control retains the original inputs and stop scalar. Each arm receives
four episodes per IBM02/04/07/09 in each of two action-sampling seeds, with
matched design schedules and per-episode menu/action seeds. Both start fresh
Adam from the retained parent. Original bounds, menu size, four-step horizon,
reward, EMA baseline, entropy weight, and all gates stay fixed.

`run_hierarchy_rl_trials.py` evaluates the untouched parent and each trained
arm on original IBM01/06/10/14/18 starts using the same greedy four-step
protocol and fresh native scoring. These means are a separate comparison
from the single-move 16-exact-score ranking trials above. Positive training
episodes and actual work counts are recorded; stop can reduce work within
the common allowance. Full policy, optimizer, baselines and episode counters
are saved after each episode. Keeping context requires the same two-seed,
parent-and-control native proxy gate. Three focused checks cover context
values, prediction preservation, context gradients, state-dependent stop and
inherited stop weights.

The context trial is **dropped for futility after seed zero**. Parent,
equal-training control and context actor all score **1.2289239402** on the
five original starts, with bitwise-identical retained coordinates. Each trained
arm has 16 episodes, 61 decisions and five positive episodes across IBM02/07/09;
this is no longer an entropy-only training run. The context inputs still fail
to change greedy retained output. A failed required seed establishes drop;
two passing seeds are always required to keep. The second seed is skipped
when the first fails and its continued-training control also has no parent gain.
These are bounded pilot decisions, not evidence that more data or a method
could never work. [Native results](../ml_data/hierarchy_training_trials/20261127/context_checked/results.json)
contain 15 newly verified outputs (parent, control and variant).

An initial reference run was stopped **before fitting** after repeated scalar
hard-pair checks dominated runtime. The diagnostic now runs the evaluator's
float32 bounds/fixed checks and checks only overlaps incident to moved hard
macros. Unchanged pairs inherit the fully validated source; reset and final
verification still run the complete scalar validator. This preserves the
original eligibility predicate, including float32 edge rounding. One hundred
random candidate comparisons and touching-edge cases match the full validator;
all four completed reference designs reproduce actions, bitwise coordinates
and native scores. The [comparison record](../ml_data/hierarchy_training_trials/20261127/overlap_replay_validation.json)
records this scope. This fixes diagnostic overhead, without changing production
or the open shared scoring-cache defect. The full five-design protocol is
retained. The expanded suite passes **64 checks in 13.26 seconds**.

### Discrete SAC trial

The next learner is masked, fixed-temperature discrete SAC [45](REFERENCES.md).
The actor inherits the unchanged parent inputs and stop scalar. Two independent
candidate-conditioned critic heads inherit the encoder, start at zero output,
and use frozen target networks with a 0.02 Polyak update. Critic inputs include
the four episode scalars needed to represent best-state retention and the
finite horizon. Stop Q is exactly zero under the following learning reward.

Replay reward is `1000*(best_before-best_after)`, with discount one. It telescopes
to the same retained terminal gain as the existing policy objective; the
physical restoration bonus is not added again. Each record stores current and
next observations/catalogs, masks, raw chosen targets, raw proposal descriptors,
episode context, and an explicit terminal flag. Stop and the four-step horizon
both terminate bootstrapping. The target is
`r + E_pi[min(Q1_target,Q2_target) - 0.001*log(pi)]` only for nonterminal records.
Masked entries are excluded before multiplication, avoiding zero-times-infinity
errors. The actor minimizes the corresponding categorical soft objective.
This is not SD-SAC or an optimal-search teacher.

Uniform replay uses up to four saved transitions per update and one update per
collected decision. Critic Adam uses 0.001; actor Adam remains 0.0001 with norm
clipping one. There is no offline preloading or extra exact-scoring allowance.
The four-design, four-episodes-per-design schedule and validation protocol match
the REINFORCE controls. Existing controls may be reused only with matching parent,
cohort, seeds, schedule, action/horizon limits, proposal/encoder code and training
settings, and complete stored native checks. Reuse is explicit in the manifest.
Gradient work is greater and is recorded separately from expensive exact feedback.
Replay, both critics/targets, optimizers and RNG state are saved; no old trajectory
is treated as on-policy REINFORCE data. CPU/CUDA tests cover masked soft values,
terminal targets, independent critic heads, target updates and retained-reward
conservation. A quality result requires the same native keep/drop gate.

SAC is **dropped by the two-seed gate**, with a promising first seed retained
as an archived candidate. Seed zero scores **1.2288987969**, improving the
parent/control mean **1.2289239402** by **0.0000251433**. The additional gain is
IBM01, 0.0001257164; the other four retained outputs match the parent. Seed
one ties its parent/control at **1.2289239402**, so it does not repeat the gain.
SAC yields six positive episodes in each 16-episode fit (61 / 64 decisions),
versus five in each REINFORCE control (61 / 58 decisions). Higher successful
episode frequency does not establish repeated validation growth. Both actors,
critics and targets remain finite; the five-design outputs pass fresh native
scoring, fixed coordinates, full saved contracts and zero overlaps.
The [SAC record](../ml_data/hierarchy_training_trials/20261127/sac/results.json)
includes the reused seed-zero control, newly trained seed-one control, and
15 newly verified outputs. The first seed's improved policy remains at
`sac/variant_0/policy.pt`; it does not replace the selected parent under this
predeclared gate. These four-step values are not comparable to the separate
single-move 16-exact-score means.

### PPO/GAE control

After deciding SAC, the next individual learner trial is clipped PPO with GAE
[48, 49](REFERENCES.md), starting from whichever parent passed the preceding
gate. It keeps actor inputs, proposal rules, feedback allowance and final gates
fixed. A state-value function averages candidate-conditioned scalar outputs
over the current legal menu, including the known zero stop output. Its encoder
receives the same four episode scalars as the SAC critics; this is a value
approximator, not a candidate selection oracle.

The learner uses retained-best increments, discount one, GAE lambda 0.95,
four update epochs, clip epsilon 0.2, actor Adam 0.0001, value Adam 0.001,
the existing entropy weight 0.001 and gradient norm one. Old log probabilities,
old values, advantages and return targets are saved from the actor that collected
the episode. Every ratio uses its original catalog and mask. Only that fresh
episode supplies PPO updates; historical transitions are archived, never treated
as fresh on-policy data. A terminal horizon or stop has zero bootstrap.
The actor-gradient work per complete four-step episode is similar to the SAC
trial; the critic and target-network work differs and is reported separately.
CPU/CUDA checks cover delayed-gain GAE, terminal boundaries, positive and negative
clipping, fixed catalogs, and actor/value updates. The full focused suite passes
**68 checks in 11.76 seconds** before the real PPO comparison.

PPO/GAE **passes and is kept for offline sequential refinement**. Both sampling
seeds score **1.2289215617** versus **1.2289239402** for their matched REINFORCE
controls and the untouched parent. The repeated mean reduction is
**0.0000023785**. Each seed improves IBM18 by **0.0000118926** over the parent;
the other four outputs are unchanged. Both seeds return bitwise-identical
retained coordinates. This is a small measured gain, not a broad placement
improvement. Training produces six positive episodes / 61 decisions in seed
zero and four / 58 in seed one, so training success frequency alone would not
select the same winner as validation proxy.

The selected [PPO policy](../ml_data/hierarchy_training_trials/20261127/ppo/variant_0/policy.pt)
has SHA-256 `b48ca3b293c2bcb3e367d4d4ecf9a18a0ebd7495eca1e15b2659d9e77898ff8e`.
It adds 16 PPO episodes to the binary-trained parent; independent experimental
branches are not cumulative training of this selected actor. Schema 3 stores
the actor, value weights, optimizers and counters. The trial runner starts a
fresh optimizer/value model for each comparison; it does not implement schema-3
optimizer continuation. The original binary `models.pt` remains the selected
single-move ranker. No production loader, pass or acceptance gate changes.

### Final serial decisions

The data trials use the original **single-move, 16-exact-score** protocol.
Their parent scores **1.2288026199**; equal-training controls score
**1.2288731806 / 1.2288371246** in the two order seeds.

| Data change | Seed 0 | Seed 1 | Decision |
| --- | ---: | ---: | --- |
| Labels on policy visits | 1.2288981422 | 1.2288615545 | Drop |
| Legal recovery curriculum | 1.2289709969 | 1.2289619786 | Drop |

The following separate **four-step RL** protocol has parent and matched
REINFORCE means **1.2289239402** in both sampling seeds.

| RL change | Seed 0 native proxy | Seed 1 native proxy | Decision |
| --- | ---: | ---: | --- |
| Episode context with REINFORCE | 1.2289239402 | Not run after futility | Drop |
| Discrete SAC | 1.2288987969 | 1.2289239402 | Drop; archive promising seed 0 |
| PPO/GAE | **1.2289215617** | **1.2289215617** | **Keep** |

SAC's best single seed is lower than the retained PPO result, but fails the
predeclared repeatability condition. It remains available as an unpromoted
candidate. The [machine-readable selection](../ml_data/hierarchy_training_trials/20261127/summary.json)
and [per-seed CSV](../ml_data/hierarchy_training_trials/20261127/validation_summary.csv)
preserve this distinction and keep the two evaluation protocols separate.

![Training returns and native validation gains](../ml_data/hierarchy_training_trials/20261127/training_growth.png)

The left chart shows running sampled returns for seed zero, not a fixed-state
training-quality test. Right: solid bars are seed zero, lighter bars seed one;
zero-height bars represent ties, and context stops after its failed first seed.
Only repeated native validation gains pass the retention gate.

Final verification passes **68 focused tests in 12.10 seconds**, including
CPU/CUDA updates, masks, reward conservation, terminal targets, warm weights,
unique state IDs, source isolation and cache validation. All **45 newly saved
rollout outputs** pass native scoring, API legality, exact fixed-coordinate
checks, complete saved contracts and zero overlaps/regressions. Four additional
pre-fit reference outputs match the optimized validator exactly. The
[artifact audit](../ml_data/hierarchy_training_trials/20261127/artifact_audit.json)
checks 38 archived source files, eight policy checkpoints, repeated PPO
coordinates and unchanged original labels/parent weights. No untouched design
family, full production sweep, coordinated-proposal expansion, SD-SAC or
Double-DQN trial is included; these bounds limit generalization and method ranking.

To repeat the retained comparison, use the original binary parent and an empty
output directory:

```bash
rtk proxy uv run --offline --no-project --python 3.10 \
  --with 'torch==2.4.1' --with 'numpy<2' --with numba --with absl-py \
  --with tqdm --with matplotlib --with pytest --with black \
  --index https://download.pytorch.org/whl/cu121 --default-index https://pypi.org/simple \
  python test/diagnostic/run_hierarchy_rl_trials.py --stage ppo \
  --inputs ml_data/hierarchy_gnn/20261126/baseline \
  --checkpoint ml_data/hierarchy_training_update/20261126/experiment/binary_control/models.pt \
  --controls-from ml_data/hierarchy_training_trials/20261127/context_checked \
  --train ibm02 ibm04 ibm07 ibm09 --held-out ibm01 ibm06 ibm10 ibm14 ibm18 \
  --device cuda:0 --out ml_data/hierarchy_training_trials/ppo_repeat
```

The manifest records Torch version and command arguments, with full source
snapshots for each run. The command uses the tested Python 3.10 / Torch 2.4.1
environment rather than assuming the project's native dependencies are ABI-compatible.

The recovery curriculum is also **dropped**. Its twelve states yield 122
eligible labels and 37 positive labels, but validation means are
**1.2289709969 / 1.2289619786**, worse than both the parent and the unchanged
matched controls. Training BCE falls from 1.6175 to 0.9592 and from 1.4302 to
0.9412; these reductions do not transfer to retained proxy. The control means
exactly reproduce the first trial. Collection uses 245 counterfactual exact
scores, 35 field rebuilds (including failed reverse-proposal searches), 384
completed-menu gates and 24 scoring restores, plus synchronization/baseline
calls recorded per design. No recovery gain is presented as a production gain.
[Results and source snapshots](../ml_data/hierarchy_training_trials/20261127/curriculum/results.json)
preserve the rejected branch; the binary-trained parent remains selected.

## Direct hierarchy placement generator (2026-11-27)

The next user-requested experiment changes the actor's job from ranking a
handwritten menu to predicting coordinates. It is offline in
`hierarchy_generator.py` and `run_hierarchy_generator.py`. The encoder starts
from the retained PPO policy, not from a random floorplan. Constructive and
generative placement provide research motivation [38, 54](REFERENCES.md);
this implementation is neither ChiPFormer's Decision Transformer nor a
diffusion sampler, and does not inherit their results.

Every observation encodes all macros in the original disjoint components.
It builds no position catalog. Each component samples up to four eligible
complete units uniformly without replacement, so later sources remain reachable.
The decoder generates destinations for all these component patches in parallel;
a learned hierarchy choice selects one patch for the next physical commit.
This first version generates sparse internal placements rather than replacing
the complete grouped DREAMPlace seed or moving hierarchy regions.

For each unit, the action is a continuous two-dimensional latent displacement.
Tanh maps it into the intersection of its members' existing shift bounds.
Complete bundles receive one rigid translation. Fixed/bridge roles, ownership,
confidence, retained parent/child structure and all saved margins remain frozen.
A five-by-five sample of the reachable pressure field supplies spatial context
without turning those samples into placement candidates or exact-score queries.
Unit, component and active-patch embeddings predict joint coordinate means;
the hierarchy selector and a floor-level value head share the encoder.

One generated patch is committed at a time because global routing/density
couple otherwise disjoint hierarchy components. Feasibility repair tests the
joint displacement at scales `(1, .5, .25, .125, 0)`, running the existing
float32 legality, complete-unit and full-contract gates before exact scoring.
This preserves bundles and freezes every outside obstacle. It is a bounded
backtracking repair, not a general placement legalizer. Repair can erase a
proposal, so raw targets, applied targets, repair scale/distance and no-ops
are recorded. A repaired no-op gets zero retained-gain reward and spends no
new exact score; the unchanged current score is already known.

The new head receives coordinate supervision from legal before/after targets
on the original twelve training captures. Four sampled unit views per capture
are still twelve placement geometries, not 48 independent designs. The original
exact-label catalog supplies a best compatible target per hierarchy; recovered
targets are made rigid, gated and freshly exact-scored before teaching.
At most sixteen teacher queries per view are allowed and all teacher work is
counted. No validation label supplies fitting targets. Forty head-only epochs
cache the frozen encoder with exact input-equality checks. Full encoder
fine-tuning resumes during online RL.

The actor combines a categorical hierarchy/stop choice with Gaussian coordinate
actions. Continuous PPO uses the original **latent** action likelihood, never
the repaired coordinates. Retained-best increments preserve the exact terminal
objective; restoration adds no second bonus. GAE, clipping and the four-decision
horizon reuse the existing implementations [48, 49](REFERENCES.md). Source
constants under `HIER_RL_GEN_` control patch size, pressure sampling, repair,
supervised warm-up and the latency gate. Schema-4 checkpoints save the new actor,
shared value head, optimizer and episode counters atomically.

The comparison holds out IBM01/06/10/14/18 from all fitting. Both generator
training seeds get four episodes per IBM02/04/07/09. Matched controls continue
categorical PPO from the same retained parent for the same episode/exact-score
allowance. The imitation-only generator is also evaluated separately. Outputs
receive independent native scoring, float32 API validation, exact fixed-position
checks and complete saved-contract checks.

Keep requires either a mean native proxy improvement greater than 1e-6 over
both the parent and matched training control in **both seeds**, or mean quality
nonregression within 1e-9 plus at least 20% lower measured latency in both seeds.
The latency diagnostic alternates ranker/generator order twice per design,
starts each from the same captured coordinates and sampling seed, and asserts
that returned coordinates match the independently verified outputs. It reports
model time, total rollout time, actual exact calls, repair work and work counts.
Benchmark loading and independent verification remain outside this rollout-time
comparison; this is no claim about total production placement runtime.

Initial verification passes **79 focused checks in 12.85 seconds**. Eleven new
checks cover CPU/CUDA identity initialization, simultaneous unit swaps, complete
bundle translations, component isolation, backtracking collisions, zero-reward
repair, terminal stop, latent-action PPO and the quality/latency promotion gate.
The real IBM10 identity smoke independently scores **1.2321705594** before and
after, with zero enumerated proposals, four no-ops and no candidate exact calls.
The completed comparison **rejects this generator as the selected policy**.
It runs the refinement loop substantially faster, but loses native proxy
quality to the retained PPO actor in both seeds.

| Model | Seed 0 native mean | Seed 1 native mean | Paired median rollout-time ratio |
| --- | ---: | ---: | ---: |
| Retained categorical PPO | 1.2289215617 | 1.2289215617 | 1.0 reference |
| Continued categorical PPO | 1.2289215617 | 1.2289213059 | Not separately timed |
| Direct coordinate generator | 1.2290687326 | 1.2290393264 | 0.3412 / 0.3191 |

The generator's rollout time is **65.9% / 68.1% lower** by the median paired
design ratio. Two alternating repetitions per design produce twenty timing
rows per training seed. Each timing replay matches its independently verified
coordinates exactly. Benchmark loading and native verification are excluded;
this is a measurement of the offline refinement loop, not a production-speed
or equal-quality speedup. Actual work differs within the common four-score cap:
validation uses 17 / 18 new candidate exact scores across twenty decisions per
seed, with three / two repaired no-ops.

Both generator seeds improve only one of the five captured starts. Their means
remain worse than both the retained actor and their matched training controls,
so speed cannot pass the nonregression gate. The selected policy stays
`ml_data/hierarchy_training_trials/20261127/ppo/variant_0/policy.pt`. The generated
policies remain available at `experiment/generator_0/policy.pt` and
`experiment/generator_1/policy.pt` below
[`ml_data/hierarchy_generator/20261127/`](../ml_data/hierarchy_generator/20261127/).

Training collects **492 freshly scored improving group targets** from 48 unit
views of twelve captured geometries. The combined imitation loss falls from
**3.1386 to 2.4189**. The imitation-only generator retains no validation gains:
nineteen of twenty proposals produce nontrivial legal placements, so feasibility
alone does not explain the quality gap. Continuous PPO yields six / four
positive episodes in sixteen episodes per seed; matched controls yield eight /
three. The experiment totals 64 new episodes across independent branches.
It does not isolate whether teacher coverage, sampled-unit choice, or coordinate
fidelity dominates generalization loss.

The [result summary](../ml_data/hierarchy_generator/20261127/experiment/summary.json),
[per-design CSV](../ml_data/hierarchy_generator/20261127/experiment/proxy_comparison.csv),
[paired timing rows](../ml_data/hierarchy_generator/20261127/experiment/results.json)
and [quality/latency figure](../ml_data/hierarchy_generator/20261127/experiment/quality_latency.png)
keep training, native quality and runtime separate. This is not evidence against
generative placement generally; it rejects this bounded first implementation
under the declared budget and validation fold.

Final checks pass **81 tests in 13.71 seconds**, including CPU/CUDA standalone
checkpoint round trips. `load_generator(checkpoint, device)` loads schema 4
without the original candidate-ranking model. Loading support was completed
after the run; an independent IBM10 reload reproduces the complete latent-action
trace, applied targets and retained coordinates. The
[artifact audit](../ml_data/hierarchy_generator/20261127/experiment/artifact_audit.json)
checks nine archived source files, two generator policies, unchanged captures
and parent weights, and all **30 new native-verified evaluation outputs**.
Every output passes float32 API legality, zero hard overlaps, exact fixed
coordinates and the complete saved hierarchy contract. Across the 128 generated
training decisions, **86 patches move at least three complete units**, verifying
that the action space genuinely extends beyond the previous relocation/swap
menu. Position catalogs remain empty in all audited generator observations.

Reproduce the experiment in the same pinned environment as the preceding trial:

```bash
rtk proxy uv run --offline --no-project --python 3.10 \
  --with 'torch==2.4.1' --with 'numpy<2' --with numba --with absl-py \
  --with tqdm --with matplotlib --with pytest --with black \
  --index https://download.pytorch.org/whl/cu121 --default-index https://pypi.org/simple \
  python test/diagnostic/run_hierarchy_generator.py \
  --inputs ml_data/hierarchy_gnn/20261126/baseline \
  --checkpoint ml_data/hierarchy_training_trials/20261127/ppo/variant_0/policy.pt \
  --labels ml_data/hierarchy_gnn/20261126/full_replay_parallel/labels \
  --train ibm02 ibm04 ibm07 ibm09 --held-out ibm01 ibm06 ibm10 ibm14 ibm18 \
  --device cuda:0 --out ml_data/hierarchy_generator/repeat
```

No untouched design family, full-hierarchy reconstruction or production
integration is included. This version refines an existing floor in patches of
up to four complete units; grouped DREAMPlace and every production pass remain
unchanged. Saved optimizers are available for inspection, but schema-4 optimizer
continuation is not implemented by this comparison runner.

## Global hierarchy scans and guarded transfers (2026-11-27)

The user subsequently requests a global batched scan and exact selection across
hierarchy proposals, with relocation/swaps between inferred leaves when a large
proxy improvement justifies changing ownership. The user explicitly selects a
**1% reduction in the current whole-floor proxy for each ownership-changing
move**. This direction change applies to the new offline diagnostic; production
contracts and the selected production flow stay unchanged.

Implementation: [`hierarchy_global.py`](../test/diagnostic/hierarchy_global.py),
[`run_hierarchy_global.py`](../test/diagnostic/run_hierarchy_global.py), and
[`test_hierarchy_global.py`](../test/verification/test_hierarchy_global.py).
The runner separates three changes instead of attributing broader search to
better training:

1. Frozen coordinate model, all-hierarchy exact search within current ownership.
2. The same frozen model with guarded cross-leaf proposals.
3. Two independent joint-action PPO continuations from that same parent, using
   the second search protocol. Each has sixteen episodes across IBM02/04/07/09.

All stages use four scans and the same five-design validation fold:
IBM01/06/10/14/18. These are repeatedly used selection designs, not an untouched
test family. The coordinate parent is the archived schema-4 generator seed 1
from the rejected generator trial; using its weights for this research direction
does not promote the old generator. The retained categorical PPO is an additional
quality reference, with a much smaller exact-score allowance.

Each scan retains the disjoint, size-bucketed macro encoder, then adds one graph
attention block over all component tokens. This reuses the structural attention
mechanism independently adapted from [reference 35](REFERENCES.md). The new
block initially has zero residual output, preserving the parent's local
predictions. Its routing-only bias aggregates **complete nets without a fanout
cutoff**, normalizing a net's contribution by its number of distinct component
neighbors. This addresses the earlier external-neighbor summary's omission of
nets above the canonical macro-adjacency cutoff. It does not rebuild or add
structural ownership edges. All macros remain context, including fixed,
bridge and unowned macros. Both local and global dense attention retain the
existing pair quota.

The model generates local coordinates for up to four sampled complete units per
eligible component. The search also enumerates unit-slot swaps inside that
window. Cross-leaf proposals choose one eligible singleton per component and
up to two electrically connected destinations: the strongest and a uniform
sample from the remaining eligible destinations. A destination-conditioned
coordinate head proposes relocation into its saved margin; slot swaps use
existing coordinates. These swap templates are deterministic search, not
learned coordinate generation. Windows and destination sampling bound the
search; **global best means the lowest exact proxy among admitted proposals
from this scan, not the optimum over every macro and continuous coordinate**.

All proposals compare against the same floor snapshot. Every distinct,
nontrivial, legal and contract-passing proposed state gets a fresh private exact
score. The scan commits only its best improving admitted state; subsequent
scans refresh the whole floor. There is no policy-logit shortcut or hidden
global exact-score quota. Proposed/scored/accepted counts expose the cost of
the larger search.

Cross-leaf moves have two gates:

- Positions may change while preserving ownership only when the original
  regions, fixed/bridge roles, rigid complete units, API legality and complete
  current hierarchy contracts still pass. The ordinary improvement floor applies.
- Ownership changes are limited to inferred singleton units between electrically
  connected leaves in the **same retained child and parent**. Explicit path
  hierarchy, path bundles, fixed/bridge units and the last hard macro in a leaf
  remain protected. The existing ownership transaction updates active membership
  and the shared canonical hard graph, evaluates the complete staged hierarchy
  against **unchanged numeric limits**, and rolls back each losing or failed
  trial. A commit additionally needs at least 1% whole-floor proxy reduction.
  No coordinate-only exception disables legality or a parent/child audit.

The original partition audit and revised-partition audit are reported separately.
Final captures include the committed hierarchy revision and destination regions;
they must be replayed with that revision rather than silently reusing the old
membership. Independent native scoring checks float32 placement, exact fixed
coordinates and zero hard overlaps. An additional reconstructed contract audit
checks unchanged ancestors and agreement between membership arrays and graph
nodes. The old local `is_legal` default still rejects mixed-component moves; only
the global diagnostic explicitly enables cross-component position checking.

PPO/GAE uses the existing update implementation ([references 48–49](REFERENCES.md)).
The action is now **the entire jointly sampled set of Gaussian coordinate
latents**, including losing proposals. Exact selection, slot-swap templates and
repair are deterministic consequences of that joint action. Its log likelihood
sums the probability of every active raw coordinate; it never treats a
post-selection winner as if the policy sampled it directly. Entropy is averaged
over active coordinates. Rewards telescope retained whole-floor proxy gain,
and the value head observes globally coordinated embeddings. Attention layouts
are invalidated when a retained ownership change modifies component topology.
Schema-5 artifacts load independently through `GlobalGenerator`.

The initial IBM10 smoke, before adding non-reassigning external proposal
variants, improves **1.2321705594 -> 1.2299622919** with four retained moves,
1,525 candidate exact scores and no ownership transfers. Its roughly 193-second
rollout is a larger fixed-work search, not a GPU or production speedup.
The complete staged comparison and source/input provenance are saved under
[`ml_data/hierarchy_global/20261127/experiment_checked/`](../ml_data/hierarchy_global/20261127/experiment_checked/).
Verification passes 97 focused checks, including topology refresh and saved
graph-coordinate consistency. Both training seeds and all twenty native output
validations are complete; the additional training is **rejected for selection**.

The completed frozen controls establish the search effect:

| Operator | Mean native proxy | Candidate exact scores across five designs |
|---|---:|---:|
| Retained categorical PPO reference | 1.2289215617 | 20 |
| Frozen local global scan | 1.2284293622 | 1,513 |
| Frozen guarded global scan | 1.2284124486 | 2,725 |

Both scan controls improve four captured floors and retain the fifth unchanged.
The guarded control retains two cross-component slot swaps without reassigning
ownership; every final passes its original contract as well as the reconstructed
current-partition audit. Its 943 scored ownership-changing proposals offer at
most **0.04708% relative proxy improvement**, below the required 1%.
Four retained local moves use generated coordinates, while ten use slot swaps
in the local control. The guarded control retains four generated moves, eight
local swaps and two external swaps. These mixed operators and the larger score
allowance prevent attributing the frozen gains to transformer learning.

The frozen local/guarded rollout totals are approximately 126.30 / 244.82 s;
only 1.62 / 1.43 s is inside the timed inference sections. These are descriptive
run timings, not alternating paired speed comparisons or GPU energy measures.
The global exact-selection loop is dominated by CPU repair, contracts and
scoring, so the control results do not establish better GPU resource efficiency.

The completed training comparison is:

| Joint-action PPO | Mean native proxy | Gain over frozen global scan | Decision |
|---|---:|---:|---|
| Seed 0, sixteen episodes | 1.2283093508 | +0.0001030978 | Promising, archived |
| Seed 1, sixteen episodes | 1.2284233620 | -0.0000109134 | Regresses |

Both seeds had to improve by more than 1e-6 over both frozen search and the
retained categorical PPO reference. Seed 1 fails that gate, so no retrained
global generator is selected. The frozen global scan remains a research
operator; the prior categorical PPO stays selected for its separate, bounded
scoring protocol. The global scanner's lower proxy comes with a much larger
exact-search allowance and is not a production promotion.

Seed 0's additional IBM14 gain uses four generated placements and improves
1.3205918614 -> 1.3200203551, while IBM01 regresses slightly. Its encoder,
coordinate head and global/transfer blocks all change, so this is a coordinate
policy improvement on one validation design rather than a new ranking rule.
Seed 1 does not repeat it: IBM14 is 1.3206040795. Both seeds preserve IBM06,
IBM10 and IBM18 exactly at the frozen retained scores. Every stage improves
four captured floors and leaves the fifth unchanged; every output also passes
its **original partition contract**, with no retained ownership changes.

Training totals **32 episodes / 128 decisions**, with **87 distinct position
states on four training designs**. Of the retained training actions, 45 are
generated local patches, 79 local slot swaps and four external relocations
without reassignment. The jointly sampled action ranges from 82 to 476 raw
coordinates (median 247). Reported joint approximate KL has median 0.2728 and
maximum 5.5290. Large joint actions, winner-only floor reward and a small set of
starting geometries are plausible limitations; this trial does not isolate
their individual effects or prove that extra data alone would fix training.
Deterministic swap gains also make a positive training episode insufficient
evidence that coordinate generation improved.

The final [summary](../ml_data/hierarchy_global/20261127/experiment_checked/summary.json),
[per-design CSV](../ml_data/hierarchy_global/20261127/experiment_checked/proxy_comparison.csv),
[policy audit](../ml_data/hierarchy_global/20261127/experiment_checked/policy_audit.json)
and [artifact audit](../ml_data/hierarchy_global/20261127/experiment_checked/artifact_audit.json)
record the complete comparison. All twenty outputs pass native scoring, float32
legality, fixed positions, original/revised contracts and ancestor/membership
checks. All 64 validation decisions replay exactly to the saved coordinates,
and every committed score is minimal among that scan's admitted proposals.
Both schema-5 checkpoints load independently with identical saved weights.
Ten source files, 34 input files, the parent checkpoint and reference record
remain unchanged. A partial earlier run is explicitly marked incomplete in
`experiment/incomplete.json`; it is excluded from these totals. The corrected
run adds a final graph-coordinate consistency check and a regression test.

No whole-parent reassignment, untouched-family validation, production run,
GPU-energy measurement or GPU batch exact-scoring kernel is included.

Reproduce with a new output directory using the same cached Python/Torch native
environment described in the coordinate-generator section:

```bash
rtk proxy uv run --offline --no-project --python 3.10 \
  --with 'torch==2.4.1' --with 'numpy<2' --with numba --with absl-py \
  --with tqdm --with matplotlib --with pytest --with black \
  --index https://download.pytorch.org/whl/cu121 --default-index https://pypi.org/simple \
  python test/diagnostic/run_hierarchy_global.py \
  --inputs ml_data/hierarchy_gnn/20261126/baseline \
  --checkpoint ml_data/hierarchy_generator/20261127/experiment/generator_1/policy.pt \
  --reference ml_data/hierarchy_generator/20261127/experiment/results.json \
  --train ibm02 ibm04 ibm07 ibm09 --held-out ibm01 ibm06 ibm10 ibm14 ibm18 \
  --device cuda:0 --out ml_data/hierarchy_global/repeat
```

## Stagnation diagnosis (2026-11-27)

The strongest measured bottleneck is the interface between observations,
actions, search and training. The transformer sees the floor, but cannot learn
most of the decisions that determine which placements are attempted. Its noisy
coordinate proposals are then trained with a shared winner reward and evaluated
at deterministic means. Increasing the dataset or transformer width alone
would leave those constraints in place.

This diagnosis uses archived data plus isolated counterfactuals. It does not
change placement code, original checkpoints, model selection, margins or the
user's 1% ownership-transfer threshold. There are 23 additional native-verified
placements, 45 successful-action replays, and an exact replay of all 32 original
training updates. Results and diagnostic source snapshots are under
[`hierarchy_model_diagnosis/20261127`](../ml_data/hierarchy_model_diagnosis/20261127/),
with a [machine-readable summary](../ml_data/hierarchy_model_diagnosis/20261127/summary.json)
and [provenance audit](../ml_data/hierarchy_model_diagnosis/20261127/provenance.json).

### Action selection prevents some useful knowledge from being applied

| Decision | Actual controller |
|---|---|
| Which units enter each hierarchy patch | Uniform sampling, at most four |
| Which singleton can relocate externally | Uniform choice among eligible sampled units |
| Which destinations enter the pool | Strongest complete-net connection plus a sampled alternative |
| Which swaps are proposed | Fixed slot-exchange templates |
| Which candidate commits | Exact proxy comparison and mandatory gates |
| When to stop | Stop after a scan without an admitted improvement |
| Learned behavior | Coordinate means, two shared noise scales, and a state value |

The inherited hierarchy-choice head and stop parameter do not select actions
in this global runner. Its policy statistics ignore the winning proposal index;
the modeled action is the entire Gaussian coordinate array. The model cannot
learn to select a missing macro, add an absent destination, change the operator
or retry another window after the exact selector stops.

IBM06 demonstrates the consequence. The original validation scan selects eight
units from 265 reachable units, finds no improvement, and stops after one scan.
The frozen policy and the same one-scan proposal limit were replayed with sixteen
proposal-sampling seeds. Two windows improve. Seed 10011 retains a generated
patch and improves **1.2161999615 -> 1.2157348339**, a gain of **0.0004651276**;
seed 10008 retains a smaller local swap. The original weights already produce
a useful placement when the right units are exposed. This is an exploratory
case study, not permission for per-design seed tuning or a new held-out result.

The four-unit action cap also prevents arbitrary whole-chain moves. A larger
chain can move atomically only if it is already represented by a permitted
complete unit. Greedy acceptance rejects every immediate proxy regression,
even if that move might enable a later gain. GAE cannot learn an action or
intermediate state that the environment never admits.

### One global reward supplies weak credit to a large joint action

The two training seeds compute **13,834 exact candidate scores** but use just
**128 scalar step rewards**. Of those decisions, **79** retain fixed swap
templates and **49** retain generated coordinates. PPO's likelihood nevertheless
covers every active sampled coordinate: **82–476 values, median 247**. Averaged
over decisions, only **1.41%** of those values belong to the proposal that wins
that observed scan. Losing proposals can matter to the expected maximum, but
their contribution is not identified by the single observed reward.

The joint likelihood is mathematically valid for this factorized Gaussian
policy. The problem is variance and data use, not an incorrect likelihood of
the repaired winner. A reward produced by a fixed swap can move the Gaussian
policy even when no generated action wins. The value estimator must learn to
subtract these predictable search gains from very few states; the exact
template alternative is already available during the scan. Scores of losing
proposals, infeasible directions and each proposal's improvement over the best
remaining alternative are not direct policy/critic training targets.

The practical implication is to make credit local to a proposal/component and
use the measured training scores. A counterfactual baseline based on alternatives
must be independent of that component's sampled action, as required by the
baseline principle in [reference 40](REFERENCES.md). Simply relabeling the exact
winner as an independently sampled policy action would remain incorrect.

### PPO clipping is not containing the actual joint update

All 32 archived episode-level PPO updates (128 Adam steps) reproduce **bit for bit**: both final state
dictionaries and every behavior log probability match exactly. An instrumented
update matches the original helper in all six controlled update probes. This
rules out checkpoint loading or replay inconsistency as an explanation for
these results.

At the end of the original updates, **126 of 128 sampled action ratios
(98.4375%)** lie outside the configured `[0.8, 1.2]` clipping interval. Closed-form
old-to-new Gaussian KL has median **0.31817** and maximum **1.47717** over the
saved state/action distributions. These are actual conditional-distribution KL
values, distinct from the training log's sampled approximate-KL statistic.
Four optimizer epochs reuse only four observed states per update; there is no
KL stopping or rollback check, and the final optimizer step is not covered by
the pre-step KL values in the original training log.

This is not a violation of a PPO theorem: ratio clipping removes selected
objective incentives, rather than imposing a hard distribution constraint.
The official implementation context in [reference 48](REFERENCES.md) explicitly
uses KL early stopping for that reason. Small changes across hundreds of
coordinates combine into a sensitive joint likelihood ratio.

Actor-only, critic-only and full updates were compared from identical pre-update
weights and Adam states at episodes 0, 7 and 15 in both seeds. Actor-only KL is
close to full-update KL in these probes; actor shared-encoder gradient norms
exceed critic norms by hundreds to thousands of times. The shared critic can
move the policy without an actor loss, but the evidence does **not** make it the
dominant cause of the observed full-update drift. The joint actor objective,
small rollout batch and missing update guard deserve attention first.

### Stochastic training and mean-coordinate deployment solve different problems

At 45 saved training states, a generated local patch won and improved exact
proxy. Each winning sampled action was reconstructed, repaired and scored again;
all 45 reproduce their original score exactly. Replacing only the raw sampled
coordinates with that behavior policy's means, at the **same state and unit
window**, leaves just **18/45** improving patches. Six mean patches repair to
the unchanged state. Across these selected examples, sampled gain sums to
**+0.0141294**, while mean gain sums to **-0.0021487**. These are conditioned
fixed-state probes, not an end-to-end validation trajectory or expected policy
return.

The training objective rewards the best admitted outcome among many noisy
proposals, with a safe unchanged-floor fallback. Deployment removes the noise
and uses one mean patch per group. The mean of successful actions need not be
an improving action after nonlinear legality, repair and scoring. The two global
noise scales remain about 0.150–0.1504 rather than converging to a deterministic
policy. For local actions, transforming the mean-plus/minus-one-standard-deviation
endpoints gives a median half-interval of **0.322 unit widths**, a 90th percentile
of **6.32 widths**, and **31%** of active axes spanning more than one unit width.
One shared scale per axis does not adapt to each unit's size or feasible pocket.

Joint patches add another obstacle. On the same 45 states, applying the best
individual unit's mean displacement gives a positive gain in 32 cases.
In **25/45**, an actually improving single-unit move beats the full mean patch;
in **16**, the joint mean fails to improve while an individual unit succeeds.
The looser count of 30 also includes the unchanged-floor fallback beating a
negative patch and must not be presented as 30 successful individual moves.
Independent noisy shifts of several unrelated units, followed by one shared
backtracking scale, can sacrifice a useful move because another selected unit
causes collision or worsens the objective.

### More model capacity is not the first supported explanation

The existing 32-hidden-unit coordinate head was fitted to the 45 successful
training patches using frozen parent embeddings. It sees 157 coordinate rows,
uses 40 ordinary fitting epochs / 1,800 optimizer updates, and reduces latent
MSE **0.022922 -> 0.010700**. Physical replay of those fitted outputs retains
positive gains in **36/45** cases, compared with 18 for the original behavior
means. This is a training-only memorization probe, not a new selected policy or
generalization result. It shows that the same head and existing embeddings can
recover considerably more of the observed useful behavior under a direct
training signal. It does not establish that capacity is sufficient for new
designs or that all examples can be represented perfectly.

A model-free template control further separates search from learning. With the
same hierarchy windows and exact gates, but only slot swaps and no neural
coordinate predictions, five-design mean proxy is **1.2285228658**. The captured
input mean is **1.2290711777**, and the frozen full scanner scores
**1.2284124486**. Thus the template control recovers **83.24%** of the full frozen
scanner's total improvement. Neural proposals add value, but most of this
experiment's gain comes from broader exact search.

On IBM14, disabling only the added component-coordination block gives
**1.3200053156** versus seed 0's full **1.3200203551**: its extra placement gain
persists without that block. For seed 1, the corresponding values are
**1.3206138721** disabled and **1.3206040795** full. This is an inference ablation
on one previously observed design, with other weights coadapted during training;
it is not a retrained global-attention ablation. It gives no basis for assuming
that a deeper global transformer alone would cure the plateau.

Representation still has known limits. Global routing context aggregates
hypernets into pairwise component weights. A synthetic test constructs one
four-pin net of weight three and six pair nets of weight one: both yield the
same routing-bias matrix, while their raw weighted HPWL is 9 versus 10 on
collinear positions 0/1/2/3. This proves ambiguity of that routing bias, not of
the complete observation after pressure features. Macro attention still uses
the original low-fanout adjacency; high-fanout attachment is aggregated at
component level and broadcast to its members. Explicit net identity, pin
extremes and which individual macro supplies the high-fanout connection are
not fully encoded by that global matrix. Their contribution to end-to-end
regression has not been isolated here.

### Data, constraints and the next controlled changes

Training remains small: four starting designs, 87 distinct position states and
128 step rewards. That limits generalization and increases update variance.
The thirteen thousand measured proposal outcomes also show that a shortage of
available evaluator feedback is not the whole issue: much of the measured
information is not used to teach the proposal policy.

Ownership transfer has no positive retained examples at the user-selected 1%
threshold. Its stagnation is therefore expected in these runs. This is an
intentional admission rule, not evidence that the gate should be relaxed.
Fixed macros, explicit paths, bundles and ancestor contracts remain mandatory.

The most informative next changes, tested separately, are:

1. Let the model select eligible units and an atomic operation, with complete
   masks and some explicit exploration. A no-gain sampled window should not
   silently imply that the full hierarchy has no opportunity. Sparse one-unit,
   two-unit swap or structurally justified complete-bundle actions can avoid
   forcing every selected unit to move.
2. Use exact training proposal outcomes for proposal-level supervision and
   carefully defined counterfactual credit. Separate raw-action PPO likelihoods
   from any auxiliary target for the successfully applied, repaired placement.
3. Match the trained proposal distribution to the deployed decoder, and measure
   whether mean or a fixed sampled budget actually reproduces useful actions.
   Add measured KL stopping/rollback and collect more states per update before
   increasing optimizer epochs or model size.
4. Expand independent training designs and reserve a genuinely untouched test
   family after the action and feedback paths are working. More repetitions of
   the same four starting floors are not equivalent to independent designs.

No recommended fix has yet passed a new matched training trial. Larger-model,
dataset-size and complete hypergraph-observation ablations remain untested.
The selected checkpoints and production flow are unchanged.

### Diagnosis reproduction and verification

[`diagnose_hierarchy_global.py`](../test/diagnostic/diagnose_hierarchy_global.py)
provides `traces`, `updates`, `capture`, and `capacity` phases. The first two
analyze existing traces and reproduce the original optimizer; `capture` saves
the exact behavior means, and `capacity` performs the isolated training-only fit.
[`diagnose_hierarchy_geometry.py`](../test/diagnostic/diagnose_hierarchy_geometry.py)
provides `geometry`, `templates`, `coordination`, and `coverage` phases. Run the
first script's capture/capacity phases before the second script's geometry phase.
Use the cached Python 3.10 / Torch 2.4.1 environment specified above. For example:

```bash
rtk proxy uv run --offline --no-project --python 3.10 \
  --with 'torch==2.4.1' --with 'numpy<2' --with numba --with absl-py \
  --with tqdm --with matplotlib --with pytest --with black \
  --index https://download.pytorch.org/whl/cu121 --default-index https://pypi.org/simple \
  python test/diagnostic/diagnose_hierarchy_global.py updates \
  --experiment ml_data/hierarchy_global/20261127/experiment_checked \
  --out ml_data/hierarchy_model_diagnosis/repeat
```

The physical runner additionally requires
`--inputs ml_data/hierarchy_gnn/20261126/baseline`. Native counterfactuals cover
five template-only outputs, two IBM14 coordination ablations and sixteen
single-scan IBM06 proposal windows. All 23 pass fresh scalar scoring, float32
legality, fixed positions and complete hierarchy contracts. Seven new tests
check diagnostic attribution, observation reconstruction, analytic KL,
instrumented-update equivalence, shared-critic effects, routing-bias ambiguity
and exclusion of generated proposals from the template control. The full
focused suite passes **104 tests in 12.20 s**. Original source/input/checkpoint
hashes match the preceding experiment's manifests. These diagnostic cases are
not new production or untouched-design results.


## Atomic training fixes (2026-11-27)

The diagnosis is followed by a new **offline schema-6** experiment, implemented
in `test/diagnostic/hierarchy_atomic.py`, `hierarchy_atomic_training.py`, and
`run_hierarchy_atomic.py`. The schema-5 joint Gaussian learner remains archived;
new weights never overwrite it or the selected budgeted PPO checkpoint.

The new encoder observes all eligible complete units rather than randomly
cropping four per hierarchy. The shared observation helper retains its original
default; the new caller requests full coverage and permits returning a unit to
its saved margin when its starting center lies outside that target region.
Every hierarchy is encoded in the same disjoint macro batch. Global attention
coordinates owned hierarchy tokens and one routing-only background token.
Twelve complete incident-net features retain weighted fanout, normalized span,
pin-extreme gradients and criticality, centroid offset, driver identity, and
high-fanout incidence. Ports participate in these net summaries. These features
address information discarded by pairwise routing weights, without creating
hierarchy edges or claiming that all graph ambiguities disappear.

```mermaid
flowchart LR
  S[Current floor and protected hierarchy] --> E[Batched macro transformer<br/>full-key query tiles for large groups]
  E --> G[Routing-only hierarchy attention]
  G --> A[Coordinate generator<br/>gain, feasibility and admission heads]
  A --> Q[Whole-floor budget<br/>32 learned plus 32 coverage proposals]
  Q --> X[Full legality and exact proxy]
  X --> W[Commit the best admitted move]
  W -->|next scan, at most four| S
  X --> R[Replay every individual outcome<br/>imitate positive applied coordinates]
  R --> K[Guarded offline updates<br/>whole-floor and hierarchy KL plus coordinate drift]
  K -->|weights fixed within collection passes| E
```

The actor generates a bounded residual within each of 25 spatial modes for
every unit. It predicts atomic relocations; swaps exchange two complete units
rigidly. This separates incompatible coordinate modes and prevents a useful
single-unit relocation from depending on a whole hierarchy patch. Learned
per-proposal heads predict exact gain, feasibility and admission. Selection
covers source units, operation, swap partner, placement mode, and connected
external destinations. Coarse scores choose up to two external destinations
per unit for spatial refinement. Runtime exact work has a floor-wide limit of 64
proposals per scan: 32 learned distinct-source choices compete across all
hierarchies, and 32 operation-balanced coverage choices prioritize less-tested
hierarchies and units. This budget is not multiplied by the hierarchy count. Query IDs prevent repeating a failed
choice until a retained move changes the state. Four scans remain available
following no gain; there is no first-failure early stop. Global exact selection
compares every proposed action against the same current floor, commits the
single best admitted action, then refreshes observations.

Each queried action produces its own post-repair feasibility label and whole-floor
exact gain. Negative outcomes train the heads; positive applied coordinates train the
mode-conditioned actor. Legacy atomic labels are recovered by regenerating
and checking the original catalog, not by multiplying rounded normalized
target tensors. Candidate membership/order must match exactly. Proposals with
changed target coordinates receive fresh complete legality checks and exact
scores; their old gains are discarded. This caught a small IBM15 catalog drift. Joint multi-unit gains are never assigned to an
individual unit. Training samples designs uniformly and reserves positive rows
within proposal minibatches. Within each minibatch, one best observed coordinate per source/destination/mode
reduces conflicting teachers; the finite spatial modes do not guarantee a
globally optimal or unimodal coordinate target. Exploration noise is bounded by physical
unit extent and cell span; deployment uses the same deterministic coordinate
head that imitation optimizes. This is exact-counterfactual regression plus
positive imitation, independently inspired by [AWR, reference 57](REFERENCES.md)
and [Self-Imitation Learning, reference 58](REFERENCES.md), **not PPO, SAC, or a
faithful implementation of either cited algorithm**. There is no shared joint
Gaussian likelihood or one-reward credit across hundreds of coordinates.

Every optimizer step is checked after application against pre-update action
scores and coordinates on the sampled proposal minibatches. This is a measured
probe bound, not a guarantee over unqueried actions. The maximum whole-floor and per-hierarchy categorical KL and a
fixed-scale coordinate drift measure must be at most 0.02. The latter uses a
reference standard deviation of one quarter of a spatial cell; it is not a
PPO likelihood or an environment exploration model. Failed steps restore both
weights and Adam state, halve the step, and retry at most four times. Warm
training freezes the shared encoder; the final online phase permits shared
encoder/global attention updates under the same measured guard.

Training begins with exact labels from IBM02/04/07/09. Expanded training uses
all twelve allowed IBM training designs plus ten newly generated synthetic
floors with fresh seeds. Fixtures live under `ml_data/hierarchy_fix/`, leaving
challenge inputs and original generated assets unchanged. The five-design
IBM01/06/10/14/18 validation fold is reused from earlier model selection and
is explicitly **not untouched**. Four NG45 designs are sealed from fitting and
selection; their learned-model test runs start only after selection is saved.
They are a new test family for this learned model, not previously unseen by
the production placement code.

The staged protocol first measures a uniform-selection atomic control, then
fits two seeds for positive coordinate imitation, dense counterfactual heads,
expanded-design feedback, and online counterfactual continuation. Failed model
stages are dropped; the next stage starts from the last retained weights.
Each phase uses 160 attempted updates per seed. Each seed must lower its own
retained parent's mean native validation proxy by more than 1e-6. Equal update
counts isolate the added data from merely longer fitting. Online collection
adds one four-scan episode per training design per seed, preserves all query
labels, and mixes visited states with baseline replay. Exact-score counts and
wall times are reported separately; this does not establish a pipeline speedup.

Ownership changes still require at least **1% lower current whole-floor proxy**,
protected explicit instance paths, complete bundles, fixed/bridge macros,
retained ancestor membership, legal float32 coordinates, and fresh complete
contracts. The experiment does not manufacture qualifying transfer positives
or relax this gate to improve training. A lack of such examples remains a
measured capability limit. Every retained output is independently loaded and
native-scored, including legality, fixed-coordinate and hierarchy audits.

Verification: the final correction suite has **114 passing checks in 11.04
seconds**. The atomic subset has 19 checks, including
CUDA checkpoint reloads, hypernet ambiguity and measured update backtracking. Experiment
artifacts and staged native results are recorded under
`ml_data/hierarchy_fix/20261127/experiment_complete/`; final decisions follow below.
The first preprocessing run stopped safely at the catalog mismatch before any
fitting or learned-model validation; its partial artifacts are preserved in
`experiment/` for provenance. The subsequent per-hierarchy-quota control
was stopped after four validation designs when IBM10 profiling measured
1,135 candidate exact scores and 138.59 seconds: each full contract cost about
0.071 seconds. Those artifacts remain in `experiment_checked/`; no model was
fitted there. The final protocol fixes a floor-wide budget before any fitting
or completed five-design model comparison. No benchmark-specific scheduling
is introduced, and there is no paired end-to-end speedup claim.


Reproduce with the native-compatible Python/Torch environment described in
`SETUP.md`; settings come from source constants:

```bash
rtk uv run python test/diagnostic/capture_hierarchy_training_designs.py \
  --out ml_data/hierarchy_fix/new_designs
rtk uv run python test/diagnostic/run_hierarchy_atomic.py \
  --inputs ml_data/hierarchy_gnn/20261126/baseline \
  --labels ml_data/hierarchy_gnn/20261126/full_replay_parallel/labels \
  --checkpoint ml_data/hierarchy_generator/20261127/experiment/generator_1/policy.pt \
  --designs ml_data/hierarchy_fix/new_designs \
  --out ml_data/hierarchy_fix/new_experiment
```

The recorded run uses cached Python 3.10/Torch 2.4.1+cu121, one CPU Torch thread,
deterministic CUDA kernels, CPU exact-reward routing, and the RTX 4050 GPU for
model inference/training. No production placer invocation loads these policies.


The global-budget run completed the first two two-seed gates, both **drop**:
positive imitation **1.2287850208 / 1.2289218053**, dense counterfactual heads
**1.2287801185 / 1.2289123149**, against the uniform atomic control
**1.2288523709**. Failed seeds are archived, never initialization for subsequent
stages. That run stopped during fresh-feedback preparation on the XL fixture:
one hierarchy has 2,783 nodes, exceeding the original two-million dense-pair
quota. Nine synthetic episodes were already verified (2,304 queries, including
50 ownership-changing attempts / 19 legal, with no qualifying transfer positive).

The resumed `experiment_scaled/` adds exact full-key query tiling for oversized
hierarchies. CPU routing topology remains capped at 32 million pairs per
component; each GPU tile uses at most the original two million attention pairs.
Activation checkpointing bounds training memory. Other hierarchies retain the
original encoder path. Directed-edge output and gradient equivalence are checked
on CPU and CUDA. The isolated XL encode/backward uses about 206 MiB peak PyTorch
GPU allocation; this is not total device memory or a placement speedup claim.
The 2,741 eligible XL units remain visible; no group or long-range keys are
silently truncated.

The resumed revision also checks whole-floor categorical KL in addition to
conditional within-hierarchy KL, matching global selection, and fixes inherited
scan/transfer proposal counters. The two already failed warm stages retain their
original source provenance and per-hierarchy-only guard; their weights remain
dropped. The control and verified nine synthetic feedback episodes are reused,
with input/checkpoint hashes validated and explicit lineage recorded. A fresh
IBM06 control replay checks coordinate identity. New expanded-data and online
fits use the corrected whole-floor guard. This revision change is explicit;
these are not four stages from one unchanged trainer. No commercial learned-model
test had been opened before the resume. The restricted `--resume-from` accepts
only this dropped-warm-stage/pre-selection boundary.

The XL episode completes with one retained gain (1.0691482404 → 1.0690557856).
A subsequent replay metadata failure was caught before expanded fitting:
transitions lacked the design identity used by design-balanced sampling. The
shared atomic step now emits it, old verified feedback is migrated from its
checked filename identity, and a step-to-fit regression covers the boundary.
`experiment_complete/` resumes from `experiment_scaled/`, reusing all ten
verified episodes; no unsuccessful weights are inherited. Both preparation
failures and source versions remain archived. A fresh control replay returns
IBM06 coordinates bitwise identical to the original global-budget control.
The full focused suite passes **114 checks in 14.65 s**; the atomic replay
subset passes **19 in 6.26 s** after the metadata correction.
The twelve incident-net summaries enter the atomic coordinate/value heads
alongside the transformer embeddings; they do not change the inherited
16-feature encoder input or create structural hierarchy edges.

### Final atomic decisions

The proposed fixes are implemented and verified; training selection remains
separate from production promotion. The same five validation inputs and
64-query/four-scan limits are used throughout. Actual exact-score counts differ
because legality, repair and no-op outcomes differ.

| Stage | Seed 0 mean proxy | Seed 1 mean proxy | Candidate exact scores (0 / 1) | Decision |
| --- | ---: | ---: | ---: | --- |
| positive imitation | 1.2287850208 | 1.2289218053 | 804 / 824 | drop weights |
| dense counterfactual | 1.2287801185 | 1.2289123149 | 744 / 660 | drop weights |
| expanded designs | 1.2289014729 | 1.2289285883 | 893 / 864 | drop weights |
| online feedback | 1.2288476474 | 1.2287581605 | 834 / 769 | keep offline |

Uniform atomic control: **1.2288523709**, **835** candidate exact scores.
Full-policy exact-feedback continuation is the only retained training package.
Its repeated mean gains are **0.0000047236 / 0.0000942104**. The other three
stages restart from the last retained weights; their failed checkpoints never
become initialization for the accepted fit. The accepted phase adds **44
episodes / 176 observed states / 11,264 individual query labels**, while
retaining twelve IBM and ten synthetic training designs. The original replay
contains 69,159 atomic proposals; expanded replay has **71,719 labels across
52 states**, including **5,093 improvements**. These are correlated snapshots,
not tens of thousands of independent floors.

The lower validation mean belongs to
`ml_data/hierarchy_fix/20261127/experiment_complete/online_feedback/seed_1/policy.pt`.
Both policy selections are frozen in `selection.json` before commercial testing.
No new production checkpoint is promoted.

| New learned-model test family | Uniform atomic control | Retained seed 0 | Retained seed 1 |
| --- | ---: | ---: | ---: |
| Four NG45 designs, mean proxy | 0.7150289662 | 0.7150685744 | 0.7150714528 |

**The commercial improvement does not repeat.** Both policies improve their
own immutable starting floors, but lose to the uniform atomic search control
on this family. The valid in-domain training gain is not evidence of broad
generalization. No fitting, selector change or seed choice is made from these
commercial results. The older budgeted PPO policy remains unchanged; the new
checkpoints are retained as offline research candidates.

Reference protocols also differ: the prior budgeted PPO scores **1.2289215617**
with **20** exact candidates, while the older wider frozen scanner scores
**1.2284124486** with **2,725**. The new model does not establish a better
overall quality/runtime frontier against every prior search budget. Neither
the 22-design expansion nor the retained package uniquely attributes gains to
the added global attention block; component-specific causality remains unproven.

Verification records include `summary.json`, `results.json`, `data_audit.json`,
`trace_audit.json`, `artifact_audit.json`, and the archived source snapshots.
All **57 primary native outputs** pass legality, zero hard overlaps, exact
fixed coordinates, complete revised hierarchy contracts and retained ancestors.
Trace replay checks every coordinate and global admitted winner. The final
correction suite passes **117 tests in 17.02 seconds**. No hierarchy gate is
relaxed, and no scored ownership-changing move is retained at the **1%**
threshold. The selected old PPO and original benchmark/capture/label inputs
remain byte-identical.



After the measured model runs, external-destination grouping is optimized
without changing proposal semantics. The previous implementation rescanned the
entire query array once per external source. Stable grouping now visits the
external rows once and preserves source order, within-source score ties,
mode order, and every resulting point. On the identical XL pool (**3,771,034
base / 3,902,602 refined queries**), CPU-only refinement with identical stubbed
neural scores falls **23.5630 → 0.2777 seconds**. Every query index, score and
point is byte-equivalent; this is a component measurement, not an end-to-end
placement speedup. Three scalar-reference tests cover shuffled rows, score
ties and no external destinations. Two fresh learned-policy replays, IBM06 and
IBM10, return **bitwise identical** retained coordinates and exact native scores.
The final suite passes **117 tests in 17.02 s**. There are **57 primary native
outputs plus two post-optimization native replays**, all legal and contract-valid.

The measured trainer sources are preserved under `source_snapshot/`; the
order-preserving runtime optimization has its own `post_run_source_snapshot/`
and before/after hashes in `refinement_benchmark.json`. All 89 archived source
files, original inputs and old checkpoints are verified. The accepted shared
encoders and global residual projections have nonzero parameter changes, but
that does not by itself establish a causal global-attention contribution.
Across the two online passes, **176 observed states represent 91 distinct
position states**, with **192** improving counterfactuals. There are **1,396
ownership-changing attempts / 640 legal**, **zero qualifying positives**, and
maximum legal relative ownership gain **0.002673%**, below the **1%** gate.
This remaining transfer-data limitation is measured, not fixed by inventing
positive examples or weakening contracts. See `artifact_audit.json` for the
finite optimizer states, model hashes, data splits and parameter deltas.

## Cross-net context (2026-11-27)

The requested extension keeps three complementary paths: local hierarchy
attention, detailed sparse cross-net communication, and the existing pooled
global attention. Hierarchy remains a placement contract independently of
neural message access. The new schema-7 implementation is
`test/diagnostic/hierarchy_cross_net.py`; production is unchanged. The design
independently adapts the local/global principle of GraphGPS and learned
node/net aggregation from AllSet ([references 59–60](REFERENCES.md)).

```mermaid
flowchart LR
  F[Current floor] --> L[Local hierarchy attention]
  L --> N[Pin-to-net-to-macro attention]
  P[Fixed ports and complete pin geometry] --> N
  N --> G[Pooled global hierarchy attention]
  G --> D[Existing atomic placement decoder]
  D --> Q[64 proposals across the floor]
  Q --> X[Exact proxy, legality and hierarchy contracts]
  X --> C[Commit one global best admitted move]
  C --> F
```

The auxiliary graph includes positive-weight nets spanning local partitions
and macro/port nets. Every pin of those nets is retained, including nets beyond
the structural graph's fanout cutoff. Features preserve normalized pin positions
and offsets, driver/sink roles, port and fixed status, log weight and fanout,
net centroid, span and driver position. Ports supply fixed context rather than
movable macro units. Pin-to-net attention forms learned net tokens; net-to-macro
attention returns endpoint-specific context. Sorted segmented softmax and sums
avoid pin-pair cliques and nondeterministic CUDA atomic accumulation. The new block
has memory linear in retained pin incidence at fixed hidden width; existing
local and global dense attention costs remain. One block communicates one
net hop, not arbitrary-depth long-chain reasoning.

`CrossNetPolicy` inherits the complete trained atomic encoder, global block,
coordinate decoder and value heads. Only its new residual output starts at
zero, preserving exact parent predictions before training. Schema-7 loading
is separate and strict; old schema-6 models and feedback remain readable.
`CrossNetEpisode` only adds routing observations. Proposal generation,
float32 placement conversion, repair, complete path bundles, fixed and bridge
protections, retained ancestry, canonical hierarchy edges, one-global-winner
selection and the **1%** ownership-change gate use the existing implementations.
Routing access does not authorize an ownership change. Decoder and search
quotas remain **32 learned + 32 coverage proposals, at most four scans**.

The controlled experiment starts each seed from its complete retained
`hierarchy_fix/20261127/experiment_complete/online_feedback/seed_{0,1}/policy.pt`,
rather than extracting only a pretrained encoder. Its three arms are:

1. Frozen parent with no further updates.
2. Parent continued with the existing full-policy exact-feedback training.
3. Parent plus one cross-net block, trained with the same feedback and updates.

Both training arms use fresh Adam with identical learning rate, 160 attempted
updates, seed, design-balanced batches, action sampling and post-update drift
checks. They replay the same 52 baseline/fresh observations plus that seed's 88 prior
online observations across 22 training designs. Recorded winner coordinates
reconstruct every state before adding pin context; exact state hashes and
float32 normalized macro inputs must match. Gain, feasibility, admission and
successful applied-coordinate labels stay unchanged. This is an off-policy
architecture ablation on existing exact-feedback replay, not new on-policy
RL collection or a faithful implementation of another RL algorithm.

Each seed sees **77,351 query labels** on **140 observations** across 22 designs.
These represent **64 / 69 distinct recorded position states**, not 140 independent
floors. There are **56,107 / 56,065 legal labels** and **5,193 / 5,185 positives**.
Ownership-changing examples comprise **789 / 797 attempts**, **375 / 339 legal**,
and **zero qualifying positives**. The new routing layer does not manufacture
transfer rewards or remove this measured coverage limitation. Counts are in
`ml_data/hierarchy_cross_net/20261127/experiment/data_audit.json`.

Each seed must improve the reused five-design IBM validation mean by **more
than 1e-6 over both its frozen parent and matched continuation**. Both seeds
must pass to retain the extension. Selection is written before the four-design
commercial retest; those designs were observed in the preceding experiment and
are explicitly not a new sealed holdout. Every evaluated floor receives fresh
native scoring, fixed-coordinate checks and complete hierarchy audits. Sources,
parents, feedback and captured inputs are fingerprinted and preserved. A warm
five-repeat XL encoder timing synchronizes CUDA; it is a component measurement,
not an end-to-end speedup claim.

```bash
uv run python test/diagnostic/run_hierarchy_cross_net.py \
  --inputs ml_data/hierarchy_gnn/20261126/baseline \
  --designs ml_data/hierarchy_fix/20261127/designs \
  --parent ml_data/hierarchy_fix/20261127/experiment_complete \
  --out ml_data/hierarchy_cross_net/20261127/experiment
```

The thirteen new checks cover CPU/CUDA dense-reference attention and gradients,
remote endpoint differences despite unchanged hierarchy means, port context,
all-pin high fanout, empty incidence, unchanged nonincident macros, exact parent
identity, strict loading and feedback round trips, full/frozen training and
exact-state replay validation, and bounded topology reuse with bitwise equal
CPU/CUDA optimizer updates for both ordinary and tiled attention. All **130**
focused checks pass. Full-policy fitting caches only immutable group/adjacency
layouts, keyed by membership, edges and weights, with at most **32 million
cached attention pairs**. Geometry and learned activations remain fresh; the
cache is discarded after fitting. Native inference keeps its existing cache.

The first uncached attempt was interrupted during its first continuation fit,
before a trained arm was evaluated or selected. Its source snapshot, five frozen
native outputs and log remain under `attempt_uncached/` and
`attempt_uncached.log`; no partial weights enter the restarted run. A CPU
profile of one fixed eight-state update attributes about 9.1 of 16.3 seconds to
repeated topology construction. The matched warm replay then measures **15.9987
→ 7.5040 seconds** with cached topology and **bitwise identical weights and Adam
state**, losses and drift. This is one component/update check, not an end-to-end
training-speed guarantee. Source hashes and exact work are in
`../ml_data/hierarchy_cross_net/20261127/layout_cache_benchmark.json`.

The completed experiment **drops both cross-net checkpoints from selection**.
The previous schema-6 parents remain retained; seed 1 remains preferred by its
previous validation mean. The implementation and rejected weights stay offline
for reproducibility. Neither production nor the earlier budgeted PPO is changed.

| Five-design native validation mean | Seed 0 | Seed 1 | Candidate exact scores, 0 / 1 |
| --- | ---: | ---: | ---: |
| Frozen retained parent | 1.2288476474 | 1.2287581605 | 834 / 769 |
| Matched full-policy continuation | 1.2288534967 | 1.2288455692 | 803 / 799 |
| Continuation plus cross-net block | 1.2289303866 | 1.2288883344 | 799 / 771 |

Both cross-net seeds lose to both their frozen parent and matched continuation.
Their validation-mean gains against the stronger reference are **−0.0000827393 /
−0.0001301739**. All four fits accept **160/160 updates**, so rejected optimizer
steps do not explain this result. The new block contains **9,184 parameters**;
its residual output weight norm reaches **0.20805 / 0.20821**, and the inherited
encoders also change. Zero initialization therefore did not leave the new path
inert. CPU/CUDA endpoint and gradient checks demonstrate communication, but this
training trial does not establish a proxy benefit from that extra context.

Selection was written before the commercial retest. It also regresses:

| Four-design native commercial mean | Seed 0 | Seed 1 | Candidate exact scores, 0 / 1 |
| --- | ---: | ---: | ---: |
| Frozen retained parent | 0.7150685744 | 0.7150714528 | 616 / 606 |
| Matched full-policy continuation | 0.7150541746 | 0.7151295241 | 584 / 581 |
| Continuation plus cross-net block | 0.7150734269 | 0.7151295252 | 586 / 584 |

The two commercial cross-net means lose to their respective parents; these
previously observed designs do not become a new sealed holdout. No fitting,
hyperparameter changes or model reselection follows their results. This is a
fixed-replay architecture test, not evidence that every cross-net architecture
or future on-policy training run must fail. Small independent state coverage,
missing qualifying transfer successes and action/model coverage limits remain.

All **54 primary native outputs** pass legality, zero hard overlaps, exact fixed
coordinates, complete active/child/parent contracts and ancestry audits. Exact
trace replay verifies every saved coordinate, per-proposal admission, and the
global best admitted winner. No ownership-changing move is retained. All
**147** fingerprinted sources/inputs and both original parents are unchanged
at completion; **16 current + 16 interrupted-attempt source archives** verify.
All four saved model/Adam states are finite and independently reload for native
evaluation. The original budgeted PPO hash also remains unchanged.

The XL encoder observation contains **2,820 macro nodes**, a largest local
component of **2,783**, and **4,531 selected nets / 33,985 pins**. Five-repeat,
CUDA-synchronized warm parent/cross-net encoder readings are **373.67 / 373.03 ms**
for seed 0 and **203.09 / 222.58 ms** for seed 1. In-process peak Torch allocation
is the same within each pair (**176.85 / 213.81 MiB** respectively); this includes
other live model objects and excludes non-Torch allocations. These variable
component readings do not establish lower end-to-end latency or GPU efficiency.
They also exclude observation construction and native scoring.

Records are under `ml_data/hierarchy_cross_net/20261127/experiment/`:
`summary.json`, `results.json`, `selection.json`, `data_audit.json`,
`trace_audit.json`, `artifact_audit.json`, model checkpoints, native placements
and source snapshots. The 130 focused checks include strict loading, exact
initial parent identity, routing/port sensitivity, deterministic gradients and
bitwise equal cached optimizer updates. The training layout memoization does
not repair the separate production `_last_pos_cache` rollback defect.

## 0.5% retraining and 21-design sweep (2026-11-28)

The requested retraining starts from both retained schema-6 parents, builds the
same schema-7 cross-net model, and uses the current **0.005** ownership-transfer
gate. Failed schema-7 weights from the preceding trial are not carried forward.
Local/global attention, sparse pin context, region margins, rigid complete units,
fixed/path/bridge protections and retained ancestor contracts stay unchanged.

Replay reconstructs each archived physical state, checks its state hash and
normalized macro coordinates, and recomputes admission labels from its exact
gain, feasibility, ownership flag and original before-score using the current
gate. The original files, executed actions, rewards and trajectory remain
unchanged. A stored source gate is preserved when known; unknown legacy metadata
stays unknown. Counterfactual labels do not pretend a newly admissible action
was executed in an old trajectory.

Each seed adds a fresh four-scan rollout on all **22 training designs**: twelve
IBM cases plus the ten existing fresh synthetic fixtures. Collection uses the
frozen starting parent, exploratory coordinates, **32 learned + 32 coverage
queries**, and source seed `HIER_RL_CROSS_FRESH_SEED + seed` (20261128 + seed).
Cross-net observations are captured even for the frozen parent. Fresh feedback
records its actual transfer gate; reused feedback preserves its source gate.
The 88 fresh observations per seed join the revalidated 140 archived
observations, giving 228 training observations per arm. Measured label and
distinct-position counts are recorded below.

Both continuation and cross-net arms receive identical mixed feedback, **160
attempted full-policy updates**, fresh Adam at **0.0001**, design-balanced
eight-state batches with up to 128 queries per state, and the existing post-step
0.02 drift bound. Immutable topology memoization retains its 32-million-pair
budget. Saved checkpoints reload independently and record effective settings
and fresh-feedback hashes. This is fresh interaction followed by guarded exact
counterfactual regression and successful-coordinate replay, without changing
the RL algorithm or collecting labels from validation/commercial designs.

The same five reused IBM validation designs determine the two-seed gate: each
new model must improve native mean proxy by more than 1e-6 over both its frozen
parent and matched continuation. Selection freezes before further evaluation.
The full IBM sweep combines these five outputs with twelve training-design
diagnostics for each frozen/cross-net seed. Coverage checks reject duplicates
or omissions across the **17 IBM designs**. All three arms also retest the four
commercial designs. This yields **102 primary native outputs**, with a
full **17 IBM + 4 commercial** comparison for each frozen/cross-net seed.
The aggregate IBM mean includes training designs and is not a generalization
score. Commercial designs are also previously observed retests. Neither result
participates in checkpoint selection.

Each retained output must pass fresh scalar scoring, zero hard overlaps, exact
fixed positions and the complete original/revised hierarchy and ancestry audit.
Original inputs, models, code and generated feedback are fingerprinted; dated
archives remain unchanged. The run records under
`ml_data/hierarchy_cross_net/20261128/experiment/` using:

```bash
uv run python test/diagnostic/run_hierarchy_cross_net.py \
  --inputs ml_data/hierarchy_gnn/20261126/baseline \
  --designs ml_data/hierarchy_fix/20261127/designs \
  --parent ml_data/hierarchy_fix/20261127/experiment_complete \
  --out ml_data/hierarchy_cross_net/20261128/experiment
```

The completed native proxy means are below; lower is better.

| Split / arm | Seed 0 | Seed 1 |
| --- | ---: | ---: |
| Validation, frozen parent | 1.2288476474 | 1.2287581605 |
| Validation, matched continuation | 1.2288887070 | 1.2288761995 |
| Validation, cross-net | 1.2287755679 | 1.2289189731 |
| Full IBM (17), frozen parent | 1.2055532518 | 1.2054005090 |
| Full IBM (17), cross-net | 1.2056492536 | 1.2056492384 |
| Commercial retest (4), frozen parent | 0.7150685744 | 0.7150714528 |
| Commercial retest (4), matched continuation | 0.7150532960 | 0.7150771389 |
| Commercial retest (4), cross-net | 0.7150594301 | 0.7150714399 |
| All 21, frozen parent | 1.1121275989 | 1.1120044983 |
| All 21, cross-net | 1.1122035729 | 1.1122058482 |

**Drop the retrained cross-net checkpoints from selection.** Seed 0 improves
validation by 0.0000720795 against its stronger control, but seed 1 regresses by
0.0001608126. The predeclared two-seed rule fails. The full IBM mean also
worsens on both seeds; the commercial means are effectively unchanged.
Selection stays with the original schema-6 parents in
`ml_data/hierarchy_fix/20261127/experiment_complete/online_feedback/`, with
seed 1 preferred by the reused validation fold. The four new fitted checkpoints
remain archived for inspection. No production model is promoted.

All **640/640 updates** across the four fits are accepted. The maximum accepted
post-step drift is 0.0001308618, below the 0.02 limit. Existing encoder weights
change with L2 distance 0.7800–0.8290, and each new 9,184-parameter cross-net
block develops a nonzero output weight norm (0.2318 / 0.2360). The failed gain
gate therefore cannot be attributed to skipped optimizer updates or a residual
block that stayed identically zero. This does not establish why more training
would or would not help.

Fresh collection produces **44 episodes, 176 observations and 11,264 proposed
queries**. Each seed trains on 82,983 query labels after adding replay:

| Training data | Seed 0 | Seed 1 |
| --- | ---: | ---: |
| Fresh positive labels | 122 | 99 |
| Total positive labels, including replay | 5,315 | 5,284 |
| Distinct recorded physical states | 102 | 105 |
| Fresh ownership proposals / legal | 877 / 460 | 820 / 403 |
| Fresh qualifying ownership labels | 0 | 0 |
| Best legal fresh ownership gain, relative proxy | 0.0443387% | 0.0270599% |

Recomputing archived labels at 0.5% changes **zero admissions**, and replay also
contains zero qualifying ownership examples. The strongest fresh legal transfer
is still more than eleven times below the 0.5% requirement. Lowering the gate
from 1% did not create positive transfer supervision in these sampled states.
All 18 frozen-parent validation/commercial outputs also preserve exactly the
old 1% coordinates. Fresh interaction and replay changed together in this
trial; this is not a gate-only ablation or proof that ownership changes cannot
help on other states.

All **135 focused tests** pass. All **102 native outputs** pass fresh scalar
proxy, legality, zero hard overlaps, exact fixed coordinates and complete
original/revised hierarchy and ancestry checks. Post-run trace replay verifies
every coordinate, admission threshold and globally best admitted winner.
The sweep proposes 25,992 queries, uses 16,097 candidate exact scores, and
retains 248 relocations and 84 swaps across all arms, with **zero ownership
changes**. These are pooled diagnostic counts, not one placement trajectory.
The artifact audit verifies 147 source/input fingerprints, 16 source snapshots,
46 generated-feedback files, finite model/Adam states and unchanged prior
checkpoints, including the earlier budgeted PPO model.

The [results table](../ml_data/hierarchy_cross_net/20261128/experiment/results.md),
[42 seed/design comparisons](../ml_data/hierarchy_cross_net/20261128/experiment/sweep.csv),
and `summary.json`, `artifact_audit.json`, `data_audit.json`, `trace_audit.json`
in the same directory record the complete sweep. The full IBM aggregate
includes twelve training designs; validation and commercial families are reused.
These results refine fixed captured floors and are not an end-to-end production
run or a quality/runtime frontier claim. The last production IBM mean remains
1.2059280983, 17/17 valid, with no new production sweep in this task.

## Iterative transformer repair (2026-11-28, active)

The next offline work addresses all six identified issues: repeatable native
quality, independent training/evaluation coverage, qualifying ownership-transfer
feedback, coordinated search, endpoint-specific routing context, and paired
whole-rollout scaling. The complete requirements and unchanged protections are
frozen in `ml_data/hierarchy_repair/20261128/protocol.json`. The goal remains
active until these requirements have direct evidence. Passing a component test
or one reused validation seed does not complete it. Schema-6 parents stay
selected. No learned model enters production; separately verified hard-legality
corrections discovered during fixture capture are described below.

Current issue ledger (2026-11-29):

| Issue | Current evidence and remaining gap |
| --- | --- |
| Ranking and retained quality | Earlier wide/dense continuation and priority trials fail native gates. The pressure residual improves recorded training coverage and both owner/synthetic folds, but fails IBM seed 1 by +0.0001087507 against its parent. Gain-only and probability component rankings give no repeatable repair. Original parents stay selected. |
| Independent generalization | Twenty-six additional training floors are captured and enter the completed 48-design trial. All ten observed synthetic validation floors are now reused; ten reserved synthetic tests remain sealed. These remain existing generator regimes, with no new commercial family or accepted generalization gain. |
| Ownership credit | Recovery supplies 94 qualifying outcomes on five training netlists/seven private states. The unselected pressure residual now includes five positive ownership queries per seed on recorded pools; native validation still commits none. All recovery ownership outcomes lose to exact undo. Learned native reassignment/generalization remains unproven. |
| Coordinated proposal coverage | The earlier equal-budget trial admits none of 768 extra proposals. A later training-only pressure-ranked probe admits 46/6,256 additional patches across 391 states, with six beating their stored atomic oracle and zero ownership gains. Two native witnesses pass complete contracts, but their improving single-unit subsets reach equal or better quality. Learned selection and equal-budget gains remain unproven. |
| Endpoint routing context | Cross-net, centroid and raw pressure rules fail native gates. The frozen-parent pressure residual completes 640 guarded updates and passes both owner/synthetic seeds; IBM seed 1 defeats its keep gate. All 87,268 training-query features and the first 120 native outputs independently pass; the full 180-output audit is running. No checkpoint is selected. |
| Memory and latency | Streaming bounds candidate storage and lowers XL RSS, but v3 fails repeated IBM10 latency; default remains materialized. The isolated sparse CPU pressure cache matches all 87,268 training queries, 133,024 policy query/model pairs and 3,902,602 complete XL catalog rows. Paired whole-rollout quality/latency remains unmeasured. Earlier eager/compiled costs do not measure this cache. |

The first diagnostic, `diagnose_hierarchy_atomic.py`, measures the retained
priority head on the exact recorded proposal coordinates from training designs
only. Learned and uniform selection share the existing floor-wide proposal
budget and distinct-source rule. It reports admitted oracle gain, selected gain,
top-ranked legality/admission and short-prefix gains. Summary means weight
designs equally. Unqualified ownership gains never enter the admitted oracle;
the unchanged floor remains the fallback. This isolates recorded-pool ranking,
not coordinate generation, unseen-state generalization or native rollout quality.
The output fingerprints its checkpoint, script and feedback; it never edits them.

```bash
rtk uv run python test/diagnostic/diagnose_hierarchy_atomic.py \
  --checkpoint ml_data/hierarchy_fix/20261127/experiment_complete/online_feedback/seed_0/policy.pt \
  --feedback ml_data/hierarchy_fix/20261127/experiment_complete/feedback \
             ml_data/hierarchy_fix/20261127/experiment_complete/fresh_feedback \
             ml_data/hierarchy_fix/20261127/experiment_complete/online_feedback/seed_0/experience \
             ml_data/hierarchy_cross_net/20261128/experiment/seed_0/fresh_feedback \
  --out ml_data/hierarchy_repair/20261128/ranking_seed_0.json
```

Use the recorded Python 3.10/Torch 2.4.1 environment above for native-compatible
checks. Two small verification cases cover gate-aware regret and equal design
weighting. Training changes follow measured errors one at a time, with unchanged
two-seed native selection and complete contracts.

Both retained seeds complete the recorded-pool probe on 228 observations each.
Equal-design mean admitted selected gain is **0.0000639755 / 0.0000704614** for
learned selection, versus **0.0000682425 / 0.0000720675** for the fixed-seed
uniform control. Their admitted oracle means are **0.0001168818 /
0.0001207067**. The large original catalogs account for the selection gap;
most later observations already contain only 64 queried proposals. Uniform
top-prefix ordering is also a fixed diagnostic draw, not an estimated expected
policy return. Both JSON outputs and the exact probe source are preserved under
`ml_data/hierarchy_repair/20261128/`; this is evidence for a priority-training
trial, not a new placement result.

A subsequent per-design summary of the same recorded pools finds learned
selection better/equal/worse than the fixed uniform draw on **3/11/8** designs
for seed 0 and **4/11/7** for seed 1. Thus the measured deficit also exists on
training states; it is not evidence solely about unseen-state generalization.
These remain fixed-draw comparisons without a confidence interval for expected
uniform return. See `priority_probe/ranking_distribution.json`.

`run_hierarchy_repair.py` starts both retained schema-6 parents and compares
their frozen native outputs with two **160-update** head continuations. Both
arms freeze the shared encoder/global block, train coordinate and value heads,
use identical design-balanced eight-state/128-query batches and fresh Adam,
and retain the existing post-step drift checks and full optimizer rollback.
The single experimental change adds the existing `gain_ranking_loss` to the
actual selection priority, with unqualified/illegal outcomes assigned zero
admitted gain. `HIER_RL_FIX_RANK_WEIGHT` stays **0.0** by default; this trial
compares **0.0 versus 1.0**. Earlier rejected ranker results remain historical;
this is a new atomic-priority experiment with its own native keep/drop gate.

Each saved policy reloads independently for the same five reused validation
designs. Both seeds must improve by more than 1e-6 over both frozen parent and
matched head continuation. Inputs, original models, feedback and current source
are fingerprinted and copied where appropriate. The completed run is archived
under `ml_data/hierarchy_repair/20261128/ranking_trial/`:

| Native five-design mean proxy | Seed 0 | Seed 1 |
| --- | ---: | ---: |
| Frozen parent | 1.2288476474 | 1.2287581605 |
| Matched head continuation | 1.2288739448 | 1.2287870631 |
| Admitted-priority ranking | 1.2287925148 | 1.2289137628 |

**Drop the ranking trial.** Its seed-0 gain is 0.0000551325, but seed 1 loses
0.0001556022 against its stronger reference. Original parents remain selected;
all four fitted checkpoints stay archived. All 30 native outputs pass scalar,
fixed-coordinate, zero-overlap and complete original/revised contracts. The
artifact audit verifies 17 snapshots plus 166 original source/input/model hashes;
an additional full native-source snapshot is linked in `native_source_audit.json`.
The seed-0 recorded-pool probe improves top-16 gain from 0.0000151820 to
0.0000323646 but still loses to uniform selection at the complete selector
budget. Better recorded-pool fitting alone has not passed repeatable native quality.

Independent data preparation uses `prepare_hierarchy_repair_designs.py`. It
reuses the existing generator in a new `ml_data/` tree and freezes **12 new
training, six validation and six reserved test instances** before learned-model
evaluation. Six regimes vary 8–64 hard macros, obstacles, ports, aspect, density
and routing; every draw has its own generator seed and netlist. All 48 input
hashes verify, all 24 netlists are distinct, and none matches the preceding
fixture set. These are independent instances from known generator regimes,
not a new commercial test family. `capture_sources` preserves existing baseline
records and refuses to overwrite a saved capture. Only training and validation
floors receive production baseline captures at this stage; the learned test
split remains unopened. The final usable capture tree is `validated_designs/`;
it preserves all twelve training captures byte for byte and records the
six validation recaptures after the hard-audit correction below. All eighteen
baseline outputs independently pass fresh scalar scoring, exact fixed positions,
zero hard overlaps and complete original/revised hierarchy contracts.

```bash
rtk uv run python test/diagnostic/prepare_hierarchy_repair_designs.py \
  --out ml_data/hierarchy_repair/20261128/designs
rtk uv run python test/diagnostic/collect_hierarchy_repair_feedback.py \
  --designs ml_data/hierarchy_repair/20261128/designs \
  --parents ml_data/hierarchy_fix/20261127/experiment_complete/online_feedback \
  --out ml_data/hierarchy_repair/20261128/fresh_feedback
```

The collector requires all training captures, excludes validation/test names
from parent training history, and uses the original retained parents to gather
four-scan exploratory counterfactuals on training floors only. Each final output
is saved and independently native-scored, including fixed positions, zero
overlaps and complete original/revised contracts. The 0.5% transfer admission
rule stays unchanged. New feedback records its source gate and complete source,
input and parent hashes. Both seeds complete twelve training episodes, with
**2,048 queried proposals each** and **10 / 6** admitted positive labels. All
24 saved native outputs pass the complete checks. The audit verifies 86 source
snapshots and 51 original input/model hashes. `ownership_coverage.json` finds
**zero structurally transferable units on all twelve new training floors**,
so there are zero ownership queries or positive transfer labels. Independent
instances alone do not solve this operator-coverage limitation. Subsequent
ownership work must find eligible training states under the existing ancestry
protections and 0.5% gate; new validation/test designs stay excluded from fitting.

An isolated selector prototype also avoids Python membership filtering when
the tested-query set is empty. On the identical **3,771,034-query / 2,741-unit**
XL pool, four alternating paired CPU runs take **5.731–6.524 s** before versus
**1.458–1.596 s** after. Every chosen index and updated tested set is identical;
nonempty tested sets and the uniform branch also match. Priorities are a fixed
synthetic vector on the real pool. `selection_probe.json` and its source
snapshots record this component check. The shared selector adopts the change
after the training trial completes. Eight subsequent ABBA native replays return
**bitwise identical coordinates** to both their controls and the original frozen
outputs, with identical exact work and complete contracts. Whole four-scan
replay median times are **5.6377 → 5.3605 s** on IBM06 and **30.0551 →
28.0050 s** on IBM10 (ratios **0.9508 / 0.9318**). This is a paired offline
replay improvement, not an end-to-end production placement speedup. The remaining
quadratic proposal/attention costs and memory limits remain open.

Fixture capture also exposes a production final-audit defect: a hierarchy-passing
candidate with overlapping hard macros can outrank its legal saved checkpoint
because hard validity was absent from `audit_passed`. The final transaction now
requires hard legality as well as every original hierarchy limit, restores a
legal checkpoint even when its proxy is higher than an illegal candidate, and
raises rather than returning an illegal floor if no checkpoint can be restored.
The original failing capture is preserved. On the unchanged validation input,
the invalid 0.9847477 output becomes a legal 0.9852872 checkpoint; this is a
legality correction, not a proxy improvement claim.

The IBM smoke additionally exposes a precision mismatch in the internal
float64 center-distance check after final float32 tile conversion. Shared
`hard_api_legal` now uses exactly the evaluator's float32 corner arithmetic for
complete hard audits, including bounds and finite values. Diagnostic affected-pair
checks reuse it without changing their signatures or masks. Valid rounded box
contacts remain legal; real overlaps remain rejected. Four focused regression
cases cover rollback and API-precision agreement. Source parsing now uses
Python source bytes or explicit UTF-8 so locale changes cannot break the broad
verification run. Runtime-configuration checks explicitly permit only the three
existing literal cuBLAS workspace assignments, with no placement env overrides.
All **277 verification checks** pass; fresh production smoke checks cover the
original failed floor and IBM06/IBM10. This does not repair `_last_pos_cache`.

Those three native smokes complete at **0.9852871702 / 1.2180117248 /
1.1999351417**, all legal with complete contracts. They use ordinary guards and
are not a paired production-quality comparison. The broad repair objective
remains active. The next training-only pilot predeclares six additional draws
with 8/16/32 hard macros and two-hard net communities, seeking actual transferable
units before collecting more ownership labels. Every draw is archived regardless
of eligibility. The six reserved test instances and all admission/ancestry masks
stay unchanged. Its frozen configurations are in `transfer_training_plan.json`;
the completed capture is under `transfer_designs/` with its source snapshot.
Two of six fixed draws contain eligible complete singleton units: the 8-hard
second draw has eight hard/eight soft eligible units, and the 32-hard first
draw has 31 hard/39 soft eligible units. Every draw stays in the training set;
none is discarded for being ineligible. Both retained parents complete the
six-floor exploratory collection under `transfer_feedback/`, producing **7 / 4**
admitted labels and **zero qualifying transfers**. All twelve saved outputs pass
fresh native scoring and complete contracts. Eligibility alone has not supplied
the missing ownership teaching signal.

`hierarchy_joint.py` and `run_hierarchy_joint.py` test coordinated proposal
coverage before further fitting. Both arms use the same frozen original parent
and the original primary selection (up to 64 queries). The atomic control adds
up to sixteen queries using the existing learned/coverage selector; the variant
adds up to sixteen compositions or slot cycles, with the source constant
`HIER_RL_FIX_JOINT_PROPOSALS=16`. Additional atomic selection has a separate RNG
copy, so it does not advance the primary selector's RNG. First-floor primary
queries match; subsequent scans can differ after retaining different winners or
testing different atomic rows. Four scans remain the episode ceiling.

Compositions combine disjoint existing model proposals for two to four complete
units, separately for fixed ownership and reassignment. Three/four-unit cycles
exchange complete-unit centers within one existing partition. Every primary
source can seed the bounded proposed pool; model priorities, without exact
rewards, order each family, and round-robin family selection bounds extra work.
Coordinates are rounded to float32 before the full existing legality/rigidity,
region, fixed/bridge/path/bundle, ancestry and contract gates. No membership mask
or numeric limit changes. Compound ownership proposals must improve the current
whole-floor exact proxy by at least **0.5%**; individually subthreshold atoms
do not acquire individual positive labels from a combined win.

The common atomic transaction scores all proposals against one floor snapshot,
then freshly scores and commits its best admitted winner. Separate joint trace
rows store coordinates, assignments, legality and exact gains; an extra winner
has `action=-1` plus `extra_action`, preserving individual label semantics.
`save_feedback` refuses to export joint episodes as schema 6. The frozen-model
pilot evaluates only the six new training floors, saves every native output,
and fingerprints all source/input/model files under `joint_transfer_pilot/`.
This measures bounded search coverage; it does not establish learned joint
selection, generalization, a better production placer, or a latency improvement.
Five new regression cases and the atomic/cross-net suites pass **44 focused
checks**, covering joint credit, below/above-gate compound transfers, conflicts,
pre-score legality, deterministic bounds and complete bundle rigidity.

The completed coordinated pilot is **dropped from selection**:

| Native six-training-floor mean | Seed 0 | Seed 1 |
| --- | ---: | ---: |
| Extra atomic queries | 1.1288013283 | 1.1289484879 |
| Compound/cycle proposals | 1.1290830423 | 1.1289972684 |

All 24 native outputs pass the complete original/revised contracts, fresh scalar
score, fixed coordinates and zero overlaps. First-snapshot primary query rows,
gains and legality match in both arms on every floor. Across both seeds, **768**
extra proposals yield **551 legal but zero admitted improvements**. Only 15 of
40 compound transfer proposals are legal; all lose proxy. The exact artifact
audit preserves 109 source snapshots. The original atomic path independently
replays IBM06 before/after the transaction refactor with identical coordinates,
traces and all 231 candidate exact scores (`joint_default_replay/`). No latency
or generalization gain is claimed.

`run_hierarchy_transfer_coverage.py` then isolates the narrow external decoder
without fitting or querying a model. It expands every structurally eligible
external relocation to all **25 cell centers** and retains every eligible pair
swap from the original pool, all against one fixed baseline per floor. Original
admission/protection/contract gates remain unchanged. The completed six-floor
probe scores **8,427 proposals**, of which **4,890 are legal**, but none has a
positive gain, even before the 0.5% threshold. The best legal gains are
**−0.0012181347 / −0.0006505745** on the two eligible floors, against required
gains **0.0049207466 / 0.0064427202**. All six final native outputs remain the
baseline and pass complete checks. This is evidence about a bounded geometric
pool, not proof of continuous optimality. The probe's first invocation stops
before scoring due to a missing episode reset; that directory is preserved.
The corrected run, exact labels and source snapshots are under
`transfer_mode_coverage_complete/`. A sixth small regression checks all modes
and unchanged structural masks; the full verification suite now passes **283
checks**. The open production rollback-cache defect remains separate.

The next independent-data trial uses `run_hierarchy_data_trial.py`. It retains
the schema-6 architecture, original loss and default four-scan/64-query search.
Both original parents receive two **160-update full-policy** continuations with
fresh Adam, design-balanced sampling, measured drift and complete optimizer
rollback. The control uses the same archived/relabelled feedback as the earlier
repair trial. The variant adds the twelve independent training floors and all
six transfer-pilot draws, regardless of eligibility; their retained-parent
feedback contributes eighteen new design IDs. Expanded 25-mode oracle labels
do not enter this trial. Cumulative policy/encoder exclusions include every
training design actually used.

All four fitted checkpoints are saved and fingerprinted **before any model
result opens the six new validation floors**. Native comparisons include the
frozen parent, its uniform-selector control and matched old-data continuation.
Each seed must improve over its strongest reference by more than 1e-6. Only a
two-seed pass proceeds to the reused five-design validation stage with the same
gate. The separate six-instance test split remains sealed until selection
freezes after both stages. The two new validation evaluations are independent
instances from known generator regimes, not a new commercial family. Original
parents remain selected throughout this experiment; the trial is not a
production promotion. Source/input hashes, fitted Adam states, native outputs
and keep/drop decisions belong under `independent_data_trial/`.

The completed trial freezes all four checkpoints before the first validation
model result. All **640 updates** are accepted under the original drift guard.
All **48 native outputs** pass legality, fixed coordinates, fresh scalar scoring
and complete original/revised hierarchy contracts. First-use validation means:

| Six-design mean proxy | Seed 0 | Seed 1 |
| --- | ---: | ---: |
| Frozen learned parent | 0.8763158124 | 0.8763124805 |
| Frozen uniform selector | 0.8761764214 | 0.8761885062 |
| Matched old-data continuation | 0.8763288873 | 0.8762742145 |
| Independent-data continuation | 0.8762643993 | 0.8762577096 |

Additional data improves both learned parents (**0.0000514131 /
0.0000547709**) and both matched continuations, but **fails the preregistered
uniform-reference gate** by **0.0000879779 / 0.0000692034**. Drop these weights
from selection. The reused IBM stage does not run, and the six reserved test
instances remain unopened. Original parents stay selected; the newly observed
validation fold is now reused for any subsequent diagnosis. Source/input and
four-checkpoint hashes verify; the complete audit is in `summary.json`.

The independent `hierarchy_stream.py` capacity prototype keeps all ordered
queries without materializing the quadratic catalog, its full priority vector
or all decoded points. Candidate phases and legal-box filtering match the
original generator. Inference batches retain the exact original chunk shapes,
including the separate appended refinement phase. Each source stores its best
available row/point and counts for eight operation kinds. External midpoint
rows retain the same two stable-priority refinements per source, independent of
the tested set. Global learned selection uses the original lexical tie order.
Group/unit jitter and within-kind random ranks consume exactly the original RNG
sequence. A second iterator pass locates coverage choices and re-scores their
original full chunks, preserving coordinate-head batch arithmetic. The first
pass always scores every candidate, including the tail.

The follow-up removes most second-pass inference: all local-mode and appended
refinement coordinates are cached in linear storage, along with the two chosen
external midpoints per source. Pair swaps return exact float64 partner centers;
the selector checks that contract on every scored chunk before reusing it.
Only a chosen uncached external midpoint needs full-chunk inference replay.
Structured integer-row membership replaces Python tuple hashing within bounded
chunks. Neither change alters the scored pool, RNG sequence, query priorities
or coordinate arithmetic. The explicit CPU/CUDA swap-center checks bring the
equivalence suite to **34 passing cases**. This revised prototype still awaits
its native replay and uncontended latency evidence.

Candidate state is bounded by units, eight kind counters per unit, configured
inference chunks and up to 48 appended rows per source; time remains quadratic
in the pool. This does not bound the separate observation matrices or local
attention. Uniform random permutation and exploratory training retain the old
path. Thirty small checks cover complete ordered generation, tied priorities,
partially/fully tested pools, exact points, RNG/tested-set equivalence and real
CPU/CUDA policy inference; two further cases explicitly retain a late source
and cover zero coverage quota, for **32 checks**. `run_hierarchy_stream.py` records one warmed native
replay in a fresh process, with process peak RSS, CUDA allocation, complete
contracts, source/input snapshots and explicit model-row replay overhead.
Native pairs and memory/latency comparisons are under `stream_native/`.
Concurrent training prevents an uncontended latency claim from the initial
checks. No source fingerprinted by the independent-data trial changes,
and the streaming path is not adopted from component tests alone.

Initial CPU native pairs on IBM06 and the 2,741-unit XL fixture reproduce every
coordinate, trace row and exact-score count (241 / 206 candidate scores).
The XL streamed path evaluates about 3.90 million rows per scan while process
peak RSS drops **1,990,036 → 1,211,640 KiB** (ratio **0.6089**); its state retains
the complete pool's selection result. IBM06 does not show a process-memory
reduction. The initial streamed CPU replays are slower under concurrent training
and replay load, so **do not adopt this prototype** from its capacity result.
Both XL CPU jobs finish before an attempted resource-pressure stop matches any
process; no signal is sent and their original-source results remain verified.
CUDA replay checks and removal of redundant coverage replay work remain next.
`availability_probe.json` separately compares integer-row membership on a
500,000-row synthetic pool: four alternating pairs preserve every mask and
reduce the component time from 0.590–0.678 s to 0.209–0.225 s. This component
candidate is not yet adopted and does not establish whole-rollout speed.

The revised cached-point CUDA XL pair is also bitwise identical in coordinates,
traces and exact work. Peak process RSS is **2,688,812 → 1,760,316 KiB** (ratio
**0.6547**), and coverage re-inference falls to **0 / 27,290 / 10,911 / 19,103**
rows over its four 3.90-million-row scans. Initial whole-replay times are
117.47 versus 92.12 s, but background conditions differ, so this is **not a
paired speedup claim**. `run_hierarchy_stream_pairs.py` next runs a serial ABBA
protocol, stopping other research compute and using fresh child processes with
one complete warmup each. Both opposite-order ratios must be below one, every
coordinate/trace/exact counter and native contract must match, and source/input
hashes must be identical. XL seed 0 must pass before the same IBM10 seed-1
comparison runs. `stream_paired_protocol.json` freezes this gate; the prototype
is not adopted before both cases pass. Uniform/exploratory search and all
production behavior remain outside this change.

`diagnose_hierarchy_priority.py` tests a separate training-only saturation
hypothesis on **228 recorded observations per seed**. It replaces only the
bounded `tanh(gain)` term with stable `log(softplus(gain))`, preserving the
recorded raw actions and their deterministic repair outcomes. Both selected
admitted means remain exactly **0.0000639755 / 0.0000704614**, still below
fixed-draw uniform **0.0000682425 / 0.0000720675**. No gain prediction falls
below −2; their ranges are approximately **[−0.9991, −0.3653] /
[−1.0509, −0.3479]**. Reject saturation as the explanation; no new ranking rule,
training update or native candidate is selected from this probe.

Recorded oracle regret is split into the best admitted query within selected
declared sources and the best admitted query over the entire recorded pool.
Missed declared-source regret is **0.0000394409 / 0.0000395235**; the remaining
query-choice regret inside selected sources is **0.0000134654 / 0.0000107218**.
The source share is **74.55% / 78.66%**. These are recorded-pool upper bounds;
"source" means the query's anchor, not all units touched by a swap, and the
analysis does not measure continuous-coordinate or global proposal coverage.
No validation labels enter fitting. Read-only repair-budget diagnosis on the
now-reused validation fold also fails to isolate repair no-ops as the main
parent/uniform gap: the parents have fewer such first-scan no-ops than uniform.
Both continuations increase no-op counts, so that remains a secondary training
diagnostic rather than an established root cause. All **320 verification checks**
pass, including two priority/regret cases and the opposite-order latency gate.

The first uncontended XL ABBA run **rejects cached streaming v2**. Materialized
times are **74.2060 / 69.4608 s** and streamed times **73.9146 / 77.3235 s**.
Opposite-order ratios are **0.9961 / 1.1132**, median **1.0527**. All four
coordinates, complete traces, exact counters, source/input hashes and native
contracts match, but the latency gate fails; the seed-1 case does not run.
Memory improvement alone does not select this version.

The v3 follow-up removes provably unused inference work. `AtomicPolicy.forward`
computes coordinate residuals for swaps, then replaces their points with exact
partner centers before evaluating the value head. On **pure-swap chunks of the
exact original policy class**, the streaming selector directly builds those
unchanged value features and skips the coordinate head. Mixed chunks and custom
policies keep the original route; full forward outputs and all training code
remain unchanged. Six CPU/CUDA cases at **1 / 17 / 8,192 rows** compare every
priority/point bit and assert that the coordinate head is never called. The
stream suite now passes **40 cases**; the full suite passes **326 checks**.
The subsequent source-run maximum reduction also re-passes all forty stream
cases and retains the original lexical tie order without sorting each full
query chunk. It does not drop any source or query tail.

A component-only ABBA check on one repeated synthetic observation with selected
parent weights evaluates 32 batches of 8,192 pure-swap rows per block: full
forward takes **0.1593 / 0.1629 s**, direct swap scoring **0.0783 / 0.0833 s**,
with every priority and point identical. These are not native whole-rollout
gains. `stream_paired_v3_protocol.json` repeats the original serial native gate
under `stream_paired_v3/`, starting with XL seed 0; IBM10 seed 1 runs only after
that pass. No default path or checkpoint is promoted from these checks.

The completed v3 gate **drops streaming from adoption**. XL seed 0 passes:
materialized **90.9469 / 89.6151 s**, streamed **74.1307 / 72.8543 s**, ratios
**0.8151 / 0.8130**. IBM10 seed 1 fails: materialized **26.7453 / 37.4403 s**,
streamed **42.1558 / 31.5188 s**, ratios **1.5762 / 0.8418**. All eight outputs
retain bitwise coordinates, complete traces, exact counters, native contracts
and source/input hashes. Host variability and the mixed IBM10 directions do
not establish a general speedup. IBM10 scans about 686,000 rows rather than
XL's 3.90 million and repeats 24,576–40,960 coverage-head rows; these work
counts alone do not isolate the timing cause. The bounded-memory prototype
remains available for research; default atomic rollout stays materialized.

The next registered single-change trial is **admitted-improvement regression**.
The unchanged gain head currently fits signed legal exact gains; the variant
targets exact gain only for admitted proposals, and zero for other legal
queries, including positive transfers below the original 0.005 threshold.
Illegal-query masking, feasibility/admission losses, positive coordinate
imitation, inference priority and candidate selection remain identical.
`HIER_RL_FIX_ADMITTED_GAIN=False` preserves existing fitting; only
`run_hierarchy_data_trial.py --admitted-gain` enables the target for its variant.

Both seeds start from the original selected schema-6 parents. Both signed and
admitted arms use the same forty training designs, design-balanced sampling,
160 full-policy updates, fresh Adam, measured drift and full rollback. No
failed checkpoint supplies initialization. All four fits and their hashes
freeze before scoring the now-reused six independent validation designs.
Each seed must beat the strongest of its parent, uniform selector and matched
signed-gain continuation by more than 1e-6 mean native proxy, with complete
scalar, legality, fixed and original/revised contracts. Only a pass opens the
reused five-design stage. The six reserved tests stay sealed. This changes one
training target; it does not establish that target mismatch causes the
recorded source regret. Protocol: `admitted_gain_protocol.json`.

Preflight passes all **327 verification checks**, including an explicit check
that the experimental target changes only gain regression, ignores losses and
unadmitted positive transfers, and still responds to admitted gain magnitudes.
Both signed-gain controls reproduce their archived independent-data references'
weights, Adam states and full 160-update histories exactly. Those archives are
read only for comparison and supply no initialization.

The completed admitted-target trial is **dropped**. All **640/640 updates**
are accepted, and all four checkpoint hashes freeze before validation.

| Reused six-design native mean proxy | Seed 0 | Seed 1 |
| --- | ---: | ---: |
| Frozen parent | 0.8763158124 | 0.8763124805 |
| Uniform selector | 0.8761764214 | 0.8761885062 |
| Matched signed-gain continuation | 0.8762643993 | 0.8762577096 |
| Admitted-gain continuation | 0.8762900960 | 0.8762977277 |

The variant loses **0.0000256967 / 0.0000400181** against matched signed fitting
and **0.0001136746 / 0.0001092215** against uniform. All **48 native outputs**
pass fresh scalar scoring, exact fixed positions, hard legality and complete
original/revised contracts. All **115 source / 208 input** fingerprints and all
four frozen checkpoint hashes verify. The reused IBM stage does not run;
reserved-test model runs remain zero. Original schema-6 parents stay selected,
and signed-gain fitting stays default. The experiment is reproducible with its
archived source snapshot under `admitted_gain_trial/`; no failed weights become
initialization. This single target change is ineffective under the measured
protocol; it does not identify the cause of source-ranking errors. The next
diagnostic compares the matched policies on identical recorded training pools
before choosing another fitting change.

The completed matched-pool diagnosis evaluates **300 training observations on
40 designs per arm and seed**, without updating weights or using validation
labels. Shared source/feedback hashes match, the fixed uniform results are
identical within each seed, and the original 22-design uniform subset reproduces
the preceding probe exactly. All four results and the original/additional
training split are in `matched_target_ranking/summary.json`.

| Recorded admitted selected gain, equal-design mean | Seed 0 | Seed 1 |
| --- | ---: | ---: |
| Signed-gain fit | 0.0000600060 | 0.0000535453 |
| Admitted-gain fit | 0.0000587180 | 0.0000567597 |
| Fixed uniform draw | 0.0000587236 | 0.0000555407 |

The target change lowers selected gain in seed 0 and raises it in seed 1,
although both native means regress. Declared-source regret rises slightly in
both seeds. Top-ranked positive frequency rises from **2.78% / 2.22%** to
**3.68% / 2.99%**, so increased positive-hit frequency does not consistently
increase retained gain. This fixed-pool result does not measure newly decoded
coordinates or subsequent native trajectories; those remain possible causes of
the disagreement with native replay.

`diagnose_hierarchy_actor.py` next crosses the two frozen scorers with the two
frozen full coordinate decoders, using the unchanged four-step atomic rollout.
Each mixed pairing feeds the actor's exact float64 point to the requested
scorer; fixed swap centers and all existing legal repair/admission gates stay
unchanged. Matching actor/scorer pairs use the original forward route and must
reproduce the previous coordinates, full traces and exact counters bitwise.
Six CPU/CUDA checks cover diagonal chunk equivalence, mixed-scorer ownership,
recorded-point preservation, swap precision and immutable weights; the full
verification suite passes **333 checks**.

The factorial replay uses both seeds on the same six **reused** validation
designs, with no fitting, per-design policy selection or sealed-test access.
All outputs require fresh scalar, fixed, hard legality and complete original/
revised contracts. Conditional actor/scorer differences can include interactions
through subsequent states; they do not by themselves prove a universal training
mechanism. Protocol: `actor_counterfactual_protocol.json`.

All **48 actor/scorer native outputs** pass fresh scalar, fixed, hard legality
and original/revised hierarchy contracts. All **24 diagonal outputs** reproduce
their original coordinates, complete traces and exact counters bitwise, and
source/input hashes verify.

| Six-design native mean proxy | Seed 0 | Seed 1 |
| --- | ---: | ---: |
| Signed scorer, signed decoder | 0.8762643993 | 0.8762577096 |
| Signed scorer, admitted decoder | 0.8762617782 | 0.8762574762 |
| Admitted scorer, signed decoder | 0.8762900960 | 0.8763079305 |
| Admitted scorer, admitted decoder | 0.8762900960 | 0.8762977277 |

The rejected scorer worsens the mean under **either decoder in both seeds**.
The newer decoder is nonregressing under either scorer. On this reused fold,
restoring the old coordinate path alone therefore does not repair the loss.
Avoid adding a separate frozen-actor architecture from this evidence. The
conditional replay result prioritizes the selection scorer's objective; it
does not establish the same mechanism on unseen families.

The next registered trial, `run_hierarchy_data_trial.py --priority-ranking`,
adds the existing gain-weighted pairwise ranking loss to the **actual selection
priority**, leaving signed-gain regression, all other losses, architecture,
forty-design feedback, candidate pool and native quotas fixed. The full encoder
is trainable in both arms. This differs from the rejected frozen-encoder,
22-design head trial; its within-trial comparison changes only the rank term.
`HIER_RL_FIX_RANK_WEIGHT` remains zero by default and is 1.0 only for the fit.

Both fresh 160-update candidates initialize from the original selected parents.
Signed controls are reused **only as evaluation references** after checking all
previous source/input hashes (apart from this reviewed runner), training names,
encoder exclusions, original parent hashes, settings and update counts. Their
policy/history files copy byte for byte; candidates never initialize from them.
Six cases reject stale control lineage or verify exact copies, and a direct
loss check verifies admitted gain magnitudes and nonzero shared-feature ranking
gradients with a trained value head. All **340 verification checks** pass.

This executes **320 new candidate updates** and reuses **320 previously executed
matched-control updates**; it does not claim 640 new updates. Both candidates
and both reference checkpoint hashes freeze before current-trial validation.
The six reused independent designs run first, requiring both seeds to beat
their strongest parent/signed/uniform reference by more than 1e-6 mean native
proxy with all contracts. Only a pass opens the reused five-design stage.
Reserved tests stay sealed. Protocol: `full_priority_protocol.json`.

The full-policy priority trial also **drops both candidates**. All **320 new
updates** are accepted; the rank term is nonzero in **155 / 157** updates.
Both original parent hashes verify, and each fit changes **32 encoder, 14 global,
four coordinate and four value tensors**. The failed native gate therefore
does not come from an inactive rank term or a frozen shared encoder.

| Reused six-design native mean proxy | Seed 0 | Seed 1 |
| --- | ---: | ---: |
| Matched signed-gain control | 0.8762643993 | 0.8762577096 |
| Full-policy priority ranking | 0.8762750469 | 0.8763120992 |
| Uniform selector | 0.8761764214 | 0.8761885062 |

Ranking loses **0.0000106476 / 0.0000543896** to the matched signed controls
and **0.0000986255 / 0.0001235930** to uniform. All **48 native outputs** pass
fresh scalar, fixed, hard legality and complete original/revised contracts.
All **36 parent/uniform/signed reference traces, counters and scores** reproduce
their previous results. The four frozen checkpoint hashes and **116 source /
213 input** fingerprints verify. The reused IBM stage does not run; six
reserved tests remain sealed. Original selected parents remain unchanged.
Artifacts: `full_priority_trial/summary.json`, `model_lineage.json`, and
`artifact_audit.json`. No new fitting or inference default is selected.

Both simple supervision changes are ineffective under this fixed 160-update
protocol. Before another fitting change, the next diagnostic will measure
whether bounded **legal, privately regressed training states** expose qualifying
ownership recoveries. It may perturb only complete nonfixed/nonbridge units
without changing ownership, paths, bundles, retained ancestry or original
numeric hierarchy limits. Ownership labels still require fresh whole-floor
gain of at least **0.005**, API legality and full staged contracts. Recovery
states are additional positions on existing training netlists, not independent
designs or claimed production gains. Preserve the original retained floor;
use no validation/test data and do not relax the gate to obtain labels. These
controls are fixed before the opportunity measurement; verified results follow below.

`run_hierarchy_transfer_recovery.py` implements that bounded measurement. It
uses the same six frozen training netlists, scans all 25 local mode centers for
every structurally transfer-eligible unit, and keeps at most one worst legal
regression per eligible floor. Probing never commits changes to the source
episode. A separately constructed private episode inherits the original
ownership, regions and numeric limits, with only its starting coordinates
changed. Its baseline must pass API and original full contracts before scoring
any ownership proposals.

The private pool prefixes an **exact nonownership undo** before all transfer
swaps and relocation centers. Every query is scored against the same snapshot;
undo must exactly reconstruct the source floor. Thus the retained minimum-cost
output cannot regress against that floor, even if many ownership proposals
recover part of the private regression. Every positive ownership label receives
independent scalar/API and staged-contract checks. Report separately positions
enabled by reassignment, redundant assignments whose same coordinates already
pass without ownership changes, and proposals that beat the undo control.
Recovery labels remain additional states on existing designs, not independent
netlists, a learned policy result or production gains.

The source numeric-limit digest must remain unchanged. Following AGENTS.md's
instruction that final captures carry revised ownership, audits apply those
original numeric limits to the revised active partition and unchanged retained
ancestors. A stale active-leaf partition's pass/fail flag remains descriptive;
it does not replace the correct revised contract. The original source floor
and private baseline still pass their original partitions. Revised winner
captures include updated ownership and regions. Four focused checks pass;
native execution and positive-example counts remain pending. Protocol:
`transfer_recovery_protocol.json`.

Using the recorded Python 3.10 environment, the complete probe can be rerun into
a fresh output directory:

```bash
rtk uv run python test/diagnostic/run_hierarchy_transfer_recovery.py \
  --designs ml_data/hierarchy_repair/20261128/transfer_designs \
  --out ml_data/hierarchy_repair/20261128/transfer_recovery_repeat
```

The first native attempt stops before exporting its second feedback file: the
new scalar checker accidentally reuses the episode's already-vectorized PLC.
The framework's scalar placement setter does not update that instance's fast
position cache. A fresh, unpatched reference PLC matches the two apparent
positive rewards within **2.3e-16**. `scalar_state` now loads an independent
unpatched PLC for every check; it rejects reused/patched contexts. The original
**1e-9** reward agreement and **0.005** admission checks stay unchanged. The
five recovery tests and all **345 verification checks** pass. The failed run
and its unverified `.pth` remain separate forensic evidence; they are not
training feedback. The production rollback-cache defect remains open.

The corrected complete scan measures **2,150 local perturbations / 2,137 legal**
over six existing training netlists and constructs **two** private states.
Their complete pools contain **8,429 queries / 4,646 legal**, including two
exact undo controls. It finds **two qualifying ownership labels**, both on the
32-hard-macro source's single private state. Both positions are illegal without
the reassignment, so neither is a redundant ownership annotation.

| Verified ownership swap | Private proxy gain | Relative gain |
| --- | ---: | ---: |
| Query 52 | 0.0655178613 | 4.1666% |
| Query 325 | 0.0296743680 | 1.8872% |

The private baseline is **1.5724430419** and its retained source is
**1.2885440451**. Neither ownership move beats exact undo, so both oracle-best
outputs restore their original source coordinates. The six source outputs,
two private baselines and two oracle outputs pass all native/API checks; all
**117 source / 25 input** fingerprints verify. These are **two additional
states on existing netlists**, with only one positive state, not new independent
designs or a production improvement. `training_feedback` reloads both states
with the same source names and reconstructs exactly two ownership positives
plus two positive undo controls under the current gate.

Both positive swaps are then executed separately from their recorded private
baseline. These **two further native executions** pass fresh scalar scoring,
API legality, original numeric limits under revised ownership, unchanged
retained ancestry, confidence, bridge roles and complete bundles. The old
active-leaf partition flags are **false**, as expected for these ownership
changes; revised contracts pass with the original numerical limits. Input
observations remain immutable after ownership commits. Revised captures carry
the actual new ownership. These are label-execution counterfactuals, not oracle
best outputs or extra independent training examples.

Results and limits are in `transfer_recovery_complete/summary.json`,
`training_loader_audit.json` and `label_execution_audit/summary.json`.
No weights are updated or selected. Broader independent training/validation
coverage is required before fitting an ownership-data change; existing reserved
test names stay sealed and none of these two labels proves learned transfer
selection or generalization.

The independent ownership follow-up fixes **16** additional draws before
generation: **8 training / 4 validation / 4 sealed test**, in the existing
32-hard/256-soft, 16-cluster synthetic regime. Half of each split has two fixed
obstacles; the other half has none. Generator seeds 2026112950 through
2026112965 and all split names/configurations are saved before generating a
netlist. Raw hashes must be unique within the new family and distinct from
prior synthetic fixtures. This is independent-instance coverage of an existing
generator regime, not a new commercial family. Only twelve training/validation
baselines are captured; four tests receive no captures, labels or model
evaluation. The original six reserved tests also remain sealed.

The unchanged recovery collector may construct at most one legal private
regression for each of the eight training draws, with full local-mode scans and
complete transfer pools prefixed by exact undo. Validation data stays outside
collection and fitting. Freeze collection work before measuring eligibility or
labels; retain zero-opportunity cases rather than changing seeds or gates.
All **twelve baselines** now pass fresh scalar/API/fixed and complete
original/revised contract audits, with identical saved coordinates. All 117
source and 26 capture-input hashes verify alongside the 32 raw input hashes;
all sixteen netlists are distinct. The **347-check verification suite** passes.
The fixed eight-design scan completes **11,700 local queries / 11,640 legal**
and prepares five private states. Their transfer pools contain **37,327
queries / 24,254 legal**, including five exact undo controls. Three training
draws have no eligible private perturbation and one private state has no
qualifying ownership label; none is replaced or omitted from coverage counts.

| Training draw | Private queries | Qualifying ownership | Ownership-enabled |
| --- | ---: | ---: | ---: |
| owner_training_0_0 | 7,929 | 51 | 36 |
| owner_training_0_1 | 0 | 0 | 0 |
| owner_training_0_2 | 9,848 | 38 | 38 |
| owner_training_0_3 | 15,292 | 2 | 1 |
| owner_training_2_0 | 0 | 0 | 0 |
| owner_training_2_1 | 0 | 0 | 0 |
| owner_training_2_2 | 1,588 | 1 | 1 |
| owner_training_2_3 | 2,670 | 0 | 0 |

All **92** qualifying queries produce distinct coordinate/ownership outcomes,
with **76** ownership-enabled and **16** redundant assignments. Ownership-enabled
means the same proposal fails admission under the original ownership and
regions; it does not imply an API geometry violation. Independent fresh-episode
commits verify **12 hard swaps / 21 hard relocations / 39 soft relocations /
20 mixed hard/soft swaps**. One positive netlist includes two fixed macros.
Every commit passes fresh scalar/API/fixed checks, revised contracts with
original numeric limits, and unchanged ancestry, confidence, bridge roles and
bundles. Input observations remain immutable. Old active-partition flags are
false for 30 outcomes and true for 62; these descriptive flags do not replace
the revised ownership audit.

Together with twelve baseline and eighteen source/private/oracle outputs,
all **122 native audit outputs** pass. Every oracle winner is exactly the
original source coordinates: none of the 92 ownership recoveries beats undo.
The loader reconstructs five observations, 37,327 queries and 97 positives
(92 ownership plus five undo), retaining the zero-ownership-positive state.
No extra data comes from the 92 execution replays. Source/input hashes verify;
no weights are updated or selected. The earlier two recovery labels bring
the corpus to **94 ownership outcomes on five training netlists / seven
private states**. This establishes broader training opportunity, not learned
transfer quality, new commercial families or source-placement gains. Results:
`ownership_recovery/summary.json`; protocol: `ownership_family_protocol.json`.

The next data-only trial is registered in `ownership_training_protocol.json`.
First collect unchanged four-step exploratory feedback from both original
selected parents on all eight new training draws. Both future arms share the
same resulting **48-design** baseline feedback. Only the variant adds all
seven verified private states; keep its zero-positive ownership state. Four
full-policy fits use fresh Adam and 160 updates each, starting from the original
parents, and freeze before any validation model run. Each seed must improve by
more than 1e-6 mean native proxy over parent, uniform and matched baseline
controls, first on four fresh validation draws, then six reused synthetic and
five reused IBM validation designs. Stop on a failed stage; all ten reserved
tests remain sealed. Architecture, losses, search and the 0.005 gate stay fixed.
Both frozen-parent collections complete sixteen native outputs, all passing
fresh scalar/API/fixed and revised contracts; each seed finds two ordinary
positives and zero ownership positives. All source/input/parent hashes verify.
The new runner, `run_hierarchy_ownership_trial.py`, enforces historical encoder
exclusions, complete shared baseline coverage and distinct private states;
its eight boundary checks and the full **355-check** suite pass.

```bash
rtk uv run python test/diagnostic/run_hierarchy_ownership_trial.py \
  --out ml_data/hierarchy_repair/20261128/ownership_training_trial_repeat
```

On repeats these four validation draws are reused; `fresh_validation` remains
the original recorded stage name.

The completed trial accepts **640/640 updates**, with all four full encoders,
global blocks, coordinate heads and value heads changing. A deterministic replay
of the unchanged NumPy sampler and `subset_rows` visits all seven private states
in both seeds: **39 / 34 state visits**, including **720 / 568 ownership-positive
rows**. The matched baseline samples zero ownership positives. This establishes
exposure, not successful policy generalization.

All four fits freeze before first model evaluation of the four new validation
draws. The primary native means are:

| Frozen arm | Seed 0 mean proxy | Seed 1 mean proxy |
| --- | ---: | ---: |
| Original parent | 1.349603160036 | 1.349576099617 |
| Uniform selector | 1.349881782159 | 1.349871112188 |
| Matched 48-design baseline | 1.349746142226 | 1.349745563183 |
| Seven private states added | 1.349614656381 | 1.349596702232 |

The data variant improves both matched and uniform controls, but loses to both
original parents by **0.0000114963 / 0.0000206026**. It is **dropped** under the
registered gate. All **32 native outputs** pass scalar/API/fixed and complete
contracts, with zero ownership commits. All **118 source / 206 input** hashes
verify, as do frozen checkpoint fingerprints and original parent lineage. A
post-run metadata checker initially used an absolute path to index relative
checkpoint keys; normalizing those keys fixes the checker without changing any
weights, scores or tolerances. The later reused synthetic and IBM stages do not
run. These four validation draws are now reused; all ten reserved synthetic
tests and original commercial exclusions stay protected. Original parents remain
selected. Results: `ownership_training_trial/summary.json`.

Training-only fixed-pool diagnosis compares both fitted arms on the same seven
recorded private observations. Mean selected admitted gain improves from
**0.0783490300 / 0.1189060295** to **0.1707153836 / 0.1707153836**, against uniform
**0.0323566297** and oracle **0.2847331754**. Every model still has zero positive
queries in its top-32 score prefix; selection with the existing distinct-source
quota can nevertheless reach positives. These are known private coordinates,
not native, source-floor or unseen-state gains. See `ownership_training_ranking/`.

The subsequent frozen parent/recovery actor-scorer counterfactual reuses the
four observed validation draws. It performs no fitting or checkpoint selection:

| Scorer / decoder | Seed 0 mean proxy | Seed 1 mean proxy |
| --- | ---: | ---: |
| Parent / parent | 1.349603160036 | 1.349576099617 |
| Parent / recovery | 1.349613177226 | 1.349674761391 |
| Recovery / parent | 1.349748370398 | 1.349628305245 |
| Recovery / recovery | 1.349614656381 | 1.349596702232 |

All **32 cross-replay outputs** pass; the **16 diagonal outputs** preserve every
coordinate, trace and exact counter bitwise. Restoring either original block
alone fails to restore parent quality in both seeds. This differs from the
earlier target-only ablation; decoder effects depend on the paired scorer and
subsequent state/selection interactions. Source/input hashes verify and no
hybrid is selected. See `ownership_actor_counterfactual/summary.json`.
The remaining task is to explain the priority/known-positive gap and preserve
native quality while learning; more data alone has not completed that repair.

The follow-up `credit_diagnosis/` replays all four frozen models on the same
seven private training states, reproducing every archived selected gain. It
separates the selector's 32 ranked distinct anchors from its 32 coverage draws.
The mean maximum admitted gain in the ranked portion is **0.0174855998** for
both arms and both seeds. The coverage portion rises from **0.0608634302 /
0.1014204297** to **0.1532297838 / 0.1532297838**. Neither arm selects a single
qualifying ownership query; all selected improvements are nonownership undo.
Thus the earlier increase in total selected gain is not evidence of learned
ownership or an improved successful ranked proposal. These per-portion maxima
are observational statistics, not a generally additive gain decomposition.

Both recovery-data fits saw every private state, but only **48/224 / 59/224**
of their final top-32 nonadmitted rows were ever sampled during training.
The unchanged uniform-negative sampler is therefore a measured coverage gap,
not an established sole cause of poor ranking. Positive ownership rows were
sampled **720 / 568** times. Gain-only and admission-only head controls still
select no ownership positives; even true-legality masking does not repair that
gap. The legality head alone can reach ownership gains on these known pools,
but this is no native quality or unseen-state result. Declared-source regret
and within-source query regret both remain. These source metrics concern the
declared anchor; swap partners are not silently counted as learned selection.
Protocol and results: `credit_diagnosis_protocol.json`, `credit_diagnosis/`.

The next registered trial changes only negative sampling. Source constant
`HIER_RL_FIX_HARD_NEGATIVES=0` preserves the existing trainer. The opt-in
`run_hierarchy_ownership_trial.py --hard-negatives` sets it to 32 for two fresh
160-update fits from the original selected parents. Both arms use identical
48-design feedback plus all seven private states. Keep each original
`subset_rows` draw and every sampled positive, then deterministically replace
at most half of its negatives, capped at 32, with highest-current-priority
nonadmitted recorded queries, at most one per declared source. Scoring uses
the exact recorded points and existing query chunks, reusing the pre-step
encoding. Replacement consumes no further NumPy RNG draws and changes no
labels, loss, inference, native search quota or ownership gate.

The completed recovery-data fits are frozen equal-update references only;
they never initialize candidates. Reuse requires exact checkpoint lineage,
all 160 updates accepted, matching historical exclusions/settings/data, an
unchanged-default weights/Adam/RNG equivalence check, and no unrelated source
constant changes. Both candidates freeze before any reused validation replay.
The first stage must exactly replay all parent, uniform and reference-control
coordinates, traces and counters. Both seeds must beat all three references
by more than 1e-6 mean native proxy; later folds stop after a failed stage.
All ten reserved synthetic tests stay sealed. The focused 23 checks and full
**370-check** suite pass. Four matched real-feedback update checks on CPU/CUDA
preserve metrics, weights, Adam and RNG bitwise against the archived trainer
with the option disabled. Only the new zero-valued source constant differs;
an AST check rejects unrelated constant changes. Protocol:
`hard_negative_training_protocol.json`. No model or production change is kept
on this hypothesis alone.

The completed trial accepts **320/320 fresh updates**, alongside 320 verified
reference updates. It performs **600,038 / 536,786 neural query evaluations**
and replaces **2,306 / 2,158 negative rows** in **63 / 64 updates**. Positive
samples, RNG draws, losses and native budgets remain unchanged. Both full
encoders, global blocks and coordinate/value heads change, so the intervention
is active.

| Frozen arm | Seed 0 mean proxy | Seed 1 mean proxy |
| --- | ---: | ---: |
| Original parent | 1.349603160036 | 1.349576099617 |
| Uniform selector | 1.349881782159 | 1.349871112188 |
| Uniform-negative control | 1.349614656381 | 1.349596702232 |
| Targeted negatives | 1.349614555746 | 1.349595285999 |

The candidate gains only **0.0000001006 / 0.0000014162** over its uniform-negative
control and loses to both original parents by **0.0000113957 / 0.0000191864**.
It is **dropped**. All **32 native outputs** pass; all **24 reference outputs**
replay coordinates, traces and counters exactly, and all **118 source / 213
input** hashes verify. No native ownership transfer occurs. Queried orders
change in all eight learned-output comparisons, but retained macro indices
stay the same at every step. Only the highest-proxy validation floor's final
coordinates change. Later folds do not run; all ten reserved synthetic tests
stay sealed and original parents remain selected. Default targeted sampling
stays disabled. Results: `hard_negative_training_trial/summary.json` and
`decision_comparison.json`.

The post-fit training-pool replay also reproduces both uniform-negative
references exactly. Targeting changes neither seed's selected gain
**0.1707153836**, ranked-part gain **0.0174855998**, zero ownership selected gain,
nor zero positive top-32 prefix. More exposure to ranked negatives alone does
not resolve the credit problem. See `hard_negative_ranking/summary.json`.

The next diagnostic keeps all weights frozen and computes simple candidate
interactions from the existing incident-net summaries and current field. It
uses no labels as features. For a normalized displacement `delta`, the net-center
term is `degree * (2 * center_offset.dot(delta) - delta.dot(delta))`; swaps add
the partner's reverse displacement term. This approximates reduction in squared
distance to current weighted incident-net centers. It is not exact HPWL, proxy
or new per-pin routing attention.

On the same seven known private pools, this deterministic control selects mean
admitted gain **0.2773610897** and includes ownership gain **0.0652964718**, versus
the learned priority's **0.1707153836 / 0** and overall oracle **0.2847331754**.
The identical heuristic values beside both seeds are one deterministic
measurement on shared coordinates, not two independent learning replications.
Other field/gradient controls do not consistently beat the learned selector.
These results motivate testing candidate-conditioned net context with original
parent decoders under unchanged native budgets; they do not prove generated
coordinate quality, source-floor gains or generalization.

All 32 shared hidden dimensions are active on the inspected positive/high-score
negative rows. Gain/admission output-weight cosine similarities are **0.9913 /
0.9880**, with gain/legality **-0.9624 / -0.9729**. These describe correlated
heads on sampled representations; they do not establish a sole cause or a
capacity requirement. No fitting or validation replay occurs in this probe.
Protocol, exact execution record and results: `candidate_interaction_protocol.json`,
`candidate_interaction/`. The next native test must compare the original learned
priority, the centroid term alone and their fixed sum, using original selected
parents and all existing legality/ownership/quality gates. No new training or
checkpoint initialization from failed models is implied.

The registered native comparison is implemented in
`test/diagnostic/diagnose_hierarchy_query_context.py`, with protocol
`query_context_native_protocol.json`. Every arm loads the original selected
parent for its seed and performs **zero updates**. The candidates use centroid
release alone or original priority plus centroid release with a fixed unit
coefficient. There is no coefficient search. Original priority remains the
reference. Each of these three proposal rules has its own uniform selector,
for six arms: priority chooses the external destinations that receive extra
modes even when final selection is uniform. This matched control separates
ranking effects from changes to the bounded proposal pool.

All arms keep four native steps, 64 exact queries per step, the existing
32-source ranked / 32-coverage rule, decoder weights, expansion quotas and
complete admission safeguards. The first stage reuses four ownership validation
draws, then six synthetic and five IBM validation designs. Each candidate must
improve both seeds by more than 1e-6 against the original parent, its uniform
control and the candidate's own uniform control at every stage. A failed
candidate stops before later folds. If both pass every stage, select one fixed
method by equal-design mean across all three folds and both seeds; freeze it
before any reserved test. All ten reserved tests remain sealed. Parent and
parent-uniform must replay the sixteen archived first-stage outputs bitwise.

Eight new CPU/CUDA checks verify unchanged complete parent inference, scoring
of actual decoded and recorded points, immutable weights, empty-query handling,
translation invariance and swap symmetry. The projection is approximate
existing net context, not exact proxy or new per-pin attention. No model fitting,
failed-checkpoint initialization, hierarchy change or production promotion is
part of this ablation. Both candidates pass the first four-design native stage
in both seeds. Centroid-only means are **1.348590486112 / 1.348644766935**;
combined means are **1.348569738162 / 1.348428299740**, versus original parents
**1.349603160036 / 1.349576099617**. All method-specific uniform means reproduce
the parent-uniform outcomes in this fold. There is no retained ownership
transfer. The six-design synthetic validation stage is running; these first
gains alone do not select a method or open reserved tests.
Both candidates also pass both seeds on the six-design synthetic validation
fold: centroid-only means **0.875895330317 / 0.875712313126** and combined means
**0.875883788809 / 0.875719065228**, against uniform **0.876176421409 /
0.876188506153**. The first 120 native outputs pass all audits. Across forty
uniform-proposer comparisons, final proxies and coordinates agree, while
traces and exact counters differ in 22. Proposal slots match across methods;
actual legal exact-score counts differ. This is a bounded-query quality
comparison, not equal executed score counts or a latency result. The first
IBM centroid-only mean **1.228874904229** loses to parent **1.228847647366**
and uniform **1.228831442909**, so that candidate cannot qualify.

All **180 native outputs** complete. The IBM means are:

| Frozen priority rule | Seed 0 mean proxy | Seed 1 mean proxy |
| --- | ---: | ---: |
| Original parent | 1.228847647366 | 1.228758160527 |
| Parent uniform | 1.228831442909 | 1.228835701875 |
| Centroid-only | 1.228874904229 | 1.228863645252 |
| Combined | 1.228814069445 | 1.228892350536 |

Centroid-only regresses in both seeds. The combined rule beats the best control
by **0.0000173735** in seed 0 but loses by **0.0001341900** in seed 1. Both
candidates are **dropped**. All native audits pass, all **16 archived parent /
uniform outputs** replay coordinates, traces and counters bitwise, and **119
source / 85 input** hashes verify. No ownership transfer is retained and no
reserved test is opened. Independent saved-float32 auditing is recorded
separately; it cannot relax these failed quality gates. Results:
`query_context_native/selection.json`, `gates.json` and `artifact_audit.json`.
The independent audit rechecks all **180 saved float32 outputs** using fresh
unpatched scalar scoring, hard legality, fixed/protected coordinates, complete
original/revised contracts, unchanged numeric limits, retained ancestry,
canonical edges and complete-unit rigidity at API precision. Every check
passes, scores agree **exactly**, and the selection remains empty. The first
read-only audit failed before loading its first fixture because it captured
the loader before fixture installation; v2 resolves the module's installed
loader. Neither source nor any model/output/score/gate changed. Both execution
records remain archived. Results: `query_context_native/api_audit_v2/`.

The scalar component audit explains an objective tradeoff, without establishing
a sole cause. For the combined rule's second IBM seed, mean change from the
parent is **-0.0001182676 wirelength + 0.0000015308 half-density + 0.0002509267
half-congestion = +0.0001341900 proxy**. Both centroid-only IBM seeds also
reduce wirelength while increasing the congestion contribution. A squared
net-distance surrogate can therefore improve its intended geometric signal
and still lose the total objective. No coefficients are fit to this reused
validation breakdown. See `query_context_native/component_audit.json`.
All **378 verification checks** pass. An initial combined invocation passes
406 checks but fails the EDA subprocess import and three visualizer checks
after research tests enable deterministic CUDA globally. Running EDA/visualizer
in a fresh process with the repository on `PYTHONPATH` passes **32 checks**, with
one existing skip. This changes no production routing or determinism policy.
The native manifest fingerprints actual evaluated netlists and initial placements,
captures, protocols, parents, reference outputs and all active diagnostic sources;
synthetic inputs must match their frozen preparation manifests.

The companion frozen training-only probe uses all 48 ordinary training designs
and **332 recorded observations per seed**, excluding the seven private recovery
states and every evaluation design. Existing exact labels are reconstructed in
memory at the unchanged 0.5% gate; no archive, weight or label file changes.
Every scoring rule sees the same recorded query points and uses the existing
64-slot selector. This isolates ranking on known points, not native generation
or destination expansion. The two feedback streams share archived observations;
these are not two independently trained feature models.

| Rule | Seed 0 selected admitted gain | Seed 1 selected admitted gain |
| --- | ---: | ---: |
| Original priority | 0.000053422709 | 0.000047124683 |
| Centroid-only | 0.000057549702 | 0.000050032045 |
| Combined | 0.000055153690 | 0.000047618961 |
| Uniform | 0.000055378439 | 0.000047860782 |

Centroid scoring lowers missed-declared-source regret from **0.0000180771 /
0.0000181149** to **0.0000106909** in each stream, but raises within-source
query regret from **0.0000061716 / 0.0000049142** to **0.0000094308**. Its
ranked-part gain improves, unlike the previous private-data/negative-sampling
fits. The combined rule still loses to uniform on these fixed training pools,
despite native gains on the two synthetic validation folds. These measured
tradeoffs support separate source and query credit diagnostics; they do not
establish a sole architectural cause or permission to tune on validation.
No admitted ownership query is selected. All **119 source / 170 input** hashes
and unchanged weights verify. Protocol and exact execution record:
`query_context_training_probe_protocol.json` and
`query_context_training_probe_execution.txt`; results:
`query_context_training_probe/`.

The next training-only diagnosis will distinguish raw query endpoints from
their observed endpoints after bounded legal repair. The value inputs and
centroid term see the raw query, while exact rewards can describe a shortened
legal move; this is intentional guarded-operation semantics, not proof of
incorrect labels. Compare raw/repaired centroid scores with matched oracle
feasibility controls on the same 48-design ordinary feedback. For swaps, retain
exact partner centers: `AtomicTransition.applied` records the original source
center for that operation. Observed repair/legality is diagnostic information,
not a claim that it is cheaply available for every proposal before scoring.
The effect is unmeasured; these observations select no new fit, coefficient
or checkpoint. Any follow-up fit uses original parents and registered matched
gates. Original parents remain selected,
ten reserved tests stay sealed and all six requirements remain active.

The endpoint diagnosis is registered before outputs in
`repair_endpoint_protocol.json`, with exact execution record
`repair_endpoint_execution.txt`. It uses all 48 ordinary training designs and
332 observations per seed, excluding private recovery and every evaluation
design. Four fixed controls compare raw and observed repaired centroid scores,
each with and without known-legality masking. Only legal relocation endpoints
take `AtomicTransition.applied`; swaps retain exact partner centers and failed
relocations stay raw. Material endpoint differences use four float32 epsilons
in normalized coordinates; native successful repair scales are counted separately.
The old centroid formula and other sources/inputs must match, and raw-control
ranking metrics must reproduce the prior probe before any comparison is used.
No weights, exact labels, selector quotas or production defaults change.
Four new endpoint semantics/boundary checks and the full **382-check** suite
pass. Observed repair and legality remain diagnostic oracles, with no claim of
cheap availability across every candidate before scoring.

The completed endpoint probe reproduces the raw control and verifies all
119 source / 173 input hashes. Applied endpoints change 4,465 / 4,542 legal
relocation rows, including 57 / 53 admitted rows. Nevertheless, selected gain
and within-source regret are unchanged in every observation. This does not
establish general irrelevance of repair: **320/332 observations per seed have
only one query per source**. All measured within-source regret comes from
eight of the remaining twelve catalogs, whose endpoints are unchanged.
There is no observation containing both a material endpoint change and a
second query for that source. The measured regret therefore is not explained
by repair, and these sparse native pools cannot identify its within-source
effect. Ranked-part gains decrease under the applied-endpoint oracle. Keep
repair semantics unchanged. Results: `repair_endpoint_probe/` and
`repair_endpoint_identifiability_v2/`; v2 records an input hash omitted by
the first read-only classification and reproduces it exactly.

The registered paired teacher collection addresses this specific coverage gap.
On the same recorded states, wide panels sample up to 64 different sources
with one local relocation each; dense panels sample roughly eight sources
with eight local modes each. Both have matching row quotas and mode frequencies,
the same source snapshot, original decoder weights and legal repair. Both
retain every original row and merge new labels into existing states, preserving
their recorded actions and trajectories. No extra state or netlist is claimed.
All legal labels receive canonical exact component and API/contract checks;
the full run independently scores all admissions and fixed negative references.
The full cohort is all 48 ordinary training
designs; a two-floor smoke precedes collection, and smoke data is excluded from
fitting. All 390 verification checks pass, including eight panel-boundary and
merge cases. No placement is selected from teacher panels and no model is fit
yet. Protocols: `query_panels_protocol.json`, `query_panels_smoke_protocol.json`;
collector: `test/diagnostic/run_hierarchy_query_panels.py`.

The two-floor/two-seed smoke completes **2,048 new panel queries**, with
**2,037 legal labels independently checked** and all four original trajectories
reproduced bitwise. Wide/dense panels contain 9/5 admitted rows; these small
counts select no teacher strategy or model. The initial attempt stops before
the first panel because historical cross-net feedback includes an auxiliary
routing cache; rebuilding that cache with `routing_observation` restores exact
full-observation equality. Smoke outputs remain excluded from fitting.

The full 48-design collection uses `query_panels_full_protocol.json`. Every
legal outcome uses the existing canonical exact component scorer and passes
API legality plus independently reconstructed complete numeric contracts.
Independent unpatched scalar references cover every admission and up to eight
evenly spaced legal negatives per panel; original trajectory outputs receive
full native scalar audits. This bounds reference work without changing proposal
quotas, legality, repair, hierarchy limits or admission thresholds. Output hashes
bind verified feedback to fitting. A one-floor integration smoke precedes this
canonical-component path. These timings are not a placement speed claim.

`run_hierarchy_ownership_trial.py --query-panels` is registered to compare four
fresh 160-update fits from the original selected parents. Both arms keep the
same 48 ordinary designs, seven private states, original rows and observations,
and equal added local-mode quotas. Both use a separate state RNG so differing
positive-row draws cannot change the design/state schedule. The option defaults
off for existing fitting callers; four matched update steps on real positive
feedback preserve metrics, weights, Adam and sampler RNG bitwise on CPU/CUDA.
The active trainer matches that proven candidate AST. Complete paired state
orders must match before validation, and every update must be accepted.
All four fits freeze before reused validation; original two-seed staged proxy
gates and all ten sealed tests remain unchanged. New feedback is supervised
counterfactual data, not a revised executed RL trajectory.

All **400 verification checks** pass, including state-schedule independence,
original-row preservation, paired mode budgets, component bookkeeping and
reference sampling. Protocol: `query_panels_training_protocol.json`. No
checkpoint has been retained from this comparison.
The canonical scorer smoke reproduces all eight augmented transition label
sets and original trajectories bitwise against the earlier all-scalar smoke;
component labels agree within 1e-10. It completes 73 independent scalar
references. The frozen-source pipeline now runs full collection followed by
the registered continuation and staged validation. Results remain pending.

A read-only ingestion audit on the first three completed seed-0 designs plus
one existing private recovery state passes the actual training-arm loader:
all 40 baseline observations, original row prefixes, trajectory fields and
paired mode quotas are preserved. Its 21 input hashes verify. A separate
coverage audit of those three designs finds multiple legal endpoints in 94/96
dense source selections, with distinct clipped training targets in 84/96;
wide panels retain one endpoint per source. Source selections repeat across
states, so these are coverage counts, not independent examples or native
quality gains. Full collection and all four fits remain pending. Artifacts:
`query_panel_ingest_audit.json` and `query_panel_coverage_progress.json`.

The first full collection is deliberately stopped before fitting after a
training-only XL profile identifies the repeated scalar API validator as a
collection bottleneck. One query evaluation reproduces its recorded gain
exactly and passes a fresh complete contract. Its subsequent API audit performs
2,686,320 scalar tensor reads. The original attempt preserves 78 panels /
4,992 queried rows, nine completed seed/design pairs and source snapshots;
`query_panels/superseded_attempt.json` records exit 130 and the output hashes.
No queued fit starts and no partial feedback bank enters fitting.

The existing `api_candidate_legal` checker, supplied **every hard index**, retains
evaluator shape, bounds, finiteness and fixed checks and checks complete
float32 hard-box pairs. It matches the scalar validator on 1,600 edge cases,
including unmodified hard overlaps, contacts, fixed movement, invalid shapes
and nonfinite coordinates, plus the 820-hard-macro XL capture. An isolated
component ABBA takes 2.3020/2.2896 seconds for the scalar check and
0.0186/0.0167 seconds for the complete-pair check. This is concurrent component
timing, not a native placement or whole-rollout speed claim. Full scalar
baseline/final audits and all component/contract checks remain mandatory.
Artifacts: `query_panels_xl_profile_v2/` and `query_panels_api_equivalence/`.
The initial profiling setup omitted reset and is preserved as a failed
diagnostic; external stack attachment was unavailable under OS permissions.

The replacement collector changes only that per-label API implementation.
All **408 verification checks** pass, including eight complete-pair boundary
and unmodified-overlap cases. `query_panels_fast_api_smoke_protocol.json`
requires exact saved-feedback, coordinate and audit equality with the prior
canonical smoke before `query_panels_full_v2_protocol.json` collects the same
48 designs and both seeds from scratch. The registered training plan is
`query_panels_training_v2_protocol.json`, using `query_panels_v2` and four
fresh 160-update original-parent fits. The runner's optional `--protocol`
applies only to `--query-panels`; other trial defaults stay unchanged. Sampling,
labels, quotas, state order and all staged gates remain unchanged. New fitting
and quality results remain pending; ten reserved tests stay sealed.
The fast-API smoke completes and all eight augmented transitions, including
every saved feedback field and component value, compare bitwise with the prior
canonical smoke. Source coordinates and complete audit JSON are identical.
`query_panels_fast_api_smoke/api_equivalence.json` records hashes and the strict
comparison. The replacement full collection is now running; four matched fits
remain queued behind its complete audit.
The first three completed seed-0 training designs also match the preserved
partial attempt bitwise across all 24 augmented transitions and 1,536 added
query rows, with identical coordinates and audit records. This comparison
uses only completed designs shared by both attempts; it makes no full-cohort
or latency claim. Evidence: `query_panels_prefix_equivalence_v1/summary.json`.
The extended comparison covers all nine completed designs shared with the
preserved attempt: 72 transitions and 4,608 added query rows match bitwise,
including all feedback fields, coordinates and full audit records. The
replacement collector has reached XL; the remaining cohort and both-seed fits
are still pending. Evidence: `query_panels_prefix_equivalence_v2/summary.json`.
The replacement then completes XL and IBM02 for seed 0, including full scalar
source-trajectory audits. All ten original synthetic training designs are now
complete for that seed; the remaining 48-design/two-seed cohort and matched
fits are still pending. This is collection progress, not model selection.
Seed 0 then completes all 48 training designs. The real `panel_feedback_arms`
loader passes on its entire bank: 140 historical-prefix plus 192 latest
observations reproduce the 332-observation baseline, and the same seven private
states give 339 observations per arm. Ordered observations, every original
row/trajectory field and paired added-mode quotas agree. All 626 input hashes
verify; no fitting, native evaluation or reserved-test run occurs in this audit.
Evidence: `query_panels_full_ingest_seed_0/summary.json`.

The full seed-0 coverage audit inspects 10,272 added queries per arm across
192 recorded observations on 48 designs. Wide/dense legal counts are
10,227/10,231, with 128/147 admitted rows. Dense sampling supplies multiple
legal endpoints in 1,259/1,284 source selections, gain differences above 1e-6
in 1,250, and different clipped regression targets in 1,189. Wide sampling
retains one endpoint per source. These selections repeat across observations;
they are not independent netlists or model-quality gains. All 97 input hashes
verify. Evidence: `query_panel_coverage_seed0.json`. Seed 1 is still collecting;
all four fits and native quality gates remain pending.
Paired collection subsequently completes both seeds: 768 panels, 41,088
queries, 40,906 legal outcomes and 577 admitted labels. Independent unpatched
scalar references cover all admissions plus the declared negative samples:
6,702 references in total. All 96 original trajectories replay bitwise.
`query_panels_collection_checked.json` independently verifies 475 source/input
and 385 output fingerprints, all 384 paired state hashes/row quotas and all
96 producer source-audit records. This is an artifact/row audit; fresh saved-
float32 audits of fitted native outputs remain mandatory.

Seed 1's coverage has 10,272 queries per arm: wide/dense legal counts are
10,220/10,228, with 134/168 admissions. Its dense bank has distinct legal
endpoints in 1,255/1,284 source selections, gain differences above 1e-6 in
1,247, and distinct clipped targets in 1,186. All 97 input hashes verify.
Evidence: `query_panel_coverage_seed1.json`. These are repeated source
selections, not independent netlists or learned quality gains.

The registered fitting process passes both-bank preflight and writes its
909-fingerprint manifest before updates. The first wide-panel seed-0 fit
completes 160/160 accepted updates; the remaining fresh fits are in progress.
All four checkpoints must freeze with matching state schedules and accepted
updates before reused native evaluation. Original parents remain selected,
ten reserved tests stay sealed, and all six repair requirements remain active.

The completed paired-query trial accepts **640/640 updates** and freezes all
four checkpoints before validation. Both seeds' state schedules match. Every
fit changes 32 encoder, 14 global-block, four coordinate-head and four value-head
tensors; saved model/Adam tensors are finite and initialization hashes match
the original selected parents. All 1,015 independent audit input hashes verify.

| Reused four-design native mean proxy | Seed 0 | Seed 1 |
| --- | ---: | ---: |
| Frozen parent | 1.349603160036 | 1.349576099617 |
| Parent uniform selector | 1.349881782159 | 1.349871112188 |
| Equal-update wide panels | 1.349904653806 | 1.349743923265 |
| Dense panels | 1.349612319768 | 1.349759222775 |

**Drop the dense-panel trial.** It loses to the original parents by
0.000009159732 / 0.000183123158. Dense grouping improves the wide control in
seed 0 but worsens it in seed 1; increased within-source target coverage alone
does not pass repeatable native quality. This is not an inert-update result or
evidence that query coverage is irrelevant. All **32 saved float32 outputs**
pass independent scalar scoring, zero-overlap/fixed checks, complete original/
revised numeric contracts, unchanged graph/hierarchy metadata and complete-unit
rigidity. Scores match exactly, all **16 parent/uniform references** replay
bitwise, and no ownership transfer is retained. Later validation folds do not
run and all ten reserved tests remain sealed. Source trial, fits, selection and
independent evidence: `query_panels_training_trial_v2/independent_audit/`.

The completed frozen diagnostic uses the existing `ActorCounterfactual` to
cross original-parent and dense-panel decoders/scorers on the same reused
ownership fold. All **32 outputs** pass independent saved-float32 legality,
scalar scoring and complete hierarchy audits; scores match exactly and all
**16 diagonal outputs** replay bitwise. All 243 audit input hashes verify.

| Scorer / proposer; reused native mean | Seed 0 | Seed 1 |
| --- | ---: | ---: |
| Parent / parent | 1.349603160036 | 1.349576099617 |
| Parent / dense | 1.349638265865 | 1.349533686599 |
| Dense / parent | 1.349748351348 | 1.349746223369 |
| Dense / dense | 1.349612319768 | 1.349759222775 |

The dense scorer worsens both means with the original proposer; proposer-only
changes are mixed. These differences include subsequent state and selection
interactions and are not an additive parameter attribution. Failed weights are
frozen diagnostic references only: no fitting, checkpoint creation/selection,
ownership change or production promotion occurs. Protocol:
`query_panels_actor_counterfactual_protocol.json`; independent audit:
`query_panels_actor_counterfactual/independent_audit/`.

The completed training-only diagnostic scores identical recorded dense pools with
the parent, wide and dense policies at raw versus repaired endpoints. It uses
the now-observed within-source alternatives and reports budgeted admitted gain,
declared-source versus within-source regret, source-conditional regret and
clipped gain error, weighting designs equally. Repaired coordinates and separate
legal masks are oracle controls; they cannot establish feasible native inference,
incorrect labels or generalization. It fits and selects no model. Protocol:
`dense_endpoint_protocol.json`; execution: `dense_endpoint_execution.txt`.
It checks **384 observations**, 48 training designs per seed and all **226**
source/input hashes. All original raw priorities reproduce exactly. Repair
changes 4,233 / 4,675 legal endpoints, including 3,003 / 3,370 with multiple legal
alternatives from the same source. This removes the preceding diagnostic's
identifiability limitation for the recorded pools.

| Equal-design recorded-pool metric | Seed 0 | Seed 1 |
| --- | ---: | ---: |
| Parent clipped signed-gain MAE | 4.428538768 | 4.392601565 |
| Dense clipped signed-gain MAE | 3.219329155 | 3.194559572 |
| Parent raw selected admitted gain | 0.000057508325 | 0.000048060238 |
| Dense raw selected admitted gain | 0.000052868118 | 0.000050583803 |
| Dense repaired selected admitted gain | 0.000054394346 | 0.000048639203 |

Dense calibration improves about 27% in both seeds, while budgeted selection
changes are mixed and both native means already regressed. Repaired-endpoint
oracle selection improves seed 0 but worsens seed 1; no repeatable endpoint fix
or label defect is established. Source-conditional regret improves slightly
under the oracle without establishing a native gain. Independent count/hash/
regret checks are in `dense_endpoint_checked.json`; raw results remain in
`dense_endpoint_diagnosis/`.

The completed matched trial tests the existing admitted-gain loss on the actual
priority at weight 1 rather than 0, using identical dense feedback and seven
private states. Both new 160-update fits initialize only original selected
parents with fresh Adam and finish before native validation. The failed dense
fits are frozen equal-update controls, never initialization. The earlier
40-design priority trial largely lacked within-source alternatives; this trial
uses the new measured endpoint/gain diversity without changing the model,
feedback, training or native budgets relative to its dense control. All updates
must accept and state schedules must match. The same two-seed original-parent,
equal-update and uniform gates apply, stopping failed stages. Protocol:
`dense_priority_v2_protocol.json`; execution: `dense_priority_v2_execution.txt`.
The immutable first attempt accepts 160 seed-0 updates but stops before saving
any checkpoint or running validation: an audit compared in-memory tuple pairs
with JSON list pairs. V2 normalizes only comparison representation, persists
history before the comparison and checks all 320 reference schedules from the
actual state counts before fitting. Both fits restart original parents; no
first-attempt weights are reused. Learning, data and budgets are unchanged.
The first attempt's fresh schedule was not saved, so its equality is not claimed.

V2 completes **320/320 accepted updates** with matching state schedules; ranking
is nonzero in 160 / 159 updates. Both full models change encoder, global,
coordinate and value tensors, and all saved weights/Adam states are finite.
Both candidate hashes freeze before native evaluation and initialize original
parents. The dense controls are verified frozen references only.

| Reused four-design native mean proxy | Seed 0 | Seed 1 |
| --- | ---: | ---: |
| Original parent | 1.349603160036 | 1.349576099617 |
| Parent uniform selector | 1.349881782159 | 1.349871112188 |
| Equal-update dense control | 1.349612319768 | 1.349759222775 |
| Dense priority ranking | 1.349770790744 | 1.349904653806 |

**Drop dense priority ranking.** It loses to the original parents by
0.000167630708 / 0.000328554189 and also worsens both dense-control means.
All **32 saved float32 outputs** pass independent full scalar scoring with
exactly matching scores, legality, complete original/revised numeric contracts,
protected metadata and complete-unit rigidity. All **24 parent/uniform/dense
reference outputs** replay bitwise, and all **1,035** independent audit input
hashes verify. No ownership transfer is retained; later folds do not run.
Evidence: `dense_priority_trial_v2/independent_audit/`.

The completed frozen probe scores the same **339 training observations per seed**
with original-parent, dense-control and rejected-ranking policies. It separates
140 historical, 192 latest-dense and seven private-recovery states, compares
learned/uniform choices, and reproduces the preceding latest-pool parent/dense
metrics. This asks whether seen-pool choices improved despite native failure;
it does not fit, select or initialize a candidate. Protocol:
`dense_priority_probe_protocol.json`; execution: `dense_priority_probe_execution.txt`.
All **678 observations / 299 source-input hashes** pass, and **768** latest-pool
parent/dense metric rows replay exactly. Uniform metrics are identical across
the three policies, and every oracle-regret decomposition passes.

| Equal-design ordinary recorded-pool selected gain, excluding private states | Seed 0 | Seed 1 |
| --- | ---: | ---: |
| Parent | 0.000058041598 | 0.000050270376 |
| Dense control | 0.000054538861 | 0.000052716183 |
| Dense priority | 0.000055058241 | 0.000051086729 |
| Uniform selector | 0.000066616784 | 0.000051126761 |

The ranking objective does not improve seen-pool choices repeatably against
parents or controls. Private-state selected gain changes from dense control
0.078349030 in both seeds to 0.130158384 / 0.078349030; parents score
0.109851953 / 0.170715384 there. No learned ownership-positive query is selected.
Aggregate training gains can be dominated by private recovery, and do not
establish native quality. The unfiltered top-32 score prefix is not the selector's
32 distinct-source ranked slots; no ranked-versus-coverage attribution is made.
Checked evidence: `dense_priority_training_checked.json`.

Source inspection records the next measurable hypothesis in
`query_value_context_source_check.json`. Schema-6 already includes aggregated
complete-net spans, extremal shares, drivers, centroid and fanout context; it
does not lack all pin information. Its query scorer combines those encodings
with target displacement/heat rather than explicitly recomputing each incident
net's geometry at the proposed endpoint. Schema-7's rejected shared/port-net
communication is also encoded before queries. This is not proof of a causal
representation defect: measure candidate-specific geometry on training-only
counterfactuals before fitting, without changing canonical hierarchy or guards.

The first registered measurement uses the existing exact component labels of
added dense queries. `endpoint_component_protocol.json` freezes both seeds,
48 training designs and 192 observations per seed before outputs. Twelve
methods compare original-parent priorities, uniform selection, raw/applied
centroid controls, individual exact components, their pairwise sums and the
complete proxy. Parent priorities see only observations and original raw points.
Recorded repaired-outcome components and legal masks are explicitly oracle
controls, not cheap features, new labels or a model selection result.

Each dense panel contains at most eight sources, all exposed by the unchanged
selector's bounded quota, with one endpoint selected per source. This isolates
within-source choices; it cannot establish full-floor macro selection or native
quality. Full-proxy oracle selection must have zero conditional regret, component
sums must match original proxy gains and every frozen input hash must verify.
Density/congestion terms stay in the comparison. No position, action, ownership,
model weight or training split changes. Execution: `endpoint_component_execution.txt`;
outputs: `endpoint_component_probe/`.

The component probe completes **384 observations / 221 source-input hashes**.
All 4,608 method rows pass the component/oracle checks. Equal-design best
recorded gains (all sources exposed) are:

| Within-source panel method | Seed 0 | Seed 1 |
| --- | ---: | ---: |
| Parent | 0.000013711181 | 0.000026123213 |
| Uniform | 0.000027204652 | 0.000024246839 |
| Exact wirelength oracle | 0.000031183372 | 0.000024188886 |
| Exact congestion oracle | 0.000077632295 | 0.000045508270 |
| Exact density + congestion oracle | 0.000093031524 | 0.000053879479 |
| Complete proxy oracle | 0.000094520004 | 0.000054786868 |

Density/congestion recovers **98.43% / 98.34%** of the best mean panel gain and
reduces parent conditional regret by **95.74% / 95.23%**. Wirelength alone does
not supply that signal. These are repaired-outcome oracle comparisons on
training panels, not a predictor or native quality result. Evidence:
`endpoint_component_checked.json`.

`test/diagnostic/hierarchy_endpoint.py::EndpointPressure` now prototypes an
observable predictor using the existing `_unit_pressure` and `_tail_view`.
It returns exact touched-net wirelength change and frozen-tail weighted
density/congestion changes from complete incident routes, hard blockage and
macro footprints. Only private position/cache copies change, then restore even
on failure. Rebuild the context for each floor snapshot. These latter terms are
linearized pressure, not exact whole-floor density/congestion. No hierarchy,
ownership, API legality or production path changes.

All **17 focused checks** pass (13 new endpoint cases and four existing tile
cases), covering full-floor versus incident contributions, shared nets, ports,
bundles/swaps, hard blockage, disconnected macros, API precision, immutability
and exception recovery. Evidence: `endpoint_pressure_verification.json`.
The matched smoke/full protocols freeze coefficients before observations.
`diagnose_hierarchy_endpoint.py` reconstructs original training states, checks
complete baseline legality/contracts, requires exact field/state hashes, and
compares every legal repaired wire feature with its saved component label.
Every source numeric scoring array and complete hierarchy must stay unchanged.
The runner emits feature data, never new placements, labels or model weights.

The first smoke is preserved after an overstrict assertion rejected a legal
zero-repair baseline fallback. Its full scan never starts. Corrected V2 accepts
that existing fallback and asserts zero gain/components and no admission there;
feature formulas and coefficients are unchanged. Protocols:
`endpoint_pressure_smoke_v2_protocol.json`, `endpoint_pressure_full_v2_protocol.json`;
execution: `endpoint_pressure_v2_pipeline_execution.txt`. Raw unmasked predictors
are the primary signal comparison; legal masks and repaired-coordinate features
remain oracle controls. Extraction timing is not whole-rollout latency.

V2 completes the full **384-observation / 48-design-per-seed** training probe.
All **423** source/input hashes verify, every **20,459** legal repaired wire
feature matches its saved exact component label, and all source scoring arrays
and complete hierarchy metadata stay unchanged. There are 41,003 feature calls;
raw/repaired feature arithmetic takes 8.144 / 8.459 seconds per seed, excluding
environment reconstruction. These are component measurements, not native timing.

| Exposed-source training-panel method | Seed 0 selected gain | Seed 1 selected gain |
| --- | ---: | ---: |
| Parent | 0.000013711181 | 0.000026123213 |
| Uniform | 0.000027204652 | 0.000024246839 |
| Raw complete frozen-tail pressure | 0.000060584848 | 0.000030903462 |
| Raw density/congestion pressure | 0.000057087366 | 0.000030806189 |
| Repaired complete pressure oracle | 0.000077404647 | 0.000042551109 |
| Complete proxy oracle | 0.000094520004 | 0.000054786868 |

Raw unmasked pressure improves the parent and uniform within-source choices in
both seeds. This is a measured input signal, not a retained model or full-floor
source-selection result. The exact proxy still decides admission, and no
native output is created here. Evidence: `endpoint_pressure_checked.json`.

The independent audit verifies **531 input hashes / 122 source snapshots**,
replays all **7,680** method rows and design means, reproduces all **20,459** wire
labels and matches **16** smoke/full states bitwise. It also checks **27**
fresh complete-floor routing/density rebuilds at the fixed baseline weights;
maximum discrepancy is **2.4634e-16**. This proves the frozen-weight feature
arithmetic, not equality to changing nonlinear density/congestion tails. The
first audit is preserved after missing standard initialization of its fresh
reference PLC; V2 uses canonical scoring preparation and changes no feature data.
Evidence: `endpoint_pressure_full_v2/independent_audit_v2/`.

Before fitting, build and measure bounded batched context using the existing
net/footprint routines. Preserve the exact CPU features as reference and label
any rectangular-route approximation explicitly. Full proposal pools and paired
rollout timing remain unmeasured; per-feature CPU timing cannot establish their
feasibility. Do not trim source/candidate tails to hide that cost. Any subsequent
candidate/control fits must initialize original parents and pass unchanged
two-seed native gates. This probe does not resolve any of the six requirements
by itself.
Original parents remain selected; all ten tests stay sealed and all six repair
requirements remain active.

The next component is `hierarchy_endpoint_batched.py::BatchedEndpointPressure`.
It ports the checked functional rather than introducing a rectangular routing
surrogate. Complete incident-net CSR includes ports, shared nets and bundle
members. Degree buckets cap padded pin-coordinate work; a net larger than the
262,144-pair bound streams all pins. Exact native L/three-pin/star route
projection, frozen footprint integrals and hard blockage return float64
features with native add/subtract order before float32 API rounding. The bound
does not cover full catalog storage, resident topology or encoder attention.

The first **30-check** CPU/CUDA suite passes, but its real-query replay stops
at **2.0438e-9** against the fixed 1e-9 feature tolerance. Independent breakdown
isolates hard blockage: wire, routed nets and native target coordinates agree.
Integer cell indices multiplied by a Python float had silently used float32,
introducing a sliver outside the intended cell boundary. The correction uses
the existing float64 cell tensor. The failed attempt and numeric diagnosis stay
archived; no labels, coefficients or tolerances change. The corrected **32-check**
suite passes, including noninteger grids on CPU/CUDA and all 3,360 distinct
small-grid three-pin configurations per device. Evidence:
`endpoint_batched_smoke/failure.json`, `endpoint_batched_numeric_diagnosis/`,
`endpoint_batched_numeric_breakdown.json`, `endpoint_batched_verification_v2.json`.

The fixed smoke/full replay uses `endpoint_batched_smoke_v2_protocol.json` /
`endpoint_batched_full_v2_protocol.json` and
`endpoint_batched_pipeline_execution_v2.txt`. It checks every recorded raw
feature and legal repaired feature, source numeric/hierarchy immutability, pin
and macro tile bounds, and any changed selections from numerical ties. Its
component timings are not paired full-pool or native rollout measurements.
There are no new weights, placements or reserved-test evaluations.

The fixed replay completes **384 states**, **20,459 distinct legal wire labels**
checked on both devices (**40,918 device checks**), and all source numeric and
hierarchy immutability checks. The maximum feature difference is **4.4409e-16**
on CPU/CUDA. Actual maximum pin-coordinate work is 170,728 pairs and macro work
64 rows, both below the 262,144 bound. This is bounded projection work, not a
bound on the complete candidate catalog or encoder memory.

The independent audit replays **4,224 selected-metric rows**, **1,920** unchanged
scalar/baseline reference rows and **176** smoke/full rows. It verifies **535
input hashes / 123 source snapshots** and all distinct wire-label counts.
Raw full-pressure selected means match the scalar reference in both seeds.
Across component controls, numerical ties change 40 / 42 selection instances,
with maximum scalar margins **2.17e-19 / 4.34e-19**. Density/congestion-only means
therefore differ slightly (0.000057077407 / 0.000030837323), while full-pressure
means stay 0.000060584848 / 0.000030903462. No tie quantization or runtime ranking
change is introduced to hide this difference. Evidence:
`endpoint_batched_full_v2/independent_audit/summary.json`.

CPU raw/repaired projection takes 3.559 / 3.703 seconds per seed, plus setup
4.459 / 4.631 seconds; CUDA projection takes 13.664 / 13.228 seconds, plus setup
10.273 / 9.826 seconds. These are small-panel component totals from one replay,
not paired old/new native speed measurements. CUDA launch/transfer overhead may
amortize differently on full pools; that remains a measured question.

`endpoint_fullscan_protocol.json` / `endpoint_fullscan_execution.txt` register
complete first-snapshot scans on training floors `fix_syn10_xl` (parent seed 0)
and `ibm02` (parent seed 1). Each arm warms once, followed by ABBA baseline versus
context scans. The same existing streaming scaffold supplies every base/refined
query, including coverage rescores. Context values are computed then discarded;
complete pool fingerprints, parent selected indices/points and work counts must
stay bitwise equal. Timings include context setup, encoder, all query decoding
and synchronized feature output checks. This measures added feature cost on
full pools, not a new selector, whole-rollout speed or two learning replications.

The first XL context warmup completes all **3,902,602** base/refined query rows
in **286.033 seconds**, with parent queries, selected indices/points and work
statistics identical to its baseline warmup (**5.371 seconds**). The first
measured baseline takes **4.625 seconds**; the ABBA comparison is still running,
so no repeated measured ratio is reported. A separate CPU work counter ran
during the context warmup, never during a measured arm. This warmup is therefore
not a paired latency estimate.

The counter enumerates all **3,771,034 base rows** across 461 input chunks and
finds **8,860 projection windows** and **2,259,548,634 pin/member scheduling cost
units** before shared-net union deduplication. Per-unit complete-incident pin
cost has median 295, 99th percentile 527.8 and maximum 702. These are exact
base-pool scheduler counts, not actual post-dedup pin evaluations or the full
refined/coverage work total. Evidence: `endpoint_fullscan_work_count.json`.
Bounded memory has not removed repeated net work or kernel launch overhead.
Any further fitting should wait for a feasible equivalent projection; keep
unchanged full query tails and the checked scalar functional as references.

The first measured XL context arm completes in **309.005 seconds**, versus
its preceding baseline **4.625 seconds**. The reverse pair and second floor
are still running; no repeated ratio is claimed yet. The next minimal probe,
registered in `endpoint_compile_protocol.json`, compiles the same `_pins`,
`_three`, `_tile` and `_macro_values` CUDA equations with installed
`torch.compile(dynamic=True, fullgraph=True)`. Its candidate stays in an offline
`.txt` artifact; canonical Python and features remain unchanged. Existing
CPU/CUDA boundary, route, API rounding and memory tests must pass with the
compiled entrypoints before any latency trial. Compilation failures or changed
numerics reject the candidate; eager fallback cannot count as a pass. This
probe waits for the live timing job to finish so compilation cannot contaminate
its measured arms. No model fitting or checkpoint selection is authorized by
this component check alone.

The complete eager catalog trial passes its independent audit: **143 input
hashes / 123 source snapshots**, all parent query/point fingerprints and
selections unchanged, and **64 scalar feature checks**. Both paired directions
show severe added feature cost:

| First-snapshot pool | Query/head rows | Parent scan seconds | Eager context seconds | Paired context / parent |
| --- | ---: | ---: | ---: | ---: |
| XL, original parent seed 0 | 3,902,602 | 4.6246 / 4.9520 | 309.0046 / 319.5496 | 66.8180 / 64.5297 |
| IBM02, original parent seed 1 | 255,914 | 0.5172 / 0.5224 | 8.3493 / 8.4774 | 16.1437 / 16.2293 |

IBM02 has 231,541 unique base/refined rows plus coverage rescoring; the XL
pool has no extra coverage head work. Actual pin-coordinate tiles stay under
199,388 pairs, and macro tiles under 4,678 rows. CUDA peak allocations are
178,299,392 / 73,299,456 bytes for context, versus 174,095,360 / 69,597,184 for
the matched parent scaffolds. Host RSS is cumulative and cannot compare arms.
These scans compute then discard features and produce no native placement;
they reject eager feature cost, not the recorded training signal. Evidence:
`endpoint_fullscan_checked.json`.

The first compiler variant is rejected: **11/15** checks pass, with scalar
CUDA indexing unsupported inside compiled pin updates and float32 API rounding
changed by up to **1.4306e-6**. A whole-feature discrepancy reaches **3.38e-8**.
The failure is preserved at `endpoint_compile_verification/failure.json` with
129 frozen input hashes. There is no tolerance relaxation, eager fallback or
timing claim for this variant. The compiler API used here is
[reference 61](REFERENCES.md#ref-61); source framework behavior is separate from
these VivaPlace measurements.

The canonical offline class now extracts `_pin_values` after eager coordinate
rounding and pin-cell lookup, and `_footprint_values` after eager discrete hard
blockage geometry. Equations and configuration are unchanged. All **32 eager
checks** pass and **eight CPU/CUDA old/new cases** match bitwise against the
archived eager source. Evidence: `endpoint_geometry_boundary_review.json` /
`endpoint_geometry_equivalence.json`. No compiler is enabled by this extraction.

The follow-up compiles only `_three`, `_pin_values` and `_footprint_values`.
All **15 component checks** pass with **10 compiled graphs**, no graph breaks
or fallback, and **130 input hashes** verified. Evidence:
`endpoint_compile_v2_verification/summary.json`. It is a separate `.txt`
candidate, not a selected model or canonical runtime change.

`endpoint_compile_fullscan_protocol.json` now registers one complete XL check.
Every warmup-context row is compared with eager features at the unchanged
1e-9 feature / 1e-10 wire tolerances; the eager feature hash must match the
previous complete pool bitwise. This dual-evaluation warmup is not a latency
measurement. Subsequent ABBA parent/compiled scans measure warmed context cost,
including setup. The installed compiler cache limit stays unchanged and any
graph break or eager fallback rejects the run. All ordered queries and original
parent decisions must remain exact. No fitting, new native outputs, reserved
test runs or production promotion occur in this stage.

`endpoint_native_protocol.json` registers the next frozen control before native
outputs. It tests only raw summed wire/density/congestion pressure, with unit
coefficients already carrying the checked native weights. Original parent
coordinate heads remain frozen. Parent, parent-uniform, pressure and
pressure-uniform share the 64-proposal / 32-coverage budget, four steps and
destination expansion quota; the matched pressure-uniform control uses the same
proposer rule. Scores may change refined destination choices. Known legality
and repaired-coordinate oracle data never enter its ranking.

This control uses eager **CPU** context to separate the native signal from the
pending compiler performance result. Every observation prepares an independent
PLC; one extra known-baseline preparation score per design is recorded. The
source episode's position/cache objects and values, hierarchy bytes and canonical
edge identity must stay unchanged. A fresh context must reproduce its observed
field. This is private diagnostic state, not a repair of the production rollback
cache. Context cost is included in native elapsed time, but these quality runs
are not paired whole-rollout timing comparisons.

The queued serial pipeline first waits for the current compiled timing process
to terminate, audits a completed compiled run or archives its failure, and runs
`endpoint_native_preflight_execution.txt` on **one training design only**.
That forward-only preflight checks 32 sampled scalar pressure features and
unchanged decoder outputs/weights before the frozen native comparison can start.
It creates no placement or training feedback.

The native stages reuse the four ownership validation floors, six synthetic
validation floors and five IBM validation floors. Both seeds must improve mean
proxy by more than 1e-6 against parent, parent-uniform and the matched proposer
uniform; a failed stage prevents later folds. All sixteen initial parent/control
outputs must match archived coordinates, traces and exact counters bitwise.
Original numeric limits, complete revised contracts, retained ancestry and the
0.005 fresh current whole-floor ownership gate remain mandatory. No optimizer,
failed checkpoint initialization, coefficient search, reserved-test evaluation
or production promotion is part of this control. Native success would justify
the next matched learned trial, not prove a learned model gain.

The compiled complete-catalog audit finishes: every **3,902,602** query feature
row matches eager within the frozen tolerances, with maximum differences
**0 / 1.4958e-16 / 7.9798e-17** for wire/density/congestion. The eager reference
hash and all parent queries/selections stay exact. **141 input hashes / 123
source snapshots**, 32 scalar samples and no compiler fallback verify.
The warmed parent scans take **6.4944 / 7.2704 seconds**, versus compiled
context **218.6024 / 228.7847 seconds**: ratios **33.6601 / 31.4681**. Four
compiled graphs are used across the run. This remains large added inference
cost; no compiler or learned model is selected. The earlier eager trial is not
a contemporaneous paired eager/compiled speed comparison. Evidence:
`endpoint_compile_fullscan_checked.json`.

The training-only native adapter passes **32 scalar checks**, maximum feature
difference **9.108e-17**, with decoder outputs/weights and source episode state
unchanged. It records one independent known-baseline preparation score and
creates no placements or training feedback. Evidence:
`endpoint_native_preflight/summary.json` (132 input hashes).

The frozen CPU raw-pressure control passes its first two reused folds for
both original parent seed proposers:

| Native fold/method | Seed 0 mean proxy | Seed 1 mean proxy |
| --- | ---: | ---: |
| Ownership (4), parent | 1.3496031600 | 1.3495760996 |
| Ownership, pressure | 1.3486784118 | 1.3487100105 |
| Ownership, matched pressure-uniform | 1.3497433980 | 1.3498711122 |
| Synthetic (6), parent | 0.8763158124 | 0.8763124805 |
| Synthetic, pressure | 0.8761186919 | 0.8759292412 |
| Synthetic, parent/matched uniform | 0.8761764214 | 0.8761885062 |

Improvements against the strongest controls are **0.0009247482 /
0.0008660891** on ownership and **0.0000577295 / 0.0002592650** on synthetic.
These are native runner results with original exact gates and no ownership
transfers so far. The protocol advances to the five-design reused IBM fold.
The planned **120-output / 60-parent-replay** API audit is registered in
`endpoint_native_api_audit_protocol.json`; its intended scope recomputes final scores,
retained trace gains/0.005 ownership gates, protected roles, unit rigidity,
retained ancestry, original numeric limits and final revised contracts.
The full matrix is subsequently censored after a complete first-IBM-seed
counterexample. This is a frozen ranking control, not a learned checkpoint
result; all six requirements remain active and all ten reserved tests sealed.

The complete IBM seed-0 pressure mean is **1.2288805312517574**, versus parent
**1.2288476473656584** and parent-uniform **1.228831442909419**. Regressions
are **+0.0000328838861 / +0.0000490883423**, so the universal two-seed gate
cannot pass regardless of the unfinished arms. Remaining native work is stopped
at **97/120 outputs**; no unrun scores are imputed. The two complete earlier
folds receive an independent 80-output / 40-parent-replay audit. A separate
audit verifies all 15 complete first-IBM-seed parent/uniform/pressure outputs
and ten parent replays. All **95 outputs / 50 replays** pass fresh scalar
scoring, original numeric limits, protected roles, complete units, retained
ancestry and revised contracts; maximum scalar-score difference is zero. Two
extra completed IBM pressure-uniform outputs remain unaudited. The planned
full 120-output audit is unused. The frozen rule is rejected, with no ownership
transfers and no checkpoint selection. Consolidated evidence:
`endpoint_native_checked_rejection.json`.

`endpoint_training_features_protocol.json` then freezes training-only raw
context preparation. It covers all original and dense query rows for the
48-design/four-state/two-seed cohort plus the seven shared private recovery
states: **391 states / 87,268 queries**. Every row is checked against literal
scalar pressure; maximum wire/density/congestion differences are **9.72e-17 /
1.44e-16 / 1.45e-15**. All original labels, committed trajectories, query rows
and **94** qualifying ownership labels remain unchanged. All **525 input
hashes / 123 source snapshots / 103 output hashes** verify. There is no fitting,
new native placement, validation trajectory or reserved-test access. This
preparation excludes the 140 historical observations per seed used by the
earlier 339-state sampler; any subsequent trial must explicitly match its data
scope between arms. Evidence: `endpoint_training_features/artifact_audit.json`.

The next offline value-calibration prototype, `hierarchy_endpoint_policy.py`,
freezes the original parent encoder and coordinate decoder. A zero-initialized
residual head receives the existing query context and three pressure inputs;
the matched control computes the same features but supplies zeros. Features
use the existing reward scale and target clipping, with no fitted evaluation
normalization. `fit_feedback(..., train_actor=False)` freezes coordinate weights;
the default remains actor training. Existing exact loss, state sampling, drift
checks and Adam rollback remain unchanged. All **441 verification checks** pass
(four existing PyTorch deprecation warnings). Four archived/current default
trainer comparisons are bitwise equal for weights, Adam, update history and
RNG on CPU/CUDA with full/frozen encoding.

`endpoint_calibration_protocol.json` freezes the matched learned trial before
fitting: four **160-update** fits (zero-input/pressure head for each original
seed), identical initial residuals and state schedules, and **199 training
states per seed** (192 dense ordinary plus seven unchanged private states).
Both arms omit the 140 historical-prefix observations while retaining original
parent weights bitwise. Only the new residual trains; all accepted coordinate
drift must be zero. Native parent, parent-uniform, zero-head, zero-head-uniform,
pressure-head and pressure-head-uniform share original proposal/refinement
quotas. Both new heads compute raw context, including the zero-input arm.
Pressure must beat all five controls by more than 1e-6 mean proxy in each seed
on owner, synthetic and IBM stages; a failed stage stops later folds. Parent
outputs must replay archived coordinates, traces and exact counters bitwise.
All saved outputs require independent API/contract/scalar audits. This is
registered work; native results were unknown at registration and no production
promotion is authorized.

All four calibration fits complete **640/640 accepted updates**, with zero
coordinate drift and bitwise unchanged parent encoder, coordinate and original
value weights. Initial heads and per-seed state schedules match across arms.
The first reused owner fold completes all **48 native outputs**:

| Method, owner fold (4 designs) | Seed 0 mean proxy | Seed 1 mean proxy |
| --- | ---: | ---: |
| Parent | 1.3496031600 | 1.3495760996 |
| Parent-uniform | 1.3498817822 | 1.3498711122 |
| Equal-update zero-input head | 1.3498849593 | 1.3497348615 |
| Zero-head-uniform | 1.3498252503 | 1.3498711122 |
| Pressure head | **1.3483454986** | **1.3490095224** |
| Pressure-head-uniform | 1.3498817822 | 1.3498711122 |

Gains against the strongest controls are **0.0012576615 / 0.0005665772**,
passing the first-stage two-seed gate. These preliminary native outputs retain
**zero ownership transfers**; the fold name does not establish learned
reassignment. The trial advances to reused synthetic validation, followed by
IBM only if both seeds pass. Independent API audit and training-only pool
diagnosis are queued serially after the exact current native process terminates.
The pipeline never starts or restarts that process. It preserves the Python
source freeze, audits all completed stages and all fits, then measures known
training-coordinate selection without fitting or checkpoint selection.
Protocols: `endpoint_calibration_api_audit_protocol.json`,
`endpoint_calibration_pool_protocol.json`,
`endpoint_calibration_postprocess_pipeline_protocol.json`.
The learned trial and audits remain incomplete; original parents stay selected.

The synthetic stage also passes both seeds after all **120 outputs** from the
first two folds complete. Pressure-head means are **0.8759893713 /
0.8761050056**, against strongest controls **0.8760644904 / 0.8761885062**;
gains are **0.0000751191 / 0.0000835006**. The first seed's strongest control
is its matched pressure-head-uniform proposer, not parent-uniform. The trial
advances to reused IBM validation. These learned outputs still need the queued
independent audit; no checkpoint is selected or reserved test used.

The next unimplemented scaling hypothesis is recorded in
`endpoint_incremental_cache_hypothesis.json`: cache complete sink-cell occupancy
and extrema by unit, then recompute only moved pins while retaining all untouched
pin contributions, driver changes and three-pin routing cases. Sparse occupancy
must avoid net-count times grid-size storage. This is a proposed exact reuse of
immutable data, not an approximate net filter or measured speedup. No Python
source changes are allowed until the current native/audit/diagnosis pipeline is
terminal; original numeric tolerances, full catalogs and paired native gates
remain required.

The read-only `endpoint_cache_work_protocol.json` study measures that reuse
opportunity without changing the extractor or loading a learned model. It
enumerates every base query in bounded chunks; refined and coverage rescoring
rows are excluded. After exact shared-net union, the XL training floor has
**2,247,765,564** incident pin rows versus **291,706,682** moved-unit pin rows
across **3,771,034** base queries: **87.02%** of projected pin rows are unchanged.
IBM02 has **45,042,388 / 9,422,498** rows across **196,405** queries, or
**79.08%** unchanged. These are exact work counts, not measured speedups.

Complete sink-cell occupancy requires **85,201 / 19,694** sparse entries. Using
int64 cells/counts/pointers would take **1,571,224 / 392,456 bytes**, versus
**520,000,000 / 62,648,640 bytes** for dense int64 net-by-grid counts. Proposed
top-three distinct-owner extrema storage adds **4,992,000 / 1,856,256 bytes**.
All pins, fixed ports and net fanouts remain represented. The study checks
**214,008** sampled baseline owner exclusions against full owner extrema;
this does not verify moved-coordinate features or a new pressure implementation.
Potential driver changes still touch **219,342,823 / 5,362,824** baseline sink
rows, so driver handling cannot be omitted from the prototype.

An independent check compares **1,455 literal query unions** distributed across
every base chunk with the compiled counter and verifies full-catalog unit-frequency
identities exactly. All source/input hashes and source positions/cache/hierarchy
checks pass. Both studies use a separate process and training inputs only; their
overlap with the fixed-work quality trial supplies no latency comparison.
Evidence: `endpoint_cache_work/artifact_audit.json` and
`endpoint_cache_work_checked.json`. The proposed cache remains unimplemented;
current native and queued audit/diagnosis sources remain frozen.

`endpoint_calibration_api_first_two_protocol.json` adds an early independent
audit of the two completed learned folds while fixed-work IBM quality replay
continues. All **120 API outputs / 40 bitwise parent replays**, original numeric
limits, protected roles/bundles, complete units, retained ancestry, revised
contracts and retained trace gains pass. Fresh scalar-score difference is
**zero**. All four fits have 160 accepted updates each, unchanged parent weights
and paired state orders; **1,189 input hashes** verify. This partial audit
excludes live IBM files and mutable trial results/selection. Evidence:
`endpoint_calibration/independent_api_first_two_folds/summary.json`. Its legacy
JSON key `all_640_fits_and_frozen_parent_weights_checked` denotes **640 updates
across four fits**, not 640 models. The full-trial audit remains queued and no
checkpoint is selected.

The training-only `endpoint_joint_coverage_v2_protocol.json` probe then tests
whether physical priorities improve coordinated proposal coverage on the 391
stored states. It uses raw stored endpoints and their checked pressure sums,
the existing 64-query source/coverage chooser, and unchanged `joint_proposals`
with at most 16 additional complete-unit patches. Exact outcomes never rank
these patches. All ownership patches retain the original 0.005 fresh whole-floor
threshold and staged complete contracts. Joint labels stay separate from atomic
feedback; original positions, roles, confidence, bundles and numeric limits stay
unchanged. This is conditional additional coverage on stored pools, not a
learned or equal-budget native gain.

The first attempt is rejected before accepting any joint results: it passed the
literal setter an already-patched PLC whose fast numeric position cache stayed
at baseline. A fresh unpatched PLC confirms the saved first atomic gain
**-0.07901755375218933** as **-0.07901755375218944**; the mixed scorer incorrectly
reported zero gain. The corrected attempt isolates all literal baseline,
atomic-reference, joint and restoration scores on a separate PLC, preserving
every tolerance and gate. This private setup correction is not a global rollback
cache repair. The original failed attempt/protocol and label archives remain
unchanged. Evidence: `endpoint_joint_reference_diagnosis.json` and
`endpoint_joint_coverage/failure.json`. The corrected collection is running;
no new joint result or model selection is claimed yet.

The corrected probe has now found ordinary-training joint patches exceeding
their recorded atomic-pool oracle. `endpoint_joint_native_witness_protocol.json`
freezes two such conditional witnesses before native controller replay. On IBM09,
a two-unit patch gains **0.001087009754**, versus recorded atomic best
**0.000828677870**; on IBM12 a three-unit patch gains **0.001537020445**, versus
**0.000889952761**. Both pass the real native episode controller, reject their
exact reverse as a proxy regression, and restore the retained best state exactly.
Independent literal final scores, zero hard overlaps, original numeric limits,
roles, bundles and retained ancestry pass; atomic credit stays empty and separate
from the joint result. No ownership changes occur. These are two training-only
controller truth witnesses, not learned selection, indivisible synergy, or an
equal-budget system improvement. Evidence:
`endpoint_joint_native_witness/artifact_audit.json`. The full 391-state coverage
collection remains running.

The separate constituent audit verifies every complete-unit move at that same
baseline and all orders, with a literal unpatched PLC and the original positive
gain gates. IBM09 reaches the identical target through either improving order.
IBM12 cannot admit its third move in any order, but the two improving moves
gain **0.0015693350363421565**, exceeding the full patch by
**0.00003231459150931926**. Its positive interaction term therefore does not
establish a need for the third move. Neither witness requires an indivisible
joint action to reach equal or better quality. These are training-only credit
diagnoses, with no new placement outputs or learned selection. All 141 hashes
verify. Evidence: `endpoint_joint_credit_checked.json`.

Cache development now uses a separate runtime source copy under
`endpoint_cache_isolated/`, preserving all **124 canonical live-source hashes**.
This isolates implementation work from the earlier active-tree waiting condition;
promotion into the active tree and paired timing still wait for the registered
live runs. Asset links are used only for reading. The unselected CPU-only
`hierarchy_endpoint_cached.py` prototype keeps original work windows and footprint
logic, reprojects every moved pin, and reuses complete sparse sink-cell counts
plus extrema from the first three distinct owners. Fixed/unowned pins remain
represented, and driver changes and the three-pin routing cases remain explicit.

All **nine** isolated checks pass, including scalar and existing CPU/CUDA
references, budgets 3/16/262144, complete bundles at half-ULP API boundaries, and
**3,360** distinct three-pin cell arrangements. This verifies the CPU prototype;
it does not add a cached CUDA backend. An initial corpus replay stops before
checking features because the isolated copy lacked a benchmark truth-helper
dependency. That attempt is archived unchanged. Ten remaining test Python
dependencies are copied into the isolated tree without changing the algorithm.
`endpoint_cache_isolated/verify_full_v2_protocol.json` then freezes every
**391-state / 87,268-query** training comparison against the scalar-checked golden
features. Runtime import checks reject canonical `src/` or `test/` dependencies;
only this isolated runtime is frozen by its replay. Complete inference catalogs,
learned-policy outputs, paired native quality/latency and active-tree integration
remain unverified. No performance claim or checkpoint promotion follows from the
focused tests.

The isolated cached-feature replay completes all **391 states / 87,268 queries**,
including the seven private states. Wirelength and density differences are
**zero**; maximum routing difference is **1.1102230246251565e-16**, within the
unchanged 1e-9 feature / 1e-10 wire gates. Every source position/cache/hierarchy
and original pin/macro work-window bound passes. This establishes equivalence
on the full training-query corpus, not the complete inference pool. The
reward-scaled float32 inputs differ on **406 rows** at tiny magnitudes, so
learned-output identity cannot be assumed. Policy-output checks, complete XL
catalog comparisons, paired native quality/latency and active-tree promotion
remain outstanding. Evidence:
`endpoint_cache_isolated/verify_full_v2/artifact_audit.json`.

Two further isolated functional checks are registered and running. The policy
check reuses the two frozen fitted pressure heads only for forward diagnosis,
covering **398 state/model pairs / 133,024 query/model pairs** (private states
are evaluated for both models). Identical inputs certify unchanged calls;
every chunk of a changed-input state must reproduce all eight outputs with zero
numeric tolerance. The complete-catalog check compares every cached CPU feature
with the existing checked eager CUDA implementation across **3,902,602** XL
queries, including all ordered base/refined/coverage work. Original selected
parent query/point fingerprints, selected IDs and exact scan counters must match
the archived scan. These features never affect that parent's selection.
Both checks preserve the original numeric and work limits; neither supplies a
timing comparison while other jobs run. Protocols:
`endpoint_cache_isolated/policy_identity_protocol.json` and
`endpoint_cache_isolated/catalog_protocol.json`.

The isolated policy-output check completes **398 state/model pairs / 133,024
query/model pairs**. It executes **106,229** old/new forward pairs across **143
chunks** and certifies **26,795** remaining pairs through identical inputs.
The **540** changed float32 input rows count private queries for both models;
the unique feature corpus had 406. All eight executed outputs—gain, legality,
admission, priority, point, residual, boxes and span—match with **zero numeric
difference**. All **844 input hashes** verify. This is stored training-coordinate
identity for the two frozen fitted heads, with no optimization or checkpoint
selection. Evidence: `endpoint_cache_isolated/policy_identity/artifact_audit.json`.
The complete XL catalog subsequently passes all **3,902,602 feature rows** in
**478 calls**. Maximum wire/density/routing differences are **2.17e-18 / 0 /
1.04e-17**. The archived ordered query/point fingerprint, selected IDs and exact
scan counters remain unchanged; all **210 hashes**, **64 scalar samples**,
work-window bounds and source/cache/hierarchy checks pass. Features do not
affect parent selection in this functional check. Evidence:
`endpoint_cache_isolated/catalog_checked.json`. Paired native quality and
whole-rollout latency remain unmeasured; concurrent functional timings support
no speed claim.

The learned calibration then completes the IBM pressure-head arm for seed 1.
Its mean **1.228866911234444** regresses by **0.0001087507074977** against
its parent **1.2287581605269462**. Seed 0 scores **1.2288253532020625** and
beats its strongest control **1.2288312968303647** by **0.0000059436283022**,
but the required two-seed gate therefore cannot pass. The final uniform arm and
registered complete independent audit/pool diagnosis continue; these runner
results do not replace that audit. No fitted checkpoint is selected, the
original parents remain retained, and no reserved test is opened.

All **180 native outputs** subsequently complete and the trial selects no
checkpoint. Both original parent methods replay their archived coordinates,
traces and counters bitwise across **60 outputs**; the terminal runner verifies
**897 input hashes / 124 Python sources**. The full independent API audit then
passes all **180 outputs / 60 bitwise parent/control replays / 1,333 hashes**,
with zero fresh scalar-score difference and complete original/revised contracts.
The original training-pool diagnosis also completes all 398 observations. Its
**1,592 method observations** exactly reproduce the existing-priority/uniform
metrics from the separate component diagnosis. Evidence:
`endpoint_calibration_checked_rejection.json` and
`endpoint_score_components_checked.json`.

`endpoint_score_components_v2_protocol.json` separately checks the three value
outputs on every fitted training state, without fitting or native generation.
All **398 state/model observations / 340 hashes** pass. Pressure-head ordinary
equal-design selected gains are **0.0000982624 / 0.0000594088**, versus parents
**0.0000812368 / 0.0000462570** and uniform **0.0000702622 / 0.0000511728**.
These are known-coordinate training coverage, not validation or rollout gains.
Gain-only ranking changes pressure coverage by **+2.80e-7 / -4.70e-8**; positive
gain times admission probability worsens ordinary coverage in both seeds.
This does not justify replacing the score with those rules. The pressure heads
include five qualifying ownership queries in two private states per seed, but
larger undo gains still dominate retained recovery outcomes. No native ownership
commit follows from this diagnosis. The first checker attempt reconstructed CUDA
transcendental operations on CPU and is preserved as a diagnostic failure; v2
checks original priority identity on CUDA with unchanged zero tolerance.

The physical-priority joint collection also completes all **391 states**:
**6,256 proposed / 1,153 legal / 46 admitted** additional patches, with six
beating their stored atomic-pool oracle. Of **848 ownership proposals**, 126
are legal and zero qualify. All **1,173 independent atomic references**, complete
contracts, unchanged roles/positions/limits and **528 input hashes** pass.
These separate joint labels do not enter atomic feedback, and this collection
does not compare equal native budgets. Evidence:
`endpoint_joint_coverage_v2/artifact_audit.json`.

`endpoint_cache_isolated/historical_features_protocol.json` registers the next
training-only preparation before any fitting. It reconstructs the **140
historical-prefix states per seed** omitted equally from the 199-state pressure
trial. Every query must retain an explicit recorded coordinate; no current
decoder guesses a missing historical action. Reconstructed positions must match
the saved hash when present, complete normalized positions and fresh baseline
proxy/routing field. All pressure rows compare the checked CPU implementation,
with up to 64 literal feature samples per state. Original archives, 1% source
settings and executed trajectories remain immutable; derived 0.5% admission
flags are separate. This prepares a possible matched data-scope ablation and
does not establish omission as the cause of the failed native gate. No model
fit, validation trajectory, reserved-test access or production change occurs.

Historical preparation completes **280 records / 154,702 queries**, with **17,920
literal feature samples / 359 input hashes** and maximum routing difference
**2.78e-17** against the checked CPU implementation. Neither derived admission
flags nor qualifying ownership counts change; this adds zero ownership-positive
rows. The 24 legacy records without a stored API position hash instead pass
complete normalized-position, fresh baseline and routing-field checks.

The quiet CPU component probe on the first XL training pool measures ten calls
per arm in ABBA order, after two warmup calls. Each call has **128 queries**.
Cached/eager call-time ratios are **0.2216 / 0.2032**, while setup is slower:
**1.1703s versus 0.0795s**. All 209 hashes and original feature tolerances pass.
This is neither a complete-catalog timing nor a whole-rollout speed claim.
Evidence: `endpoint_cache_isolated/timing_probe/results.json`.

`endpoint_history_fit_protocol.json` freezes four fresh **160-update** fits
before training, restoring the 140 historical states equally to pressure and
zero-input arms for **339 states per seed**. Original parent weights initialize
every fit; failed calibration weights do not. The native owner/synthetic/IBM
splits, matched controls, proposal budgets and >1e-6 two-seed gates stay fixed.
Fitting is still pending. Before it starts,
`endpoint_cache_isolated/historical_label_audit_protocol.json` checks up to two
saved legal actions per historical state with a separately loaded unpatched
literal PLC, preserving the 1e-9 gain tolerance. This is a sampled truth check,
not certification of every historical label or a global rollback-cache repair.

The first literal label audit is preserved after 14 records / 28 counterfactuals,
with maximum gain difference 2.66e-15. Profiling finds repeated linear membership
checks in the reference PLC's `get_ref_node_id` dominate its cost. The v2 audit
memoizes only those immutable integer results with a per-PLC bound of module
count plus one; original coordinate setters and proxy functions remain in use.
Original/memoized component dictionaries match bitwise on its first baseline.
This is private reference acceleration, with no framework-file or rollback-cache
repair. It replays the same full ordered sample, rather than dropping the tail.

V2 then stops after 88 modern records / 176 counterfactuals because the auditor
assumes a uniform `applied` convention. `legacy_feedback()` copies intended query
targets into that field for swaps, whereas native `evaluate()` records their
source centers. The actor imitation loss already excludes swaps. A focused IBM02
check verifies both source actions under complete contracts: positive relocation
gain matches exactly and swap gain differs by 2.22e-16. No gain-label defect is
established by the failed metadata check. V3 retains original legacy proposals,
checks their declared field convention, and keeps modern repair/applied checks.
All 280 records and original 1e-9 gain/legality checks remain required; any actual
counterexamples are collected and fail the audit. All attempts stay archived.

The actual fitting-loader preflight passes **339 states / 143,863 query rows /
48 designs per seed**, with 339 distinct audited observation tables. It constructs
no policy and performs zero optimizer updates. The four fresh fits remain pending
until the complete V3 sampled-gain audit passes. Evidence:
`endpoint_cache_isolated/history_loader_preflight.json` and
`endpoint_cache_isolated/historical_legacy_schema_diagnosis.json`.

V3 completes all **280 historical records / 560 sampled legal counterfactuals**,
with zero discrepancies and maximum gain difference **3.5527e-15**. All **446
input hashes** verify; original/memoized component dictionaries match bitwise.
The bounded pin-reference lookup reaches at most 51,955 entries per PLC and is
cleared/restored at each file boundary. This sampled audit does not certify all
154,702 historical labels. The serial pipeline waits for that exact audit
process, verifies its complete pass and source hashes, then starts the four
registered fresh fits once. It never restarts a failed audit or fits incomplete
labels. Those fits are running; original parents stay selected.

Before any native model run, the new pressure heads must pass a **678-state/model /
287,726-query/model** cached/eager output check. All changed-input chunks require
zero difference in all eight outputs; identical scaled inputs certify unchanged
calls. The native quality protocol is also frozen: same owner/synthetic/IBM
folds, five matched controls, original quotas and >1e-6 two-seed gates. It uses
checked cached CPU context with the unchanged materialized selector; archived
199-state results are reused context, not a same-path causal ablation or new
generalization result. No native quality result is available yet.

The separate scaling plan is fixed before these fits: cold four-step ABBA
replays on XL seed 0 and reused IBM10 seed 1, comparing eager/materialized with
cached/streamed execution under the same fitted weights. First-call compilation
and context setup count toward measured rollout time. Independent repeats must
match coordinates, full traces, exact counters and fresh literal scores; both
opposite-order latency ratios must be below one, with lower paired XL RSS.
This combined-path study does not isolate a cache-only speed effect or establish
GPU utilization. The prior unlaunched full-warmup plan remains archived; the cold
revision precedes fitting/native outputs. No pairing has started. Protocols:
`endpoint_history_fit_protocol.json`, `endpoint_history_native_protocol.json`,
`endpoint_cache_isolated/history_policy_identity_protocol.json`, and
`endpoint_cache_isolated/cache_pair_plan_v2.json`.

The four restored-history fits complete **640/640 accepted updates**, with zero
coordinate drift and paired zero-input/pressure state schedules. All **1,129
inputs / 199 source snapshots** verify. An independent read of all four saved
checkpoints compares every parent tensor byte with the original selected parent;
all match. The new-head 678-state/model cache/eager output check is running.
Neither native quality nor whole-rollout latency has been measured for these
weights, and no checkpoint is selected. Evidence:
`endpoint_history_trial/fit_artifact_audit.json` and
`endpoint_history_trial/independent_fit_parent_audit.json`.

The new-head equivalence check completes all **678 state/model / 287,726
query/model pairs**. It executes **250,243** old/new pairs across **260 chunks**
with zero numeric difference in all eight outputs, while identical inputs
certify **37,483** others. The 4,067 changed scaled-input rows include shared
private records for both models. All **1,004 hashes** verify. The serial pipeline
then starts the frozen native quality trial; it never starts native work from an
incomplete identity check or promotes a checkpoint.

The first native fold completes all **48 owner outputs** and passes both seeds:

| Owner-fold method | Seed 0 mean proxy | Seed 1 mean proxy |
| --- | ---: | ---: |
| Parent | 1.3496031600 | 1.3495760996 |
| Equal-update zero-input head | 1.3490241753 | 1.3498921633 |
| Pressure head | **1.3482956383** | **1.3490079492** |
| Matched pressure-uniform | 1.3498817822 | 1.3498561220 |

Gains over the strongest controls are **0.0007285369 / 0.0005681504**. This is
a reused-fold native runner result; all 48 outputs retain **zero ownership
transfers**. Synthetic/IBM stages and the complete independent API audit remain
pending. No data-only causal attribution, new generalization result, model
selection or production promotion follows from this first fold. The current
pipeline is registered in `endpoint_cache_isolated/history_native_pipeline_protocol.json`.

The synthetic fold subsequently passes both seeds, completing **120 outputs**
across the first two folds. Pressure means are **0.8760416139 / 0.8760897276**;
the strongest controls score **0.8760860036** (zero-input head, seed 0) and
**0.8761885062** (uniform control, seed 1). The paired gains are
**0.0000443897 / 0.0000987786**. IBM validation is running, followed by the
independent API audit. The two passed runner gates alone select no checkpoint.

IBM seed 0 completes all six methods: pressure scores **1.2287491180** versus
the strongest control **1.2288312968**, a gain of **0.0000821788**. Seed 1 and
the complete independent audit remain pending. This partial result changes no
selection.

`endpoint_history_private_recovery_protocol.json` registers a separate frozen
forward diagnosis on all **seven existing training-only private states**, with
the same two seeds, six methods, four steps, 64 proposals, 32 coverage queries,
and **0.005** ownership gate. It injects no teacher or undo queries and fits no
weights. Both pressure seeds must retain a native qualifying transfer before
claiming learned recovery; private- and original-floor scores are reported
separately. A private recovery is not a source-floor or generalization gain.
All seven capture/metadata preflights and **244 hashes** pass. The serial
pipeline waits for current native validation and its full API audit before
running the **84** private outputs and a separate literal audit. Retained
ownership steps save their staged revised hierarchy for contract checks.
Evidence: `endpoint_cache_isolated/history_private_preflight.json` and
`endpoint_cache_isolated/history_private_pipeline_protocol.json`. Production,
original parents, and the ten reserved tests remain unchanged.

IBM seed 1 then completes its pressure run at **1.2287130907**, gaining
**0.0000450698** over parent **1.2287581605**. Its pressure-uniform control and
the complete independent API audit are still pending; the two-seed IBM gate is
not yet recorded as passed.

The two cases fixed before fitting are now bound to exact new-head weights in
`endpoint_cache_isolated/cache_pair_protocol.json`: seed-0 training XL and
seed-1 reused IBM10, each with four cold ABBA processes. All **223 input hashes**
are frozen. The timing auditor passes four archived native traces, including
two transfers requiring revised ownership, and rejects seven corrupted
comparisons. It independently replays retained gains, complete units, original
numeric limits and staged revised contracts outside the rollout clock and
memory-peak capture. The serial pipeline waits for private native/API completion,
requires the learned two-seed quality gate, and checks for competing research
compute. A failed quality gate skips timing. No timing has started and no speed
or memory improvement is claimed. Evidence: `cache_pair_preflight_v2.json`,
`cache_pair_pipeline_preflight.json` and `cache_pair_pipeline_protocol.json`
under the isolated directory. No canonical Python source changes.

The final uniform control completes, and all **three native runner gates pass
both seeds**, totaling **180 outputs / 1,142 verified hashes**. IBM pressure
means are **1.2287491180 / 1.2287130907**, versus strongest controls
**1.2288312968 / 1.2287581605**; gains are **0.0000821788 / 0.0000450698**.
The runner qualifies the pressure heads provisionally. The complete independent
API audit is now running; original parents remain selected pending that audit
and the remaining repair requirements. Reserved tests remain sealed.

The complete independent audit subsequently passes all **180 outputs / 60
bitwise parent-control replays / 1,574 hashes**, including every retained fresh
scalar gain, API legality, protected roles/bundles, retained ancestry and original
numeric/revised contracts. Maximum scalar-score difference is **zero**. A separate
post-check rehashes all 1,574 inputs and independently reproduces all three
two-seed mean gates. Evidence: `endpoint_history_checked_native.json` and
`endpoint_history_trial/independent_api/summary.json`. The private 84-output
native diagnosis has started. Cold ABBA remains queued; new holdouts, learned
ownership, learned coordinated gain and whole-rollout speed remain unverified.
Original parents and production remain unchanged.

All **84 private native outputs** then finish. Both pressure seeds retain zero
ownership changes; the original learned parents retain one each. Seed-0
recorded-pool comparison identifies two missed initial ownership actions: gains
**0.4057743179 / 0.1819993925** exceed its full four-step gains
**0.3661393908 / 0.1705993054**. Neither query is in its first 64 scored proposals.
Another state tests a qualifying transfer and selects a stronger non-transfer.
These observations distinguish missed coverage from a useful quality choice;
catalog inclusion, destination refinement, ranking and decoded points remain to
be separated. Evidence: `endpoint_history_private_seed0_coverage.json`.

The first private API checker stops after **36 outputs** because it calls
`read_snapshot` on a complete staged pickle without a companion `.npy`. That
loader expects the companion file. Failed source/protocol/log and all native
outputs remain untouched. The audit-only V2 loads the complete pickle directly;
both actual staged-capture regression checks pass, and an AST comparison confirms
only the reader, protocol path and output directory changed. No scalar tolerance,
contract, model, query or native output changes. The V2 audit is running under
`endpoint_history_private_recovery_api_v2_protocol.json`. The cold pipeline had
correctly stopped before timing and is requeued behind V2 with the same eight
unrun cases, weights, order and quality/latency/RSS gates. No native timing or
placement rerun has occurred. See `history_private_api_v2_preflight.json` and
`cache_pair_pipeline_v2_protocol.json` in the isolated directory.

The audit-only V2 subsequently passes all **84 outputs**, full fresh retained
traces, staged revised contracts and original protections with **zero scalar
difference**. Pressure means are **1.3792187457 / 1.3931786391**, against parent
**1.4879439330 / 1.4948102337** and zero-input head **1.5714015146 / 1.4858424305**.
Despite better aggregate private recovery, both pressure seeds retain zero
ownership changes, so the preregistered learned-recovery functional goal fails.
The original learned parents retain one each. These are training-state recoveries,
with no source-floor or independent-generalization claim. No native output was
rerun. The unchanged cold ABBA cases now start after all API/quiescence gates;
paired latency and memory remain unverified.

`endpoint_cache_isolated/history_private_pool_probe_protocol.json` then freezes
a matched first-state diagnosis on all seven private training captures, both
seeds and parent/zero-input/pressure models. It must exactly reproduce all **84
learned/uniform first query pools** before classifying the **94 known qualifying
ownership actions and seven undo controls** (**606 action/model pairs**). The
report separates base-catalog omission, destination/mode refinement, final
shortlisting and decoded-point difference. Teacher labels never rank proposals;
their recorded gain is attributed only to their saved point. Fresh observations
must match saved unit IDs and tensor fields exactly. No candidate exact scores,
fitting, selector or numeric-gate change is performed. Four classifier self-checks
pass. The queued process uses only standard-library waiting until cold timing
is terminal, then requires a terminal result and quiescence before heavy imports,
hashing or inference. All **466 expected input hashes** are frozen. This is a
training-only diagnosis; it opens no reserved data and promotes no model.

The saved-trace comparison then covers all **14 pressure-head private initial
states**, without inference or new exact scores. Both seeds miss the same two
known ownership actions from their first 64 scored queries. Known one-step gains
are **0.4057743179 / 0.1819993925**; seed-1 full four-step gains are only
**0.3468024432 / 0.1187256209** (seed 0: **0.3661393908 / 0.1705993054**).
Initial state hashes match exactly. This repeats the coverage gap across seeds;
it does not establish whether the query was absent from the full catalogue or
lost in refinement/ranking, nor that a native decoded point equals the teacher
point. Evidence: `endpoint_history_private_coverage_all_seeds.json`. Models,
numeric gates and the live timing inputs remain unchanged.

The first cold XL pair completes with full independent quality/source checks:
materialized **2,444.270007s / 2,666,260 KiB peak RSS**, cached streamed
**543.595066s / 1,760,620 KiB**. Coordinate file bytes, full traces, exact counters
and fresh scores are identical. The time/RSS ratios are **0.2224 / 0.6603**.
Evidence: `endpoint_cache_isolated/cache_first_xl_pair_checked.json`. This is
one training-case pair for the combined execution path, not cache-only, GPU
efficiency or production attribution. The reverse-order XL pair and reused
IBM10 case remain pending; the full preregistered gate has not passed.

The second streamed XL process passes at **551.708141s / 1,757,856 KiB**, with
the same coordinate bytes, complete trace, exact counters and fresh scores as
the first materialized reference. The final materialized XL process is running;
the reverse-order ratio and IBM10 case remain unverified.

Static source/label review finds **57 of 94** known qualifying ownership actions
are relocations outside the base midpoint mode (**57 of 60 relocations**; the
remaining 34 actions are swaps). The grid is 5x5, so base ownership relocation
uses mode 12. Only **two cross-group rows per source**, shared between ordinary
and ownership actions, are expanded to other modes. Both missed best queries
require this expansion. This is a static availability rule, not proof of actual
refinement or ranking. No inference or candidate score is run. Evidence:
`native_ownership_refinement_source_review.json`; the queued native-parity probe
is still needed to locate the observed omissions.

The archived-label review also finds **8 of 11** source/destination groups with
profitable relocation modes have an inadmissible midpoint, covering **41**
qualifying actions. For the first missed group, the recorded midpoint is illegal
while mode 17 gains **0.4057743179**. For the other, midpoint gain
**0.1110949923** is positive but below mode 10's **0.1819993925**. This illustrates
why pointwise midpoint value is not a destination-opportunity target; edge-mode
gain must not be assigned to a different centre query. These are existing teacher
points/labels, not fresh native decoded coordinates or newly scored outcomes.
The actual native gate/point cause remains unverified. No inference or candidate
scoring is run. Evidence: `native_ownership_midpoint_label_review.json`.

The cold XL ABBA case is now complete. Materialized arms take
**2,444.270007s / 2,483.185095s**, and streamed arms take
**543.595066s / 551.708141s**. Both opposite-order time ratios pass:
**0.22239567 / 0.22217761**. Peak RSS is **2,666,260 / 2,667,476 KiB** for
materialized and **1,760,620 / 1,757,856 KiB** for streamed; ratios are
**0.66033320 / 0.65899599**. All four closed output files independently match
coordinate bytes, full traces, exact counters, before/after scores and source
manifests. All child audits pass with zero fresh scalar difference and original
numeric/revised contracts intact. Evidence:
`endpoint_cache_isolated/cache_xl_checked.json`. The reused IBM10 case is still
running, so the complete two-case gate remains open. This is a combined offline
execution comparison, not a cache-only or production speed claim.

### Completed cold execution gate and native ownership-ranking diagnosis

The second preregistered case, reused IBM10 seed 1, completes materialized
arms in **182.619779s / 182.882435s** and streamed arms in
**69.913446s / 76.319453s**. Opposite-order ratios are **0.38283611 / 0.41731429**.
Together with XL (**0.22239567 / 0.22217761**, RSS **0.66033320 / 0.65899599**),
the full registered execution gate passes. All eight closed outputs match
coordinate bytes, full traces, exact counters and fresh scores; all independent
child audits pass. A separate read-only audit rehashes all **223** frozen inputs
and **124** canonical Python sources. Evidence: `endpoint_cache_cold_abba_checked.json`.
This compares combined cached CPU endpoint extraction plus streamed offline
search; it does not establish cache-only, GPU-utilization, model-quality,
generalization or production gains.

After timing, the unchanged proposal probe reproduces all **84** initial native
learned/uniform pools, exact saved unit IDs and nonlocal observation tensors.
It classifies **606** action/model pairs: 94 qualifying teacher actions and seven
undo controls across six seed/model pairs. Each pressure seed places **37** known
ownership actions in the base pool, refines **23**, and leaves **34** unrefined.
No known base destination is omitted. Both strongest missed queries are refined
and then rejected by source ranking. Saved teacher gains were never used to
rank native proposals.

Four fresh decoded-point counterfactuals, plus four matched saved-point controls,
resolve the coordinate ambiguity. Every native point is legal, clears the
unchanged **0.5%** whole-floor gate and beats its matching entire four-step recovery:

| Seed | Training-private state | Native-point gain | Four-step retained gain |
| --- | --- | ---: | ---: |
| 0 | owner_training_0_0 | 0.4053463887 | 0.3661393908 |
| 0 | owner_training_0_2 | 0.1835835370 | 0.1705993054 |
| 1 | owner_training_0_0 | 0.4097765827 | 0.3468024432 |
| 1 | owner_training_0_2 | 0.1825087992 | 0.1187256209 |

Independent float32 API/scalar checks agree within **1.33e-15**; private states,
limits, weights and selectors stay unchanged. These targeted, uncommitted
counterfactuals prove ranking misses, not learned native reassignment. Evidence:
`endpoint_native_pool_checked.json` and
`endpoint_cache_isolated/history_native_point_truth/summary.json`.

The next registered trial changes only the existing gain-weighted ranking-loss
weight **0 to 1** on the frozen endpoint residual head. The original parents,
head seed, **339** feedback states, **160** updates and state order per seed are
matched to the completed pressure-head control. Parent encoder, value and
coordinate bytes remain frozen; signed-gain calibration, drift guards, full Adam
rollback, proposal/refinement rules and 64/32/four-step work remain unchanged.
This differs from the older rejected full-policy ranking trial; it does not
reverse that result. Both seeds must first retain qualifying native ownership
and a nonregressing seven-case private mean before reused validation. Final
retention still requires matched native gains, uniform search and fresh complete
API audits; fitting loss alone cannot pass. Ten reserved tests stay sealed and
original selected parents remain selected. Protocol:
`endpoint_history_priority_fit_protocol.json`.

The first ranking-fit attempt accepts all **160** seed-0 updates, then fails
before saving a checkpoint because its new matched-order audit compares
in-memory tuple items with lists loaded from JSON. No model or native output
is saved. Preserve the failed attempt. V2 changes only the protocol path and
normalizes the in-memory sequence through JSON before the same strict order/value
comparison. AST comparison confirms no training-code difference; self-checks
reject changed values and order. Both fits restart from original parents with
the same data, seeds and settings. Current protocol:
`endpoint_history_priority_fit_v2_protocol.json`. The prepared native screen
has **14** outputs and reuses the complete V2 staged-pickle API reader.

### Frozen-head rank loss rejected; within-ownership false positives measured

Both V2 fits finish **320** accepted updates. Independent checks rehash **1,137**
inputs, compare **54** original-parent tensors per seed byte for byte, verify
all control state orders and confirm only four residual-head optimizer tensors.
Rank signal appears in **160 / 159** updates. Evidence:
`endpoint_history_priority_fit_checked.json`.

The unchanged learned selector produces **14** private native outputs. Private
means improve from **1.3792187457 / 1.3931786391** to
**1.3665121200 / 1.3584246665**, but ownership transfers remain **0 / 0**.
The predeclared ownership screen therefore rejects the variant before reused
validation; training-private gains do not select a checkpoint. All 14 outputs,
**1,201** hashes, original numeric/revised contracts, protected roles, complete
units, ancestry and retained trace gains pass independently with **zero** scalar
difference. The first API invocation failed before reading outputs because an
unused training-constant assignment lacked an import. API-only V2 removes that
assignment; AST comparison verifies unchanged scoring/contract checks and no
native replay is rerun. Both failed audit attempts and all native outputs remain
preserved. Evidence: `endpoint_history_priority_checked_rejection.json`.

An eight-frame follow-up compares the matched pressure and archived rank1 heads
on the two missed training-private states in both seeds. Every first native pool
replays exactly. Sixteen targeted, uncommitted within-source comparisons show
that **all eight** highest-ranked ownership queries are illegal. The known
admitted query is present but ranks **fourth through sixth within ownership**;
its source ranks first or second among ownership sources. Allocation across
operation types alone therefore cannot repair the measured bad mode ranking.
No quota, selector, fit or threshold changes in this diagnosis. Evidence:
`endpoint_operation_rank_checked.json`.

The next registered ablation changes only the existing hard-negative quota
**0 to 32**, with ranking weight restored to its baseline **0**. It uses original
parents, the same **339** feedback states, **160** updates, initialization and
supervised batch size per seed. Existing deterministic negative mining preserves
sampled positives; extra full-record predictions are measured as added training
compute, not claimed as equal work. Encoder, actor, value-parent bytes, native
64/32/four-step work, original numeric contracts and the **0.5%** transfer gate
stay fixed. No rejected checkpoint initializes fitting. Both seeds must pass the
same native private ownership/mean screen before reused validation. Protocol:
`endpoint_history_hard_negative_fit_protocol.json`. Ten reserved tests remain
sealed; original parents and production remain selected/unchanged.

### Hard-negative screen rejected; post-refinement CPU geometry screen

Both hard-negative fits complete **320** accepted updates and independently
preserve all **54** parent tensors per seed, matched control state order and
**1,139** input hashes. Mining makes **450,634 / 623,804** extra predictions and
replaces **1,624 / 2,280** sampled negatives. This is extra training compute.
All **14** native/API outputs and **1,201** hashes pass, with zero scalar
difference. Private means are **1.3792187457 / 1.3924231646** versus control
**1.3792187457 / 1.3931786391**, but ownership remains **0 / 0**. Reject the
predeclared screen and skip reused validation. Evidence:
`endpoint_history_hard_negative_checked_rejection.json`.

A read-only inspection confirms both investigated high-ranked bad modes are
already labeled illegal and also fail hard API geometry at their saved points.
They move hard macros; masks permit the transfers structurally. No candidate
proxy scores, neural forward passes or label changes are used in this check.
Evidence: `endpoint_illegal_mode_teacher_review.json`.

The new offline CPU utility `test/diagnostic/hierarchy_geometry_mask.py` mirrors
float32 hard boxes with linear masks, per-unit indices/centres and bounded hard
scratch arrays. It screens only after the unchanged destination refinement,
so an illegal midpoint cannot remove another mode. The selection mask preserves
all local queries that the existing repair pass might rescue; external moves,
ownership and swaps have no such repair. Every full native/API bounds, fixed,
legality, ownership, hierarchy and fresh scoring gate remains mandatory.

Seven focused tests compare actual `AtomicEpisode.proposal` targets against the
full hard API predicate, including randomized relocations/swaps, rigid units,
fixed obstacles, contact/canvas ULPs, query order and a repairable local target.
The first test invocation lacked the repository's usual diagnostic import path;
the test now uses the existing verification pattern and all seven pass. The
**124** previous Python sources remain unchanged; the utility and test are new.
A separate frozen overlay preserves all prior source/input fingerprints.

The registered private screen reuses the unchanged qualified pressure heads
from `endpoint_history_trial`, with two seeds, seven training-private floors,
four steps and 64/32 native work. Extra geometry scans are counted and are not
claimed as equal total compute or a latency gain. Both learned seeds need
qualifying unforced ownership and nonregressing mean before matched uniform
filtering and reused validation. No oracle query/score is injected, no failed
checkpoint initializes fitting, ten reserved tests remain sealed, and production
is unchanged. This does not restore the rejected production CUDA filter.
Protocol: `endpoint_geometry_private_protocol.json`.

### Fixed-head source/ownership alternatives: learned private screen passes

The geometry-only screen passes all **14** API outputs and **304** hashes with
zero scalar difference, but ownership remains **0 / 0**. Means are
**1.3792187457 / 1.3751314419**. A four-frame replay with eight counterfactuals
then reproduces every geometry-filtered first pool and finds two admitted
ownership alternatives that beat the same-source plain move. The other two
best ownership modes still fail complete contracts. Evidence:
`endpoint_geometry_checked_rejection.json` and
`endpoint_geometry_alternatives_checked.json`.

For owner_training_0_0, the best ownership alternatives gain
**0.3745044156 / 0.3837385912**, versus same-source plain
**0.0847904821 / 0.3444463033**, but receive lower model priorities. The exclusive
source slot prevents scoring both. The next registered prototype changes greedy
distinctness to **(source, ownership flag)**. Coverage remains distinct by source
and counts actual greedy queries. The final cap is still
**min(64, available source count)**; 32 coverage slots remain when the full
budget is available. At most two greedy queries use one source; a full budget
still covers at least 48 sources. No ownership quota or model fitting is added.
No-ownership self-checks on **13 / 37 / 100** sources reproduce baseline query
order, tested sets and RNG for learned and uniform selection; a 12-source test
checks equal actual work. Geometry, decoder, refinement and all acceptance gates
remain unchanged from the preceding geometry control.

All **14** learned native/API outputs and **317** frozen hashes pass with zero
scalar difference. Both seeds retain **two** qualifying ownership steps on one
training-private state: a hard transfer followed by an owned hard/soft swap.
The hard macro returns to its original leaf; soft macro 35 retains ownership
**0 to 1** in both final captures. A post-check compares all macro graph ownership,
not only hard labels. Original numeric/revised staged contracts, protected roles,
complete units, retained ancestry and fresh scalar gains all pass.

| Seed | Stronger private control | Learned private mean | Mean gain | Ownership steps / final soft changes |
| --- | ---: | ---: | ---: | ---: |
| 0 | 1.3792187457 | 1.3712175170 | 0.0080012287 | 2 / 1 |
| 1 | 1.3751314419 | 1.3736141826 | 0.0015172593 | 2 / 1 |

Evidence: `endpoint_operation_learned_checked.json`. The new proposal function
is an isolated replay prototype; production and selected parents are unchanged.
The registered matched uniform control uses the same frozen actor, model-based
refinement, geometry and source/ownership rules. It must finish all fourteen API
checks and lose to learned mean by **>1e-6** in both seeds before reused
validation. This tests shortlist ranking within the same generated catalog;
it is not uniform coordinate generation. These seven states are training-private
recoveries, not new holdouts, semantic IP truth or source-floor gains. Ten reserved
tests remain sealed. Protocols: `endpoint_operation_private_protocol.json` and
`endpoint_operation_uniform_private_protocol.json`.

The matched uniform private control completes all **14** API outputs and **321**
frozen hashes with zero scalar difference. Its means **1.5026906371 /
1.5046218292** lose to learned by **0.1314731201 / 0.1310076465**. Uniform retains
one ownership step per seed. The combined **28-output** private gate passes;
only shortlist selection differs within the same frozen actor/refinement pool.
Evidence: `endpoint_operation_private_checked.json`.

The next registered replay uses the three reused folds (four ownership, six
synthetic, five IBM designs), both seeds, learned/uniform shortlisting and all
six frozen old methods as references. Capture files, fold name/order and
10000+fold-ordinal coverage RNG match the earlier controls. No new fitting or
weight change occurs. Both IBM means need **>1e-6** gain over the strongest
reference; ownership/synthetic means need **>=-1e-6** gain. A failed fold stops
later native work; the independent auditor handles all outputs of completed
folds, including staged revised ownership and source snapshots. Up to **60**
outputs are possible (16, 40 or 60 after each fold). Ten reserved tests remain
sealed and original parents remain selected. Protocol:
`endpoint_operation_validation_protocol.json`.

### Reused fold rejects the operator; preserve usable baseline choices next

The first reused ownership fold completes **16** learned/uniform native outputs.
Independent source snapshots, **617** hashes, fresh scores, staged/revised
contracts and protected metadata all pass with **zero** scalar difference.
Seed 0 mean **1.3483811902** regresses against **1.3482956383** by
**0.0000855519**; seed 1 mean **1.3479195011** improves against **1.3490079492**
by **0.0010884482**. The predeclared gate rejects the operator and skips synthetic
and IBM folds. Original selected parents remain selected. The private ownership
result remains a training-state demonstration, not a promoted system result.
Evidence: `endpoint_operation_validation_checked_rejection.json`.

Read-only first-input comparison locates seed 0's loss in owner_validation_0_0.
Its old admitted swap **[53,57,30,-1,0]** gains **0.0001436165** in the first step
but disappears from the new pool; the new first step gains zero. Its final
regression **0.0003422076** accounts for the four-design mean loss. These query
IDs diagnose coverage only and never enter placement rules. Other later-state
comparisons cannot attribute identical-input effects. Evidence:
`endpoint_validation_first_pool_review.json`.

The next prototype runs the original unfiltered shortlist first, preserves every
geometry-feasible or locally repairable choice in original order, and fills only
unusable slots with model-ranked unused source/ownership alternatives. It never
exceeds the original actual shortlist count; original geometry-screened queries
remain in tested bookkeeping and refill counts are recorded. This preserves
usable baseline coverage at one snapshot, not a guarantee of full-rollout
nonregression. All-valid-mask identity and dropped-slot preservation checks pass
for learned/uniform selection on **13 / 37 / 100** sources. No fitting, oracle
score, per-design rule, ownership quota or gate change is added. Both learned
private seeds must retain ownership and nonregressing mean versus the strongest
prior private controls before matched uniform and repeated reused validation.
Protocol: `endpoint_refill_private_protocol.json`. Ten reserved tests remain sealed.

The baseline-preserving refill completes all **14** API outputs and **323**
hashes with zero scalar difference and **2 / 2** ownership steps. Means are
**1.3719492253 / 1.3725342123**. Against the declared strongest private controls,
seed 0 loses **0.0007317083**, while seed 1 gains **0.0010799703**. The screen
rejects it before uniform or reused validation. Evidence:
`endpoint_refill_private_checked_rejection.json`.

The next registered ablation changes only coverage bookkeeping. Raw baseline
selection works against a copy of `tested`; only final submitted query IDs are
committed. Discarded geometry candidates no longer count toward later unit/group
coverage. Initial query selection, useful-choice preservation, refill ordering,
model weights, geometry, native cap and all gates stay unchanged. Identity/RNG,
usable-choice, cap and exact-submitted-tested-set checks pass on 13/37/100 sources
for learned/uniform selection. The earlier private rejection is not reclassified.
Both seeds still need ownership and nonregressing means against the declared
strongest controls before uniform or reused validation. Protocol:
`endpoint_refill_native_tested_private_protocol.json`.

The ablation completes all **14** native/API outputs and **328** API-input hash
checks with zero scalar difference. Every final coordinate file is byte-identical
to the preceding refill; eleven complete trace rows also match, while three
traces differ without changing final coordinates. Means remain
**1.3719492253 / 1.3725342123**, so seed 0 still fails its declared strongest
private control. No uniform or reused-validation replay follows this rejection.
`AtomicEpisode.step()` clears its tested set after every retained movement;
submitted-only bookkeeping therefore affects nonretained frames, rather than
preserving coverage across improving states. Evidence:
`endpoint_refill_native_tested_checked_rejection.json`.

The two retained owned swaps are separately decomposed on their exact staged
floors. The hard component alone is admitted, reaching **1.3508735731184436**
in both seeds. A following owned soft movement falls below the unchanged 0.5%
threshold, but its plain counterpart is legal and admitted. Hard then plain soft
reaches the joint scores **1.3464789242712656 / 1.3465027383627723**. Moreover,
the complete four-step final outputs pass the original partition's contract.
These examples do not prove necessary reassignment or indivisible coordinated
improvement. This checks two training-private states, not all atomic paths;
no feedback, neural weights, source floors, thresholds or selections change.
The two diagnostic manifests independently verify **267 / 273** input hashes.
Evidence: `endpoint_owned_swap_checked.json`; protocols are
`endpoint_cache_isolated/owned_swap_components_protocol.json` and
`endpoint_cache_isolated/owned_swap_sequences_protocol.json`.

### Audit all retained pressure-head swaps before changing their operator

The complete audit replays all **30** pressure-head outputs on the three reused
folds and both seeds, reproducing every final coordinate byte. It checks all
**61** retained movements and decomposes every one of the **24** retained swaps
into its two proper complete-unit target subsets. **19** swaps admit neither
single-unit target movement (**7 / 12** by seed); **21** beat each single subset.
Three swaps have a subset that matches or exceeds joint gain. Independent fresh
scalar differences are at most **2.220446049250313e-16**, and all **1,182**
registered input hashes reverify. This establishes useful two-unit coordination
in the recorded trajectories. It does not exhaust other coordinate paths,
establish larger-patch selection, or attribute an end-to-end search gain to
swaps alone. Evidence: `endpoint_retained_swaps_checked.json`.

### A missing single-unit target is not a sufficient rollout fix

The first constituent gap is a legal IBM06 movement gaining
**0.00012923663044284162**, compared with its selected swap's
**0.00007986954192418239**. The bounded prototype preserves every usable original
shortlist choice, replacing only hard-invalid, unrepairable slots with complete
unit constituents of already-selected plain swaps. The original actual native
proposal count, source selection, RNG, tested semantics and native contracts
stay fixed. Each selected query contributes at most two candidate components;
point-override scoring describes the actual coordinates. Nonexact float32 round
trips are skipped. The existing residual policy and actor stay frozen.

Learned/uniform self-checks cover unsorted rigid bundles, no-hole/no-swap/owned
swap identity, useful-choice preservation, the native cap and independent source
position/RNG checks. The first check used an aliased expected position array;
the preserved V2 check uses an independent array before native execution.
Both baseline IBM06 seeds reproduce the archived full trace and coordinate
bytes using their original fold ordinal's **RNG10001**.

All **6** native/API smoke outputs and **1,204** input hashes pass. Fresh scalar
difference is at most **1.1102230246251565e-15**. Both learned final placements
are byte-identical to baseline: **1.2156389282746924 / 1.2156787365466586**.
Exact candidate-score counts rise **223→239 / 213→226**, while total native
proposals remain **256 / 256**. The screen rejects this inert result. The matched
uniform scores are **1.2161000088177458 / 1.2160997750144338**. This single
reused design is a smoke, not a selection or generalization result. Evidence:
`endpoint_swap_component_smoke_checked_rejection.json`.

The same-input diagnosis reproduces both original first pools and measures all
**26** generated components with independent fresh scalar truth for every legal
point. Seed 0's stronger component is ranked **8th** for **5** slots. Seed 1 has
no component better than its selected swap. All **1,183** inputs reverify, and
maximum scalar difference is **1.1102230246251565e-15**. The first diagnostic
attempt fails before any model forward or output because a string guard matches
an inherited guard's quoted text. V2 checks actual AST calls; numerical settings,
weights and data do not change. Evidence: `endpoint_swap_component_ranking_checked.json`.

The next registered ablation changes only component ordering: sum the existing
endpoint wire/density/congestion gain features, which already contain the native
objective weights. Baseline source selection, actual points, NN forwards and
the proposal cap stay fixed. Its uniform traces and coordinate bytes must
reproduce the preceding uniform control. The initial native result improves seed
0's first step but regresses its final four-step proxy by **0.0003274324**, from
**1.2156389282746924** to **1.215966360689507**; seed 1 is unchanged. The screen
rejects the ablation. All **6** API outputs and **1,218** input hashes pass, with
two bitwise baseline and two bitwise uniform replays. Maximum scalar difference
is **1.1102230246251565e-15**. Evidence:
`endpoint_swap_component_pressure_checked_rejection.json`. This demonstrates that a
better immediate candidate does not establish a better rollout. It does not
attribute the entire later loss to the first movement alone. There is no new
fitting, ownership claim, global raw-pressure promotion, or paired latency claim.
Protocol: `endpoint_cache_isolated/swap_component_pressure_smoke_protocol.json`.

### Phase hybrids isolate successive-refinement interaction (2026-11-30)

The same fixed four-step/64-proposal rollout enables component refinement only
at step zero, only at steps one through three, or never. Both seeds run all three
methods. Complete baseline traces/coordinates match the archive; four first-step
traces match the predeclared baseline/full-variant controls. All **6** API outputs
and **1,223** input hashes pass, with maximum scalar difference
**8.881784197001252e-16**. Seed 0 shows an interaction:

| First-step component refinement | Later refinement disabled | Later refinement enabled |
| --- | ---: | ---: |
| Disabled | 1.2156389282746924 | 1.2155513872939925 |
| Enabled | 1.2155851431527025 | 1.215966360689507 |

Seed 1 remains **1.2156787365466586** in all four settings. Thus the first move
alone is not the cause of the earlier regression. The combined path accepts a
second component gaining **5.403916613966331e-06**, clearing attempted-query
history and changing subsequent coverage. That clearing alone is not separately
ablated. Evidence: `endpoint_swap_component_hybrid_checked.json`.

The next variant allows at most one retained component per rollout, then
continues original neural search. No time-step schedule, new learned weight or
native budget is introduced. All **6** smoke API outputs and **1,225** hashes
pass; both component traces and coordinate files match their predeclared
first-only/full-variant controls. Seed 0 gains **0.00005378512198994656**, seed 1
is unchanged, and both beat matched uniform. This passes only the one-design
smoke. The three-fold reused validation retains the original controls, strict
two-seed IBM gate and early stopping. Its ownership and synthetic folds pass;
All three folds now pass both seeds. All **60** independent API outputs,
**732** input hashes and **211** source snapshots pass with zero scalar
discrepancy. IBM means **1.2287187474172383 / 1.2287112248420649** gain
**0.000030370607347007805 / 0.0000018658876288490944** over the same pressure
weights. Ownership-family means are **1.348275523317957 / 1.3484099995117647**;
synthetic means remain **0.8760416139092561 / 0.8760897275598897**. This is an
incremental operator comparison against the original six frozen methods and the
new matched uniform method. New parent/zero-input models with the same operator
are not yet compared, so it is not a final combined-model selection. Evidence:
`endpoint_swap_component_once_smoke_checked.json`; protocol:
`endpoint_component_once_validation_protocol.json`; full proof:
`endpoint_component_once_validation_checked.json`.

### Ownership-only refills preserve original search history

The separate prototype adds only existing neural ownership alternatives to
hard-invalid, unrepairable original shortlist slots. It keeps every usable
baseline choice in original order, the original actual proposal count, and the
original baseline RNG/tested state. A separate same-pose attempt set records only
submitted extra owner queries, uses at most **4 × 64** IDs, and clears after any
retained movement. Unfilled invalid original slots remain; they do not cause an
early episode stop. Six learned/uniform checks on **13 / 37 / 100** sources verify
identity, preserved choices, unchanged RNG/baseline history and advancing extra
attempts. Ownership retains the original **0.005** current-floor threshold and
all protected roles, regions, complete units and numeric contracts.

All **14** learned private API outputs pass with zero scalar difference. Means
**1.3651334213915103 / 1.3692939025387505** beat the strongest prior same-weight
selector controls by **0.00608409556058187 / 0.003240309753179682**, with
**4 / 3** retained ownership steps. Every one of the **10** outputs without a
retained ownership step reproduces its original private baseline coordinate
bytes. Evidence: `endpoint_owner_only_learned_checked.json`.

The matched uniform screen also completes all **14** API outputs with zero
scalar difference. Uniform means **1.4961717632413336 / 1.538097486362606** lose
to learned by **0.13103834184982333 / 0.16880358382385552**. Its ten non-owning
outputs also reproduce their old uniform baselines byte-for-byte. Both uniform
seeds retain two ownership steps. The combined **28-output** private gate passes;
this is ranking within the same neural actor/refinement pool, not uniform free
coordinate generation. Evidence: `endpoint_owner_only_private_checked.json`.

The seven learned ownership steps are all replayed against their exact plain
counterparts at the actual pre-step floors. All seven require ownership to
admit those coordinates; none has an admitted plain counterpart. The four
complete owning outputs replay byte-for-byte and pass revised contracts, while
their final coordinates also pass the original partition. This establishes
immediate enabling reassignment during these recoveries, not necessary final
ownership, semantic IP truth, all alternative paths, healthy-floor gains or
new generalization. Evidence: `endpoint_owner_only_plain_counterfactual_checked.json`.

The next validation tests **six fresh matched arms**: parent, zero-input and
pressure models, each with learned/uniform selection and the identical owner
refill. Parent controls use the existing identity-initialized frozen-actor
wrapper; zero/pressure heads preserve their matched 160-update weights and all
training exclusions. Each completed fold must show **>1e-6** pressure mean gain
in both seeds over all five matched controls, plus **>=-1e-6** nonregression
against the same pressure weights without refill. The latter is a capability
extension, not a new fitting gain. Any output without retained ownership must
replay its old model/control coordinates byte-for-byte. A failed complete fold
stops later work; all already-produced outputs need independent scalar and
complete staged-contract audits. Up to **180** outputs are possible. Protocol:
`endpoint_owner_only_matched_validation_protocol.json`. Ten reserved tests remain
sealed and original parents remain selected throughout validation.

All three six-arm folds complete: **180** native/API outputs, **1,024** hashes
and six independently recomputed seed/fold gates pass with zero scalar
difference. Every coordinate file replays its original model/control baseline
byte-for-byte; there are no ownership steps in these healthy validation outputs.
Thus the refill preserves the existing calibration gains and adds demonstrated
private recovery, without a new healthy-floor gain claim. Evidence:
`endpoint_owner_only_matched_validation_checked.json`.
A separate combined prototype is needed before attributing the two
independent operator results to a single policy. Its shared slot predicate uses
the existing full native legality gate only for queries that native evaluation
cannot repair; original local non-owning relocations remain available for their
native repair scales. It then alternates owner queries and complete-unit
components into the unusable slots, owners first, within the original actual
proposal count. Owner attempt history includes only actually submitted owner
queries; at most one component can be retained during a rollout. Every candidate
is still rechecked and fresh-scored by the original native gate.

Seven focused checks cover the exact repair exception, all unrepairable query
kinds, skipped hard-invalid queries, family allocation, exhausted/empty families,
retained-component stopping, preserved usable order, unfilled original slots,
RNG identity and actual-only owner history. The new source and checks are isolated
under `combined_refinement/`; the existing frozen Python tree is unchanged.
The first combined private screen completes fourteen API outputs but fails
seed 1: means are **1.3633925604305688 / 1.374282902762575**, versus ownership-only
**1.3651334213915103 / 1.3692939025387505**. Immediately after the same first
ownership step, four component extras displace four owner queries, including a
repair gaining **0.036009113151711514**. All four components lose exact proxy
despite positive pressure projections; a positive-projection filter would not
fix this case. This is measured competition within the native budget, not a
benefit inferred by adding separate operator gains. Evidence:
`endpoint_combined_refinement_private_checked_rejection.json` and
`endpoint_combined_divergence_projection/results.json`.

The phase-closed follow-up changes only scheduling: close component proposals
after either their first retained move or any ownership change. Original local
and owner search continue with the same weights and native quota. All **28**
learned/uniform private API outputs pass with zero scalar discrepancy. Learned
means **1.3633925604305688 / 1.3692735810642656** improve over ownership-only
by **0.0017408609609415038 / 0.00002032147448494115** and beat matched uniform
by **0.167333339769836 / 0.15953638793766833**. Four/three ownership steps
remain; all four owning state/move/assignment sequences exactly replay the
ownership-only outputs, preserving the seven independently checked enabling
counterfactuals. These remain private training-state recoveries. Evidence:
`endpoint_combined_phase_private_checked.json`.

The fully matched follow-up freezes all six parent/zero/pressure learned and
uniform arms with this identical common pipeline. Both pressure seeds must
beat all five fresh matched controls by **>1e-6** in every completed reused
fold, and remain nonregressing within **1e-6** against the original pressure
baseline and the separately verified one-component pressure operator. The
ownership-only matched results are also compared before selection. A failed
complete fold stops later work; every produced output receives independent
scalar/API/staged-contract auditing. No new fit is performed, and ten reserved
tests stay sealed. Protocol:
`endpoint_combined_phase_matched_validation_protocol.json`.

That run stops after the ownership fold: both pressure seeds beat all five fresh
matched controls, but seed 1's **1.34857730897423** regresses the separate
component operator by **0.00016730946246523715**. All **48** native/API outputs
and **736** hashes pass; synthetic and IBM folds are skipped. On the failing
`owner_validation_0_0` first floor, only three component slots remain; the
fourth-ranked component gains **0.00016308472385118122** and leads to a stronger
later swap in the separate operator. Four added owner queries all lose exact
proxy. Several also have positive projected gains, so that signal alone does
not certify admission. The next private screen reverses only the alternating
family order to components first; models, phases, native budget and gates stay
fixed. Evidence: `endpoint_combined_phase_matched_validation_checked_rejection.json`;
next protocol: `endpoint_combined_component_first_private_protocol.json`.

The separate streamed extension observes the existing scored chunks with a
temporary forward hook and keeps the best **2 × 64** hard-feasible owner queries
in complete lexicographic priority order. Removing at most 64 baseline queries
leaves enough for every possible refill; auxiliary attempted queries are excluded
before collection. The final combined pool has at most **3 × 64** rows. All
nineteen focused checks pass, including late tail candidates, tied scores,
CPU/CUDA arithmetic, exact query/point/RNG/tested/auxiliary equality, hook cleanup
and phase stopping. It adds no full ownership catalog or query-by-obstacle
matrix. Original uniform/exploratory fitting stays on the materialized path.
Native private equivalence and complete scalar/API contracts are checked before
any new paired latency claim. Harness-only missing-directory and integer-versus-
JSON assignment-key comparison failures remain archived; they do not establish
selector regressions. No final selection, new held-out result or new execution
speed result is claimed yet.

Component-first alternation preserves all **14** learned private coordinate
files and passes all **28** learned/uniform private API outputs. Learned means
remain **1.3633925604305688 / 1.3692735810642656**, retaining four/three ownership
steps and beating uniform by **0.167333339769836 / 0.15953638793766833**. Its
first fully matched fold passes both seeds at **1.348275523317957 /
1.3484099995117647**, exactly matching the separate component operator; strict
gains over all five fresh matched controls are **0.0006819130183741695 /
0.0011636009033479944**. Later synthetic/IBM folds are running, with both
separate operator references frozen before evaluation. Evidence:
`endpoint_combined_component_first_private_checked.json`; protocol:
`endpoint_combined_component_first_matched_validation_protocol.json`.

The portable schema-8 adapter loads the exact frozen parent by hash, checks every
inherited tensor and the current ownership gate, and rejects stale observation
context. Its private scorer resets for a new replay; it does not repair the
production rollback cache. Eleven CPU/CUDA and boundary checks pass. Combined
with the same bounded streamed selector under component-first ordering, all
fourteen native/API outputs reproduce coordinate bytes, serialized traces and
native counters, with **384** verified hashes and zero scalar difference. Both
standalone command arms also complete in fresh processes and reproduce one
training-private recovery, including two ownership steps, full literal trace
scoring and protected/staged contracts (**213 hashes**). Their concurrent timing
values are not interpreted. These source files remain isolated research
prototypes until live source-freeze jobs finish. Evidence:
`endpoint_portable_component_first_checked.json` and
`endpoint_portable_cli_preflight_checked.json`.

The common pipeline's completed ownership/synthetic folds pass all **120**
independent API outputs and **933** hashes with zero scalar difference. The
serial IBM run preserves twelve complete outputs before an explicit scheduling
continuation: one process per model/search arm, at most four concurrent, with
unchanged frozen inputs, model bytes, per-fold RNG and four-step/64-proposal
work. All twelve serial coordinate/trace/counter records replay exactly in the
new processes; their independent placement/API audits also pass (**674 hashes**).
The interrupted zero-input arm had not written its end-of-arm timing/call
telemetry. That one file stays explicitly missing; placement, trace, fixed-role,
ancestor, numeric-contract and scalar checks remain complete. No concurrent
timing is attributed to model or execution improvements. The fresh sixty IBM
outputs retain the same strict six-arm and separate-operator gates; first-fold
outputs stay immutable references. Protocol:
`endpoint_component_first_parallel_protocol.json`; evidence:
`endpoint_component_first_earlier_folds_api_checked.json` and
`endpoint_component_first_interrupted_ibm_checked.json`.

Full canonical verification with the four new isolated source suites passes
**494 checks** on CPU/CUDA; all **208** source hashes remain unchanged. The four
warnings are the pinned PyTorch checkpoint/autocast deprecation. Source remains
isolated while the IBM source-freeze jobs run. Evidence:
`endpoint_full_overlay_verification_checked.json`. This is verification of
behavior and protections, not a model selection or latency result.

### Portable schema-8 common-pipeline replay (2026-11-30)

The component-first common pipeline completes all **180** matched reused
native/API outputs, **1,389** verified hashes and six independently recomputed
seed/fold gates. IBM means **1.2287187474172383 / 1.2287112248420649** beat the
strongest fresh matched controls by **0.00002932913094344736 /
0.00000357535044792634**, while exactly matching the separately verified
component operator. All twelve preserved serial IBM outputs are audited and
replayed exactly. Evidence: `endpoint_component_first_common_pipeline_checked.json`.

After every source-frozen job terminates, nine offline source/test files are
copied byte-for-byte into the canonical tree. The complete suite passes
**494** CPU/CUDA checks; transport validation passes **46** canonical checks and
three fresh native CLI runs, including CPU. Both CUDA command arms exactly
replay staged coordinates, traces and native counts. All **124** existing
Python files and original parent checkpoints remain unchanged. Evidence:
`endpoint_canonical_transport_checked.json`.

Run from the repository root with the validated Python 3.10/Torch 2.4.1 runtime:

```bash
rtk proxy env PYTHONPATH=src:test/diagnostic:test/verification \
  uv run --offline --no-project --python 3.10 \
  --with 'torch==2.4.1' --with 'numpy<2' --with numba \
  --with absl-py --with tqdm --with matplotlib \
  --index https://download.pytorch.org/whl/cu121 \
  --default-index https://pypi.org/simple \
  python -B test/diagnostic/run_hierarchy_endpoint.py \
  --checkpoint ml_data/hierarchy_repair/20261128/endpoint_history_trial/seed_0/pressure_head/policy.pt \
  --inputs ml_data/hierarchy_gnn/20261126/baseline \
  --benchmark ibm06 --device cuda:0 \
  --out ml_data/hierarchy_repair/replays/ibm06
```

Use a fresh output directory. `--device cpu` selects the CPU model path;
`--arm materialized` selects eager pressure plus materialized reference search
in a separate fresh process. The default streams the complete ordered catalog
with cached CPU pressure. Outputs include float32 positions, the full retained
trace, native work counts, source/input hashes, peak memory and final revised
hierarchy. Literal scoring and complete staged/protected contracts run outside
the rollout clock. Concurrent preflight timings are not performance evidence.

The immutable `endpoint_frozen_candidate_before_sealed_test.json` fixes both
checkpoints, code and the common operator before any reserved-floor model
evaluation. The ten netlists were kept without floor captures while sealed;
their original production-only baselines are now captured into a new directory
under `endpoint_reserved_baselines/`, with original manifests and previous
results untouched. Capturing runs no learned policy and cannot change the
selection. Independent baseline checks precede the unchanged six-arm unseen
test; fitting and retuning from its results are forbidden.

The completed test independently audits **120** outputs and **782** hashes with
zero scalar difference. Every output passes full literal float32 scoring,
legality, protected roles and complete original numeric/revised contracts.
The four-design ownership family passes both seeds with mean proxy
**1.369112227760831 / 1.370108301898718**, improving the strongest matched
controls by **0.001670473305343645 / 0.0006230649334300065**. The six-design
synthetic family fails both seeds: **0.8656804913547038 / 0.8656370164391296**
versus controls **0.8655618480746363 / 0.8656092335946856**. Reject the candidate
under the frozen per-family gate. Neither pooled mean nor complete safety
checks establish generalization. No ownership moves occur on these healthy
test floors. The API-only V1 auditor failed before reading outputs because it
expected an isolated root; V2 uses the canonical root directly with identical
scoring/contract checks and native artifacts. Evidence:
`endpoint_selected_sealed_test_checked_rejection.json`.

The ten designs cannot be called sealed for future candidates. New fitting or
hyperparameter selection must use training-only evidence; the original selected
parents, failed candidate, executed trajectories and source snapshots stay
unchanged. The changed common operator's cold ABBA measurement is unverified;
no new execution-speed or production result is claimed.

### Rank1 calibration with the repaired common operator (2026-11-30)

The next training-only screen revisits the existing original-parent rank1
heads. Their earlier seven-floor means improved both seeds, but the exclusive
selector failed to attempt ownership and rejected them before validation.
The independently verified common operator now exposes those alternatives.
Changing only rank0 to these archived rank1 weights tests that earlier
confound without a new architecture, fit, opened-test run or failed-checkpoint
warm start. Both seeds must retain qualifying ownership, preserve the strongest
rank0 common private mean within 1e-6, and beat fresh matched rank1 uniform by
more than 1e-6 before reused validation. All 28 native outputs require literal
API/staged-contract audits. The checkpoint hashes, four-step/64-proposal work,
original gates and all 262 source/input hashes freeze before launch. Protocol:
`endpoint_rank_common_private_protocol.json`. No candidate is selected yet.

All **28** private native/API outputs and **337** hashes pass with zero scalar
difference. The rank1 means **1.3503560214953358 / 1.3480341001289766** improve
rank0 common search by **0.013036538935232933 / 0.021239480935288935** and beat
fresh matched uniform **1.5307259002004048 / 1.52990947657184**. Four/three
qualifying native ownership steps remain. Evidence:
`endpoint_rank_common_private_checked.json`. This resolves the old private
screen under the repaired operator, not healthy-floor quality or generalization.

Two new rank1 zero-pressure controls now fit from original parents with the
same 339 training states, 160 guarded updates, initialization, sampled rows and
state order as the archived rank1 pressure heads. Only transformed pressure
inputs differ. Encoder/coordinate weights remain frozen; no failed weights
initialize fitting. Ten additional deterministic test draws are preregistered
before these fits, using the original generator regimes and fresh names/seeds.
These future tests remain excluded from fitting and may open only after final
candidate selection freezes. The first ten opened tests remain excluded retests.
Protocols: `endpoint_rank_common_zero_fit_protocol.json` and
`endpoint_next_test_split_protocol.json`. Fresh matched reused validation and
whole-rollout execution gates remain required before retention.

Both zero-input fits complete **320** accepted updates. Independent checking
verifies **1,137** inputs, all **54** parent tensors per seed, identical pressure
and zero-input settings/state order, and only four head optimizer tensors. AST
comparison verifies the training body changes only arm, paths and completion
text. Evidence: `endpoint_rank_common_zero_fit_checked.json`.

The next reused validation runs four fresh rank1 arms (pressure/zero input,
learned/uniform) and compares the six fully audited frozen rank0 common-pipeline
arms. Every complete family requires both pressure seeds to gain **>1e-6** over
every control, including the rank0 pressure head; failure stops later families.
Up to **120** new outputs receive full independent API/staged-contract audits.
All cases, original numeric/protection/0.5% gates, per-family RNG and native
quotas remain identical. Previously audited references are reused by hash and
byte-identical operator semantics; their timing is not compared. Protocol:
`endpoint_rank_common_validation_protocol.json`. Ten new tests stay sealed.

That run rejects rank1 after the first complete ownership family. Seed 0 mean
**1.3483608348856206** loses **0.00008531156766355963** to the matched rank0
pressure head; seed 1 mean **1.3483794697324014** gains
**0.00003052977936324197**. Both beat their new zero-pressure controls, but the
two-seed gate fails. All **32** native/API outputs and **919** hashes pass,
with zero scalar difference. Synthetic/IBM validation and final tests stop.
Evidence: `endpoint_rank_common_validation_checked_rejection.json`. Private
recovery gains do not select a model that fails healthy-floor validation.

### Deployment-state feedback coverage (2026-11-30)

A read-only probe of the declared training-private traces finds **21 / 28**
decisions per seed at positions absent from the 339-state training feedback,
under both rank0 and rank1 common search. Rank0's absent positions contain
**82 / 66** admitted individual counterfactuals, including **6 / 2** qualifying
ownership queries; rank1 has **45 / 78**, including **4 / 3** ownership queries.
All **198** source/input hashes pass. No policy is fitted or run and no
validation/test rows are read. A missing position hash proves absent observation
coverage; a present hash does not prove equal ownership, complete observation
or query/point labels. This supports measuring additional deployment feedback,
without claiming it causes the validation failures or will fix generalization.
Evidence: `endpoint_common_training_state_coverage/summary.json`.

The isolated `common_feedback/` utility preserves each original query point,
repaired applied point, individual exact gain, legality and unchanged ownership
admission. It sets supervised action/reward to -1/0 and stores the executed
joint trajectory separately. A component's winner reward never becomes an
individual query label. All **nine** focused credit, threshold and malformed
record checks pass. The frozen collector's fourteen-output training-private
smoke adds literal scalar checks for every legal chosen counterfactual and must
replay prior coordinates, complete traces and native counts before broader
training collection or fitting. Behavior weights are used only to collect
training data; original selected parents must initialize every subsequent fit.
Protocol: `endpoint_common_feedback_private_protocol.json`. Ten fresh final
tests remain sealed, and all earlier opened tests stay excluded retests.

The completed private smoke passes all **14** native/API outputs, **56** fresh
native observation/query/transition replays and **753** hashes. Coordinates,
complete traces and native counts exactly reproduce prior common rank0 search.
All **124** original Python files remain unchanged. The corpus adds **19 / 17**
unique training positions, **1,980** individual-query labels, **144** admitted
queries and **eight** qualifying ownership queries. All **2,836** legal chosen
counterfactuals pass fresh literal scalar checks within 1e-9; final placement
API scalar difference is zero. Raw joint trajectories, repaired applied points
and source query observations remain exact. V2 of the data auditor failed before
creating output because the hash helper expected `Path` objects; V3 changes
only those two argument conversions and completes all original checks.
Evidence: `endpoint_common_feedback_private_checked.json`.

The same frozen collector now visits **26** declared ordinary synthetic training
designs in both seeds (**52** outputs). Its known-position set includes all
original 339-state positions plus the new private positions, preventing duplicate
position labels across these sources. Raw observations and all individual labels
must replay independently and all final API/contracts must pass before fitting.
The planned matched pressure/zero-input fits retain all 339 original states and
append every admitted or nonadmitted unique new training position, with rank
weight **0**, the same 160 guarded updates and original-parent initialization.
This changes feedback coverage, not inference architecture or acceptance gates.
Protocols: `endpoint_common_feedback_ordinary_protocol.json` and
`endpoint_deployment_state_trial_protocol.json`. Fitting remains unlaunched;
training coverage alone does not select a model or establish generalization.

A read-only fitting-loader preflight preserves all **339** original states and
their object order per seed, appends the **19 / 17** audited private states,
and resolves every new query/point feature lookup. All **36** new observations
pass complete CUDA forward checks: the zero-initialized correction reproduces
the frozen parent's outputs exactly. No optimizer, fit or evaluation-family
model run occurs. The actual prepared augmentation block is used; the broader
ordinary corpus and its final audits remain prerequisites for fitting. Evidence:
`deployment_loader_private_preflight/summary.json`.

The prepared `deployment_state_fit_audit_execution.txt` verifies the published
checkpoint hashes, exact inherited parent tensor bytes, unchanged original
prefix, corpus/protocol lineage, matched state orders/settings and the four
head-only Adam tensors before any native model selection. It remains unlaunched
until ordinary collection, both corpus audits and all four fits complete.

Ordinary collection completes all **52** native/API outputs and **208** fresh
raw observation/query/transition replays, with **1,316** verified hashes. It adds
**32 / 31** positions and **2,855** individual-query labels, including **19**
admitted queries and no qualifying ownership queries on these healthy floors.
All **9,224** legal counterfactual literal checks pass. Combined with private
feedback, the complete corpus passes **66** API outputs, **264** native replays
and **12,060** literal checks. It adds **99** positions, **4,835** individual
labels and **163** admitted queries, including **eight** ownership queries.
All **1,329** combined input hashes pass and the added positions are unique
across the two collection sources. Evidence: `endpoint_deployment_feedback_checked.json`.

The four matched fits are now registered and running on **390 / 387** states,
retaining the entire original **339** per seed. The protocol binds **1,333**
source/corpus inputs, actual state counts, the original selected parent hashes,
rank weight 0, identical paired initialization/state/query RNG and **160**
guarded updates per fit. The full fit audit must pass before private native
screening; no fit or loss result selects a checkpoint. The new final tests stay
sealed. Protocol: `endpoint_deployment_state_fit_protocol.json`.

All four fits complete **640** accepted updates. Independent verification
passes **2,159** input hashes, the declared **390 / 387** state counts, all
**54** inherited parent tensors byte for byte per checkpoint, zero coordinate
drift, identical paired state orders/settings and only four head Adam tensors.
Published checkpoint hashes and the original 339-state prefix also pass.
Evidence: `endpoint_deployment_state_fit_checked.json`. This is fit integrity,
not model quality. The next frozen **28-output** private learned/uniform native
screen requires nonregressing means against rank0 common search and at least
one qualifying unforced ownership move in each seed before broad validation.
Protocol: `endpoint_deployment_state_private_protocol.json`. No checkpoint is
selected from its training loss or update acceptance.

The new-data private screen passes all **28** native/API outputs and **341**
hashes with zero scalar difference. Learned means **1.346950793464171 /
1.362080334049675** improve the 339-state common controls by
**0.016441766966397875 / 0.007193247014590565**, retain **three / three**
qualifying ownership steps, and beat fresh uniform by
**0.18377510673623387 / 0.16672963495225912**. These remain training-private
recoveries. Evidence: `endpoint_deployment_state_private_checked.json`.

Strict reused validation now compares four fresh new-data pressure/zero-input
learned/uniform arms against all six frozen 339-state common-operator arms.
Every complete ownership/synthetic/IBM family must gain **>1e-6** in both seeds
over every control; a failed complete family stops later folds. All produced
outputs still need independent API/protected/staged-contract audits. The first
launch used a nonexistent working directory and never created a process; the
corrected invocation uses unchanged source and protocol. No final test is
opened. Protocol: `endpoint_deployment_state_validation_protocol.json`.

The complete ownership fold rejects the deployment-data candidate. Seed 0 mean
**1.3488112931903329** loses **0.000535769872375802** to the frozen 339-state
pressure control; seed 1 mean **1.3483947205592655** gains
**0.000015278952499198084**. All **32** native/API outputs and **928** hashes
pass with zero scalar difference and original numeric/protection gates intact.
Synthetic/IBM folds stop and ten new final tests stay sealed. Original selected
parents remain unchanged. Evidence:
`endpoint_deployment_state_validation_checked_rejection.json`.

A read-only training diagnosis compares the original parent and both
339-state/deployment-state pressure and zero-input heads on all **777** recorded
training observations. It measures design-weighted known-pool selection regret
and feature/target clipping separately for historical, dense, private-initial,
private-deployment and ordinary-deployment states. Shared parent contexts must
exactly reproduce direct head forwards before reporting metrics. These recorded
pools do not measure common-operator refill, generated coordinates or native
quality. No fitting, validation/test policy evaluation or model selection occurs.
Protocol: `endpoint_deployment_training_rank_protocol.json`; execution:
`endpoint_cache_isolated/deployment_training_rank_execution.txt`.

All **777** training observations complete, with **2,034** verified inputs and
eight exact direct-head forward comparisons. On the combined recorded pools,
old/new pressure selected-gain means are **0.0044694337 / 0.0039580867** for
seed 0 and **0.0040357538 / 0.0040352466** for seed 1. These are
design-weighted known-pool statistics, not native placement scores. Private
initial floors have **95 / 101** admitted individual gains at the same clipped
target 10 in each seed. Healthy historical and dense positives do not hit that
cap; the clipping observation alone does not explain native validation failure.
Evidence: `endpoint_deployment_training_rank_checked.json`.

The next preregistered ablation changes only the existing
`HIER_RL_FIX_RANK_WEIGHT` from 0 to **1.0** on the same 390/387-state corpus.
Its gain-weighted pairwise term trains actual priority on uncapped admitted
gain differences; gain regression, feature clipping and inference priority stay
unchanged. Four fresh 160-update fits start from original retained S6 parents,
with matched head initialization, sampled states/queries and frozen parent bytes.
The earlier 339-state rank1 rejection remains unchanged. This expanded-data
interaction is a hypothesis; a fitting-loss improvement cannot retain it.
Protocol: `endpoint_deployment_rank_fit_protocol.json`. The audit also compares
all state orders and every other setting to the frozen expanded-data rank0
control. Private recovery must pass its existing two-seed gates before strict
reused validation against all six 339-state arms and every available expanded
rank0 first-fold arm. Full API checks and early stopping remain mandatory; ten
new tests stay sealed. No model or production promotion occurs.

All four expanded-data rank1 fits and their independent audit pass **640**
accepted updates and **2,170** hashes. Every checkpoint preserves all **54**
inherited parent tensors byte for byte and the original 339-state prefix;
only four head Adam tensors train. State orders match the expanded rank0
control exactly, and every other saved setting is equal. Evidence:
`endpoint_deployment_rank_fit_checked.json`. The frozen **28-output** private
learned/uniform native screen is now active under the unchanged original
0.5% transfer and complete contract gates. All outputs need independent API
audits before reused validation. Protocol:
`endpoint_deployment_rank_private_protocol.json`. Fit integrity selects no model.

The expanded-data rank1 private screen passes all **28** native/API outputs and
**350** hashes with zero scalar difference. Means **1.3288485075388183 /
1.3424036490450837** improve frozen 339-state common controls by
**0.034544052891750665 / 0.026869932019181864**, with **four / three**
qualifying ownership steps and gains **0.19801107342959856 /
0.18750582752675626** over fresh matched uniform. Evidence:
`endpoint_deployment_rank_private_checked.json`. These are private recoveries.

Strict reused validation now freezes **644** source/input hashes and **211**
source snapshots. Every complete family requires both seeds to gain **>1e-6**
over all fresh zero-input/uniform controls and all six frozen 339-state common
arms. The first ownership fold also compares all four completed expanded-rank0
arms; missing later expanded-rank0 folds are neither run nor imputed. A failed
complete family stops later folds; every produced output still requires an
independent literal API/protection/staged-contract audit. This is up to **120**
outputs, with no fitting or new final-test evaluation. Protocol:
`endpoint_deployment_rank_validation_protocol.json`. Ten new tests stay sealed.

Expanded-data rank1 is rejected after the complete ownership fold. Seed 0 mean
**1.3483781501619045** loses **0.00010262684394746202** to the frozen 339-state
pressure control; seed 1 mean **1.3483342001734706** gains
**0.00006052038579484886** against its strongest available control. All **32**
native/API outputs and **939** hashes pass with zero scalar difference and
unchanged full constraints. Later folds stop and ten new tests stay sealed.
Evidence: `endpoint_deployment_rank_validation_checked_rejection.json`.

A read-only query/point coverage probe now examines all **264** archived
training observations, rather than just the **99** positions admitted by the
collector's position-only novelty gate. It fingerprints every policy-observation
field except the guard-only transaction version, normalizes swap query points
to partner centers, and compares exact query indices/points against original
339-state and expanded feedback. Novel pairs are counted cumulatively, without
merging labels or running a model. It also counts streamed catalog rows versus
individual labels; that ratio does not establish exact full-catalog point
coverage or profitable missed actions. The probe uses no validation/test rows
and cannot establish the cause of native validation failure. Protocol:
`endpoint_deployment_query_coverage_protocol.json`.

The coverage probe completes all **264** observations and **2,027** input hashes.
Against expanded feedback and earlier raw records, **81 / 84** observations
contain **3,125 / 3,364** omitted distinct query/point labels, including
**113 / 101** admitted outcomes. Of these observations, **60 / 64** have
positions absent from the appended-state set. Matching an observation/query
key is still not proof of identical derived pressure inputs or all possible
candidate coverage. This is evidence of discarded archived feedback, not a
causal explanation of validation failure or a native quality result. Evidence:
`endpoint_deployment_query_coverage_checked.json`.

Recovery replays the same **66** archived source trajectories and all **264**
observations without loading or running a learned policy. A plain context holder
uses the canonical private CPU endpoint projection. Each omitted individual
label keeps its original observation, query point, repaired point and exact
gain/admission; joint component credit stays excluded. Every recovered pressure
triple must match scalar `EndpointPressure` within **1e-9**, every legal
counterfactual receives fresh literal scalar/legality checks, and all final
coordinates must replay the already audited sources. A separate data auditor
then reconstructs every subset and checks novelty, unique state IDs, original
labels, full observation fields and feature lineage before fitting.

V1 stops at imports before producing data because the frozen isolated Python
tree lacks the later portable replay module. V2 uses canonical replay modules
and explicitly binds only the read-only loader's archive root. Original code,
protocols, inputs and the failed log remain unchanged. Protocol:
`endpoint_deployment_query_recover_v2_protocol.json`; execution:
`endpoint_cache_isolated/deployment_query_recover_v2_execution.txt`; independent
auditor: `deployment_query_recover_audit_execution.txt`. Expected additions are
**165** frames and **6,489** labels; retaining the existing 390/387 states would
produce **471 / 471** future fitting states. Fitting remains unlaunched and
requires the full data audit. All original parents and final-test seals remain.

Unlaunched fitting templates now preserve the entire **390/387** base sequence,
including all original 339 observations and the existing 99 appended frames.
A separate append block accepts recovered rows only after exact observation/
query-point novelty, unique state IDs, original admission and feature-lineage
checks. Repeated positions are allowed; labels and observations are never
merged across records. The original rank0 loss, 160 updates, source parents and
paired zero/pressure initialization remain fixed. Files:
`deployment_query_fit_execution.txt` and `deployment_query_fit_audit_execution.txt`.

Before optimization, the fitter requires a completed protocol-matching loader
preflight. `deployment_query_loader_preflight_execution.txt` executes the actual
data loader without fitting, preserves both old prefixes and checks all expected
165 added observations through full CUDA forwards and exact recorded-point
lookups with zero correction. The full recovered-data audit and future protocol
registration precede that preflight. These templates are parse-checked only; no
preflight, fit or candidate selection has started. Recovery remains active.

Static comparison exactly reproduces the prior fitter after removing only the
declared query append, loader-preflight guard, metadata/protocol bindings and
helper imports. Original loading, initialization, loss, optimizer, update count
and paired sampling code remain unchanged. All four prepared scripts parse.
Evidence: `endpoint_deployment_query_fit_static_checked.json`. This checks
source scope; actual data-loader forwards and fitting remain unexecuted.

Recovery completes all **165** frames and **6,489** individual labels, including
**214** admitted outcomes and **seven** qualifying ownership labels. All **264**
source observation/transition replays, **66** final coordinate comparisons,
**12,060** fresh literal legal-counterfactual checks and **6,489** scalar eager
pressure comparisons pass. The independent label/lineage audit verifies
**2,168** inputs and reconstructs every subset exactly. Additions are **81/84**
frames with **3,125/3,364** queries and **113/101** admitted outcomes. Joint
winner credit is excluded. Evidence: `endpoint_deployment_query_recover_checked.json`.

The new matched data-only protocol freezes **2,173** inputs and **471/471**
training observations, preserving the full original339 and prior390/387 base.
It changes only query-feedback coverage; rank0 loss, 160 updates, original S6
initialization, architecture, features and native operator/work/gates stay fixed.
The actual loader preflight is running, with full forwards and exact pressure
lookups for all **165** added observations before optimization. That partial
execution freezes the fitter source and protocol. Fitting remains unlaunched.
Protocol: `endpoint_deployment_query_fit_protocol.json`. All quality, final-test
and paired execution gates remain open; no checkpoint is selected.

The loader preflight passes all **165** added observations and every exact
query/point pressure lookup. The complete dataset is **471/471** observations;
both old prefixes are preserved, and zero correction reproduces all original
parent outputs exactly. Evidence:
`endpoint_deployment_query_loader_preflight_checked.json`. Four fresh matched
160-update fits now run from the original S6 parents. No quality selection
follows from this loader check or fitting loss.

The next unlaunched native/API templates preserve rank0 metadata, native quotas
and all existing gates. Reused validation also compares both completed
expanded-rank0 and expanded-rank1 first-fold controls, alongside the six frozen
339-state common-pipeline arms. Missing later folds are not imputed. Files:
`deployment_query_private_native_execution.txt`, `deployment_query_private_api_execution.txt`,
`deployment_query_validation_native_execution.txt` and
`deployment_query_validation_api_execution.txt`. Their protocols and actual
checkpoint hashes freeze only after all four fits and the fit audit pass.

All four omitted-query data-only fits complete **640** accepted updates. The
independent fit audit verifies **2,309** inputs, **471** observations per seed,
all **54** inherited parent tensors byte for byte per checkpoint, zero
coordinate drift, matching paired state orders/settings and only four head
Adam tensors. Query-frame metadata and the original 339-state prefix also pass.
Evidence: `endpoint_deployment_query_fit_checked.json`.

The frozen **28-output** private learned/uniform screen now runs on the same
seven training-private floors and original native budgets/gates. The protocol
binds **276** source/input hashes; all **124** original Python files remain
unchanged. Both seeds must retain an unforced qualifying ownership move,
nonregressing means against the original common rank0 private control and a
gain over fresh uniform before broader validation. Every output needs the
independent literal API/protection/staged-contract audit. Protocol:
`endpoint_deployment_query_private_protocol.json`. No checkpoint is selected.

The 471-observation data-only candidate is rejected at the private screen. All
**28** native/API outputs and **350** hashes pass, with zero scalar difference
and **three / three** qualifying ownership steps. Seed 0 mean
**1.3832597515659497** regresses **0.019867191135380935** against the frozen
339-state common private control; seed 1 mean **1.358159370868846** improves
**0.011114210195419583**. Both beat fresh uniform, but the frozen two-seed
nonregression gate fails. Broader validation stops and ten new tests stay sealed.
Evidence: `endpoint_deployment_query_private_checked_rejection.json`. Correct
feedback export and complete fit integrity do not establish model quality.

A new read-only diagnosis compares the original339, position390/387 and
query471 training corpora. It fingerprints physical positions, every observation
field except guard-only version and baseline score, counts fragmented repeated
states and checks exact-query label/pressure agreement within each state. It
replays all **1,280** recorded training-state draws per variant/seed and the
unchanged positive-balanced query sampler, verifies paired zero/pressure state
orders, and measures exposure to original private states and ownership-positive
labels. No model, fitting or validation/test rows are used. Exposure and
repetition alone cannot establish the cause of native regression. Protocol:
`endpoint_deployment_sampling_diagnosis_protocol.json`; execution:
`deployment_sampling_diagnosis_execution.txt`.

The diagnosis completes **7,680** state draws and verifies **2,191** inputs.
The 471 records represent **375 / 374** distinct observed floors, with **96 / 97**
two-record groups. No repeated-query label or pressure conflicts occur at the
diagnostic's 1e-9 tolerance. Sampled ownership-positive rows are **445 / 729**
for the original339 corpus, **121 / 276** for position390/387 and **221 / 379**
for query471. These measured changes do not identify the cause of regression.
Evidence: `endpoint_deployment_sampling_diagnosis_checked.json`.

The next single-change protocol preserves all 471 source records per seed and
groups compatible exact observed floors into transient supervised views before
the existing sampler. Every original query row, target and applied coordinate
is retained in stable source order. The grouping key includes design, full
position hash, every observation field except transaction version, and baseline.
Conflicting exact-query targets or actual transformed float32 pressure features
split compatibility buckets; nothing is averaged. Source records stay immutable.
The helper `test/diagnostic/hierarchy_query_pool.py` passes **16** focused tests
for fragmentation invariance, context separation, malformed rows and nonmutation.
Its full-corpus audit passes **2,198** hashes. All **942** source records and
**299,050** rows retain exact targets, applied coordinates and actual pressure
inputs in **384 / 382** compatible views. Raw pressure rows also remain exact.
The stricter exact-target compatibility leaves some repeated floors separate;
375/374 is the diagnostic lower bound, not the accepted view count. Replayed
pooled sampling includes **154 / 391** ownership-positive rows; this is not a
selection criterion. Evidence: `endpoint_state_pool_corpus_checked.json`.
The full-forward preflight passes all **942** source records, **299,050** query
outputs and **766** encoder views exactly, with **2,196** hashes. It uses
read-only trained heads and equal query shapes; no optimizer runs. Evidence:
`endpoint_state_pool_loader_preflight_checked.json`. All four fresh matched fits
complete **640** accepted updates from original S6 parents. The independent audit
verifies **2,335** hashes, all **54** inherited tensor bytes per checkpoint, zero
coordinate drift, four head-only Adam tensors, exhaustive pooled lineage and
reproduced state orders. Settings match the unpooled471 control. Only transient
pooling changes; rank0 loss and 160 updates per fit remain fixed. Evidence:
`endpoint_state_pool_fit_checked.json`. The **28-output** private native screen
is active under the unchanged recovery/ownership gates, followed by independent
API and full staged-contract auditing. No native quality gain follows from the
fit checks. Protocol: `endpoint_state_pool_private_protocol.json`.

The pooled-view heads are rejected at the private screen. All **28** native/API
outputs and **369** hashes pass with zero scalar difference and **3 / 3**
qualifying ownership steps. Seed 0 mean **1.3660564750752235** regresses
**0.0026639146446547635** against the frozen339 common control; seed 1 mean
**1.348912668281614** improves **0.02036091278265162**. Fresh matched uniform
means are **1.5307259002004048 / 1.52990947657184**. Both seeds beat uniform,
but seed 0 fails the required recovery gate. Broader validation stops; the new
ten tests stay sealed. Original S6 parents remain selected. Evidence:
`endpoint_state_pool_private_checked_rejection.json`. Correcting source
fragmentation is insufficient to establish native model quality. The next
diagnosis compares all three heads on the same recorded training queries and
private native traces, without fitting or validation/test rows.

The same-record diagnosis completes **942** observations, **12** full-forward
equivalence checks, **50** watched record rows and **2,205** input hashes across
original339, unpooled471 and pooled471 zero/pressure heads. Evidence:
`endpoint_state_pool_rank_checked.json`. The main seed-0 private loss occurs
after an identical first ownership move and identical post-move floor state.
The older head submits a second transfer with fresh gain **0.03559811983194194**;
the newer heads omit its query from the submitted pool. On the recorded pool,
that query ranks **14 / 6 / 9** under the old, unpooled and pooled pressure heads.
These ranks are not ranks over the full native generated catalog.

A separate training-only observer replays the **14** learned pooled outputs,
requiring identical reference coordinates, full traces and native counters.
At matching floor hashes and retained-move/ownership prefixes it compares
midpoint nomination and emitted external-relocation modes under the three
frozen heads, restoring active head bytes before native search continues.
An independent API audit follows. This isolates generation versus ranking;
it performs no fitting or model selection and supports no timing claim.
Protocol: `endpoint_state_pool_catalog_protocol.json`.

The observer's first run stops on live integer ownership keys versus serialized
JSON string keys. All seven saved partial outputs already have exactly matching
coordinates, full serialized traces, native counters and scores. V2 only
canonicalizes the live trace through JSON; it introduces no numeric tolerance.
Its **14** outputs pass exact reference replay and all independent API checks.
The final audit verifies **352** hashes, **21** catalog rows and **seven** query
contexts. At the main missed transfer, the old midpoint source rank is **2**
and the two newer ranks are **3**, under the unchanged **2**-row nomination
limit. Thus the profitable mode is never generated for the newer heads, despite
an identical retained prefix, current state, parent weights and decoded point.
Evidence: `endpoint_state_pool_catalog_checked.json`; retry protocol:
`endpoint_state_pool_catalog_v2_protocol.json`.

The next single-change trial broadens only ownership refill to every existing
5x5 mode of each eligible base ownership-relocation family. Ordinary primary
selection and its destination refinement remain intact. Every usable/repairable
primary choice is retained; components keep priority and the existing phase
closure. All hard/role/path/bundle protections, the 0.5% whole-floor gate and
four-step/64-proposal budget stay fixed. No architecture or fitting change occurs.
The materialized reference appends missing modes; bounded replay reuses the
owner collector with 8,192-row chunks, 128 retained candidates and family-level
mode bitsets. Family metadata is reported separately. Retained owner priorities
also preserve primary-owner ranking in the compact refill view.

The new `hierarchy_owner_modes.py` module passes **26** new tests and **52**
checks including the existing refinement suites. These cover nonzero Endpoint
heads on CPU/CUDA, ties, geometry, preserved primary choices, RNG/attempt history,
phase closure, hook cleanup and memory bounds. A frozen **28-output** paired
materialized/streamed native preflight is active on both seeds and seven private
floors, followed by independent API checks. Previously rejected weights serve
only as frozen behavior/equivalence references; no new checkpoint is selected.
Protocols: `endpoint_full_owner_modes_trial_protocol.json` and
`endpoint_full_owner_modes_pair_protocol.json`.

All **28** paired native/API outputs pass **379** hashes, zero scalar difference
and exact A/B coordinates, full serialized traces, native counts and scores.
The missed **0.03559811983194194** second transfer is restored. Seed means are
**1.3614485995078112 / 1.348912668281614**, improving the frozen339 private
controls by **0.001943960922757615 / 0.02036091278265162**, with **4 / 3**
qualifying unforced ownership steps. Bounded maxima are **128** retained owners,
**192** combined rows and **4,615** scratch rows; family mode metadata peaks at
**418** entries. Chunk size is at most **8,192**. This is a private paired
equivalence/safety result, with no latency or model-selection claim. Evidence:
`endpoint_full_owner_modes_pair_checked.json`.

The missing **42** matched private outputs are now running: equal-update zero,
zero-uniform and pressure-uniform, using the identical frozen full-owner
operator and seven-floor RNG/work protocol. Fourteen already audited learned
pressure outputs are reused, yielding **56** primary comparison outputs without
replaying them. The full private gate and strict two-seed per-family validation
remain mandatory; no new tests are opened. Protocol:
`endpoint_full_owner_modes_controls_protocol.json`.

The full private gate passes: **56** primary comparisons and **70** total
audited outputs verify **493** hashes. Both pressure seeds beat equal-update
zero and both uniform controls by more than 1e-6, retain **4 / 3** qualifying
ownership steps, and improve the frozen339 private screen. Evidence:
`endpoint_full_owner_modes_private_checked.json`.

The strict reused ownership fold rejects this model/operator pair. All **48**
six-arm outputs and **989** hashes pass fresh scalar/protection/complete-contract
checks with zero difference. Fresh original-S6 parent controls disable the final
calibration residual in memory; hooks verify **224** whole-wrapper forwards
against original-parent outputs exactly. Disk checkpoints remain unchanged.
Pressure means **1.3487740455482191 / 1.3485577637889548** beat fresh
same-operator parent, equal-update zero and uniform controls, but regress against
the strongest prior controls by **0.0004985222302620329 /
0.00022356361548414583**. Later families stop, no model is selected and all new
tests stay sealed. Evidence:
`endpoint_full_owner_modes_validation_checked_rejection.json`.

Remaining misses include profitable local relocations, whose grid modes already
exist. The next single-change diagnosis tests the priority formula rather than
adding coverage or training. Current priority uses `improve + tanh(gain) +
logsigmoid(legal)` although the gain regression target is scaled by 1,000 and
clipped at 10. The alternative retains raw gain in that expression. This is a
hypothesis about magnitude compression, not a demonstrated quality fix.
`hierarchy_gain_priority.py` changes only the returned priority through a forward
hook; **four** CPU/CUDA checks verify unchanged raw outputs, coordinates, weights,
collector order and hook removal. A frozen same-query probe compares both
formulas across the same **942** original training records, six heads and their
parents, without fitting or validation/test model runs. Protocols:
`endpoint_linear_gain_trial_protocol.json` and
`endpoint_linear_gain_rank_protocol.json`.
The completed probe passes **2,212** hashes and all **942** observations. Mean
selected recorded gain changes from **0.0046792705 to 0.0050261051** for seed 0
and **0.0046309912 to 0.0046311310** for seed 1, with mixed subgroup/top-k results.
This motivates native testing, not selection. Materialized/streamed replay
passes **28** exact native/API outputs and **389** hashes. Private means
**1.3628339270 / 1.3488591115** pass the frozen339 screen; fresh zero/uniform
controls also pass, with **70** total API outputs and **543** hashes.

Strict reused ownership validation rejects both seeds. Pressure means
**1.3487603477675059 / 1.3486582882256726** regress against stronger prior
controls by **0.0004848244495487819 / 0.0003240880522019651**, despite beating
fresh same-operator controls. All **48** native/API outputs, **1,003** hashes and
**224** original-parent raw-prediction/common-priority identity checks pass with
zero scalar difference. Later folds stop, all new tests remain sealed and raw
priority is rejected. Evidence: `endpoint_linear_gain_rank_checked.json`,
`endpoint_linear_gain_pair_checked.json`, `endpoint_linear_gain_private_checked.json`
and `endpoint_linear_gain_validation_checked_rejection.json`.

The next single-change ablation asks whether restricting residual context
capacity improves native quality. `hierarchy_pressure_residual.py` zeros the
existing first layer's context columns and masks their gradients during fitting.
Its last three pressure columns remain trainable; the full frozen S6 transformer
still supplies the base prediction. Saved zero context columns preserve that
behavior with the existing schema-8 loader and no inference hook. Six CPU/CUDA
checks verify exact context-weight/Adam zeros, pressure updates, context
invariance and unchanged transformer/coordinates.

Four fresh original-S6-parent fits retain all **471** source records per seed,
the same **384/382** compatible pooled views, initialization seeds, sampler
orders, 160 updates, rank-zero loss and optimizer settings. An AST check confirms
the loader/pooling prefix is unchanged, allowing reuse of the immutable
**299,050**-query full-forward preflight. The independent fitting audit passes
**2,359** hashes, all **640** accepted updates, all **54** parent tensors and
exact context weight/moment zeros. State orders and settings match the unmasked
same-corpus control. Native replay uses default tanh priority and the same
full-owner operator; all private and per-family two-seed gates remain mandatory.
Paired native/API replay passes all **28** outputs and **386** hashes with exact
coordinates, full traces, counts and scores. Streamed maxima are 128 retained
owners, 192 combined rows, 4,616 scratch rows and 418 family metadata entries.
Private means **1.4139535899338884 / 1.424421750482196** regress against fixed339
controls by **0.05056102950331964 / 0.05514816941793055**, with one qualifying
ownership move each. Reject this ablation and stop later controls/folds.
This rules out removing all residual context as a useful fix on these cases;
it does not prove the original residual generalizes. Protocols:
`endpoint_pressure_only_trial_protocol.json` and
`endpoint_pressure_only_fit_protocol.json`. Evidence:
`endpoint_pressure_only_fit_checked.json` and
`endpoint_pressure_only_pair_checked.json`. No new checkpoint is selected.

The next frozen training-only diagnostic isolates the three additive correction
fields: gain, legality and improvement. It compares all eight fixed binary masks
on the same 942 recorded training observations, without changing coordinates,
features, labels or weights. Full and zero masks must exactly reproduce the
unmasked head and original parent priorities. A nontrivial mask proceeds to
native private replay only if both seeds improve design-weighted selected gain
without regressing historical/dense selected gain or selected ownership gain.
Recorded-pool metrics cannot select a model; all unchanged native gates still
apply. Protocol: `endpoint_residual_fields_trial_protocol.json`. New tests remain
sealed and current-model cold timing remains unverified.

The field attribution completes all **942** observations. Independent auditing
passes **2,210** hashes, **2,826** exact original frozen priority arrays,
**7,536** mask formulas and **51,810** recomputed metric values. No partial mask
passes the preregistered two-seed training screen, so none enters native replay.
Evidence: `endpoint_residual_fields_rank_checked.json`.

The next input-scaling ablation is motivated by recorded clipping counts,
not by a claimed causal result. Congestion pressure is clipped on about **47%**
of private-initial queries, **16%** of dense queries and **1%** of historical
queries. The fixed transform passes `asinh(raw * 1000) / 1000` to the existing
head, yielding effective inputs `clip(asinh(raw * 1000), -10, 10)`. Context,
targets (including existing gain-target clipping), labels, sampling, optimizer,
default priority, full-owner search and native gates stay fixed. No evaluation
normalization is fitted. A dedicated schema-9 loader validates the transform,
scale, ownership gate, parent hash, parent weights and finite tensors; the old
schema-8 loader rejects these checkpoints.

Fifteen CPU/CUDA checks pass, including actual head inputs, unchanged
transformer/coordinates, bitwise zero-control weights/metrics/Adam, invalid
inputs and loader round trips. Full-corpus preflight passes **2,204** hashes and
all **299,050** query rows in **766** views, with exact NumPy agreement and
unchanged raw inputs/labels. Old clipped wire/density/congestion counts
**12,530 / 3,261 / 55,640** become **0 / 0 / 0**; maximum effective magnitudes are
**5.64199 / 4.59805 / 7.23676**. All **640** fresh updates and **2,359** independent
fit-audit hashes pass. All 54 original parent tensors stay unchanged; settings
and sampling orders match the unmasked pooled control. Both zero-input arms
reproduce the prior weights, metrics and Adam exactly; an additional **140**
tensor-byte comparisons pass. Evidence: `endpoint_asinh_pressure_fit_checked.json`
and `endpoint_asinh_pressure_zero_control_bytes_checked.json`. Paired native/API
replay passes all **28** outputs and **402** hashes with zero scalar difference.
Materialized and streamed coordinates, full traces, native counts and scores
match exactly. Private means **1.3404165390662386 / 1.3567435429789032** improve
over fixed339 controls by **0.02297602136433019 / 0.01253003808536235**, with
**2 / 6** qualifying ownership moves. Streamed maxima remain 128 retained
owners, 192 combined rows, 4,615 scratch rows and 418 family metadata entries.
Evidence: `endpoint_asinh_pressure_pair_checked.json`. The completed matched
private gate passes **544** hashes, **56** primary outputs and **14** additional
streamed outputs, with zero scalar difference. Equal-update zero means are
**1.5766096998 / 1.5629954441**; zero-uniform means are **1.4890506678 /
1.5224656208** and pressure-uniform means are **1.5264052059 / 1.5250580214**.
Both seeds pass every private gate. Evidence:
`endpoint_asinh_pressure_private_checked.json`. Strict six-arm reused ownership
validation rejects both seeds. Means **1.3482797766667545 / 1.348982593941401**
lose to stronger prior references by **0.000004253348797389478 /
0.0006483937679304663**, despite gains of **0.0006939882666257002 /
0.000591006473711575** over the best fresh controls. All **48** native/API
outputs, **1,021** hashes and **224** original-parent forward identity checks
pass with zero scalar difference. Later folds stop and no model is selected.
Evidence: `endpoint_asinh_pressure_validation_checked.json`. Thus removing
pressure-input saturation helps private recovery but does not establish a
repeatable validation fix;
all later private, per-family two-seed, sealed-test and current-model cold timing
gates remain required. Protocol: `endpoint_asinh_pressure_trial_protocol.json`.

The matched-control runner contains a live-versus-JSON trace-key comparison
defect after placement work: integer ownership-assignment keys are compared
with JSON string keys. It saves all 42 outputs before that assertion fails.
Its source, protocol, log and outputs are preserved. The separate completion
audit passes **544** hashes and all **28** old/fresh zero-control coordinates,
serialized traces, counts and scores exactly, without a placement rerun or
changed numerical tolerance. Versioned independent API auditing passes all 42
outputs with zero scalar difference; the combined private gate above passes.
Evidence: `endpoint_asinh_pressure_controls_completion_v2.json`; registration:
`endpoint_asinh_pressure_controls_v2_protocol.json`.

Before another fit, `endpoint_asinh_rank_protocol.json` registers a frozen
same-record comparison of the original339 pressure head, unmasked pooled471
head, smooth-pressure head and its zero control. It uses all 942 original
training observations with the correct per-model transform and eight actual
full-head checks; original frozen priority arrays must replay exactly. Report
design-weighted source/query rankings and known training-only winner rows.
No validation/test query replay, new labels or weight updates enter this
diagnostic. Native/generalization gates remain unchanged and new tests stay sealed.

The comparison passes **942** observations, **2,219** hashes and **eight**
actual full-head checks, with exact original-parent/old339/unmasked-pooled
priority replay. Design-weighted recorded selected gain changes from
**0.0046792705 to 0.0050309600** on seed 0 and **0.0046309912 to 0.0043442226** on
seed 1. Historical/dense and recovery sections differ; this is not a uniform
ranking improvement. Evidence: `endpoint_asinh_rank_checked.json`.

`endpoint_current_regret_protocol.json` next decomposes known-pool regret using
the same exact labels and selected query/source sets. The best admitted gain
reachable among all queries of selected sources bounds the observed selected
gain. Their difference is within-source query regret; the remaining difference
to the full recorded oracle is source coverage regret. Check nonnegativity,
additive closure and exact observed-gain replay for every model/state. Historical
and dense design-weighted sections address the remaining local-ranking gap;
private/recovery sections stay separate. This uses no neural inference, new
labels, fitting or evaluation-query replay. Coverage includes existing random
coverage slots and is not a claim of learned source selection or global optimality.

The decomposition passes all **942** records, **299,050** queries and **2,225**
hashes, with exact observed-gain replay and nonnegative additive closure. For
the smooth-pressure head, source coverage accounts for **80.5% / 94.0%** of
historical regret; within-source query choice accounts for **78.8% / 81.2%** of
dense regret. Private-initial and query-recovery sections have zero measured
source regret, so their remaining loss is query choice. These are known-pool
counterfactuals, with the limits above. Evidence:
`endpoint_current_regret_checked.json`.

The next single-change trial sets existing `HIER_RL_FIX_RANK_WEIGHT` from zero
to one in the diagnostic runner, retaining the smooth pressure inputs, full
context, exact labels, sampling, 160 updates, optimizer, frozen transformer and
coordinates. The unchanged existing loss compares actual priority with
admitted-gain differences; its purpose is to address both measured source and
query ordering errors. Earlier clipped-input rank1 failures remain rejected;
the new background does not imply success. Four fits must start afresh from
original S6 parents, with the immutable smooth-input rank0 fits as read-only
equal-update references. Real-data preflight passes **2,226** hashes and all
**eight** matched rank0/rank1 zero/pressure guarded updates across both seeds.
The ranking term has finite nonzero gradients, initial heads/orders match,
all parent tensor bytes and coordinates stay exact, and the existing ranking
unit check passes. Four fresh fits pass all **640** updates and **2,381**
independent audit hashes under `endpoint_asinh_rank1_fit_protocol.json`.
All 54 original parent tensors per checkpoint and decoded coordinates stay
unchanged; data, orders and Adam settings match, with only rank weight zero to
one. Ranking loss is active in all four fits. A separate auditor version fixes
only a stale output-field label about this allowed settings difference;
assertions and fitting remain unchanged. Evidence:
`endpoint_asinh_rank1_fit_checked.json`. Paired native/API replay passes all
**28** outputs and **405** hashes with zero scalar difference and exact
materialized/streamed coordinates, full traces, counts and scores. Private means
**1.3448817982774361 / 1.3316427595821312** gain **0.01851076215313263 /
0.03763082148213437** against fixed339 controls, but ownership counts **2 / 0**
fail the predeclared seed-1 demonstration gate. Reject this model/operator pair
and stop later controls/folds. Evidence: `endpoint_asinh_rank1_pair_checked.json`.
Native private, per-family,
sealed-test and cold-timing gates remain unchanged. Protocol:
`endpoint_asinh_rank1_trial_protocol.json`.

The next search-only trial freezes those rank1 weights and changes only which
existing refill stream receives the first slot. At seed 1's private
`owner_training_0_2` initial frame, one unusable slot goes to a component and
zero to ownership despite 4,320 expanded ownership rows. That is an allocation
observation; it does not prove an omitted owner would beat the retained winner.
`hierarchy_owner_first.py` copies the immutable combined-refill helper with only
its function name and stream-list order changed. Owner then component gives
ownership one additional slot for odd refill counts; even counts and the closed
component phase remain identical. It preserves every usable primary choice,
quota, attempted-key rule and all original numeric/protection gates.

Static AST comparison and **18** focused/related checks pass. Frozen-model
materialized/streamed native testing is running, with an additional keep gate:
both private means must be no worse than **1.3448817982774361 /
1.3316427595821312** plus the existing 1e-6 comparison tolerance, as well as
meeting the original339 and ownership gates. Ownership recovery cannot justify
a proxy regression. The old helper and production behavior remain unchanged.
Already-computed atomic gains/legal/applied fields are saved after rollout for
diagnosis, separately from joint proposal rewards; these records are not
validated for fitting. Protocol: `endpoint_owner_first_pair_protocol.json`.

The arbitration trial passes all **28** native/API outputs and **418** hashes,
with exact materialized/streamed replay and zero scalar difference. Retained
means remain **1.3448817982774361 / 1.3316427595821312**, with **2 / 0** ownership
moves, so its old demonstration gate still fails. It is not selected. Evidence:
`endpoint_owner_first_pair_checked.json`.

The next read-only literal audit checks every reported admitted seed-1 owner
proposal in the original component-first rank1 run. All **four** pass fresh
float32 scalar scoring, hard legality, fixed roles, the unchanged **0.005** gate,
and complete original-numeric/revised contracts. **Three** lie in the learned
owner-refill tail; the fourth primary proposal has unknown ranked/random origin
and receives no learned-selection credit. Every owner loses to a larger legal
local gain. For example, a **0.3837385912** ownership gain loses to a
**0.4138107560** local gain; **0.0212385628** loses to **0.0331849632**. The audit
passes **353** hashes. Its isolated commits verify existing candidates and are
not counted as retained neural actions. Evidence:
`endpoint_proposal_literal_checked.json` and `endpoint_ownership_capability_checked.json`.

This exposes a measurement problem: retained-transfer count alone conflates
proposal capability with whether ownership is the best proxy improvement in the
bounded tested pool. A new study registers that correction before fresh controls,
without rewriting old criteria or decisions. It freezes the original
component-first schema-9/asinh rank1 policies. Seed 0 has two validated retained
learned-refill transfers; seed 1 has three independently validated learned-refill
proposals that lose to better local gains. Capability and retention are reported
separately. No random coverage, isolated audit commit, semantic IP truth or global
optimality is inferred from this evidence.

`endpoint_quality_first_trial_protocol.json` and
`endpoint_quality_first_controls_protocol.json` preserve the original 0.5%
threshold, full contracts and every proxy gate. Fresh equal-update zero-input
and both uniform controls pass all **70** audited private outputs and **523**
hashes. Zero-input means are **1.5535094929728483 / 1.4984547250161782**;
zero-uniform means are **1.4888361694014856 / 1.4797573776378459** and
pressure-uniform means are **1.5225388867170355 / 1.525772302639139**. Learned
means remain exactly **1.3448817982774361 / 1.3316427595821312**. Evidence:
`endpoint_quality_first_private_checked.json`. Both seeds now enter strict
six-arm reused validation and must beat all applicable stronger references in
each family by more than
1e-6, followed by frozen new tests and current-model cold timing. No fitting,
inference or production behavior changes in this measurement study, and no
checkpoint is selected from these private results.

The completed reused ownership fold improves only one seed. Means
**1.3483497864350784 / 1.3482340785340918** have strongest-prior gains
**-0.00007426311712133149 / +0.00010012163937878071**. Both beat fresh controls,
but the two-seed quality gate rejects the model. All **48** native/API outputs,
**1,044** hashes and **224** original-parent forward identity checks pass with
zero scalar difference. Later families stop and new tests stay sealed. Evidence:
`endpoint_quality_first_validation_checked.json`.

`endpoint_anchor_coverage_protocol.json` next replays the recorded 160-update,
eight-state training orders and original query sampler. It checks whether the
existing **16** highest-gain query anchors repeat complete source units while
other sampled positive units receive no anchor, despite one-query-per-source
native selection. Query draws are reconstructed from immutable code and seeds;
they were not independently logged individually. Mixed pooled-view category
flags can overlap. A label-only distinct-source allocation with the same
maximum anchor budget measures possible coverage; it is not a trained model or
native quality result. No model inference, fitting, new labels or evaluation
queries enter this diagnostic.


### Full sampled-row anchor diagnostic and matched trial

`endpoint_anchor_coverage_checked.json` passes **2,256** hashes and reconstructs
**2,560** training draws without model forwards. Seed 0 / 1 omit **1,151 / 1,844**
positive source draws. Distinct-source anchors at the same limit recover only
**34 / 99**; **1,117 / 1,745** remain beyond the 16-anchor cap. These are repeated
sampled-source counts, not unique designs. The breakdown proof narrows the
original diagnostic recommendation: any omission does not show that repeated
sources are the main cause.

The prospectively registered `endpoint_full_anchor_trial_protocol.json` changes
only the existing `HIER_GNN_RANK_ANCHORS` from 16 to the full sampled batch of
128. It reuses the gain-weighted pairwise loss at weight 1, the full-context
asinh inputs, data, optimizer, seeds and guarded updates. At most 128 x 128
loss arithmetic is added; network forwards and native inference stay fixed.
Four fresh original-S6-parent fits are compared with frozen rank1/K16 controls.
No new loss helper, source allocator or architecture is introduced.

Ownership capability follows the quality-first proposal audit prospectively;
actual retained transfers are reported separately. Both-seed private and each
reused-family quality gate, original numeric contracts and 0.5% ownership gate
stay fixed. The latest rank1/K16 validation is an applicable frozen prior.
New final tests remain sealed, actual-model cold timing remains outstanding,
and original selected parents and production stay unchanged.

The real-data anchor16/128 preflight passes **8** guarded updates and **2,246**
hashes. All four full-anchor fits complete **640** accepted updates. Their
independent audit passes **2,383** hashes, unchanged 54 parent tensor bytes per
fit, identical state orders, zero coordinate drift, and exactly the one anchor
setting difference against frozen rank1/K16. Native materialized/streamed
replay passes **28** independent API outputs and **416** hashes, with exact
coordinates, traces, counts and scores. Private means are
**1.3448817982774361 / 1.3440150918578537**; these are training-floor replays.
The independent proposal audit verifies **5 / 5** learned qualifying ownership
proposals and **2 / 0** actual retentions. Every tested qualified alternative
is dominated by the recorded native winner, with original numeric contracts
and the unchanged 0.5% gate. No transfer is forced. Fresh matched controls are
running; no native-quality selection, final-test or latency claim follows.

All **70** matched private outputs pass (**613** hashes). Strict reused owner
validation then rejects the full-anchor model: native means
**1.3483642546615893 / 1.3482340785340918**, strongest-prior gains
**-0.00008873134363218682 / 0.0**. Both beat fresh controls, but neither clears
all applicable frozen priors. All **48** native/API outputs, **1,057** hashes
and **224** original-parent forward checks pass with zero scalar difference.
Later families stop; new final tests stay sealed and original parents remain
selected. Evidence: `endpoint_full_anchor_validation_checked.json`.

The next registered `endpoint_full_anchor_rank_protocol.json` compares frozen
rank0, rank1/K16 and rank1/K128 on the unchanged 471 original training records
per seed. It checks bitwise parent/rank0 replay and separately recomputes source
selection and within-source query regret with additive closure. This involves
no fitting, new labels or evaluation queries; recorded-pool metrics cannot
establish native generation quality or select a checkpoint.

The frozen rank comparison passes **2,230** hashes, **942** original records,
**6** complete-head forward checks and **50** watched query rows. Parent and
rank0 scores replay bitwise; all selected metrics and nonnegative additive
source/query regret are independently recomputed. K16-to-K128 changes selected
query sets in **9 / 27** records and source sets in **7 / 17**, but changes no
record's best selected gain or source/query regret. Raw scores differ on
149,511 / 149,537 query rows. Evidence: `endpoint_full_anchor_rank_checked.json`
and the post-hoc read-only `endpoint_full_anchor_rank_breakdown_checked.json`.
Rank1 improves aggregate recorded gain mainly through the seven private initial
floors; regular historical/dense behavior remains mixed. This is not native
coverage, generalization, or a checkpoint-selection result.

`endpoint_loss_conflict_protocol.json` next reconstructs all 160 x 8 training
draws per seed and measures actual head gradients for calibration and ranking,
using fresh original-S6 initialization and frozen asinh rank0/rank1K16 heads.
Eight-state mean gradients and per-view categories are recorded separately.
It verifies all sampler hashes, actual loss decomposition and unchanged tensor
bytes. No optimizer step occurs. Unpreconditioned gradient conflict can reveal
objective tension; it does not reproduce Adam updates or establish why native
generalization fails. No further fit or selection follows automatically.

The frozen loss-gradient probe passes **7,680** draw/model comparisons, **960**
eight-state batches, **6** actual-objective decomposition checks and unchanged
parent/head tensor bytes. Producer inputs: **2,261** hashes. The independent
telemetry audit passes **2,266** hashes, sampler coverage and recomputed norm/dot
arithmetic and summaries; it does not independently repeat autograd or recover
batch vector sums. At fresh initialization, unit-weight combined gradients
would increase ranking loss on **22 / 54** of 160 batches per seed; at frozen
rank1/K16 they do so on **56 / 62** batches. Calibration gradients dominate
ranking gradients. These are unpreconditioned local derivatives, not measured
Adam updates or proof of why native validation regresses.

Before deriving another setting, `endpoint_rank_balance_trial_protocol.json`
registers one training-only rule: choose the smallest shared weight in
1, 2, 4, 8, 16, 32 for which the combined gradient has a nonincreasing ranking
direction on at least 95% of fresh-initial-head training batches for **each**
seed. Terminal-head results and evaluation queries do not choose this weight.
The rule is diagnostic; every existing native quality and numeric contract gate
stays unchanged. If it qualifies a weight above 1, the next matched fit changes
only existing `HIER_RL_FIX_RANK_WEIGHT`, retaining K16 anchors and all other
training, feature, inference and hierarchy settings.

The registered rule selects the shared weight **8**: fresh-initial-batch ranking
direction is nonincreasing on **158/160 and 159/160** batches, versus
**138/160 and 106/160** at weight 1. Weight 4 fails the second seed's registered
95% rule. Evidence: `endpoint_rank_balance_weight_checked.json`. Eight actual
guarded weight1/8 update checks pass **2,245** hashes with identical initial
heads/orders and unchanged parent tensors and coordinates. Four matched
original-S6-parent fits are running; only rank weight changes. No native quality
or generalization result has yet been established for this weight.

All four shared-weight8 fits pass **640** updates and an independent **2,383**
hash audit, with unchanged 54 parent tensor bytes per fit and zero coordinate
drift. Exactly rank weight 1 -> 8 changes; K16 anchors, optimizer groups,
initialization, data and orders remain equal. The 28-output native pair is
complete at private means **1.3524901031661412 / 1.3289723403244875**. Independent
API and original-threshold learned-proposal capability audits are running;
private means alone do not select a checkpoint.

The weight8 private screen passes **28** paired native/API outputs and **426**
hashes with exact materialized/streamed coordinates, full traces, counts and
scores. Independent original-threshold capability counts are **11 / 2** learned
qualifying ownership proposals and **2 / 0** actual retentions. The full fresh
private gate passes **70** outputs and **628** hashes. Strict six-arm reused
validation is running against all prior references, including K16/weight1 and
K128/weight1; later families stop on either seed's failure. New tests stay
sealed and no checkpoint is selected.

The first weight8 validation runner stops **before any native output** because
a copied metadata assertion still expects weight 1. Its partial directory, log,
script and protocol are preserved. The prospectively bound
`endpoint_rank_balance_validation_v2_protocol.json` changes that assertion to
8 and uses new output/audit paths; AST comparison confirms no operator, model,
data, quality-gate or contract change. V2 is running.

Weight8 V2 strict validation rejects both seeds: means
**1.348360637543228 / 1.348487217538736**, strongest-prior gains
**-0.00008511422527091028 / -0.00025313900464407624**. All **48** native/API
outputs, **1,077** hashes and **224** parent-forward identity checks pass; later
families stop. In the matched final 40 training updates, pressure-head
unweighted ranking loss falls **0.31102127 -> 0.24575192** and
**0.32509148 -> 0.25314614**, while auxiliary calibration loss rises by
**0.12610000 / 0.14052779**. These are pre-update sampled training metrics, not
a validation result or independent query log. Reweighting reduced training
ranking loss but did not solve native generalization. Evidence:
`endpoint_rank_balance_validation_v2_checked.json` and
`endpoint_rank_balance_training_tradeoff_checked.json`.

### Separate priority output prototype

`endpoint_priority_output_trial_protocol.json` prospectively registers a fourth
zero-initialized output in `hierarchy_priority_output.py`. Priority is the
original frozen S6 priority plus this residual. The other three outputs retain
their gain, legality and admission calibration targets. The hidden layer still
receives both losses; this is not an orthogonal-gradient or independent-task
claim. It adds **33** output parameters, so capacity and routing are not fully
isolated. Rank weight **1**, K16 anchors, full context, asinh features, all 471
records and 384/382 pooled views, optimizer, seeds and native work stay fixed.
Fresh fitting must start from original S6 parents only.

The two new source files are frozen after **13** new and **15** related checks
pass on CPU/CUDA. They cover initial hidden/output identity, frozen actor after
guarded rank1 updates, direct output-gradient routing, feature validation,
streamed selection/RNG parity, and schema-10 loading and rejection. The loader
requires explicit priority/asinh metadata, parent hash and tensor bytes, finite
weights and original transfer gate. Existing schema-8/9 loaders reject schema
10. Existing streamed selection already routes wrappers through their complete
forward path; no old module is edited. Old schema-9 manual ranking producers
must not be pointed at this checkpoint without a new version.

`endpoint_priority_output_preflight_protocol.json` runs actual pooled-data
old/new initializations and eight guarded updates before any fitting trial.
All original quality, ownership, complete-contract, sealed-test and actual-model
cold-timing gates stay fixed. No checkpoint, CLI or production hook is selected.

The separate-output actual pooled-data preflight passes **8** old/new guarded
updates and **2,248** hashes. Initial hidden weights, outputs and feedback loss
match the old head, while direct priority gradients reach the fourth output.
Original parent tensor bytes and coordinate outputs remain unchanged. Four
fresh schema-10 fits are running under
`endpoint_priority_output_fit_protocol.json`; original rank1/K16/asinh settings
and all data/optimizer/order controls remain fixed. The source snapshot is
configured to include both new canonical source files alongside the isolated
legacy sources. Independent fit and native-quality audits remain pending.

All four separate-priority fits pass **640** updates and **2,385** hashes, with
54 unchanged parent tensors per fit, zero coordinate drift, identical settings
and orders, and a trained fourth output. The independent source audit verifies
all **201** actual copied sources, including the two new canonical files. The
28-output native/API pair passes **433** hashes and exact materialized/streamed
coordinates, full traces, counts and scores. Private means are
**1.3323870115450676 / 1.3479199712809105**. Independent qualifying learned
ownership proposals number **7 / 3**, while actual retentions are **4 / 0**.
All original thresholds and contracts pass. Fresh matched controls are running;
no native-quality, generalization, latency or checkpoint-selection claim follows
from these private replays.

The complete separate-priority private gate passes **70** audited outputs and
**636** hashes, with both seeds beating fixed339 and all fresh matched zero
and uniform controls. Strict six-arm reused validation is running against all
prior references, including coupled K16/weight1, K128/weight1 and weight8 V2.
The new schema-10 metadata/rank1 guards were checked before launch. Later
families stop on either seed's failure; new final tests stay sealed and no
checkpoint is selected.

The separate-output validation fails both seeds at
**1.3485677667555245 / 1.348405701037092**, strongest-prior gains
**-0.00029224343756739657 / -0.00017162250300017945**. All **48** native/API
outputs, **1,077** hashes and **224** parent-forward checks pass with zero scalar
difference; later families stop and no model is selected. Evidence:
`endpoint_priority_output_validation_checked.json`. Shared hidden features and
extra capacity remain disclosed; this negative result does not establish that
loss routing caused or fixed the generalization problem.

The next registered `endpoint_source_unit_weight_protocol.json` performs no
model inference. It reconstructs 2,560 recorded training draws and measures
how query multiplicity weights an additive bias shared by a complete source
unit at equal query scores. Primary selection permits one query per source,
while the existing loss counts every sampled mode. A toy and analytic/autograd
checks distinguish unit-bias weighting from the direct best-query gradient,
which can remain correct. Actual labelled draws quantify meaningful source
order inversions, with a label-only source-maxima comparison. Equal-score bias
derivatives do not replay model/Adam updates or prove a generalization cause.
The preregistered diagnostic evidence gate requires affected designs and
reduced weighted inversions in both seeds before considering another objective;
all native, ownership, contract, new-test and cold-timing gates stay fixed.

The data-only mode-count diagnosis passes **2,261** producer hashes and
**2,262** audit hashes, **2,560** draws and **8** analytic/autograd checks.
At equal scores, aggregate unit-bias derivatives invert meaningful best-gain
source orders in **112 / 112** draws across **21 / 20** designs. Gain-weighted
inverted fractions are **2.4000577% / 4.6910184%**, versus zero for the
source-maxima comparison. This diagnoses weighting at an equal-score surrogate,
not an actual parameter/Adam update or a generalization cause. The best query
can still have the correct direct gradient. Evidence:
`endpoint_source_unit_weight_checked.json` and its arithmetic/coverage audit.

`endpoint_source_ranking_trial_protocol.json` registers training ranking by
complete source unit. Distinct-source batches retain the original loss exactly.
For multiple modes, one term ranks each unit's maximum predicted score against
its maximum sampled admitted gain using existing K16 anchors. A second averages
full pairwise query losses within units with unequal retained gains. Active
source/query terms receive equal weight. Full within-unit pairs keep duplicating
a whole unit catalog from changing its weight; total pair work is bounded by
128 squared plus 16 x 128. Pointwise calibration remains row-weighted and hidden
features remain shared, so broader interference is not claimed solved.

Only ranking training changes: schema-9 coupled/asinh inference, parameters,
rank weight 1, K16 source anchors, all data, sampler, optimizer and native work
remain fixed. The new helper reuses the actual calibration forward through a
first-output hook and restores the temporary ranking constant in `finally`; it
adds no neural forward. All **22** new and **5** related CPU/CUDA checks pass.
Inactive and distinct-source active training, weights, Adam and CPU/CUDA RNG
match exactly. Catalog duplication includes a unit larger than 16 modes.
The first test log is preserved: its single-source float32 numerical sum
comparison differed by one ULP, so that math-only assertion now uses 1e-6/1e-7;
all exact identity assertions stay exact.

`endpoint_source_ranking_preflight_protocol.json` runs eight actual pooled-data
legacy/new guarded updates before any fitting. It checks initial heads,
calibration terms and neural forward counts, changed ranking gradients, frozen
parent bytes and unchanged coordinates. The new source files are frozen after
the 27-check result. No native, ownership, contract, new-test or cold-timing
gate changes, and no checkpoint is selected.

The actual pooled-data source-unit preflight passes **8** legacy/new guarded
updates and **2,250** hashes. Initial heads and outputs match exactly; the
calibration terms and neural forward counts are unchanged. Ranking gradients
change on real multi-query units, while original parent tensor bytes and
coordinate outputs stay fixed. Four fresh original-S6-parent fits are running
under `endpoint_source_ranking_fit_protocol.json`. Only the ranking objective
changes; settings, three-output schema-9 model shape, all data and sampler
orders, optimizer and native flow remain fixed. Checkpoints record
`training_objective=source_units_v1`; inference still uses the existing
schema-9 asinh loader. All native-quality and later gates remain pending.

All four source-unit fits pass **640** updates and **2,385** hashes. Model
shapes, settings, initialization, optimizer groups and state orders match the
legacy rank1 control; 54 parent tensors and coordinates remain fixed. All
**201** source snapshots, including the new helper and tests, match. The
28-output paired native/API screen passes **431** hashes and exact coordinates,
traces, counts and scores at private means
**1.3561712454325507 / 1.3440179744205771**. Both beat fixed339, but do not beat
the earlier rank1 private means. Independent qualifying learned ownership
proposals are **5 / 5**, with actual retentions **2 / 0**. Fresh matched
controls are running; no native-quality selection or generalization claim is
established.

All **70** matched private outputs pass the **637**-hash independent audit,
with exact fresh scalar scores and complete contracts. Minimum gains over the
three fresh controls are **0.13339763810128424 / 0.07751991223414523**. The
immutable `endpoint_source_ranking_validation_protocol.json` now runs strict
reused owner4, synthetic6 and IBM5 families, stopping after the first failed
family. References include K16, K128, weight8 and separate-priority candidates;
both seeds must beat every applicable control by more than 1e-6. No validation
selection, final-test or current-model cold-latency result is established.

The source-unit ranking trial is **rejected**: strict reused ownership means
are **1.3485638709056296 / 1.3483735112961588**, with strongest-prior gains
**-0.00028834758767248836 / -0.00013943276206695998**. Both beat fresh zero
controls, but neither passes the stronger-prior gate. Independent validation
passes all **48** API outputs, **1,084** hashes and **224** exact original-parent
forward checks. Later families stop, new10 remain sealed and original S6 parents
stay selected. Correcting a measured training bias did not establish native
generalization; the rejected checkpoint never initializes a later fit.

The preregistered iteration-91 fixed equal-priority probe uses immutable
training-score arrays from `endpoint_asinh_rank_diagnosis` and
`endpoint_full_anchor_rank_diagnosis`; row lineage, queries and parent scores
must match exactly. The sole proposed average is `(clipped339 + asinh471_rank1)
* 0.5` in float32. Both seeds must exceed both constituent design-balanced
selected-gain means by more than 1e-6, avoid ordinary-deployment regression
(tolerance 1e-12) and improve at least two training designs by more than 1e-6.
Those are prospective diagnostic thresholds, not placement-contract changes.
No averaging-weight search, neural forward, fit or evaluation-design query is
permitted. A failure drops the average without an inference wrapper. A pass
would only authorize a later explicit matched native experiment, accounting
for the extra head work and both constituent training lineages. Neither
failed constituent may initialize fitting.

The fixed-average probe is **rejected** under its prospective support gate.
All-training selected-gain changes over the better constituent mean are
**0.00000446874183818 / 0.00030702945325608**, ordinary-deployment gains are
**0 / 0**, but the number of individually improved designs is **0 / 1**
(required at least two in each seed). Seed1 improves only owner_training_0_0.
Independent replay verifies all **2,826** selections, every metric, summary
and gate; no neural forward, fit or ensemble implementation occurs.

Iteration92 preregisters archived-panel fixed-tail attribution. It reuses all
384 observations / 20,459 legal repaired queries from the independently
audited pressure probe. Baseline raw, legally masked raw and repaired-tail
choices must reproduce exactly. Replacing only density, only congestion, or
both with saved exact components isolates the attainable oracle effect; saved
components already include proxy coefficients. Raw-to-repaired changes are
reported separately. No neural inference, new label, fit, validation/test query,
runtime feature or model promotion occurs. An initial historical/current-source
preflight fails before reading data; a mistaken subsequent invocation fails on
the missing protocol. Both logs are retained. Registration now verifies the
two historical source differences against immutable archive snapshots while
independently fingerprinting current sources.

The archived-tail diagnostic and independent audit pass **384** states,
**20,459** legal queries, **2,304** selections and **619** audit hashes. At
repaired targets, mean conditional regret changes from
**0.0000210084892874 / 0.0000134103111908** to
**0.0000110090570277 / 0.0000084604498633** with exact density, or
**0.0000072647826822 / 0.0000033783915281** with exact congestion.
Raw-to-repaired selected-gain means also improve, so the oracle gaps do not
justify claiming an equivalent runtime feature gain.

Iteration93 registers the smaller exact-density feature prototype first.
`hierarchy_exact_density_pressure.py` subclasses the immutable cached pressure
engine, replaces only channel1 and reuses `_group_density_cost_jit` on private
grid scratch. The same complete-unit proposals, swap sorting, native arithmetic
and float32 API rounding apply before density calculation; wirelength and
frozen-tail congestion must stay bitwise equal. Small grids retain the
evaluator nonzero-cell mean. No full proxy, hierarchy, label or ownership gate
changes. New focused tests compare independent full rectangle rebuilds and
source immutability; raw-coordinate corpus signal and bounded cost must pass
before a new fit or inference schema is registered.

All **18** focused helper/cached-engine checks pass, including CPU/CUDA input
rounding and unchanged wire/congestion channels. V1 exposed three inconsistent
tiny-grid development fixtures (routing was left4x4); fixtures alone are
corrected before source binding, and V2 passes. The immutable full panel
protocol now reconstructs all384 original training floor states. It requires
20,459 repaired density component labels to match, unchanged raw wire/congestion
and all source arrays/hierarchy, plus both-seed raw unmasked selected-gain
improvement >1e-6 and nonregressing conditional selected sum before fitting.
Feature timing is reported separately from the unstarted actual-model cold
whole-rollout gate. No new inference schema or model fit is authored.

The exact-density feature is **rejected before fitting** under its prospective
raw-signal gate. All **384** states, **20,459** scalar density labels and
**768** choices pass independent verification with **941** hashes and **216**
source snapshots. Maximum density-label error is **8.326672684688674e-16**;
wire/congestion channels and all original arrays/hierarchy remain unchanged.
Mean raw selected-gain changes are **-0.000008368051922706 /
+0.000010350370088707**, and conditional-sum changes are
**-0.000005826805949097 / +0.000010868237772420**. Seed0 fails, seed1 passes.
Numerical correctness and repaired-target oracle headroom do not establish
useful raw-coordinate signal. No head fit, inference schema or native model
trial is started. Maximum extra density scratch is **100,000 bytes**; measured
feature arithmetic is not a whole-rollout or cold latency result. The helper
and all bound corpus sources remain immutable research artifacts.

Iteration94 registers a read-only paired source-choice diagnosis on the same
384 panels. It classifies old/new selected query pairs by actual recorded
repair factors and counts material retained-gain losses/wins (>1e-6).
Density-only and all-coordinate substitutions use saved repaired features
strictly as oracles; preference tolerance1e-12 is diagnostic only. Recomputed
source gains must reproduce the previous conditional mean changes. The
result may distinguish geometry from remaining frozen-tail error but cannot
prove a causal model fix or change any contract/promotion gate. No neural
forward, new predictor, fit or evaluation-design query runs.

The paired-choice audit passes **2,568** source pairs and **945** hashes.
Seed0 has **4** material losses / **12** wins; seed1 has **3 / 12**. Every
material loss involves at least one repaired target. Fully unrepaired pairs
have **0** losses and **7 / 4** wins. A density-coordinate oracle reverses
**4 / 2** losing preferences; these counts identify a promising alignment
problem, not proof of a learned/native improvement.

Iteration95 tests an observable repair preview before writing a model helper.
For all original local-panel queries it walks the existing native scale list
and calls `proposal_legal` until the first feasible target. It never reads the
recorded factor until comparison, and `env.score` raises if invoked. Feasibility,
first scale and sorted complete-unit float32 targets must match all recorded
outcomes. All source positions, hierarchy, caches and counters must remain
unchanged after normal scorer preparation. Fresh cached pressure on32 fixed
states verifies that preview coordinates reproduce archived pressure. Only
unmasked preview pressure can pass the two-seed signal gate; a masked oracle
is reported separately. No native action prefilter, coordinate change, new
formula, fit or evaluation-design run occurs. Preview cost is reported as a
component measurement; actual-model whole-rollout timing stays unstarted.

The full observable-preview producer passes both unmasked training signal
gates: selected-gain increases **0.000016819799020048 /
0.000011647647721982**, conditional-sum increases **0.000018345097833817 /
0.000014407233898914**. It matches all recorded legal factors/API targets
and32 fresh cached-feature states with zero candidate score calls. Independent
auditing is running. Full legality preview takes **291.5001 seconds** across
384 panel states, including source-dependent cost. It cannot yet be treated
as a practical full-catalog runtime input; profile that cost before wider
feature collection or any new fit. No native quality or timing gate is passed.

The observable preview independently passes **1,050** hashes, all **20,459**
legal scales/API targets, all **1,152** selections and gate arithmetic,
**512** repeated first-legal queries and **8** fresh cached-feature states.
Both signal gates remain passed; no candidate scoring or model fitting occurs.
Iteration96 profiles exactly four first-observation training snapshots:
fix_syn10_xl and ibm17 in both seeds,64 queries each. A timed wrapper attributes
cost to the complete hierarchy contract, alongside cProfile function totals.
Source arrays, caches, hierarchy and counters must remain unchanged; callback
bindings restore in finally. Profiling overhead is included, no alternative
contract or model runs, and this remains distinct from full-rollout timing.

The four profiled snapshots spend **97.06–97.74%** of measured preview time
in the unchanged full contract callback. `hierarchy_island_metrics` dominates,
including full stable nearest-neighbor sorts for every macro. The independent
hash/arithmetic audit verifies **1,054** hashes and all cohort/fraction values;
it does not repeat profiling or claim a speedup.

Iteration97 registers an exact frozen-floor island cache, without a geometric
proxy or omitted metric. Stable top-k sets preserve distance ties. Changed
macros, their old neighbors, and any unmoved macro whose neighbor set may
change are recomputed; spread/bbox and per-leaf impurity maxima stay exact.
Topology/size/canvas/reporting changes delegate to the original function.
An isolated `FunctionType` clone retains the original contract code and closure
with only the island-metric global replaced privately; shared globals and
original sources are untouched. New helper/reference tests are under
development. Complete panel first-legal/API equivalence and same-input timing
remain required before a wider feature corpus or fit. This is unrelated to
the production rollback-position cache defect.

All **17** focused cache checks pass, including400 random reference layouts,
low-impurity leaves, stable arrival ties, moved singletons, empty contexts,
reporting/membership fallback and private contract-clone isolation. The full
384-panel run now compares every reached cached metric dictionary with the
original calculation exactly, then checks all first-legal scales/API targets.
Eight fixed first-observation cases separately time identical64-query previews
in opposite orders (ABBA/BAAB); cache setup is reported outside those component
intervals, so this is not whole-rollout cold timing. Cached NumPy array
storage is bounded by120 bytes per hard macro; Python dictionaries/signatures
remainO(N) and are not included in that array-byte count. A companion source
export preserves all218 canonical files, because the bound runner fingerprints
rather than copies them. No source, original contract, metric or threshold
changes, and no model fitting occurs.

The exact cache trial completes and independently passes **1,382** hashes,
all **384** panels / **20,459** legal first-scale/API targets, **20,578**
literal metric dictionaries and **512** additional fresh metric comparisons.
All eight opposite-order component timing cases pass, with cached/full ratios
**0.1261989751–0.8306236827**. All218 source exports and original/cache baseline
arrays remain fixed. Setup lies outside these component intervals, so no
whole-rollout, cold or GPU efficiency claim follows. The cache is retained
only for the next offline feature investigation; no model fit, selected
checkpoint, final-test opening or production change occurs. Before wider
feature collection, every original471-record training lineage must bind to
its physical floor and its original evaluator/repair behavior. Raw component
heuristic pressure must remain unchanged; prospective repair preview belongs
only in the learned head input callback.

Iteration98 inventories all471 immutable training records per seed before a
repair-feature corpus. `legacy_feedback` explicitly stores direct candidate
labels and the requested point as applied, while native local queries may
shrink through repair scales. Common deployment feedback preserves individual
primary outcomes and excludes joint extra-proposal rows; it is not assumed
to share the legacy task. The diagnostic binds legacy physical baseline/API
hashes/proxy, then checks every stored query against the original native law
using the verified cached contract. Candidate scoring raises; original labels,
positions, hierarchy, caches and counters stay unchanged. It reports task/point
changes only, not repaired gains or incorrect original direct-task labels.
Material two-seed differences require fresh task-consistent label validation
before repair-aware fitting, with all original archives preserved.

The initial inventory invocation stops before data loading because the
canonical runtime gives the archived loader a different ROOT and no isolation
manifest. The failure log is preserved. The identical bound script/protocol
now runs with the existing archived `state_pool_python` runtime; no source,
model, data, label or numeric gate changes.

The inventory completes and independently passes **3,030** producer /
**3,033** audit hashes, all **942** source task records and **384** sampled
queries replayed with the original uncached full contract. Per seed: **12**
legacy states / **69,159** queries, with **51,094** local relocations.
**14,391** originally illegal direct queries become feasible after repair
across all12 IBM training floors: **1,614** atscale0.5, **2,317** at0.25,
**4,505** at0.125 and **5,955** atbaseline0. Both original positives requiring
repair and original legal queries becoming infeasible arezero. The overall
471-state mix is12legacy /327episode-trace /132common individual-primary.
The same legacy physical data is reused across seeds; counts do not imply
independent floors. Gains after repair remain unmeasured, so fresh scalar
checks must establish material changes before any full label refresh or fit.
Original direct-task labels remain valid and unchanged.

Iteration99 preregisters **1,522** bounded diagnostic outcomes: up to64 evenly
spaced nonzero repaired queries per legacy training floor/seed, spanning the
complete stored order. Old direct labels for selected rows were illegal.
Native evaluation uses the original repair/scoring law with the exact cached
contract; every trial then passes independent literal float32 scoring,
zero-overlap/fixed/bounds checks and the original uncached full contract.
Primary candidate scores remain<=64 per case; independent API, baseline and
restoration calls are reported separately. Source hierarchy/positions and all
old labels/trajectories stay fixed. At least two training floors per seed must
show positive gains in both native and literal scores before a full label
refresh is considered. These are new diagnostic rewards, not a rewritten
training dataset or model result. Both seeds reuse the same legacy floors,
and no model forward, fitting or final-test opening occurs.

The first bounded-gain runner reaches all57 ibm02 outcomes and passes its
scoring, geometry, original-contract and source-restoration assertions, then
fails JSON serialization on a NumPy boolean. Its bound source/protocol, log
and58 saved baseline/trial arrays remain unchanged. V2 changes metadata paths
and only the JSON boolean boundary; eight focused serialization cases prove
classification values unchanged. Scores, coordinates, selections, quotas and
all gates stay fixed. V2 reruns the complete1,522-query diagnostic in a new
directory; old partial outputs are not spliced into it. No training dataset
or model weights change.

V2 first-floor evidence: IBM02 has **11** newly positive outcomes among57
sampled repairs, maximum native gain **0.00042700594937250536**; IBM03 has
**9 / 64**, maximum **0.00022604315292640287**. All saved trials pass literal
API scalar, full original contract and geometry checks. The complete probe
and independent every-output audit remain pending. These are counterfactual
data findings, not learned-model gains or an independent heldout result.

If the full data gate passes, the smallest next ablation refreshes legacy
supervision to the native task while retaining the current raw asinh inputs,
471 record order, model shape and training schedule. Original labels/queries
and physical floor lineage remain archived; derived copies carry the new task.
Only original S6 parents initialize fitting. Native private and each reused
family must still beat all fresh and stronger prior controls in both seeds.
No repair-feature inference machinery is needed for that label-only test. A
later repair-input ablation, if justified, must keep raw `policy.endpoint`
component heuristics unchanged and apply preview only in the learned-head
pressure callback. No full label refresh, fit or test opening has started.

The common rollout preserves these repair candidates: `selection_geometry_mask`
keeps same-group non-owner local relocations, `usable_queries` leaves their
full legality to native repair, and `combined_refill` preserves usable slots.
Fourteen focused geometry/refill checks pass; the suspected raw-geometry
preemption is ruled out. No selection/operator change is needed. See
`endpoint_legacy_repair_selection_checked.json` for bound source/test hashes.

The read-only legacy-seed identity preflight passes **3,105** hashes and every
observation/query/old-target/raw-feature comparison for **12** physical floors
and **69,159** queries. Both seed copies are identical; future label generation
may share verified physical rewards, without claiming independent floors.
Draft full-refresh and independent-audit runners are unregistered and
unexecuted until the bounded gain probe and its independent audit pass. The
prospective fitting ablation must preserve existing pooled record membership
and sampler order as well as the original raw physical inputs. A pool-target
conflict must be resolved and documented before fitting, not hidden by changing
the sampler or weakening exact target compatibility.

The fixed-pool preflight passes **3,115** hashes and reproduces the original
**384 / 382** pooled memberships, order and state IDs from the **471** source
records per seed. Legacy records have no internal duplicate query rows. Only
**eight** query pairs overlap other records inside the existing groups; all
have compatible native feasibility/applied geometry. Their fresh reward and
complete target equality remain pending. The full label-audit draft now
requires every old group to remain exactly target-compatible with unchanged
membership/order; it does not adaptively regroup states. It is still an
unregistered, unexecuted draft, gated on the bounded-gain independent audit.

The first pool preflight failed before membership checks because it accessed
a nested loader's file list at the reader's top level. Source/protocol/log
are preserved. V2 reads the reader's complete verified hash map instead;
inputs, memberships, comparisons and numeric gates are unchanged. No native
environment, gain score, label or model update occurred in either preflight.

A separate bounded consistency probe now checks all eight fixed-pool overlap
queries selected by the preceding read-only inventory. It compares fresh
native rewards/legality/applied targets with the other record's exact targets
and raw pressure features, alongside separate literal float32 API scores and
the original complete hierarchy contract. Source positions/hierarchy and all
archives remain fixed. This diagnostic cannot replace the ongoing1,522-query
gain gate and writes no training dataset or model weights.

The eight-query overlap check completes with **3,126** verified hashes. All
fresh native/literal scores, original full contracts and geometry checks pass.
There are **zero** exact target conflicts and **zero** raw-feature conflicts:
gain, feasibility, admission and applied coordinates match the other source
record exactly for all eight queries. The label-only trial therefore needs no
changes to those other records. Its full data audit still rechecks exact pool
compatibility while retaining the old memberships/order; original archives
remain immutable. No training dataset, neural forward or fit is produced.
The larger1,522-query gain probe and its independent audit remain pending.

The unregistered full-label audit draft uses a separately constructed exact
cached complete-contract callback on **every** unique float32 API patch.
Every original contract field/limit remains active. Its existing literal API
selection (64 evenly spaced unique patches per floor plus every newly-positive
patch) additionally passes the uncached original callback. Registration must
bind iteration97's independent cache-parity evidence. This changes computation
in an unexecuted draft, not acceptance limits or the active1,522-query probe
and auditor, which retain uncached complete checks on every selected trial.
The draft establishes no inference or whole-rollout speed result.

The separate training-only selected-query inventory reads all66 archived
common rollout files. Per seed, **246 / 5,676** and **272 / 5,715** selected
primary queries are legal local repairs at scale0 with zero gain/admission.
They affect24 training designs per seed. These archives precede full-owner
mode expansion, so their rates are not extrapolated to the newer operator.
The frozen rank1 private traces also contain **44 / 1,436** and **52 / 1,456**
such queries across seven training/private floors per seed. Actual per-step
totals are16,57 or64; the first inventory metadata incorrectly generalized
one small-floor trace to16, and V2 corrects that description without changing
counts. Both inventories perform no scoring, inference, fitting or selection
changes. The first raw-file inventory incorrectly checked clean schema6;
raw trajectories use schema9. That failure is preserved, and its V2 changes
only the header check/output path, retaining the0.005 gate.

The new opt-in `hierarchy_repair_refill.py` previews only selected same-group
non-owner local queries using native first-legal scales and the verified exact
contract cache. It offers a slot to the existing owner/component refill only
when the first legal complete-unit target equals its starting coordinates,
or when no scale is legal. Moving repairs, nonlocals, ownership and swaps
keep the original mask. It adds no proxy score or coordinate decoding; memo
entries are bounded by the configured selected-query budget (64 in the native
protocol). The context restores both imported mask bindings and the original
contract on exceptions. Nine new checks plus14 existing geometry/refill checks
pass. No default rollout/source is edited and no model is selected.

The66-first-floor native preview parity run matches30 complete cases, then
stops on hierarchy pickle-byte identity at seed0 repair_transfer_32_0 after
its geometry comparisons pass. The frozen source, log and partial results are
preserved. A separately bound single-case diagnosis reproduces identical
bytes and fields across original-mask, uncached-reference and both new-mask
phases; the failure is not yet explained. V2 repeats all66 cases with every
original assertion and saves before/after pickles plus structural diagnostics
before raising the same failure if it recurs. No quality A/B may start until
state preservation is established. This branch does not replace or shorten
the ongoing1,522-query legacy gain probe/audit or mix operator changes into
the prospective label-only fitting ablation.

The instrumented V2 parity failure captures225 changed graph macro positions
and eight cluster geometry fields, maximum position difference
**1.7285346984863281e-6**. The resulting graph equals the float32 capture
exactly; ownership/child labels remain unchanged. The first isolated diagnosis
accidentally used the private capture of the same design. Corrected V2 uses
the failing ordinary capture and proves that only the **original mask** changes
the graph; uncached local reference and both new-mask calls preserve every
byte. This is existing ownership-check rollback synchronization of captured
geometry, not a new-mask mutation or a repair of the production score cache.

The paired verifier therefore snapshots hierarchy after the original mask.
Any baseline change must be restricted to macro positions/cluster centroids
and boxes, exactly equal to fresh API graph synchronization. Revisions, roles,
all other fields and canonical edge identity remain fixed. The new mask must
preserve this original-mask post-state byte-for-byte. All66 cases, uncached
native geometry comparisons, counters and score prohibitions remain. V3's
new verifier loop shadowed the query-index array; the failure is preserved.
V4 alpha-renames that loop variable with no operator or gate changes. Native
quality remains unmeasured until full paired parity passes.

V4 completes all **66** selected-query native parity cases and **647** hashes.
Every first-legal complete-unit preview matches the original uncached law;
nonlocals, source positions/counters and the original mask's resulting
hierarchy remain unchanged. It identifies **64 / 67** additional nonmoving
selected queries across first-floor snapshots. The source/operator helper
and its nine tests remain frozen;220 canonical Python files are snapshotted.

The separately registered frozen-policy private A/B uses the same schema9
rank1 checkpoints in both original-mask and repair-refill arms, with a third
streamed candidate arm: **42** native outputs over seven training/private
floors and both seeds. It keeps4 steps, a64-proposal cap,32-source coverage,
original RNG order and every contract/0.005 transfer limit. Exact-score counts
are reported rather than assumed equal. Every candidate materialized/streamed
coordinate, trace and native count must match; fresh original-mask output must
reproduce its historical archive. All42 outputs require separate literal API,
complete revised/original hierarchy, staged transfer and rigid-unit audits.
The private quality screen requires each seed's mean gain to exceed1e-6 versus
its same-weight original operator. Actual ownership retention is diagnostic
and never forced. This training-only screen performs no checkpoint fitting or model selection,
opens no evaluation family, and establishes neither cold latency nor default
integration. It remains separate from the label-only ablation and
the pending1,522-query legacy gain audit.

The frozen-policy repair-refill trial is **rejected**. All **42** outputs pass
the independent literal API, original/revised staged contracts, fixed/bridge/
confidence/path/bundle/rigidity/ancestry protections and **776** hashes, with
maximum scalar difference **zero**. Candidate materialized/streamed positions,
complete traces and native counts match exactly. Fresh baselines reproduce
the historical archive exactly. Both means are unchanged at
**1.3448817982774361 / 1.3316427595821312**: gains **0 / 0** fail both>1e-6
private gates. Candidate exact scores rise **1,357→1,381** and **1,389→1,425**.
All **14** baseline/candidate final placements are bitwise identical. Actual
ownership retentions remain **2 / 0**, diagnostic rather than a forced gate.
No later validation or cold-latency work starts; original S6 parents and the
original operator remain selected. The helper is an archived opt-in research
control, excluded from the prospective label-only fit. This rejects this
same-policy refill hypothesis; it neither proves the slot loss important to
heldout quality nor establishes that every alternative refill would be inert.
See `endpoint_repair_refill_pair_checked.json` and
`endpoint_repair_refill_result.json`.

Five scorer-free native interface checks now cover direct/shrunk/baseline
relocations and both directions of a rigid complete-unit swap. They catch and
correct an assertion in the unregistered label producer: the inventory's
`native_applied_mean` always names the source unit's **physical destination**,
while native feedback's `applied` point for a **swap** names the source's
**starting center**. Swap imitation is excluded by the existing trainer. The
producer now verifies both fields separately; relocations still compare them
directly. The independent audit draft already follows native swap reporting.
The producer draft is preserved as a bound input to this completed field
check; further edits require a new version. This changes no stored labels,
query points, model/data schema or inference code and does not launch the full
refresh before the1,522-query independent data gate.

The fixed1,522-trial gain work is now pipelined by seed to reduce serial CPU
waiting without reducing verification. The original V2 continues through all
twelve seed0 cases; a separate source-bound worker runs seed1 using the
**identical per-case body**, query order,64 cap, literal scoring and uncached
complete contracts. The first121 counterfactuals across two tasks reproduce
all API arrays/baselines exactly and gains/flags/repair under the original
checks. The old process may stop only after complete seed0 transactions and
this overlap proof; any redundant old seed1 work is discarded and reported.
The original partial global run is never described as a completed certificate.

Four fixed disjoint independent-audit cohorts contain **633 + 128 + 377 +
384 = 1,522** trials, covering every original24 cases. The first633 completed
seed0 trials are already under audit while native work continues. A scoped
adapter changes only metadata/count selection around the original independent
per-case body; every float32 geometry/fixed/bounds/complete-contract and fresh
literal scalar check remains active. Partial certificates explicitly cannot
gate label refresh. A final full aggregate must verify all four scopes and
recompute both original material data gates before any refresh or fitting.
The producer draft bound to the five field checks must remain unchanged; any
future switch to the new full-gate artifact uses a new source version. This
launch orchestration makes no model, GPU or whole-rollout speed claim.

The full aggregate publisher is registered separately and has a verified
fail-closed precondition: a missing scoped certificate publishes neither the
full gate nor combined native export. It requires all four disjoint scopes,
**24** original cases / **1,522** unique queries, unchanged per-case quotas,
all original selection/contract/scalar checks, every source hash and identical
physical outputs across seed copies. It recomputes both original multi-design
positive-data gates, and binds the combined rows/cases/summary checksums into
the final proof. V2 adds those derived-output hashes; the unlaunched V1 is
preserved. The full publisher remains unexecuted beyond its negative test
until all scoped audits finish. This is not a complete native-data certificate
or authorization to start fitting early.

The first completed scoped certificate is
`endpoint_legacy_native_gain_seed1_first6_checked.json`: **377** counterfactuals
across the first six seed1 training floors pass original literal float32 API,
complete-contract, fixed, bounds and overlap checks. All **3,507** input hashes
were independently rechecked after completion. There are **58** newly positive
repaired outcomes across all six floors, with maximum gain
**0.0008502874427598339** and maximum scalar disagreement
**4.440892098500626e-16**. These are diagnostic training-data rewards on repeated
physical floors, not learned-policy gains or independent held-out evidence.
The scoped certificate explicitly sets the full-label-refresh gate to false.
The other three scopes and full aggregate remain pending; no fitting or model
selection follows this partial result.

To use idle audit capacity, the remaining two fixed groups have a preregistered
case-level pipeline in `endpoint_legacy_native_gain_case_plan.json`. The
seed0-last2 group splits into IBM16/17; seed1-last6 splits into
IBM11/12/13/15/16/17. These are the same **512** queries, selected in the same
order and audited with the existing unchanged per-case body. The case exporter
differs only in its plan filename; an actual incomplete-case attempt fails
before creating any export or audit descriptor. The original four-group plan
and aggregate publisher remain immutable.

`legacy_native_gain_compose_cases_execution.txt` requires every independently
checked case, exact ordered equality to the full original group export, all
bound input hashes, original complete-check flags, query counts and scalar
maxima before publishing a group certificate. It records that the outer audit
was composed from original-body case audits rather than executed twice. The
`endpoint_legacy_native_gain_composition_selfcheck_checked.json` fixture suite
passes complete composition and rejects eight missing/altered metadata cases
without publishing a certificate. These fixtures are synthetic metadata, not
placement or model results. At most three auditors overlap two collectors,
with available-memory/pressure checks before launch. All **1,522** independent
counterfactual checks and all four group certificates remain required; no
fitting or model/GPU/whole-rollout speed claim follows this orchestration.

On December2 the tool-runtime interruption is followed by authoritative
exit143 results for all five live workers and missing worker PIDs. This is a
confirmed termination, not an observation timeout. All **3,578** unique frozen
input hashes still match. The original native runs remain partial: seed0 has
eleven complete cases/697 committed rows plus45 uncommitted arrays, and seed1
has nine complete cases/569 rows plus59 uncommitted arrays. Their original
logs and outputs stay immutable. The two completed certificates preserve
**441** independently audited queries; partial audit logs do not become
completed certificates.

The first10, seed0/IBM16 and seed1/IBM12 audits replay their unchanged source
and protocols into separate recovery logs. The new
`legacy_native_gain_probe_recovery_execution.txt` runs only seed0/IBM17 and
seed1/IBM15/16/17: the original **256** evenly selected queries with identical
per-query API, legality, full-contract and scalar assertions. It adds an
atomic checked-row JSON record after those checks, binding the protocol,
execution and position hashes. An exact source-body comparison and synthetic
row/hash/rename roundtrip pass. These records are diagnostic checkpoints, not
fitting labels. Before composing mixed original/replayed case outputs, register
explicit recovery group and aggregate lineage; preserve all **24** cases and
**1,522** independent audit checks. The full data gate remains pending and
no label refresh, fitting, model selection or production change follows.

Recovery lineage is now registered in
`endpoint_legacy_native_gain_parallel_recovery_plan.json` and
`endpoint_legacy_native_gain_case_recovery_plan.json`. Their original **24**
case keys, order, per-case caps and **1,522** query total are unchanged. The
first10/first6 native groups retain their existing sources. The last2/last6
groups explicitly name each preserved or replayed native case producer;
`legacy_native_gain_merge_recovery_cases_execution.txt` assembles only complete
case transactions, checks row/score flags and all bound hashes, and copies
byte-identical baselines. It performs no new scoring and cannot substitute
for independent API audits. Seven synthetic metadata fixtures pass, including
six failures before output creation. An actual attempt with the uncommitted
recovery case also fails without creating its group directory.

Plan-only exporter copies and the versioned recovery composition publisher
retain the existing per-case audit body and exact ordered row/case equality.
Its nine metadata fixtures pass. The recovery full aggregate retains every
original query/geometry/contract/scalar check, requires all four parent scope
certificates and fails closed on the still-missing first10 certificate. All
earlier sources/protocols/outputs remain immutable; interrupted audit logs are
not promoted into certificates. These are orchestration checks, with positive
native assembly/composition and the complete data gate still unverified.

The first complete recovery transaction is seed1/IBM15. Its frozen **64**-query
case export passes `endpoint_legacy_native_gain_recovery_ibm15_equivalence_checked.json`:
baseline and every API array are byte-identical to the preserved seed0 floor;
query/point/repair/legal/improved flags and both native/literal reward fields
match exactly, with maximum old-versus-recovered reward difference **0**. The
seed copies are the previously verified identical physical training floor,
not independent new data. The case remains queued for its full independent
API/contract audit; this parity result neither opens fitting nor selects a
model, and the original24-case/1,522-query gate remains pending.

The unchanged-protocol IBM12 audit replay completes after recovery:
`endpoint_legacy_native_gain_seed1_last6_ibm12_checked.json` passes **64**
independent original API/complete-contract checks and all **3,189** bound input
hashes, reverified after completion. It finds **3** newly positive repaired
queries, with maximum scalar disagreement **4.440892098500626e-16**. Together
with the first6 and IBM11 certificates this covers **505 / 1,522** queries;
the original full data gate remains pending. The freed slot starts the queued
IBM13 audit. These are training-data checks, not learned quality or held-out
evidence; no fitting, checkpoint selection or production change follows.

The subsequent IBM13 case audit completes all **64** independent checks and
all **3,189** bound file hashes, reverified after completion. Its certificate,
`endpoint_legacy_native_gain_seed1_last6_ibm13_checked.json`, records **10** newly
positive repaired moves and maximum scalar disagreement **4.440892098500626e-16**.
Completed certificates now cover **569 / 1,522** queries. The freed audit slot
starts the frozen IBM15 case; the full data gate remains closed, with no fitting,
checkpoint selection, production change or opened final tests.

The seed-0 IBM16 case audit then completes all **64** independent checks and
all **3,186** bound file hashes, reverified after completion. Its certificate,
`endpoint_legacy_native_gain_seed0_last2_ibm16_checked.json`, records **11** newly
positive repaired moves and maximum scalar disagreement **4.440892098500626e-16**.
Completed certificates cover **633 / 1,522** queries. The native IBM17 case
remains required before composing this parent scope; no full label gate opens.

The recovered seed-1 IBM15 case passes all **64** independent checks and all
**3,199** bound file hashes, reverified after completion. Its certificate,
`endpoint_legacy_native_gain_seed1_last6_ibm15_checked.json`, records **8** newly
positive repaired moves and maximum scalar disagreement **4.440892098500626e-16**.
Completed certificates cover **697 / 1,522** queries. This repeats an existing
physical training floor; it adds no independent held-out evidence. The remaining
case audits and first10 certificate are mandatory before the full data gate;
there is no fitting, new checkpoint selection or production promotion.

The recovered seed-1 IBM16 producer also commits its complete **64-query** case.
Its frozen export binds **3,194** file hashes and registers
`endpoint_legacy_native_gain_seed1_last6_ibm16_audit_protocol.json`; the unchanged
independent auditor starts after the resource check passes. This case certificate,
the two IBM17 recovery cases and the first10 certificate remain pending; certified
coverage stays **697 / 1,522**, and the full label gate remains closed.

Seed-0 IBM17 recovery completes all **64** native queries and its unchanged
independent child audit starts after the resource check passes. The registered
recovery merger successfully assembles the complete **128-query** seed0_last2
parent from old IBM16 and recovered IBM17 transactions. Its frozen full-cohort
export matches the ordered child rows/cases and byte-identical original baselines;
all **3,251** recorded file hashes are reverified. This proves the native metadata
assembly path on real inputs. Independent IBM17 auditing and parent-certificate
composition remain pending. The native summary's positive-data flag describes
its scoped material-gain test; only the complete 1,522-query independent aggregate
may open the full label-refresh gate. No fitting or selection follows from this
assembly; certified coverage remains **697 / 1,522**.

The unchanged first10 audit replay completes all **633** independent API and
complete-contract checks across ten existing seed-0 training floors. Its
certificate, `endpoint_legacy_native_gain_seed0_first10_checked.json`, passes
all **3,763** bound file hashes, reverified after completion. It records **89**
newly positive repaired moves across all ten floors, with maximum scalar
disagreement **4.440892098500626e-16**. Certified coverage is now **1,330 / 1,522**
queries across 21 cases; the remaining three 64-query case certificates are
mandatory. These repeat the existing paired physical training floors and add
no independent held-out model evidence. The scoped certificate explicitly
does not qualify for full label refresh; original parents stay selected, new
final tests remain sealed, and no fitting or production promotion follows.

The recovered seed-1 IBM16 independent audit completes all **64** checks and
all **3,199** bound file hashes, reverified after completion. Its certificate,
`endpoint_legacy_native_gain_seed1_last6_ibm16_checked.json`, records **11** newly
positive repaired moves and maximum scalar disagreement **4.440892098500626e-16**.
Certified coverage is now **1,394 / 1,522** queries across 22 cases. The remaining
two 64-query IBM17 certificates are mandatory: the seed-0 audit is live, while
seed-1 collection must finish before its independent audit starts. This repeats
an existing physical training floor, with no new held-out model evidence. The
full label gate remains closed; no fitting, checkpoint selection or production
promotion follows from this scoped result.

The final native collector exits successfully after committing all three
seed-1 recovery cases (**192 queries**). Combined with the preserved complete
transactions and seed-0 recovery, all **24** planned native cases and **1,522**
unique queries now have frozen full-scope exports. The last seed-1 IBM17 child
export is frozen and its unchanged independent auditor starts after the resource
check passes. The registered recovery merger and cohort exporter also complete
the six-case **384-query** seed1_last6 native parent. Its ordered rows/cases equal
the six child exports, all six baselines match original source bytes, and all
**3,512** recorded file hashes reverify. The two real native parent assembly paths
are now verified; independent child proofs, parent-certificate composition and
the full aggregate remain mandatory. Both IBM17 independent audits are live.
Certified coverage stays **1,394 / 1,522**; native scoped positive-data flags do
not open the complete independent label gate. No fitting or selection follows.

The seed-0 IBM17 child audit passes all **64** independent checks and all **3,199**
bound file hashes, reverified after completion. Its certificate records **5**
newly positive repaired moves and maximum scalar disagreement
**2.220446049250313e-16**. The registered recovery compositor then publishes the
complete **128-query**, two-case seed0_last2 certificate from the original IBM16
and IBM17 child certificates. All **3,285** bound hashes and both child references
reverify; maximum scalar disagreement is **4.440892098500626e-16**. The original
per-case audit body is unchanged, and no separate outer audit is claimed.
This verifies the composition path on real inputs. Certified query coverage is
**1,458 / 1,522** across 23 cases; composing the parent adds no extra queries.
Only the final seed-1 IBM17 independent child certificate remains. Its complete
384-query parent composition and the full 1,522-query aggregate remain mandatory
before label refresh. Original parents stay selected, final tests remain sealed,
and no fitting or production promotion follows from this scoped result.

The final seed-1 IBM17 independent child audit passes all **64** checks and all
**3,199** bound hashes, finding **5** newly positive repaired moves. Its 384-query
six-case parent certificate composes the six original per-case audits, and all
**3,571** hashes and child references reverify. The complete recovery aggregate
then passes all **24 cases / 1,522 independent queries**, all **4,764** bound
source/output hashes, original case order and quotas, and byte-identical paired
physical outputs. Maximum scalar disagreement is **4.440892098500626e-16**.
Each seed has **105** newly positive repaired moves across the same twelve
physical training floors. This is the complete bounded data-admission gate;
it adds no independent held-out model evidence or rollout-speed evidence.

The original label-refresh drafts remain immutable. Their registered execution
versions change only the producer's gate to
`endpoint_legacy_native_gain_parallel_checked.json` and the auditor's bounded
rows to `endpoint_legacy_native_gain_parallel/rows.json`. Reverse substitution
restores identical bytes and AST; both versions compile under Python **3.10.20**
and all **4,778** registered inputs verify. The point-field proof's five actual
native-interface checks remain applicable. The frozen protocol is
`endpoint_legacy_native_labels_protocol.json`; its prospective independent audit
is `endpoint_legacy_native_labels_audit_protocol.json`.

The full native-label producer is running over **69,159** physical queries and
writes **24** derived seed records. It preserves original archives, raw query and
pressure inputs, all **471** observations per seed, unchanged other **459** records
and fixed **384/382** pool memberships/order/state IDs. Individual exact labels
stay separate from joint winner credit. The unchanged audit replays every label
and first-legal geometry, checks every unique legal patch with independent fresh
scoring and complete cached contracts, and uses literal API plus original
uncached contracts for 64 evenly spaced patches per floor and every new positive.
It must also match all 1,522 bounded references and exact pool compatibility.
Only its complete passing proof may admit label-only asinh/K16/rank1 fitting
from original schema-6 parents. Numeric contracts, the 0.005 ownership gate,
strong-prior/two-seed native gates and sealed final tests remain fixed. No fitting,
checkpoint selection or production promotion follows from the bounded gate.

The full producer completes all **69,159** physical query labels across twelve
floors and writes the **24** derived seed records plus twelve sparse patch
payloads. All **4,779** original input hashes reverify, and all **38** expected
output files are hashed in `endpoint_legacy_native_labels_producer_manifest.json`.
Its producer statistics are: 49,130 old / 63,521 native legal rows, 5,079 old /
6,032 native positive rows, **953** newly positive rows, **0** lost positives,
60,410 unique legal sparse patches and 57,564 native candidate scores. These
remain producer counts pending the registered independent audit; they are not
model-quality or generalization results.

The prospective independent audit starts in a fresh pinned process. It must
replay all first-legal geometry and target fields, independently fresh-score all
60,410 unique legal patches with geometry and complete cached contracts, verify
the registered literal/original-contract subset including every new positive,
compare all 1,522 bounded references and reproduce exact fixed-pool compatibility.
Its final source/output hashes must also match the immutable producer manifest.
Fitting remains blocked until the complete dataset proof passes; original
parents, numeric gates, raw inputs and sealed final tests remain protected.

## Disjoint-hierarchy encoder experiment

Current implementation: only the graph transformer is supported. GNN, MLP and
standalone heuristic comparison arms and `--encoder` are removed. Historical
comparisons below retain their original results. Shared `hierarchy_gnn.py`,
`run_hierarchy_gnn.py` and `HIER_GNN_*` names remain for data/caller compatibility.
Transformer parameter names, initialization order and checkpoint metadata remain
compatible. A mixed historical checkpoint can supply its transformer weights;
new fits save only those weights. Missing transformer weights are rejected.

This user-requested research prototype tests learned ranking for relocations,
small shifts, and swaps **within** an existing hierarchy group. Existing
region margins define the available relocation space. The model does not
infer hierarchy ownership or move macros between groups.

`src/placer/learning/hierarchy_data.py` contains the shared proposal builder, batch
data and pooling helper. `hierarchy_transformer.py` supplies the transformer
encoder and move head; `run_hierarchy_gnn.py` collects exact labels, fits the
transformer and performs held-out replay. Production imports none of these modules.
Settings are the `HIER_GNN_*` and `HIER_TRANSFORMER_*` source constants in
`src/utils/constants.py`; no dependency or environment override is added.

## Representation and inference

Every floor macro appears exactly once. Known ownership and child membership
define the components. Unowned macros receive individual context-only
components; they are never assigned invented ownership. Fixed macros and
bridge softs remain in the input as context.

The canonical location graph supplies cached weighted macro adjacency.
Message edges retain only endpoints in the same leaf/child component, without
mutating the source graph or copying its hierarchy-edge lists. Macro order can
remain unchanged: the graph-membership tensor identifies the disjoint blocks.
This independently applies the standard disjoint batching pattern
([reference 32](REFERENCES.md)).

The 16 node features contain normalized position and size, hard/fixed/bridge
flags, hierarchy confidence, baseline heat, four region-boundary distances,
and external-neighbor weight and centroid displacement. These boundary
summaries are proposal-time context, with no cross-component messages.
They use the location graph's bounded-fanout adjacency; full physical-net
effects remain authoritative in exact labels and acceptance gates.

The transformer encodes all components in batched attention blocks. Indexed
reductions ([reference 34](REFERENCES.md)) pool the affected nodes together with
their proposed displacements, normalized targets and target heat. The final move
head also sees the component summary, operation type, proposal heuristic and
move size. The removed GNN used weighted neighbor means; its results below are
historical.

## Graph-transformer variant

The supported encoder uses two width-32, two-head attention blocks and the
existing move head. Pre-normalized
attention and feed-forward residuals use no dropout. Every macro can attend
to every other macro in its existing leaf/child component, including macros
beyond the two-hop GNN neighborhood. Attention never changes physical edges,
ownership, regions, or legal move eligibility.

Each head learns biases for graph distance, signed and absolute normalized x/y
displacements, and log-transformed direct cached-edge weight. Absolute distances
allow query-dependent proximity preferences; a linear signed offset alone loses
its query-position term in softmax. This independently adapts the
structural-bias idea in [reference 35](REFERENCES.md). It does not reproduce the
paper's degree encoding or averaging of edge features along shortest paths.
Distances follow the cached message-edge orientation: receivers attend to
source keys. That orientation is not asserted to represent timing or driver/load
direction. Unreachable pairs have bucket zero, self pairs bucket one, distances
one through eight have separate buckets, and longer paths use logarithmic
buckets capped at index 19. Cross-component paths are never introduced.

Power-of-two size classes batch several independent components together. Each
chunk bounds its padded `batch * length^2` to 2,000,000 pairs; a single component
above that limit raises instead of being truncated. Attention uses the installed
PyTorch scaled dot-product primitive ([reference 36](REFERENCES.md)) with padding
keys masked. Padding queries are discarded, avoiding fully masked softmax rows.
No whole-floor attention matrix is allocated. This preserves batching across
hierarchies; separate size classes require separate internal kernel calls.

The topology layout is prepared once per model/input batch. A CPU Numba BFS
computes exact integer distances from compressed adjacency; independent min-plus
reference checks cover the compiled kernel. The cache assumes immutable group
and edge tensors; callers must construct a new batch when topology changes.
Relative geometry is read from the current input features on each forward.
Preparation time is reported separately from warm inference, alongside peak
tracked CUDA allocation. No external attention package or dataset-schema change
is needed; original tensor batches and labels remain untouched.

The first comparison kept the same binary loss, split, epochs, seed, candidate
pool, and exact allowance. It isolates an encoder variant rather than changing
the training target to gain ranking at the same time. Parameter counts are not
matched. It adds no coordinated chain-move generator or cross-hierarchy attention.

## Candidates and gates

The collector calls the existing `_leaf_units` policy. It freezes fixed and
bridge macros, ambiguous soft bundles, and unowned macros. Eligible complete
explicit path bundles translate together. Retained child partitions stay
separate. The collector requests `min_units=1` so single-unit partitions can
relocate too; existing tile and soft-refinement callers retain their two-unit
default.

For each eligible unit, relocation proposals include four one-grid-cell shifts
and the two coldest permissible grid centers. Targets come from the saved
hard/soft region boxes intersected with canvas bounds, including existing
margin beyond the occupied group footprint. Rigid-unit feasibility uses every
member's box. Swaps exchange unit centroids with up to four nearest same-group
units; both sides must fit their own saved regions. Every eligible source is
visited in stable order. Float32 targets are checked after conversion, and
duplicate or unchanged proposals are removed.

Feature tensors are frozen **before** exact labels are computed. Every labeled
candidate is checked against fixed coordinates, hard overlap, bounds, and the
complete saved active/child/parent and island contracts. The collector uses a
fresh position-cache transaction for each full score and restores its baseline
in `finally`; the shared production rollback-cache defect remains open.
No contract limit changes.

Each candidate is tested independently against the same clamped float32
snapshot, promoted to float64 for scoring. Candidates are not applied together:
even disjoint hierarchy moves can interact through global routing and density.
A future placement integration must exact-check commits sequentially and
recompute features after each retained change.

## Running the experiment

Use the existing configured evaluator/DREAMPlace environment from `SETUP.md`.
Capture a small multi-design set first, then collect the independent exact
labels. Each output directory must be new.

```bash
rtk uv run python test/diagnostic/run_dreamplace_cuda_comparison.py \
    --gpu 0 --normal --capture-final \
    --out ml_data/hierarchy_gnn/captures ibm02 ibm08 ibm10 ibm12 ibm15 ibm18

rtk uv run python test/diagnostic/run_hierarchy_gnn.py collect \
    --inputs ml_data/hierarchy_gnn/captures --out ml_data/hierarchy_gnn/labels

rtk uv run python test/diagnostic/run_hierarchy_gnn.py train \
    --inputs ml_data/hierarchy_gnn/labels --out ml_data/hierarchy_gnn/model \
    --held-out ibm08 ibm15 --device cuda:0

rtk uv run --with pytest python -m pytest test/verification/test_hierarchy_gnn.py -q
```

For a full IBM comparison, capture all 17 production outputs, then run the
four-fold replay. Every design is held out exactly once; fitting and class
weights use only the other designs. The final returned `.npy` coordinates,
rather than the earlier pre-tile positions inside the capture, are the common
baseline for this comparison. Captured ownership, region margins, and immutable
contract limits remain authoritative.

```bash
rtk uv run python test/diagnostic/run_dreamplace_cuda_comparison.py \
    --gpu 0 --normal --capture-final \
    --out ml_data/hierarchy_gnn/20261126/baseline ibm

rtk uv run python test/diagnostic/run_hierarchy_gnn.py full \
    --inputs ml_data/hierarchy_gnn/20261126/baseline \
    --out ml_data/hierarchy_gnn/fresh_full_replay --device cuda:0
```

`full_results.json` reports paired mean proxy, improved-design counts, and
legality/contract results for the held-out transformer. It can retain at most one exact-improving move from its 16-score prefix on each
snapshot. The replay rebuilds and checks the feature tensors, verifies capture
and final-placement hashes, then independently checks the winning coordinates
with a fresh scalar evaluator whose cost methods are unpatched. On this
scoring-only PLC, pin-index membership lists become sets; ordered pin APIs
must not be used afterward. This lookup optimization exactly reproduces the
ordinary native IBM01 and IBM17 scores. Failed fresh improvement keeps the
baseline. Saved arrays are under the corresponding model directory.
API legality checks retain float32 precision; scoring and contract math use
the identical coordinate values promoted to float64. Promoting the tensor
before the API bounds check can incorrectly reject a valid boundary center,
as the IBM02 replay exposed. The focused precision regression covers this.
Paired scores use identical float32 coordinates promoted to float64; the
ordinary evaluator scores from the production sweep remain in the baseline's
`results.json`. This is an offline single-move replay after a complete production
run, and does not establish a closed-loop GNN placer or an end-to-end speedup.

Reuse existing final-output labels without recollecting proposals:

```bash
rtk uv run python test/diagnostic/run_hierarchy_gnn.py replay \
    --inputs ml_data/hierarchy_gnn/20261126/baseline \
    --labels ml_data/hierarchy_gnn/20261126/full_replay_parallel/labels \
    --out ml_data/hierarchy_transformer/fresh_replay --device cuda:0
```

`replay` uses the ordinary four-fold fitting and fresh scalar validation path.
It records hashes of the reused `.pt` files and checks capture/final-coordinate
hashes and bitwise feature reconstruction before committing outputs. Source
hashes from the original label collection remain in the datasets; new model
sources and settings are recorded separately. Each new checkpoint contains
only a `transformer` state. Archived checkpoints remain unchanged.

Capture files named `*_final.pkl` come from the existing density-relief capture
hook, before final tile search. Collection reads these local pickle captures;
training reads tensor-only `.pt` datasets with `weights_only=True` and can run
without the external evaluator.

The split holds out complete benchmark names. No row from those benchmarks is
used for fitting or class weighting. Training needs both improving and
non-improving eligible exact labels, and fails clearly when they are absent.
Class-weighted binary loss predicts whether exact gain exceeds `0.000001`.
Training also supports gain-weighted pairwise ranking, independently adapted
from [reference 41](REFERENCES.md). For eligible training candidates, retained
gain is the exact gain when greater than 1e-6 and zero otherwise. The 16 largest
retained gains act as anchors, each compared with every eligible candidate.
Only a strictly larger anchor gain contributes: its positive gain difference
weights `softplus(other_score - anchor_score)`. The weighted sum is normalized
by the total gain difference; equal or entirely non-improving labels contribute
zero ranking loss. Binary loss remains as calibration for improvement versus
no improvement. `HIER_GNN_RANK_WEIGHT` and `HIER_GNN_RANK_ANCHORS=16` control
this offline objective. The default weight remains **0.0** after the matched
five-design trial below; experiments assign weight **1.0** to enable ranking.
The anchor count bounds training pairs and does not truncate proposal sources
or change the separate exact-score allowance. The transformer uses this
objective. No held-out gain enters fitting or anchor selection.

`train --warm-start path/to/models.pt` fine-tunes existing encoder weights with
a fresh Adam optimizer. Feature dimensions and transformer geometry metadata
must match; every historical training name remains excluded from held-outs.
The output preserves cumulative training names, the parent checkpoint hash,
and an inherited scalar stop logit when present. Torch training requests strict
deterministic algorithms, highest float32 matmul precision, and a fixed cuBLAS
workspace. This does not establish cross-platform or full-run repeatability.
Source/capture hashes accompany the labels; model output records the training
designs and source hashes.

`results.json` reports the transformer on the unchanged candidate pools. At a fixed allowance of 16 eligible exact scores per snapshot it reports
improvement recall, the best available single-move gain, and regret against the
full-pool oracle. Failed gates consume no exact-score quota. CUDA timing uses
synchronization; the median forward timing excludes packing, transfer, gates,
and exact scoring. Proposal and feature construction time is recorded
separately. These timings are not end-to-end placement speedups.

Before any production proposal, require held-out gains over the frozen controls,
then paired closed-loop tests on more than one design, independent scalar
validation, complete contracts, and an ordinary-guard sweep. The old ranker's
held-out losses and feature-leakage failure are recorded in `PROGRESS.md` and
remain relevant controls.

## Initial GNN evidence and limits

Thirteen focused tests pass on CPU and CUDA, including batched-versus-separate
predictions and gradients, component isolation, rigid bundle movement,
margin-based targets, shared eligibility including single-unit partitions,
empty graphs, quota replay, training split/artifact handling on both CPU and
CUDA, final-output snapshot selection, full-fold coverage, API-coordinate
precision, and synthetic learnability.
The synthetic target tests training
mechanics and is not a placement-quality measurement.

Testing began on 2026-11-26. The focused checks pass **13/13 in 12.31 seconds**.
The evaluator is initialized at its pinned revision for the requested full run.
A first-configuration CUDA-header discovery defect is fixed in the tracked
bootstrap command; the pinned DREAMPlace native build and production preflight
now pass, including BB and density/HPWL/boundary native imports. The
[test record](../ml_data/hierarchy_gnn/20261126/testing_status.json) and adjacent
logs retain setup and verification evidence. The complete 17-design normal-guard
CPU production sweep scores **1.2059280983** mean proxy, with **17/17 valid**,
zero overlaps, and every final hierarchy audit passing. Placer API time is
**2,638.77 seconds**; harness wall time including scalar evaluation is
**3,902.91 seconds**. These timings are not a paired performance comparison.
The four-fold held-out comparison is complete on those final returned outputs:

| Method | Mean exact proxy | Improved designs | Legal, contract and scalar verified |
| --- | ---: | ---: | ---: |
| Production baseline | 1.2059280983 | — | 17/17 |
| GNN | 1.2057253429 | 15/17 | 17/17 |
| MLP without message passing | 1.2056490281 | 15/17 | 17/17 |
| Field/connectivity heuristic | 1.2056736201 | 12/17 | 17/17 |

All 51 replay outputs have zero hard overlaps and zero regressions. Fresh native
baseline scores match all 17 ordinary production evaluator scores within 1e-12.
The GNN reduces mean proxy by 0.0002027553 (0.01681%), but the MLP and heuristic
both achieve lower means in this replay. This result does not justify a
production GNN integration.

Collection visits 94,047 proposals; 65,794 pass the gates and 7,648 improve
proxy by more than 1e-6. Remaining designs were collected in four independent
processes after preserving the serial IBM10 checkpoint. Source, capture, and
final-coordinate hashes match before combining labels; normal fitting and
scalar verification then run unchanged. All eight fitted model states have
finite weights, disjoint training/holdout sets, and complete holdout coverage.
The [full record](../ml_data/hierarchy_gnn/20261126/results.md) includes every
design's scores, checkpoints, logs, and collection provenance; the completed
replay is under `ml_data/hierarchy_gnn/20261126/full_replay_parallel/`.

Median warm CUDA forward time across the 17 floors is 2.219 ms for the GNN and
1.279 ms for the MLP, each including every hierarchy component. Proposal and
feature construction has a 4.268-second median. These measurements exclude
other stages and do not establish an end-to-end or batched-versus-serial speedup.
Iterative GNN placement, NG45, and synthetic placement-quality sweeps remain
untested. All model artifacts remain offline.

## Transformer validation

All **35 combined checks pass in 9.17 seconds**: 26 encoder checks and nine
telemetry checks. The encoder checks run on CPU/CUDA and cover batched
versus separate predictions and gradients, padding and pair quotas, node
permutation, context isolation, empty inputs, legacy tensor preservation,
checkpoint/split handling, label reuse, influence beyond two graph hops, and
query-dependent geometry proximity.
The compiled integer BFS matches an independent min-plus reference on directed
and disconnected graphs. Synthetic learning checks exercise mechanics only.
The production source guard
allows central offline constant declarations while forbidding production
consumer reads and encoder imports throughout `src/`.

A pre-correction two-epoch smoke trains on IBM10/17 and holds out IBM01, including
the largest captured component (1,140 macros) in backward passes. Graph layout
preparation takes 0.636 seconds for those three designs; peak tracked CUDA
allocation is 153.5 MiB. These are signed-only geometry smoke measurements;
the final corrected geometry measurements are below. The earlier pure-Python
BFS smoke is retained separately; neither is an end-to-end speed comparison.

The four-fold, 80-epoch, seed-zero comparison reuses the 17 original datasets
without modifying their bytes. Label hashes and source fingerprints are in
`ml_data/hierarchy_transformer/20261126/run_manifest.json`. An initial run under
`replay/` was stopped before inspecting proxy results: its purely linear signed
geometry bias could not express query-dependent proximity. The corrected
comparison adds absolute displacements and uses `replay_geometry/`.

The completed corrected comparison scores:

| Method | Mean exact proxy | Improved designs | Legal, contract and scalar verified |
| --- | ---: | ---: | ---: |
| Production baseline | 1.2059280983 | — | 17/17 |
| GNN | 1.2056528278 | 14/17 | 17/17 |
| MLP | 1.2057108238 | 16/17 | 17/17 |
| Graph transformer | 1.2056849108 | 16/17 | 17/17 |
| Field/connectivity heuristic | 1.2056736201 | 12/17 | 17/17 |

All **68 outputs** pass fresh scalar scoring, legality, and complete hierarchy
contracts, with zero overlaps and regressions. Every fresh native baseline
matches its original ordinary evaluator score within 1e-12. All 12 fitted
model states have finite weights, and every method holds out all 17 designs
exactly once. Source hashes and all 17 original dataset files remain unchanged.
The transformer reduces mean proxy by 0.0002431875 (0.02017%), but does not
beat the fixed heuristic mean. No learned model is promoted.

The GNN/MLP controls retrain to different results from the initial experiment:
GNN 1.2057253429 to 1.2056528278, MLP 1.2056490281 to 1.2057108238. Each preserves
coordinates on 10/17 designs; the heuristic preserves all 17 exactly. Dataset
bytes, splits, epoch count, seed zero, encoder code, and Torch version match.
An import probe finds no precision-flag change; strict deterministic GPU
training is not requested, and the variation's cause has not been isolated.
Learned-model ordering from this single training realization is exploratory.

Median warm whole-floor forward times are **1.957 ms GNN**, **1.302 ms MLP**,
and **27.159 ms transformer**. Transformer preparation across all 17 graphs
has a **1.708-second** median over the folds. Peak tracked CUDA allocation
is **245.04 MiB**. The transformer has 21,253 parameters versus 8,161 GNN and
4,001 MLP; capacity is not matched. These are separate stage measurements,
not end-to-end speed claims.

The [full transformer record](../ml_data/hierarchy_transformer/20261126/results.md)
contains per-design proxy scores, model states, hashes, numerical-setup checks,
and logs. This supervised comparison has not tested multiple seeds, strict
deterministic training, matched capacity, sequential moves, NG45, or synthetic
placement quality. Beyond-two-hop influence is verified structurally; a
chain-specific proxy advantage is not established.

The separate [reinforcement fine-tuning experiment](#reinforcement-fine-tuning-of-the-hierarchy-graph-transformer)
extends this encoder with new placement interactions, exact-proxy rewards,
and sequential legal moves. It uses its own held-out rollout comparison;
its four-decision budget differs from this 16-score, single-move replay.

## Matched training update (2026-11-26)

The requested update starts from the latest 46-episode RL encoder and preserves
its learned stop scalar. Two branches each receive 40 additional supervised
epochs on the same 12 fold-zero training snapshots: binary calibration alone,
or binary calibration plus gain-ranking weight one. Both use strict deterministic
Torch training, fresh Adam, the same candidate tensors, and the same 16 eligible
exact scores. IBM01/06/10/14/18 remain outside all fitting. The gain-ranking branch
was preselected for the subsequent short RL pilot before either branch's scores
were inspected. A supplemental untouched-checkpoint replay supplies the direct
before/after reference without another training update.

| Five-design comparison | Mean native proxy | Improvements versus captured placement |
| --- | ---: | ---: |
| Captured placement | 1.2290711777 | — |
| Prior 46-episode transformer | 1.2288189243 | 5/5 |
| Additional binary fine-tuning | **1.2288026199** | 5/5 |
| Additional binary plus gain ranking | 1.2288832021 | 5/5 |
| Fixed heuristic | 1.2287141624 | 4/5 |

The binary branch improves on the prior transformer by only 0.0000163044 in
mean proxy. Gain ranking is worse than that matched binary control by
0.0000805822. On training snapshots, label-derived best-gain retrieval rises
from **54.23% to 64.98%** of the full-pool single-move oracle; held-out retrieval
falls from **48.03% to 33.62%**. This is evidence of weaker transfer in this one
fit, not proof of a unique data-size or capacity cause. Ranking stays available
for research with source weight one, but the default weight remains **zero**.
The binary branch is the best transformer checkpoint measured in this trial;
the heuristic still has the lower five-design mean.

All **45 saved outputs** pass native scoring, API legality, fixed-coordinate
checks, complete saved contracts, and zero overlaps/regressions: 40 across
the two four-method branches plus five untouched-transformer outputs. The
heuristic coordinates match bitwise across the two branches. The original
label files and parent checkpoints remain unchanged. The
[experiment directory](../ml_data/hierarchy_training_update/20261126/experiment/)
contains manifests, source snapshots, model states, rankings, and proxy rows;
the [training/held-out diagnostic](../ml_data/hierarchy_training_update/20261126/ranking_diagnostic.json)
records the retrieval comparison. The best measured transformer is in
`experiment/binary_control/models.pt`. These five-design figures are not a new
17-design production average. Multiple seeds, new captures, chain-move
generation, and episode-context features remain untested by this update.

The subsequent [serial keep/drop trials](#serial-keepdrop-trials-2026-11-27)
test data changes individually. The fitter accepts multiple states of one
design using distinct `sample_id` values, preserves design-level exclusions,
and records per-epoch training loss. Optional `train --encoder transformer`
fits only that encoder; the default remains all three encoders. The first
trial adds exact labels on policy-visited training states against a matched
extra-training control, with two training-order seeds and fixed validation
work. Training metrics alone cannot promote an experimental checkpoint.
The policy-visited-state and recovery-curriculum trials both fail validation
despite lower training loss and are dropped. The original binary checkpoint
remains the selected single-move ranker. Separate four-step trials reject
episode context and inconsistent SAC gains, then retain PPO/GAE after both
seeds improve native mean from 1.2289239402 to 1.2289215617. This is a different
feedback allowance, not a replacement single-move score or production promotion.
See the [final decisions](#final-serial-decisions).
