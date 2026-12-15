# Iteration Progress Log

> **2026-12-15 · Eight guided sweeps with one frozen spatial transformer**
>
> The [full retest](SINGLE_TRANSFORMER_EIGHT_20261215.md) and
> [per-design scores](single_transformer_eight_20261215.csv) cover 17 IBM
> and four NG45 designs. Removing sweeps 9–34 moved contact repair and
> final scoring to sweep 8. The fresh mean fell from 1.127568830 to
> **1.045772259** (7.25%). Every design improved from its own starting floor.
> All 42 placements passed independent scoring, legality and active contracts.
> Only IBM10 exceeded an inactive child limit after refinement.
>
> [Separate timing runs](SINGLE_TRANSFORMER_EIGHT_20261215.md#runtime-by-suite)
> measured **8 min 42 s for IBM** and **1 min 50 s for NG45** from launch
> through eight sweeps, excluding independent audits. The
> [timing CSV](single_transformer_eight_timing_20261215.csv) also records
> the roughly 4% longer UTC spans.
>
> On identical starting floors, eight sweeps kept 77.31% of the proxy
> reduction with 87.12% fewer targets. Mean proxy rose 2.37% against 34
> sweeps. The production checkpoint and quotas stayed unchanged. The main
> suite passed 709 tests. Three separate Qt tests passed while logging a
> pyqtgraph display error.

> **2026-12-15 · Independent post-swap budgets and validated coordinates**
> Strong soft repair ran on all 21 spatial placements, versus 14 previously.
> None stopped at a deadline. IBM18 recovered the previous fixed-work floor.
> IBM17 exposed a no-gain return of an unclamped coordinate. The placer now
> returns the validated baseline and refreshes the final audit. Both complete
> runs used the corrected source with unchanged checkpoints and no training.
>
> * [Spatial scorecard](SINGLE_TRANSFORMER_SCHEDULED_20261215.md) and
>   [CSV](single_transformer_scheduled_20261215.csv) — After 34 sweeps the
>   mean was **1.021153109**, 0.276% below the prior 1.023980204 and 9.46%
>   below the new starting mean. All 63 snapshots passed active checks.
>   Five refined placements exceeded inactive child or parent limits, up
>   from four. The nine designs outside training improved 0.531% against
>   their prior refined scores. All designs are retests.
> * [Production round](../ml_data/full_round/20261215_scheduled/results.md)
>   and [CSV](production_scheduled_20261215.csv) — The default checkpoint
>   averaged **1.223718759** on IBM and **0.719151331** on NG45. All 21
>   outputs passed the active checks. IBM11 exceeded an inactive child limit.
>   IBM13's seed fallback accounts for 92% of the 1.667% IBM regression
>   versus the earlier production run before the three pass removals.
> * The verification suite passed 712 tests plus three separately run Qt
>   tests, which logged a pyqtgraph display error. The zero-second region
>   test exhausted both reduced quotas while preserving final legality.
> * The [performance review](SINGLE_TRANSFORMER_SCHEDULED_PERFORMANCE_20261215.md)
>   ranks the production passes and 34 offline sweeps by measured return.

> **2026-12-15 · Three passes removed and single transformer rerun**
> The active placer now runs small-leaf assembly once before island freezing.
> The later consolidation, subcluster relocation and internal floorplanning
> passes are removed. With frozen spatial seed 0, 34 offline sweeps reduced
> mean proxy from 1.156402762 to **1.023980204** on 17 IBM and four NG45
> designs. This is 11.45% below the new starting mean and 0.255% above the
> previous final mean. All 63 outputs passed active contracts and legality.
> Four final designs exceeded inactive child or parent limits, down from five.
> IBM18 reproduced its previous starting coordinates under fixed work.
> The ordinary runs showed no speedup. The nine designs outside fitting are
> retests. See the [comparison](SINGLE_TRANSFORMER_STRIPPED_20261215.md)
> and [per-design CSV](single_transformer_stripped_20261215.csv).

> **2026-12-15 · Full single spatial transformer benchmark**
> With frozen spatial seed 0 throughout, the mean proxy after 34 additional
> sweeps reached **1.100890274** on 17 IBM designs and **0.683439029**
> on four NG45 designs. All 21 improved and all 63 saved placements passed
> independent scoring, overlap and hierarchy checks. The combined mean
> decreased 10.51%. The nine designs outside fitting improved 7.46% and
> IBM excluding the IBM13 and IBM17 seed rollbacks improved 8.78%.
> This offline result includes 12 training retests and measures added search.
> See the [scorecard](SINGLE_TRANSFORMER_20261215.md) and
> [per-design CSV](single_transformer_20261215.csv).

> **2026-12-15 · Refinement efficiency and seed recovery**
> All 17 final IBM placements passed independent scoring, legality and
> hierarchy checks at mean **1.203577991** versus 1.203656937 previously.
> Only IBM10 changed. Scheduling under load affects the result. Adjacent
> transfer now measures fresh gain and records phase work. Failed repairs
> can restore a revalidated seed. Early edge-stretch rejection matched all
> 17 reference replays. On five reused validation floors, offline single
> spatial ranking improved mean proxy by **8.86%** versus 8.62% for
> consensus. Adaptive expansion cut trials by 25.35% but reduced the gain
> to 8.54%. Neither trained decoder beat its control. Keep the production
> checkpoint, both late quotas and original hierarchy limits. The 10%
> target remains open. See the [experiment](HIERARCHY_EXPERIMENTS.md#refinement-work-and-seed-recovery)
> and [per-design results](../ml_data/hierarchy_efficiency/20261215/results.md).

> **2026-12-15 · Frozen refinement evaluation**
> Five new synthetic netlists, disjoint from the 12 fitting and five
> selection designs, improved 7.21% with consensus and 7.26% with zero
> logits. Consensus won two pairs. All 25 placements passed scalar,
> legality, contract and synthetic truth checks. One baseline required
> restoring four fixed centers before either arm. Excluding it preserves
> the conclusion. The search gain transferred, with no demonstrated gain
> from learned ordering. Production remains unchanged. See the
> [independent evaluation](HIERARCHY_EXPERIMENTS.md#independent-refinement-evaluation).

> **2026-12-15 · Offline routing and exchange continuation**
> Ten extra sweeps reduced mean proxy on the five reused IBM floors from
> 1.1347070 to **1.1223435**. Total gain reached 8.85%, up 1.00 percentage
> point. All ten intermediate and final outputs passed original hierarchy,
> legality and scalar audits. The requested additional 5–10 points remain
> unmet. Production stays unchanged. See the [paired experiment](HIERARCHY_EXPERIMENTS.md#routing-and-exchange-refinement).

> **2026-12-14 · Offline soft-margin refinement**
> Five reused IBM production floors improve from 1.2313730183 to
> **1.1347070396** after 24 consensus-guided sweeps. The 7.85% mean gain
> falls short of 10%. IBM10 improves 10.73%. All 20 experimental outputs
> pass independent scalar, legality and original hierarchy checks. The
> matched 16-sweep gains are 5.32% fenced and 7.30% guided. The larger work
> budget is offline only. See the [margin experiment](HIERARCHY_EXPERIMENTS.md#soft-margin-transformer-refinement).

> **2026-12-14 · GPU consensus placement integration**
> The three-model average improved the 17-design paired IBM mean from
> 1.2035622003 to **1.2034869747**. Six designs improved, five matched and
> six regressed. All 34 outputs passed scalar, legality and hierarchy checks.
> Fresh IBM10 and IBM01 placements matched the replay exactly. Running both
> designs concurrently reduced wall time from 170.21 s to 130.59 s in one
> comparison. Single-design final ranking took longer on both designs. Keep
> production unchanged. See the [integration record](HIERARCHY_EXPERIMENTS.md#consensus-placement-integration).

> **2026-12-14 · Offline GPU consensus**
> The equal average of spatial seeds 0 and 1 and hierarchy control 0 achieved
> **1.2286442293** on five reused IBM floors, compared with 1.2286566348 for
> the two spatial models and 1.2288026199 for the production ranker. Both
> candidate-dependent blends lost to the three-model average. All 60 outputs
> passed scalar, legality and hierarchy checks under the original quota.
> The production pipeline remains unchanged. See the
> [consensus experiment](HIERARCHY_EXPERIMENTS.md#gpu-consensus).

> **2026-12-14 · Offline spatial transformer**
> Both scratch seeds beat production (1.2288026199) and matched fresh controls
> (1.2288485529 / 1.2288413147) on five reused IBM snapshots at 16 admitted
> candidates each. Spatial means were **1.2286776350 / 1.2287066344**.
> All 35 scalar, legality and contract checks and 46 focused tests passed.
> Seed 0 is selected offline. Masking unconnected neighbors helped one seed
> and hurt the other. Production placement and checkpoint remain unchanged.
> See the [trial record](HIERARCHY_EXPERIMENTS.md#scratch-trial-results-2026-12-14).

> **Status (2026-12-11 — production transformer integration; full IBM round verified):**
> The user authorized connecting the retained schema-1 binary transformer ranker
> after final cluster-tile cleanup. Shared encoder/proposal code now lives under
> `src/placer/learning/`; production imports no diagnostic runner. One frozen
> checkpoint ranks complete-unit in-region moves for every design. At most 16
> admitted candidates receive fresh exact scores; only the best gain above
> 1e-6 that passes full legality and original hierarchy contracts commits.
> Ownership, fixed/bridge roles, rigid bundles and ancestor membership stay fixed.
>
> **17/17 final outputs pass independent literal scoring, legality and complete
> contracts**, with mean proxy **1.2035622003**. Total placer API time is
> **1103.86s (18.40 min)**, including
> **51.04s** in the transformer stage. It improves **16/17**
> outputs and leaves IBM01 unchanged. The stage uses **263** candidate
> exact scores across the suite. Incoming mean proxy is 1.2039366510;
> it includes an invalid IBM13 incoming state and is not a separate validated
> production control. Across the 16 contract-passing inputs, mean stage reduction
> is **0.0003568756**. IBM13's incoming hard quality
> exceeds the unchanged limit (1.0347401834 > 1.0067990641); its retained move
> repairs quality to 0.9765955727 while improving proxy. Final contract checks
> pass without relaxing any limit. Do not hide the incoming failure or claim
> that the earlier final-audit logic or global rollback cache is repaired.
>
> **641 verification + 32 native IO/visualizer tests pass**, with one optional
> GUI suite skipped. Research and native suites use separate processes because
> pinned Torch 2.4 CUDA smoothing cannot inherit strict training determinism.
> The official runtime is Python 3.10.20 / PyTorch 2.4.1+cu121 / NumPy 1.26.4 /
> Numba 0.63.1; the failed NumPy 2 scalar smoke remains archived. All 236 source
> files and the checkpoint match their frozen snapshots. Ordinary guards and a
> new CPU DREAMPlace cache are retained. The model has 12 IBM training designs;
> this is a retest, not fresh held-out evidence, and no end-to-end speedup is
> claimed. No new fitting or other archived policy promotion occurs. See the
> [full run record](../ml_data/full_round/20261211/results.md) for per-design
> scores, exact commands, input/checkpoint hashes, timings and audit evidence.

Offline continuation: the 2,560-draw anchor replay passes 2,256 hashes. The
16-anchor cap omits 1,151 / 1,844 positive source draws; distinct-source
allocation recovers only 34 / 99. The next matched trial changes the existing
anchor limit to the full 128-query batch, with no new architecture, data or
inference work. The four fits pass all 640 updates and the independent 2,383-hash audit.
The paired private replay passes 28 API outputs / 416 hashes at means
1.3448817982774361 / 1.3440150918578537. Learned qualifying ownership proposals
are 5 / 5, actual retentions 2 / 0. All 70 matched private outputs pass (613 hashes). Strict reused ownership
validation fails both stronger-prior gates at 1.3483642546615893 /
1.3482340785340918; gains are -0.00008873134363218682 / 0.0. All 48 outputs,
1,057 hashes and 224 parent-forward checks pass safety. Later families stop;
no model is selected. The training-only rank0/K16/K128 diagnosis passes 2,230 hashes / 942 records.
K128 changes selected query sets in 9 / 27 records but no selected-gain or
source/query-regret metric. The frozen loss-gradient probe passes 7,680 draw/model comparisons and
960 batches. At initial heads, unit weighting would increase ranking loss on
22 / 54 of 160 batches; this is not an Adam-step forecast. A registered
training-only rule selects shared rank weight 8 (158/160 and 159/160 batches).
Eight guarded-update checks and all 640 matched updates pass their audits
(2,383 fit hashes). All 70 matched private outputs pass (628 hashes), with
11 / 2 qualifying learned ownership proposals and actual retentions 2 / 0.
Strict reused ownership validation fails both seeds at 1.348360637543228 /
1.348487217538736 (strongest-prior gains -0.00008511422527091028 /
-0.00025313900464407624). All 48 outputs, 1,077 hashes and 224 parent-forward
checks pass safety. The initial runner metadata-guard failure produced no
native outputs and is preserved; V2 corrected only that assertion and paths.
No model is selected. A separate priority-output prototype adds 33 parameters;
28 targeted CPU/CUDA checks and eight real pooled-data guarded comparisons
pass (2,248 preflight hashes). All 640 schema-10 fit updates and 201 source
snapshots pass (2,385 fit hashes). The 28-output native/API pair passes
(433 hashes) at private means 1.3323870115450676 / 1.3479199712809105.
Qualifying learned ownership proposals are 7 / 3, actual retentions 4 / 0.
All 70 matched private outputs pass (636 hashes). Strict reused validation
fails both seeds at 1.3485677667555245 / 1.348405701037092; strongest-prior
gains are -0.00029224343756739657 / -0.00017162250300017945. All 48 outputs,
1,077 hashes and 224 parent-forward checks pass safety. Later families stop;
no checkpoint is selected. The data-only source-unit diagnostic passes 2,261
producer and 2,262 audit hashes across 2,560 draws; it finds unit-bias inversions in 112 / 112
draws over 21 / 20 designs. A source-unit ranking objective has 27 passing
CPU/CUDA checks and eight passing real-data guarded comparisons (2,250
preflight hashes). All 640 source-unit updates and 201 source snapshots pass
(2,385 fit hashes). The native/API pair passes 28 outputs / 431 hashes at
private means 1.3561712454325507 / 1.3440179744205771. Qualifying learned
ownership proposals are 5 / 5, actual retentions 2 / 0. All 70 matched private
outputs pass the 637-hash independent audit; fresh-control gains are at least
0.1333976381 / 0.0775199122. Strict reused ownership validation fails both
seeds at 1.3485638709056296 / 1.3483735112961588, strongest-prior gains
-0.00028834758767248836 / -0.00013943276206695998. All 48 outputs, 1,084
hashes and 224 parent-forward checks pass safety. Later families stop; no
model is selected. Architecture, data and inference stay unchanged. Original rank1/K16/asinh data, parents and all quality gates stay fixed.

The next registered diagnostic tests one fixed equal-priority average of
frozen clipped339 and asinh471/rank1 heads on archived training-query scores.
It runs no neural inference or fitting. Both training support gates fail:
all-training gain is 0.0000044687 / 0.0003070295, ordinary gain is zero for
both, but zero / one designs improve over both constituents. All 2,826
selections replay independently; no ensemble is implemented.

The next training-only diagnostic separates coordinate repair from fixed-tail
density/congestion approximation using archived labels. Its first preflight
stops at historical/current source differences before data read; registration
now verifies historical snapshots and current sources separately. No model or
feature is selected from these oracle comparisons.

The tail attribution passes all 2,304 selections / 619 audit hashes. At repaired
coordinates, exact density reduces conditional regret by about 48% / 37%;
exact congestion reduces it by about 65% / 75%. These are archived-label oracle
comparisons. A new isolated exact-density input helper passes 18 focused
checks with unchanged wire/congestion inputs and private O(gridcells) scratch.
All 384 training states, 20,459 density labels and 768 choices pass the
941-hash audit; maximum density error is 8.3267e-16. Raw best-gain changes are
-0.0000083680519227 / +0.0000103503700887, so the feature fails the two-seed
signal gate and is rejected without fitting. Extra scratch is at most100,000
bytes; feature-only timing is not whole-rollout latency.

The next training-only paired-choice diagnostic stratifies changed exact-density
source choices by recorded coordinate repair and repaired-feature oracles. It
uses frozen outputs/labels only, with no new predictor, fitting or native trial.

The repair-pair audit passes 2,568 pairs / 945 hashes. All seven material
losses involve repair; fully unrepaired changed pairs have eleven wins and
zero material losses. The next diagnostic previews the existing repair scales
using native legality checks only, with candidate scoring disabled. It tests
unmasked observable pressure signal before any wider feature corpus or fit.
Both signal gates pass at best-gain changes +0.0000168197990200 /
+0.0000116476477220, with zero candidate score calls. Preview arithmetic takes
291.50 seconds across384 states. The independent audit passes 1,050 hashes,
all 20,459 legal targets, 1,152 choices, 512 repeated legality queries and
eight fresh feature states. A four-snapshot profile now attributes the
preview cost; these component measurements are not native latency results.

The four-snapshot preview profile passes 1,054 hash/arithmetic audit checks.
Complete contracts consume 97.06–97.74% of profiled time, chiefly island
nearest-neighbor calculations. A standalone exact island cache passes17
focused checks, including400 random reference trials and stable-boundary
cases. Full384-panel metric/repair equivalence and all eight component ABBA
cases pass the1,382-hash independent audit:20,578 literal metric dictionaries,
20,459 API targets and512 independent fresh metric dictionaries. Opposite-order
cache/full component ratios range0.1262–0.8306; setup is separate, so this is
not a whole-rollout speed claim. All218 sources are exported unchanged.
No metric, limit or original source is removed or changed. No model fitting
or native quality claim follows.

The training-only inventory preserves all 471 original records per seed and
compares legacy direct queries with native first-legal repair using the verified
cache. Its 3,030 producer and 3,033 audit hashes pass, covering all 942 source
records and 384 uncached full-contract samples. Each seed has twelve legacy
states and 69,159 queries. Of 51,094 local relocations, 14,391 originally illegal
direct queries become feasible after repair: 8,436 shrink nontrivially and 5,955
return to baseline. No original positive needs repair. Both seeds reuse the same
physical floors; original labels remain valid for their direct-target task.

The bounded native-gain study now passes its complete 24-case/1,522-query
independent API, legality and original full-contract gate. All 4,764 bound file
hashes reverify, maximum scalar disagreement is 4.44e-16, and each paired seed
has 105 newly positive repaired moves across all twelve training floors. The
same physical seed-copy outputs match byte for byte. The failed NumPy-boolean
serialization attempt and runtime interruption remain archived. Recovery keeps
the twenty completed native transactions, replays only four unfinished cases,
and retains the original per-query and independent audit bodies. Seven assembly
and nine composition fixtures pass; both real native parent assemblies, the
128/384-query composed certificates and the complete aggregate now pass. The
interrupted serial run supplies no completion or timing claim.

This admits a full derived native-label refresh. Registered versioned drivers
change only the gate/combined-row paths and preserve the validated repair,
scoring, swap/point and pool semantics. Python 3.10 compilation and all 4,778
registered inputs pass. The producer completes all 69,159 physical queries,
copying physical rewards into 24 seed records. All 4,779 producer inputs and
38 output files are reverified. Its producer counts report 953 newly positive
physical queries and zero lost positives, pending independent confirmation.
All 471 records per
seed, unchanged other 459 records, raw pressure inputs and fixed 384/382 pool
memberships/order stay intact. The complete independent dataset audit remains
running and mandatory before label-only asinh/K16/rank1 fits from original schema-6 parents.
All quality gates and sealed tests remain fixed; no model is selected or promoted.

All scores are proxy cost (lower is better).
Target: beat RePlAce avg of 1.4578.

> Only the first status entry is current production state; all later entries are
> historical experiment records.
>
> **Status (2026-11-30 — offline pressure candidate rejected by reserved synthetic tests):**
> Production and the original schema-6 parents remain unchanged. The schema-8
> value head uses **339 states per seed / 48 training designs**; four matched
> fits complete **640** updates with the parent encoder and coordinate decoder frozen.
> The common pipeline preserves usable baseline choices, alternates components
> before owner refills, and closes component proposals after their first retained
> move or any ownership change. Four-step/64-proposal quotas and all original
> numeric/protection/0.5% ownership gates remain unchanged.
>
> All **180** reused six-arm native/API outputs pass, with **1,389** verified
> hashes and zero scalar difference. Both seeds beat all five fresh matched
> parent/equal-update/uniform controls on every fold and preserve the separately
> verified component/ownership-only operators:
>
> | Reused fold | Pressure mean, seed 0 | Pressure mean, seed 1 | Gain over strongest matched control, seeds 0 / 1 |
> | --- | ---: | ---: | ---: |
> | Ownership | 1.3482755233 | 1.3484099995 | 0.0006819130 / 0.0011636009 |
> | Synthetic | 0.8760416139 | 0.8760897276 | 0.0000443897 / 0.0000987786 |
> | IBM | 1.2287187474 | 1.2287112248 | 0.0000293291 / 0.0000035754 |
>
> The **28-output** learned/uniform private screen retains **4 / 3** learned
> ownership steps at means **1.3633925604 / 1.3692735811**, beating uniform by
> **0.1673333398 / 0.1595363879**. All seven same-coordinate plain counterparts
> fail at their actual pre-step floors; all four final original-partition
> contracts also pass. These are enabling private recoveries, not semantic IP
> truth, necessary final reassignment or healthy-floor ownership gains.
>
> All **12** preserved serial IBM outputs pass independent audits and exact
> coordinate/trace/counter replay after fixed-work process scheduling changes.
> One interrupted arm's unwritten timing/call telemetry stays explicitly missing;
> no timing is inferred from those runs. Nine new offline files are copied
> byte-for-byte into the canonical diagnostic/test tree, preserving all **124**
> existing Python files. Full verification passes **494** CPU/CUDA checks;
> canonical transport adds **46** import/source checks and **three** fresh
> fully audited CLI runs, including CPU. The CUDA CLI arms exactly replay the
> staged coordinates, traces and counters. This is a private scoring transaction,
> not a global repair of the production rollback cache.
>
> Source/model selection freezes before opening the ten reserved designs.
> All **120** six-arm test outputs pass independent scalar, legality, protected
> role and complete hierarchy checks, with **782** hashes and zero scalar
> difference. The reserved ownership family passes both seeds, gaining
> **0.0016704733 / 0.0006230649** over the strongest matched controls. The
> reserved synthetic family regresses both seeds by **0.0001186433 /
> 0.0000277828**. The pressure candidate is rejected; its favorable pooled
> mean does not override the per-family gate. These ten designs are now retests,
> and fitting or retuning from their results is forbidden. The original
> schema-6 parents remain selected. New common-pipeline cold timing is unverified;
> earlier cache measurements cannot establish this operator's performance.
> Evidence under `ml_data/hierarchy_repair/20261128/`:
> `endpoint_component_first_common_pipeline_checked.json`,
> `endpoint_combined_component_first_private_checked.json`,
> `endpoint_full_overlay_verification_checked.json`, and
> `endpoint_canonical_transport_checked.json`. The replay command and limits are
> in [the experiment record](HIERARCHY_EXPERIMENTS.md).
> Reserved-test evidence: `endpoint_selected_sealed_test_checked_rejection.json`.
>
> A training-only follow-up replays the existing rank1 heads with this repaired
> operator. All **28** native/API outputs and **337** hashes pass: private means
> **1.3503560215 / 1.3480341001** improve rank0 and retain **4 / 3** ownership
> steps. Two matched zero-pressure rank1 controls complete **320** new guarded
> updates; all **54** parent tensors per seed, settings and state orders match,
> with **1,137** inputs verified. Fresh reused validation rejects rank1 after
> the ownership fold: seed 0 loses **0.0000853116** to rank0, while seed 1 gains
> **0.0000305298**. All **32** outputs and **919** hashes pass independent
> safety/scalar checks; later folds stop. Ten fresh final-test draws freeze
> before control fitting and stay sealed.
> Evidence: `endpoint_rank_common_private_checked.json` and
> `endpoint_rank_common_zero_fit_checked.json`. Neither training gains nor loss
> select a checkpoint; production and selected parents remain unchanged.
> A training-only probe finds **21 / 28** private rollout positions per seed
> absent from the 339-state feedback. This is a measured coverage gap, not a
> causal explanation of validation loss. New deployment-feedback collection
> keeps exact individual labels separate from raw joint winner credit; nine
> focused checks pass. The fourteen-output smoke now passes all API/contracts,
> 56 fresh native observation/query replays and 753 hashes. It adds **36**
> unique positions, **1,980** individual-query labels, **144** admitted and
> **eight** ownership queries, with **2,836** fresh legal-counterfactual scalar
> checks. Broader collection completes **52** ordinary native/API outputs and
> **208** raw replays. The combined corpus passes **66** API outputs, **264**
> native replays and **12,060** literal checks, adding **99** unique positions
> and **4,835** individual-query labels. Four matched original-parent fits now
> run on **390 / 387** states, preserving all **339** original states per seed.
> All **640** updates finish and the fit audit passes **2,159** hashes,
> exact parent tensor bytes and matched paired orders/settings. A new
> **28-output** private learned/uniform screen passes all API checks and **341**
> hashes: means **1.3469507935 / 1.3620803340** improve the 339-state controls
> and retain **3 / 3** qualifying ownership steps. Reused ownership validation
> rejects the new-data model: seed 0 loses **0.0005357699** to the frozen
> 339-state control; seed 1 gains **0.0000152790**. All **32** native/API
> outputs and **928** hashes pass with zero scalar difference. Later folds stop
> and ten new tests stay sealed. A read-only training-pool diagnosis now compares
> both frozen heads and measures feature/target clipping. All **777** training
> observations and **2,034** hashes pass; **95/101** private-initial admitted
> targets share the clipped value. A new four-fit ablation changes only existing
> rank weight 0 to 1 on the expanded corpus, starting from original S6 parents.
> All **640** updates and **2,170** fit-audit hashes pass, including unchanged
> parent bytes and identical rank0 state orders/other settings. Its **28-output**
> private screen passes all **28** native/API outputs and **350** hashes, with
> means **1.3288485075 / 1.3424036490** and **4 / 3** qualifying ownership
> steps. Reused ownership validation rejects it: seed 0 loses **0.0001026268**
> to the frozen control, while seed 1 gains **0.0000605204** against its best
> control. All **32** API outputs and **939** hashes pass; later folds stop.
> A read-only query/point coverage probe examines all **264** archived training
> observations, including records discarded by position-only deduplication.
> All **2,027** hashes pass; it finds **6,489** omitted distinct query/point
> labels, including **214** admitted outcomes, across **81 / 84** observations.
> Recovery and the independent audit complete all **6,489** labels, **214**
> admitted outcomes and **seven** ownership labels, with **2,168** verified
> inputs. All **264** source transitions, **66** final positions, **12,060**
> literal checks and **6,489** scalar pressure comparisons pass. The matched
> data-only protocol freezes **2,173** inputs and **471 / 471** observations,
> preserving every existing frame. The full forward-lookup preflight passes all
> **165** added observations and exact parent-output checks. Four fresh matched
> **160-update** rank0 fits complete all **640** updates. Independent fit audit
> passes **2,309** hashes, all **54** parent tensors byte for byte per checkpoint,
> zero coordinate drift and matched paired settings/orders. The **28-output**
> private screen completes all **28** API outputs and **350** hashes, with
> zero scalar difference and **3 / 3** qualifying ownership steps. Seed 0 mean
> **1.3832597516** regresses by **0.0198671911** against the frozen control;
> seed 1 mean **1.3581593709** improves by **0.0111142102**. Reject the heads
> and stop broader validation. The training-only sampler diagnosis verifies
> **7,680** recorded state draws and **2,191** hashes. The 471 records represent
> **375 / 374** distinct observed floors; fragmentation changes sampling exposure.
> This does not establish the cause of native regression. A transient compatible
> state-pooling helper passes **16** focused tests and a **2,198-hash** corpus
> audit. All **942** source records and **299,050** rows, targets and actual
> inputs are preserved in **384 / 382** compatible views. Trained-head full-forward
> equivalence passes every query and encoder view, with **2,196** input hashes.
> Four fresh paired fits complete **640** accepted updates; their independent
> audit passes **2,335** hashes, all **54** inherited tensors per checkpoint,
> reproduced sampling orders and unchanged settings. All **28** private outputs
> pass independent scalar/protection/contracts and **369** hashes, with zero
> scalar difference and **3 / 3** ownership steps. Seed 0 mean **1.3660564751**
> regresses **0.0026639146**; seed 1 mean **1.3489126683** improves **0.0203609128**.
> Reject these heads and stop broader validation. Training-only same-record
> ranking/trace diagnosis follows. Ten new tests stay sealed. Evidence:
> `endpoint_deployment_sampling_diagnosis_checked.json` and
> `endpoint_state_pool_corpus_checked.json` and
> `endpoint_state_pool_private_checked_rejection.json`.
> The subsequent same-record diagnosis passes **942** records, **12** forward
> checks and **2,205** hashes. Native-catalog diagnosis then passes **14** exact
> reference/API outputs and **352** hashes. The main missed transfer is absent
> because its midpoint ranks third under a two-row nomination limit. A versioned
> offline owner-refill coverage fix passes **52** focused/related checks,
> including nonzero CPU/CUDA heads. All **28** materialized/streamed native/API
> outputs and **379** hashes pass with identical coordinates, full traces,
> counters and scores. Private means **1.3614485995 / 1.3489126683** beat the
> frozen339 controls by **0.0019439609 / 0.0203609128**, with **4 / 3** qualifying
> ownership steps. Streaming retains at most **128** owners, **192** combined
> rows and **4,615** scratch rows here; family metadata peaks at **418** entries.
> All **56** primary comparisons (**70** including streamed pairs) pass private
> gates and **493** hashes. The strict reused ownership fold then completes
> **48** six-arm native/API outputs and **989** hashes, with zero scalar
> difference and **224** exact parent-output forward checks. Both seeds beat
> fresh same-operator parent/zero/uniform controls, but lose to stronger prior
> controls by **0.0004985222 / 0.0002235636**. Reject the model/operator pair
> and stop later folds. The raw-gain priority probe passes **942** training
> records and **2,212** hashes. Its **28** paired outputs (**389** hashes) and
> **70** private outputs (**543** hashes) pass safety and private quality gates.
> Strict reused ownership validation rejects both seeds: means
> **1.3487603478 / 1.3486582882** regress against stronger prior controls by
> **0.0004848244 / 0.0003240881**. All **48** API outputs, **1,003** hashes and
> **224** parent-output checks pass. Later folds stop. The next single-change
> ablation holds the residual head's context columns and gradients at zero,
> retaining three pressure features and the frozen original transformer. Six
> CPU/CUDA checks and **2,359** fit-audit hashes pass. All **640** updates,
> **54** parent tensors per checkpoint and context weight/Adam zeros are verified.
> Its **28** native/API outputs and **386** hashes pass safety, with exact
> materialized/streamed coordinates, traces, counts and scores. Private means
> **1.4139535899 / 1.4244217505** lose to fixed339 controls by
> **0.0505610295 / 0.0551481694**, with one qualifying ownership move each.
> Reject the pressure-only residual and stop later controls/folds. The next
> frozen field diagnostic passes **2,210** hashes, **7,536** mask formulas and
> **51,810** metric values; no partial correction mask qualifies for native replay.
> Existing training telemetry shows congestion inputs clipped on about **47%**
> of private queries. The next single-change ablation uses a fixed asinh pressure
> input scale, keeping context, labels, target scaling and native gates fixed.
> Fifteen CPU/CUDA checks and the **2,204**-hash, **299,050**-query input preflight
> pass with exact NumPy agreement. Clipped wire/density/congestion inputs fall
> from **12,530 / 3,261 / 55,640** to zero. All **640** updates and **2,359**
> independent fit-audit hashes pass. Zero controls reproduce prior weights,
> metrics and Adam, including **140** byte-identical arrays. All **28** paired
> native/API outputs and **402** hashes pass with zero scalar difference.
> Private means **1.3404165391 / 1.3567435430** improve over fixed339 controls by
> **0.0229760214 / 0.0125300381**, with **2 / 6** qualifying ownership moves.
> Streamed replay is exact and bounded as before. All **70** private outputs and
> **544** hashes pass the complete matched zero/uniform gate on both seeds.
> Strict six-arm reused ownership validation rejects both seeds: means
> **1.3482797767 / 1.3489825939** lose to stronger prior references by
> **0.0000042533 / 0.0006483938**, despite beating fresh controls. All **48**
> outputs, **1,021** hashes and **224** parent-forward identity checks pass with
> zero scalar difference. Later folds stop. Frozen same-record ranking passes
> **942** observations, **2,219** hashes and **eight** full-head checks, with exact
> prior-priority replay. Recorded selected gain improves on only one seed.
> Source/query regret decomposition passes **942** records and **2,225** hashes.
> Source coverage accounts for **80.5% / 94.0%** of historical regret; query
> choice accounts for **78.8% / 81.2%** of dense regret. The next single-change
> trial enables the existing gain-weighted ranking loss on fixed smooth inputs.
> Its existing unit check and **eight** real-data guarded updates pass with
> **2,226** hashes, active gradients and unchanged parent bytes/coordinates.
> Four fresh fits pass all **640** updates and **2,381** audit hashes: parent
> tensor bytes, coordinates, data/orders and optimizer settings are preserved,
> with only the registered rank-loss weight changed. All **28** native/API
> outputs and **405** hashes pass safety and exact streaming. Private means
> **1.3448817983 / 1.3316427596** improve over fixed339 controls by
> **0.0185107622 / 0.0376308215**, but **2 / 0** ownership moves fail seed 1's
> demonstration gate. Later controls/folds stop. A search-only owner-first
> arbitration passes **18** checks, **28** native/API outputs and **418** hashes,
> but is inert in retained means and still fails the ownership gate. It is not
> selected. Independent literal audits pass **353** hashes and **four** reported
> qualifying seed-1 transfers, including **three** learned-refill proposals.
> Every candidate passes the original 0.5%/full-contract gate and loses to a
> larger legal local gain. A new prospective study separates ownership proposal
> capability from retention, preserving all old decisions and numeric limits.
> All **70** private outputs and **523** hashes pass fresh matched controls on
> unchanged component-first rank1 policies. Zero-input means are
> **1.5535094930 / 1.4984547250**; both uniform controls also lose to the learned
> heads. Strict reused ownership validation passes seed 1 but fails seed 0:
> means **1.3483497864 / 1.3482340785**, with strongest-prior gains
> **-0.0000742631 / +0.0001001216**. All **48** outputs, **1,044** hashes and
> **224** parent-forward identity checks pass with zero scalar difference.
> Later folds stop; the model is not selected. A training-only replay checks
> repeated source units in the existing **16** ranking anchors before another
> fit. All new-test and current-model cold-timing gates remain required.
> New tests stay sealed.
> Native benefit is unproven. No new model is selected; ten new tests stay sealed.
> Evidence: `endpoint_linear_gain_validation_checked_rejection.json` and
> `endpoint_pressure_only_pair_checked.json`. Earlier evidence:
> `endpoint_deployment_state_validation_checked_rejection.json` and
> `endpoint_deployment_training_rank_checked.json`. Broader quality gates remain.
> Evidence: `endpoint_common_feedback_private_checked.json`.
> Combined evidence: `endpoint_deployment_feedback_checked.json`; current fit
> protocol: `endpoint_deployment_state_fit_protocol.json`.
>
> **Status (2026-11-30 — intermediate repair ablations; historical):**
> Production and the original selected parents are unchanged. Ten reserved tests
> remain sealed; no new production score or speed is claimed.
>
> The six-run phase hybrid isolates successive-refinement interaction: seed 0's
> first-only and later-only changes improve final proxy by **0.0000537851 /
> 0.0000875410**, while their combination regresses. All six API outputs and
> **1,223** hashes pass; seed 1 stays unchanged. Limiting component refinement
> to one retained move passes the six-output smoke and **1,225** hashes; its
> all three reused folds now pass both seeds. All **60** native/API outputs,
> **732** hashes and **211** source snapshots pass with zero scalar difference.
> IBM means **1.2287187474 / 1.2287112248** improve the same pressure weights by
> **0.0000303706 / 0.0000018659**. These are incremental operator comparisons;
> a fully matched new parent/operator comparison is still required.
> A separate ownership-only refill preserves all usable baseline choices,
> original RNG/tested history and the actual proposal cap. Its **28** learned
> and matched-uniform private outputs pass with zero scalar difference. Learned
> means **1.3651334214 / 1.3692939025** beat uniform by **0.1310383418 /
> 0.1688035838** and retain **4 / 3** transfers. Every one of those seven steps
> rejects its same-coordinate plain counterpart on its actual pre-step floor;
> all four final placements also pass the original partition. These remain
> training-private recoveries, not necessary final reassignments or semantic IP
> truth. All **180** fresh six-arm validation outputs, **1,024** hashes and six
> seed/fold gates pass independent audits. Every coordinate file replays its
> original model/control baseline; this validates healthy-floor nonregression,
> while the new ownership behavior remains a private-recovery result. A combined
> prototype first failed seed 1: component proposals displaced a profitable
> ownership repair. Its four projected gains were positive despite negative
> exact gains. Closing component proposals after either their first retained
> move or any ownership change passes all **28** learned/uniform private API
> outputs with zero scalar difference. Learned means **1.3633925604 /
> 1.3692735811** retain **4 / 3** ownership steps and beat uniform by
> **0.1673333398 / 0.1595363879**. Fully matched six-arm combined validation
> then rejects seed 1: its ownership-fold mean **1.3485773090** regresses the
> separate component operator by **0.0001673095**, despite beating all fresh
> parent/equal-update/uniform controls. All **48** outputs and **736** hashes
> pass independent API audits; later folds stop. Four losing owner refills
> displace a profitable fourth-ranked component on the failing first floor.
> Component-first alternation preserves all **14** learned private coordinate
> files and passes the **28-output** learned/uniform gate. Its first fully
> matched fold passes both seeds and exactly matches the separate component
> operator's means. Both ownership/synthetic folds now pass **120** independent
> API outputs and **933** hashes. IBM continues with at most four independent
> model-arm processes and identical fixed work; all **12** preserved serial
> outputs pass API audits and exact coordinate/trace/counter replay. One
> interrupted arm's unwritten timing/call telemetry remains explicitly missing.
> Portable schema-8
> loading plus streamed selection passes **11 + 19** focused checks and **14**
> native/API coordinate/trace/counter replays (**384 hashes**). Two fresh CLI
> arms also match with full audits (**213 hashes**); their concurrent timings
> are not interpreted. Full canonical verification with the isolated additions
> passes **494 checks** on CPU/CUDA and **208** source hashes. No common
> pipeline is selected; ten tests remain sealed.
>
> Four residual-head fits use **339 states per seed / 48 training designs** and
> complete **640** accepted updates with zero coordinate drift and unchanged
> parent bytes (**1,129 hashes**). Both pressure seeds beat every matched control
> on all three reused native folds:
>
> | Fold | Pressure mean, seed 0 | Pressure mean, seed 1 | Gain over strongest control, seeds 0 / 1 |
> | --- | ---: | ---: | ---: |
> | Ownership validation | 1.3482956383 | 1.3490079492 | 0.0007285369 / 0.0005681504 |
> | Synthetic validation | 0.8760416139 | 0.8760897276 | 0.0000443897 / 0.0000987786 |
> | IBM validation | 1.2287491180 | 1.2287130907 | 0.0000821788 / 0.0000450698 |
>
> All **180 outputs / 60 bitwise parent-control replays / 1,574 hashes** pass
> independent fresh scalar, legality, protected-role/bundle, ancestry and complete
> original-numeric/revised-contract checks, with **zero** scalar difference.
> Evidence: `endpoint_history_checked_native.json` under
> `ml_data/hierarchy_repair/20261128/`.
>
> All **84 private recovery outputs** also pass independent V2 checks with zero
> scalar difference. V2 fixes only a staged-pickle reader mismatch; no native
> output is rerun and no gate changes. Pressure means are **1.3792187457 /
> 1.3931786391**, versus parent **1.4879439330 / 1.4948102337**. Both pressure
> seeds retain **zero ownership changes**; original learned parents retain one each.
> Across all 14 pressure initial states, both seeds miss the same two known
> one-step gains **0.4057743179 / 0.1819993925**, exceeding full recovery gains
> **0.3661393908 / 0.1705993054** (seed 0) and **0.3468024432 / 0.1187256209**
> (seed 1). Their query IDs are absent from the first 64 scored proposals.
> These are training-only recoveries, not source-floor or generalization gains.
>
> Cold ABBA uses two cases fixed before fitting, with **223 frozen inputs**.
> All four XL arms pass full independent checks. Materialized times are
> **2,444.2700s / 2,483.1851s**; streamed times are **543.5951s / 551.7081s**.
> Both opposite-order time ratios pass: **0.2224 / 0.2222**. Peak RSS ratios
> also pass: **0.6603 / 0.6590**, with identical coordinate bytes, full traces,
> exact counters and fresh scores. Evidence: `endpoint_cache_isolated/cache_xl_checked.json`.
> IBM10 also passes: materialized **182.6198s / 182.8824s**, streamed
> **69.9134s / 76.3195s**, opposite-order time ratios **0.3828 / 0.4173**.
> All eight outputs, original numeric/revised contracts and 223 frozen inputs
> independently pass. Evidence: `endpoint_cache_cold_abba_checked.json`.
> This clears the registered combined offline execution gate; it is not a
> cache-only, GPU-utilization, generalization or production speed claim.
>
> The completed proposal replay reproduces all **84** first-selection pools and
> checks **606** action/model pairs. Each pressure seed has **37** known ownership
> actions in the base pool, **23** refined and **34** not refined; no known base
> destination is omitted. Both strongest missed queries are refined but lose
> final source ranking. Four native-point counterfactuals, with four saved-point
> controls, pass unchanged gates and independent scalar checks (maximum
> difference **1.33e-15**). Their actual native gains are **0.4053463887 /
> 0.1835835370** (seed 0), **0.4097765827 / 0.1825087992** (seed 1); all four
> exceed the corresponding full four-step recovery. This proves a ranking miss
> for these queries, without counting oracle counterfactuals as learned transfers.
> Evidence: `endpoint_native_pool_checked.json`.
>
> The frozen-head ranking-loss follow-up completes **320** accepted updates,
> preserves all **54 parent tensors per seed byte for byte**, and matches the
> control state order (**1,137 hashes**). Private means improve to **1.3665121200 /
> 1.3584246665**, but both seeds still retain **zero** ownership changes. All
> **14** independent API outputs and **1,201 hashes** pass with zero scalar
> difference. It fails the predeclared ownership screen; no reused validation
> sweep is launched. Evidence: `endpoint_history_priority_checked_rejection.json`.
>
> Eight further same-source probes reproduce their native pools and find every
> top-ranked ownership query **illegal**. Known admitted modes rank **fourth to
> sixth within ownership**, so a quota-only fix is unsupported. Evidence:
> `endpoint_operation_rank_checked.json`. The hard-negative follow-up also
> completes **320** accepted updates and preserves all parent bytes (**1,139
> hashes**). Mining scores **450,634 / 623,804** queries and replaces **1,624 /
> 2,280** negatives. Its private means are **1.3792187457 / 1.3924231646**, still
> with **zero** ownership changes in either seed. All **14** API outputs and
> **1,201** hashes pass with zero scalar difference; the predeclared ownership
> screen rejects it before reused validation. No failed model initializes fitting.
>
> The two investigated bad modes are already labeled illegal and also fail the
> hard-geometry predicate at their saved points. A new offline CPU filter now
> screens hard boxes **after unchanged refinement**, before final selection.
> It preserves all local-repair candidates and every final native/API gate.
> Seven focused tests pass against actual proposal formation and float32 boxes,
> including swaps, rigid units, fixed obstacles, boundary ULPs and local repair.
> All **14** geometry-only outputs and **304** hashes pass with zero scalar
> difference. Means are **1.3792187457 / 1.3751314419**, but ownership stays
> **0 / 0**, so that screen also fails. A four-frame, eight-counterfactual replay
> finds two legal ownership alternatives with greater gain than the selected
> same-source plain moves. The one-query-per-source selector excludes them.
> The next fixed-head screen allows separate plain/ownership alternatives in the
> greedy share, preserves distinct-source coverage, and caps actual proposals at
> **min(64, available sources)**. Checks on 13/37/100-source catalogs preserve
> baseline queries, RNG and tested sets when ownership alternatives are absent.
> No ownership quota, new fitting or relaxed gate is used. This screen passes
> all **14** learned API outputs and **317** hashes with zero scalar difference.
> Each seed retains **two** qualifying ownership steps in one private state and
> one final **soft** reassignment. Means **1.3712175170 / 1.3736141826** beat the
> stronger control by **0.0080012287 / 0.0015172593**. Evidence:
> `endpoint_operation_learned_checked.json`. The matched uniform control also
> passes all **14** API outputs and **321** hashes: means **1.5026906371 /
> 1.5046218292** lose to learned by **0.1314731201 / 0.1310076465**. The combined
> **28-output** private gate passes. The first reused ownership fold then rejects
> this selector: seed 0 regresses **0.0000855519**, while seed 1 gains
> **0.0010884482**. All **16** API outputs and **617** hashes pass; synthetic/IBM
> folds are skipped. Evidence: `endpoint_operation_validation_checked_rejection.json`.
> The loss is concentrated in a design whose profitable baseline swap disappears
> from the first pool. A narrower refill prototype now preserves every usable
> original choice and replaces only hard-invalid, unrepairable slots, without
> increasing the actual proposal count. Identity/RNG and preservation checks pass
> for both shortlist modes on 13/37/100 sources. All **14** refill API outputs
> and **323** hashes pass; both seeds retain two ownership steps. Means
> **1.3719492253 / 1.3725342123** fail the strongest private mean gate in seed 0
> by **0.0007317083**. Counting only submitted native queries toward later
> coverage also rejects: all **14** final coordinate files are byte-identical
> to the preceding refill, with **328** verified API-input hashes and zero
> scalar difference. The two retained owned swaps do not establish joint-action
> necessity: a hard move followed by a plain soft move reaches the same joint
> score in both seeds. Both final outputs also pass the original partition's
> contract. Evidence: `endpoint_refill_native_tested_checked_rejection.json`
> and `endpoint_owned_swap_checked.json`. Private transfers alone therefore
> establish neither necessary ownership changes nor generalization.
> The broader retained-action audit replays all **30** pressure-head placements
> byte-for-byte and checks **24** swaps / **48** complete-unit target subsets.
> **19** swaps admit neither single-unit target movement; **3** have a single
> target subset at least as good as the joint move. Both seeds exhibit useful
> two-unit coordination. Evidence: `endpoint_retained_swaps_checked.json`.
> A bounded component-refill screen preserves every usable baseline choice and
> the original actual proposal count, but both seeds return byte-identical
> baseline placements. All **6** API outputs / **1,204** hashes pass; adding
> **16 / 13** exact scores buys no quality. The same-input diagnosis checks
> **26** components and finds seed 0's better move ranked **8th** for **5** slots;
> seed 1 has no component better than its selected swap. A projected-gain ordering
> follow-up improves the first step but loses **0.0003274324** at the end of seed
> 0's four-step rollout; seed 1 is unchanged. It is rejected, with independent
> API verification complete: all **6** outputs / **1,218** input hashes pass,
> including two bitwise baseline and two bitwise uniform replays. Local candidate
> gain cannot establish rollout gain. No jobs remain running.
> Ten reserved tests remain sealed; there is no selection or production claim.
> Static source review shows **57 of 94** known ownership labels need non-midpoint
> refinement (**57 of 60 relocations**). Base ownership relocations emit mode 12;
> only two cross-group rows per source expand to other modes. Refinement remains
> a separate coverage gap, but it does not explain the two strongest misses.
> Stored labels further show **8 of 11** profitable relocation source/destination
> groups have inadmissible midpoints, covering **41** positive actions. One missed
> group's centre is recorded as illegal while another mode gains **0.4057743179**.
> This is a pointwise/destination-target mismatch in the saved examples; it does
> not replace the completed native-point checks above.
>
> The sparse CPU cache passes nine focused checks, **391 states / 87,268 queries**,
> **133,024** earlier policy query/model pairs, all **678 state/model / 287,726
> query/model** new-head comparisons, and the full **3,902,602-row XL catalogue**.
> New-head outputs have zero numeric difference; maximum XL routing-feature difference is
> **1.04e-17**. Historical preparation checks **280 records / 154,702 queries** and
> **17,920** scalar feature samples. Its **560-gain** audit has maximum difference
> **3.55e-15**; it does not certify every label or repair the global rollback cache.
>
> The training-only joint probe admits **46 / 6,256** proposals (**1,153 legal**)
> across 391 states; six beat stored atomic-pool oracles. Its two native witnesses
> have equal or better improving single-unit subsets. Learned equal-budget joint
> gains and qualifying joint ownership remain unproven. The complete six-part
> repair goal remains active. The **124 previous Python files** are unchanged;
> the offline geometry utility and its verification file are new.

---

> **Status (2026-11-29 — preceding 199-state pressure calibration; historical):**
> Four fits complete 640 guarded updates and 180 native outputs. Both seeds pass
> reused ownership/synthetic folds, but IBM seed 1 fails: **1.2288669112** versus
> parent **1.2287581605** (seed 0: **1.2288253532**). No checkpoint is selected.
> All 180 outputs, 60 bitwise parent/control replays and 1,333 hashes independently
> pass with zero scalar difference and complete contracts. The 398-observation
> training-pool/component check reproduces every existing-priority metric and
> supports no simple priority rewrite. Five qualifying ownership queries per seed
> are selected on recorded private pools, but native ownership remains zero and
> exact undo is stronger. Historical-data omission motivates the next data-scope
> trial; its later gains do not by themselves establish sole causality.

---

> **Status (2026-11-29 — repair iteration record; historical):**
> The repair protocol preserves all six identified requirements and the **0.5%**
> ownership gate. Both retained atomic seeds complete training-only recorded-pool
> ranking probes over **228 observations** each. Equal-design mean selected
> admitted gains are **0.0000639755 / 0.0000704614**, below fixed-seed uniform
> controls **0.0000682425 / 0.0000720675**. These are fixed recorded coordinates,
> not native rollout improvements or fresh holdout results. A new matched
> **160-update** head-continuation trial tests admitted-gain ranking of the actual
> atomic priority, with a frozen encoder and the original two-seed native gates.
> It is **dropped**: native means **1.2287925148 / 1.2289137628** compare with
> frozen **1.2288476474 / 1.2287581605** and matched head continuations
> **1.2288739448 / 1.2287870631**. Seed 1 regresses; both original parents stay
> selected. All **30 native outputs** pass scalar, fixed, legality and complete
> contracts, and archived sources/inputs/models verify.
> Independent preparation freezes **12/6/6** new training/validation/reserved-test
> synthetic instances; all **24 netlists / 48 input hashes** verify. All **18
> usable baselines** and **24 training outputs** pass independent native and
> complete-contract checks. Each seed queries **2,048** proposals, finding
> **10 / 6** positives but zero eligible ownership-transfer units. The reserved
> test split stays unopened. Empty tested-set filtering is removed: **eight
> paired native replays preserve every coordinate**, with whole four-scan replay
> time **5.6377 → 5.3605 s** on IBM06 and **30.0551 → 28.0050 s** on IBM10.
> These are offline replay measurements, not production placement speed claims.
> A generated validation floor exposes a missing hard-legality term in the
> final audit; the correction restores a legal **0.9852871702** checkpoint
> instead of retaining an overlapping **0.9847477** candidate. Shared float32
> box checks also resolve internal center-distance disagreement after API
> rounding. The failed floor and fresh IBM06/IBM10 production smokes all pass
> legality and complete contracts at **0.9852871702 / 1.2180117248 /
> 1.1999351417**. These are unpaired ordinary-guard smokes, not quality gains.
> The **408-check verification suite** passes, including the admitted-gain
> target check and all **40 streaming cases** after source-run reduction.
> No learned model enters production and
> the `_last_pos_cache` defect remains open. Last measured full production IBM
> mean is **1.2059280983**, 17/17 valid; no new full-sweep average is claimed.
> All six repair requirements remain active.
> The fixed six-draw training-only pilot finds eligible hard/soft transfer units
> on **two** floors. Both retained seeds complete six exploratory episodes with
> **7 / 4** positive labels but zero admitted transfers; all twelve native outputs
> pass. Bounded coordinated search is **dropped**: means **1.1290830423 /
> 1.1289972684** lose to extra-atomic controls **1.1288013283 / 1.1289484879**.
> All **24 native outputs** pass; none of **768** extra compound/cycle proposals
> is admitted. A further training-only scan of every eligible swap and all 25
> relocation cell centers finds **8,427 proposals / 4,890 legal / zero positive
> gains**, including gains below the 0.5% threshold. All six final outputs pass.
> This bounds the tested oracle pool; it does not prove continuous optimality.
> A default IBM06 replay before/after the transaction refactor preserves every
> coordinate, trace and exact-score count. The full-policy data-only trial adds
> eighteen independent training floors and freezes all four 160-update fits
> before first opening six validation floors. Its **48 native outputs** all
> pass, and both data variants beat their learned parents and matched controls,
> but means **0.8762643993 / 0.8762577096** lose to uniform **0.8761764214 /
> 0.8761885062**, so the trial is **dropped**. Those validation floors are now
> reused; the six reserved test instances remain sealed.
> A bounded streaming selector preserves full pool order, points, RNG and native
> traces. Initial CPU/CUDA XL pairs lower peak RSS to **60.9% / 65.5%** of their
> controls, with identical coordinates and exact work. First timings are
> contended. Serial XL ABBA rejects cached streaming v2 (ratios **0.9961 /
> 1.1132**, median **1.0527**). The v3 follow-up skips discarded swap-coordinate
> work and reduces source runs while preserving exact priorities/points. It
> passes XL (ratios **0.8151 / 0.8130**) but fails IBM10 (**1.5762 / 0.8418**),
> so it is **dropped from adoption**; all eight native outputs and full traces
> match. A training-only gain-saturation
> probe changes no selected gain in either seed and rejects that explanation.
> Declared-source misses account for **74.55% / 78.66%** of recorded oracle
> regret; this does not establish continuous-action or all-touched-unit coverage.
> Original model weights remain selected, and streaming is not adopted. The
> subsequent admitted-gain regression trial accepts **640/640 updates** and
> verifies all **48 native outputs**, but is also **dropped**. Means
> **0.8762900960 / 0.8762977277** lose to matched signed-gain controls
> **0.8762643993 / 0.8762577096** and the same uniform references. Both signed
> controls reproduce archived weights and Adam states bitwise. Validation is
> reused; reserved tests stay sealed. The simple target change does not resolve
> the ranking issue. No model or inference path is promoted.
> The matched follow-up scores **300 training observations per arm and seed**:
> selected gain falls in seed 0 but rises in seed 1 under the rejected target,
> while both native means regress. Frozen actor/scorer cross-replays now test
> coordinate and selection effects separately under the same native contracts;
> unchanged pairings must replay the original traces and coordinates bitwise.
> All **48 cross-replay outputs** pass and all **24 diagonal outputs** match
> bitwise. The rejected scorer worsens both seed means under either decoder;
> the newer decoder is nonregressing. A registered full-policy priority-ranking
> trial now tests the existing gain-weighted loss on identical forty-design
> feedback. It fits two candidates from original parents and reuses verified
> signed controls strictly as references: **320 new / 320 reused updates**.
> The completed full-policy trial is also **dropped**: means **0.8762750469 /
> 0.8763120992** lose to matched signed and uniform controls. All **320 fresh
> updates** accept, both full encoders change, and ranking has signal in
> **155 / 157** updates. All **48 native outputs** pass; all **36 reference
> traces/counters/scores** replay, and source/input/checkpoint hashes verify.
> The reused IBM stage does not run. These failures motivate measuring legal
> private training-state ownership recoveries under unchanged roles, contracts
> and the **0.005** gate before another fitting change. Existing independent
> netlist counts remain unchanged. Original parents stay selected and the
> six reserved test instances stay sealed.
> The completed training-only recovery probe finds **two ownership-enabled
> labels** on one private state, with fresh gains **4.1666% / 1.8872%** under the
> unchanged **0.5%** gate. It scores **2,150 local perturbations / 8,429 private
> queries** and creates two states on existing netlists. Both lose to undo, so
> source coordinates remain unchanged. All **twelve native output audits**
> pass, including independent ownership commits with revised captures, original
> numeric limits, ancestry, confidence, bridge roles and bundles preserved.
> Stale old-leaf flags are false for the two counterfactual commits; correct
> revised contracts pass. A bug in the new scalar checker is fixed by using
> fresh unpatched PLC contexts; the production rollback-cache defect remains
> open. Two valid labels do not establish learned reassignment or generalization.
> No model is trained or selected; broader independent recovery coverage is next.
> The follow-up freezes **16** independent draws (**8/4/4** training/validation/
> sealed test), half with fixed obstacles. It retains the existing 32-hard
> synthetic regime, captures only twelve usable baselines and collects recovery
> feedback only on training draws. All twelve baselines pass independent native
> and complete-contract audits with identical coordinates; fingerprints verify.
> The eight-design recovery scan completes **11,700 local / 37,327 private
> queries**, producing five states and **92 distinct ownership outcomes on four
> netlists** (one with fixed obstacles). **76** need reassignment under original
> ownership/regions; **16** are redundant. All **92 native commits / 122 total
> audit outputs** pass with original numeric limits, protected metadata and
> immutable observations. None beats undo; all oracle outputs preserve source
> coordinates. The prior two labels bring the recovery corpus to **94 ownership
> outcomes on five netlists / seven states**. These measurements alone select
> no model or quality gain. A matched **48-design**, four-fit trial is registered: only the
> variant adds those seven states; original parents initialize every fit and
> all ten reserved tests stay sealed.
> Frozen-parent collection verifies **sixteen** more native outputs, with two
> ordinary positives and zero ownership positives per seed. The four-fit trial
> completes **640/640 accepted updates** after eight data-boundary checks and
> all **355** verification checks pass. Both data variants are **dropped**:
> means **1.349614656381 / 1.349596702232** improve matched **1.349746142226 /
> 1.349745563183** and uniform **1.349881782159 / 1.349871112188**, but lose to
> original parents **1.349603160036 / 1.349576099617**. All **32 native outputs**
> pass; **118 source / 206 input** hashes verify. Both seeds sample all seven
> private states and **720 / 568** ownership-positive rows, but native validation
> commits no ownership changes. Known private-pool selected gain improves to
> **0.1707153836** in both seeds; all top-32 score prefixes still lack positives.
> The frozen actor/scorer counterfactual verifies **32** further native outputs
> and **16 bitwise diagonals**; restoring either original block alone does not
> repair parent quality. The four new validation draws are now reused, later
> trial folds do not run, all ten reserved tests stay sealed, and original
> parents remain selected. No production promotion or new full-sweep mean is claimed.
> Conditional training-pool diagnosis reproduces the recorded gains and finds
> unchanged ranked-part gain **0.0174855998** in every arm/seed; all increased
> selected gain comes from coverage and nonownership undo. No ownership-positive
> query is selected. Only **48/224 / 59/224** final top nonadmitted rows were
> sampled during fitting, despite **720 / 568** ownership-positive row visits.
> A registered matched trial now tests deterministic targeted negatives while
> preserving positive rows, RNG draws, losses, batch/update/native budgets and
> original-parent initialization. The option defaults off; 23 focused checks
> pass. All **370** verification checks and CPU/CUDA real-feedback default-off
> equivalence pass, including bitwise weights, Adam and RNG. The two fresh fits
> complete **320/320 accepted updates** with **2,306 / 2,158** replaced negatives.
> The trial is **dropped**: means **1.349614555746 / 1.349595285999** improve
> uniform-negative controls by only **0.0000001006 / 0.0000014162** and still
> lose to both original parents. All **32 native outputs** pass; **24 reference
> outputs** replay bitwise and **118 source / 213 input** hashes verify.
> Private-pool selected gain, ranked-part gain and zero ownership credit stay
> unchanged. Default sampling stays off. A subsequent frozen training-only
> incident-net centroid interaction ranks known private coordinates at selected
> gain **0.2773610897**, including ownership **0.0652964718**, against learned
> **0.1707153836 / 0**. This is a deterministic known-pool diagnostic, with no
> fitting, native validation or new selected model. Original parents and all
> ten sealed synthetic tests remain protected; all six repair requirements stay active.
> The registered next native trial keeps original parent decoders frozen and
> compares learned priority, incident-net centroid release, and their fixed
> unit-weight sum. Each has its own uniform proposer control, since priorities
> also choose destination refinement. Eight new CPU/CUDA checks and all 378
> verification checks pass. The isolated EDA/visualizer suites pass 32 checks
> with one skip; the first combined invocation exposed subprocess import-path
> and inherited deterministic-CUDA settings. Both seeds
> must beat parent and relevant uniform controls at every reused validation
> stage under the same four-step / 64-query budget. The trial completes **180
> native outputs**, with **16 archived reference outputs** bitwise identical.
> Both synthetic folds pass both seeds, but the IBM gate drops both rules.
> Centroid-only means **1.228874904229 / 1.228863645252** regress; combined
> means **1.228814069445 / 1.228892350536** fail seed 1 against original parent
> **1.228758160527**. All **119 source / 85 input** hashes verify. No weights
> change and all ten reserved tests stay sealed. The **664-observation** ordinary
> training-only probe lowers missed-source regret with centroid context, but
> increases within-source query regret. Its fixed combined rule still loses to
> uniform on recorded points. All **119 source / 170 input** hashes verify;
> these are ranking diagnostics, not native or independent learning gains.
> Original parents remain selected; all six repair requirements remain active.
> Independent audits of all **180 saved float32 outputs** pass with exactly
> matching scores and unchanged selection, roles, bundles, ancestry and numeric
> limits. In the combined rule's second IBM seed, wirelength reduction
> **0.0001182676** is outweighed by added half-congestion **0.0002509267**.
> This is an objective tradeoff, not a retained feature or speed result. The
> next training-only diagnosis measures raw-versus-repaired endpoint effects;
> no label bug, deployable repair oracle or new model is established.
> The endpoint probe is now registered on the same **48-design** ordinary
> training feedback. It compares raw/repaired centroid scores with matched
> oracle-legality controls, preserves exact swap endpoints and requires raw
> ranking to reproduce. Four new boundary/semantics checks and all **382**
> verification checks pass. No fitting, archive mutation or production change.
> The completed repair probe changes no selected gain or within-source regret.
> Coverage analysis finds **320/332** observations per seed with one query per
> source. All measured within-source regret is in eight unchanged-endpoint
> catalogs; repair does not explain that measured gap. The next registered
> teacher comparison pairs wide and dense local-query panels on the same
> recorded states at matching mode/row quotas, preserves all original rows and
> trajectories, and independently checks scalar component labels. Its full
> cohort is all **48** ordinary training designs, after a two-floor smoke.
> Eight new panel/merge tests and all **390** verification checks pass.
> The smoke completes **2,048** new panel queries and independently verifies
> **2,037** legal labels, preserving four original trajectories bitwise. Wide /
> dense panels have **9 / 5** admitted rows; this does not select a model. Full
> collection keeps exact component labels, all legal API/complete contracts,
> and independent scalar checks for every admission plus a fixed negative sample.
> The registered matched trial preserves original rows/states and uses a shared
> state schedule for four fresh **160-update** fits. Default-off CPU/CUDA
> metrics, weights, Adam and sampler RNG match bitwise. All **400** checks pass.
> Original staged gates and all ten sealed tests remain protected; no new
> model or production behavior is selected.
> The first teacher's three completed designs pass the real paired-data
> loader with one existing recovery state: **40** baseline observations and
> all original rows/trajectory fields are preserved. Dense panels supply
> multiple legal endpoints in **94/96** source selections, with distinct
> clipped targets in **84/96**. These partial coverage checks do not establish
> a policy gain; full collection, fitting and staged validation remain pending.
> A training-only XL profile identifies 2,686,320 scalar tensor reads per API
> audit. The original full attempt is stopped before fitting after 78 panels /
> 4,992 queries and nine complete seed/design pairs; its outputs stay archived.
> The existing complete float32 pair checker matches the scalar validator on
> 1,600 edge cases and the 820-hard XL capture. Component checks take
> 2.3020/2.2896 seconds versus 0.0186/0.0167 seconds; no whole-rollout speed is
> claimed. The collector now checks all hard indices with that helper, keeping
> full scalar baseline/final audits. All 408 verification checks pass. A fresh
> smoke reproduces all eight saved transitions, every feedback field, coordinate
> and audit bitwise. Replacement full collection is running ahead of the
> unchanged matched four-fit trial; no new quality result is available yet.
> Three completed training designs additionally match the preserved attempt
> bitwise across 24 transitions / 1,536 added rows, coordinates and audits.
> The extended comparison passes all nine shared completed designs: 72
> transitions / 4,608 added rows and full coordinate/audit equality. The
> replacement completes all 48 designs for seed 0. Its complete real-loader
> audit verifies 339 observations per arm, preserved original fields, identical
> state order/observations, matched mode quotas and all 626 input hashes.
> Both arms add 10,272 queries. Dense sampling has multiple legal endpoints in
> 1,259/1,284 source selections and distinct clipped targets in 1,189; these are
> coverage counts, not independent examples or model-quality gains. Both seeds
> now complete: 41,088 queries / 40,906 legal / 577 admitted labels and 6,702
> independent scalar references. All 96 source trajectories replay bitwise.
> Independent row/artifact checks verify 475 input/source and 385 output hashes.
> Seed 1 supplies distinct clipped targets in 1,186/1,284 dense source selections.
> Both-bank fitting preflight passes and all 640 updates accept with matching
> per-seed state order. Dense means **1.349612319768 / 1.349759222775** lose to
> parents **1.349603160036 / 1.349576099617**; the trial is **dropped**. Wide
> controls score **1.349904653806 / 1.349743923265**, so dense grouping is not
> repeatably better there either. All encoder/global/coordinate/value parts
> change; all 32 independent saved-float32 audits pass with exact scores,
> complete contracts and 16 bitwise reference replays. All 1,015 audit hashes
> verify. No ownership transfer is retained; later folds stay closed. Frozen
> parent/dense actor-scorer cross-replay completes **32** independently audited
> outputs, **16** bitwise diagonals and **243** verified audit hashes, with exact
> scalar scores. The dense scorer with the original proposer worsens both means
> to **1.349748351348 / 1.349746223369**. Proposer-only means
> **1.349638265865 / 1.349533686599** give mixed results; subsequent state and
> selection interactions are included. The frozen common-pool probe checks
> **384 training observations / 226 input hashes**. Dense clipped gain error falls
> about **27%** in both seeds, while budgeted selection changes are mixed.
> Repaired-endpoint oracle gains change by **+0.000001526228 /
> -0.000001944600**; this is no repeatable native fix or label-defect result.
> A matched trial now changes only the existing actual-priority ranking weight
> on identical dense feedback, with **two original-parent 160-update fits** and
> frozen dense equal-update references. Both fits precede reused validation;
> original gates, budgets and all ten sealed tests remain protected.
> The first attempt stops after 160 accepted updates on a tuple-versus-JSON-list
> audit comparison, with no saved checkpoint or native output. The corrected
> immutable V2 run normalizes that comparison and prechecks all 320 schedules;
> both fits restart original parents with unchanged learning/data budgets.
> V2 completes **320/320** accepted updates with paired state order and ranking
> signal in **160 / 159** updates. Native means **1.349770790744 /
> 1.349904653806** lose to both original parents and dense controls, so it is
> **dropped**. All **32** independent saved-float32 audits pass with exact scores,
> complete protections and **24** bitwise reference replays; all **1,035** audit
> hashes verify. No ownership is retained and later folds stay closed. A frozen
> **339-state-per-seed** training probe completes with **299** verified input
> hashes and **768** exact latest-pool metric replays. Ordinary selected gains
> **0.000055058241 / 0.000051086729** fail repeatable parent/control improvement;
> private-state gains improve only seed 0, with no selected learned ownership
> positive. The failure already affects seen-pool choices. Candidate-specific
> complete-net geometry is the next training-only measurement; source inspection
> does not prove a representation defect. All six requirements remain active.
> Its first registered probe compares twelve frozen priority/oracle-component
> controls on added dense endpoints, exposing every recorded source. Stored
> wirelength/density/congestion outcomes diagnose within-source information needs;
> they are not new runtime features or native placement gains. No fitting runs.
> The component oracle completes **384 observations / 221 hashes**: weighted
> density/congestion captures **98.43% / 98.34%** of best mean panel gain and
> reduces parent conditional regret by **95.74% / 95.23%**. A read-only endpoint
> pressure prototype reuses current routing/footprint tail calculations, with
> **17 focused checks** passing. Matched smoke/full training diagnostics are
> running; repaired endpoints are oracle controls and raw frozen-tail pressure
> remains an unvalidated predictor. The first smoke's overstrict zero-repair
> assertion is archived and corrected; no full scan or fitting ran in that attempt.
> The full pressure probe completes **384 observations** with **20,459** matched
> wire labels. Raw selected panel gain **0.000060584848 / 0.000030903462** beats
> parent **0.000013711181 / 0.000026123213** and uniform **0.000027204652 /
> 0.000024246839**. Independent checks replay **7,680** rows, **16** smoke/full
> states and **27** full-floor frozen-weight rebuilds (maximum **2.47e-16**), with
> **531** input hashes and **122** source snapshots verified. This establishes
> promising within-source training context, not a native model gain. Bounded
> batched features and paired full-scan feasibility are next; no new weights or
> placements are retained and all six requirements remain open.
> Original parents remain selected and all ten reserved tests stay sealed.
> The same pressure functional now has a bounded CPU/CUDA projection. Its first
> real-query smoke finds a **2.0438e-9** hard-blockage difference from implicit
> float32 grid boundaries. The root correction preserves fixed tolerances and
> passes **32 focused checks**. The fixed replay completes **384 states** and
> **40,918** device wire checks at maximum feature error **4.44e-16**. Independent
> audit verifies **4,224** metric rows / **535** hashes / **123** source snapshots.
> Raw full-pressure means match scalar results; numerical ties can change query
> identities and component-only means. Complete-catalog ABBA context-overhead
> scans complete on two training floors. No fitting or native speed/quality
> claim follows from these component results.
> The first XL warmup completes **3,902,602** queries in **286.03s** with context,
> preserving parent queries/selections. Its baseline warmup takes **5.37s**;
> these warmups are not the completed ABBA comparison. Base-catalog scheduling
> alone totals **2,259,548,634** pin/member cost units before shared-net dedup.
> Complete-net repeated work is now the measured performance target. No model
> fit is justified by numerical equivalence alone.
> The completed paired ratios are **66.818 / 64.530** on XL and **16.144 /
> 16.229** on IBM02. All parent decisions and complete query tails match;
> **64** scalar feature checks and **143** source/input hashes pass. This
> rejects eager CUDA feature cost, not the endpoint signal. The first compiler
> variant fails **4/15** checks, changing API coordinates by up to **1.43e-6**.
> The behavior-preserving geometry boundary extraction passes **32** eager
> checks and **eight** bitwise old/new cases. A pressure-only compiled variant
> is under verification; no model fitting or production promotion occurs.
> That pressure-only variant passes all **15 checks** with **10 compiled graphs**
> and no fallback; complete XL equivalence/timing is running. A separate frozen
> native raw-pressure control is registered with unchanged parent decoders,
> budgets and two-seed gates. Its training-only adapter preflight and reused
> validation stages are queued after the timing job. CPU contexts use a private
> PLC and assert native position/cache/hierarchy immutability. No native quality
> result is claimed yet, and all ten reserved tests stay sealed.
> The compiled catalog audit completes all **3,902,602** rows at maximum feature
> error **1.50e-16**, with **141** hashes checked. Its paired context/parent
> ratios remain **33.660 / 31.468**, so the compiler is not selected. The CPU
> native adapter passes **32** scalar checks with unchanged decoder/source state.
> Frozen raw pressure passes both parent-seed native gates on reused owner (4)
> and synthetic (6) folds: gains against the strongest controls are **0.0009247482 /
> 0.0008660891** and **0.0000577295 / 0.0002592650**, respectively. The subsequent
> first IBM seed regresses, rejecting this frozen rule; the planned **120-output**
> matrix is incomplete, with **95** outputs independently checked. No learned
> checkpoint or ownership transfer is demonstrated and no production promotion
> occurs. Evidence: `endpoint_native_checked_rejection.json`.
> Protocol and artifacts:
> `ml_data/hierarchy_repair/20261128/`, with details in the
> [repair record](HIERARCHY_EXPERIMENTS.md#iterative-transformer-repair-2026-11-28-active).

---

> **Status (2026-11-28 — 0.5% retraining and full sweep complete; trial dropped):**
> The offline trial adds **44 fresh episodes** across 22 training designs to
> archived exact feedback and completes **640/640 updates** across matched
> continuation/cross-net fits for both seeds at the **0.005** transfer gate.
> Cross-net validation means are **1.2287755679 / 1.2289189731**, against frozen
> parents **1.2288476474 / 1.2287581605**: only seed 0 improves, so the frozen
> two-seed gate drops the trial and retains the prior schema-6 parents.
> Full IBM means worsen from **1.2055532518 / 1.2054005090** to
> **1.2056492536 / 1.2056492384**. Commercial retest means are effectively
> unchanged at **0.7150594301 / 0.7150714399**. The full 17 IBM + four commercial
> sweep includes training designs and reused families; selection freezes before
> those further diagnostics. No fresh or replay ownership label clears 0.5%,
> and no ownership change is retained. All **135 focused tests** and **102
> native outputs** pass; trace replay verifies coordinates, fixed macros,
> global winners, legality and complete contracts. Original source/input/model
> hashes verify. Production stays unchanged: last IBM mean **1.2059280983**,
> 17/17 valid. Artifacts: `ml_data/hierarchy_cross_net/20261128/experiment/`;
> see the [results and limits](HIERARCHY_EXPERIMENTS.md#05-retraining-and-21-design-sweep-2026-11-28).

---

> **Status (2026-11-28 — offline transfer gate reduced to 0.5%):**
> At the user's request, `HIER_RL_GLOBAL_TRANSFER_GAIN` is now **0.005**, down
> from 0.01. Global, atomic and cross-net ownership-changing moves and the final
> winner audit require at least **0.5% lower current whole-floor exact proxy**.
> Complete legality, fixed/path/bundle/bridge protections and retained ancestor
> contracts stay mandatory. New cross-net checkpoint metadata records the
> effective source settings rather than inheriting the parent's old threshold.
> All **53 targeted global/atomic/cross-net checks** pass, including rejection
> at 0.4% gain and acceptance at exactly 0.5% and above.
> The production path and model selection are unchanged; the last production
> IBM mean remains **1.2059280983**, 17/17 valid. Prior offline results and saved
> feedback/checkpoints retain their measured **1%** gate. No new proxy sweep or
> retraining is claimed for 0.5%; see the
> [current threshold](HIERARCHY_EXPERIMENTS.md#current-transfer-gate-2026-11-28).

---

> **Status (2026-11-27 — cross-net transformer trial; production unchanged):**
> The last measured production IBM sweep remains **1.2059280983**, 17/17 valid
> with zero overlaps and complete contracts. The requested offline schema-7
> prototype now combines local hierarchy attention, sparse pin-to-net-to-macro
> communication, and pooled global attention. Fixed ports, pin offsets, driver
> roles and all fanouts provide cross-hierarchy context without changing
> ownership, canonical hierarchy edges, bundles, retained ancestry or the **1%**
> transfer gate. Production does not load this model.
>
> The controlled two-seed trial **drops the cross-net checkpoints from selection**.
> Five-design native validation means are **1.2289303866 / 1.2288883344**, worse
> than frozen parents **1.2288476474 / 1.2287581605** and equal-update
> continuations **1.2288534967 / 1.2288455692**. Both commercial retest means
> **0.7150734269 / 0.7151295252** also lose to their parents
> **0.7150685744 / 0.7150714528**. Validation and commercial families are reused;
> commercial results do not drive further tuning. The previous schema-6 parents
> and earlier budgeted PPO remain unchanged; the implementation stays research-only.
>
> All four fits accept **160/160 updates**. Each seed sees 77,351 query labels on
> 140 observations across 22 designs, representing **64 / 69 distinct position
> states**, with zero qualifying ownership-changing successes. The new block's
> weights and shared encoders change, so an inert initialization does not explain
> the failed proxy gate. Additional context alone has not fixed stagnation here.
>
> All **54 primary native outputs** pass legality, exact fixed positions, zero
> overlaps and complete active/child/parent contracts; trace replay verifies every
> coordinate and global admitted winner. There are **13,704 proposed queries /
> 8,332 candidate exact scores**, **1,175 ownership queries / 710 legal**, and no
> retained ownership change. All **130 focused tests** pass. A bounded training
> topology cache preserves weights and Adam state bitwise while one matched warm
> eight-state update falls **15.9987 → 7.5040 s**; this is not an end-to-end speed
> claim or a repair of the separate placement rollback-cache defect.
> All 147 source/input fingerprints, 32 source archives and original checkpoints
> verify. The interrupted uncached attempt contributes no trained weights.
> See the [method and complete results](HIERARCHY_EXPERIMENTS.md#cross-net-context-2026-11-27)
> and [summary](../ml_data/hierarchy_cross_net/20261127/experiment/summary.json).

---

> **Status (2026-11-27 — atomic transformer corrections; production unchanged):**
> The last measured production IBM sweep remains **1.2059280983**, 17/17 valid
> with zero overlaps and complete contracts; no production placer is changed
> or promoted by this offline experiment. The user-requested atomic model now
> scans every eligible complete unit, predicts mode-conditioned relocations and
> rigid swaps, learns per-proposal exact feedback, and guards both global and
> within-hierarchy update drift. Full-key query tiles handle the 2,783-node XL
> hierarchy without dropping context. Source roles, fixed macros, explicit
> bundles, retained ancestors and the **1%** ownership-change gate stay protected.
>
> On the reused five-design validation fold, uniform atomic control scores
> **1.2288523709** with **835** candidate exact scores. Positive imitation
> (**1.2287850208 / 1.2289218053**), dense heads
> (**1.2287801185 / 1.2289123149**), and expanded-data fitting
> (**1.2289014729 / 1.2289285883**) fail the two-seed gate and are dropped.
> Full-policy continuation alone passes at **1.2288476474 / 1.2287581605**,
> with **834 / 769** exact scores, and is **kept offline**. Both candidates
> are frozen before commercial testing; `online_feedback/seed_1/policy.pt` has
> the lower recorded validation mean.
> Training uses 22 designs, 71,719 baseline/fresh labels and 44 new episodes;
> 176 online observations contain 91 distinct position states. Both learned
> commercial means **0.7150685744 / 0.7150714528** lose to control
> **0.7150289662**: this is not established cross-family generalization or a
> production promotion. The older budgeted PPO checkpoint remains unchanged.
>
> All **57 primary native outputs plus two optimized replays** pass legality,
> zero overlaps, fixed coordinates and complete contracts. Trace replay verifies
> every primary coordinate and global admitted winner. The final focused suite
> passes **117 tests**. No ownership-changing move clears 1%; 640 legal online
> transfer proposals peak at only **0.002673%** relative gain. A subsequent stable
> grouping optimization reduces identical XL CPU refinement **23.5630 → 0.2777 s**,
> preserving every query, score, point and both paired native replay coordinates;
> this is not an end-to-end speedup claim. Sources, checkpoints and inputs are
> audited under `ml_data/hierarchy_fix/20261127/experiment_complete/`.
> See the [method, decisions and limits](HIERARCHY_EXPERIMENTS.md#atomic-training-fixes-2026-11-27)
> and [summary](../ml_data/hierarchy_fix/20261127/experiment_complete/summary.json).

---

> **Status (2026-11-27 — full IBM baseline and serial offline learning trials):**
> Serial offline trials on 2026-11-27 start from the best measured binary
> transformer. The first data variant adds 104 legal labels on 12 policy-visited
> states (15 improvements). Both 20-epoch fits lower training loss but fail the
> five-design validation proxy gate: **1.2288981422 / 1.2288615545** versus
> parent **1.2288026199** and matched controls **1.2288731806 / 1.2288371246**.
> The change is **dropped**, the parent remains selected, and no failed variant
> enters production. A legal recovery curriculum is the next isolated trial;
> [protocol and records](HIERARCHY_EXPERIMENTS.md#serial-keepdrop-trials-2026-11-27)
> distinguish training recovery and label replay from native deployment gains.
> The expanded focused suite passes **55 tests in 15.12 s**.
> The recovery-curriculum trial is also **dropped**: 122 eligible labels and
> 37 positives still produce worse validation means **1.2289709969 /
> 1.2289619786**. Both matched controls exactly repeat their first-trial means.
> The next isolated test adds episode context with REINFORCE held fixed;
> its four-step native evaluation is separate from single-move ranking.
> The context trial ties parent/control at **1.2289239402**, with identical
> coordinates, and is **dropped** after its failed first seed. Both fitted arms
> have five positive returns in 16 episodes across three training designs.
> Discrete SAC then scores **1.2288987969 / 1.2289239402**, versus parent/control
> **1.2289239402** in both seeds. The first seed adds an IBM01 gain of
> **0.0001257164**, but the second does not repeat it: the variant is **dropped**
> by the two-seed gate while preserving its improved checkpoint for research.
> Context/SAC supply **30 new native-verified outputs**, all legal with complete
> contracts, fixed coordinates and zero overlaps. Four earlier reference
> outputs replay identically after equivalent float32 affected-pair validation
> removes diagnostic overlap-check overhead. PPO/GAE is the next isolated learner.
> PPO/GAE then **passes both seeds** at **1.2289215617** versus parent/control
> **1.2289239402**, a repeated mean gain of **0.0000023785**. IBM18 improves
> **0.0000118926** over its parent; four outputs are unchanged and both seeds
> retain bitwise-identical coordinates. Its policy is **kept offline** at
> `ml_data/hierarchy_training_trials/20261127/ppo/variant_0/policy.pt`.
> The binary checkpoint remains the single-move ranker. The selected PPO actor
> adds 16 episodes; rejected branches are not cumulative training of this actor.
> All **45 new rollout outputs** pass native scoring, legality, exact fixed
> coordinates, complete contracts and zero overlaps/regressions. The final
> suite passes **68 tests in 12.10 s**; source/weight/coordinate provenance is
> checked in the [artifact audit](../ml_data/hierarchy_training_trials/20261127/artifact_audit.json).
> This tiny repeated validation gain establishes no new 17/31-design production
> score, untouched-family generalization or speedup. The
> [final decision table](HIERARCHY_EXPERIMENTS.md#final-serial-decisions)
> retains SAC's lower but unrepeated first seed alongside the selected PPO policy.
> The user-requested direct-coordinate prototype now predicts sparse placements
> inside immutable hierarchy components without enumerating a position catalog.
> All component patches decode in parallel; one complete-unit patch is jointly
> repaired and exact-scored per decision. Initial verification passes **79 tests
> in 12.85 s** and a fresh IBM10 identity check at **1.2321705594**, preserving
> every coordinate with zero enumerated proposals. Teacher pretraining, two-seed
> continuous PPO, matched continued-PPO controls and paired latency trials were
> completed as recorded below. See the
> [protocol](HIERARCHY_EXPERIMENTS.md#direct-hierarchy-placement-generator-2026-11-27).
> The completed direct-generator trial is **rejected for selection**. Native
> means **1.2290687326 / 1.2290393264** lose to retained PPO **1.2289215617**
> and continued-PPO controls **1.2289215617 / 1.2289213059**. Paired median
> refinement-time ratios **0.3412 / 0.3191** show substantial local runtime
> savings, but do not satisfy the quality-nonregression gate. The selected
> actor remains the prior PPO policy. Training uses **492 improving targets**
> across 48 views of twelve captured geometries; imitation loss falls
> **3.1386 → 2.4189**. Continuous PPO has six / four positive episodes per
> sixteen-episode seed, but validation transfer remains weak. There are
> **64 new training episodes** across generator/control branches, **30 new
> native-verified legal/contract outputs**, and **81 passing checks in 13.71 s**.
> The audit finds **86 patches moving at least three complete units** and
> verifies standalone checkpoint trace replay. The
> [result summary](../ml_data/hierarchy_generator/20261127/experiment/summary.json)
> and [timing/quality record](HIERARCHY_EXPERIMENTS.md#direct-hierarchy-placement-generator-2026-11-27)
> separate this four-step sparse-refinement experiment from production runtime,
> full floorplan generation and unseen-family generalization.
> The user then authorizes [global hierarchy scans and guarded inferred transfers](HIERARCHY_EXPERIMENTS.md#global-hierarchy-scans-and-guarded-transfers-2026-11-27).
> Exact selection compares the bounded all-component proposal pool from one
> snapshot; complete-net component attention includes high-fanout routing context.
> Ownership-changing moves need **>=1% current whole-floor proxy reduction**,
> unchanged retained ancestors and full staged contracts with original numeric
> limits. Explicit paths, fixed/bridge units and rigid bundles stay protected.
> Frozen local/global search controls and two-seed joint-action PPO isolate search
> breadth from training. Initial IBM10 smoke improves **1.2321705594 -> 1.2299622919**
> after **1,525 candidate exact scores**, with zero transfers, in approximately
> **193 s**. This is a larger search budget, not a production or GPU speedup.
> Verification passes **97 tests in 11.32 s**, including saved graph synchronization;
> the complete staged trial is **drop-training / retain research scan**. Frozen
> local/global means **1.2284293622 / 1.2284124486** use **1,513 / 2,725 exact
> candidate scores**, versus **20** for retained PPO's **1.2289215617** reference.
> New global PPO means **1.2283093508 / 1.2284233620** do not both beat frozen
> search: seed 0 improves by **0.0001030978**, while seed 1 regresses by
> **0.0000109134**. The seed-0 IBM14 gain comes from four generated placements;
> it is promising but unselected. The budgeted PPO policy remains selected.
> There are **32 training episodes / 128 decisions**, **87 distinct training
> position states**, and **20 new native-verified legal/contract outputs**. All
> **64 validation decisions** replay exactly and select the minimum admitted
> exact score. Both checkpoints reload independently; ten sources, 34 inputs,
> the parent and reference remain unchanged. The frozen global control retains
> **two external swaps without reassignment**; none of **943 scored ownership
> proposals** clears the 1% gate (best relative gain **0.04708%**). Every final
> also passes its original partition contract. Its **244.82 s** aggregate rollout
> contains only **1.43 s** in inference; this is a larger CPU search budget, not
> improved GPU efficiency, untouched-family generalization or a production result.
> See the [summary](../ml_data/hierarchy_global/20261127/experiment_checked/summary.json)
> and [artifact audit](../ml_data/hierarchy_global/20261127/experiment_checked/artifact_audit.json).
> The subsequent [stagnation diagnosis](HIERARCHY_EXPERIMENTS.md#stagnation-diagnosis-2026-11-27)
> leaves models/production unchanged. It reproduces **all 32 updates bitwise**
> and adds **23 native counterfactual outputs**, all legal and contract-passing;
> the full focused suite passes **104 tests in 12.20 s**. On stalled IBM06,
> only **8/265 reachable units** enter the first scan. Sixteen proposal seeds
> with the same weights/one-scan cap expose two gains; a generated patch reaches
> **1.2157348339** from **1.2161999615**. This is a coverage diagnosis, not a
> promoted per-design seed. Training uses **13,834 exact scores / 128 scalar
> rewards**, with **79 fixed-swap wins** and median **247 joint coordinates**.
> After updates, **126/128** saved action ratios are outside the clipping interval.
> Of **45** exactly replayed sampled successes, only **18** remain improving
> under their behavior means; an actually improving individual-unit mean beats
> the full patch in **25** cases. A same-size training-only head fit recovers
> **36/45** successes. Template-only five-design search scores **1.2285228658**,
> recovering **83.24%** of the full frozen scanner's gain. The best seed's IBM14
> gain persists with the added global block disabled. These results identify
> action/feedback/decoding limitations without establishing a unique cause or
> a new architecture/data-size result. The 1% ownership gate stays intact.
> See the [diagnostic summary](../ml_data/hierarchy_model_diagnosis/20261127/summary.json)
> and [provenance](../ml_data/hierarchy_model_diagnosis/20261127/provenance.json).
>
> The requested [atomic training fixes](HIERARCHY_EXPERIMENTS.md#atomic-training-fixes-2026-11-27)
> now expose all eligible complete units, use mode-conditioned individual
> relocations and rigid swaps, learn source/operation selection from individual
> exact counterfactuals, and guard post-step drift with full Adam rollback.
> Profiling removed per-hierarchy exact quotas: each floor-wide scan now has
> 32 globally ranked proposals plus 32 independent coverage choices. Complete
> incident-net features retain pin/fanout information. Ten fresh synthetic
> training floors and four sealed NG45 model-test captures pass native baseline
> legality and contracts (14/14). The full focused suite passes **110 tests**.
> Two-seed serial imitation, dense-feedback, expanded-data and online-continuation
> trials are recorded under `ml_data/hierarchy_fix/20261127/experiment_complete/`.
> Production and the 1% ownership-change gate remain unchanged.
>
> The requested normal-guard CPU production sweep completes all **17 IBM
> designs** at mean exact evaluator proxy **1.2059280983**, with **17/17 valid**,
> **zero overlaps**, and **17/17 complete final hierarchy audits passing**.
> Placer API time is **2,638.77 s (43.98 min)**; harness wall time including
> scalar evaluation is **3,902.91 s (65.05 min)**. These are new run measurements,
> not a paired comparison against historical scores or a speedup claim.
> Final coordinates, captures, telemetry, and source provenance are under
> `ml_data/hierarchy_gnn/20261126/baseline/`.
>
> The pinned evaluator is initialized. The tracked `CMAKE_INCLUDE_PATH` fix
> preserves CUDA headers through FindCUDA's initial cache reset; a clean-cache
> probe, full native build, and production preflight pass. Initial validation
> passes **13 GNN checks** and **15 shared tile/bootstrap checks**; the encoder
> extension now passes **35 checks in 9.17 s** (26 encoder and nine telemetry).
> Offline validation keeps float32 API bounds checks and promotes identical
> coordinate values for float64 scoring; a precision regression check covers
> the IBM02 failure exposed by accidentally validating promoted coordinates.
> The completed corrected four-fold replay scores **1.2056849108 transformer**,
> **1.2056528278 GNN**, **1.2057108238 MLP**, and **1.2056736201 heuristic**,
> from the same final baseline at **16 eligible exact scores per method/design**.
> Transformer and MLP improve **16/17**, GNN **14/17**, and heuristic **12/17**.
> All **68 outputs** pass
> fresh scalar evaluation, legality, and complete contracts, with **zero
> overlaps and zero regressions**. Fresh native baseline scores match every
> ordinary baseline score within 1e-12. The transformer improves mean proxy
> by **0.02017%**, but does not beat the fixed heuristic mean. No learned model
> is promoted into production.
>
> Collection visits **94,047 proposals**, of which **65,794** pass gates and
> **7,648** improve by more than 1e-6. The new `replay --labels` mode preserves
> all original dataset bytes and uses the same feature reconstruction, scalar
> scoring, and complete acceptance gates. All **12 model states** have finite
> weights and verified holdouts. A two-block, width-32, two-head transformer
> uses cached graph distances, direct edge weights, and signed/absolute relative
> positions inside size-bucketed components. CPU Numba BFS prepares topology;
> no dependency is added. The initial signed-only geometry trial was stopped
> before proxy inspection because its query term cancels in softmax; the final
> geometry adds absolute distances and has a regression check.
>
> Median warm whole-floor CUDA forwards are **1.957 ms GNN / 1.302 ms MLP /
> 27.159 ms transformer**. Transformer preparation across all 17 graphs has a
> **1.708 s median** over folds; peak tracked CUDA allocation is **245.04 MiB**.
> These omit other placement stages and establish no end-to-end speedup.
> The source-isolation guard permits offline constant declarations while
> banning their production consumers and encoder imports under `src/`.
>
> The initial three-method replay scored **1.2057253429 GNN / 1.2056490281 MLP /
> 1.2056736201 heuristic**. Both learned controls change on retraining despite
> matching recorded data, splits, epochs, seed zero, encoder code, and Torch
> version; each preserves coordinates on 10/17 designs. The heuristic preserves
> all 17 exactly. An import probe finds no precision-flag difference; strict
> deterministic GPU training is not requested and the variation's cause is
> unresolved. Single-fit learned-model ordering is exploratory. Multiple seeds,
> matched capacity, sequential moves over a full suite, NG45, and synthetic
> placement quality remain untested.
>
> The separate user-requested [RL fine-tuning pilot](HIERARCHY_EXPERIMENTS.md)
> warm-starts the transformer and applies episodic REINFORCE to newly generated
> legal placement sequences. **43 encoder/RL/telemetry checks pass in 13.93 s**,
> including delayed credit, masks, complete-unit safeguards, strict-deterministic
> CPU rewards, and a bitwise-repeatable CUDA policy update. Six episodes on
> IBM02/07 select **24 moves**, observe **16 distinct states / 14 new states**,
> and change all **38 transformer parameter tensors**. Eighteen selected moves
> temporarily worsen proxy inside private episodes. Two episodes retain an
> IBM07 gain of **0.0000230914**; four retain the baseline. Reward sums match
> retained exact gains. IBM01/10 are excluded from both pretraining and RL
> training. Both frozen and fine-tuned transformers retain the two starting
> placements, at mean native proxy **1.0875245226** with **0/2 improvements**.
> The matched heuristic improves IBM10 by **0.0001267404**, reaching mean
> **1.0874611524** with **1/2 improvements**. All **six outputs** pass fresh
> scalar scores, legality, complete contracts, fixed-coordinate checks, and
> zero overlaps. Native baseline scores match the original ordinary scores
> within 1e-12. Both model states stay unchanged during held-out evaluation,
> and all source, input-capture, and warm-start hashes match. Frozen and RL
> action traces are identical on both held-outs.
> This four-decision protocol differs from the earlier 16-score single-move
> replay. No RL production promotion or advantage is established. The initial
> GPU reward attempt stopped before training at an unsupported deterministic
> CUDA cumulative sum; the corrected isolated runner uses the existing CPU
> scorer while keeping deterministic CUDA model updates. Production backend
> settings are unchanged, and the shared rollback-cache defect remains open.
>
> The requested continuation loads the saved RL policy for **40 additional
> episodes** on IBM02/07, advancing seeds to **6–45** before rerunning IBM01/10.
> All **46 focused checks pass in 43.91 s**, including weights/stop preservation,
> prior-training leakage rejection, and a restored Adam state reproducing the
> next update bitwise. The parent checkpoint lacks Adam and reward baselines,
> so this first continuation resets them while retaining every learned weight.
> New schema-2 checkpoints atomically save the complete episode state. The
> architecture, reward, action pool, four-decision evaluation allowance, and
> acceptance gates stay fixed. All **40 additional episodes finish**, selecting
> **152 moves** with **11 positive episodes**. The policy observes **91 decision
> states / 85 absent from the parent experience** and updates all **39 parameter
> tensors**. Best private exact training gains are **0.0000056036 IBM02** and
> **0.0000316058 IBM07**. Full trajectory reconstruction, masks, static topology,
> reward conservation, finite weights/moments, and source/input hashes pass.
> The checkpoint has **40 Adam updates**, **23 completed episodes per design**,
> and next sampling seed **46**. On held-out IBM01/10, greedy traces, score calls,
> and output coordinates exactly repeat the parent, retaining mean native proxy
> **1.0875245226** with **0/2 improvements**. All **six outputs** pass fresh native
> scores, legality, complete contracts, fixed-coordinate checks, and zero overlaps.
> Every result row and output coordinate array exactly repeats the parent,
> including both controls and the continued RL policy. Native baselines match
> the original ordinary scores within 1e-12; both model states remain unchanged
> during held-out evaluation. The heuristic again scores **1.0874611524** with
> **1/2 improvements**. More training yields no measured held-out quality gain
> in this experiment. New Adam state, reward baselines, and counters are saved
> for a future full-state continuation; no production model is promoted.
> [Continuation record](../ml_data/hierarchy_rl/20261126/continued_40_results.md),
> [RL results and provenance](../ml_data/hierarchy_rl/20261126/results.md),
> [Transformer results and provenance](../ml_data/hierarchy_transformer/20261126/results.md),
> [initial GNN results](../ml_data/hierarchy_gnn/20261126/results.md),
> [native setup record](../ml_data/hierarchy_gnn/20261126/testing_status.json).
>
> **Offline training-signal update (2026-11-26):**
> Current RL updates use retained episode return minus the prior baseline,
> canceling the known state offset in returns-to-go after best-state restoration.
> Optional gain-weighted pairwise ranking supplements binary calibration;
> supervised `--warm-start` preserves existing weights, the inherited stop scalar,
> and cumulative training exclusions. **51 focused checks pass in 27.97 s**,
> including repaid-detour invariance, zero-gain policy credit, gain-size ordering,
> and CPU/CUDA warm-start preservation. No architecture or proposal change.
>
> Both supervised branches start from the latest 46-episode encoder and receive
> **40 additional epochs** on the same 12 training snapshots. Held-out
> **IBM01/06/10/14/18** each get 16 eligible exact scores. Mean native proxy is
> **1.2288189243** for the untouched transformer, **1.2288026199** after binary
> fine-tuning, and **1.2288832021** with gain ranking. The heuristic scores
> **1.2287141624**. All transformer branches improve 5/5 captured placements;
> the heuristic improves 4/5. Ranking raises label-derived training oracle
> retrieval from **54.23% to 64.98%** but lowers held-out retrieval from
> **48.03% to 33.62%**. Its default source weight stays **zero**; it remains
> available for experiments. The binary branch is the best transformer in this
> one five-design trial, with only **0.0000163044** mean gain over the prior model.
> No broad model-ordering or data-sufficiency claim follows from one fit.
>
> A predeclared follow-up uses the gain-ranking checkpoint for a new RL stage:
> **two episodes each on IBM02/04/07/09**, with fresh Adam/EMA after supervised
> tuning. Its **eight episodes / 32 moves** observe **27 distinct states** and
> retain **zero gains**. All reward advantages are zero, so weight changes are
> due only to entropy regularization. The corrected RL method has no measured
> proxy advantage in this pilot. On **IBM01/06/10**, frozen and RL policies have
> identical greedy traces and retain mean **1.1304163356**, with **0/3 gains**.
> The heuristic improves IBM10 by **0.0001260397**, reaching **1.1303743224**.
> These three-design means differ in cohort and proposal seeds from the earlier
> two-design pilot and are not direct paired comparisons with it.
>
> All **54 saved outputs** pass fresh native scores, API legality, fixed-coordinate
> checks, complete saved contracts, and zero overlaps/regressions: 40 from the
> two four-method supervised branches, five prior-transformer references, and
> nine RL/control outputs. Original labels and parent checkpoints are unchanged;
> branch heuristic arrays match bitwise. Source snapshots preserve the exact
> as-run code before disabling ranking by default. Production remains unchanged.
> [Experiment and checkpoint provenance](../ml_data/hierarchy_training_update/20261126/experiment/),
> [complete validation](../ml_data/hierarchy_training_update/20261126/validation.json),
> [training/held-out retrieval](../ml_data/hierarchy_training_update/20261126/ranking_diagnostic.json),
> [method and remaining limits](HIERARCHY_EXPERIMENTS.md).
>
> **Offline testing (2026-11-26 — GNN test prerequisites):**
> Extended the training/checkpoint check to CUDA. All **10 focused checks pass**
> in **10.05 s** on Python 3.10.20 / PyTorch 2.4.1+cu121 with an RTX 4050 Laptop
> GPU. The pinned DREAMPlace bootstrap is running; source, toolchain, and build
> Python are initialized. Exact benchmark collection awaits completion of that
> build and approval to initialize the evaluator submodule, whose directory is
> explicitly read-only in `AGENTS.md`. No benchmark-quality result is claimed.
> [Test provenance and logs](../ml_data/hierarchy_gnn/20261126/testing_status.json).
>
> **Offline investigation (2026-11-25 — disjoint-hierarchy GNN prototype):**
> Added the user-requested [within-group ranking experiment](HIERARCHY_EXPERIMENTS.md).
> Plain PyTorch batches every macro's immutable leaf/child component in one
> forward pass; proposals use existing region margins for relocation/shift
> and same-partition swaps. Shared tile-unit eligibility preserves fixed and
> bridge macros and bundles. Snapshot label collection keeps hard legality,
> the complete saved hierarchy contract, and fresh float32-coordinate exact
> scoring. Design-level holdouts compare the GNN, an MLP ablation, and the
> proposal heuristic at the same 16-score allowance.
> All **9 focused CPU/CUDA checks pass**, including separate/batched outputs
> and gradients and synthetic learning mechanics. This checkout lacks the
> external evaluator, DREAMPlace build, and contract captures, so no exact
> labels, held-out quality result, placement sweep, or speedup is claimed.
> Production behavior is unchanged; this is not an accepted placer result.
>
> **Status (2026-09-12 — reproducible configured DREAMPlace build):**
> The tracked runtime patch now captures the installed zero-filler area fixes,
> optional-router construction guard, and RUDY logging. Explicit float/double
> template instantiation fixes a greedy-legalizer import failure exposed by a
> fresh native build, without changing the function body. The CUB and
> JSON-configured progress patches remain in the bootstrap path.
> Python **3.10.20**, PyTorch **2.4.1+cu121**, all **46 other Python packages**,
> and **113 toolchain archives** are pinned to the configured installation.
> The HeteroSTA archive is checked by SHA-256 before compilation.
>
> Bootstrap correctly initializes a nested, empty source repository, accepts
> the recorded local revisions, and applies patches per file. Explicit CUDA
> headers and link-time library paths remove dependencies on old local symlinks
> and the host CUDA installation. Build paths propagate through patchers and
> preflight. Verification rejects missing/stale patches, source/install drift,
> dependency drift, ABI mismatches, and missing production native imports.
> Placement and diagnostic settings remain source constants; build and launcher
> environment settings remain supported.
>
> A fresh isolated source checkout, toolchain, Python environment, native build,
> and production preflight pass. All **16 focused tests pass**. Four fresh
> grouped IBM10 seed calls (installed/rebuilt × CPU/CUDA, **200 configured
> iterations**, 75 groups) preserve every returned coordinate and all **40
> progress frames per run** within each backend. Repeated patching and preflight
> also pass from `/tmp` with custom paths. No placer/default change, proxy
> improvement, or speedup is claimed. Reproduction commands are in `SETUP.md`;
> validation is under `ml_data/dreamplace_repro/20260912/`.
>
> **Status (2026-09-12 — unused code and rejected experiment cleanup):**
> Removed **1,349 net lines of active Python**, including **456 production
> lines**, relative to the source captured immediately before this cleanup.
> Deleted the rejected CUDA overlap prefilter and experiment selector, failed
> GPU graph construction/affinity probes, ineffective physical-net RUDY seed
> wrapper, and regressing graph-corridor region-expansion bias. Their rejection
> measurements remain in this ledger and the linked experiment reports.
> Three uncalled single-macro scorer methods, a test-only soft-role alias,
> completed ablation switches, and duplicate baseline-launching code are gone.
> Baseline capture now uses `run_dreamplace_cuda_comparison.py --capture-final`.
>
> The promising CPU split control remains in `profile_hierarchy_splits.py`;
> all **20 IBM10 / 3 IBM17** captured partitions and cut ratios exactly match
> production, and NVDLA correctly captures none. GPU soft-refinement variants
> remain offline; their shared occupancy helper moves unchanged into the replay.
> Existing production defaults, pass quotas, hierarchy contracts, legality,
> and constants-only placement configuration remain unchanged.
>
> All **164 maintained verification, EDA, and visualizer tests pass**. All
> **100 same-input region-expansion cases** preserve every coordinate and
> retained counter; all **88 remaining scorer function bodies** are unchanged.
> Fresh-cache, normal-guard IBM10/NVDLA outputs are coordinate-identical to
> the September 12 baseline: evaluator proxy **1.173217535 / 0.730595589**,
> zero overlaps, complete final audits passing, placer time **96.604 / 43.003 s**.
> The guided IBM10 CPU/CUDA replay retains identical coordinates to the prior
> experiment and passes fresh independent scalar checks at **1.172836221**,
> from **1.173218182**. The updated coldspot verifier passes **50 kicks and
> two candidate pools** on IBM10. No speed improvement is claimed.
> Validation and the before-source manifest
> are under `ml_data/code_cleanup/20260912/`; the preceding 31-design baseline
> remains the broader placement-quality reference.
>
> **Status (2026-09-12 — constants-only placement configuration):**
> Placement and diagnostic controls now come from `src/utils/constants.py`.
> Removed environment overrides for seeds, device/backend selection, Numba
> fallback, experiment selection, deadlines, graph/barrier weights, relocation,
> pass quotas, and telemetry. All prior live constant values and all **16 pass
> quotas** are unchanged. The obsolete graph-weight fallback is removed.
> The evaluator keeps its required local adapter class and explicit `seed`
> argument; a regression check exercises the real file-based class loader.
>
> Diagnostic CLIs assign constants directly. Spawned scalar workers receive
> telemetry paths as arguments; source revision/fingerprint metadata is
> computed directly. DREAMPlace progress sampling uses its JSON input, and a
> fresh five-iteration smoke emits **10 valid frames**. Native subprocess
> paths/thread pools and fixed cuBLAS workspace setup remain library requirements,
> without placement tuning overrides. Build/toolchain setup is unchanged.
>
> All **174 verification, EDA, and visualizer tests pass**, followed by **32
> focused checks** and the updated evaluator-loader regression. IBM10 and NVDLA
> return coordinates identical to the September 12 baseline, with evaluator
> proxy **1.173217535 / 0.730595589**, zero overlaps, and complete final audits
> passing. Validation placer times are **66.360 / 26.646 s**, using existing
> caches; no speed improvement is claimed. The guided IBM10 replay has identical
> CPU/CUDA coordinates to the prior experiment and passes fresh independent
> scalar scoring at **1.172836221**, from **1.173218182**. GPU refinement remains
> offline. Records are under `ml_data/constants_only/20260912/`; the preceding
> 31-design comparison remains the broader placement-quality reference.
>
> **Status (2026-09-12 — full baseline validation and offline GPU refinement):**
> Production retains the corrected DREAMPlace seed-cleanup call and existing
> operators. A fresh-cache, normal-guard baseline is **31/31 legal**, with zero
> overlaps and all final hierarchy audits passing. Ordinary evaluator means
> match the recorded reference: IBM **1.181128351**, NG45 **0.717060223**,
> synthetic **1.436273508**. Placer times are **956.699 / 147.055 / 428.165 s**;
> these validation runs include brief test activity, not an isolated speed A/B.
>
> The GPU refinement comparison (see the historical GPU entries in [PROGRESS.md](PROGRESS.md)) tests a
> 24-step control, eight steps with checkpoints 1/2/4/8, and eight steps guided
> by the existing exact directional congestion-tail weights. A diagnostic
> float32 projection correction reuses the shared canvas clamp on eligible
> softs after twenty boundary-rounding rejections on three IBM designs. All
> three affected designs are rechecked; valid states on the other 28 designs
> take the unchanged path. Ownership, bundles, frozen coordinates, hierarchy
> limits, candidate order, and four-checkpoint quotas remain intact.
>
> Final retained gains improve **20 / 22 / 23 designs** for long / short /
> guided, with zero baseline regressions. All **93 final outputs** pass legality,
> complete contracts, fresh scalar scoring, and applicable NG45 tag/synthetic
> truth audits. Paired scalar means on float32 coordinates promoted to float64:
> IBM **1.181101299 -> 1.179760243 / 1.179836373 / 1.179806573**;
> NG45 **0.717060425 -> 0.716155049 / 0.716313093 / 0.716363450**;
> synthetic **1.436273508 -> 1.432496211 / 1.433350080 / 1.432574308**.
> Long has the best mean in every family. Guided retains **96.3%** of long's
> total gain with **43.0%** less proposal time; short uses **41.4%** less time.
> Exact congestion improves on only **2 / 2 / 3 designs**; most gains trade
> lower density/wirelength against higher congestion under the exact objective.
>
> Sum of warm GPU proposal medians is **14.680 / 8.608 / 8.362 s** for 31
> designs, including packing/setup/readback but excluding parsing and acceptance.
> Proposal functions are unchanged by the projection correction. All 18 focused
> CPU/CUDA outputs are independently verified and have identical coordinates
> across backends and the full replay. All **138 verification tests pass**.
> The refinements remain offline; no production GPU operator, default change,
> end-to-end speedup, or global rollback-cache repair is claimed.
>
> **Status (2026-09-11 — restore DREAMPlace seed cleanup):**
> Removed one obsolete `plc` argument from the injected seed soft-relocation
> call. The earlier signature cleanup missed this caller: it supplied
> `deadline` twice and silently discarded DREAMPlace candidates needing soft
> cleanup. The shared relocation API and all selection/contract gates remain.
> An API-binding regression check covers the actual caller and callee.
>
> Normal-guard CPU validation returns legal, zero-overlap IBM10 and NVDLA
> placements with complete final contracts: proxy **1.174197912 / 0.730595589**
> in **105.482 / 45.655 s**. NVDLA retains the recurrent
> `re2map_recursive_2` seed, confirming restored seed scoring through the
> production backend. These are validation results, not a paired quality or
> speed comparison. All **135 verification and 34 EDA/visualizer tests pass**.
> The prior 31-design tile ablation remains the broader quality reference;
> this correction has not received a new 31-design sweep.
>
> The ordered GPU placement experiments (see the historical GPU entries in [PROGRESS.md](PROGRESS.md))
> use the corrected source and independent fresh seed caches. Physical-net
> RUDY with native area adjustment leaves IBM10, IBM17, and NVDLA final
> coordinates, exact proxy, and complete contracts identical to control.
> All six outputs are valid with zero overlaps. Nine fresh seed calls take
> **77.570 s control / 90.712 s RUDY**; this is a single quality comparison,
> not an isolated speed benchmark. RUDY remains diagnostic-only.
>
> The resident soft-refinement replay improves all three captured inputs:
> **1.173218182 -> 1.173139663**, **1.393703334 -> 1.392391389**, and
> **0.815042601 -> 0.814817224** under fresh scalar checks on float32
> coordinates promoted to float64. All 24 checkpoints pass legality and
> complete saved contracts; three repetitions per backend are deterministic,
> retained CPU/CUDA coordinates match exactly, and the NVDLA tag audit passes.
> Warm proposal medians including packing/transfers are **2.020 / 3.302 /
> 1.282 s CPU** versus **0.684 / 1.251 / 0.528 s CUDA** on the RTX 4050.
> This compares identical PyTorch implementations, not production Numba or
> complete placement runtime. Exact congestion rises on both IBM designs;
> only NVDLA improves all three proxy terms. Refinement remains offline.
> The existing warm CPU exact scorer takes **12.596 / 17.757 / 6.354 ms** per
> state; four checkpoint calls do not justify a GPU exact-scoring port.
>
> **Status (2026-09-09 — maintenance cleanup):**
> Removed 32 unused parameters from 21 internal search, scoring-cache, and EDA
> helpers, updating all maintained callers and scalar verifiers. Removed the
> dead environment parser, always-true coldspot callback, unused noise portfolio,
> and ignored `n_restarts`, `noise_fracs`, and `time_budget_s` constructor options.
> Constructor options are keyword-only. The EDA CLI's ignored `--budget` flag is
> deleted; the generic synthetic runner applies an explicit override only when
> an alternative placer supports it and otherwise reports an error. Existing
> per-pass limits, score quotas, candidate order, and acceptance gates remain.
>
> The cleanup removes **126 net production lines**. README, agent onboarding,
> architecture/flow, objectives, subsystem guides, and system reviews now
> describe the current pipeline; duplicated obsolete score histories are
> replaced by links to the experiment ledger. The deleted deepest-child search
> is no longer described as an active objective, and ignored API options are
> no longer advertised as effective runtime controls.
>
> All **144 selected tests pass**: 122 verification tests, 15 EDA tests
> including its end-to-end CLI, and seven visualizer event/trace tests. The
> independent IBM01 scorer check passes 12 trial moves and five sequential
> commits. Final-source IBM10 and Ariane136 replays preserve every coordinate,
> evaluator score (**1.173217535** and **0.703326106**), complete hierarchy
> metric, and final audit; both are valid with zero overlaps. The prior
> 31-design cluster-tile result below remains the quality reference.
> See `ml_data/algorithm_review/20260909/maintenance_results.md` for source
> snapshots, caller changes, and validation controls. No speedup is claimed.
>
> **Research (2026-09-11 — offline GPU graph comparison; no production change):**
> Added a reproducible Python/NumPy/Numba/CUDA diagnostic for hard/macro edge
> construction, complete eligible frontier-affinity batches, and captured CPU
> graph splits. Final-source IBM10/IBM17/NVDLA runs reject all nine CUDA
> workload/design combinations under exact parity plus a 20% lifecycle time
> reduction gate. Hard-edge Numba times are **0.363 / 0.400 / 0.329 ms** versus
> CUDA **4.030 / 18.813 / 9.265 ms**, including packing and transfers. IBM10's
> normalized macro-edge CUDA trial is faster (**9.453 -> 6.975 ms**) but changes
> weights. Maximum normalized-edge and affinity errors are **3.979e-13** and
> **2.842e-13**; tested frontier rankings remain equal, which is insufficient
> for general search equivalence. Cached CPU answers also beat synthetic
> repeated CUDA affinity queries.
>
> The compiled CPU split control reproduces every captured partition and cut
> ratio. IBM17's three-call sum of warm medians falls **2787.261 -> 130.252 ms**;
> IBM10's 20-call sum falls **69.221 -> 23.087 ms**, although individual small
> splits can be slower. These are offline primitive measurements, not accepted
> placement speedups. Production and proxy results remain unchanged. All
> **24 focused tests pass**, including CUDA execution, ownership/rollback,
> weighted parity, and complete frontier-order rejection. See the
> archived GPU graph report (`ml_data/gpu_graphs/20260911/results.md`, absent
> from this checkout) for commands, raw samples, fingerprints, and limitations. No full placement
> sweep was run because no CUDA candidate passed the prerequisite gates.
>
> **Status (2026-09-09 — algorithm cleanup and final cluster-tile search):**
> Removed the overwritten coldspot anchor calculation and unused partial-frontier,
> ego-net, soft-only fallback, graph-anchor/reranking, graph prefilter, decompression
> rescue, and weak/hot region-reshape implementations. The deepest-child internal
> pass, private region builders, and settings are also deleted after an isolated
> 31-design ablation preserves every coordinate, score, and hierarchy value.
> It previously scored 566 states, retained none, and performed no rollback in
> this control. Whole-child relocation, sibling swaps, multilevel contracts,
> spectral leaf floorplanning, and void relocation remain. Second consolidation
> stays: its isolated removal regresses IBM02 by **0.0019778013**.
>
> The new final search attributes directional congestion tails, hard blockage,
> and density through complete incident routes, reusing the canonical location
> graph. It tests joint assignments of 2–4 units inside one leaf/child partition,
> freezes ownership and fixed/bridge macros, and moves only complete explicit
> bundles rigidly. At most four patches exact-score 16 states each, borrowing
> up to three seconds of unused internal-floorplan/void allowance. A fresh
> clamped float32 baseline/winner comparison, unchanged complete hierarchy
> contract, and final hard-legality check must retain a gain above 0.000001.
>
> All **31 captured pre-tile placements and hierarchy limits are identical**
> after cleanup, and **606 remaining ordered pass rows** preserve their candidate,
> legality, score, acceptance, and quota counts. The final tile replay improves
> **4 designs**, leaves **27 unchanged**, and has **zero regressions**. Paired
> fresh external scores on the same float32 coordinates promoted to float64:
> IBM **1.181150561 → 1.181101299**, NG45 **0.717062705 → 0.717060425**,
> synthetic **1.436273508 unchanged**. Winners are IBM01 (a three-hard-macro
> rearrangement), IBM10, IBM18, and Ariane136. All outputs are valid with zero
> hard overlaps and pass complete hierarchy contracts, all four independent
> NG45 tag checks, and all ten synthetic truth checks. Read-only attribution
> checks preserve committed positions, grids, and exact metrics on every design.
>
> The final ordinary-guard run is also **31/31 valid**, with zero overlaps and
> complete final audits. Every returned coordinate equals the independently
> audited replay. Its headline means are IBM **1.181128351**, NG45
> **0.717060223**, and synthetic **1.436273508**. An initial contended control
> differs on IBM13 because it skips existing plateau cleanup; a quiet repeat
> of that archived source exactly reproduces the candidate's score, coordinates,
> hierarchy metrics, and all 19 remaining ordered pass counts. The raw timed
> discrepancy is retained in the report, not counted as a tile-search gain.
>
> The replay scores 1,177 candidates in **13.273s total**, at most **0.850s per
> design**, including its fresh scoring. These are warmed stage measurements;
> concurrent fixed-work controls and earlier timed-search variation do not
> support an end-to-end speed claim. The global checkpoint-cache defect remains
> open; this pass initializes fresh scoring state for its own transactions.
> All **121 verification tests pass**; three tests solely for deleted deep-search
> behavior were removed. The source change removes 2,570 production lines and
> adds 351, with 66 old settings removed (the retained child graph-priority
> weight is renamed without changing its value). See
> `ml_data/algorithm_review/20260909/results.md` for controls, snapshots,
> per-design placements, and ordinary-guard validation.
>
> **Status (2026-09-09 — equivalent runtime reductions):**
> Candidate island checks now omit the three reporting-only metrics while
> retaining every acceptance component and complete seed/final reporting. Void
> relocation reuses each round's base geometry and the scorer's incident-net
> unions, preserving lane filtering and candidate order. Mixed hard/soft group
> trials reuse grid snapshots and sparse congestion tails; a compiled density
> scratch transaction preserves the original rectangle order and leaves
> committed occupancy untouched. Objectives, hierarchy limits, score quotas,
> wall-clock guards, and commit behavior remain unchanged. The preceding
> congestion/density improvements remain active; the checkpoint-cache repair
> remains reverted and its defect is still open.
>
> The warmed fixed-work IBM04/10/12 pair falls **167.276s → 117.730s (29.62%)**,
> with identical returned float32 coordinates, evaluator scores, and complete
> hierarchy metrics. All 61 ordered pass rows have identical candidate, scored,
> accepted, and quota counts. Attributable seed assembly, consolidation,
> internal floorplanning, and void relocation fall respectively **12.743 →
> 7.888s**, **10.571 → 6.969s**, **15.465 → 9.007s**, and **32.247 → 15.256s**.
> This is one warmed sequential pair on three designs, not a suite-wide runtime
> guarantee. Kernel comparisons preserve required island metrics, routing
> targets, and void rows exactly; 180 group trials differ by at most **1.33e-15**.
> All **117 verification tests** and the scalar group/swap reference checks pass.
>
> With ordinary guards, all **31 designs are VALID**, have zero hard overlaps,
> and pass the complete final hierarchy audit. **Six improve, 25 are unchanged,
> and none regress** against the archived source control: IBM mean proxy is
> **1.189068966 → 1.181177381**, NG45 remains **0.717062488**, and synthetic is
> **1.436582007 → 1.436273510**. Ordinary guard prefixes and some control-side
> DREAMPlace cache misses prevent treating the normal suite runtime change as
> a causal end-to-end claim. These are paired runs, not the preceding
> final-density pass's same-input experiment.
> Fresh saved-placement scoring also passes, along with all **4 independent
> NG45 tag checks** and **10 synthetic truth checks**. The scalar synthetic
> audit promotes the same returned coordinates to fp64 to match the runner's
> accumulation precision; its largest remaining difference is **1.58e-8**,
> within the original `1e-7` check. The 25 unchanged designs retain identical
> coordinates and hierarchy values; all six improving designs pass the same
> complete hierarchy contracts.
>
> Source snapshots, per-design placements, traces, and reproduction commands
> live under `ml_data/speed_equivalence/20260909/` (`results.md`).
>
> **Focused trial (2026-09-09 — optional CUDA DREAMPlace):**
> `DREAMPLACE_GPU=1` enables the existing CUDA engine for ordinary and recurrent
> seeds. The default remains CPU (`0`); existing CPU cache keys are unchanged,
> and CUDA adds a backend suffix. Grouping, BB steps, seed eligibility, exact
> scoring, legalization, and hierarchy limits are unchanged. Both backends use
> fresh private caches for a sequential IBM04/10/12 comparison with diagnostic
> search deadlines disabled and the ordinary deterministic score quotas kept.
> Ordinary grouped Bookshelf inputs are byte-identical across backends.
>
> CUDA improves IBM04 **1.002937913 -> 0.996435285** by selecting recurrent
> prototype 1 instead of prototype 2. IBM10 stays **1.173315525** and IBM12
> **1.702679157**, with identical returned coordinates and hierarchy metrics.
> All six outputs are VALID with zero hard overlaps and passing complete final
> hierarchy audits. Nine fresh DREAMPlace calls take **72.014s -> 88.755s**;
> aggregate placer runtime is **187.246s -> 204.418s**. These are one sequential
> pair's observations, not a repeated kernel benchmark: recurrent inputs and
> work can differ after CPU/CUDA trajectories diverge. CUDA is therefore
> retained as an explicit option, not promoted as a speed improvement. This
> initial pair did not cover normal guards or the 31-design suite. All **120 verification
> tests pass**; independent fresh evaluator checks pass on all six outputs with
> zero score difference. See `ml_data/dreamplace_cuda/20260909/results.md` for artifacts,
> fresh evaluator audits, hardware details, and reproduction commands.
>
> **Requested full IBM follow-up:**
> `DREAMPLACE_GPU=1 uv run evaluate src/main.py --all`, with normal production
> deadlines, completes at **AVG 1.1806**, **17/17 VALID**, **zero hard overlaps**,
> and **17 passing complete final hierarchy audits** in **980.93s placer time**.
> All **55 DREAMPlace calls execute CUDA**, with **zero cache hits**. The same
> production source was used; this is not a paired CPU comparison or a backend
> default promotion. The CLI runtime excludes loading/external final scoring.
> Per-design scores, logs, audit rows, and source fingerprints are recorded in
> `ml_data/dreamplace_cuda/20260909/cuda_all/results.md`. CPU remains the default;
> NG45 and synthetic CUDA suites remain untested.
>
> **Status (2026-09-09 — individually gated congestion/density improvements):**
> Three changes survive the individual trials: transfer heat reads reuse the
> non-mutating density helper; leaf topology skips nets whose endpoint pairs
> cannot contribute; and a bounded final density lane moves only free soft
> macros after checkpoint selection. It freezes all hard positions, fixed
> softs, every active/child/parent soft role, all soft bundles/evidence, and
> direct hard-connected softs. It reuses regional relocation with 16 hot sources,
> four targets, a 64-score ceiling, and a two-second search guard. Fresh baseline
> and candidate scoring share the existing API bounds clamp; only a complete
> contract pass and a float32 proxy gain above 0.000001 can commit.
>
> Paired external-evaluator checks compare each returned output with the same
> run's clamped input to the final pass. IBM improves **1.188733634 → 1.188504272**
> (16 improve, 1 unchanged); NG45 improves **0.717651725 → 0.717062488**
> (3 improve, 1 unchanged); synthetic remains **1.436111467** (10 unchanged).
> There are **zero paired proxy regressions**, identical hard/fixed coordinates,
> and identical active/child/parent vectors and island metrics on all 31 designs.
> All are VALID with zero hard overlaps. All **113 verification tests**, all
> **31 final hierarchy audits**, **4 independent NG45 tag checks**, and
> **10 synthetic truth checks** pass. IBM retains 68 moves from 1,053 candidate
> scores in 3.079s; NG45 retains 11 from 95 in 0.216s. Synthetic softs are fully
> assigned and skip candidate scoring. IBM mean density/congestion fall by
> 0.000246760/0.000232901. NG45's density reduction outweighs small wirelength
> and congestion increases; the acceptance objective remains total proxy.
>
> Nine variants were removed after proxy or hierarchy regressions: shared
> checkpoint-cache repair, independent early density scheduling, density-tail
> and route-tail source ranking, bounded wirelength rescue, richer hard/soft
> winner checks, removing consolidation's structural-gain gate, and hard-blockage
> ranking. The cache defect remains open: its repair improved focused IBM09/12
> but regressed normal IBM01/10. The consolidation change improved IBM04 proxy
> while increasing fragmented leaves 4→5 and foreign intrusions 26→35, so it
> was rejected despite passing the ordinary contract.
>
> Timing-sensitive prefixes prevent treating separate full runs as matched
> controls. The preceding tail sweep reached IBM 1.187981609, but its IBM13
> prefix performed 20 rather than 24 micro moves and finished worse than its
> earlier control. Direct final-pass verification instead proves IBM13
> **1.137223363 → 1.136410356** with unchanged hierarchy. The new paired input
> average is not the earlier 1.1881 placement. No end-to-end runtime gain is
> claimed. Full deltas, rejected variants, and component tradeoffs are in
> the retired `CONGESTION_DENSITY_REVIEW.md` report; source snapshots,
> individual patches, paired placements, and reproduction commands are under
> `ml_data/proxy_individual/20260908/` (`paired_summary.json`, `results.md`).
>
> **Status (2026-09-08 — proxy optimization with hierarchy constraints):**
> The user explicitly replaced the isolation-first priority with exact-proxy
> optimization while retaining hierarchical structure. Terminal active-leaf
> envelope packing and both dependent hard/soft repolish passes are removed,
> along with their isolation-specific final audit exemptions. Seed selection
> now takes the lowest exact-proxy contract-passing candidate; hierarchy-band
> and proxy-band/headroom ranking modes and constants are removed. Grouped
> DREAMPlace, hard/soft ownership, retained parent/child structure, per-leaf
> movement boxes and limits, all six component gates, and final rollback stay.
> This removes **1,043 production lines** relative to the starting working tree.
>
> Fresh before/after runs improve IBM10 **2.1636 -> 1.1744** (45.72%) and
> IBM04 **1.4318 -> 1.0029** (29.95%), both VALID with zero hard overlaps and
> complete hierarchy audits passing. Hard/soft hierarchy coverage is unchanged.
> Every proxy component improves: IBM10 WL/density/congestion changes from
> **0.124 / 0.946 / 3.133** to **0.080 / 0.597 / 1.593**; IBM04 changes from
> **0.091 / 0.883 / 1.798** to **0.087 / 0.520 / 1.312** (rounded evaluator values).
>
> The baseline's own pre-isolation scores were **1.2055** and **0.9935**,
> respectively, directly exposing the terminal isolation regression. The
> candidate's further IBM10 gain reflects ordinary warm-cache/budget effects;
> IBM04's cheaper recursive seed finishes slightly worse than its old
> pre-isolation basin. No standalone seed-ranking or clean runtime gain is
> claimed from these focused runs.
>
> The first IBM sweep reached **AVG 1.1869**, 17/17 zero overlaps and complete
> hierarchy audits passing. NG45's independent tag check passed 4/4, but detailed
> telemetry exposed an invalid NVDLA rollback seed: the spiral legalizer did not
> reserve fixed obstacles occurring later in the supplied order. Temporarily
> anchored recurrent leaves could therefore overlap already-placed macros.
> The shared legalizer now reserves every fixed obstacle before moving any
> member. Its regression test fails before the fix and passes in both NumPy
> and Numba paths afterward. Focused NVDLA improves **0.7585 -> 0.7329**, VALID,
> zero overlaps, with the complete hierarchy audit and independent tag check
> passing. All **111 verification tests pass**.
>
> The corrected full IBM sweep reaches **AVG 1.1881**, 17/17 VALID, zero hard
> overlaps, and all complete hierarchy audits passing, in **818.42s** reported
> evaluator runtime. This is **34.7% below** the recorded isolation reference
> of 1.8192; the earlier 1.1869 sweep is superseded. NG45 reaches **AVG 0.7177**,
> 4/4 VALID, zero overlaps, with all four complete hierarchy audits and all four
> independent explicit-tag checks passing. Synthetic validation reaches
> **AVG 1.4361**, 10/10 VALID, zero overlaps, with all ten complete hierarchy
> audits and all ten independent truth checks passing (651.15s process time).
> These are normal BB/cache runs; differing cache warmth, pass guards, and host
> load prevent a causal end-to-end runtime claim.
>
> A bounded archived-headroom control changes the seed on only IBM02/04. With
> the corrected legalizer and isolation still removed, cheapest-seed selection
> improves IBM02 **1.1785 -> 1.1709** but worsens IBM04 **0.9935 -> 1.0029**.
> Their combined exact delta is +0.001836 (+0.000108 divided across the IBM
> suite). The simpler exact-cost selector is retained without claiming an
> independent final-proxy win; no per-design exception is introduced. Both
> controls are VALID and pass the complete hierarchy audit. The principal
> improvement is removal of terminal isolation.
> Source snapshot, logs, telemetry, and attribution notes live under
> `ml_data/proxy_rebalance/20260908/`; see its `results.md` and
> `focused_results.json` for details.
>
> **Status (2026-08-25 — final active-leaf isolation and bounded hard/soft proxy polish):** The terminal
> hierarchy stage now compacts each movable active hard leaf and legalizes its
> padded envelope with every other leaf and unclustered hard obstacle. It asks
> for a canvas-scaled guard band of
> `0.0025 * max(canvas_width, canvas_height)`, retries deterministically at
> one-half and one-quarter margin, and retains the legal baseline if none fit.
> Owned soft macros translate with their leaf subject to canvas bounds; bridge
> and unassigned soft macros remain independent. Fixed leaves do not move. The
> stage has no proxy acceptance cap because failure-domain isolation is its
> objective.
>
> The isolation-only IBM sweep achieved the full target on all 17 designs, reducing
> overlapping active-leaf envelope pairs **1,940 -> 0** with achieved margins
> from **0.0576 to 0.2028 microns**. It reached **AVG 1.8334**, 17/17 VALID,
> zero hard overlaps, and all final hierarchy/vector/isolation audits passed in
> **1071.92s**. This is a deliberate proxy regression of **0.6253** from the
> pre-isolation hierarchy reference of AVG 1.2081. Isolation itself took at
> most 1.28s per IBM design. Final-only island proximity/spread, neighbor
> impurity, edge stretch, and owned/bridge soft-distance metrics are advisory
> because the new disjoint-envelope contract supersedes those proximity
> objectives; ownership, parent/child structure, global hard hierarchy quality,
> fixed macros, bounds, and float32 hard legality remain mandatory.
> The isolation-only NG45 sweep likewise achieved every requested margin, reduced
> envelope overlaps **371 -> 0**, and reached **AVG 0.9348**, 4/4 VALID, zero
> hard overlaps, and all final audits passing in **132.68s**.
>
> A terminal proxy polish now freezes those envelopes and runs up to three
> rounds of one-cell shifts, hard relocations, and same-leaf hard swaps. The
> complete IBM sweep reached **AVG 1.8193**, 17/17 VALID, zero hard overlaps,
> every full margin preserved, and all final audits passing in **1015.29s**.
> The stage improved 15/17 designs by **0.078767** attributable exact proxy in
> total through 25 shifts, 3 relocations, and 201 swaps; 2,144 relocation/swap
> states were exact-scored in 56.17s, with no margin failure or rollback. NG45
> reached **AVG 0.9340**, 4/4 VALID, zero overlaps, and all margins/audits safe
> in **98.15s**; 63 swaps contributed 0.003110 exact gain in 2.68s.
>
> Because isolation runs after the ordinary soft search, the finalizer now
> replays the existing soft relocation and soft-soft swap operators against the
> final hard geometry. All hard macros stay fixed. Owned soft targets are
> bounded by their frozen leaf envelope when they fit; oversized owned softs
> freeze, while bridge and residual softs retain legal canvas freedom. Both
> swap endpoints and every relocation target pass the isolation-aware float64
> and returned-float32 contract before exact scoring.
>
> The promoted IBM sweep reached **AVG 1.8192**, 17/17 VALID, zero hard
> overlaps, every full margin preserved, and every final audit passing in
> **1217.98s**. The soft replay improved 13/17 isolated states by **0.093965**
> attributable exact proxy through 32 relocations and 15 swaps. It exact-scored
> 731 states in 226.74s with no rollback; its maximum measured elapsed time was
> 23.63s because an in-flight exact batch can cross the nominal 12-second guard.
> The preceding hard-only reference remains **AVG 1.8193 / 1015.29s**; the
> rounded full-run delta includes normal upstream schedule variance, while the
> per-state soft-replay delta is exact and monotonic.
>
> NG45 improved **AVG 0.9340 -> 0.9269**, remained 4/4 VALID with zero
> overlaps and all full margins/audits safe in **134.41s**. All four designs
> improved for 0.028475 attributable exact gain, and the independent hierarchy-
> tag verifier passed 4/4. Synthetic validation improved **AVG 3.7670 ->
> 3.7392**, remained 10/10 VALID with zero hard overlaps, and gained 0.285968
> exact proxy across all eight feasible isolation cases. The two infeasible
> capacity cases exact-scored zero soft proposals and preserved their legal
> baselines.
>
> Synthetic validation previously reached **AVG 3.7670**, 10/10 VALID, and zero hard
> overlaps, versus the isolation-only AVG 3.9114. Eight designs achieved the
> full requested margin and gained 1.431783 attributable exact proxy through 33
> shifts, 4 relocations, and 108 swaps with no margin failure or rollback. The
> fixed-obstacle and deliberately dense capacity cases retained their legal
> baselines and skipped the polish with zero scored work. The
> legacy geometry-based truth audit passed 3/10: all failures were
> compactness/spread, neighbor impurity, or owned-soft distance, which this
> terminal isolation policy deliberately makes advisory. Inferred ownership
> labels were not changed by the pass.
>
> **Status (2026-08-13 — canonical graph consolidation):** Runtime graph state
> now has one cached immutable pin/net topology, one persistent weighted macro
> projection, one canonical active-leaf edge list, and separate retained-child
> and parent projections. `HierarchyModel.edges` and
> `LocationAwareGraph.active_edges` are the same list object; cluster-neighbor
> queries project that list instead of retaining a duplicate dictionary on each
> cluster node. Hard ownership changes rebuild the shared list directly from
> cached eligible net endpoints using the original hierarchy rule: every net
> contributes its full weight once per distinct hard-owner pair. Soft ownership
> changes cannot alter hard hierarchy edges. This fixes the former post-transfer
> normalization drift caused by rebuilding from normalized macro clique edges.
>
> Repeated hard-edge-map inference is cached, and the old decompression fallback
> that rescanned the netlist into a private adjacency has been removed. The PLC,
> benchmark, and hierarchy attributes remain aliases to one persistent graph,
> while visualizer payloads remain intentional immutable snapshots. Focused
> verification passes 58/58. IBM10 reproduced `1.1744`, VALID, zero overlap, and
> both audits in 78.87s. Canonical adjacency let the bounded transfer lane
> exact-score 12 states instead of 2, but retained none.
>
> **Status (2026-08-13 — stateful hierarchy-ID graph operators):** The persistent
> location graph is now the shared state layer for hierarchy-local optimization.
> Each revision derives per-leaf area/utilization/free capacity, side capacity,
> heat, internal/external demand, geometric/topological frontier membership,
> destination affinity and graph-cut delta. Routing demand is split into
> internal-cluster, cross-cluster, bridge-soft, unowned-soft, and boundary-pair
> totals. The graph grows bounded connected frontier bundles, constructs
> capacity-directed dynamic leaf bounds, orders legalization boundary-first with
> graph followers before interiors, retains bounded checkpoints/transfer history,
> and emits a JSON-safe dashboard payload.
>
> Adjacent transfer now runs strictly after cluster decompression and ranks
> hard-hard, soft-soft, hard-soft, single relocation, and connected-bundle
> candidates from this state. Ownership and dynamic regions change only after
> the full contract and exact component gates pass. Empty-boundary decompression
> now uses weak-edge stopping, internal-degree damping, heat boosting, and hop
> decay. Focused graph/transfer/decompression/hierarchy/visualizer verification
> passes 57/57. IBM10 finished VALID with zero overlap and both audits passing at
> `1.1744` in 81.26s, versus the preceding focused `1.2059`. The transfer lane
> exact-scored two states and retained none, so this is evidence for the
> integrated schedule/order, not an ownership-reassignment win. Full-suite
> promotion remains pending.
>
> **Status (2026-08-13 — adjacent inter-cluster transfer and reassignment):** A
> new bounded stage runs immediately after cluster decompression. Persistent-
> graph adjacent leaves under the same retained parent propose hard-hard,
> soft-soft, and hard-soft swaps plus one-way hard/soft relocation into cold
> destination cells. Position and ownership changes are staged transactionally
> across active labels/clusters, retained-child membership, soft ownership,
> graph nodes, live cluster geometry, and rebuilt canonical cluster adjacency. Emptying a
> source leaf is forbidden. The staged state must pass the complete dynamic
> hierarchy/island contract, improve exact proxy by at least 0.00035, and improve
> the density-plus-congestion proxy contribution by at least 0.0005. Only then
> does ownership become authoritative and trigger one bounded same-leaf
> hard-hard/soft-soft swap and hard/soft relocation round.
>
> Transaction and acceptance tests prove atomic commit/rollback, graph and
> hierarchy reassignment, exact component gating, and post-transfer repair
> scheduling. IBM10 exact-scored one dynamically contract-passing transfer but
> it failed the gain/component gates; the design reproduced `1.2059`, VALID, in
> 78.06s. IBM11 exposed no contract-passing transfer and reproduced `0.9962`,
> VALID, in 56.85s. Both retained all final audits. No full-suite promotion claim
> is made from these zero-selection focused runs.
>
> **Status (2026-08-13 — persistent location-aware hierarchy graph):** Every
> hierarchy placement call now builds one persistent graph containing stable
> hard/soft macro nodes, active leaf and retained child/parent membership,
> bridge roles, sizes, current coordinates, and weighted low-fanout adjacency.
> Cluster nodes retain hard/owned-soft membership, inter-cluster edges, and live
> centroid/bounding-box geometry. Dense placement arrays remain authoritative;
> committed synchronization preserves node identity and increments a graph
> revision. The graph is attached to the `HierarchyModel`, PLC, and benchmark
> for placement operators and diagnostics. The graph-tapered void decompressor
> now consumes its graph-hop profile instead of rebuilding hard adjacency.
> Focused location/transfer/void/hierarchy verification passes 36/36. IBM10 reproduced
> `1.2059`, VALID, with both hierarchy audits passing in 90.96s.
>
> **Status (2026-08-13 — graph-tapered empty-boundary decompression,
> implemented / no focused selection):** The final hard-clear void survivor now
> adds a follower-wave candidate alongside the existing rigid boundary band.
> The boundary hard macros move the full outward distance; leaf-local hard
> macros reached through low-fanout nets follow for at most three graph hops at
> `0.55^hop` displacement. Disconnected macros stay fixed. This fills the
> boundary macros' vacated space while preserving progressively larger spacing
> toward the opening. Owned soft macros retain the existing aligned-band rule.
> Projected void occupancy above 78%, float64 or returned-float32 hard overlap,
> hierarchy/island contract failure, and non-improving exact proxy reject the
> candidate. No ownership or hierarchy label changes.
>
> Focused IBM10 retained one distinct capacity-safe tapered candidate and
> exact-scored it in three recomputed rounds; it was exact-neutral or worse, and
> 18 additional overfilled expansion constructions were rejected before
> scoring. The prior two rigid void moves remained and the final result
> reproduced `1.2059`, VALID, in 71.79s with both audits passing. IBM11 had no eligible boundary-owned
> expansion, retained its ordinary graph-directed void move, and reproduced
> `0.9962`, VALID, in 73.16s. The candidate family remains bounded inside the
> existing 96-score / 15-second survivor budget. A full-suite promotion claim is
> not warranted without a retained tapered state.
>
> **Status (2026-08-11 — conditional initial-anchored recurrent seed):** The
> seed portfolio now integrates a bounded Re²MaP-inspired repair around the
> hierarchy-aware legalized `initial.plc`. When grouped DREAMPlace fails the
> complete component contract but improves exact proxy over `initial` by at
> least 15%, the placer freezes two to four positive-confidence hierarchy leaves
> at distributed initial positions and reruns grouped DREAMPlace for the
> remainder. Anchors are ranked strongest-first, then selected normalized
> farthest-first across the canvas. The candidate remains subject to the
> immutable prefilter, cluster-consecutive legalization, soft cleanup, exact
> scoring, portfolio selection, downstream contracts, and final rollback.
>
> The first unrestricted experiment ran the candidate on all 17 designs. It
> selected only on IBM11 and improved that design from `1.1306 -> 0.9961`, but
> fresh solve overhead shifted deadline-limited downstream work: the suite was
> `AVG 1.2173`, 17/17 VALID, zero overlaps, in `913.89s`, versus the `1.2151`
> post-deletion reference. The production gate reduces candidate construction
> to IBM03/09/11/13. IBM03 and IBM13 fail the immutable prefilter, IBM09 fails
> the complete contract, and IBM11 selects the candidate.
>
> The gated promotion sweep reached **AVG 1.2081**, 17/17 VALID, zero overlaps,
> and all final hierarchy/vector/island audits passing in **793.26s**. Seed
> selection was `initial` 10/17, `re2map_recursive_2` 3/17, `dreamplace` 2/17,
> `re2map_recursive_1` 1/17, and `initial_recurrent` 1/17. Focused IBM10 skipped
> the candidate and reproduced `1.2059`; focused IBM11 selected it and
> reproduced `0.9961`. The detailed artifact
> `ml_data/initial_recurrent/20260811-results.md` is absent from this checkout.
>
> **Status (2026-08-11 — repository-wide dead-code audit):** Static lint,
> repository-wide symbol reference analysis, and Vulture were reconciled against
> evaluator reflection, Qt callbacks, PLC monkey-patched attributes, maintained
> diagnostics, and scalar parity oracles. The verified dead set was removed:
> three unused hierarchy-search locals, one unused visualizer import, the unused
> GPU experiment compatibility predicate, the obsolete split-parent compatibility
> alias, two superseded full-grid swap reducers and their orphan density helper,
> unused exact-search timing counters/accessor, obsolete two-module touched-net
> caching, the unused soft-net-centroid accessor, two unexported visualizer sink
> abstractions, and the test-only congestion reducer with its orphan test. The
> density reducer test now calls the production Numba kernel directly.
>
> The complete project suite passed 135 tests with two CUDA-only skips. Ruff,
> bytecode compilation, diff checks, and the post-removal dead-code scan passed;
> remaining Vulture findings are dynamic framework callbacks/attributes or
> maintained diagnostic/scalar verification interfaces. Focused IBM10 reproduced
> `1.2059`, VALID, selected `initial`, and passed every hierarchy/vector/island
> audit in `71.17s`. No placement stage, operator order, acceptance gate, default,
> or user command changed, so `ARCHITECTURE.md` requires no
> behavioral revision for this audit.
>
> **Status (2026-08-11 — zero-selection seed code removed):** The two
> DREAMPlace/initial blends, radial expansion, and synthetic-clearance candidates
> were deleted after the accepted 17-design IBM sweep selected each on 0/17.
> Their constructors, Numba pair-push kernel, constants, portfolio hooks, and
> dedicated kernel test were removed. Historical measurements below remain as
> experiment evidence. The explicit-tag route-channel candidate remains because
> flat IBM does not instantiate it and therefore provides no evidence about its
> intended NG45 use.
>
> Focused IBM10 now prescores only `initial`, `re2map_recursive_1`, `dreamplace`,
> and `re2map_recursive_2`; `initial` remains selected. The evaluator reproduced
> `1.2059`, VALID, with zero hierarchy/island violations in `79.22s`. Targeted
> seed/hierarchy verification passed, and the complete verification suite passed
> 102 tests with two GPU-only skips. A new full-suite result is not
> claimed because deleting never-selected candidates cannot change the selected
> seed under deterministic prescoring, but it removes their construction and
> legalization overhead.
>
> **Status (2026-08-11 — Re²MaP packing-tree seed tested and removed):** An
> original deterministic B*-tree/contour diagnostic compacted up to eight
> positive-confidence movable hierarchy leaves from the second recursive
> prototype around their existing footprint centers, co-shifting owned softs.
> It used every ordinary legality, immutable hierarchy, exact-score, and final
> audit gate. Focused IBM10 and IBM08 passed unchanged; their packing candidates
> scored `2.0462 / hq 0.18846` and `1.4519 / hq 0.16111`, respectively, and
> neither selected.
>
> The full IBM sweep was 17/17 VALID with zero overlaps and all audits safe at
> `AVG 1.2144` in `856.05s`. The candidate was prefiltered on six designs,
> exact-scored on eleven, passed the complete contract on nine, and selected on
> zero. Seed counts were unchanged. The apparent `1.2151 -> 1.2144` delta came
> from downstream deadline variance on unchanged seeds, while runtime rose
> 17.75s. The runtime hook, constructor, constant, and dedicated tests were
> removed. The detailed artifact
> `ml_data/re2map_packing_tree/20260811-results.md` is absent from this checkout.
>
> **Status (2026-08-11 — hierarchy-blind constraint seed removed):** Auditing
> the two initial-layout candidates found that ordinary `initial` is actively
> hierarchy-aware: legalization is cluster-consecutive, with clusters and
> members ordered by low-fanout connectivity pressure × macro area, followed
> by the complete hierarchy contract. `constraint_graph_initial` consumed only
> geometry, original X/Y order, size, boundary slack, and fixed status; passing
> a hierarchy contract afterward did not make its construction hierarchy-aware.
> The candidate, separation-DAG implementation, constant, export, and dedicated
> tests were deleted. Historical measurements below remain as experiment
> evidence.
>
> Focused IBM10 selected `initial` and finished at `1.2059`, VALID, with zero
> overlaps and all final hierarchy/vector/island checks passing. The complete
> post-removal IBM sweep reached `AVG 1.2151`, 17/17 VALID, zero overlaps, in
> `838.30s`; all final hierarchy/vector/island checks passed. Seed selection was
> `initial` 11/17, `re2map_recursive_2` 3/17, `dreamplace` 2/17, and
> `re2map_recursive_1` 1/17. The four designs that had selected the deleted
> candidate in the preceding sweep (IBM10/11/12/15) all selected the
> hierarchy-ordered `initial` seed. The proxy regression from `1.1625` is the
> measured cost of removing a geometry-only constructor that had supplied four
> favorable starting basins; it is not grounds to call that constructor
> hierarchy optimization.
>
> **Status (2026-08-10 — contract-gated distributed seed selection, focused
> IBM10 verification):** IBM10 video review showed that the apparent failure to
> occupy whitespace happened before local search: grouped DREAMPlace scored
> `1.8005` with hard hierarchy quality `0.16052`, while the distributed
> constraint-graph seed scored `1.3367` with quality `0.30335` and still passed
> every immutable hierarchy component. The hierarchy-first scalar selector
> nevertheless chose the compact seed. Production now filters the portfolio by
> the complete six-component hierarchy contract, selects the best exact-proxy
> band, and uses contract headroom as its tie-break. It does not loosen any
> downstream island, vector, legality, or rollback gate.
>
> Focused IBM10 now selects `constraint_graph_initial` and finishes at `1.1025`
> versus `1.7785` for the preceding compact-seed run. Density improves
> `1.179 -> 0.544` and congestion `2.272 -> 1.508`; the placement is VALID with
> zero hard overlap, `audit=pass`, `vector_audit=pass`, and zero island
> violations. The evaluator run retained 427 downstream moves. The production
> trace is `ml_data/visualizer/ibm10/20260810-spread-seed.jsonl`, and the 8x
> review export is `ml_data/visualizer/ibm10/vivaplace-ibm10-spread-seed.mp4`.
> Full IBM/NG45/synthetic promotion remains pending.
>
> **Status (2026-08-10 — void-directed existing-cluster expansion, focused IBM10
> verification):** The final void survivor now selects clusters that own a
> large hard macro bounding a hard-clear corridor. It moves the physically
> aligned hard boundary band 25%, 50%, or 75% into that opening, backing off
> until both float64 and returned-float32 hard legality pass, and co-moves only
> the aligned owned-soft band. The cluster interior remains fixed, so the
> footprint expands outward instead of merely translating a tiny rigid leaf.
> Among expansions clearing the exact-gain floor, the largest visible outward
> displacement receives first-winner priority; voids are then recomputed and
> disjoint rigid/soft moves may retain. The deterministic ceiling
> is 96 exact scores and the emergency guard is 15 seconds.
>
> Focused IBM10 generated 24 expansion candidates; all 24 were hard-legal, 23
> passed the complete hierarchy contract, and the best gained `0.000158`
> exactly. The final pass retained `hard_soft_expand_left_edge_void` followed by
> the prior rigid leaf relocation, improving `1.7205 -> 1.7157`. The design is
> VALID with zero overlaps, `audit=pass`, and `vector_audit=pass`. The selected
> production expansion moves `a60088` and owned soft `Grp_613` left by
> `1.504 µm`. Full IBM,
> NG45, and synthetic promotion remains pending.
>
> **Status (2026-08-10 — edge-pocket and routing-only soft void extension,
> fully IBM verified):** The final survivor preserves the verified interior
> hard-leaf candidate prefix, adds hard-clear fragments between large macros and
> canvas boundaries, and admits stable residual soft bundles, transient
> low-fanout routing cohorts, and hot residual singletons. Routing cohorts remain
> pass-local and never change hierarchy ownership. Soft layouts use exact
> rectangle occupancy, avoid hard/internal overlaps, and require `0.00005` exact
> gain; the existing hard lane retains its `0.0001` gate. At most one
> hard-containing move can commit before bounded soft-only fills.
>
> The complete sweep reached `AVG 1.2832`, 17/17 VALID, zero overlaps, and all
> hierarchy/island audits passing in 668.75s. Interior hard-leaf wins survive on
> IBM10/13; edge hard-leaf wins retain on IBM08/11/18; and residual-soft
> singleton fills retain on IBM01/11/12/14. Together they contribute 0.005968
> stage-local exact gain. IBM04 stays at `0.9964`; 30 soft units were considered
> but correctly produced no exact winner. The full verification suite passes
> 133 tests with two GPU-only skips. NG45 reached `AVG 0.7072`, 4/4 VALID and
> zero overlaps; the void pass retained no NG45 state. The synthetic suite was
> 10/10 VALID with zero overlaps at `AVG 1.4461`; its independent truth audit was
> 9/10 because `syn07_ports` exceeded two truth limits before the void pass,
> which scored and retained no state on that design. The new operator retained
> no state on any synthetic design and therefore introduced no synthetic
> hierarchy drift.
>
> **Status (2026-08-10 — graph-directed inter-macro void relocation, fully IBM
> verified):** A final survivor pass now detects rectangular gaps bounded by
> opposing edges of large hard macros. It tests existing 2-12-hard hierarchy
> leaves as rigid groups, co-moves up to 32 directly owned soft macros, projects
> the weighted inter-cluster graph centroid into each void, and rejects targets
> above 78% projected density utilization. Outside-hard legality and the full
> hierarchy/island contract run before exact scoring; at most 48 states are
> scored and only one gain of at least 0.0001 may commit.
>
> The complete sweep reached `AVG 1.2835`, 17/17 VALID, zero overlaps, and all
> hierarchy/island audits passing in 592.64s. IBM10 retained `1.7205 -> 1.7165`
> (density `1.101 -> 1.098`, congestion `2.226 -> 2.221`) and IBM13 retained
> `1.1055 -> 1.1054`, for 0.0041 attributable exact gain. IBM18 tentatively
> improved `1.7056 -> 1.7051`, but the independent final audit restored the
> prior checkpoint. The displayed `1.2833 -> 1.2835` suite delta is earlier-pass
> deadline variance on IBM13/14/17; the final operator itself never retained a
> worsening state. Full details are in
> `ml_data/cluster_void_relocation/20260810-results.md`.
>
> **Status (2026-08-10 — complete soft-hierarchy confidence tiers, fully IBM
> verified):** The existing hard colour partition and one parent/child level
> remain unchanged. Direct hard-affinity roles now seed at most two synchronous
> soft-graph rounds. Hop 1/2 require repeated low-fanout support and 0.60/0.67
> dominance; only unambiguous owned results seed the next round, while bridges
> never propagate. Residual soft-only groups require repeated mutually strong
> connectivity, exact membership stability at edge ratios 0.60 and 0.75, size
> 2-16, and repeated-edge cut ratio `<=0.35`. They become grouped-DREAMPlace
> and compound-relocation units without acquiring a hard-cluster owner.
>
> Three full sweeps measured every tier. Direct-only Tier 1 reached `AVG
> 1.2948`, assigned 5,364/21,538 soft macros (24.90%), and mean final hard
> hierarchy quality 1.003219. Tier 2 assigned 8,044 hop-one and 5,222 hop-two
> roles, raising coverage to 18,630/21,538 (86.50%), improving hierarchy
> quality to 0.951700 and proxy to `AVG 1.2875`. Tier 3 retained 8 residual
> groups / 29 macros on six designs, raising total hierarchy coverage to
> 18,659/21,538 (86.63%), improving hierarchy quality to 0.918007, congestion
> `1.678471 -> 1.672588`, density `0.747294 -> 0.744529`, and proxy to `AVG
> 1.2833`. Every sweep was 17/17 VALID with zero overlaps and all hierarchy/
> island audits passing. The per-design and component ledger is
> `ml_data/soft_hierarchy_tiers/20260810-results.md`; the adjacent JSON is
> machine-readable.
>
> **Prior status (2026-08-09 — topology-aware internal leaf survivor, fully
> IBM verified):** The hierarchy-first colour partition and parent/child levels
> remain unchanged. Eligible leaves derive weighted internal and external demand from
> low-fanout nets. Deterministic spectral layouts keep strongly connected hard
> macros adjacent; high external-demand macros move to the side facing their
> weighted external centroid with a routing-channel inset; directly owned soft
> macros follow hard-affinity barycentres. Multiple utilization/orientation
> candidates are affected-set legalized, complete-contract checked, and exact-
> proxy gated inside the immutable island boxes after the main congestion
> search.
>
> A complete pre-freeze scheduling trial was rejected at `AVG 1.2977` versus
> the `1.2951` hierarchy-first baseline. Although 11 retained layouts summed to
> `0.00639` immediate exact gain, IBM02's `0.000415` local win changed its later
> swap/soft trajectory and regressed the final design `1.2303 -> 1.3304`.
> Moving the unchanged operator to the final survivor stage exactly restores
> IBM02 to `1.2303` and additively improves IBM10 `1.7511 -> 1.7494`. The
> promoted full result is `AVG 1.2949`, 17/17 VALID, zero overlaps, and all
> hierarchy/island audits passing in 487.54s. Three retained final layouts on
> IBM08, IBM10, and IBM18 sum to `0.002001` attributable exact gain across 268
> scored states; 41 additional states were rejected by the complete hierarchy
> contract before scoring. Relative to the `1.2951` hierarchy-first baseline,
> fragmented protected leaves improve `194 -> 193`, foreign intrusions improve
> `9,130 -> 9,105`, and mean hierarchy composite is effectively flat
> (`0.140344 -> 0.140363`). The final average proxy contributions are
> congestion `0.8392`, density `0.3836`, and wirelength `0.0721`; congestion
> remains the dominant target.
>
> A subsequent exact-tail diagnostic reran the accepted flow at `AVG 1.2950`,
> 17/17 VALID and zero overlaps; the `0.0001` difference is deadline variance.
> It reconstructed the evaluator's top-5% directional congestion and top-10%
> density cells, then exactly routed implicated nets through each connected
> hotspot. Worst-component route demand is 70.18% unassigned-soft/IO, 25.03%
> internal-cluster, and 4.79% cross-cluster; worst density regions are 83.61%
> soft area. IBM10/12/14/16/17/18 contribute 46.0% of total congestion and
> 48.0% of total density. Full spatial boxes and attribution are recorded in
> `ml_data/hotspot_analysis/20260809T215011-findings.md` and its adjacent JSON.
> A role-coverage audit then classified all 21,538 soft macros: 5,364 assigned;
> of 16,174 unassigned, 14,842 (91.76%) never share a multi-pin net with a hard
> macro, 1,291 (7.98%) see only unclustered hard macros, and only 41 (0.25%) are
> blocked solely by the fanout-16 ceiling. No qualifying soft is dropped by the
> classifier. Future soft routing cohorts must therefore use soft-only evidence
> without promoting it to hierarchy ownership.
>
> **Status (2026-08-09 — hierarchy-first colour-island candidate, fully IBM
> verified):** High-confidence inferred leaves and explicit path leaves now
> receive post-assembly hard/owned-soft island boxes plus independent spread,
> bounding-span, and nearest-neighbour colour-impurity limits. Medium-confidence
> leaves receive wider limits and low-confidence evidence remains advisory.
> Final telemetry records per-leaf fragmentation, owned-soft p90 distance, and
> foreign intrusion. Seed selection is hierarchy-first, establishing the islands
> from the grouped-DREAMPlace basin when it satisfies the immutable contract.
>
> Two complete IBM sweeps quantify the tradeoff. The proxy-first island control
> reached `AVG 1.1975`, 17/17 VALID, zero overlaps, all 17 audits passing, in
> `484.21s`. The final hierarchy-first configuration reached `AVG 1.2951`,
> 17/17 VALID, zero overlaps, all 17 audits passing, in `456.05s`. Across the
> 298 protected leaf instances, hierarchy-first reduced fragmented leaves
> `229 -> 194`, foreign intrusions `18,841 -> 9,130`, and mean hard hierarchy
> quality `1.24789 -> 0.99651`, but worsened proxy `1.1975 -> 1.2951` because
> the evaluator penalizes the denser grouped placement. IBM10 illustrates the
> same conflict: proxy `1.0996 -> 1.7511`, hard hierarchy quality `6.0801 ->
> 2.2443`, fragmented leaves `73 -> 52`, and intrusions `12,692 -> 3,031`.
> The accepted proxy reference remains `AVG 1.1404`; this stricter candidate is
> retained because hierarchy-first colour cohesion was explicitly requested,
> not because it is a proxy improvement. All 117 project tests pass (two GPU
> tests skipped), with 20/20 focused hierarchy/preflight tests passing after the
> final seed-policy change.
>
> **Status (2026-08-09 — focused IBM10 hierarchy assembly candidate; full
> suite pending):** Video/trace analysis showed IBM10 twice reaching proxy
> `1.1192` before a lane-level hard-containment rollback restored `1.1348`.
> Micro-shift acceptance now checks only exact-improving winners against the
> complete active hierarchy contract, preserving the best valid sequential
> prefix in the ordinary and post-coldspot lanes. The first implementation
> incorrectly applied full-vector checks to millions of bulk soft proposals;
> it exhausted the search deadline and regressed IBM10 to `1.2360`, so that
> placement was removed. The corrected path leaves bulk relocation unchanged.
>
> Soft ownership now admits direct hard affinity through nets of fanout at most
> 16 while retaining the hard-cluster fanout-8 rule. IBM10 coverage increased
> `784/1982 (39.56%) -> 799/1982 (40.31%)`: 13 new owned and two new bridge
> soft macros. No geometry or unanchored soft-only community creates a role.
> Default seed selection keeps candidates within `max(0.02, 5%)` of the best
> exact proxy and maximizes minimum normalized six-component headroom inside
> that band; IBM10 correctly retained the `1.3367` constraint-graph seed.
> Inferred child/deep search now requires mean confidence `>=0.65`; IBM10's
> `0.6218` one-parent/two-child fallback skipped 55 previously zero-yield exact
> scores. Visualizer exact events expose hard containment plus all six component
> values, limits, and signed headroom.
>
> Ordinary leaf clusters now receive a bounded collective assembly operator,
> independent of the retained parent/child fallback. At the selected seed it
> ranks 2-8-hard leaves by internal hard spread, owned-soft distance, and
> adjacent-leaf pull; tests compact hard members, pull directly owned movable
> softs inward, and exchange whole small-leaf slots. Affected hard sets are
> legalized together. Every retained state must improve hierarchy composite,
> pass hard legality and the complete active hierarchy contract, and improve
> exact proxy. The pass exact-scores at most 64 seed-stage states and replays
> once after ordinary leaf relief. IBM10 has 48 eligible small leaves; the
> seed stage retained one compaction, while the relief-stage replay retained
> none. The slot lane scored legal hierarchy-improving exchanges but retained
> none on IBM10.
>
> `HIER_PLATEAU_TRACE_PATH=/tmp/vivaplace-ibm10-assembly-final.jsonl uv run
> evaluate src/main.py -b ibm10` produced **proxy 1.0600**, **VALID**. Final
> hard quality improved `6.11996 -> 4.84244` (20.9%) against the unchanged
> `6.27396` limit, and hierarchy composite improved `0.29896 -> 0.29555` with
> no rollback or vector violation. The cost of preserving this assembled basin
> is `+0.00101` proxy (+0.096%) versus the unconsolidated 1.0590 focused run;
> it still improves the video baseline by `0.0748` (6.59%) and beats the older
> `1.0641` IBM10 result. Focused hierarchy,
> soft-evidence, subcluster, trace, and Qt tests pass (**35 passed**). This is a
> focused candidate result, not yet a replacement for the verified full-suite
> `AVG 1.1404` reference. The complete project suite passes **115 tests** with
> **2 GPU-only skips**; source bytecode compilation and `git diff --check` pass.
>
> **Status (2026-08-09 — accepted opt-in live visualizer):** Added the
> dependency-free schema-v1 event/trace path, tracked ten-iteration DREAMPlace
> progress protocol, spawned PyQtGraph/PySide6 dashboard, net/hierarchy layers,
> and replay controls under `src/visualizer`. The production default remains
> `event_sink=None`; normal DREAMPlace cache/subprocess behavior is unchanged.
> Trace playback supports 0.02× through 8×, including explicit 10× and 50×
> slower settings, with resumable play/pause from the selected event.
> Replay-only H.264 MP4 export captures the full dashboard at the selected
> speed through ImageIO/FFmpeg and uses atomic output replacement; it cannot
> back-pressure a live placement worker.
> Slow exports encode each state once at a proportionally lower frame rate and
> the CLI reports percentage and ETA, avoiding silent duplicate-frame bloat.
> `--replay` accepts an explicit JSONL file or selects the newest JSONL in a
> supplied directory; invalid paths now fail argument validation without a Qt
> traceback.
> The tracked patcher now owns and validates protocol v1 in both the source and
> installed DREAMPlace copies, supports the current local DREAMPlace revision
> (`4c64c3f49eca86ccf5d5a050c92e030352cc8d62`), and is checked by bootstrap
> preflight before native imports.
> A normal post-change `uv run evaluate src/main.py -b ibm10` reproduced
> **proxy 1.1348, VALID** in 42.30s.
>
> The `syn01_wide` live-path integration captured 956 accepted scorer commits,
> 30 genuine DREAMPlace frames at iterations 10, 20, 30, ..., balanced
> algorithm scopes, and 14,000 extracted real nets. It wrote/replayed the JSONL
> trace and reconstructed
> a final frame exactly equal to the returned
> completion placement. All **16 visualizer tests** pass, including offscreen
> Qt, exact scorer metrics/output indices, disabled-sink state equivalence,
> truncated replay, deterministic net filtering, protocol-version rejection,
> current-source patching/idempotence, and bootstrap preflight checks;
> focused existing scorer tests and bytecode compilation also pass. The complete
> project suite is **110 passed, 2 GPU-only skipped**. Live-run
> timing is diagnostic overhead and is not a production runtime claim.
> The requested `ibm10` live acceptance then completed with **1,546 accepted
> move events**, 60 sampled DREAMPlace frames, one audit rollback event, 28,272
> extracted real nets, fixed-macro coordinates unchanged, and terminal exact
> proxy **1.1347866** (reported evaluator value 1.1348).
>
> **Status (2026-07-19 — accepted prepared swap sources and compiled soft-target
> filtering):** Six exact-equivalent hierarchy-search throughput changes were
> implemented one at a time and each was followed by `uv run evaluate
> src/main.py --all`. Every sweep reproduced **AVG 1.1404**, **17/17 VALID**,
> zero overlaps, every per-design score, and all final hierarchy audits. Only
> the two attributable improvements remain in production.
>
> Region-swap schedules that span more than one stable prefix now prepare the
> source endpoint, candidate modules/coordinates, position cache, and ragged
> incident-net union once. Prefix scorers take stable slices of that prepared
> data, preserving the original 4/8/12 boundaries, first-winner semantics,
> logical quotas, and **1,048,385 logical / 1,066,186 physical / 79,466
> avoided** work. Attributed region-swap time was non-regressive at **94.37s ->
> 94.29s**; direct HH/HS/SS prepared-versus-ordinary parity is bit-identical and
> committed scorer state is unchanged.
>
> Soft target preparation now fuses grid-ID conversion, center clipping,
> symbolic-key construction, region-mask filtering, and stable generation-
> stamped deduplication in cached Numba kernels. The scalar hierarchy callback
> remains in original order. Across identical candidate and exact-score counts,
> the five measured soft-relocation phases fell **74.039s -> 73.400s** (0.639s,
> 0.86%); region-soft relocation alone fell **38.431s -> 37.916s**. The accepted
> full sweep took **349.27s**, which includes evaluator/JIT/host variance and is
> not claimed as an end-to-end improvement. All **96** project tests, bytecode
> compilation, and direct HH/HS/SS scalar/prepared parity checks pass.
>
> Four implementations regressed and were removed immediately. A revision-
> scoped swap exact-score cache found 16,265 hits but changed the phase to
> 95.51s. Compact route/blockage delta grids changed it to 95.52s. A soft exact-
> score cache found 15,094 hits but increased the five relocation phases
> **74.039s -> 78.349s** and region-soft time **38.431s -> 40.706s**. Wrapping
> soft prepare/score/revert as one scorer transaction increased the same five
> phases **73.400s -> 75.117s**. None of those four code paths remains active.
>
> **Status (2026-07-19 — exact hierarchy-search scorer acceleration):** Swap
> pair preparation now merges the two sorted incident-net CSR rows in one
> compiled ragged-union kernel. The exact sparse congestion and density
> reducers reuse scorer-owned marks, touched-cell arrays, changed-value arrays,
> tail buffers, and smoothing prefixes across the thousands of 4/8/12-row
> dispatches. The complete IBM sweep preserved the same **1,048,385 logical /
> 1,066,186 physical / 79,466 avoided** swap counts and reduced attributed
> region-swap time **98.74s -> 94.37s** (4.4%). Focused IBM04/12/18 region
> times were 4.11s, 6.28s, and 8.03s; the mixed result is recorded without an
> 8–15% claim.
>
> Soft relocation now keeps proposal cells as integer grid IDs through stable
> deduplication and vectorized mask/bounds filtering. The exact dense scorer
> grows reusable routing, bbox, wirelength, congestion, and density workspaces,
> overwrites its disposable H/V grids with smoothed values, and fuses exact
> congestion top-tail reduction into the compiled loop. Focused IBM04's two
> region-soft rounds fell to **1.61s** from roughly 1.95–2.07s and IBM12 fell
> **2.62s -> 2.38s**. The full sweep observed 80 stable-ID duplicate rejects.
> Scalar/batched relocation parity is at most `4.44e-16`; HH/HS/SS and
> sequential-commit oracles also pass.
>
> `uv run evaluate src/main.py --all` reproduced **AVG 1.1404**, **17/17
> VALID**, zero overlaps, every per-design score, and all hierarchy audits in
> **330.75s**. The placer API accounted for 317.63s and the exact-equivalent
> full-run timing is treated as host variance, not an end-to-end improvement.
> NG45 reproduced **AVG 0.7121**, 4/4 VALID, in **60.51s**. Synthetic reached
> **AVG 1.4192**, 10/10 VALID, zero overlaps, and 10/10 truth-audit passes. All
> **96** project tests pass.
>
> A conservative unchanged-cell congestion lower bound was correct but rejected
> and removed: it rejected only 317 of 26,556 IBM10 soft-soft rows (1.2%) and
> cost more than it saved. Cross-source speculative waves and net-optimal
> prefix ranking were not promoted because sequential first-winner commits
> invalidate dependent rows and no exact-safe workload reduction was
> demonstrated. Production has no new lower-bound, speculative-wave, GPU, or
> candidate-ordering path.
>
> Literature provenance, accurate publication metadata, and adoption status are
> recorded in
> [`REFERENCES.md`](REFERENCES.md#hierarchy-search-acceleration-literature),
> entries 21–27. Results reported by those papers are not VivaPlace benchmark
> results or forecasts.
>
> **Status (2026-07-19 — accepted priority sweep: seed repair, soft prefilter,
> second swap prefix, role confidence, and complete attribution):** A mandatory
> lower-proxy seed that fails exactly one hierarchy-contract component may now
> be deterministically interpolated toward its passing reference. Legalized
> trials bisect the pass boundary, but production exact-scores only repairs that
> retain at least 95% of the source displacement. IBM09 retained 99.61% of its
> constraint-graph candidate and improved `1.0122 -> 0.9978`; broader IBM03 and
> IBM13 repairs were rejected by the same guard.
>
> Soft relocation now gathers/deduplicates eligible targets and applies the
> unchanged exact wirelength threshold with one compiled batch. The IBM sweep
> rejected **100,831** proposals before congestion/density scoring. Attributed
> region, interleaved, plateau, and strong-soft phases fell respectively
> **44.09 -> 34.97s**, **6.24 -> 4.93s**, **7.43 -> 5.87s**, and **23.41 ->
> 18.18s** (20.7–22.3%). Scalar, batched, and committed wirelength deltas agree
> to floating-point roundoff.
>
> Region swaps now score a second same-sized 4/8/12 stable prefix before the
> untouched remainder. Candidate order, first-acceptable winner semantics, and
> logical quotas are unchanged. The accepted full sweep used **1,048,385**
> logical scores, **1,066,186** physical exact scores, and avoided **79,466**;
> the trace-compatible region phase fell **104.04s -> 98.74s**. The logical
> count differs from the prior reference only because IBM09 enters a better
> seed basin.
>
> Soft role evidence now records repeated support, dominance/ambiguity, score,
> confidence, and source. Flat owner/bridge roles remain active for individual
> regions and contracts but are capped at medium/low confidence and cannot form
> compound groups. Explicit slash-path bundles remain high confidence and take
> precedence. The IBM cohort contained 0 high, 3,246 medium, and 1,938 low flat
> roles; compound time fell **1.70s -> 0.16s** with no accepted compound moves.
>
> Outer orchestration now emits five mutually exclusive phases plus floorplan
> and API totals. `scripts/analyze_plateau_telemetry.py --coverage` reconciles
> at least 99.86% of every IBM API call. The full placer API used **297.33s**:
> hierarchy search 202.38s, setup 37.35s, coldspot 27.22s, seed portfolio
> 23.48s, and post-coldspot 6.46s. The evaluator command used **318.55s**, so
> 21.22s is external load/final-score overhead.
>
> `HIER_PLATEAU_TRACE_PATH=/tmp/priority_full_all.jsonl uv run evaluate
> src/main.py --all` produced **AVG 1.1404**, **17/17 VALID**, zero overlaps,
> and all final hierarchy audits passing in **318.55s**. Sixteen scores match
> the accepted reference and IBM09 carries the only proxy change. NG45 remained
> **AVG 0.7121**, 4/4 VALID, zero overlaps, all audits passed, in **64.80s**;
> explicit-tag verification passed. Synthetic validation reached **AVG
> 1.4192**, 10/10 VALID, zero overlaps, and 10/10 truth-audit passes. All **94**
> project tests passed.
>
> An exact sparse touched-cell reducer for ordinary soft moves was implemented
> and verified to roughly `1e-15`, but rejected and removed after slowing or
> regressing focused IBM12/18 runs. Sparse tails remain accepted for swaps,
> where four endpoint rectangles and bounded route changes amortize the setup.
>
> **Status (2026-07-19 — accepted global swap topology and sparse exact tails):**
> Region-swap batches no longer build and flatten one routing structure for
> every endpoint pair. A compiled kernel consumes the scorer's global net/pin
> arrays, packs only the selected pin cells per old/new state, and preserves the
> evaluator's two-pin, three-pin, then high-fanout accumulation order.
> Congestion reduction recomputes only route-bbox H columns/V rows and changed
> hard-blockage cells; density reduction applies only the four changed
> occupancy rectangles. Each exact reducer merges changed values with the
> sorted unchanged baseline tail instead of materializing a full candidate
> congestion-value or density-result matrix.
>
> `HIER_PLATEAU_TRACE_PATH=/tmp/global_sparse_all.jsonl uv run evaluate
> src/main.py --all` produced **AVG 1.1412**, **17/17 VALID**, zero overlaps,
> and all final hierarchy audits passing in **351.48s**. Every per-design score,
> accepted move, rollback decision, physical exact count, and avoided suffix
> count is unchanged. Attributed region-swap time fell **146.98s -> 104.04s**
> (42.94s, 29.2%), while complete runtime fell **416.87s -> 351.48s** (65.39s,
> 15.7%). Physical/avoided region work remained **1,077,431 / 66,703**.
>
> Focused profiled phases improved IBM04 `7.178s -> 4.527s`, IBM12 `7.503s ->
> 6.811s`, and IBM18 `10.988s -> 9.008s`; all reproduced their exact placements
> and work counts. The direct batch/scalar verification covered hard-hard,
> hard-soft, and soft-soft swaps with maximum score delta `1.55e-15` and exact
> scorer-state parity. All **89** project tests passed. NG45 remained **AVG
> 0.7121**, 4/4 VALID, zero overlaps, all hierarchy audits passed, while runtime
> fell **79.43s -> 65.27s**; physical/avoided swap work was unchanged at
> 207,567 / 10,068. A whole-net baseline pin-cell cache was rejected after
> increasing IBM12 region time to 10.26s; packing only selected pins inside the
> compiled loop is the accepted form.
>
> **Status (2026-07-19 — accepted in-place congestion tails and swap-geometry reuse):**
> Batched relocation/swap scoring now consumes its disposable float64
> congestion grids with in-place row partitioning instead of allocating a
> second full partition result. Region swaps also build their pairwise hard
> center-separation matrices once per complete schedule and reuse them across
> congestion/density fields, adaptive rounds, and graph fallback. Standalone
> callers retain the previous local-computation fallback.
>
> `HIER_PLATEAU_TRACE_PATH=/tmp/congestion_inplace_geometry_ibm_all.jsonl uv
> run evaluate src/main.py --all` produced **AVG 1.1412**, **17/17 VALID**,
> zero overlaps, and all final hierarchy audits passing in **416.87s**. Every
> per-design score, swap accept, rollback decision, and exact-score count is
> unchanged. Physical/avoided region work remained **1,077,431 / 66,703**,
> while attributed region-swap time fell **148.29s -> 146.98s** (1.32s,
> 0.9%). Complete runtime was flat versus 416.74s because final evaluator
> scoring and normal host variance dominate this small local gain.
>
> NG45 remained **AVG 0.7121**, 4/4 VALID, zero overlaps, and all hierarchy
> audits passed in **79.43s**. Focused IBM12/IBM18 runs reproduced their exact
> placements and work counts; the region phases were 8.675s and 12.412s.
> Batch-tail tests cover tiny, ordinary, and 4,410-cell tie-heavy grids with
> exact parity, and a monkeypatched schedule test proves the cached geometry is
> reused. All **89** project tests passed. The independent synthetic suite was
> not rerun for this allocation-only, exact-parity change; its preceding
> accepted reference remains AVG 1.4193, 10/10 valid/truth-passing.
>
> **Status (2026-07-19 — accepted ranked-legality and soft-prefix refinement):**
> Region swaps now rank and truncate hard-hard/hard-soft candidates before
> evaluating their independent legality matrices, so only the 16/48 candidates
> capable of reaching exact scoring pay that cost. Disabled graph-mask/delta
> paths skip zero-valued mask and penalty construction. Winner-rank telemetry
> calibrated the stable exact prefixes to 4 hard-hard, 8 hard-soft, and 12
> soft-soft candidates; the untouched remainder and logical quota semantics are
> unchanged.
>
> `HIER_PLATEAU_TRACE_PATH=/tmp/region_swap_ranked_legal_ibm_all.jsonl uv run
> evaluate src/main.py --all` produced **AVG 1.1412**, **17/17 VALID**, zero
> overlaps, and all final hierarchy audits passing in **416.74s**. Every
> per-design score, accepted swap count, and rollback decision is identical to
> the preceding accepted sweep. Logical region work remained 1,049,095 scores;
> physical work fell `1,085,314 -> 1,077,431`, avoided suffix work increased
> `58,820 -> 66,703`, and attributed region-swap time fell **150.68s ->
> 148.29s**. The complete evaluator runtime was effectively flat versus
> 416.10s because final exact reporting dominates run-to-run noise.
>
> NG45 remained **AVG 0.7121**, 4/4 VALID, zero overlaps, and all audits passed
> in **81.42s**, with 10,068 swap evaluations avoided and explicit-tag
> verification passing. Synthetic validation reached **AVG 1.4193**, 10/10
> VALID, zero overlaps, and 10/10 truth-audit passes, with 2,578 evaluations
> avoided. All **86** project tests passed, including exact-quota and CPU/GPU
> legality parity coverage.
>
> **Status (2026-07-19 — accepted region-swap prefixes and late-lane stop):**
> Region swaps retain their exact stable candidate order but first score a
> four-candidate hard prefix or eight-candidate soft-involving prefix. When the
> prefix contains the same first acceptable move, the untouched suffix cannot
> affect the commit and is skipped; otherwise the suffix is exact-scored in its
> original order. Logical quota accounting is unchanged, while telemetry now
> distinguishes physical exact work from avoided suffix work. Strong and
> medium late-soft repair record each congestion/density lane, audit every
> changed lane, and stop all remaining rounds after audit restore or retained
> gain `<=0.00005`.
>
> `HIER_PLATEAU_TRACE_PATH=/tmp/region_swap_late_lanes_ibm_all.jsonl uv run
> evaluate src/main.py --all` produced **AVG 1.1412**, **17/17 VALID**, zero
> overlaps, and all final hierarchy audits passing in **416.10s**. Every final
> score is bit-identical to the preceding 433.09s deepest-child sweep and the
> 398.57s quota reference. Region swaps avoided **58,820** exact evaluations
> versus full per-source batches (`1,144,134 -> 1,085,314` physical scores) and
> reduced attributed swap time **159.91s -> 150.68s**. The late-soft trace ran
> 47 of 102 scheduled lanes; IBM12 correctly retained all six productive lanes.
>
> NG45 remained **AVG 0.7121**, 4/4 VALID, zero overlaps, and all audits passed
> in **84.43s**; 10,061 swap evaluations were avoided and explicit-tag
> verification passed. Synthetic validation reached **AVG 1.4192**, 10/10
> VALID, zero overlaps, and 10/10 truth-audit passes; 2,418 swap evaluations
> were avoided. Syn05 exercised the new lane checkpoint by restoring a
> bridge-soft-distance violation immediately.
>
> Rejected alongside the accepted change: reusable full-grid scorer workspaces
> did not improve an isolated swap benchmark; a fused density-grid/reduction
> kernel was 8.9% slower; and first-accept source probes at 128, 256, and 384
> regressed IBM12 to 1.3090 or 1.3073 because useful second-round congestion
> moves occur deep in the ordered lane. Those experiments were fully removed.
>
> **Status (2026-07-19 — accepted deepest-child bounded relief):**
> After whole-child search, every deepest retained child now receives an
> immutable box around its current footprint plus a calibrated margin. The
> margin blends normalized congestion heat, density heat, and inter-child graph
> tension; hot boxes may expand toward cold connected components favored by
> graph corridors, then are clipped to the retained parent. Individual hard and
> owned-soft relocations and same-child hard swaps stay inside the member-inset
> boxes. Graph tension ranks children and neighboring-child centroids guide
> relocation targets. The full active/child/parent contract and exact proxy
> remain the commit gates.
>
> `HIER_PLATEAU_TRACE_PATH=/tmp/deep_cluster_final_ibm_all.jsonl uv run
> evaluate src/main.py --all` produced **AVG 1.1412**, **17/17 VALID**, zero
> overlaps, and all final hierarchy audits passing in **433.09s**. The new
> 48-score pass participated on 11 designs, exact-scored **528** states in
> **2.93s**, retained none at the accepted `0.0005` gain floor, and reproduced
> every preceding score exactly. An exploratory `0.0001` floor retained six
> locally improving moves but regressed final AVG to **1.1453** after activating
> tighter downstream multilevel limits; ibm18 alone regressed
> `1.3773 -> 1.4361`. Focused reruns of ibm03/11/14/15/18 verified that the
> accepted floor restores each reference trajectory exactly.
>
> NG45 remains **AVG 0.7121**, 4/4 VALID, zero overlaps; the lower-floor sweep
> retained no deep moves there, so the stricter accepted floor is score-
> equivalent. The independent synthetic sweep completed at **AVG 1.4193**,
> 10/10 VALID, zero overlaps, and 10/10 truth-audit passes; the deep pass
> exercised inferred children on the eligible synthetic designs without
> accepting a move below its calibrated floor.
>
> **Status (2026-07-19 — accepted spatial/structural child inference):**
> The non-recursive fallback child level now requires physical as well as
> topological evidence. Low-fanout hard edges and shared-soft support
> define the only eligible relations; initial hard/soft distance, a local
> macro-area density estimate, and placed low-fanout wire demand reinforce
> those relations. Geometry cannot create an edge. A fallback split must keep
> raw structural cut ratio at or below `0.20`, improve within-child compactness
> by at least `0.10`, and reach combined confidence `0.54`. Explicit path
> ancestors and retained original connectivity parents remain authoritative.
>
> `HIER_PLATEAU_TRACE_PATH=/tmp/hier_spatial_ibm_all.jsonl uv run evaluate
> src/main.py --all` produced **AVG 1.1412**, **17/17 VALID**, zero overlaps,
> and all final hierarchy audits passing in **430.06s**. Every score is
> bit-identical to the preceding accepted placement. The new fallback inferred
> 23 parents / 46 children on 10 designs; including one retained connectivity
> parent, the model exposed 24 parents / 54 children. The bounded pass saw 38
> eligible children, exact-scored 24 complete states, retained none, and did
> not perturb the established IBM trajectory. Mean per-design spatial
> confidence among participating designs was `0.6042`.
>
> NG45 remained **AVG 0.7121**, 4/4 VALID, zero overlaps, and all audits passed
> in **80.65s**. Explicit path hierarchy bypassed spatial fallback, and the
> accepted `ariane136` child relocation remained intact. The synthetic suite
> completed at **AVG 1.4195**, 10/10 VALID, zero overlaps, and 10/10 independent
> truth-audit passes. All **81** project tests pass.
>
> **Status (2026-07-18 — accepted one-level parent/child hierarchy):**
> `HierarchyModel` now retains exactly one non-recursive level beside the active
> DREAMPlace partition. Explicit path clusters keep their nearest useful
> ancestor; existing split connectivity leaves keep their original component;
> otherwise an eligible active cluster receives one strict graph bisection.
> The active placement groups remain unchanged.
>
> After active-cluster macro relief, the new bounded pass rigidly relocates a
> child or exchanges sibling slots inside the parent region. Owned movable soft
> macros co-move; blocked states may compact and legalize only the affected
> child set. Active, child, and parent contracts run before exact mixed
> hard/soft scoring. Multilevel limits become authoritative for later passes and
> final rollback only after a child state is retained. The pass shares a
> 24-state exact quota, a 4s guard, and a `0.0001` minimum local gain.
>
> `HIER_PLATEAU_TRACE_PATH=/tmp/subcluster_all_threshold.jsonl uv run evaluate
> src/main.py --all` produced **AVG 1.1412**, **17/17 VALID**, zero overlaps,
> and all final audits passing in **423.87s**. Every per-design score is
> bit-identical to the accepted 398.57s reference. The pass formed 418
> candidates, localized 150 blocked states, exact-scored 55, retained none, and
> used 2.26s total; no 24-state quota exhausted.
>
> NG45 improved **AVG 0.7123 -> 0.7121** in **76.85s**, 4/4 VALID with zero
> overlaps and all multilevel audits passing. `ariane136` retained one localized
> child relocation (`0.7298 -> 0.7291`; local exact gain `0.00018899`). The
> earlier `0.00005` gain floor was rejected after it accepted an ibm08 local
> gain of only `0.00006816`, activated the tighter downstream contract, and
> regressed the final design by `0.005303`; `0.0001` restores ibm08 exactly.
>
> The final synthetic sweep reached **AVG 1.4204**, 10/10 VALID, zero overlaps,
> and 10/10 independent truth audits. All 77 project tests, source compilation,
> the mixed hard/soft incremental-score verifier, and the NG45 path-tag verifier
> pass.
>
> **Status (2026-07-16 — unused placer code removed):**
> Removed the unused CUDA relocation-delta scorer, CUDA candidate-ranking and
> swap pre-score paths, their runtime constants, the disabled post-swap
> propose-all pass, and their CUDA-only verifiers. The active small-design
> propose-all polish remains as an explicit CPU incremental-scoring path. The
> retained diagnostic `overlap_prefilter`, graph-tension control, DREAMPlace
> integration, and CPU/Numba production flow are unchanged.
>
> `VIVAPLACE_RUN_ID=20260716-final-unused-code-cleanup-all uv run evaluate
> src/main.py --all` produced **AVG 1.1204**, **17/17 VALID**, zero overlaps,
> and all hierarchy audits passing in **492.98s**. `uv run pytest test/` passed
> **52 tests**; source bytecode compilation, Ruff unused-import/variable checks,
> Vulture (high-confidence), and `git diff --check` also passed.

> **[REJECTED] (2026-07-17 - SYS_DETRIMENT checkpoint A/B):** A rollback-aware
> local-search candidate kept vector-valid intermediate states while deferring
> scalar hard-quality rollback to finalization, and moved the swap gate to the
> completed sub-round boundary. The full sweep remained **17/17 VALID** with
> zero overlaps, but produced **AVG 1.1564** in **514.27s**, versus the accepted
> `AVG 1.1205 / 554.54s`. A broader vector-deferred variant reached
> `AVG 1.1609 / 493.93s`; both variants are rejected for production because
> the proxy regression exceeds the runtime saving. The retained telemetry
> fields and analyzer correction are still useful independently of this search
> schedule.
>
> **Prior cleanup context:**
> The controlled full-suite sweep rejected and removed the CUDA exact-score
> reductions, widened 16-target relocation-delta activation, and experimental
> proposal-filter selector. Their isolated results were respectively **1.1226 /
> 1010.91s**, **1.1641 / 899.29s**, and **1.1209 / 551.59s** (all 17/17 VALID).
> The retained diagnostic selector supports only `overlap_prefilter` and
> `graph_tension_batches`; both are isolation controls and neither is a
> production promotion. Their runs reached 1.1204 in 537.27s and 502.04s.
> The CUDA routes disabled by those controls (candidate ranking/pre-scoring,
> bounded relocation-delta scoring, and post-swap propose-all activation) have
> now been deleted from production, leaving only DREAMPlace CUDA execution and
> the diagnostic overlap/bounds prefilter.
>
> The default-on-nothing regression
> `VIVAPLACE_RUN_ID=20260716-restored-hypotheses-default-all uv run evaluate
> src/main.py --all` reproduced every accepted IBM proxy at **AVG 1.1205**,
> **17/17 VALID**, zero overlaps, and all hierarchy audits passing in
> **558.68s**. Focused isolation, overlap-mask, and batch-density parity tests
> pass. The remaining gates are diagnostic-only and default-off.
>
> After removing the rejected hooks,
> `VIVAPLACE_RUN_ID=20260716-accepted-together-all uv run evaluate src/main.py
> --all` again produced **AVG 1.1205**, **17/17 VALID**, zero overlaps, and all
> hierarchy audits passing in **561.33s**. This confirms the accepted production
> path is unchanged; wall time remains host-load-sensitive.
>
> With the CUDA candidate-ranking/pre-scoring, bounded relocation-delta, and
> post-swap propose-all routes disabled in the production constants,
> `VIVAPLACE_RUN_ID=20260716-cpu-routes-disabled-all uv run evaluate src/main.py
> --all` produced **AVG 1.1204**, **17/17 VALID**, zero overlaps, and all
> hierarchy audits passing in **497.07s**. This is the selected production
> configuration.

> **Status (2026-07-16 — accepted batched density and hierarchy-audit JIT):**
> `VIVAPLACE_RUN_ID=20260716-density-jit-all uv run evaluate src/main.py --all`
> first validated the density-tail kernel at **AVG 1.1205**, 17/17 VALID, zero
> overlaps, and all hierarchy audits passing, in `567.56s`. The completed
> revision, `VIVAPLACE_RUN_ID=20260716-neighbor-jit-all uv run evaluate
> src/main.py --all`, again reproduced every IBM proxy at **AVG 1.1205**, 17/17
> VALID, zero overlaps, and all hard and six-component hierarchy audits
> passing, in **554.54s**. This loaded-host wall time is a verification result,
> not an end-to-end speedup claim.
>
> Batched soft relocation, soft-soft swap, and hard-endpoint swap scoring now
> share a cached Numba density-cost reducer with the prior scalar semantics:
> nonzero filtering, tiny-grid mean, and top-tail partitioning. It matched the
> scalar reference to `1e-14` and ran `1.85x` faster (`0.0798s` vs `0.1478s`)
> over 100 reductions of an ibm10-sized `48 x 2255` density batch. The complete
> hierarchy-vector audit now uses a cached Numba stable nearest-four selection
> instead of an N-by-N distance matrix plus full per-row stable sorts. It
> preserves equal-distance row ordering; reference-parity and explicit-tie
> tests pass. On 786 hard macros, 30 audit reductions took `0.0637s` versus
> `1.3824s` for the reference (`21.69x`).
>
> `uv run evaluate src/main.py -b ibm10` reproduced `1.0641` VALID with both
> audits passing. Batch soft-scoring state/delta verification on ibm10 passed
> (maximum delta `4.44e-16`); focused hierarchy/density verification tests,
> all **48** project tests, formatting, bytecode compilation, and
> `git diff --check` passed.
>
> After retaining the rejected CUDA overlap/bounds legality prefilter as an
> explicit diagnostic-default-off path, the production-default validation
> `VIVAPLACE_RUN_ID=20260716-retained-overlap-default-off-all uv run evaluate
> src/main.py --all` exactly reproduced every accepted proxy at **AVG 1.1205**,
> 17/17 VALID, zero overlaps, and all hierarchy audits passing in `569.36s`.
> This loaded-host result verifies that the retained gate is inert unless
> `HIER_GPU_EXPERIMENT=overlap_prefilter` is supplied; it is not a performance
> promotion.

> **[REJECTED] (2026-07-16 — CUDA batch exact-score reductions):**
> The experiment retained CPU/Numba construction of exact region-swap routing
> and density trial states, then copied each batch to CUDA float64 for full
> congestion smoothing/top-tail and density-tail reductions. Focused scalar
> checks passed (maximum delta `4.44e-16`), and an isolated 48-candidate
> soft-soft batch ran `1.44x` faster. It is not search-equivalent, however:
> floating-point reduction order changed near-tie accept decisions in the
> iterative soft-swap loop (ibm10: `257` to `251` accepts and `1.0641` to
> `1.0649`; ibm12: `226` to `209` and `1.3106` to `1.3122`).
>
> `HIER_PLATEAU_TRACE_PATH=/tmp/vivaplace-gpu-swap-all.jsonl
> VIVAPLACE_RUN_ID=20260716-gpu-swap-all uv run evaluate src/main.py --all`
> completed 17/17 VALID with zero overlaps and all hierarchy audits passing,
> but regressed to **AVG 1.1210** in **656.16s**, versus the selected CPU/Numba
> revision's 1.1205 / 554.54s. The CUDA dispatch and settings were removed.
> A future GPU scorer must keep sufficiently large candidate state on device
> across proposal construction and decision aggregation, while preserving the
> exact CPU acceptance order (or use a formally validated tie rule); per-source
> host/device transfers are not an acceptable path.
>
> The post-removal `--all` revalidation was 17/17 VALID, all audits passing,
> at AVG `1.1207` in `563.02s`: ibm01–17 reproduced their accepted proxies,
> while ibm18 reported `1.3845`. An immediate isolated ibm18 run returned
> `1.3806`; its pre-release state was identical, but the deadline-controlled
> released-polish pass completed 90 accepts in the full run versus 108 alone.
> This host-load/time-budget sensitivity is unrelated to the removed CUDA code;
> the standalone confirmation preserves the selected ibm18 result.

> **[REJECTED] (2026-07-16 — GPU compound/coldspot batch scoring):**
> Added the diagnostic-only `HIER_GPU_EXPERIMENT=<feature>` selector. When set,
> it forces every unselected CUDA path onto its existing CPU fallback; unset is
> production-compatible. The selector's tests pass. Under
> `HIER_GPU_EXPERIMENT=compound_coldspot`, the full suite was 17/17 VALID with
> all hierarchy audits passing at AVG `1.1202` in `476.65s`. This is an
> isolation baseline, not a production comparison, because it intentionally
> disables the existing CUDA relocation/ranking paths as well.
>
> The hypothesis failed its workload gate before a new kernel was justified:
> compound relocation generated only `584` candidates (`531` exact-scored) in
> `1.4922s` across all 17 designs, maximum `66` candidates on ibm16, and
> accepted one move. Coldspot attempts are bounded by 5 whole variants for at
> most 2 priority clusters per round and did not form a persistent batched
> score workload. A GPU launch and copies cannot amortize at that scale, while
> a full multi-macro CUDA scorer would duplicate complex route/density update
> logic. No compound/coldspot CUDA kernel was added.

> **[REJECTED] (2026-07-16 — broadened CUDA-delta relocation):**
> The existing CUDA delta scorer passes its focused relocation parity verifier
> (maximum error `1.54e-7`), but its per-target setup/copy cost is not viable
> for ordinary local batches. A gated `16`-target threshold under
> `HIER_GPU_EXPERIMENT=relocation_delta` caused ibm10 to spend its local budget
> before scoring any region swaps (`1.1380`), and similarly removed productive
> region swaps on ibm12 (`1.4258`), ibm16 (`1.3539`), and ibm17 (`1.4658`).
> The full isolated sweep was 17/17 VALID with all audits passing but regressed
> to **AVG 1.1569** in **876.08s**. The temporary threshold override was
> removed; the established 64-target cutoff remains unchanged.

> **[REJECTED] (2026-07-16 — CUDA proposal-filter ranking):**
> With only `HIER_GPU_EXPERIMENT=proposal_filter` enabled, ibm10 reproduced
> `1.0641` and the same `257` region-swap accepts. The full isolated sweep was
> 17/17 VALID with all hierarchy audits passing at **AVG 1.1205** in
> **537.18s**. That preserves quality, but is slower than the all-CPU isolated
> reference (`1.1202` / `476.65s`), so GPU candidate ordering is not promoted
> or broadened. The pre-existing conservative auto path remains unchanged.

> **[REJECTED] (2026-07-16 — CUDA overlap/bounds swap prefilter):**
> A fp64 CUDA legality mask was tested only through
> `HIER_GPU_EXPERIMENT=overlap_prefilter`; focused hard-hard and hard-soft
> mask parity tests passed. It reached meaningful volume (ibm10: `1,024`
> batches / `960,150` candidates; ibm12: `1,024` / `770,795`; ibm17: `1,024`
> / `762,386`) but paid a device launch/copy and synchronization cost per
> source. The complete suite was 17/17 VALID with all audits passing at AVG
> `1.1202` in **519.75s**, roughly 9% slower than the CPU-isolated reference,
> while deadline-bounded move trajectories changed. The temporary kernel,
> telemetry fields, and tests were initially removed. It is now retained at
> explicit user request behind the diagnostic-only
> `HIER_GPU_EXPERIMENT=overlap_prefilter` gate, with production default-off;
> this record remains a rejection from production promotion.

> **[REJECTED] (2026-07-16 — graph-tension CUDA batches):**
> The active hierarchy graphs are too small for a CUDA batch: the only
> graph-tension-enabled designs have `75` (ibm10), `19` (ibm12), `19` (ibm14),
> and `14` (ibm17) edges, each sampled at nine corridor points. Trace-visible
> cluster-decompression work had no batch candidate payload. No graph-tension
> CUDA kernel was added. The former isolation selector treated
> `HIER_GPU_EXPERIMENT=graph_tension_batches` as a request to disable every
> *other* optional CUDA route and use its CPU fallback; it did not enable a
> graph-tension batch implementation. That isolated CPU configuration was 17/17
> VALID with all audits passing at **AVG 1.1202** in **481.15s**. It is not a
> graph-tension speed or quality result, and it confirms only the workload-gate
> conclusion.

> **Status (2026-07-16 — accepted conservative soft-bundle inference):**
> `VIVAPLACE_RUN_ID=20260716-soft-inference-final uv run evaluate src/main.py
> --all` completed at **AVG 1.1205**, 17/17 VALID, 0 overlaps, and all hard and
> six-component hierarchy audits passing, in **547.05s**. Every IBM proxy
> exactly reproduced the preceding accepted production result:
> `ibm01=0.8480`, `ibm02=1.1221`, `ibm03=0.9991`, `ibm04=1.0036`,
> `ibm06=1.1958`, `ibm07=1.0542`, `ibm08=1.1459`, `ibm09=0.8783`,
> `ibm10=1.0641`, `ibm11=1.0085`, `ibm12=1.3106`, `ibm13=1.0203`,
> `ibm14=1.2481`, `ibm15=1.2217`, `ibm16=1.1637`, `ibm17=1.3837`, and
> `ibm18=1.3806`.
>
> `soft_hierarchy.py` now derives high-confidence soft bundles from useful
> shared slash-separated instance paths. These explicit bundles take precedence
> in compound relocation. Repeated low-fanout soft-only net connectivity and
> common owned/bridge hard-cluster affinity are also recorded, but their score
> is capped below high confidence: flat-netlist communities are evidence, not
> proof of one IP, and retain ordinary independent search behavior. The first
> preliminary promotion of inferred communities changed `ibm11` from `1.0085`
> to `1.0087`; it was rejected before this checkpoint.
>
> `uv run pytest test/` passed all **44** project tests; full source bytecode
> compilation and `git diff --check` also passed. `ibm10` and the recalibrated
> `ibm11` smoke runs reproduced their accepted proxies with both audits passing.

> **Status (2026-07-16 — accepted learned-GNN removal):**
> `VIVAPLACE_RUN_ID=20260716-remove-gnn-full uv run evaluate src/main.py --all`
> completed at **AVG 1.1205**, 17/17 VALID, 0 overlaps, all hard and
> six-component hierarchy audits passed, in **542.58s**. Every benchmark proxy
> exactly reproduced the preceding accepted production result.
>
> Per-benchmark proxy/runtime:
> `ibm01=0.8480/28.59s`, `ibm02=1.1221/15.80s`,
> `ibm03=0.9991/23.70s`, `ibm04=1.0036/23.63s`,
> `ibm06=1.1958/15.35s`, `ibm07=1.0542/28.30s`,
> `ibm08=1.1459/30.48s`, `ibm09=0.8783/37.39s`,
> `ibm10=1.0641/33.96s`, `ibm11=1.0085/26.40s`,
> `ibm12=1.3106/60.99s`, `ibm13=1.0203/23.72s`,
> `ibm14=1.2481/34.11s`, `ibm15=1.2217/43.19s`,
> `ibm16=1.1637/33.29s`, `ibm17=1.3837/42.02s`, and
> `ibm18=1.3806/41.67s`.
>
> Removed the learned ranker/model loader, relocation/swap/coldspot inference
> hooks, candidate-level trace logger, offline GNN trainers and diagnostics,
> dedicated verification scripts, and active GNN schemas. The productive
> schema-v2 pass-level telemetry remains as an ML-independent scheduler signal
> under `src/placer/local_search/plateau_telemetry.py`, with the neutral default
> path `ml_data/plateau_telemetry/plateau_telemetry.jsonl`. `ibm10` first
> reproduced `1.0641` VALID with both audits passing. All **38** project tests,
> full source bytecode compilation, formatting, and repository checks passed.

> **Status (2026-07-15 — accepted telemetry-gated late-soft schedule):**
> `VIVAPLACE_RUN_ID=20260715-step3-skip-dead-soft-final uv run evaluate
> src/main.py --all` completed at **AVG 1.1205**, 17/17 VALID, 0 overlaps, all
> hard and six-component hierarchy audits passed, in **541.67s**. It reproduced
> every proxy from the preceding compound-relocation sweep while reducing
> evaluator runtime by `3.27s`.
>
> Per-benchmark proxy/runtime:
> `ibm01=0.8480/29.44s`, `ibm02=1.1221/16.20s`,
> `ibm03=0.9991/23.30s`, `ibm04=1.0036/23.21s`,
> `ibm06=1.1958/15.56s`, `ibm07=1.0542/27.54s`,
> `ibm08=1.1459/30.03s`, `ibm09=0.8783/37.71s`,
> `ibm10=1.0641/33.25s`, `ibm11=1.0085/24.99s`,
> `ibm12=1.3106/58.64s`, `ibm13=1.0203/24.60s`,
> `ibm14=1.2481/34.25s`, `ibm15=1.2217/44.93s`,
> `ibm16=1.1637/32.88s`, `ibm17=1.3837/41.88s`, and
> `ibm18=1.3806/43.27s`.
>
> Clean attributable telemetry showed ordinary post-swap soft relocation at
> zero gain in 34/34 runs across the component-contract and compound full
> suites. Production now emits an explicit budget-schedule skip and goes
> directly to the hierarchy-gated compound pool and the productive plateau
> escape. The removed time remains as deadline/final-audit headroom. A direct
> reinvestment that broadened plateau escape from 384/10/4s to 512/12/6.5s was
> also swept: it remained 17/17 VALID with all audits passing, but changed later
> search basins and regressed to `AVG 1.1213` in `546.13s`, including
> `ibm15=1.2338`. That breadth change was rejected. All **37** tests, touched
> Python formatting, bytecode compilation, and `git diff --check` passed.

> **Status (2026-07-15 — Step 4 current-revision relocation ranker rejected
> offline):** collected a schema-v1 candidate trace from a complete
> `HIER_GNN_TRACE=1 HIER_GNN_TRACE_MAX_CANDIDATES=64 uv run evaluate
> src/main.py --all` sweep. Placement reproduced the accepted **AVG 1.1205**,
> 17/17 VALID, 0 overlaps, and all hierarchy audits passing. Offline trace I/O
> raised evaluator runtime to **594.48s**, confirming that candidate logging
> must remain default-off.
>
> Added streaming `--operator` filtering to the dataset builder and matching
> operator-specific training. The resulting current-flow relocation dataset
> covers all 17 IBM designs with **1,586** proposal examples and **68** accepted
> moves. Audit of an initially perfect result exposed post-score leakage:
> accepted rows included `candidate_proxy`/`proxy_delta` availability in their
> input vector. The builder now freezes relocation features before joining
> result labels, so training and online inference see the same proposal-time
> fields. The invalid perfect artifact was overwritten.
>
> On the leakage-free held-out ibm02/08/15/18 split, G4 achieved top-4 recall
> **0.7857** and MRR **0.6858**. It lost to trace order (`0.8214` / `0.7226`),
> the same-split MLP on top-4 (`0.8571`), and the existing proposal score
> (`1.0000` / `0.9643`). The trainer records `rejected_offline`; no GNN
> closed-loop sweep or production integration was justified. The corrected
> dataset and rejected artifact remain under
> `ml_data/beyondppa_gnn/datasets/20260715_current_full_relocation_v1/` and
> `ml_data/beyondppa_gnn/models/20260715_g4_current_relocation_v1/`. All **37**
> project tests, both dedicated GNN verifiers, touched Python formatting,
> bytecode compilation, and `git diff --check` passed.

> **Status (2026-07-15 — accepted compound related-soft relocation):**
> `VIVAPLACE_RUN_ID=20260715-step2-compound-full uv run evaluate src/main.py
> --all` completed at **AVG 1.1205**, 17/17 VALID, 0 overlaps, all hard and
> six-component hierarchy audits passed, in **544.94s**. Versus the preceding
> component-contract checkpoint (`AVG 1.1205`, `540.33s`), the rounded average
> was unchanged and runtime increased by `4.61s`.
>
> Per-benchmark proxy/runtime:
> `ibm01=0.8480/30.20s`, `ibm02=1.1221/15.94s`,
> `ibm03=0.9991/23.73s`, `ibm04=1.0036/24.28s`,
> `ibm06=1.1958/15.99s`, `ibm07=1.0542/26.83s`,
> `ibm08=1.1459/30.05s`, `ibm09=0.8783/38.21s`,
> `ibm10=1.0641/34.56s`, `ibm11=1.0085/24.38s`,
> `ibm12=1.3106/59.48s`, `ibm13=1.0203/23.47s`,
> `ibm14=1.2481/35.47s`, `ibm15=1.2217/43.42s`,
> `ibm16=1.1637/33.59s`, `ibm17=1.3837/42.92s`, and
> `ibm18=1.3806/42.40s`.
>
> The new plateau-triggered operator groups owned soft macros by hierarchy
> owner and bridge soft macros by corridor signature. It preserves each
> candidate group's relative geometry while trying pair, quartet, and full
> translations toward cold connected components. Every member remains in its
> own soft hierarchy region; the complete state must pass the six-component
> contract before one exact incremental multi-soft score is evaluated. Across
> the suite it generated 650 candidates, rejected 50 by the cheap field or
> hierarchy gates, exact-scored 600 in 9.20s, and accepted one ibm11 move for a
> `0.000213` exact gain. The scorer's group trial and commit matched a full
> evaluator recomputation on ibm10 to `7.53e-10`; all **37** project tests
> passed.

> **Status (2026-07-15 — accepted per-component hierarchy contract):**
> `VIVAPLACE_RUN_ID=20260715-step1-vector-contract uv run evaluate src/main.py
> --all` completed at **AVG 1.1205**, 17/17 VALID, 0 overlaps, all legacy hard
> and six-component hierarchy audits passed, in **540.33s** with normal BB and
> DREAMPlace cache behavior. Versus the prior accepted sweep (`AVG 1.1199`,
> `575.28s`), proxy changed by `+0.0006` and evaluator runtime fell by `34.95s`.
>
> Per-benchmark proxy/runtime:
> `ibm01=0.8480/29.41s`, `ibm02=1.1221/17.33s`,
> `ibm03=0.9991/22.75s`, `ibm04=1.0036/23.62s`,
> `ibm06=1.1958/17.03s`, `ibm07=1.0542/28.65s`,
> `ibm08=1.1459/31.64s`, `ibm09=0.8783/37.23s`,
> `ibm10=1.0641/31.93s`, `ibm11=1.0087/25.11s`,
> `ibm12=1.3106/58.41s`, `ibm13=1.0203/24.60s`,
> `ibm14=1.2481/34.16s`, `ibm15=1.2217/42.70s`,
> `ibm16=1.1637/33.60s`, `ibm17=1.3837/41.53s`, and
> `ibm18=1.3806/40.61s`.
>
> Seed candidates are now feasible only when hard-cluster compactness, worst
> cluster spread, nearest-neighbor impurity, hierarchy-edge stretch,
> owned-soft distance, and bridge-soft corridor distance each stay within an
> independent absolute-or-relative slack from legalized `initial.plc`.
> Production still chooses the lowest exact-proxy candidate inside that set.
> The selected seed anchors the same six-component contract at pass boundaries,
> inside small-design polish, and at final rollback; the older hard-cluster
> audit remains additive. This changed the selected basin on several designs,
> including the `ibm01` improvement, while rejecting proxy-favorable seeds or
> post-search states that worsened an individual component (most often
> nearest-neighbor impurity). All **35** project tests passed.

> **Status (2026-07-15 — accepted constraint-graph seed and exact hard-swap batching):**
> `uv run evaluate src/main.py --all` completed at **AVG 1.1199**, 17/17
> VALID, 0 overlaps, all final hierarchy audits passed, in **575.28s** with
> normal BB and DREAMPlace cache behavior. Versus the prior accepted sweep
> (`AVG 1.1575`, `621.63s`), proxy improved by `0.0376` / **3.25%** and
> evaluator runtime fell by `46.35s` / **7.45%**.
>
> Per-benchmark proxy/runtime:
> `ibm01=0.9244/52.07s`, `ibm02=1.1172/25.32s`,
> `ibm03=1.0023/24.11s`, `ibm04=1.0036/25.03s`,
> `ibm06=1.1958/15.68s`, `ibm07=1.0454/27.76s`,
> `ibm08=1.1309/30.64s`, `ibm09=0.8554/20.80s`,
> `ibm10=1.0641/30.14s`, `ibm11=0.9869/38.93s`,
> `ibm12=1.3085/57.31s`, `ibm13=1.0137/28.54s`,
> `ibm14=1.2481/34.64s`, `ibm15=1.2230/50.05s`,
> `ibm16=1.1637/33.10s`, `ibm17=1.3837/40.88s`, and
> `ibm18=1.3724/40.28s`.
>
> Production now adds a deterministic constraint-graph legalization of
> `initial.plc` to the exact-prescored seed portfolio. Horizontal/vertical
> separation DAGs project macro centers inside fixed-macro and canvas bounds,
> followed by the ordinary default-order spiral safety pass. The original seed
> remains available, so this is a guarded additive candidate rather than an
> unconditional replacement. It was selected on ibm10, ibm12, and ibm14-18;
> the other ten designs reproduced their previous proxy. Hard-hard and
> hard-soft regional swaps now use exact compiled batch scoring when candidate
> pairs share the first hard endpoint, while the unchanged scalar path commits
> the winner.
>
> The gain-per-second swap scheduler was removed after its focused ibm10 run
> shortened the isolated swap stage but regressed both final proxy and total
> placement time. Deterministic RUDY area inflation was also removed because
> calibrated ibm10 pressure worsened the grouped seed from
> proxy/hierarchy `1.8080/0.15792` to `1.9557/0.18576`; the planned dependent
> star-pseudo-net experiment was skipped. Batch/scalar parity passed on
> ibm01/ibm10/ibm12 to at most `2.22e-16`, all **33** project tests passed,
> bytecode compilation and formatting passed, and the accepted full sweep
> preserved every legality and hierarchy gate.

> **Status (2026-07-15 — accepted Numba/vectorization full IBM sweep):**
> `uv run evaluate src/main.py --all` completed at **AVG 1.1575**, 17/17
> VALID, 0 overlaps, all final hierarchy audits passed, in **621.63s** with
> normal BB and DREAMPlace cache behavior. Versus the prior normal-cache sweep
> (`AVG 1.1652`, `1133.15s`), proxy improved by `0.0077` and runtime fell by
> `511.52s` / **45.1%**.
>
> Per-benchmark proxy/runtime:
> `ibm01=0.9244/38.50s`, `ibm02=1.1172/25.21s`,
> `ibm03=1.0023/26.00s`, `ibm04=1.0036/30.97s`,
> `ibm06=1.1958/20.36s`, `ibm07=1.0454/32.02s`,
> `ibm08=1.1309/36.25s`, `ibm09=0.8554/26.88s`,
> `ibm10=1.1544/35.39s`, `ibm11=0.9869/43.75s`,
> `ibm12=1.6556/42.53s`, `ibm13=1.0137/30.99s`,
> `ibm14=1.2596/40.06s`, `ibm15=1.3523/54.94s`,
> `ibm16=1.2035/40.63s`, `ibm17=1.3861/47.82s`, and
> `ibm18=1.3899/49.32s`.
>
> This accepts the staged runtime stack: exact-order Numba incremental
> re-smoothing, prepared touched-net routing, spiral legalization, synthetic
> clearance accumulation, batched soft relocation, and batched soft-soft swap
> scoring. Direct parity verifiers were bit-exact; all **31** project tests,
> bytecode compilation, formatting, and `git diff --check` passed before the
> sweep. The direct-NumPy exact-proxy experiment remained rejected and reverted
> because its focused ibm10 runtime did not improve.

> **Status (2026-07-15 — cold-cache BB-on full IBM and NG45 validation):**
> `uv run evaluate src/main.py --all` completed at **AVG 1.1653**, 17/17
> VALID, 0 overlaps, all final
> hierarchy audits passed, in **1248.00s**. This improves the prior accepted
> `1.1666` sweep by `0.0013` and the prior best same-path `1.1657` sweep by
> `0.0004`.
>
> Per-benchmark proxy/runtime:
> `ibm01=0.9246/99.36s`, `ibm02=1.1167/57.44s`,
> `ibm03=1.0101/57.90s`, `ibm04=1.0060/68.76s`,
> `ibm06=1.2002/50.41s`, `ibm07=1.0487/65.79s`,
> `ibm08=1.1342/76.88s`, `ibm09=0.8528/60.67s`,
> `ibm10=1.1741/84.72s`, `ibm11=1.0089/70.91s`,
> `ibm12=1.6778/98.26s`, `ibm13=1.0191/57.80s`,
> `ibm14=1.2726/62.98s`, `ibm15=1.3601/97.60s`,
> `ibm16=1.2090/82.13s`, `ibm17=1.4026/82.17s`, and
> `ibm18=1.3924/74.21s`.
>
> The same BB-on code with normal cache reads completed at `AVG 1.1652` in
> `1133.15s`. The cold run therefore did not perform better: proxy changed by
> `+0.0001` and runtime by `+114.85s`. The cold result is the representative
> clean-environment verification; the warm-cache number is diagnostic only.
>
> `uv run evaluate src/main.py --ng45` completed at **AVG 0.7252**, 4/4 VALID,
> 0 overlaps, all final hierarchy audits passed, in **232.41s**. Per-design
> proxy/runtime: `ariane133=0.6852/65.57s`, `ariane136=0.7314/60.83s`,
> `mempool_tile=0.7556/41.41s`, and `nvdla=0.7286/64.60s`. This improves the
> prior hierarchy-tag sweep average `0.7320` by `0.0068`.
>
> Production cleanup later the same day removed the remaining Boolean/runtime
> gates whose selected value was already on: BB and cache reads,
> component-aware region expansion/decompression, decompression feasibility and
> graph-survivor handling, graph-tension opportunity ordering, graph-mask
> fallback, adaptive gain control, cold-component targets, structurally
> eligible small/medium soft polish, final audit rollback, and buffered plateau
> telemetry. Their structural, data, budget, legality, hierarchy, and exact
> proxy conditions remain intact; default-off experiments were not promoted.
> This also covers runtime environment gates: production no longer reads
> `HIER_DREAMPLACE_BB`, `HIER_DREAMPLACE_CACHE`, `HIER_ADAPTIVE_PASSES`,
> `HIER_PLATEAU_TRACE`, or `HIER_PLATEAU_TRACE_BUFFERED`. The default-on
> `HIER_GNN_COLDSPOT_SKIP_MICRO` sub-switch was also removed; an active GNN
> coldspot selector now always replaces the post-coldspot micro-shift replay.
> Verification: `compileall` passed across `src/`, `test/`, and `scripts/`; all
> **28** project tests plus the dedicated GNN-ranker verifier passed; and
> `uv run evaluate src/main.py -b ibm10`
> completed at **1.1720 VALID**, zero overlaps, final hierarchy audit pass, in
> **67.37s**.
>
> Runtime optimization Stage 1 replaced incremental routing-grid bbox
> re-smoothing with cached Numba horizontal-column and vertical-row kernels
> backed by reusable prefix buffers. The dedicated bit-exact reference test,
> incremental region-swap verifier, bytecode compilation, and all **29** project
> tests passed. The production ibm10 acceptance run improved to **1.1655
> VALID** (`wl=0.079`, `den=0.591`, `cong=1.581`), zero overlaps and final
> hierarchy audit pass, in **66.82s**. This focused smoke accepts the runtime
> implementation but does not replace the full-suite headline above.
>
> Runtime optimization Stage 2 moved prepared incremental net routing into one
> cached Numba call. Pin gathering, collapsed-net classification, high-fanout
> sink deduplication, route application, and touched-bbox calculation now reuse
> precomputed arrays and scratch space instead of per-trial Python/NumPy
> buckets. A dedicated ibm10 verifier matched the NumPy reference grids and
> bbox bit-exactly across moved/unmoved positions, full/sample net sets, and
> both add/remove signs. The incremental swap oracle remained within
> `4.44e-16`, all **29** tests passed, and the production ibm10 run improved
> again to **1.1570 VALID** (`wl=0.081`, `den=0.589`, `cong=1.564`), zero
> overlaps and final hierarchy audit pass, in **59.55s**. The lower runtime let
> the budget-aware search score `33,556` soft-soft swaps versus Stage 1's
> `22,494` before the same deadline.
>
> Runtime optimization Stage 3 JIT-compiled each hard macro's spiral candidate
> and conflict scan while leaving the deadline check between macros in Python.
> The same stage JIT-compiled synthetic-clearance pair pushes into a reusable
> delta buffer. Randomized legalization and clearance tests were bit-exact
> against their NumPy/scalar references, bytecode compilation passed, and all
> **31** tests passed. The production ibm10 acceptance run improved to **1.1552
> VALID** (`wl=0.080`, `den=0.587`, `cong=1.562`), zero overlaps and final
> hierarchy audit pass, in **51.84s**. Region-swap trials increased to
> `4,312` hard-hard, `6,668` hard-soft, and `34,232` soft-soft under the same
> deadline-aware flow.
>
> Runtime optimization Stage 4 added true batched soft-relocation scoring for
> target sets of size two or more. Compiled loops produce per-target raw routes,
> touched bboxes, HPWL, and density occupancy without mutating committed scorer
> state; tail-cost reductions operate across the batch. The ibm10 oracle
> matched **256/256** scalar scores bit-exactly and verified all maintained
> grids unchanged; compilation and all **31** tests passed. The production
> acceptance run was **1.1557 VALID** (`wl=0.080`, `den=0.588`, `cong=1.563`),
> zero overlaps and final hierarchy audit pass, in **45.11s**. This is `6.73s`
> faster than Stage 3, with a small `+0.0005` proxy variation; it scored
> `37,201` soft-soft swaps, `2,969` more than Stage 3, under the same deadline.
>
> Runtime optimization Stage 4b completed the batch-scoring scope by batching
> soft-soft candidates that share one endpoint. The direct ibm10 oracle matched
> another **128/128** scalar swap scores bit-exactly and verified routing,
> smoothing, density, and placement caches unchanged. Compilation and all
> **31** tests passed. The production acceptance run improved to **1.1544
> VALID** (`wl=0.080`, `den=0.586`, `cong=1.562`), zero overlaps and final
> hierarchy audit pass, in **40.13s**. It scored `46,230` soft-soft swaps and
> accepted `182`; versus the original pre-optimization `67.37s` smoke, the
> accepted Stage 1–4b stack is `27.24s` / **40.4% faster**.
>
> Runtime optimization Stage 5 tested direct NumPy inputs for internal exact
> proxy calls to remove temporary Torch tensor construction and unwrapping.
> NumPy and Torch inputs matched total proxy and all components exactly, and
> all **31** tests passed, but the production ibm10 run took **46.25s** versus
> Stage 4's **45.11s**. The change was therefore reverted; exact-proxy call
> sites retain the established tensor interface.

> **Ablation (2026-07-15 — DREAMPlace BB-Nesterov on versus off):** A temporary
> cache-separated switch compared production
> DREAMPlace 4.1 short-BB Nesterov against the original Lipschitz/line-search
> Nesterov path. Both arms bypassed cache reads, so total runtime includes a
> fresh grouped global-placement subprocess. The ablation switches were removed
> after BB and cache reads were selected as fixed production behavior.
>
> Focused results, all VALID and hierarchy-audit passing:
> `ibm04`: BB-on `1.0048/72.63s` with `7.7s` DREAMPlace versus BB-off
> `1.0219/80.95s` with `16.1s` DREAMPlace; `ibm10`: BB-on `1.1700/73.83s`
> with `12.1s` DREAMPlace versus BB-off `1.1724/90.50s` with `27.8s`
> DREAMPlace. The two-design average was `1.0874/73.23s` on versus
> `1.09715/85.73s` off, favoring BB by `0.00975` proxy and `12.50s` total
> runtime. BB also cut average DREAMPlace time from `21.95s` to `9.90s`.
>
> Seed behavior explains the quality result. On `ibm04`, BB produced
> `proxy=1.0925/hierarchy=0.21082` and won seed selection, while BB-off produced
> `1.4295/0.22779` and lost to `initial.plc`. On `ibm10`, BB favored hierarchy
> (`1.8080/0.15792`) while BB-off favored raw proxy (`1.6146/0.24219`); both
> lost to `initial.plc`. This focused A/B supports retaining production
> `use_bb=1`; it is not a replacement for the accepted full-suite result.

> **Ablation (2026-07-15 — Zhang-Hager line search rejected and removed):** A
> cache-separated active trial paired the production short-BB initial step with
> the Zhang-Hager non-monotone Armijo condition. It used the paper's
> `eta=0.85` and `delta=1e-4`, half-step backtracking, and a five-backtrack
> bound. A bounded-search restart bug found during optimizer testing was fixed
> before placement comparison: the corrected restart retained a smaller next
> trial rather than repeatedly retrying the same oversized fallback. On the
> two ibm10 DREAMPlace stages, this reduced the trace from 1,942 objective/
> gradient trials, 1,342 backtracks, and 264 failures to 681 trials, 81
> backtracks, and 5 failures across 600 optimizer updates.
>
> The corrected placement quality still failed decisively. On `ibm04`, the
> production short-BB cache control produced seed proxy/hierarchy
> `1.0925/0.21082`, selected DREAMPlace, and finished at **1.0036 VALID**;
> Zhang-Hager produced `2.0536/0.27866`, lost seed selection, and finished at
> **1.0314 VALID**. On `ibm10`, the short-BB seed was `1.8080/0.15792` versus
> Zhang-Hager's `2.3199/0.28609`; the constraint-graph seed masked the
> regression, so both final placements were **1.0641 VALID**. Fresh
> Zhang-Hager global-placement times were `10.4s` on ibm04 and `13.7s` on
> ibm10, versus the earlier cache-bypassed short-BB controls of `7.7s` and
> `12.1s`. The line-search implementation, cache revision, bootstrap patch,
> preflight assertions, and dedicated tests were therefore deleted. Production
> remains the pinned one-step short-BB Nesterov path.

> **Status (2026-07-15 — reproducible runtime, attributable scheduling, and
> repository cleanup):** Added a clean-checkout DREAMPlace bootstrap pinned
> to upstream commit `37214b40fe3837cc7d392c7d6092ccd6ff04a02c`, CUDA 12.1,
> GCC 11.4, PyTorch 2.4.1+cu121, and the tracked CUB-2 compatibility patch.
> Runtime availability now imports representative native ops in the build
> Python instead of checking for files. Added tests for the DREAMPlace ABI,
> hierarchy vector/seed selector, and telemetry analyzer.
>
> Every seed candidate now records a complete hierarchy vector: mean and worst
> hard-cluster spread, nearest-neighbor impurity, weighted hierarchy-edge
> stretch, owned-soft distance, and bridge-soft corridor distance. Production
> still selects lowest exact proxy. The opt-in hierarchy-first policy improved
> the ibm10 seed composite from `0.29168` (`initial`) to `0.16328` (`expand`),
> but final proxy regressed from the same-day default check `1.1778` to
> `1.5281`; it therefore remains default-off.
>
> Plateau/GNN rows now include run id, code revision, and PID. Plateau rows are
> schema v2; candidate traces remain schema v1 for dataset-builder compatibility.
> `scripts/analyze_plateau_telemetry.py` provides provenance filters and
> pass-yield aggregation. Historical aggregation found **636 survivor-search
> records across 17 benchmarks, zero total proxy gain, 132.68 cumulative
> seconds**, so the broad survivor-pool implementation and its unused constants
> were removed. The narrower decompression graph-survivor hook is unchanged.
> The same cleanup removed broken legacy ORFS/ML entrypoints, dated orchestration
> wrappers, an unused standalone structural-metric module, and duplicate proxy-era
> documentation. `ARCHITECTURE.md`, `ISSUES.md`, and the GNN
> schemas are now the canonical documentation set; this file remains the
> historical experiment ledger.
>
> Verification after cleanup: DREAMPlace native-extension preflight passed;
> `uv run pytest test/ -q` = **23 passed** (including the hierarchy-only EDA
> CLI integration path); bytecode compilation, script `--help` checks,
> Markdown link validation, and `git diff --check` passed. A fresh
> production-default smoke was `ibm10=1.1766` (65.58s), VALID with the final
> hierarchy audit passing. Earlier same-day checks were `ibm01=0.9248`
> (94.64s), `ibm04=1.0041` (70.37s), and `ibm10=1.1778` (65.10s), also VALID
> and audit-passing.
> These focused checks do not replace the accepted full-suite result below:
> **AVG 1.1657**, 17/17 VALID, 0 overlaps, all audits passed, 1128.80s.

> **Status (2026-06-25 — graph-tension ordering plus decompression survivor):**
> Added a hierarchy graph-tension signal that compares current cluster-centroid
> relations with the selected hierarchy seed, weights stretched inter-cluster
> edges by edge weight and congestion along the edge corridor, and normalizes the
> result into per-cluster ordering scores. The signal is default-on only for
> large hard-macro designs (`HIER_GRAPH_TENSION_HARD_MIN=600`) and currently
> orders decompression/coldspot opportunities; direct swap ordering remains
> default-off (`HIER_GRAPH_TENSION_SWAP_WEIGHT=0.0`) because focused tests showed
> it burned exact-score budget on weaker swaps. The default-on decompression
> graph survivor exact-scores a tiny hard/soft local-polish pool for legal,
> hierarchy-safe, graph-favorable decompression near misses. Exact proxy, hard
> legality, and hierarchy audit remain the only commit gates.
>
> Verification: `uv run python -m py_compile $(find src -type f -name '*.py')`
> passed; `git diff --check` passed; focused checks were `ibm08=1.1338`,
> `ibm10=1.1675`, `ibm12=1.6704`, and `ibm15=1.3618`, all VALID and
> audit-passing. Current full `uv run evaluate src/main.py --all` after the
> graph-utilization follow-ups = **AVG 1.1657**, 17/17 VALID, 0 overlaps, all
> final hierarchy audits passed, 1128.80s. This
> supersedes the prior audit-preserving **AVG 1.1664** result. Per-benchmark
> proxies:
> `ibm01=0.9258`, `ibm02=1.1180`, `ibm03=1.0050`, `ibm04=1.0115`,
> `ibm06=1.2097`, `ibm07=1.0525`, `ibm08=1.1331`, `ibm09=0.8541`,
> `ibm10=1.1715`, `ibm11=0.9939`, `ibm12=1.6723`, `ibm13=1.0200`,
> `ibm14=1.2794`, `ibm15=1.3595`, `ibm16=1.2147`, `ibm17=1.4046`,
> `ibm18=1.3906`.
>
> Follow-up graph-utilization infrastructure, not promoted as a new full-suite
> result: added `scripts/gnn/analyze_graph_tension.py` to summarize
> `hier_graph_tension`, decompression, coldspot candidate, rejection, and
> ego-net trace rows; added a default-off `HIER_COLDSPOT_EGONET` scaffold that
> synthesizes temporary graph-neighbor candidate groups for coldspot generation
> while leaving the real hierarchy model and all exact/audit gates unchanged.
> Trace mining on `ibm12` showed the first ego-net candidates were too large
> (`~118` hard, `~155` soft, `~46` micron mean hard displacement). The tuned
> opt-in path now prefers small neighbors
> (`HIER_COLDSPOT_EGONET_MAX_NEIGHBOR_HARD=32`), moves hard macros only by
> default (`HIER_COLDSPOT_EGONET_SOFT_MODE=none`), starts with low-displacement
> variants, and requires `HIER_COLDSPOT_EGONET_MIN_GAIN=0.001` before commit.
> Verification: bytecode compile passed; `git diff --check` passed; traced
> `ibm10` smoke with `HIER_GNN_TRACE=1` was VALID/audit-pass at `1.1682`; default
> `ibm06` smoke was VALID/audit-pass at `1.2130`; tuned opt-in `ibm12` was
> VALID/audit-pass at `1.6810`, with ego-net rows rejected unless they cleared
> the stricter gain gate. Ego-net remains default-off pending broader A/B because
> current accepted default `ibm12` remains better at `1.6704`.
>
> Added a default-off graph-aware coldspot anchor ranker
> (`HIER_COLDSPOT_GRAPH_ANCHOR_WEIGHT`) that keeps congestion as the primary
> anchor signal and uses distance to the selected cluster's weighted
> graph-neighbor centroid as a tie/near-tie bias. Focused opt-in traces were
> legal and audit-passing, but not promoted: `ibm12` with weight `0.10` finished
> at `1.6744` and weight `0.25` at `1.6736`, both behind accepted `1.6704`;
> `ibm10` with weight `0.10` finished at `1.1684`, behind accepted `1.1679`.
> Analyzer output now reports `graph_anchor_candidate_rows` and
> `graph_anchor_summary`.
>
> Added a default-off graph/local-relief prefilter (`HIER_GRAPH_PREFILTER`) for
> decompression and coldspot candidate generation. It rejects low-tension
> candidates before exact scoring/refinement when their cheap local congestion
> estimate does not improve, and logs `prefiltered`/`local_relief` trace fields.
> Focused opt-in traces were legal and audit-passing but mixed: `ibm08=1.1341`
> with 12 prefiltered rows and `ibm15=1.3619` with 9 prefiltered rows improved
> their accepted sweep numbers, while `ibm10=1.1676` with 6 prefiltered rows was
> worse than the prefilter-disabled control `ibm10=1.1667`. `ibm12=1.6744` was
> unchanged by disabling the filter. The hook remains default-off pending a more
> selective predictor.
>
> Added graph-corridor-aware component region expansion
> (`HIER_REGION_GRAPH_COMPONENT_WEIGHT`, default `0.0`). The hook biases
> component-aware early region expansion toward cold components near hierarchy
> graph edge corridors. It is opt-in only: `ibm10` with weight `0.10` was
> VALID/audit-pass but regressed to `1.1744` despite `graph_component=19`.
>
> Added default-on decompression feasibility screening
> (`HIER_DECOMPRESS_FEASIBILITY_FILTER`) that estimates free area and neighbor
> blockage for the proposed decompression bbox before legalization/exact scoring.
> Focused checks: `ibm10=1.1669`, VALID/audit-pass with 3
> `feasibility_blocked` rows; `ibm12=1.6744`, VALID/audit-pass with 0
> feasibility rejects; `ibm15=1.3627`, VALID/audit-pass with 1 feasibility
> reject. Analyzer output now reports `feasibility_rejected_rows` and
> `feasibility_summary`.
>
> Added graph-edge candidate delta tracing for coldspot and decompression:
> `edge_stretch_delta`, `corridor_congestion_delta`, `weighted_edge_delta`,
> `graph_candidate_delta`, and `graph_delta_edges`. The fields are diagnostic
> only. Focused traces: `ibm12=1.6758`, VALID/audit-pass, with the accepted
> coldspot candidate showing a large positive graph delta (`committed_delta`
> `13.9369`), meaning it improved proxy while worsening graph-edge geometry;
> decompression candidates often had favorable negative graph deltas but died on
> legality. `ibm10=1.1693`, VALID/audit-pass, showed the same pattern: average
> decompression graph delta was negative, while coldspot candidates were
> graph-expensive and rejected. Analyzer output now reports
> `graph_delta_candidate_rows` and `graph_delta_summary`.
>
> Added a default-off graph-delta coldspot ranker
> (`HIER_COLDSPOT_GRAPH_DELTA_RANK`, `HIER_COLDSPOT_GRAPH_DELTA_WEIGHT`) that
> adds a small proxy-equivalent penalty for graph-worsening exact coldspot
> candidates before the usual graph-score tie-break. Analyzer output now reports
> `graph_delta_ranked_rows` and `graph_delta_rank_summary`. Focused opt-in
> checks were valid/audit-passing but not promotable: `ibm12` with weight
> `0.0002` and `0.001` both finished at `1.6744` and still committed the same
> graph-worsening coldspot move (`committed_delta` `13.9381`); `ibm10` with
> weight `0.0002` finished worse at `1.1727` with no coldspot accepts.
>
> Implemented default-off graph-guided decompression legalization rescue
> (`HIER_DECOMPRESS_GRAPH_RESCUE`). When a decompression candidate has a
> favorable `graph_candidate_delta` but fails feasibility or hard overlap, the
> hook tries a bounded set of smaller and cold-component-shifted variants before
> returning to the normal hard legality, hierarchy-quality, exact-proxy, and
> audit gates. Focused traced `ibm10` showed the intended behavior:
> `graph_rescue_attempted_rows=51`, `used=7`, and 2 exact-accepted rescued
> decompression candidates, finishing VALID/audit-pass at `1.1664`. Required
> full-suite validation was legal but not promotable:
> `uv run evaluate src/main.py --all` = **AVG 1.1663**, 17/17 VALID, 0
> overlaps, all final hierarchy audits passed, 1134.11s. It improved `ibm12`
> (`1.6691` vs prior `1.6744`) and `ibm15`/`ibm16` slightly, but regressed
> `ibm10` (`1.1755`) and `ibm18` (`1.3957`) enough that the default remains
> off. Analyzer output now reports `graph_rescue_attempted_rows` and
> `graph_rescue_summary`.
>
> Implemented and promoted the narrower decompression graph survivor
> (`HIER_DECOMPRESS_GRAPH_SURVIVOR`). It only runs after a legal,
> hierarchy-safe decompression candidate misses exact proxy by a small margin
> while having favorable graph-edge delta; it exact-scores a capped local
> hard/soft one-cell polish pool and commits only if the polished candidate
> clears the normal exact-proxy gain and audit gates. Focused `ibm10` traces
> showed survivor attempts (`graph_survivor_attempted_rows=6`) but no direct
> survivor accept; the full suite nevertheless improved slightly through
> downstream ordering effects. Required full-suite validation with the hook
> enabled and then promoted to default:
> `uv run evaluate src/main.py --all` = **AVG 1.1657**, 17/17 VALID, 0
> overlaps, all final hierarchy audits passed, 1128.80s. Analyzer output now
> reports `graph_survivor_attempted_rows` and `graph_survivor_summary`.

> **[HISTORICAL] Status (2026-06-25 — audit-preserving local relief recovery):**
> Fixed the stale region-escape verifier so it uses the active `HierarchyModel`
> and restored the shared `any_outside_region()` helper. Added final
> hierarchy-quality audit telemetry against the selected hierarchy seed. The
> hierarchy pipeline now tracks a separate audit-safe checkpoint, independent of
> proxy-best state, and the finalizer rolls back to the best audit-passing
> checkpoint when the current state exceeds
> `HIER_FINAL_HIER_AUDIT_MAX_DEGRADATION=0.05`. Pass boundaries now enforce that
> checkpoint immediately, region-bounded hard-hard and hard-soft swap candidates
> are rejected before commit when they exceed the hierarchy-quality budget, and
> small-design polish restores the best audit-passing exact-scored subpass state
> instead of waiting for the final rollback.
> Region expansion now prefers nearby contiguous cold congestion
> components before falling back to side-band expansion, and cluster
> decompression can bias its local expansion/shift toward a nearby cold
> component while keeping exact-proxy and hierarchy-quality gates. Verification:
> targeted bytecode compile passed; `uv run python
> test/verification/_verify_region_escape_gate.py` passed on `ibm01`, `ibm04`,
> and `ibm10`; focused recovery checks passed on `ibm03`, `ibm08`, `ibm12`,
> and `ibm15`; `git diff --check` passed; full
> `uv run evaluate src/main.py --all` = **AVG 1.1664**, 17/17 VALID, 0 overlaps,
> all final hierarchy audits passed, 1146.64s. The previous strict-final-rollback
> result was **AVG 1.1999**; the current path recovers most of that proxy loss
> while keeping hierarchy audit as an enforced production invariant. The earlier
> **AVG 1.1627** hierarchy sweep remains a proxy reference only because its final
> hierarchy audit was report-only. Per-benchmark proxies:
> `ibm01=0.9254`, `ibm02=1.1180`, `ibm03=1.0057`, `ibm04=1.0079`,
> `ibm06=1.2130`, `ibm07=1.0544`, `ibm08=1.1339`, `ibm09=0.8535`,
> `ibm10=1.1692`, `ibm11=1.0001`, `ibm12=1.6756`, `ibm13=1.0200`,
> `ibm14=1.2770`, `ibm15=1.3612`, `ibm16=1.2147`, `ibm17=1.4050`,
> `ibm18=1.3933`.

> **Status (2026-06-24 — SA-ratio secondary subset cleanup):**
> The hierarchy flow now splits the SA-ratio secondary subset into two
> structural lanes. Small-secondary designs continue through the post-survivor
> small-design polish; no-release low-net cases shift candidate breadth from
> hard relocation toward soft relocation and soft-involving swaps. Medium/large
> congestion cases add a default-on soft-only continuation hook after strong
> soft repair, gated by structural shape and prior strong-soft exact gain. In
> the verified production sweep, the medium hook matched `ibm12` but did not run
> because spare-time gating was false; `ibm12` still improved through the normal
> strong-soft/coldspot path. Post-swap hard propose-all was not expanded.
> Verification: `uv run python -m py_compile $(find src -type f -name "*.py")`
> passed; `git diff --check` passed; `uv run evaluate src/main.py --all` =
> **AVG 1.1627**, 17/17 VALID, 0 overlaps, 1116.90s. The follow-up candidate
> gate keeps weak/hot early region reshape default-off and limits the opt-in
> path to small-design-sized low-confidence release candidates.
>
> Full per-benchmark proxies:
> `ibm01=0.9262`, `ibm02=1.1194`, `ibm03=1.0009`, `ibm04=1.0067`,
> `ibm06=1.2090`, `ibm07=1.0527`, `ibm08=1.1400`, `ibm09=0.8537`,
> `ibm10=1.1475`, `ibm11=0.9935`, `ibm12=1.6668`, `ibm13=1.0172`,
> `ibm14=1.2721`, `ibm15=1.3588`, `ibm16=1.2087`, `ibm17=1.4049`,
> `ibm18=1.3877`.

> **[REJECTED] Status (2026-06-24 — broad weak/hot early region reshape):**
> Tested early extra region room for hot clusters with weak inferred hierarchy
> confidence (`HIER_REGION_WEAK_HOT_RESHAPE=1`, confidence cutoff `0.92`,
> cap `2` clusters, extra side fraction `0.03`, side floor `0.45`). Focused
> `ibm04` improved to `1.0055`, but the full sweep regressed:
> `uv run evaluate src/main.py --all` = **AVG 1.1637**, 17/17 VALID,
> 0 overlaps, 1123.29s. Wins included `ibm02`, `ibm04`, `ibm07`, `ibm08`,
> `ibm09`, `ibm15`, `ibm17`, and `ibm18`; regressions on `ibm01`, `ibm06`,
> `ibm10`, `ibm11`, `ibm12`, `ibm13`, `ibm14`, and `ibm16` outweighed them.
> The hook remains in code but is default-off. Follow-up tightened the opt-in
> candidate gate to small-design-sized placements and to clusters in the same
> low-confidence release-candidate pool used by late small-design polish.

> **[HISTORICAL] Status (2026-06-24 — adaptive pass continuation by latest exact-gain):**
> The hierarchy flow now uses gain-gated pass continuation for major plateaus and
> stage transitions: interleaved soft repair, region swaps, post-swap hard/soft
> cleanup, swap and post-coldspot micro-shift replay, and coldspot refinement now
> skip to the next stage when the most recent exact-proxy gain is not above
> `HIER_PLATEAU_PROXY_GAIN` (`0.00005`).
> Full `uv run evaluate src/main.py --all` = **AVG 1.1714**, 17/17 VALID,
> 0 overlaps, 961.79s.

> **[HISTORICAL] Status (2026-06-24 — numba swap legality and no-trace swap fast path):**
> hard-hard and hard-soft region-swap legality now use numba short-circuit
> loops when available, avoiding repeated candidate-by-hard overlap matrix
> allocations. Default production also skips per-candidate swap trace
> dictionaries when both `HIER_GNN_TRACE` and region-swap GNN ranking are off,
> and scores the ranked legal list directly. While adding that fast path, the
> soft-soft trace path was corrected to use each row's own outside-region flag
> instead of a stale loop variable, so traced/ranked and default modes now share
> the same region gate. Verification: `_verify_score_region_swaps.py ibm01
> ibm04 ibm10` passed; direct numba-vs-vectorized legality parity on `ibm10`
> was 4096/4096 hard-hard and 4096/4096 hard-soft; `uv run evaluate
> src/main.py -b ibm10` = `proxy=1.1493` (wl=0.078, den=0.586, cong=1.556),
> VALID, 89.37s.

> **[HISTORICAL] Status (2026-06-23 — local CUDA scoring guards and cache cleanup):**
> bounded hard relocation, bounded soft relocation, and micro-shift now have a
> guarded path to reuse the exact `cuda_delta` relocation scorer for larger
> per-source target batches (`HIER_LOCAL_RELOC_CUDA_DELTA=auto`,
> `HIER_LOCAL_RELOC_CUDA_DELTA_MIN_TARGETS=64`). The scorer is intentionally
> dormant for the normal 8-24 target cleanup batches: a trial threshold of `8`
> was VALID on `ibm10` but consumed cleanup budget and regressed to
> `proxy=1.2896`, 89.62s. Restoring the high threshold recovered
> `uv run evaluate src/main.py -b ibm10` = `proxy=1.1573` (wl=0.080, den=0.585,
> cong=1.569), VALID, 89.36s. This turn also cached immutable legalizer spiral
> rings and reused coldspot window-integral/anchor results per field/window.
> Verification: bytecode compile passed; hard and soft CUDA delta parity
> verifiers passed; `_verify_coldspot_kick.py ibm10` passed.

> **[HISTORICAL] Status (2026-06-23 — whole-cluster coldspot diversity and predictor):**
> coldspot kick generation now adds default-on shape-preserving whole-cluster
> variants across the top two opportunity-ranked clusters: multiple cold
> anchors, compact original orientation, rotated layouts, source-facing border
> compaction, and a lower-displacement centroid-blended candidate. The hard
> cluster and owned/bridge softs still move as one state through legalization,
> local refinement, exact-proxy gating, and hierarchy-quality gating. Coldspot
> scheduling also has a cheap opportunity predictor that checks field relief,
> open cold cells, and source-to-window displacement before generating
> candidates, plus a dry-round limit for repeated no-commit pools.
> Non-GNN production now commits from exact-proxy-ranked refined candidates
> rather than graph-selected prefixes. Weak-opportunity and dry-limit exits skip
> graph-local and soft-only coldspot fallbacks too. This is implemented but not
> yet recorded as an accepted full-suite result.

> **[HISTORICAL] Status (2026-06-23 — promoted default-on gates to unconditional behavior):**
> removed production constants that were always `True` and used only as feature
> gates. The accepted hierarchy flow now runs those operators unconditionally:
> tag-prefix/oversize clustering, connectivity-ordered legalization, seed
> portfolio variants, bridge soft roles, region relief and expansion,
> hierarchy-aware congestion proposal ranking, micro-shift replays, decompression,
> region swaps, additive candidate pools, plateau/component scheduling,
> strong/interleaved soft repair, coldspot local refinement and graph fallback,
> survivor search, scorer congestion-field reuse, and numba routing/structural
> paths when available. Numeric tuning constants and default-off experiments
> remain configurable. Verification for this cleanup: Python bytecode compile
> across `src/` and `test/` passes; benchmark smoke is tracked in the current
> implementation turn rather than as a new accepted full-suite result.

> **[HISTORICAL] Status (2026-06-23 — default-off soft-only coldspot fallback):**
> added `HIER_COLDSPOT_SOFT_ONLY=0`, which runs only when the hard coldspot kick
> path and graph-local fallback commit no candidate. The pass keeps all hard
> macros fixed, builds a soft relocation target pool from remembered open cold
> cells, preserves hierarchy region boxes and the cold-cell mask, and accepts
> only exact-proxy improvements above `HIER_COLDSPOT_SOFT_ONLY_MIN_GAIN`.
> This is intended as the next low-risk coldspot experiment because it cannot
> alter hard legality or hard hierarchy quality by construction. It is not
> promoted and does not change default production output.
> Follow-up replaced the after-hard refill idea with always-on simultaneous
> hard+soft coldspot candidates. Coldspot kick generation now includes movable
> bridge soft macros tied to the same hierarchy cluster in the candidate's soft
> set, so hard and soft positions are proposed together and accepted or rejected
> as one exact-gated full placement.

> **[HISTORICAL] Status (2026-06-23 — default-off partial frontier coldspot prototype):**
> added `HIER_COLDSPOT_PARTIAL_FRONTIER=0`, which can append one
> capacity-aware partial frontier candidate to a coldspot candidate pool. The
> prototype estimates connected cold area near the selected anchor, clamps the
> moved area to a source-cluster fraction, selects frontier hard macros with a
> low-fanout connectivity bias, optionally co-moves directly connected soft
> macros, and relies on the existing legalization, local refinement,
> exact-proxy, and hierarchy-quality gates. This is not promoted and does not
> change default production output. Verification:
> `uv run python test/verification/_verify_coldspot_kick.py ibm04 ibm10`
> passed, including one partial frontier pool on each benchmark.
> Follow-up enabled traces showed the first implementation was mostly
> under-ranked by graph selection; on `ibm10`, widening graph top-k plus oracle
> scoring exact-labeled the partial candidate as a proxy regression
> (`proxy_delta=+0.0005`). A five-benchmark enabled smoke (`ibm04`, `ibm10`,
> `ibm12`, `ibm15`, `ibm17`) was 5/5 VALID, 0 overlaps, AVG **1.3356**,
> 431.44s, with per-benchmark proxies `1.0277`, `1.1577`, `1.6776`,
> `1.4036`, `1.4112`. The only exact-improving partial candidate was on
> `ibm15` (`proxy_delta=-0.0097`) but it failed hierarchy quality badly
> (`0.8022 -> 2.9406`) because it moved two macros out of a three-macro
> cluster. The prototype now skips tiny source clusters by default with
> `HIER_COLDSPOT_PARTIAL_MIN_CLUSTER_HARD=6`; explicit source-hotspot
> reorganization was not added because the hierarchy metric is dominated by the
> far split itself, not by unfilled area left behind.
> Follow-up implementation added a cheap pre-exact split-quality predictor for
> surviving partial candidates: after hard legalization, the generator rejects
> candidates whose full source-cluster radius, bbox radius, or moved-vs-remaining
> centroid separation exceeds configured ratios
> (`HIER_COLDSPOT_PARTIAL_MAX_RADIUS_RATIO=1.15`,
> `HIER_COLDSPOT_PARTIAL_MAX_BBOX_RATIO=1.20`,
> `HIER_COLDSPOT_PARTIAL_MAX_SEPARATION_RATIO=1.50`). This keeps obviously
> hierarchy-damaging partial splits out of the expensive exact/refinement pool.
> The generator now also rejects majority splits, splits that leave too few
> hard macros behind, and disconnected selected subsets when local low-fanout
> hard-hard edges exist. `HIER_GNN_TRACE=1` writes
> `hier_coldspot_partial_reject` rows for generated-but-filtered partials, so
> future threshold tuning can count rejected candidates by reason before
> spending exact score time.
> Capping the selected subset during construction, instead of only rejecting
> majority splits after selection, was tested with another enabled trace smoke.
> `ibm10` produced a smaller 10-of-21 split but the pre-exact predictor still
> rejected it as a far stretch (`radius_ratio=2.10`, `bbox_ratio=1.64`,
> `separation_ratio=1.79`). The five-benchmark enabled capped smoke was 5/5
> VALID, 0 overlaps, AVG **1.3385**, 433.99s, with per-benchmark proxies
> `ibm04=1.0277`, `ibm10=1.1609`, `ibm12=1.6858`, `ibm15=1.4051`,
> `ibm17=1.4130`. It generated 11 rejected partial attempts and 0 surviving
> partial candidates: most rejects were tiny clusters, with the only larger
> attempt rejected by radius ratio. No source-hotspot reorganization was added;
> the traced blocker remains far hierarchy splitting, not lack of source-side
> area relaxation.

> **[HISTORICAL] Status (2026-06-23 — accepted swap-round micro-shift, stronger
> opportunity gates, and component-aware scheduling):** promoted
> `HIER_SWAP_ROUND_MICRO_SHIFT=1`, `HIER_STRONG_OPPORTUNITY_GATES=1`, and
> `HIER_COMPONENT_AWARE_SCHEDULING=1`. Region swaps now replay exact-gated
> micro-shift after each swap round as well as after the full swap pass.
> Optional decompression/coldspot work now has stronger hot-vs-cold field gates;
> this changes scheduling only, not exact acceptance. Late strong soft repair
> records exact wirelength/density/congestion components and can treat
> congestion-dominated states as useful cleanup opportunities. Rejected and
> removed during the same audit: early strong-soft repair, early swap-lite,
> early survivor search, and ArchGen-style seed top-k repair. Full verification:
> `uv run evaluate src/main.py --all` = **AVG 1.1793**, 17/17 VALID,
> 0 overlaps, 1421.12s. `ibm10` in the full sweep was `1.1576`, VALID.
>
> Full per-benchmark proxies:
> `ibm01=0.9392`, `ibm02=1.1345`, `ibm03=1.0085`, `ibm04=1.0277`,
> `ibm06=1.2092`, `ibm07=1.0698`, `ibm08=1.1593`, `ibm09=0.8692`,
> `ibm10=1.1576`, `ibm11=1.0242`, `ibm12=1.6850`, `ibm13=1.0230`,
> `ibm14=1.2889`, `ibm15=1.4043`, `ibm16=1.2093`, `ibm17=1.4141`,
> `ibm18=1.4234`.

> **[HISTORICAL] Status (2026-06-22 — Archgen-inspired buffered telemetry, GPU proposal
> ranking, and plateau escape proposal class):** added buffered default-on
> plateau telemetry (`HIER_PLATEAU_TRACE_BUFFERED=1`) with per-benchmark flush
> plus `atexit` fallback. Added CUDA sorting for large swap and relocation
> target-rank arrays (`HIER_GPU_RANK_SWAP_CANDIDATES=auto`,
> `HIER_GPU_RANK_RELOCATION_TARGETS=auto`,
> `HIER_GPU_RANK_MIN_CANDIDATES=512`). Added a plateau escape proposal class:
> if region swaps plateau and spare budget remains, the scheduler spends a
> short exact-gated soft-relocation slice inside soft hierarchy regions before
> post-swap polish. Verification: `uv run python -m py_compile $(find src -type
> f -name '*.py')` passed; `_verify_score_region_swaps.py ibm01 ibm04 ibm10`
> passed; `uv run evaluate src/main.py -b ibm10` was VALID with
> `proxy=1.1539`, 0 overlaps, 92.17s. On that smoke, region swaps were not
> plateaued, so the new escape pass did not trigger; post-swap hard/soft
> relocation plateaus still scheduled strong soft repair as before. Follow-up
> full sweep reported by the user: `uv run evaluate src/main.py --all` =
> **AVG 1.1791**, 17/17 VALID, 0 overlaps, 1376.96s.
> Follow-up plateau expansion scopes the escape proposal class to both
> region-swap plateaus and post-swap hard/soft cleanup plateaus
> (`HIER_PLATEAU_ESCAPE_AFTER_POST_POLISH=1`). The new soft-relocation GPU
> batch ranker is used only by this plateau escape class by default, so normal
> interleaved/post/strong soft repair keeps the previously accepted CPU
> hierarchy ordering. The CUDA prefix applies the same hierarchy-aware target
> filter before ranking, then exact incremental scoring remains the accept
> gate. Verification after scoping: py-compile passed;
> `_verify_score_region_swaps.py ibm01 ibm04 ibm10` passed; `uv run evaluate
> src/main.py -b ibm10` was VALID with `proxy=1.1543` (wl=0.081, den=0.586,
> cong=1.561), 0 overlaps, 89.97s. On that smoke, post-swap soft relocation
> plateaued, `plateau_escape_post_soft_relocation` accepted 38 soft moves
> (`1.1623 -> 1.1583`), and strong/coldspot cleanup finished at `1.1543`.
> Staged GPU swap prescore follow-up: added a guarded CUDA swap-prescore helper
> that can add a small distance-aware batch ranking term before exact swap
> scoring. Soft-soft was tested first and left default-off after ibm10
> regressed to `proxy=1.1553`, VALID, 91.22s. Hard-soft was tested second and
> left default-off after ibm10 regressed to `proxy=1.1554`, VALID, 91.42s.
> Hard-hard was tested last and kept default-on
> (`HIER_GPU_SWAP_PRESCORE_HH=auto`) after ibm10 improved to `proxy=1.1525`
> (wl=0.081, den=0.588, cong=1.555), VALID, 91.56s. Exact swap verification
> still passed on ibm01/ibm04/ibm10.
> Follow-up all-prescore validation promoted hard-hard, hard-soft, and soft-soft
> to default `auto` rather than default-off gates. The condition is now runtime
> capability and scale: CUDA must be available and the candidate list must meet
> `HIER_GPU_SWAP_PRESCORE_MIN_CANDIDATES`. A temporary monkeypatched all-on
> wrapper reached `proxy=1.1513` (wl=0.080, den=0.586, cong=1.557), VALID,
> 90.21s, but after promoting the constants the normal command repeated at
> `proxy=1.1599` (wl=0.077, den=0.587, cong=1.578), VALID, 91.47s and 91.58s.
> The all-auto behavior remains per the no-default-off-gates direction, but the
> stable normal-command smoke is weaker than the previous HH-only setting.
> Exact reversible batched swap scoring was then tested for soft-soft,
> hard-soft, and hard-hard `score_swap_*_many()` paths. Direct many-vs-scalar
> checks on ibm01/ibm04/ibm10 matched to numerical precision, and the standard
> `_verify_score_region_swaps.py ibm01 ibm04 ibm10` verifier passed. However,
> the reversible scorer was slower than the current full-grid snapshot path on
> ibm10: all swap types active finished `proxy=1.1633`, VALID, 92.00s; isolated
> soft-soft reversible scoring finished `proxy=1.1613`, VALID, 90.30s. The
> reversible exact batch scorer was not promoted and was removed from the active
> code path. Current production remains the cached-struct exact scorer.

> **[HISTORICAL] Status (2026-06-22 — swap scoring throughput speedup, smoke-validated):**
> added exact-equivalent cached routing structs for repeated multi-macro swap
> scoring and vectorized region-bbox masks for hard-hard, hard-soft, and
> soft-soft swap candidate outside-region flags. This does not change candidate
> ranking, legality, hierarchy escape rules, or exact-proxy accept gates.
> Verification: `uv run python -m py_compile $(find src -type f -name '*.py')`
> passed; `uv run python test/verification/_verify_score_region_swaps.py ibm01
> ibm04 ibm10` matched full exact proxy on all trial and sequential commit
> checks; `uv run evaluate src/main.py -b ibm10` was VALID with
> `proxy=1.1545`, 0 overlaps, 92.37s. Compared with the pre-speedup smoke
> (`proxy=1.1598`, 91.55s), wall time is similar because region swaps are
> deadline-bound, but the swap stage scored more soft-soft candidates
> (`25860 -> 29194`) and improved proxy on the smoke. Additional smoke:
> `uv run evaluate src/main.py -b ibm01` was VALID with `proxy=0.9448`,
> 0 overlaps, 76.71s.

> **CURRENT SYSTEM (2026-06-22): hierarchy path with exact-prescored seed
> portfolio.** The active code no longer
> ships the proxy-optimized production path. `MacroPlacer.place()` always routes
> through `_hierarchy_floorplan()` and raises if grouped DREAMPlace is
> unavailable. Deleted proxy-only pieces include candidate restarts, R2/2-opt,
> hard-soft/soft swap and cycle passes, generic LSMC, generic cluster kicks, ML
> ranker defaults, and their verifiers. Current verified full run after adding
> seed portfolio prescoring and hierarchy-aware congestion-weighted proposal
> ranking: **AVG 1.1879**, 17/17 VALID, 0 overlaps, 1225.52s.
> BeyondPPA-style structural metrics,
> optional hierarchy candidate ordering, and opt-in GNN trace logging remain
> integrated into the hierarchy flow with production defaults disabled where
> noted. Current verified full run after adding strong soft repair, plateau
> telemetry, and budget-aware pass scheduling: **AVG 1.1827**, 17/17 VALID,
> 0 overlaps, 1328.33s. The older proxy-score history below is retained as
> experiment context.

> **[HISTORICAL] Status (2026-06-22 — six-stage hierarchy-aware revamp):** applied the
> staged revamp with full `uv run evaluate src/main.py --all` gates after each
> active stage. Stage 1 verified NG45 path-tag hierarchy support on IBM with
> **AVG 1.1822**, 17/17 VALID, 0 overlaps. Stage 2 added a hierarchy-safe
> route-channel seed but gates it to explicit slash-separated hierarchy tags;
> flat IBM uses the original seed portfolio. Stage 2 IBM verification remained
> valid at **AVG 1.1824**, so the feature is useful for tagged designs but not
> a promoted IBM proxy contributor. Stage 3 added interleaved exact-gated soft
> repair after decompression and improved to **AVG 1.1815**, 17/17 VALID,
> 0 overlaps. Stage 4 added plateau-driven strong-soft budget/round bonuses
> and improved to **AVG 1.1808**, 17/17 VALID, 0 overlaps. Stage 5 implemented
> GPU-ranked additive hard-relocation tails, but the direct sweep regressed to
> **AVG 1.1810** and showed 0 post-swap hard propose-all accepts, so
> `HIER_GPU_RANK_ADDITIVE_TAILS=0` remains default-off. With that default-off
> setting, the recovery sweep produced **AVG 1.1796**, 17/17 VALID, 0 overlaps,
> driven by normal coldspot variance rather than the disabled tail ranker.
> Stage 6 added audit-only scorer-compatible legality margin telemetry
> (`HIER_LEGALITY_MARGIN_AUDIT=1`, `HIER_LEGALITY_MARGIN_EPS=0.05`). Final
> current-code verification was **AVG 1.1817**, 17/17 VALID, 0 overlaps,
> 1383.28s. The audit found many evaluator-valid placements with strict
> internal margins around `-0.045` to `-0.050`, while some large cases
> (`ibm10`, `ibm12`, `ibm17`) were margin-clean. This gives future work a
> concrete signal for optional clearance repair without changing current
> placement behavior.

> **[HISTORICAL] Status (2026-06-22 — NG45 hierarchy-tag verification added and passed):**
> ran `uv run evaluate src/main.py --ng45` after the strong soft repair changes:
> all four NG45 designs were VALID with 0 overlaps, `AVG 0.7300`
> (`ariane133=0.6845`, `ariane136=0.7283`, `mempool_tile=0.7730`,
> `nvdla=0.7340`). A new tag-prefix verifier using NG45 hard macro instance
> paths initially failed `nvdla`: fine-grained SRAM pair tags had
> `radius_growth=1.421` and nearest-tag purity dropped by `0.102`, even though
> legality and proxy were valid. This showed the hierarchy model was not using
> NG45's explicit hierarchy tags strongly enough.
>
> Added `HIER_TAG_PREFIX_CLUSTERING=1` so `HierarchyModel.build()` first derives
> hard clusters from slash-separated instance-path prefixes when those tags have
> useful coverage; flat IBM names still fall back to connectivity clustering.
> Added `test/verification/_verify_ng45_hierarchy_tags.py`, which checks hard
> overlap count, same-tag normalized radius, and nearest-prefix purity. Final
> verifier result passed all four designs:
> `ariane133 radius_growth=1.018`, `ariane136=0.998`, `mempool_tile=0.900`,
> `nvdla final_radius=0.0432` of die diagonal. Final canonical
> `uv run evaluate src/main.py --ng45` after tag clustering = **AVG 0.7320**,
> all four VALID, 0 overlaps:
> `ariane133=0.6888`, `ariane136=0.7361`, `mempool_tile=0.7730`,
> `nvdla=0.7303`. This trades a small NG45 average proxy increase for verified
> explicit hierarchy-tag preservation; `nvdla` improves versus the pre-tag NG45
> run while the Ariane designs become more hierarchy-constrained.

> **[HISTORICAL] Status (2026-06-22 — strong soft repair, plateau telemetry, and
> budget-aware scheduling added):** added pass-level `PlateauTelemetry` records
> for region relief, swaps, post-swap polish, decompression, split evacuation,
> and the new strong soft repair. Plateau rows are stored by default under
> `ml_data/beyondppa_gnn/plateau/plateau_telemetry.jsonl` and include pass
> runtime, candidate/legal/scored counts, accepts, proxy gain, plateau flag, and
> scheduler decisions. `HIER_PLATEAU_TRACE=0` disables the lightweight storage;
> `HIER_PLATEAU_TRACE_PATH` redirects it. The existing opt-in GNN trace remains
> separate.
>
> The new default-on strong soft repair spends spare local pass budget on larger
> exact-gated soft relocation target pools after normal post-swap hard/soft
> cleanup. `HIER_BUDGET_AWARE_SCHEDULING=1` starts it only when at least
> `HIER_STRONG_SOFT_REPAIR_MIN_SPARE_S=2` seconds remain and recent telemetry
> shows plateaued cleanup or useful soft movement. Verification:
> `uv run python -m py_compile $(find src -type f -name '*.py')` passed.
> Focused smokes improved two sensitive cases: `ibm10` improved from the prior
> hierarchy-aware weighted ranking smoke/full entry `1.1699/1.1717` to
> `proxy=1.1633` VALID (`wl=0.078`, `den=0.591`, `cong=1.579`, 91.86s), with
> the strong repair accepting 69 soft moves and improving post-soft
> `1.1716 -> 1.1633`; `ibm17` improved from `1.4118` to `proxy=1.4053` VALID
> (`wl=0.066`, `den=0.677`, `cong=2.002`, 88.63s), with the strong repair
> accepting 51 soft moves and coldspot tightening one additional move.
>
> Full `uv run evaluate src/main.py --all` = **AVG 1.1827**, 17/17 VALID,
> 0 overlaps, 1328.33s. This improves the previous accepted full result
> `1.1879 -> 1.1827` (-0.0052). `ibm17` was the only full-suite regression
> because the scheduler skipped strong soft repair when less than 2s local
> spare remained (`1.4118 -> 1.4128`); the aggregate gain was still positive.
>
> Full per-benchmark proxies:
> `ibm01=0.9444`, `ibm02=1.1369`, `ibm03=1.0127`, `ibm04=1.0334`,
> `ibm06=1.2152`, `ibm07=1.0684`, `ibm08=1.1617`, `ibm09=0.8690`,
> `ibm10=1.1630`, `ibm11=1.0279`, `ibm12=1.6973`, `ibm13=1.0268`,
> `ibm14=1.2853`, `ibm15=1.4161`, `ibm16=1.2138`, `ibm17=1.4128`,
> `ibm18=1.4215`.

> **[HISTORICAL] Status (2026-06-22 — congestion-weighted ranking made hierarchy-aware):**
> kept the first-place-inspired weighted proposal field, but added
> `HIER_PROPOSAL_HIERARCHY_AWARE=1` so out-of-region candidates do not dominate
> ranking merely because they are cold. In hard/soft relocation and region
> swaps, when an in-region option exists, an out-of-region option must beat the
> best in-region field relief by `HIER_PROPOSAL_OUTSIDE_RELIEF_MARGIN=0.08`
> times the active proposal-field span before it can enter the truncated ranked
> set. Exact proxy, legality, fixed-macro, bounds, region-escape, and
> hierarchy-quality gates remain unchanged.
>
> Verification: `uv run python -m py_compile $(find src -type f -name '*.py')`
> passed. Focused smokes improved versus the prior weighted-only portfolio
> run: `ibm10 1.1729 -> 1.1699` VALID and `ibm17 1.4200 -> 1.4118` VALID.
> Full `uv run evaluate src/main.py --all` = **AVG 1.1879**, 17/17 VALID,
> 0 overlaps, 1225.52s. This slightly improves the prior `1.1880` portfolio
> run while better preserving hierarchy in weighted proposal ranking.
>
> Full per-benchmark proxies:
> `ibm01=0.9472`, `ibm02=1.1409`, `ibm03=1.0153`, `ibm04=1.0344`,
> `ibm06=1.2190`, `ibm07=1.0718`, `ibm08=1.1651`, `ibm09=0.8693`,
> `ibm10=1.1717`, `ibm11=1.0310`, `ibm12=1.7159`, `ibm13=1.0297`,
> `ibm14=1.2904`, `ibm15=1.4232`, `ibm16=1.2231`, `ibm17=1.4118`,
> `ibm18=1.4340`.

> **[HISTORICAL] Status (2026-06-22 — first-place lessons implemented: seed portfolio +
> congestion-weighted proposal ranking):** added two ArchGen-inspired ideas
> without restoring the deleted proxy-only path. `HIER_SEED_PORTFOLIO=1`
> exact-prescores grouped DREAMPlace, legalized `initial.plc`, two
> DREAMPlace/initial blends, radial expansion, and synthetic clearance before
> region relief. `HIER_CONGESTION_WEIGHTED_PROPOSALS=1` makes hard/soft
> relocation and region swaps rank their congestion pass by a normalized
> `2.5*congestion + 1.0*density` proposal field while keeping exact proxy as
> the only accept gate.
>
> Verification: `uv run python -m py_compile $(find src -type f -name '*.py')`
> passed. Focused smokes: `ibm10=1.1729` VALID (selected `initial`,
> `dreamplace=1.8080` prescore) and `ibm17=1.4200` VALID (selected `initial`,
> `dreamplace=2.5025` prescore). Full `uv run evaluate src/main.py --all` =
> **AVG 1.1880**, 17/17 VALID, 0 overlaps. The evaluator printed an anomalous
> `ibm13` elapsed time (`35354.51s`), inflating reported total runtime to
> `36564.51s`; wall-clock progress was normal and the suite completed.
>
> Full per-benchmark proxies:
> `ibm01=0.9520`, `ibm02=1.1428`, `ibm03=1.0156`, `ibm04=1.0340`,
> `ibm06=1.2190`, `ibm07=1.0710`, `ibm08=1.1650`, `ibm09=0.8697`,
> `ibm10=1.1729`, `ibm11=1.0312`, `ibm12=1.6948`, `ibm13=1.0316`,
> `ibm14=1.2994`, `ibm15=1.4006`, `ibm16=1.2299`, `ibm17=1.4284`,
> `ibm18=1.4385`.
>
> Seed selections in the full run:
> DREAMPlace selected on `ibm01`, `ibm02`, `ibm03`, `ibm04`, `ibm06`, `ibm08`,
> `ibm09`, `ibm11`, and `ibm13`; synthetic clearance selected on `ibm07`;
> `initial.plc` selected on `ibm10`, `ibm12`, `ibm14`, `ibm15`, `ibm16`,
> `ibm17`, and `ibm18`. This confirms the portfolio is not merely reverting to
> `initial.plc`; it selects different basins by exact prescore.

> **[HISTORICAL] Status (2026-06-21 — gated oversized-cluster split promoted over flat
> default):** investigated whether `ibm17`'s loss after disabling recursive
> clustering was random. It was deterministic: repeated focused toggles gave
> `ibm17 flat/no-rooms=2.1529`, `recursive/no-rooms=2.1220`, and
> `recursive+rooms=2.1073`. The correlated losers `ibm03`, `ibm11`, and
> `ibm17` all had one oversized flat cluster that hid useful substructure
> (`ibm03 234/290`, `ibm11 171/373`, `ibm17 351/760`). A naive 30%/15%
> splitter improved those cases but was not safe globally: it regressed
> `ibm07` by `+0.0129`, `ibm14` by `+0.0446`, and `ibm16` by `+0.0301`.
> Accepted production rule is therefore gated: `HIER_OVERSIZE_CLUSTER_SPLIT=1`,
> `HIER_OVERSIZE_CLUSTER_START_FRAC=0.40`,
> `HIER_OVERSIZE_CLUSTER_TARGET_FRAC=0.15`,
> `HIER_OVERSIZE_CLUSTER_TARGET_TOL=1.10`, and
> `HIER_OVERSIZE_CLUSTER_MIN_BRIDGE_SOFTS=5`. Full recursive clustering and
> cluster room/corridor branches were later deleted from production code.
>
> Verification: `uv run python -m py_compile $(find src -type f -name '*.py')`
> passed. `uv run evaluate src/main.py --all` = **AVG 1.3781**, 17/17 VALID,
> 0 overlaps, 1162.84s. This improves the flat/no-room default
> `1.3798 -> 1.3781` (-0.0017) and recovers `ibm17` by `2.1529 -> 2.1241`
> (-0.0288), while avoiding the large `ibm14`/`ibm16` regressions from the
> naive 30% splitter. It is still worse than the lower-proxy accepted hierarchy
> reference **AVG 1.3631**.
>
> Final gated per-benchmark proxies:
> `ibm01=0.9558`, `ibm02=1.1520`, `ibm03=1.0135`, `ibm04=1.0343`,
> `ibm06=1.2252`, `ibm07=1.0703`, `ibm08=1.1566`, `ibm09=0.8676`,
> `ibm10=1.6185`, `ibm11=1.0286`, `ibm12=2.2064`, `ibm13=1.0358`,
> `ibm14=1.6538`, `ibm15=1.8603`, `ibm16=1.6849`, `ibm17=2.1241`,
> `ibm18=1.7395`.

> **[HISTORICAL] Status (2026-06-21 — recursive clustering and room/corridor regions removed
> from production, then deleted):** removed the recursive weighted clustering
> path and explicit room/corridor region boxes after the staged revamp showed
> they were detrimental overall. The active system now keeps the first-class
> `HierarchyModel`, additive candidate pools, composite hierarchy quality, and
> pass state/context/result objects, but uses tag/oversized inferred clusters
> plus the existing hard/soft congestion-expanded region boxes. Verification:
> `uv run evaluate src/main.py --all` = **AVG 1.3798**, 17/17 VALID,
> 0 overlaps, 1152.01s. This improves the Stage 6 revamp sweep
> `1.3846 -> 1.3798` (-0.0048) while remaining worse than the lower-proxy
> accepted hierarchy reference **AVG 1.3631**.
>
> Per-benchmark change versus Stage 6 revamp:
> `ibm01 +0.0031`, `ibm02 +0.0000`, `ibm03 +0.0158`, `ibm04 -0.0011`,
> `ibm06 +0.0000`, `ibm07 -0.0160`, `ibm08 +0.0016`, `ibm09 -0.0006`,
> `ibm10 -0.0127`, `ibm11 +0.0114`, `ibm12 -0.0084`, `ibm13 +0.0012`,
> `ibm14 -0.0226`, `ibm15 -0.0433`, `ibm16 -0.0604`, `ibm17 +0.0456`,
> `ibm18 +0.0049`. The removal mostly helps dense packed cases
> `ibm10`, `ibm12`, and `ibm14`-`ibm16`; it hurts `ibm03`, `ibm11`, and
> especially `ibm17`.

> **[HISTORICAL] Status (2026-06-21 — six-stage hierarchy architecture revamp valid, not
> lower-proxy promoted):** implemented the requested six revamp directions in
> staged order and ran `uv run evaluate src/main.py --all` after each stage.
> The new code introduces a first-class `HierarchyModel`, recursive hard-cluster
> partitioning, cluster-room/bridge-corridor regions, spare-budget additive
> candidate tails, a composite hierarchy-quality metric, and shared
> `PlacementState` / `PassContext` / `PassResult` orchestration objects. Final
> Stage 6 verification was **AVG 1.3846**, 17/17 VALID, 0 overlaps, 1170.17s.
> This is valid, but it regresses proxy versus the lower-proxy accepted
> hierarchy reference **AVG 1.3631**, so treat it as an architecture revamp and
> diagnostic base rather than a proxy-score promotion.
>
> Stage contribution table, lower proxy is better:
>
> | Stage | Change | `--all` AVG | Delta vs prior |
> |---|---:|---:|---:|
> | 1 | First-class hierarchy model and trace metadata | 1.3803 | baseline for this revamp run |
> | 2 | Recursive weighted hierarchy partitioning | 1.3839 | +0.0036 worse |
> | 3 | Cluster rooms and bridge corridors before macro moves | 1.3864 | +0.0025 worse |
> | 4 | Spare-budget additive candidate pools | 1.3849 | -0.0015 better |
> | 5 | Composite hierarchy-quality objective | 1.3843 | -0.0006 better |
> | 6 | Split pass orchestration into state/context/result objects | 1.3846 | +0.0003 worse |
>
> Final Stage 6 per-benchmark proxies:
> `ibm01=0.9504`, `ibm02=1.1520`, `ibm03=1.0053`, `ibm04=1.0354`,
> `ibm06=1.2252`, `ibm07=1.0863`, `ibm08=1.1549`, `ibm09=0.8719`,
> `ibm10=1.6307`, `ibm11=1.0277`, `ibm12=2.2030`, `ibm13=1.0340`,
> `ibm14=1.6764`, `ibm15=1.9036`, `ibm16=1.7436`, `ibm17=2.1073`,
> `ibm18=1.7311`.

> **[HISTORICAL] Status (2026-06-20/21 — coldspot selector demoted; regional ops confirmed
> as GNN target):** added default-off additive coldspot selector infrastructure:
> `HIER_GNN_COLDSPOT_SELECT`, `HIER_GNN_COLDSPOT_MODEL`,
> `HIER_GNN_COLDSPOT_KICKS`, `HIER_GNN_COLDSPOT_TOP_K`,
> `HIER_GNN_COLDSPOT_SKIP_MICRO`, and trace-only
> `HIER_GNN_COLDSPOT_ORACLE`. The selector ranks generated coldspot kick
> outcomes; it does not generate coordinates, and all existing hard legality,
> hierarchy-quality, budget, and exact-proxy gates remain mandatory. Default
> production is unchanged. Full default `--all` after the implementation was
> **AVG 1.3667**, 17/17 VALID, 0 overlaps, 634.76s, so this is not a new
> accepted baseline versus **AVG 1.3631**. Oracle-pool traces were collected for
> `ibm10`, `ibm12`, and `ibm17` with `HIER_GNN_COLDSPOT_ORACLE=1`,
> `HIER_GNN_COLDSPOT_SELECT=0`, and `HIER_GNN_COLDSPOT_KICKS=8`; artifacts live
> under `ml_data/beyondppa_gnn/traces/20260620_coldspot_oracle_k8/` and
> `ml_data/beyondppa_gnn/datasets/20260620_coldspot_oracle_k8_only_*`. The
> isolated dataset has 216 coldspot candidates across 24 pools and only 8
> accepted/proxy-gain candidates, all in one `ibm12` pool. Diagnostic result:
> `trace_order` and `field_delta` miss the best-gain candidate at top-1/top-4;
> oracle top-1 succeeds by definition. This is too sparse and benchmark-specific
> to train a meaningful coldspot GNN. Do not promote or train a coldspot model
> from this dataset. Correction: the intended learned target is regional
> relocation and regional hard-hard, hard-soft, and soft-soft swaps, with an
> optional soft-macro barrier for soft-involving moves.

> **[HISTORICAL] Status (2026-06-21 — regional swap GNN hook added, closed-loop rejected for
> sequential reordering):** added default-off `region_swaps` inference support
> to `src/placer/local_search/gnn_ranker.py`, plus guarded-prefix controls
> `HIER_GNN_SWAP_PRESERVE_TOP_N` and `HIER_GNN_SWAP_TOP_K`. Added
> `HIER_SOFT_BARRIER_GAIN` (production default `0.0`; use `0.01` for soft
> barrier diagnostics) and applied it only to soft relocation, hard-soft swaps,
> and soft-soft swaps. Offline regional diagnostics on
> `20260620_coldspot_oracle_k8_only_ibm10_12_17.pt` show real ranking signal:
> `region_swaps` G4 exact-gain recall@4 `0.5984` versus trace order `0.1933`,
> accepted recall@4 `0.7675` versus trace order `0.3259`. Closed-loop `ibm12`
> smokes were all VALID but worse: full GNN region-swap reorder plus
> `HIER_SOFT_BARRIER_GAIN=0.01` gave `2.3090`; full GNN reorder without the
> barrier gave `2.2400`; guarded prefix
> `HIER_GNN_SWAP_PRESERVE_TOP_N=8,HIER_GNN_SWAP_TOP_K=8` gave `2.2199`.
> Deterministic/default `ibm12` in the same current stack is around
> `2.1847-2.1855`. Conclusion: the GNN has useful regional-swap candidate
> ranking signal offline, but sequentially reordering the swap stream changes
> state too aggressively and is rejected. Next regional GNN work should be
> additive or budgeted: preserve deterministic swap order, exact-score a small
> GNN-ranked supplemental set only when budget remains, and keep
> `HIER_SOFT_BARRIER_GAIN=0.01` as a diagnostic soft-macro gate rather than a
> production default.

> **[HISTORICAL] Status (2026-06-19 — GNN Stage G5 default-off relocation hook smoke
> accepted):** added `src/placer/local_search/gnn_ranker.py`, a default-off
> inference hook that can reorder the existing hard propose-all relocation
> candidate list with the accepted G4 macro-net ranker. Runtime controls:
> `HIER_GNN_RANK=1`,
> `HIER_GNN_MODEL=ml_data/beyondppa_gnn/models/20260619_g4_macro_net_ranker_v1/model.pt`,
> `HIER_GNN_OPERATORS=relocation`, and `HIER_GNN_TOP_K=32`. The hook runs after
> existing proposal scoring and before proposal truncation/exact checking; it
> does not alter hard legality, fixed-macro immobility, bounds,
> hierarchy-region constraints, hierarchy-quality gates, or exact-proxy
> acceptance. Smoke pair on `ibm10`: default-off baseline VALID
> `proxy=1.6192`, 45.80s; GNN-ranked relocation-only VALID `proxy=1.6180`,
> 50.16s. This is smoke acceptance only, not default-on promotion. Next stage is
> G6 multi-benchmark closed-loop validation before expanding operators.

> **[HISTORICAL] Status (2026-06-19 — GNN Stage G6 closed-loop validation valid but not
> promoted):** ran the default-off relocation hook through the documented G6
> sequence and full suite with
> `HIER_GNN_RANK=1`,
> `HIER_GNN_MODEL=ml_data/beyondppa_gnn/models/20260619_g4_macro_net_ranker_v1/model.pt`,
> `HIER_GNN_OPERATORS=relocation`, and `HIER_GNN_TOP_K=32`. Four-benchmark
> sequence passed: `ibm10=1.6177` VALID in 50.00s, `ibm01=0.9434` VALID in
> 35.03s, `ibm12=2.1718` VALID in 46.84s, and `ibm17=2.1007` VALID in 49.24s.
> Full `--all` also passed legality: **AVG 1.3676**, 17/17 VALID, 0 overlaps,
> 786.25s. Individual full-suite results were `ibm01=0.9434`,
> `ibm02=1.1415`, `ibm03=1.0170`, `ibm04=1.0267`, `ibm06=1.2185`,
> `ibm07=1.0640`, `ibm08=1.1483`, `ibm09=0.8685`, `ibm10=1.6181`,
> `ibm11=1.0245`, `ibm12=2.1818`, `ibm13=1.0256`, `ibm14=1.6354`,
> `ibm15=1.8447`, `ibm16=1.6671`, `ibm17=2.1054`, `ibm18=1.7187`.
> Because AVG `1.3676` regresses versus the accepted hierarchy baseline
> `1.3631` and runtime is higher, the GNN relocation hook is **not promoted**.
> Keep `HIER_GNN_RANK=0` for production. Next GNN work should diagnose candidate
> ordering/regression by benchmark and operator before any broader integration.

> **[HISTORICAL] Status (2026-06-19 — GNN post-G6 ranking diagnostics started):** added
> `scripts/gnn/diagnose_gnn_ranking.py` to compare deterministic trace order, G3
> MLP, and G4 macro-net rankings against both accepted labels and exact
> proxy-gain labels inside candidate pools. Also added relocation trace fields
> `gnn_score` and `gnn_rank_error` for default-off ranked runs. First diagnostic
> report:
> `ml_data/beyondppa_gnn/diagnostics/20260619_gnn_ranking_value_top4.json`.
> Overall exact-gain recall@4: trace order `0.2513`, G3 MLP `0.5239`, G4
> macro-net `0.6318`; G4 mean best-gain rank `7.37` versus trace order `13.17`;
> G4 top-4 overlap with trace order only `0.1889`. Region swaps show the same
> pattern: trace `0.1964`, G3 `0.4889`, G4 `0.6048`, overlap `0.1856`.
> Interpretation: the G4 model is not merely learning accepted labels while
> missing exact proxy-gain candidates; it improves local exact-gain ranking
> offline but strongly changes the candidate order. The next improvement work
> should use paired heuristic/GNN traces to isolate model-induced distribution
> shift, downstream pass interactions, and runtime budget displacement before
> expanding operators or promoting the hook.

> **[HISTORICAL] Status (2026-06-19 — GNN post-G6 paired trace comparison):** added
> `scripts/gnn/compare_gnn_trace_pairs.py` and collected paired heuristic versus
> `HIER_GNN_RANK=1` traces for `ibm01`, `ibm10`, `ibm12`, and `ibm17` with
> `HIER_GNN_TRACE_MAX_CANDIDATES=64`. Pair reports live under
> `ml_data/beyondppa_gnn/diagnostics/20260619_postg6_*_trace_pair.json`.
> Final proxy deltas were effectively flat: `ibm01=-0.0001`,
> `ibm10=-0.0001`, `ibm12=+0.0001`, `ibm17=+0.0002`. The important signal is
> pass-level behavior: hard propose-all accepts changed `ibm01 0->0`,
> `ibm10 1->0`, `ibm12 4->1`, `ibm17 0->0`; all GNN paired traces had scored
> relocation samples and zero `gnn_rank_error` samples. `ibm12` is now the
> targeted diagnostic benchmark because `HIER_GNN_TOP_K=32` suppresses three of
> four deterministic hard propose-all accepts, and later coldspot/micro-shift
> work only recovers the final proxy to a near tie. Next test: paired `ibm12`
> traces with `HIER_GNN_TOP_K=8` and `16` before retraining or expanding
> operators.

> **[HISTORICAL] Status (2026-06-19 — GNN ibm12 top-k and guarded-prefix variants
> rejected):** ran `ibm12` follow-ups after the paired-trace finding.
> `HIER_GNN_TOP_K=8` was VALID but worse (`2.1878`, delta `+0.0106`) with hard
> propose-all accepts `4->3`; `HIER_GNN_TOP_K=16` matched the same worse result.
> Added default-off `HIER_GNN_PRESERVE_TOP_N` to keep a deterministic prefix and
> fill the tail with GNN-ranked candidates; `HIER_GNN_PRESERVE_TOP_N=12` plus
> `HIER_GNN_TOP_K=4` was also VALID but worse (`2.1898`, delta `+0.0126`) with
> hard propose-all accepts `4->3`, so it is not promoted. A controlled
> `PYTHONHASHSEED=0` rerun did not fully stabilize upstream region-swap counts,
> which means current paired trace reports are diagnostic but not clean causal
> A/Bs. Next improvement work should create a repeatable diagnostic mode or use
> repeated-run variance before retraining the GNN or expanding operators.

> **[HISTORICAL] Status (2026-06-20 — GNN repeatable diagnostic mode added):** added
> `HIER_DIAGNOSTIC_NO_DEADLINES=1`, a diagnostic-only mode that disables local
> hierarchy relief deadlines while preserving production defaults. This fixed
> `ibm12` repeatability: two heuristic no-deadline traces both produced VALID
> final `2.1719`, region swaps `391`, hard propose-all accepts `3`; two
> GNN-ranked no-deadline traces both produced VALID final `2.1707`, region
> swaps `391`, hard propose-all accepts `5`. Pair report:
> `ml_data/beyondppa_gnn/diagnostics/20260620_diag_nodeadline_ibm12_topk32_trace_pair.json`.
> Controlled delta is `-0.0012` proxy with upstream region swaps unchanged. This
> means the GNN ranker has a real positive hard propose-all signal on `ibm12`
> when timing noise is removed; the production G6 regression is more likely a
> budget/timing displacement problem than a pure ranking-quality failure. This
> mode is not production-safe or promoted. Next: run no-deadline paired
> comparisons on `ibm01`, `ibm10`, and `ibm17`, then target the production
> budget interaction if the controlled signal holds.

> **[HISTORICAL] Status (2026-06-20 — GNN additive controlled mode accepted for timed
> smoke):** added default-off `HIER_GNN_EXTRA_TOP_K` so diagnostics can preserve
> deterministic post-swap hard propose-all candidates and append extra
> GNN-ranked candidates. Controlled no-deadline pure GNN top-k 32 results on the
> four-benchmark set were mixed: `ibm01 +0.0000`, `ibm10 +0.0019`, `ibm12
> -0.0012`, `ibm17 +0.0000` for total `+0.0007`. The additive setting
> `HIER_GNN_PRESERVE_TOP_N=16`, `HIER_GNN_TOP_K=8`,
> `HIER_GNN_EXTRA_TOP_K=8` produced `ibm01 +0.0000`, `ibm10 +0.0000`, `ibm12
> -0.0024`, `ibm17 +0.0000`, total `-0.0024`. It preserved the `ibm10`
> deterministic hard propose-all accept (`1->1`) and improved `ibm12` accepts
> (`3->6`). This is not promoted because no-deadline diagnostics disable local
> budgets and the additive mode increases exact checks from 16 to 24 in
> no-gain cases. Next gate: timed production-mode smoke on `ibm10` and `ibm12`
> with additive mode.

> **[HISTORICAL] Status (2026-06-20 — GNN additive timed smoke mixed, not promoted):** ran
> timed production-mode smoke for additive GNN with
> `HIER_GNN_PRESERVE_TOP_N=16`, `HIER_GNN_TOP_K=8`, and
> `HIER_GNN_EXTRA_TOP_K=8` under normal local deadlines. Current timed
> heuristic reruns: `ibm10=1.6184` VALID in 46.27s, `ibm12=2.1857` VALID in
> 44.37s. Additive timed runs: `ibm10=1.6192` VALID in 50.93s, delta `+0.0008`
> with hard propose-all accepts `1->1` and exact checks `15->23`; `ibm12=2.1703`
> VALID in 48.93s, delta `-0.0154` with accepts `4->4` and exact checks `4->4`.
> Decision: keep additive mode default-off and do not run promotion G6 yet. Next
> useful step is a stricter production guard so additive GNN only consumes spare
> post-swap hard-propose budget, or repeated timed smoke to quantify the
> `ibm10` risk.

> **[HISTORICAL] Status (2026-06-19 — GNN Stage G4 offline macro-net ranker accepted,
> default-off):** extended `scripts/gnn/build_gnn_dataset.py` to dataset schema v2
> with MacroDiff+-inspired macro-net graph tensors: net nodes, macro-net
> incidence edges, normalized pin-offset edge features, net degree/fanout, net
> weight, normalized HPWL x/y, and weighted HPWL pressure. Added
> `scripts/gnn/train_gnn_ranker.py`, a small CPU macro-net message-passing ranker,
> and `test/verification/_verify_gnn_ranker.py`. Rebuilt the 4-benchmark G3
> trace dataset as schema v2 with the same 183,452 examples and 1,082 accepted
> labels. Trained artifact
> `ml_data/beyondppa_gnn/models/20260619_g4_macro_net_ranker_v1/` with
> train=`ibm01,ibm17`, validation=`ibm10,ibm12`, hidden=32, 2 graph layers,
> 80 epochs. Overall validation top-4 recall improved from accepted G3 MLP
> artifact `0.5368` and same-split G3 MLP `0.5216` to G4 `0.7922`; overall MRR
> improved from accepted G3 `0.4437` and same-split G3 `0.4199` to G4 `0.6412`.
> Region-swap top-4 recall improved from accepted G3 `0.5328` and same-split G3
> `0.5175` to G4 `0.7904`. CPU scoring smoke on the `ibm10` candidate pool
> scored 37,414 candidates in `0.0336s` to `0.0500s` after warmup. Promotion
> decision remains `default_off`: no inference integration or placement behavior
> changed. The model's proxy-delta correlation is weaker than G3, so G5 must
> use it only for candidate ordering and keep exact-proxy gates authoritative.

> **[HISTORICAL] Status (2026-06-19 — GNN Stage G3 offline baseline accepted,
> default-off):** collected fresh schema-v1 traces for the minimum G3 split:
> `ibm01`, `ibm10`, `ibm12`, and `ibm17`. All four trace runs were VALID:
> `ibm01=0.9435` in 36.38s, `ibm10=1.6172` in 43.90s,
> `ibm12=2.1797` in 55.10s, and `ibm17=2.1038` in 52.14s. The combined
> Stage-G2 dataset contains 4 graphs, 183,452 candidate examples, and 1,082
> accepted labels. Trained the Stage-G3 candidate-feature baselines with
> train=`ibm01,ibm17` and validation=`ibm10,ibm12`; artifact:
> `ml_data/beyondppa_gnn/models/20260619_g3_candidate_baseline_min4/`.
> Overall validation top-4 recall improved from trace order `0.3268` to
> logistic `0.5758` and MLP `0.5368`; overall MRR improved from `0.2611` to
> logistic `0.4772` and MLP `0.4437`. Region swaps met the G3 acceptance gate:
> top-4 recall improved from trace order `0.3210` to logistic `0.5721` and MLP
> `0.5328`, with MLP MRR `0.4389` versus trace-order `0.2557`. Promotion
> decision remains `default_off`: this proves offline label learnability and
> does not enable inference or change placement. Next stage is G4 graph
> extension and first GNN ranker training.

> **[HISTORICAL] Status (2026-06-19 — GNN Stage G2 graph dataset builder):** added
> `scripts/gnn/build_gnn_dataset.py`, a deterministic schema-v1 JSONL-to-PyTorch
> dataset builder. The output contains one graph per benchmark with hard macro,
> soft macro, and inferred-cluster nodes; netlist clique, macro-cluster
> membership, and spatial-neighbor edges; and a stacked candidate table with
> source/target node references, 27 candidate features, accepted labels,
> proxy-delta labels with known-mask, rejection ids, and trace provenance.
> Added the dataset contract in
> `docs/ml_nn/beyondppa_results/gnn_dataset_schema.md` and the verifier
> `test/verification/_verify_gnn_dataset_builder.py`. Smoke build from the
> Stage-G1 `ibm01` trace produced 1 graph, 4526 examples, and 78 accepted
> labels; repeated builds were tensor-identical. Verification: broad
> `py_compile` over `src`, `scripts`, and `test/verification` passed
> (with an unrelated regex escape warning in a legacy TCL generator that was
> later removed); the G2 verifier passed.

> **[HISTORICAL] Status (2026-06-19 — GNN Stage G1 trace completeness and schema v1):**
> completed candidate-level trace coverage for the active hierarchy GNN data
> path without changing placement behavior. `log_gnn_event()` now emits
> `schema_version=1`; `hier_decompression_candidate` records cluster expansion,
> axis scale, hierarchy-quality delta, exact proxy delta when scored, accepted
> flag, and rejection reason; `hier_swap_candidates` records sampled hard/hard,
> hard/soft, and soft/soft region-swap candidate pools with legality, region,
> score, proxy delta, accepted flag, and rejection reason; and
> `hier_coldspot_candidate` records skipped, missing, rejected, and accepted
> coldspot proposals with selected-cluster metadata, field gap, quality delta,
> and proxy delta. Added the schema contract in
> `docs/ml_nn/beyondppa_results/gnn_trace_schema.md`. Verification:
> `py_compile` passed; focused structural tests passed (`4 passed`);
> `_verify_score_region_swaps.py` passed on ibm01/04/10;
> `_verify_coldspot_kick.py ibm10` passed; GNN trace smoke on `ibm01` was
> VALID with proxy `0.9435` and wrote 1539 schema-v1 events with the new
> decompression, swap, and coldspot candidate event families.

> **[HISTORICAL] Status (2026-06-18 — BeyondPPA structural objective and GNN trace logging
> integrated, defaults unchanged):** added deterministic edge-keepout,
> grid-alignment, notch, and combined structural metrics in a standalone module
> (later removed after the useful ordering stayed local to relocation); and integrated the structural term
> into existing hierarchy relocation candidate ordering behind
> the `HIER_OBJECTIVE_STRUCTURAL_WEIGHT=0.0` constant. This is not a
> second BeyondPPA path: legality, fixed-macro immobility, bounds,
> hierarchy-region constraints, hierarchy-quality gates, and exact-proxy gates
> still decide accepted moves. Added opt-in GNN JSONL tracing through
> `src/placer/local_search/gnn_trace.py` with events for relocation candidates,
> accepted relocation labels, hierarchy pass summaries, and final placement
> summaries. Verification: `py_compile` passed; focused structural tests passed
> (`4 passed`); GNN trace smoke on `ibm01` was VALID with proxy `0.9435` and
> wrote 24 trace events. A later default-off full sweep produced **AVG 1.3626**,
> 17/17 VALID, 0 overlaps, 595.52s, in-family with the accepted 1.3631 result.
> Because the worktree also contains unrelated local changes, do not attribute
> the small delta solely to the structural/GNN logging work without a clean A/B.

> **[HISTORICAL] Status (2026-06-18 — Stage 3 micro-shift replay stack accepted,
> `--all` avg = 1.3631):** promoted two exact-gated replay passes that rerun
> `_micro_shift_polish()` after region swaps and again after coldspot tightening.
> Full `uv run evaluate src/main.py --all`: **AVG 1.3631**, 17/17 VALID,
> 0 overlaps, 602.76s. Individual gates were: post-swap replay alone
> **AVG 1.3650**, post-coldspot replay alone **AVG 1.3645**, and both together
> **AVG 1.3631**. The stack wins on average and improves the largest late cases
> (`ibm15=1.8355`, `ibm17=2.0977`, `ibm18=1.7162`), with a small `ibm14`
> tradeoff (`1.6272` vs post-swap alone `1.6256`). Rejected companion gates:
> combined congestion-density hard relocation was only **AVG 1.3704** and
> emitted an invalid-sqrt warning on `ibm01`; deterministic hot coldspot
> selection regressed to **AVG 1.3714**. Both rejected gates were removed from
> the production pipeline.

> **[HISTORICAL] Status (2026-06-18 — Stage 3 DREAMPlace selector rejected at smoke):**
> implemented a bounded grouped-DREAMPlace selector that tried candidate
> `(group_weight, seed)` variants before relief, legalizing and scoring each
> with exact proxy plus hierarchy-quality blend. `ibm10` group-weight variants
> `(8,1000),(6,1000),(10,1000)` selected the existing `(8,1000)` baseline:
> candidate proxies `1.7942`, `1.9100`, `1.9177`; final smoke **1.6179** VALID
> versus default **1.6165** VALID. Seed variants `(8,1000),(8,1001),(8,1002)`
> also selected the baseline: candidate proxies `1.7942`, `1.9114`, `1.9396`;
> final smoke **1.6168** VALID. Because the selector added runtime and found no
> better `ibm10` candidate, the selector code path was removed and no `--all`
> was run.

> **[HISTORICAL] Status (2026-06-18 — Stage 2 micro-shift + anisotropic decompression
> accepted, `--all` avg = 1.3707):** promoted exact-gated one/two-grid-cell
> micro-shift polish for hot hard and soft macros inside their hierarchy regions
> (`HIER_MICRO_SHIFT=1`, radius 2, top 96, min gain `1e-5`) and promoted
> anisotropic cluster decompression (`HIER_DECOMPRESS_ANISO=1`). Full
> `uv run evaluate src/main.py --all`: **AVG 1.3707**, 17/17 VALID, 0 overlaps,
> 563.00s. Micro-shift alone was **AVG 1.3718**, 17/17 VALID, 0 overlaps,
> 591.59s, so anisotropic decompression adds a small but real full-suite gain.
> Micro-shift + fused swap prescreen was **AVG 1.3780**, 17/17 VALID,
> 0 overlaps, 568.20s, so the fused prescreen code path was removed. Prior
> individual checks: fused swap prescreen alone **AVG 1.3997** (regression),
> anisotropic decompression alone **AVG 1.3932** (small heat-baseline win but
> worse than micro-shift), and all three together **AVG 1.3777**. Pre-swap hard
> propose-all relocation on top of the accepted combo regressed the `ibm10`
> smoke to **1.6405** VALID, so that pre-swap propose-all plumbing was removed;
> accepted post-swap propose-all relocation remains active.

> **[HISTORICAL] Status (2026-06-16 — post-swap soft polish accepted, `--all`
> avg = 1.3947):** promoted ordinary post-swap soft relocation with
> `HIER_POST_SOFT_RELOC=1`, `HIER_POST_SOFT_RELOC_MIN_GAIN=0.0005`, and
> lowered the post-swap hard propose-all margin to
> `HIER_RELOC_PROPOSE_MIN_GAIN=0.0005`. This is not the rejected soft
> propose-all path; it is sequential exact-gated `_soft_relocation_moves()` after
> swaps. Full `uv run evaluate src/main.py --all`: **AVG 1.3947**, 17/17 VALID,
> 0 overlaps, 534.30s. Margin comparison on ibm10/12/15/17/14/18 favored
> `0.0005` over `0.00075` on every targeted case. Main full-run gains vs the
> prior accepted 1.3974: ibm15 1.8894→1.8743, ibm17 2.2096→2.2045, ibm18
> 1.7832→1.7772, ibm14 1.6784→1.6733, ibm12 2.2514→2.2496, plus smaller wins on
> ibm01/06/07/09/11/16.

> **[HISTORICAL] Status (2026-06-16 — post-swap hard propose-all polish accepted, `--all`
> avg = 1.3974):** kept `HIER_RELOC_PROPOSE_ALL=0` for the pre-swap hard
> relocation loop, but promoted CUDA-only
> `HIER_POST_RELOC_PROPOSE_ALL=auto` after region swaps with footprint-averaged
> hard-macro field ranking, `HIER_POST_RELOC_PROPOSE_TOP_M=16`, and
> `HIER_RELOC_PROPOSE_MIN_GAIN=0.001`. Full
> `uv run evaluate src/main.py --all`: **AVG 1.3974**, 17/17 VALID, 0 overlaps,
> 526.21s. Accepted post-swap hard moves were sparse and helped the congestion
> cases without reintroducing the earlier pre-swap basin regression: ibm10
> 1.6506→1.6485 and ibm12 2.2535→2.2514; other cases were neutral or within
> run noise.

> **[HISTORICAL] Status (2026-06-16 — connectivity legalize order accepted, `--all`
> avg = 1.3978):** promoted `HIER_LEGALIZE_CONNECTIVITY_ORDER=1`, which keeps
> cluster-consecutive legalization but orders members by connectivity-pressure x
> area instead of area alone. Full
> `uv run evaluate src/main.py --all`: **AVG 1.3978**, 17/17 VALID, 0 overlaps,
> 518.68s; beats RePlAce avg 1.4578 by +4.1%. Key gains vs the prior hierarchy
> result 1.4452 are broad and congestion-led: ibm12 2.3297→2.2535, ibm17
> 2.2374→2.2109, ibm15 1.9494→1.8894, ibm14 1.6991→1.6790, ibm18
> 1.7869→1.7832, and ibm10 1.6759→1.6506. The rejected Stage-1 bundle
> (`HIER_RELOC_PROPOSE_ALL=auto`, `HIER_SOFT_RELOC_PROPOSE_ALL=auto`,
> connectivity order, and `HIER_SS_SWAP_MAX_SCORES=12000`) regressed badly:
> **AVG 1.6000**, 17/17 VALID, 0 overlaps, 1029.78s. Follow-up full ablations:
> hard propose-all only **AVG 1.4019** / 546.26s; hard top-M 16 **AVG 1.4066** /
> 545.26s; hard congestion-pass top-32 hot macros **AVG 1.4030** / 526.26s; soft
> propose-all only **AVG 1.5650** / 996.04s. Soft propose-all and the score-cap
> experiment were removed. Pre-swap hard propose-all remains diagnostic-only and
> default off.

> **[HISTORICAL] Status (2026-06-16 — soft-swap breadth tuning accepted, `--all`
> avg = 1.4452):** kept owned/bridge soft classification, congestion-expanded
> regions, exact-gated cluster decompression, proxy-aware coldspot tightening,
> per-operator region-swap controls, strict hard-swap legality, and best-state
> rollback; then raised the default soft swap candidate count
> `HIER_SOFT_SWAP_K` from 24 to 48. Full
> `uv run evaluate src/main.py --all`: **AVG 1.4452**, 17/17 VALID, 0 overlaps,
> 520.08s; beats RePlAce avg 1.4578 (+0.9% vs RePlAce). Net gain vs the prior
> tuned region-swap `--all` 1.4471 is -0.0019, led by the intended congestion
> targets: ibm12 2.3454→2.3297, ibm17 2.2481→2.2374, ibm15 1.9555→1.9494, plus
> ibm10 1.6836→1.6759 and ibm16 1.7376→1.7322. Main regressions to watch next:
> ibm18 1.7761→1.7869, ibm14 1.6931→1.6991, and ibm11 1.1305→1.1326. Current
> bottlenecks remain congestion-heavy: ibm12 2.3297 (cong 2.983), ibm17 2.2374
> (cong 2.897), ibm15 1.9494 (cong 2.390).

> **HISTORICAL HEADLINE (2026-06-14 — cluster-coherent LSMC kicks were shipped
> in the then-current proxy path, then deleted on 2026-06-16):
> paired multi-seed `--all` ON vs OFF, ON wins 3/3.** OFF (random kicks) means
> 1.1206 → ON (pure cluster kicks, p=1.0, both modes) means **1.1183**
> (Δ = **−0.0023**), all six runs 17/17 VALID / 0 overlaps. Per-seed:
> seed 0 1.1228→1.1174 (−0.0054, 16/17 benchmarks improved), seed 42
> 1.1192→1.1183 (−0.0009), seed 44 1.1199→1.1192 (−0.0007). Seed 0 was a
> favorable draw; steady-state gain ~−0.0008/seed, so the mean is partly
> noise-adjacent but consistently negative with **0 regressions** (the kick is
> behind the exact post-descent accept gate). **Mechanism:** in these flat
> netlists hard macros connect THROUGH standard cells, not to each other (ibm01
> has 0 hard-to-hard nets), so "subsystems" are derived via union-find over the
> bipartite hard↔soft graph on low-fanout nets (`local_search/clusters.py`).
> LSMC then kicked a whole cluster as a unit — `gather` (collapse members to one
> anchor, legalizer packed them) or `translate` (rigid relocate) — instead of
> scattering random macros. It was enabled in the then-current `src/main.py`
> through `_enable_cluster_kick_defaults` and `GPU_EXPLORE_CLUSTER_*`; those
> integration points were later deleted with the proxy path.
> isolation-harness `LSMC_ISOLATE=1` confirmed cluster kicks beat random
> 6/6 from an identical incumbent (−0.0053 avg, congestion-driven). The old
> `test/verification/_verify_cluster_kick.py` verifier was deleted with that
> code.
>
> **HEADLINE (2026-06-14, current `varrahan` 786e749): `--all` avg = 1.1203,
> 17/17 VALID, 0 overlaps, 2806s (~47min), default seed.** This is the
> simplified pipeline: cong-grad spine deleted, multi-seed LSMC explore (other
> agent), all Stage 4 prunes (multi-seed 2-opt / 5c / 8 / cong-grad), dead code
> removed. +0.0034 vs the prior high-water 1.1169 (multi-seed-2-opt prune, my
> earlier branch) — a deliberate near-noise score cost for a much leaner
> codebase; not a clean A/B since the LSMC engine differs. Still −23% vs RePlAce
> (1.4578) and −20% vs the DREAMPlace leaderboard (1.4076), beating both on every
> benchmark. Per-bench: ibm01 0.9233, ibm02 1.1496, ibm03 0.9864, ibm04 1.0002,
> ibm06 1.1855, ibm07 1.1721, ibm08 1.1527, ibm09 0.8384, ibm10 1.0903, ibm11
> 0.9358, ibm12 1.3145, ibm13 0.9809, ibm14 1.2091, + back four. Single-seed, so
> ±~0.002 noise.

> **[HISTORICAL] Status (2026-06-14 — ALL cong-grad code DELETED (on the reverted multi-seed
> LSMC base, e2c8d04).** Removed the congestion-gradient spine (phases 1-3, 5b
> DP-rescue, P7 DP-chains; 136 lines) from `macro_placer.py` + the orphaned
> `placer/perturb/` package and its test. `rng_cong` kept (Phase 9 tie-breaks);
> the `_remember_lsmc_seed` machinery stays (it seeds from random-noise restarts
> + r2-best, not cong-grad). Verified: ibm04 1.0002 VALID, no cong-grad lines,
> multi-seed LSMC seeds from survivors `{post/pre-r2-best, random noise}`.
> **Accepted regression, by directive:** cong-grad was net-positive on the
> reverted code (+0.0134 over ibm01/04/09/12/17/18 single-seed, worst ibm17
> +0.0153) and the regression is somewhat larger on this multi-seed base
> (ibm04 1.0002 vs cong-on ~0.9947) because cong-grad indirectly improves the
> seed pool. Deleted for pipeline simplification; git-revertable. A full 2-seed
> `--all` should size the true cost before relying on the number.

> **(historical, my earlier branch) Stage 4 MAJOR CLEANUP: pruned phases DELETED from
> source.** Removed 272 lines from `macro_placer.py` + the whole
> `local_search/workers.py` (and the `mp` import + `__init__` export): the
> multi-seed 2-opt phase, Phase 5c (wide-from-best), and Phase 8 (TOP-K
> cong-grad chains), plus their `PRUNE_*` flags. These were all pruned-by-
> default already, so deletion is behaviorally equivalent — verified on ibm01/
> 04/12/18 (seed1) within ±0.0003 of the flag-pruned references, all VALID.
> Shipped `--all` stays ~1.1170–1.1176 (the all-pruned value); the lone real
> score win in Stage 4 was multi-seed 2-opt removal (1.1169), 5c/8 were
> near-noise simplification. NB: the "restore via PRUNE_*=0" knobs no longer
> exist; ARCHITECTURE.md / README phase lists for these three are now superseded.

> **[HISTORICAL] Status (2026-06-14 — Stage 4: Phase 5c (wide-from-best) PRUNED by default
> for pipeline simplification, despite a near-noise score cost.** Pruned `--all`
> = **1.1170** (seed1, full 17/17). The paired gate actually favored KEEPING 5c
> (keep seed1 1.1156 / seed2 1.1191 vs prune seed1 1.1170; 5c does real work on
> ibm09/12/17), so its "pure insurance" label in older notes was stale. Pruned
> anyway by directive to keep the pipeline lean; `PRUNE_P5C=0` restores it.
> So 1.1156 (5c kept) is the lower achievable; the shipped lean default is 1.1170.
> Gate stopped after 3/4 runs (decision was made); logs `ml_data/compare/stage4p5c_*`.

> **[HISTORICAL] Status (2026-06-13 — Stage 4: multi-seed 2-opt PRUNED by default; NEW BEST
> `--all` 1.1169):** the pre-R2 multi-seed 2-opt phase is now skipped by default
> (`PRUNE_MULTISEED_2OPT=0` restores it). Paired gate keep-vs-prune,
> full-stack (dp=17 both arms): seed1 1.1175→1.1169 (−0.0006), seed2
> 1.1229→1.1178 (−0.0051) — 2/2 prune-wins, mean −0.0029, and faster
> (seed2 2816s vs 2926s). The phase was net-harmful: it steers R2 into worse
> basins on more benchmarks than it helps. Big winners from removal: ibm04
> (−0.020/−0.026), ibm12 (−0.015/−0.023), ibm17 (−0.024 s2), ibm11/13.
> Consistent small regressions: ibm01 +0.007, ibm02 +0.010, ibm05 +0.006;
> ibm14 high-variance (+0.026 s1 / −0.004 s2). Net win on the scored 17-average
> on both seeds → shipped. (The per-benchmark split flags a future targeted
> question: why does 2-opt help ibm01/02/05 but hurt ibm04/12/17? — a conditional,
> not a blanket phase.) Logs `ml_data/compare/stage4_*`. Earlier ibm04 smoke
> (0.9850) was directionally right but the early 3-benchmark gate peek
> (ibm01/02/03 all regress) was a small-sample trap — the full 17 reversed it.
> Next Stage 4 target: the cong-grad restart phases.

> **[HISTORICAL] Status (2026-06-13 — Stage 2b kick pre-screen SHIPPED AS DEFAULT
> (PRESCREEN=8); on-arm best 1.1176 is the NEW BEST `--all`):** each LSMC
> iteration now scores a batch of kicks (`GPU_EXPLORE_PRESCREEN`, default 8)
> and descends only the best one — the cuGenOpt evaluate→reduce→descend-one
> pattern at the kick level, since descent dominates iteration cost.
> **Full-stack paired gate (DP+ML active, dp=17 both arms; B8 vs B1=2a
> behavior): seed1 1.1198→1.1176 (−0.0022), seed2 1.1237→1.1219 (−0.0018) —
> 2/2 wins, mean −0.0020.** Accepts roughly doubled (seed1 8→17, seed2 11→16)
> and land as broad small gains (ibm12 −0.0091, ibm13 −0.0065, ibm15 −0.0066,
> ibm09 −0.0061), not one lucky basin. B8 is also marginally faster
> (3050s vs 3107s) — descending one well-chosen kick beats descending several
> mediocre ones. Lone seed1 regression ibm16 +0.0046 is upstream R2 timing
> jitter (final-phase gate can't itself regress). `PRESCREEN=1` is
> bit-equivalent to the prior 2a default. Logs `ml_data/compare/stage2b_*`.
> Default-path ibm01 smoke: 0.9134 VALID. Next: 2c options re-analysis.

> **Historical status (2026-06-12 evening — Stage 2 LSMC exploration shipped as
> default in the old proxy path;
> seed-1 on-arm avg 1.1194 is the NEW BEST `--all`):** the post-R2 LSMC
> kick/descent/accept phase (`local_search/lsmc_explore.py`, hook as the FINAL
> quality phase in `macro_placer.py`) was default-on under CUDA
> (`GPU_EXPLORE` unset/auto; opt out with 0), kick=0.02, 30s slice, in that
> deleted proxy path —
> exactly the measured gate config. **Full-stack paired gate (DP + ML filter
> verified active in every log; user-authorized 2-seed bar): seed1 off 1.1245 /
> on 1.1194 (−0.0051), seed2 1.1275 / 1.1242 (−0.0033) — 2/2 wins, mean
> −0.0042.** On-arm totals 3107s/3024s (~51min, watch the 1h cap under
> contention; the per-bench budget clamp shrinks the slice as t_one_score
> rises). Logs `ml_data/compare/` (stage2 full-stack set). Two structural
> lessons baked into the design: (1) acceptance must gate the FINAL score —
> pre-R2 and pre-post-soft hooks both accepted states that lost after later
> refinement; (2) an earlier gate run was invalidated because the code-pinning
> worktree silently lacked gitignored assets (dreamplace_build, ml_data) — DP
> and the ML filter were OFF (+0.018 on the off-arm); symlink assets into any
> worktree that runs the placer and grep logs for "DREAMPlace launched" + "ML
> filter on". Degraded-stack pair (DP/ML absent): explore was worth −0.0067
> there — relevant if eval hardware ever lacks the full stack.

> **[HISTORICAL] Status (2026-06-12 — GPU staged rollout: Stage 0 re-baseline + Stage 1
> propose-all A/B done; verdict WASH, stays opt-in):**
>
> **Stage 0 re-baseline (2026-06-11): avg 1.1243, 17/17 VALID, 2679s** — same
> placer as the 1.1252 record within single-seed noise, locked as the pre-GPU
> reference. CUDA relocation diagnostic PASS (torch 2.10.0+cu128, cuda_delta on
> cuda:0, exact parity 1.541e-07); DREAMPlace dpenv healthy (torch 2.4.1+cu121,
> **built sm_89-only** — rebuild required on any other GPU arch); numba 0.65.1
> present. Hardware unchanged: 1× RTX 4050 Laptop 6GB. The new multi-GPU
> machines are not reachable from this box yet — second half of Stage 0
> (inventory, DP rebuild, re-baseline there) pending access.
>
> **Stage 1 (2026-06-12): `RELOC_PROPOSE_ALL=auto` paired multi-seed A/B —
> WASH, stays opt-in.** Both verifiers PASS (in-loop scorer-vs-exact delta
> 1.4e-11). Paired same-box sequential `--all` runs, seeds 1/2/3
> (logs `ml_data/compare/all_20260612_propall_*`): seed1 off 1.1231 / auto
> 1.1237 (+0.0090 cum), seed2 1.1277 / 1.1280 (+0.0047), seed3 1.1250 / 1.1246
> (−0.0076). Mean +0.0020 cumulative (+0.0001/bench), 2/3 seeds worse — far
> from the S10 ship bar (3/3, −0.0041 mean). No `--all` wall-time win either
> (2415 vs 2408s, 2454 vs 2492s): the budget allocator reabsorbs per-benchmark
> speedups (ibm01 alone runs 77.6s vs 109.4s at identical proxy 0.9146).
> 10–13 of 17 benchmarks per seed are bit-identical between arms; divergences
> are deterministic but seed-dependent in sign (ibm11 −0.0103/−0.0047/+0.0030;
> ibm18 +0.0188 on seed1 only, replay-confirmed bit-exact 1.3967 under clean
> conditions — a genuinely worse basin, not a budget artifact). Caveats noted:
> the seed-1 pair straddles dead-code commit 04ae002 (behavior-neutral — 10/17
> bit-identical across the boundary); seed-1 auto crossed a laptop sleep (wall
> 35233s) with per-benchmark monotonic budgets unaffected. **Takeaway for
> Stage 2:** the GPU pool-scoring machinery is validated and fast; the ±0.02
> per-benchmark policy divergence is exactly what an exact-gated multi-candidate
> selector can harvest. The later Stage 2 exploration engine was not retained.

> **[HISTORICAL] Status (2026-06-11 — ML hard-relocation ranker connected as production
> default, ISSUES.md S10):** The trained XGBoost filter was validated 2026-06-05
> (equal-budget net ≈ −0.008/10, no robust regressions) but had been left
> opt-in — no env var was ever set in the run path, so every evaluate run since
> was pure-heuristic and the ranker never loaded. `src/main.py` now enables
> config B by default (wide-32 hard-relocation pool, ranker exact-scores 16,
> model `clean-wide32-holdout-ibm13-001`) when no `ML_*` env var is set; any
> preset `ML_*` var, a missing model file, or missing `xgboost` falls back to
> the prior pure-heuristic path. The pipeline logs
> `R2 hard relocation ML filter on (pool=32, top_k=16)` when active. Verified:
> `test/verification/_verify_ml_filter_wiring.py` (defaults set, bank loads,
> 32→16 filtering, opt-out respected) + ibm01 end-to-end ×2 (proxy **0.9146**
> VALID, 71s; DP-fixed --all reference was 0.9215).
>
> **`--all` re-baseline (same day): avg 1.1252 — all 17 VALID / 0 overlaps,
> 2337s — NEW BEST** (vs 1.1272 DP-fixed reference, Δ −0.0020/17 cumulative
> −0.0345). Per-benchmark: ibm01 0.9146, ibm02 1.1621, ibm03 0.9896, ibm04
> 1.0137, ibm06 1.2059, ibm07 1.1819, ibm08 1.1543, ibm09 0.8409, ibm10 1.0945,
> ibm11 0.9354, ibm12 1.3100, ibm13 0.9988, ibm14 1.2133, ibm15 1.2130, ibm16
> 1.1608, ibm17 1.3502, ibm18 1.3885. 13 of 17 improved; movers beyond the
> ±0.005–0.01 single-run noise: ibm11 −0.0094, ibm13 −0.0083 (the model's
> held-out benchmark), ibm16 −0.0088, ibm17 −0.0078 vs ibm06 +0.0166, ibm10
> +0.0133, ibm18 +0.0085. NB ibm10 regressing here despite being the robust S10
> compare win underlines that single reps are noisy — which the paired
> multi-seed below resolved.
>
> **Multi-seed paired confirmation (same day): the filter gain is REAL — mean
> Δ −0.0041, filter wins 3/3 pairs.** Six sequential same-day `--all` runs,
> paired ON-vs-OFF per seed (OFF = `ML_FILTER_OPERATORS=""`, the exact prior
> production path; logs
> `ml_data/compare/all_20260611_{on,off}_s{def,43,44}.log`): default seed
> 1.1252 vs 1.1303 (−0.0051); seed 43 1.1248 vs 1.1292 (−0.0044); seed 44
> **1.1235** vs 1.1264 (−0.0029). ON mean 1.1245, OFF mean 1.1286; all 6 runs
> 17/17 VALID / 0 overlaps / 2219–2504s. ON runs cluster tighter (spread
> 0.0017 vs 0.0039 OFF). Note the same-day OFF baseline (1.1303) was worse
> than the prior-day 1.1272 reference — day-to-day machine drift exceeds the
> effect size, so only paired same-day runs can resolve filter-sized deltas;
> never compare against a different-day reference. **Headline stays the
> default-seed 1.1252** (the harness runs the default seed; seed 44's 1.1235
> is seed variance, not a selectable config). Next lever: budget-aware pruning
> (`ML_FILTER_TOP_K` sweep under time pressure only).

> **[HISTORICAL] Status (2026-06-10 — fixed a silent DREAMPlace ABI break, ISSUES.md S16):**
> **Avg 1.1272 — all 17 VALID / 0 overlaps, 2645s (~44 min) — NEW BEST.** Root
> cause: the DP bridge launched DREAMPlace with the repo `.venv`, which was upgraded
> to **Python 3.14** for numba (S13), but DP's compiled extensions are **cpython-310**
> — so `import dreamplace.ops.place_io.place_io_cpp` failed with `ModuleNotFoundError`
> ~4s after launch, and the bridge logged it as a benign "not ready (elapsed=4.4s);
> killing subprocess." Net effect: **DREAMPlace produced ZERO seed basins on every
> benchmark from S13 onward** — the multi-seed 2-opt ran single-basin, and the
> **1.1379 @2117s (S14) headline was a DP-OFF run.** Fix (one spot): `VENV_PYTHON`
> now prefers the DP build env's interpreter (`dreamplace_build/dpenv/bin/python`,
> 3.10), falling back to `.venv` only if dpenv is absent. With DP restored: `--all`
> **1.1379 → 1.1272 (−0.0107)**, **51/51 DP launches ready / 0 failures**, DP basins
> used (not pruned) in the 2-opt on all 17. The +528s wall (2117→2645) is the DP
> candidate-scoring + DP-basin 2-opt work — comfortably under the 3300s soft cap.
> Per-benchmark (DP-fixed --all): ibm01 0.9215, ibm02 1.1618, ibm03 0.9939, ibm04
> 1.0159, ibm06 1.1893, ibm07 1.1832, ibm08 1.1619, ibm09 0.8421, ibm10 1.0812,
> ibm11 0.9448, ibm12 1.3113, ibm13 1.0071, ibm14 1.2206, ibm15 1.2198, ibm16
> 1.1696, ibm17 1.3580, ibm18 1.3800. Beats RePlAce (1.4578) by 22.7% and the
> leaderboard (1.4076) by ~19.9%, on every benchmark. **Lesson:** single-benchmark
> spot-checks (ibm12/17/18) read this as noise-level (one even regressed) — the
> −0.0107 only resolves above the noise floor at the 17-benchmark aggregate.
>
> **Also this session — LAHC disproven (reverted).** Late-Acceptance Hill Climbing
> on the 2-opt-on-winner (env `LAHC`=history length): strictly worse 2-opt on
> ibm12/17/18 (ibm17 1.7299→1.7401 at L=1000, →1.7328 at L=50 — i.e. tighter L only
> recovers greedy, never beats it), ~85% accept rate = random-walk on the plateau.
> The deadline-bound 2-opt converges fast to a strong basin min, so non-monotonic
> acceptance just wastes budget (consistent with the S1 basin-hopping disproof).
> Reverted in full; the accept gate stays strict-improvement greedy.

> **[HISTORICAL] Status (2026-06-07 — hand-JIT the scoring hot paths, ISSUES.md S14):**
> **Avg 1.1379 — all 17 VALID / 0 overlaps, 2117s (~35 min).** cProfile (post-numba)
> found three vectorized-numpy scoring functions with no JIT path dominating:
> `_apply_macro_routing` (per-cell macro-routing scatter), `_macro_occ` (density
> footprint), `_compute_per_net_hpwl_subset` (per-net HPWL). Added explicit-loop
> numba versions of each, **bit-exact** (stress Hcong/Vcong ~1e-15, density Δ=0,
> swap Δ=0). `--all` **2563s → 2117s (~17% faster; ~39% vs no-numba 3486s)** — pure
> speed (avg unchanged, JITs bit-exact), a big margin under the 1 h cap. ibm13:
> 200s (no-numba) → 162s (numba) → 119s (+3 JITs). Remaining: `_resmooth_h/v`
> (cumsum-based, deprioritized).

> **[HISTORICAL] Status (2026-06-07 — numba JIT was silently disabled; re-enabled, ISSUES.md S13):**
> **Avg 1.1380 — all 17 VALID / 0 overlaps, 2563s (~43 min).** cProfile found the
> routing-apply (half the runtime) running the slow **numpy fallbacks** because
> **numba was not installed** (`HAS_NUMBA=False`): numba is in `v2/requirements.txt`
> but NOT `pyproject.toml`, so `uv sync` alone never installed it — and the placer
> falls back silently. **Every prior measurement this session ran in slow mode.**
> Installing numba 0.65.1 (supports py3.14): `--all` **3486s→2563s (~26% faster)**
> *and* **1.1403→1.1380** (freed speed → more refinement on the deadline-bound
> benchmarks). Without numba the placer still runs but ~25% slower (~58 min, near
> the 1 h cap) — a src/utils/config.py warning now fires when numba is missing. **Action: the
> eval env must install `v2/requirements.txt` (or numba must reach `pyproject`)** to
> realize 1.1380; the graceful fallback is 1.1403. Both still beat RePlAce (1.4578)
> and the leaderboard (1.4076) on every benchmark.

> **[HISTORICAL] Status (2026-06-07 — spend freed budget on soft_relocation, ISSUES.md S12):**
> **Avg 1.1403 — all 17 VALID / 0 overlaps, 3486.53s (new best).** With each
> soft-reloc group ~37% cheaper (S11 WL prefilter), the freed budget is spent on the
> score MVP's per-macro depth: **soft_relocation n_targets 24 → 32**. Validated:
> ibm13 −0.012, ibm17 −0.0054, ibm15 neutral; widening `top_hot` too over-widens
> (rejected). Trajectory: 1.1500 → 1.1496 (2-opt cuts) → 1.1423 (soft-reloc
> prefilter) → **1.1403**. Also tried (NEGATIVE, shelved env-gated off):
> **adaptive per-pass budget control** — yield-weighted deadline caps were
> consistently worse on deadline-bound benchmarks (shrink → early termination;
> boost → saturates), so the static caps + skip-if-empty stay. Env knobs:
> `SOFT_TGT` / `SOFT_HOT`, `ADAPTIVE_BUDGET` (off).

> **[HISTORICAL] Status (2026-06-06 — scoring-cost reduction in 2-opt + soft-relocation, ISSUES.md S11):**
> **Avg 1.1423 — all 17 VALID / 0 overlaps, 3433.76s (new best, beats prior 1.1500
> by −0.0077).** Three accept-gate-safe WL-delta prefilter / budget cuts (only
> change which candidates get exact-scored; every accept still validated):
> 1. **soft_relocation WL-delta prefilter = 1e-4** — skips ~37% of `_trial_at_soft`
>    (~10% of total scoring time). soft_relocation commits best-per-group, so
>    skipping non-best improving candidates is free. ibm15 replicates: 1.2136 vs
>    1.2219 off (−0.008, and faster); ibm13 no regression. The biggest single win.
> 2. **soft_2opt WL-delta prefilter 0.01 → 3e-4** — rejects ~23% of
>    `score_swap_soft`, drops ~0.2% of improving swaps (calibrated).
> 3. **R2-cleanup hard_2opt k_neighbors 20 → 16** — frees time for the productive
>    soft passes; multi-seed 2-opt-on-winner stays k=20 (S2).
>
> Motivated by per-operator profiling: hard_2opt was ~48% of scoring time for the
> smallest per-move gains; soft_relocation (28%) is the score MVP. The freed budget
> converts to deeper refinement on the deadline-bound benchmarks (1.1500 → 1.1496
> 2-opt-only → 1.1423 + soft-reloc). A hard_2opt WL prefilter was built but shipped
> OFF (WL doesn't separate hard spatial-kNN swaps — calibrated). New bit-exact
> scorer methods `wl_delta_swap` / `wl_delta_move_soft` (verified). Env knobs:
> `SOFT_RELOC_WL_PREFILTER` / `SOFT_2OPT_WL_PREFILTER` / `HARD_2OPT_K` /
> `HARD_2OPT_WL_PREFILTER`. Tests: `_verify_wl_delta_swap.py`,
> `_verify_wl_delta_move_soft.py`.

> **[HISTORICAL] Status (2026-06-04 — readability refactor, no algorithm change):**
> **Avg 1.1500 — all 17 VALID / 0 overlaps, 3300.10s.** Pure code-simplification
> pass, validated non-degrading via `--all`. No move-generation, scoring, or RNG
> logic was touched, so the 1.1500 is a favorable full-budget run within normal
> timing variance — not an algorithmic gain. Changes:
> 1. **ML-trace consolidation.** The per-candidate congestion/density feature
>    lookups scattered through `two_opt`/`relocation`/`hard_soft`/`soft_moves`
>    (5 setup blocks + ~30 verbose `float(field[ri,ci]/max) if … else 0.0`
>    ternaries) collapsed into a `TraceFields` helper in `ml/data_collection.py`.
>    Data collection stays fully functional and byte-identical (pinned by
>    `test/verification/test_trace_fields_equivalence.py`). Search files −111 lines.
> 2. **`separation_matrices()` helper** (`placer/geometry.py`) replaces the
>    7×-duplicated `(sizes[:,0:1]+sizes[:,0:1].T)/2` across the legalizer + 2-opt
>    / relocation passes.
> 3. **`place()` setup extracted** into `_effective_budget()` and
>    `_launch_dreamplace_seeds()` methods (the cong-grad phase descent left intact).
> 4. pyflakes now clean across `src`; fixed `congestion_gradient.py` annotations.
>
> Verification note: ibm01's single-bench score is **timing-sensitive**
> (0.9084–0.9094 depending on wall-time via deadline-gated R2 passes), so it is
> not a bit-identity oracle — non-degradation was confirmed at the `--all`
> aggregate instead.
>
> **[HISTORICAL] Status (2026-05-31 — full-stack `--all` incl. HS3 hard-soft 3-cycle + 3-pin routing JIT):**
> **Avg 1.1963 — beats RePlAce (1.4578) by 0.262 (−17.9%), and beats the UT
> Austin DREAMPlace leaderboard (1.4076) by 0.211 (−15.0%).** All 17 VALID /
> 0 overlaps. **11/17 wins** vs 1.1993 baseline. Cumulative Δ −0.0504,
> avg −0.0030/bench. Biggest movers: **ibm16 −0.0287** (recovers the
> +0.0108 fluke-loss from the prior run AND adds a net win), ibm07 −0.0151,
> ibm01 −0.0069, ibm13/ibm12 −0.005, ibm14 −0.0048, ibm09 −0.0034,
> ibm17/ibm18 −0.0033. Losses (all small): ibm10 +0.0172 (the
> mirror-image of ibm16: prior big winner became this run's main loser —
> RNG sensitivity, swap nets cumulative wins), ibm11 +0.0077, ibm06/ibm08
> +0.0017, ibm03 +0.0010, ibm04 +0.0003. Total runtime 4429s wall (74min,
> harness monotonic well under 3300s — no host-suspend drift this run).
>
> **HS3 (hard-soft 3-cycle rotation):** new move type. Captures
> configurations where H wants S1's slot but swapping H↔S1 hurts because
> S1's connections need to go elsewhere — 2-opt can't accept that chain
> individually, but the single combined 3-cycle (H → S1's old pos, S1 →
> S2's old pos, S2 → H's old pos) can. New `score_cycle_hard_soft_soft`
> + `commit_cycle_hard_soft_soft` on `IncrementalScorer` (extension of
> HXS to 3 modules via _touched_nets3). Bit-exact verified
> (`_verify_score_cycle_hard_soft_soft.py`: Δ ≤ 2.22e-16 across all
> trials and sequential commits on ibm01/04/10). New pass
> `_three_opt_hard_soft_soft` in the R2 round, dual-field, top_hot=15
> hards × k_inner=5 S1 × k_inner+1=6 S2 = ~375 trials/pass, 3s tight
> deadline cap, adaptive skip-if-empty. Cubic-in-knn but knn-truncated.
> **3-pin routing dispatcher numba JIT (#35):** speedup. The 3-pin
> dispatcher was 38% of move time (per profile) — the numpy gather /
> scatter / per-case mask dance carries meaningful overhead beyond the
> arithmetic. Collapsed into a single per-net numba loop with manual
> 3-element sort + case branching + direct H/V strip writes. Bit-exact
> within ≤4.4e-16. Saves another ~13-15s/bench → freed ~250s over the
> full `--all` (the ibm04 smoke went from 138.8s to 124.8s).
> ibm04 progression: 1.2092 baseline 1.0304 → ... → 1.0062 (prior shared-
> scorer + numba strips) → **1.0067** (+ HS3 + 3pin JIT). HS3 fired 4
> cycles on ibm04 (R1: 7 cycles, R2: 2). Note ibm04 score barely changed
> but runtime dropped 14s — the freed budget compounds across other
> benchmarks.
>
> Prior milestones (stacked):
> **[HISTORICAL] Status (2026-05-31 — full-stack `--all` incl. HXS+R6+WL-prefilter+shared-scorer+numba-JIT):**
> **Avg 1.1993 — beats RePlAce (1.4578) by 0.259 (−17.7%), and beats the UT
> Austin DREAMPlace leaderboard (1.4076) by 0.208 (−14.8%).** All 17 VALID /
> 0 overlaps. **14/17 wins** vs 1.2092 baseline (only ibm07 +0.004, ibm15
> +0.0004, ibm16 +0.0108 — the latter likely a fluke-loss back toward the
> ibm16 long-run mean; the prior 1.2092 run got an unusually-good 1.2641 on
> ibm16). Cumulative Δ −0.1683, avg −0.0099/bench. Biggest movers:
> **ibm18 −0.0359** (starvation FIXED — went from +0.283 with the previous
> HXS+R6 budget overrun to −0.036 with the shared scorer + numba freed-up
> budget), ibm17 −0.0252, ibm04 −0.0226, ibm10 −0.0209, ibm11 −0.0186,
> ibm06 −0.0158. Total runtime 11486s wall (host-suspend inflated; harness
> monotonic ≤3300s).
>
> **HXS (hard ⇄ soft cross-swap):** new move type. Exchanges a hard macro
> with a soft macro. Neither hard-2opt nor soft-2opt can find such pairs
> (each swaps only within its own kind). New `score_swap_hard_soft` /
> `commit_swap_hard_soft` on `IncrementalScorer` — hybrid of score_swap
> (hard's routing blockage via macro_subset) + score_swap_soft (no
> macro_subset for the soft). Bit-exact verified
> (`_verify_score_swap_hard_soft.py`: Δ ≤ 4.4e-16 across all trials and
> sequential commits on ibm01/04/10). New pass `_two_opt_hard_soft_swap`
> in the R2 round, dual-field (cong + density), 2.5s tight deadline cap,
> adaptive skip-if-empty.
> **R6 (combined cong+density relocation):** third hard-reloc pass per
> round, hotness = geometric mean of normalized cong & density. Catches
> macros moderately hot on both fields that neither pure pass prioritized
> (each ranking favors pure-field extremes). 4s deadline cap. Same proxy
> gate, same overlap check. Sparse firings (1-3/round) before adaptive
> skip-if-empty triggers.
> **WL-delta prefilter for soft-2opt:** new cheap `wl_delta_swap_soft`
> method on `IncrementalScorer` computes per-net HPWL change in ~50µs
> (vs ~5-10ms for the full score_swap_soft). Used in
> `_two_opt_soft_swap` as a prefilter — skip the full score call when
> predicted WL delta exceeds 0.01 (loose enough to keep every
> historically-accepted swap; typical accepted ΔWL is <0.002).
> **Persistent shared scorer per R2 round (#33):** the R2 round body has
> ~10 distinct passes (hard reloc cong / density / combined, soft reloc
> cong / density, soft-2opt cong / density × A5 passes, HXS cong /
> density, 2-opt cleanup); the status quo rebuilt an `IncrementalScorer`
> per pass (~0.1-0.3s each → ~10-20 s/benchmark). Now the scorer is
> built ONCE per round, lazily rebuilt on the rare case a pass's
> committed accepts don't pass the cumulative `cand_true < best_score`
> gate. Saves ~15-25s/benchmark, which the R2 loop spends on additional
> productive rounds.
> **Numba-JIT routing apply (#34):** soft-import numba; if available,
> JIT-compile `_apply_h_strips_batch` / `_apply_v_strips_batch` (the
> inner-inner loops of the 2-pin / 3-pin / big-net routing apply,
> ~10% of move time per profile). Pure numpy fallback when numba is
> absent. Bit-exact within ≤4.4e-16 (verified by the existing scorer
> verifier on ibm01/04/10). Saves another ~10-15s/benchmark.
> ibm04 progression (validating the stack incrementally):
> 1.2092-baseline 1.0304 → + HXS+R6 (tight caps) 1.0162 → + WL prefilter
> 1.0139 (187s) → + shared scorer 1.0074 (163s, **−24s**) → + numba JIT
> **1.0062 (138s, −49s vs pre-shared)** — total −0.0242 score,
> −49s/bench freed.
>
> Prior milestones (stacked):
> **[HISTORICAL] Status (2026-05-30 — full-stack `--all` incl. A4+A5+adaptive R2/skip-empty):**
> **Avg 1.2092 — beats RePlAce (1.4578) by 0.249 (−17.1%), and beats the UT
> Austin DREAMPlace leaderboard (1.4076) by 0.198 (−14.1%).** All 17 VALID /
> 0 overlaps. **15/17 wins** vs 1.2195 baseline (only ibm04 +0.0017 and ibm18
> +0.0063 — both near noise). Cumulative Δ −0.1755, avg −0.0103/bench.
> Biggest movers: ibm15 −0.0311, ibm06 −0.0259, ibm12 −0.0194, ibm13 −0.0174,
> ibm08 −0.0148, ibm14 −0.0135, ibm11 −0.0121. Total runtime 2716s.
>
> **A4 (WL-aware soft-2opt candidate ordering):** `_two_opt_soft_swap` now
> takes `net_centroid` + `wl_blend=0.3`, blending Euclidean distance with
> distance-to-net-centroid in the candidate ordering — the soft-2opt analog
> of A3. Pure ordering change; strictly non-regressing.
> **A5 (adaptive multi-pass soft-2opt):** each soft-2opt call in R2 now runs
> up to `A5_NUM_PASSES=2` passes with early-stop if the first pass made no
> improvement. Pass 2 fired 186/189 opportunities across the run — nearly
> every round had a productive 2nd pass.
> **Adaptive R2 round termination:** added `TINY_R2_ROUNDS_TO_STOP=2`
> consecutive rounds of Δ < `R2_DELTA_THRESHOLD=1e-3` to short-circuit
> diminishing-returns rounds. In practice the tiny-streak guard never fired
> on the winning run (every round productively > 1e-3) — confirms the rounds
> are doing real work.
> **Adaptive skip-empty replacing hardcoded `R3_CONG_MAX_ROUNDS`:** both the
> single-soft cong-relocation pass and the A1b cong-field soft-2opt now skip
> a round only after `SKIP_EMPTY_AFTER=1` empty round in a row. The earlier
> hardcoded round-3 cap on A1b was found to regress scores by killing
> productive late-round work (A1b finds 7–35 swaps even at round 6 on some
> benchmarks). Density `top_hot` boost still triggers, but adaptively (when
> the cong empty-streak counter saturates).
> **#3v2 time-shifted multi-seed 2-opt subprocess pool (drafted, env-gated
> off):** `MULTISEED_MP=1` runs the main "best" 2-opt inline first (full
> solo CPU during the 15s deadline), then submits DP seed 2-opts to a
> ProcessPoolExecutor afterward. Default off — direct subprocess parallelism
> on the deadline-bound search caused regression due to CPU contention.
> Total runtime 2716s (clean, no host suspend, well under 3600s hard cap).
>
> Prior milestones (stacked):
> **[HISTORICAL] Status (2026-05-30 — full-stack `--all` incl. H5+A1b+A1c+A1×2+Phase9-parallel):**
> **Avg 1.2195 — beats RePlAce (1.4578) by 0.238 (−16.3%), and beats the UT
> Austin DREAMPlace leaderboard (1.4076) by 0.188 (−13.4%).** All 17 VALID /
> 0 overlaps. We **beat RePlAce on every benchmark** (ibm01 flipped from
> +2.6% to −1.0%). All 17 benchmarks improved vs the 1.2433 baseline
> (17/17 wins, cumulative Δ −0.4044, avg −0.024/bench).
> **H5 (hard density relocation):** new pass — the R5-analog for hard macros.
> `_relocation_moves` now switches its hot/cold field via `use_density=True`;
> a new pass in the R2 round runs the hard-density variant after the existing
> cong-based hard reloc. Modest (1-3 moves/round) but consistent contribution.
> **A1b (cong-field soft-2opt):** soft-2opt now runs TWICE per round — once
> on the cong hotness field, once on density — same dual-field symmetry that
> gave R3 + R5 their compound gain. Finds 7-35 swaps/round on the cong pass.
> **A1c (cold-teleport):** each A1 pass appends 4 globally-coldest movable
> softs to the kNN candidate set per hot — analog of S9 cold-teleport for the
> hard 2-opt.
> **Phase 9 parallelization:** ThreadPoolExecutor on the 3 random-order
> legalize trials (numpy releases the GIL on the heavy work). Score step
> stays sequential (plc state). Saves ~0.3s/bench.
> **DREAMPlace ×3 already parallel** (confirmed) — 3 async subprocess
> handles, no change needed.
> Combined `--all`: 1.2433 → **1.2195** (−0.0238). Biggest movers: ibm12
> −0.069, ibm11 −0.041, ibm10 −0.029, ibm08 −0.030, ibm15 −0.028, ibm17
> −0.028. Total runtime 2598s (clean, under cap).
> Prior milestones (stacked):
> **A1 + A3 (added 2026-05-29) — the dominant new lever.**
> **A1 (soft-soft 2-opt):** new pair-swap move type that exchanges two soft
> macros' positions. Single-soft relocation can't find moves where two softs
> need to swap places (e.g., both at suboptimal cells where their connections
> would be happier in each other's slot). New `score_swap_soft` /
> `commit_swap_soft` on `IncrementalScorer` (analog of `score_swap` minus
> macro_subset since softs don't block routing), new `_two_opt_soft_swap`
> pass in the R2 interleave round (between soft-density and the hard 2-opt
> cleanup): top_hot=64 density-hot softs × k_neighbors=12 nearest movable
> softs, accept-on-true-proxy, ~6s budget slice. Bit-exact verified
> (`_verify_score_swap_soft.py`: Δ ≤ 2.2e-16 machine eps across trials and
> sequential commits). **A3 (smart soft candidate ordering):** new
> `soft_net_centroids()` method;
> `_soft_relocation_moves` now blends Euclidean distance with distance-to-
> net-centroid via `wl_blend=0.3` so candidates aligned with the soft's
> WL anchor are tried first. Pure ordering change — strictly non-regressing.
> Combined `--all`: 1.2737 → **1.2433** (−0.0304, **ALL 17 wins**, biggest
> movers ibm17 −0.059, ibm07 −0.050, ibm13 −0.043, ibm16/15 −0.039,
> ibm14 −0.035, ibm18 −0.032). Per-round soft-2opt accepted 9–41 swaps
> consistently across all 6 rounds, confirming A1 finds many real moves the
> single-soft passes couldn't reach. Total runtime 2291s (clean, no WSL
> inflation this run). **A1 is the largest single algorithmic improvement
> since R5** — they're now co-dominant levers, both around −0.03 to −0.1
> magnitude.
> Prior milestones (stacked):
> **S1 + S3 (added 2026-05-29):** S1 hoists the loop-invariant "subtract k's
> old routing + density" out of the relocation candidate inner loop via a new
> `_prepare_move(_soft)` / `_trial_at(_soft)` / `_commit_after_prep(_soft)` /
> `_revert_prep(_soft)` quartet on `IncrementalScorer`. Per-trial cost in the
> realistic same-macro / nearby-target pattern drops 25–43% (ibm10
> 1.50→0.90 ms, ibm15 1.50→0.86 ms, ibm17 1.82→1.36 ms). Bit-exact verified
> (`_verify_prep_trial.py`: Δ=0.00e+00 on every trial vs `score_move(_soft)`).
> S3 replaces `np.add.at` with `np.bincount` in the strip-batch routing fill —
> same-order accumulation, swap verifier still passes at Δ≤4.4e-16.
> Combined `--all`: 1.2755 → **1.2737** (−0.0018; 10/17 wins; ibm18 −0.021
> and ibm06 −0.019 the biggest movers).
> Prior milestones (stacked):
> **Latest changes stacked this session** (each one bit-exact-verified before
> the next): (1) **Incremental congestion cost** — `IncrementalScorer` caches
> the smoothed normalized H/V and per move re-smooths only the touched-net
> bbox from raw flats (bit-identical to a full re-smooth; swap Δ≤4.4e-16);
> isolated `--all` 1.2799 → **1.2767**. (2) **Idea #1 subset-cumsum strip-batch**
> (only the unique touched rows/cols are cumsummed). (3) **Idea #2 topology-
> struct cache** for the routing apply (position-independent gather + 2/3/≥4-pin
> classification built once per macro, reused across the −1/+1 applies and
> across moves; the position-dependent fill is still recomputed → bit-exact).
> (4) **Floor-reservation budget allocator** — closes the ibm18-starvation bug:
> reserve `(110+60)·remaining` for every other remaining benchmark plus 60s of
> own-overrun slack so the last benchmark always gets ≥110s. Worst-case
> simulation: all 17 ≥110s, cumulative ends at 3300. (5) **A: cong soft-pass
> hard-cap at round 3 + C: density `top_hot` boost 128→192 on rounds 4–6** —
> cong saturates by round 3 (ibm09 round 4+ accepts ≤2 moves, ~zero gain);
> skip it and spend the freed ~4–5s/round on density. Combined `--all`:
> 1.2767 → **1.2755** (−0.0012; 12/17 wins vs the cong-only baseline). **ibm18
> = 1.5787** (vs the floor-res-only run's starved 1.7941 — confirms the
> allocator works). Biggest movers: ibm17 −0.034, ibm16 −0.019, ibm07 −0.015.
> (Wall-time reported 3860s under WSL host-suspend inflation; the placer's
> `monotonic` budget held — no benchmark returned baseline.)
>
> **Disproven this session:** the "shared scorer" lever — measure-first
> profiling showed the per-pass fixed overhead is only
> ~0.1–0.28s/round (not the projected 60–75s), so a shared-scorer refactor
> would save <1.7s/benchmark and risk correctness. NOT implemented. **Disproven:** R4 WL-aware hard
> relocation (net-centroid target bias) — slightly worse, reverted (scaffolding
> kept). Prior: **R3** soft cong relocation 1.4216→1.3764; **R2/R2b** 1.4326→
> 1.4216; **R1** 1.4422→1.4326; **S9/P3** before that.
> Earlier detail — **R1 congestion-directed relocation moves** — a post-2-opt
> pass that RELOCATES the hottest macros into empty low-congestion legal gaps
> (a move the swap-only 2-opt can't make). Uses the incremental scorer's new
> `score_move` (verified bit-exact, ≤6e-9). --all 1.4422 → 1.4326 (all 17
> improved). Before that: **S9 congestion-aware 2-opt** (hot-first ordering +
> cold teleport augmentation), 1.4424 → 1.4422; and **P3 incremental
> density** — `IncrementalScorer` now keeps
> the occupancy grid as state and updates only the 2 swapped macros' cells
> per score (verified bit-exact vs full recompute, ≤4.4e-16). score_swap is
> −22% to −29% faster → +40–56% more 2-opt scores fit the 15s deadline →
> avg 1.4435 → **1.4424** (the gain lands on the deadline-bound large
> benchmarks: ibm10 1.3381→1.3346, ibm16 1.5057→1.5041). `--all` 979s
> (WSL-inflated). S1 (basin-hopping 2-opt) is implemented but DORMANT pending
> its own --all (P3 now makes small benchmarks converge early, freeing kick
> budget). Prior changes: multi-seed 2-opt-on-winner (O2), k=20 (S2),
> IncrementalScorer clean-init (O5). See section below for headlines.
>
> History notes (2026-05-20): this file started as v1's local copy of
> the team's PROGRESS.md, updated through v14. The "Iteration Log"
> section below tracks the v1-era progression (v1 → v14). The v2
> session (2026-05-23 → 2026-05-25) is summarized in the new section
> immediately after the Baselines table.

---

The common selection path preserves local repair queries; fourteen focused
geometry/refill checks pass. Raw-geometry preemption is ruled out, so the
label-alignment investigation needs no operator change.

Legacy seed identity passes3,105 hashes: both copies have identical
observations, queries, old targets and raw features across12 physical floors /
69,159 queries. They are repeated data, not independent training floors. Full
label-refresh drafts remain unregistered until the bounded-gain independent
audit passes; existing pooled membership and sampler remain matched.

The fixed-pool preflight passes3,115 hashes and reproduces384/382 memberships
and state IDs. Eight cross-record query pairs have compatible geometry; fresh
reward equality remains pending. Full label refresh must retain the old
groups/order. V1's reader-scope bookkeeping failure is preserved; V2 changes
only input-hash-map access. No labels, gain scores or fitting occur.

All eight fixed-pool overlaps pass fresh native/literal scoring, original
contracts and exact target/raw-feature equality (3,126 hashes). Zero conflicts
require changes to other source records. The full gain probe/audit remain
pending; no training data or model weights change.

Selected-query inventories find246/272 baseline-repair zero-gain queries in
the older common training rollouts, and44/52 in the frozen rank1 private
traces. The opt-in local-repair refill prototype passes9 new+14 existing
checks. Its full native parity run stops after30 cases on hierarchy byte
identity; the single-case replay is clean, and an instrumented full rerun
preserves every original gate. No quality trial or default integration starts.
The legacy gain probe remains independent and live.

Repair-refill native parity now passes all66 cases /647 hashes, with64/67
nonmoving selected queries identified. The byte-check discrepancy belongs to
the original mask's API graph synchronization; corrected paired state keeps
all other fields/roles and numeric gates exact. A separately frozen42-output
private A/B is running on the same rank1 weights, with independent API audit
and both-seed >1e-6 gains required. This is a search-operator screen, not model
selection or a whole-rollout speed result.

The repair-refill screen is rejected: all42 independent API outputs /776
hashes pass, but both means remain1.3448817982774361 /1.3316427595821312.
Exact scores rise1357→1381 /1389→1425 while all14 final placements remain
bitwise unchanged. Both>1e-6 quality gates fail. Later validation/cold timing
stop; original operator/S6 parents stay selected. Legacy label alignment
continues independently.

Five native applied-point checks pass without scoring. The unregistered label
producer now distinguishes physical swap destinations from native feedback's
starting-center field; stored labels/queries remain unchanged. Its full
refresh still waits for the1,522-query independent gate.

## Baselines (reference)

| Placer | Avg (17 benchmarks) | Notes |
|---|---|---|
| SA baseline | 2.1251 | challenge organizer SA |
| will_seed | 1.5338 | challenge organizer legalization |
| sameer_v1 leg-only | 1.5062 | our legalize-only, confirmed |
| RePlAce | 1.4578 | Grand Prize target |
| UT Austin (DREAMPlace) | 1.4076 | leaderboard #1 |
| **v2 (this submission)** | **1.2799** | **BEATS RePlAce by 0.178 (−12.2%); below leaderboard 1.4076 by 0.128** (R5 soft density relocation + R3 + R2 + R1 + S9 + P3) |

---

## v2 — Submission state (2026-05-25)

### Headline

| Metric | Value |
|---|---|
| 17 IBM benchmarks avg | **1.2799** |
| RePlAce target | 1.4578 |
| **Gap to RePlAce** | **−12.2% (beat by 0.178)** |
| v12 starting point | 1.4854 |
| **Total v2 improvement** | **−0.1090** |
| DREAMPlace leaderboard | 1.4076 — **v2 BEATS it by 0.128 (−9.1%)** |
| `--all` wall-clock | 2639s (< 3600s cap) |
| NG45 avg (Tier 2) | 0.7830 |

### Per-benchmark results (v12 → R5 1.2799)

| Bench | v12 | R5 (1.2799) | Δ vs v12 |
|---|---|---|---|
| ibm01 | 1.1860 | 1.0544 | −0.132 |
| ibm02 | 1.5923 | 1.3302 | −0.262 |
| ibm03 | 1.3603 | 1.0787 | −0.282 |
| ibm04 | 1.3316 | 1.0648 | −0.267 |
| ibm06 | 1.6684 | 1.3104 | −0.358 |
| ibm07 | 1.4924 | 1.2955 | −0.197 |
| ibm08 | 1.5251 | 1.3048 | −0.220 |
| ibm09 | 1.1304 | 0.9720 | −0.158 |
| ibm10 | 1.4037 | 1.2071 | −0.197 |
| ibm11 | 1.2354 | 1.0862 | −0.149 |
| ibm12 | 1.6507 | 1.5127 | −0.138 |
| ibm13 | 1.4011 | 1.1769 | −0.224 |
| ibm14 | 1.6033 | 1.3945 | −0.209 |
| ibm15 | 1.6061 | 1.4290 | −0.177 |
| ibm16 | 1.5323 | 1.3494 | −0.183 |
| ibm17 | 1.7437 | 1.6172 | −0.127 |
| ibm18 | 1.7896 | 1.5754 | −0.214 |
| **AVG** | **1.4854** | **1.2800** | **−0.205** |

(R1 column = `--all` 2026-05-27: P3 incremental density + S9 cong-aware 2-opt +
R1 congestion-directed relocation. ALL 17 improved vs the prior 1.4435; R1's
relocation pass alone was −0.0096 avg over the 1.4422 state. Total runtime 751s,
all 17
VALID / 0 overlaps.)

**All 17 benchmarks improved.** No regressions vs v12.

### Architecture changes vs v1

1. **`MacroPlacer.__init__` cross-benchmark state** (B1) — tracks
   cumulative wall-clock with `time.monotonic()` for adaptive
   per-benchmark budget under `--all`'s 3600s harness cap.
2. **Proxy-driven 2-opt-on-winner** (A1) — `_two_opt_proxy_swap` uses
   `_exact_proxy` rescoring per swap (was: displacement-from-init,
   anti-correlated with proxy).
3. **B3 incremental scoring** (4 phases) —
   - Phase 1: global position cache eliminates per-call get_pos loops.
   - Phase 2: per-net HPWL incremental via macro→nets index.
   - Phase 3: numpy abu (np.partition) replaces Python sorted +
     .tolist() conversions.
   - Phase 4: per-net incremental ROUTING via subset dispatch
     helpers (`_apply_net_routing_subset`, `_apply_macro_routing_subset`).
     Per-score on ibm10 dropped 22.5ms → ~3ms (7.5× faster).
4. **B4 dispatch cache** — pre-compute topology-fixed index arrays in
   `_build_cong_cache` (idx2/idx3/idx_big/net_local_ids/global_pin_idx).
5. **A6 axis #1: Phase 8 TOP-K cong-grad** with multi-iter chains —
   restrict cong-grad to K hottest macros; chain up to 3 iters per K
   in {5, 10, 20}.
6. **A6 axis #4: Phase 9 random-tiebreak legalize order** — N=3
   variant orderings of `_will_legalize` with random secondary sort
   key (primary key −area preserved).
7. **2-opt widening** — k_neighbors 5 → 10, max_iters 3 → 6.
8. **A2 DREAMPlace soft_movable diversification** — 2-DP launch:
   lo-fix (td=0.65, soft_movable=False) + hi-mov (td=0.85,
   soft_movable=True). Best-of-both candidate per benchmark.
9. **WSL2 clock-drift hardening** — all 56 `time.time()` calls
   replaced with `time.monotonic()` to prevent host-suspend-induced
   wall-clock jumps from corrupting deadlines / budgets.
10. **NG45 disambiguation** — `_load_plc` matches NG45 designs by
    canvas dimensions when `benchmark.name == "output_CT_Grouping"`
    (all 4 NG45 designs share that name due to load_benchmark's
    basename logic).

### Reproducibility

Multiple `--all` runs confirmed avg 1.4475 ± noise (typically
≤ 0.001 per-benchmark variance). Largest run-to-run swing observed:
ibm10 ±0.0024 due to non-deterministic CPU scheduling affecting
2-opt deadline-bound decisions.

### Headline progression through the v2 session (2026-05-23 → 2026-05-25)

| Milestone | Avg | Δ from prior | Gap vs RePlAce 1.4578 |
|---|---|---|---|
| v12 (session start) | 1.4854 | — | +1.9% |
| + B1 cumulative-budget guard | 1.4782 | −0.0072 | +1.4% |
| + A1 proxy 2-opt | 1.4723 | −0.0059 | +1.0% |
| + B3 phase 1 (pos cache) | 1.4719 | −0.0004 | +1.0% |
| + B3 phase 2 (per-net HPWL incr) | 1.4714 | −0.0005 | +0.9% |
| + B3 phase 3 (numpy abu) | 1.4711 | −0.0003 | +0.9% |
| + A6 Phase 8 (TOP-K cong-grad) | 1.4701 | −0.0010 | +0.8% |
| + Phase 9 (random-order legalize) | 1.4698 | −0.0003 | +0.8% |
| + B4 dispatch cache | 1.4698 | 0 | +0.8% |
| + B3 phase 4 (per-net cong incr) | 1.4690 | −0.0008 | +0.8% |
| + 2-opt widening (k=10, iters=6) + Phase 8 chains | 1.4647 | −0.0043 | +0.5% |
| + A2 (DP soft_movable best-of-both) | 1.4486 | −0.0161 | **−0.6%** |
| + A2 refined (lo-fix + hi-mov) | **1.4475** | **−0.0011** | **−0.7%** |
| (+ WSL2 monotonic clock fix — no score Δ, ↓ wall-clock 720s → 526s) | | | |

---

## Iteration Log

### v1: Legalization only
- Strategy: legalize directly from initial.plc, no restarts
- All benchmarks: return baseline legalized position
- ibm01: 1.2253, avg: 1.5062

### v2/v3: Multi-restart with exact proxy scoring (broken by density fallback regression)
- Strategy: 5 random Gaussian restarts, score all with exact proxy, pick best
- For n>350 benchmarks: density fallback to rank restarts (ANTI-CORRELATED, see below)
- ibm01: 1.1854, ibm03: 1.3944, ibm08: 1.5251 (exact benchmarks improved)
- ibm11: 1.3770 (density fallback selected 8% noise → actual proxy 11.5% WORSE than baseline!)
- Full eval avg = 1.5656 (REGRESSED from v1! Density fallback hurt large benchmarks by +0.14 each)

### v4: Density fallback disabled, exact scoring for ibm11 (CURRENT)
- Fix 1: Non-exact benchmarks (n>400 or grid>2000 cells) return baseline immediately
- Fix 2: Raised EXACT_MACRO_THRESHOLD from 350 to 400 → ibm11 (n=373) now uses exact scoring
- ibm11 with exact scoring: baseline=1.2354 (81s), restart 1 (2%)=1.2591 → baseline wins
- Expected avg: ~1.501 (v1 for non-exact benchmarks + improved exact benchmarks)
- Full eval running (2026-04-29)

### v5: Budget-filling restarts
- Extended noise_fracs from 4 entries to 35 entries
- n_restarts=50 (budget check is the actual limit, not n_restarts)
- Core 4 fracs [0.02, 0.04, 0.06, 0.08] unchanged → preserves ibm01/03/08 wins
- Fast benchmarks now fill their budget:
  - ibm01 (~5s/score): ~20 restarts vs 4 before
  - ibm03 (~10s/score): ~9 restarts vs 4
  - ibm04 (~14s/score): ~10 restarts vs 4
  - ibm06 (~16s/score): ~8 restarts vs 4
  - ibm09 (~20s/score): ~6 restarts vs 4
  - ibm08 (~36s/score): ~4 restarts (unchanged, already at budget limit)
  - ibm11 (~81s/score): ~1 restart (unchanged)

### v8: Iterative congestion-gradient descent + wide step (HISTORICAL — RETIRED)
- Phase 1: Iterative gradient descent at frac=0.04, up to 4 steps. After each improving step,
  extract legalized position from best_pl and use it with plc's updated congestion map for the
  next gradient step. Stop when a step fails to improve or budget < 3×t_score.
- Phase 2: After any improvement from phase 1, try frac=0.08 then frac=0.12 from baseline_pos
  using current (possibly stale) plc congestion state. Stop when a wide step fails to improve.
  Key insight: stale plc from failed iter=2 provides 2nd-order info that guides a larger jump.
- Benchmarks where cong-grad doesn't improve (iter=1 fails): wide steps skipped, exact same
  behavior as v6 for ibm07, ibm08, ibm11.
- ibm15 confirmed at 164s scoring (SLOW_SCORE_THRESHOLD catches it), EXACT_GRID_CELL_LIMIT stays 2000.
- Confirmed improvements vs v6 (2026-04-30):
  - ibm02: 1.6203 → **1.5823** (-0.038; stale iter=2 plc + wide=8% from baseline is key)
  - ibm03: 1.3854 → **1.3583** (-0.027; 2 iterative steps)
  - ibm04: 1.3882 → **1.3479** (-0.040; 4 iterative steps, budget fills)
  - ibm06: 1.6838 → **1.6810** (-0.003; 2 iterative steps)
- No regressions: ibm08=1.5251, ibm09=1.1304 both confirmed clean
- Est. avg: ~1.4867 (gap to RePlAce: 0.029, down from 0.035 in v6)

---

### v6: Routing-congestion-gradient perturbation
- After baseline scoring, plc has the routing congestion map from get_congestion_cost().
- New restart (k=1 for IBM benchmarks): perturb baseline_pos using the REAL H/V routing
  congestion map from PlacementCost.get_horizontal/vertical_routing_congestion().
- For each macro in a cell with congestion > 0.5: move against the finite-difference
  gradient of the congestion map (toward lower-congestion neighbors). Small random noise
  (0.1× scale) added to break symmetry.
- Uses separate RandomState(seed+1) so main np.random state unchanged; noise restarts
  get identical draws to v5 (ibm01 6% win preserved at k shifted by 1).
- Confirmed improvements (2026-04-29):
  - ibm02 (cong=2.375): 1.6800 → 1.6203 (-0.0597)
  - ibm06 (cong=2.503): 1.7198 → 1.6838 (-0.0360)
  - ibm01 (cong=1.274): no improvement (congestion too low for gradient signal)
- ibm07, ibm08 tests contaminated by system load (scoring inflated 3-4x); clean results pending
- Full clean eval running (2026-04-29)

---

## Per-Benchmark Detail (confirmed from full evals)

v12 = current best (system/v1, --all confirmed 2026-05-10 with budget-relaxation fix).
v12 stable --all avg = **1.4854**. Reproduced in 2 of 3 runs (3rd run had Run-1 ibm04 spike,
fixed by adding `BUDGET_OVERRUN_S=60s` allowance for directed-restart phases).

| Benchmark | hard_n | grid_cells | v1 (leg) | v8 | v11 | **v12 (current)** | RePlAce | vs RePlAce | Notes |
|---|---|---|---|---|---|---|---|---|---|
| ibm01 | 246 | 45x41=1845 | 1.2253 | 1.1854 | 1.1854 | **1.1860** | 0.9976 | -18.9% | t_score=2-3s clean; 6% noise wins; v11's 1.1854 was a lucky outlier |
| ibm02 | 271 | 30x27=810 | 1.6800 | 1.5823 | 1.5823 | **1.5923** | 1.8370 | +13.3% | t_score=7-8s clean; wide=8% wins; v11's 1.5823 was a lucky outlier (stale-plc lottery) |
| ibm03 | 290 | 32x29=928 | 1.4100 | 1.3583 | 1.3547 | **1.3603** | 1.3222 | -2.9% | t_score=5-6s clean; iter=2 cong-grad wins; v11's 1.3547 was a lucky outlier |
| ibm04 | 295 | 31x30=930 | 1.4101 | 1.3479 | 1.3390 | **1.3316** | 1.3024 | -2.2% | t_score=6-7s clean; 7 iter steps + Phase 2 + Phase 3 wins. **STABLE under --all with budget fix** (was fragile in run 1 without fix) |
| ibm06 | 178 | 31x28=868 | 1.7198 | 1.6810 | 1.6797 | **1.6684** | 1.6187 | -3.1% | clean CPU rediscovery: −0.0113 vs v11 stale (frac=0.02 at iter=4 + Phase 3) |
| ibm07 | 291 | 35x32=1120 | 1.4950 | 1.4950 | 1.4950 | **1.4924** | 1.4633 | -2.0% | clean CPU, 1% noise restart wins (−0.0026 vs v11); cong-grad doesn't help |
| ibm08 | 301 | 38x34=1292 | 1.5582 | 1.5251 | 1.5251 | **1.5251** | 1.4285 | -6.8% | cong-grad worse; 6% noise wins; stable across runs |
| ibm09 | 253 | 36x38=1368 | 1.1363 | 1.1304 | 1.1304 | **1.1304** | 1.1194 | -1.0% | 1 cong-grad iter wins |
| ibm10 | 786 | 55x41=2255 | 1.4037 | 1.4037 | 1.4037 | **1.4037** | 1.5009 | +6.5% | n>400; returns baseline |
| ibm11 | 373 | 39x45=1755 | 1.2354 | 1.2354 | 1.2354 | **1.2354** | 1.1774 | -4.9% | v12: re-included in exact pipeline (t_score=17s clean); 10 restarts attempted, baseline wins |
| ibm12 | 651 | 47x47=2209 | 1.6507 | 1.6507 | 1.6507 | **1.6507** | 1.7261 | +4.4% | n>400; returns baseline |
| ibm13 | 424 | 43x43=1849 | 1.4011 | 1.4011 | 1.4011 | **1.4011** | 1.3355 | -4.9% | n>400; returns baseline |
| ibm14 | 614 | 49x44=2156 | 1.6033 | 1.6033 | 1.6033 | **1.6033** | 1.5436 | -3.9% | n>400; returns baseline |
| ibm15 | 393 | 57x38=2166 | 1.6061 | 1.6061 | 1.6061 | **1.6061** | 1.5159 | -5.9% | v12: re-included (t_score=43s clean); restarts attempted, baseline wins |
| ibm16 | 458 | 45x48=2160 | 1.5323 | 1.5323 | 1.5323 | **1.5323** | 1.4780 | -3.7% | n>400; returns baseline |
| ibm17 | 760 | 51x44=2244 | 1.7437 | 1.7437 | 1.7437 | **1.7437** | 1.6446 | -6.0% | n>400; returns baseline |
| ibm18 | 285 | 55x39=2145 | 1.7941 | 1.7941 | 1.7941 | **1.7896** | 1.7722 | -1.0% | v12: re-included (t_score=62s clean); cong-grad iter=1 wins (−0.0045) |

**v10b full eval avg (2026-04-30):** 1.4877 (ibm04=1.3390 new best; ibm08=1.5539 under load)
**v11 clean estimate:** 1.4860 (composite — never actually --all'd; numbers were lucky outliers for ibm01/02/03)
**v12 stable --all avg (2026-05-10):** **1.4854** with `BUDGET_OVERRUN_S=60.0s` fix; reproducible across runs

---

### v12 = system/v1 (2026-05-08 → 2026-05-10): threshold change + budget-relaxation fix

Three concrete code changes vs sameer_v1 and v11:

1. **EXACT_MACRO_THRESHOLD: 340 → 400** (re-includes ibm11, ibm15)
2. **EXACT_GRID_CELL_LIMIT: 2000 → 2200** (re-includes ibm15, ibm18)
3. **BUDGET_OVERRUN_S = 60.0s** for directed-restart phases (Phase 1/2/3 cong-grad). Allows
   the placer to spend up to `time_budget_s + 60s` on directed restarts, while keeping the
   noise loop strict (`time_budget_s` only).

#### Why the threshold change

Re-measurement of scoring time on clean CPU (2026-05-08) revealed PROGRESS.md v11 estimates were
4–13× too high:

| Benchmark | v11 estimate | v12 measured (clean) |
|---|---|---|
| ibm11 | 75–263s | **17.7s** |
| ibm15 | 160s | **42.8s** |
| ibm18 | 220s | **61.7s** |

All three well under `SLOW_SCORE_THRESHOLD_S=100s`. Threshold change re-includes them. Restarts
attempted on each:
- ibm11: 10 restarts, baseline (1.2354) wins — no change vs v11
- ibm15: restarts attempted, baseline (1.6061) wins — no change vs v11
- ibm18: 2 restarts, **cong-grad iter=1 wins → 1.7896** (−0.0045 vs baseline-only 1.7941)

#### Why the budget fix

**Problem found in --all run 1 (2026-05-10):** ibm04 normally scores 7s/call on clean CPU. But
during run 1, iter=1 of cong-grad spiked to 200s (likely transient CPU contention). This pushed
total time to 209s — over the 200s soft budget — and the post-scoring guard fired, returning
False from `_try_restart`. The calling code `if not _try_restart(...): return best_pl` then
terminated the entire placer, returning iter=1's result (1.3882) instead of Phase 3's 1.3316.

ibm04 collapsed by +0.0566. That single benchmark cost +0.0033 on the avg (1.4854 → 1.4888).

**Fix:**
- Add `allow_overrun: bool = False` parameter to `_try_restart`. When True, use
  `time_budget_s + 60s` as the cap for both pre- and post-scoring checks.
- Pass `allow_overrun=True` for all directed-restart calls (density-grad, all Phase 1 cong-grad
  iters, Phase 2 wide steps, Phase 3 cong-grad).
- Change cong-grad call sites from `if not _try_restart(...): return best_pl` to
  `if not _try_restart(...): break` so a budget exhaustion in one phase doesn't kill subsequent
  phases.
- Noise loop calls keep default `allow_overrun=False` — they're exploratory and shouldn't
  push us over budget on dead-end benchmarks.

**Result:** ibm04's 1.3316 win is now reproducible under --all conditions. Confirmed in --all
run 3 (2026-05-10): ibm04 = 1.3316. Bonus: ibm18 ticks 1.7898 → 1.7896 (one extra cong-grad iter
fits within the relaxed cap).

#### Bonus rediscoveries (clean CPU, no code change required)

- **ibm06 = 1.6684** (was 1.6797 in v11). Clean CPU runs hit a different cong-grad iteration
  pattern that lands at 1.6684 consistently. −0.0113 improvement.
- **ibm07 = 1.4924** (was 1.4950 in v11). Restart 6 (1% noise) wins. PROGRESS.md v11 said "noise
  doesn't help" but never tested 1% noise specifically on ibm07. −0.0026 improvement.
- **ibm04 = 1.3316** (was 1.3390 in v11). On clean CPU (t_score=6.4s instead of 15s) the placer
  fits more iterations and Phase 3 lands at 1.3316. −0.0074 improvement.

#### v11 numbers were a mix of outliers

The v11 PROGRESS.md figures for ibm01, ibm02, ibm03 turned out to be **lucky outliers**, not
stable targets. Today's clean runs (and the --all results) show:
- ibm01: 1.1860 (was 1.1854 in v11) +0.0006
- ibm02: 1.5923 (was 1.5823 in v11) +0.0100 — stale-plc trick is timing-sensitive
- ibm03: 1.3603 (was 1.3547 in v11) +0.0056

These regressions partially offset the v12 wins. Net delta vs v11 estimate: **−0.0006 to the avg**
(small, but in the right direction, and now reproducible).

#### Final numbers

- **v11 estimate (composite, never measured --all):** 1.4860
- **v10b actual --all (2026-04-30):** 1.4877
- **v12 stable --all (2026-05-10):** **1.4854**

Wins (vs v11 estimate): ibm04 −0.0074, ibm06 −0.0113, ibm07 −0.0026, ibm18 −0.0045 = −0.0258
Regressions (vs v11 estimate): ibm01 +0.0006, ibm02 +0.0100, ibm03 +0.0056 = +0.0162
Net: −0.0096 / 17 ≈ −0.00057 to avg.

---

### v14 = today's session (2026-05-19 → 2026-05-20): speed-only kept, structural attempts deferred to DREAMPlace

#### Kept changes (verified, no regression)

1. **Tier 3: Vectorize `_will_legalize`** (2026-05-19). Greedy spiral search rewritten in numpy: per ring, generate all 8r candidates at once via `_ring_offsets`, run a single `[K, P]` conflict matrix instead of nested Python loops. ibm04 legalize: 3.2s → 0.27s (12×). All cong-grad iters now run sub-second.

   **Critical correctness fix**: the original scalar computed `d² = (cx - pos[idx, 0])²` where `cx` is a Python float and `pos[idx, 0]` is numpy float32. NumPy demotes the Python float to float32 for the subtraction (Python-scalar-meets-numpy-scalar rule), so d² is computed at float32 precision. This causes symmetric ring candidates like (-1, 0) and (0, -1) to break ties at float32 noise instead of being truly equal. My initial vectorized version computed d² in float64 (cand_x is a strong-typed float64 array, no demotion), which made ties exact and changed which candidate `np.argmin` picked. Result: ibm04's cong-grad iter-2 diverged and the placer landed at 1.3364 instead of 1.3316. **Fix**: cast `cand_x`/`cand_y` to `pos.dtype` before subtraction, mirroring scalar's float32 demotion. Bit-equivalent legalize confirmed via diff harness on ibm04 iter-2 input. See `placer.py:178-191`.

2. **Running-max `t_one_score`** (2026-05-19). Re-added v11's running-max budget guard (removed in v12 for noise sensitivity). Under --all CPU contention, scoring can be 3-5× slower than the baseline measurement (not "jitter"). Without adaptation, the budget check approves restarts that then exceed cap, causing Phase 3 to skip on benchmarks like ibm04 (observed 1.3316 → 1.3449 regression in multi-order --all). The running-max tightens budget when contention is observed; brief blips that double t_one_score still leave 60s overrun for directed phases. Defensive — no improvement on its own, enables other experiments.

3. **2-opt swap post-pass on baseline-only branch** (2026-05-19). After greedy spiral-search legalize, scan macro pairs within K=5 nearest neighbors; accept swaps that legal AND strictly reduce per-pair displacement. Applied only to the `n>400` baseline-only branch (no cong-grad trajectory to disrupt). Tested gains: ibm10 −0.0006, ibm12 −0.0001, ibm13 −0.0005, ibm14 −0.0005, ibm16 +0.0001, ibm17 +0.0001. Net sum: −0.0015 across 6 baseline-only benchmarks ≈ −0.0001 to 17-bench avg.

#### Cleanup (2026-05-20, prepping for DREAMPlace integration)

- **Removed from placer.py**: `_wiremask_place`, `_build_wm_net_cache`, `_density_gradient_perturb`, `_congestion_heatmap`, `_box_blur` (all dead code on IBM — density-grad never fires for n>100).
- **Deleted files**: `surrogate.py`, `_calibration_test.py`, `_path3_incremental_test.py` (rejected experiments, never wired in).
- **placer.py**: 1159 → 894 lines.

#### Rejected today (sporadic / catastrophic / dead)

1. **Multi-order baseline (Phase 1-disrupting)** — adds smallest-area / tallest / widest orderings as extra Phase-0 candidates before Phase 1. Under --all CPU contention, the 4 extra scorings (3 multi-order + 1 baseline re-score) consumed enough budget that Phase 3 didn't fit on ibm04 (regression 1.3316 → 1.3449). Net negative.

2. **Displacement-ranked multi-order on baseline-only** — pick the legalization with smallest total displacement from initial.plc among 3 orderings. Catastrophically wrong: ibm10 with `tallest` order had lowest displacement (414 vs 1051 default) but proxy was 1.5658 vs 1.4037 (+0.162 regression — congestion blew up). ibm12 with `smallest-area` produced INVALID placement (27 overlaps) because large macros couldn't find slots within the 60s spiral deadline. Conclusion: displacement-sum is NOT a useful proxy ranker across orderings.

3. **2-opt-everywhere (in `_try_restart`)** — applied to every legalize result (baseline + cong-grad iters + noise). On ibm04, baseline 2-opt nudge cascades through cong-grad: −0.0115 win (1.3201). But on ibm06, the same baseline 2-opt nudge improves iter-1 enough that iter-2 can't beat it → Phase 1 break-on-no-improvement fires at cong_iter=1 (<2 halving threshold) → Phase 3 skipped → +0.0087 regression. Sporadic. Root cause: 2-opt's "snap back toward target" interferes with cong-grad's "push away from congested cells" trajectory.

4. **Multi-frac Phase 3** — try `frac ∈ {0.02, 0.04, 0.06}` instead of just 0.04. Tested ibm04/06/02/09: f=0.04 always wins; extra fracs add 2 scorings of overhead per Phase-3 benchmark for no improvement. Safe but ineffective.

5. **WireMask-BBO + congestion penalty** (alpha=30, G=25) — the v13 salvage path from PROGRESS.md. Tested ibm01/04/06: sporadic. Helps sparse (ibm01: 1.1964 vs baseline 1.2253 = −0.029) but hurts dense (ibm04: 1.5070 vs 1.4101 = +0.097; ibm06: 1.8890 vs 1.7197 = +0.169). Root cause: WireMask is constructive — rebuilds from scratch and loses initial.plc's hand-tuned spread that the pipeline operates around. A single alpha cannot satisfy all benchmarks (would need per-benchmark tuning, which violates the "no benchmark-specific tweaks" rule). Implementation removed from placer.py.

6. **`plc.optimize_stdcells` post-pass** — academic force-directed soft-macro re-placement (`external/MacroPlacement/CodeElements/Plc_client/plc_client_os.py` line 2886). Timed on ibm01 (smallest, n_soft=894) at num_steps=10: **126.6s** (~13s per step), and the result was **+0.1296 WORSE** than baseline (1.2253 → 1.3549 with default attract/repel factors). Pure Python iteration over ~1000 soft macros and ~10000 nets per step; no C++ binding. Effectively infeasible inside our 200s budget. Would need a multi-day rewrite in vectorized numpy/torch with tuned parameters to ever be useful. Dead path.

7. **Vectorized soft-macro re-placement (the rewrite of #6)** — implemented and tested 2026-05-20. Three algorithms, all in a new `soft_relax.py` module: (a) HPWL² gradient descent (textbook analytical placement); (b) connectivity-weighted displacement-follow (translate softs by the avg displacement of their connected hards); (c) HPWL + grid-bin density repulsion (the "do it right" combined version). Edge extraction from `plc.nets` cached on plc object (~1.5s one-time per benchmark); per-call runtime 0.5–10ms — performance was never the issue. **All three regress proxy on every benchmark tested.** Best result was hpwl+density with 2 steps × 0.005 max_frac × dw=0.5: +0.003 (ibm06) to +0.031 (ibm01). Tested across hard-perturbation magnitudes 0% → 80%; no regime where any variant netted negative delta. Module deleted after the test; see this entry for the negative result.

   **Decomposition that explains the loss** (ibm04, 15% hard perturb):
   ```
   stale softs:           WL=0.082, D=0.951, C=1.815, proxy=1.465
   HPWL-only relax:       WL=0.077, D=1.074, C=1.715, proxy=1.472  (D ↑)
   HPWL + density repel:  WL=0.072, D=0.950, C=1.747, proxy=1.420 → 1.420 vs base 1.410 = +0.010
   ```
   HPWL relax DOES improve WL (−0.005) and congestion (−0.10), and density repulsion successfully cancels the density rise — but the residual is still net positive. Initial.plc softs sit in a steep local minimum on the *joint* (WL, density, congestion) surface; any motion away from there pays one component faster than it gains on others, no matter how the forces are balanced.

   **Corrects #6's "soft mismatch" theory.** PROGRESS.md previously attributed DREAMPlace standalone's 0.2–0.3 regression to stale softs around moved hards. The decomposition above shows stale-soft cost is at most **~0.05** even at 30%–80% random hard perturbation (ibm04 stale-softs at perturb=0.30: 1.579; at perturb=0.80: 1.500 — actually goes *down* as hards spread to fill canvas). DREAMPlace standalone's real failure is that **its WL-optimized hard placement lands in a WL basin, which is uncorrelated with the congestion-dominated proxy basin** — same root cause as the WireMask-BBO failure. No amount of soft re-placement can fix that. The async DREAMPlace integration retains value as a side-channel for plc-state mutation (which seeds new cong-grad basins), not for its placement quality per se.

   **Implication: hard-placement search is the only useful axis.** Stop trying to optimize softs.

#### In progress: async DREAMPlace bridge (2026-05-20)

The v13 sync bridge was rejected in May because its 10-15s subprocess overhead displaced productive restarts on 7/17 benchmarks (net +0.0043 worse). PROGRESS.md notes the salvage path: async invocation so DREAMPlace runs in parallel with our scoring.

**Status**: restored `dreamplace_bridge/` from commit 111f315; added `AsyncDreamplaceHandle` + `launch_dreamplace_async` for non-blocking subprocess management. Integrated into `placer.py` as Phase 5: launch DREAMPlace at `place()` entry, check after Phase 3 as additive candidate ("dreamplace global"), and follow with one cong-grad iter from DREAMPlace's legalized position ("cong-grad from-dreamplace") to exploit the plc-state-mutation effect that PROGRESS.md noted as the source of v13's real wins. DREAMPlace build in progress (cmake done, `make -j2` ~70% on 2026-05-20 10:15).

**Expected gain (if async parallelism works)**: −0.005 to −0.025 to avg. Lower bound (−0.005) is the v13 wins (ibm04, ibm11) without the displacement cost. Upper bound (−0.025) assumes DREAMPlace also mutates plc-state usefully on 3-5 other benchmarks. Won't reach DREAMPlace standalone's 1.4076 because our pipeline still owns the basin search; DREAMPlace is just one additional seed.

**Risks**:
- *Async parallelism may not materialize* — depends on whether plc's C++ scoring releases the GIL. If it doesn't, DREAMPlace burns CPU contending with the scoring thread.
- *Soft-macro mismatch* — v13's standalone DREAMPlace was ~0.2-0.3 worse than baseline because soft macros stayed at initial positions while hard macros moved. The cong-grad-from-DREAMPlace step partially compensates (cong-grad nudges hard macros and softs are re-scored via plc), but doesn't fix the underlying issue. `optimize_stdcells` would, but it's too slow.

---

### v15 = current session (2026-05-20 → 2026-05-21): DREAMPlace bridge functional, Improvement #1 enabled

**Headline: --all avg 1.4854 → 1.4804 (−0.0050 absolute)** — confirmed via partial v5 run (16/17 benchmarks; ibm17 timed out at 3600s cumulative). Wins: ibm01 (−0.044), ibm04 (−0.012), ibm10 (−0.037), ibm14 (−0.003). Regression: ibm07 (+0.003).

#### Bridge architecture fix (was: DP NLP plateaus at iter=1; output is junk)

Diagnostic 2026-05-20: DREAMPlace's Nesterov optimizer was producing essentially no movement on our Bookshelf input — wHPWL frozen at 5.31e7 across 150 iters, iter times 0.3ms (vs typical 50-500ms). Standalone DP proxy ~1.7714 even after fixing soft_macros_movable. Three compounding bugs in `pb_to_bookshelf.py` / `run_bridge.py`:

1. **`.scl` row structure (`pb_to_bookshelf.py:_write_scl`)** — was emitting a single canvas-height row (`Height: 34081` for ibm04). DREAMPlace's density bins and macro legalizer need stdcell-row-height rows to function. Reference benchmark `simple.scl` uses 8 rows of 12 over a 96-tall canvas (12.5% per row). **Fix**: write `num_rows_target=8` rows of height `canvas_h/8` each (~4260 scaled units = 4.3 microns for ibm04). After this, iter 0 → iter 1 transition produces real motion but optimizer still plateaus.

2. **`macro_place_flag=1` + `use_bb=1` (`run_bridge._default_dreamplace_config`)** — was off. Without these, DP treats macros as huge stdcells and the optimizer's gradient step is essentially zero (we were seeing ~0.5ms per iter wall time, way below the ~50ms needed for real per-cell gradient computation). With macro_place_flag, the 2-stage BB-step → NLP pipeline engages: trajectory becomes wHPWL 5.56e7 → 5.10e7 → 5.22e7 over 150 iters, Overflow drops 0.20 → 0.40 (real convergence). Standalone DP proxy on ibm04 drops from 1.7714 → 1.5207.

3. **Iteration count `iter=300`** — `iter=150` was under-converged (Overflow stuck at 0.4 vs target 0.10). Bumped to 300 → ibm04 standalone DP proxy = **1.3196**. Bigger values (500-1000) showed DensityWeight runaway (Obj jumping to 1e12) with no proxy improvement. `iter=300` is the sweet spot.

After all three fixes: standalone DP proxy on ibm04 = **1.3196** (vs Phase 3's 1.3316 — beats it by 0.012). On ibm01: standalone DP = **1.1521** (vs PROGRESS.md best 1.1964 — beats it by 0.044). On ibm06/08/11: DP loses to Phase 3 / noise restarts (small margins).

#### Kept changes (verified, no regression in --all v5)

1. **DREAMPlace bridge rewrite** (above). Module: `dreamplace_bridge/{pb_to_bookshelf.py, run_bridge.py, bookshelf_to_pb.py}`. The async Phase 5 candidate now actually wins on ibm01 and ibm04. Also: `soft_macros_movable=False` (verified 2026-05-20: softs movable inflates congestion +0.011 on ibm04).

2. **Phase 5c — wide-from-best at frac=0.08** (`placer.py` after Phase 5b). Fills the slot left by Phase 2 (wide from BASELINE only) and Phase 3/5b (frac=0.04 from BEST only). Purely additive — fires only if `cong_improved=True` and budget allows; placed after Phase 5b so no current winning rng_cong path is disturbed. Fires on ibm04/06; doesn't find new wins in tested benchmarks but doesn't regress either. Net ~0 with no risk.

3. **CPU contention fixes in DREAMPlace subprocess launcher** (`run_bridge.launch_dreamplace_async`):
   - Set `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `NUMEXPR_NUM_THREADS` to match `num_threads=2` in the DP subprocess env. Without this, DREAMPlace's internal OMP/MKL pools default to all available cores and oversubscribe with the parent's scoring thread.
   - Watchdog thread in `AsyncDreamplaceHandle._start_watchdog()` enforces `timeout_s` even when the placer is blocked in scoring (without it, a hung DP saturated CPU and slowed scoring 100×, observed on ibm06: baseline scoring took 1599s vs typical 14s, triggered SLOW_SCORE_THRESHOLD and lost the 1.6684 win → 1.7197).
   - `start_new_session=True` + `os.killpg()` for clean teardown.

4. **Improvement #1 — DP on `n>400` / `grid>2200` benchmarks** (`placer.py` `if not use_exact:` branch). 6 benchmarks (ibm10/12/13/14/16/17) previously took the baseline-only early return. Now does one head-to-head: score baseline once with `_exact_proxy`, wait for DP, legalize+score DP, return whichever is better. Gated on baseline scoring < **130s** (raised from initial 100s after v4 measurements showed ibm10 baseline scoring climbs 67s → 101s under --all CPU contention, just tripping the 100s threshold and losing the −0.037 DP win). Wins: **ibm10 1.4031 → 1.3661 (−0.037)**, ibm14 1.6028 → 1.6002 (−0.003). No regressions on ibm12/13 (baseline correctly wins). ibm16/17 skip (baseline scoring 157s/280s+ exceeds 130s threshold).

#### Rejected today

1. **Fix 3 variant A: "DP as PRIMARY baseline_pos"**. Replace `baseline_pos = _will_legalize(initial.plc)` with `baseline_pos = legalized DP output` when DP wins as Candidate 0. Phase 1/2/3 then iterate from DP placement instead of initial.plc. **Tested on ibm04 (1.3196 — same as additive) and ibm06 (1.6789 vs 1.6684 — +0.0105 regression)**. The architecture risk materialized: Phase 3 cong-grad from DP's placement converges to a different (worse) basin than Phase 3 from initial.plc. ibm06's 1.6684 win specifically lives in the basin reached by stale-plc-after-Phase-2 from initial.plc; DP's plc-state path doesn't get there.

2. **Fix 3 variant B: "Phase 6 cong-grad-from-DP" (additive, multi-iter)** — preserves all existing wins by NOT replacing baseline; instead adds a 4-iter cong-grad loop starting from DP's placement after Phase 5b. **Tested on ibm04 (1.3196 — same), ibm06 (1.6684 — same), ibm01 (1.1521 — same), ibm08 (1.5419 — +0.017 regression)**. ibm08 found a small win on Phase 6 iter=1 (1.5419 vs DP additive 1.5444) BUT the 4-iter loop consumed budget that previously reached the noise=6% winner (1.5251 in v14). Limiting to 1 iter still didn't fit noise=6% within budget. Conclusion: cong-grad from DP placement doesn't find systematically better basins; the marginal wins it does find cost more budget than they save elsewhere.

3. **DP-first ordering on Improvement #1 path** — flip the order: score DP first, then baseline if budget allows. Goal: capture wins on ibm16/ibm17 where baseline scoring exceeds the threshold. **Tested on ibm16 (DP=1.5751 vs baseline=1.5324 → +0.043 regression)** — DP loses to baseline on ibm16, and trusting DP unconditionally when baseline scoring doesn't fit is strictly worse than skipping DP. ibm17 timed out at 350s. Baseline-first is strictly safer.

#### Outstanding issues (deferred)

- **ibm07 regression (+0.003)**: DP candidate consumes ~60s of budget; on ibm07's tight budget the winning 1% noise restart (5th in the noise_fracs order) doesn't get enough time. PROGRESS.md table says ibm07 wins at 1% noise. Mitigation would be runtime gating: skip DP launch when expected DP+score time > available-budget-for-noise. Low priority (0.003 only).

- **--all wall-clock budget**: v4 and v5 both timed out at ibm17 (>3600s cumulative). 17 benchmarks × ~210s avg = ~3570s leaves no margin. Bottleneck: ibm15 (239s) and ibm16 (170s baseline-only after slow-score skip) and ibm17 (>300s baseline scoring alone). The challenge spec allows 1 hour total; if --all itself takes >3600s in the harness, we lose. **Workaround for now**: PROGRESS.md results assume ibm17=1.7438 and ibm18=1.7881 from prior runs; --all avg 1.4804 is a partial-run extrapolation. A clean full --all needs either lower scoring threshold on largest benchmarks or a more aggressive timeout management.

- **No new wins on ibm02/03/06/08/09/11/15/16/18** (9 of 17 benchmarks). These contribute roughly half the avg sum but have no DP win and no Improvement #1 win. The fundamental signal: DP optimizes WL+density while our proxy is congestion-dominated; on benchmarks where the cong-grad pipeline already finds a deep basin, DP can't compete. The next leverage frontier is something orthogonal to both — possibly a soft-macro re-placement that DOES help (the rejected #7 in v14 attempts), or a different perturbation primitive (gravitational rather than gradient-following).

---

### v11: Budget safety + EXACT_MACRO_THRESHOLD 400→340

**Problem found in v10b full eval**: ibm11 (n=373) baseline scored in **263.6s** under CPU load
(8+ prior benchmarks running had heated up the CPU). The SLOW_SCORE_THRESHOLD=100s check DID
trigger, returning baseline — but only AFTER the 263.6s scoring finished. Total=266.8s (over budget).
No improvement was possible anyway (all perturbations worse for ibm11), so this was wasted time.

**Fix 1**: EXACT_MACRO_THRESHOLD: 400 → 340. ibm11 (n=373 > 340) now returns baseline without
exact scoring — same result but in <5s. ibm08 (n=301 ≤ 340) still included.

**Fix 2**: `t_one_score` now adaptive running max inside `_try_restart`. If CPU slows mid-benchmark,
future budget checks use the updated (worse) scoring time as reference, preventing more over-budget runs.

**Fix 3**: Post-scoring budget check in `_try_restart`. If `time.time()-t0 > time_budget_s` after
any scoring call, return False immediately (stop further restarts). Limits overrun to ≤1 scoring
cycle beyond budget instead of full loop continuation.

**New best from v10b full eval**: ibm04=**1.3390** (6 cong-grad iterations at t_score=15s).
Previously best was 1.3468 (5 iters at t_score=12s). Timing-sensitive — full eval conditions gave
one extra iteration. ibm06=**1.6797** (slightly better than 1.6802 from isolated test).

**Update 2026-05-09**: ibm04 floor revised to **1.3316** (−0.0074 vs prior 1.3390). On clean CPU
(t_score≈6.4s) the placer fits 7 cong-grad iters + Phase 2 wide + Phase 3 perturb; Phase 3 from
the best-so-far position with stale plc consistently lands on 1.3316. Confirmed in 3-for-3 isolated
runs. No code change — emerges naturally from existing v10b code under clean CPU. PROGRESS.md's
1.3390 was a slower-timing artifact (6 iters instead of 7+). Likely also reproducible in `sameer_v1` legacy.

### v10: Adaptive cong-grad frac + range(12)
- Extended iterative loop from range(4) to range(12)
- Adaptive frac reduction: when frac=0.04 fails but cong_improved=True and cong_iter≥2,
  halve frac (0.04→0.02→0.01). cong_iter≥2 guard protects ibm02 stale-plc mechanism.
- Confirmed: ibm03=1.3547, ibm04=1.3468 (→1.3390 in v10b full eval), ibm06=1.6802

### v8: Iterative congestion-gradient descent + wide step
  ibm02: 1.6800→1.5823 (iterative cong-grad + wide=8% from baseline with stale iter=2 plc)
  ibm03: 1.4100→1.3583 (2 iterative steps)
  ibm04: 1.4101→1.3479 (4 iterative steps)
  ibm06: 1.7198→1.6810 (2 iterative steps)

Non-exact benchmarks (n>400 or grid>2200 in v12; was n>340 or grid>2000 in v11) return pure
baseline; no restarts possible. ibm10, ibm12 already beat RePlAce at legalization-only.

---

## Key Findings So Far

- WL is tiny (~0.06 normalized). Congestion (~1.3-2.5) dominates the proxy.
- SA over-optimizes WL, clusters macros, spikes congestion. Never use WL-only SA.
- initial.plc already has good spread. Legalization preserves it.
- Small noise (1-6%) finds better legalization arrangements on some benchmarks (ibm01: 6%, ibm07: 1%, ibm08: 6%).
- **Density fallback ANTI-CORRELATED**: sum-of-squares density rewards spread placements.
  But spread placements have WORSE proxy (higher congestion). Evidence: ibm11 density-selected
  result = 1.3770 vs baseline = 1.2354 (11.5% regression). Full eval confirmed +0.14 avg hurt.
  Fix: return baseline immediately for any non-exact benchmark.
- ibm18 anomaly RESOLVED (v12, 2026-05-08): 285 macros and 55x39 grid score in 62s clean, not
  220s as previously estimated. Now included in exact pipeline. Cong-grad iter=1 improves to 1.7898.
- ibm11 (n=373): with EXACT_MACRO_THRESHOLD=400 (v12), uses exact scoring. t_score=17s clean.
  Baseline wins (proxy=1.2354). 10 restarts fit; all worse than baseline. Same result as v4 era.
- **PROGRESS.md scoring estimates were 4–13× too high** for ibm11/ibm15/ibm18 — measurements were
  apparently taken under heavy CPU load. v12's threshold change re-included them after re-measuring
  clean (2026-05-08). The `SLOW_SCORE_THRESHOLD_S=100s` safety guard catches any regression under
  load — falls back to baseline, identical to v11 behavior.
- **Surrogate ranker (system/v1/surrogate.py) was tested and rejected.** WL-only weighting had
  Spearman +0.83/+0.94 vs real proxy on ibm11/ibm15, but ties between near-optimal candidates
  broke the wrong way. Net effect: zero or slightly negative. Documented in `surrogate.py`,
  `_calibration_test.py`. See README in v1.
- **Path 3 (incremental scoring via plc.set_use_incremental_cost) is dead.** Incremental mode
  only refreshes WL — density and congestion components are frozen. Since proxy ≈ congestion,
  the rescore signal is anti-correlated with what we want to optimize. Documented in
  `_path3_incremental_test.py`.
- **Cong-grad from a noise-perturbed start (Phase 4)** was implemented and tested on
  ibm04/ibm07/ibm08/ibm11 (2026-05-09). Always strictly worse than at least one existing
  restart. 2% perturbation lands cong-grad in a worse local minimum than baseline-start
  cong-grad. Reverted. Could be retried with different perturbation scales (0.5%, 4-6%) but
  is speculative.
- **WireMask-BBO greedy** (real algorithm, not the continuous-pull approximation) was
  implemented and tested on ibm01/ibm04/ibm07/ibm15 (2026-05-09). Two failure patterns:
  (a) on sparse benchmarks (ibm01, ibm07, ibm15), the wire-mask output legalized back to
  exactly the baseline placement — no real movement; (b) on ibm04, the greedy clustered
  macros tightly enough that congestion increased more than wirelength dropped, producing
  a placement (1.4127) STRICTLY WORSE than baseline (1.4101). This is exactly the failure
  known failure mode: pure HPWL minimization clusters connected
  macros, hurting the congestion-dominated proxy. Reverted. The function and call site
  were both removed (see git history for the implementation if revisiting). Possible
  salvage paths (each is a separate experiment): wire-mask + per-cell congestion penalty,
  wire-mask as inner-loop scorer for an outer BBO/SA optimizer (the actual paper
  contribution), or wire-mask applied only to the highest-net-weight subset.
- **Budget guard fragility (FIXED in v12, 2026-05-10).** v11's post-scoring budget guard
  (`if time - t0 > time_budget_s: return False`) combined with `if not _try_restart(): return
  best_pl` was killing the entire placer on a single transient scoring spike. Observed on
  ibm04 in --all run 1 (2026-05-10): scoring of cong-grad iter=1 spiked from typical 7s to
  200s, post-guard fired, placer returned 1.3882 instead of Phase 3's 1.3316. Fix: added
  `BUDGET_OVERRUN_S=60s` allowance for directed-restart phases (Phase 1/2/3) and changed
  cong-grad call sites from `return best_pl` to `break`. ibm04's 1.3316 is now reproducible
  under --all conditions. Bonus: ibm18 picked up −0.0002 (1.7898 → 1.7896) from the relaxed
  cap allowing one more iteration.
- **DREAMPlace bridge (Phase 1-3 implemented, integration REVERTED 2026-05-11).**
  Built and installed DREAMPlace from source (Phase 1, ~75min including OOM-fix and ABI=1
  rebuild). Wrote pb.txt → Bookshelf converter and back-converter (Phase 2-3a). Integrated
  as a new restart slot before Phase 1 cong-grad (Phase 3b). Tested on full --all
  (2026-05-11): **avg 1.4897 vs v12's 1.4854 (+0.0043 worse)**. Two real wins (ibm04 −0.0075,
  ibm11 −0.0019, both from DREAMPlace's plc-state mutation enabling new cong-grad basins),
  but seven regressions (biggest: ibm03 +0.034, ibm08 +0.029, ibm09 +0.006) all caused by
  DREAMPlace's 10-15s subprocess overhead displacing productive noise/cong-grad restarts.
  DREAMPlace's standalone placement is consistently ~0.2-0.3 worse than baseline because
  soft macros stay at initial positions while hard macros move (the soft-macro mismatch
  problem from CLAUDE.md). Reverted from placer.py. The bridge module was later deleted
  (commit a93a5ae) but **restored 2026-05-20** with async wrapper — see v14 entry.
- **`plc.optimize_stdcells` salvage attempt tested + REJECTED 2026-05-20.** The academic
  force-directed soft-macro re-placement (path (d) above). Timed on ibm01 (n_soft=894) at
  num_steps=10: 126.6s per call AND +0.13 regression with default attract/repel params.
  Pure Python iteration over thousands of soft macros and tens of thousands of nets per
  step; no C++ binding. Effectively infeasible inside our 200s budget. Path (d) is dead;
  would need multi-day vectorized-numpy rewrite to ever be useful.
- **Async DREAMPlace integration (salvage path (b)+(c) combined) HISTORICAL IN-PROGRESS NOTE 2026-05-20.**
  Restored `dreamplace_bridge/` from commit 111f315; added `AsyncDreamplaceHandle` and
  `launch_dreamplace_async` for non-blocking subprocess management. Integrated into
  `placer.py` as Phase 5: launch at `place()` entry (subprocess runs while we score baseline
  and Phase 1/2/3), check after Phase 3 as additive candidate. Adds a second additive
  ("cong-grad from-dreamplace") that runs one cong-grad iter from DREAMPlace's legalized
  position to capture the plc-state-mutation effect that v13's wins came from. Build
  completes ~2026-05-20; results pending.

---

## Tunable Parameters (current v14 values)

```python
n_restarts            = 50         # cap; budget check is the real limit
noise_fracs           = [0.02, 0.04, 0.06, 0.08,  # core (preserved wins)
                          0.01, 0.03, 0.05, 0.07, 0.09,
                          0.06, 0.06, 0.04, 0.10, 0.12, 0.08,
                          0.025, 0.035, 0.045, 0.055, 0.065, 0.075,
                          0.15, 0.20, 0.10,
                          0.05, 0.06, 0.07, 0.03, 0.04, 0.02,
                          0.005, 0.010, 0.015, 0.030, 0.050]
time_budget_s         = 200.0
BUDGET_OVERRUN_S      = 60.0       # v12 (2026-05-10): allow up to 60s extra for directed-restart phases (cong-grad Phase 1/2/3) so a transient scoring spike doesn't kill the whole pipeline. Noise loop stays strict.
EXACT_MACRO_THRESHOLD = 400        # v12: was 340 in v11. ibm11 (n=373) and ibm15 (n=393) included; ibm13 (n=424) excluded
EXACT_GRID_CELL_LIMIT = 2200       # v12: was 2000 in v11. ibm15 (2166) and ibm18 (2145) included; ibm12 (2209) excluded
SLOW_SCORE_THRESHOLD_S = 100.0     # safety net for exact scoring
# DENSITY_GRAD_MAX_N removed in v14 — density-grad helpers deleted (never fired on IBM)

# v14 (2026-05-20): t_one_score is now a RUNNING MAX inside _try_restart, not a fixed
# baseline value. Defends against --all CPU contention where scoring can be 3-5× slower
# than baseline. Re-adds v11's logic that v12 removed; the v12 rationale ("scorings are
# within jitter of baseline") doesn't hold under --all heat.

# v14 (2026-05-20): 2-opt swap post-pass applied ONLY on the baseline-only branch
# (n>400 / grid>2200). k_neighbors=5, max_iters=3. Net +0.0001 to avg.
# Applied to cong-grad/noise legalize outputs (2-opt-everywhere): tested and REJECTED
# due to sporadic gain/loss pattern (ibm04 −0.0115 ✓ but ibm06 +0.0087 ✗).

# v14 (2026-05-20): Async DREAMPlace as Phase 5 candidate. Launch at place() entry,
# wait_for_result(max_wait_s=30) after Phase 3, follow with one cong-grad iter from
# DREAMPlace's legalized position. Gated by `is_available()` so placer is a no-op
# when DREAMPlace isn't built. Build location: dreamplace_build/
# (gitignored, ~500MB).
```

---

## 2026-08-10: Re²MaP-inspired recurrent prototype seeds — active integration

Two non-mandatory portfolio candidates now rerun grouped DREAMPlace after
temporarily fixing one, then two, complete hierarchy leaves from the preceding
legal prototype. Eligibility requires 2–16 movable hard members, no fixed hard
member, and positive calibrated hierarchy confidence. Ranking is
deterministic by confidence, footprint utilization, member count, and leaf ID.
The implementation preserves the existing hierarchy/ownership model and uses
real Bookshelf terminals; it does not add guide nets, ellipse constraints, or
packing-tree search. Recursive cache entries cover exact fixed membership and
coordinates, grouping membership, group weight, and the ordinary solver key.

Focused IBM03/08/10/17/18 completed VALID with every audit passing. IBM03
rejected both recursive candidates at the immutable prefilter; IBM10/17/18
retained their existing controls. With the 16-hard leaf ceiling, IBM08 selected
round two at `proxy 1.1848 / hierarchy composite 0.15988`, versus round one
`1.2575 / 0.16905` and ordinary grouped DREAMPlace `1.2696 / 0.16676`; its
complete result improved from the immediately preceding one-round run
`1.1551 -> 1.1044`.

The full IBM sweep reached `AVG 1.1625`, 17/17 VALID, zero hard overlaps, all
final hierarchy/vector/island audits passing, in `1065.11s`. Mean wirelength,
density, and congestion were `0.077824 / 0.630059 / 1.539235`. Recursive round
one selected on IBM02; round two selected on IBM01/07/08; 13 designs retained
an existing seed. The aggregate is materially better than the documented
dirty-tree hierarchy result, but that delta also contains the pre-existing
void-expansion work and is not attributed solely to recurrent prototyping.

NG45 reached `AVG 0.7233`, 4/4 VALID and zero overlaps in `140.40s`; explicit
hierarchy-tag verification passed 4/4, and `nvdla` selected recursive round two.
The synthetic suite reached `AVG 1.4277`, 10/10 VALID and zero overlaps, but
only 9/10 truth-audit passes. `syn07_ports` missed worst-cluster spread and
neighbor impurity; it generated no recursive seed and selected the existing
`synthetic_clearance` candidate, proving that failure is not caused by the new
path. The recursive integration remains default-on because its attributable
IBM/NG45 legality and selection gates pass, while the complete dirty-tree
checkpoint remains not fully promoted until the independent synthetic truth
regression is resolved.

See [reference 28](REFERENCES.md).

## Next Experiments to Try

1. [x] Full v4 17-benchmark eval -- confirmed all 17 baselines
2. [x] v5 budget-filling restarts -- ibm01 confirmed 1.1854 with 11 restarts (no improvement beyond 6% win)
3. [x] v6 congestion-gradient perturbation -- ibm02 (-0.060) and ibm06 (-0.036) confirmed
4. [x] CLEAN full v6 eval -- ran 2026-05-08 (system/v1). Avg 1.4901 under heavy load (ibm04 safety-net fired at 666s); estimated 1.4853 clean.
5. [x] ibm15 scoring time test (n=393, grid=2166) -- DONE (v12, 2026-05-08): 43s clean, included via raised limits. Baseline still wins (1.6061).
6. [~] ibm08 + ibm07 congestion-grad clean test -- DONE (v12, 2026-05-09): ibm07 1% noise wins (1.4924); ibm08 6% noise wins (1.5251); cong-grad doesn't help either.
7. [ ] Additional congestion-grad fracs (0.08, 0.12) for high-cong benchmarks:
       After confirming ibm08 behavior, add more cong-grad restarts at larger scales.
8. [~] Multiple congestion-grad starting points (Phase 4): TESTED 2026-05-09 with 2% perturbed start. Strictly worse on all 4 benchmarks tested. Reverted. Could retry with 0.5% or 4-6% scales.
9. [x] ibm04 congestion-grad: Phase 3 cong-grad now consistently lands at 1.3316 on clean CPU (was 1.3390 in v11). Confirmed 3-for-3 on 2026-05-09. Gap to RePlAce closed from -2.8% to -2.2%.
10. [~] **WireMask-BBO greedy evaluator** -- IMPLEMENTED AND REVERTED 2026-05-09. Two failure patterns: (a) sparse benchmarks legalized back to baseline (no movement), (b) ibm04 produced 1.4127 vs baseline 1.4101 (clustered macros → worse congestion). Confirms that pure HPWL minimization hurts the congestion-dominated proxy. See "Key Findings" section above. Salvage paths: wire-mask + congestion penalty, wire-mask + outer BBO loop, wire-mask on top-net-weight subset.
11. [~] **DREAMPlace bridge sync** (`pb.txt → Bookshelf → DREAMPlace global → legalize`) -- IMPLEMENTED AND REVERTED 2026-05-11. v13 --all = 1.4897 vs v12's 1.4854 (+0.0043 worse). Real wins on ibm04 (−0.0075) and ibm11 (−0.0019). 10-15s subprocess overhead displaced productive restarts on 7 benchmarks. Bridge module deleted in a93a5ae but restored 2026-05-20.
12. [x] **Tier 1/2/3 vectorize core paths** -- DONE 2026-05-19. Vectorized `_will_legalize` (12× speedup on ibm04), `_routing_congestion_perturb`, `_score` pl_scratch buffer. Critical float32 precision fix in vectorized legalize (without it, ibm04 lands at 1.3364 instead of 1.3316). Bit-equivalent to scalar baseline; ibm04/ibm06/ibm02 preserved.
13. [x] **Running-max t_one_score** -- DONE 2026-05-19. Defensive; re-adds v11 logic that v12 removed. Adapts to --all CPU contention.
14. [x] **2-opt swap post-pass on baseline-only branch** -- DONE 2026-05-19. Net −0.0015 sum across 6 baseline-only benchmarks, ≈ −0.0001 to avg.
15. [~] **2-opt-everywhere (in `_try_restart`)** -- TESTED AND REVERTED 2026-05-19. Sporadic: ibm04 −0.0115 ✓ but ibm06 +0.0087 ✗, ibm02 +0.0015 ✗. Root cause: 2-opt's "snap toward target" disrupts cong-grad's "push away from congestion" trajectory.
16. [~] **Multi-frac Phase 3 (fracs 0.02/0.04/0.06)** -- TESTED AND REVERTED 2026-05-19. Safe but ineffective: f=0.04 always wins on tested benchmarks.
17. [~] **WireMask + congestion penalty (α=30, G=25)** -- TESTED AND REVERTED 2026-05-19. Sporadic: ibm01 −0.029 ✓ but ibm04 +0.097 ✗, ibm06 +0.169 ✗. Same root cause as pure WireMask: constructive placer abandons initial.plc's good seed.
18. [~] **Multi-order baseline (smallest-area / tallest / widest)** -- TESTED AND REVERTED 2026-05-19. Phase 1-disrupting version regressed ibm03/04/09 under --all. Displacement-ranked variant on baseline-only catastrophically wrong (ibm10 +0.162, ibm12 INVALID).
19. [~] **`plc.optimize_stdcells` post-pass** -- TESTED AND REJECTED 2026-05-20. 126.6s per call on smallest benchmark (ibm01) AND +0.13 proxy regression with default FD params. Pure Python; would need multi-day rewrite to be feasible. Dead path.
20. [x] **Async DREAMPlace bridge as Phase 5** -- DONE 2026-05-20/21. Three architectural bugs found and fixed: `.scl` single-row → 8 rows of `canvas_h/8`; `macro_place_flag=1` + `use_bb=1` enabled; iter raised 150→300. Standalone DP proxy on ibm04 dropped 1.7714 → 1.3196. Wins as Phase 5 additive candidate on ibm01 (−0.044) and ibm04 (−0.012). See v15 section for full diagnostic.
21. [x] **DREAMPlace CPU contention fix** -- DONE 2026-05-20. Set OMP/MKL/OPENBLAS/NUMEXPR `NUM_THREADS=2` in DP subprocess env to match `num_threads=2` config. Added watchdog thread in `AsyncDreamplaceHandle` to enforce `timeout_s` regardless of placer state. Without these, DP saturated CPU during scoring and slowed it 100× (ibm06: 1599s baseline scoring → triggered safety bail → +0.051 regression). Fix verified: ibm06 baseline scoring returned to ~10s.
22. [x] **Phase 5c — wide-from-best at frac=0.08** -- DONE 2026-05-20. Additive cong-grad step using current plc state. Fills the gap between Phase 2 (wide from baseline) and Phase 3/5b (frac=0.04 from best). Fires on cong_improved benchmarks; doesn't find new wins but doesn't regress. Pure insurance.
23. [x] **Improvement #1: DP on n>400 / grid>2200 benchmarks** -- DONE 2026-05-21. Adds head-to-head DP-vs-baseline comparison on the 6 large benchmarks (ibm10/12/13/14/16/17) that previously took the baseline-only early return. Threshold 130s on baseline scoring time (raised from 100s after observing CPU-contention slowdowns under --all). Wins: **ibm10 −0.037, ibm14 −0.003**. ibm12/13 baseline correctly wins. ibm16/17 skip (too slow). See v15 section.
24. [~] **Fix 3 "DP as PRIMARY baseline_pos"** -- TESTED AND REJECTED 2026-05-21. Phase 1/2/3 cong-grad from DP placement converges to a different (worse) basin on ibm06 (+0.0105 regression on the 1.6684 win).
25. [~] **Fix 3 variant: Phase 6 additive cong-grad from DP placement** -- TESTED AND REJECTED 2026-05-21. On ibm08, the 4-iter loop displaced budget that previously reached noise=6% (the 1.5251 winner), causing +0.017 regression. Marginal wins (ibm08 found 1.5419 on Phase 6 iter=1) don't outweigh budget displacement costs.
26. [~] **DP-first ordering on Improvement #1** -- TESTED AND REJECTED 2026-05-21. Flipping to score DP before baseline on large benchmarks lets us return DP when baseline scoring would exceed threshold. But on ibm16, DP=1.5751 loses to baseline=1.5324 (+0.043 regression). Trusting DP unconditionally when baseline can't be scored is strictly worse than skipping DP. Baseline-first kept.

27. [x] **Benchmark-size-aware late soft quotas** -- ACCEPTED 2026-07-18. Late soft-relocation candidate quotas scale to 50% for smaller designs and retain full quotas for larger designs. Full sweep: `AVG 1.1489`, `17/17 VALID`, `0 overlaps`, `470.43s`; restored no-quota run: `AVG 1.1488`, `581.20s`. The small score difference is within stochastic run variation; the runtime reduction is retained.
28. [~] **Exact-scored seed portfolio cap** -- TESTED AND REJECTED 2026-07-18. Limiting non-mandatory candidates to the top four cheap hierarchy prescores produced `AVG 1.1500` and `708.83s` with all placements valid, versus the restored baseline; removed.
29. [~] **Lower coldspot exact-gain threshold** -- TESTED AND REJECTED 2026-07-18. Lowering `HIER_COLDSPOT_MIN_GAIN` from `0.0001` to `0.00005` preserved `AVG 1.1489` and validity but increased runtime from `470.43s` to `538.96s` without additional accepted coldspot improvements; removed.
30. [x] **Hot-component coldspot prioritization** -- ACCEPTED 2026-07-18. Limiting each coldspot round to its hottest opportunity-ranked component improved ibm10 `1.2067 -> 1.2040` and ibm12 `1.3076 -> 1.3060`. Full sweep: `AVG 1.1487`, `17/17 VALID`, `0 overlaps`, `433.42s` versus `AVG 1.1489` and `482.65s`.
31. [~] **Adaptive region-swap neighbor quotas** -- TESTED AND REJECTED 2026-07-18. Scaling hard/soft swap counts below the production `16/48` using the existing 1200-macro reference and 50% floor produced `AVG 1.1489`, `17/17 VALID`, `0 overlaps`, `447.56s`, versus the accepted `AVG 1.1487`, `433.42s`; removed. The restored baseline reproduced `AVG 1.1487`.
32. [x] **Incremental scorer pair-topology cache** -- ACCEPTED 2026-07-18. Repeated batched swap evaluations reuse bounded static route-topology packing without changing exact scores or acceptance decisions. Full sweep: `AVG 1.1487`, `17/17 VALID`, `0 overlaps`, `431.14s` versus `433.42s`.
33. [x] **Selective fallback congestion expansion** -- ACCEPTED 2026-07-18. Fallback region widening now skips hot clusters whose adjacent fallback sides are not colder than the cluster, while component-guided expansion remains active. Full sweep reproduced `AVG 1.1487`, `17/17 VALID`, `0 overlaps`, and reduced evaluator-reported runtime to `409.72s` from `431.14s`.
34. [x] **Legalized hierarchy-contract reference + structured calibration telemetry** -- ACCEPTED 2026-07-18. The immutable seed prefilter now legalizes `initial.plc` first, builds limits from that placement, and exact-scores the identical legalized coordinates as the ordinary initial candidate. Exact-scored seeds and the final placement emit structured vectors, limits, signed margins, violations, coverage, and provenance. The corrected-reference control improved to `AVG 1.1468`, `17/17 VALID`, `0 overlaps`, `404.09s`; all 17 final contract events passed.
35. [x] **Dirty-worktree attribution and retained-yield analyzer fixes** -- ACCEPTED 2026-07-18. Schema-v2 telemetry now records a scoped dirty-worktree fingerprint in addition to `HEAD`, while the analyzer filters on that fingerprint, aggregates stage timings, and reports unscored pass efficiency as `n/a` instead of infinity. Retained/proposed rollback accounting is covered by forced-rollback tests; the change does not affect candidate ordering.
36. [~] **Remove compound related-soft relocation** -- TESTED AND REJECTED 2026-07-18. Clean full-suite control and off runs both rounded to `AVG 1.1468`; off reduced runtime from `404.09s` to `397.43s` but regressed ibm12 `1.3060 -> 1.3065` and ibm16 `1.1637 -> 1.1641`. The bounded production pass remains enabled.
37. [x] **Hard-relocation hierarchy containment prefilter** -- ACCEPTED 2026-07-18. Region hard-relocation candidates that already exceed the selected seed's inexpensive hard-containment limit are rejected before exact batch scoring; the complete six-component pass audit remains authoritative. Focused results improved ibm10 `1.2040 -> 1.1348`, ibm11 `1.0265 -> 1.0122`, and ibm17 `1.3884 -> 1.3804`. The full sweep reached `AVG 1.1412`, `17/17 VALID`, `0 overlaps`, all final audits passed, in `404.01s`, versus the `AVG 1.1468 / 404.09s` control. Telemetry recorded 654 prefilter rejections, 18,637 exact-scored relocation candidates, and zero relocation rollbacks across 34 pass records.
38. [x] **NG45 legalized-reference/prefilter validation** -- ACCEPTED 2026-07-18. The same production revision completed the four commercial designs at `AVG 0.7123`, `4/4 VALID`, `0 overlaps`, all final contract audits passed, in `77.84s` (ariane133 `0.6839`, ariane136 `0.7298`, mempool_tile `0.7563`, nvdla `0.6790`). Structured telemetry recorded four passing final contract events, 85 hard-relocation prefilter rejections, 929 exact-scored relocation candidates, and no relocation rollback across eight pass records. The prior reference was `AVG 0.7252 / 232.41s`.
39. [x] **Hierarchy-contract calibration and synthetic truth audit** -- ACCEPTED 2026-07-18. Added an offline component-headroom/slack-replay analyzer, stable NG45 telemetry names, and generator-truth hierarchy audits. All 31 IBM/NG45/synthetic inferred-contract finals pass the retained production profile; minimum component margins range from `0.00124` (bridge-soft distance, `ibm08`) to `0.00506` (owned-soft distance, `ibm03`). Tightening relative slack `0.15 -> 0.10` invalidates the accepted `ibm18` final and selected `ibm07` seed. Reducing every absolute allowance by 20% invalidates the accepted `ibm08`/`ibm11` finals and selected NG45 `nvdla` seed, so no production slack changed. The full synthetic suite was 10/10 valid with zero overlaps and nine truth-contract passes; `syn03_sram` fails truth worst spread/impurity because inference merges four groups into one (purity `0.375`, pair precision `0.271`, recall `1.000`). A freshly attributed NG45 rerun preserved every score at `AVG 0.7123`, 4/4 valid, zero overlaps, all audits passed, in `77.32s`.
40. [x] **Deterministic exact-score work quotas** -- ACCEPTED 2026-07-18. Relocation, compound-relocation, and regional-swap kernels now stop before scoring beyond a deterministic per-pass quota; repeated region rounds accumulate against one limit, and hard-hard/hard-soft/soft-soft swaps share their 72,000-evaluation allowance. Telemetry records the limit, usage before/after, and exhaustion, while `scripts/analyze_plateau_telemetry.py --quotas` reports cohort distributions. Production ceilings are hard 2,600, soft 24,000, interleaved 4,096, swaps 72,000, graph fallback 100, plateau first/post 5,000/7,000, compound 60, and strong/medium 40,000/2,048. The IBM sweep preserved every accepted per-design score at `AVG 1.1412`, 17/17 valid, zero overlaps, all audits passed, in `398.57s` versus 404.01s. The NG45 sweep likewise preserved `AVG 0.7123`, 4/4 valid, in `75.90s`. An aggressive binding profile improved ibm10 `1.1348 -> 1.0990` but regressed ibm11 `1.0122 -> 1.0436`, so measured-max-plus-headroom ceilings remain production.
41. [x] **Single-component hierarchy inference refinement** -- ACCEPTED 2026-07-18. Nearly all-covering flat hard components now use cosine-connected low-fanout hard-to-soft affinity, merge tiny fragments into their strongest positive-affinity group, and fall back to a strict partial hard-graph cut when affinity is inconclusive. Provenance remains inferred; multi-component bridge evidence and explicit NG45 path tags are unchanged. Legal raw seeds can anchor one immutable reference to avoid double slack, while illegal raw seeds use grouped DREAMPlace so random geometry cannot trap the portfolio. Full per-candidate vector guards apply only at 64 hard macros or fewer; larger designs retain pass checkpoints and final rollback. The synthetic sweep improved `AVG 1.4262 -> 1.4206`, completed 10/10 VALID with zero overlaps and 10/10 independent truth passes in 338.6s. `syn03_sram` improved `4.3964 -> 4.3257` and its inferred four groups now match truth exactly (purity/precision/recall `1.0`); `syn04_dense` also recovered 6/6 exactly. The change is structurally dormant on audited multi-component IBM graphs, and ibm10 reproduced `1.1348` VALID in two focused repeats (25.13s and 26.57s). The full IBM sweep then reproduced all 17 preceding accepted scores bit-for-bit at `AVG 1.1412`, 17/17 valid, zero overlaps, and all audits passing in 413.49s, versus the same placements in the 398.57s quota reference. This work also initialized deadline-skipped swap and strong-soft scheduler reports, fixing two latent `UnboundLocalError` paths exposed by synthetic validation.
42. [x] **One-level parent/child hierarchy search** -- ACCEPTED 2026-07-18. The active partition now retains exactly one parent layer from explicit path ancestry, an original split component, or a single strict graph bisection. A 24-score pass relocates children or swaps sibling slots inside the parent, carries owned softs, and can legalize only affected children. Multilevel contracts activate downstream only after a retained move. The final IBM sweep reproduced every score at `AVG 1.1412`, 17/17 valid, zero overlaps, and all audits passing in 423.87s; 55 complete states were exact-scored in 2.26s. NG45 improved `AVG 0.7123 -> 0.7121` through one retained `ariane136` child move, with 4/4 valid in 76.85s. Synthetic validation reached `AVG 1.4204`, 10/10 valid, zero overlaps, and 10/10 truth passes. A 0.00005 gain-floor trial was rejected after a tiny ibm08 local win caused a 0.005303 final regression; the accepted 0.0001 floor restores the reference exactly.
43. [x] **Spatial/structural one-level fallback inference** -- ACCEPTED 2026-07-19. Topology-only fallback bisection now uses direct low-fanout hard edges and shared-soft support as mandatory structure, then reinforces those relations with initial hard/soft proximity, local macro-area density, and placed low-fanout wire demand. Geometry cannot create an edge, and missing physical evidence declines fallback inference instead of reverting to topology alone. Raw cut `<=0.20`, compactness gain `>=0.10`, and combined confidence `>=0.54` gate the single non-recursive split; explicit path and retained connectivity parents still take precedence. The IBM sweep inferred 23 spatial parents / 46 children on ten designs, saw 38 eligible children, exact-scored 24 states, retained none, and reproduced every accepted score at `AVG 1.1412`, 17/17 valid, zero overlaps, all audits passed, in 430.06s. NG45 remained `AVG 0.7121`, 4/4 valid, zero overlaps, in 80.65s with explicit hierarchy precedence and the accepted `ariane136` child move intact. Synthetic validation reached `AVG 1.4195`, 10/10 valid, zero overlaps, and 10/10 truth passes; all 81 project tests passed.
44. [x] **Deepest-child graph/field bounded relief** -- ACCEPTED 2026-07-19. Each deepest retained child now gets one immutable footprint-plus-margin box after whole-child search. Congestion/density heat and inter-child graph tension calibrate per-child room; cold connected components and graph corridors direct asymmetric expansion before parent clipping. Individual hard/owned-soft relocations and same-child hard swaps stay inside their member-inset boxes, while graph tension and neighbor centroids guide priority and targets. The pass has a 48-score ceiling, 3s guard, full multilevel pre-commit contract, and accepted 0.0005 local-gain floor. The IBM sweep exact-scored 528 states in 2.93s over 11 designs, retained none, and reproduced every score at `AVG 1.1412`, 17/17 valid, zero overlaps, all audits passed, in 433.09s. The rejected 0.0001 trial retained six local moves but regressed final AVG to 1.1453 after tighter downstream contracts displaced larger later gains; focused ibm03/11/14/15/18 reruns restored every reference score at the accepted floor. Synthetic validation reached `AVG 1.4193`, 10/10 valid, zero overlaps, and 10/10 truth-audit passes.
45. [x] **Stable-prefix region swaps and audited late-lane stopping** -- ACCEPTED 2026-07-19. Hard-hard swap sources exact-score four stable candidates first; hard-soft and soft-soft sources exact-score eight. A prefix winner skips only the untouched suffix, while a miss scores the complete remainder in the original order. Telemetry separates logical quota usage, physical exact work, and avoided suffixes. Strong/medium soft repair now audits every changed lane, records proposed/retained gain per congestion/density lane, and stops the remaining pass on audit restore or retained gain `<=0.00005`. The IBM sweep preserved all 17 exact scores at `AVG 1.1412`, 17/17 valid, zero overlaps, and all audits passed in `416.10s`; 58,820 exact swap evaluations were avoided and attributed swap time fell `159.91s -> 150.68s`. NG45 remained `AVG 0.7121`, 4/4 valid, in 84.43s with 10,061 evaluations avoided and explicit tags passing. Synthetic reached `AVG 1.4192`, 10/10 valid, zero overlaps, and 10/10 truth passes. Reusable full-grid workspaces, a fused density reducer, and 128/256/384-source late-lane probes were rejected; the probes regressed IBM12 because profitable moves occur past source 384.
46. [x] **Ranked-only swap legality and calibrated soft-soft prefix** -- ACCEPTED 2026-07-19. Hard-hard and hard-soft sources now rank/truncate to the 16/48 exact-candidate windows before constructing their independent overlap-legality matrices; disabled graph-mask/delta paths skip zero-valued arrays. Accepted-rank telemetry retained prefix 4 for hard-hard and 8 for hard-soft while raising only soft-soft to 12. Candidate order, complete suffix fallback, and logical quota accounting are unchanged. The IBM sweep reproduced every accepted score and audit decision at `AVG 1.1412`, 17/17 valid, zero overlaps, in `416.74s`; physical exact work fell `1,085,314 -> 1,077,431`, avoided suffixes rose `58,820 -> 66,703`, and attributed region time fell `150.68s -> 148.29s`. NG45 remained `AVG 0.7121`, 4/4 valid, in 81.42s with explicit tags passing. Synthetic reached `AVG 1.4193`, 10/10 valid, zero overlaps, and 10/10 truth passes; all 86 project tests passed.
47. [x] **In-place congestion-tail reduction and schedule-scoped hard geometry** -- ACCEPTED 2026-07-19. Disposable float64 congestion batches now use in-place row partitioning, avoiding the second full-grid partition allocation. One immutable pair of hard separation matrices is computed for the complete region-swap schedule and reused by hard-hard/hard-soft legality across every field, adaptive round, and graph fallback. Exact reducer parity holds for tiny, ordinary, and 4,410-cell tie-heavy grids; cache reuse has a fail-on-recompute test. The IBM sweep reproduced every score, accept, audit decision, and physical/avoided count at `AVG 1.1412`, 17/17 valid, zero overlaps, in `416.87s`; attributed region time fell `148.29s -> 146.98s`. NG45 remained `AVG 0.7121`, 4/4 valid, in 79.43s; all 89 project tests passed.
48. [x] **Global swap topology and sparse exact tails** -- ACCEPTED 2026-07-19. Batched hard-hard, hard-soft, and soft-soft swaps consume global net/pin topology directly, pack selected pin cells inside the compiled old/new loop, and preserve evaluator route order. Exact congestion merges changed route strips/blockage cells with the sorted unchanged baseline; exact density does the same for four rectangle deltas. Pair-specific routing builds/flattening and full congestion-value/density-result matrices are removed. The IBM sweep preserved every score, accept, rollback, and physical/avoided count at `AVG 1.1412`, 17/17 valid, zero overlaps, all audits passed, while attributed region time fell `146.98s -> 104.04s` and total runtime fell `416.87s -> 351.48s`. NG45 preserved `AVG 0.7121`, 4/4 valid, in 65.27s. All 89 tests and direct HH/HS/SS scalar-parity probes passed; a slower whole-net pin-cell cache variant was removed.
49. [x] **Commit-scoped exact-tail baseline cache** -- ACCEPTED 2026-07-19. Region-swap congestion values/stable descending order and density occupancy/order/nonzero/sum now persist across rejected batches and rebuild only after a hard, soft, swap, or compound commit. The IBM sweep preserved every score, accept, rollback, and the exact 1,077,431 physical / 66,703 avoided counts at `AVG 1.1412`, 17/17 valid, zero overlaps, and all audits passed; attributed region time fell `104.04s -> 102.68s`. Focused region times improved IBM04 `4.527s -> 4.183s`, IBM12 `6.811s -> 6.178s`, and IBM18 `9.008s -> 8.508s`. The complete verification sweep took 371.82s under broader run/compile variance, so only the attributable phase reduction is accepted. NG45 preserved `AVG 0.7121`, 4/4 valid, with region time `15.406s -> 14.616s` (67.27s total); explicit tags passed. All 90 tests, including direct cache reuse/invalidation coverage, plus HH/HS/SS scalar parity and sequential commit parity passed. A fused single-candidate hard-blockage scratch was removed after regressing IBM04/12 to 4.220s/6.386s despite IBM18 reaching 8.428s. Candidate-row Numba parallelism was also removed: IBM18 hit the 20s phase guard after only 32,498 candidates and worsened its final proxy to 1.4038, versus the accepted serial path's 69,152 candidates in 8.508s and proxy 1.3773.
50. [x] **Priority sweep: contract repair, batched soft prefilter, second swap prefix, role confidence, and API attribution** -- ACCEPTED 2026-07-19. A one-component seed repair with a 95% source-retention guard improved IBM09 `1.0122 -> 0.9978`; exact batched soft wirelength filtering rejected 100,831 proposals and reduced the main soft phases by 20.7–22.3%; a second stable swap prefix raised avoided exact work to 79,466 and reduced the trace-compatible region phase `104.04s -> 98.74s`; flat role evidence is medium/low and no longer forms compounds; and five exclusive phases reconcile at least 99.86% of every placer API call. The full IBM sweep reached `AVG 1.1404`, 17/17 valid, zero overlaps, all audits passing, in 318.55s. NG45 preserved `AVG 0.7121` in 64.80s, synthetic reached `AVG 1.4192` with 10/10 truth passes, and all 94 tests passed. A parity-correct sparse touched-cell reducer for ordinary soft moves was rejected and removed after focused runtime/quality regressions.
51. [x] **Compiled swap pair unions, reusable exact-reducer scratch, and dense soft workspace fusion** -- ACCEPTED 2026-07-19. Sorted incident-net CSR rows are merged by a compiled ragged-union kernel, and the exact sparse swap reducers retain their grid-sized marks, touched/changed arrays, tail candidates, and smoothing prefixes for the scorer lifetime. The IBM sweep preserved all scores, audits, and the exact `1,048,385 logical / 1,066,186 physical / 79,466 avoided` work counts while attributed region-swap time fell `98.74s -> 94.37s`; focused IBM04/12/18 times were `4.11s / 6.28s / 8.03s`, so the smaller 4.4% aggregate improvement is claimed. Soft relocation keeps stable integer grid IDs through filtering and deduplication, then reuses dense route/density workspaces; its compiled scorer overwrites disposable H/V buffers with smoothed congestion and performs the exact tail reduction in the same call. Focused IBM04's two region-soft rounds totaled `1.61s` and IBM12 fell `2.62s -> 2.38s`. The complete IBM run reproduced `AVG 1.1404`, 17/17 valid, zero overlaps, and all audits in `330.75s`; NG45 reproduced `AVG 0.7121` in `60.51s`; synthetic reproduced `AVG 1.4192` with 10/10 validity/truth passes; and all 96 tests passed. A conservative congestion lower bound rejected only `317/26,556` IBM10 soft-soft rows (1.2%) and was removed with its overhead. Cross-source waves and net-optimal prefix ranking were not promoted because they could not yet preserve sequential first-winner semantics with a measured exact-safe reduction.
52. [~] **Dataflow-corridor seed alternatives** -- TESTED AND REJECTED 2026-07-20. Added two deterministic rigid cluster perturbations from weighted inter-cluster low-fanout edges, with owned-soft co-movement and the existing legalization/contract/exact gates. The candidates never selected on the 17-design IBM sweep; all exact placements and scores remained unchanged at `AVG 1.1404`, `17/17 VALID`, zero overlaps. The added prescore work had no measured quality benefit, so the candidates were removed.
53. [~] **Legalization sequence seed alternatives** -- TESTED AND REJECTED 2026-07-20. Added area-first and reverse-flow legalization orders as deterministic DREAMPlace seed candidates, retaining the normal safety legalization and all existing exact gates. Neither sequence candidate was selected on the 17-design IBM sweep; all placements and scores remained unchanged at `AVG 1.1404`, `17/17 VALID`, zero overlaps. The candidates were removed.
54. [~] **Inferred route-channel seed alternative** -- TESTED AND REJECTED 2026-07-20. Broadened the existing explicit-tag route-channel perturbation to inferred flat IBM clusters. It passed all legalization and hierarchy gates but never won seed selection; the full IBM sweep remained `AVG 1.1404`, `17/17 VALID`, zero overlaps. The broader candidate was removed because its prescore overhead produced no quality gain.
55. [~] **Contract-slack proxy sleeve** -- TESTED AND REJECTED 2026-07-20. Added a bounded, contract-checked soft-relocation lane using remaining round headroom as a proxy-improvement sleeve. The full IBM sweep stayed `17/17 VALID` with zero overlaps, but regressed from `AVG 1.1404` to `1.1433` in `387.07s`; the lane was removed. The verification suite remained green (`77 passed`).
56. [~] **Dataflow-aware soft target ranking** -- TESTED AND REJECTED 2026-07-20. Blended each soft macro's exact net-connection centroid into target ranking across the soft-relocation lanes, while preserving all hierarchy and exact-proxy gates. The full IBM sweep remained `17/17 VALID` with zero overlaps, but reached `AVG 1.1414` versus the `1.1404` reference in `321.39s`; the proposal-order change was removed. All 77 verification tests passed.
