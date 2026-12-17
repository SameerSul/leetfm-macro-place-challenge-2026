# VivaPlace — Architecture and Design Flow

## Overview

[`MacroPlacer.place()`](../src/placer/pipeline/macro_placer.py) minimizes
`wirelength + 0.5 × density + 0.5 × congestion` subject to legality and
hierarchy limits. It selects the lowest exact proxy among passing seeds.
Grouped DREAMPlace is required. See [setup and the API](../SETUP.md) and
[benchmark results](../README.md).

[Source constants](../src/utils/constants.py) control the solver, search
quotas, per-pass time limits and telemetry. A repeated pass continues while
its latest retained gain exceeds `HIER_PLATEAU_PROXY_GAIN` and budget remains.
The constructor accepts `seed`, `event_sink` and `dreamplace_sample_every`
as keyword arguments. Diagnostic runners set constants in isolated processes.

## Flow

```mermaid
flowchart TD
    A[Netlist and initial positions] --> B[Infer hierarchy and soft roles]
    B --> C[Grouped DREAMPlace and hard legalization]
    C --> D[Select the lowest legal seed that passes hierarchy checks]
    D --> E[Build regions and assemble small leaves]
    E --> F[Relocate, decompress, transfer and swap]
    F --> G[Repair soft clusters and fill low-congestion regions]
    G --> H[Audit and restore a valid checkpoint if needed]
    H --> I[Free-soft density relief and cluster tiles]
    I --> J[Spatial ranking and up to 16 exact candidates]
    J --> K[Eight guided sweeps with the same model]
    K --> L[Repair contacts and verify float32 macro centers]
```

The [hierarchy pipeline](#hierarchy-pipeline) describes each stage. The
following rules govern changes to membership, geometry and accepted scores.

- **Hierarchy.** Connectivity and useful instance paths define leaves and
  one parent/child level. Geometry can reinforce a structural edge. Soft
  macros can belong to a leaf or bridge multiple leaves. Explicit paths can
  define rigid bundles. Routing groups never acquire ownership.
- **Seeds.** Legalization reserves fixed obstacles first. Up to two bounded
  [Re²MaP-inspired](REFERENCES.md) rounds freeze one additional eligible
  2–16-hard-macro leaf each. The separate initial-anchor repair freezes two
  to four distributed leaves when grouped DREAMPlace fails the contract
  despite beating the legalized initial seed by at least 15%. Repair of a
  mandatory seed missing one component must preserve 95% of its displacement.
- **Islands.** After small-leaf assembly, explicit leaves and inferred
  leaves with confidence at least 0.65 receive strict movement boxes and
  per-leaf spread, span and neighbor impurity limits. Medium confidence
  allows wider limits. Low confidence is advisory.
- **Ownership.** Adjacent leaves in the same retained parent can exchange
  macros or transfer connected groups. Preserve at least one hard macro
  per source leaf. Require the full staged contract, exact gain of at least
  0.00035 and density-plus-congestion gain of at least 0.0005. On success
  rebuild the graph and regions, then run one bounded same-cluster repair.
  On rejection restore membership, positions and graph roles.
- **Void relocation.** Interior corridors and canvas edges can accept
  aligned bands, complete 2–12-hard-macro leaves with up to 32 owned soft
  macros, or residual soft units. Band shifts use 25%, 50% or 75% of the
  opening. Graph followers move 55% per hop for up to three hops. Reject
  projected occupancy above 78%. Test up to 96 exact states with minimum
  gains of 0.0001 for hard moves and 0.00005 for soft-only moves.
- **Return.** Check float32 bounds, fixed positions, hard legality and
  hierarchy on the returned floor. Restore a legal checkpoint on failure
  and raise if none passes. The final passes use private scoring state.
  The shared rollback scoring-cache issue remains open.

## Live diagnostics architecture

The [visualizer](../src/visualizer/README.md) starts the placer in a separate
process. Its optional event sink sends placement deltas, scores, checkpoints
and rollbacks through a bounded queue. The consumer writes schema-v1 JSONL
before rendering, so pausing the dashboard preserves the trace. Replay
supports partial traces and H.264 export. The [IBM10 example](../src/visualizer/README.md#launch)
includes a recorded trace and video from an earlier run.

By default, live mode bypasses the DREAMPlace position cache to show
optimizer motion. The bridge converts sampled lower-left positions to
macro centers. Scores remain marked stale until the next exact checkpoint.
A malformed frame disables progress decoding without failing placement.
Use `--use-dreamplace-cache` for evaluator-style caching. The evaluator
runs without Qt or trace events.

## Spatial transformer refinement

One [bundled checkpoint](../src/placer/learning/spatial_0.pt) runs on CUDA
when available and otherwise on CPU. The [encoder](../src/placer/learning/hierarchy_transformer.py)
uses attention within each component. [Spatial attention](../src/placer/learning/spatial.py)
queries the nearest 16 stationary rectangles at each moved macro's current and proposed
positions, including unconnected macros in other partitions. Distances, relative
positions and shared nets affect ranking. They never create hierarchy edges.

1. [Rank complete moves](../src/placer/learning/refinement.py) from one
   snapshot after cluster tiles. Score at most 16 admitted in-region moves.
   Check the clamped snapshot for islands that fail spread or bounding-box
   span. Reject a trial immediately if it leaves the hard members of any
   such island unchanged. Neighbors outside an island affect impurity, so
   impurity alone cannot trigger this shortcut. Survivors still undergo
   full admission checks. Rejections do not consume the scoring quota.
   Keep the best legal improvement above 1e-6. If none wins, return the
   validated clamped baseline or revalidate the selected seed if necessary.
2. [Refine the floor](../src/placer/learning/margins.py) at radii 2, 0.5, 4,
   0.25, 1.5, 0.125, 3 and 0.0625 routing cells, in order. Rebuild the field
   and rank complete moves at each sweep. Margins guide the search with a
   squared excess penalty of 1e-5. Fixed macros, bridges, rigid groups,
   ownership, canvas bounds and active hierarchy limits stay protected.
   In sweeps seven and eight, skip singleton targets identical to the live
   source position at API precision. Keep the ordered sources and all scales.
3. Update provisional routing and density as moves accumulate. Split failing
   patches and keep only subsets with fresh exact gains above 1e-6. Finalize
   copies at sweeps six and eight (`HIER_MARGIN_CHECKPOINTS`). Repair rounded
   contacts and check both corner and center overlap tests in one compiled
   scan of every hard pair at float32 precision. Search uses corner checks
   alone so a rounded contact can reach the repair step. Corrections at
   sweep six leave the search trajectory unchanged.
4. Compare the legal starting floor and eligible checkpoints using
   `compute_proxy_cost` on float32 tensors with a separate PlacementCost
   instance. The loader copies the pristine evaluator through an in-memory
   serialization round trip before installing any search patches. Checkpoint
   scoring consumes this independent copy once. If the copy is unavailable,
   it loads a fresh evaluator from disk. Keep the earlier placement unless the evaluator gain exceeds
   1e-6. Rebuild the search score and synchronize the graph on the winner.
   The final legality and hierarchy audit applies to the returned placement.

Telemetry separates `final_transformer_refinement` from
`spatial_margin_sweeps`. The latter records each radius, incremental trials,
proposed and retained moves, score, corrections and timing. The sweep rows
describe the search trajectory. `selected_sweep` (zero for the start),
`evaluator_scores` and `checkpoint_s` describe selection separately.
The pass and final audit keep the winner's internal score. The initial
16-candidate allowance applies only to the first stage. See the
[model record](HIERARCHY_EXPERIMENTS.md) and [current results](PROGRESS.md).

### Trial scoring and audits

Every sweep constructs a fresh scorer from the retained floor. The netlist
owns the macro-to-net index. Sequential scorers transfer the prepared pin
tables, their scratch buffers and the CUDA trial engine. This leaves each
scorer with its own positions, wirelength, occupancy and smoothed routes.
The next device batch refreshes the live baseline. This reuse is local to
one netlist and leaves checkpoint restore behavior unchanged.

The [route builder](../src/placer/routing/apply.py) counts fanouts and pins
for the touched nets, then fills compact pin and fanout arrays in a compiled
loop. This preserves net order within each fanout and pin order within each
net. These tables contain no candidate coordinates or trial scores.

The [CPU scorer](../src/placer/scoring/incremental.py) removes the source
once per batch. A Numba loop routes each target and gathers pin positions
directly from the touched nets. Singleton trials smooth only affected
horizontal columns and vertical rows. Hard trials retain the scalar order
of occupancy additions and subtractions. Compound moves score the entire
unit together, combining the old and new routing bounds and merging changed
density and congestion values with the unchanged sorted tails. Commits
invalidate these tails. Group trials use scratch grids and do not commit
intermediate member positions.

The sweep computes bounds, stationary masks and margin penalties together
for one- and two-member units. Larger bundles keep the original NumPy
reduction order. For one target that exactly exchanges two committed
centers, the CPU uses the corresponding hard–hard, hard–soft or soft–soft
swap scorer. A compiled kernel applies blockage for one or two rectangles
in the same overlap and boundary-correction order as the general scatter.

Soft CPU batches reuse the combined smoothed demand and hard blockage
outside the affected strips. After the source is removed, every candidate
can only add occupancy. For batches of at least three targets, the scorer
uses the positive kth-largest baseline occupancy as a lower bound for the
top-k tail, keeping all ties. It reads this tail once per batch, then updates
its values and adds any new contenders from cells touched by each target.
A nonpositive cutoff keeps the full reduction.
The full reducer checks winning gains and reruns the entire batch for near
ties or threshold decisions within 1e-10. The search still tests every
eligible target. Other callers use the full reducer directly.

Regional CPU swaps accumulate touched-net wirelength while routing the
trial pins, using the same pin and net order. They reuse the scorer's
workspace for the raw routes, bounds, wirelength and trial blockage grids.
Each scored prefix still uses the live committed baseline.

The hierarchy audit computes owned-soft distances by cluster and uses a
compiled point-to-segment distance for bridges. Void search stops its
rectangle scan at the first conflict. Both preserve the existing thresholds.

### CUDA refinement

The [CUDA ranker](../src/placer/learning/cuda_ranking.py) runs when the main
process can load CUDA Python bindings and NVRTC for a compatible GPU. The
[spatial kernels](../src/placer/learning/spatial.cu) select cold destinations
and swap partners, compute incident-edge costs, and find the nearest 16
stationary rectangles at both endpoints. Equal distances retain macro index
order. On CPU the candidate rows are stably grouped before the compiled
neighbor scan so it excludes every member of each move. Shared nets include
high-fanout nets. NumPy packs complete relocations and swaps by partition,
checks rounded bounds and removes duplicates in proposal order. Feature construction, inference and
stable sorting run on the GPU. The eight sweeps share adjacency, net membership
and attention buckets. Positions, fields and candidate features refresh each
sweep. CPU proposal generation and packing remain available independently
of the model device.

During the eight sweeps, the frozen 32-wide, two-head float32 ranker uses
one CUDA Graph per floor for the fixed-size hierarchy encoder. The first
call warms the encoder and the second captures it. Precomputed valid rows
remove data-dependent indexing during capture. The variable-sized candidate
head runs outside the graph. Two kernels combine endpoint feature construction
with query/key dot products and gather weighted values directly from the
node projections. The geometry projection and softmax still run in PyTorch.
Group and move means use ordered segments to avoid nondeterministic atomic
addition. The initial 16-candidate pass uses eager inference. The checkpoint,
training path, search order rules and acceptance gates are unchanged.

[Incremental CUDA trials](../src/placer/scoring/cuda_trials.py) score multiple
targets for one hard, soft or compound source, or one prepared swap prefix,
against the same committed placement. The [kernels](../src/placer/scoring/trials.cu)
compute touched-net HPWL, routes with duplicate cells collapsed, hard blockage,
smoothed congestion and occupancy. For grids up to 2,304 cells one CUDA
block per candidate reduces both tails in float64. Each of 256 threads
holds up to 18 keys, enough for both routing directions. Byte histograms
locate each cutoff. The block sums the values above it and the required
number of ties. Larger grids use PyTorch top-k. The scoring batch and
the CPU commit order are unchanged.
Each scorer keeps topology on the device. After a commit the next CUDA
batch refreshes positions, routes and occupancy from pinned memory. Unchanged
hard blockage stays on the device. Each route cell is normalized once
before the smoothing window reads it. Singleton CPU preparation overlaps GPU scoring.
Between commits only the wirelength total and moves need an update.
Singleton batches use a 24-row CUDA Graph for short batches and a 38-row
graph (`CUDA_TRIAL_REPLAY_TARGETS`) for up to 32 local probes, four axis
shifts and two cold destinations. Unused rows repeat
the last live target and are excluded from results and quotas. Larger batches,
compound moves and swap prefixes use ordinary launches. Sources still commit
in order on the CPU. Near ties
and decisions within 1e-10 of the sweep threshold use the reference scorer.
The CPU reducer also checks provisional winners so last-bit differences in
predicted gains cannot reorder patch splits. Singleton preparation and
rollback preserve the rounding of the CPU density
grid, including scalar trial additions and subtractions.

The CPU handles batches below 12 targets or 24,000 target–grid-cell pairs
(`CUDA_TRIAL_MIN_TARGETS`, `CUDA_TRIAL_MIN_CELLS`). Margin sweeps additionally
use CPU trial scoring below 2,304 grid cells (`CUDA_SWEEP_MIN_GRID_CELLS`).
This cutoff leaves CUDA ranking and regional swaps enabled. A compiled CPU
scan checks singleton and grouped hard targets against live float32 corners.
All moving members are at their proposed positions during each group check.
The CPU scorer also handles fractional
routing weights, weights outside the exact atomic sum range, nets above 96
pins and grids below ten cells. The fresh float32 proxy and all legality and
hierarchy gates remain authoritative. Sweep telemetry includes `cuda_ranking`
and `cuda_trials`. The latter counts GPU evaluations, including targets
subsequently checked on CPU. Regional swaps also report `cuda_trials`.
The [IBM and NG45 retest](PROGRESS.md#cuda-refinement) records trial counts,
independent float32 rescoring and hierarchy checks for all 21 designs.

## Main Components

| Path | Role |
|---|---|
| `src/main.py` | Evaluator entrypoint. Exposes the local `MacroPlacer` adapter for evaluator class discovery. |
| `src/utils/constants.py` | All tunable hierarchy constants (see appendix below). |
| `src/placer/pipeline/macro_placer.py` | Production flow entrypoint; raises if `_hierarchy_floorplan()` cannot run. |
| `src/placer/pipeline/hierarchy_floorplan.py` | The hierarchy pipeline itself: seed portfolio, region relief, swaps, and coldspot cleanup. |
| `src/placer/local_search/cluster_seed_assembly.py` | Bounded small-leaf hard/owned-soft compaction and whole-leaf slot exchange with structural, contract, and exact-proxy gates. |
| `src/placer/pipeline/hierarchy_context.py` | Shared `PlacementState`, `PassContext`, `PassResult`, `PlateauTelemetry` used across pipeline stages. |
| `src/placer/local_search/hierarchy_model.py` | Inferred hierarchy: active clusters, one parent/child level, soft roles, graphs, region builders. |
| `src/placer/local_search/location_graph.py` | Persistent macro/cluster topology with live coordinates, sizes, ownership, adjacency, cluster centroids/bounds, graph-hop, and spatial-box queries. |
| `src/placer/local_search/soft_hierarchy.py` | Confidence-calibrated soft bundles: explicit instance paths can be active; flat-netlist connectivity and affinity remain diagnostic evidence. |
| `src/placer/local_search/hierarchy_quality.py` | Complete hierarchy vector, including cached-JIT stable nearest-four impurity selection. |
| `src/placer/local_search/clusters.py` | Hard-cluster derivation, oversized-cluster splitting, region-box primitives. |
| `src/placer/local_search/relocation.py` | Hard and soft relocation used by region-locked relief and post-swap polish. |
| `src/placer/local_search/hierarchy_swaps.py` | Region-bounded hard-hard, hard-soft, soft-soft swap relief. |
| `src/placer/learning/` | Transformer inference, shared proposals and bounded final exact-gated refinement. |
| `src/placer/local_search/cluster_tile_rearrange.py` | Final directional tile attribution and bounded joint assignments within immutable leaf/child partitions. |
| `src/placer/local_search/cluster_decompress.py` | Exact-gated decompression of hot hierarchy blobs. |
| `src/placer/local_search/adjacent_cluster_transfer.py` | Transactional graph-adjacent swaps, relocations, ownership transfer, exact component gating, and post-transfer intra-leaf repair. |
| `src/placer/local_search/region_expand.py` | Expands hot cluster regions toward colder congestion bands. |
| `src/placer/local_search/lsmc_explore.py` | Coldspot kick candidate generation. |
| `src/placer/local_search/fields.py` | Congestion/coldspot fields used by relocation and coldspot tightening. |
| `src/placer/local_search/plateau_telemetry.py` | Buffered schema-v2 pass-yield telemetry with run/revision provenance. |
| `src/placer/scoring/exact.py` | Exact TILOS proxy wrapper. |
| `src/placer/scoring/incremental.py` | Incremental scorer for relocation, swaps, and complete mixed hard/soft group moves, including cached-JIT bbox smoothing and batched density tails. |
| `src/placer/legalize/spiral.py` | Hard-macro legalization, with cluster-consecutive order support. |
| `src/dreamplace_bridge/` | ICCAD04 pb/plc → Bookshelf, cluster grouping injection, DREAMPlace launcher, read-back. |
| `scripts/dreamplace/` | Pinned source/toolchain bootstrap, CUDA-12 CUB patch, and native-extension preflight. |
| `scripts/analyze_plateau_telemetry.py` | Provenance-filtered pass-yield aggregation and conservative skip-candidate report. |
| `src/eda_io/` | Standard EDA file I/O; converts inputs to the same benchmark object. |

## Hierarchy Pipeline

### 1. Cluster Derivation

Balanced graph splitting uses Numba to sum affinity weights for groups
of 32 through 1,024 members. The temporary matrix uses local member slots
and occupies at most 8 MiB. It is discarded after the split. Both smaller
and larger splits use the direct dictionary path. Both paths preserve
set traversal, Python's version-specific float summation and the original
candidate tie order. The canonical hierarchy graph remains unchanged.

`HierarchyModel.build()` derives hard-macro clusters from RTL instance-path
prefixes when macro names carry useful coverage (e.g. NG45), otherwise from
low-fanout net connectivity. Oversized bridge-connected flat clusters are
selectively split toward a target leaf size. If flat connectivity instead
collapses nearly all hard macros into one component, bridge-soft evidence is
mathematically unavailable because every soft has only one current owner. That
narrow topology is refined by cosine-connected hard-to-soft affinity vectors
from shared low-fanout nets. Tiny fragments merge into their strongest
positive-affinity group; if the affinity partition is inconclusive, a stricter
partial hard-graph cut is the fallback. The result remains inferred evidence,
not an explicit IP tag, and multi-component designs retain the bridge-evidence
rule. Soft macros are classified as
**owned** (one cluster dominates their connectivity, so they move with that
cluster) or **bridge** (comparable affinity to multiple clusters, so they get
a region spanning the clusters they connect). Direct soft-role evidence accepts
fanout up to 16 even though hard-cluster construction remains at fanout 8. The
wider role net must still contain an anchored hard cluster; geometry and
unanchored soft-only connectivity cannot assign an owner. When soft names themselves carry
useful slash-separated RTL paths, the deepest useful shared prefix creates a
high-confidence soft bundle. Explicit bundles take precedence over owner or
bridge-signature evidence during compound soft relocation; flat `Grp_*`
benchmarks do not form compounds from owner/bridge roles. A second diagnostic
layer builds a soft-only graph from repeated low-fanout shared nets and retains
only mutually strong components of at most 16 soft macros. These connectivity communities are
scored against common owned/bridge hard-cluster affinity. Combined evidence is
assigned deterministic `high` (≥0.90), `medium` (≥0.75), or `low` confidence.
Only explicit instance-path membership is high confidence and can form a
compound relocation group. Flat-netlist connectivity plus hard affinity is
limited to medium/low confidence: it continues to determine individual owned/
bridge regions and proposal evidence, but is not proof that the soft macros are
one IP.
Oversized split eligibility counts unique bridge softs per flat hard component;
evidence from another component cannot authorize a split.

Each placement call also creates one persistent `LocationAwareGraph` and stores
it on `HierarchyModel.location_graph`; the same object is exposed as
`plc._location_graph` and `benchmark._location_graph` for diagnostics. A macro
node has a stable placement index, PLC module index, name, hard/soft role, size,
active leaf, retained child/parent identifiers, bridge memberships, and weighted
low-fanout macro adjacency. A cluster node contains hard and owned-soft members
plus live centroid/bounding-box geometry. The graph and `HierarchyModel` share
one canonical active-leaf edge list; neighbor maps are projected on demand. Dense
NumPy placement arrays remain authoritative for scoring. The orchestration layer
synchronizes the graph at seed selection, before and after final survivor
search, after every retained void move, and after final audit rollback. Node
objects retain identity across synchronization and `revision` increases after
each committed snapshot. Consumers can query `cluster_of()`, `neighbors()`,
`macros_in_box()`, or `graph_hop_profile()` without reconstructing topology.
Each analyzed revision derives leaf area/utilization/free capacity, four-sided
whitespace, congestion/density heat, internal/external demand, geometric
frontiers, destination affinity, and cut delta. It also attributes routing to
internal, cross-leaf, bridge-soft, unowned-soft, and boundary-pair demand. The
same state grows connected frontier bundles, directs decompression waves,
constructs live capacity-directed regions, and orders final legalization from
boundary seeds through graph followers to interiors. Bounded checkpoints keep
positions, hierarchy roles, proxy components, and accepted-transfer history;
the dashboard consumes a JSON-safe graph payload for replay.

Hard ownership changes rebuild the shared active edge list from cached eligible
net endpoints with the same full-net weighting used during hierarchy inference.
Soft ownership changes do not affect the hard graph. Retained-child and parent
edge lists remain separate projections because they encode different hierarchy
levels. The decompressor has no private topology fallback; it requires the
persistent macro graph.

The model separately retains one additional hierarchy level without changing
the active clusters sent to DREAMPlace. Path-tag designs keep the nearest
useful ancestor prefix above the selected leaf depth. If oversized-connectivity
refinement already split a flat component, that original component becomes the
parent of its active leaves. Otherwise, an active cluster with at least 12 hard
macros may be bisected exactly once when both children contain at least four
hard macros. The bisection graph starts with weighted low-fanout hard-hard
edges and hard connections through the same soft macro. Initial
hard/soft proximity reinforces those edges; a Gaussian macro-area neighborhood
estimates local density, while placed low-fanout net span and endpoint demand
estimate routing pressure. These physical signals cannot create an edge where
there is no structural connection. The resulting split is retained only when
its raw structural cut is at most 0.20, within-child mean distance improves by
at least 10%, and combined confidence is at least 0.54. No child is recursively
split. Parent and child layers each receive their own labels, hard/soft roles,
cluster graph, confidence, regions, reference vector, and six-component limits.
The final audit records both layers. Small-leaf assembly runs once before
island freezing. Region relief proceeds directly to cluster decompression.
The final tile and transformer passes preserve the leaf and child partitions.

### 2. Grouped DREAMPlace

`utils.constants.DREAMPLACE_GPU = True` runs fresh DREAMPlace solves on the first
visible CUDA GPU; `False` (the default) keeps CPU execution. The setting is independent of the main
process's CUDA detection and applies to ordinary and recurrent seeds. CUDA
cache keys add a backend suffix, while existing CPU cache keys remain valid.
Cache hits report their backend and skip the subprocess on either setting.
Grouping, BB updates, legalization, and all seed/final hierarchy gates are the
same. The [backend diagnostic](../test/diagnostic/run_dreamplace_cuda_comparison.py)
records bridge elapsed time and the solver's placement, optimizer and
initialization timings when the log supplies them. These timers overlap.
See the [paired solver checks](PROGRESS.md#cuda-refinement) for the CPU default.

`run_dreamplace()` accepts `cluster_groups` and `group_weight`; the bridge
adds synthetic clique nets among each cluster's hard and soft members so
DREAMPlace's global placement pulls each subsystem together. DREAMPlace is
required — there is no proxy-only fallback. Runtime availability is a real
subprocess import probe using the Python ABI that compiled DREAMPlace, including
representative native density, HPWL, and boundary ops plus the DREAMPlace 4.1
BB-Nesterov optimizer used by this stage. The bridge sets `macro_place_flag=1`
and `use_bb=1`. At each global-placement update, DREAMPlace uses the short
Barzilai-Borwein step
`alpha = (s^T y) / (y^T y)`, where `s` is the change in reference position and
`y` is the corresponding gradient change. This is a scalar inverse-Hessian
approximation that scales the Nesterov step from observed curvature without
forming or storing a Hessian. A non-positive BB step falls back to the predicted
Lipschitz step. A clean checkout can reproduce the local CUDA 12.1 build with
`scripts/dreamplace/bootstrap.sh all`. The bootstrap pins Python 3.10.20 and
all installed Python dependencies, plus 113 toolchain archives with checksums
in [environment-linux-64.lock](../scripts/dreamplace/environment-linux-64.lock).
Preflight checks the installed toolchain against this same lock.
The bootstrap initializes its own source repository even
inside the parent checkout and supports fresh or recorded local source revisions.
The CUDA-12 CUB patch, runtime-fixes patch, and progress patch are applied before
building. The runtime patch captures existing zero-filler handling, the optional
NCTUgr construction guard, and RUDY logging from the configured install; it does
not enable area adjustment or restore the retired seed experiment. Native
rebuild fixes explicitly instantiate the greedy-legalizer template. CUDA headers and link-time library
search paths point to the pinned environments, avoiding local symlinks and host
CUDA contamination. The HeteroSTA archive is checksum-verified before building.
`scripts/dreamplace/bootstrap.sh preflight` checks patches, source/install
agreement, exact Python dependencies, the ABI and CUDA build, native imports,
and BB-Nesterov support. Custom source/build directories propagate through every
patch and check. See [SETUP.md](../SETUP.md) for reproduction commands and the
build-environment exceptions to constants-only placement settings.
BB and cache reads are fixed production behavior rather than runtime-gated
options. A bounded Zhang-Hager non-monotone Armijo trial was evaluated on
ibm04 and ibm10, regressed DREAMPlace seed quality on both, and was removed;
the original comparison is in `d9c8c74:docs/PROGRESS.md`.

### 3. Seed Portfolio Selection

Grouped DREAMPlace is one candidate seed among several: legalized
`initial.plc`, up to two recurrent hierarchy prototypes, and an explicit-tag-only
route-channel candidate. The ordinary initial
candidate is explicitly hierarchy-aware: clusters and members legalize
consecutively in low-fanout connectivity-pressure × area order. The reference
`initial.plc` is legalized before any immutable limit is built. Before scoring
each seed, the pipeline checks float32 box corners. If a rounded edge crosses
the canvas, it clamps movable centers at API precision, preserving the original
float64 coordinates on unchanged axes. Seed selection requires hard legality
as well as the hierarchy contract. This keeps both the initial audit checkpoint
and the search floor usable for later restores. Each scored candidate records a
richer hierarchy vector covering mean and worst hard-cluster spread,
nearest-neighbor cluster impurity, weighted inter-cluster edge stretch,
owned-soft distance, and bridge-soft corridor distance. Each vector component
must remain within its independent absolute-or-relative slack from the
legalized reference. Non-mandatory alternatives whose immutable hard
components already fail are rejected before exact scoring. A recursive
prototype that fails this prefilter ends its branch before freezing another
leaf. This heuristic can miss a later recovery. A failure at the subsequent
full contract check still allows the prototype to supply anchors. Production first
removes every candidate that fails the immutable component contract, then
selects the lowest exact proxy, breaking exact ties by stable candidate name.
Hierarchy composite and headroom remain diagnostic values; neither can promote
a higher-cost seed. The former hierarchy-band/headroom modes and their runtime
switch are removed. The selected seed becomes the reference for the same
six-component contract at pass checkpoints and final rollback.
If no legal candidate satisfies the component contract, selection fails closed.
A mandatory candidate that has lower exact proxy than the selected seed and
misses exactly one component is a repair candidate. Production deterministically
interpolates it toward the authoritative passing reference, legalizes each
trial, and bisects the passing boundary. Only a repair that retains at least
`HIER_SEED_CONTRACT_REPAIR_MIN_FRACTION=0.95` of the source displacement is
exact-scored and returned to the ordinary selector. This guard rejected broad
IBM03/13 projections that changed the search basin; IBM09's accepted fraction
was `0.99609375`.
Single-component soft-affinity refinement adds one reference rule to avoid
compounding contract slack: when raw `initial.plc` is already in bounds and
overlap-free and its legalized form satisfies the raw limits, the raw vector
stays authoritative through final rollback. If the raw hard placement is
illegal, it cannot define trustworthy geometry; grouped DREAMPlace becomes the
reference for that topology. Seed telemetry records which reference was used.
Final reports classify evidence coverage as `high` (hard >= 0.75 and soft >=
0.25), `partial` (hard >= 0.25 and soft >= 0.10), or `low`; this is diagnostic
provenance and does not change proxy or hierarchy acceptance gates. Path-tag
clusters are reported as `explicit`, while flat-net connectivity is `inferred`.
The production 15% relative allowance and component absolute allowances were
retained after replay over 31 IBM, NG45, and synthetic final rows. A 10%
relative profile invalidated `ibm18`'s final state and `ibm07`'s selected seed;
a uniform 20% absolute reduction invalidated `ibm08`/`ibm11` finals and the
selected NG45 `nvdla` seed. The active profile therefore has measured real-
design support rather than being inferred from the aggregate composite score.

Soft hierarchy is confidence-tiered after hard labels are final. Tier 1 is the
direct fanout-16 hard affinity. Tier 2 performs exactly two synchronous
soft-to-soft propagation rounds with repeated support, 0.60/0.67 dominance,
and non-propagating bridge results. Tier 3 examines only still-unassigned soft
macros and retains a 2-16 member community only when repeated mutually strong
edges produce identical membership at 0.60 and 0.75 thresholds and a repeated-
edge cut ratio at most 0.35. Tier 2 roles enter the existing owned/bridge
regions and contracts. Tier 3 groups enter grouped DREAMPlace and compound
relocation but do not enter `cluster_softs`, so no soft-only evidence can
manufacture hard ownership or alter the retained hard hierarchy levels.

Neighbor impurity needs only the nearest four clustered hard macros. A cached
Numba kernel therefore keeps a four-entry insertion-ordered selection per
macro instead of materializing and stably sorting an N-by-N distance matrix.
It compares squared distances (the same ordering as Euclidean distance) and
uses the original clustered-row order for equal-distance ties, preserving the
previous stable-sort result.

Synthetic-clearance pair pushes are accumulated by a cached Numba kernel; the
seed update, clipping, legalization, scoring, and selection semantics are
unchanged.

### 4. Cluster-Consecutive Legalization

Hard macros legalize in an order that keeps cluster members adjacent
(largest clusters first, then connectivity-pressure × area within each
cluster, then unclustered macros), followed by a default-order safety pass
to guarantee legality. Each macro's expanding-ring search runs in a cached
Numba kernel with the original lexicographic candidate order, strict overlap
tests, and minimum-displacement tie behavior. It visits the perimeter directly
and skips collision checks once a candidate cannot improve the ring minimum.
Connectivity pressure counts repeated hard pins in net order. Python retains the between-macro
deadline check, and the former vectorized conflict-matrix path remains the
diagnostic reference.

The former constraint-graph candidate used coordinate order and overlap
geometry without hierarchy labels, edges, ownership, or confidence. It was
deleted with its standalone legalizer on 2026-08-11 rather than treating
post-hoc contract eligibility as hierarchy optimization.

### 5. Soft Cleanup

`_soft_relocation_moves()` relocates soft macros by congestion and density.
Soft macros may overlap, so this pass has no legality constraint.

### 6. Region-Locked Relief

`HierarchyModel.hard_regions()` / `soft_regions()` build region boxes per
cluster, expanded toward nearby cold congestion components where available.
Hard and soft relocation inside these regions rank candidates by a
congestion-weighted proposal field plus density; moves that leave the
assigned region are accepted only when the exact-proxy gain clears
`HIER_REGION_ESCAPE_MIN`.

Before a region hard-relocation candidate reaches exact batch scoring, the
pipeline temporarily applies that one move and evaluates the inexpensive
legacy hard-cluster containment metric. Candidates above the selected seed's
hard audit limit are discarded and counted as `hierarchy_rejects`. The rich
six-component contract is still checked after the completed pass, so this
prefilter reduces known-ineligible work without weakening the authoritative
checkpoint. The accepted full sweep rejected 654 candidates this way,
exact-scored 18,637 remaining relocation candidates, and required no hard-
relocation rollback.

For refined single-component graphs with at most 64 hard macros, micro-shift
and hard/soft relocation candidates also pass the complete vector contract
before exact scoring. This retains useful work on the small SRAM-shaped case.
Larger refined graphs use the normal pass checkpoint and final rollback rather
than recomputing the rich vector for every proposal.

Relocation has a default-off structural ordering term
(`HIER_OBJECTIVE_STRUCTURAL_WEIGHT=0.0`) that combines edge clearance, grid
alignment, and local gap penalties. It only reorders proposals; legality,
region, hierarchy-quality, and exact-proxy gates are unaffected.

### 7. Cluster Decompression

`_cluster_decompression_relief()` expands hot clusters inside their regions
to open local routing channels, biasing toward nearby cold congestion
components when present. Candidates re-legalize hard macros, move owned softs
with their cluster, and are accepted only if exact proxy improves while a
composite hierarchy-quality metric (mean radius + bbox spread + crowding
penalty) stays within `HIER_QUALITY_BUDGET`.

### 8. Region-Bounded Swaps

`_region_bounded_swap_relief()` runs hard-hard, hard-soft, and soft-soft
swaps against the same congestion/density proposal field. In-region swaps use
the exact-proxy gate directly; out-of-region swaps must also clear the escape
threshold. Swap scoring uses the `IncrementalScorer` global topology arrays;
prepared prefixes can use the [CUDA scorer](#cuda-refinement). Source
ordering, score quotas and acceptance thresholds apply on both devices.

In the main swap loop, the density field follows the congestion field. After
the last hard move of the density field, a failed hard-island check skips
the remaining soft-soft swaps when a restore checkpoint is available. Soft
swaps cannot repair hard spread, span or nearest-neighbor impurity. The full
round audit still runs, followed by the usual micro-shift logic. Each
`region_swaps` round report records proposed accepts, the skipped leg and
the audit outcome. Restored rounds contribute zero retained swap accepts
even when the subsequent micro-shifts improve the score.

Each swap source preserves its ranked candidate list. Soft-soft swaps filter
both destinations against canvas bounds in one vectorized pass before applying
the remaining quota. Hard-hard batches first
score four candidates, hard-soft batches first score eight, and soft-soft
score twelve. If the first prefix has no acceptable candidate, the scheduler
scores a second prefix of the same size before the untouched remainder. If
either prefix contains the first candidate that clears exact proxy, region, and
hierarchy gates, the untouched suffix is skipped. Otherwise the remainder is
scored as one batch and the original first-winner order is unchanged. Logical score
counts continue to drive the accepted deterministic quota, while telemetry
separately records physical exact work, the skipped suffix count, and accepted
candidate-rank buckets. Hard-hard and hard-soft sources rank and truncate their
candidate lists before running the independent legality kernel, so candidates
that cannot reach exact scoring do not allocate overlap matrices. When graph
masks and deltas are disabled, the same loop also skips their zero-valued array
construction.

When a source schedule reaches beyond its first prefix, the scorer prepares the
source-invariant pair topology and coordinate snapshots once for the complete
stable candidate list. Each prefix receives a view of its candidate rows and a
rebased view of the ragged touched-net offsets. The untouched suffix is still
unprepared for exact field scoring until needed, and any mock/scalar scorer
without the prepared API follows the original batch calls.

Hard-macro widths and heights do not change during the schedule. The pipeline
therefore constructs their two pairwise center-separation matrices once before
the congestion/density rounds and passes the immutable tuple through ordinary
and graph-fallback swap calls. Standalone callers retain a local-computation
fallback.

The incremental scorer keeps raw and smoothed routing grids synchronized after
each trial move. A prepared routing structure caches pin-to-module references,
offsets, topology groups, weights, and scratch buffers. One cached Numba call
gathers current pin cells, applies two-, three-, and high-fanout routes, and
returns the touched bbox without Python buckets or sorting. Horizontal-column
and vertical-row bbox smoothing then uses cached Numba kernels with reusable
prefix buffers. The NumPy formulas remain the diagnostic oracle; both JIT
stages preserve their reference accumulation order and incremental deltas.

Soft-relocation grid IDs first pass through a compiled stable filter that
converts and clips target centers, constructs exact symbolic coordinate keys,
applies the optional region mask, and stamps first-winner duplicates. The
hierarchy callback remains scalar and ordered because it evaluates the rich
contract. Prepared target sets then use a compiled exact wirelength
delta batch. The existing threshold is applied in stable proposal order before
field scoring; this changes neither candidate order nor acceptance semantics.
Surviving target sets of size two or more use a true batched CPU path. Cached
JIT loops build per-target routing grids, touched bboxes,
wirelength, and density occupancy without mutating committed scorer state;
the congestion and density tail reductions then operate over the batch. The
congestion grids are disposable after reduction, so their float64 rows use
in-place `ndarray.partition` and avoid a second full batch copy while retaining
the evaluator's exact top-five-percent sum. The density reducer is itself a
cached Numba kernel that retains the scalar nonzero filtering, tiny-grid mean,
and top-tail partition semantics. Scalar trials remain the one-target path and
the parity oracle.

Soft-soft swap sets sharing one endpoint no longer build or flatten one routing
structure per endpoint pair. The JIT loop consumes sorted touched-net ids and
the scorer's global net starts, lengths, weights, pin references, and offsets.
It packs selected pin cells once per old/new state, applies two-pin, three-pin,
then high-fanout routes in evaluator order, and performs the exact
remove/swap/add sequence. The committed routing, smoothing, density, and
position caches remain read-only until the existing scalar commit method
accepts a winner.

Swap tail reduction is baseline-plus-delta rather than full-result-grid. For
congestion, a candidate recomputes only H columns and V rows in the route bbox
plus cells whose hard blockage changed; the reducer combines those values with
the highest unchanged baseline values before the exact top-five-percent sum.
For density, four rectangle deltas define every affected cell, and the same
merge recovers the scalar nonzero/top-ten-percent semantics. Raw routing trial
grids remain batched, but the former full congestion-value and density-result
matrices are gone. The sorted baseline values and density summary are cached
until a commit mutates routing, blockage, or occupancy state; every hard,
soft, swap, and multi-move commit invalidates that cache.

Two further memory/parallel experiments remain deliberately absent. Fusing
hard-blockage construction into one reducer scratch regressed IBM04 and IBM12,
and unbounded candidate-row `prange` launched 22 workers for thousands of
small batches, exhausting IBM18's 20s phase guard after 32,498 candidates
instead of completing 69,152 in 8.51s. Productive parallelism would require a
coarser schedule boundary, not parallel reduction inside each small batch.

Hard-hard and hard-soft sets sharing one hard endpoint also use exact batched
scoring. Candidate-specific hard-blockage grids reproduce the reference
remove/swap/add order, including top-row and right-column correction terms,
while prepared route, wirelength, and density kernels evaluate the full set.
Scalar scoring remains the one-candidate/fallback oracle. Cross-design parity
was exact to floating-point roundoff (maximum `2.22e-16`) and every committed
scorer cache remained unchanged during batch trials.

### 9. Post-Swap Polish

The 40-second region guard ends after regional swaps. Later passes start
their own clocks so a busy region search cannot consume the repair budget.
At most one plateau escape runs (4 seconds), either before micro-shifts
or after compound soft relocation. Micro-shifts have 8 seconds and compound
relocation has 4 seconds.

Strong soft repair has 12 seconds and two rounds. A plateau adds 4 seconds
and one round within the same 40,000-score quota. Each lane stops on audit
restoration or weak retained gain. A qualifying medium-sized design may
continue for up to 6 seconds after sufficient retained gain. In post-swap
schedule events, `has_spare` reports available quota and `min_spare_s` is zero.
The end-to-end runtime can rise when earlier passes use the full region budget.

### 10. Coldspot Tightening

The search ranks opportunities by congestion gap, open cold-cell capacity
and displacement. It refines one whole-cluster kick per selected opportunity
using the first low-congestion anchor. It moves a hot cluster and its owned or bridge soft macros
toward a low-congestion window, legalizes the hard macros, then tests swaps
and relocations inside a border expanded through adjacent open cells.
Commit requires exact proxy gain and the hierarchy-quality budget. If no kick
wins, the same local search can run on the existing floor. Weak opportunities
and repeated dry rounds skip that fallback. The separate micro-shift replay
can improve the floor even when no kick wins.

`coldspot_work` reports direct and follow-up micro-shift gains and times
separately. Direct work includes the fallback. Its nested fallback counters
and per-round candidate counts, original winning proposal rank (one-based),
gain and timing help identify unproductive work.

### 11. Final Audit and Bounded Relief

Post-coldspot replay, eligible small-design polish, and hard-clear void
relocation feed the final exact score directly. The finalizer
keeps the lowest exact-scored legal checkpoint that passes the hard hierarchy
budget, all six component limits, per-leaf island limits, and any active
parent/child contract. Terminal disjoint-envelope packing and both repair
replays are removed: envelope intersections alone do not violate macro legality.
There are no terminal exemptions for edge stretch, impurity, or soft distance.

Small-design polish repeats a complete round only when its audited gain
exceeds both the polish minimum and the plateau threshold. An empty round
also stops. The trace reports started rounds, completed gains and plateau
stops. Void relocation records scores tried, elapsed time, accepted gain
and the winning score's one-based index across the pass for each round.
An empty winner means the round retained no move.

After checkpoint selection, one bounded density lane can move only free soft
macros. It excludes every active, child, and parent owner/bridge role, every
retained or evidenced soft bundle, fixed soft macros, and any soft macro on a
multi-pin net with a hard endpoint. The existing regional relocation operator
tests at most 64 candidates from 16 hot sources and four targets per source.
The search has a two-second guard; scorer setup and final verification are
additional bounded work. A fresh scoring transaction evaluates the actual
float32 baseline and candidate through the same `clamp_in_bounds()` helper
used by the API return, and the complete contract must pass. A gain
above 0.000001 is required; otherwise the original coordinates survive.
Protected coordinates retain their original internal precision. The subsequent
cluster-tile pass requires a fresh exact improvement over this result.

The final cluster-tile pass builds a temporary attribution of the evaluator's
directional congestion tail, hard blockage, and density tail. Incident nets
include external endpoints; routing pressure can therefore belong to a macro
whose footprint is far from the hot tile. The existing canonical location graph
connects small patches inside one leaf/child partition. It never changes
ownership, hierarchy edges, or confidence. Fixed and bridge macros remain
frozen, and eligible complete explicit soft bundles move rigidly.

Each of at most four patches contains two to four units, capped at 32 macros.
Bounded enumeration ranks joint assignments to the current slots and up to two
cold tile centers. The rank is a proposal heuristic; hard legality, center
regions, the complete hierarchy contract, and exact mixed-group scoring decide
acceptance. There are at most 16 exact trials per patch and 64 overall. Search
uses at most three seconds of unused void relocation allowance; fresh
baseline/winner scoring and final reporting are additional bounded work.
The winner passes the API bounds clamp in float32 and fresh full scoring before
commit, with a required gain above 0.000001. A failed check restores the input.

The retained coordinates enter [spatial transformer refinement](#spatial-transformer-refinement).
The placer runs all eight sweeps even if the initial ranking keeps the
baseline or restores the selected seed. It recomputes the final hierarchy
audit and returns the verified macro centers.

### 12. Plateau Telemetry

The hierarchy flow always buffers schema-v2 pass-level telemetry: proposed and
retained proxy/accepts, audit rollback and violations, discarded gain, scorer
rebuild time, elapsed time, accept rate, plateau flag, run id, code revision,
process id, dirty-worktree flag, and a deterministic scoped worktree
fingerprint. Seed creation/prescore, cache lookup, coldspot work, full exact
scores, and final audits are separate stage events. The outer orchestration also
records mutually exclusive setup, seed-portfolio, hierarchy-search, coldspot,
and post-coldspot phases plus `hierarchy_floorplan_total` and
`placer_api_total` boundaries. Exact-scored seed
candidates and the final placement also emit structured
`hierarchy_contract_audit` events containing vectors, limits, margins,
violations, coverage, and provenance. The default output is
`ml_data/plateau_telemetry/plateau_telemetry.jsonl`;
The `utils.constants.HIER_PLATEAU_TRACE_PATH` constant can redirect it. `scripts/analyze_plateau_telemetry.py` filters the
remaining scheduling telemetry by run, revision, worktree fingerprint, or
benchmark, reports aggregate retained yield and conservative skip candidates,
prints stage timing with `--stages`, and summarizes exact-score limits,
per-benchmark distributions, and exhaustion with `--quotas`. Every pass row
records its exact quota, usage before and after the invocation, and whether the
limit was exhausted. Passes with no exact-scored candidates
report gain-per-score as `n/a`, never as an artificial infinite yield.
`--coverage` reconciles the five exclusive phases to the floorplan and API
boundaries. On the accepted IBM sweep they cover at least 99.86% of every API
call: 297.33s inside `MacroPlacer.place()` versus 318.55s for the complete
evaluator command, exposing 21.22s of external load/final-score overhead.
`scripts/analyze_hierarchy_contract.py` separately aggregates per-component
headroom, relevant-row counts, allowance utilization, coverage/provenance
cohorts, and failures. It can replay alternative relative and per-component
absolute slacks without changing production. NG45 audit rows use their design
names (`ariane133`, `ariane136`, `mempool_tile`, and `nvdla`) even though their
source directories share the leaf name `output_CT_Grouping`.

The synthetic runner also emits `hierarchy_truth_audit` rows from cluster labels
preserved by `generate_benchmarks.py`. These are independent accuracy checks,
not production acceptance gates. The current ten-design sweep passes all ten.
The previously failing `syn03_sram` case now recovers its four truth groups
exactly (purity, pair precision, and recall all `1.0`) and improves proxy
`4.3964 -> 4.3257`; this is structural recovery rather than looser slack.

### 13. Deterministic Exact-Score Quotas

Wall-clock deadlines remain safety guards, but the high-volume region,
interleaved, plateau, compound, and strong/medium repair operators stop at
deterministic work ceilings first. Repeated region rounds consume one shared
pass allowance. Regional hard-hard, hard-soft, and soft-soft swaps likewise
share one allowance, so no swap type receives unbounded work. The next stable
candidate batch is sliced to the remaining allowance without changing
candidate or commit order.

| Pass | Exact-score ceiling |
|---|---:|
| region hard relocation | 2,600 |
| region soft relocation | 24,000 |
| small-leaf seed assembly | 64 |
| interleaved soft repair | 4,096 |
| regional swaps | 72,000 |
| regional-swap graph fallback | 100 |
| plateau escape, first / post | 5,000 / 7,000 |
| compound soft relocation | 60 |
| strong / medium soft repair | 40,000 / 2,048 |

These ceilings were derived from attributable accepted-run maxima with modest
headroom. The IBM and NG45 validation sweeps preserved every preceding score.
Only IBM interleaved soft repair reached a ceiling, on ibm11 and ibm17, where
the reference already scored exactly 4,096 candidates. An intentionally
aggressive binding profile regressed ibm11 and was not promoted.

## Scoring and Legality

Candidate island checks request only spread, bounding span, and nearest-neighbor
impurity. Each phase reuses its most recent result for identical hard coordinates,
sizes, cluster membership and selected cluster IDs on the same canvas. Soft
terms in the hierarchy vector are recomputed. Final reporting computes all
island metrics afresh. Reporting-only fragmentation, owned-soft p90, and foreign intrusion
remain in seed/final diagnostics. The limits and acceptance rules are unchanged.
The void survivor shares initial interior/edge geometry between its two lanes
and obtains each soft routing unit's nets from the scorer's cached incident-net
union, preserving net/pin accumulation order and lane-specific filtering.

Mixed hard/soft group scoring reuses the sparse swap congestion reducer and
retained grid snapshots. A compiled density scratch transaction removes all old
rectangles, then adds all new rectangles in the original order; changed values
merge with the cached unchanged density tail. It leaves committed occupancy and
smoothed routing untouched, and retains scalar scoring for tiny grids or the
diagnostic NumPy fallback. Commits and complete final audits remain unchanged.

- Fixed macros stay fixed.
- Hard macros must not overlap.
- All macro centers must be in bounds (`_clamp_in_bounds()` runs on every
  returned placement).
- Soft macros may overlap.

Exact proxy scoring drives evaluator reports, the initial hierarchy score
measurement, and every accept gate listed above (relocation, decompression,
swaps, coldspot tightening). `PlacementState` carries hard positions, soft
positions, and the current exact proxy through the pipeline; pass results
are returned as structured `PassResult` trace payloads.

## Verification

```bash
uv run python -m compileall -q src
uv run python test/verification/_verify_region_escape_gate.py
uv run python test/verification/_verify_score_region_swaps.py
uv run python test/verification/_verify_coldspot_kick.py ibm10
uv run --with pytest python -m pytest test/verification/ -q
uv run --with pytest python -m pytest test/eda_io/ test/visualizer/ -q
uv run evaluate src/main.py -b ibm10
uv run evaluate src/main.py --all
uv run evaluate src/main.py --ng45
```

## Configuration

[Source constants](../src/utils/constants.py) define the active settings.
`HIER_PASS_BUDGETS` holds candidate and exact-score limits. A zero counter
means unlimited. `HIER_PLATEAU_TRACE_PATH` sets the telemetry destination.
`HIER_TRANSFORMER_CHECKPOINT` selects the bundled model. Its architecture must
match the configured heads, hop buckets and spatial features. The ordered
radii and soft-margin penalty are `HIER_MARGIN_RADII` and `HIER_MARGIN_WEIGHT`.

## Retained performance diagnostics

`test/diagnostic/profile_hierarchy_splits.py` compares production with
the Python reference and the original dense CPU experiment on captured
inputs. All partitions and cut ratios must match.
`replay_gpu_soft_refinement.py` replays exact-gated soft proposals.
`run_dreamplace_cuda_comparison.py --capture-final` captures their inputs and
compares backends. These remain offline diagnostics. Earlier GPU studies are archived in
`d9c8c74:docs/PROGRESS.md`.
