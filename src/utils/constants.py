"""Source constants for hierarchy placement and isolated diagnostics."""

# Runtime choices are source constants; process environment overrides are ignored.
CUDA_DEVICE = "cuda:0"
REQUIRE_CUDA = False
ALLOW_NUMBA_FALLBACK = False
DREAMPLACE_GPU = False
HIER_DIAGNOSTIC_NO_DEADLINES = False
HIER_VISUALIZER_USE_CACHE = False
RELOC_PROPOSE_LOG = False
HIER_PLATEAU_TRACE_PATH = "ml_data/plateau_telemetry/plateau_telemetry.jsonl"
HIER_PLATEAU_TRACE_RUN = ""

# Shared transformer/proposal settings; training-only names retain their HIER_GNN prefix.
HIER_GNN_WIDTH = 32
HIER_GNN_COLD_TARGETS = 2
HIER_GNN_SWAP_NEIGHBORS = 4
HIER_GNN_EXACT_K = 16
HIER_GNN_EPOCHS = 80
HIER_GNN_DEVICE = "cpu"
HIER_GNN_LEARNING_RATE = 0.003
HIER_GNN_FOLDS = 4
HIER_GNN_RANK_ANCHORS = 16
HIER_GNN_RANK_WEIGHT = 0.0
HIER_TRANSFORMER_HEADS = 2
HIER_TRANSFORMER_EXACT_HOPS = 8
HIER_TRANSFORMER_HOP_BUCKETS = 20
HIER_TRANSFORMER_PAIR_LIMIT = 2_000_000
HIER_TRANSFORMER_CHECKPOINT = "ml_data/hierarchy_training_update/20261126/experiment/binary_control/models.pt"
HIER_TRANSFORMER_EXACT_K = 16
HIER_RL_ACTIONS = 16
HIER_RL_STEPS = 4
HIER_RL_EPISODES = 20
HIER_RL_LEARNING_RATE = 0.0001
HIER_RL_REWARD_SCALE = 1000.0
HIER_RL_ENTROPY_WEIGHT = 0.001
HIER_RL_GRAD_NORM = 1.0
HIER_RL_STOP_LOGIT = -2.0
HIER_RL_BASELINE_RATE = 0.2
HIER_RL_SEED = 0
HIER_RL_TRIAL_EPOCHS = 20
HIER_RL_TRIAL_SEEDS = (0, 1)
HIER_RL_TRIAL_STATES = 3
HIER_RL_TRIAL_MIN_GAIN = 1e-6
HIER_RL_TRIAL_EPISODES = 4
HIER_RL_REPLAY_BATCH = 4
HIER_RL_REPLAY_UPDATES = 1
HIER_RL_CRITIC_LR = 0.001
HIER_RL_TARGET_RATE = 0.02
HIER_RL_PPO_EPOCHS = 4
HIER_RL_PPO_CLIP = 0.2
HIER_RL_GAE_LAMBDA = 0.95
HIER_RL_GEN_UNITS = 4
HIER_RL_GEN_GRID = 5
HIER_RL_GEN_REPAIR = (1.0, 0.5, 0.25, 0.125, 0.0)
HIER_RL_GEN_STD = 0.15
HIER_RL_GEN_VIEWS = 4
HIER_RL_GEN_EPOCHS = 40
HIER_RL_GEN_TEACHER_GROUPS = 16
HIER_RL_GEN_PRETRAIN_LR = 0.001
HIER_RL_GEN_LATENCY_RATIO = 0.8
HIER_RL_GLOBAL_DESTINATIONS = 2
HIER_RL_GLOBAL_TRANSFER_GAIN = 0.005
HIER_RL_CROSS_FRESH_SEED = 20261128
HIER_RL_FIX_QUERY_CHUNK = 8192
HIER_RL_ENDPOINT_PIN_PAIRS = 262144  # Offline endpoint projection working-set bound.
HIER_RL_FIX_BATCH = 128
HIER_RL_FIX_STATES_BATCH = 8
HIER_RL_FIX_PROPOSALS = 64
HIER_RL_FIX_EXPLORE = 32
HIER_RL_FIX_JOINT_PROPOSALS = 16  # Offline matched atomic/compound proposal coverage.
HIER_RL_FIX_DATA_UPDATES = 160  # Matched offline independent-state continuation trial.
HIER_RL_FIX_KL = 0.02
HIER_RL_FIX_BACKTRACKS = 4
HIER_RL_FIX_NOISE = 0.25
HIER_RL_FIX_RANK_WEIGHT = 0.0  # Offline admitted-gain ranking trial; prior fitting stays unchanged.
HIER_RL_FIX_ADMITTED_GAIN = False  # Offline loss-target trial; signed-gain fitting stays default.
HIER_RL_FIX_HARD_NEGATIVES = 0  # Offline targeted negative sampling; zero preserves uniform rows.
HIER_RL_FIX_NET_FEATURES = 12
HIER_RL_FIX_TOPOLOGY_PAIRS = 32_000_000  # Per component and total cached training layout pairs.

# Maximum net fanout considered as hierarchy signal when forming hard clusters.
CLUSTER_MAX_FANOUT = 8
# Minimum shared low-fanout net count required to merge two hard macros.
CLUSTER_MIN_EDGE = 2
# Prefer explicit slash-separated instance-path hierarchy when benchmark macro
# names provide it. This auto no-ops on flat-name IBM benchmarks.
HIER_TAG_PREFIX_MAX_DEPTH = 5
HIER_TAG_PREFIX_MIN_GROUP = 2
HIER_TAG_PREFIX_MIN_COVERAGE = 0.25
HIER_SOFT_TAG_PREFIX_MAX_DEPTH = 5
HIER_SOFT_TAG_PREFIX_MIN_GROUP = 2
HIER_SOFT_TAG_PREFIX_MIN_COVERAGE = 0.25
HIER_SOFT_BUNDLE_MAX_FANOUT = 8
HIER_SOFT_BUNDLE_MIN_SHARED_NETS = 2
HIER_SOFT_BUNDLE_EDGE_RATIO = 0.60
HIER_SOFT_BUNDLE_MAX_SIZE = 16
HIER_SOFT_BUNDLE_HIGH_CONFIDENCE = 0.90
HIER_SOFT_BUNDLE_MEDIUM_CONFIDENCE = 0.75
# Flat clusters above this hard-macro fraction are eligible for selective splitting.
HIER_OVERSIZE_CLUSTER_START_FRAC = 0.40
# Eligible oversized clusters are recursively split until leaves are below this fraction.
HIER_OVERSIZE_CLUSTER_TARGET_FRAC = 0.15
# Small tolerance for accepting integer-sized leaves near the target fraction.
HIER_OVERSIZE_CLUSTER_TARGET_TOL = 1.10
# Minimum flat bridge-soft count required before selective oversized splitting is allowed.
HIER_OVERSIZE_CLUSTER_MIN_BRIDGE_SOFTS = 5
# Minimum child size accepted from oversized hierarchy bisection.
HIER_OVERSIZE_CLUSTER_MIN_SIZE = 6
# Maximum cut/total edge-weight ratio accepted for oversized hierarchy bisection.
HIER_OVERSIZE_CLUSTER_MAX_CUT_RATIO = 0.45
# A flat netlist can collapse into one component, making bridge-soft evidence
# impossible because every soft has only one possible hard-cluster owner. In
# that narrow case, allow only strongly separated graph cuts and keep partial
# refinement even when recursion cannot reach the ordinary target leaf size.
HIER_SINGLE_COMPONENT_SPLIT_MIN_COVERAGE = 0.90
HIER_SINGLE_COMPONENT_SPLIT_MIN_SIZE = 4
HIER_SINGLE_COMPONENT_SPLIT_MAX_CUT_RATIO = 0.20
# Minimum cosine similarity between hard-to-soft low-fanout affinity vectors.
# This signal is used only by the single-flat-component refinement fallback.
HIER_SINGLE_COMPONENT_SOFT_COSINE = 0.25
# Exact per-candidate rich-vector checks are reserved for small refined graphs;
# larger designs retain the normal pass checkpoint and final rollback audits.
HIER_SINGLE_COMPONENT_CANDIDATE_GUARD_MAX_HARD = 64

# DREAMPlace group attraction weight for cluster grouping constraints.
HIER_GROUP_WEIGHT = 8
# Re²MaP-inspired recurrent prototypes. Each round freezes one complete,
# movable, high-confidence leaf from the preceding legal prototype and reruns
# grouped DREAMPlace for the remainder. Both results remain ordinary portfolio
# candidates and cannot bypass the hierarchy contract or exact-score ranking.
HIER_RE2MAP_RECURSIVE_SEEDS = 2
HIER_RE2MAP_MAX_LEAF_HARD = 16
# Preserve the distributed legalized-initial basin while grouped DREAMPlace
# re-optimizes the remainder. The anchors are selected from the strongest
# leaves, then spread across the canvas by deterministic farthest-first choice.
HIER_INITIAL_RECURRENT_MIN_LEAVES = 2
HIER_INITIAL_RECURRENT_MAX_LEAVES = 4
HIER_INITIAL_RECURRENT_MIN_PROXY_ADVANTAGE = 0.15
# Minimum hard macros required before a hierarchy cluster receives route lanes.
HIER_SEED_ROUTE_CHANNEL_MIN_CLUSTER = 4
# Center-lane half-width as a fraction of the cluster local span.
HIER_SEED_ROUTE_CHANNEL_LANE_FRAC = 0.10
# Fraction of remaining center-lane overlap used as outward push distance.
HIER_SEED_ROUTE_CHANNEL_PUSH_FRAC = 0.35
# Maximum route-channel push as a fraction of the cluster local span.
HIER_SEED_ROUTE_CHANNEL_MAX_SHIFT_FRAC = 0.04
# Repair only a single-component near miss that can retain almost all of the
# lower-proxy candidate. Broader interpolation changed downstream search basins
# even when the repaired seed itself had a lower exact proxy.
HIER_SEED_CONTRACT_REPAIR_MIN_FRACTION = 0.95
# Complete-placement hierarchy vector weights. Lower is better.
HIER_VECTOR_COMPACTNESS_WEIGHT = 0.25
HIER_VECTOR_WORST_SPREAD_WEIGHT = 0.15
HIER_VECTOR_IMPURITY_WEIGHT = 0.20
HIER_VECTOR_EDGE_STRETCH_WEIGHT = 0.15
HIER_VECTOR_OWNED_SOFT_WEIGHT = 0.15
HIER_VECTOR_BRIDGE_SOFT_WEIGHT = 0.10
# Production seed/final hierarchy contract. Seed candidates are compared with
# legalized initial.plc; final states are compared with the selected seed.
# Distance terms are canvas-normalized, and impurity is a [0, 1] fraction.
HIER_VECTOR_CONTRACT_REL_SLACK = 0.15
HIER_VECTOR_CONTRACT_ABS_SLACK = {
    "cluster_compactness": 0.005,
    "worst_cluster_spread": 0.015,
    "neighbor_impurity": 0.05,
    "edge_stretch": 0.015,
    "owned_soft_distance": 0.015,
    "bridge_soft_distance": 0.015,
}

# Per-colour island contract. Explicit hierarchy leaves and inferred leaves at
# or above the strict threshold may not become more scattered, impure,
# fragmented, or interleaved after seed assembly. Medium-confidence leaves keep
# bounded slack; low-confidence evidence remains advisory.
HIER_ISLAND_STRICT_CONFIDENCE = 0.65
HIER_ISLAND_STRICT_RELATIVE_SLACK = 0.25
HIER_ISLAND_MEDIUM_RELATIVE_SLACK = 0.35
HIER_ISLAND_DISTANCE_ABSOLUTE_SLACK = 0.005
HIER_ISLAND_IMPURITY_ABSOLUTE_SLACK = 0.25

# Soft ownership may use slightly wider direct hard-affinity nets than hard
# cluster construction. It remains direct structural evidence: no geometry or
# unanchored soft-only community can manufacture an owner.
HIER_SOFT_ROLE_MAX_FANOUT = 16
# Bounded soft-to-soft propagation extends a direct hard-cluster owner by at
# most two synchronous graph hops. Each inferred role needs repeated low-
# fanout support; ambiguous bridges are retained as corridor evidence but never
# seed another round.
HIER_SOFT_PROPAGATION_MAX_HOPS = 2
HIER_SOFT_PROPAGATION_MIN_SUPPORT = (2, 2)
HIER_SOFT_PROPAGATION_MIN_DOMINANCE = (0.60, 0.67)
# Residual soft-only hierarchy requires the same repeated mutually strong
# community to survive a stricter graph threshold and to have a small weighted
# boundary cut. These groups never alter the hard hierarchy labels.
HIER_SOFT_ONLY_MAX_FANOUT = 8
HIER_SOFT_ONLY_MIN_SHARED_NETS = 2
HIER_SOFT_ONLY_EDGE_RATIO = 0.60
HIER_SOFT_ONLY_STABILITY_EDGE_RATIO = 0.75
HIER_SOFT_ONLY_MAX_CUT_RATIO = 0.35
HIER_SOFT_ONLY_MAX_SIZE = 16

# Weak inferred parent models have produced no retained IBM moves. Skip their
# whole-child search while retaining explicit and strong inferred models.
HIER_INFERRED_CHILD_SEARCH_MIN_CONFIDENCE = 0.65
# Congestion-heavy proposal ranking. Exact proxy remains the accept gate.
HIER_PROPOSAL_CONGESTION_WEIGHT = 2.5
HIER_PROPOSAL_DENSITY_WEIGHT = 1.0
# Keeps congestion-weighted proposal ranking hierarchy-aware. Out-of-region
# targets can still compete, but only when their field relief beats the best
# in-region relief by this fraction of the active proposal-field span.
HIER_PROPOSAL_OUTSIDE_RELIEF_MARGIN = 0.08

# Minimum exact-proxy gain required to accept hard propose-all relocation.
HIER_RELOC_PROPOSE_MIN_GAIN = 0.0005

# Assembly pass for ordinary small leaf clusters, which are not served by the
# retained-parent child operator. It jointly compacts 2-8 hard macros, pulls
# their directly owned soft macros inward, and may shift the group slightly
# toward structurally adjacent leaves. Every retained state must improve both
# hierarchy composite and exact proxy while passing the complete contract.
HIER_SMALL_CLUSTER_CONSOLIDATION_BUDGET_S = 4.0
HIER_SMALL_CLUSTER_CONSOLIDATION_MAX_SCORED = 64
HIER_SMALL_CLUSTER_CONSOLIDATION_MIN_HARD = 2
HIER_SMALL_CLUSTER_CONSOLIDATION_MAX_HARD = 8
HIER_SMALL_CLUSTER_CONSOLIDATION_MAX_SOFT = 16
HIER_SMALL_CLUSTER_CONSOLIDATION_TOP = 8
HIER_SMALL_CLUSTER_CONSOLIDATION_SLOT_TOP = 10
HIER_SMALL_CLUSTER_CONSOLIDATION_SCALES = (0.92, 0.84)
HIER_SMALL_CLUSTER_CONSOLIDATION_SHIFT_FRACTIONS = (0.0, 0.25)
HIER_SMALL_CLUSTER_CONSOLIDATION_SOFT_SCALES = (0.75, 0.50)
HIER_SMALL_CLUSTER_CONSOLIDATION_MIN_STRUCTURAL_GAIN = 0.000001
HIER_SMALL_CLUSTER_CONSOLIDATION_MIN_PROXY_GAIN = 0.00001

# Topology-aware internal leaf floorplanning. The pass preserves the existing
# hierarchy partition while using the original nets to place internal neighbors,
# external-facing boundary macros, demand-scaled routing whitespace, and owned
# soft affinity barycentres inside immutable colour-island boxes after the main
# congestion-search trajectory has completed.
HIER_INTERNAL_FLOORPLAN_BUDGET_S = 6.0
HIER_INTERNAL_FLOORPLAN_MAX_SCORED = 96
HIER_INTERNAL_FLOORPLAN_MIN_HARD = 2
HIER_INTERNAL_FLOORPLAN_MAX_HARD = 16
HIER_INTERNAL_FLOORPLAN_MAX_SOFT = 32
HIER_INTERNAL_FLOORPLAN_TOP = 8
HIER_INTERNAL_FLOORPLAN_MAX_FANOUT = 32
HIER_INTERNAL_FLOORPLAN_UTILIZATIONS = (0.65, 0.55, 0.45)
HIER_INTERNAL_FLOORPLAN_TRANSFORMS = ("identity", "swap", "flip_x", "flip_y")
HIER_INTERNAL_FLOORPLAN_BOUNDARY_RATIO = 0.35
HIER_INTERNAL_FLOORPLAN_CHANNEL_FRAC = 0.04
HIER_INTERNAL_FLOORPLAN_MIN_PROXY_GAIN = 0.00001
# Final whole-leaf relocation into capacity-safe gaps bounded by large hard
# macros. The graph centroid chooses the external-facing position inside each
# gap; full hierarchy/island and exact-proxy gates remain authoritative.
HIER_VOID_RELOCATION_BUDGET_S = 15.0
HIER_VOID_RELOCATION_MAX_SCORED = 96
HIER_VOID_RELOCATION_MAX_ACCEPTS = 4
HIER_VOID_RELOCATION_LARGE_AREA_PCT = 70.0
HIER_VOID_RELOCATION_MIN_GAP_CELLS = 2
HIER_VOID_RELOCATION_MAX_VOIDS = 96
HIER_VOID_RELOCATION_MAX_HARD = 12
HIER_VOID_RELOCATION_MAX_SOFT = 32
HIER_VOID_RELOCATION_TOP_CLUSTERS = 10
HIER_VOID_RELOCATION_MAX_EXPAND_HARD = 48
HIER_VOID_RELOCATION_MAX_EXPAND_SOFT = 96
HIER_VOID_RELOCATION_TOP_EXPAND_CLUSTERS = 12
# Boundary macros take the full outward void shift. Low-fanout graph neighbors
# follow for three hops at a decaying amplitude, leaving progressively wider
# spacing toward the newly occupied boundary.
HIER_VOID_RELOCATION_GRAPH_TAPER_MAX_HOPS = 3
HIER_VOID_RELOCATION_GRAPH_TAPER_DECAY = 0.55
HIER_VOID_RELOCATION_MAX_UTILIZATION = 0.78
HIER_VOID_RELOCATION_SOFT_COMPACT_SCALE = 0.65
HIER_VOID_RELOCATION_MIN_FIELD_DROP = 0.01
HIER_VOID_RELOCATION_MIN_GAIN = 0.0001
HIER_VOID_RELOCATION_SOFT_MIN_GAIN = 0.00005
HIER_VOID_RELOCATION_ROUTING_MAX_FANOUT = 16
HIER_VOID_RELOCATION_ROUTING_MAX_COHORT = 8
HIER_VOID_RELOCATION_ROUTING_TOP_COHORTS = 12
HIER_VOID_RELOCATION_ROUTING_TOP_SINGLETONS = 16

# One retained parent layer above the active leaf partition. The child operator
# rigidly translates one complete leaf (including owned softs) inside its parent
# footprint and exact-scores only contract-passing, hard-legal final states.
HIER_SUBCLUSTER_RELOCATION_BUDGET_S = 4.0
HIER_SUBCLUSTER_RELOCATION_MIN_SPARE_S = 12.0
# Each eligible production cluster receives at most one strict graph bisection.
HIER_SUBCLUSTER_MIN_PARENT_HARD = 12
HIER_SUBCLUSTER_MIN_CHILD_HARD = 4
HIER_SUBCLUSTER_MAX_CUT_RATIO = 0.20
# One-level flat-name inference strengthens low-fanout hard connectivity with
# shared-soft affinity, initial-placement proximity, local macro-area density,
# and a gridless routing-pressure estimate. Geometry cannot create an edge by
# itself; it can only reinforce already connected hard/soft structure.
HIER_SUBCLUSTER_SHARED_SOFT_WEIGHT = 0.75
HIER_SUBCLUSTER_SPATIAL_PROXIMITY_WEIGHT = 1.0
HIER_SUBCLUSTER_SPATIAL_PRESSURE_WEIGHT = 0.50
HIER_SUBCLUSTER_SPATIAL_NEIGHBORS = 8
HIER_SUBCLUSTER_SPATIAL_MAX_SOFT_DEGREE = 24
HIER_SUBCLUSTER_SPATIAL_MIN_COMPACTNESS_GAIN = 0.10
HIER_SUBCLUSTER_SPATIAL_MIN_CONFIDENCE = 0.54
HIER_SUBCLUSTER_RELOCATION_TOP_CHILDREN = 4
HIER_SUBCLUSTER_RELOCATION_TOP_SWAPS = 4
HIER_SUBCLUSTER_RELOCATION_MAX_HARD = 64
HIER_SUBCLUSTER_RELOCATION_MAX_SOFT = 32
# Fallback target compaction before affected-only legalization. Rigid motion is
# always tried first.
HIER_SUBCLUSTER_RELOCATION_COMPACT_SCALE = 0.90
HIER_SUBCLUSTER_RELOCATION_COLD_PCT = 35.0
HIER_SUBCLUSTER_RELOCATION_MAX_COMPONENTS = 4
HIER_SUBCLUSTER_RELOCATION_MIN_COMPONENT_CELLS = 4
HIER_SUBCLUSTER_RELOCATION_ANCHORS = 2
HIER_SUBCLUSTER_RELOCATION_SHIFT_FRACTIONS = (0.5, 1.0)
HIER_SUBCLUSTER_RELOCATION_MIN_FIELD_DROP = 0.02
# A retained child move activates the multilevel contract for every later pass,
# so require more headroom than an ordinary leaf-local plateau move.  The
# 0.00005 plateau threshold accepted a 0.000068 ibm08 move whose tighter later
# contract cost 0.0053 at finalization; 0.0001 rejects that trajectory while
# retaining the independently beneficial NG45 move.
HIER_SUBCLUSTER_RELOCATION_MIN_GAIN = 0.0001

HIER_SUBCLUSTER_GRAPH_PRIORITY_WEIGHT = 0.20

# Final-only exact scoring for compound moves of related soft macros. Candidate
# members preserve their relative layout and must remain inside their individual
# hierarchy regions; the rich-vector contract is checked before exact scoring.
HIER_COMPOUND_SOFT_BUDGET_S = 4.0
HIER_COMPOUND_SOFT_MIN_SPARE_S = 5.0
HIER_COMPOUND_SOFT_TOP_GROUPS = 4
HIER_COMPOUND_SOFT_GROUP_SIZE = 6
HIER_COMPOUND_SOFT_COLD_PCT = 35.0
HIER_COMPOUND_SOFT_MAX_COMPONENTS = 4
HIER_COMPOUND_SOFT_MIN_COMPONENT_CELLS = 4
HIER_COMPOUND_SOFT_ANCHORS = 2
HIER_COMPOUND_SOFT_SHIFT_FRACTIONS = (0.25, 0.5, 1.0)
HIER_COMPOUND_SOFT_MIN_FIELD_DROP = 0.02
HIER_COMPOUND_SOFT_MIN_GAIN = 0.00005

# Pass-level candidate/accept/gain/time telemetry is emitted for plateau analysis.
# Rows are buffered and flushed once per benchmark / process exit.
# Budget-aware and component-aware scheduling use telemetry and exact proxy snapshots.
# If normalized congestion dominates density by this margin, preserve budget
# for soft/coldspot cleanup and allow strong-soft repair to run even when
# plateau telemetry is ambiguous.
HIER_COMPONENT_CONG_DOMINANCE = 0.10
# Minimum seconds preserved for strong soft repair and coldspot cleanup when
# congestion still dominates.
HIER_COMPONENT_RESERVED_CLEANUP_S = 12.0
# Accept-rate threshold below which a pass is considered plateaued.
HIER_PLATEAU_ACCEPT_RATE = 0.002
# Proxy-gain threshold below which a pass is considered low-yield.
HIER_PLATEAU_PROXY_GAIN = 0.00005
# When local hard/swap operators plateau, spend a small bonus on soft-only repair.
HIER_PLATEAU_SOFT_REPAIR_BONUS_BUDGET_S = 4.0
HIER_PLATEAU_SOFT_REPAIR_BONUS_ROUNDS = 1
HIER_PLATEAU_SOFT_REPAIR_BONUS_MIN_SPARE_S = 6.0
# Adds a short alternate soft-relocation proposal class after plateaued swaps.
HIER_PLATEAU_ESCAPE_BUDGET_S = 4.0
HIER_PLATEAU_ESCAPE_MIN_SPARE_S = 5.0
HIER_PLATEAU_ESCAPE_SOFT_TOP_K = 384
HIER_PLATEAU_ESCAPE_SOFT_TARGETS = 10
HIER_PLATEAU_ESCAPE_MIN_GAIN = 0.00005

# Stronger exact-gated late soft repair. This spends spare budget on soft
# macros, which can relieve congestion without reopening hard legality.
HIER_STRONG_SOFT_REPAIR_BUDGET_S = 12.0
HIER_STRONG_SOFT_REPAIR_MIN_SPARE_S = 2.0
HIER_STRONG_SOFT_REPAIR_ROUNDS = 2
HIER_STRONG_SOFT_REPAIR_TOP_K = 512
HIER_STRONG_SOFT_REPAIR_TARGETS = 12
HIER_STRONG_SOFT_REPAIR_MIN_GAIN = 0.00005
# Do not start another late lane after the audited retained gain from the current
# lane falls below this deterministic floor. In particular, a weak density lane
# cannot reopen another congestion/density round.
HIER_STRONG_SOFT_CONTINUE_MIN_GAIN = 0.00005
HIER_STRONG_SOFT_REPAIR_WL_PREFILTER = 0.0005
# Scale late soft-relocation candidate quotas for smaller designs. Larger
# designs retain the existing quotas; exact acceptance gates are unchanged.
HIER_SOFT_QUOTA_REFERENCE_MACROS = 1200
HIER_SOFT_QUOTA_MIN_SCALE = 0.50
# Extra soft-only continuation for medium/large congestion cases where the
# normal strong-soft pass is still producing exact proxy gain. This is
# structural, not benchmark-name gated.
HIER_MEDIUM_SOFT_HARD_MIN = 520
HIER_MEDIUM_SOFT_HARD_MAX = 760
HIER_MEDIUM_SOFT_MACRO_MIN = 2200
HIER_MEDIUM_SOFT_MACRO_MAX = 3200
HIER_MEDIUM_SOFT_NETS_PER_MACRO_MIN = 12.0
HIER_MEDIUM_SOFT_NETS_PER_MACRO_MAX = 24.0
HIER_MEDIUM_SOFT_TRIGGER_GAIN = 0.004
HIER_MEDIUM_SOFT_BUDGET_S = 6.0
HIER_MEDIUM_SOFT_MIN_SPARE_S = 2.0
HIER_MEDIUM_SOFT_ROUNDS = 2
HIER_MEDIUM_SOFT_TOP_K = 768
HIER_MEDIUM_SOFT_TARGETS = 14
HIER_MEDIUM_SOFT_MIN_GAIN = 0.00005
HIER_MEDIUM_SOFT_CONTINUE_MIN_GAIN = 0.00005
# Soft-only repair interleaved before hard/soft swap search.
HIER_INTERLEAVED_SOFT_REPAIR_BUDGET_S = 3.0
HIER_INTERLEAVED_SOFT_REPAIR_MIN_SPARE_S = 12.0
HIER_INTERLEAVED_SOFT_REPAIR_TOP_K = 256
HIER_INTERLEAVED_SOFT_REPAIR_TARGETS = 8
HIER_INTERLEAVED_SOFT_REPAIR_MIN_GAIN = 0.00005

# Region-locked hard and soft congestion relief.
# Target packing density used to size cluster region boxes.
HIER_REGION_DENSITY = 0.65
# Optional canvas-fraction margin fallback for region sizing.
HIER_REGION_MARGIN = 0.0
# Local-window half-width fraction for unclustered singleton macros.
HIER_REGION_SINGLETON = 0.05
# Extra region area fraction granted to hot clusters before relief.
HIER_REGION_HEAT_FRAC = 0.04
# Percentile threshold used to decide which clusters are heat-expanded.
HIER_REGION_HEAT_HOT_PCT = 70.0
# Minimum normalized heat scale applied when expanding hot regions.
HIER_REGION_HEAT_ESCAPE_MIN = 0.25
# Directional region expansion toward colder congestion bands.
# Congestion percentile used to select clusters for directional expansion.
HIER_REGION_EXPAND_HOT_PCT = 60.0
# Maximum fractional side expansion applied by congestion-band expansion.
HIER_REGION_EXPAND_FRAC = 0.08
# Number of grid cells sampled on each side when choosing expansion direction.
HIER_REGION_EXPAND_BAND = 3
# Component-aware expansion grows hot hierarchy regions toward contiguous cold
# congestion components rather than only comparing thin side bands.
HIER_REGION_COMPONENT_COLD_PCT = 45.0
HIER_REGION_COMPONENT_MIN_CELLS = 4
HIER_REGION_COMPONENT_MAX_DISTANCE_CELLS = 4
# Weight favoring candidates that stay inside hierarchy regions.
REGION_BIAS = 1.0
# Minimum proxy improvement required for moves that escape their hierarchy region.
HIER_REGION_ESCAPE_MIN = 0.002
# Number of region-relief rounds before final legalization.
HIER_REGION_ROUNDS = 2
# Wall-clock budget for region relief and its nested passes.
HIER_REGION_BUDGET_S = 40.0
# Bridge-soft classification instead of assigning every soft to one owner.
# Relative affinity threshold for classifying soft macros as bridge softs.
HIER_BRIDGE_SOFT_RATIO = 0.6

# Tiny exact-gated hard/soft shifts inside hierarchy regions.
# Maximum grid-cell radius considered by micro-shift polish.
HIER_MICRO_SHIFT_RADIUS = 2
# Number of hottest macros considered by each micro-shift pass.
HIER_MICRO_SHIFT_TOP = 96
# Minimum exact-proxy gain required for a micro-shift move.
HIER_MICRO_SHIFT_MIN_GAIN = 0.00001
# Replays micro-shift polish after region swaps.
# When region swaps run multiple rounds, replay micro-shift after
# each swap round instead of waiting until the full swap pass completes.
# Wall-clock budget for the post-swap micro-shift replay.
HIER_POST_SWAP_MICRO_SHIFT_BUDGET_S = 8.0
# Replays micro-shift polish after coldspot tightening.
# Wall-clock budget for the post-coldspot micro-shift replay.
HIER_POST_COLDSPOT_MICRO_SHIFT_BUDGET_S = 8.0

# Exact-gated decompression of congested hierarchy clusters.
# Stronger opportunity gates for expensive decompression/coldspot
# passes. These gates skip optional passes when the current congestion field has
# too little hot-vs-cold separation to justify spending runtime.
HIER_DECOMPRESS_MIN_FIELD_GAP = 0.08
HIER_COLDSPOT_STRONG_MIN_FIELD_GAP = 0.04
# Wall-clock budget for cluster decompression inside a region-relief round.
HIER_DECOMPRESS_BUDGET_S = 18.0
# Number of cluster-decompression rounds to attempt.
HIER_DECOMPRESS_ROUNDS = 2
# Congestion percentile used to select hot clusters for decompression.
HIER_DECOMPRESS_HOT_PCT = 65.0
# Candidate expansion factors tested when decompressing a hot cluster.
HIER_DECOMPRESS_FACTORS = (1.08, 1.16, 1.25)
# Minimum exact-proxy gain required to keep a decompression move.
HIER_DECOMPRESS_MIN_GAIN = 0.0001
# Maximum allowed degradation in hierarchy-quality score for decompression.
HIER_QUALITY_BUDGET = 0.03
# Composite hierarchy-quality metric weights. Lower quality score is better.
HIER_QUALITY_RADIUS_WEIGHT = 0.75
HIER_QUALITY_BBOX_WEIGHT = 0.20
HIER_QUALITY_CROWD_WEIGHT = 0.05
# Anisotropic decompression toward the colder axis.
# Grid-cell band sampled to choose anisotropic decompression direction.
HIER_DECOMPRESS_ANISO_BAND = 3
# Secondary-axis expansion ratio during anisotropic decompression.
HIER_DECOMPRESS_ANISO_SECONDARY = 0.25
# Bias decompression toward a nearby contiguous cold component while preserving
# the cluster as a local shape instead of splitting the hierarchy group.
HIER_DECOMPRESS_LOCAL_COLD_PCT = 45.0
HIER_DECOMPRESS_LOCAL_MIN_CELLS = 4
HIER_DECOMPRESS_LOCAL_MAX_DISTANCE_CELLS = 4
HIER_DECOMPRESS_LOCAL_SHIFT_FRAC = 0.20
# Cheap decompression feasibility screen. Before legalizing/scoring a candidate,
# estimate whether the proposed cluster bbox has enough unblocked local area.
HIER_DECOMPRESS_FEASIBILITY_MIN_FREE_RATIO = 0.70
HIER_DECOMPRESS_FEASIBILITY_MAX_BLOCKAGE = 0.75

# Dynamic ownership transfer across graph-adjacent hierarchy leaves. A complete
# candidate must improve exact proxy and the density/congestion contribution by
# these sizable floors before ownership changes. One bounded intra-leaf repair
# round follows only after an accepted transfer.
HIER_ADJACENT_TRANSFER_BUDGET_S = 3.0
HIER_ADJACENT_TRANSFER_MAX_INTER_SCORED = 12
HIER_ADJACENT_TRANSFER_MAX_INTRA_SCORED = 8
HIER_ADJACENT_TRANSFER_MAX_INTER_ACCEPTS = 2
HIER_ADJACENT_TRANSFER_MIN_PROXY_GAIN = 0.00035
HIER_ADJACENT_TRANSFER_MIN_DENSITY_CONGESTION_GAIN = 0.0005
# Survivor for legal, hierarchy-safe decompression near misses with
# strongly favorable graph-edge delta. It exact-scores a tiny local hard/soft
# micro-shift pool around moved cluster members; final commit still requires a
# normal exact-proxy gain and audit pass.
HIER_DECOMPRESS_GRAPH_SURVIVOR_MAX_DELTA = -0.01
HIER_DECOMPRESS_GRAPH_SURVIVOR_PROXY_MISS = 0.0015
HIER_DECOMPRESS_GRAPH_SURVIVOR_TOP_HARD = 8
HIER_DECOMPRESS_GRAPH_SURVIVOR_TOP_SOFT = 8
HIER_DECOMPRESS_GRAPH_SURVIVOR_RADIUS_CELLS = 1
HIER_DECOMPRESS_GRAPH_SURVIVOR_MAX_TRIALS = 48
# Advisory hierarchy-graph pressure ordering. These weights only reorder
# existing candidates; exact proxy, hard legality, and hierarchy audit gates
# still decide whether a candidate commits.
HIER_GRAPH_TENSION_DECOMP_WEIGHT = 0.10
HIER_GRAPH_TENSION_COLDSPOT_WEIGHT = 0.10
HIER_GRAPH_TENSION_SWAP_WEIGHT = 0.0
HIER_GRAPH_TENSION_HARD_MIN = 600
HIER_GRAPH_TENSION_HARD_MAX = 1000000
HIER_GRAPH_TENSION_CORRIDOR_SAMPLES = 9
# Region-bounded hard-hard, hard-soft, and soft-soft swap relief.
# Number of region-bounded swap rounds to attempt.
HIER_REGION_SWAP_ROUNDS = 2
# Wall-clock budget for region-bounded swap relief.
HIER_REGION_SWAP_BUDGET_S = 20.0
# Number of hard candidates considered per hard swap source.
HIER_HARD_SWAP_K = 16
# Number of soft candidates considered per soft swap source.
HIER_SOFT_SWAP_K = 48
# Exact-score a short stable prefix first. When that prefix contains the first
# acceptable candidate, the untouched suffix cannot affect the committed move
# and is skipped. Logical score accounting remains candidate-order compatible
# with the deterministic pass quotas.
HIER_SWAP_HARD_EXACT_PREFIX = 4
HIER_SWAP_HARD_SOFT_EXACT_PREFIX = 8
HIER_SWAP_SOFT_SOFT_EXACT_PREFIX = 12
# Minimum exact-proxy gain required for a swap move.
HIER_SWAP_MIN_GAIN = 0.00001
# Optional soft-macro barrier for soft relocation and soft-involving swaps.
# Keep 0.0 for production parity.
HIER_SOFT_BARRIER_GAIN = 0.0
# Minimum congestion-field relief required for a swap move.
HIER_SWAP_MIN_FIELD_RELIEF = 0.0
# Mask-aware swap region checks apply whenever a region mask is available.
# Draw graph-aware swap masks from the strongest graph relations only.
HIER_SWAP_GRAPH_MASK_MAX_EDGES = 0
HIER_SWAP_GRAPH_MASK_PAD_CELLS = 1
# Soft penalty for candidates outside graph-derived swap masks.
# Outside-mask candidates remain legal; they are only ranked with a small
# additional advisory penalty.
HIER_SWAP_GRAPH_MASK_PENALTY_WEIGHT = 0.30
# Graph-edge ranking pressure for swap candidates (diagnostic/rank only).
# Non-negative deltas indicate longer graph edges / worse corridor pressure.
HIER_SWAP_GRAPH_DELTA_WEIGHT = 0.0
# Wall-clock budget reserved for the single-shot masked-pass fallback.
HIER_SWAP_GRAPH_FALLBACK_BUDGET_S = 2.5

# Region-bounded swap relief uses hard-hard, hard-soft, soft-soft,
# congestion-field, density-field, and batched exact scoring paths.

# Adds supplemental candidates after the deterministic prefix when local budget remains.
# Extra hard propose-all relocation candidates exact-checked after the deterministic prefix.
HIER_ADDITIVE_RELOC_EXTRA_TOP_K = 8
# Extra swap candidates per source exact-checked after the deterministic neighbor prefix.
HIER_ADDITIVE_SWAP_EXTRA_K = 4
# Minimum seconds of local pass budget required before spending additive candidates.
HIER_ADDITIVE_MIN_SPARE_S = 2.0

# Final audit of hard-macro clearance using the same tolerance as local legality tests.
HIER_LEGALITY_MARGIN_EPS = 0.05
# Final audit of hierarchy-quality drift versus the selected hierarchy seed.
# The finalizer returns the tracked best valid state when it satisfies this
# budget and the current state does not.
HIER_FINAL_HIER_AUDIT_MAX_DEGRADATION = 0.05

# Proxy-aware coldspot tightening for hot clusters.
# Per-move proxy slack allowed during coldspot tightening.
HIER_COLDSPOT_BUDGET = 0.0
# Total proxy slack allowed versus coldspot baseline.
HIER_COLDSPOT_TOTAL = 0.0
# Minimum exact-proxy gain required to accept a coldspot tightening move.
HIER_COLDSPOT_MIN_GAIN = 0.0001
# Maximum hierarchy-quality degradation allowed during coldspot tightening.
HIER_COLDSPOT_QUALITY_BUDGET = 0.01
# Minimum hot-vs-cold field gap required before coldspot tightening runs.
HIER_COLDSPOT_MIN_FIELD_GAP = 0.02
# Cheap opportunity score required before a coldspot round spends candidate and
# exact-scoring time. The score blends hot-cold relief, open cold capacity, and
# source-to-cold displacement.
HIER_COLDSPOT_OPPORTUNITY_MIN_SCORE = 0.0
# Minimum open cold cells around the selected window before trying a whole-cluster kick.
HIER_COLDSPOT_OPPORTUNITY_MIN_COLD_CELLS = 1
# Stop coldspot tightening after this many generated-but-uncommitted rounds.
HIER_COLDSPOT_MAX_DRY_ROUNDS = 2
# Number of opportunity-ranked clusters tried in one coldspot round.
# Prioritize the hottest component and avoid duplicate exact work per round.
HIER_COLDSPOT_OPPORTUNITY_TOP_CLUSTERS = 1
# Number of coldspot tightening rounds to attempt.
HIER_COLDSPOT_ROUNDS = 8
# Wall-clock budget for coldspot tightening.
HIER_COLDSPOT_BUDGET_S = 30.0
# Refines each coldspot-kick candidate inside a local region before exact gating.
# Fraction of the kicked hard-core max dimension used as local-region pad.
HIER_COLDSPOT_LOCAL_HARD_PAD_FRAC = 0.50
# Minimum local-region pad in grid cells.
HIER_COLDSPOT_LOCAL_MIN_PAD_CELLS = 1
# Maximum local-region pad as a canvas fraction.
HIER_COLDSPOT_LOCAL_MAX_PAD_FRAC = 0.12
# Local hard-hard / hard-soft / soft-soft swap rounds per kicked candidate.
HIER_COLDSPOT_LOCAL_SWAP_ROUNDS = 1
# Hard swap candidates per local source macro.
HIER_COLDSPOT_LOCAL_HARD_SWAP_K = 12
# Soft swap candidates per local source macro.
HIER_COLDSPOT_LOCAL_SOFT_SWAP_K = 24
# Minimum exact-proxy gain that lets soft-only moves leave the local region.
HIER_COLDSPOT_LOCAL_SOFT_ESCAPE_MIN = 0.0025
# Hard relocation hot-source cap inside the local coldspot region.
HIER_COLDSPOT_LOCAL_HARD_RELOC_TOP_K = 24
# Soft relocation hot-source cap inside the local coldspot region.
HIER_COLDSPOT_LOCAL_SOFT_RELOC_TOP_K = 64
# Candidate cold cells considered per local relocation source.
HIER_COLDSPOT_LOCAL_RELOC_TARGETS = 8
# Number of shape-preserving whole-cluster variants generated for each selected
# opportunity-ranked coldspot cluster.
HIER_COLDSPOT_WHOLE_VARIANTS = 5
# Number of distinct low-congestion anchors considered by whole-cluster variants.
HIER_COLDSPOT_ANCHOR_VARIANTS = 3
# Compacting scale used by shape-preserving whole-cluster layouts.
HIER_COLDSPOT_COMPACT_SPREAD = 0.72
# Blend toward the current cluster centroid for lower-displacement candidates.
HIER_COLDSPOT_LOW_DISP_BLEND = 0.45
# Stage G2/G6: use graph-derived cell pools and masks for local hard/soft
# relocation targets. Graph-local fallback runs when coldspot kicks produce no
# accepted move.
# Number of hot clusters considered by graph-local fallback.
HIER_COLDSPOT_GRAPH_FALLBACK_TOP_K = 3
# Remembered cold-cell graph expansion for local coldspot refinement.
# Field percentile used to remember cold cells for adaptive local regions.
HIER_COLDSPOT_MEMORY_COLD_PCT = 35.0
# Maximum grid-cell distance flooded from a cluster box into adjacent cold cells.
HIER_COLDSPOT_ADAPTIVE_MAX_CELLS = 5

# Extra exact-gated late polish for the SA-ratio primary struggle subset shape:
# small hard-macro population, no fixed hard macros, and moderate total macro
# count. This is structural, not benchmark-name gated.
HIER_SMALL_DESIGN_HARD_MIN = 240
HIER_SMALL_DESIGN_HARD_MAX = 420
HIER_SMALL_DESIGN_MACRO_MAX = 1600
HIER_SMALL_DESIGN_BUDGET_S = 14.0
HIER_SMALL_DESIGN_ROUNDS = 2
HIER_SMALL_DESIGN_MIN_GAIN = 0.00005
# Release weak inferred hierarchy regions inside the small-design polish.
# Selection starts from the weakest-k clusters by confidence, keeps only clusters
# below the confidence cutoff, then releases the hottest eligible weak clusters.
HIER_SMALL_DESIGN_RELEASE_CONFIDENCE_MAX = 0.92
HIER_SMALL_DESIGN_RELEASE_WEAKEST_K = 4
HIER_SMALL_DESIGN_RELEASE_MAX_CLUSTERS = 8
HIER_SMALL_DESIGN_RELEASE_ESCAPE_MIN = 0.00005
# Split the small-design pass into a low-connectivity lane and a high-net lane
# for ibm15-like cases. Exact proxy remains the accept gate in both lanes.
HIER_SMALL_DESIGN_HIGH_NETS_PER_MACRO = 24.0
HIER_SMALL_DESIGN_LOW_HARD_TOP_K = 96
HIER_SMALL_DESIGN_LOW_HARD_TARGETS = 20
HIER_SMALL_DESIGN_LOW_HARD_PROPOSE_TOP_M = 24
HIER_SMALL_DESIGN_LOW_SOFT_TOP_K = 256
HIER_SMALL_DESIGN_LOW_SOFT_TARGETS = 10
# Small low-net designs with no releasable weak cluster get more soft/SS
# candidate breadth and less hard-relocation breadth. This targets the shape,
# not a benchmark name, and exact proxy still gates every accepted move.
HIER_SMALL_DESIGN_NO_RELEASE_LOW_NET_HARD_TOP_K = 64
HIER_SMALL_DESIGN_NO_RELEASE_LOW_NET_HARD_TARGETS = 12
HIER_SMALL_DESIGN_NO_RELEASE_LOW_NET_HARD_PROPOSE_TOP_M = 16
HIER_SMALL_DESIGN_NO_RELEASE_LOW_NET_SOFT_TOP_K = 384
HIER_SMALL_DESIGN_NO_RELEASE_LOW_NET_SOFT_TARGETS = 12
HIER_SMALL_DESIGN_NO_RELEASE_LOW_NET_SWAP_SOFT_K = 24
HIER_SMALL_DESIGN_HIGH_HARD_TOP_K = 128
HIER_SMALL_DESIGN_HIGH_HARD_TARGETS = 24
HIER_SMALL_DESIGN_HIGH_HARD_PROPOSE_TOP_M = 32
HIER_SMALL_DESIGN_HIGH_SOFT_TOP_K = 384
HIER_SMALL_DESIGN_HIGH_SOFT_TARGETS = 12
HIER_SMALL_DESIGN_HARD_SWAP_K = 8
HIER_SMALL_DESIGN_SWAP_HARD_K = 8
HIER_SMALL_DESIGN_SWAP_SOFT_K = 16
HIER_SMALL_DESIGN_SWAP_MIN_GAIN = 0.00005
# Cold connected-component pools for small-design relocation target selection.
# The pool builder finds connected low-field grid components, prefers larger and
# colder components, and passes a component penalty into relocation ranking.
HIER_COLD_COMPONENT_PCT = 45.0
HIER_COLD_COMPONENT_MAX_COMPONENTS = 8
HIER_COLD_COMPONENT_MIN_CELLS = 4
HIER_COLD_COMPONENT_SIZE_WEIGHT = 0.35
HIER_COLD_COMPONENT_RANK_WEIGHT = 0.04

# Weight for structural candidate ordering inside hierarchy relocation.
HIER_OBJECTIVE_STRUCTURAL_WEIGHT = 0.0
# Relative weight for edge keep-out structural penalty.
HIER_KEEP_OUT_WEIGHT = 0.2
# Relative weight for grid-alignment structural penalty.
HIER_GRID_ALIGN_WEIGHT = 0.2
# Relative weight for notch-avoidance structural penalty.
HIER_NOTCH_WEIGHT = 0.6
# Enables aggregate profiling of exact proxy scoring calls.
PROFILE_EXACT = False
# Routing congestion uses numba strip application when available. Incremental
# scoring reuses cached congestion fields when available.


# Deterministic per-pass quotas; zero means no quota for that counter.
HIER_PASS_BUDGETS = {
    "region_hard_relocation": {"exact": 2600, "candidates": 0},
    "region_soft_relocation": {"exact": 24000, "candidates": 0},
    "small_cluster_consolidation": {
        "exact": HIER_SMALL_CLUSTER_CONSOLIDATION_MAX_SCORED,
        "candidates": 0,
    },
    "small_cluster_seed_assembly": {
        "exact": HIER_SMALL_CLUSTER_CONSOLIDATION_MAX_SCORED,
        "candidates": 0,
    },
    "internal_cluster_floorplan": {
        "exact": HIER_INTERNAL_FLOORPLAN_MAX_SCORED,
        "candidates": 0,
    },
    "subcluster_relocation": {"exact": 24, "candidates": 0},
    "interleaved_soft_repair": {"exact": 4096, "candidates": 0},
    "region_swaps": {"exact": 72000, "candidates": 0},
    "region_swap_graph_fallback": {"exact": 100, "candidates": 0},
    "plateau_escape_soft_relocation": {"exact": 5000, "candidates": 0},
    "plateau_escape_post_soft_relocation": {"exact": 7000, "candidates": 0},
    "compound_soft_relocation": {"exact": 60, "candidates": 0},
    "strong_soft_repair": {"exact": 40000, "candidates": 0},
    "medium_soft_continuation": {"exact": 2048, "candidates": 0},
    "region_swaps_additive": {"exact": 0, "candidates": 1},
    "final_audit": {"exact": 2, "candidates": 0},
    "final_transformer_refinement": {"exact": HIER_TRANSFORMER_EXACT_K, "candidates": 0},
}
