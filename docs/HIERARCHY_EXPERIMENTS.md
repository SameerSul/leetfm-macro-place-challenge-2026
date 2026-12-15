# Spatial transformer

VivaPlace uses [one frozen model](../src/placer/learning/spatial_0.pt) for
both the initial ranking and all eight sweeps. See [architecture](ARCHITECTURE.md#spatial-transformer-refinement)
for the algorithm and [current results](PROGRESS.md) for scores and timing.

## Model record

- Checkpoint format `spatial-trial-v1`, arm `spatial`, training order 0.
- SHA-256 `da2e14fa8f3ffadd195f766150f52cfb7eee7b68e6efda0b0c162f0a5a6a1c87`.
- Training used IBM02, 03, 04, 07, 08, 09, 11, 12, 13, 15, 16 and 17.
- Reused validation covered IBM01, 06, 10, 14 and 18. The four NG45 designs
  were excluded from fitting and have also been evaluated before.
- No new fitting took place when the eight sweeps became the default.
  The full benchmark is a retest. Report the nine designs outside training
  separately when assessing transfer.

## Evidence for spatial attention

The original matched trial fit a hierarchy control and a spatial model for
each of two training orders. Each fit used 80 epochs, 12 updates per epoch
and Adam at 0.003. Both spatial models beat their matched controls and
the prior ranker by more than 1e-6 mean validation proxy. The table covers
a single ranking pass on the five validation floors with up to 16 admitted
candidates each. All 35 placements passed scalar, legality and contract checks.

| Mean exact proxy | Order 0 | Order 1 |
|---|---:|---:|
| Previous ranker | 1.2288026199 | 1.2288026199 |
| Matched hierarchy control | 1.2288485529 | 1.2288413147 |
| Spatial transformer | **1.2286776350** | 1.2287066344 |
| Spatial with unconnected neighbors masked | 1.2287255157 | **1.2287001812** |

Masking unconnected neighbors replaced 51 of 80 admitted slots for order 0
and 45 of 80 for order 1. The sign of the proxy effect differed between
orders. Attention to nearby macros can change the search order, but these
runs do not establish a consistent gain from unconnected neighbors alone.

## Reproduction and interpretation

The production loader checks the checkpoint digest, architecture and tensor
values. Ordinary placement needs only the bundled checkpoint. The following
tools use archived inputs and labels for offline research.

- [Label collection and replay](../test/diagnostic/run_hierarchy_gnn.py)
  checks exact gains, saved capture identity and train/validation exclusions.
- [Matched spatial training](../test/diagnostic/train_hierarchy_spatial.py)
  uses the fixed split and two training orders. Never use the benchmark
  retest as a source of new fitting labels.
- [Spatial replay](../test/diagnostic/run_hierarchy_spatial.py) compares
  the archived control and spatial models. With the original trial directory,
  `--candidate` reports neighbors, shared nets and the signed logit change
  from masking each neighbor. A logit change measures ranking influence.
  Only the external scorer establishes proxy improvement.

## Retired experiments

Consensus, reinforcement learning, global ownership search and unit-policy
variants have been removed from the active tree. The retained spatial model
does not rely on their checkpoints. The original methods, selection decisions,
negative results and data lineage remain in Git at
`d9c8c74:docs/HIERARCHY_EXPERIMENTS.md`. Archived training and validation
records retain their original splits and thresholds.
