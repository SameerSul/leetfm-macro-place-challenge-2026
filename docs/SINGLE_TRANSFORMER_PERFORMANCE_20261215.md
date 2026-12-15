# Where placement time went on the single-transformer run

The [21-design benchmark](SINGLE_TRANSFORMER_20261215.md) recorded 2,039.7 seconds
inside initial placement and 6,881.7 seconds across 714 refinement sweeps.
These are elapsed seconds summed across concurrent jobs. They measure work
under contention. They cannot predict wall-clock savings from deleting a pass.

## Refinement

**The second exchange sweep had the lowest immediate proxy return per second.**
Sweep 32 spent 192.4 seconds testing 1,718,213 pairs. It contributed 0.19%
of the total proxy decrease, compared with 0.54% in 187.8 seconds for the
first exchange at sweep 29. Sweep 32 still improved 19 of 21 designs.
**The four dense sweeps were the four longest individual sweeps.** Sweep 20
alone took 303.3 seconds for 0.67% of the gain.

| Sweeps | Work | Summed seconds | Time share | Gain share | IBM gain share | NG45 gain share |
|---|---|---:|---:|---:|---:|---:|
| 1–8 | Initial guided moves | 1,452.9 | 21.11% | 77.99% | 79.07% | 59.94% |
| 9–16 | Repeat of guided radii | 1,608.0 | 23.37% | 6.19% | 6.28% | 4.69% |
| 17–20 | Dense disk search | 1,092.1 | 15.87% | 3.30% | 3.38% | 1.88% |
| 21–24 | Reduced margin penalty | 692.7 | 10.07% | 1.91% | 1.87% | 2.54% |
| 25–26 | First routing probes | 414.4 | 6.02% | 5.80% | 4.99% | 19.25% |
| 27–31 | Routing and first exchange | 1,013.8 | 14.73% | 3.69% | 3.34% | 9.53% |
| 32–34 | Second exchange and final routing | 607.8 | 8.83% | 1.13% | 1.07% | 2.17% |

Gain share divides the sum of consecutive proxy decreases by the total decrease
within each suite or the combined run. The 714 decreases reconcile to the
21 final scores. Later sweeps depend on earlier positions. An intermediate
score may still need the phase-end legality check.

The [refinement timers](../test/diagnostic/run_margin_refinement.py#L397)
attribute 3,785.1 seconds (55.0%) to target search, 2,722.3 (39.6%) to
preparation and ranking, and 374.3 (5.4%) to retention and audit. Ranking
includes scorer setup, feature generation, ordering and routing proposals.
The records cannot isolate transformer inference or individual attention layers.

IBM10 took the longest at 897.3 seconds, followed by IBM17 at 795.5 and IBM14
at 735.9. IBM14 consumed 10.69% of refinement time for 3.59% of the combined
gain. IBM17 recovered from a seed rollback and delivered 15.46% of the gain.

## Initial placement

The seed portfolio took 807.8 seconds, 39.6% of initial placement. This includes
479.6 seconds across 46 recursive DREAMPlace calls. Seven of those candidates
became the selected seed. The first recursive variant took 222.6 seconds over
21 calls and won only Ariane133 and Mempool Tile. Later candidates may depend
on earlier solves. Selection counts alone cannot establish removable work.

| Pass | Summed seconds | Designs with a gain / calls | Mean positive proxy decrease across 21 designs | What to investigate |
|---|---:|---:|---:|---|
| Region swaps | 196.3 | 15 / 21 | 0.009526 | Six score increases with unavailable checkpoints |
| Coldspot work including micro-shifts | 127.1 | 18 / 21 | 0.009372 | Several gains later disappeared in rollback |
| Void relocation | 121.3 | 7 / 21 | 0.000132 | 73.8 seconds with no immediate gain |
| Final transformer pass | 93.6 | 17 / 21 | 0.000298 | Frequent small wins and two seed recoveries |
| Internal cluster floorplanning | 36.6 | 2 / 21 | 0.000031 | Only IBM02 and IBM03 improved |
| Small-cluster consolidation | 29.7 | 5 / 21 | 0.000017 | Lowest positive return per second among these passes |
| Released small-design polish | 27.3 | 1 / 10 | 0.000278 | Only IBM15 improved and four calls rolled back |
| Subcluster relocation | 4.2 | 0 / 21 | 0 | Only three designs reached scoring, with 59 scores total |

The table uses the positive part of each pass's recorded before-minus-after
score, averaged over all 21 designs. It does not assign final causal credit.
The [pass CSV](../ml_data/single_transformer/20261215/performance/passes.csv)
also records signed totals and rollback counts. The seed and stage timers
contain nested work and must not be added to individual pass times.

**Region swaps need a checkpoint audit first.** IBM02, IBM03, IBM08, IBM13,
IBM17 and IBM18 logged accepted swaps but ended the stage with higher proxy.
All six reported `checkpoint_unavailable` with no audit rollback flag.
These cases used 56.5 seconds. The [hard legality fallback](../src/placer/pipeline/hierarchy_floorplan.py#L2641)
can restore an older best placement before the audit report. IBM18 recorded
112 accepts while the score went from 1.440425 to 1.793264. The traces cannot
separate the quality of those swaps from the state restoration. Compare fresh
scores immediately before and after that fallback on the same inputs.

## Next comparisons

1. Replay the second exchange with a smaller partner pool, then run both
   remaining sweeps. Keep the first exchange and the routing transition fixed.
2. Test reducing dense probes separately from shortening the repeat of guided
   moves. Preserve the full ordered source list and the first routing sweeps.
3. Investigate repeated work in void relocation and seed generation. The
   [previous matched tests](HIERARCHY_EXPERIMENTS.md#paired-work-limits)
   lost gains on six designs when halving void scores and on IBM10 when
   halving internal floorplanning. Broad adaptive thinning also lost quality.
   Keep existing defaults until paired final scores and contracts pass.

The [analysis script](../ml_data/single_transformer/20261215/performance/analyze.py)
reads the saved traces and writes [per-sweep](../ml_data/single_transformer/20261215/performance/step.csv),
[per-design](../ml_data/single_transformer/20261215/performance/design.csv) and
[per-pass](../ml_data/single_transformer/20261215/performance/pass_details.csv) data.
The run includes 12 training retests and nine other previously evaluated designs.
