# Where the scheduled placer spends time

This review covers the archived 34-sweep schedule. The [eight-sweep benchmark](SINGLE_TRANSFORMER_EIGHT_20261215.md) measures the effect of removing sweeps 9–34.

[Per-pass and per-sweep data](scheduled_performance_20261215.csv) · [Production scores](production_scheduled_20261215.csv) · [Spatial scorecard](SINGLE_TRANSFORMER_SCHEDULED_20261215.md)

**Profile void relocation first in production. Test a smaller second exchange in offline refinement.** The largest unresolved loss is in the region swap stage, where the reported score can include a recovery to an earlier placement.

Both runs cover 17 IBM and four NG45 designs. All times below sum elapsed seconds across concurrent designs. They measure work under load. Timers can be nested, and cutting a stage can change later moves. The traces alone cannot establish wall-clock savings or final scores after removal.

## Production

The default checkpoint run took 2,014.6 summed placer seconds. For passes costing at least 20 seconds, the table shows how often the stage ended with a lower or higher proxy and the sum of positive stage gains per 100 seconds. The CSV also records signed gains and which designs improved. Lower proxy is better. A higher score after a checkpoint restore can reflect required legality or hierarchy recovery.

| Pass | Seconds | Designs improved / run | Higher proxy | Gain per 100 s | Seconds without gain |
|---|---:|---:|---:|---:|---:|
| Released small-design polish | 29.6 | 0 / 10 | 4 | 0 | 29.6 |
| Void relocation | 109.2 | 7 / 21 | 0 | 0.00187 | 62.8 |
| Final transformer | 70.6 | 17 / 21 | 1 | 0.00868 | 12.4 |
| Small-cluster seed assembly | 33.9 | 12 / 21 | 0 | 0.01616 | 7.3 |
| Adjacent-cluster transfer | 21.4 | 1 / 21 | 0 | 0.03051 | 20.1 |
| Region swaps | 219.9 | 14 / 21 | 7 | 0.08343 | 84.9 |
| Post-swap micro-shift | 28.3 | 8 / 21 | 4 | 0.10696 | 19.6 |
| Coldspot work | 118.8 | 18 / 21 | 0 | 0.11415 | 14.8 |
| Regional hard relocation | 36.3 | 16 / 21 | 0 | 0.20762 | 8.4 |
| Strong soft repair | 68.3 | 18 / 21 | 0 | 1.30322 | 1.9 |
| Regional micro-shift | 86.2 | 21 / 21 | 0 | 2.17203 | 0.5 |
| Regional soft relocation | 66.5 | 20 / 21 | 0 | 2.74858 | 2.9 |

* [Void relocation](../src/placer/local_search/cluster_void_relocation.py#L567) improved IBM01, 03, 06, 10, 13, 14 and 18. The positive gains sum to 0.002042, or 0.000097 per design. The spatial run showed a similarly low return with 9 gains in 96.6 seconds. [Earlier paired tests](HIERARCHY_EXPERIMENTS.md#paired-work-limits) lost quality on six designs when the exact quota was halved. Profile candidate preparation and repeated work before cutting the quota.
* [Small-design polish](../src/placer/pipeline/segments/floorplan_post_coldspot.py#L979) spent 14.4 seconds on IBM18 alone. IBM15 improved in the spatial run. [Adjacent transfer](../src/placer/local_search/adjacent_cluster_transfer.py) improved only IBM09 in both runs. Test these passes individually with identical incoming placements and preserve the final audits.
* [Region swaps](../src/placer/pipeline/hierarchy_floorplan.py#L2325) finished at higher proxy on IBM02, 03, 08, 13, 17 and 18 with `checkpoint_unavailable`. IBM10 also increased by 0.00937 despite an `ok` audit. The same six checkpoint cases appeared in the spatial run. The hard-validity branch can restore an older best state before the pass records its score. Measure scores immediately before and after this branch and the [post-swap fallback](../src/placer/pipeline/hierarchy_floorplan.py#L2538) before assigning the losses to candidate quality.
* The [production transformer](../src/placer/learning/refinement.py) accepted 17 moves. IBM13 alone reverted to its legal seed after no qualifying repair. The 0.313635 rise relative to the earlier production **final** score differs from the current transformer's stage-local recovery cost. Keep the legality gate and investigate the incoming floor.

### Seed generation

The two [recursive DREAMPlace rounds](../src/placer/pipeline/segments/floorplan_seed.py#L913) took 427.5 seconds, 21.2% of total placer time. The selected seed came from these rounds on 6/21 designs. The other 15 used 331.7 seconds on the same branch. Round two depends on round one. The four second-round wins include substantial seed advantages on IBM07, IBM08 and NVDLA. Test whether the second solve can be avoided on some inputs using structural signals and a paired replay. Keep the independent initial-recurrent path separate. It won on IBM11.

## Offline spatial refinement

Across the 714 additional sweeps, candidate search took 4,626.8 seconds (56.0%), preparation and ranking took 3,233.1 (39.1%), and retention and auditing took 403.0 (4.9%). [The ranking timer](../test/diagnostic/run_margin_refinement.py#L397) also includes scorer setup, features and routing proposals. The traces do not isolate GPU inference.

| Sweeps | Work | Seconds | Time share | Share of proxy drop |
|---|---|---:|---:|---:|
| 1–8 | Initial guided moves | 1,562.7 | 18.91% | 77.31% |
| 9–16 | Repeated guided moves | 1,860.2 | 22.51% | 6.80% |
| 17–20 | Dense probes | 1,362.3 | 16.49% | 4.03% |
| 21–24 | Lower margin penalty | 845.5 | 10.23% | 1.91% |
| 25–26 | First routing probes | 588.1 | 7.12% | 4.97% |
| 27–31 | Routing and first exchange | 1,284.1 | 15.54% | 3.81% |
| 32–34 | Second exchange and final routing | 760.1 | 9.20% | 1.19% |

The second exchange at sweep 32 had the lowest return per second. It tested 1,714,868 pairs in 253.2 seconds for 0.198% of the total proxy reduction. It still improved 20/21 designs. Sweep 20 was the longest at 380.8 seconds for 0.784% of the gain. Sweeps 9–24 together used 49.23% of time for 12.73% of the drop.

Compare a smaller partner pool at sweep 32 from the same sweep-31 state, retaining all sources and both exchanges. Run sweeps 33–34 and compare final legal scores. Test the dense probes separately. Preserve the routing transition in that test because sweeps 25–26 delivered 16.19% of the NG45 reduction.

The pass table uses a gain threshold of 1e-7 for design counts. Sweep gains use consecutive scores and reconcile to all 21 start-to-finish reductions within 1e-6 in total. These are retests, including 12 fitting designs. No model or search settings changed for this review.
