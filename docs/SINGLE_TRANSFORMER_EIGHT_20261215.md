# Eight guided sweeps with one spatial transformer

[Full-precision scores](single_transformer_eight_20261215.csv) · [Archived 34-sweep run](SINGLE_TRANSFORMER_SCHEDULED_20261215.md) · [Run artifacts](../ml_data/single_transformer/20261215_eight/scores.json)

**The shorter search kept 77.31% of the proxy reduction with 87.12% fewer targets on identical inputs.** Every design improved from its fresh starting placement. All 21 finished with higher proxy than after 34 sweeps. Lower is better.

## Fresh benchmark, 2026-12-15

Each design has equal weight. The starting placement includes the single spatial ranker after cluster tiles. Reduction compares group means before and after the eight offline sweeps. The average of the 21 individual percentage reductions was 6.79%.

| Group | Designs | Fresh start | After 8 | Reduction | Previous 34 | Change vs 34 |
|---|---:|---:|---:|---:|---:|---:|
| IBM | 17 | 1.223668236 | 1.127984154 | 7.82% | 1.100722749 | +2.48% |
| NG45 | 4 | 0.719146354 | 0.696371705 | 3.17% | 0.682982138 | +1.96% |
| All | 21 | 1.127568830 | 1.045772259 | 7.25% | 1.021153109 | +2.41% |
| IBM training | 12 | 1.218386094 | 1.117237809 | 8.30% | 1.090157199 | +2.48% |
| IBM validation | 5 | 1.236345377 | 1.153775382 | 6.68% | 1.126080068 | +2.46% |
| Outside training | 9 | 1.006479145 | 0.950484859 | 5.56% | 0.929147655 | +2.30% |

## Runtime by suite

The original benchmark interleaved the two suites. To measure each separately, we reran NG45 and then IBM with the same frozen model, ordinary time guards and eight sweeps. Each run used up to three placement workers and five refinement workers on an Intel Core Ultra 9 185H and an NVIDIA GeForce RTX 4050 Laptop GPU.

| Suite | Designs | Elapsed time | UTC span | Mean proxy in timing run |
|---|---:|---:|---:|---:|
| IBM | 17 | **8 min 42 s** | 9 min 02 s | 1.127974839 |
| NG45 | 4 | **1 min 50 s** | 1 min 54 s | 0.696371705 |

The monotonic timer ran from the first placement launch until the last refinement worker exited. It includes startup, placement, all eight sweeps and final checks inside the runner. Independent rescoring and hierarchy audits ran afterward. The host's UTC clock advanced about 4% more than the monotonic timer. The [timing CSV](single_transformer_eight_timing_20261215.csv) records both readings and the original run's summed placement and refinement seconds. Each suite was timed once. IBM07 and IBM15 were the only designs whose proxy changed from the original benchmark.

All 42 timing-run placements passed independent scoring, legality and the active hierarchy checks. All eight NG45 tag checks passed. The [secondary audit](../ml_data/single_transformer/20261215_eight_timing/current_levels.json) recorded two final exceptions to inactive limits. IBM10 exceeded child neighbor impurity and IBM15 exceeded child and parent compactness.

## Comparing identical inputs

The timed placer produced byte-identical coordinates and hierarchy captures for 17 designs. IBM07, IBM11, IBM15 and IBM16 started differently. We also ran the new eight sweeps on their four archived inputs and independently verified those outputs. The paired comparison uses these four replays plus the 17 matching runs.

On the same starting mean of 1.127808684, the eight-sweep mean was **1.045353939** against **1.021153109** after 34 sweeps (+2.37%). The largest increases were IBM13 (+0.059190), IBM02 (+0.045441) and IBM10 (+0.035987). IBM retained 78.30% of the earlier reduction and NG45 retained 62.98%.

All 168 paired sweeps matched the earlier counts of ranked, tested, proposed and retained moves. The old sweep 8 was an intermediate result. Final contact repair now runs at the end of the requested prefix. Each paired final proxy was within 1.5e-9 of its archived sweep-8 value.

| Work across 21 designs | Previous 34 | Fresh 8 | Paired 8 |
|---|---:|---:|---:|
| Sweeps | 714 | 168 | 168 |
| Incremental targets | 29,464,777 | 3,797,847 | 3,795,461 |
| Summed sweep seconds | 8,263.0 | 2,224.3 | — |

The fresh run used 73.08% fewer summed sweep seconds. These timers include preparation, ranking, search and auditing. Concurrent jobs overlap, and the separate starting placements took 2,324.1 summed seconds. The time comparison cannot establish end-to-end wall-clock speedup. The four extra replays are excluded from fresh totals.

## Per-design proxy

The paired column uses the same starting input as the previous 34-sweep result. The CSV includes exact components, timings, checks, hashes and differences.

| Design | Fresh start | Fresh 8 | Reduction | Paired 8 | Previous 34 |
|---|---:|---:|---:|---:|---:|
| ibm01 | 0.9618913 | 0.8841943 | 8.08% | 0.8841943 | 0.8613340 |
| ibm02 | 1.1968658 | 1.0487774 | 12.37% | 1.0487774 | 1.0033360 |
| ibm03 | 1.0982264 | 1.0186857 | 7.24% | 1.0186857 | 0.9919086 |
| ibm04 | 0.9951935 | 0.9329753 | 6.25% | 0.9329753 | 0.9189966 |
| ibm06 | 1.2148945 | 1.1396386 | 6.19% | 1.1396386 | 1.1220129 |
| ibm07 | 1.0445681 | 1.0024698 | 4.03% | 1.0028194 | 0.9884907 |
| ibm08 | 1.1422555 | 1.0451250 | 8.50% | 1.0451250 | 1.0272261 |
| ibm09 | 0.9897470 | 0.9390402 | 5.12% | 0.9390402 | 0.9248824 |
| ibm10 | 1.1933574 | 1.0900717 | 8.66% | 1.0900717 | 1.0540851 |
| ibm11 | 0.9667995 | 0.9176588 | 5.08% | 0.9210362 | 0.8998954 |
| ibm12 | 1.7098783 | 1.5807857 | 7.55% | 1.5807857 | 1.5451150 |
| ibm13 | 1.4444744 | 1.0874831 | 24.71% | 1.0874831 | 1.0282936 |
| ibm14 | 1.3070368 | 1.2343724 | 5.56% | 1.2343724 | 1.2062006 |
| ibm15 | 1.3506917 | 1.3011473 | 3.67% | 1.2931127 | 1.2708434 |
| ibm16 | 1.2159739 | 1.1441902 | 5.90% | 1.1397129 | 1.1205756 |
| ibm17 | 1.4659589 | 1.3885154 | 5.28% | 1.3885154 | 1.3623231 |
| ibm18 | 1.5045468 | 1.4205999 | 5.58% | 1.4205999 | 1.3867677 |
| ariane133 | 0.6810143 | 0.6541185 | 3.95% | 0.6541185 | 0.6457615 |
| ariane136 | 0.7000870 | 0.6736324 | 3.78% | 0.6736324 | 0.6645535 |
| mempool_tile | 0.7596408 | 0.7443008 | 2.02% | 0.7443008 | 0.7328988 |
| nvdla | 0.7358433 | 0.7134351 | 3.05% | 0.7134351 | 0.6887148 |

## Validation and provenance

* All 42 fresh placements passed independent float32 scoring, both overlap checks, bounds, fixed-coordinate and active hierarchy checks. All eight NG45 tag checks passed. Refinement preserved protected bridges and rigid bundles. IBM13 used its legal seed fallback before the extra sweeps.
* The [secondary checks](../ml_data/single_transformer/20261215_eight/current_levels.json) found inactive child-limit excesses on IBM11 and IBM15 before refinement. After refinement only IBM10 exceeded a child limit, by 0.0109375 on neighbor impurity. No final parent excess was recorded. The prior 34-sweep results had five final secondary exceptions.
* The single frozen checkpoint was `ml_data/hierarchy_spatial/20261214/scratch/spatial_0.pt` with SHA-256 `da2e14fa8f3ffadd195f766150f52cfb7eee7b68e6efda0b0c162f0a5a6a1c87`. Its training designs were ibm02, ibm03, ibm04, ibm07, ibm08, ibm09, ibm11, ibm12, ibm13, ibm15, ibm16, ibm17. Reused validation covered ibm01, ibm06, ibm10, ibm14, ibm18. All four NG45 designs are also retests. No fitting or model selection occurred.
* The [runner](../test/diagnostic/run_margin_refinement.py) visits radii 2, 0.5, 4, 0.25, 1.5, 0.125, 3 and 0.0625 routing cells once, with soft margins, weight 1e-5 and full expansion. The default production binary and 16-candidate gate are unchanged.
