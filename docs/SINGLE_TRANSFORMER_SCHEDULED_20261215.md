# Single spatial transformer with independent post-swap budgets

[Per-design CSV](single_transformer_scheduled_20261215.csv) · [Prior scorecard](SINGLE_TRANSFORMER_STRIPPED_20261215.md) · [Scores and provenance](../ml_data/single_transformer/20261215_scheduled_checked/scores.json)

**All-design mean proxy reached 1.021153109.** The change from the previous 34-sweep run was -0.276%. Lower is better. 5 designs improved, 4 regressed and 12 tied within 1e-7.

Refinement improved 21/21 designs and reduced the new starting mean by 9.46%. The nine designs outside fitting improved 7.68% from their own starting mean. The five IBM validation cases and four NG45 designs are reused evaluations. The remaining 12 IBM designs were used for training.

| Group | Old base | New base | After 24 | After 34 | Reduction | Old final | Final change |
|---|---:|---:|---:|---:|---:|---:|---:|
| IBM (17) | 1.2592866 | 1.2239645 | 1.1115051 | 1.1007227 | 10.07% | 1.1042150 | -0.0034923 |
| NG45 (4) | 0.7191464 | 0.7191464 | 0.6929106 | 0.6829821 | 5.03% | 0.6829821 | +0.0000000 |
| All (21) | 1.1564028 | 1.1278087 | 1.0317728 | 1.0211531 | 9.46% | 1.0239802 | -0.0028271 |
| IBM training (12) | 1.2454308 | 1.2188058 | 1.0999652 | 1.0901572 | 10.56% | 1.0913871 | -0.0012299 |
| IBM validation (5) | 1.2925406 | 1.2363454 | 1.1392006 | 1.1260801 | 8.92% | 1.1350022 | -0.0089222 |
| Outside training (9) | 1.0376987 | 1.0064791 | 0.9408495 | 0.9291477 | 7.68% | 0.9341044 | -0.0049568 |
| IBM without either rollback (15) | 1.2141856 | 1.1931309 | 1.0980932 | 1.0881113 | 8.80% | 1.0921437 | -0.0040324 |

Each design contributes equal weight. Reduction compares the new base to its own refined score. Final change subtracts the previous refined score from the new one. The last row excludes IBM designs that reverted to their selected seed in either run. Prior fallbacks were ibm13, ibm17. Current fallbacks were ibm13.

## What changed

The shared 40-second deadline ends at regional swaps. Each later pass starts its own existing time guard. Exact quotas, trigger conditions based on retained gains, and numeric hierarchy limits remain in place. When no transformer move wins, the placer now returns the same clamped coordinates it validated. The final audit recomputes all hierarchy metrics on the returned floor. An initial attempt that exposed the IBM17 bounds defect was excluded. All designs were run again with one source fingerprint.

| Strong soft repair | Prior | Current |
|---|---:|---:|
| Designs with exact scores | 14 | 21 |
| Skipped for lack of region time | 7 | 0 |
| Stopped at a deadline | 3 | 0 |
| Exact candidate scores | 241,392 | 490,646 |
| Summed repair seconds | 37.6 | 67.9 |
| Summed placement seconds including repair | 2601.1 | 1933.7 |
| Summed extra sweep seconds | 8551.5 | 8263.0 |

IBM18 reached 1.504546784 before the extra sweeps. Its coordinates matched the prior fixed-work replay. Its repair scored 34,945 candidates. Both full benchmark runs used ordinary guards. Concurrent jobs overlap and local deadlines still affect candidate coverage. These totals measure work under load. They cannot establish a wall-clock speedup or isolate the effect of either code change.

## Per-design scores

| Design | Old base | New base | After 24 | After 34 | Reduction | Old final | Final change |
|---|---:|---:|---:|---:|---:|---:|---:|
| ibm01 | 0.9618913 | 0.9618913 | 0.8744705 | 0.8613340 | 10.45% | 0.8613340 | +0.0000000 |
| ibm02 | 1.1968658 | 1.1968658 | 1.0105380 | 1.0033360 | 16.17% | 1.0033360 | +0.0000000 |
| ibm03 | 1.0982264 | 1.0982264 | 1.0021767 | 0.9919086 | 9.68% | 0.9919086 | +0.0000000 |
| ibm04 | 0.9951935 | 0.9951935 | 0.9227235 | 0.9189966 | 7.66% | 0.9189966 | +0.0000000 |
| ibm06 | 1.2148945 | 1.2148945 | 1.1291035 | 1.1220129 | 7.65% | 1.1220129 | +0.0000000 |
| ibm07 | 1.0410961 | 1.0410961 | 0.9969876 | 0.9884907 | 5.05% | 0.9884907 | +0.0000000 |
| ibm08 | 1.1553041 | 1.1422555 | 1.0324122 | 1.0272261 | 10.07% | 1.0309639 | -0.0037379 |
| ibm09 | 0.9953355 | 0.9897470 | 0.9299946 | 0.9248824 | 6.55% | 0.9276606 | -0.0027782 |
| ibm10 | 1.1951044 | 1.1933574 | 1.0740281 | 1.0540851 | 11.67% | 1.0662979 | -0.0122129 |
| ibm11 | 0.9700237 | 0.9786078 | 0.9083808 | 0.8998954 | 8.04% | 0.8973449 | +0.0025504 |
| ibm12 | 1.7092846 | 1.7098783 | 1.5640266 | 1.5451150 | 9.64% | 1.5390905 | +0.0060244 |
| ibm13 | 1.4444744 | 1.4444744 | 1.0437642 | 1.0282936 | 28.81% | 1.0282936 | +0.0000000 |
| ibm14 | 1.3070368 | 1.3070368 | 1.2149413 | 1.2062006 | 7.71% | 1.2062006 | +0.0000000 |
| ibm15 | 1.3663240 | 1.3474097 | 1.2766844 | 1.2708434 | 5.68% | 1.2920143 | -0.0211709 |
| ibm16 | 1.2224281 | 1.2159566 | 1.1314703 | 1.1205756 | 7.84% | 1.1173384 | +0.0032372 |
| ibm17 | 1.7506135 | 1.4659589 | 1.3804238 | 1.3623231 | 7.07% | 1.3612065 | +0.0011166 |
| ibm18 | 1.7837758 | 1.5045468 | 1.4034597 | 1.3867677 | 7.83% | 1.4191656 | -0.0323979 |
| ariane133 | 0.6810143 | 0.6810143 | 0.6504404 | 0.6457615 | 5.18% | 0.6457615 | +0.0000000 |
| ariane136 | 0.7000870 | 0.7000870 | 0.6696318 | 0.6645535 | 5.08% | 0.6645535 | +0.0000000 |
| mempool_tile | 0.7596408 | 0.7596408 | 0.7428854 | 0.7328988 | 3.52% | 0.7328988 | +0.0000000 |
| nvdla | 0.7358433 | 0.7358433 | 0.7086848 | 0.6887148 | 6.40% | 0.6887148 | +0.0000000 |

## Checks

* The offline run used one frozen spatial_0 model with SHA-256 da2e14fa8f3ffadd195f766150f52cfb7eee7b68e6efda0b0c162f0a5a6a1c87. All 21 designs used its post-tile ranking with up to 16 admitted exact candidates, then 24 guided sweeps and ten routing or exchange sweeps. The 714 sweeps tested 29,464,777 targets. No fitting or consensus was used.
* The independent evaluator checked all 63 placements from float32 coordinates. All passed active hierarchy, fixed-coordinate, bounds and both overlap checks. Refinement preserved protected bridges and rigid bundles. 12/12 NG45 tag checks passed across the three stages.
* Child and parent limits are recorded separately and inactive in both runs. The new base exceeded a secondary limit on 0 designs. After 24 sweeps the exceptions were ibm10, ibm15. The [new final exceptions](../ml_data/single_transformer/20261215_scheduled_checked/current_levels.json) were ibm01, ibm10, ibm11, ibm15, ibm18. The [previous final exceptions](../ml_data/single_transformer/20261215_scheduled_checked/previous_levels.json) were ibm01, ibm11, ibm15, ibm18. The CSV gives the final excess for each metric.
