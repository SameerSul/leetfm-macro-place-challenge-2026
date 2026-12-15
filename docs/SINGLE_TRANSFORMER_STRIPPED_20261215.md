# Single transformer after removing three placement passes

[Full precision results](single_transformer_stripped_20261215.csv) · [Previous run](SINGLE_TRANSFORMER_20261215.md) · [Run archive](../ml_data/single_transformer/20261215_stripped/)

The new run removes subcluster relocation, the second small-cluster consolidation pass and internal cluster floorplanning. Every trace contains one seed assembly before island freezing and zero calls to the three removed passes. Tile search can borrow up to three seconds from unused void relocation time.

**21/21 designs improved during refinement.** Mean proxy fell 11.45% from the new base. Compared with the previous refined placements, the new final mean changed by +0.255%. 4 designs scored lower, 8 higher and 9 tied within 1e-7.

Lower proxy is better. Reduction compares each new base with its own final score. Final change subtracts the previous final score from the new one. Each design has equal weight. Group percentages use the group means.

| Group | Old base | New base | After 24 | After 34 | Reduction | Old final | Final change |
|---|---:|---:|---:|---:|---:|---:|---:|
| IBM (17) | 1.2406596 | 1.2592866 | 1.1172440 | 1.1042150 | 12.31% | 1.1008903 | +0.0033248 |
| NG45 (4) | 0.7191731 | 0.7191464 | 0.6929106 | 0.6829821 | 5.03% | 0.6834390 | -0.0004569 |
| All (21) | 1.1413289 | 1.1564028 | 1.0364186 | 1.0239802 | 11.45% | 1.0213758 | +0.0026045 |
| IBM training (12) | 1.2444675 | 1.2454308 | 1.1040634 | 1.0913871 | 12.37% | 1.0907321 | +0.0006549 |
| IBM validation (5) | 1.2315208 | 1.2925406 | 1.1488775 | 1.1350022 | 12.19% | 1.1252698 | +0.0097324 |
| Outside training (9) | 1.0038107 | 1.0376987 | 0.9462255 | 0.9341044 | 9.98% | 0.9289006 | +0.0052038 |
| IBM without either rollback (15) | 1.1930751 | 1.2141856 | 1.1025872 | 1.0921437 | 10.05% | 1.0883756 | +0.0037681 |

The 12 training designs are retests. The other nine comprise five reused IBM validation cases and four NG45 retests. No design is a fresh holdout. The last row omits IBM designs with a final seed fallback in either run. The previous fallbacks were ibm13, ibm17. The current fallbacks were ibm13, ibm17.

## Per-design results

| Design | Old base | New base | After 24 | After 34 | Reduction | Old final | Final change |
|---|---:|---:|---:|---:|---:|---:|---:|
| ibm01 | 0.9618913 | 0.9618913 | 0.8744705 | 0.8613340 | 10.45% | 0.8613340 | +0.0000000 |
| ibm02 | 1.1957733 | 1.1968658 | 1.0105380 | 1.0033360 | 16.17% | 0.9994103 | +0.0039257 |
| ibm03 | 1.0981727 | 1.0982264 | 1.0021767 | 0.9919086 | 9.68% | 0.9889206 | +0.0029880 |
| ibm04 | 0.9951935 | 0.9951935 | 0.9227235 | 0.9189966 | 7.66% | 0.9189966 | +0.0000000 |
| ibm06 | 1.2148945 | 1.2148945 | 1.1291035 | 1.1220129 | 7.65% | 1.1220129 | +0.0000000 |
| ibm07 | 1.0422242 | 1.0410961 | 0.9969876 | 0.9884907 | 5.05% | 0.9901297 | -0.0016390 |
| ibm08 | 1.1422555 | 1.1553041 | 1.0405283 | 1.0309639 | 10.76% | 1.0272261 | +0.0037379 |
| ibm09 | 0.9897470 | 0.9953355 | 0.9326875 | 0.9276606 | 6.80% | 0.9248824 | +0.0027782 |
| ibm10 | 1.1951331 | 1.1951044 | 1.0732287 | 1.0662979 | 10.78% | 1.0655945 | +0.0007034 |
| ibm11 | 0.9670388 | 0.9700237 | 0.9081883 | 0.8973449 | 7.49% | 0.8984921 | -0.0011471 |
| ibm12 | 1.7194557 | 1.7092846 | 1.5525989 | 1.5390905 | 9.96% | 1.5421584 | -0.0030679 |
| ibm13 | 1.4444744 | 1.4444744 | 1.0437642 | 1.0282936 | 28.81% | 1.0282936 | +0.0000000 |
| ibm14 | 1.2811383 | 1.3070368 | 1.2149413 | 1.2062006 | 7.71% | 1.1906400 | +0.0155606 |
| ibm15 | 1.3662330 | 1.3663240 | 1.2971943 | 1.2920143 | 5.44% | 1.2917309 | +0.0002834 |
| ibm16 | 1.2224281 | 1.2224281 | 1.1307974 | 1.1173384 | 8.60% | 1.1173384 | +0.0000000 |
| ibm17 | 1.7506135 | 1.7506135 | 1.4105756 | 1.3612065 | 22.24% | 1.3612065 | +0.0000000 |
| ibm18 | 1.5045468 | 1.7837758 | 1.4526434 | 1.4191656 | 20.44% | 1.3867677 | +0.0323979 |
| ariane133 | 0.6810143 | 0.6810143 | 0.6504404 | 0.6457615 | 5.18% | 0.6457615 | +0.0000000 |
| ariane136 | 0.7000870 | 0.7000870 | 0.6696318 | 0.6645535 | 5.08% | 0.6645535 | +0.0000000 |
| mempool_tile | 0.7596408 | 0.7596408 | 0.7428854 | 0.7328988 | 3.52% | 0.7328988 | +0.0000000 |
| nvdla | 0.7359501 | 0.7358433 | 0.7086848 | 0.6887148 | 6.40% | 0.6905424 | -0.0018276 |

## IBM18 and time guards

IBM18 started refinement at 1.5045468 in the previous run and 1.7837758 in the new one. Both selected the same seed. The new run reached 64,114 of 72,000 regional swap scores and skipped strong soft repair for lack of time. The previous run used the full quota and scored 34,945 strong soft repairs. All three removed passes had zero accepts on this design.

With the three passes still absent, a [separate replay without time guards](../ml_data/single_transformer/20261215_stripped/fixed_work.log) reproduced the previous starting coordinates byte for byte. The headline results use the original time-guarded placements throughout. The replay shows why the difference on this design cannot be attributed solely to deleting the passes.

## Validation and timing

* The same frozen spatial_0 checkpoint (SHA-256 da2e14fa8f3ffadd195f766150f52cfb7eee7b68e6efda0b0c162f0a5a6a1c87) ranked up to 16 admitted exact candidates at the post-tile stage and guided 24 full sweeps followed by ten routing and exchange sweeps. The 714 offline sweeps tested 29,426,085 targets. We used soft margins and unchanged numeric hierarchy limits. No refitting or consensus was used.
* A separate evaluator rescored all 63 saved placements from float32 centers. All passed hard legality, fixed-coordinate, zero-overlap and active hierarchy checks. Refinement also preserved bridges and rigid bundles. 12/12 NG45 tag checks passed across the three stages.
* Child and parent limits were inactive in both runs because neither retained a child relocation. We separately checked those limits for every available layer. Designs exceeding at least one secondary limit numbered 1 at the new base and 2 after 24 sweeps. The [new final exceptions](../ml_data/single_transformer/20261215_stripped/current_levels.json) were ibm01, ibm11, ibm15, ibm18. The [previous final exceptions](../ml_data/single_transformer/20261215_stripped/previous_levels.json) were ibm01, ibm11, ibm14, ibm15, ibm18. The CSV records each new final excess by metric.
* Summed initial placement time changed from 2039.7 to 2601.1 seconds. Summed sweep time changed from 6881.7 to 8551.5 seconds. Concurrent jobs overlap. Ordinary time guards and machine load affect the search trajectory, so these runs cannot isolate the speed or proxy effect of each removal.
