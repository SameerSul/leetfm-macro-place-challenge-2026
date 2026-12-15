# Single spatial transformer benchmark · 2026-12-15

[Full precision CSV](single_transformer_20261215.csv) · [Machine-readable results](../ml_data/single_transformer/20261215/scores.json)

The run used one frozen spatial transformer, seed 0, for initial post-tile ranking
and all refinement sweeps. Lower proxy is better. Each design contributes one
observation to its group mean. Reduction is the percentage drop from initial to
final mean proxy. All 21 designs contribute equally to the combined mean.

Every design improved after the 34 sweeps. The combined mean fell 10.51%.
Averaging the individual percentage reductions instead gives 9.62%.
The nine designs outside fitting showed a 7.46% reduction in mean proxy.
The 714 sweeps tested 29,443,184 targets in total.

| Group | Designs | Initial | After 24 sweeps | Final after 34 | Reduction |
|---|---:|---:|---:|---:|---:|
| IBM | 17 | 1.240659628 | 1.114023786 | 1.100890274 | 11.27% |
| NG45 | 4 | 0.719173073 | 0.694495587 | 0.683439029 | 4.97% |
| All | 21 | 1.141328856 | 1.034113653 | 1.021375751 | 10.51% |
| IBM training | 12 | 1.244467466 | 1.104983265 | 1.090732124 | 12.35% |
| IBM validation | 5 | 1.231520817 | 1.135721038 | 1.125269835 | 8.63% |
| Outside training | 9 | 1.003810709 | 0.939620837 | 0.928900588 | 7.46% |
| IBM without rollbacks | 15 | 1.193075053 | 1.098937637 | 1.088375639 | 8.78% |

IBM training includes the 12 fitting designs. IBM validation includes the five
designs previously used for model comparisons. NG45 contains four previously
evaluated commercial designs outside fitting. The last four rows provide
additional views of the same scores. None is a fresh holdout.

The two initial seed rollbacks raise the IBM starting mean. The last row
excludes those two cases from both stages to show how much the reduction
depends on their starting scores. The full result retains every design.

| Design | Split | Initial | After 24 sweeps | Final after 34 | Reduction |
|---|---|---:|---:|---:|---:|
| ibm01 | IBM validation | 0.961891296 | 0.874470460 | 0.861334004 | 10.45% |
| ibm02 | IBM training | 1.195773251 | 1.012726313 | 0.999410291 | 16.42% |
| ibm03 | IBM training | 1.098172671 | 0.999840434 | 0.988920560 | 9.95% |
| ibm04 | IBM training | 0.995193496 | 0.922723529 | 0.918996626 | 7.66% |
| ibm06 | IBM validation | 1.214894549 | 1.129103489 | 1.122012941 | 7.65% |
| ibm07 | IBM training | 1.042224226 | 1.000183740 | 0.990129697 | 5.00% |
| ibm08 | IBM training | 1.142255508 | 1.032412182 | 1.027226081 | 10.07% |
| ibm09 | IBM training | 0.989747027 | 0.929994645 | 0.924882404 | 6.55% |
| ibm10 | IBM validation | 1.195133125 | 1.072461049 | 1.065594525 | 10.84% |
| ibm11 | IBM training | 0.967038769 | 0.910833542 | 0.898492077 | 7.09% |
| ibm12 | IBM training | 1.719455672 | 1.568024124 | 1.542158363 | 10.31% |
| ibm13 | IBM training | 1.444474409 | 1.043764193 | 1.028293604 | 28.81% |
| ibm14 | IBM validation | 1.281138331 | 1.199110513 | 1.190639984 | 7.06% |
| ibm15 | IBM training | 1.366233003 | 1.297923503 | 1.291730925 | 5.45% |
| ibm16 | IBM training | 1.222428086 | 1.130797362 | 1.117338384 | 8.60% |
| ibm17 | IBM training | 1.750613472 | 1.410575611 | 1.361206473 | 22.24% |
| ibm18 | IBM validation | 1.504546784 | 1.403459677 | 1.386767719 | 7.83% |
| ariane133 | NG45 retest | 0.681014331 | 0.650440396 | 0.645761481 | 5.18% |
| ariane136 | NG45 retest | 0.700087033 | 0.669631833 | 0.664553470 | 5.08% |
| mempool_tile | NG45 retest | 0.759640798 | 0.742885424 | 0.732898772 | 3.52% |
| nvdla | NG45 retest | 0.735950129 | 0.715024696 | 0.690542394 | 6.17% |

## Method and checks

* The initial run used grouped DREAMPlace with ordinary time guards and a
  single post-tile pass with at most 16 admitted exact candidates. The same
  spatial model ranked all later sweeps with full target expansion, soft margin
  guidance and the original numeric hierarchy limits. The last ten sweeps
  included routing proposals and exchanges. The comparison measures added
  search work with the model held fixed.
* Every initial, guided and final placement was independently rescored from
  float32 centers with a separate evaluator. Proxy is wirelength plus half of
  density and half of congestion. All 63 outputs passed legality, zero overlap,
  fixed-coordinate and complete hierarchy checks. Refinement checks also covered
  protected bridges and rigid bundles. 4/4 final NG45 tag
  checks passed.
* The initial placer restored the selected seed on IBM13 and IBM17.
  Timing under contention can change which moves the initial placer reaches.
  A clock jump interrupted scheduling after 11 designs were queued. The
  remaining ten used the same configuration. The completed design lists
  were disjoint and covered the entire evaluator list.
  This offline run used no consensus, adaptive thinning, decoder policy or
  retraining. The production model file was left unchanged.
* The checkpoint was `ml_data/hierarchy_spatial/20261214/scratch/spatial_0.pt`
  with SHA-256 `da2e14fa8f3ffadd195f766150f52cfb7eee7b68e6efda0b0c162f0a5a6a1c87`. The run directory holds source lineage,
  [initial placements](../ml_data/single_transformer/20261215/base), [guided sweeps](../ml_data/single_transformer/20261215/guided),
  [final placements](../ml_data/single_transformer/20261215/routes) and [independent checks](../ml_data/single_transformer/20261215/checks).
