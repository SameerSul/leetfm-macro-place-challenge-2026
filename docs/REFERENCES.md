# VivaPlace Research and External References

This document records the research papers, technical sources, benchmark sources,
and principal external software links that directly inform VivaPlace. It is an
attribution and provenance index, not a claim that every cited algorithm is
enabled in production.

Status terms used below:

- **Production**: the active hierarchy-only placement or evaluation path uses
  the cited implementation or technique.
- **Basis**: the work defines a benchmark, baseline, objective, or upstream
  algorithm on which the program depends.
- **Research-only**: a deterministic technique remains default-off or
  offline-only.
- **Research context**: the paper motivates an investigation or comparison,
  but VivaPlace does not claim to implement its algorithm.
- **Historical**: the technique was evaluated and rejected or its code was
  removed. The full experiment log is archived at `d9c8c74:docs/PROGRESS.md`.
- **Future reference**: the paper is named in an open issue but its method is
  not implemented.

When another design document invokes external work, it must link back to the
numbered entry here and say whether the idea is implemented, independently
adapted, rejected, or only future motivation. Paper-reported speedups and
quality results are results on the paper's own workloads; they must not be
presented as VivaPlace measurements or forecasts.

## Production Placement Papers

1. **DREAMPlace — production / direct dependency.** Yibo Lin, Shounak Dhar,
   Wuxi Li, Haoxing Ren, Brucek Khailany, and David Z. Pan, “DREAMPlace: Deep
   Learning Toolkit-Enabled GPU Acceleration for Modern VLSI Placement,” DAC
   2019. [DOI](https://doi.org/10.1145/3316781.3317803),
   [author preprint](https://yibolin.com/publications/papers/PLACE_DAC2019_Lin.pdf),
   [extended TCAD paper](https://doi.org/10.1109/TCAD.2020.3003843).
   VivaPlace uses the pinned DREAMPlace global placer through
   `src/dreamplace_bridge/`; DREAMPlace legalization and detailed placement are
   disabled. The [September 9 backend trial](PROGRESS.md#historical-results)
   exposes the existing CUDA implementation as an opt-in backend. CPU remains
   the default; that trial's measured results are separate from paper speedups.

2. **DREAMPlace 4.1 / second-order backbone — production / direct
   dependency.** Yifan Chen, Zaiwen Wen, Yun Liang, and Yibo Lin, “Stronger
   Mixed-Size Placement Backbone Considering Second-Order Information,” ICCAD
   2023. [DOI](https://doi.org/10.1109/ICCAD57390.2023.10323700),
   [author preprint](https://yibolin.com/publications/papers/PLACE_ICCAD2023_Chen.pdf).
   The grouped seed stage sets `macro_place_flag=1` and `use_bb=1`, selecting
   DREAMPlace 4.1's short Barzilai-Borwein-scaled Nesterov update.

3. **ePlace — basis through DREAMPlace.** Jingwei Lu, Pengwen Chen, Chin-Chih
   Chang, Lu Sha, Dennis Jen-Hsin Huang, Chin-Chi Teng, and Chung-Kuan Cheng,
   “ePlace: Electrostatics-Based Placement Using Fast Fourier Transform and
   Nesterov's Method,” ACM TODAES 20(2), 2015.
   [DOI](https://doi.org/10.1145/2699873),
   [author PDF](https://cseweb.ucsd.edu/~jlu/papers/eplace-todaes14/paper.pdf).
   This is the electrostatic analytical-placement foundation inherited through
   DREAMPlace; VivaPlace does not separately reimplement ePlace.

4. **Nesterov acceleration — production through DREAMPlace.** Yurii E.
   Nesterov, “A Method of Solving a Convex Programming Problem with Convergence
   Rate O(1/k^2),” *Doklady Akademii Nauk SSSR* 269(3), 1983, pp. 543–547.
   [MathNet record](https://www.mathnet.ru/eng/dan46009).

5. **Barzilai-Borwein step size — production through DREAMPlace 4.1.**
   Jonathan Barzilai and Jonathan M. Borwein, “Two-Point Step Size Gradient
   Methods,” *IMA Journal of Numerical Analysis* 8(1), 1988, pp. 141–148.
   [DOI](https://doi.org/10.1093/imanum/8.1.141).

6. **IncreMacro — historical / removed technique reference.** Yuan Pu, Tinghuan Chen,
   Zhuolun He, Chen Bai, Haisheng Zheng, Yibo Lin, and Bei Yu, “IncreMacro:
   Incremental Macro Placement Refinement,” ISPD 2024, pp. 169–176.
   [DOI](https://doi.org/10.1145/3626184.3633321),
   [author PDF](https://www.cse.cuhk.edu.hk/~byu/papers/C205-ISPD2024-IncreMacro.pdf).
   VivaPlace previously carried an independent bounded H/V separation-DAG
   legalizer in the same broad family. It did not reproduce IncreMacro's LP,
   diagnosis, macro-shifting, or cell-migration flow and was removed on
   2026-08-11 because it did not consume hierarchy structure.

7. **PeF — supporting constraint-graph reference.** Ximeng Li, Keyu Peng,
   Fuxing Huang, and Wenxing Zhu, “PeF: Poisson's Equation Based Large-Scale
   Fixed-Outline Floorplanning,” arXiv:2210.03293, 2022.
   [arXiv](https://arxiv.org/abs/2210.03293). PeF is a second literature example
   of horizontal/vertical constraint-graph overlap legalization; its Poisson
   floorplanner is not implemented here.

8. **Circuit Training objective lineage — basis.** Azalia Mirhoseini, Anna
   Goldie, Mustafa Yazgan, Joe Jiang, Ebrahim Songhori, Shen Wang, Young-Joon
   Lee, Eric Johnson, Omkar Pathak, Azade Nazi, Jiwoo Pak, Andy Tong, Kavya
   Srinivasa, William Hang, Emre Tuncer, Quoc V. Le, James Laudon, Richard Ho,
   Roger Carpenter, and Jeff Dean, “A Graph Placement Methodology for Fast Chip
   Design,” *Nature* 594, 2021, pp. 207–212.
   [DOI](https://doi.org/10.1038/s41586-021-03544-w),
   [Circuit Training code](https://github.com/google-research/circuit_training).
   The TILOS evaluator used by this challenge reproduces this work's normalized
   wirelength, density, and congestion proxy; VivaPlace does not run the RL
   policy.

9. **TILOS MacroPlacement assessment — production evaluator / basis.**
   Chung-Kuan Cheng, Andrew B. Kahng, Sayak Kundu, Yucheng Wang, and Zhiang
   Wang, “Assessment of Reinforcement Learning for Macro Placement,” ISPD
   2023, pp. 158–166. [DOI](https://doi.org/10.1145/3569052.3578926),
   [arXiv](https://arxiv.org/abs/2302.11014),
   [author PDF](https://vlsicad.ucsd.edu/Publications/Conferences/396/c396.pdf).
   This work and its repository supply the exact `PlacementCost` evaluator and
   benchmark infrastructure used by the program.

10. **Updated TILOS assessment — current challenge basis.** Chung-Kuan Cheng,
    Andrew B. Kahng, Sayak Kundu, Yucheng Wang, and Zhiang Wang, “An Updated
    Assessment of Reinforcement Learning for Macro Placement,” IEEE TCAD,
    2025 early access. [DOI](https://doi.org/10.1109/TCAD.2025.3644293),
    [author PDF](https://vlsicad.ucsd.edu/Publications/Journals/j148.pdf).
    The Partcl/HRT challenge uses the baselines and modern-design evaluation
    context from this update.

11. **RePlAce — benchmark baseline / DREAMPlace comparison basis.**
    Chung-Kuan Cheng, Andrew B. Kahng, Ilgweon Kang, and Lutong Wang,
    “RePlAce: Advancing Solution Quality and Routability Validation in Global
    Placement,” IEEE TCAD 38(9), 2019, pp. 1717–1730.
    [DOI](https://doi.org/10.1109/TCAD.2018.2859220),
    [author PDF](https://vlsicad.ucsd.edu/Publications/Journals/j126.pdf),
    [code](https://github.com/The-OpenROAD-Project/RePlAce). RePlAce is a score
    baseline; its placer is not called by VivaPlace.

12. **IBM fixed-outline benchmark lineage — basis.** Saurabh N. Adya and Igor
    L. Markov, “Fixed-Outline Floorplanning: Enabling Hierarchical Design,”
   IEEE TVLSI 11(6), 2003, pp. 1120–1135.
   [DOI](https://doi.org/10.1109/TVLSI.2003.817546).

13. **ICCAD04 mixed-size benchmark lineage — basis.** Saurabh N. Adya,
    S. Chaturvedi, J. Roy, D. A. Papa, and Igor L. Markov, “Unification of
    Partitioning, Placement and Floorplanning,” ICCAD 2004.
    [DOI](https://doi.org/10.1109/ICCAD.2004.1382639),
    [paper PDF](https://www.cs.york.ac.uk/rts/docs/SIGDA-Compendium-1994-2004/papers/2004/iccad04/pdffiles/07c_1.pdf).

14. **Rent-style synthetic locality — diagnostic benchmark basis.** Bernard S.
    Landman and Roy L. Russo, “On a Pin Versus Block Relationship for
    Partitions of Logic Graphs,” *IEEE Transactions on Computers* C-20(12),
    1971, pp. 1469–1479.
    [DOI](https://doi.org/10.1109/T-C.1971.223159). The synthetic suite uses
    “Rent-style” only as a qualitative locality pattern; it does not fit or
    enforce Rent parameters.

15. **BeyondPPA — research-only structural features.** Ishraq Tashdid,
    Valentina Terry, Jordan Merkel, Tasnuva Farheen, and Sazadur Rahman,
    “BeyondPPA: Human-Inspired Reinforcement Learning for Post-Route
    Reliability-Aware Macro Placement,” MLCAD 2025.
    [DOI](https://doi.org/10.1109/MLCAD65511.2025.11189164),
    [OpenReview PDF](https://openreview.net/pdf/7094d1eff97f5a5c69703ded8b9d79162c9c95ff.pdf).
    VivaPlace retains default-off deterministic relocation ordering features
    for I/O keepout, alignment, and notch avoidance. It does not run the
    paper's reinforcement-learning policy.

16. **MacroDiff+ — historical data-schema inspiration.** Jongho Yoon,
    Jinsung Jeon, and Seokhyeong Kang, “Physics-Guided Geometric Diffusion for
    Macro Placement Generation,” arXiv:2605.16451, 2026.
    [arXiv](https://arxiv.org/abs/2605.16451). Only the heterogeneous macro-net
    graph view inspired the removed Stage-G4 dataset schema; no diffusion model
    or physics-guided sampler was used in placement. The schema, trainer, and
    artifacts were deleted after learned ranking repeatedly failed its quality
    and runtime gates. The repository URL stated by the paper returned `404`
    during this reference audit, so it is not presented as a working source
    link here.

17. **WireMask-BBO — historical / removed.** Yunqi Shi, Ke Xue, Lei Song, and
    Chao Qian, “Macro Placement by Wire-Mask-Guided Black-Box Optimization,”
    NeurIPS 2023. [arXiv](https://arxiv.org/abs/2306.16844),
    [code](https://github.com/lamda-bbo/WireMask-BBO). Constructive WireMask
    experiments regressed dense designs and were removed; only their results
    remain in `PROGRESS.md`.

18. **RUDY — historical / removed.** Peter Spindler and Frank M. Johannes,
    “Fast and Accurate Routing Demand Estimation for Efficient
    Routability-Driven Placement,” DATE 2007, pp. 1226–1231.
    [DOI](https://doi.org/10.1109/DATE.2007.364463).
    Deterministic RUDY-based area inflation was evaluated, rejected, and
    deleted; the exact TILOS congestion model remains active.

19. **Zhang-Hager non-monotone line search — historical / removed.** Hongchao
    Zhang and William W. Hager, “A Nonmonotone Line Search Technique and Its
    Application to Unconstrained Optimization,” *SIAM Journal on Optimization*
    14(4), 2004, pp. 1043–1056.
    [DOI](https://doi.org/10.1137/S1052623403428208). A paper-faithful bounded
    non-monotone Armijo trial was evaluated on ibm04 and ibm10, regressed
    DREAMPlace seed quality, and was removed; results remain in `PROGRESS.md`.

20. **ArchGen challenge write-up — historical technical source, not a paper.**
    ArchGen AI, “How We Ranked First in the HRT (Hudson River Trading) and
    Partcl Macro Placement Challenge,” June 20, 2026.
    [project and article page](https://www.archgen.tech/). Seed-portfolio,
    weighted-proposal, and buffered-telemetry experiments were described as
    ArchGen-inspired in the experiment ledger; this is not a peer-reviewed
    research citation or a code dependency.

## Hierarchy-Search Acceleration Literature

These papers informed the 2026-07-19 acceleration investigation. The entries
distinguish accepted implementation from experimental motivation so that
related-work results are not confused with VivaPlace's measured results.

<a id="ref-21"></a>

21. **ABCDPlace — research context; no direct implementation dependency.**
    Yibo Lin, Wuxi Li, Jiaqi Gu, Haoxing Ren, Brucek Khailany, and David Z.
    Pan, “ABCDPlace: Accelerated Batch-Based Concurrent Detailed Placement on
    Multithreaded CPUs and GPUs,” IEEE TCAD 39(12), 2020, pp. 5083–5096.
    [DOI](https://doi.org/10.1109/TCAD.2020.2971531),
    [NVIDIA publication page](https://research.nvidia.com/publication/2020-02_abcdplace-accelerated-batch-based-concurrent-detailed-placement-multi-threaded).
    Its concurrent independent-set matching, global-swap, and local-reordering
    formulation motivated evaluating larger batches. VivaPlace's accepted CSR
    pair-net union, fanout packing, prefix reuse and sparse exact reducers
    are independent CPU implementations that retain sequential first-winner
    commits. Same-cell route reuse and two-member CUDA Graph replay
    were tested and removed after runtime regressions. See the [follow-up timings](PERFORMANCE_RESEARCH.md#route-reuse-and-swap-replay).
    A revision-scoped result cache was measured and rejected; it is
    not an ABCDPlace implementation. ABCDPlace's
    reported 2–5× CPU and over 10× GPU results belong to its ISPD and
    industrial experiments and are not VivaPlace performance projections.

<a id="ref-22"></a>

22. **GPU-DPO — future reference; speculative waves were not promoted.**
    Andrew B. Kahng, Jason Liang, and Zhiang Wang, “LSMC Meets GPU
    Acceleration: Scalable and High-Quality Multi-Row Detailed Placement,”
    ISCAS 2026, pp. 2728–2732.
    [DOI](https://doi.org/10.1109/ISCAS66217.2026.11562434),
    [author PDF](https://vlsicad.ucsd.edu/Publications/Conferences/425/c425.pdf),
    [source](https://github.com/ABKGroup/GPU-DPO/tree/main/src/dpl).
    The paper provides relevant examples of batched global swaps,
    optimal-region candidates, GPU evaluation, and sequential conflict
    resolution. VivaPlace's cross-source speculative-wave prototype did not
    clear its exact-equivalence and dependency-invalidation promotion gate;
    production does not run GPU-DPO, LSMC, or a GPU search path.

23. **Incremental congestion-aware global placement — historical; lower bound
    rejected.** Chin-Chih Chang, Jason Cong, Zhigang Pan, and Xin Yuan,
    “Multilevel Global Placement with Congestion Control,” IEEE TCAD 22(4),
    2003, pp. 395–409.
    [DOI](https://doi.org/10.1109/TCAD.2003.809661),
    [IBM Research page](https://research.ibm.com/publications/multilevel-global-placement-with-congestion-control).
    Its integration of incremental global routing into placement motivated
    testing exact incremental congestion bounds. VivaPlace independently
    implemented an unchanged-cell optimistic bound, then removed it because it
    rejected only 1.2% of the profiled IBM10 soft-soft rows and added net
    runtime. The paper's routing algorithms are not reproduced here.

24. **Xplace — research context; systems inspiration only, not an implemented
    algorithm.** Lixin Liu, Bangqi Fu, Martin D. F. Wong, and Evangeline F. Y.
    Young, “Xplace: An Extremely Fast and Extensible Global Placement
    Framework,” DAC 2022, pp. 1309–1314.
    [DOI](https://doi.org/10.1145/3489517.3530485),
    [author PDF](https://liulixinkerry.github.io/src/dac22_xplace.pdf).
    Xplace motivated examining fused GPU-oriented placement operations at a
    systems level. It is a global analytical placer, not a source for
    VivaPlace's detailed incremental scorer. VivaPlace's accepted compiled
    soft-target filter and rejected fused transaction wrapper are independent
    CPU systems experiments. Xplace's roughly 2× DREAMPlace result is specific
    to the paper's experiments and is not evidence for, or a forecast of,
    VivaPlace's measured 0.86% soft-phase reduction. VivaPlace does not use
    Xplace's Fourier neural network extension.

25. **FastDP — future reference; optimal-region ranking was not promoted.**
    Min Pan, Natarajan Viswanathan, and Chris Chu, “An Efficient and Effective
    Detailed Placement Algorithm,” ICCAD 2005, pp. 48–55.
    [DOI](https://doi.org/10.1109/ICCAD.2005.1560039),
    [author PDF](https://home.engineering.iastate.edu/~cnchu/pubs/c30.pdf).
    FastDP's wirelength-optimal-position construction and global-swap flow are
    the correct lineage for the net-optimal-region proposal. VivaPlace did not
    promote that proposal because no exact-safe suffix-rejection rule reduced
    work while preserving stable candidate order.

26. **CROP — future reference; congestion-weighted ranking was not
    promoted.** Yanheng Zhang and Chris Chu, “CROP: Fast and Effective
    Congestion Refinement of Placement,” ICCAD 2009, pp. 344–350.
    [DOI](https://doi.org/10.1145/1687399.1687465),
    [author PDF](https://home.engineering.iastate.edu/~cnchu/pubs/c57.pdf).
    CROP interleaves congestion-driven module shifting and detailed placement
    and uses congestion-weighted wirelength costs. It motivated an unpromoted
    target-ranking investigation; production does not implement CROP or change
    candidate order from this paper.

27. **FastPlace 2.0 — research context; citation correction only.** Natarajan
    Viswanathan, Min Pan, and Chris Chu, “FastPlace 2.0: An Efficient
    Analytical Placer for Mixed-Mode Designs,” ASP-DAC 2006, pp. 195–200.
    [DOI](https://doi.org/10.1109/ASPDAC.2006.1594681),
    [author PDF](https://home.engineering.iastate.edu/~cnchu/pubs/c32.pdf).
    An early acceleration plan linked this paper while describing FastDP's
    optimal-region detailed-placement technique. Entry 25 is the accurate
    source for that technique; FastPlace 2.0 is a mixed-size analytical placer
    and is not implemented by the hierarchy-search operators.

28. **Re²MaP — active independent adaptation.** Yunqi Shi, Xi Lin, Zhiang
    Wang, Siyuan Xu, Shixiong Kai, Yao Lai, Chengrui Gao, Ke Xue, Mingxuan
    Yuan, Chao Qian, and Zhi-Hua Zhou, “Re²MaP: Macro Placement by Recursively
    Prototyping and Packing Tree-based Relocating,” arXiv:2511.08054, 2025.
    [arXiv](https://arxiv.org/abs/2511.08054),
    [official code](https://github.com/lamda-bbo/Re2MaP).
    VivaPlace production independently adapts only the recurrent
    prototype/freeze idea. Two ordinary candidates freeze one or two complete
    hierarchy leaves between grouped DREAMPlace runs. A conditional repair
    instead freezes two to four spatially distributed leaves from legalized
    `initial.plc` before re-prototyping the remainder when the compact basin is
    contract-ineligible but materially better in exact proxy. It does not
    reproduce Re²MaP's clustering, unified dataflow matrix,
    ellipse-angle optimizer, packing-tree representation, evolutionary search,
    or reported backend-flow results. A separate original deterministic
    hierarchy-leaf B*-tree/contour seed was tested on 2026-08-11 and removed
    after selecting on 0/17 IBM designs; it did not copy or reproduce the
    upstream evolutionary packing implementation. See the
    [historical experiment record](PROGRESS.md#historical-results).

29. **PyTorch sparse graph operations and reproducibility — rejected experiment, retired.**
    PyTorch contributors, “torch.sparse.mm” and “Reproducibility,” PyTorch 2.10
    online documentation, accessed 2026-09-11; no paginated venue or DOI.
    [Sparse multiplication](https://docs.pytorch.org/docs/2.10/generated/torch.sparse.mm.html),
    [reproducibility](https://docs.pytorch.org/docs/2.10/notes/randomness.html).
    The offline [GPU graph comparison](PROGRESS.md#historical-results)
    tested CSR sparse multiplication for batched ownership affinity. It checked
    exact weights and frontier ordering separately because CPU/CUDA numerical
    agreement is not guaranteed. These APIs do not replace the production
    graph or exact scorer; all timings in that report are local measurements.
    The failed CUDA kernels were removed on September 12; the independently
    implemented CPU split control remains a separate research diagnostic.

30. **AutoDMP — research-only, independently adapted congestion surrogate.**
    Anthony Agnesina, Puranjay Rajvanshi, Tian Yang, Geraldo Pradipta, Austin
    Jiao, Ben Keller, Brucek Khailany, and Haoxing Ren, “AutoDMP: Automated
    DREAMPlace-based Macro Placement,” ISPD 2023, pp. 149–157.
    [DOI](https://doi.org/10.1145/3569052.3578923),
    [NVIDIA author paper](https://d1qx31qr3h6wln.cloudfront.net/publications/AutoDMP.pdf).
    The GPU placement experiments (see the historical GPU entries in [PROGRESS.md](PROGRESS.md#historical-results)) reused
    DREAMPlace's RUDY and area adjustment and independently added moving macro
    blockage demand. That ineffective seed wrapper was retired on September 12;
    the shared occupancy math remains in the promising soft-refinement replay. They do not reproduce AutoDMP's capacity-denominator
    formula, Bayesian search, RISA weighting, or commercial evaluation flow.
    The soft-refinement prototype uses a separate differentiable rectangular
    routing surrogate. Neither surrogate replaces VivaPlace's exact evaluator.
    AutoDMP's reported quality and runtime are source results, not VivaPlace
    measurements or forecasts.

31. **PyTorch segmented reductions — research-only soft refinement.**
    PyTorch contributors, “torch.segment_reduce,” PyTorch 2.10 online
    documentation, accessed 2026-09-11; no paginated venue or DOI.
    [API documentation](https://docs.pytorch.org/docs/2.10/generated/torch.segment_reduce.html).
    The offline soft-refinement experiment (see the historical GPU entries in [PROGRESS.md](PROGRESS.md#historical-results))
    reuses segmented extrema and sums for differentiable physical-net
    wirelength and routing demand. CPU/CUDA numerical and gradient checks
    precede fresh exact output validation; this is not a production scorer.
    The September 12 follow-up (see the historical GPU entries in [PROGRESS.md](PROGRESS.md#historical-results)) compares
    earlier checkpoints and weights the same differentiable route demand with
    VivaPlace's existing exact baseline congestion-tail derivatives. That
    guidance is an independent repository adaptation, not a PyTorch method or
    a claim that rectangular-route gradients are exact.

32. **Disjoint graph batching — production transformer.** PyTorch
    Geometric contributors, “Advanced Mini-Batching,” PyG 2.9 online
    documentation, accessed 2026-11-25; no paginated venue or DOI.
    [Official documentation](https://pytorch-geometric.readthedocs.io/en/latest/advanced/batching.html).
    The [hierarchy transformer experiment](HIERARCHY_EXPERIMENTS.md) independently
    uses the disjoint-union batching pattern with plain PyTorch tensors.
    It does not add a PyG dependency or change the canonical hierarchy graph.

33. **GraphSAGE mean aggregation — removed GNN variant, historical reference.**
    William L. Hamilton, Rex Ying, and Jure Leskovec, “Inductive Representation
    Learning on Large Graphs,” *Advances in Neural Information Processing
    Systems* 30, 2017, pp. 1024–1034.
    [Publisher record](https://papers.nips.cc/paper_files/paper/2017/hash/5dd9db5e033da9c6fb5ba83c7a7ebea9-Abstract.html).
    The archived [hierarchy GNN experiment](HIERARCHY_EXPERIMENTS.md) concatenated
    each node's embedding with its weighted neighbor mean. It used all cached
    internal neighbors and supervised exact-improvement labels, rather than
    reproducing the paper's neighbor sampler or unsupervised training.
    No results from the paper are VivaPlace measurements or forecasts.

34. **PyTorch indexed aggregation — production transformer.** PyTorch
    contributors, “torch.Tensor.index_add_,” PyTorch 2.9 online documentation,
    accessed 2026-11-25; no paginated venue or DOI.
    [Official API](https://docs.pytorch.org/docs/2.9/generated/torch.Tensor.index_add_.html).
    The [prototype](HIERARCHY_EXPERIMENTS.md) uses indexed sums for component
    and candidate pooling. CUDA reductions may differ in
    floating-point accumulation order; equivalence tests use tolerances.

35. **Graphormer structural attention — independently adapted in production.**
    Chengxuan Ying, Tianle Cai, Shengjie Luo, Shuxin Zheng, Guolin Ke, Di He,
    Yanming Shen, and Tie-Yan Liu, “Do Transformers Really Perform Badly for
    Graph Representation?,” *Advances in Neural Information Processing
    Systems* 34, 2021, pp. 28877–28888.
    [Publisher record](https://proceedings.neurips.cc/paper/2021/hash/f1c1592588411002af340cbaedd6fc33-Abstract.html),
    [paper](https://proceedings.neurips.cc/paper_files/paper/2021/file/f1c1592588411002af340cbaedd6fc33-Paper.pdf).
    The [hierarchy encoder experiment](HIERARCHY_EXPERIMENTS.md) independently
    uses graph-distance attention bias, with exact short distances and logarithmic
    long-distance buckets. It adds relative placement and direct cached-edge
    weight biases. It does not reproduce Graphormer's centrality encoding,
    shortest-path edge-feature averaging, training corpus, or reported results.
    Macro-level attention stays inside existing leaf/child components; it never creates
    hierarchy edges. Source results are not VivaPlace measurements or forecasts.
    The later [global hierarchy scan](HIERARCHY_EXPERIMENTS.md#retired-experiments)
    reuses the attention block over component tokens, with complete-net routing
    biases including high-fanout nets. That routing-only context does not create
    structural hierarchy edges. Its exact proposal search and ownership gates
    are independent VivaPlace adaptations, not results reported by this paper.

36. **PyTorch scaled dot-product attention — production hierarchy transformer.**
    PyTorch contributors, “scaled_dot_product_attention,” PyTorch 2.4.1 runtime
    API and versioned source, accessed 2026-11-26; no paginated venue or DOI.
    [Versioned source](https://github.com/pytorch/pytorch/blob/v2.4.1/torch/nn/functional.py).
    The [production encoder](ARCHITECTURE.md#spatial-transformer-refinement)
    adds learned geometry and graph biases to attention within each padded
    hierarchy component. It masks padding keys before combining values.

The following policy and training references document historical experiments
and possible future work. The production spatial ranker uses supervised weights.
See the [archive](HIERARCHY_EXPERIMENTS.md#retired-experiments) for the original
protocols and results.

37. **REINFORCE — research-only hierarchy policy fine-tuning.** Ronald J.
    Williams, “Simple statistical gradient-following algorithms for
    connectionist reinforcement learning,” *Machine Learning* 8, 1992,
    pp. 229–256. [DOI and publisher record](https://doi.org/10.1007/BF00992696).
    The [RL experiment](HIERARCHY_EXPERIMENTS.md) independently implements
    episodic score-function policy gradients and a baseline estimated from
    prior episodes. The original pilots used returns-to-go; current updates
    center retained episode return as described in reference 40. Exact-proxy
    reward, legal action masks,
    bounded relocation/swap proposals, and terminal best-state restoration are
    repository adaptations. This is not PPO or a production placement operator.

38. **ChiPFormer — research context for pretrained transformer fine-tuning.**
    Yao Lai, Jinxin Liu, Zhentao Tang, Bin Wang, Jianye Hao, and Ping Luo,
    “ChiPFormer: Transferable Chip Placement via Offline Decision Transformer,”
    *Proceedings of the 40th International Conference on Machine Learning*,
    PMLR 202, 2023, pp. 18346–18364.
    [Publisher record and author paper](https://proceedings.mlr.press/v202/lai23c.html).
    This motivates studying pretrained transformer placement policies with
    additional interactions. The [local RL pilot](HIERARCHY_EXPERIMENTS.md)
    uses the existing graph-state encoder and REINFORCE, not ChiPFormer's
    return-conditioned sequence model, from-scratch placement, training corpus,
    or experimental protocol. Paper results are not VivaPlace measurements
    or forecasts.

39. **PyTorch reproducibility configuration — research-only RL trainer.**
    PyTorch contributors, “Reproducibility,” PyTorch 2.4.1 documentation,
    accessed 2026-11-26; no paginated venue or DOI.
    [Versioned official guide](https://github.com/pytorch/pytorch/blob/v2.4.1/docs/source/notes/randomness.rst).
    The [RL runner](HIERARCHY_EXPERIMENTS.md) fixes the cuBLAS workspace before
    CUDA initialization, seeds explicit generators, and requests deterministic
    Torch operations. The existing CPU routing-smoothing path avoids an
    unsupported deterministic CUDA cumulative sum. A fixed-stack, two-update
    CUDA test checks bitwise repeatability; it is not a cross-platform guarantee.

40. **State-dependent policy-gradient baselines — research-only RL correction.**
    Richard S. Sutton, David A. McAllester, Satinder P. Singh, and Yishay Mansour,
    “Policy Gradient Methods for Reinforcement Learning with Function
    Approximation,” *Advances in Neural Information Processing Systems 12*,
    NIPS 1999 (proceedings published 2000), pp. 1057–1063; no DOI listed.
    [Primary proceedings and paper](https://proceedings.neurips.cc/paper/1999/hash/464d828b85b0bed98e80ade0a5c43b0f-Abstract.html).
    The [RL diagnostic](HIERARCHY_EXPERIMENTS.md) independently applies its
    action-independent baseline principle to remove the known state offset
    after best-state restoration. Complete retained episode return replaces
    uncentered returns-to-go in the policy update. No critic or convergence
    result from the paper is reproduced; VivaPlace quality is measured separately.

41. **RankNet pairwise logistic loss — research-only gain-ranking adaptation.**
    Chris Burges, Tal Shaked, Erin Renshaw, Ari Lazier, Matt Deeds, Nicole
    Hamilton, and Greg Hullender, “Learning to Rank using Gradient Descent,”
    *Proceedings of the 22nd International Conference on Machine Learning*,
    ICML 2005, pp. 89–96. DOI: **10.1145/1102351.1102363**.
    [Primary author report and paper](https://www.microsoft.com/en-us/research/publication/learning-to-rank-using-gradient-descent/).
    The [hierarchy encoder diagnostic](HIERARCHY_EXPERIMENTS.md) independently
    adapts pairwise logistic penalties, using exact retained-gain differences
    as weights and up to 16 anchors against all eligible training candidates.
    Binary calibration remains alongside ranking. This is not a reproduction
    of the paper's dataset, model, training protocol, or reported gains.

42. **EfficientPlace — future work: search-guided training.** Zijie Geng, Jie
    Wang, Ziyan Liu, Siyuan Xu, Zhentao Tang, Mingxuan Yuan, Jianye Hao,
    Yongdong Zhang, and Feng Wu, “Reinforcement Learning within Tree Search
    for Fast Macro Placement,” ICML 2024, PMLR 235, pp. 15402–15417.
    [Primary proceedings](https://proceedings.mlr.press/v235/geng24b.html).
    Supports investigating bounded search as a source of useful training
    experience. Its constructive placement algorithm and HPWL results are not
    implemented or reproduced in VivaPlace.

43. **MaskRegulate — research context: refinement formulation.** Ke Xue,
    Ruo-Tong Chen, Xi Lin, Yunqi Shi, Shixiong Kai, Siyuan Xu, and Chao Qian,
    “Reinforcement Learning Policy as Macro Regulator Rather than Macro
    Placer,” NeurIPS 2024, volume 37, pp. 140565–140588.
    DOI: **10.52202/079017-4462**.
    [Primary proceedings](https://proceedings.neurips.cc/paper_files/paper/2024/hash/fe224a60b878e79d5b3d79d7f113f76b-Abstract-Conference.html).
    Refinement of existing placements is relevant to the local task. Its
    regularity objective and commercial-tool PPA measurements are not adopted.

44. **DAgger — independently adapted research trial: label policy-visited states.** Stéphane Ross,
    Geoffrey Gordon, and Drew Bagnell, “A Reduction of Imitation Learning and
    Structured Prediction to No-Regret Online Learning,” AISTATS 2011,
    PMLR 15, pp. 627–635.
    [Primary proceedings](https://proceedings.mlr.press/v15/ross11a.html).
    Motivates aggregating expert labels on states encountered by the current
    policy. The [serial training trial](HIERARCHY_EXPERIMENTS.md#retired-experiments)
    labels a finite menu on saved policy visits. This independent adaptation
    has neither the paper's expert nor its theoretical guarantees; it is offline
    and fails the local two-seed validation gate. The rejected data treatment
    is not evidence against the source's imitation-learning guarantees.

45. **Discrete SAC — research-only candidate-policy trial.** Petros
    Christodoulou, “Soft Actor-Critic for Discrete Action Settings,” arXiv
    preprint 1910.07207, 2019; no publisher pagination.
    [Primary author paper](https://arxiv.org/abs/1910.07207).
    The [serial learner trial](HIERARCHY_EXPERIMENTS.md#retired-experiments)
    independently adapts categorical actor updates, twin candidate critics and
    target networks with fixed temperature, exact legal masks and a finite
    undiscounted horizon. CPU/CUDA checks cover update mechanics; no published
    result establishes a local placement gain or production promotion.
    VivaPlace's first seed improves locally, but its second ties the parent;
    the method fails the local repeatability gate and is not selected.

46. **Stable Discrete SAC — future work: critic/entropy stability ablation.**
    Haibin Zhou, Tong Wei, Zichuan Lin, Junyou Li, Junliang Xing, Yuanchun Shi,
    Li Shen, Chao Yu, and Deheng Ye, “Revisiting Discrete Soft Actor-Critic,”
    Transactions on Machine Learning Research, November 2024; unpaginated
    article, author version arXiv:2209.10081v4.
    [Primary author paper](https://arxiv.org/html/2209.10081v4),
    [review record](https://openreview.net/forum?id=EUF2R6VBeU).
    Identifies discrete-SAC failure modes and proposes entropy penalties and
    Q-estimation changes. Game results do not establish placement performance.

47. **DSPLACE — research context: discrete SAC applied to placement.** Lingyan
    Fan, Canming Ding, Jiangxia Deng, Hailuan Liu, and Guorui Feng, “Efficient
    Chip Macro Placement via Discrete Soft Actor-Critic with Enhanced Channel
    Attention,” IEICE Transactions on Electronics E109-C(9), September 2026,
    pp. 377–380. DOI: **10.1587/transele.2025ECS6022**.
    [Primary publisher text](https://globals.ieice.org/en_transactions/electronics/10.1587/transele.2025ECS6022/_f).
    Uses constructive grid placement, incremental HPWL, and channel attention.
    Its results do not isolate our transformer, exact proxy, hierarchy contract,
    soft macros, or refinement operators. No reported speedup is forecast here.

48. **PPO — research-only policy-gradient control.** John Schulman, Filip
    Wolski, Prafulla Dhariwal, Alec Radford, and Oleg Klimov, “Proximal Policy
    Optimization Algorithms,” arXiv preprint 1707.06347, 2017; no publisher
    pagination. [Primary author paper](https://arxiv.org/abs/1707.06347).
    Clipped policy updates allow several minibatch passes over a collected
    rollout batch. The [serial control](HIERARCHY_EXPERIMENTS.md#retired-experiments)
    independently adapts clipped categorical updates to exact saved legal menus.
    CPU/CUDA mechanics pass. VivaPlace's separate two-seed native trial retains
    a small IBM18 gain; this is a local result, not a forecast from the paper.
    The later [coordinate generator](HIERARCHY_EXPERIMENTS.md#retired-experiments)
    independently combines categorical hierarchy choice and Gaussian latent
    coordinates with PPO. Likelihoods use raw actions, while deterministic
    feasibility repair affects the rewarded placement. That first generative
    adaptation loses quality despite lower rollout time and is not selected.
    The [global-scan continuation](HIERARCHY_EXPERIMENTS.md#retired-experiments)
    independently uses a joint Gaussian action across all generated proposals.
    Exact selection and repair are deterministic environment operations; the
    PPO likelihood includes the complete raw action, rather than only its
    winning component. This is a separate local experiment and compute budget.
    Its first two-seed trial rejects retraining because only one seed improves
    on frozen global search; the lower frozen-search proxy uses many more exact
    evaluations. Neither result is a published PPO or GPU-efficiency claim.
    For the later [stagnation diagnosis](HIERARCHY_EXPERIMENTS.md#retired-experiments),
    OpenAI contributors, “Proximal Policy Optimization,” *Spinning Up*
    documentation, accessed 2026-11-27, unpaginated and without a separate DOI,
    [official explanation](https://spinningup.openai.com/en/latest/algorithms/ppo.html),
    verifies that PPO-Clip is not a hard KL constraint and describes KL early
    stopping. The diagnosis replays existing updates and compares actor/critic
    loss branches; it does not promote a new optimizer safeguard or attribute
    VivaPlace's measured drift to a result claimed by the source.

49. **GAE — research-only learned-value control.** John Schulman, Philipp
    Moritz, Sergey Levine, Michael I. Jordan, and Pieter Abbeel,
    “High-Dimensional Continuous Control Using Generalized Advantage
    Estimation,” ICLR 2016, unpaginated conference paper; author version
    arXiv:1506.02438v6, 2018.
    [Primary author paper](https://arxiv.org/pdf/1506.02438).
    Supplies the value-based advantage-estimation approach for a PPO control;
    the serial PPO control uses lambda 0.95 and discount one with explicit terminal
    masks. This does not replace the original REINFORCE EMA baseline or establish
    a placement gain from the paper's continuous-control results.

50. **IQL — future work: offline transition learning.** Ilya Kostrikov,
    Ashvin Nair, and Sergey Levine, “Offline Reinforcement Learning with
    Implicit Q-Learning,” ICLR 2022, unpaginated conference paper; author
    preprint arXiv:2110.06169, 2021.
    [Primary author paper](https://arxiv.org/abs/2110.06169).
    In-sample value learning and advantage-weighted policy extraction motivate
    an offline alternative after collecting diverse, successful transitions.
    Static one-step candidate labels are not a complete sequential RL dataset.

51. **AWAC — future work: offline-to-online policy training.** Ashvin Nair,
    Abhishek Gupta, Murtaza Dalal, and Sergey Levine, “AWAC: Accelerating
    Online Reinforcement Learning with Offline Datasets,” arXiv:2006.09359,
    2020, revised author version 2021; no publisher pagination cited.
    [Primary author paper](https://arxiv.org/abs/2006.09359),
    [author project](https://awacrl.github.io/).
    Reuses prior demonstrations and suboptimal transitions before online
    improvement. Its robot-control results are not placement measurements.

52. **Double DQN — future work: minimal value-based replay control.** Hado
    van Hasselt, Arthur Guez, and David Silver, “Deep Reinforcement Learning
    with Double Q-Learning,” AAAI 2016, volume 30(1), pp. 2094–2100.
    DOI: **10.1609/aaai.v30i1.10295**.
    [Primary author paper](https://arxiv.org/abs/1509.06461).
    Separates target-action selection from evaluation to address overestimation.
    A variable-candidate placement head would need action descriptors and next
    masks, rather than a fixed semantic interpretation of shortlist indices.

53. **DiversePlace — future work, recent preprint: curriculum and archives.**
    Wenrui Zhou, Jiashun Liu, Wenji Fang, Zhiyao Xie, and Ling Pan,
    “DiversePlace: Diversity-Seeking Curriculum Reinforcement Learning for
    Macro Placement,” arXiv:2611.34472v1, 25 November 2026; no verified
    peer-reviewed venue or publisher pagination.
    [Primary preprint](https://arxiv.org/html/2611.34472v1).
    Expanding placement horizons and quality-gated archives motivate curriculum
    research. Its diversity reward and HPWL objective are not proposed as
    replacements for VivaPlace's exact-proxy acceptance objective.

54. **Chip placement diffusion — future work: dataset generation context.**
    Vint Lee, Minh Nguyen, Leena Elzeiny, Chun Deng, Pieter Abbeel, and John
    Wawrzynek, “Chip Placement with Diffusion Models,” ICML 2025, PMLR 267,
    pp. 33499–33514.
    [Primary proceedings](https://proceedings.mlr.press/v267/lee25y.html).
    Large synthetic pretraining corpora and guided sampling offer a different
    approach to transfer. This would be a substantial proposal-model change,
    without native guarantees for our hierarchy/margin contract; not implemented.
    The [direct coordinate experiment](HIERARCHY_EXPERIMENTS.md#retired-experiments)
    shares the motivation for learned placement generation, but implements a
    bounded Gaussian patch policy, not diffusion or the paper's data generator.

55. **EXPlace — research context: explicit placement knowledge.** Chengrui
    Gao, Yunqi Shi, Ke Xue, Ruo-Tong Chen, Siyuan Xu, Mingxuan Yuan, Chao Qian,
    and Zhi-Hua Zhou, “Expertise Can Be Helpful for Reinforcement Learning-based
    Macro Placement,” ICLR 2026, unpaginated conference paper.
    [Primary paper](https://openreview.net/pdf/3c5ad9254df0e7614e6eae0c9b6830f04a287f71.pdf),
    [official implementation](https://github.com/lamda-bbo/EXPlace).
    The accessible author implementation uses PPO and explicit structural
    masks/features. Those ideas inform the review; its reward mixture, tool
    dependencies, and reported PPA gains are not adopted or reproduced.

56. **GRPO — lower-priority future work: group-relative policy updates.**
    Zhihong Shao, Peiyi Wang, Qihao Zhu, Runxin Xu, Junxiao Song, Xiao Bi,
    Haowei Zhang, Mingchuan Zhang, Y. K. Li, Y. Wu, and Daya Guo,
    “DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open
    Language Models,” arXiv:2402.03300v3, 2024; no publisher pagination.
    [Primary author paper](https://arxiv.org/abs/2402.03300).
    Introduces GRPO in language-model training. Group-relative normalization
    supplies no reward contrast when all placement rollouts have equal retained
    return; this is our applicability analysis, not a paper result on placement.

57. **AWR — independently adapted, offline research only.** Xue Bin Peng,
    Aviral Kumar, Grace Zhang, and Sergey Levine, “Advantage-Weighted Regression:
    Simple and Scalable Off-Policy Reinforcement Learning,” arXiv:1910.00177,
    2019, revised 7 October 2019; no publisher pagination.
    DOI: **10.48550/arXiv.1910.00177**.
    [Primary author paper](https://arxiv.org/abs/1910.00177).
    The atomic placement experiment uses exact counterfactual value regression
    and gain-weighted coordinate imitation. It does not implement the paper's
    return estimator or claim faithful AWR reproduction. Source results are not
    VivaPlace placement measurements.

58. **Self-Imitation Learning — independently adapted, offline research only.**
    Junhyuk Oh, Yijie Guo, Satinder Singh, and Honglak Lee, “Self-Imitation
    Learning,” ICML 2018, PMLR 80, pp. 3878–3887.
    [Primary proceedings](https://proceedings.mlr.press/v80/oh18b.html).
    Replaying successful actions motivates mode-conditioned imitation of
    exact-improving atomic placements. The implementation also regresses every
    scored negative counterfactual, without the paper's actor-critic objective.
    See the [atomic training protocol](HIERARCHY_EXPERIMENTS.md#retired-experiments).

59. **GraphGPS — independently adapted architecture, offline research only.**
    Ladislav Rampášek, Michael Galkin, Vijay Prakash Dwivedi, Anh Tuan Luu,
    Guy Wolf, and Dominique Beaini, “Recipe for a General, Powerful, Scalable
    Graph Transformer,” NeurIPS 2022, vol. 35, pp. 14501–14515.
    DOI: **10.52202/068431-1054**.
    [Primary proceedings](https://proceedings.neurips.cc/paper_files/paper/2022/hash/5d4834a159f1547b267a05a4e2b7cf5e-Abstract-Conference.html).
    The cross-net experiment combines the existing local hierarchy encoder,
    an auxiliary pin/net communication block, and pooled global attention.
    This follows the local/global design principle, without reproducing GPS
    or claiming that our retained dense local/global blocks have linear cost.

60. **AllSet — independently adapted hypergraph communication, offline research only.**
    Eli Chien, Chao Pan, Jianhao Peng, and Olgica Milenkovic, “You are AllSet:
    A Multiset Function Framework for Hypergraph Neural Networks,” ICLR 2022,
    unpaginated conference paper, arXiv:2106.13264v4.
    DOI: **10.48550/arXiv.2106.13264**.
    [Primary author paper](https://arxiv.org/abs/2106.13264).
    Learned pin-to-net-to-macro aggregation motivates sparse cross-hierarchy
    context. Our pin geometry, protected hierarchy, decoder and exact-score
    training are independent adaptations; the source's node-classification
    results do not establish placement gains. See the
    [cross-net experiment](HIERARCHY_EXPERIMENTS.md#retired-experiments).

<a id="ref-61"></a>

61. **PyTorch compiler API — offline execution probe only.**
    PyTorch contributors, `torch.compile`, PyTorch 2.4.1 software/API reference
    (2024); unpaginated, no DOI.
    [Versioned primary API source and docstring](https://github.com/pytorch/pytorch/blob/v2.4.1/torch/__init__.py),
    [release](https://github.com/pytorch/pytorch/releases/tag/v2.4.1).
    The endpoint-pressure probe uses dynamic full-graph compilation of the
    existing tensor equations. It claims no placement gain or source-reported
    speedup. The first variant fails API rounding and scalar-index capture;
    the follow-up keeps API/discrete geometry eager. See the
    [repair experiment](HIERARCHY_EXPERIMENTS.md#retired-experiments).

The proposed adaptations and their priorities are recorded in the
[training methods review](HIERARCHY_EXPERIMENTS.md#retired-experiments).
References 42–61 are research context, independent experiments, or future work; none adds a production
operator or establishes a new VivaPlace score.

## Runtime research

The [IBM performance review](PERFORMANCE_RESEARCH.md) maps references
[21](#ref-21) and 62–65 to measured costs. The [placer experiments](PERFORMANCE_RESEARCH.md#experiment-results)
use separate measurements from the papers.

<a id="ref-62"></a>

62. **Deterministic placement — speculative scoring rejected.** Adrian Ludwin and
    Vaughn Betz, “Efficient and Deterministic Parallel Placement for FPGAs,”
    ACM Transactions on Design Automation of Electronic Systems 16(3),
    2011, article 22, 23 pages.
    [DOI](https://doi.org/10.1145/1970353.1970355) ·
    [Author PDF](https://www.eecg.toronto.edu/~vaughn/papers/todaes2011_parallel_place.pdf).
    Section 4.3 discusses detecting interactions between proposed moves.
    The independent trial invalidated pending scores after each commit.
    The extra work slowed search.

<a id="ref-63"></a>

63. **Halide — research context.** Jonathan Ragan-Kelley, Connelly Barnes,
    Andrew Adams, Sylvain Paris, Frédo Durand and Saman Amarasinghe,
    “Halide: A Language and Compiler for Optimizing Parallelism, Locality,
    and Recomputation in Image Processing Pipelines,” ACM PLDI 2013,
    pp. 519–530.
    [DOI](https://doi.org/10.1145/2491956.2462176) ·
    [Author PDF](https://www.connellybarnes.com/work/publications/2013_halide_pldi.pdf).
    A Numba experiment rejected row-wise smoothing and retained sparse
    density updates. Both apply locality ideas independently of Halide.

<a id="ref-64"></a>

64. **SOCK — research context.** Edward Oakes, Leon Yang, Dennis Zhou,
    Kevin Houck, Tyler Harter, Andrea C. Arpaci-Dusseau and Remzi H.
    Arpaci-Dusseau, “SOCK: Rapid Task Provisioning with Serverless-Optimized
    Containers,” USENIX ATC 2018, pp. 57–70.
    [USENIX paper and proceedings metadata](https://www.usenix.org/conference/atc18/presentation/oakes).
    The development runner independently reuses imports in spawned workers.
    Each design has its own placement and evaluator state.

<a id="ref-65"></a>

65. **WarpSelect — research context.** Jeff Johnson, Matthijs Douze and
    Hervé Jégou, “Billion-Scale Similarity Search with GPUs,” IEEE Transactions
    on Big Data 7(3), 2021, pp. 535–547.
    [DOI](https://doi.org/10.1109/TBDATA.2019.2921572) ·
    [Author preprint](https://arxiv.org/abs/1702.08734).
    The production CUDA reducer uses an independent block-wide radix
    selection algorithm with register-resident keys. The paper's WarpSelect
    targets nearest-neighbor search with different precision.

## Project, Evaluator, Data, and Tool Links

| Resource | Link | Use in this repository |
| --- | --- | --- |
| Partcl/HRT Macro Placement Challenge | [challenge repository](https://github.com/partcleda/macro-place-challenge-2026) | Rules, harness, packaging, and leaderboard context |
| Partcl MacroPlacement fork | [submodule source](https://github.com/partcleda/MacroPlacement) | The checked-out `external/MacroPlacement` evaluator fork |
| TILOS MacroPlacement | [upstream repository](https://github.com/TILOS-AI-Institute/MacroPlacement) | Exact evaluator, testcases, enablements, and reproducibility material |
| TILOS proxy definition | [Proxy Cost documentation](https://tilos-ai-institute.github.io/MacroPlacement/Docs/ProxyCost/) | Wirelength, density, and congestion objective definition |
| TILOS `PlacementCost` implementation | [source file](https://github.com/TILOS-AI-Institute/MacroPlacement/blob/main/CodeElements/Plc_client/plc_client_os.py) | Scalar reference for scoring and verification |
| DREAMPlace | [repository](https://github.com/limbo018/DREAMPlace), [release 4.1.0](https://github.com/limbo018/DREAMPlace/releases/tag/4.1.0), [pinned upstream commit](https://github.com/limbo018/DREAMPlace/commit/37214b40fe3837cc7d392c7d6092ccd6ff04a02c) | Required global-placement engine and reproducible source pin |
| Circuit Training | [repository](https://github.com/google-research/circuit_training) | File-format and proxy-objective lineage; the RL placer is not run |
| OpenROAD | [repository](https://github.com/The-OpenROAD-Project/OpenROAD) | Open-source EDA-flow and NG45 interoperability context |
| FreePDK45 / NanGate45 | [NCSU FreePDK45 page](https://eda.ncsu.edu/freepdk/freepdk45/) | Open 45-nm enablement context for commercial-style tests |
| PyTorch CUDA 12.1 wheels | [package index](https://download.pytorch.org/whl/cu121) | Pinned DREAMPlace build environment |

## Direct Python and Build Dependencies

The root project declares dependencies in [pyproject.toml](../pyproject.toml)
and locks versions in [uv.lock](../uv.lock). DREAMPlace uses separate
[Python requirements](../scripts/dreamplace/requirements.txt) and a
[Linux toolchain lock](../scripts/dreamplace/environment-linux-64.lock).

| Category | Projects |
| --- | --- |
| Runtime | [Python](https://www.python.org/), [PyTorch](https://pytorch.org/), [NumPy](https://numpy.org/), [Numba](https://numba.pydata.org/), [Matplotlib](https://matplotlib.org/), [tqdm](https://tqdm.github.io/), [Abseil Python](https://github.com/abseil/abseil-py) |
| Optional ML and baselines | [XGBoost](https://xgboost.readthedocs.io/), [scikit-learn](https://scikit-learn.org/), [PyTorch Geometric](https://pytorch-geometric.readthedocs.io/), [SciPy](https://scipy.org/) |
| Optional live visualization | [PyQtGraph 0.14 documentation](https://pyqtgraph.readthedocs.io/en/latest/), [PySide6 package metadata](https://pypi.org/project/PySide6/), [ImageIO documentation](https://imageio.readthedocs.io/), [imageio-ffmpeg package metadata](https://pypi.org/project/imageio-ffmpeg/) |
| Test and style | [pytest](https://pytest.org/), [pytest-cov](https://pytest-cov.readthedocs.io/), [Black](https://black.readthedocs.io/), [Flake8](https://flake8.pycqa.org/) |
| Environment and native build | [uv](https://docs.astral.sh/uv/), [micromamba](https://mamba.readthedocs.io/), [CMake](https://cmake.org/), [GCC](https://gcc.gnu.org/), [CUDA Toolkit](https://developer.nvidia.com/cuda-toolkit) |

## Scope Boundary

This index intentionally does not copy every transitive citation or URL from
the vendored `external/MacroPlacement`, generated `dreamplace_src`,
`dreamplace_build`, or `uv.lock` trees. Those include hundreds of upstream
papers, package artifact URLs, badge links, and third-party implementation
references that VivaPlace does not directly select. For those complete
upstream inventories, see the [DREAMPlace publication
list](https://github.com/limbo018/DREAMPlace#publications), the
[TILOS MacroPlacement documentation](https://tilos-ai-institute.github.io/MacroPlacement/),
and the dependency lockfiles. Apache license URLs are licensing boilerplate,
not research references, and are likewise not duplicated here.
