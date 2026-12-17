"""Rank complete-unit moves and retain one independently exact-scored improvement."""

from functools import lru_cache
import hashlib

import numpy as np
import torch

from macro_place.utils import validate_placement
from placer.learning.cuda_ranking import cuda_ranking
from placer.learning.hierarchy_data import ROOT, pack, propose
from placer.learning.spatial import SpatialTransformer, architecture, rank_candidates
from placer.local_search.cluster_tile_rearrange import _leaf_units, _tail_view
from placer.local_search.hierarchy_quality import (
    hierarchy_island_contract,
    hierarchy_island_metrics,
)
from placer.plc.placement import clamp_in_bounds
from placer.scoring.exact import _exact_proxy
from placer.scoring.incremental import IncrementalScorer
from placer.shared.geometry import hard_api_legal
from utils import constants as const
from utils.config import _GPU_DEVICE


@lru_cache(maxsize=1)
def load_ranker():
    path = ROOT / const.HIER_TRANSFORMER_CHECKPOINT
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != "da2e14fa8f3ffadd195f766150f52cfb7eee7b68e6efda0b0c162f0a5a6a1c87":
        raise ValueError("unexpected spatial checkpoint digest")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if (
        saved.get("schema") != "spatial-trial-v1"
        or saved.get("arm") != "spatial"
        or saved.get("seed") != 0
        or saved.get("architecture") != architecture()
    ):
        raise ValueError("incompatible spatial checkpoint")
    with torch.random.fork_rng(devices=[]):
        model = SpatialTransformer()
    model.load_state_dict(saved["weights"], strict=True)
    if any(not torch.isfinite(value).all() for value in model.state_dict().values()):
        raise ValueError("nonfinite transformer checkpoint weights")
    model.eval().requires_grad_(False)
    return model.to(_GPU_DEVICE), digest, saved["train"]


def _failed_geometry(baseline, benchmark, hierarchy, limits):
    """Only spread and box span depend exclusively on the island's own hard members."""
    if not limits:
        return []
    n = benchmark.num_hard_macros
    metrics = hierarchy_island_metrics(
        baseline[:n],
        baseline[n:],
        hierarchy.clusters,
        hierarchy.cluster_softs,
        benchmark.macro_sizes.numpy()[:n],
        benchmark.canvas_width,
        benchmark.canvas_height,
        cluster_ids=limits,
        diagnostics=False,
    )
    _, violations = hierarchy_island_contract(metrics, limits)
    return [
        np.asarray(hierarchy.clusters[cid], dtype=int)
        for cid in metrics
        if f"island_{cid}_spread" in violations or f"island_{cid}_bbox_span" in violations
    ]


def final_transformer_relief(
    hard,
    soft,
    benchmark,
    plc,
    hierarchy,
    candidate_allowed,
    *,
    hard_region,
    soft_region,
    model,
    fallback_seed=None,
    island_limits=None,
):
    """Compare at most 16 admitted candidates from one immutable floor snapshot."""
    stats = dict(
        candidates=0,
        scored=0,
        accepts=0,
        hierarchy_rejects=0,
        unchanged_island_rejects=0,
        restored_seed=False,
        full_exact_scored=0,
        retained_indices=[],
        retained_before=[],
        retained_after=[],
    )
    baseline = clamp_in_bounds(
        torch.from_numpy(np.vstack([hard, soft]).astype(np.float32)),
        benchmark,
    ).numpy()
    positions = baseline.astype(np.float64)
    n = len(hard)
    units = _leaf_units(hierarchy, ~benchmark.macro_fixed.numpy(), n, min_units=1)

    def exact(xy):
        # This pass owns its score transactions; the global rollback-cache bug remains open.
        plc._last_pos_cache = None
        score = float(_exact_proxy(torch.from_numpy(xy), benchmark, plc))
        stats["full_exact_scored"] += 1
        if not np.isfinite(score):
            raise ValueError("nonfinite transformer exact proxy")
        return score

    before = exact(baseline)
    best, best_score = baseline, before
    retained = baseline
    try:
        if units:
            field = _tail_view(IncrementalScorer(plc, benchmark, baseline))["field"]
            gpu = cuda_ranking(model)
            candidates, regions = propose(
                hierarchy,
                benchmark,
                positions,
                np.vstack([hard_region, soft_region]),
                field,
                units,
                gpu,
            )
            stats["candidates"] = len(candidates)
            if candidates:
                if gpu is not None:
                    order = gpu.order(
                        model, hierarchy, benchmark, positions, regions, field, candidates
                    )
                else:
                    batch = pack(hierarchy, benchmark, positions, regions, field, candidates)
                    scores = rank_candidates(
                        model,
                        batch,
                        (benchmark.canvas_width, benchmark.canvas_height),
                        hierarchy.location_graph,
                    )
                    order = np.argsort(-scores, kind="stable")
                fixed = benchmark.macro_fixed.numpy()
                failed = _failed_geometry(baseline, benchmark, hierarchy, island_limits)
                for index in order:
                    if stats["scored"] >= const.HIER_TRANSFORMER_EXACT_K:
                        break
                    candidate = candidates[int(index)]
                    trial = baseline.copy()
                    trial[candidate.indices] = candidate.targets
                    if any(np.array_equal(trial[ids], baseline[ids]) for ids in failed):
                        stats["unchanged_island_rejects"] += 1
                        stats["hierarchy_rejects"] += 1
                        continue
                    moved = candidate.indices[candidate.indices < n]
                    if (
                        not np.array_equal(trial[fixed], baseline[fixed])
                        or not hard_api_legal(
                            trial[:n],
                            benchmark.macro_sizes.numpy()[:n],
                            (benchmark.canvas_width, benchmark.canvas_height),
                            moved,
                        )
                        or not candidate_allowed(trial[:n], trial[n:])
                    ):
                        stats["hierarchy_rejects"] += 1
                        continue
                    score = exact(trial)
                    stats["scored"] += 1
                    if score < best_score - 1e-6:
                        best, best_score = trial, score
        valid, issues = validate_placement(torch.from_numpy(best), benchmark, check_overlaps=False)
        hard_valid = hard_api_legal(
            best[:n],
            benchmark.macro_sizes.numpy()[:n],
            (benchmark.canvas_width, benchmark.canvas_height),
        )
        if not valid or not hard_valid or not candidate_allowed(best[:n], best[n:]):
            if best is not baseline or fallback_seed is None:
                raise RuntimeError(f"transformer winner fails final legality/contract: {issues}")
            # Restore the selected seed only after all repair candidates fail.
            seed = clamp_in_bounds(
                torch.from_numpy(np.vstack(fallback_seed).astype(np.float32)), benchmark
            )
            xy = seed.numpy()
            valid, issues = validate_placement(seed, benchmark, check_overlaps=False)
            fixed = benchmark.macro_fixed.numpy()
            if (
                not valid
                or not np.array_equal(xy[fixed], benchmark.macro_positions.numpy()[fixed])
                or not hard_api_legal(
                    xy[:n],
                    benchmark.macro_sizes.numpy()[:n],
                    (benchmark.canvas_width, benchmark.canvas_height),
                    centers=True,
                )
                or not candidate_allowed(xy[:n], xy[n:])
            ):
                raise RuntimeError(f"no legal contract-passing seed to restore: {issues}")
            restored_score = exact(xy)
            stats["restored_seed"] = True
            hierarchy.location_graph.synchronize(xy[:n], xy[n:])
            retained = xy
            return xy[:n].astype(float), xy[n:].astype(float), before, restored_score, stats
        verified = exact(best)
        if best_score < before - 1e-6 and verified < before - 1e-6:
            stats["accepts"] = 1
            moved = np.flatnonzero(np.any(best != baseline, axis=1))
            stats["retained_indices"] = moved.tolist()
            stats["retained_before"] = baseline[moved].tolist()
            stats["retained_after"] = best[moved].tolist()
            hierarchy.location_graph.synchronize(best[:n], best[n:])
            retained = best
            return best[:n].astype(np.float64), best[n:].astype(np.float64), before, verified, stats
        # The original centers can be outside the canvas before API clamping.
        return positions[:n], positions[n:], before, before, stats
    finally:
        exact(retained)
