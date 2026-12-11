"""Rank complete-unit moves and retain one independently exact-scored improvement."""

from functools import lru_cache
import hashlib
from pathlib import Path

import numpy as np
import torch

from macro_place.utils import validate_placement
from placer.learning.hierarchy_data import ROOT, pack, propose
from placer.learning.hierarchy_transformer import HierarchyTransformer
from placer.local_search.cluster_tile_rearrange import _leaf_units, _tail_view
from placer.plc.placement import clamp_in_bounds
from placer.scoring.exact import _exact_proxy
from placer.scoring.incremental import IncrementalScorer
from placer.shared.geometry import hard_api_legal
from utils import constants as const


@lru_cache(maxsize=1)
def _load_model(path):
    path = Path(path)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    expected = dict(
        heads=const.HIER_TRANSFORMER_HEADS,
        exact_hops=const.HIER_TRANSFORMER_EXACT_HOPS,
        hop_buckets=const.HIER_TRANSFORMER_HOP_BUCKETS,
        pair_limit=const.HIER_TRANSFORMER_PAIR_LIMIT,
        geometry_bias_inputs=["dx", "dy", "abs_dx", "abs_dy", "log_edge_weight"],
    )
    if (saved.get("schema") != 1 or saved.get("width") != const.HIER_GNN_WIDTH
            or saved.get("node_features") != 16 or saved.get("transformer") != expected
            or "transformer" not in saved.get("models", {})
            or not isinstance(saved.get("train"), list)):
        raise ValueError("production refinement requires a compatible schema-1 transformer checkpoint")
    # Loading pretrained weights must not advance the placer's random stream.
    with torch.random.fork_rng(devices=[]):
        model = HierarchyTransformer()
    model.load_state_dict(saved["models"]["transformer"], strict=True)
    if any(not torch.isfinite(value).all() for value in model.state_dict().values()):
        raise ValueError("nonfinite transformer checkpoint weights")
    model.eval().requires_grad_(False)
    return model, hashlib.sha256(path.read_bytes()).hexdigest(), saved["train"]


def final_transformer_relief(
    hard, soft, benchmark, plc, hierarchy, candidate_allowed, *, hard_region, soft_region,
):
    """Compare at most 16 admitted candidates from one immutable floor snapshot."""
    model, digest, training_names = _load_model(ROOT / const.HIER_TRANSFORMER_CHECKPOINT)
    stats = dict(candidates=0, scored=0, accepts=0, hierarchy_rejects=0,
                 full_exact_scored=0, checkpoint_sha256=digest,
                 checkpoint_train=training_names, retained_indices=[],
                 retained_before=[], retained_after=[])
    baseline = clamp_in_bounds(
        torch.from_numpy(np.vstack([hard, soft]).astype(np.float32)), benchmark,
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
            candidates, regions = propose(
                hierarchy, benchmark, positions, np.vstack([hard_region, soft_region]), field, units,
            )
            stats["candidates"] = len(candidates)
            if candidates:
                batch = pack(hierarchy, benchmark, positions, regions, field, candidates)
                try:
                    with torch.inference_mode():
                        scores = model(batch).numpy()
                finally:
                    model._layouts.clear()
                if scores.shape != (len(candidates),) or not np.isfinite(scores).all():
                    raise ValueError("invalid transformer candidate scores")
                fixed = benchmark.macro_fixed.numpy()
                for index in np.argsort(-scores, kind="stable"):
                    if stats["scored"] >= const.HIER_TRANSFORMER_EXACT_K:
                        break
                    candidate = candidates[int(index)]
                    trial = baseline.copy()
                    trial[candidate.indices] = candidate.targets
                    moved = candidate.indices[candidate.indices < n]
                    if (not np.array_equal(trial[fixed], baseline[fixed])
                            or not hard_api_legal(trial[:n], benchmark.macro_sizes.numpy()[:n],
                                                  (benchmark.canvas_width, benchmark.canvas_height), moved)
                            or not candidate_allowed(trial[:n], trial[n:])):
                        stats["hierarchy_rejects"] += 1
                        continue
                    score = exact(trial)
                    stats["scored"] += 1
                    if score < best_score - 1e-6:
                        best, best_score = trial, score
        valid, issues = validate_placement(torch.from_numpy(best), benchmark, check_overlaps=False)
        hard_valid = hard_api_legal(best[:n], benchmark.macro_sizes.numpy()[:n],
                                    (benchmark.canvas_width, benchmark.canvas_height))
        if not valid or not hard_valid or not candidate_allowed(best[:n], best[n:]):
            raise RuntimeError(f"transformer winner fails final legality/contract: {issues}")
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
        best = baseline
        return hard, soft, before, before, stats
    finally:
        exact(retained)
