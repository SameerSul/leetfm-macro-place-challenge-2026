"""Exact proxy scoring wrappers over patched PLC methods."""

import atexit
from functools import lru_cache
import time

import numpy as np
import torch
from macro_place.benchmark import Benchmark
from macro_place.objective import compute_proxy_cost

from utils import constants as const
from placer.plc.loader import _load_plc
from placer.plc.placement import _fast_set_placement
from placer.scoring.congestion import _patch_plc_congestion
from placer.scoring.density import _patch_plc_density
from placer.scoring.wirelength import _patch_plc_wirelength

# Optional profiling: count + time full _exact_proxy calls.
_PROFILE_EXACT = const.PROFILE_EXACT
_exact_stats = {"calls": 0, "total_s": 0.0}
if _PROFILE_EXACT:
    atexit.register(
        lambda: print(
            f"[PROFILE_EXACT] _exact_proxy: {_exact_stats['calls']} calls, "
            f"{_exact_stats['total_s']:.2f}s total"
        )
    )


def _exact_proxy(placement: torch.Tensor, benchmark: Benchmark, plc) -> float:
    """Score placement with the fast wirelength, density, and congestion paths."""
    _t0 = time.perf_counter() if _PROFILE_EXACT else 0.0
    _patch_plc_wirelength(plc)
    _patch_plc_congestion(plc)
    _patch_plc_density(plc)
    placement_np = placement.cpu().numpy()
    # The placement tensor carries both hard and soft macro positions.
    _fast_set_placement(plc, placement_np, benchmark)
    wl = plc.get_cost()
    dens = plc.get_density_cost()
    cong = plc.get_congestion_cost()
    if _PROFILE_EXACT:
        _exact_stats["calls"] += 1
        _exact_stats["total_s"] += time.perf_counter() - _t0
    return float(wl + 0.5 * dens + 0.5 * cong)


def checkpoint_scores(benchmark: Benchmark, placements: list[np.ndarray]) -> list[float]:
    """Use an independent, unpatched evaluator at the precision of the returned tensor."""
    search = getattr(benchmark, "_cached_plc", None)
    plc = getattr(search, "_checkpoint_plc", None)
    if plc is not None:
        del search._checkpoint_plc
    else:
        plc = _load_plc(benchmark.name, benchmark, cache=False)
    if plc is None:
        raise RuntimeError("unable to load the checkpoint evaluator")
    # The scalar evaluator repeatedly looks up the same pins on the same netlist.
    plc.soft_macro_pin_indices = set(plc.soft_macro_pin_indices)
    plc.hard_macro_pin_indices = set(plc.hard_macro_pin_indices)
    plc.get_ref_node_id = lru_cache(maxsize=len(plc.modules_w_pins) + 1)(plc.get_ref_node_id)
    scores = []
    for xy in placements:
        cost = compute_proxy_cost(torch.from_numpy(xy.astype(np.float32)), benchmark, plc)
        score = float(cost["proxy_cost"])
        if not np.isfinite(score) or cost["overlap_count"]:
            raise ValueError("invalid evaluator checkpoint")
        scores.append(score)
    return scores


def exact_proxy_components(placement, benchmark: Benchmark, plc) -> dict[str, float]:
    """Set one placement on the PLC and return its exact proxy terms."""
    _patch_plc_wirelength(plc)
    _patch_plc_congestion(plc)
    _patch_plc_density(plc)
    placement_np = np.asarray(placement, dtype=np.float64)
    _fast_set_placement(plc, placement_np, benchmark)
    wirelength = float(plc.get_cost())
    density = float(plc.get_density_cost())
    congestion = float(plc.get_congestion_cost())
    return {
        "wirelength": wirelength,
        "density": density,
        "congestion": congestion,
        "proxy": wirelength + 0.5 * density + 0.5 * congestion,
    }
