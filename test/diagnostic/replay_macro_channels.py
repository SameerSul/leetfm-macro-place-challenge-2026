"""Measure rigid leaf translations that open narrow channels in archived NG45 placements.

Requires unpacked paired-run artifacts. Region windows from the live placer are not
stored in these artifacts. This replay checks the archived final hierarchy contract,
independent NG45 tags, hard legality and official float32 proxy.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from macro_place.evaluate import NG45_BENCHMARKS
from macro_place.objective import compute_proxy_cost
from macro_place.utils import validate_placement
from placer.local_search.hierarchy_model import HierarchyModel
from placer.local_search.hierarchy_quality import hierarchy_quality_vector
from placer.scoring.exact import exact_proxy_components
from test.diagnostic.replay_cluster_tiles import contract_for, load
from test.verification import _verify_ng45_hierarchy_tags as tags


def narrow_channels(xy, size):
    high, low = xy + size / 2, xy - size / 2
    overlap = np.minimum(high[:, None], high) - np.maximum(low[:, None], low)
    result = {}
    for axis in (0, 1):
        gap = -overlap[:, :, axis]
        face = overlap[:, :, 1 - axis]
        for i, j in zip(*np.where(np.triu((gap >= -1e-6) & (gap < 1) & (face >= 5), 1))):
            result[int(i), int(j), axis] = float(gap[i, j]), float(face[i, j])
    return result


def archived_contract(benchmark, plc, baseline, trace):
    rows = list(map(json.loads, trace.read_text().splitlines()))
    final = next(r for r in rows if r.get("stage") == "final")
    transfers = [r for r in rows if r.get("plateau_pass") == "adjacent_cluster_transfer"]
    if not transfers or any(r["accepts"] for r in transfers):
        raise ValueError("An accepted ownership transfer requires the captured final model")
    n = benchmark.num_hard_macros
    hierarchy = HierarchyModel.build(plc, n, len(baseline) - n, benchmark.macro_sizes[:n].numpy())
    projections = (
        (
            "vector",
            hierarchy.clusters,
            hierarchy.cluster_softs,
            hierarchy.bridge_softs,
            hierarchy.edges,
        ),
        (
            "subcluster_vector",
            hierarchy.subclusters,
            hierarchy.subcluster_softs,
            hierarchy.subcluster_bridge_softs,
            hierarchy.subcluster_edges,
        ),
        (
            "parent_vector",
            hierarchy.parent_clusters,
            hierarchy.parent_cluster_softs,
            hierarchy.parent_bridge_softs,
            hierarchy.parent_edges,
        ),
    )
    for key, groups, softs, bridges, edges in projections:
        if groups:
            values = hierarchy_quality_vector(
                baseline[:n],
                baseline[n:],
                groups,
                softs,
                bridges,
                edges,
                benchmark.canvas_width,
                benchmark.canvas_height,
            )
            for term in values:
                np.testing.assert_allclose(
                    values[term], final[key][term], atol=2e-6, rtol=1e-6, err_msg=key + "." + term
                )
    limits = dict(
        hierarchy_contract_limits=final["limits"],
        subhierarchy_contract_active=final["multilevel_contract_active"],
        subcluster_hierarchy_contract_limits=final["subcluster_limits"],
        parent_hierarchy_contract_limits=final["parent_limits"],
        seed_island_limits={int(k): v for k, v in final["island_limits"].items()},
    )
    check = contract_for(
        dict(hierarchy=hierarchy, limits=limits, hard_quality_limit=final["hard_quality_limit"]),
        benchmark,
    )
    assert final["passed"] and check(baseline[:n], baseline[n:])
    return hierarchy, check


def tag_check(benchmark, xy):
    n = benchmark.num_hard_macros
    names = list(benchmark.macro_names[:n])
    depth = tags._best_depth(names)
    groups = tags._tag_groups(names, depth)
    labels = [tags._prefix(k, depth) for k in names]
    diag = np.hypot(benchmark.canvas_width, benchmark.canvas_height)
    initial = benchmark.macro_positions.numpy()[:n].astype(float)
    hard = xy[:n].astype(float)
    radius = tags._mean_group_radius(hard, groups, diag)
    growth = radius / max(tags._mean_group_radius(initial, groups, diag), 1e-12)
    purity_drop = tags._nearest_purity(initial, groups, labels) - tags._nearest_purity(
        hard, groups, labels
    )
    return radius <= tags.MAX_FINAL_RADIUS or (
        growth <= tags.MAX_RADIUS_GROWTH and purity_drop <= tags.MAX_PURITY_DROP
    )


def official_cost(name, xy):
    benchmark, plc = load(name)
    placement = torch.from_numpy(xy)
    assert placement.dtype == torch.float32 and validate_placement(placement, benchmark)[0]
    scores = compute_proxy_cost(placement, benchmark, plc)
    assert scores["overlap_count"] == 0
    return {
        k: float(scores[k])
        for k in ("proxy_cost", "wirelength_cost", "density_cost", "congestion_cost")
    }


def run(name, folder, out, slides, steps=(1, 2, 3), save_candidates=False):
    source = folder / f"{name}.npy"
    baseline = np.load(source)
    b, plc = load(name)
    n = b.num_hard_macros
    sizes = b.macro_sizes.numpy()[:n].astype(float)
    fixed = b.macro_fixed.numpy()
    hierarchy, allowed = archived_contract(b, plc, baseline, folder / "trace.jsonl")
    bundles = [set(group.members + n) for group in hierarchy.active_soft_bundles]
    channels = narrow_channels(baseline[:n], sizes)
    old_length = sum(length for width, length in channels.values())
    before = official_cost(name, baseline)
    score = exact_proxy_components(baseline, b, plc)["proxy"]
    baseline_score = score
    candidates = {}
    candidate_dir = out / f"{name}-candidates"
    if save_candidates:
        candidate_dir.mkdir(exist_ok=True)
    best = baseline
    move = None
    best_channels = channels
    proposed = legal = passing = 0
    for (i, j, axis), (width, face) in channels.items():
        for index, other in ((i, j), (j, i)):
            leaf = hierarchy.labels[index]
            hard = hierarchy.clusters[leaf]
            owned = np.asarray(hierarchy.cluster_softs.get(leaf, []), dtype=int)
            moved = np.r_[hard, owned].astype(int)
            if other in hard or fixed[moved].any():
                continue
            if any(0 < len(group.intersection(moved)) < len(group) for group in bundles):
                continue
            sign = np.sign(baseline[index, axis] - baseline[other, axis])
            for step in steps:
                for slide in slides:
                    trial = baseline.copy()
                    trial[moved, axis] += sign * step
                    trial[moved, 1 - axis] += slide
                    proposed += 1
                    if not validate_placement(torch.from_numpy(trial), b)[0]:
                        continue
                    after_channels = narrow_channels(trial[:n], sizes)
                    if len(after_channels) >= len(channels):
                        continue
                    if sum(v[1] for v in after_channels.values()) >= old_length:
                        continue
                    legal += 1
                    if not allowed(trial[:n], trial[n:]):
                        continue
                    passing += 1
                    proxy = exact_proxy_components(trial, b, plc)["proxy"]
                    if proxy >= baseline_score - 1e-6 or not tag_check(b, trial):
                        continue
                    proposal = dict(
                        pair=[i, j],
                        axis=axis,
                        step=step,
                        slide=slide,
                        leaf=int(leaf),
                        hard=len(hard),
                        owned=len(owned),
                        width=width,
                        face=face,
                    )
                    if save_candidates:
                        key = hashlib.sha256(trial.tobytes()).hexdigest()
                        if key not in candidates:
                            costs = official_cost(name, trial)
                            if costs["proxy_cost"] < before["proxy_cost"] - 1e-6:
                                path = candidate_dir / f"{key}.npy"
                                np.save(path, trial)
                                candidates[key] = dict(
                                    file=path.name,
                                    npy_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                    move=proposal,
                                    **costs,
                                )
                    if proxy < score - 1e-6:
                        score = proxy
                        best = trial
                        best_channels = after_channels
                        move = proposal

    if save_candidates:
        manifest = json.dumps(list(candidates.values()), indent=2) + "\n"
        (candidate_dir / "manifest.json").write_text(manifest)
    after = official_cost(name, best) if move else before
    if after["proxy_cost"] >= before["proxy_cost"] - 1e-6:
        best, after, move, best_channels = baseline, before, None, channels
    assert tag_check(b, best) and allowed(best[:n], best[n:])
    np.testing.assert_array_equal(best[fixed], baseline[fixed])
    destination = out / f"{name}.npy"
    np.save(destination, best)
    return dict(
        design=name,
        proposed=proposed,
        legal_geometry_improved=legal,
        contract_passing=passing,
        channels_before=len(channels),
        channels_after=len(best_channels),
        face_before_um=old_length,
        face_after_um=sum(v[1] for v in best_channels.values()),
        **{f"{k}_before": v for k, v in before.items()},
        **{f"{k}_after": v for k, v in after.items()},
        move=json.dumps(move, separators=(",", ":")),
        independent_tag_pass=True,
        baseline_npy_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        retained_npy_sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--round", type=int, default=1)
    parser.add_argument(
        "--steps", type=float, nargs="+", default=(1, 2, 3), help="Outward distances in microns"
    )
    lateral = parser.add_mutually_exclusive_group()
    lateral.add_argument("--no-slide", action="store_true")
    lateral.add_argument(
        "--slides", type=float, nargs="+", default=(0, -1, 1, -2, 2),
        help="Signed tangential shifts in microns",
    )
    parser.add_argument(
        "--save-candidates", action="store_true",
        help="Export each distinct qualifying placement for downstream routing",
    )
    parser.add_argument(
        "--designs", nargs="+", choices=sorted(NG45_BENCHMARKS), default=sorted(NG45_BENCHMARKS)
    )
    args = parser.parse_args()
    if not all(np.isfinite(v) and v > 0 for v in args.steps):
        parser.error("--steps requires positive finite distances")
    if not all(np.isfinite(v) for v in args.slides):
        parser.error("--slides requires finite distances")
    args.out.mkdir(parents=True, exist_ok=True)
    slides = (0,) if args.no_slide else args.slides
    rows = []
    for name in args.designs:
        (folder,) = args.evidence.glob(f"*/pairs/{name}/round-{args.round}/candidate")
        rows.append(run(name, folder, args.out, slides, args.steps, args.save_candidates))
        print(json.dumps(rows[-1]), flush=True)
    with (args.out / "results.tsv").open("w", newline="") as out:
        writer = csv.DictWriter(out, rows[0].keys(), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
