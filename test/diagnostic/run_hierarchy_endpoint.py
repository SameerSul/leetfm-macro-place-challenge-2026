"""Frozen endpoint replay: eager materialized versus cached streamed search."""

from run_hierarchy_rl import configure_scoring, configure_training, verify_result

import argparse
from copy import deepcopy
from dataclasses import fields
import hashlib
import json
from functools import lru_cache
import pickle
from pathlib import Path
import resource
import shutil
import time

import numpy as np
import torch

from hierarchy_endpoint_replay import EndpointEpisode, load_endpoint_policy, refined_rollout
import hierarchy_endpoint_replay as endpoint_replay
from placer.learning.hierarchy_data import ROOT
from hierarchy_refinement_stream import refined_streamed_rollout
from hierarchy_endpoint_batched import BatchedEndpointPressure
from macro_place.objective import compute_proxy_cost
from macro_place.utils import validate_placement
from placer.local_search.adjacent_cluster_transfer import _transfer_ownership
from placer.local_search.cluster_tile_rearrange import _leaf_units
import replay_cluster_tiles
from run_hierarchy_atomic import install_fixture_loader, write_json
from run_hierarchy_generator import sha
from run_hierarchy_global import audit_hierarchy
from run_hierarchy_gnn import read_snapshot
from utils import constants as const


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--benchmark", required=True)
    parser.add_argument("--fixture-manifest", type=Path)
    parser.add_argument("--arm", choices=("materialized", "streamed"), default="streamed")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.out.exists():
        raise ValueError("use a new replay directory")
    configure_training()
    configure_scoring()
    saved = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    if saved.get("schema") != 8:
        raise ValueError("a schema-8 endpoint checkpoint is required")
    parent_path = ROOT / saved["parent"]["path"]
    inputs = [args.checkpoint, parent_path, Path(__file__)]
    if args.fixture_manifest:
        manifest = json.loads(args.fixture_manifest.read_text())
        if args.benchmark not in manifest["sources"]:
            raise ValueError("the fixture manifest does not contain this benchmark")
        install_fixture_loader(manifest)
        source = Path(manifest["sources"][args.benchmark])
        inputs.append(args.fixture_manifest)
    else:
        source = ROOT / "external/MacroPlacement/Testcases/ICCAD04" / args.benchmark
    inputs.extend(source / suffix for suffix in ("netlist.pb.txt", "initial.plc"))
    inputs.extend(args.inputs / f"{args.benchmark}{s}" for s in (".npy", "_final.pkl"))
    sources = list((ROOT / "src").rglob("*.py")) + list((ROOT / "test").rglob("*.py"))
    hashes = {str(p): sha(p) for p in sources + inputs}
    args.out.mkdir(parents=True)
    for path in sources:
        target = args.out / "source_snapshot" / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    write_json(
        args.out / "manifest.json",
        dict(
            arm=args.arm,
            benchmark=args.benchmark,
            device=args.device,
            cohort_seed=10001,
            warmup_rollouts=0,
            measured_rollouts=1,
            comparison="Each arm runs in its own fresh process; paired ordering and source equality require a separate audit.",
            production_promoted=False,
            sources_and_inputs_sha256=hashes,
        ),
    )
    if args.arm == "materialized":
        # The reference arm uses eager context; this command runs in a fresh process.
        endpoint_replay.CachedEndpointPressure = BatchedEndpointPressure
    policy = load_endpoint_policy(args.checkpoint, ROOT, args.device)
    ReplayEpisode = EndpointEpisode
    if policy.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(policy.device)
    for phase in ("measured",):
        policy.endpoint_rows = []
        env = ReplayEpisode(args.inputs, args.benchmark, policy)
        if policy.device.type == "cuda":
            torch.cuda.synchronize(policy.device)
        tick = time.perf_counter()
        if args.arm == "materialized":
            history = refined_rollout(env, policy, np.random.default_rng(10001))
            work = []
        else:
            history, work = refined_streamed_rollout(env, policy, np.random.default_rng(10001))
        if policy.device.type == "cuda":
            torch.cuda.synchronize(policy.device)
        elapsed = time.perf_counter() - tick
        trace = [t.details for t in history]
    rollout_peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rollout_cuda_peak = (
        torch.cuda.max_memory_allocated(policy.device) if policy.device.type == "cuda" else 0
    )
    row = verify_result(env, history, args.out / "positions", f"{args.arm}_memory_replay")
    _, literal_plc = replay_cluster_tiles.load(args.benchmark)
    literal_plc.get_ref_node_id = lru_cache(maxsize=len(literal_plc.modules_w_pins) + 1)(
        literal_plc.get_ref_node_id
    )
    literal = compute_proxy_cost(
        torch.from_numpy(env.best.astype(np.float32)), env.benchmark, literal_plc
    )
    assert literal["overlap_count"] == 0 and abs(literal["proxy_cost"] - row["after"]) <= 1e-9
    row.update(
        independent_literal_scalar_verified=True,
        independent_scalar_difference=abs(literal["proxy_cost"] - row["after"]),
    )
    source = read_snapshot(args.inputs / f"{args.benchmark}_final.pkl", final=True)
    h, old = env.data["hierarchy"], source["hierarchy"]
    for key in ("limits", "hard_quality_limit"):
        assert pickle.dumps(env.data[key]) == pickle.dumps(source[key]), key
    for field in fields(h):
        if field.name != "location_graph" and (
            not env.transfers or field.name not in {"labels", "clusters", "cluster_softs", "edges"}
        ):
            assert pickle.dumps(getattr(h, field.name)) == pickle.dumps(
                getattr(old, field.name)
            ), field.name
    assert all(len(h.clusters[c]) for c, m in old.clusters.items() if len(m))
    units = _leaf_units(old, ~env.fixed, env.n, min_units=1)
    eligible = np.zeros(len(env.initial), dtype=bool)
    for group_units in units.values():
        for unit in group_units:
            eligible[unit] = True
    for index, node in h.location_graph.macros.items():
        old_node = old.location_graph.macros[index]
        for key in (
            "index",
            "module_index",
            "name",
            "kind",
            "size",
            "subcluster_id",
            "parent_id",
            "bridge_clusters",
            "neighbors",
        ):
            assert pickle.dumps(getattr(node, key)) == pickle.dumps(getattr(old_node, key)), key
        if not eligible[index]:
            assert node.cluster_id == old_node.cluster_id
    if old.cluster_source == "hierarchy_path_tags":
        np.testing.assert_array_equal(h.labels, old.labels)
    for bundle in old.active_soft_bundles:
        if bundle.source == "path":
            for k in bundle.members:
                i = env.n + int(k)
                assert (
                    h.location_graph.macros[i].cluster_id == old.location_graph.macros[i].cluster_id
                )
    current = env.initial.astype(np.float32)
    scalar_before = compute_proxy_cost(torch.from_numpy(current), env.benchmark, literal_plc)[
        "proxy_cost"
    ]
    assert abs(scalar_before - row["before"]) <= 1e-9
    staged = dict(source, hierarchy=deepcopy(old))
    for step in row["trace"]:
        assert hashlib.sha256(current.tobytes()).hexdigest() == step["state_sha256"]
        assert abs(scalar_before - step["before"]) <= 1e-9
        indices = np.asarray(step["indices"], dtype=int)
        if len(indices):
            assert eligible[indices].all() and not env.fixed[indices].any()
            previous = current.copy()
            targets = np.asarray(step["targets"], dtype=np.float64)
            np.testing.assert_array_equal(targets, targets.astype(np.float32).astype(float))
            current[indices] = targets
            touched = set(map(int, indices))
            for group_units in units.values():
                for unit in group_units:
                    if touched.intersection(map(int, unit)):
                        assert set(map(int, unit)) <= touched
                        delta = current[unit].astype(float) - previous[unit].astype(float)
                        tolerance = np.spacing(np.abs(current[unit])).astype(float)
                        assert np.all(np.abs(delta - delta[0]) <= 2 * (tolerance + tolerance[0]))
            valid, issues = validate_placement(torch.from_numpy(current), env.benchmark)
            assert valid, issues
            fresh = compute_proxy_cost(torch.from_numpy(current), env.benchmark, literal_plc)
            assert fresh["overlap_count"] == 0
            assert scalar_before - fresh["proxy_cost"] > 1e-6
            if step.get("assignments"):
                assert scalar_before - fresh["proxy_cost"] >= 0.005 * scalar_before
                _transfer_ownership(
                    staged["hierarchy"],
                    {int(k): int(v) for k, v in step["assignments"].items()},
                    env.n,
                )
            scalar_before = fresh["proxy_cost"]
        precise = current.astype(np.float64)
        assert replay_cluster_tiles.contract_for(staged, env.benchmark)(
            precise[: env.n], precise[env.n :]
        )
        assert abs(scalar_before - step["after"]) <= 1e-9
    np.testing.assert_array_equal(current, env.best.astype(np.float32))
    np.testing.assert_array_equal(current[~eligible], env.initial.astype(np.float32)[~eligible])
    row.update(independent_trace_and_protected_metadata_verified=True)
    row.update(
        audit_hierarchy(env),
        measured_rollout_s=elapsed,
        peak_rss_kib=rollout_peak_rss,
        cuda_peak_bytes=(rollout_cuda_peak if policy.device.type == "cuda" else 0),
        work=work,
        cold_rollout_no_warmup=True,
    )
    assert all(x["source_positions_cache_and_hierarchy_unchanged"] for x in policy.endpoint_rows)
    assert all(
        x["stats"]["max_pin_pairs"] <= const.HIER_RL_ENDPOINT_PIN_PAIRS
        and x["stats"]["max_macro_rows"] <= const.HIER_RL_ENDPOINT_PIN_PAIRS
        for x in policy.endpoint_rows
    )
    assert row["counts"]["scan_proposals"] <= const.HIER_RL_FIX_PROPOSALS * len(row["trace"])
    assert row["counts"]["candidate_scores"] <= const.HIER_RL_FIX_PROPOSALS * len(row["trace"])
    for state in work:
        assert state["owner_retained_rows"] <= 2 * const.HIER_RL_FIX_PROPOSALS
        assert state["combined_pool_rows"] <= 3 * const.HIER_RL_FIX_PROPOSALS
        assert state["max_chunk_rows"] <= const.HIER_RL_FIX_QUERY_CHUNK
    write_json(args.out / "endpoint_telemetry.json", policy.endpoint_rows)
    with (args.out / "final.pkl").open("wb") as handle:
        pickle.dump(
            dict(
                env.data,
                hard=env.best[: env.n],
                soft=env.best[env.n :],
                hard_region=env.regions[: env.n],
                region=env.regions[env.n :],
            ),
            handle,
        )
    write_json(args.out / "results.json", row)
    for path, digest in hashes.items():
        if sha(Path(path)) != digest:
            raise ValueError(f"source or input changed: {path}")
    write_json(
        args.out / "artifact_audit.json",
        dict(all_hashes_verified=True, sources=len(sources), inputs=len(inputs)),
    )
    print(
        "STREAM "
        + json.dumps(
            {
                k: row[k]
                for k in ("benchmark", "model", "after", "measured_rollout_s", "peak_rss_kib")
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
