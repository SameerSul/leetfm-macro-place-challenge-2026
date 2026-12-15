"""Compare GPU consensus with the production ranker on identical post-tile floors."""

import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from run_consensus_placement import consensus
from run_hierarchy_gnn import read_snapshot
from replay_cluster_tiles import contract_for, load
from macro_place.objective import compute_proxy_cost
from macro_place.utils import validate_placement
from placer.learning import refinement
from placer.shared.geometry import hard_api_legal


def incoming(after, record):
    before = after.copy()
    indices = np.asarray(record["retained_indices"], dtype=np.int64)
    if bool(indices.size) != bool(record["retained_accepts"]):
        raise ValueError("inconsistent retained move")
    if indices.size:
        np.testing.assert_array_equal(
            after[indices], np.asarray(record["retained_after"], np.float32)
        )
        before[indices] = np.asarray(record["retained_before"], np.float32)
    return before


def compare(directory, result, record, lineage, out):
    name = result["benchmark"]
    assert result["valid"] and not result["overlaps"] and not record["diagnostic_no_deadlines"]
    assert record["checkpoint_sha256"] == lineage["parent"]
    assert record["checkpoint_train"] == lineage["train"]
    parent = np.load(directory / f"{name}.npy")
    xy = incoming(parent, record)
    data = read_snapshot(directory / f"{name}_final.pkl", final=True)
    benchmark, plc = load(name)
    n = benchmark.num_hard_macros
    allowed = contract_for(data, benchmark)
    hierarchy = data["hierarchy"]
    hierarchy.location_graph.synchronize(xy[:n], xy[n:])
    hard, soft, before, score, stats = refinement.final_transformer_relief(
        xy[:n],
        xy[n:],
        benchmark,
        plc,
        hierarchy,
        allowed,
        hard_region=data["hard_region"],
        soft_region=data["region"],
    )
    assert stats["checkpoint_sha256"] == lineage["manifest"]
    assert stats["candidates"] == record["candidates"]
    assert stats["scored"] == record["scored"] <= 16
    assert abs(before - record["proxy_before"]) <= 1e-7 and score <= before + 1e-7
    assert abs(record["proxy_after"] - result["proxy_cost"]) <= 1e-7
    candidate = np.vstack([hard, soft]).astype(np.float32)

    # Literal API scoring must never share the fast scorer's mutable position cache.
    _, scalar = load(name)
    scalar.soft_macro_pin_indices = set(scalar.soft_macro_pin_indices)
    scalar.hard_macro_pin_indices = set(scalar.hard_macro_pin_indices)
    scalar.get_ref_node_id = lru_cache(maxsize=len(scalar.modules_w_pins) + 1)(
        scalar.get_ref_node_id
    )
    fixed = benchmark.macro_fixed.numpy()
    verified = []
    for positions, expected in ((parent, result["proxy_cost"]), (candidate, score)):
        tensor = torch.from_numpy(positions)
        valid, issues = validate_placement(tensor, benchmark)
        assert valid, (name, issues)
        assert hard_api_legal(
            positions[:n],
            benchmark.macro_sizes.numpy()[:n],
            (benchmark.canvas_width, benchmark.canvas_height),
        )
        assert allowed(positions[:n].astype(np.float64), positions[n:].astype(np.float64))
        np.testing.assert_array_equal(positions[fixed], benchmark.macro_positions.numpy()[fixed])
        costs = compute_proxy_cost(tensor, benchmark, scalar)
        assert costs["overlap_count"] == 0 and abs(costs["proxy_cost"] - expected) <= 1e-7
        verified.append(float(costs["proxy_cost"]))
    np.save(out / f"{name}.npy", candidate)
    return dict(
        benchmark=name,
        input_sha256=hashlib.sha256(xy.tobytes()).hexdigest(),
        input_contract=bool(allowed(xy[:n].astype(np.float64), xy[n:].astype(np.float64))),
        trained=name in lineage["train"],
        before=before,
        parent=verified[0],
        average_three=verified[1],
        delta=verified[1] - verified[0],
        **stats,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("inputs", "out", "trial"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    events = map(json.loads, (args.inputs / "trace.jsonl").read_text().splitlines())
    records = {
        e["benchmark"]: e for e in events if e.get("plateau_pass") == "final_transformer_refinement"
    }
    results = json.loads((args.inputs / "results.json").read_text())
    assert len(records) == len(results) > 0
    assert set(records) == {r["benchmark"] for r in results}
    with consensus(args.trial) as lineage, (args.out / "pairs.jsonl").open("x") as output:
        for result in results:
            name = result["benchmark"]
            row = compare(args.inputs, result, records[name], lineage, args.out)
            print(json.dumps(row, allow_nan=False), file=output, flush=True)
            print(name, row["delta"], row["scored"], flush=True)
