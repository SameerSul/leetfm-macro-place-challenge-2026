"""Replay void relocation with its ordinary and halved exact-score quotas."""

import argparse
from contextlib import ExitStack
from copy import deepcopy
from functools import wraps
import inspect
import json
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
import run_dreamplace_cuda_comparison as driver
from replay_cluster_tiles import contract_for, load
from run_hierarchy_gnn import read_snapshot
from placer.pipeline.segments import floorplan_post_coldspot as late
from placer.scoring.exact import exact_proxy_components
from placer.scoring.incremental import IncrementalScorer
from placer.shared.geometry import hard_api_legal


def capture(function, pending):
    @wraps(function)
    def record(*args, **kwargs):
        state = inspect.signature(function).bind(*args, **kwargs).arguments
        for key in ("incremental_scorer", "benchmark", "plc", "deadline"):
            state.pop(key, None)
        pending.append((function, deepcopy(state)))
        result = function(*args, **kwargs)
        record.last_stats = function.last_stats
        return result

    return record


def compare(name, function, state, contract):
    rows = []
    for limit in (state["max_scored"], state["max_scored"] // 2):
        benchmark, plc = load(name)
        params = deepcopy(state)
        xy = np.vstack((params["hard_pos"], params["soft_pos"]))
        params["initial_score"] = exact_proxy_components(xy, benchmark, plc)["proxy"]
        params["incremental_scorer"] = IncrementalScorer(plc, benchmark, xy)
        params["max_scored"] = limit
        params["deadline"] = None
        params["benchmark"] = benchmark
        start = perf_counter()
        hard, soft, accepts, _ = function(**params)
        elapsed = perf_counter() - start
        result = np.vstack((hard, soft)).astype(np.float32)
        n = len(hard)
        fixed = benchmark.macro_fixed.numpy()
        np.testing.assert_array_equal(result[fixed], xy.astype(np.float32)[fixed])
        plc._last_pos_cache = None
        score = exact_proxy_components(result, benchmark, plc)["proxy"]
        rows.append(
            dict(
                limit=limit,
                scored=function.last_stats["scored"],
                accepts=accepts,
                seconds=elapsed,
                before=params["initial_score"],
                after=score,
                contract=bool(contract(result[:n].astype(float), result[n:].astype(float))),
                hard_legal=bool(
                    hard_api_legal(
                        result[:n],
                        benchmark.macro_sizes.numpy()[:n],
                        (benchmark.canvas_width, benchmark.canvas_height),
                    )
                ),
            )
        )
        if len(rows) == 1:
            reference = result
        assert rows[-1]["scored"] <= limit
    assert rows[0]["before"] == rows[1]["before"]
    return dict(
        stage=function.__name__,
        same=bool(np.array_equal(result, reference)),
        full=rows[0],
        reduced=rows[1],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("name")
    args = parser.parse_args()
    pending = []
    with ExitStack() as stack:
        function = late._void_cluster_relocation
        stack.enter_context(patch.object(late, function.__name__, capture(function, pending)))
        stack.enter_context(
            patch.object(
                sys,
                "argv",
                [
                    __file__,
                    "--normal",
                    "--capture-final",
                    "--gpu",
                    "0",
                    "--out",
                    str(args.out),
                    args.name,
                ],
            )
        )
        driver.main()
    data = read_snapshot(args.out / f"{args.name}_final.pkl", final=True)
    bench, _ = load(args.name)
    contract = contract_for(data, bench)
    ((fn, state),) = pending
    rows = [compare(args.name, fn, state, contract)]
    (args.out / "budgets.json").write_text(json.dumps(rows, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
