"""Matched serial and overlapped replay from packed candidates through fresh CPU scores."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from multiprocessing import get_context
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter, process_time, time

from run_hierarchy_consensus import load_models, gpu_order
from train_hierarchy_spatial import DATA, VALIDATION, load_sample
from train_hierarchy_consensus import LABELS
from hierarchy_consensus import Ensemble, prepare, stage, features
from run_hierarchy_gnn import read_snapshot, snapshot_positions
from run_hierarchy_training_trials import sha
from replay_cluster_tiles import load, contract_for
from placer.learning.hierarchy_data import HierarchyBatch, pack, propose
from placer.local_search.cluster_tile_rearrange import _leaf_units, _tail_view
from placer.scoring.incremental import IncrementalScorer
from placer.scoring.exact import _exact_proxy
from placer.shared.geometry import hard_api_legal
from placer.routing import apply as routing
from utils import constants as const
import numpy as np
import torch


def job(name):
    sample, canvas, _ = load_sample(DATA / "baseline", LABELS, name)
    data = read_snapshot(DATA / "baseline" / f"{name}_final.pkl", final=True)
    benchmark, plc = load(name)
    api, xy = snapshot_positions(data, benchmark)
    n = benchmark.num_hard_macros
    plc._last_pos_cache = None
    _exact_proxy(api, benchmark, plc)
    field = _tail_view(IncrementalScorer(plc, benchmark, xy))["field"]
    units = _leaf_units(data["hierarchy"], ~benchmark.macro_fixed.numpy(), n, min_units=1)
    candidates, regions = propose(
        data["hierarchy"],
        benchmark,
        xy,
        np.vstack([data["hard_region"], data["region"]]),
        field,
        units,
    )
    batch = pack(data["hierarchy"], benchmark, xy, regions, field, candidates)
    torch.testing.assert_close(asdict(batch), sample["batch"], rtol=0, atol=0)
    allowed = contract_for(data, benchmark)
    sizes = benchmark.macro_sizes.numpy()[:n]
    fixed = benchmark.macro_fixed.numpy()

    def exact(pos):
        plc._last_pos_cache = None
        return float(_exact_proxy(torch.from_numpy(pos), benchmark, plc))

    def score(order):
        chosen = []
        try:
            for idx in order.tolist():
                candidate = candidates[idx]
                trial = xy.copy()
                trial[candidate.indices] = candidate.targets
                if (
                    not np.array_equal(trial[fixed], xy[fixed])
                    or not hard_api_legal(
                        trial[:n], sizes, canvas, candidate.indices[candidate.indices < n]
                    )
                    or not allowed(trial[:n], trial[n:])
                ):
                    continue
                gain = sample["baseline"] - exact(trial)
                if not np.isfinite(gain) or abs(gain - float(sample["gains"][idx])) > 1e-6:
                    raise ValueError(f"{name} fresh CPU proxy drift")
                chosen.append((idx, gain))
                if len(chosen) == const.HIER_TRANSFORMER_EXACT_K:
                    break
            expected = order[sample["eligible"][order]][: const.HIER_TRANSFORMER_EXACT_K]
            if [i for i, g in chosen] != expected.tolist():
                raise ValueError(f"{name} fresh and archived admission differ")
            return chosen
        finally:
            restored = exact(xy)
            if not np.isfinite(restored) or abs(restored - sample["baseline"]) > 1e-6:
                raise ValueError(f"{name} baseline restoration failed")

    return score


@lru_cache(maxsize=len(VALIDATION))
def packed(name):
    sample, canvas, graph = load_sample(DATA / "baseline", LABELS, name)
    return HierarchyBatch(**sample["batch"]), canvas, graph


def prepare_design(name):
    return prepare(*packed(name))


def load_scorers():
    global scorers
    torch.set_num_threads(1)
    scorers = {name: job(name) for name in VALIDATION}
    # Rebuild historical labels with their original routing path before switching to CPU.
    routing._USE_GPU = False


def score_design(name, order):
    return scorers[name](order)


@torch.no_grad()
def pipeline(prep, scoring, ensemble, gate, overlap):
    results = []
    stages = []

    def cpu_time():
        return (
            process_time()
            + prep.submit(process_time).result()
            + scoring.submit(process_time).result()
        )

    cpu = cpu_time()
    started = time()
    wall = perf_counter()
    ahead = prep.submit(prepare_design, VALIDATION[0])
    for i, name in enumerate(VALIDATION):
        if i and not overlap:
            ahead = prep.submit(prepare_design, name)
        cached = ahead.result()
        if overlap and i + 1 < len(VALIDATION):
            ahead = prep.submit(prepare_design, VALIDATION[i + 1])
        start = perf_counter()
        staged = stage(cached, "cuda")
        scores = ensemble.predict(staged)
        values = scores.mean(0) if gate is None else gate(features(staged[0], scores))[0]
        if not torch.isfinite(values).all():
            raise ValueError("nonfinite consensus ranking")
        order = gpu_order(values)
        stages.append(perf_counter() - start)
        future = scoring.submit(score_design, name, order)
        if not overlap:
            future.result()
        results.append(future)
    outputs = [r.result() for r in results]
    return outputs, dict(
        started=started,
        wall_s=perf_counter() - wall,
        process_s=cpu_time() - cpu,
        stage_and_rank_s=stages,
        overlap=overlap,
    )


def run(args):
    torch.set_num_threads(1)
    _, trials, gates = load_models(args.trial, args.gates)
    model = Ensemble(trials, "cuda")
    ctx = get_context("spawn")
    with (
        ProcessPoolExecutor(
            1, mp_context=ctx, initializer=torch.set_num_threads, initargs=(1,)
        ) as prep,
        ProcessPoolExecutor(1, mp_context=ctx, initializer=load_scorers) as scoring,
    ):
        measured = {}
        for label, gate in (("average_three", None), ("learned_0", gates["learned_0"])):
            expected, _ = pipeline(prep, scoring, model, gate, False)
            times = []
            for overlap in (False, True, True, False, False, True):
                actual, timing = pipeline(prep, scoring, model, gate, overlap)
                if actual != expected:
                    raise ValueError("schedule changed candidate order or fresh scores")
                times.append(timing)
                print(label, timing, flush=True)
            measured[label] = dict(
                median_s={
                    key: float(np.median([t["wall_s"] for t in times if t["overlap"] == flag]))
                    for key, flag in (("serial", False), ("overlap", True))
                },
                timings=times,
                exact=dict(zip(VALIDATION, expected)),
            )
    with args.out.open("x") as f:
        json.dump(dict(source=sha(Path(__file__)), results=measured), f, indent=2, allow_nan=False)
    print({k: v["median_s"] for k, v in measured.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("trial", "gates", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    run(parser.parse_args())
