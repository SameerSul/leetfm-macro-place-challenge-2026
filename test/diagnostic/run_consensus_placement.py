"""Run isolated ordinary-guard placements with GPU ensemble or single spatial ranking."""

import argparse
from contextlib import contextmanager
import json
from multiprocessing import get_context
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch


def load_ensemble(trial, single=None):
    import torch
    from run_hierarchy_spatial import trial_models
    from train_hierarchy_consensus import LABELS, MEMBERS
    from run_hierarchy_training_trials import sha
    from hierarchy_consensus import Ensemble
    from placer.learning import refinement
    from utils import constants as const

    parent, digest, train = refinement._load_model(
        refinement.ROOT / const.HIER_TRANSFORMER_CHECKPOINT
    )
    with torch.random.fork_rng(devices=[]):
        models = trial_models(trial, digest, train, LABELS)
        if single is None:
            engine = Ensemble(models, "cuda")
            members = MEMBERS
        else:
            members = (f"spatial_{single}",)
            engine = models[members[0]][1].to("cuda")
    return engine, dict(
        manifest=sha(trial / "manifest.json"),
        parent=digest,
        train=train,
        members={key: sha(trial / f"{key}.pt") for key in members},
    )


def average(engine, batch, canvas, graph):
    from hierarchy_consensus import prepare, stage
    from hierarchy_spatial import SpatialTransformer

    prepared = stage(prepare(batch, canvas, graph), "cuda")
    if isinstance(engine, SpatialTransformer):
        device_batch, ids, shared, layout = prepared
        engine._layouts[id(device_batch)] = device_batch, layout
        try:
            return engine(device_batch, ids, shared).cpu()
        finally:
            engine._layouts.pop(id(device_batch))
    return engine.predict(prepared).mean(0).cpu()


@contextmanager
def consensus(trial, single=None):
    from placer.learning import refinement
    from utils import constants as const

    engine, lineage = load_ensemble(trial, single)
    parent, _, train = refinement._load_model(refinement.ROOT / const.HIER_TRANSFORMER_CHECKPOINT)
    digest = lineage["manifest"] if single is None else lineage["members"][f"spatial_{single}"]
    original = refinement.final_transformer_relief

    def relief(hard, soft, benchmark, plc, hierarchy, *args, **kwargs):
        def rank(batch):
            canvas = [benchmark.canvas_width, benchmark.canvas_height]
            return average(engine, batch, canvas, hierarchy.location_graph)

        # Only the logits and their provenance change. Use the real admission and commit path.
        with (
            patch.object(parent, "forward", rank),
            patch.object(refinement, "_load_model", return_value=(parent, digest, train)),
        ):
            return original(hard, soft, benchmark, plc, hierarchy, *args, **kwargs)

    with patch.object(refinement, "final_transformer_relief", relief):
        yield lineage


def place(out, trial, name, single=None):
    from run_dreamplace_cuda_comparison import main

    dest = out / name
    argv = [__file__, "--normal", "--capture-final", "--gpu", "0", "--out", str(dest), name]
    with consensus(trial, single) as lineage, patch.object(sys, "argv", argv):
        main()
    (row,) = json.loads((dest / "results.json").read_text())
    events = [json.loads(line) for line in (dest / "trace.jsonl").read_text().splitlines()]
    (final,) = [
        r for r in events if r.get("event") == "hierarchy_contract_audit" and r["stage"] == "final"
    ]
    (learned,) = [r for r in events if r.get("plateau_pass") == "final_transformer_refinement"]
    assert final["passed"] and final["hard_quality_passed"] and final["vector_passed"]
    expected = lineage["manifest"] if single is None else lineage["members"][f"spatial_{single}"]
    assert learned["checkpoint_sha256"] == expected and learned["scored"] <= 16
    assert (
        learned["checkpoint_train"] == lineage["train"] and not learned["diagnostic_no_deadlines"]
    )
    return dict(**row, learned_s=learned["elapsed_s"], scored=learned["scored"], lineage=lineage)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--trial", type=Path, required=True)
    parser.add_argument("--single", type=int, choices=(0, 1), help="use only this frozen spatial ranker")
    parser.add_argument("--workers", type=int, choices=(1, 2), required=True)
    parser.add_argument("names", nargs="+")
    args = parser.parse_args()
    if len(set(args.names)) != len(args.names) or any(Path(n).name != n for n in args.names):
        parser.error("expected distinct benchmark names")
    args.out.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    # The comparison driver installs process-wide instrumentation. Never reuse a worker.
    with get_context("spawn").Pool(args.workers, maxtasksperchild=1) as pool:
        rows = pool.starmap(place, [(args.out, args.trial, n, args.single) for n in args.names], chunksize=1)
    report = dict(wall_s=perf_counter() - start, workers=args.workers, results=rows)
    (args.out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report)
