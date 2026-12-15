"""Replay the frozen prototype or paired spatial training trial against the archived hierarchy control."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch

from run_hierarchy_gnn import metrics, source_hashes, verify_replay
from train_hierarchy_spatial import (
    DATA,
    PARENT_SHA256,
    TRIAL_SEEDS,
    VALIDATION,
    load_sample,
    load_trial,
    sha,
)
from hierarchy_spatial import explain
from placer.learning.spatial import neighborhoods, score, shared_nets, spatial_attention
from placer.learning.hierarchy_data import HierarchyBatch, ROOT
from placer.learning.hierarchy_transformer import HierarchyTransformer
from placer.shared.geometry import hard_api_legal
from utils import constants as const


def subset_candidates(batch, selected):
    """Keep every context macro while selecting a candidate catalog."""
    selected = torch.as_tensor(selected, dtype=torch.long, device=batch.x.device)
    n = len(batch.candidate_group)
    if (
        selected.ndim != 1
        or len(torch.unique(selected)) != len(selected)
        or torch.any((selected < 0) | (selected >= n))
    ):
        raise ValueError("distinct existing candidate indices are required")
    lookup = torch.full((n,), -1, dtype=torch.long, device=batch.x.device)
    lookup[selected] = torch.arange(len(selected), device=batch.x.device)
    moved = lookup[batch.move_candidate] >= 0
    return replace(
        batch,
        candidate_group=batch.candidate_group[selected],
        candidate_attr=batch.candidate_attr[selected],
        move_index=batch.move_index[moved],
        move_candidate=lookup[batch.move_candidate[moved]],
        move_attr=batch.move_attr[moved],
    )


def gate_results(baseline, controls, variants, minimum_gain):
    if len(controls) != len(variants) or not controls:
        raise ValueError("each variant needs a matched training control")
    if not np.isfinite([baseline, *controls, *variants, minimum_gain]).all() or minimum_gain < 0:
        raise ValueError("finite proxy values and a nonnegative gain threshold are required")
    improvements = [min(baseline, c) - v for c, v in zip(controls, variants)]
    return dict(
        keep=all(gain > minimum_gain for gain in improvements),
        gains_over_both_controls=improvements,
        minimum_gain=minimum_gain,
    )


def load_control():
    """Load the archived control only when reproducing the matched comparison."""
    path = ROOT / "ml_data/hierarchy_training_update/20261126/experiment/binary_control/models.pt"
    if sha(path) != PARENT_SHA256:
        raise ValueError("unexpected training control")
    data = torch.load(path, map_location="cpu", weights_only=True)
    model = HierarchyTransformer()
    model.load_state_dict(data["models"]["transformer"], strict=True)
    return model.eval(), PARENT_SHA256, data["train"]


def ranking(label, logits, sample):
    if not torch.isfinite(logits).all():
        raise ValueError("nonfinite candidate scores")
    result = metrics(
        logits.numpy(),
        sample["gains"].numpy(),
        sample["eligible"].numpy(),
        const.HIER_TRANSFORMER_EXACT_K,
    )
    return dict(benchmark=sample["benchmark"], model=label, fold=0, **result)


@torch.no_grad()
def compare(model, sample, canvas, graph, candidate=None, trials=None):
    batch = HierarchyBatch(**sample["batch"])
    parent = model(batch)
    model._layouts.clear()
    ids = neighborhoods(batch, canvas)
    ranked = [ranking("parent", parent, sample)]
    reports = {}
    shared = shared_nets(batch, ids, graph) if trials else None
    for label, (control, spatial) in (trials or {"spatial": (None, model)}).items():
        if control is not None:
            ranked.append(ranking(label.replace("spatial", "control"), control(batch), sample))
            control._layouts.clear()
        h = spatial.encode(batch)
        spatial._layouts.clear()
        if not trials:
            torch.testing.assert_close(score(model, batch, h, 0), parent, rtol=0, atol=0)
        change, _ = spatial_attention(spatial, batch, h, ids, shared)
        full = score(spatial, batch, h, change)
        row = ranking(label, full, sample)
        ranked.append(row)
        selected = row["selected"]
        index = candidate if candidate is not None else (selected[0] if selected else None)
        if trials:
            without, _ = spatial_attention(spatial, batch, h, ids.masked_fill(~shared, -1), shared)
            masked = score(spatial, batch, h, without)
            masked_row = ranking(label.replace("spatial", "masked"), masked, sample)
            ranked.append(masked_row)
            row["top_k_replacements"] = len(set(selected) - set(masked_row["selected"]))
            eligible = sample["eligible"]
            if eligible.any():
                row["mean_abs_logit_change"] = float(
                    (full[eligible] - masked[eligible]).abs().mean()
                )
                # Rank only admitted candidates, as in the exact-score queue.
                ranks = []
                for scores in (full, masked):
                    order = torch.argsort(scores[eligible], descending=True, stable=True)
                    ranks.append(order.argsort() + 1)
                row["mean_abs_rank_change"] = float((ranks[0] - ranks[1]).abs().float().mean())
        if index is None:
            reports[label] = None
            continue
        part = subset_candidates(batch, [index])
        moved = batch.move_candidate == index
        report = explain(
            spatial, part, h, ids[moved], graph, canvas, shared[moved] if trials else None
        )
        torch.testing.assert_close(report["logit"], full[index].item(), atol=1e-5, rtol=1e-5)
        report.update(
            candidate=index,
            eligible=bool(sample["eligible"][index]),
            parent_logit=parent[index].item(),
        )
        if trials:
            report.update(
                masked_logit=masked[index].item(),
                unconnected_logit_delta=(full[index] - masked[index]).item(),
            )
            if eligible[index]:
                slot = int(eligible[:index].sum())
                report.update(full_rank=int(ranks[0][slot]), masked_rank=int(ranks[1][slot]))
        reports[label] = report
    return ranked, reports if trials else reports["spatial"]


def trial_models(directory, digest, train, labels):
    manifest = json.loads((directory / "manifest.json").read_text())
    if (
        manifest["parent_sha256"] != digest
        or manifest["train"] != train
        or manifest["validation"] != VALIDATION
        or manifest["epochs"] != const.HIER_GNN_EPOCHS
        or not manifest["deterministic"]
        or any(
            sha(labels / f"{name}.pt") != manifest["label_sha256"][name]
            for name in train + VALIDATION
        )
    ):
        raise ValueError("training provenance or split mismatch")
    models = {}
    for seed in TRIAL_SEEDS:
        if manifest["orders"][str(seed)] != np.random.default_rng(seed).permutation(train).tolist():
            raise ValueError("unexpected training order")
        pair = []
        for arm in ("control", "spatial"):
            key = f"{arm}_{seed}"
            checkpoint = directory / f"{key}.pt"
            record = manifest["checkpoints"][key]
            if (
                sha(checkpoint) != record["sha256"]
                or record["updates"] != len(train) * const.HIER_GNN_EPOCHS
                or len(record["training_loss"]) != const.HIER_GNN_EPOCHS
                or not np.isfinite(record["training_loss"]).all()
            ):
                raise ValueError("checkpoint or update count mismatch")
            pair.append(load_trial(checkpoint, train, arm))
        models[f"spatial_{seed}"] = pair
    return models


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=DATA / "baseline")
    parser.add_argument("--labels", type=Path, default=DATA / "full_replay_parallel/labels")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--trial", type=Path, help="Directory from train_hierarchy_spatial.py")
    parser.add_argument("--candidate", type=int, help="Explain this archived candidate index")
    parser.add_argument("names", nargs="*")
    args = parser.parse_args()
    names = args.names or VALIDATION
    if args.candidate is not None and len(names) != 1:
        parser.error("--candidate requires one design")
    torch.set_num_threads(1)
    model, digest, train = load_control()
    if len(set(names)) != len(names) or set(train).intersection(names):
        parser.error("use unique designs outside the checkpoint training set")
    trials = None
    if args.trial:
        if not set(names) <= set(VALIDATION):
            parser.error("trial replay is restricted to the reused validation split")
        trials = trial_models(args.trial, digest, train, args.labels)
    args.out.mkdir(parents=True, exist_ok=False)
    samples, rankings, hashes = [], [], {}
    for name in names:
        sample, canvas, graph = load_sample(args.inputs, args.labels, name)
        rows, report = compare(model, sample, canvas, graph, args.candidate, trials)
        (args.out / f"{name}.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        samples.append(sample)
        rankings.extend(rows)
        hashes[name] = sha(args.labels / f"{name}.pt")
        print(name, [r["best_gain"] for r in rows], flush=True)
    verified = verify_replay(args.inputs, args.out, samples, rankings)
    for name in names:
        benchmark = torch.load(
            ROOT / f"benchmarks/processed/public/{name}.pt", weights_only=True, map_location="cpu"
        )
        n = benchmark["num_hard_macros"]
        canvas = [benchmark["canvas_width"], benchmark["canvas_height"]]
        for row in verified:
            if row["benchmark"] == name:
                xy = np.load(args.out / row["model"] / f"{name}.npy")
                if not hard_api_legal(xy[:n], benchmark["macro_sizes"][:n].numpy(), canvas):
                    raise ValueError(f"{name} hard API audit failed")
    sources = source_hashes()
    sources["src/placer/learning/spatial.py"] = sha(ROOT / "src/placer/learning/spatial.py")
    for file in (
        "run_hierarchy_spatial.py",
        "hierarchy_spatial.py",
        "train_hierarchy_spatial.py",
    ):
        path = Path(__file__).with_name(file)
        sources[str(path.relative_to(ROOT))] = sha(path)
    means = {
        label: float(np.mean([r["after"] for r in verified if r["model"] == label]))
        for label in sorted({r["model"] for r in rankings})
    }
    result = dict(
        parent_sha256=digest,
        hard_api_verified=len(verified),
        train=train,
        label_sha256=hashes,
        source_sha256=sources,
        neighbors=const.HIER_SPATIAL_NEIGHBORS,
        frequencies=const.HIER_SPATIAL_FREQUENCIES,
        mean_proxy=means,
        rankings=rankings,
    )
    if trials:
        seeds = TRIAL_SEEDS
        result["manifest_sha256"] = sha(args.trial / "manifest.json")
        result["gain_from_unconnected"] = [
            means[f"masked_{s}"] - means[f"spatial_{s}"] for s in seeds
        ]
        if set(names) == set(VALIDATION):
            result["gate"] = gate_results(
                means["parent"],
                [means[f"control_{s}"] for s in seeds],
                [means[f"spatial_{s}"] for s in seeds],
                1e-6,
            )
            result["selected"] = min(trials, key=means.get) if result["gate"]["keep"] else "parent"
    (args.out / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(means)


if __name__ == "__main__":
    main()
