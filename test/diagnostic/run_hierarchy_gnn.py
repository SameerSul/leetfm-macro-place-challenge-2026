"""Fit and replay the offline hierarchy transformer with exact labels."""

import argparse
import os
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import pickle
import time

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from placer.learning.hierarchy_data import HierarchyBatch, ROOT, pack, propose
from placer.learning.hierarchy_transformer import HierarchyTransformer
from utils import constants as const


def read_snapshot(path, *, final=False):
    data = pickle.loads(path.read_bytes())
    if final:
        name = path.name.removesuffix("_final.pkl")
        positions = np.load(path.with_name(f"{name}.npy"))
        n = len(data["hard"])
        if positions.shape != (n + len(data["soft"]), 2):
            raise ValueError(f"{name}: final placement shape differs from capture")
        data["hard"], data["soft"] = positions[:n], positions[n:]
    return data


def snapshot_positions(data, benchmark):
    """Keep API precision for validation and promote the same coordinates for math."""
    from placer.plc.placement import clamp_in_bounds

    api = clamp_in_bounds(
        torch.from_numpy(np.vstack([data["hard"], data["soft"]]).astype(np.float32)), benchmark
    )
    return api, api.numpy().astype(np.float64)


def collect(inputs, out, names, *, final=False):
    # Import only here: training tensor datasets does not require the external evaluator.
    from replay_cluster_tiles import contract_for, load
    from macro_place.utils import validate_placement
    from placer.local_search.cluster_tile_rearrange import _leaf_units, _tail_view
    from placer.local_search.subcluster_relocation import _hard_group_is_legal, _hard_state_is_legal
    from placer.scoring.exact import _exact_proxy
    from placer.scoring.incremental import IncrementalScorer

    paths = sorted(
        p
        for p in inputs.glob("*_final.pkl")
        if not names or p.name.removesuffix("_final.pkl") in names
    )
    if not paths:
        raise ValueError("no matching *_final.pkl captures")
    for path in paths:
        name = path.name.removesuffix("_final.pkl")
        data = read_snapshot(path, final=final)
        benchmark, plc = load(name)
        before, positions = snapshot_positions(data, benchmark)
        n = benchmark.num_hard_macros
        allowed = contract_for(data, benchmark)
        valid, issues = validate_placement(before, benchmark)
        if not valid or not allowed(positions[:n], positions[n:]):
            raise ValueError(f"{name}: baseline fails legality or saved contract: {issues}")

        def exact(xy):
            # Reset this diagnostic transaction; the shared rollback-cache bug remains open.
            plc._last_pos_cache = None
            score = float(_exact_proxy(torch.from_numpy(xy), benchmark, plc))
            if not np.isfinite(score):
                raise ValueError(f"{name}: nonfinite exact proxy")
            return score

        baseline = exact(positions)
        scorer = IncrementalScorer(plc, benchmark, positions)
        field = _tail_view(scorer)["field"]
        regions = np.vstack([data["hard_region"], data["region"]])
        started = time.perf_counter()
        units = _leaf_units(data["hierarchy"], ~benchmark.macro_fixed.numpy(), n, min_units=1)
        candidates, regions = propose(
            data["hierarchy"], benchmark, positions, regions, field, units
        )
        batch = pack(data["hierarchy"], benchmark, positions, regions, field, candidates)
        packing_s = time.perf_counter() - started
        sizes = benchmark.macro_sizes.numpy().astype(np.float64)
        hw, hh = sizes[:n, 0] / 2, sizes[:n, 1] / 2
        gains, eligible = np.zeros(len(candidates)), np.zeros(len(candidates), dtype=bool)
        try:
            for i, candidate in enumerate(candidates):
                trial = positions.copy()
                trial[candidate.indices] = candidate.targets
                hard = candidate.indices[candidate.indices < n]
                if (
                    not np.array_equal(
                        trial[benchmark.macro_fixed.numpy()],
                        positions[benchmark.macro_fixed.numpy()],
                    )
                    or not _hard_group_is_legal(trial[:n], hard, trial[hard], hw, hh)
                    or not _hard_state_is_legal(trial[hard], hw[hard], hh[hard])
                    or not allowed(trial[:n], trial[n:])
                ):
                    continue
                eligible[i] = True
                gains[i] = baseline - exact(trial)
        finally:
            exact(positions)
        payload = dict(
            schema=1,
            benchmark=name,
            batch=asdict(batch),
            gains=torch.from_numpy(gains),
            eligible=torch.from_numpy(eligible),
            baseline=baseline,
            packing_s=packing_s,
            capture_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            final_placement_sha256=(
                hashlib.sha256(path.with_name(f"{name}.npy").read_bytes()).hexdigest()
                if final
                else None
            ),
            source_sha256=source_hashes(),
        )
        torch.save(payload, out / f"{name}.pt")
        print(
            json.dumps(
                dict(
                    benchmark=name,
                    candidates=len(candidates),
                    eligible=int(eligible.sum()),
                    improving=int((gains > 1e-6).sum()),
                    packing_s=packing_s,
                )
            ),
            flush=True,
        )


def source_hashes():
    return {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (
            Path(__file__),
            ROOT / "src/placer/learning/hierarchy_data.py",
            ROOT / "src/placer/learning/hierarchy_transformer.py",
            ROOT / "src/utils/constants.py",
        )
    }


def metrics(scores, gains, eligible, k):
    """Replay one unchanged snapshot; rejected gates consume no exact-score quota."""
    order = np.argsort(-np.asarray(scores), kind="stable")
    chosen = order[np.asarray(eligible)[order]][:k]
    improving = (gains > 1e-6) & eligible
    best = max(0.0, float(np.max(gains[chosen]))) if len(chosen) else 0.0
    oracle = max(0.0, float(np.max(gains[eligible]))) if np.any(eligible) else 0.0
    return dict(
        exact_k=k,
        eligible=int(np.sum(eligible)),
        improving=int(improving.sum()),
        recall=float(improving[chosen].sum() / improving.sum()) if improving.any() else None,
        best_gain=best,
        oracle_gain=oracle,
        regret=oracle - best,
        selected=[int(i) for i in chosen],
    )


def gain_ranking_loss(scores, gains):
    """Compare the largest retained gains with every candidate, weighted by gain difference."""
    gains = gains.to(scores).detach()
    if (
        scores.ndim != 1
        or gains.shape != scores.shape
        or not torch.isfinite(gains).all()
        or not torch.isfinite(scores).all()
        or const.HIER_GNN_RANK_ANCHORS < 1
    ):
        raise ValueError("finite matching scores/gains and positive rank anchors are required")
    retained = torch.where(gains > 1e-6, gains, 0.0)
    anchors = torch.argsort(retained, descending=True, stable=True)[: const.HIER_GNN_RANK_ANCHORS]
    weights = (retained[anchors, None] - retained[None, :]).clamp_min(0)
    total = weights.sum()
    if not total > 0:
        return scores.sum() * 0
    penalties = F.softplus(scores[None, :] - scores[anchors, None])
    return (weights * penalties).sum() / total


def fit(samples, held_out, out, device, *, warm_start=None):
    names = [s["benchmark"] for s in samples]
    keys = [s.get("sample_id", s["benchmark"]) for s in samples]
    if len(set(keys)) != len(keys) or not set(held_out) <= set(names):
        raise ValueError("require unique sample IDs and existing held-out design names")
    train = [s for s in samples if s["benchmark"] not in held_out]
    test = [s for s in samples if s["benchmark"] in held_out]
    if not train or not test:
        raise ValueError("training and held-out benchmarks must both be nonempty")
    if not np.isfinite(const.HIER_GNN_RANK_WEIGHT) or const.HIER_GNN_RANK_WEIGHT < 0:
        raise ValueError("gain-ranking weight must be finite and nonnegative")
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    initial = torch.load(warm_start, map_location="cpu", weights_only=True) if warm_start else None
    if initial is not None:
        if (
            initial.get("schema") != 1
            or initial.get("width") != const.HIER_GNN_WIDTH
            or not isinstance(initial.get("train"), list)
            or not isinstance(initial.get("models"), dict)
            or set(held_out) & set(initial["train"])
        ):
            raise ValueError("warm-start training history must exclude every held-out design")
        if "transformer" not in initial["models"]:
            raise ValueError("warm-start checkpoint requires transformer weights")
    batches = {}
    for sample in samples:
        if sample.get("schema") != 1:
            raise ValueError("unsupported hierarchy GNN dataset schema")
        batch = HierarchyBatch(**sample["batch"])
        if (
            sample["gains"].shape != (len(batch.candidate_group),)
            or sample["eligible"].shape != sample["gains"].shape
            or sample["eligible"].dtype != torch.bool
            or not torch.isfinite(sample["gains"]).all()
        ):
            raise ValueError(
                "finite matching candidate labels and boolean eligibility are required"
            )
        batches[sample.get("sample_id", sample["benchmark"])] = batch.to(device)
    labels = torch.cat([s["gains"][s["eligible"]] > 1e-6 for s in train])
    positives = int(labels.sum())
    if not positives or positives == len(labels):
        raise ValueError("training needs both improving and non-improving exact labels")
    loss_fn = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor((len(labels) - positives) / positives, device=device)
    )
    report = dict(
        train=list(dict.fromkeys(s["benchmark"] for s in train)),
        training_states=[s.get("sample_id", s["benchmark"]) for s in train],
        encoders=["transformer"],
        held_out=held_out,
        device=str(device),
        torch_version=torch.__version__,
        source_sha256=source_hashes(),
        epochs=const.HIER_GNN_EPOCHS,
        deterministic_algorithms=True,
        loss=dict(
            binary_pos_weight=float((len(labels) - positives) / positives),
            gain_rank_weight=const.HIER_GNN_RANK_WEIGHT,
            gain_rank_anchors=const.HIER_GNN_RANK_ANCHORS,
        ),
        warm_start=(
            dict(path=str(warm_start), sha256=hashlib.sha256(warm_start.read_bytes()).hexdigest())
            if warm_start
            else None
        ),
        preparation_s={},
        peak_cuda_memory_bytes={},
        training_loss={},
        transformer=dict(
            heads=const.HIER_TRANSFORMER_HEADS,
            exact_hops=const.HIER_TRANSFORMER_EXACT_HOPS,
            hop_buckets=const.HIER_TRANSFORMER_HOP_BUCKETS,
            pair_limit=const.HIER_TRANSFORMER_PAIR_LIMIT,
            geometry_bias_inputs=["dx", "dy", "abs_dx", "abs_dy", "log_edge_weight"],
        ),
        results=[],
    )
    checkpoints = {}
    if initial is not None and (
        initial.get("node_features") != train[0]["batch"]["x"].shape[1]
        or initial.get("transformer") != report["transformer"]
    ):
        raise ValueError("warm-start feature and transformer configuration must match")

    def synchronize():
        if torch.device(device).type == "cuda":
            torch.cuda.synchronize(device)

    label = "transformer"
    torch.manual_seed(0)
    features = train[0]["batch"]["x"].shape[1]
    model = HierarchyTransformer(features).to(device)
    if initial is not None:
        model.load_state_dict(initial["models"][label], strict=True)
        if any(not torch.isfinite(value).all() for value in model.state_dict().values()):
            raise ValueError("nonfinite warm-start weights")
    if torch.device(device).type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    synchronize()
    started = time.perf_counter()
    for batch in batches.values():
        model.prepare(batch)
    synchronize()
    report["preparation_s"][label] = time.perf_counter() - started
    optimizer = torch.optim.Adam(model.parameters(), lr=const.HIER_GNN_LEARNING_RATE)
    model.train()
    losses = []
    for epoch in range(const.HIER_GNN_EPOCHS):
        epoch_loss, updates = 0.0, 0
        for sample in train:
            mask = sample["eligible"].to(device)
            if not mask.any():
                continue
            optimizer.zero_grad(set_to_none=True)
            logits = model(batches[sample.get("sample_id", sample["benchmark"])])[mask]
            target = (sample["gains"][sample["eligible"]] > 1e-6).float().to(device)
            loss = loss_fn(logits, target)
            if const.HIER_GNN_RANK_WEIGHT:
                loss = loss + const.HIER_GNN_RANK_WEIGHT * gain_ranking_loss(
                    logits, sample["gains"][sample["eligible"]]
                )
            if not torch.isfinite(loss):
                raise ValueError(f"{label}: nonfinite training loss")
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.detach())
            updates += 1
        losses.append(epoch_loss / updates)
        if (epoch + 1) % 20 == 0:
            print(f"TRAINED {label} epoch {epoch + 1}/{const.HIER_GNN_EPOCHS}", flush=True)
    report["training_loss"][label] = losses
    model.eval()
    checkpoints[label] = {
        key: value.detach().cpu() for key, value in model.state_dict().items()
    }
    with torch.inference_mode():
        for sample in test:
            batch = batches[sample.get("sample_id", sample["benchmark"])]
            for _ in range(3):
                model(batch)
            times = []
            for _ in range(5):
                synchronize()
                started = time.perf_counter()
                logits = model(batch)
                synchronize()
                times.append(time.perf_counter() - started)
            scores = logits.cpu().numpy()
            if not np.isfinite(scores).all():
                raise ValueError(f"{label}: nonfinite held-out scores")
            row = dict(
                benchmark=sample["benchmark"],
                sample_id=sample.get("sample_id", sample["benchmark"]),
                model=label,
                inference_ms=1000 * float(np.median(times)),
                **metrics(
                    scores,
                    sample["gains"].numpy(),
                    sample["eligible"].numpy(),
                    const.HIER_GNN_EXACT_K,
                ),
            )
            report["results"].append(row)
    if torch.device(device).type == "cuda":
        report["peak_cuda_memory_bytes"][label] = torch.cuda.max_memory_allocated(device)
    torch.save(
        dict(
            schema=1,
            models=checkpoints,
            width=const.HIER_GNN_WIDTH,
            transformer=report["transformer"],
            node_features=train[0]["batch"]["x"].shape[1],
            train=sorted(set(report["train"]) | set(initial["train"] if initial else [])),
            loss=report["loss"],
            warm_start=report["warm_start"],
            **(
                {"stop_logit": initial["stop_logit"]} if initial and "stop_logit" in initial else {}
            ),
            source_sha256=source_hashes(),
        ),
        out / "models.pt",
    )
    (out / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return report


def verify_replay(inputs, out, samples, ranked):
    """Retain at most one move per model/design, independently scored on fresh PLC state."""
    from replay_cluster_tiles import contract_for, load
    from macro_place.objective import compute_proxy_cost
    from macro_place.utils import validate_placement
    from placer.local_search.cluster_tile_rearrange import _leaf_units, _tail_view
    from placer.scoring.exact import _exact_proxy
    from placer.scoring.incremental import IncrementalScorer

    by_name = {s["benchmark"]: s for s in samples}
    rows = []
    for name in sorted(by_name):
        sample = by_name[name]
        path = inputs / f"{name}_final.pkl"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == sample["capture_sha256"]
        assert (
            hashlib.sha256((inputs / f"{name}.npy").read_bytes()).hexdigest()
            == sample["final_placement_sha256"]
        )
        data = read_snapshot(path, final=True)
        benchmark, plc = load(name)
        before, positions = snapshot_positions(data, benchmark)
        n = benchmark.num_hard_macros
        plc._last_pos_cache = None
        _exact_proxy(before, benchmark, plc)
        field = _tail_view(IncrementalScorer(plc, benchmark, positions))["field"]
        units = _leaf_units(data["hierarchy"], ~benchmark.macro_fixed.numpy(), n, min_units=1)
        candidates, regions = propose(
            data["hierarchy"],
            benchmark,
            positions,
            np.vstack([data["hard_region"], data["region"]]),
            field,
            units,
        )
        replay_batch = asdict(
            pack(data["hierarchy"], benchmark, positions, regions, field, candidates)
        )
        for key, value in sample["batch"].items():
            if key == "num_groups":
                assert value == replay_batch[key]
            else:
                torch.testing.assert_close(value, replay_batch[key], rtol=0, atol=0)
        allowed = contract_for(data, benchmark)
        fresh_benchmark, fresh_plc = load(name)
        # shortcut: sets speed membership checks; keep lists if later calls need pin order.
        fresh_plc.soft_macro_pin_indices = set(fresh_plc.soft_macro_pin_indices)
        fresh_plc.hard_macro_pin_indices = set(fresh_plc.hard_macro_pin_indices)
        valid, issues = validate_placement(before, fresh_benchmark)
        assert valid and allowed(positions[:n], positions[n:]), (name, issues)
        baseline = compute_proxy_cost(before.double(), fresh_benchmark, fresh_plc)
        assert baseline["overlap_count"] == 0
        assert abs(float(baseline["proxy_cost"]) - sample["baseline"]) < 1e-6
        for result in (r for r in ranked if r["benchmark"] == name):
            selected = result["selected"]
            winner = max(selected, key=lambda i: float(sample["gains"][i])) if selected else None
            trial, costs = positions.copy(), baseline
            if winner is not None and float(sample["gains"][winner]) > 1e-6:
                candidate = candidates[winner]
                trial[candidate.indices] = candidate.targets
                valid, issues = validate_placement(torch.from_numpy(trial).float(), fresh_benchmark)
                assert valid and allowed(trial[:n], trial[n:]), (name, result["model"], issues)
                np.testing.assert_array_equal(
                    trial[benchmark.macro_fixed.numpy()], positions[benchmark.macro_fixed.numpy()]
                )
                costs = compute_proxy_cost(torch.from_numpy(trial), fresh_benchmark, fresh_plc)
                assert costs["overlap_count"] == 0
                measured = float(baseline["proxy_cost"] - costs["proxy_cost"])
                assert abs(measured - float(sample["gains"][winner])) < 1e-6
                if measured <= 1e-6:
                    trial, costs, winner = positions.copy(), baseline, None
            else:
                winner = None
            directory = out / result["model"]
            directory.mkdir(exist_ok=True)
            np.save(directory / f"{name}.npy", trial.astype(np.float32))
            row = dict(
                benchmark=name,
                model=result["model"],
                fold=result["fold"],
                before=float(baseline["proxy_cost"]),
                after=float(costs["proxy_cost"]),
                gain=float(baseline["proxy_cost"] - costs["proxy_cost"]),
                winner=winner,
                valid=True,
                overlaps=0,
                contract_passed=True,
                scalar_verified=True,
            )
            rows.append(row)
            (out / "proxy_results.json").write_text(json.dumps(rows, indent=2) + "\n")
            print("VERIFIED " + json.dumps(row), flush=True)
    return rows


def full_run(inputs, out, device, *, labels=None):
    if labels is None:
        labels = out / "labels"
        labels.mkdir()
        collect(inputs, labels, [], final=True)
    samples = [
        torch.load(p, map_location="cpu", weights_only=True) for p in sorted(labels.glob("*.pt"))
    ]
    if len(samples) < 2:
        raise ValueError("full replay needs at least two designs for held-out ranking")
    names = [s["benchmark"] for s in samples]
    folds = min(const.HIER_GNN_FOLDS, len(names))
    ranked = []
    for fold in range(folds):
        held_out = names[fold::folds]
        directory = out / f"fold_{fold}"
        directory.mkdir()
        report = fit(samples, held_out, directory, device)
        ranked.extend(dict(row, fold=fold) for row in report["results"])
    assert all(r["model"] == "transformer" for r in ranked)
    assert sorted(r["benchmark"] for r in ranked) == names
    rows = verify_replay(inputs, out, samples, ranked)
    summary = {
        "transformer": dict(
            designs=len(rows),
            before=float(np.mean([r["before"] for r in rows])),
            after=float(np.mean([r["after"] for r in rows])),
            improved=sum(r["gain"] > 1e-6 for r in rows),
            regressions=sum(r["gain"] < -1e-7 for r in rows),
            valid=sum(
                r["valid"] and r["contract_passed"] and r["scalar_verified"] for r in rows
            ),
        )
    }
    report = dict(
        folds=folds,
        device=device,
        summary=summary,
        source_sha256=source_hashes(),
        label_directory=str(labels),
        label_sha256={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(labels.glob("*.pt"))
        },
        results=rows,
    )
    (out / "full_results.json").write_text(json.dumps(report, indent=2) + "\n")
    print("FULL_RESULT " + json.dumps(summary), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("collect", "train", "full", "replay"))
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--held-out", nargs="+", default=[])
    parser.add_argument("--labels", type=Path, help="Reuse exact labels for held-out scalar replay")
    parser.add_argument(
        "--warm-start", type=Path, help="Fine-tune existing encoder weights (train only)"
    )
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default=const.HIER_GNN_DEVICE)
    parser.add_argument("names", nargs="*")
    args = parser.parse_args()
    if (args.mode == "replay") != (args.labels is not None):
        parser.error("--labels is required only for replay mode")
    if args.warm_start is not None and args.mode != "train":
        parser.error("--warm-start is supported only in train mode")
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    if args.mode == "collect":
        collect(args.inputs, args.out, args.names)
    elif args.mode in ("full", "replay"):
        full_run(args.inputs, args.out, args.device, labels=args.labels)
    else:
        samples = [
            torch.load(path, map_location="cpu", weights_only=True)
            for path in sorted(args.inputs.glob("*.pt"))
        ]
        if not samples:
            raise ValueError("no collected tensor datasets")
        fit(
            samples,
            args.held_out,
            args.out,
            args.device,
            warm_start=args.warm_start,
        )


if __name__ == "__main__":
    main()
