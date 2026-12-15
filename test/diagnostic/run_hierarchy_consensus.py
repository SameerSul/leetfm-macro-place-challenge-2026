"""Compare GPU voting and cross-fitted consensus against frozen, exact-scored references."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
from time import perf_counter

from run_hierarchy_spatial import trial_models, ranking, verify_replay
from train_hierarchy_consensus import LABELS, MEMBERS, load_gate
from train_hierarchy_spatial import DATA, VALIDATION, load_sample
from run_hierarchy_training_trials import gate_results, sha
from hierarchy_consensus import Ensemble, prepare, stage, vote
from placer.learning.hierarchy_data import HierarchyBatch, ROOT
from placer.learning.refinement import _load_model
from placer.shared.geometry import hard_api_legal
from utils import constants as const
import numpy as np
import torch


def load_models(trial, directory):
    parent, digest, train = _load_model(ROOT / const.HIER_TRANSFORMER_CHECKPOINT)
    trials = trial_models(trial, digest, train, LABELS)
    manifest = json.loads((directory / "manifest.json").read_text())
    members = {n: sha(trial / f"{n}.pt") for n in MEMBERS}
    if manifest["parent"] != digest or manifest["members"] != members or manifest["train"] != train:
        raise ValueError("gate and ensemble provenance disagree")
    gates = {}
    for seed in const.HIER_RL_TRIAL_SEEDS:
        for arm in ("constant", "learned"):
            name = f"{arm}_{seed}"
            path = directory / f"{name}.pt"
            fit = manifest["fits"][name]
            if (
                fit["sha256"] != sha(path)
                or fit["updates"] != len(train) * const.HIER_RL_TRIAL_EPOCHS
                or fit["order"] != np.random.default_rng(seed).permutation(train).tolist()
            ):
                raise ValueError("gate checkpoint or training order mismatch")
            gates[name] = load_gate(path, arm == "learned", seed, train, members, "cuda")
    return parent, trials, gates


def gpu_order(logits):
    return torch.argsort(logits, descending=True, stable=True).cpu()


def warm_ms(fn):
    samples = []
    for _ in range(4):
        start = perf_counter()
        gpu_order(fn())
        samples.append((perf_counter() - start) * 1000)
    return float(np.median(samples[1:]))


@torch.no_grad()
def evaluate(sample, canvas, graph, parent, cpu, gpu, gates):
    batch = HierarchyBatch(**sample["batch"])
    start = perf_counter()
    local = prepare(batch, canvas, graph)
    prepared = perf_counter()
    staged = stage(local, "cuda")
    torch.cuda.synchronize()
    timings = dict(
        prepare_ms=(prepared - start) * 1000, stage_ms=(perf_counter() - prepared) * 1000
    )
    raw = gpu.predict(staged)
    reference = cpu.predict(local, serial=True)
    serial = gpu.predict(staged, serial=True)
    torch.testing.assert_close(raw, serial, atol=5e-5, rtol=1e-5)
    torch.testing.assert_close(raw.cpu(), reference, atol=5e-5, rtol=1e-5)
    logits, weights = vote(staged[0], raw, gates)
    logits["parent"] = parent(batch)
    parent._layouts.clear()
    rows = []
    for label, values in logits.items():
        order = gpu_order(values)
        chosen = order[sample["eligible"][order]][: const.HIER_TRANSFORMER_EXACT_K].tolist()
        row = ranking(label, values.cpu(), sample)
        if chosen != row["selected"]:
            raise ValueError("GPU shortlist differs from stable scalar order")
        if label in weights:
            row["votes"] = [
                dict(
                    candidate=i,
                    experts=raw[:, i].tolist(),
                    weights=weights[label][i].tolist(),
                    score=values[i].item(),
                )
                for i in chosen
            ]
        rows.append(row)
    for engine, inputs, seq, label in (
        (cpu, local, True, "cpu_serial"),
        (gpu, staged, True, "gpu_serial"),
        (gpu, staged, False, "gpu_batched"),
    ):
        timings[label + "_ms"] = warm_ms(lambda: engine.predict(inputs, serial=seq).mean(0))
    return rows, timings


def decision(means):
    seeds = const.HIER_RL_TRIAL_SEEDS
    reference = min(
        (
            "parent",
            "spatial_0",
            "spatial_1",
            "hierarchy",
            "average",
            "average_three",
            "rank",
            "interleave",
        ),
        key=means.get,
    )
    result = gate_results(
        means[reference],
        [means[f"constant_{s}"] for s in seeds],
        [means[f"learned_{s}"] for s in seeds],
        const.HIER_RL_TRIAL_MIN_GAIN,
    )
    result["reference"] = reference
    result["selected"] = (
        min((f"learned_{s}" for s in seeds), key=means.get) if result["keep"] else reference
    )
    return result


def run(trial, directory, out):
    torch.set_num_threads(1)
    parent, trials, gates = load_models(trial, directory)
    cpu = Ensemble(deepcopy(trials), "cpu")
    gpu = Ensemble(trials, "cuda")
    out.mkdir(parents=True, exist_ok=False)
    rows, samples, timing = [], [], {}
    for name in VALIDATION:
        sample, canvas, graph = load_sample(DATA / "baseline", LABELS, name)
        ranked, timing[name] = evaluate(sample, canvas, graph, parent, cpu, gpu, gates)
        samples.append(sample)
        rows.extend(ranked)
        print(name, timing[name], flush=True)
    result = dict(
        rankings=rows,
        timing=timing,
        peak_bytes=torch.cuda.max_memory_allocated(),
        device=torch.cuda.get_device_name(),
        torch_version=str(torch.__version__),
        trial_manifest=sha(trial / "manifest.json"),
        gate_manifest=sha(directory / "manifest.json"),
        sources={p.name: sha(p) for p in Path(__file__).parent.glob("*consensus*.py")},
    )
    (out / "rankings.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    verified = verify_replay(DATA / "baseline", out, samples, rows)
    for name in VALIDATION:
        b = torch.load(
            ROOT / f"benchmarks/processed/public/{name}.pt", weights_only=True, map_location="cpu"
        )
        n = b["num_hard_macros"]
        for row in verified:
            if row["benchmark"] == name:
                xy = np.load(out / row["model"] / f"{name}.npy")
                if not hard_api_legal(
                    xy[:n], b["macro_sizes"][:n].numpy(), [b["canvas_width"], b["canvas_height"]]
                ):
                    raise ValueError("hard legality failed")
    means = {
        label: float(np.mean([r["after"] for r in verified if r["model"] == label]))
        for label in sorted({r["model"] for r in rows})
    }
    if len(verified) != len(VALIDATION) * len(means):
        raise ValueError("missing verified placement")
    summary = dict(
        mean_proxy=means,
        verified=len(verified),
        gate=decision(means),
        median_ms={
            k: float(np.median([row[k] for row in timing.values()])) for k in timing[VALIDATION[0]]
        },
    )
    (out / "results.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("trial", "gates", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    run(args.trial, args.gates, args.out)
