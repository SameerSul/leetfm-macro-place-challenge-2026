"""Matched deterministic scratch training for the hierarchy and spatial transformers."""

import argparse
import json
from pathlib import Path

from run_hierarchy_rl import configure_training
from run_hierarchy_gnn import read_snapshot, source_hashes
from run_hierarchy_training_trials import sha
from hierarchy_spatial import SpatialTransformer, neighborhoods, shared_nets
from placer.learning.hierarchy_data import HierarchyBatch, ROOT
from placer.learning.hierarchy_transformer import HierarchyTransformer
from placer.learning.refinement import _load_model
from utils import constants as const
import numpy as np
import torch

DATA = ROOT / "ml_data/hierarchy_gnn/20261126"
VALIDATION = ["ibm01", "ibm06", "ibm10", "ibm14", "ibm18"]


def load_sample(inputs, labels, name):
    sample = torch.load(labels / f"{name}.pt", weights_only=True, map_location="cpu")
    capture = inputs / f"{name}_final.pkl"
    if (
        sample["schema"] != 1
        or sample["benchmark"] != name
        or sha(capture) != sample["capture_sha256"]
        or sha(inputs / f"{name}.npy") != sample["final_placement_sha256"]
        or sample["eligible"].dtype != torch.bool
        or sample["eligible"].shape != (len(sample["batch"]["candidate_group"]),)
        or sample["gains"].shape != sample["eligible"].shape
        or not torch.isfinite(sample["gains"]).all()
    ):
        raise ValueError(f"{name} labels and final capture must match")
    graph = read_snapshot(capture, final=True)["hierarchy"].location_graph
    benchmark = torch.load(
        ROOT / f"benchmarks/processed/public/{name}.pt", weights_only=True, map_location="cpu"
    )
    canvas = [benchmark["canvas_width"], benchmark["canvas_height"]]
    torch.testing.assert_close(
        sample["batch"]["x"][:, 2:4],
        (benchmark["macro_sizes"].double() / torch.tensor(canvas, dtype=torch.double)).float(),
    )
    return sample, canvas, graph


def architecture():
    return dict(
        width=const.HIER_GNN_WIDTH,
        heads=const.HIER_TRANSFORMER_HEADS,
        exact_hops=const.HIER_TRANSFORMER_EXACT_HOPS,
        hop_buckets=const.HIER_TRANSFORMER_HOP_BUCKETS,
        neighbors=const.HIER_SPATIAL_NEIGHBORS,
        frequencies=const.HIER_SPATIAL_FREQUENCIES,
    )


def load_trial(path, train, arm):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if (
        saved.get("schema") != "spatial-trial-v1"
        or saved.get("architecture") != architecture()
        or arm not in ("control", "spatial")
        or saved.get("arm") != arm
        or saved.get("train") != train
        or set(train).intersection(VALIDATION)
    ):
        raise ValueError("incompatible spatial trial checkpoint or split")
    model = SpatialTransformer() if arm == "spatial" else HierarchyTransformer()
    model.load_state_dict(saved["weights"], strict=True)
    if any(not torch.isfinite(t).all() for t in model.parameters()):
        raise ValueError("nonfinite model weights")
    return model.eval().requires_grad_(False)


def fit(model, data, order, pos_weight, label):
    optimizer = torch.optim.Adam(model.parameters(), lr=const.HIER_GNN_LEARNING_RATE)
    history = []
    for epoch in range(const.HIER_GNN_EPOCHS):
        total = 0.0
        for name in order:
            batch, ids, shared, eligible, targets = data[name]
            optimizer.zero_grad(set_to_none=True)
            args = (ids, shared) if isinstance(model, SpatialTransformer) else ()
            logits = model(batch, *args)[eligible]
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                logits, targets, pos_weight=pos_weight
            )
            if not torch.isfinite(loss):
                raise ValueError(f"{label} nonfinite loss on {name}")
            loss.backward()
            optimizer.step()
            total += loss.item()
        history.append(total / len(order))
        if (epoch + 1) % 10 == 0:
            print(label, epoch + 1, history[-1], flush=True)
    model._layouts.clear()
    return history


def train_trial(out):
    configure_training()
    _, digest, train = _load_model(ROOT / const.HIER_TRANSFORMER_CHECKPOINT)
    if len(set(train)) != 12 or len(train) != 12 or set(train).intersection(VALIDATION):
        raise ValueError("training requires the original disjoint 12-design split")
    labels = DATA / "full_replay_parallel/labels"
    out.mkdir(parents=True, exist_ok=False)
    data = {}
    for name in train:
        sample, canvas, graph = load_sample(DATA / "baseline", labels, name)
        batch = HierarchyBatch(**sample["batch"])
        ids = neighborhoods(batch, canvas)
        shared = shared_nets(batch, ids, graph)
        mask = sample["eligible"]
        if not mask.any():
            raise ValueError(f"{name} has no eligible labels")
        data[name] = (
            batch.to("cuda"),
            ids.cuda(),
            shared.cuda(),
            mask.cuda(),
            (sample["gains"][mask] > 1e-6).float().cuda(),
        )
    targets = torch.cat([row[-1] for row in data.values()])
    positives = int(targets.sum())
    if not 0 < positives < len(targets):
        raise ValueError("need both positive and negative labels")
    weight = targets.new_tensor((len(targets) - positives) / positives)
    sources = source_hashes()
    for file in ("train_hierarchy_spatial.py", "hierarchy_spatial.py", "run_hierarchy_rl.py"):
        path = Path(__file__).with_name(file)
        sources[str(path.relative_to(ROOT))] = sha(path)
    manifest = dict(
        parent_sha256=digest,
        train=train,
        validation=VALIDATION,
        source_sha256=sources,
        label_sha256={n: sha(labels / f"{n}.pt") for n in train + VALIDATION},
        initialization_seed=const.HIER_RL_SEED,
        architecture=architecture(),
        epochs=const.HIER_GNN_EPOCHS,
        learning_rate=const.HIER_GNN_LEARNING_RATE,
        optimizer="Adam",
        binary_pos_weight=weight.item(),
        eligible=len(targets),
        positives=positives,
        orders={
            str(s): np.random.default_rng(s).permutation(train).tolist()
            for s in const.HIER_RL_TRIAL_SEEDS
        },
        device=torch.cuda.get_device_name(),
        torch_version=str(torch.__version__),
        deterministic=torch.are_deterministic_algorithms_enabled(),
        checkpoints={},
    )
    path = out / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    for seed, order in manifest["orders"].items():
        configure_training()
        control = HierarchyTransformer()
        configure_training()
        spatial = SpatialTransformer()
        for key, value in control.state_dict().items():
            torch.testing.assert_close(spatial.state_dict()[key], value, rtol=0, atol=0)
        for arm, model in (("control", control), ("spatial", spatial)):
            label = f"{arm}_{seed}"
            history = fit(model.cuda(), data, order, weight, label)
            checkpoint = out / f"{label}.pt"
            torch.save(
                dict(
                    schema="spatial-trial-v1",
                    architecture=architecture(),
                    train=train,
                    seed=int(seed),
                    arm=arm,
                    weights=model.cpu().state_dict(),
                ),
                checkpoint,
            )
            load_trial(checkpoint, train, arm)
            manifest["checkpoints"][label] = dict(
                sha256=sha(checkpoint), training_loss=history, updates=len(history) * len(order)
            )
            path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    train_trial(parser.parse_args().out)
