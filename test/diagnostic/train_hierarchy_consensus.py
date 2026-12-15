"""Fit a two-seed GPU consensus gate on design-disjoint predictions only."""

import argparse
import json
from pathlib import Path

from fit_consensus_folds import folds
from train_hierarchy_spatial import DATA, configure_training, ROOT
from run_hierarchy_training_trials import sha
from hierarchy_consensus import Consensus, features
from placer.learning.hierarchy_data import HierarchyBatch
from placer.learning.refinement import _load_model
from utils import constants as const
import numpy as np
import torch

LABELS = DATA / "full_replay_parallel/labels"
MEMBERS = ("spatial_0", "spatial_1", "control_0")


def training_data(directory, digest, train):
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["train"] != train or manifest["parent"] != digest:
        raise ValueError("unexpected training lineage")
    rows = {}
    for fold, (fitting, unseen) in enumerate(folds(train)):
        for model, seed in (
            ("SpatialTransformer", 0),
            ("SpatialTransformer", 1),
            ("HierarchyTransformer", 0),
        ):
            fit = manifest["fits"][f"fold_{fold}_{model}_{seed}"]
            if sorted(fit["order"]) != sorted(fitting) or fit[
                "updates"
            ] != const.HIER_GNN_EPOCHS * len(fitting):
                raise ValueError("invalid cross-fitting split or update count")
        for name in unseen:
            path = directory / f"{name}.pt"
            label = LABELS / f"{name}.pt"
            if sha(path) != manifest["predictions"][name] or sha(label) != manifest["labels"][name]:
                raise ValueError("cross-fit data hash mismatch")
            sample = torch.load(label, map_location="cpu", weights_only=True)
            saved = torch.load(path, map_location="cpu", weights_only=True)
            scores = saved["logits"]
            eligible = sample["eligible"]
            gains = sample["gains"]
            batch = HierarchyBatch(**sample["batch"])
            if (
                saved["name"] != name
                or sample["benchmark"] != name
                or saved["fitted"] != fitting
                or scores.shape != (3, len(batch.candidate_group))
                or eligible.dtype != torch.bool
                or eligible.shape != (scores.shape[1],)
                or not eligible.any()
                or gains.shape != eligible.shape
                or not torch.isfinite(gains).all()
                or not torch.isfinite(scores).all()
            ):
                raise ValueError("invalid predictions, training exclusions or labels")
            x = features(batch, scores)[eligible]
            if not torch.isfinite(x).all():
                raise ValueError("nonfinite gate features")
            rows[name] = x.cuda(), (gains[eligible] > 1e-6).float().cuda()
    return rows


def load_gate(path, contextual, seed, train, members, device):
    saved = torch.load(path, weights_only=True, map_location="cpu")
    if (
        saved.get("schema") != "consensus-v1"
        or saved["contextual"] != contextual
        or saved["seed"] != seed
        or saved["train"] != train
        or saved["members"] != members
    ):
        raise ValueError("incompatible consensus checkpoint")
    folds(train)
    model = Consensus(contextual)
    model.load_state_dict(saved["weights"], strict=True)
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("nonfinite gate parameters")
    return model.eval().requires_grad_(False).to(device)


def train_gates(directory, trial, out):
    configure_training()
    _, digest, train = _load_model(ROOT / const.HIER_TRANSFORMER_CHECKPOINT)
    data = training_data(directory, digest, train)
    members = {key: sha(trial / f"{key}.pt") for key in MEMBERS}
    out.mkdir(parents=True, exist_ok=False)
    targets = torch.cat([y for x, y in data.values()])
    pos = int(targets.sum())
    if not 0 < pos < len(targets):
        raise ValueError("both training classes are required")
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=targets.new_tensor((len(targets) - pos) / pos))
    manifest = dict(
        parent=digest,
        train=train,
        members=members,
        fold_sha256=sha(directory / "manifest.json"),
        eligible=len(targets),
        positive=pos,
        sources={
            p.name: sha(p)
            for p in (
                Path(__file__),
                Path(__file__).with_name("hierarchy_consensus.py"),
                ROOT / "src/utils/constants.py",
            )
        },
        learning_rate=const.HIER_GNN_LEARNING_RATE,
        epochs=const.HIER_RL_TRIAL_EPOCHS,
        fits={},
    )
    for seed in const.HIER_RL_TRIAL_SEEDS:
        order = np.random.default_rng(seed).permutation(train).tolist()
        for contextual in (False, True):
            configure_training()
            gate = Consensus(contextual).cuda()
            optimizer = torch.optim.Adam(gate.parameters(), lr=const.HIER_GNN_LEARNING_RATE)
            history = []
            for _ in range(const.HIER_RL_TRIAL_EPOCHS):
                total = 0
                for name in order:
                    x, y = data[name]
                    optimizer.zero_grad(set_to_none=True)
                    loss = loss_fn(gate(x)[0], y)
                    if not torch.isfinite(loss):
                        raise ValueError("nonfinite gate loss")
                    loss.backward()
                    optimizer.step()
                    total += loss.item()
                history.append(total / len(order))
            key = ("learned_" if contextual else "constant_") + str(seed)
            path = out / f"{key}.pt"
            torch.save(
                dict(
                    schema="consensus-v1",
                    train=train,
                    seed=seed,
                    members=members,
                    contextual=contextual,
                    weights=gate.cpu().state_dict(),
                ),
                path,
            )
            load_gate(path, contextual, seed, train, members, "cpu")
            manifest["fits"][key] = dict(
                order=order, loss=history, updates=len(order) * len(history), sha256=sha(path)
            )
            print(key, history[-1], flush=True)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("folds", "trial", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    train_gates(args.folds, args.trial, args.out)
