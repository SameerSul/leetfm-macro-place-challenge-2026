"""Fit two offline unit decoders with matched context-free controls."""

import argparse
import json
from pathlib import Path

from run_hierarchy_rl import configure_training
from run_consensus_placement import average, load_ensemble
from train_hierarchy_spatial import DATA, VALIDATION, load_sample
from train_hierarchy_consensus import LABELS
from run_hierarchy_training_trials import sha
from hierarchy_unit_policy import UnitPolicy, menus, targets, loss
from placer.learning.hierarchy_data import HierarchyBatch
from utils import constants as const
import torch


def fit(data, order, control):
    configure_training()
    model = UnitPolicy().cuda()
    model.control = control
    optimizer = torch.optim.Adam(model.parameters(), lr=const.HIER_GNN_LEARNING_RATE)
    history = []
    for _ in range(const.HIER_GNN_EPOCHS):
        total = 0.0
        for name in order:
            features, valid, labels = data[name]
            optimizer.zero_grad(set_to_none=True)
            objective = loss(model(features, valid), labels)
            if not torch.isfinite(objective):
                raise ValueError("nonfinite policy loss")
            objective.backward()
            optimizer.step()
            total += objective.detach()
        history.append(float(total) / len(order))
    return model.cpu().state_dict(), history


def load_policy(path, lineage):
    record = torch.load(path, weights_only=True, map_location="cpu")
    if (
        record.get("schema") != "unit-policy-v1"
        or record["parent"] != lineage
        or sorted(record["order"]) != sorted(lineage["train"])
        or set(lineage["train"]) & set(VALIDATION)
        or record["labels"] != {n: sha(LABELS / f"{n}.pt") for n in lineage["train"]}
    ):
        raise ValueError("incompatible policy or training split")
    model = UnitPolicy()
    model.load_state_dict(record["weights"], strict=True)
    if any(not torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("nonfinite policy weights")
    model.control = record["control"]
    return model.eval().requires_grad_(False)


def train(trial, out):
    configure_training()
    out.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((trial / "manifest.json").read_text())
    records = {}
    for seed in const.HIER_RL_TRIAL_SEEDS:
        parent, lineage = load_ensemble(trial, seed)
        names = lineage["train"]
        order = manifest["orders"][str(seed)]
        if (
            len(set(names)) != len(names)
            or set(names) & set(VALIDATION)
            or sorted(order) != sorted(names)
        ):
            raise ValueError("invalid parent split")
        data = {}
        for n in names:
            sample, canvas, graph = load_sample(DATA / "baseline", LABELS, n)
            batch = HierarchyBatch(**sample["batch"])
            with torch.no_grad():
                logits = average(parent, batch, canvas, graph)
            slots, features = menus(batch, logits)
            labels = targets(slots, sample["eligible"], sample["gains"])
            data[n] = (features.cuda(), (slots >= 0).cuda(), tuple(v.cuda() for v in labels))
        for control in (True, False):
            weights, history = fit(data, order, control)
            name = ("control" if control else "policy") + f"_{seed}"
            dest = out / f"{name}.pt"
            torch.save(
                dict(
                    schema="unit-policy-v1",
                    weights=weights,
                    parent=lineage,
                    control=control,
                    order=order,
                    labels={n: sha(LABELS / f"{n}.pt") for n in names},
                ),
                dest,
            )
            load_policy(dest, lineage)
            records[name] = dict(
                sha256=sha(dest),
                parent=lineage,
                order=order,
                epochs=len(history),
                updates=len(order) * len(history),
                control=control,
                loss=history,
                scored_units=sum(int(d[2][0].sum()) for d in data.values()),
                positive_units=sum(int(d[2][1].sum()) for d in data.values()),
            )
            (out / "manifest.json").write_text(json.dumps(records, indent=2, allow_nan=False))
            print(name, history[0], history[-1], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    train(args.trial, args.out)
