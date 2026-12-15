"""Generate design-disjoint predictions for training the offline consensus network."""

import argparse
import json
from pathlib import Path

from train_hierarchy_spatial import DATA, VALIDATION, configure_training, fit, load_sample
from hierarchy_spatial import SpatialTransformer, neighborhoods, shared_nets
from placer.learning.hierarchy_data import HierarchyBatch, ROOT
from placer.learning.hierarchy_transformer import HierarchyTransformer
from placer.learning.refinement import _load_model
from run_hierarchy_training_trials import sha
from utils import constants as const
import numpy as np
import torch


def folds(train):
    if len(set(train)) != 12 or len(train) != 12 or set(train).intersection(VALIDATION):
        raise ValueError("expected 12 distinct training designs outside validation")
    return [(train[i::2], train[1 - i :: 2]) for i in range(2)]


def generate(out):
    configure_training()
    _, digest, train = _load_model(ROOT / const.HIER_TRANSFORMER_CHECKPOINT)
    splits = folds(train)
    out.mkdir(parents=True, exist_ok=False)
    labels = DATA / "full_replay_parallel/labels"
    manifest = dict(
        parent=digest,
        train=train,
        splits=splits,
        epochs=const.HIER_GNN_EPOCHS,
        labels={n: sha(labels / f"{n}.pt") for n in train},
        sources={
            p.name: sha(p)
            for p in (
                Path(__file__),
                Path(__file__).with_name("train_hierarchy_spatial.py"),
                Path(__file__).with_name("hierarchy_spatial.py"),
                ROOT / "src/placer/learning/hierarchy_transformer.py",
                ROOT / "src/utils/constants.py",
            )
        },
        predictions={},
        fits={},
    )
    data = {}
    for name in train:
        sample, canvas, graph = load_sample(DATA / "baseline", labels, name)
        batch = HierarchyBatch(**sample["batch"])
        ids = neighborhoods(batch, canvas)
        mask = sample["eligible"]
        data[name] = (
            batch.to("cuda"),
            ids.cuda(),
            shared_nets(batch, ids, graph).cuda(),
            mask.cuda(),
            (sample["gains"][mask] > 1e-6).float().cuda(),
        )
    for fold, (fitting, unseen) in enumerate(splits):
        training = {n: data[n] for n in fitting}
        y = torch.cat([row[-1] for row in training.values()])
        positives = int(y.sum())
        if not 0 < positives < len(y):
            raise ValueError("each fold requires both classes")
        weight = y.new_tensor((len(y) - positives) / positives)
        predictions = {n: [] for n in unseen}
        for cls, seed in (
            (SpatialTransformer, 0),
            (SpatialTransformer, 1),
            (HierarchyTransformer, 0),
        ):
            configure_training()
            model = cls().cuda()
            order = [
                n for n in np.random.default_rng(seed).permutation(train).tolist() if n in training
            ]
            label = f"fold_{fold}_{cls.__name__}_{seed}"
            history = fit(model, training, order, weight, label)
            manifest["fits"][label] = dict(
                order=order, updates=len(history) * len(order), loss=history
            )
            model.eval()
            with torch.no_grad():
                for n in unseen:
                    batch, ids, flags, _, _ = data[n]
                    args = (ids, flags) if cls is SpatialTransformer else ()
                    predictions[n].append(model(batch, *args).cpu())
                    model._layouts.clear()
        for n, logits in predictions.items():
            scores = torch.stack(logits)
            if not torch.isfinite(scores).all():
                raise ValueError("nonfinite cross-fitted predictions")
            path = out / f"{n}.pt"
            torch.save(dict(name=n, fitted=fitting, logits=scores), path)
            manifest["predictions"][n] = sha(path)
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    generate(parser.parse_args().out)
