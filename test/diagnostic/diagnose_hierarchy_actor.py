"""Cross frozen coordinate decoders and scorers to diagnose native atomic replay drift."""

from run_hierarchy_rl import configure_scoring, configure_training

import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import torch
from torch import nn

from hierarchy_atomic import Queries, load_atomic
from placer.learning.hierarchy_data import ROOT
from run_hierarchy_atomic import evaluate, install_fixture_loader, write_json
from run_hierarchy_generator import sha
from utils import constants as const


class ActorCounterfactual(nn.Module):
    """Diagnostic only: evaluate one frozen scorer at another decoder's exact points."""

    def __init__(self, scorer, actor):
        super().__init__()
        self.scorer, self.actor = scorer, actor

    @property
    def device(self):
        return self.scorer.device

    def clear_layout(self):
        self.scorer.clear_layout()
        if self.actor is not self.scorer:
            self.actor.clear_layout()

    @torch.no_grad()
    def encode(self, obs):
        return self.scorer.encode(obs), (
            None if self.actor is self.scorer else self.actor.encode(obs)
        )

    @torch.no_grad()
    def forward(self, obs, queries, encoded=None):
        value_state, actor_state = self.encode(obs) if encoded is None else encoded
        if self.actor is self.scorer:
            return self.scorer(obs, queries, value_state)
        points = self.actor(obs, queries, actor_state)["point"]
        return self.scorer(obs, Queries(queries.index, points), value_state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.out.exists():
        raise ValueError("use a new diagnostic directory")
    configure_training()
    configure_scoring()
    root = ROOT / "ml_data/hierarchy_repair/20261128"
    args.designs = root / "validated_designs"
    args.inputs = ROOT / "ml_data/hierarchy_gnn/20261126/baseline"
    experiment = json.loads((args.experiment / "manifest.json").read_text())
    fixture = json.loads((args.designs / "manifest.json").read_text())
    names = experiment["validation"]
    if (
        names != fixture["validation"]
        or experiment["transfer_gain"] != const.HIER_RL_GLOBAL_TRANSFER_GAIN
    ):
        raise ValueError("diagnosis requires the same validation split and transfer gate")
    install_fixture_loader(fixture)
    arms = ("signed_gain", "admitted_gain")
    sources = list((ROOT / "src").rglob("*.py")) + list((ROOT / "test/diagnostic").glob("*.py"))
    inputs = [args.experiment / "manifest.json", args.designs / "manifest.json"]
    for name in names:
        inputs += [
            args.designs / "captures" / f"{name}{suffix}" for suffix in (".npy", "_final.pkl")
        ]
        inputs += [
            Path(fixture["sources"][name]) / file for file in ("netlist.pb.txt", "initial.plc")
        ]
    checkpoints, references = {}, {}
    for seed in const.HIER_RL_TRIAL_SEEDS:
        parents = set()
        for arm in arms:
            directory = args.experiment / f"seed_{seed}/{arm}"
            path = directory / "policy.pt"
            saved = torch.load(path, weights_only=True, map_location="cpu")
            if set(names) & set(saved["train"] + saved["encoder_train"]):
                raise ValueError("counterfactual validation must remain outside training")
            parents.add(saved["parent_sha256"])
            checkpoints[seed, arm] = saved
            references[seed, arm] = directory / "reused_independent_validation"
            inputs += [path, references[seed, arm] / "evaluation.json"]
            inputs += [references[seed, arm] / "positions" / f"{name}.npy" for name in names]
        if len(parents) != 1:
            raise ValueError("matched fits must share their original selected parent")
    hashes = {str(p): sha(p) for p in sources + inputs}
    args.out.mkdir(parents=True)
    for path in sources:
        target = args.out / "source_snapshot" / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    write_json(
        args.out / "manifest.json",
        dict(
            protocol="two frozen scorers x two frozen coordinate decoders; default four-step native replay",
            validation=names,
            validation_is_reused=True,
            weights_updated=False,
            diagonal_requirement="bitwise coordinates, traces and exact counters against the original trial",
            interpretation="conditional replay differences include subsequent state/selection interactions",
            reserved_test_model_runs=0,
            production_promoted=False,
            sources_and_inputs_sha256=hashes,
        ),
    )
    results, diagonals = {}, []
    for seed in const.HIER_RL_TRIAL_SEEDS:
        results[str(seed)] = {}
        for scorer_name in arms:
            for actor_name in arms:
                scorer = load_atomic(checkpoints[seed, scorer_name], args.device)
                actor = (
                    scorer
                    if actor_name == scorer_name
                    else load_atomic(checkpoints[seed, actor_name], args.device)
                )
                policy = ActorCounterfactual(scorer, actor)
                case = f"scorer_{scorer_name}_actor_{actor_name}"
                directory = args.out / f"seed_{seed}" / case
                result = evaluate(args, policy, names, directory)
                if scorer_name == actor_name:
                    reference = references[seed, scorer_name]
                    original = json.loads((reference / "evaluation.json").read_text())
                    for before, after in zip(original, result["rows"]):
                        assert before["benchmark"] == after["benchmark"]
                        for field in ("after", "trace", "counts"):
                            assert before[field] == after[field], (seed, scorer_name, field)
                        name = after["benchmark"]
                        np.testing.assert_array_equal(
                            np.load(reference / "positions" / f"{name}.npy"),
                            np.load(directory / "positions" / f"{name}.npy"),
                        )
                    assert len(original) == len(result["rows"]) == len(names)
                    diagonals.append(
                        dict(seed=seed, arm=scorer_name, outputs=len(original), bitwise_equal=True)
                    )
                results[str(seed)][case] = result
                write_json(args.out / "results.json", results)
                del policy, scorer, actor
    for path, digest in hashes.items():
        if sha(Path(path)) != digest:
            raise ValueError(f"source or input changed: {path}")
    write_json(
        args.out / "artifact_audit.json", dict(all_hashes_verified=True, diagonal_replays=diagonals)
    )
    print(
        "COMPLETE "
        + json.dumps(
            {
                seed: {arm: result["mean_proxy"] for arm, result in arms.items()}
                for seed, arms in results.items()
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
