"""Matched offline data and supervision trials; reserved tests stay sealed."""

from run_hierarchy_rl import configure_scoring, configure_training

import argparse
from copy import deepcopy
import json
from pathlib import Path
import shutil

import torch

from hierarchy_atomic import load_atomic
from hierarchy_atomic_training import fit_feedback
from placer.learning.hierarchy_data import ROOT
from run_hierarchy_atomic import (
    VALIDATION,
    evaluate,
    install_fixture_loader,
    training_gate,
    write_json,
)
from run_hierarchy_generator import sha
from run_hierarchy_repair import training_feedback
from utils import constants as const


def copy_reference_control(reference, directory, expected):
    """Reuse a verified signed control unchanged; candidates never initialize from it."""
    saved = torch.load(reference / "policy.pt", weights_only=True, map_location="cpu")
    history = json.loads((reference / "training.json").read_text())
    if (
        saved.get("schema") != 6
        or saved.get("training_method") != "signed_gain"
        or saved.get("training_updates") != const.HIER_RL_FIX_DATA_UPDATES
        or len(history) != const.HIER_RL_FIX_DATA_UPDATES
        or not all(row["accepted"] for row in history)
        or any(saved.get(k) != v for k, v in expected.items())
    ):
        raise ValueError(
            "signed reference must match parent, feedback exclusions, settings and updates"
        )
    directory.mkdir(parents=True)
    for name in ("policy.pt", "training.json"):
        shutil.copy2(reference / name, directory / name)
        assert sha(reference / name) == sha(directory / name)
    write_json(
        directory / "reference.json",
        dict(
            source=str(reference),
            checkpoint_sha256=sha(reference / "policy.pt"),
            fitted_in_this_trial=False,
            candidate_initialization=False,
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument("--admitted-gain", action="store_true", help="change only the gain target")
    variant.add_argument(
        "--priority-ranking", action="store_true", help="add gain-weighted priority ranking"
    )
    args = parser.parse_args()
    root = ROOT / "ml_data/hierarchy_repair/20261128"
    parent_root = ROOT / "ml_data/hierarchy_fix/20261127/experiment_complete"
    old_fresh = ROOT / "ml_data/hierarchy_cross_net/20261128/experiment"
    args.designs = root / "validated_designs"
    args.inputs = ROOT / "ml_data/hierarchy_gnn/20261126/baseline"
    if args.out.exists():
        raise ValueError("use a new trial directory")
    configure_training()
    configure_scoring()
    if const.HIER_RL_FIX_RANK_WEIGHT != 0 or const.HIER_RL_FIX_ADMITTED_GAIN:
        raise ValueError("trials must start with the original signed loss and no ranking term")
    supervision = args.admitted_gain or args.priority_ranking
    control = "signed_gain" if supervision else "matched_old_data"
    candidate = (
        "priority_ranking"
        if args.priority_ranking
        else ("admitted_gain" if args.admitted_gain else "independent_data")
    )
    fixture = json.loads((args.designs / "manifest.json").read_text())
    transfer = json.loads((root / "transfer_designs/manifest.json").read_text())
    validation, reserved = fixture["validation"], fixture["test_family"]
    new_training = fixture["training"] + transfer["training"]
    evaluation = validation + reserved + VALIDATION
    if (
        not validation
        or len(set(new_training)) != len(new_training)
        or set(new_training) & set(evaluation)
        or set(validation) & set(reserved)
    ):
        raise ValueError("independent training, validation and reserved test names are required")
    fixture["sources"].update(transfer["sources"])
    install_fixture_loader(fixture)
    parents = {
        s: parent_root / f"online_feedback/seed_{s}/policy.pt" for s in const.HIER_RL_TRIAL_SEEDS
    }
    prepared, files = {}, [args.designs / "manifest.json", root / "transfer_designs/manifest.json"]
    for seed, path in parents.items():
        saved = torch.load(path, weights_only=True, map_location="cpu")
        if saved.get("schema") != 6 or set(evaluation) & set(
            saved["train"] + saved["encoder_train"]
        ):
            raise ValueError("retained schema-6 parents must exclude all evaluation designs")
        if set(saved["train"]) & set(new_training):
            raise ValueError("new data must add independent training designs")
        old, used = training_feedback(
            [
                parent_root / "feedback",
                parent_root / "fresh_feedback",
                parent_root / f"online_feedback/seed_{seed}/experience",
                old_fresh / f"seed_{seed}/fresh_feedback",
            ],
            saved["train"],
        )
        new, additional = training_feedback(
            [root / f"fresh_feedback/seed_{seed}", root / f"transfer_feedback/seed_{seed}"],
            new_training,
        )
        assert not {t.details["benchmark"] for t in old + new} & set(evaluation)
        prepared[seed] = saved, old, new
        files.extend([path, *used, *additional])
    for name in new_training + validation + VALIDATION:
        directory = (
            root / "transfer_designs/captures"
            if name in transfer["training"]
            else args.designs / "captures"
        )
        if name in VALIDATION:
            directory = args.inputs
        files += [directory / f"{name}{suffix}" for suffix in (".npy", "_final.pkl")]
    sources = list((ROOT / "src").rglob("*.py")) + list((ROOT / "test/diagnostic").glob("*.py"))
    hashes = {str(p): sha(p) for p in sources + files}
    reference = root / "admitted_gain_trial"
    if args.priority_ranking:
        previous = json.loads((reference / "manifest.json").read_text())
        for path, digest in previous["sources_and_inputs_sha256"].items():
            if Path(path).resolve() != Path(__file__).resolve() and sha(Path(path)) != digest:
                raise ValueError(f"matched control source/input changed: {path}")
        for path in files:
            if previous["sources_and_inputs_sha256"].get(str(path)) != sha(path):
                raise ValueError(f"matched control omits or differs on input: {path}")
        files += [reference / "manifest.json"]
        for seed in parents:
            files += [
                reference / f"seed_{seed}/signed_gain/{name}"
                for name in ("policy.pt", "training.json")
            ]
        hashes.update({str(p): sha(p) for p in files})
    args.out.mkdir(parents=True)
    for path in sources:
        target = args.out / "source_snapshot" / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    write_json(
        args.out / "manifest.json",
        dict(
            change=(
                "add gain-weighted ranking of actual priority; identical data, full encoder trainable"
                if args.priority_ranking
                else (
                    "regress admitted improvement instead of signed legal gain; identical training data"
                    if args.admitted_gain
                    else "add independently generated training states; no architecture, loss or search change"
                )
            ),
            new_training=new_training,
            validation=validation,
            reserved_test=reserved,
            old_validation=VALIDATION,
            validation_first_model_evaluation=not (
                root / "independent_data_trial/results.json"
            ).exists(),
            validation_is_reused=(root / "independent_data_trial/results.json").exists(),
            fit_before_validation=True,
            updates=const.HIER_RL_FIX_DATA_UPDATES,
            frozen_encoder=False,
            fresh_adam=True,
            design_balanced=True,
            fresh_fits=2 if args.priority_ranking else 4,
            reused_signed_controls=2 if args.priority_ranking else 0,
            references=["frozen_parent", "uniform_selector", control],
            transfer_gain=const.HIER_RL_GLOBAL_TRANSFER_GAIN,
            production_promoted=False,
            sources_and_inputs_sha256=hashes,
        ),
    )
    # Freeze fresh fits and referenced controls before this trial's validation.
    for seed, (saved, old, new) in prepared.items():
        arms = (
            ((control, old + new), (candidate, old + new))
            if supervision
            else ((control, old), (candidate, old + new))
        )
        if supervision:
            assert all(a is b for a, b in zip(arms[0][1], arms[1][1]))
        for arm, examples in arms:
            directory = args.out / f"seed_{seed}" / arm
            seen = {t.details["benchmark"] for t in examples}
            settings = {
                k: getattr(const, k)
                for k in dir(const)
                if k.startswith(("HIER_RL_", "HIER_GNN_", "HIER_TRANSFORMER_"))
            }
            if args.priority_ranking and arm == control:
                copy_reference_control(
                    reference / f"seed_{seed}/signed_gain",
                    directory,
                    dict(
                        parent_sha256=sha(parents[seed]),
                        train=sorted(set(saved["train"]) | seen),
                        encoder_train=sorted(set(saved["encoder_train"]) | seen),
                        settings=settings,
                    ),
                )
                continue
            policy = load_atomic(saved, args.device)
            admitted = args.admitted_gain and arm == candidate
            rank_weight = 1.0 if args.priority_ranking and arm == candidate else 0.0
            const.HIER_RL_FIX_ADMITTED_GAIN = admitted
            const.HIER_RL_FIX_RANK_WEIGHT = rank_weight
            try:
                history, optimizer = fit_feedback(
                    policy,
                    examples,
                    seed=seed,
                    updates=const.HIER_RL_FIX_DATA_UPDATES,
                    frozen=False,
                )
            finally:
                const.HIER_RL_FIX_ADMITTED_GAIN = False
                const.HIER_RL_FIX_RANK_WEIGHT = 0.0
            directory.mkdir(parents=True)
            metadata = dict(
                saved,
                policy=deepcopy(policy.state_dict()),
                optimizer=optimizer,
                train=sorted(set(saved["train"]) | seen),
                encoder_train=sorted(set(saved["encoder_train"]) | seen),
                parent_sha256=sha(parents[seed]),
                training_method=arm,
                admitted_gain_target=admitted,
                training_updates=const.HIER_RL_FIX_DATA_UPDATES,
                settings={
                    k: getattr(const, k)
                    for k in dir(const)
                    if k.startswith(("HIER_RL_", "HIER_GNN_", "HIER_TRANSFORMER_"))
                },
            )
            metadata["settings"]["HIER_RL_FIX_ADMITTED_GAIN"] = admitted
            metadata["settings"]["HIER_RL_FIX_RANK_WEIGHT"] = rank_weight
            assert not set(metadata["train"] + metadata["encoder_train"]) & set(evaluation)
            torch.save(metadata, directory / "policy.pt")
            write_json(directory / "training.json", history)
            del policy, metadata, optimizer
    write_json(
        args.out / "fitting_complete.json",
        dict(
            checkpoint_sha256={str(p): sha(p) for p in args.out.glob("seed_*/*/policy.pt")},
            validation_model_runs=0,
            reused_signed_controls=2 if args.priority_ranking else 0,
        ),
    )
    results = {}
    first_stage = "reused_independent_validation" if supervision else "new_validation"
    for stage, names in ((first_stage, validation), ("reused_validation", VALIDATION)):
        stage_rows = {}
        for seed in parents:
            arms = {}
            for arm in (
                "frozen_parent",
                "uniform_selector",
                control,
                candidate,
            ):
                path = (
                    parents[seed]
                    if arm in ("frozen_parent", "uniform_selector")
                    else args.out / f"seed_{seed}/{arm}/policy.pt"
                )
                policy = load_atomic(
                    torch.load(path, weights_only=True, map_location="cpu"), args.device
                )
                arms[arm] = evaluate(
                    args,
                    policy,
                    names,
                    args.out / f"seed_{seed}/{arm}/{stage}",
                    learned=arm != "uniform_selector",
                )
                del policy
                stage_rows[str(seed)] = arms
                results[stage] = stage_rows
                write_json(args.out / "results.json", results)
        reference = [
            min(arms[k]["mean_proxy"] for k in ("frozen_parent", "uniform_selector", control))
            for arms in stage_rows.values()
        ]
        values = [arms[candidate]["mean_proxy"] for arms in stage_rows.values()]
        gate = training_gate(reference, values)
        write_json(args.out / f"{stage}_gate.json", gate)
        if not gate["keep"]:
            break
    write_json(
        args.out / "selection.json",
        dict(
            keep=gate["keep"],
            stage=stage,
            compared_against=reference,
            candidates=values,
            paired_mean_gains=gate["paired_mean_gains"],
            status="candidate_pending_reserved_test" if gate["keep"] else "dropped",
            reserved_test_model_runs=0,
            production_promoted=False,
        ),
    )
    for path, digest in hashes.items():
        if sha(Path(path)) != digest:
            raise ValueError(f"source or input changed: {path}")
    write_json(
        args.out / "artifact_audit.json",
        dict(all_hashes_verified=True, sources=len(sources), inputs=len(set(files))),
    )
    print("COMPLETE " + json.dumps(dict(stage=stage, **gate)), flush=True)


if __name__ == "__main__":
    main()
