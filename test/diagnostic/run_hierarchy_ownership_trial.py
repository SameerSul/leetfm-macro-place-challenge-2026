"""Matched offline recovery-data continuation, with fresh validation before reused folds."""

from run_hierarchy_rl import configure_scoring, configure_training

import argparse
import ast
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import torch
import numpy as np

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


def feedback_arms(saved, baseline, recovery, training, evaluation):
    """Keep equal baseline coverage and reject leaked or duplicated private states."""
    names = set(training)
    held_out = set(evaluation)
    if (
        not training
        or len(names) != len(training)
        or not held_out
        or held_out & (names | set(saved["train"]) | set(saved["encoder_train"]))
        or {t.details["benchmark"] for t in baseline} != names
    ):
        raise ValueError("baseline coverage and historical training must exclude evaluation")

    def key(t):
        positions = t.observation.local.batch.x[:, :2].contiguous().numpy().tobytes()
        return t.details["benchmark"], hashlib.sha256(positions).hexdigest()

    private = {key(t) for t in recovery}
    if (
        not recovery
        or len(private) != len(recovery)
        or private & {key(t) for t in baseline}
        or not {t.details["benchmark"] for t in recovery} <= names
        or not all(t.details.get("recovery") is True for t in recovery)
    ):
        raise ValueError("private feedback must add distinct verified states on training designs")
    return dict(matched_baseline=baseline, private_recovery=baseline + recovery)


def panel_feedback_arms(saved, baseline, recovery, wide, dense, training, evaluation):
    """Check matched observations, original rows and added local-mode quotas."""
    feedback_arms(saved, baseline, recovery, training, evaluation)
    groups = [
        {name: [t for t in rows if t.details["benchmark"] == name] for name in training}
        for rows in (baseline, wide, dense)
    ]
    for name in training:
        original, spread, repeated = [g[name] for g in groups]
        if not len(original) == len(spread) == len(repeated):
            raise ValueError("paired panels must preserve the original observations")
        for old, a, b in zip(original, spread, repeated):
            count = len(old.queries.index)
            if len(a.queries.index) != len(b.queries.index) or len(a.queries.index) < count:
                raise ValueError("paired panel row quotas differ")
            for t in (a, b):
                torch.testing.assert_close(
                    asdict(t.observation), asdict(old.observation), rtol=0, atol=0
                )
                for key in ("gains", "legal", "improved", "applied"):
                    torch.testing.assert_close(
                        getattr(t, key)[:count], getattr(old, key), rtol=0, atol=0
                    )
                torch.testing.assert_close(
                    t.queries.index[:count], old.queries.index, rtol=0, atol=0
                )
                torch.testing.assert_close(
                    t.queries.point[:count], old.queries.point, rtol=0, atol=0
                )
                if t.action != old.action or t.reward != old.reward:
                    raise ValueError("panel labels cannot replace the recorded action or reward")
                added = t.queries.index[count:]
                if len(added) and (
                    not torch.all(added[:, 1] == -1)
                    or not torch.all(added[:, 4] == 0)
                    or not torch.all(added[:, 2] == t.observation.local.unit_group[added[:, 0]])
                ):
                    raise ValueError("panels may add only local nonownership relocations")
            torch.testing.assert_close(
                a.queries.index[count:, 3].sort().values,
                b.queries.index[count:, 3].sort().values,
                rtol=0,
                atol=0,
            )
    return dict(wide_panels=wide + recovery, dense_panels=dense + recovery)


def copy_recovery_control(reference, directory, expected, frozen_hash):
    """Copy the verified uniform-negative fit as a reference, never initialization."""
    path = reference / "policy.pt"
    saved = torch.load(path, weights_only=True, map_location="cpu")
    history = json.loads((reference / "training.json").read_text())
    settings = dict(saved.get("settings", {}))
    uniform = settings.pop("HIER_RL_FIX_HARD_NEGATIVES", 0) == 0
    if (
        sha(path) != frozen_hash
        or saved.get("schema") != 6
        or saved.get("training_method") != "private_recovery"
        or saved.get("private_recovery_states") != 7
        or saved.get("training_updates") != 160
        or len(history) != 160
        or not all(row["accepted"] for row in history)
        or not uniform
        or settings != expected["settings"]
        or any(saved.get(k) != v for k, v in expected.items() if k != "settings")
    ):
        raise ValueError("uniform-negative reference must match frozen weights, data and settings")
    directory.mkdir(parents=True)
    for name in ("policy.pt", "training.json"):
        shutil.copy2(reference / name, directory / name)
        assert sha(reference / name) == sha(directory / name)
    write_json(
        directory / "reference.json",
        dict(source=str(reference), fitted_in_this_trial=False, candidate_initialization=False),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--hard-negatives", action="store_true", help="test targeted negative rows")
    parser.add_argument(
        "--query-panels", action="store_true", help="compare wide and dense teacher panels"
    )
    parser.add_argument("--protocol", type=Path, help="frozen plan for a query-panel trial")
    args = parser.parse_args()
    if args.hard_negatives and args.query_panels:
        parser.error("choose one registered experiment")
    if args.protocol is not None and not args.query_panels:
        parser.error("--protocol requires --query-panels")
    if args.out.exists():
        raise ValueError("use a new trial directory")
    configure_training()
    configure_scoring()
    if (
        const.HIER_RL_FIX_RANK_WEIGHT != 0
        or const.HIER_RL_FIX_ADMITTED_GAIN
        or const.HIER_RL_FIX_DATA_UPDATES != 160
        or const.HIER_RL_GLOBAL_TRANSFER_GAIN != 0.005
        or tuple(const.HIER_RL_TRIAL_SEEDS) != (0, 1)
        or const.HIER_RL_FIX_HARD_NEGATIVES != 0
    ):
        raise ValueError("the registered trial preserves both seeds, signed loss and numeric gates")
    root = ROOT / "ml_data/hierarchy_repair/20261128"
    parent_root = ROOT / "ml_data/hierarchy_fix/20261127/experiment_complete"
    old_fresh = ROOT / "ml_data/hierarchy_cross_net/20261128/experiment"
    protocol_path = args.protocol or root / (
        "query_panels_training_protocol.json"
        if args.query_panels
        else (
            "hard_negative_training_protocol.json"
            if args.hard_negatives
            else "ownership_training_protocol.json"
        )
    )
    protocol = json.loads(protocol_path.read_text())
    fixture_paths = [
        parent_root.parent / "designs/manifest.json",
        root / "validated_designs/manifest.json",
        root / "transfer_designs/manifest.json",
        root / "ownership_designs/manifest.json",
    ]
    fixtures = [json.loads(p.read_text()) for p in fixture_paths]
    original, mixed, transfer, ownership = fixtures
    install_fixture_loader(dict(sources={k: v for f in fixtures for k, v in f["sources"].items()}))
    new_training = mixed["training"] + transfer["training"] + ownership["training"]
    reserved = mixed["test_family"] + ownership["test_family"] + original["test_family"]
    stages = [
        (
            (
                "reused_ownership_validation"
                if args.hard_negatives or args.query_panels
                else "fresh_validation"
            ),
            ownership["validation"],
            root / "ownership_designs",
        ),
        ("reused_synthetic_validation", mixed["validation"], root / "validated_designs"),
        ("reused_ibm_validation", VALIDATION, root / "ownership_designs"),
    ]
    evaluation = reserved + [name for _, names, _ in stages for name in names]
    if (
        ownership["training"] != protocol["new_training"]
        or ownership["validation"] != protocol["fresh_validation"]
        or mixed["validation"] != protocol["reused_synthetic_validation"]
        or VALIDATION != protocol["reused_ibm_validation"]
        or set(mixed["test_family"] + ownership["test_family"])
        != set(protocol["reserved_tests_sealed"])
    ):
        raise ValueError("split names differ from the frozen protocol")
    recovery_dirs = [
        root / name / "feedback" for name in ("transfer_recovery_complete", "ownership_recovery")
    ]
    recovery_names = sorted(p.stem for directory in recovery_dirs for p in directory.glob("*.pt"))
    recovery, recovery_files = training_feedback(recovery_dirs, recovery_names)
    if len(recovery) != 7 or len(recovery_names) != 7:
        raise ValueError(
            "all seven verified private states, including zero-ownership states, are required"
        )
    parents = {
        seed: parent_root / f"online_feedback/seed_{seed}/policy.pt"
        for seed in const.HIER_RL_TRIAL_SEEDS
    }
    files = [protocol_path, *fixture_paths, *recovery_files, *parents.values()]
    control = (
        "wide_panels"
        if args.query_panels
        else "uniform_negatives" if args.hard_negatives else "matched_baseline"
    )
    candidate = (
        "dense_panels"
        if args.query_panels
        else "hard_negatives" if args.hard_negatives else "private_recovery"
    )
    panel_root = root / protocol.get("teacher_source", "query_panels")
    if args.query_panels:
        collection_protocol = root / protocol["source_collection_protocol"]
        if sha(collection_protocol) != protocol["source_collection_protocol_sha256"]:
            raise ValueError("paired collection protocol differs from the frozen training plan")
        files.append(collection_protocol)
        proof_path = root / "panel_sampler_default_equivalence_v2/summary.json"
        proof = json.loads(proof_path.read_text())
        planned = root / "panel_sampler_candidate.txt"
        if not proof["all_updates_weights_adam_and_rng_bitwise"] or ast.dump(
            ast.parse(planned.read_text())
        ) != ast.dump(
            ast.parse((ROOT / "test/diagnostic/hierarchy_atomic_training.py").read_text())
        ):
            raise ValueError("the paired sampler requires unchanged-default equivalence")
        for path, digest in proof["source_and_input_sha256"].items():
            if sha(Path(path)) != digest:
                raise ValueError(f"sampler equivalence input changed: {path}")
        files += [proof_path, planned]
        audit = json.loads((panel_root / "artifact_audit.json").read_text())
        if not (
            audit["all_hashes_verified"]
            and audit["original_trajectories_bitwise"]
            and audit["all_legal_labels_exact_scored"]
            and audit["all_legal_api_contracts_passed"]
            and audit["all_admitted_labels_independently_scored"]
        ):
            raise ValueError("the complete paired teacher audit is required")
        panel_manifest = panel_root / "manifest.json"
        if json.loads(panel_manifest.read_text())["protocol"] != json.loads(
            collection_protocol.read_text()
        ):
            raise ValueError("the verified teacher used a different collection protocol")
        for path, digest in json.loads(panel_manifest.read_text())[
            "sources_and_inputs_sha256"
        ].items():
            if sha(Path(path)) != digest:
                raise ValueError(f"paired collection source or input changed: {path}")
        files += [
            panel_root / "artifact_audit.json",
            panel_root / "collection.json",
            panel_manifest,
        ]
        for path, digest in audit["output_sha256"].items():
            if sha(Path(path)) != digest:
                raise ValueError(f"verified teacher output changed: {path}")
            files.append(Path(path))
    prepared = {}
    for seed, parent in parents.items():
        if sha(parent) != protocol["parent_sha256"].get(str(parent.relative_to(ROOT))):
            raise ValueError("candidate initialization must match the original selected parent")
        saved = torch.load(parent, weights_only=True, map_location="cpu")
        if saved.get("schema") != 6:
            raise ValueError("schema-6 original parents are required")
        training = saved["train"] + new_training
        baseline, used = training_feedback(
            [
                parent_root / "feedback",
                parent_root / "fresh_feedback",
                parent_root / f"online_feedback/seed_{seed}/experience",
                old_fresh / f"seed_{seed}/fresh_feedback",
                root / f"fresh_feedback/seed_{seed}",
                root / f"transfer_feedback/seed_{seed}",
                root / f"ownership_baseline_feedback/seed_{seed}",
            ],
            training,
        )
        arms = feedback_arms(saved, baseline, recovery, training, evaluation)
        if args.query_panels:
            prefix, prefix_files = training_feedback(
                [
                    parent_root / "feedback",
                    parent_root / "fresh_feedback",
                    parent_root / f"online_feedback/seed_{seed}/experience",
                ],
                saved["train"],
            )
            panels = []
            for arm in ("wide", "dense"):
                examples, panel_files = training_feedback(
                    [panel_root / f"seed_{seed}/{arm}"], training
                )
                panels.append(prefix + examples)
                files.extend(panel_files)
            arms = panel_feedback_arms(saved, baseline, recovery, *panels, training, evaluation)
            files.extend(prefix_files)
        if args.hard_negatives:
            arms = {control: arms["private_recovery"], candidate: arms["private_recovery"]}
        if len(set(training)) != 48:
            raise ValueError("both arms require all 48 baseline training designs")
        prepared[seed] = saved, arms, training
        files.extend(used)
    ibm_inputs = ROOT / "ml_data/hierarchy_gnn/20261126/baseline"
    for _, names, designs in stages:
        for name in names:
            directory = ibm_inputs if name in VALIDATION else designs / "captures"
            files.extend(directory / f"{name}{s}" for s in (".npy", "_final.pkl"))
    sources = list((ROOT / "src").rglob("*.py")) + list((ROOT / "test/diagnostic").glob("*.py"))
    hashes = {str(p): sha(p) for p in sources + files}
    reference = root / "ownership_training_trial"
    frozen_hashes = {}
    if args.hard_negatives:
        previous = json.loads((reference / "manifest.json").read_text())
        proof_path = root / "hard_negative_default_equivalence/summary.json"
        proof = json.loads(proof_path.read_text())
        if not proof.get("all_updates_weights_adam_and_rng_bitwise"):
            raise ValueError("unchanged-default update equivalence must pass before control reuse")
        for path, digest in proof["source_and_input_sha256"].items():
            if sha(Path(path)) != digest:
                raise ValueError(f"default-equivalence evidence changed: {path}")
        old_constants = ast.parse(
            (reference / "source_snapshot/src/utils/constants.py").read_text()
        )
        new_constants = ast.parse((ROOT / "src/utils/constants.py").read_text())
        added = [
            n
            for n in new_constants.body
            if isinstance(n, ast.Assign)
            and any(
                isinstance(t, ast.Name) and t.id == "HIER_RL_FIX_HARD_NEGATIVES" for t in n.targets
            )
        ]
        if len(added) != 1 or ast.literal_eval(added[0].value) != 0:
            raise ValueError("uniform-negative defaults must remain unchanged")
        new_constants.body.remove(added[0])
        if ast.dump(new_constants) != ast.dump(old_constants):
            raise ValueError("unrelated source constants changed since the matched reference")
        allowed = {str(ROOT / p) for p in protocol["reviewed_source_changes"]}
        for path, digest in previous["sources_and_inputs_sha256"].items():
            if path not in allowed and sha(Path(path)) != digest:
                raise ValueError(f"uniform-negative reference source or input changed: {path}")
        frozen_hashes = {
            str(Path(k).resolve()): v
            for k, v in json.loads((reference / "fitting_complete.json").read_text())[
                "checkpoint_sha256"
            ].items()
        }
        files += [reference / "manifest.json", reference / "fitting_complete.json", proof_path]
        for seed in parents:
            files += [
                reference / f"seed_{seed}/private_recovery/{p}"
                for p in ("policy.pt", "training.json")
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
            protocol=protocol,
            change=(
                "Only grouping of matching added local-mode quotas; all original rows and state schedules remain paired"
                if args.query_panels
                else (
                    "Only deterministic replacement of at most half of sampled negative rows; positive rows and RNG stay identical"
                    if args.hard_negatives
                    else "Only the addition of seven private recovery observations to identical baseline data"
                )
            ),
            baseline_designs=48,
            private_states=7,
            fit_before_validation=True,
            fresh_fits=2 if args.hard_negatives else 4,
            referenced_controls=2 if args.hard_negatives else 0,
            validation_is_reused=(root / "ownership_training_trial/results.json").exists(),
            updates=160,
            original_commercial_test_names_excluded=original["test_family"],
            production_promoted=False,
            sources_and_inputs_sha256=hashes,
        ),
    )
    for seed, (saved, arms, training) in prepared.items():
        for arm, examples in arms.items():
            if args.hard_negatives and arm == control:
                settings = {
                    k: getattr(const, k)
                    for k in dir(const)
                    if k.startswith(("HIER_RL_", "HIER_GNN_", "HIER_TRANSFORMER_"))
                    and k != "HIER_RL_FIX_HARD_NEGATIVES"
                }
                copy_recovery_control(
                    reference / f"seed_{seed}/private_recovery",
                    args.out / f"seed_{seed}" / arm,
                    dict(
                        parent_sha256=sha(parents[seed]),
                        train=sorted(set(training)),
                        encoder_train=sorted(set(saved["encoder_train"]) | set(training)),
                        settings=settings,
                    ),
                    frozen_hashes[
                        str((reference / f"seed_{seed}/private_recovery/policy.pt").resolve())
                    ],
                )
                continue
            policy = load_atomic(saved, args.device)
            quota = 32 if args.hard_negatives else 0
            const.HIER_RL_FIX_HARD_NEGATIVES = quota
            try:
                history, optimizer = fit_feedback(
                    policy,
                    examples,
                    seed=seed,
                    updates=160,
                    frozen=False,
                    state_rng=np.random.default_rng(seed) if args.query_panels else None,
                )
            finally:
                const.HIER_RL_FIX_HARD_NEGATIVES = 0
            if (args.hard_negatives or args.query_panels) and not all(
                row["accepted"] for row in history
            ):
                raise ValueError("a rejected update breaks the registered equal-update comparison")
            directory = args.out / f"seed_{seed}" / arm
            directory.mkdir(parents=True)
            metadata = dict(
                saved,
                policy=deepcopy(policy.state_dict()),
                optimizer=optimizer,
                train=sorted(set(training)),
                encoder_train=sorted(set(saved["encoder_train"]) | set(training)),
                parent_sha256=sha(parents[seed]),
                training_method=arm,
                training_updates=160,
                private_recovery_states=(
                    7
                    if args.hard_negatives or args.query_panels or arm == "private_recovery"
                    else 0
                ),
                settings={
                    k: getattr(const, k)
                    for k in dir(const)
                    if k.startswith(("HIER_RL_", "HIER_GNN_", "HIER_TRANSFORMER_"))
                },
            )
            metadata["settings"]["HIER_RL_FIX_HARD_NEGATIVES"] = quota
            assert not set(metadata["train"] + metadata["encoder_train"]) & set(evaluation)
            torch.save(metadata, directory / "policy.pt")
            write_json(directory / "training.json", history)
            del policy, metadata, optimizer
    if args.query_panels:
        for seed in parents:
            histories = [
                json.loads((args.out / f"seed_{seed}/{arm}/training.json").read_text())
                for arm in (control, candidate)
            ]
            assert [r["state_order"] for r in histories[0]] == [
                r["state_order"] for r in histories[1]
            ]
    write_json(
        args.out / "fitting_complete.json",
        dict(
            checkpoint_sha256={str(p): sha(p) for p in args.out.glob("seed_*/*/policy.pt")},
            validation_model_runs=0,
            referenced_controls=2 if args.hard_negatives else 0,
        ),
    )
    results = {}
    for stage, names, designs in stages:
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
                    SimpleNamespace(inputs=ibm_inputs, designs=designs),
                    policy,
                    names,
                    args.out / f"seed_{seed}/{arm}/{stage}",
                    learned=arm != "uniform_selector",
                )
                if (
                    (
                        args.hard_negatives
                        or (args.query_panels and arm in ("frozen_parent", "uniform_selector"))
                    )
                    and stage == "reused_ownership_validation"
                    and arm != candidate
                ):
                    ref_arm = "private_recovery" if arm == control else arm
                    directory = reference / f"seed_{seed}/{ref_arm}/fresh_validation"
                    before = json.loads((directory / "evaluation.json").read_text())
                    after = arms[arm]["rows"]
                    assert len(before) == len(after) == len(names)
                    for left, right in zip(before, after):
                        assert left["benchmark"] == right["benchmark"]
                        for key in ("after", "trace", "counts"):
                            assert left[key] == right[key], (seed, arm, key)
                        name = right["benchmark"]
                        np.testing.assert_array_equal(
                            np.load(directory / "positions" / f"{name}.npy"),
                            np.load(args.out / f"seed_{seed}/{arm}/{stage}/positions/{name}.npy"),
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
            **gate,
            stage=stage,
            reference=reference,
            candidate=values,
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
