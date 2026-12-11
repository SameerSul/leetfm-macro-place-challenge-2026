"""Staged, two-seed offline checks of atomic graph-transformer training fixes."""

from run_hierarchy_rl import configure_scoring, configure_training, verify_result

import argparse
from copy import deepcopy
import json
from pathlib import Path
import pickle
import shutil
import time

import numpy as np
import torch

from hierarchy_atomic import AtomicEpisode, AtomicPolicy, atomic_rollout, load_atomic
from hierarchy_atomic_training import (
    fit_feedback,
    legacy_feedback,
    restore_transition,
    save_feedback,
)
from placer.learning.hierarchy_data import ROOT
from run_hierarchy_generator import sha
from run_hierarchy_global import audit_hierarchy
from utils import constants as const

TRAIN = [f"ibm{i:02d}" for i in (2, 3, 4, 7, 8, 9, 11, 12, 13, 15, 16, 17)]
SMALL = ["ibm02", "ibm04", "ibm07", "ibm09"]
VALIDATION = ["ibm01", "ibm06", "ibm10", "ibm14", "ibm18"]


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def install_fixture_loader(manifest):
    import replay_cluster_tiles
    from macro_place.loader import load_benchmark

    original = replay_cluster_tiles.load
    sources = manifest["sources"]

    def load(name):
        if name not in sources:
            return original(name)
        source = Path(sources[name])
        return load_benchmark(str(source / "netlist.pb.txt"), str(source / "initial.plc"))

    replay_cluster_tiles.load = load


def environment(args, name, *, episode_type=AtomicEpisode):
    inputs = args.inputs if name in TRAIN + VALIDATION else args.designs / "captures"
    return episode_type(inputs, name)


def evaluate(args, policy, names, directory, *, learned=True, episode_type=AtomicEpisode):
    directory.mkdir(parents=True)
    rows = []
    for i, name in enumerate(names):
        env = environment(args, name, episode_type=episode_type)
        tick = time.perf_counter()
        history = atomic_rollout(env, policy, np.random.default_rng(10000 + i), learned=learned)
        elapsed = time.perf_counter() - tick
        audit = audit_hierarchy(env)
        row = verify_result(env, history, directory / "positions", "atomic_transformer")
        row.update(audit, total_s=elapsed)
        with (directory / f"{name}_final.pkl").open("wb") as handle:
            pickle.dump(
                dict(
                    env.data,
                    hard=env.best[: env.n],
                    soft=env.best[env.n :],
                    hard_region=env.regions[: env.n],
                    region=env.regions[env.n :],
                ),
                handle,
            )
        rows.append(row)
        write_json(directory / "evaluation.json", rows)
        print(
            "EVALUATED "
            + json.dumps(
                dict(
                    stage=directory.parent.name + "/" + directory.name,
                    benchmark=name,
                    before=row["before"],
                    after=row["after"],
                    exact_scores=env.counts["candidate_scores"],
                    transfers=env.counts["transfer_accepts"],
                    total_s=elapsed,
                )
            ),
            flush=True,
        )
    return dict(mean_proxy=float(np.mean([r["after"] for r in rows])), rows=rows)


def collect(args, policy, names, directory, *, seed, reuse=None, episode_type=AtomicEpisode):
    directory.mkdir(parents=True)
    transitions, rows = [], []
    for i, name in enumerate(names):
        if reuse is not None and (reuse / f"{name}.pt").exists():
            saved = torch.load(reuse / f"{name}.pt", weights_only=True, map_location="cpu")
            history = [restore_transition(t) for t in saved["transitions"]]
            for t in history:
                if t.details.get("benchmark", name) != name:
                    raise ValueError("replayed feedback has the wrong design identity")
                t.details["benchmark"] = name
            transitions.extend(history)
            save_feedback(
                directory / f"{name}.pt", history, transfer_gain=saved.get("transfer_gain")
            )
            old_rows = json.loads((reuse / "collection.json").read_text())
            row = dict(next(r for r in old_rows if r["benchmark"] == name), reused_from=str(reuse))
            row["counts"] = dict(
                row["counts"],
                scan_proposals=sum(len(t.gains) for t in history),
                scan_legal=sum(int(t.legal.sum()) for t in history),
                transfer_proposals=sum(int(t.queries.index[:, 4].sum()) for t in history),
            )
            rows.append(row)
            write_json(directory / "collection.json", rows)
            print("REUSED " + name, flush=True)
            continue
        env = environment(args, name, episode_type=episode_type)
        history = atomic_rollout(env, policy, np.random.default_rng(seed * 1000 + i), explore=True)
        audit_hierarchy(env)
        transitions.extend(history)
        save_feedback(
            directory / f"{name}.pt", history, transfer_gain=const.HIER_RL_GLOBAL_TRANSFER_GAIN
        )
        row = dict(
            benchmark=name,
            states=len(history),
            proposals=sum(len(t.gains) for t in history),
            positive=sum(int(t.improved.sum()) for t in history),
            ownership_positive=sum(
                int((t.improved & (t.queries.index[:, 4] == 1)).sum()) for t in history
            ),
            before=env.initial_score,
            after=env.best_score,
            counts=env.counts,
        )
        rows.append(row)
        write_json(directory / "collection.json", rows)
        print("COLLECT " + json.dumps(row), flush=True)
    return transitions


def checkpoint(args, policy, directory, seed, train, update, optimizer, *, learned):
    torch.save(
        dict(
            schema=6,
            policy=policy.state_dict(),
            optimizer=optimizer,
            seed=seed,
            train=sorted(train),
            encoder_train=sorted(
                torch.load(args.checkpoint, weights_only=True, map_location="cpu")["train"]
            ),
            validation=VALIDATION,
            learned_selection=learned,
            parent_sha256=sha(args.checkpoint),
            settings={
                k: getattr(const, k)
                for k in dir(const)
                if k.startswith(("HIER_RL_", "HIER_TRANSFORMER_", "HIER_GNN_"))
            },
        ),
        directory / "policy.pt",
    )
    write_json(directory / "training.json", update)
    # The saved artifact must independently reproduce the evaluated policy.
    saved = torch.load(directory / "policy.pt", weights_only=True, map_location="cpu")
    return load_atomic(saved, args.device)


def training_gate(previous, values):
    if len(values) != len(const.HIER_RL_TRIAL_SEEDS) or not np.isfinite([*previous, *values]).all():
        raise ValueError("all finite two-seed comparisons are required")
    gains = [p - v for p, v in zip(previous, values)]
    return dict(keep=all(g > const.HIER_RL_TRIAL_MIN_GAIN for g in gains), paired_mean_gains=gains)


def run(args):
    configure_training()
    configure_scoring()
    if args.out.exists():
        raise ValueError("use a new experiment directory")
    fixture = json.loads((args.designs / "manifest.json").read_text())
    if set(TRAIN) & set(VALIDATION) or set(fixture["training"]) & set(fixture["test_family"]):
        raise ValueError("training and evaluation families overlap")
    install_fixture_loader(fixture)
    args.out.mkdir(parents=True)
    parent = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    if set(parent["train"]) & set(VALIDATION):
        raise ValueError("the encoder has seen the validation fold")
    sources = [
        ROOT / path
        for path in (
            "test/diagnostic/hierarchy_atomic.py",
            "test/diagnostic/hierarchy_atomic_training.py",
            "test/diagnostic/run_hierarchy_atomic.py",
            "test/diagnostic/capture_hierarchy_training_designs.py",
            "test/diagnostic/hierarchy_generator.py",
            "test/diagnostic/hierarchy_global.py",
            "src/placer/learning/hierarchy_data.py",
            "src/placer/learning/hierarchy_transformer.py",
            "test/diagnostic/hierarchy_rl.py",
            "test/diagnostic/run_hierarchy_rl.py",
            "test/diagnostic/replay_cluster_tiles.py",
            "src/utils/constants.py",
        )
    ]
    inputs = [
        args.inputs / f"{name}{suffix}"
        for name in TRAIN + VALIDATION
        for suffix in ("_final.pkl", ".npy")
    ]
    inputs += [
        args.designs / "captures" / f"{name}{suffix}"
        for name in fixture["training"] + fixture["test_family"]
        for suffix in ("_final.pkl", ".npy")
    ]
    labels = [args.labels / f"{name}.pt" for name in TRAIN]
    hashes = {str(path): sha(path) for path in [*sources, *inputs, *labels, args.checkpoint]}
    resumed = None
    if args.resume_from is not None:
        resumed = json.loads((args.resume_from / "results.json").read_text())
        if (
            (args.resume_from / "selection.json").exists()
            or set(resumed["stages"]) != {"positive_imitation", "dense_counterfactual"}
            or any(s["gate"]["keep"] for s in resumed["stages"].values())
        ):
            raise ValueError(
                "resume is limited to dropped warm stages before expanded-data fitting"
            )
        old_manifest = json.loads((args.resume_from / "manifest.json").read_text())
        source_paths = set(map(str, sources))
        for path, digest in old_manifest["sources_and_inputs_sha256"].items():
            if path not in source_paths and sha(Path(path)) != digest:
                raise ValueError("resumed inputs, labels or parent changed")
        inherited = [args.resume_from / "manifest.json", args.resume_from / "results.json"]
        inherited += list((args.resume_from / "feedback").glob("*.pt"))
        inherited += list((args.resume_from / "fresh_feedback").glob("*.pt"))
        hashes.update({str(path): sha(path) for path in inherited})
    write_json(
        args.out / "manifest.json",
        dict(
            schema=6,
            sources_and_inputs_sha256=hashes,
            train=TRAIN + fixture["training"],
            validation=VALIDATION,
            sealed_test=fixture["test_family"],
            selection_rule="each seed must lower native validation mean by >1e-6 against its retained parent",
            stages=[
                "positive_imitation",
                "dense_counterfactual",
                "expanded_designs",
                "online_feedback",
            ],
            validation_is_reused=True,
            inherited_failed_stages_from=str(args.resume_from) if resumed else None,
            settings={
                k: getattr(const, k)
                for k in dir(const)
                if k.startswith(("HIER_RL_", "HIER_TRANSFORMER_", "HIER_GNN_"))
            },
        ),
    )
    for path in sources:
        target = args.out / "source_snapshot" / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    data_dir = args.out / "feedback"
    data_dir.mkdir()
    legacy = {}
    for name in TRAIN:
        labels = torch.load(args.labels / f"{name}.pt", weights_only=True, map_location="cpu")
        if (
            sha(args.inputs / f"{name}_final.pkl") != labels["capture_sha256"]
            or sha(args.inputs / f"{name}.npy") != labels["final_placement_sha256"]
        ):
            raise ValueError("legacy labels and input snapshot differ")
        t = (
            restore_transition(
                torch.load(
                    args.resume_from / "feedback" / f"{name}.pt",
                    weights_only=True,
                    map_location="cpu",
                )["transitions"][0]
            )
            if resumed
            else legacy_feedback(environment(args, name), labels)
        )
        legacy[name] = t
        save_feedback(data_dir / f"{name}.pt", [t])
        print(
            f"LEGACY {name} proposals={len(t.gains)} positive={int(t.improved.sum())}", flush=True
        )
    torch.manual_seed(0)
    initial = AtomicPolicy(parent).to(args.device)
    if resumed:
        control = resumed["control"]
        for name in ("control", "positive_imitation", "dense_counterfactual"):
            shutil.copytree(args.resume_from / name, args.out / name)
    else:
        control = evaluate(args, initial, VALIDATION, args.out / "control", learned=False)
    retained = {seed: deepcopy(initial.state_dict()) for seed in const.HIER_RL_TRIAL_SEEDS}
    previous = [control["mean_proxy"]] * len(retained)
    selected_paths = {seed: None for seed in retained}
    selected_learned = {seed: False for seed in retained}
    result = dict(control=control, stages={}, selected={})
    if resumed:
        result.update(stages=resumed["stages"], inherited_failed_stages_from=str(args.resume_from))
    write_json(args.out / "results.json", result)
    expanded = None
    for stage in (
        "positive_imitation",
        "dense_counterfactual",
        "expanded_designs",
        "online_feedback",
    ):
        if stage in result["stages"]:
            continue
        if stage == "expanded_designs":
            probe = AtomicPolicy(parent).to(args.device)
            probe.load_state_dict(retained[0])
            fresh = collect(
                args,
                probe,
                fixture["training"],
                args.out / "fresh_feedback",
                seed=20261127,
                reuse=args.resume_from / "fresh_feedback" if resumed else None,
            )
            expanded = list(legacy.values()) + fresh
        values, states, paths = [], {}, {}
        stage_rows = {}
        for seed in const.HIER_RL_TRIAL_SEEDS:
            torch.manual_seed(seed)
            policy = AtomicPolicy(parent).to(args.device)
            policy.load_state_dict(retained[seed])
            directory = args.out / stage / f"seed_{seed}"
            directory.mkdir(parents=True)
            examples = [legacy[name] for name in SMALL] if expanded is None else expanded
            training_names = SMALL if expanded is None else TRAIN + fixture["training"]
            if stage == "online_feedback":
                visited = collect(
                    args, policy, training_names, directory / "experience", seed=seed + 101
                )
                examples = examples + visited
            updates, optimizer = fit_feedback(
                policy,
                examples,
                seed=seed,
                updates=const.HIER_RL_GEN_EPOCHS * len(SMALL),
                frozen=stage != "online_feedback",
                actor_only=stage == "positive_imitation",
            )
            policy = checkpoint(
                args,
                policy,
                directory,
                seed,
                training_names,
                updates,
                optimizer,
                learned=stage != "positive_imitation",
            )
            score = evaluate(
                args,
                policy,
                VALIDATION,
                directory / "validation",
                learned=stage != "positive_imitation",
            )
            values.append(score["mean_proxy"])
            states[seed] = deepcopy(policy.state_dict())
            paths[seed] = str(directory / "policy.pt")
            stage_rows[str(seed)] = dict(
                **score,
                accepted_updates=sum(r["accepted"] for r in updates),
                rejected_updates=sum(not r["accepted"] for r in updates),
                max_accepted_drift=max((r["drift"] for r in updates if r["accepted"]), default=0),
                training_states=len(examples),
                training_designs=len(training_names),
            )
        gate = training_gate(previous, values)
        result["stages"][stage] = dict(gate=gate, seeds=stage_rows)
        if gate["keep"]:
            retained, previous, selected_paths = states, values, paths
            selected_learned = {seed: stage != "positive_imitation" for seed in retained}
        write_json(args.out / "results.json", result)
        print("STAGE " + json.dumps(dict(stage=stage, values=values, **gate)), flush=True)
    # Freeze selection before opening the separate commercial test family.
    result["selected"] = {
        str(seed): dict(
            checkpoint=selected_paths[seed],
            validation_proxy=previous[i],
            learned_selection=selected_learned[seed],
        )
        for i, seed in enumerate(const.HIER_RL_TRIAL_SEEDS)
    }
    write_json(args.out / "selection.json", result["selected"])
    result["sealed_test"] = {}
    test_control = evaluate(
        args, initial, fixture["test_family"], args.out / "test_control", learned=False
    )
    result["sealed_test"]["control"] = test_control
    for seed in const.HIER_RL_TRIAL_SEEDS:
        policy = AtomicPolicy(parent).to(args.device)
        policy.load_state_dict(retained[seed])
        result["sealed_test"][str(seed)] = evaluate(
            args,
            policy,
            fixture["test_family"],
            args.out / f"test_seed_{seed}",
            learned=selected_learned[seed],
        )
    for path, digest in hashes.items():
        if sha(Path(path)) != digest:
            raise ValueError("experiment sources or original inputs changed")
    result["originals_unchanged"] = True
    write_json(args.out / "results.json", result)
    print(
        "RESULT " + json.dumps(dict(selected=result["selected"], originals_unchanged=True)),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--designs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--resume-from", type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
