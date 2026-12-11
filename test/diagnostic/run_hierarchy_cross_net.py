"""Matched two-seed continuation with one sparse cross-net context layer."""

from run_hierarchy_rl import configure_scoring, configure_training

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from hierarchy_atomic import AtomicEpisode, load_atomic
from hierarchy_atomic_training import fit_feedback, restore_transition
from hierarchy_cross_net import CrossNetEpisode, CrossNetPolicy, load_cross_net, routing_observation
from placer.learning.hierarchy_data import ROOT
from run_hierarchy_atomic import (
    SMALL,
    TRAIN,
    VALIDATION,
    collect,
    environment,
    evaluate,
    install_fixture_loader,
    training_gate,
    write_json,
)
from run_hierarchy_generator import sha
from utils import constants as const


def replay_feedback(args, directory):
    """Rebuild recorded states and derive admission labels using the current gate."""
    result = []
    for path in sorted(directory.glob("*.pt")):
        name = path.stem
        env = environment(args, name)
        env.reset()
        saved = torch.load(path, weights_only=True, map_location="cpu")
        for row in saved["transitions"]:
            transition = restore_transition(row)
            if transition.details["benchmark"] != name:
                raise ValueError("feedback design identity changed")
            expected = transition.details.get("state_sha256")
            actual = hashlib.sha256(env.positions.astype(np.float32).tobytes()).hexdigest()
            if expected is not None and expected != actual:
                raise ValueError("feedback placement replay changed")
            canvas = np.array([env.benchmark.canvas_width, env.benchmark.canvas_height])
            torch.testing.assert_close(
                transition.observation.local.batch.x[:, :2],
                torch.tensor(env.positions / canvas, dtype=torch.float32),
                rtol=0,
                atol=0,
            )
            transition.observation.routing = routing_observation(
                env, transition.observation.local.batch.group.numpy()
            )
            before = transition.details.get("before", transition.details.get("baseline"))
            if before is None or not np.isfinite(before) or before <= 0:
                raise ValueError("recorded feedback needs a positive finite baseline")
            ownership = transition.queries.index[:, 4] != 0
            admitted = (
                transition.legal
                & (transition.gains > const.HIER_RL_TRIAL_MIN_GAIN)
                & (~ownership | (transition.gains >= const.HIER_RL_GLOBAL_TRANSFER_GAIN * before))
            )
            transition.details.update(
                source_transfer_gain=saved.get("transfer_gain"),
                label_transfer_gain=const.HIER_RL_GLOBAL_TRANSFER_GAIN,
                relabelled_admissions=int((admitted != transition.improved).sum()),
            )
            transition.improved = admitted
            result.append(transition)
            indices = transition.details.get("indices", [])
            if indices:
                env.positions[indices] = transition.details["targets"]
        print(f"REPLAY {directory.name}/{name}: {len(saved['transitions'])} states", flush=True)
    if not result:
        raise ValueError("recorded training feedback is empty")
    return result


def combine_ibm_sweep(validation, training):
    rows = validation["rows"] + training["rows"]
    lookup = {row["benchmark"]: row for row in rows}
    if len(lookup) != len(rows) or set(lookup) != set(TRAIN + VALIDATION):
        raise ValueError("the IBM sweep must cover each of the 17 designs exactly once")
    rows = [lookup[name] for name in sorted(lookup)]
    return dict(mean_proxy=float(np.mean([row["after"] for row in rows])), rows=rows)


def benchmark_encoding(policy, obs, device):
    policy.eval()

    def sync():
        if str(device).startswith("cuda"):
            torch.cuda.synchronize(device)

    with torch.no_grad():
        policy.encode(obs)
        sync()
        if str(device).startswith("cuda"):
            torch.cuda.reset_peak_memory_stats(device)
        tick = time.perf_counter()
        for _ in range(5):
            policy.encode(obs)
        sync()
        elapsed = (time.perf_counter() - tick) / 5
    return dict(
        synchronized_encode_s=elapsed,
        peak_torch_allocated_bytes=(
            torch.cuda.max_memory_allocated(device) if str(device).startswith("cuda") else None
        ),
        nodes=len(obs.local.batch.x),
        nets=len(obs.routing["net_attr"]),
        pins=len(obs.routing["macro"]),
    )


def run(args):
    configure_training()
    configure_scoring()
    if args.out.exists():
        raise ValueError("use a new experiment directory")
    fixture = json.loads((args.designs / "manifest.json").read_text())
    install_fixture_loader(fixture)
    names = TRAIN + fixture["training"]
    if set(names) & set(VALIDATION + fixture["test_family"]):
        raise ValueError("training and evaluation designs overlap")
    paths = {}
    for seed in const.HIER_RL_TRIAL_SEEDS:
        paths[seed] = args.parent / "online_feedback" / f"seed_{seed}" / "policy.pt"
        saved = torch.load(paths[seed], weights_only=True, map_location="cpu")
        if (
            saved.get("schema") != 6
            or sorted(saved["train"]) != sorted(names)
            or set(saved["encoder_train"]) & set(VALIDATION + fixture["test_family"])
        ):
            raise ValueError("the complete retained atomic parent and training split are required")
    sources = [
        ROOT / "test/diagnostic" / file
        for file in (
            "hierarchy_atomic.py",
            "hierarchy_atomic_training.py",
            "hierarchy_cross_net.py",
            "run_hierarchy_cross_net.py",
            "run_hierarchy_atomic.py",
            "hierarchy_generator.py",
            "hierarchy_global.py",
            "hierarchy_rl.py",
            "run_hierarchy_rl.py",
            "replay_cluster_tiles.py",
            "run_hierarchy_generator.py",
            "run_hierarchy_global.py",
        )
    ] + [ROOT / "src/utils/constants.py", ROOT / "test/verification/test_hierarchy_cross_net.py"]
    sources.extend([ROOT / "src/placer/learning/hierarchy_data.py",
                    ROOT / "src/placer/learning/hierarchy_transformer.py"])
    feedback_paths = sorted((args.parent / "feedback").glob("*.pt"))
    feedback_paths += sorted((args.parent / "fresh_feedback").glob("*.pt"))
    for seed in paths:
        feedback_paths += sorted(
            (args.parent / "online_feedback" / f"seed_{seed}" / "experience").glob("*.pt")
        )
    inputs = [
        (args.inputs if name in TRAIN + VALIDATION else args.designs / "captures")
        / f"{name}{suffix}"
        for name in names + VALIDATION + fixture["test_family"]
        for suffix in ("_final.pkl", ".npy")
    ]
    inputs += [args.designs / "manifest.json"]
    hashes = {str(p): sha(p) for p in [*sources, *feedback_paths, *inputs, *paths.values()]}
    args.out.mkdir(parents=True)
    for path in sources:
        target = args.out / "source_snapshot" / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    write_json(
        args.out / "manifest.json",
        dict(
            schema=7,
            sources_and_inputs_sha256=hashes,
            train=names,
            validation=VALIDATION,
            commercial_retest=fixture["test_family"],
            validation_and_commercial_are_reused=True,
            fresh_feedback_designs=names,
            fresh_feedback_seed_offset=const.HIER_RL_CROSS_FRESH_SEED,
            ibm_sweep=sorted(TRAIN + VALIDATION),
            ibm_sweep_includes_training_designs=True,
            selection_rule="both seeds must improve native validation mean >1e-6 over both frozen parent and matched continuation",
            settings={
                k: getattr(const, k)
                for k in dir(const)
                if k.startswith(("HIER_RL_", "HIER_TRANSFORMER_", "HIER_GNN_"))
            },
        ),
    )
    common = replay_feedback(args, args.parent / "feedback")
    common += replay_feedback(args, args.parent / "fresh_feedback")
    results = dict(seeds={}, commercial_retest={}, fresh_feedback={}, ibm_sweep={})
    generated_hashes = {}
    for seed in paths:
        saved = torch.load(paths[seed], weights_only=True, map_location="cpu")
        torch.manual_seed(seed)
        parent = load_atomic(saved, args.device)
        cross = CrossNetPolicy(saved).to(args.device)
        examples = common + replay_feedback(
            args, args.parent / "online_feedback" / f"seed_{seed}" / "experience"
        )
        if set(t.details["benchmark"] for t in examples) != set(names):
            raise ValueError("feedback does not match the declared training set")
        probe = next(t.observation for t in examples if t.details["benchmark"] == "fix_syn10_xl")
        with torch.no_grad():
            before, identity = parent.encode(probe), cross.encode(probe)
            for a, b in zip(before, identity):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
        encoding = dict(
            parent=benchmark_encoding(parent, probe, args.device),
            cross_net=benchmark_encoding(cross, probe, args.device),
        )
        fresh_dir = args.out / f"seed_{seed}" / "fresh_feedback"
        fresh = collect(
            args,
            parent,
            names,
            fresh_dir,
            seed=const.HIER_RL_CROSS_FRESH_SEED + seed,
            episode_type=CrossNetEpisode,
        )
        fresh_hashes = {
            str(p): sha(p) for p in [*sorted(fresh_dir.glob("*.pt")), fresh_dir / "collection.json"]
        }
        generated_hashes.update(fresh_hashes)
        examples += fresh
        results["fresh_feedback"][str(seed)] = dict(
            states=len(fresh),
            proposals=sum(len(t.gains) for t in fresh),
            positive=sum(int(t.improved.sum()) for t in fresh),
            relabelled_replay_admissions=sum(
                t.details["relabelled_admissions"]
                for t in examples
                if "relabelled_admissions" in t.details
            ),
            transfer_gain=const.HIER_RL_GLOBAL_TRANSFER_GAIN,
            sha256=fresh_hashes,
        )
        write_json(args.out / "results.json", results)
        frozen = evaluate(args, parent, VALIDATION, args.out / f"seed_{seed}" / "frozen")
        entry = dict(frozen=frozen, encoding=encoding, training_states=len(examples), arms={})
        for arm, policy in (("continuation", parent), ("cross_net", cross)):
            directory = args.out / f"seed_{seed}" / arm
            directory.mkdir(parents=True)
            torch.manual_seed(seed)
            update, optimizer = fit_feedback(
                policy,
                examples,
                seed=seed,
                updates=const.HIER_RL_GEN_EPOCHS * len(SMALL),
                frozen=False,
            )
            metadata = dict(
                saved,
                schema=7 if arm == "cross_net" else 6,
                policy=deepcopy(policy.state_dict()),
                optimizer=optimizer,
                parent_sha256=sha(paths[seed]),
                training_method="matched exact-feedback continuation, full policy, fresh Adam",
                fresh_feedback_sha256=fresh_hashes,
                settings={
                    k: getattr(const, k)
                    for k in dir(const)
                    if k.startswith(("HIER_RL_", "HIER_TRANSFORMER_", "HIER_GNN_"))
                },
            )
            torch.save(metadata, directory / "policy.pt")
            write_json(directory / "training.json", update)
            policy = (load_cross_net if arm == "cross_net" else load_atomic)(
                torch.load(directory / "policy.pt", weights_only=True, map_location="cpu"),
                args.device,
            )
            score = evaluate(
                args,
                policy,
                VALIDATION,
                directory / "validation",
                episode_type=CrossNetEpisode if arm == "cross_net" else AtomicEpisode,
            )
            entry["arms"][arm] = dict(
                **score,
                checkpoint=str(directory / "policy.pt"),
                checkpoint_sha256=sha(directory / "policy.pt"),
                accepted_updates=sum(r["accepted"] for r in update),
                max_accepted_drift=max((r["drift"] for r in update if r["accepted"]), default=0),
            )
        results["seeds"][str(seed)] = entry
        write_json(args.out / "results.json", results)
        del examples, fresh
    previous = [
        min(r["frozen"]["mean_proxy"], r["arms"]["continuation"]["mean_proxy"])
        for r in results["seeds"].values()
    ]
    values = [r["arms"]["cross_net"]["mean_proxy"] for r in results["seeds"].values()]
    results["gate"] = training_gate(previous, values)
    write_json(args.out / "selection.json", dict(gate=results["gate"], seeds=results["seeds"]))
    # Training-design sweep results do not participate in checkpoint selection.
    for seed in paths:
        results["ibm_sweep"][str(seed)] = {}
        for arm in ("frozen", "cross_net"):
            path = paths[seed] if arm == "frozen" else args.out / f"seed_{seed}" / arm / "policy.pt"
            policy = (load_cross_net if arm == "cross_net" else load_atomic)(
                torch.load(path, weights_only=True, map_location="cpu"), args.device
            )
            diagnostic = evaluate(
                args,
                policy,
                TRAIN,
                args.out / f"seed_{seed}" / arm / "ibm_training_sweep",
                episode_type=CrossNetEpisode if arm == "cross_net" else AtomicEpisode,
            )
            entry = results["seeds"][str(seed)]
            validation = entry["frozen"] if arm == "frozen" else entry["arms"][arm]
            results["ibm_sweep"][str(seed)][arm] = combine_ibm_sweep(validation, diagnostic)
            write_json(args.out / "results.json", results)
    write_json(args.out / "ibm_sweep.json", results["ibm_sweep"])
    # This commercial family has been observed before, and cannot serve as a new sealed test.
    for seed in paths:
        results["commercial_retest"][str(seed)] = {}
        for arm in ("frozen", "continuation", "cross_net"):
            path = paths[seed] if arm == "frozen" else args.out / f"seed_{seed}" / arm / "policy.pt"
            policy = (load_cross_net if arm == "cross_net" else load_atomic)(
                torch.load(path, weights_only=True, map_location="cpu"), args.device
            )
            results["commercial_retest"][str(seed)][arm] = evaluate(
                args,
                policy,
                fixture["test_family"],
                args.out / f"seed_{seed}" / arm / "commercial_retest",
                episode_type=CrossNetEpisode if arm == "cross_net" else AtomicEpisode,
            )
            write_json(args.out / "results.json", results)
    for path, digest in {**hashes, **generated_hashes}.items():
        if sha(Path(path)) != digest:
            raise ValueError("experiment source, parent, input or feedback changed")
    results["originals_unchanged"] = True
    write_json(args.out / "results.json", results)
    print("RESULT " + json.dumps(results["gate"]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--designs", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
