"""Serial, fixed-work training trials; a failed validation gate keeps the parent."""

import argparse
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path

from run_hierarchy_rl import configure_scoring, configure_training
from placer.learning.hierarchy_data import Candidate, HierarchyBatch, ROOT
from hierarchy_rl import PlacementEpisode
from placer.learning.hierarchy_transformer import HierarchyTransformer
from run_hierarchy_gnn import fit, metrics, verify_replay
from utils import constants as const
import numpy as np
import torch


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def state_sha(positions):
    return hashlib.sha256(positions.astype(np.float32).tobytes()).hexdigest()


def subset_candidates(batch, selected):
    """Keep every context macro while selecting a candidate catalog."""
    selected = torch.as_tensor(selected, dtype=torch.long, device=batch.x.device)
    n = len(batch.candidate_group)
    if (
        selected.ndim != 1
        or len(torch.unique(selected)) != len(selected)
        or torch.any((selected < 0) | (selected >= n))
    ):
        raise ValueError("distinct existing candidate indices are required")
    lookup = torch.full((n,), -1, dtype=torch.long, device=batch.x.device)
    lookup[selected] = torch.arange(len(selected), device=batch.x.device)
    moved = lookup[batch.move_candidate] >= 0
    return replace(
        batch,
        candidate_group=batch.candidate_group[selected],
        candidate_attr=batch.candidate_attr[selected],
        move_index=batch.move_index[moved],
        move_candidate=lookup[batch.move_candidate[moved]],
        move_attr=batch.move_attr[moved],
    )


def original_menu(sample, rng):
    """Match the unchanged half-heuristic, half-uniform proposal rule."""
    n = len(sample["gains"])
    k = min(const.HIER_RL_ACTIONS, n)
    preferred = np.argsort(sample["batch"]["candidate_attr"][:, 2].numpy(), kind="stable")[: k // 2]
    remaining = np.setdiff1d(np.arange(n), preferred)
    return np.sort(
        np.concatenate([preferred, rng.choice(remaining, k - len(preferred), replace=False)])
    )


def label_state(env, positions, seed, sample_id, required=None):
    from macro_place.utils import validate_placement

    valid, issues = validate_placement(torch.from_numpy(positions).float(), env.benchmark)
    if (
        not valid
        or not np.array_equal(positions[env.fixed], env.initial[env.fixed])
        or not env.allowed(positions[: env.n], positions[env.n :])
    ):
        raise ValueError(f"teacher input violates its saved contract: {issues}")
    env.positions = positions.copy()
    env.current_score = env.score(positions, "synchronization_scores")
    env.done = False
    observation = env.observe(np.random.default_rng(seed), required=required)
    gains = np.zeros(len(observation.candidates))
    eligible = observation.legal[:-1].clone()
    env.counts.setdefault("teacher_scores", 0)
    env.counts.setdefault("teacher_restores", 0)
    try:
        for i in np.flatnonzero(eligible.numpy()):
            trial = positions.copy()
            candidate = observation.candidates[int(i)]
            trial[candidate.indices] = candidate.targets
            gains[i] = env.current_score - env.score(trial, "teacher_scores")
    finally:
        restored = env.score(positions, "teacher_restores")
        if abs(restored - env.current_score) > 1e-9:
            raise ValueError("teacher transaction did not restore its scoring state")
    return dict(
        schema=1,
        benchmark=env.name,
        sample_id=sample_id,
        batch=asdict(observation.batch),
        gains=torch.from_numpy(gains),
        eligible=eligible,
        baseline=env.current_score,
        state_sha256=state_sha(positions),
        candidates=[
            dict(indices=c.indices.tolist(), targets=c.targets.tolist(), kind=c.kind)
            for c in observation.candidates
        ],
    )


def collect_teacher(inputs, experience, samples, train, out):
    """Query exact moves on old policy visits; do not relabel validation designs."""
    teacher, control, rows = [], [], []
    by_name = {s["benchmark"]: s for s in samples}
    for name in train:
        env = PlacementEpisode(inputs, name)
        env.reset()
        initial_sha = state_sha(env.initial)
        seen = {initial_sha}
        count = 0
        for path in sorted(experience.glob(f"{name}_*.pt")):
            saved = torch.load(path, map_location="cpu", weights_only=True)
            if saved["benchmark"] != name:
                raise ValueError("experience filename and benchmark disagree")
            positions = env.initial.copy()
            for transition in saved["transitions"]:
                digest = state_sha(positions)
                if digest != transition["details"]["state_sha256"]:
                    raise ValueError("experience state cannot be reconstructed exactly")
                if digest not in seen and count < const.HIER_RL_TRIAL_STATES:
                    sample_id = f"{name}/extra_{count}"
                    payload = label_state(env, positions, count, sample_id)
                    payload["experience_sha256"] = sha(path)
                    teacher.append(payload)
                    original = by_name[name]
                    selected = original_menu(original, np.random.default_rng(count))
                    baseline = dict(
                        schema=1,
                        benchmark=name,
                        sample_id=sample_id,
                        batch=asdict(
                            subset_candidates(HierarchyBatch(**original["batch"]), selected)
                        ),
                        gains=original["gains"][selected],
                        eligible=original["eligible"][selected],
                        baseline=original["baseline"],
                        state_sha256=initial_sha,
                    )
                    control.append(baseline)
                    for label, sample in (("teacher", payload), ("control", baseline)):
                        directory = out / label
                        directory.mkdir(exist_ok=True)
                        torch.save(sample, directory / f"{name}_{count}.pt")
                    rows.append(
                        dict(
                            benchmark=name,
                            sample_id=sample_id,
                            state_sha256=digest,
                            candidates=len(payload["gains"]),
                            eligible=int(payload["eligible"].sum()),
                            improving=int((payload["gains"] > 1e-6).sum()),
                            best_gain=max([0.0, *payload["gains"].tolist()]),
                        )
                    )
                    print("TEACHER " + json.dumps(rows[-1]), flush=True)
                    seen.add(digest)
                    count += 1
                indices = transition["details"]["indices"]
                if indices:
                    positions[np.asarray(indices)] = transition["details"]["targets"]
            if count == const.HIER_RL_TRIAL_STATES:
                break
        if count != const.HIER_RL_TRIAL_STATES:
            raise ValueError(f"{name}: not enough distinct policy visits")
        (out / f"{name}_counts.json").write_text(json.dumps(env.counts, indent=2) + "\n")
    (out / "teacher_states.json").write_text(json.dumps(rows, indent=2) + "\n")
    return teacher, control


def collect_curriculum(inputs, experience, samples, train, out):
    """Mix legal recovery starts of varying difficulty with the original states."""
    teacher, control, rows = [], [], []
    by_name = {s["benchmark"]: s for s in samples}
    for name in train:
        env = PlacementEpisode(inputs, name)
        env.reset()
        perturbed, seen = [], set()
        for seed in range(const.HIER_RL_TRIAL_STATES):
            initial = label_state(env, env.initial, seed, f"{name}/query_{seed}")
            directory = out / "queries"
            directory.mkdir(exist_ok=True)
            torch.save(initial, directory / f"{name}_{seed}.pt")
            negative = (initial["gains"].numpy() < -1e-5) & initial["eligible"].numpy()
            for i in np.flatnonzero(negative):
                candidate = initial["candidates"][int(i)]
                positions = env.initial.copy()
                indices = np.asarray(candidate["indices"])
                positions[indices] = candidate["targets"]
                digest = state_sha(positions)
                if digest in seen:
                    continue
                seen.add(digest)
                recovery = Candidate(indices, env.initial[indices].copy(), candidate["kind"], 0.0)
                perturbed.append((-float(initial["gains"][i]), positions, recovery))
        remaining = sorted(perturbed, key=lambda item: item[0])
        for count in range(const.HIER_RL_TRIAL_STATES):
            index = round(
                count * max(0, len(remaining) - 1) / max(1, const.HIER_RL_TRIAL_STATES - 1)
            )
            while remaining:
                damage, positions, recovery = remaining.pop(min(index, len(remaining) - 1))
                sample_id = f"{name}/extra_{count}"
                try:
                    payload = label_state(env, positions, count, sample_id, recovery)
                except ValueError as error:
                    if "no recovery move" not in str(error):
                        raise
                    continue
                if not (payload["gains"][payload["eligible"]] > 1e-6).any():
                    raise ValueError("curriculum recovery has no improving exact label")
                break
            else:
                raise ValueError(f"{name}: not enough reversible legal perturbations")
            original = by_name[name]
            selected = original_menu(original, np.random.default_rng(count))
            baseline = dict(
                schema=1,
                benchmark=name,
                sample_id=sample_id,
                batch=asdict(subset_candidates(HierarchyBatch(**original["batch"]), selected)),
                gains=original["gains"][selected],
                eligible=original["eligible"][selected],
                baseline=original["baseline"],
                state_sha256=state_sha(env.initial),
            )
            teacher.append(payload)
            control.append(baseline)
            for label, sample in (("teacher", payload), ("control", baseline)):
                directory = out / label
                directory.mkdir(exist_ok=True)
                torch.save(sample, directory / f"{name}_{count}.pt")
            rows.append(
                dict(
                    benchmark=name,
                    sample_id=sample_id,
                    damage=damage,
                    state_sha256=payload["state_sha256"],
                    candidates=len(payload["gains"]),
                    eligible=int(payload["eligible"].sum()),
                    improving=int(((payload["gains"] > 1e-6) & payload["eligible"]).sum()),
                    best_gain=float(payload["gains"][payload["eligible"]].max()),
                )
            )
            print("CURRICULUM " + json.dumps(rows[-1]), flush=True)
        (out / f"{name}_counts.json").write_text(json.dumps(env.counts, indent=2) + "\n")
    (out / "teacher_states.json").write_text(json.dumps(rows, indent=2) + "\n")
    return teacher, control


def evaluate_checkpoint(path, samples, held_out, device):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if set(saved["train"]) & set(held_out):
        raise ValueError("checkpoint was fitted on a validation design")
    model = HierarchyTransformer(saved["node_features"]).to(device).eval()
    model.load_state_dict(saved["models"]["transformer"])
    rows = []
    with torch.inference_mode():
        for sample in samples:
            if sample["benchmark"] not in held_out:
                continue
            batch = HierarchyBatch(**sample["batch"]).to(device)
            scores = model(batch).cpu().numpy()
            if not np.isfinite(scores).all():
                raise ValueError("nonfinite validation scores")
            row = dict(
                benchmark=sample["benchmark"],
                model="transformer",
                fold=0,
                **metrics(
                    scores,
                    sample["gains"].numpy(),
                    sample["eligible"].numpy(),
                    const.HIER_GNN_EXACT_K,
                ),
            )
            row["proxy"] = float(sample["baseline"] - row["best_gain"])
            rows.append(row)
            model._layouts.clear()
    return dict(mean_proxy=float(np.mean([r["proxy"] for r in rows])), rows=rows)


def gate_results(baseline, controls, variants, minimum_gain):
    if len(controls) != len(variants) or not controls:
        raise ValueError("each variant needs a matched training control")
    if not np.isfinite([baseline, *controls, *variants, minimum_gain]).all() or minimum_gain < 0:
        raise ValueError("finite proxy values and a nonnegative gain threshold are required")
    improvements = [min(baseline, c) - v for c, v in zip(controls, variants)]
    return dict(
        keep=all(gain > minimum_gain for gain in improvements),
        gains_over_both_controls=improvements,
        minimum_gain=minimum_gain,
    )


def run(args):
    configure_training()
    configure_scoring()
    samples = [
        torch.load(p, map_location="cpu", weights_only=True)
        for p in sorted(args.labels.glob("*.pt"))
    ]
    warm = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if (
        not args.train
        or not args.held_out
        or set(args.train) & set(args.held_out)
        or set(warm["train"]) & set(args.held_out)
    ):
        raise ValueError("training and historical fitting must exclude all validation designs")
    if not set(args.train + args.held_out) <= {s["benchmark"] for s in samples}:
        raise ValueError("missing initial labels")
    args.out.mkdir(parents=True, exist_ok=False)
    manifest = dict(
        stage=args.stage,
        checkpoint=str(args.checkpoint),
        checkpoint_sha256=sha(args.checkpoint),
        training_names=warm["train"],
        teacher_names=args.train,
        validation=args.held_out,
        training_order_seeds=list(const.HIER_RL_TRIAL_SEEDS),
        epochs=const.HIER_RL_TRIAL_EPOCHS,
        states_per_teacher_design=const.HIER_RL_TRIAL_STATES,
        min_mean_proxy_gain=const.HIER_RL_TRIAL_MIN_GAIN,
        exact_k=const.HIER_GNN_EXACT_K,
        action_menu=const.HIER_RL_ACTIONS,
        source_sha256={
            str(p.relative_to(ROOT)): sha(p)
            for p in (
                Path(__file__),
                Path(__file__).with_name("run_hierarchy_gnn.py"),
                Path(__file__).with_name("hierarchy_rl.py"),
                ROOT / "src/placer/learning/hierarchy_data.py",
                ROOT / "src/placer/learning/hierarchy_transformer.py",
                ROOT / "src/utils/constants.py",
            )
        },
        label_sha256={p.name: sha(p) for p in sorted(args.labels.glob("*.pt"))},
    )
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    data = args.out / "data"
    data.mkdir()
    collector = collect_teacher if args.stage == "teacher" else collect_curriculum
    teacher, control = collector(args.inputs, args.experience, samples, args.train, data)
    const.HIER_GNN_EPOCHS = const.HIER_RL_TRIAL_EPOCHS
    if const.HIER_GNN_RANK_WEIGHT != 0:
        raise ValueError("this trial keeps the accepted binary-only objective")
    baseline = evaluate_checkpoint(args.checkpoint, samples, args.held_out, args.device)
    report = dict(baseline=baseline, arms={})
    (args.out / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    for seed in const.HIER_RL_TRIAL_SEEDS:
        for label, extra in (("control", control), ("teacher", teacher)):
            ordered = samples + extra
            order = np.random.default_rng(seed).permutation(len(ordered))
            directory = args.out / f"{label}_{seed}"
            directory.mkdir()
            configure_training()
            fitted = fit(
                [ordered[int(i)] for i in order],
                args.held_out,
                directory,
                args.device,
                warm_start=args.checkpoint,
            )
            evaluated = evaluate_checkpoint(
                directory / "models.pt", samples, args.held_out, args.device
            )
            evaluated["training_loss"] = fitted["training_loss"]["transformer"]
            report["arms"][f"{label}_{seed}"] = evaluated
            (args.out / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    report["gate"] = gate_results(
        baseline["mean_proxy"],
        [report["arms"][f"control_{s}"]["mean_proxy"] for s in const.HIER_RL_TRIAL_SEEDS],
        [report["arms"][f"teacher_{s}"]["mean_proxy"] for s in const.HIER_RL_TRIAL_SEEDS],
        const.HIER_RL_TRIAL_MIN_GAIN,
    )
    # Only a passing label-replay screen spends independent native validation work.
    if report["gate"]["keep"]:
        from placer.routing import apply as routing

        routing._USE_GPU = True
        torch.use_deterministic_algorithms(False)
        native = {}
        validation = [s for s in samples if s["benchmark"] in args.held_out]
        for seed in const.HIER_RL_TRIAL_SEEDS:
            for label in ("control", "teacher"):
                key = f"{label}_{seed}"
                native[key] = verify_replay(
                    args.inputs, args.out / key, validation, report["arms"][key]["rows"]
                )
                report["arms"][key]["mean_proxy"] = float(
                    np.mean([r["after"] for r in native[key]])
                )
        report["native_verified"] = native
        report["gate"] = gate_results(
            baseline["mean_proxy"],
            [report["arms"][f"control_{s}"]["mean_proxy"] for s in const.HIER_RL_TRIAL_SEEDS],
            [report["arms"][f"teacher_{s}"]["mean_proxy"] for s in const.HIER_RL_TRIAL_SEEDS],
            const.HIER_RL_TRIAL_MIN_GAIN,
        )
    report["decision"] = "keep" if report["gate"]["keep"] else "drop"
    if report["gate"]["keep"]:
        chosen = min(
            const.HIER_RL_TRIAL_SEEDS, key=lambda s: report["arms"][f"teacher_{s}"]["mean_proxy"]
        )
        report["retained_checkpoint"] = str(args.out / f"teacher_{chosen}/models.pt")
    else:
        report["retained_checkpoint"] = str(args.checkpoint)
    (args.out / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        "DECISION "
        + json.dumps(
            {k: v for k, v in report.items() if k not in ("arms", "baseline", "native_verified")}
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("teacher", "curriculum"), default="teacher")
    for name in ("inputs", "experience", "labels", "checkpoint", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--train", nargs="+", required=True)
    parser.add_argument("--held-out", nargs="+", required=True)
    parser.add_argument("--device", default=const.HIER_GNN_DEVICE, choices=("cpu", "cuda:0"))
    run(parser.parse_args())


if __name__ == "__main__":
    main()
