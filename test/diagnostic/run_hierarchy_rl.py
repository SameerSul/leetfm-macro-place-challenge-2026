"""Fine-tune a held-out hierarchy transformer through exact-reward placement episodes."""

import os

# Fixed native workspace setup precedes CUDA initialization in this diagnostic process.
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from placer.learning.hierarchy_data import ROOT
from hierarchy_rl import PlacementEpisode, PlacementPolicy, reinforce_update, rollout
from utils import constants as const


def configure_training():
    torch.set_num_threads(1)
    torch.manual_seed(const.HIER_RL_SEED)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")


def configure_scoring():
    from placer.routing import apply as routing

    # The existing CPU path avoids nondeterministic CUDA cumsum in this private process.
    routing._USE_GPU = False


def validate_split(checkpoint, train, held_out):
    if (
        checkpoint.get("schema") != 1
        or checkpoint.get("width") != const.HIER_GNN_WIDTH
        or not isinstance(checkpoint.get("train"), list)
        or not isinstance(checkpoint.get("models"), dict)
    ):
        raise ValueError("unsupported warm-start checkpoint")
    if (
        not train
        or not held_out
        or len(set(train)) != len(train)
        or len(set(held_out)) != len(held_out)
    ):
        raise ValueError("unique nonempty training and held-out designs are required")
    if set(held_out) & (set(train) | set(checkpoint["train"])):
        raise ValueError("held-out designs must be absent from pretraining and RL fine-tuning")
    expected = dict(
        heads=const.HIER_TRANSFORMER_HEADS,
        exact_hops=const.HIER_TRANSFORMER_EXACT_HOPS,
        hop_buckets=const.HIER_TRANSFORMER_HOP_BUCKETS,
        pair_limit=const.HIER_TRANSFORMER_PAIR_LIMIT,
        geometry_bias_inputs=["dx", "dy", "abs_dx", "abs_dy", "log_edge_weight"],
    )
    if checkpoint.get("transformer") != expected or "transformer" not in checkpoint["models"]:
        raise ValueError("the checkpoint must match the corrected transformer architecture")


def restore_training(policy, optimizer, resume, checkpoint, train, held_out, warm_sha):
    training = dict(
        baselines={name: 0.0 for name in train},
        completed={name: 0 for name in train},
        next_seed=const.HIER_RL_SEED,
        optimizer_restored=False,
        legacy=False,
    )
    if resume is None:
        return training
    if (
        resume.get("schema") not in (1, 2)
        or not isinstance(resume.get("policy"), dict)
        or not isinstance(resume.get("train"), list)
        or not resume["train"]
        or len(set(resume["train"])) != len(resume["train"])
        or resume.get("pretrain") != checkpoint["train"]
        or resume.get("transformer") != checkpoint["transformer"]
    ):
        raise ValueError("incompatible RL continuation checkpoint")
    if set(held_out) & (set(resume["train"]) | set(resume["pretrain"])):
        raise ValueError("held-out designs must be absent from all prior RL training")
    settings = resume.get("settings", {})
    if settings.get("HIER_RL_SEED") != const.HIER_RL_SEED:
        raise ValueError("continuation must preserve the original seed sequence")
    if resume["schema"] == 1:
        # Legacy policies saved weights after complete rounds, without Adam or reward baselines.
        rounds = settings.get("HIER_RL_EPISODES")
        if type(rounds) is not int or rounds < 1:
            raise ValueError("legacy RL checkpoint needs its completed episode count")
        completed = {name: rounds for name in resume["train"]}
        baselines = {name: 0.0 for name in resume["train"]}
        next_seed = const.HIER_RL_SEED + sum(completed.values())
        training["legacy"] = True
    else:
        if resume.get("warm_start_sha256") != warm_sha:
            raise ValueError("continuation must use the original supervised checkpoint")
        if settings.get("HIER_RL_REWARD_SCALE") != const.HIER_RL_REWARD_SCALE:
            raise ValueError("saved reward baselines require the same reward scale")
        state = resume.get("training_state", {})
        completed, baselines = state.get("completed", {}), state.get("baselines", {})
        next_seed = state.get("next_seed")
        if (
            set(completed) != set(resume["train"])
            or set(baselines) != set(completed)
            or any(type(v) is not int or v < 0 for v in completed.values())
            or not all(np.isfinite(v) for v in baselines.values())
            or type(next_seed) is not int
            or next_seed != const.HIER_RL_SEED + sum(completed.values())
        ):
            raise ValueError("invalid saved RL counters or reward baselines")
        optimizer.load_state_dict(state["optimizer"])
        for group in optimizer.param_groups:
            group["lr"] = const.HIER_RL_LEARNING_RATE
        training["optimizer_restored"] = True
    policy.load_state_dict(resume["policy"], strict=True)
    if not all(torch.isfinite(value).all() for value in policy.state_dict().values()):
        raise ValueError("nonfinite continuation weights")
    training["completed"].update(completed)
    training["baselines"].update(baselines)
    training["next_seed"] = next_seed
    return training


def verify_result(environment, history, directory, model):
    from replay_cluster_tiles import load
    from macro_place.objective import compute_proxy_cost
    from macro_place.utils import validate_placement

    benchmark, plc = load(environment.name)
    plc.soft_macro_pin_indices = set(plc.soft_macro_pin_indices)
    plc.hard_macro_pin_indices = set(plc.hard_macro_pin_indices)
    before = compute_proxy_cost(torch.from_numpy(environment.initial), benchmark, plc)
    positions = environment.best.copy()
    api = torch.from_numpy(positions).float()
    valid, issues = validate_placement(api, benchmark)
    if not valid or not environment.allowed(positions[: environment.n], positions[environment.n :]):
        raise ValueError(f"retained RL output fails legality or hierarchy: {issues}")
    np.testing.assert_array_equal(
        positions[environment.fixed], environment.initial[environment.fixed]
    )
    after = compute_proxy_cost(torch.from_numpy(positions), benchmark, plc)
    if before["overlap_count"] or after["overlap_count"]:
        raise ValueError("retained RL output has hard overlaps")
    if abs(float(before["proxy_cost"]) - environment.initial_score) > 1e-6:
        raise ValueError("scalar baseline disagrees with the training scorer")
    if abs(float(after["proxy_cost"]) - environment.best_score) > 1e-6:
        raise ValueError("scalar winner disagrees with the training scorer")
    if float(after["proxy_cost"]) >= float(before["proxy_cost"]) - 1e-6:
        positions, after = environment.initial.copy(), before
    directory.mkdir(exist_ok=True)
    np.save(directory / f"{environment.name}.npy", positions.astype(np.float32))
    return dict(
        benchmark=environment.name,
        model=model,
        before=float(before["proxy_cost"]),
        after=float(after["proxy_cost"]),
        gain=float(before["proxy_cost"] - after["proxy_cost"]),
        valid=True,
        contract_passed=True,
        scalar_verified=True,
        overlaps=0,
        decisions=len(history),
        counts=dict(environment.counts),
        trace=[dict(action=t.action, reward=t.reward, **t.details) for t in history],
    )


def run(inputs, checkpoint_path, out, train, held_out, device, resume_path=None):
    configure_training()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    validate_split(checkpoint, train, held_out)
    configure_scoring()
    if (
        const.HIER_RL_EPISODES < 1
        or not 0 <= const.HIER_RL_BASELINE_RATE <= 1
        or const.HIER_RL_REWARD_SCALE <= 0
        or const.HIER_RL_LEARNING_RATE <= 0
        or const.HIER_RL_ENTROPY_WEIGHT < 0
        or const.HIER_RL_GRAD_NORM <= 0
    ):
        raise ValueError("invalid RL episode count or baseline update rate")
    available = {p.name.removesuffix("_final.pkl") for p in inputs.glob("*_final.pkl")}
    if not set(train + held_out) <= available:
        raise ValueError("missing placement captures for the requested designs")
    state = checkpoint["models"]["transformer"]
    policy = PlacementPolicy(state, checkpoint["node_features"]).to(device)
    frozen = PlacementPolicy(state, checkpoint["node_features"]).to(device)
    stop_logit = checkpoint.get("stop_logit", const.HIER_RL_STOP_LOGIT)
    if np.shape(stop_logit) != () or not np.isfinite(float(stop_logit)):
        raise ValueError("warm-start stop logit must be a finite scalar")
    with torch.no_grad():
        policy.stop_logit.fill_(float(stop_logit))
        frozen.stop_logit.fill_(float(stop_logit))
    optimizer = torch.optim.Adam(policy.parameters(), lr=const.HIER_RL_LEARNING_RATE)
    warm_sha = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    resume = torch.load(resume_path, map_location="cpu", weights_only=True) if resume_path else None
    training = restore_training(policy, optimizer, resume, checkpoint, train, held_out, warm_sha)
    if resume is not None:
        assert all(
            torch.equal(value.detach().cpu(), resume["policy"][key])
            for key, value in policy.state_dict().items()
        )
    settings = {name: getattr(const, name) for name in dir(const) if name.startswith("HIER_RL_")}
    source = {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (
            Path(__file__),
            Path(__file__).with_name("hierarchy_rl.py"),
            ROOT / "src/placer/learning/hierarchy_transformer.py",
            ROOT / "src/placer/learning/hierarchy_data.py",
            ROOT / "src/utils/constants.py",
        )
    }
    report = dict(
        algorithm="episodic REINFORCE",
        advantage="retained episode gain minus prior-episode EMA",
        warm_start_sha256=warm_sha,
        resume=(
            dict(
                path=str(resume_path),
                sha256=hashlib.sha256(resume_path.read_bytes()).hexdigest(),
                schema=resume["schema"],
                prior_train=resume["train"],
                initial_policy_matches_resume=True,
                **training,
            )
            if resume is not None
            else None
        ),
        pretrain=checkpoint["train"],
        train=train,
        held_out=held_out,
        device=device,
        torch_version=torch.__version__,
        deterministic_algorithms=True,
        scoring_device="cpu",
        settings=settings,
        source_sha256=source,
        training=[],
        results=[],
        capture_sha256={
            name: {
                suffix: hashlib.sha256((inputs / f"{name}{suffix}").read_bytes()).hexdigest()
                for suffix in ("_final.pkl", ".npy")
            }
            for name in train + held_out
        },
    )
    (out / "run_manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    experience = out / "experience"
    experience.mkdir()
    baselines, completed = dict(training["baselines"]), dict(training["completed"])
    next_seed = training["next_seed"]
    training_environments = {name: PlacementEpisode(inputs, name) for name in train}
    observed = set()
    initial = {
        hashlib.sha256(env.initial.astype(np.float32).tobytes()).hexdigest()
        for env in training_environments.values()
    }
    for _ in range(const.HIER_RL_EPISODES):
        for name in train:
            episode, seed = completed[name], next_seed
            env = training_environments[name]
            history = rollout(env, policy, np.random.default_rng(seed), explore=True)
            old_baseline = baselines[name]
            loss = reinforce_update(policy, optimizer, history, old_baseline)
            total = sum(t.reward for t in history)
            baselines[name] += const.HIER_RL_BASELINE_RATE * (total - baselines[name])
            completed[name] += 1
            next_seed += 1
            observed.update(t.details["state_sha256"] for t in history)
            row = dict(
                benchmark=name,
                episode=episode,
                seed=seed,
                baseline=old_baseline,
                loss=loss,
                return_value=total,
                before=env.initial_score,
                best=env.best_score,
                decisions=len(history),
                counts=dict(env.counts),
            )
            report["training"].append(row)
            torch.save(
                dict(
                    schema=1,
                    benchmark=name,
                    episode=episode,
                    transitions=[
                        dict(
                            batch=asdict(t.batch),
                            legal=t.legal,
                            action=t.action,
                            reward=t.reward,
                            details=t.details,
                        )
                        for t in history
                    ],
                ),
                experience / f"{name}_{episode}.pt",
            )
            (out / "training.json").write_text(json.dumps(report["training"], indent=2) + "\n")
            torch.save(
                dict(
                    schema=2,
                    policy={k: v.detach().cpu().clone() for k, v in policy.state_dict().items()},
                    advantage=report["advantage"],
                    pretrain=checkpoint["train"],
                    train=sorted(completed),
                    held_out=held_out,
                    transformer=checkpoint["transformer"],
                    settings=settings,
                    source_sha256=source,
                    warm_start_sha256=warm_sha,
                    training_state=dict(
                        optimizer=optimizer.state_dict(),
                        baselines=dict(baselines),
                        completed=dict(completed),
                        next_seed=next_seed,
                    ),
                ),
                out / "policy.tmp",
            )
            (out / "policy.tmp").replace(out / "policy.pt")
            print("TRAINED " + json.dumps(row), flush=True)
    report["observed_training_states"] = len(observed)
    report["novel_training_states"] = len(observed - initial)
    learned = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}
    report["training_state"] = dict(
        baselines=dict(baselines), completed=dict(completed), next_seed=next_seed
    )
    for index, name in enumerate(held_out):
        env = PlacementEpisode(inputs, name)
        for label, actor in (
            ("frozen_transformer", frozen),
            ("rl_transformer", policy),
            ("heuristic", None),
        ):
            history = rollout(
                env, actor, np.random.default_rng(const.HIER_RL_SEED + index), explore=False
            )
            row = verify_result(env, history, out / label, label)
            report["results"].append(row)
            (out / "proxy_results.json").write_text(json.dumps(report["results"], indent=2) + "\n")
            print(
                "VERIFIED " + json.dumps({k: v for k, v in row.items() if k != "trace"}), flush=True
            )
    assert all(
        torch.equal(value.detach().cpu(), learned[key])
        for key, value in policy.state_dict().items()
    )
    report["held_out_weights_unchanged"] = True
    assert all(
        torch.equal(value.detach().cpu(), state[key])
        for key, value in frozen.model.state_dict().items()
    )
    assert float(frozen.stop_logit.detach()) == float(np.float32(stop_logit))
    report["frozen_weights_unchanged"] = True
    report["summary"] = {
        label: dict(
            designs=len(rows),
            before=float(np.mean([r["before"] for r in rows])),
            after=float(np.mean([r["after"] for r in rows])),
            improved=sum(r["gain"] > 1e-6 for r in rows),
            valid=sum(r["valid"] and r["contract_passed"] and r["scalar_verified"] for r in rows),
        )
        for label in ("frozen_transformer", "rl_transformer", "heuristic")
        if (rows := [r for r in report["results"] if r["model"] == label])
    }
    (out / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print("RL_RESULT " + json.dumps(report["summary"]), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--resume", type=Path, help="continue a saved RL policy")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train", nargs="+", required=True)
    parser.add_argument("--held-out", nargs="+", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    run(args.inputs, args.checkpoint, args.out, args.train, args.held_out, args.device, args.resume)


if __name__ == "__main__":
    main()
