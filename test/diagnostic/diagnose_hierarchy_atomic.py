"""Measure atomic proposal ranking on recorded training-only exact counterfactuals."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from hierarchy_atomic import choose_queries, load_atomic
from hierarchy_atomic_training import restore_transition
from run_hierarchy_rl import configure_training


def ranking_metrics(scores, gains, legal, improved, selected):
    scores, gains = np.asarray(scores), np.asarray(gains)
    legal, improved = np.asarray(legal), np.asarray(improved)
    if (
        scores.ndim != 1
        or not len(scores)
        or any(x.shape != scores.shape for x in (gains, legal, improved))
        or not np.isfinite(scores).all()
        or not np.isfinite(gains).all()
        or np.any(improved & (~legal | (gains <= 0)))
    ):
        raise ValueError("finite nonempty recorded counterfactuals are required")
    admitted = np.where(improved, gains, 0.0)
    order = np.argsort(-scores, kind="stable")
    result = dict(
        queries=len(scores),
        legal=int(legal.sum()),
        positive=int(improved.sum()),
        oracle_gain=float(admitted.max()),
        selected_gain=float(admitted[selected].max(initial=0)),
        selected_legal_fraction=float(legal[selected].mean()) if len(selected) else 0.0,
        top1_positive=float(improved[order[0]]),
        top1_legal=float(legal[order[0]]),
    )
    for count in (4, 16, 32):
        result[f"top{count}_gain"] = float(admitted[order[:count]].max())
    return result


def summarize(rows):
    """Weight designs equally; repeated observations are not independent floors."""
    metrics = (
        "selected_gain",
        "selected_legal_fraction",
        "top1_positive",
        "top1_legal",
        "top4_gain",
        "top16_gain",
        "top32_gain",
        "oracle_gain",
    )
    names = sorted({row["benchmark"] for row in rows})
    result = {}
    for arm in ("learned", "uniform"):
        by_design = {
            name: {
                key: float(np.mean([r[arm][key] for r in rows if r["benchmark"] == name]))
                for key in metrics
            }
            for name in names
        }
        result[arm] = dict(
            design_mean={
                key: float(np.mean([r[key] for r in by_design.values()])) for key in metrics
            },
            by_design=by_design,
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--feedback", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.out.exists():
        raise ValueError("use a new diagnostic output file")
    configure_training()
    saved = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    policy = load_atomic(saved, args.device).eval()
    training = set(saved["train"])
    files = sorted({p for directory in args.feedback for p in directory.glob("*.pt")})
    if not files:
        raise ValueError("recorded feedback is empty")
    hashes = {
        str(p): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [args.checkpoint, Path(__file__), *files]
    }
    rows = []
    with torch.no_grad():
        for path in files:
            feedback = torch.load(path, weights_only=True, map_location="cpu")
            for step, row in enumerate(feedback["transitions"]):
                t = restore_transition(row)
                name = t.details["benchmark"]
                if name not in training or name != path.stem:
                    raise ValueError("diagnosis must use declared training designs only")
                if not len(t.queries.index):
                    continue
                encoded = policy.encode(t.observation)
                priority = torch.cat(
                    [
                        policy(t.observation, t.queries.subset(slice(i, i + 8192)), encoded)[
                            "priority"
                        ].cpu()
                        for i in range(0, len(t.queries.index), 8192)
                    ]
                ).numpy()
                metrics = {}
                for arm in ("learned", "uniform"):
                    rng = np.random.default_rng(0)
                    selected = choose_queries(
                        t.observation, t.queries, priority, rng, set(), learned=arm == "learned"
                    )
                    scores = priority if arm == "learned" else rng.random(len(priority))
                    metrics[arm] = ranking_metrics(
                        scores, t.gains.numpy(), t.legal.numpy(), t.improved.numpy(), selected
                    )
                rows.append(dict(benchmark=name, feedback=str(path), step=step, **metrics))
            policy.clear_layout()
            print(f"DIAGNOSED {path}: {len(feedback['transitions'])} observations", flush=True)
    if not rows:
        raise ValueError("recorded feedback has no queries")
    result = dict(
        protocol="fixed recorded proposals; diagnostic ranking, not a native rollout",
        training_only=True,
        observations=len(rows),
        sources_sha256=hashes,
        **summarize(rows),
        rows=rows,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps({arm: result[arm]["design_mean"] for arm in ("learned", "uniform")}), flush=True
    )


if __name__ == "__main__":
    main()
