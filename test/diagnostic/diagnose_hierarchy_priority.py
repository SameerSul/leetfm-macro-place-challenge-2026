"""Test gain-head saturation on recorded training actions without fitting or native selection."""

from run_hierarchy_rl import configure_training

import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import torch
from torch.nn import functional as F

from diagnose_hierarchy_atomic import ranking_metrics, summarize
from hierarchy_atomic import choose_queries, load_atomic
from placer.learning.hierarchy_data import ROOT
from run_hierarchy_generator import sha
from run_hierarchy_repair import training_feedback
from utils import constants as const


def unsaturated_gain_priority(output):
    gain = output["gain"]
    # Below -20, log(softplus(x)) equals x at float32 precision; avoid log underflow.
    log_gain = torch.where(gain < -20, gain, F.softplus(gain.clamp_min(-20)).log())
    return output["improve"] + log_gain + F.logsigmoid(output["legal"])


def source_regret(gains, improved, source, selected):
    admitted = np.where(improved, gains, 0.0)
    oracle = float(admitted.max(initial=0))
    source_oracle = float(admitted[np.isin(source, source[selected])].max(initial=0))
    chosen = float(admitted[selected].max(initial=0))
    return dict(
        source_oracle_gain=source_oracle,
        source_regret=oracle - source_oracle,
        query_regret=source_oracle - chosen,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--feedback", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    snapshot = args.out.parent / (args.out.stem + "_source")
    if args.out.exists() or snapshot.exists():
        raise ValueError("use a new diagnostic output and source directory")
    configure_training()
    saved = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    examples, files = training_feedback(args.feedback, saved["train"])
    policy = load_atomic(saved, args.device).eval()
    sources = list((ROOT / "src").rglob("*.py")) + list((ROOT / "test/diagnostic").glob("*.py"))
    hashes = {str(p): sha(p) for p in [*sources, args.checkpoint, *files]}
    snapshot.mkdir(parents=True)
    for path in sources:
        target = snapshot / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    rows = []
    with torch.no_grad():
        for step, t in enumerate(examples):
            if not len(t.queries.index):
                continue
            encoded = policy.encode(t.observation)
            old, new, gain = [], [], []
            for start in range(0, len(t.queries.index), const.HIER_RL_FIX_QUERY_CHUNK):
                query = t.queries.subset(slice(start, start + const.HIER_RL_FIX_QUERY_CHUNK))
                output = policy(t.observation, query, encoded)
                old.append(output["priority"].cpu())
                new.append(unsaturated_gain_priority(output).cpu())
                gain.append(output["gain"].cpu())
            old, new, gain = (torch.cat(values).numpy() for values in (old, new, gain))
            metrics = {}
            for arm, values in (("legacy", old), ("unsaturated", new), ("uniform", old)):
                rng = np.random.default_rng(0)
                selected = choose_queries(
                    t.observation, t.queries, values, rng, set(), learned=arm != "uniform"
                )
                scores = rng.random(len(values)) if arm == "uniform" else values
                metrics[arm] = ranking_metrics(
                    scores, t.gains.numpy(), t.legal.numpy(), t.improved.numpy(), selected
                )
                metrics[arm].update(
                    source_regret(
                        t.gains.numpy(), t.improved.numpy(), t.queries.index[:, 0].numpy(), selected
                    )
                )
            rows.append(
                dict(
                    benchmark=t.details["benchmark"],
                    step=step,
                    predicted_gain_below_minus_two=float((gain < -2).mean()),
                    gain_prediction_min=float(gain.min()),
                    gain_prediction_max=float(gain.max()),
                    **metrics,
                )
            )
            if (step + 1) % 20 == 0:
                print(f"PRIORITY {step+1}/{len(examples)} training observations", flush=True)
    if not rows:
        raise ValueError("nonempty recorded training actions are required")
    summaries = {}
    for arm in ("legacy", "unsaturated"):
        paired = [
            dict(benchmark=row["benchmark"], learned=row[arm], uniform=row["uniform"])
            for row in rows
        ]
        stats = summarize(paired)
        summaries[arm] = stats["learned"]
        summaries["uniform"] = stats["uniform"]
    for arm in summaries:
        for key in ("source_oracle_gain", "source_regret", "query_regret"):
            for name, values in summaries[arm]["by_design"].items():
                values[key] = float(
                    np.mean([row[arm][key] for row in rows if row["benchmark"] == name])
                )
            summaries[arm]["design_mean"][key] = float(
                np.mean([values[key] for values in summaries[arm]["by_design"].values()])
            )
    for path, digest in hashes.items():
        if sha(Path(path)) != digest:
            raise ValueError(f"source or input changed: {path}")
    args.out.write_text(
        json.dumps(
            dict(
                protocol="fixed recorded proposed actions including their deterministic repair outcomes; one gain-term transform",
                training_only=True,
                observations=len(rows),
                weights_updated=False,
                evaluation_runs=0,
                transfer_gain=const.HIER_RL_GLOBAL_TRANSFER_GAIN,
                scope="Recorded-pool ranking is not native coordinate generation, placement quality or expected uniform return.",
                sources_and_inputs_sha256=hashes,
                source_snapshot=str(snapshot),
                summaries=summaries,
                rows=rows,
            ),
            indent=2,
        )
        + "\n"
    )
    print(
        "COMPLETE "
        + json.dumps(
            {arm: value["design_mean"]["selected_gain"] for arm, value in summaries.items()}
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
