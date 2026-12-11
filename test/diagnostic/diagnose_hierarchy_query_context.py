"""Frozen native ablation of candidate-conditioned incident-net centroid context."""

from run_hierarchy_rl import configure_scoring, configure_training

import argparse
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from hierarchy_atomic import load_atomic
from placer.learning.hierarchy_data import ROOT
from run_hierarchy_atomic import (
    VALIDATION,
    evaluate,
    install_fixture_loader,
    training_gate,
    write_json,
)
from run_hierarchy_generator import sha
from utils import constants as const


def centroid_release(obs, index, points):
    """Approximate squared-distance reduction using current incident-net summaries."""
    device = points.device
    source, partner = index[:, :2].to(device).T
    net = obs.net.to(device, dtype=torch.float64)
    centers = obs.centers.to(device)
    delta = points.double() - centers[source]
    distance = delta.square().sum(1)
    degree = net[:, 0].expm1()
    first = degree[source] * (2 * (net[source, 8:10] * delta).sum(1) - distance)
    other = partner.clamp_min(0)
    second = degree[other] * (-2 * (net[other, 8:10] * delta).sum(1) - distance)
    return first + torch.where(partner >= 0, second, torch.zeros_like(second))


def recorded_endpoints(transition):
    """Observed repair endpoints are oracle data; swaps always use partner centers."""
    query = transition.queries
    count = len(query.index)
    if (
        query.point is None
        or query.point.shape != (count, 2)
        or transition.applied.shape != (count, 2)
        or transition.legal.shape != (count,)
        or not torch.isfinite(query.point).all()
        or not torch.isfinite(transition.applied).all()
    ):
        raise ValueError("finite recorded query and applied endpoints are required")
    raw = query.point.double().clone()
    swap = query.index[:, 1] >= 0
    raw[swap] = transition.observation.centers[query.index[swap, 1]]
    applied = raw.clone()
    reloc = transition.legal & ~swap
    applied[reloc] = transition.applied[reloc].double()
    return raw, applied


class QueryContextPolicy(nn.Module):
    """Keep the parent decoder and change only refinement/selection priorities."""

    def __init__(self, parent, mode="parent"):
        super().__init__()
        if mode not in ("parent", "centroid", "combined"):
            raise ValueError("unknown query-context method")
        self.parent, self.mode = parent, mode

    @property
    def device(self):
        return self.parent.device

    def clear_layout(self):
        self.parent.clear_layout()

    @torch.no_grad()
    def encode(self, obs):
        return self.parent.encode(obs)

    @torch.no_grad()
    def forward(self, obs, queries, encoded=None):
        result = self.parent(obs, queries, encoded)
        if self.mode != "parent":
            release = centroid_release(obs, queries.index, result["point"])
            result["priority"] = (
                release if self.mode == "centroid" else result["priority"] + release
            )
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.out.exists():
        raise ValueError("use a new diagnostic directory")
    configure_training()
    configure_scoring()
    root = ROOT / "ml_data/hierarchy_repair/20261128"
    protocol_path = root / "query_context_native_protocol.json"
    protocol = json.loads(protocol_path.read_text())
    ownership_path = root / "ownership_designs/manifest.json"
    mixed_path = root / "validated_designs/manifest.json"
    ownership = json.loads(ownership_path.read_text())
    mixed = json.loads(mixed_path.read_text())
    stages = [
        ("reused_ownership_validation", ownership["validation"], root / "ownership_designs"),
        ("reused_synthetic_validation", mixed["validation"], root / "validated_designs"),
        ("reused_ibm_validation", VALIDATION, root / "ownership_designs"),
    ]
    if (
        ownership["validation"] != protocol["ownership_validation"]
        or mixed["validation"] != protocol["synthetic_validation"]
        or VALIDATION != protocol["ibm_validation"]
        or set(mixed["test_family"] + ownership["test_family"])
        != set(protocol["reserved_tests_sealed"])
        or const.HIER_RL_GLOBAL_TRANSFER_GAIN != 0.005
        or const.HIER_RL_FIX_PROPOSALS != 64
        or const.HIER_RL_FIX_EXPLORE != 32
        or const.HIER_RL_STEPS != 4
    ):
        raise ValueError("the frozen splits, native budgets and ownership gate are required")
    install_fixture_loader(dict(sources=dict(mixed["sources"], **ownership["sources"])))
    evaluation = protocol["reserved_tests_sealed"] + [n for _, names, _ in stages for n in names]
    checkpoints = {}
    inputs = [protocol_path, ownership_path, mixed_path]
    for seed in const.HIER_RL_TRIAL_SEEDS:
        parent = (
            ROOT
            / f"ml_data/hierarchy_fix/20261127/experiment_complete/online_feedback/seed_{seed}/policy.pt"
        )
        if sha(parent) != protocol["parents"].get(str(parent.relative_to(ROOT))):
            raise ValueError("only the original selected parents may generate proposals")
        saved = torch.load(parent, weights_only=True, map_location="cpu")
        if set(evaluation) & set(saved["train"] + saved["encoder_train"]):
            raise ValueError("all evaluation names must remain outside historical training")
        checkpoints[seed] = saved
        inputs.append(parent)
        for arm in ("frozen_parent", "uniform_selector"):
            directory = root / f"ownership_training_trial/seed_{seed}/{arm}/fresh_validation"
            inputs += [directory / "evaluation.json"]
            inputs += [directory / "positions" / f"{n}.npy" for n in ownership["validation"]]
    ibm = ROOT / "ml_data/hierarchy_gnn/20261126/baseline"
    for _, names, designs in stages:
        for name in names:
            directory = ibm if name in VALIDATION else designs / "captures"
            inputs += [directory / f"{name}{s}" for s in (".npy", "_final.pkl")]
            fixture = ownership if name in ownership["sources"] else mixed
            source = (
                ROOT / "external/MacroPlacement/Testcases/ICCAD04" / name
                if name in VALIDATION
                else Path(fixture["sources"][name])
            )
            for filename in ("netlist.pb.txt", "initial.plc"):
                path = source / filename
                if name not in VALIDATION and sha(path) != fixture["input_sha256"].get(str(path)):
                    raise ValueError(f"fixture differs from its frozen manifest: {path}")
                inputs.append(path)
    sources = list((ROOT / "src").rglob("*.py")) + list((ROOT / "test/diagnostic").glob("*.py"))
    hashes = {str(p): sha(p) for p in sources + inputs}
    args.out.mkdir(parents=True)
    for path in sources:
        target = args.out / "source_snapshot" / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    write_json(
        args.out / "manifest.json", dict(protocol=protocol, sources_and_inputs_sha256=hashes)
    )
    active = list(protocol["candidates"])
    results, gates, replays = {}, {}, []
    for stage, names, designs in stages:
        methods = ["parent", "parent_uniform"]
        for candidate in active:
            methods += [candidate, candidate + "_uniform"]
        stage_rows = {}
        for seed, saved in checkpoints.items():
            arms = {}
            for method in methods:
                mode = method.removesuffix("_uniform")
                policy = QueryContextPolicy(load_atomic(saved, args.device), mode)
                directory = args.out / f"seed_{seed}/{method}/{stage}"
                arms[method] = evaluate(
                    SimpleNamespace(inputs=ibm, designs=designs),
                    policy,
                    names,
                    directory,
                    learned=not method.endswith("_uniform"),
                )
                if stage == stages[0][0] and method in ("parent", "parent_uniform"):
                    old_arm = "frozen_parent" if method == "parent" else "uniform_selector"
                    reference = (
                        root / f"ownership_training_trial/seed_{seed}/{old_arm}/fresh_validation"
                    )
                    before = json.loads((reference / "evaluation.json").read_text())
                    after = arms[method]["rows"]
                    assert len(before) == len(after) == len(names)
                    for a, b in zip(before, after):
                        assert a["benchmark"] == b["benchmark"]
                        for key in ("after", "trace", "counts"):
                            assert a[key] == b[key], (seed, method, key)
                        name = b["benchmark"]
                        np.testing.assert_array_equal(
                            np.load(reference / "positions" / f"{name}.npy"),
                            np.load(directory / "positions" / f"{name}.npy"),
                        )
                    replays.append(dict(seed=seed, method=method, outputs=len(names), bitwise=True))
                del policy
            stage_rows[str(seed)] = arms
            results[stage] = stage_rows
            write_json(args.out / "results.json", results)
        passed = []
        gates[stage] = {}
        for candidate in active:
            reference = [
                min(
                    arms[k]["mean_proxy"]
                    for k in ("parent", "parent_uniform", candidate + "_uniform")
                )
                for arms in stage_rows.values()
            ]
            values = [arms[candidate]["mean_proxy"] for arms in stage_rows.values()]
            gate = training_gate(reference, values)
            gates[stage][candidate] = dict(gate, reference=reference, candidate=values)
            if gate["keep"]:
                passed.append(candidate)
        write_json(args.out / "gates.json", gates)
        active = passed
        if not active:
            break
    chosen = None
    if active:
        chosen = min(
            active,
            key=lambda method: np.mean(
                [
                    row["after"]
                    for seeds in results.values()
                    for arms in seeds.values()
                    for row in arms[method]["rows"]
                ]
            ),
        )
    write_json(
        args.out / "selection.json",
        dict(
            qualified=active,
            selected=chosen,
            weights_updated=False,
            reserved_test_model_runs=0,
            production_promoted=False,
            status="candidate_pending_reserved_test" if chosen else "dropped",
        ),
    )
    for path, digest in hashes.items():
        if sha(Path(path)) != digest:
            raise ValueError(f"source or input changed: {path}")
    write_json(
        args.out / "artifact_audit.json",
        dict(
            all_hashes_verified=True,
            sources=len(sources),
            inputs=len(set(inputs)),
            reference_replays=replays,
        ),
    )
    print("COMPLETE " + json.dumps(dict(selected=chosen, gates=gates)), flush=True)


if __name__ == "__main__":
    main()
