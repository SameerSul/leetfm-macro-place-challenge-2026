"""Generate independent small-floor training draws and freeze untouched synthetic splits."""

from run_hierarchy_rl import configure_scoring, configure_training

import argparse
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path

from capture_hierarchy_training_designs import capture_sources
from placer.learning.hierarchy_data import ROOT
from test.benchmarks import generate_benchmarks as generator


def configurations():
    """Vary small hard populations, obstacles, routing, aspect, ports and density."""
    families = [
        replace(
            generator.SUITE[2],
            n_hard=8,
            n_soft=48,
            n_nets=512,
            n_clusters=2,
            n_ports=8,
            hard_util=0.25,
            soft_util=0.30,
        ),
        replace(
            generator.SUITE[1],
            n_hard=16,
            n_soft=96,
            n_nets=1000,
            n_clusters=3,
            n_ports=16,
            n_fixed=2,
            hard_util=0.35,
            soft_util=0.30,
        ),
        replace(
            generator.SUITE[6],
            n_hard=16,
            n_soft=128,
            n_nets=1600,
            n_clusters=3,
            n_ports=24,
            hard_util=0.30,
            soft_util=0.35,
        ),
        replace(
            generator.SUITE[0],
            n_hard=40,
            n_soft=192,
            n_nets=2400,
            n_clusters=4,
            n_ports=32,
            hard_util=0.30,
            soft_util=0.35,
        ),
        replace(
            generator.SUITE[3],
            n_hard=64,
            n_soft=256,
            n_nets=4000,
            n_clusters=6,
            n_ports=32,
            n_fixed=4,
            hard_util=0.50,
            soft_util=0.25,
        ),
        replace(
            generator.SUITE[4],
            n_hard=32,
            n_soft=128,
            n_nets=1600,
            n_clusters=4,
            n_ports=16,
            hard_util=0.15,
            soft_util=0.20,
        ),
    ]
    result = []
    for role, count in (("training", 2), ("validation", 1), ("test", 1)):
        for family, cfg in enumerate(families):
            for draw in range(count):
                result.append(
                    (
                        role,
                        replace(
                            cfg,
                            name=f"repair_{role}_{family:02d}_{draw}",
                            rng_seed=2026112800 + len(result),
                        ),
                    )
                )
    if len({cfg.name for _, cfg in result}) != len(result) or len(
        {cfg.rng_seed for _, cfg in result}
    ) != len(result):
        raise ValueError("independent names and generator seeds are required")
    return result


def ownership_configurations():
    """Independent commercial-style draws, balanced between open and fixed-obstacle floors."""
    result = []
    for role, count in (("training", 4), ("validation", 2), ("test", 2)):
        for fixed in (0, 2):
            for draw in range(count):
                result.append(
                    (
                        role,
                        replace(
                            generator.SUITE[2],
                            name=f"owner_{role}_{fixed}_{draw}",
                            n_hard=32,
                            n_soft=256,
                            n_nets=3456,
                            n_clusters=16,
                            p_intra=0.95,
                            n_ports=8,
                            n_fixed=fixed,
                            hard_util=0.25,
                            soft_util=0.30,
                            rng_seed=2026112950 + len(result),
                        ),
                    )
                )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ownership", action="store_true", help="freeze ownership-learning draws")
    args = parser.parse_args()
    if args.out.exists():
        raise ValueError("use a new fixture directory")
    configure_training()
    configure_scoring()
    args.out.mkdir(parents=True)
    generator.OUT = args.out / "fixtures"
    generator.OUT.mkdir()
    configs = ownership_configurations() if args.ownership else configurations()
    if len({cfg.name for _, cfg in configs}) != len(configs) or len(
        {cfg.rng_seed for _, cfg in configs}
    ) != len(configs):
        raise ValueError("independent names and generator seeds are required")
    previous = (
        [
            ROOT / "ml_data/hierarchy_fix/20261127/designs/manifest.json",
            ROOT / "ml_data/hierarchy_repair/20261128/designs/manifest.json",
            ROOT / "ml_data/hierarchy_repair/20261128/transfer_designs/manifest.json",
        ]
        if args.ownership
        else []
    )
    old_hashes, old_names = set(), set()
    for path in previous:
        if path.exists():
            saved = json.loads(path.read_text())
            old_hashes.update(
                v for k, v in saved["input_sha256"].items() if k.endswith("netlist.pb.txt")
            )
            old_names.update(saved["sources"])
    if old_names & {cfg.name for _, cfg in configs}:
        raise ValueError("new names must not reuse previous training or evaluation designs")
    sources = [
        Path(__file__),
        Path(generator.__file__),
        Path(__file__).with_name("capture_hierarchy_training_designs.py"),
        Path(__file__).with_name("run_algorithm_comparison.py"),
    ]
    sources += list((ROOT / "src").rglob("*.py"))
    manifest = dict(
        training=[cfg.name for role, cfg in configs if role == "training"],
        validation=[cfg.name for role, cfg in configs if role == "validation"],
        test_family=[cfg.name for role, cfg in configs if role == "test"],
        purpose="Independent synthetic instances; same generator regimes, not new commercial families.",
        test_sealed_from_fitting_and_selection=True,
        scenario="ownership" if args.ownership else "mixed_small_floors",
        status="generating",
        learned_model_evaluations=0,
        previous_manifests_checked=[str(p) for p in previous if p.exists()],
        sources={},
        configs={cfg.name: asdict(cfg) for _, cfg in configs},
        source_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        input_sha256={},
    )
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for _, cfg in configs:
        generator.generate(cfg)
        source = (generator.OUT / "testcases" / cfg.name).resolve()
        manifest["sources"][cfg.name] = str(source)
        for suffix in ("netlist.pb.txt", "initial.plc"):
            p = source / suffix
            digest = hashlib.sha256(p.read_bytes()).hexdigest()
            if suffix == "netlist.pb.txt" and digest in manifest["input_sha256"].values():
                raise ValueError("duplicate physical netlists are not independent draws")
            if suffix == "netlist.pb.txt" and digest in old_hashes:
                raise ValueError("new netlist duplicates a previous design")
            manifest["input_sha256"][str(p)] = digest
    manifest["status"] = "generated_splits_frozen"
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    names = manifest["training"] + manifest["validation"]
    capture_sources(args.out, {name: manifest["sources"][name] for name in names})
    for path, digest in manifest["source_sha256"].items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
            raise ValueError(f"fixture producer source changed: {path}")
    manifest.update(status="baselines_captured", captured_names=names)
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("SEALED " + json.dumps(manifest["test_family"]), flush=True)


if __name__ == "__main__":
    main()
