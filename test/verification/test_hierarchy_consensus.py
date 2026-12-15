"""Check cross-fitting, GPU fusion, masking boundaries and deterministic voting."""

import pytest
import torch

from test_hierarchy_gnn import fixture
from test_hierarchy_spatial import graph_for
from fit_consensus_folds import folds
from hierarchy_consensus import Consensus, Ensemble, features, prepare, stage, vote
from hierarchy_spatial import SpatialTransformer
from placer.learning.hierarchy_transformer import HierarchyTransformer
from run_hierarchy_consensus import decision, gpu_order
from train_hierarchy_consensus import load_gate


def test_disjoint_folds():
    names = [str(i) for i in range(12)]
    splits = folds(names)
    assert sorted(n for _, unseen in splits for n in unseen) == sorted(names)
    for fitting, unseen in splits:
        assert set(fitting).isdisjoint(unseen)
        assert len(fitting) == len(unseen) == 6
    for invalid in (names[:-1], names[:-1] + ["ibm10"], names[:-1] + ["1"]):
        with pytest.raises(ValueError):
            folds(invalid)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_batched_serial_cache_and_gate(device):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.manual_seed(3)
    batch = fixture()[-1]
    models = {f"spatial_{s}": (HierarchyTransformer(), SpatialTransformer()) for s in (0, 1)}
    for control, spatial in models.values():
        with torch.no_grad():
            spatial.output.weight.copy_(torch.eye(32))
        control.requires_grad_(False)
        spatial.requires_grad_(False)
    engine = Ensemble(models, device)
    prepared = stage(prepare(batch, [20, 20], graph_for(batch)), device)
    cached = [v.clone() for v in prepared[1:3]]
    scores = engine.predict(prepared)
    torch.testing.assert_close(scores, engine.predict(prepared, serial=True), atol=2e-6, rtol=1e-5)
    assert all(not model._layouts for model in engine.pair + [engine.third])
    for prior, current in zip(cached, prepared[1:3], strict=True):
        assert torch.equal(prior, current)
    x = features(prepared[0], scores)
    assert x.shape == (len(batch.candidate_group), 17)
    gate = Consensus().to(device)
    control = Consensus(False).to(device)
    for net in (control, gate):
        y, weights = net(x)
        torch.testing.assert_close(y, scores.mean(0))
        torch.testing.assert_close(weights.sum(-1), torch.ones_like(y))
        opt = torch.optim.Adam(net.parameters(), lr=0.003)
        for _ in range(3):
            opt.zero_grad()
            net(x)[0].mean().backward()
            opt.step()
    assert torch.all(control(x)[1] == control(x)[1][:1])
    assert not torch.allclose(gate(x)[1], gate(x)[1][:1].expand_as(weights))
    assert gate.gate[0].weight.grad.abs().sum() > 0


def test_stable_fusion_and_deduplication():
    batch = fixture()[-1]
    scores = torch.zeros(3, len(batch.candidate_group))
    scores[0, :4] = torch.tensor([5.0, 4.0, 3.0, 2.0])
    scores[1, :4] = torch.tensor([2.0, 3.0, 4.0, 5.0])
    logits, _ = vote(batch, scores, {})
    assert gpu_order(logits["rank"])[:4].tolist() == [0, 1, 2, 3]
    assert gpu_order(logits["interleave"])[:4].tolist() == [0, 3, 1, 2]
    assert gpu_order(logits["average"])[:4].tolist() == [0, 1, 2, 3]
    assert len(gpu_order(logits["interleave"]).unique()) == len(batch.candidate_group)


def test_selection_requires_both_seeds_and_equal_work_control():
    means = dict(
        parent=1.0,
        spatial_0=0.99,
        spatial_1=0.99,
        hierarchy=1.0,
        average=0.95,
        average_three=0.97,
        rank=0.96,
        interleave=0.97,
        learned_0=0.94,
        learned_1=0.93,
        constant_0=0.96,
        constant_1=0.94,
    )
    assert decision(means)["selected"] == "learned_1"
    assert decision(dict(means, constant_0=0.94))["selected"] == "average"
    assert decision(dict(means, learned_1=0.96))["selected"] == "average"


def test_gate_checkpoint_and_member_hashes(tmp_path):
    names = [str(i) for i in range(12)]
    path = tmp_path / "gate.pt"
    gate = Consensus()
    torch.save(
        dict(
            schema="consensus-v1",
            seed=0,
            contextual=True,
            train=names,
            members={"a": "hash"},
            weights=gate.state_dict(),
        ),
        path,
    )
    copy = load_gate(path, True, 0, names, {"a": "hash"}, "cpu")
    torch.testing.assert_close(copy.state_dict(), gate.state_dict())
    with pytest.raises(ValueError):
        load_gate(path, True, 0, names, {"a": "wrong"}, "cpu")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA pipeline")
def test_pipeline_preserves_order_and_propagates_failures(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    import benchmark_hierarchy_consensus as bench

    batch = fixture()[-1]
    args = (batch, [20, 20], graph_for(batch))
    models = {f"spatial_{i}": (HierarchyTransformer(), SpatialTransformer()) for i in range(2)}
    engine = Ensemble(models, "cuda")
    names = ["first", "second", "third"]
    monkeypatch.setattr(bench, "VALIDATION", names)
    monkeypatch.setattr(bench, "prepare_design", lambda name: prepare(*args))
    monkeypatch.setattr(bench, "score_design", lambda name, order: (name, order.tolist()))

    def reject(name, order):
        raise ValueError("invalid floor")

    with ThreadPoolExecutor(1) as prep, ThreadPoolExecutor(1) as scoring:
        for gate in (None, Consensus().cuda()):
            serial, _ = bench.pipeline(prep, scoring, engine, gate, False)
            parallel, _ = bench.pipeline(prep, scoring, engine, gate, True)
            assert serial == parallel
            assert [name for name, _ in parallel] == names
        monkeypatch.setattr(bench, "score_design", reject)
        with pytest.raises(ValueError, match="invalid floor"):
            bench.pipeline(prep, scoring, engine, None, True)


def test_rebuild_floor_checks_retained_coordinates():
    import numpy as np
    from replay_consensus_placement import incoming

    after = np.array([[1, 2], [3, 4], [5, 6]], dtype=np.float32)
    record = dict(
        retained_indices=[2, 0],
        retained_accepts=1,
        retained_before=[[1, 2], [5, 6]],
        retained_after=[[5, 6], [1, 2]],
    )
    np.testing.assert_array_equal(incoming(after, record), after[::-1])
    unchanged = incoming(after, dict(retained_indices=[], retained_accepts=0))
    np.testing.assert_array_equal(unchanged, after)
    assert not np.shares_memory(unchanged, after)
    with pytest.raises(ValueError):
        incoming(after, dict(record, retained_accepts=0))
    with pytest.raises(AssertionError):
        incoming(after, dict(record, retained_indices=[0, 2]))


@pytest.mark.parametrize("single", [None, 0, 1])
def test_live_average_is_scoped_even_after_failed_admission(monkeypatch, tmp_path, single):
    import hierarchy_consensus
    import run_hierarchy_spatial
    from run_consensus_placement import consensus
    from train_hierarchy_consensus import MEMBERS
    from placer.learning import refinement

    hierarchy, benchmark, *_, batch = fixture()
    hierarchy.location_graph = graph_for(batch)
    parent = HierarchyTransformer()
    originals = parent.forward, torch.random.get_rng_state()
    for name in MEMBERS:
        (tmp_path / f"{name}.pt").write_bytes(name.encode())
    (tmp_path / "manifest.json").write_text("{}")

    def load(path):
        return parent, "parent", ["train"]

    def transaction(hard, soft, benchmark, plc, hierarchy):
        model, digest, train = refinement._load_model(None)
        assert train == ["train"]
        if single is None:
            assert digest == lineage["manifest"]
        else:
            assert lineage["members"] == {f"spatial_{single}": digest}
        torch.testing.assert_close(model(batch), expected)
        raise ValueError("failed admission")

    def trials(*args):
        return {f"spatial_{i}": (HierarchyTransformer(), SpatialTransformer()) for i in (0, 1)}

    monkeypatch.setattr(refinement, "_load_model", load)
    monkeypatch.setattr(refinement, "final_transformer_relief", transaction)
    monkeypatch.setattr(run_hierarchy_spatial, "trial_models", trials)
    monkeypatch.setattr(
        hierarchy_consensus, "Ensemble", lambda models, device: Ensemble(models, "cpu")
    )
    monkeypatch.setattr(hierarchy_consensus, "stage", lambda prepared, device: prepared)
    with torch.random.fork_rng(devices=[]):
        engine = Ensemble(trials(), "cpu")
        logits = engine.predict(prepare(batch, [20, 20], hierarchy.location_graph), serial=True)
        expected = logits.mean(0) if single is None else logits[single]
    monkeypatch.setattr(SpatialTransformer, "to", lambda self, device: self)
    with pytest.raises(ValueError, match="failed admission"):
        with consensus(tmp_path, single) as lineage:
            refinement.final_transformer_relief(None, None, benchmark, None, hierarchy)
    assert refinement.final_transformer_relief is transaction and refinement._load_model is load
    assert parent.forward == originals[0] and torch.equal(
        originals[1], torch.random.get_rng_state()
    )


def test_single_ranker_matches_member_and_clears_layout(monkeypatch):
    import hierarchy_consensus
    from run_consensus_placement import average

    batch = fixture()[-1]
    graph = graph_for(batch)
    models = {f"spatial_{i}": (HierarchyTransformer(), SpatialTransformer()) for i in (0, 1)}
    ensemble = Ensemble(models, "cpu")
    expected = ensemble.predict(prepare(batch, [20, 20], graph), serial=True)
    monkeypatch.setattr(hierarchy_consensus, "stage", lambda prepared, device: prepared)
    with torch.no_grad():
        for model, logits in zip(ensemble.pair, expected[:2], strict=True):
            torch.testing.assert_close(average(model, batch, [20, 20], graph), logits)
            assert not model._layouts
