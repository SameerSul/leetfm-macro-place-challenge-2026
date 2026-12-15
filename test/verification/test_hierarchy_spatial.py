"""Physical attention stays separate from connectivity and complete-move eligibility."""

from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from test_hierarchy_gnn import fixture
from hierarchy_spatial import explain
from placer.learning.spatial import (
    SpatialTransformer,
    neighborhoods,
    score,
    shared_nets,
    spatial_attention,
)
from train_hierarchy_spatial import architecture, fit, load_trial
from placer.learning.refinement import load_ranker
from run_hierarchy_spatial import compare
from run_hierarchy_spatial import subset_candidates
from placer.learning.hierarchy_transformer import HierarchyTransformer
from utils import constants as const


def graph_for(batch):
    return SimpleNamespace(
        macros={i: SimpleNamespace(name=f"node{i}") for i in range(len(batch.x))},
        module_to_placement={i: i for i in range(len(batch.x))},
        wl_cache=dict(ref_idx=[0, 0, 1, 2, 99, 3], pin_to_net=[4, 4, 4, 4, 4, 5]),
    )


def test_rectangles_match_exhaustive_reference_including_swaps(monkeypatch):
    monkeypatch.setattr(const, "HIER_SPATIAL_NEIGHBORS", 3)
    batch = fixture()[-1]
    batch.x[2, 2:4] = torch.tensor([0.7, 0.5])
    canvas = np.array([80.0, 10.0])
    ids = neighborhoods(batch, canvas)
    x = batch.x.double().numpy()
    assert batch.move_candidate.bincount().max() > 1
    for r, macro in enumerate(batch.move_index):
        moved = batch.move_index[batch.move_candidate == batch.move_candidate[r]]
        for side, pos in enumerate((x[macro, :2], batch.move_attr[r, 2:4].double().numpy())):
            gap = np.abs(x[:, :2] - pos) - (x[:, 2:4] + x[macro, 2:4]) / 2
            distance = np.linalg.norm(np.maximum(gap, 0) * canvas, axis=1)
            distance[moved.numpy()] = np.inf
            expected = np.argsort(distance, kind="stable")[:3]
            np.testing.assert_array_equal(ids[r, side].numpy(), expected)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_spatial_influence_and_masking(device):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.manual_seed(13)
    model = HierarchyTransformer().to(device).eval()
    batch = subset_candidates(fixture()[-1], [0]).to(device)
    prior = asdict(batch)
    h = model.encode(batch)
    ids = neighborhoods(batch, [20, 20])
    assert (ids == -1).any()
    change, weights = spatial_attention(model, batch, h, ids)
    assert not weights[ids < 0].any()
    assert torch.all((weights.sum(2) > 0) & (weights.sum(2) < 1))
    torch.testing.assert_close(score(model, batch, h, 0), model(batch))
    report = explain(model, batch, h, ids, graph_for(batch), [20, 20])
    rows = {row["index"]: row for row in report["neighbors"]}
    assert rows[2]["shares_net_with"] == [0]
    assert not rows[3]["shares_net_with"] and not rows[3]["same_partition"]
    assert rows[3]["source_gap_um"] == pytest.approx(np.hypot(11, 9))
    assert abs(rows[3]["logit_delta"]) > 1e-7
    masked = ids.clone()
    masked[masked == 3] = -1
    without = spatial_attention(model, batch, h, masked)[0]
    expected = score(model, batch, h, change) - score(model, batch, h, without)
    assert rows[3]["logit_delta"] == pytest.approx(expected.item())
    for key, value in prior.items():
        torch.testing.assert_close(value, getattr(batch, key), atol=0, rtol=0)


def test_single_unconnected_neighbor_can_affect_destination(monkeypatch):
    monkeypatch.setattr(const, "HIER_SPATIAL_NEIGHBORS", 1)
    torch.manual_seed(13)
    model = HierarchyTransformer()
    batch = subset_candidates(fixture()[-1], [0])
    ids = torch.full((1, 2, 1), 3)
    h = model.encode(batch)
    change, weights = spatial_attention(model, batch, h, ids)
    assert not torch.equal(weights[:, 0], weights[:, 1])
    assert not torch.equal(score(model, batch, h, change), model(batch))


def test_no_neighbors_or_identical_endpoints_preserve_parent():
    model = HierarchyTransformer()
    batch = fixture()[-1]
    batch.move_attr[:, :2] = 0
    batch.move_attr[:, 2:4] = batch.x[batch.move_index, :2]
    batch.move_attr[:, 4] = batch.x[batch.move_index, 8]
    h = model.encode(batch)
    ids = neighborhoods(batch, [20, 20])
    for keys in (ids, torch.full_like(ids, -1)):
        change, weights = spatial_attention(model, batch, h, keys)
        assert torch.isfinite(weights).all()
        assert not change.any()
        torch.testing.assert_close(score(model, batch, h, change), model(batch))


def test_compare_keeps_eligible_quota_and_explains_complete_swap():
    batch = fixture()[-1]
    swap = int(batch.move_candidate.bincount().argmax())
    sample = dict(
        batch=asdict(batch),
        benchmark="fixture",
        gains=torch.zeros(len(batch.candidate_group)),
        eligible=torch.arange(len(batch.candidate_group)) % 2 == 0,
    )
    model = HierarchyTransformer()
    ranked, report = compare(model, sample, [20, 20], graph_for(batch), swap)
    assert not model._layouts
    assert report["moved"] == [0, 5, 6]
    assert set(report["moved"]).isdisjoint(r["index"] for r in report["neighbors"])
    for row in ranked:
        assert len(row["selected"]) == min(const.HIER_TRANSFORMER_EXACT_K, sample["eligible"].sum())
        assert sample["eligible"][row["selected"]].all()


def test_production_ranker_releases_layout_and_preserves_order():
    from placer.learning.spatial import rank_candidates

    batch = fixture()[-1]
    graph = graph_for(batch)
    model, _, _ = load_ranker()
    scores = rank_candidates(model, batch, [20, 20], graph)
    assert not model._layouts
    assert scores.shape == (len(batch.candidate_group),) and np.isfinite(scores).all()
    np.testing.assert_array_equal(scores, rank_candidates(model, batch, [20, 20], graph))


def test_invalid_geometry_rejected():
    batch = fixture()[-1]
    with pytest.raises(ValueError):
        neighborhoods(batch, [0, 20])
    batch.move_index[0] = -1
    with pytest.raises(ValueError):
        neighborhoods(batch, [20, 20])


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_spatial_scratch_initialization_and_gradients(device, monkeypatch):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    batch = fixture()[-1].to(device)
    ids = neighborhoods(batch, [20, 20])
    shared = shared_nets(batch, ids, graph_for(batch))
    torch.manual_seed(0)
    control = HierarchyTransformer().to(device)
    torch.manual_seed(0)
    model = SpatialTransformer().to(device)
    for key, value in control.state_dict().items():
        torch.testing.assert_close(value, model.state_dict()[key], rtol=0, atol=0)
    baseline = control(batch).detach()
    torch.testing.assert_close(model(batch, ids, shared), baseline, rtol=0, atol=0)
    eligible = torch.ones_like(baseline, dtype=torch.bool)
    targets = (torch.arange(len(baseline), device=device) % 2).float()
    monkeypatch.setattr(const, "HIER_GNN_EPOCHS", 3)
    losses = fit(
        model,
        {"a": (batch, ids, shared, eligible, targets)},
        ["a"],
        targets.new_tensor(1.0),
        "fixture",
    )
    assert len(losses) == 3 and np.isfinite(losses).all()
    for layer in (model.input, model.blocks[0].qkv, model.head[-1], model.output, model.geometry):
        assert torch.isfinite(layer.weight.grad).all() and layer.weight.grad.abs().sum() > 0
    for grad in model.qkv.weight.grad.chunk(3):
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0
    assert (model.geometry.weight.grad.abs().sum(0) > 0).all()
    h = model.encode(batch)
    change, weights = spatial_attention(model, batch, h, torch.full_like(ids, -1), shared)
    assert not change.any() and not weights.any()
    with pytest.raises(ValueError):
        model(batch, ids, shared.float())


def test_shared_flags_and_no_refill_for_complete_moves():
    batch = fixture()[-1]
    graph = graph_for(batch)
    ids = neighborhoods(batch, [20, 20])
    shared = shared_nets(batch, ids, graph)
    expected = (batch.move_index[:, None, None] <= 2) & (ids >= 0) & (ids <= 2)
    assert torch.equal(shared, expected)
    masked = ids.masked_fill(~shared, -1)
    assert torch.equal(masked[shared], ids[shared])
    assert (masked[~shared] == -1).all()
    swap = int(batch.move_candidate.bincount().argmax())
    # Neighbor 2 shares a net with 0 but neither of the other two moved members.
    rows = batch.move_candidate == swap
    assert shared[rows][ids[rows] == 2].sum().item() == 2
    model = SpatialTransformer()
    with torch.no_grad():
        model.output.weight.copy_(torch.eye(const.HIER_GNN_WIDTH))
    h = model.encode(batch)
    change, weights = spatial_attention(model, batch, h, masked, shared)
    assert not weights[~shared].any()
    assert not change[batch.move_index > 2].any()
    assert change[batch.move_index == 0].abs().sum() > 0


def test_trial_masked_rankings_and_signed_influence():
    torch.manual_seed(3)
    batch = fixture()[-1]
    graph = graph_for(batch)
    sample = dict(
        batch=asdict(batch),
        benchmark="fixture",
        gains=torch.zeros(len(batch.candidate_group)),
        eligible=torch.arange(len(batch.candidate_group)) % 2 == 0,
    )
    model = SpatialTransformer()
    with torch.no_grad():
        model.output.weight.copy_(torch.eye(const.HIER_GNN_WIDTH))
    trials = {"spatial_0": (HierarchyTransformer(), model)}
    rows, reports = compare(HierarchyTransformer(), sample, [20, 20], graph, 0, trials)
    assert [row["model"] for row in rows] == ["parent", "control_0", "spatial_0", "masked_0"]
    ids = neighborhoods(batch, [20, 20])
    flags = shared_nets(batch, ids, graph)
    full = model(batch, ids, flags).detach()
    masked = model(batch, ids.masked_fill(~flags, -1), flags).detach()
    report = reports["spatial_0"]
    assert report["unconnected_logit_delta"] == pytest.approx((full[0] - masked[0]).item())
    assert any(
        abs(n["logit_delta"]) > 1e-7 and not n["shares_net_with"] for n in report["neighbors"]
    )
    for scores, row, key in zip(
        (full, masked), rows[-2:], ("full_rank", "masked_rank"), strict=True
    ):
        order = torch.argsort(scores, descending=True, stable=True)
        admitted = order[sample["eligible"][order]].tolist()
        assert row["selected"] == admitted[:16]
        assert report[key] == admitted.index(0) + 1


def test_trained_block_uses_relative_fourier_features_and_shared_net_flag():
    batch = subset_candidates(fixture()[-1], [0])
    graph = graph_for(batch)
    ids = neighborhoods(batch, [20, 20])
    shared = shared_nets(batch, ids, graph)
    model = SpatialTransformer()
    with torch.no_grad():
        model.qkv.weight.zero_()
        model.qkv.bias.zero_()
        model.geometry.weight.zero_()
        model.geometry.bias.zero_()
        model.geometry.weight[0, 7] = 1
        model.geometry.weight[1, 8] = 1
    _, weights = spatial_attention(model, batch, model.encode(batch), ids, shared)
    dx = (
        batch.x[ids.clamp_min(0), 0]
        - torch.stack([batch.x[batch.move_index, 0], batch.move_attr[:, 2]], dim=1)[..., None]
    )
    for head, bias in enumerate((shared.float(), torch.cos(2 * torch.pi * dx))):
        unnormalized = bias.exp() * (ids >= 0)
        expected = unnormalized / (1 + unnormalized.sum(-1, keepdim=True))
        torch.testing.assert_close(weights[..., head], expected)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_offline_checkpoint_roundtrip_and_exclusions(device, tmp_path):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    model = SpatialTransformer().to(device)
    path = tmp_path / "model.pt"
    saved = dict(
        schema="spatial-trial-v1",
        architecture=architecture(),
        arm="spatial",
        seed=0,
        train=["a"],
        weights=model.state_dict(),
    )
    torch.save(saved, path)
    loaded = load_trial(path, ["a"], "spatial")
    assert not loaded.training
    for key, tensor in model.state_dict().items():
        torch.testing.assert_close(tensor.cpu(), loaded.state_dict()[key], rtol=0, atol=0)
    with pytest.raises(ValueError):
        load_trial(path, ["a"], "control")
    torch.save(dict(saved, train=["ibm01"]), path)
    with pytest.raises(ValueError):
        load_trial(path, ["ibm01"], "spatial")
    torch.save(dict(saved, architecture=dict(architecture(), neighbors=99)), path)
    with pytest.raises(ValueError):
        load_trial(path, ["a"], "spatial")
