"""Structural and learning checks that do not need the external placement evaluator."""

from copy import deepcopy
import ast
import pickle
from dataclasses import asdict
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "test/diagnostic")]
from placer.learning.hierarchy_data import Candidate, HierarchyBatch, pack, propose
from placer.learning.hierarchy_transformer import HierarchyTransformer, _hop_distances, attention_buckets
import run_hierarchy_gnn as runner
from run_hierarchy_gnn import fit, gain_ranking_loss, metrics, read_snapshot, snapshot_positions
from utils import constants as const


def fixture():
    positions = np.array(
        [
            [2.0, 2.0],
            [4.0, 2.0],
            [12.0, 12.0],
            [14.0, 12.0],
            [2.0, 5.0],
            [3.0, 3.0],
            [4.0, 3.0],
            [8.0, 8.0],
            [18.0, 18.0],
        ]
    )
    neighbors = {i: {} for i in range(len(positions))}
    for i, j, weight in (
        (0, 1, 2.0),
        (0, 5, 1.0),
        (1, 6, 1.0),
        (2, 3, 3.0),
        (1, 2, 0.5),
        (1, 7, 1.0),
        (3, 7, 1.0),
    ):
        neighbors[i][j] = neighbors[j][i] = weight
    hierarchy = SimpleNamespace(
        labels=np.array([10, 10, 20, 20, 10]),
        subcluster_labels=np.array([100, 100, 200, 200, 100]),
        cluster_softs={10: np.array([5, 6])},
        subcluster_softs={100: np.array([5, 6])},
        bridge_softs={2: (10, 20)},
        subcluster_bridge_softs={},
        parent_bridge_softs={},
        cluster_confidence={10: 0.9, 20: 0.8},
        location_graph=SimpleNamespace(neighbors=lambda i: neighbors[i]),
    )
    benchmark = SimpleNamespace(
        canvas_width=20.0,
        canvas_height=20.0,
        num_hard_macros=5,
        macro_fixed=torch.tensor([False, False, False, False, True, False, False, False, False]),
        macro_sizes=torch.ones(9, 2),
    )
    regions = np.tile([0.5, 0.5, 19.5, 19.5], (9, 1))
    regions[[0, 1, 4, 5, 6]] = [0.5, 0.5, 7.5, 7.5]
    regions[[2, 3]] = [10.5, 10.5, 19.5, 19.5]
    field = np.ones((10, 10))
    field[3, 3] = field[9, 9] = 0
    units = {
        (10, 100): [np.array([0]), np.array([1]), np.array([5, 6])],
        (20, 200): [np.array([2]), np.array([3])],
    }
    candidates, regions = propose(hierarchy, benchmark, positions, regions, field, units)
    batch = pack(hierarchy, benchmark, positions, regions, field, candidates)
    return hierarchy, benchmark, positions, regions, field, candidates, batch


def component(batch, group):
    nodes = torch.nonzero(batch.group == group).flatten()
    candidates = torch.nonzero(batch.candidate_group == group).flatten()
    node_map = torch.full((len(batch.x),), -1, device=batch.x.device, dtype=torch.long)
    node_map[nodes] = torch.arange(len(nodes), device=batch.x.device)
    candidate_map = torch.full(
        (len(batch.candidate_group),), -1, device=batch.x.device, dtype=torch.long
    )
    candidate_map[candidates] = torch.arange(len(candidates), device=batch.x.device)
    edge_mask = batch.group[batch.edge_index[0]] == group
    move_mask = batch.candidate_group[batch.move_candidate] == group
    return (
        HierarchyBatch(
            batch.x[nodes],
            node_map[batch.edge_index[:, edge_mask]],
            batch.edge_weight[edge_mask],
            torch.zeros_like(nodes),
            torch.zeros_like(candidates),
            node_map[batch.move_index[move_mask]],
            candidate_map[batch.move_candidate[move_mask]],
            batch.move_attr[move_mask],
            batch.candidate_attr[candidates],
            1,
        ),
        nodes,
        candidates,
    )


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_disjoint_batch_matches_separate_predictions_and_gradients(device):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    torch.manual_seed(7)
    torch.set_num_threads(1)
    batch = fixture()[-1].to(device)
    model = HierarchyTransformer().to(device)
    separate = deepcopy(model)
    predicted = model(batch)
    predicted.square().sum().backward()
    for group in range(batch.num_groups):
        part, nodes, candidates = component(batch, group)
        torch.testing.assert_close(model.encode(batch)[nodes], separate.encode(part))
        actual = separate(part)
        torch.testing.assert_close(predicted[candidates], actual)
        actual.square().sum().backward()
    for whole, split in zip(model.parameters(), separate.parameters()):
        torch.testing.assert_close(whole.grad, split.grad, rtol=2e-4, atol=2e-5)


def test_margin_targets_rigid_bundles_and_frozen_context():
    _, _, positions, regions, _, candidates, batch = fixture()
    assert len(batch.x) == len(positions)
    src, dst = batch.edge_index
    assert torch.equal(batch.group[src], batch.group[dst])
    assert batch.group[7] != batch.group[8]  # No invented residual ownership.
    assert torch.all(batch.x[[1, 2, 7], 13] > 0)  # External net summaries survive the cut.
    assert {c.kind for c in candidates} == {"relocate", "swap"}
    for candidate in candidates:
        assert not set(candidate.indices) & {4, 7, 8}
        assert np.all(candidate.targets >= regions[candidate.indices, :2])
        assert np.all(candidate.targets <= regions[candidate.indices, 2:])
        if 5 in candidate.indices or 6 in candidate.indices:
            assert {5, 6} <= set(candidate.indices)
            a, b = [np.flatnonzero(candidate.indices == i)[0] for i in (5, 6)]
            np.testing.assert_allclose(
                candidate.targets[b] - candidate.targets[a], positions[6] - positions[5], atol=1e-6
            )
    assert any(
        c.kind == "relocate" and c.targets[:, 0].max() > 4
        for c in candidates
        if set(c.indices) <= {0, 1, 5, 6}
    )
    assert any(set(c.indices) == {0} and c.kind == "relocate" for c in candidates)


def test_shared_unit_policy_allows_single_unit_relocation_without_changing_tile_default():
    # Load the actual dependency-free helper without importing the absent evaluator.
    source = ROOT / "src/placer/local_search/cluster_tile_rearrange.py"
    function = next(
        node
        for node in ast.parse(source.read_bytes()).body
        if isinstance(node, ast.FunctionDef) and node.name == "_leaf_units"
    )
    namespace = {"np": np}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), namespace)
    units_for = namespace["_leaf_units"]
    hierarchy, benchmark, positions, regions, field, _, _ = fixture()
    bundle = SimpleNamespace(members=(0, 1), source="path")
    hierarchy.soft_bundles = hierarchy.active_soft_bundles = [bundle]
    hierarchy.soft_connectivity_bundles = hierarchy.soft_bundle_evidence = []
    hierarchy.soft_only_bundles = []
    hierarchy.subcluster_labels[4] = 102
    benchmark.macro_fixed[4] = False
    movable = ~benchmark.macro_fixed.numpy()
    assert (10, 102) not in units_for(hierarchy, movable, 5)
    units = units_for(hierarchy, movable, 5, min_units=1)
    assert [u.tolist() for u in units[10, 100]] == [[0], [1], [5, 6]]
    assert [u.tolist() for u in units[10, 102]] == [[4]]
    assert not {7, 8} & set(np.concatenate([u for rows in units.values() for u in rows]))
    candidates, _ = propose(hierarchy, benchmark, positions, regions, field, units)
    assert any(c.indices.tolist() == [4] and c.kind == "relocate" for c in candidates)
    movable[4] = False
    assert (10, 102) not in units_for(hierarchy, movable, 5, min_units=1)


def test_other_components_cannot_change_predictions_and_cross_group_moves_fail():
    hierarchy, benchmark, positions, regions, field, candidates, batch = fixture()
    torch.manual_seed(3)
    model = HierarchyTransformer()
    before = model(batch).detach()
    group = int(batch.group[0])
    changed = deepcopy(batch)
    changed.x[changed.group != group] += 100
    torch.testing.assert_close(
        before[batch.candidate_group == group], model(changed)[batch.candidate_group == group]
    )
    invalid = Candidate(np.array([0, 2]), positions[[2, 0]], "swap", 0.0)
    with pytest.raises(ValueError, match="one leaf/child"):
        pack(hierarchy, benchmark, positions, regions, field, [invalid])
    hierarchy.subcluster_labels[1] = 101
    invalid = Candidate(np.array([0, 1]), positions[[1, 0]], "swap", 0.0)
    with pytest.raises(ValueError, match="one leaf/child"):
        pack(hierarchy, benchmark, positions, regions, field, [invalid])
    assert candidates


def test_empty_edges_and_empty_candidates_remain_finite():
    hierarchy, benchmark, positions, regions, field, _, _ = fixture()
    hierarchy.location_graph.neighbors = lambda i: {}
    batch = pack(hierarchy, benchmark, positions, regions, field, [])
    assert HierarchyTransformer()(batch).shape == (0,)
    assert torch.isfinite(HierarchyTransformer().encode(batch)).all()


def test_quota_replay_skips_failed_gates_and_keeps_noop_for_losses():
    gains = np.array([99.0, -0.2, 0.1, 0.3])
    eligible = np.array([False, True, True, True])
    report = metrics(np.array([5.0, 4.0, 3.0, 2.0]), gains, eligible, 2)
    assert report["selected"] == [1, 2]
    assert report["best_gain"] == 0.1
    assert report["regret"] == pytest.approx(0.2)
    assert report["recall"] == 0.5
    assert metrics(np.ones(4), gains, eligible, 1)["best_gain"] == 0


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_training_uses_design_split_and_saves_only_transformer(tmp_path, monkeypatch, device):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    monkeypatch.setattr(const, "HIER_GNN_RANK_WEIGHT", 1.0)
    batch = fixture()[-1]
    torch.set_num_threads(1)
    gains = torch.where(
        batch.move_attr.new_tensor(
            [i % 2 == 0 for i in range(len(batch.candidate_group))], dtype=torch.bool
        ),
        0.01,
        -0.01,
    )
    samples = [
        dict(
            schema=1,
            benchmark=name,
            batch=asdict(batch),
            gains=gains,
            eligible=torch.ones(len(gains), dtype=torch.bool),
        )
        for name in ("train", "test")
    ]
    monkeypatch.setattr(const, "HIER_GNN_EPOCHS", 2)
    report = fit(samples, ["test"], tmp_path, device)
    assert report["train"] == ["train"]
    assert {row["model"] for row in report["results"]} == {"transformer"}
    checkpoint = torch.load(tmp_path / "models.pt", weights_only=True)
    assert set(checkpoint["models"]) == {"transformer"}
    assert report["loss"]["gain_rank_weight"] == const.HIER_GNN_RANK_WEIGHT
    assert checkpoint["loss"] == report["loss"]
    restored = HierarchyTransformer().to(device)
    restored.load_state_dict(checkpoint["models"]["transformer"])
    assert torch.isfinite(restored(batch.to(device))).all()
    with pytest.raises(ValueError, match="both be nonempty"):
        fit(samples, ["train", "test"], tmp_path, device)
    warm = tmp_path / "models.pt"
    checkpoint["stop_logit"] = torch.tensor(-1.7)
    checkpoint["models"]["retired_encoder"] = {}
    torch.save(checkpoint, warm)
    original = warm.read_bytes()
    continued = tmp_path / "continued"
    continued.mkdir()
    with monkeypatch.context() as patch:
        patch.setattr(torch.optim.Adam, "step", lambda self: None)
        fit(samples, ["test"], continued, device, warm_start=warm)
    saved = torch.load(continued / "models.pt", weights_only=True)
    assert set(saved["models"]) == {"transformer"}
    assert all(
        torch.equal(value, saved["models"]["transformer"][key])
        for key, value in checkpoint["models"]["transformer"].items()
    )
    assert torch.equal(saved["stop_logit"], checkpoint["stop_logit"])
    assert saved["warm_start"]["path"] == str(warm)
    assert warm.read_bytes() == original
    missing_transformer = deepcopy(checkpoint)
    del missing_transformer["models"]["transformer"]
    invalid = tmp_path / "missing_transformer.pt"
    torch.save(missing_transformer, invalid)
    with pytest.raises(ValueError, match="requires transformer weights"):
        fit(samples, ["test"], continued, device, warm_start=invalid)
    checkpoint["train"].append("test")
    invalid = tmp_path / "invalid.pt"
    torch.save(checkpoint, invalid)
    with pytest.raises(ValueError, match="exclude every held-out"):
        fit(samples, ["test"], continued, device, warm_start=invalid)


def test_gain_ranking_distinguishes_positive_gain_magnitudes():
    gains = torch.tensor([0.001, 0.00001, -0.001])
    scores = torch.zeros(3, requires_grad=True)
    loss = gain_ranking_loss(scores, gains)
    loss.backward()
    assert scores.grad[0] < scores.grad[1] and scores.grad[0] < scores.grad[2]
    correct = gain_ranking_loss(torch.tensor([2.0, 1.0, -1.0]), gains)
    reversed_positives = gain_ranking_loss(torch.tensor([1.0, 2.0, -1.0]), gains)
    assert correct < reversed_positives


def test_multiple_states_keep_design_holdouts_and_distinct_features(tmp_path, monkeypatch):
    batch = fixture()[-1]
    n = len(batch.candidate_group)
    gains = torch.where(torch.arange(n) % 2 == 0, 0.01, -0.01)
    samples = []
    for name, state, heat in (
        ("train", "start", 0.1),
        ("train", "visited", 0.7),
        ("test", "start", 0.4),
    ):
        copied = deepcopy(batch)
        copied.x[:, 8] = heat
        samples.append(
            dict(
                schema=1,
                benchmark=name,
                sample_id=f"{name}/{state}",
                batch=asdict(copied),
                gains=gains.clone(),
                eligible=torch.ones(n, dtype=torch.bool),
            )
        )
    seen = []
    forward = HierarchyTransformer.forward

    def record(model, value):
        if model.training:
            seen.append(float(value.x[0, 8]))
        return forward(model, value)

    monkeypatch.setattr(HierarchyTransformer, "forward", record)
    monkeypatch.setattr(const, "HIER_GNN_EPOCHS", 1)
    monkeypatch.setattr(const, "HIER_GNN_RANK_WEIGHT", 0.0)
    result = fit(samples, ["test"], tmp_path, "cpu")
    assert seen == pytest.approx([0.1, 0.7])
    assert result["train"] == ["train"]
    assert result["training_states"] == ["train/start", "train/visited"]
    assert {r["benchmark"] for r in result["results"]} == {"test"}
    checkpoint = torch.load(tmp_path / "models.pt", weights_only=True)
    assert set(checkpoint["models"]) == {"transformer"}
    assert checkpoint["train"] == ["train"]
    duplicate = deepcopy(samples)
    duplicate[1]["sample_id"] = duplicate[0]["sample_id"]
    with pytest.raises(ValueError, match="unique sample"):
        fit(duplicate, ["test"], tmp_path, "cpu")
    corrupt = deepcopy(samples)
    corrupt[0]["gains"][0] = float("nan")
    with pytest.raises(ValueError, match="finite matching"):
        fit(corrupt, ["test"], tmp_path, "cpu")


def test_gain_ranking_handles_equal_and_non_improving_labels():
    for gains in (torch.tensor([-1.0, 0.0, 1e-7]), torch.ones(3)):
        scores = torch.zeros(3, requires_grad=True)
        loss = gain_ranking_loss(scores, gains)
        loss.backward()
        assert loss == 0 and torch.count_nonzero(scores.grad) == 0
    with pytest.raises(ValueError, match="matching"):
        gain_ranking_loss(torch.zeros(2), torch.zeros(3))
    with pytest.raises(ValueError, match="finite"):
        gain_ranking_loss(torch.zeros(2), torch.tensor([0.0, float("nan")]))


def test_gain_ranking_learns_the_largest_gain():
    scores = torch.nn.Parameter(torch.zeros(4))
    gains = torch.tensor([0.00001, 0.001, -0.001, 0.0001])
    optimizer = torch.optim.Adam([scores], lr=0.1)
    for _ in range(30):
        optimizer.zero_grad(set_to_none=True)
        gain_ranking_loss(scores, gains).backward()
        optimizer.step()
    assert int(scores.argmax()) == 1
    assert scores[1] > scores[3] > scores[0] > scores[2]


def test_ranker_can_learn_margin_candidates():
    batch = fixture()[-1]
    torch.manual_seed(0)
    torch.set_num_threads(1)
    model = HierarchyTransformer()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    # A synthetic target checks learning mechanics, not placement quality.
    target = (batch.candidate_attr[:, 0] > 0).float()
    loss_fn = torch.nn.BCEWithLogitsLoss()
    initial = float(loss_fn(model(batch), target))
    for _ in range(40):
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model(batch), target)
        loss.backward()
        optimizer.step()
    assert float(loss_fn(model(batch), target)) < initial / 4


def test_final_snapshot_uses_returned_coordinates_and_preserves_capture(tmp_path):
    original = dict(hard=np.zeros((2, 2)), soft=np.zeros((1, 2)))
    path = tmp_path / "example_final.pkl"
    path.write_bytes(pickle.dumps(original))
    final = np.arange(6, dtype=np.float32).reshape(3, 2)
    np.save(tmp_path / "example.npy", final)
    loaded = read_snapshot(path, final=True)
    np.testing.assert_array_equal(loaded["hard"], final[:2])
    np.testing.assert_array_equal(loaded["soft"], final[2:])
    np.testing.assert_array_equal(read_snapshot(path)["hard"], original["hard"])
    np.save(tmp_path / "example.npy", np.zeros((4, 2)))
    with pytest.raises(ValueError, match="shape differs"):
        read_snapshot(path, final=True)


def test_canvas_validation_keeps_api_precision_without_changing_coordinates(monkeypatch):
    namespace = {"torch": torch, "np": np, "Benchmark": object, "Tuple": tuple, "List": list}
    for relative, name in (
        ("src/placer/plc/placement.py", "clamp_in_bounds"),
        ("macro_place/utils.py", "validate_placement"),
    ):
        source = ROOT / relative
        function = next(
            node
            for node in ast.parse(source.read_bytes()).body
            if isinstance(node, ast.FunctionDef) and node.name == name
        )
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), namespace)
    monkeypatch.setitem(
        sys.modules,
        "placer.plc.placement",
        SimpleNamespace(clamp_in_bounds=namespace["clamp_in_bounds"]),
    )
    benchmark = SimpleNamespace(
        num_macros=1,
        num_hard_macros=1,
        canvas_width=1.0,
        canvas_height=1.0,
        macro_sizes=torch.tensor([[0.3, 0.2]], dtype=torch.float32),
        macro_fixed=torch.tensor([False]),
        get_movable_mask=lambda: torch.tensor([True]),
    )
    data = dict(hard=np.array([[0.85, 0.5]]), soft=np.empty((0, 2)))
    api, geometry = snapshot_positions(data, benchmark)
    assert api.dtype == torch.float32 and geometry.dtype == np.float64
    np.testing.assert_array_equal(api.double().numpy(), geometry)
    assert namespace["validate_placement"](api, benchmark)[0]
    assert not namespace["validate_placement"](torch.from_numpy(geometry), benchmark)[0]


@pytest.mark.parametrize("reuse_labels", [False, True])
def test_full_replay_holds_out_each_design_once(tmp_path, monkeypatch, reuse_labels):
    names = ["a", "b", "c", "d"]
    held_out_calls = []

    def collect(_inputs, out, _names, *, final):
        assert final
        for name in names:
            torch.save(dict(benchmark=name), out / f"{name}.pt")

    def train(samples, held_out, _out, _device):
        assert {s["benchmark"] for s in samples} == set(names)
        held_out_calls.append(held_out)
        return dict(
            results=[
                dict(benchmark=name, model=model, selected=[])
                for name in held_out
                for model in ("transformer",)
            ]
        )

    def verify(_inputs, _out, _samples, ranked):
        return [
            dict(
                **row,
                before=1.2,
                after=1.19,
                gain=0.01,
                valid=True,
                contract_passed=True,
                scalar_verified=True,
            )
            for row in ranked
        ]

    monkeypatch.setattr(runner, "collect", collect)
    monkeypatch.setattr(runner, "fit", train)
    monkeypatch.setattr(runner, "verify_replay", verify)
    monkeypatch.setattr(const, "HIER_GNN_FOLDS", 2)
    labels = None
    if reuse_labels:
        labels = tmp_path / "existing_labels"
        labels.mkdir()
        collect(None, labels, [], final=True)
        original = {p.name: p.read_bytes() for p in labels.glob("*.pt")}

        def forbidden(*args, **kwargs):
            raise AssertionError("replay must reuse existing labels")

        monkeypatch.setattr(runner, "collect", forbidden)
    report = runner.full_run(tmp_path, tmp_path, "cpu", labels=labels)
    assert held_out_calls == [["a", "c"], ["b", "d"]]
    assert set(report["summary"]) == {"transformer"}
    assert report["summary"]["transformer"]["after"] == pytest.approx(1.19)
    assert report["summary"]["transformer"]["valid"] == 4
    assert len(report["label_sha256"]) == 4
    if reuse_labels:
        assert original == {p.name: p.read_bytes() for p in labels.glob("*.pt")}
    assert (tmp_path / "full_results.json").exists()


def disjoint_chains(lengths, *, directed=False):
    count = sum(lengths)
    x = torch.zeros(count, 16)
    x[:, 0] = torch.arange(count) / count
    edges, group = [], []
    offset = 0
    for gid, length in enumerate(lengths):
        group.extend([gid] * length)
        for i in range(offset, offset + length - 1):
            edges.append((i, i + 1))
            if not directed:
                edges.append((i + 1, i))
        offset += length
    empty = torch.empty(0, dtype=torch.long)
    return HierarchyBatch(
        x,
        torch.tensor(edges, dtype=torch.long).reshape(-1, 2).T.contiguous(),
        torch.ones(len(edges)),
        torch.tensor(group),
        empty,
        empty,
        empty,
        torch.empty(0, 5),
        torch.empty(0, 4),
        len(lengths),
    )


def test_transformer_hops_preserve_direction_and_reach_beyond_two_hops():
    batch = disjoint_chains([12, 1], directed=True)
    bucket = next(b for b in attention_buckets(batch) if b.valid.sum() == 12)
    assert bucket.hops[0, 0, 0] == 1  # Self.
    assert bucket.hops[0, 1, 0] == 2  # Receiver one hop from source.
    assert bucket.hops[0, 0, 1] == 0  # No reverse directed path.
    assert bucket.hops[0, 11, 0] == 10  # Logarithmic bucket retains long paths.
    batch = disjoint_chains([12])
    batch.x.requires_grad_()
    torch.manual_seed(5)
    remote = HierarchyTransformer().encode(batch)
    remote[0, 0].backward()
    assert batch.x.grad[-1].abs().sum() > 1e-7


def test_compiled_hops_match_min_plus_reference():
    rng = np.random.default_rng(0)
    for count in (1, 4, 12, 25):
        adjacency = rng.random((count, count)) < 0.12
        src, dst = np.nonzero(adjacency)
        starts = np.concatenate([[0], np.cumsum(np.bincount(src, minlength=count))])
        actual = _hop_distances(count, starts, dst)
        expected = np.where(adjacency, 1.0, np.inf)
        np.fill_diagonal(expected, 0)
        for via in range(count):
            expected = np.minimum(expected, expected[:, via : via + 1] + expected[via : via + 1])
        np.testing.assert_array_equal(actual, np.where(np.isfinite(expected), expected, -1))


def test_geometry_bias_can_prefer_proximity_for_each_query():
    model = HierarchyTransformer()
    geometry = model.blocks[0].geometry_bias
    with torch.no_grad():
        geometry.weight.zero_()
        geometry.weight[:, 2] = -1  # Negative absolute x distance.
    captured = []
    handle = geometry.register_forward_hook(lambda module, inputs, output: captured.append(output))
    model.encode(disjoint_chains([3]))
    handle.remove()
    probabilities = captured[0].softmax(dim=2)
    assert torch.all(probabilities[0, 0, 0] > probabilities[0, 0, 2])
    assert torch.all(probabilities[0, 2, 2] > probabilities[0, 2, 0])


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_transformer_padding_pair_quota_and_gradients(monkeypatch, device):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    monkeypatch.setattr(const, "HIER_TRANSFORMER_PAIR_LIMIT", 100)
    batch = disjoint_chains([7, 5, 6, 1]).to(device)
    torch.manual_seed(8)
    model = HierarchyTransformer().to(device)
    separate = deepcopy(model)
    buckets = model.prepare(batch)
    assert any(not b.valid.all() for b in buckets)
    assert all(b.indices.shape[0] * b.indices.shape[1] ** 2 <= 100 for b in buckets)
    nodes = torch.cat([b.indices[b.valid] for b in buckets])
    torch.testing.assert_close(nodes.sort().values, torch.arange(len(batch.x), device=device))
    whole = model.encode(batch)
    whole[:, 0].square().sum().backward()
    for gid in range(batch.num_groups):
        part, nodes, _ = component(batch, gid)
        encoded = separate.encode(part)
        torch.testing.assert_close(whole[nodes], encoded)
        encoded[:, 0].square().sum().backward()
    for full, split in zip(model.parameters(), separate.parameters()):
        if full.grad is None:
            assert split.grad is None
        else:
            torch.testing.assert_close(full.grad, split.grad, rtol=3e-4, atol=3e-5)
    monkeypatch.setattr(const, "HIER_TRANSFORMER_PAIR_LIMIT", 48)
    with pytest.raises(ValueError, match="pair limit"):
        attention_buckets(batch)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_transformer_permutation_and_legacy_tensor_preservation(device):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    batch = fixture()[-1].to(device)
    original = deepcopy(asdict(batch))
    torch.manual_seed(9)
    model = HierarchyTransformer().to(device)
    before = model(batch)
    order = torch.randperm(len(batch.x), device=device)
    inverse = torch.empty_like(order)
    inverse[order] = torch.arange(len(order), device=device)
    permuted = deepcopy(batch)
    permuted.x, permuted.group = batch.x[order], batch.group[order]
    permuted.edge_index = inverse[batch.edge_index]
    permuted.move_index = inverse[batch.move_index]
    torch.testing.assert_close(before, model(permuted))
    for name, value in asdict(batch).items():
        if torch.is_tensor(value):
            torch.testing.assert_close(value, original[name], rtol=0, atol=0)
        else:
            assert value == original[name]
    invalid = deepcopy(batch)
    invalid.edge_index = torch.tensor([[0], [2]], device=device)
    invalid.edge_weight = torch.ones(1, device=device)
    with pytest.raises(ValueError, match="within one hierarchy"):
        attention_buckets(invalid)
