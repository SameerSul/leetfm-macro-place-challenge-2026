"""An illegal lower-proxy floor must restore its legal hierarchy-passing checkpoint."""

import ast
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from placer.shared.geometry import _hard_state_is_legal, hard_api_legal
from placer.pipeline.segments.floorplan_seed import _bound_seed_hard, select_seed_candidate


def test_seed_rounding_repairs_only_movable_boundary_contacts():
    sizes = torch.full((2, 2), 0.96)
    benchmark = SimpleNamespace(
        macro_sizes=sizes, canvas_width=72.6, canvas_height=72.64,
        get_movable_mask=lambda: torch.tensor([True, False]),
    )
    hard = np.array([[1.123456789, 72.64 - float(sizes[0, 1]) / 2], [1., 2.]])
    canvas = (benchmark.canvas_width, benchmark.canvas_height)
    assert not hard_api_legal(hard, sizes.numpy(), canvas)
    bounded = _bound_seed_hard(hard, np.empty((0, 2)), benchmark)
    assert hard_api_legal(bounded, sizes.numpy(), canvas)
    assert bounded[0, 0] == hard[0, 0]
    np.testing.assert_array_equal(bounded[1], hard[1])
    assert _bound_seed_hard(bounded, np.empty((0, 2)), benchmark) is bounded


def test_seed_selection_requires_legality_even_for_the_reference():
    rows = [
        dict(name="initial", score=1., hard_legal=False, hierarchy_vector={}),
        dict(name="other", score=2., hard_legal=True, hierarchy_vector={}),
    ]
    assert select_seed_candidate(rows, component_absolute_slack={}) is rows[1]
    with pytest.raises(ValueError, match="no hard-legal seed"):
        select_seed_candidate(rows[:1], component_absolute_slack={})


@pytest.mark.parametrize("second_x, expected", [(100.2, True), (100.19, False)])
def test_hard_audit_matches_float32_corner_geometry(second_x, expected):
    from macro_place.utils import validate_placement

    hard = np.array([[100, 1], [np.float32(second_x), 1]], dtype=np.float64)
    sizes = np.full((2, 2), 0.2, dtype=np.float32)
    benchmark = SimpleNamespace(
        num_macros=2,
        num_hard_macros=2,
        macro_sizes=torch.from_numpy(sizes),
        macro_positions=torch.from_numpy(hard).float(),
        macro_fixed=torch.zeros(2, dtype=torch.bool),
        canvas_width=200,
        canvas_height=10,
    )
    assert validate_placement(torch.from_numpy(hard).float(), benchmark)[0] is expected
    assert hard_api_legal(hard, sizes, (200, 10)) is expected
    assert hard_api_legal(hard, sizes, (200, 10), np.array([0])) is expected
    source = Path(__file__).resolve().parents[2] / "src/placer/pipeline/hierarchy_floorplan.py"
    callback = next(
        node
        for node in ast.walk(ast.parse(source.read_bytes()))
        if isinstance(node, ast.FunctionDef) and node.name == "_hard_valid"
    )
    context = dict(hard_api_legal=hard_api_legal, sizes=sizes, n=2, cw=200, ch=10)
    exec(compile(ast.Module(body=[callback], type_ignores=[]), str(source), "exec"), context)
    assert context["_hard_valid"](hard) is expected
    if expected:
        assert not _hard_state_is_legal(hard, sizes[:, 0] / 2, sizes[:, 1] / 2, tolerance=1e-6)


@pytest.mark.parametrize("overlap", [True, False])
def test_final_audit_keeps_legality_even_when_the_illegal_proxy_is_lower(overlap):
    source = (
        Path(__file__).resolve().parents[2]
        / "src/placer/pipeline/segments/floorplan_post_coldspot.py"
    )
    function = next(
        n
        for n in ast.parse(source.read_bytes()).body
        if isinstance(n, ast.FunctionDef) and n.name == "run_post_coldspot_finalize"
    )
    begin = next(
        i
        for i, n in enumerate(function.body)
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "audit_passed" for t in n.targets)
    )
    end = next(
        i
        for i in range(begin + 1, len(function.body))
        if isinstance(function.body[i], ast.Expr)
        and isinstance(function.body[i].value, ast.Call)
        and isinstance(function.body[i].value.func, ast.Name)
        and function.body[i].value.func.id == "_log_stage_timing"
    )
    hard = np.array([[1.0, 1.0], [1.5 if overlap else 2.2, 1.0]])
    checkpoint = np.array([[1.0, 1.0], [2.1, 1.0]])
    soft = np.empty((0, 2))
    valid = lambda p: _hard_state_is_legal(p, np.full(2, 0.5), np.full(2, 0.5))
    vector = lambda *args: {}
    context = dict(
        np=np,
        torch=torch,
        time=SimpleNamespace(perf_counter=lambda: 0),
        legal=hard.copy(),
        s_pos=soft,
        full_proxy=1.0,
        final_quality=0.5,
        vector_audit_passed=True,
        audit_limit=1.0,
        audit_checkpoint_h=checkpoint,
        audit_checkpoint_s=soft,
        audit_checkpoint_quality=0.5,
        audit_checkpoint_vector_passed=True,
        _is_hard_valid=valid,
        _exact_proxy=lambda *args: 2.0,
        _placement_hierarchy_vector=vector,
        _placement_subcluster_hierarchy_vector=vector,
        _placement_parent_hierarchy_vector=vector,
        hierarchy_island_metrics=vector,
        _hierarchy_coverage=vector,
        _contract_violation_values=lambda *args: (True, []),
        consume_final_audit_exact=None,
        benchmark=None,
        plc=None,
        clusters={},
        csofts={},
        sizes=np.ones((2, 2)),
        n=2,
        cw=10.0,
        ch=10.0,
    )
    # Execute the actual audit transaction; the earlier placement passes are irrelevant here.
    block = ast.Module(body=function.body[begin:end], type_ignores=[])
    exec(compile(block, str(source), "exec"), context)
    assert context["audit_passed"] and valid(context["legal"])
    np.testing.assert_array_equal(context["legal"], checkpoint if overlap else hard)
    assert context["full_proxy"] == (2.0 if overlap else 1.0)
    assert context["audit_rollback"] is overlap


@pytest.mark.parametrize("hard_legal", [True, False])
def test_valid_checkpoint_replaces_lower_invalid_score(hard_legal):
    source = (
        Path(__file__).resolve().parents[2]
        / "src/placer/pipeline/segments/floorplan_post_coldspot.py"
    )
    function = next(
        n for n in ast.walk(ast.parse(source.read_bytes()))
        if isinstance(n, ast.FunctionDef) and n.name == "_update_audit_checkpoint"
    )
    # Expose the enclosing checkpoint variables for the isolated transaction.
    for i, node in enumerate(function.body):
        if isinstance(node, ast.Nonlocal):
            function.body[i] = ast.copy_location(ast.Global(node.names), node)
    context = dict(
        np=np, clusters={}, audit_limit=1.0, audit_checkpoint_quality=0.5,
        audit_checkpoint_score=0.1, audit_checkpoint_h=np.array([[0, 0]]),
        audit_checkpoint_vector_passed=not hard_legal,
        _is_hard_valid=lambda h: hard_legal or h[0, 0] > 0,
        hierarchy_quality_metric_fn=lambda *args: 0.5,
        _vector_contract=lambda *args: True,
    )
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), context)
    update = context["_update_audit_checkpoint"]
    h, s = np.array([[1, 1]]), np.empty((0, 2))
    assert update(h, s, 0.2)[0]
    assert context["audit_checkpoint_vector_passed"]
    assert not update(h + 1, s, 0.3)[0]
    np.testing.assert_array_equal(context["audit_checkpoint_h"], h)
