"""Source supervision, endpoint generation and frozen checkpoint boundaries."""

import numpy as np
import pytest
import torch

from test_hierarchy_gnn import fixture
from hierarchy_unit_policy import UnitPolicy, generate, loss, menus, targets
from train_hierarchy_unit_policy import load_policy
from placer.learning.hierarchy_data import Candidate, pack


def test_unknown_sources_and_illegal_winners_have_no_positive_credit():
    slots = torch.tensor([[0, 1], [2, -1], [3, -1]])
    eligible = torch.tensor([False, True, False, True])
    known, improved, index = labels = targets(slots, eligible, torch.tensor([2.0, 0.1, 3.0, -1.0]))
    assert known.tolist() == [True, False, True]
    assert improved.tolist() == [True, False, False] and index[0] == 1
    value = torch.zeros(3, requires_grad=True)
    destination = torch.zeros(3, 2, requires_grad=True)
    loss((value, destination), labels).backward()
    assert value.grad[1] == 0 and destination.grad[0, 1] < 0
    assert not destination.grad[1:].any()


def test_only_whole_sources_generate_and_control_ignores_context():
    h, bench, xy, boxes, field, *_ = fixture()
    idx = np.array([5, 6])
    moves = [Candidate(idx, xy[idx] + shift, "relocate", 0) for shift in ([1, 0], [0, 1])]
    moves += [
        Candidate(np.array([0, 1]), xy[[1, 0]], "swap", 0),
        Candidate(np.array([0]), xy[[0]] + 1, "relocate", 0),
    ]
    batch = pack(h, bench, xy, boxes, field, moves)
    logits = torch.zeros(4)
    slots, features = menus(batch, logits)
    assert slots.tolist() == [[0, 1], [3, -1]]
    model = UnitPolicy().eval()
    model.control = True
    with torch.no_grad():
        model.value.weight.zero_()
        model.value.bias.fill_(1)
        torch.testing.assert_close(model(features, slots >= 0), model(features + 1, slots >= 0))
    output, scores = generate(model, batch, moves, logits, xy, [20, 20])
    assert len(output) == len(scores) == 5 and scores[2] == 0
    np.testing.assert_array_equal(output[-1].indices, idx)
    np.testing.assert_allclose(output[-1].targets, xy[idx] + 0.5)
    assert all(a is b for a, b in zip(moves, output[:4], strict=True))


def test_wrong_spatial_parent_rejected(tmp_path):
    p = tmp_path / "bad.pt"
    torch.save(dict(schema="unit-policy-v1", parent={"members": {"spatial_0": "a"}}), p)
    with pytest.raises(ValueError, match="incompatible"):
        load_policy(p, {"members": {"spatial_1": "b"}})
