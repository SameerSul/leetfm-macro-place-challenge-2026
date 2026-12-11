"""Keep gain distinctions in ranking without changing admission or legality logits."""

from pathlib import Path
import sys
import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "diagnostic"))
from diagnose_hierarchy_priority import source_regret, unsaturated_gain_priority


def test_gain_transform_preserves_negative_order_and_is_finite_at_extremes():
    gain = torch.tensor([-1000.0, -10.0, -2.0, 0.0, 2.0, 1000.0], dtype=torch.float64)
    output = dict(gain=gain, improve=torch.zeros_like(gain), legal=torch.zeros_like(gain))
    score = unsaturated_gain_priority(output)
    assert torch.isfinite(score).all() and torch.all(score[1:] > score[:-1])
    assert score[2] - score[1] > 7 and torch.tanh(gain[2]) - torch.tanh(gain[1]) < 0.04
    expected = F.softplus(gain[1:-1]).log() + F.logsigmoid(output["legal"][1:-1])
    torch.testing.assert_close(score[1:-1], expected, rtol=0, atol=1e-12)
    shifted = dict(output, improve=output["improve"] + 2)
    torch.testing.assert_close(unsaturated_gain_priority(shifted), score + 2, rtol=0, atol=1e-12)


def test_source_and_query_gaps_partition_recorded_oracle_regret():
    gains = np.array([0.01, 0.03, 0.1, 0.2])
    improved = np.array([True, True, True, False])
    source = np.array([0, 0, 1, 2])
    r = source_regret(gains, improved, source, np.array([0]))
    assert r["source_oracle_gain"] == 0.03
    assert np.isclose(r["source_regret"], 0.07) and np.isclose(r["query_regret"], 0.02)
    r = source_regret(gains, improved, source, np.array([0, 2]))
    assert r["source_regret"] == r["query_regret"] == 0
    r = source_regret(gains, improved, source, np.array([], dtype=int))
    assert r["source_regret"] == 0.1 and r["query_regret"] == 0
