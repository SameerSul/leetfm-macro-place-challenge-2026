"""Both ABBA directions and every native guard must pass a replay comparison."""

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "diagnostic"))
from run_hierarchy_stream_pairs import paired_summary


def rows(times):
    return [
        dict(
            measured_rollout_s=t,
            trace=[{"after": 1.0}],
            counts={"candidate_scores": 64},
            valid=True,
            scalar_verified=True,
            revised_contract_passed=True,
            original_contract_passed=True,
            overlaps=0,
        )
        for t in times
    ]


def test_both_opposite_order_pairs_must_improve():
    assert paired_summary(rows([10, 9, 8, 10]))["repeated_latency_gain"]
    assert not paired_summary(rows([10, 11, 5, 10]))["repeated_latency_gain"]
    with pytest.raises(ValueError, match="four complete"):
        paired_summary(rows([1]))
    with pytest.raises(ValueError, match="positive"):
        paired_summary(rows([1, 0, 1, 1]))
    invalid = rows([10, 9, 8, 10])
    invalid[2]["counts"]["candidate_scores"] = 63
    with pytest.raises(AssertionError):
        paired_summary(invalid)
    invalid = rows([10, 9, 8, 10])
    invalid[2]["revised_contract_passed"] = False
    with pytest.raises(AssertionError):
        paired_summary(invalid)
