"""Fixed-catalog and keep/drop checks for serial learning experiments."""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "test/diagnostic"), str(ROOT / "test/verification")]
from placer.learning.hierarchy_transformer import HierarchyTransformer
from run_hierarchy_spatial import gate_results, subset_candidates
from test_hierarchy_gnn import fixture


def test_candidate_subsets_preserve_every_macro_and_prediction():
    torch.manual_seed(0)
    torch.set_num_threads(1)
    batch = fixture()[-1]
    selected = np.array([4, 0, 2])
    subset = subset_candidates(batch, selected)
    assert subset.x is batch.x and subset.edge_index is batch.edge_index
    assert len(subset.x) == len(batch.x)
    assert subset.num_groups == batch.num_groups
    assert set(subset.move_candidate.tolist()) == {0, 1, 2}
    model = HierarchyTransformer().eval()
    with torch.no_grad():
        torch.testing.assert_close(model(subset), model(batch)[selected])
    with pytest.raises(ValueError, match="distinct"):
        subset_candidates(batch, [0, 0])


def test_keep_requires_repeated_proxy_growth_over_both_controls():
    assert gate_results(1.1, [1.2, 1.3], [1.09, 1.095], 1e-6)["keep"]
    assert not gate_results(1.1, [1.08, 1.09], [1.085, 1.085], 1e-6)["keep"]
    assert not gate_results(1.1, [1.2, 1.2], [1.09, 1.1], 1e-6)["keep"]
    with pytest.raises(ValueError, match="matched"):
        gate_results(1.1, [1.2], [1.0, 1.0], 1e-6)
    with pytest.raises(ValueError, match="finite"):
        gate_results(float("nan"), [1.2], [1.0], 1e-6)
