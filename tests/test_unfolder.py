import os
import numpy as np
from pzunfold.io.qe import QEHDF5Reader
from pzunfold.folding import Folding
from pzunfold.unfolder import unfold

FIX = os.path.join(os.path.dirname(__file__), "fixtures", "synthetic_wfc",
                   "MoS2-WSe2-synthetic")
M = np.diag([6, 6, 1])


def test_known_ground_truth_weights():
    r = QEHDF5Reader(FIX)
    f = Folding(r.meta.sc_cell, M)
    res = unfold(r, f, vbm_index=0)
    assert res.weight.shape == (8, 36)
    assert np.allclose(res.weight.sum(axis=1), 1.0, atol=1e-9)   # sum rule
    assert np.isclose(res.weight[0, 14], 1.0, atol=1e-9)         # band 0 -> K
    assert np.isclose(res.weight[1, 0], 0.7, atol=1e-9)          # band 1 -> 70% Gamma
    assert np.isclose(res.weight[1, 18], 0.3, atol=1e-9)         # band 1 -> 30% M
    assert np.isclose(res.weight_sz[2, 0], +1.0, atol=1e-9)      # band 2 -> +Sz
    assert np.isclose(res.weight_sz[3, 0], -1.0, atol=1e-9)      # band 3 -> -Sz
