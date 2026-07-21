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


def test_unfold_with_layer_projector():
    from pzunfold.projectors import LayerZProjector

    r = QEHDF5Reader(FIX)
    f = Folding(r.meta.sc_cell, M)
    res = unfold(r, f, projectors=[LayerZProjector([0.5], ["A", "B"], nz=4)], vbm_index=0)
    assert res.weight_proj.shape == (8, 36, 2)
    assert res.proj_labels == ("A", "B")
    # layers reconstruct the scalar weight per bin
    assert np.allclose(res.weight_proj.sum(axis=2), res.weight, atol=1e-9)


def test_unfold_two_projectors_concat():
    from pzunfold.projectors import LayerZProjector, SzProjector

    r = QEHDF5Reader(FIX)
    f = Folding(r.meta.sc_cell, M)
    res = unfold(r, f, projectors=[LayerZProjector([0.5], ["A", "B"], nz=4), SzProjector()],
                 vbm_index=0)
    assert res.weight_proj.shape == (8, 36, 3)
    assert res.proj_labels == ("A", "B", "Sz")
    # cross-check: the Sz column must equal the natively-computed weight_sz
    assert np.allclose(res.weight_proj[:, :, 2], res.weight_sz, atol=1e-9)


def test_unfold_noncontiguous_bands():
    r = QEHDF5Reader(FIX)
    f = Folding(r.meta.sc_cell, M)
    res = unfold(r, f, bands=[0, 2, 5], vbm_index=0)
    assert res.weight.shape == (3, 36)
    assert np.allclose(res.energy, r.eigenvalues_eV[[0, 2, 5]])
