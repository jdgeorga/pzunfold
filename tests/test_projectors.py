import numpy as np
import pytest

from pzunfold.folding import Folding, bin_of_miller
from pzunfold.projectors import LayerZProjector, SzProjector, Projector

M = np.diag([6, 6, 1])
SC_CELL = np.array([[36.9039484, 0, 0], [-18.43354066, 31.92782899, 0], [0, 0, 56.69178374]])


class _Meta:
    npol = 2


def test_layer_projector_is_protocol():
    p = LayerZProjector(boundaries_frac=[0.5], labels=["A", "B"], nz=8)
    assert isinstance(p, Projector)
    assert p.labels == ("A", "B")


def test_layer_reconstructs_scalar_weight_per_bin():
    # One column at in-plane (0,0), l in {0..7}; all weight in bin 0.
    nz = 8
    miller = np.stack([np.zeros(nz), np.zeros(nz), np.arange(nz)], axis=1).astype(int)
    f = Folding(SC_CELL, M)  # nk=36
    bins = bin_of_miller(miller, M)
    rng = np.random.default_rng(0)
    c = rng.standard_normal(nz) + 1j * rng.standard_normal(nz)
    c = c / np.linalg.norm(c)
    coeffs = np.zeros((1, nz), complex); coeffs[0] = c  # npol=1 view for the test
    p = LayerZProjector(boundaries_frac=[0.5], labels=["A", "B"], nz=nz)
    pre = p.precompute(miller, folding=f, meta=type("M", (), {"npol": 1})())
    wl = p.compute(coeffs, bins, meta=type("M", (), {"npol": 1})(), pre=pre)  # (nk,2)
    scalar = np.bincount(bins, weights=np.abs(c) ** 2, minlength=36)
    assert np.allclose(wl.sum(axis=1), scalar, atol=1e-10)   # layers reconstruct weight
    assert np.isclose(wl.sum(), 1.0, atol=1e-10)             # normalized band


def test_sz_projector():
    f = Folding(SC_CELL, M)  # nk=36
    miller = np.array([[0, 0, 0], [1, 0, 0]])  # bins 0 and 6
    bins = f.bins_of(miller)
    up = np.array([1.0 + 0j, 0.0 + 0j])
    dn = np.array([0.0 + 0j, 1.0 + 0j])
    coeffs = np.stack([up, dn], axis=0)  # (2, ngw)
    p = SzProjector()
    pre = p.precompute(miller, folding=f, meta=_Meta())
    sz = p.compute(coeffs, bins, meta=_Meta(), pre=pre)
    assert sz.shape == (f.nk, 1)
    expected = np.zeros((f.nk, 1))
    expected[0, 0] = 1.0   # |up|^2 - |dn|^2 = 1 - 0
    expected[6, 0] = -1.0  # |up|^2 - |dn|^2 = 0 - 1
    assert np.allclose(sz, expected, atol=1e-10)


def test_sz_requires_npol2():
    f = Folding(SC_CELL, M)
    miller = np.array([[0, 0, 0]])
    bins = f.bins_of(miller)
    coeffs = np.array([[1.0 + 0j]])  # npol=1
    p = SzProjector()
    pre = p.precompute(miller, folding=f, meta=type("M", (), {"npol": 1})())
    with pytest.raises(ValueError):
        p.compute(coeffs, bins, meta=type("M", (), {"npol": 1})(), pre=pre)


def test_layer_boundaries_labels_mismatch_raises():
    # 2 labels need exactly 1 interior boundary; giving 2 must raise a clear
    # ValueError (not a bare `assert`, which `python -O` would strip).
    with pytest.raises(ValueError):
        LayerZProjector(boundaries_frac=[0.3, 0.6], labels=["A", "B"], nz=8)


def test_layer_aliasing_guard():
    # l in {0, nz} for nz=4 collide onto the same (col, lz=0) cell for the
    # same in-plane (h,k)=(0,0) column.
    nz = 4
    miller = np.array([[0, 0, 0], [0, 0, nz]])
    f = Folding(SC_CELL, M)
    p = LayerZProjector(boundaries_frac=[0.5], labels=["A", "B"], nz=nz)
    with pytest.raises(ValueError):
        p.precompute(miller, folding=f, meta=_Meta())
