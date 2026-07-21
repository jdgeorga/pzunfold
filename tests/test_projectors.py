import numpy as np
from pzunfold.projectors import LayerZProjector, SzProjector, Projector

M = np.diag([6, 6, 1])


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
    from pzunfold.folding import bin_of_miller
    bins = bin_of_miller(miller, M)
    rng = np.random.default_rng(0)
    c = rng.standard_normal(nz) + 1j * rng.standard_normal(nz)
    c = c / np.linalg.norm(c)
    coeffs = np.zeros((1, nz), complex); coeffs[0] = c  # npol=1 view for the test
    p = LayerZProjector(boundaries_frac=[0.5], labels=["A", "B"], nz=nz)
    pre = p.precompute(miller, folding=None, meta=type("M", (), {"npol": 1})())
    wl = p.compute(coeffs, bins, meta=type("M", (), {"npol": 1})(), pre=pre)  # (nk,2)
    scalar = np.bincount(bins, weights=np.abs(c) ** 2, minlength=36)
    assert np.allclose(wl.sum(axis=1), scalar, atol=1e-10)   # layers reconstruct weight
    assert np.isclose(wl.sum(), 1.0, atol=1e-10)             # normalized band
