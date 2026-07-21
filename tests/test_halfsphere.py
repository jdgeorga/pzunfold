import numpy as np
from pzunfold.io.halfsphere import (
    needs_reconstruction, reconstruct_miller, reconstruct_coeffs,
)
from pzunfold.folding import bin_of_miller

M666 = np.diag([6, 6, 1])


def _halfsphere():
    # +G hemisphere (first nonzero component > 0), plus G=0 once.
    miller = np.array([[0, 0, 0], [1, 0, 0], [2, 2, 0], [3, 0, 0]], dtype=np.int64)
    # one band, npol=1: choose coeffs so full-sphere norm = 1.
    c = np.array([0.2, 0.4, 0.5, 0.3], dtype=np.complex128)
    # full-sphere norm = |c0|^2 + 2*sum_{nonzero}|c|^2
    norm = np.abs(c[0]) ** 2 + 2 * np.sum(np.abs(c[1:]) ** 2)
    c = c / np.sqrt(norm)
    return miller, c[None, None, :]  # (nb=1, npol=1, igwx)


def test_needs_reconstruction_true_for_halfsphere():
    miller, _ = _halfsphere()
    assert needs_reconstruction(miller) is True


def test_reconstruct_doubles_nonzero_G():
    miller, _ = _halfsphere()
    full = reconstruct_miller(miller)
    assert full.shape[0] == 1 + 2 * 3               # G=0 once + 3 pairs
    assert np.any(np.all(full == [-1, 0, 0], axis=1))  # -G partner present


def test_reconstructed_sum_rule_and_binning():
    miller, c = _halfsphere()
    full_m = reconstruct_miller(miller)
    full_c = reconstruct_coeffs(c, miller)
    w = np.abs(full_c[0, 0]) ** 2
    assert np.isclose(w.sum(), 1.0, atol=1e-12)     # sum rule restored
    # C(-G)=conj(C(G)); -G of (2,2,0) is (-2,-2,0) -> bins 14 and 28 respectively.
    bins = bin_of_miller(full_m, M666)
    assert 28 in bins and 14 in bins
