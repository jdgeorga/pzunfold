"""Non-hexagonal supercell geometry test (spec section 9).

Every other Folding fixture in this suite (tests/test_folding.py,
tests/test_projectors.py, ...) uses the hexagonal MoS2/WSe2 supercell with
M = diag(6, 6, 1). pzunfold.folding/pzunfold.geometry are supposed to be
lattice-agnostic (the bin-of-Miller-index rule and the folding k-point
construction are pure integer/linear-algebra operations that never assume a
particular cell shape), but nothing in the suite actually exercises a
non-hexagonal cell -- this test guards against hex-only assumptions leaking
into that "lattice-agnostic" core.

Uses an orthorhombic supercell A = diag(10.0, 12.0, 20.0) Bohr with
M = diag(2, 3, 1), so N = det(M) = 6 folding k-points, m1=2, m2=3, m3=1.
"""
import numpy as np

from pzunfold.folding import Folding, bin_of_miller

A_ORTHO = np.diag([10.0, 12.0, 20.0])
M_ORTHO = np.diag([2, 3, 1])


def test_orthorhombic_folding_nk_and_bins():
    f = Folding(A_ORTHO, M_ORTHO)
    assert f.nk == 6
    # every flat bin 0..5 present exactly once
    assert np.array_equal(np.sort(f.bins_of(f.n_raw)), np.arange(6))
    assert np.array_equal(f.bins_of(f.n_raw), np.arange(f.nk))


def test_orthorhombic_kfrac_pc_on_grid():
    f = Folding(A_ORTHO, M_ORTHO)
    kfrac = f.kfrac_pc
    # kfrac_pc entries are multiples of (1/2, 1/3, 1) for M=diag(2,3,1)
    # (m3=1 means the third component is always exactly 0, i.e. a "multiple
    # of 1").
    halves = kfrac[:, 0] * 2.0
    thirds = kfrac[:, 1] * 3.0
    ones = kfrac[:, 2] * 1.0
    assert np.allclose(halves, np.round(halves), atol=1e-8), kfrac[:, 0]
    assert np.allclose(thirds, np.round(thirds), atol=1e-8), kfrac[:, 1]
    assert np.allclose(ones, np.round(ones), atol=1e-8), kfrac[:, 2]
    assert np.allclose(kfrac[:, 2], 0.0)


def test_orthorhombic_bin_of_miller_matches_independent_formula():
    miller = np.array([
        [0, 0, 0],
        [1, 0, 0],
        [0, 1, 0],
        [1, 2, 5],
        [3, 4, -7],
        [-1, -1, 0],
        [8, 11, 100],
    ])
    got = bin_of_miller(miller, M_ORTHO)
    # Independent reimplementation of the folding rule for M=diag(2,3,1):
    # b = (h % 2) * 3 + (k % 3), floor-mod, l-independent.
    expected = np.array([(int(h) % 2) * 3 + (int(k) % 3) for h, k, _ in miller])
    assert np.array_equal(got, expected), f"got {got}, expected {expected}"
    assert np.all(got >= 0) and np.all(got < 6)
