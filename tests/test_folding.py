"""Tests for pzunfold.folding: bin-assignment rule + Folding k-point geometry.

Ported from unfolding_gamma/tests/test_geometry.py (folding-related tests
only -- primitive_cell/reciprocal_lattice tests already live in
tests/test_geometry_math.py from Task 2, since folding.py does not own that
math), rewritten against the pzunfold.folding.Folding object API, plus the
six new tests from the Task 3 brief.
"""
import numpy as np
import pytest

from pzunfold.folding import (
    bin_of_miller, diag_M, n_bins, Folding, wrap_centered,
)

# --------------------------------------------------------------------------- #
# Reference n=0 supercell geometry, from INTERFACE.md section 6.
# --------------------------------------------------------------------------- #
A_N0 = np.array([
    [36.9039484, 0.0, 0.0],
    [-18.43354066, 31.92782899, 0.0],
    [0.0, 0.0, 56.69178374],
])
M666 = np.diag([6, 6, 1])


# --------------------------------------------------------------------------- #
# Ported: bin_of_miller (INTERFACE.md section 2-3): b = (h%6)*6 + (k%6),
# floor-mod, l-independent. No Folding object involved -- module functions
# only, so these port verbatim (just a different import path).
# --------------------------------------------------------------------------- #
def test_bin_of_miller_basic():
    miller = np.array([
        [0, 0, 0],
        [6, 6, 0],
        [1, 0, 5],
        [8, -4, 3],
        [5, 5, -2],
        [12, 12, 0],
    ])
    got = bin_of_miller(miller, M666)
    expected = np.array([(int(h) % 6) * 6 + (int(k) % 6) for h, k, l in miller])
    assert np.array_equal(got, expected), f"got {got}, expected {expected}"
    known = np.array([[8, -4, 3], [0, 0, 0], [6, 6, 10], [5, 5, -2]])
    known_bins = bin_of_miller(known, M666)
    assert np.array_equal(known_bins, [14, 0, 0, 35]), known_bins


def test_bin_of_miller_negatives_floor_mod():
    cases = [
        (-1, 0, -3),   # h=-1 -> 5
        (0, -1, 2),    # k=-1 -> 5
        (-1, -1, 0),   # -> (5,5)
        (-6, -6, 0),   # -> (0,0)
        (-7, -13, 9),  # -7%6=5, -13%6=5
    ]
    miller = np.array([[h, k, l] for h, k, l in cases])
    got = bin_of_miller(miller, M666)
    expected = np.array([(h % 6) * 6 + (k % 6) for h, k, l in cases])
    assert np.array_equal(got, expected), f"got {got}, expected {expected}"
    assert np.all(got >= 0) and np.all(got < 36)


def test_bin_of_miller_l_independent():
    h, k = 2, 5
    ls = np.array([-1000, -7, -1, 0, 1, 7, 1000])
    miller = np.stack([np.full_like(ls, h), np.full_like(ls, k), ls], axis=1)
    got = bin_of_miller(miller, M666)
    assert np.all(got == got[0]), f"bin depends on l: {got}"
    assert got[0] == (h % 6) * 6 + (k % 6)


# NOTE: the source suite's test_diag_M_rejects_off_diagonal used the exact
# same bad_M ([[6,1,0],[0,6,0],[0,0,1]]) and asserted the exact same
# NotImplementedError as the brief's new test_diag_M_rejects_off_diagonal
# below (Step 1). Rather than duplicate an identical assertion under two
# names, that ported test is folded into the new one.


# --------------------------------------------------------------------------- #
# Ported: folding_kpoints -> Folding(A, M). Exactly 36 points, bin 0 = Gamma,
# all bins present once, kfrac on the 1/6 grid, high-symmetry points match
# INTERFACE.md table (including K', which the brief's new HS-table test
# does not check).
# --------------------------------------------------------------------------- #
def test_folding_kpoints_count_and_bins():
    f = Folding(A_N0, M666)
    assert n_bins(M666) == 36
    assert f.nk == 36
    bin_index = np.arange(f.nk)
    # every bin 0..35 present exactly once (trivially true by construction,
    # kept for parity with the source test's structure)
    assert np.array_equal(np.sort(bin_index), np.arange(36))
    assert np.array_equal(bin_index, np.arange(36))
    # meaningful regression check: array position i really does hold the
    # k-point whose Miller index maps to bin i under bin_of_miller.
    assert np.array_equal(f.bins_of(f.n_raw), np.arange(f.nk))


def test_folding_kpoints_gamma_is_bin0():
    f = Folding(A_N0, M666)
    assert np.arange(f.nk)[0] == 0
    assert np.allclose(f.n_raw[0], [0, 0, 0])
    assert np.allclose(f.n_centered[0], [0, 0, 0])
    assert np.allclose(f.kfrac_pc[0], [0.0, 0.0, 0.0])
    assert np.allclose(f.kcart[0], 0.0, atol=1e-10)


def test_folding_kpoints_on_sixth_grid():
    f = Folding(A_N0, M666)
    kfrac = f.kfrac_pc
    sixths = kfrac * 6.0
    assert np.allclose(sixths, np.round(sixths), atol=1e-8), \
        "kfrac_pc entries are not multiples of 1/6"
    assert np.all(kfrac >= -0.5 - 1e-8)
    assert np.all(kfrac <= 0.5 + 1e-8)


def test_folding_kpoints_high_symmetry_table():
    # INTERFACE.md section 5 table.
    f = Folding(A_N0, M666)

    # Gamma: (n1,n2) raw (0,0), flat bin 0
    assert tuple(f.n_raw[0][:2]) == (0, 0)
    assert np.allclose(f.kfrac_pc[0][:2], [0.0, 0.0])

    # M: (n1,n2) raw (3,0), flat bin 18, frac (1/2, 0)
    assert tuple(f.n_raw[18][:2]) == (3, 0)
    assert tuple(f.n_centered[18][:2]) == (3, 0)
    assert np.allclose(f.kfrac_pc[18][:2], [0.5, 0.0])

    # K: (n1,n2) raw (2,2), flat bin 14, frac (1/3, 1/3)
    assert tuple(f.n_raw[14][:2]) == (2, 2)
    assert tuple(f.n_centered[14][:2]) == (2, 2)
    assert np.allclose(f.kfrac_pc[14][:2], [1.0 / 3.0, 1.0 / 3.0])

    # K': (n1,n2) raw (4,4), flat bin 28, centered (-2,-2), frac (-1/3,-1/3)
    # (equivalent to (2/3, 2/3) mod 1, per the table).
    assert tuple(f.n_raw[28][:2]) == (4, 4)
    assert tuple(f.n_centered[28][:2]) == (-2, -2)
    assert np.allclose(f.kfrac_pc[28][:2], [-1.0 / 3.0, -1.0 / 3.0])


# --------------------------------------------------------------------------- #
# Ported: build_path -> f.high_symmetry_path. Gamma-M-K-Gamma, per
# INTERFACE.md section 5.
# --------------------------------------------------------------------------- #
def test_build_path_gamma_m_k_gamma():
    f = Folding(A_N0, M666)
    path = f.high_symmetry_path(("G", "M", "K", "G"))

    idx = path["idx"]
    xpath = path["xpath"]
    kfrac = f.kfrac_pc[idx]

    # Expected sequence of PC-fractional (n1,n2) along the path, per
    # INTERFACE.md section 5:
    #   G->M: (0,0),(1/6,0),(2/6,0),(1/2,0)
    #   M->K: endpoints only -> K (1/3,1/3)
    #   K->G: (1/6,1/6),(0,0)
    expected_frac = np.array([
        [0.0, 0.0],
        [1.0 / 6.0, 0.0],
        [2.0 / 6.0, 0.0],
        [0.5, 0.0],
        [1.0 / 3.0, 1.0 / 3.0],
        [1.0 / 6.0, 1.0 / 6.0],
        [0.0, 0.0],
    ])
    assert kfrac.shape[0] == 7, f"expected 7 path points, got {kfrac.shape[0]}"
    assert np.allclose(kfrac[:, :2], expected_frac, atol=1e-8), kfrac[:, :2]

    # bins along the path, for good measure (Gamma=0, M=18, K=14)
    bins_along = f.bins_of(f.n_raw[idx])
    assert bins_along[0] == 0
    assert bins_along[3] == 18
    assert bins_along[4] == 14
    assert bins_along[-1] == 0

    # xpath strictly (monotonically) increasing
    assert np.all(np.diff(xpath) > 0), f"xpath not monotonic: {xpath}"

    # ticks include G, M, K, G in order
    tick_names = [name for _, name in path["labels"]]
    assert tick_names == ["G", "M", "K", "G"], tick_names


# --------------------------------------------------------------------------- #
# New tests (Task 3 brief, Step 1) -- verbatim.
# --------------------------------------------------------------------------- #
def test_bin_rule_matches_interface_contract():
    miller = np.array([[0, 0, 0], [6, 6, 0], [8, -4, 3], [5, 5, -2]])
    got = bin_of_miller(miller, M666)
    expected = np.array([(int(h) % 6) * 6 + (int(k) % 6) for h, k, _ in miller])
    assert np.array_equal(got, expected)
    assert np.array_equal(got, [0, 0, 14, 35])


def test_bin_is_l_independent():
    ls = np.array([-1000, -7, 0, 7, 1000])
    miller = np.stack([np.full_like(ls, 2), np.full_like(ls, 5), ls], axis=1)
    got = bin_of_miller(miller, M666)
    assert np.all(got == got[0]) and got[0] == (2 % 6) * 6 + (5 % 6)


def test_diag_M_rejects_off_diagonal():
    with pytest.raises(NotImplementedError):
        diag_M(np.array([[6, 1, 0], [0, 6, 0], [0, 0, 1]]))


def test_folding_nonzero_K_accepted():
    """Was `test_folding_nonzero_K_rejected`: the v1 Gamma-only guard is gone.

    Finite K is now supported (docs/methods.md §7), so this asserts the OPPOSITE
    of the original: construction succeeds, the bin structure is untouched, and
    the grid is offset by K_frac/diag(M).
    """
    K = np.array([0.1, 0.0, 0.0])
    f = Folding(A_N0, M666, K_frac=K)
    assert f.nk == 36
    # bins are K-independent
    assert np.array_equal(f.bins_of(f.n_raw), np.arange(f.nk))
    # every point is shifted by K/diag(M) relative to the K=0 grid
    f0 = Folding(A_N0, M666)
    offset = K / np.array([6.0, 6.0, 1.0])
    assert np.allclose(f.kfrac_pc, wrap_centered(f0.kfrac_pc + offset), atol=1e-14)


def test_folding_kpoints_36_and_HS_table():
    f = Folding(A_N0, M666)
    assert f.nk == 36
    assert tuple(f.n_raw[18][:2]) == (3, 0)   # M
    assert tuple(f.n_raw[14][:2]) == (2, 2)   # K
    assert np.allclose(f.kcart[0], 0.0)       # Gamma at bin 0


def test_high_symmetry_path_GMKG():
    f = Folding(A_N0, M666)
    path = f.high_symmetry_path(("G", "M", "K", "G"))
    kfrac = f.kfrac_pc[path["idx"]]
    expected = np.array([[0, 0], [1 / 6, 0], [2 / 6, 0], [0.5, 0],
                         [1 / 3, 1 / 3], [1 / 6, 1 / 6], [0, 0]])
    assert kfrac.shape[0] == 7
    assert np.allclose(kfrac[:, :2], expected, atol=1e-8)
    assert [n for _, n in path["labels"]] == ["G", "M", "K", "G"]
    assert np.all(np.diff(path["xpath"]) > 0)
