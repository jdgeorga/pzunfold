"""Finite-K folding geometry (docs/methods.md §7).

Covers, per the locked design decisions:
  * the wrapping convention and its half-integer boundaries (item 3)
  * Gamma bit-identity through the exact-zero switch (items 4, 5)
  * K-independence of the binning rule (the physics claim)
  * the offset representative kappa = (K + n_c)/diag(M) (item 3)
  * diag_M integrality and K_frac shape/finiteness validation (item 7)

These are unit tests of what this change implements. The three adversarial
falsification tests are a separate deliverable and deliberately NOT here.
"""
import numpy as np
import pytest

from pzunfold.folding import Folding, bin_of_miller, diag_M, wrap_centered
from pzunfold.geometry import centered_index, primitive_cell, reciprocal_lattice

# Hexagonal 6x6 reference SC (same cell the Gamma suite uses) and the two
# production-shaped rectangular cases.
A_HEX = np.array([
    [36.9039484, 0.0, 0.0],
    [-18.43354066, 31.92782899, 0.0],
    [0.0, 0.0, 56.69178374],
])
M666 = np.diag([6, 6, 1])
# Production BP: M = diag(5,1,1) on the 68-atom HS cell (alat 43.479348 Bohr).
A_HS68 = np.diag([43.479348044369, 43.479348044369 * 0.9, 45.268532])
M511 = np.diag([5, 1, 1])


# --------------------------------------------------------------------------- #
# Item 3: the wrapping convention, stated and pinned at the boundaries.
# --------------------------------------------------------------------------- #
def test_wrap_centered_window_is_half_open_ties_positive():
    """(-0.5, +0.5] with ties going POSITIVE: every half-integer maps to +0.5."""
    for x in (-2.5, -1.5, -0.5, 0.5, 1.5, 2.5):
        assert wrap_centered(x) == 0.5, f"wrap_centered({x}) = {wrap_centered(x)}"


def test_wrap_centered_interior_and_integers():
    cases = {
        0.0: 0.0, 1.0: 0.0, -1.0: 0.0, 7.0: 0.0,
        0.25: 0.25, -0.25: -0.25,
        0.75: -0.25, -0.75: 0.25,
        1.25: 0.25, -1.25: -0.25,
        0.4999999999: 0.4999999999,
    }
    for x, want in cases.items():
        assert wrap_centered(x) == pytest.approx(want, abs=1e-15), x


def test_wrap_centered_output_is_in_the_window():
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.uniform(-50, 50, 5000),
                        np.arange(-20, 20) + 0.5,      # half-integers
                        np.arange(-20, 20).astype(float)])
    w = wrap_centered(x)
    assert np.all(w > -0.5) and np.all(w <= 0.5)
    # wrapping is a shift by an integer
    assert np.allclose(x - w, np.round(x - w), atol=1e-12)


def test_wrap_centered_is_idempotent():
    rng = np.random.default_rng(1)
    x = np.concatenate([rng.uniform(-9, 9, 2000), np.arange(-8, 8) + 0.5])
    once = wrap_centered(x)
    assert np.array_equal(once, wrap_centered(once))


def test_np_round_convention_would_be_inconsistent():
    """Documents WHY frac - np.round(frac) was rejected (ties-to-even).

    If this ever starts agreeing with wrap_centered at the boundary, the
    rationale recorded in docs/methods.md §7 needs revisiting.
    """
    naive = lambda f: f - np.round(f)          # noqa: E731
    assert naive(0.5) == 0.5
    assert naive(1.5) == -0.5                  # <-- flips
    assert naive(-0.5) == -0.5                 # <-- flips
    assert wrap_centered(0.5) == wrap_centered(1.5) == wrap_centered(-0.5) == 0.5


def test_wrap_centered_agrees_with_centered_index_at_K_zero():
    """The finite-K wrap reproduces the K=0 centering for every m <= 32."""
    for m in range(1, 33):
        for n in range(m):
            want = centered_index(n, m) / float(m)
            assert wrap_centered(n / float(m)) == pytest.approx(want, abs=1e-15), (m, n)


def test_why_centered_index_must_not_be_replaced_by_wrapping_raw_residues():
    """Pins the exact floating-point hazard the frozen Gamma branch exists for.

    Wrapping the RAW residue differs from centered_index in the last bit for 141
    of the 528 (m, n) pairs with m <= 32 -- including m=5, n=4, i.e. production BP
    (M = diag(5,1,1)). Wrapping the ALREADY-CENTERED value is bitwise identical.
    Every value-tolerance test passes either way; only the sha256 gate notices.
    """
    def bits(x):
        return np.float64(x).tobytes()

    raw_diff = ctr_diff = total = 0
    for m in range(1, 33):
        for n in range(m):
            total += 1
            shipped = centered_index(n, m) / float(m)
            if bits(float(wrap_centered(n / float(m)))) != bits(shipped):
                raw_diff += 1
            if bits(float(wrap_centered(shipped))) != bits(shipped):
                ctr_diff += 1
    assert total == 528
    assert raw_diff == 141, raw_diff
    assert ctr_diff == 0, ctr_diff
    # the production BP case, spelled out
    assert (centered_index(4, 5) / 5.0).hex() == "-0x1.999999999999ap-3"
    assert float(wrap_centered(4 / 5.0)).hex() == "-0x1.9999999999998p-3"


# --------------------------------------------------------------------------- #
# Items 4 + 5: Gamma must stay bit-for-bit; the switch is exact ==.
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("A,M", [(A_HEX, M666), (A_HS68, M511)])
def test_gamma_geometry_is_bitwise_unchanged_by_default(A, M):
    """Default construction must be BITWISE equal to the frozen expression."""
    f = Folding(A, M)
    m1, m2, m3 = diag_M(M)
    b_pc = reciprocal_lattice(primitive_cell(np.asarray(A, float), M))
    exp_frac, exp_cart = [], []
    for n1 in range(m1):
        for n2 in range(m2):
            for n3 in range(m3):
                nc = np.array([centered_index(n1, m1), centered_index(n2, m2),
                               centered_index(n3, m3)])
                frac = nc / np.array([m1, m2, m3], dtype=float)
                exp_frac.append(tuple(frac))
                exp_cart.append(tuple(frac @ b_pc))
    assert f.kfrac_pc.tobytes() == np.array(exp_frac, dtype=float).tobytes()
    assert f.kcart.tobytes() == np.array(exp_cart, dtype=float).tobytes()


def test_gamma_switch_is_exact_not_tolerance():
    """A tiny-but-nonzero K must NOT be silently treated as Gamma."""
    tiny = 1e-30
    f0 = Folding(A_HEX, M666)
    ftiny = Folding(A_HEX, M666, K_frac=(tiny, 0.0, 0.0))
    assert f0._K_is_zero is True
    assert ftiny._K_is_zero is False
    # ... and it therefore takes the offset branch (values may be equal after
    # rounding, but the branch flag is what protects the hash gate).
    assert np.allclose(ftiny.kfrac_pc, f0.kfrac_pc + np.array([tiny / 6, 0, 0]),
                       atol=1e-29)


def test_signed_zero_K_takes_the_gamma_branch_bitwise():
    """-0.0 == 0.0, so signed zeros must still hit the frozen Gamma branch."""
    f0 = Folding(A_HEX, M666)
    for K in [(-0.0, -0.0, -0.0), (0.0, -0.0, 0.0), np.array([-0.0, 0.0, -0.0])]:
        f = Folding(A_HEX, M666, K_frac=K)
        assert f._K_is_zero is True
        assert f.kfrac_pc.tobytes() == f0.kfrac_pc.tobytes()
        assert f.kcart.tobytes() == f0.kcart.tobytes()


def test_gamma_branch_has_no_negative_zeros_in_kfrac():
    f = Folding(A_HEX, M666)
    assert not np.signbit(f.kfrac_pc[0]).any()


# --------------------------------------------------------------------------- #
# The physics: binning is K-independent; only the representative moves.
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("K", [
    (0.0, 0.0, 0.0), (0.1, 0.0, 0.0), (0.5, 0.5, 0.0),
    (-0.3, 0.2, 0.0), (0.25, -0.25, 0.125), (1.7, -2.4, 0.0),
])
def test_bins_are_K_independent(K):
    miller = np.array([[0, 0, 0], [6, 6, 0], [8, -4, 3], [5, 5, -2],
                       [-7, -13, 9], [1, 0, 5], [12, 12, 0]])
    ref = bin_of_miller(miller, M666)
    f = Folding(A_HEX, M666, K_frac=K)
    assert np.array_equal(f.bins_of(miller), ref)
    # and the bin <-> array-position identity survives
    assert np.array_equal(f.bins_of(f.n_raw), np.arange(f.nk))


@pytest.mark.parametrize("K", [
    (0.1, 0.0, 0.0), (0.5, 0.5, 0.0), (-0.3, 0.2, 0.0), (1.7, -2.4, 0.4),
])
def test_offset_representative_formula(K):
    """kfrac_pc == wrap((K + n_c)/diag(M)) exactly as documented."""
    K = np.asarray(K, dtype=float)
    f = Folding(A_HEX, M666, K_frac=K)
    m = np.array([6.0, 6.0, 1.0])
    want = wrap_centered((K + f.n_centered) / m)
    assert np.array_equal(f.kfrac_pc, want)


@pytest.mark.parametrize("K", [(0.1, 0.0, 0.0), (0.5, 0.5, 0.0), (1.7, -2.4, 0.4)])
def test_finite_K_kfrac_in_window_and_kcart_consistent(K):
    f = Folding(A_HEX, M666, K_frac=K)
    assert np.all(f.kfrac_pc > -0.5) and np.all(f.kfrac_pc <= 0.5)
    b_pc = reciprocal_lattice(primitive_cell(A_HEX, M666))
    assert np.allclose(f.kcart, f.kfrac_pc @ b_pc, atol=1e-14)


def test_finite_K_points_stay_distinct_and_reduce_to_the_right_cosets():
    """The det(M) offset points are distinct and carry the right residues.

    Each folding point must sit at (K_i + n_i)/m_i for its own bin's residue
    n_i (mod m_i) -- the property that makes the mod-M bin label meaningful.
    """
    K = np.array([0.37, -0.11, 0.0])
    f = Folding(A_HEX, M666, K_frac=K)
    m = np.array([6.0, 6.0, 1.0])
    assert len({tuple(np.round(r, 12)) for r in f.kfrac_pc}) == f.nk
    for i in range(f.nk):
        resid = f.kfrac_pc[i] * m - K            # must be an integer vector...
        assert np.allclose(resid, np.round(resid), atol=1e-12)
        # ... congruent to the raw residue mod m
        assert np.all(np.mod(np.round(resid) - f.n_raw[i], m.astype(int)) == 0)


def test_K_frac_is_stored_unreduced():
    """K_frac must NOT be reduced mod 1 (item 6): the attribute keeps q."""
    K = np.array([1.7, -2.4, 0.0])
    f = Folding(A_HEX, M666, K_frac=K)
    assert np.array_equal(f.K_frac, K)


def test_integer_shift_of_K_relabels_bins_without_moving_the_point_set():
    """Item 6, stated precisely: an integer shift of K RELABELS bins.

    Adding an integer q to K_i leaves the SET of det(M) folding points invariant
    (it is a full coset of 1/m_i-spaced offsets), but it does NOT leave the
    bin -> coordinate assignment invariant unless q is a multiple of m_i: the
    coordinates are cyclically shifted by q grid steps. That is exactly why
    K_frac must not be reduced mod 1 independently of the residues -- the bin
    labels would silently move while every value-tolerance check still passed.
    """
    def sorted_points(g):
        r = np.round(g.kfrac_pc, 12)
        return r[np.lexsort((r[:, 2], r[:, 1], r[:, 0]))]

    K = np.array([0.3, 0.2, 0.0])
    f = Folding(A_HEX, M666, K_frac=K)

    # (a) a shift by a full m_i: identical point set AND identical per-bin values
    full = Folding(A_HEX, M666, K_frac=K + np.array([6.0, 6.0, 0.0]))
    assert np.allclose(f.kfrac_pc, full.kfrac_pc, atol=1e-12)

    # (b) a shift by 1: SAME point set ...
    moved = Folding(A_HEX, M666, K_frac=K + np.array([1.0, 0.0, 0.0]))
    assert np.allclose(sorted_points(f), sorted_points(moved), atol=1e-11)
    # ... but the per-bin assignment moved by one grid step, i.e. the bin labels
    # would be wrong if K's integer part were dropped without shifting residues.
    assert not np.allclose(f.kfrac_pc, moved.kfrac_pc, atol=1e-9)
    step = 1.0 / 6.0
    for i in range(f.nk):
        assert np.isclose(wrap_centered(f.kfrac_pc[i, 0] + step),
                          moved.kfrac_pc[i, 0], atol=1e-12)


# --------------------------------------------------------------------------- #
# Item 7: validation.
# --------------------------------------------------------------------------- #
def test_diag_M_rejects_non_integer_diagonal():
    """diag([1.9,1,1]) must NOT be silently truncated to (1,1,1)."""
    with pytest.raises(ValueError, match="integers"):
        diag_M(np.diag([1.9, 1.0, 1.0]))
    with pytest.raises(ValueError, match="integers"):
        diag_M(np.diag([5.5, 1.0, 1.0]))


def test_diag_M_accepts_integral_floats():
    assert diag_M(np.diag([6.0, 6.0, 1.0])) == (6, 6, 1)
    assert diag_M(np.diag([5, 1, 1])) == (5, 1, 1)


def test_diag_M_rejects_nonfinite():
    for bad in ([np.nan, 1.0, 1.0], [np.inf, 1.0, 1.0]):
        with pytest.raises(ValueError):
            diag_M(np.diag(bad))


def test_diag_M_rejects_complex():
    """np.asarray(M, dtype=float) merely WARNS and drops the imaginary part.

    So diag([1+1j, 1, 1]) used to be accepted as (1, 1, 1) -- a ComplexWarning
    (easily filtered, and invisible in a -q run) standing between the caller and
    a silently different supercell transform.
    """
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")          # no warning may substitute
        with pytest.raises(TypeError, match="must be real"):
            diag_M(np.diag([1 + 1j, 1, 1]))
        with pytest.raises(TypeError, match="must be real"):
            diag_M(np.diag(np.array([6, 6, 1], dtype=np.complex128)))
        with pytest.raises(TypeError, match="must be real"):
            diag_M(np.diag([6 + 0j, 6 + 0j, 1 + 0j]))   # zero imaginary part too


def test_diag_M_rejects_object_dtype():
    with pytest.raises(TypeError, match="numeric"):
        diag_M(np.diag(np.array([6, 6, 1], dtype=object)))


def test_diag_M_still_rejects_off_diagonal_and_nonpositive():
    with pytest.raises(NotImplementedError):
        diag_M(np.array([[6, 1, 0], [0, 6, 0], [0, 0, 1]]))
    with pytest.raises(ValueError):
        diag_M(np.diag([0, 1, 1]))
    with pytest.raises(ValueError):
        diag_M(np.diag([-6, 1, 1]))


def test_K_frac_shape_validated():
    for bad in [(0.0, 0.0), (0.0, 0.0, 0.0, 0.0), np.zeros((3, 1)), np.zeros((1, 3))]:
        with pytest.raises(ValueError, match="shape"):
            Folding(A_HEX, M666, K_frac=bad)


def test_K_frac_nan_and_inf_rejected():
    """norm(NaN) > tol is False, so NaN must be caught by isfinite, not a norm."""
    assert not (np.linalg.norm([np.nan, 0, 0]) > 1e-8)   # the old check's hole
    for bad in [(np.nan, 0.0, 0.0), (0.0, np.inf, 0.0), (0.0, 0.0, -np.inf)]:
        with pytest.raises(ValueError, match="finite"):
            Folding(A_HEX, M666, K_frac=bad)
