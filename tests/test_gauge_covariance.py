"""FALSIFICATION TEST 2 -- gauge covariance under (K, n) -> (K + q, n - q).

The physics
-----------
A plane wave of the supercell calculation is labelled by the pair (K, n): its
momentum is ``K + n`` in SC-fractional units, i.e. ``(K_i + n_i)/m_i`` in
PC-fractional units. For any INTEGER vector q the relabelling

    K -> K + q        n -> n - q

is a pure change of bookkeeping: every plane wave keeps its momentum, its
coefficient and its energy. It is the same physical state described twice.
Therefore the map

    PC k-point  ->  weight

must come out IDENTICAL from the two descriptions after canonicalisation. The
bin LABELS must permute (``n mod m`` shifts by ``-q``) and the folding points
must permute with them, in lockstep.

What it falsifies
-----------------
This is the direct oracle for locked item 6: ``K_frac`` must NOT be reduced
mod 1. With ``K_i = q_i + f_i`` and ``n_i = m_i p_i + r_i``,

    kappa_i = p_i + (q_i + r_i + f_i)/m_i

so dropping ``q`` without cyclically shifting ``r -> (r + q) mod m_i``
relabels every bin by ``q`` grid steps: the weights land on the wrong
k-points while every sum rule, every norm and every "weights in [0,1]" check
still passes. :func:`test_mod1_reduction_of_K_is_caught` performs exactly that
bug and requires this module to notice it, so the oracle is demonstrated to
have teeth rather than merely being green.

The two descriptions are built as two k-points of ONE synthetic save, which
also exercises the ik threading: ik=1 carries (K, n), ik=2 carries (K+q, n-q)
with byte-identical ``evc``.

Why points are matched MODULO 1
------------------------------
The two descriptions must agree on the set of PC k-points, and each point must
lie in the documented half-open window -- both asserted below. They need not
agree on which BOUNDARY representative they pick when a point falls exactly on
|1/2|: K arrives from ``solve(B.T, xk)``, so the two descriptions can differ by
1 ulp there and land on opposite edges of a half-open window. That ambiguity is
intrinsic to any half-open canonicalisation, is pinned separately by
``test_folding_finite_k.py``, and is NOT what this test is about. So matching is
modulo 1, and any full-lattice-vector shift is then required to occur ONLY at an
exact |1/2| boundary -- a systematic offset is still a failure.
"""
import numpy as np
import pytest
import h5py

from pzunfold.folding import Folding
from pzunfold.geometry import primitive_cell, reciprocal_lattice
from pzunfold.io.qe import QEHDF5Reader
from pzunfold.unfolder import unfold
# tests/ is on sys.path via conftest.py (see the note there).
from test_qe_reader_finite_k import _make_save, B_CELL, ALAT, TWOPI

BANDS = [0, 1, 2, 3, 4, 5, 6, 7]

# (M, q, K). q is nonzero on the folded axes and never a multiple of the
# corresponding m_i, so the induced bin permutation is nontrivial.
CASES = [
    (np.diag([2, 3, 1]), np.array([1, -2, 0]), np.array([0.2, 0.4, 0.0])),
    (np.diag([6, 6, 1]), np.array([3, 1, 0]), np.array([0.1, -0.3, 0.0])),
    # production BP's shape: only one folded axis
    (np.diag([5, 1, 1]), np.array([2, 0, 0]), np.array([0.05, 0.0, 0.0])),
    # K OUTSIDE the first BZ (the unreduced case) and landing on the
    # (-0.5, +0.5] boundary: (1.0 + 0)/2 = +0.5 is the tie wrap_centered sends
    # POSITIVE.
    (np.diag([2, 2, 1]), np.array([1, 1, 0]), np.array([1.0, 0.5, 0.0])),
]
IDS = ["M231_q1m20", "M661_q310", "M511_q200", "M221_tie_K_outside_BZ"]


def _build_pair(tmp_path, K, q, name):
    """One save with ik=1 -> (K, n) and ik=2 -> (K + q, n - q), same evc."""
    kpts_tpiba = [(K @ B_CELL) / (TWOPI / ALAT),
                  ((K + q) @ B_CELL) / (TWOPI / ALAT)]
    pfx = _make_save(tmp_path, kpts_tpiba, name=name)
    with h5py.File(pfx + ".save/wfc2.hdf5", "r+") as f:
        mi = f["MillerIndices"]
        shifted = mi[()].astype(np.int64) - np.asarray(q, dtype=np.int64)
        assert np.abs(shifted).max() < 2 ** 31
        mi[...] = shifted.astype(mi.dtype)
    return pfx


def _match_points(f1, f2, tol=1e-12):
    """Permutation p with ``f2[p[i]] == f1[i] (mod 1)``, plus the shift used.

    Returns ``(p, shift)`` where ``shift = f1 - f2[p]`` rounded to integers.
    Asserts the matching is a bijection, i.e. that the two descriptions really
    do span the same set of PC k-points.
    """
    f1, f2 = np.asarray(f1, float), np.asarray(f2, float)
    assert f1.shape == f2.shape
    diff = f1[:, None, :] - f2[None, :, :]
    d = np.abs(diff - np.round(diff)).max(axis=2)        # distance modulo 1
    p = d.argmin(axis=1)
    worst = d[np.arange(len(p)), p].max()
    assert worst < tol, (
        "the two gauge descriptions do not span the same set of PC k-points "
        f"(worst mod-1 nearest-neighbour distance {worst:.3e})")
    assert sorted(p.tolist()) == list(range(len(p))), (
        "point matching is not a bijection: the folding point sets differ")
    shift = f1 - f2[p]
    assert np.abs(shift - np.round(shift)).max() < tol
    return p, np.round(shift).astype(int)


@pytest.mark.parametrize("M,q,K", CASES, ids=IDS)
def test_reader_does_not_reduce_K_mod_1(tmp_path, M, q, K):
    """The reader must hand back K + q, not (K + q) mod 1."""
    pfx = _build_pair(tmp_path, K, q, "gauge_rd")
    a = QEHDF5Reader(pfx, ik=1)
    b = QEHDF5Reader(pfx, ik=2)
    np.testing.assert_allclose(a.meta.K_frac, K, rtol=0, atol=1e-12)
    np.testing.assert_allclose(b.meta.K_frac, K + q, rtol=0, atol=1e-12)
    reduced = (K + q) - np.floor(K + q)
    assert not np.allclose(b.meta.K_frac, reduced, atol=1e-9), (
        "K_frac was wrapped into [0,1): the SC k-point label was destroyed")


@pytest.mark.parametrize("M,q,K", CASES, ids=IDS)
def test_the_two_descriptions_are_the_same_physics(tmp_path, M, q, K):
    """Verify the premise: same momenta, same coefficients, different labels."""
    pfx = _build_pair(tmp_path, K, q, "gauge_phys")
    a = QEHDF5Reader(pfx, ik=1)
    b = QEHDF5Reader(pfx, ik=2)
    # momenta: xk + G agree to round-off (absolute 1/Bohr)
    ka = a.meta.xk + a.miller @ np.asarray(a.bg, float)
    kb = b.meta.xk + b.miller @ np.asarray(b.bg, float)
    assert np.abs(ka - kb).max() < 1e-12
    # SC-fractional form: K + n is the invariant
    assert np.abs((a.meta.K_frac + a.miller)
                  - (b.meta.K_frac + b.miller)).max() < 1e-12
    # coefficients: byte-identical, so any weight difference is pure labelling
    assert a.coeffs(BANDS).tobytes() == b.coeffs(BANDS).tobytes()
    # ... and the labels really did move
    m = np.diag(M)
    assert not np.array_equal(np.mod(a.miller, m), np.mod(b.miller, m)), (
        "q leaves every residue unchanged: this case cannot detect anything")


@pytest.mark.parametrize("M,q,K", CASES, ids=IDS)
def test_point_to_weight_map_is_gauge_invariant(tmp_path, M, q, K):
    """THE oracle: identical weight-per-PC-k-point from both descriptions."""
    pfx = _build_pair(tmp_path, K, q, "gauge_map")
    a = QEHDF5Reader(pfx, ik=1)
    b = QEHDF5Reader(pfx, ik=2)
    fa = Folding(a.meta.sc_cell, M, K_frac=a.meta.K_frac)
    fb = Folding(b.meta.sc_cell, M, K_frac=b.meta.K_frac)
    ra = unfold(a, fa, bands=BANDS, vbm_index=0)
    rb = unfold(b, fb, bands=BANDS, vbm_index=0)

    # both must honour the documented window
    for f in (fa, fb):
        assert np.all(f.kfrac_pc > -0.5) and np.all(f.kfrac_pc <= 0.5)

    p, shift = _match_points(fa.kfrac_pc, fb.kfrac_pc)
    # a full-lattice-vector shift is tolerated ONLY at an exact |1/2| boundary
    at_boundary = np.isclose(np.abs(fa.kfrac_pc), 0.5, rtol=0, atol=1e-9)
    assert np.all(np.abs(shift) <= 1)
    assert not np.any(shift[~at_boundary]), (
        "the two descriptions differ by a reciprocal lattice vector away from "
        f"the BZ boundary:\nshift=\n{shift}\nkfrac_pc=\n{fa.kfrac_pc}")

    # THE assertion. Bitwise, not merely close: the plane waves of a bin are the
    # same array entries in the same order in both descriptions, so bincount
    # accumulates them identically. Any difference is a labelling defect.
    assert rb.weight[:, p].tobytes() == ra.weight.tobytes(), (
        "weight-per-k-point differs between two descriptions of the SAME state")
    assert (ra.weight_sz is None) == (rb.weight_sz is None)
    if ra.weight_sz is not None:
        assert rb.weight_sz[:, p].tobytes() == ra.weight_sz.tobytes()
    # the Cartesian points must agree too (again modulo the boundary shift)
    b_pc = reciprocal_lattice(primitive_cell(a.meta.sc_cell, M))
    np.testing.assert_allclose(fb.kcart[p] + shift @ b_pc, fa.kcart,
                               rtol=0, atol=1e-10)

    # The permutation must be NONTRIVIAL, else the test could pass without the
    # bin labels ever having moved.
    assert not np.array_equal(p, np.arange(fa.nk)), (
        "bins did not permute: this case cannot detect a relabelling bug")


@pytest.mark.parametrize("M,q,K", CASES, ids=IDS)
def test_mod1_reduction_of_K_is_caught(tmp_path, M, q, K):
    """NEGATIVE CONTROL: perform the illegal reduction and require detection.

    The bug: reduce ``K_frac`` into [0,1) while leaving the Miller indices (and
    therefore the residues) alone. Every sum rule still holds; the weights are
    simply attached to the wrong k-points. Without this branch the test above
    would be worthless.
    """
    pfx = _build_pair(tmp_path, K, q, "gauge_bug")
    a = QEHDF5Reader(pfx, ik=1)
    b = QEHDF5Reader(pfx, ik=2)
    fa = Folding(a.meta.sc_cell, M, K_frac=a.meta.K_frac)
    ra = unfold(a, fa, bands=BANDS, vbm_index=0)

    K_bug = b.meta.K_frac - np.floor(b.meta.K_frac)      # the illegal mod 1
    assert not np.allclose(K_bug, b.meta.K_frac, atol=1e-9)
    f_bug = Folding(b.meta.sc_cell, M, K_frac=K_bug)
    r_bug = unfold(b, f_bug, bands=BANDS, vbm_index=0)

    # the sum rule is blind to the bug -- that is the whole problem
    np.testing.assert_allclose(r_bug.weight.sum(axis=1), 1.0, atol=1e-12)

    # ... but the point -> weight map is not
    diff = fa.kfrac_pc[:, None, :] - f_bug.kfrac_pc[None, :, :]
    d = np.abs(diff - np.round(diff)).max(axis=2)
    pb = d.argmin(axis=1)
    aligned = (d[np.arange(len(pb)), pb].max() < 1e-12
               and sorted(pb.tolist()) == list(range(len(pb))))
    detected = (not aligned
                or not np.allclose(r_bug.weight[:, pb], ra.weight, atol=1e-9))
    assert detected, (
        "the mod-1 reduction was NOT detected: this metamorphic case is blind "
        "and must be replaced by one whose weights are not invariant under the "
        "induced bin permutation")
