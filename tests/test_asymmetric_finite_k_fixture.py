"""FALSIFICATION TEST 3 -- an independent asymmetric finite-K fixture.

The fixture is built by ``tests/make_asymmetric_finite_k_wfc.py``, which imports
nothing from ``pzunfold``. EVERY expectation in this module is a closed-form
literal derived on paper (the derivation is in that module's docstring) rather
than a value produced by a pzunfold helper: a test whose expectations come out
of the code under test proves only self-consistency.

What it pins that the sum rule cannot see
-----------------------------------------
* ``xk`` and ``K_frac`` in absolute 1/Bohr vs SC-fractional (locked item 1), on
  a NON-ORTHOGONAL cell so ``solve(B.T, xk)`` and ``solve(B, xk)`` differ
  (the hand-computed transposed answer would be (0.3177, 0.40625, 0), nothing
  like the correct (0.25, 0.5, 0)).
* The coset representative ``kappa = (K + n_c)/M`` -- in particular that the
  offset is ``K/M`` and not ``K`` (locked item 5/9), on BOTH folded axes with
  DIFFERENT fold factors ``M = diag(2, 3, 1)``.
* The wrap into (-0.5, +0.5] including one exact ``+1/2`` boundary point.
* The eigenvalue row: the designed k-point is ``ik = 2`` of three rows with
  three different ladders, so the historical ``evs[0]`` would be caught
  (locked item 8).
* An asymmetric weight table: :func:`test_expected_table_rejects_relabellings`
  proves the table is not invariant under the plausible wrong bin labellings,
  so it is a real oracle and not a tautology.

WHY A REPEATED-PRIMITIVE-CELL TEST IS NOT SUFFICIENT ON ITS OWN
---------------------------------------------------------------
The obvious alternative -- run a supercell that is literally N copies of a
primitive cell and demand the unfolded weights reproduce the primitive bands --
is much weaker than it looks, and must NOT be treated as the finite-K oracle:

1. Time reversal gives E(k) = E(-k), so a SIGN error in the k-point places the
   weight at -k where the energy is identical: the comparison passes.
2. Symmetry-related bins are degenerate, so a bin PERMUTATION that maps a bin
   onto a symmetry image is invisible in the band energies.
3. Degenerate supercell eigenvectors are arbitrary unitary mixtures within the
   degenerate subspace, so an individual eigenvector need NOT carry unit weight
   in a single primitive-translation sector. Requiring that produces false
   failures; the correct comparison is between energy-resolved spectral
   functions, or sums over each degenerate subspace.

That is why the three oracles in this directory are (1) the G-sphere set
equality on real files, (2) gauge covariance, and (3) this hand-coded fixture.
"""
import numpy as np
import pytest

from pzunfold.constants import HARTREE_EV
from pzunfold.folding import Folding
from pzunfold.geometry import primitive_cell, reciprocal_lattice
from pzunfold.io.qe import QEHDF5Reader
from pzunfold.unfolder import unfold
from pzunfold.writer import write_h5, read_h5
# tests/ is on sys.path via conftest.py (see the note there).
import make_asymmetric_finite_k_wfc as gen

TWOPI = 2.0 * np.pi

# --------------------------------------------------------------------------- #
# HAND-CODED expectations. Nothing below is computed by pzunfold.
# --------------------------------------------------------------------------- #
M = np.diag([2, 3, 1])
A_SC_EXPECT = np.array([[8.0, 0.0, 0.0], [3.0, 18.0, 0.0], [0.0, 0.0, 30.0]])
A_PC_EXPECT = np.array([[4.0, 0.0, 0.0], [1.0, 6.0, 0.0], [0.0, 0.0, 30.0]])
ALAT_EXPECT = 8.0
BG_SC_EXPECT = TWOPI * np.array([[1.0 / 8.0, -1.0 / 48.0, 0.0],
                                 [0.0, 1.0 / 18.0, 0.0],
                                 [0.0, 0.0, 1.0 / 30.0]])
B_PC_EXPECT = TWOPI * np.array([[1.0 / 4.0, -1.0 / 24.0, 0.0],
                                [0.0, 1.0 / 6.0, 0.0],
                                [0.0, 0.0, 1.0 / 30.0]])

IK = 2                                        # the designed k-point (1-based)
K_FRAC_EXPECT = np.array([0.25, 0.5, 0.0])    # SC-fractional
XK_EXPECT = TWOPI * np.array([1.0 / 32.0, 13.0 / 576.0, 0.0])       # 1/Bohr
KPT_TPIBA_EXPECT = np.array([1.0 / 4.0, 13.0 / 72.0, 0.0])          # XML units

_SIXTH = 1.0 / 6.0
# bin b = n1*3 + n2; n_c = (centered_index(n1,2), centered_index(n2,3), 0);
# kappa = wrap((K + n_c)/M) with K = (0.25, 0.5, 0):
#   x: (0.25+0)/2 = 0.125          (1.25)/2 = 0.625 -> 0.625 - 1 = -0.375
#   y: (0.5+0)/3  = 1/6   (0.5+1)/3 = 0.5 (the +1/2 tie)   (0.5-1)/3 = -1/6
N_RAW_EXPECT = np.array([[0, 0, 0], [0, 1, 0], [0, 2, 0],
                         [1, 0, 0], [1, 1, 0], [1, 2, 0]])
N_CENTERED_EXPECT = np.array([[0, 0, 0], [0, 1, 0], [0, -1, 0],
                              [1, 0, 0], [1, 1, 0], [1, -1, 0]])
KFRAC_PC_EXPECT = np.array([
    [0.125, _SIXTH, 0.0],
    [0.125, 0.5, 0.0],
    [0.125, -_SIXTH, 0.0],
    [-0.375, _SIXTH, 0.0],
    [-0.375, 0.5, 0.0],
    [-0.375, -_SIXTH, 0.0],
])
KCART_EXPECT = KFRAC_PC_EXPECT @ B_PC_EXPECT
# K = 0 (ik = 1) reduces to n_c/M, the frozen Gamma branch:
KFRAC_PC_GAMMA_EXPECT = np.array([
    [0.0, 0.0, 0.0], [0.0, 1.0 / 3.0, 0.0], [0.0, -1.0 / 3.0, 0.0],
    [0.5, 0.0, 0.0], [0.5, 1.0 / 3.0, 0.0], [0.5, -1.0 / 3.0, 0.0],
])

# band x bin, from the fixture's design (see make_asymmetric_finite_k_wfc.DESIGN)
WEIGHT_EXPECT = np.array([
    [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
    [0.0, 0.5, 0.125, 0.375, 0.0, 0.0],
    [0.25, 0.0, 0.0, 0.0, 0.75, 0.0],
    [0.0625, 0.125, 0.1875, 0.25, 0.3125, 0.0625],
    [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
])
E_HARTREE_EXPECT = np.array([[-0.90, -0.70, -0.50, -0.30, -0.10],
                             [-0.85, -0.65, -0.45, -0.25, 0.05],
                             [-0.80, -0.60, -0.40, -0.20, 0.15]])
HARTREE_EV_LITERAL = 27.211386245988          # CODATA, spelled out on purpose
HOL_HARTREE_EXPECT = -0.45
VBM_INDEX = 2
BANDS = [0, 1, 2, 3, 4]


@pytest.fixture(scope="module")
def prefix(tmp_path_factory):
    return gen.build(str(tmp_path_factory.mktemp("asym")))


def _reader(prefix, ik=IK):
    return QEHDF5Reader(prefix, ik=ik)


def test_the_fixture_agrees_with_the_hand_derived_lattices(prefix):
    """The fixture's cell really is A_SC = M @ A_PC, and the bases are right."""
    r = _reader(prefix)
    np.testing.assert_allclose(r.meta.sc_cell, A_SC_EXPECT, rtol=0, atol=0)
    assert r.meta.alat == ALAT_EXPECT
    np.testing.assert_allclose(r.bg, BG_SC_EXPECT, rtol=0, atol=0)
    assert r.bg_source == "h5_MillerIndices_attrs"        # locked item 2
    np.testing.assert_allclose(primitive_cell(A_SC_EXPECT, M), A_PC_EXPECT,
                               rtol=0, atol=1e-15)
    np.testing.assert_allclose(reciprocal_lattice(A_PC_EXPECT), B_PC_EXPECT,
                               rtol=0, atol=1e-15)
    # the SC reciprocal lattice is m_i times FINER (docs/methods.md item 9)
    for i, m in enumerate((2, 3, 1)):
        np.testing.assert_allclose(B_PC_EXPECT[i], m * BG_SC_EXPECT[i],
                                   rtol=0, atol=1e-15)


def test_reader_recovers_hand_coded_xk_and_K_frac(prefix):
    r = _reader(prefix)
    np.testing.assert_allclose(r.meta.xk, XK_EXPECT, rtol=0, atol=1e-15)
    np.testing.assert_allclose(r.k_xml_tpiba, KPT_TPIBA_EXPECT, rtol=0, atol=1e-15)
    np.testing.assert_allclose(r.meta.K_frac, K_FRAC_EXPECT, rtol=0, atol=1e-15)
    assert not np.signbit(r.meta.K_frac).any()

    # NEGATIVE CONTROLS: the wrong conversions give demonstrably other answers.
    transposed = np.linalg.solve(np.asarray(r.bg, float), r.meta.xk)
    np.testing.assert_allclose(transposed, [0.3177083333333333, 0.40625, 0.0],
                               rtol=0, atol=1e-12)        # hand-computed
    assert not np.allclose(transposed, K_FRAC_EXPECT, atol=1e-6)
    tpiba_bug = np.linalg.solve(np.asarray(r.bg, float).T,
                                r.meta.xk * (TWOPI / ALAT_EXPECT))
    assert not np.allclose(tpiba_bug, K_FRAC_EXPECT, atol=1e-6)
    assert not np.allclose(-r.meta.K_frac, K_FRAC_EXPECT, atol=1e-6)


@pytest.mark.parametrize("ik", [1, 2, 3])
def test_reader_selects_the_designed_eigenvalue_row(prefix, ik):
    """Locked item 8: ik drives the XML row, not evs[0]."""
    assert HARTREE_EV == HARTREE_EV_LITERAL
    r = _reader(prefix, ik=ik)
    want = E_HARTREE_EXPECT[ik - 1] * HARTREE_EV_LITERAL
    np.testing.assert_allclose(r.eigenvalues_eV, want, rtol=1e-15, atol=0)
    if ik != 1:
        assert not np.allclose(r.eigenvalues_eV,
                               E_HARTREE_EXPECT[0] * HARTREE_EV_LITERAL,
                               atol=1e-9), "read row 0 instead of row ik-1"
    # e_vbm_eV must come from the SAME row ...
    assert r.e_vbm_eV(VBM_INDEX) == pytest.approx(
        E_HARTREE_EXPECT[ik - 1][VBM_INDEX] * HARTREE_EV_LITERAL, rel=1e-15)
    # ... and fall back to the global highestOccupiedLevel out of range
    assert r.e_vbm_eV(99) == pytest.approx(
        HOL_HARTREE_EXPECT * HARTREE_EV_LITERAL, rel=1e-15)


def test_folding_matches_hand_coded_kfrac_pc_and_kcart(prefix):
    r = _reader(prefix)
    f = Folding(r.meta.sc_cell, M, K_frac=r.meta.K_frac)
    assert f.nk == 6 and f._K_is_zero is False
    np.testing.assert_array_equal(f.n_raw, N_RAW_EXPECT)
    np.testing.assert_array_equal(f.n_centered, N_CENTERED_EXPECT)
    np.testing.assert_array_equal(f.bin_n1n2, N_RAW_EXPECT[:, :2])
    # BITWISE: with this cell and K every expected value is exact in binary, so
    # the offset formula is pinned to the last bit, not to a tolerance.
    assert f.kfrac_pc.tobytes() == KFRAC_PC_EXPECT.tobytes(), (
        f"kfrac_pc\n{f.kfrac_pc}\n!= hand-coded\n{KFRAC_PC_EXPECT}")
    np.testing.assert_allclose(f.kcart, KCART_EXPECT, rtol=0, atol=1e-15)
    # the documented window, and the +1/2 tie resolved POSITIVE
    assert np.all(f.kfrac_pc > -0.5) and np.all(f.kfrac_pc <= 0.5)
    assert f.kfrac_pc[1, 1] == 0.5 and f.kfrac_pc[4, 1] == 0.5
    assert not np.signbit(f.kfrac_pc[:, 2]).any()          # no -0.0 in z
    # K_frac is stored UNREDUCED (locked item 3/6)
    np.testing.assert_allclose(f.K_frac, K_FRAC_EXPECT, rtol=0, atol=1e-15)

    # NEGATIVE CONTROL: applying the offset as K instead of K/diag(M) -- the
    # roadmap's ambiguous "K_frac + residue/M" reading -- gives another table.
    bad = np.array([K_FRAC_EXPECT + nc / np.array([2.0, 3.0, 1.0])
                    for nc in N_CENTERED_EXPECT])
    bad -= np.ceil(bad - 0.5)
    assert not np.allclose(bad, KFRAC_PC_EXPECT, atol=1e-9), (
        "the SC-fractional and PC-fractional offsets coincide for this case, "
        "so it cannot discriminate them")


def test_weights_match_the_hand_coded_asymmetric_table(prefix):
    r = _reader(prefix)
    f = Folding(r.meta.sc_cell, M, K_frac=r.meta.K_frac)
    res = unfold(r, f, bands=BANDS, vbm_index=VBM_INDEX)
    np.testing.assert_allclose(res.weight, WEIGHT_EXPECT, rtol=0, atol=1e-14)
    np.testing.assert_allclose(res.weight.sum(axis=1), 1.0, rtol=0, atol=1e-14)
    assert res.weight_sz is None            # npol = 1
    np.testing.assert_allclose(
        res.energy, E_HARTREE_EXPECT[IK - 1] * HARTREE_EV_LITERAL, rtol=1e-15)
    assert res.e_vbm_eV == pytest.approx(
        E_HARTREE_EXPECT[IK - 1][VBM_INDEX] * HARTREE_EV_LITERAL, rel=1e-15)


def test_expected_table_rejects_relabellings():
    """Meta-test: the oracle has teeth.

    Every plausible wrong bin labelling must change the expected table --
    otherwise 'weights match' would be satisfiable by a broken implementation.
    Pure numpy, no fixture needed.
    """
    b = np.arange(6).reshape(2, 3)                     # b[n1, n2]
    perms = {
        "n1 flipped": b[::-1, :],
        "n2 negated (n2 -> -n2 mod 3)": b[:, [0, 2, 1]],
        "n2 shifted by 1": b[:, [1, 2, 0]],
        "n2 shifted by 2": b[:, [2, 0, 1]],
        "bins reversed": np.arange(6)[::-1].reshape(2, 3),
        "n1 flipped and n2 negated": b[::-1][:, [0, 2, 1]],
    }
    for name, p in perms.items():
        pf = p.ravel()
        assert not np.allclose(WEIGHT_EXPECT[:, pf], WEIGHT_EXPECT, atol=1e-12), (
            f"the weight table is invariant under '{name}': it cannot detect it")
        assert not np.allclose(KFRAC_PC_EXPECT[pf], KFRAC_PC_EXPECT, atol=1e-12)


def test_weights_are_K_independent_but_the_geometry_is_not(prefix):
    """The bins do not depend on K; only the coset representative moves.

    The three wfc files carry byte-identical ``evc``, so the weight tables must
    be identical while ``kfrac_pc`` must differ -- including for ik=1, which is
    exactly Gamma and must take the frozen branch.
    """
    tables, geoms = [], []
    for ik in (1, 2, 3):
        r = _reader(prefix, ik=ik)
        f = Folding(r.meta.sc_cell, M, K_frac=r.meta.K_frac)
        assert f._K_is_zero is (ik == 1)
        res = unfold(r, f, bands=BANDS, vbm_index=VBM_INDEX)
        tables.append(res.weight)
        geoms.append(f.kfrac_pc)
    assert tables[0].tobytes() == tables[1].tobytes() == tables[2].tobytes()
    np.testing.assert_allclose(tables[1], WEIGHT_EXPECT, rtol=0, atol=1e-14)
    # ik = 1 is Gamma: the frozen n_c/M table, hand-coded
    np.testing.assert_allclose(geoms[0], KFRAC_PC_GAMMA_EXPECT, rtol=0, atol=1e-15)
    # every zero on the Gamma branch must be a POSITIVE zero (locked item 4);
    # the genuinely negative entries (-1/3) of course keep their sign
    assert not np.signbit(geoms[0][geoms[0] == 0.0]).any()
    for i, j in ((0, 1), (0, 2), (1, 2)):
        assert not np.allclose(geoms[i], geoms[j], atol=1e-9)


def test_written_file_carries_the_hand_coded_finite_K_geometry(prefix, tmp_path):
    r = _reader(prefix)
    f = Folding(r.meta.sc_cell, M, K_frac=r.meta.K_frac)
    res = unfold(r, f, bands=BANDS, vbm_index=VBM_INDEX)
    out = str(tmp_path / "asym_finite_k.h5")
    write_h5(res, out)
    got = read_h5(out)
    np.testing.assert_allclose(got["attrs"]["K_frac"], K_FRAC_EXPECT,
                               rtol=0, atol=1e-15)
    assert not np.signbit(got["attrs"]["K_frac"]).any()
    np.testing.assert_array_equal(got["attrs"]["M"], M)
    assert got["kfrac_pc"].tobytes() == KFRAC_PC_EXPECT.tobytes()
    np.testing.assert_allclose(got["kcart"], KCART_EXPECT, rtol=0, atol=1e-15)
    np.testing.assert_allclose(got["weight"], WEIGHT_EXPECT, rtol=0, atol=1e-14)
    np.testing.assert_array_equal(got["bin_n1n2"], N_RAW_EXPECT[:, :2])
    assert got["attrs"]["alat_bohr"] == ALAT_EXPECT
    assert got["attrs"]["e_vbm_eV"] == pytest.approx(
        E_HARTREE_EXPECT[IK - 1][VBM_INDEX] * HARTREE_EV_LITERAL, rel=1e-15)
