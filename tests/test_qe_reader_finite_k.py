"""QEHDF5Reader: k-point units, primary reciprocal basis, and ik threading.

Covers locked items 1 (units), 2 (primary basis from the MillerIndices dataset),
4 (literal +0.0 at Gamma), 7 (xk validation) and 8 (one ik convention, threaded
through all four consumers).

Fixtures are built here rather than committed: the shipped synthetic fixture is
single-k and carries no bg/ik/gamma_only attributes, and regenerating it would
change bytes other tests depend on.
"""
import shutil

import numpy as np
import h5py
import pytest

from pzunfold.io.qe import QEHDF5Reader, NonGammaError
from pzunfold.geometry import reciprocal_lattice
from test_qe_reader import FIX          # tests/ is on sys.path via conftest.py

TWOPI = 2.0 * np.pi
ALAT = 6.1506580667
A_CELL = np.array([
    [6.1506580667, 0.0, 0.0],
    [-3.0722567767, 5.3213048317, 0.0],
    [0.0, 0.0, 56.6917837400],
])
B_CELL = reciprocal_lattice(A_CELL)


def _xml(kpts_tpiba, nbnd=8, alat=ALAT, gamma_only=".FALSE."):
    """A data-file-schema.xml with one <ks_energies> block per k-point.

    Each block gets a DISTINCT eigenvalue ladder (offset by the k index) so a
    test can prove which row was actually read.
    """
    blocks = []
    for i, k in enumerate(kpts_tpiba):
        eig = " ".join(f"{-0.5 + 0.1 * b + 10.0 * i:.10f}" for b in range(nbnd))
        blocks.append(
            f"      <ks_energies>\n"
            f"        <k_point>{k[0]:.10f} {k[1]:.10f} {k[2]:.10f}</k_point>\n"
            f"        <eigenvalues>{eig}</eigenvalues>\n"
            f"      </ks_energies>"
        )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n<espresso>\n  <output>\n'
        f'    <atomic_structure alat="{alat:.10f}">\n      <cell>\n'
        f'        <a1>{A_CELL[0,0]:.10f} {A_CELL[0,1]:.10f} {A_CELL[0,2]:.10f}</a1>\n'
        f'        <a2>{A_CELL[1,0]:.10f} {A_CELL[1,1]:.10f} {A_CELL[1,2]:.10f}</a2>\n'
        f'        <a3>{A_CELL[2,0]:.10f} {A_CELL[2,1]:.10f} {A_CELL[2,2]:.10f}</a3>\n'
        '      </cell>\n    </atomic_structure>\n    <basis_set>\n'
        f'      <gamma_only>{gamma_only}</gamma_only>\n    </basis_set>\n'
        '    <band_structure>\n' + "\n".join(blocks) + '\n'
        '      <highestOccupiedLevel>-0.5000000000</highestOccupiedLevel>\n'
        '    </band_structure>\n  </output>\n</espresso>\n'
    )


def _make_save(tmp_path, kpts_tpiba, *, name="k", with_bg=True, with_ik=True,
               h5_gamma_only=".FALSE.", xml_gamma_only=".FALSE.",
               xk_override=None, ik_attr_override=None):
    """Build <tmp>/<name>.save with one wfc<i>.hdf5 per k-point. Returns prefix."""
    save = tmp_path / f"{name}.save"
    save.mkdir()
    (save / "data-file-schema.xml").write_text(
        _xml(kpts_tpiba, gamma_only=xml_gamma_only))
    for i, k in enumerate(kpts_tpiba, start=1):
        dst = save / f"wfc{i}.hdf5"
        shutil.copy(FIX + ".save/wfc1.hdf5", dst)
        xk = np.asarray(k, dtype=float) * (TWOPI / ALAT)
        with h5py.File(dst, "r+") as f:
            f.attrs["xk"] = xk if xk_override is None else np.asarray(xk_override)
            if with_ik:
                f.attrs["ik"] = i if ik_attr_override is None else ik_attr_override
            if h5_gamma_only is not None:
                f.attrs["gamma_only"] = np.bytes_(h5_gamma_only)
            if with_bg:
                for j in (1, 2, 3):
                    f["MillerIndices"].attrs[f"bg{j}"] = B_CELL[j - 1]
    return str(save)[: -len(".save")]


# --------------------------------------------------------------------------- #
# Item 1: xk is ABSOLUTE 1/Bohr. K_frac = solve(B.T, xk) = (A @ xk)/(2 pi).
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("k_tpiba", [
    (0.05, 0.0, 0.0), (0.275, 0.70041415, 0.0), (0.5, 0.0, 0.0), (-0.1, 0.2, 0.0),
])
def test_kfrac_from_absolute_xk(tmp_path, k_tpiba):
    pfx = _make_save(tmp_path, [k_tpiba])
    r = QEHDF5Reader(pfx)
    xk = np.asarray(k_tpiba, float) * (TWOPI / ALAT)
    assert np.allclose(r.meta.xk, xk, atol=0)
    want = np.linalg.solve(B_CELL.T, xk)
    assert np.allclose(r.meta.K_frac, want, rtol=0, atol=1e-14)
    # the documented equivalent form
    assert np.allclose(r.meta.K_frac, (A_CELL @ xk) / TWOPI, atol=1e-14)


def test_the_wrong_tpiba_conversion_is_not_used(tmp_path):
    """Guards against reintroducing `xk * 2*pi/alat` (the falsified premise).

    Built the other way round: start from a KNOWN SC-fractional K, synthesise the
    absolute xk QE would store for it, and require the reader to recover exactly
    that K. Applying the extra 2*pi/alat factor inflates the answer by ~1.02 here
    (2*pi/6.15) and must not happen.
    """
    K_true = np.array([0.25, -0.5, 0.0])
    xk = K_true @ B_CELL                      # absolute 1/Bohr, as QE stores it
    k_tpiba = xk / (TWOPI / ALAT)             # what the XML carries
    pfx = _make_save(tmp_path, [k_tpiba])
    r = QEHDF5Reader(pfx)
    assert np.allclose(r.meta.xk, xk, atol=1e-15)
    assert np.allclose(r.meta.K_frac, K_true, rtol=0, atol=1e-14)
    wrong = np.linalg.solve(B_CELL.T, r.meta.xk * (TWOPI / ALAT))
    assert not np.allclose(r.meta.K_frac, wrong, atol=1e-6)
    assert np.allclose(wrong, K_true * (TWOPI / ALAT), atol=1e-12)  # the inflation


def test_xml_tpiba_and_h5_xk_relation_is_asserted(tmp_path):
    """An xk inconsistent with the XML k_point must be rejected, not averaged."""
    pfx = _make_save(tmp_path, [(0.05, 0.0, 0.0)],
                     xk_override=[0.05, 0.0, 0.0])   # tpiba value left unscaled
    with pytest.raises(ValueError, match="k-point mismatch"):
        QEHDF5Reader(pfx)


# --------------------------------------------------------------------------- #
# Item 2: primary basis from the SAME dataset as the Miller indices.
# --------------------------------------------------------------------------- #
def test_primary_basis_is_read_from_millerindices_attrs(tmp_path):
    pfx = _make_save(tmp_path, [(0.1, 0.0, 0.0)])
    r = QEHDF5Reader(pfx)
    assert r.bg_source == "h5_MillerIndices_attrs"
    assert np.array_equal(r.bg, B_CELL)


def test_xml_cell_fallback_is_allowed_ONLY_at_exact_gamma(tmp_path):
    """Legacy compatibility, and only where it is provably harmless.

    At exactly-zero xk, K_frac is the literal +0.0 triple whichever basis is
    used, so the XML cell cannot corrupt a k-point label -- and the shipped
    pre-finite-k fixtures carry no bg attrs, so the fallback must stay.
    """
    pfx = _make_save(tmp_path, [(0.0, 0.0, 0.0)], with_bg=False, name="g0")
    r = QEHDF5Reader(pfx)
    assert r.bg_source == "xml_cell"
    assert np.allclose(r.bg, B_CELL)
    assert np.array_equal(r.meta.K_frac, np.zeros(3))


@pytest.mark.parametrize("k_tpiba", [
    (0.1, 0.0, 0.0), (0.0, 0.0, 1e-12), (-0.25, 0.5, 0.0),
])
def test_xml_cell_fallback_is_REFUSED_at_finite_K(tmp_path, k_tpiba):
    """Locked item 2 must not be bypassable by simply omitting bg.

    Previously any file without bg attrs silently derived K_frac from the XML
    cell, at ANY k-point -- which discards the proof that xk and MillerIndices
    share one basis and replaces it with an assumption. At finite K that
    assumption is load-bearing, so the read must fail rather than guess.
    """
    pfx = _make_save(tmp_path, [k_tpiba], with_bg=False, name="nofb")
    with pytest.raises(ValueError, match="no MillerIndices bg1/bg2/bg3"):
        QEHDF5Reader(pfx)


@pytest.mark.parametrize("keep", [(1,), (2,), (3,), (1, 2), (1, 3), (2, 3)])
@pytest.mark.parametrize("k_tpiba", [(0.0, 0.0, 0.0), (0.1, 0.0, 0.0)])
def test_partial_bg_attrs_are_rejected_outright(tmp_path, keep, k_tpiba):
    """All three or none -- including at Gamma, where nothing else would notice.

    A partial set is corruption, not a legacy file. Treating it as "absent" (the
    previous behaviour: ``if all(...) else None``) silently swaps in a different
    reciprocal basis on the strength of a file that is already known to be
    malformed.
    """
    pfx = _make_save(tmp_path, [k_tpiba], name=f"part{''.join(map(str, keep))}"
                                               f"{'g' if k_tpiba[0] == 0 else 'k'}")
    with h5py.File(pfx + ".save/wfc1.hdf5", "r+") as f:
        for j in (1, 2, 3):
            if j not in keep:
                del f["MillerIndices"].attrs[f"bg{j}"]
    with pytest.raises(ValueError, match="PARTIAL reciprocal basis"):
        QEHDF5Reader(pfx)


def test_bg_is_cross_checked_with_allclose_not_byte_equality(tmp_path):
    """A last-bit perturbation must PASS (allclose); a real disagreement must FAIL."""
    pfx = _make_save(tmp_path, [(0.1, 0.0, 0.0)], name="eps")
    with h5py.File(pfx + ".save/wfc1.hdf5", "r+") as f:
        perturbed = B_CELL.copy()
        perturbed[0, 0] = np.nextafter(perturbed[0, 0], np.inf)
        f["MillerIndices"].attrs["bg1"] = perturbed[0]
    r = QEHDF5Reader(pfx)                      # tolerated
    assert not np.array_equal(r.bg, B_CELL)    # ... and genuinely not byte-equal
    assert np.allclose(r.bg, B_CELL)

    bad = _make_save(tmp_path, [(0.1, 0.0, 0.0)], name="bad")
    with h5py.File(bad + ".save/wfc1.hdf5", "r+") as f:
        f["MillerIndices"].attrs["bg2"] = B_CELL[1] * 2.0
    with pytest.raises(ValueError, match="disagree with the XML cell"):
        QEHDF5Reader(bad)


# --------------------------------------------------------------------------- #
# Item 4: Gamma yields a LITERAL +0.0 triple, not a solve result.
# --------------------------------------------------------------------------- #
def test_gamma_kfrac_is_literal_positive_zero(tmp_path):
    pfx = _make_save(tmp_path, [(0.0, 0.0, 0.0)])
    r = QEHDF5Reader(pfx)
    assert np.array_equal(r.meta.K_frac, np.zeros(3))
    assert not np.signbit(r.meta.K_frac).any(), "signed zero leaked into K_frac"
    assert r.meta.K_frac.tobytes() == np.zeros(3).tobytes()


def test_negative_zero_xk_still_yields_positive_zero_kfrac(tmp_path):
    pfx = _make_save(tmp_path, [(0.0, 0.0, 0.0)], xk_override=[-0.0, -0.0, -0.0])
    r = QEHDF5Reader(pfx)
    assert not np.signbit(r.meta.K_frac).any()
    assert r.meta.K_frac.tobytes() == np.zeros(3).tobytes()


def test_finite_K_kfrac_has_no_negative_zeros(tmp_path):
    pfx = _make_save(tmp_path, [(0.0, 0.3, 0.0)])
    r = QEHDF5Reader(pfx)
    assert not np.signbit(r.meta.K_frac).any()


# --------------------------------------------------------------------------- #
# Item 8: ONE ik convention (1-based), threaded through ALL FOUR consumers.
# --------------------------------------------------------------------------- #
KPTS = [(0.0, 0.0, 0.0), (0.1, 0.0, 0.0), (0.2, 0.0, 0.0), (0.3, 0.1, 0.0)]


@pytest.mark.parametrize("ik", [1, 2, 3, 4])
def test_ik_drives_all_four_consumers(tmp_path, ik):
    pfx = _make_save(tmp_path, KPTS)
    r = QEHDF5Reader(pfx, ik=ik)
    row = ik - 1
    # (1) the filename
    assert r._wfc.endswith(f"wfc{ik}.hdf5")
    assert r.ik == ik and r.ik_row == row
    # (2) the XML eigenvalue row -- _xml() offsets each block by 10*row Hartree
    ev = r.eigenvalues_eV
    assert np.isclose(ev[0], (-0.5 + 10.0 * row) * 27.211386245988, rtol=1e-12), \
        f"ik={ik} read the wrong eigenvalue row"
    # (3) the XML k-point, and hence K_frac
    assert np.allclose(r.k_xml_tpiba, KPTS[row], atol=1e-12)
    want = np.linalg.solve(B_CELL.T, np.asarray(KPTS[row], float) * (TWOPI / ALAT))
    assert np.allclose(r.meta.K_frac, want, atol=1e-14)
    # (4) e_vbm_eV
    assert np.isclose(r.e_vbm_eV(0), ev[0], rtol=0, atol=0)
    assert np.isclose(r.e_vbm_eV(3), ev[3], rtol=0, atol=0)


def test_ik_default_is_one_and_matches_explicit(tmp_path):
    pfx = _make_save(tmp_path, KPTS)
    a, b = QEHDF5Reader(pfx), QEHDF5Reader(pfx, ik=1)
    assert a.ik == b.ik == 1 and a.ik_row == 0
    assert np.array_equal(a.eigenvalues_eV, b.eigenvalues_eV)


def test_wfc3_does_not_get_wfc1_energies(tmp_path):
    """The exact latent bug this threading exists to prevent."""
    pfx = _make_save(tmp_path, KPTS)
    r1, r3 = QEHDF5Reader(pfx, ik=1), QEHDF5Reader(pfx, ik=3)
    assert not np.allclose(r1.eigenvalues_eV, r3.eigenvalues_eV)
    assert r1.e_vbm_eV(0) != r3.e_vbm_eV(0)
    assert not np.allclose(r1.meta.K_frac, r3.meta.K_frac)


def test_ik_is_rejected_when_below_one(tmp_path):
    pfx = _make_save(tmp_path, KPTS)
    for bad in (0, -1):
        with pytest.raises(ValueError, match="1-based"):
            QEHDF5Reader(pfx, ik=bad)


@pytest.mark.parametrize("bad", [1.9, 2.0, "2", "1", np.float64(2.0), 1.0, None,
                                 [2], (1,), np.array([2])])
def test_ik_must_be_a_genuine_integer(tmp_path, bad):
    """``int(ik)`` truncated, parsed and coerced; ``operator.index`` does not.

    ``int(1.9) == 1`` and ``int("2") == 2`` both select a DIFFERENT k-point than
    the caller named, and nothing downstream can notice: the filename, the HDF5
    ``ik`` attribute and the XML row would all agree with each other on the
    wrong index. Floats are rejected even when integral (2.0), because
    accepting them is what makes 1.9 look like a rounding question rather than
    a type error.
    """
    pfx = _make_save(tmp_path, KPTS)
    with pytest.raises(TypeError, match="must be an integer"):
        QEHDF5Reader(pfx, ik=bad)


@pytest.mark.parametrize("bad", [True, False, np.bool_(True)])
def test_ik_rejects_bools(tmp_path, bad):
    """bool is a subclass of int, so ``operator.index(True)`` is 1 -- silently
    reading k-point 1 for a caller who passed a flag by mistake."""
    pfx = _make_save(tmp_path, KPTS)
    with pytest.raises(TypeError, match="bool"):
        QEHDF5Reader(pfx, ik=bad)


@pytest.mark.parametrize("good", [2, np.int64(2), np.int32(2)])
def test_ik_accepts_python_and_numpy_integers(tmp_path, good):
    """The tightening must not break the numpy ints callers actually pass."""
    pfx = _make_save(tmp_path, KPTS)
    r = QEHDF5Reader(pfx, ik=good)
    assert r.ik == 2 and r.ik_row == 1
    assert np.allclose(r.k_xml_tpiba, KPTS[1], atol=1e-12)


def test_ik_beyond_the_xml_rows_is_rejected(tmp_path):
    """wfc5.hdf5 exists but the XML only has 4 rows -> refuse, don't wrap."""
    pfx = _make_save(tmp_path, KPTS)
    shutil.copy(pfx + ".save/wfc4.hdf5", pfx + ".save/wfc5.hdf5")
    with h5py.File(pfx + ".save/wfc5.hdf5", "r+") as f:
        f.attrs["ik"] = 5
    with pytest.raises(IndexError):
        QEHDF5Reader(pfx, ik=5)


def test_h5_ik_attr_cross_checked_against_filename(tmp_path):
    pfx = _make_save(tmp_path, KPTS, name="mism", ik_attr_override=99)
    with pytest.raises(ValueError, match="k-point index mismatch"):
        QEHDF5Reader(pfx, ik=1)


def test_missing_h5_ik_attr_is_tolerated(tmp_path):
    pfx = _make_save(tmp_path, KPTS, with_ik=False)
    r = QEHDF5Reader(pfx, ik=2)
    assert r.ik == 2 and np.allclose(r.k_xml_tpiba, KPTS[1])


# --------------------------------------------------------------------------- #
# Item 8 (cont.): the HDF5 gamma_only attribute is no longer ignored.
# --------------------------------------------------------------------------- #
def test_gamma_only_mismatch_between_h5_and_xml_is_rejected(tmp_path):
    pfx = _make_save(tmp_path, [(0.0, 0.0, 0.0)],
                     h5_gamma_only=".TRUE.", xml_gamma_only=".FALSE.")
    with pytest.raises(ValueError, match="gamma_only mismatch"):
        QEHDF5Reader(pfx)


def test_gamma_only_agreement_is_accepted(tmp_path):
    pfx = _make_save(tmp_path, [(0.0, 0.0, 0.0)],
                     h5_gamma_only=".FALSE.", xml_gamma_only=".FALSE.")
    assert QEHDF5Reader(pfx).meta.gamma_only is False


def test_gamma_only_falls_back_to_xml_when_h5_attr_absent(tmp_path):
    pfx = _make_save(tmp_path, [(0.0, 0.0, 0.0)], h5_gamma_only=None,
                     xml_gamma_only=".FALSE.")
    assert QEHDF5Reader(pfx).meta.gamma_only is False


# --------------------------------------------------------------------------- #
# Item 7 / guard behaviour: xk validation.
# --------------------------------------------------------------------------- #
def test_finite_k_is_no_longer_rejected(tmp_path):
    """The v1 NonGammaError guard on nonzero xk is gone."""
    pfx = _make_save(tmp_path, [(0.3, 0.1, 0.0)])
    r = QEHDF5Reader(pfx)
    assert np.linalg.norm(r.meta.K_frac) > 0.1


def test_missing_xk_still_rejected(tmp_path):
    """Unknowable k must never default to Gamma."""
    pfx = _make_save(tmp_path, [(0.0, 0.0, 0.0)])
    with h5py.File(pfx + ".save/wfc1.hdf5", "r+") as f:
        del f.attrs["xk"]
    with pytest.raises(NonGammaError):
        QEHDF5Reader(pfx)


def test_nonfinite_xk_rejected(tmp_path):
    for bad in ([np.nan, 0.0, 0.0], [0.0, np.inf, 0.0]):
        pfx = _make_save(tmp_path, [(0.0, 0.0, 0.0)],
                         name=f"n{abs(hash(str(bad))) % 9999}", xk_override=bad)
        with pytest.raises(ValueError, match="finite"):
            QEHDF5Reader(pfx)


def test_bad_shape_xk_rejected(tmp_path):
    pfx = _make_save(tmp_path, [(0.0, 0.0, 0.0)], xk_override=[0.0, 0.0])
    with pytest.raises(ValueError, match=r"shape \(3,\)"):
        QEHDF5Reader(pfx)


# --------------------------------------------------------------------------- #
# End-to-end: a finite-K unfold survives the writer round trip.
# --------------------------------------------------------------------------- #
def test_finite_k_unfold_writes_and_reads_back(tmp_path):
    from pzunfold.folding import Folding
    from pzunfold.unfolder import unfold
    from pzunfold.writer import write_h5, read_h5

    K_true = np.array([0.1, 0.2, 0.0])
    xk = K_true @ B_CELL
    pfx = _make_save(tmp_path, [xk / (TWOPI / ALAT)], name="e2e")
    r = QEHDF5Reader(pfx)
    M = np.diag([2, 2, 1])
    f = Folding(r.meta.sc_cell, M, K_frac=r.meta.K_frac)
    assert f._K_is_zero is False
    res = unfold(r, f, bands=[0, 1, 2, 3], vbm_index=0)
    # the PZ sum rule must hold at finite K exactly as at Gamma
    assert np.allclose(res.weight.sum(axis=1), 1.0, atol=1e-12)

    out = str(tmp_path / "finite_k.h5")
    write_h5(res, out)
    got = read_h5(out)
    assert np.allclose(got["attrs"]["K_frac"], K_true, atol=1e-14)
    assert not np.signbit(got["attrs"]["K_frac"]).any()
    assert got["kfrac_pc"].shape == (4, 3)          # det(M) = 4 folding points
    assert np.all(got["kfrac_pc"] > -0.5) and np.all(got["kfrac_pc"] <= 0.5)
    assert np.allclose(got["kfrac_pc"], f.kfrac_pc, atol=0)
    # schema/version untouched by this feature
    assert got["attrs"]["schema_version"] == "1.0"


@pytest.mark.parametrize("K_true", [
    np.array([1.25, 0.5, 0.0]),      # nonzero integer part on the folded axis
    np.array([1.0, 0.5, 0.0]),       # the gauge suite's K-outside-the-BZ case
    np.array([-1.75, 2.0, 0.0]),     # negative integer part
])
def test_K_outside_the_first_BZ_survives_the_whole_pipeline_unreduced(tmp_path,
                                                                     K_true):
    """END TO END, from the wfc file to the HDF5 attribute: K keeps its q.

    Locked item 6 was guarded in the reader (test_gauge_covariance) and in
    Folding (test_folding_finite_k), but NOT on the way out through write_h5 --
    and every K used in a write-path assertion, (0.1, 0.2, 0) and the asymmetric
    fixture's (0.25, 0.5, 0), happens to be INVARIANT under mod 1, so none of
    them could see a reduction there. A reduction at that boundary produces a
    file whose weights, geometry and sum rule are all correct and whose
    supercell k-point label is wrong: unrecoverable, and invisible to every
    value check. Hence a K with a nonzero integer part, asserted bitwise.
    """
    from pzunfold.folding import Folding, wrap_centered
    from pzunfold.unfolder import unfold
    from pzunfold.writer import write_h5, read_h5

    xk = K_true @ B_CELL
    pfx = _make_save(tmp_path, [xk / (TWOPI / ALAT)], name="unred")
    r = QEHDF5Reader(pfx)
    # the reader must already hand back the unreduced value ...
    np.testing.assert_allclose(r.meta.K_frac, K_true, rtol=0, atol=1e-12)
    f = Folding(r.meta.sc_cell, np.diag([2, 2, 1]), K_frac=r.meta.K_frac)
    res = unfold(r, f, bands=[0, 1, 2, 3], vbm_index=0)
    assert np.allclose(res.weight.sum(axis=1), 1.0, atol=1e-12)

    out = str(tmp_path / "K_outside_bz.h5")
    write_h5(res, out)
    got = np.asarray(read_h5(out)["attrs"]["K_frac"], dtype=float)

    # ... and write_h5 must hand it straight through, bit for bit.
    assert got.tobytes() == np.asarray(f.K_frac, dtype=float).tobytes()
    np.testing.assert_allclose(got, K_true, rtol=0, atol=1e-12)
    for name, wrong in (("floor", K_true - np.floor(K_true)),
                        ("np.mod", np.mod(K_true, 1.0)),
                        ("wrap_centered", wrap_centered(K_true))):
        assert not np.allclose(got, wrong, atol=1e-9), (
            f"K_frac was reduced by '{name}' somewhere between the wfc file and "
            "the HDF5 attribute; the SC k-point label is lost")
