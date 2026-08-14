"""FALSIFICATION TEST 1 -- the sign-and-units oracle, on REAL finite-k files.

Why the sum rule is not enough
------------------------------
``unfolder.unfold`` checks that each band's weights sum to 1. That check is
satisfied by ANY complete partition of the stored plane waves, so it passes
with the wrong sign of ``xk``, the wrong units of ``xk``, the wrong K offset,
or the wrong eigenvalue row. It cannot see k-space geometry at all.

This test can. Quantum ESPRESSO chose the stored plane-wave set by

    keep G   iff   |xk + G|^2 <= ecutwfc        (Rydberg, |.| in 1/Bohr)
                   |xk + G|^2 / 2 <= ecutwfc    (Hartree, as the XML stores it)

so the stored ``MillerIndices`` dataset is a *fingerprint of xk itself*: it is
the only k-dependent object in the file besides ``xk``. Regenerating the set
from ``xk``, the reciprocal basis and ``ecutwfc`` and demanding EXACT SET
EQUALITY pins the sign, the units and the basis simultaneously.

Negative controls (the point of the test)
----------------------------------------
A test that only checks the correct case cannot distinguish a correct
implementation from a sign or units error, so this module also requires the
three wrong variants to FAIL, with the symmetric differences recorded:

* ``-xk``          -- wrong sign. NOTE the CARDINALITY IS UNCHANGED (the
                      -k sphere is the mirror image of the +k sphere), so a
                      test that compared only counts would pass. Measured
                      symmetric difference: 7198 Miller vectors on WSe2 ik=46.
* ``xk*2*pi/alat`` -- the falsified "xk is in tpiba" premise. It fails on all
                      four files, but note it fails only WEAKLY on WSe2
                      (4 vectors) because 2*pi/alat = 1.0018 there; the BP
                      files (2*pi/alat = 0.718) are the discriminating ones,
                      which is why both cells are in the case list.
* ``xk = 0``       -- treating a finite-k file as Gamma.

Data, and why these tests do NOT skip by default
-----------------------------------------------
The wavefunctions are real campaign artifacts outside this repository (they
are ~95 MB each). Only the attributes and the ``MillerIndices`` dataset are
read -- never ``evc`` -- so the memory cost is a few MB. Set
``PZUNFOLD_REAL_QE_RUNS`` to the directory holding the run directories to point
them elsewhere.

These cases used to call :func:`pytest.skip` when the runs were unreachable.
That made the strongest oracle in the suite SILENTLY OPTIONAL: with a bogus
``PZUNFOLD_REAL_QE_RUNS`` the suite reported "passed, 12 skipped" and exited 0,
so a sign or units regression -- which nothing else in the repository can catch
-- would ship green. A missing oracle is therefore a FAILURE, not a skip.

If you genuinely cannot reach the QE runs (a fresh clone, CI without the data),
opt out DELIBERATELY::

    PZUNFOLD_ALLOW_MISSING_REAL_QE_RUNS=1 pytest

and accept that you have not tested the sign or the units of ``xk`` against any
real data. Skipping must be a decision, not a default.
"""
import os
import xml.etree.ElementTree as ET
from functools import lru_cache

import numpy as np
import pytest

from pzunfold.io.qe import QEHDF5Reader

_HERE = os.path.dirname(os.path.abspath(__file__))
# <worktree>/external/pzunfold/tests -> <worktree>/scratch/runs
_DEFAULT_RUNS = os.path.normpath(
    os.path.join(_HERE, os.pardir, os.pardir, os.pardir, "scratch", "runs"))
RUNS = os.environ.get("PZUNFOLD_REAL_QE_RUNS", _DEFAULT_RUNS)

_OPT_OUT_ENV = "PZUNFOLD_ALLOW_MISSING_REAL_QE_RUNS"
SKIP_ALLOWED = os.environ.get(_OPT_OUT_ENV, "").strip().lower() in (
    "1", "true", "yes", "on")

# Every (prefix, ik) that was actually READ from disk in this session. The guard
# at the bottom of this module refuses to let the session end with this empty.
_CASES_RUN = set()

TWOPI = 2.0 * np.pi


class Case:
    """One real (file, ik) pair with its RECORDED measurements."""

    def __init__(self, cid, run, prefix, ik, igwx, npol, K_frac, alat,
                 sym_minus, sym_tpiba, sym_zero):
        self.id = cid
        self.prefix = os.path.join(RUNS, run, prefix)
        self.ik = ik
        self.igwx = igwx
        self.npol = npol
        self.K_frac = np.array(K_frac, dtype=float)
        self.alat = alat
        self.sym_minus = sym_minus
        self.sym_tpiba = sym_tpiba
        self.sym_zero = sym_zero

    def __repr__(self):
        return self.id


# Recorded on 2026-08-13 from the campaign's own band runs. K_frac values are
# solve(bg.T, xk) and reproduce the XML <k_point> row to the digits QE printed.
CASES = [
    Case("wse2_ik46", "a1_wse2_bands", "a1_wse2_scf", 46,
         igwx=41786, npol=2, K_frac=(0.41666665, 0.16666665, 0.0),
         alat=6.272013517619876, sym_minus=7198, sym_tpiba=4, sym_zero=3599),
    Case("wse2_ik60", "a1_wse2_bands", "a1_wse2_scf", 60,
         igwx=41768, npol=2, K_frac=(0.4944444433333333, 0.011111110000000013, 0.0),
         alat=6.272013517619876, sym_minus=6942, sym_tpiba=4, sym_zero=3475),
    Case("bp_ik50", "a1_bp_bands", "a1_bp_scf", 50,
         igwx=64554, npol=2, K_frac=(0.275, 0.5, 0.0),
         alat=8.752055048056386, sym_minus=9938, sym_tpiba=1358, sym_zero=4969),
    Case("bp_ik3", "a1_bp_bands", "a1_bp_scf", 3,
         igwx=64679, npol=2, K_frac=(0.05, 0.0, 0.0),
         alat=8.752055048056386, sym_minus=592, sym_tpiba=84, sym_zero=296),
]


def _ecutwfc_hartree(xml_path):
    """<output><basis_set><ecutwfc> -- QE writes the XML in HARTREE."""
    node = ET.parse(xml_path).find("output/basis_set/ecutwfc")
    if node is None:
        raise AssertionError(f"no output/basis_set/ecutwfc in {xml_path}")
    return float(node.text)


@lru_cache(maxsize=None)
def _load(prefix, ik):
    """Reader + the independent ingredients of the G-sphere test.

    FAILS (does not skip) when the data is unreachable unless the caller has
    explicitly opted out -- see this module's docstring.
    """
    wfc = f"{prefix}.save/wfc{ik}.hdf5"
    xml = f"{prefix}.save/data-file-schema.xml"
    if not (os.path.exists(wfc) and os.path.exists(xml)):
        msg = (f"real finite-k wavefunction not reachable: {wfc}\n"
               f"RUNS={RUNS} (set PZUNFOLD_REAL_QE_RUNS to the directory "
               "holding the QE run directories)")
        if SKIP_ALLOWED:
            pytest.skip(msg + f"\nskipping because {_OPT_OUT_ENV} is set")
        pytest.fail(
            msg + "\nThis is the ONLY test in the suite that pins the sign and "
            "the units of xk against real QE output, so its absence is a "
            f"FAILURE, not a skip. Set {_OPT_OUT_ENV}=1 to opt out "
            "deliberately.", pytrace=False)
    r = QEHDF5Reader(prefix, ik=ik)          # reads attrs + MillerIndices only
    _CASES_RUN.add((prefix, ik))
    return r, _ecutwfc_hartree(xml)


def _candidate_box(A, bg, xk, ecut_ry):
    """All integer Miller triples that could possibly be inside the sphere.

    For G = sum_i n_i b_i one has n_i = (G . a_i)/(2*pi), hence
    |n_i| <= |G| |a_i| / (2*pi), and |G| <= sqrt(ecut) + |xk|. Two extra
    layers are added so the box is provably not the thing doing the cutting;
    :func:`test_plus_xk_reproduces_the_stored_gsphere_exactly` asserts that the
    stored indices are strictly inside it.
    """
    gmax = np.sqrt(ecut_ry) + np.linalg.norm(xk)
    nb = np.ceil(gmax * np.linalg.norm(A, axis=1) / TWOPI).astype(int) + 2
    grids = np.meshgrid(*[np.arange(-n, n + 1) for n in nb], indexing="ij")
    cand = np.stack([g.ravel() for g in grids], axis=1).astype(np.int64)
    return cand, cand @ np.asarray(bg, dtype=float), nb


def _sphere(cand, gcart, kvec, ecut_ry):
    """{G : |kvec + G|^2 <= ecut_ry}, as a set of Miller triples."""
    q = ((gcart + np.asarray(kvec, dtype=float)) ** 2).sum(axis=1)
    return set(map(tuple, cand[q <= ecut_ry]))


@pytest.mark.parametrize("case", CASES, ids=[c.id for c in CASES])
def test_plus_xk_reproduces_the_stored_gsphere_exactly(case):
    """+xk regenerates QE's own plane-wave set with EXACT set equality."""
    r, ecut_ha = _load(case.prefix, case.ik)
    ecut_ry = 2.0 * ecut_ha
    miller = r.miller
    assert miller.shape == (case.igwx, 3)
    assert r.meta.npol == case.npol
    assert r.bg_source == "h5_MillerIndices_attrs"     # locked item 2

    cand, gcart, nb = _candidate_box(r.meta.sc_cell, r.bg, r.meta.xk, ecut_ry)
    # the enclosing box must not be what limits the set
    assert np.all(np.abs(miller) < nb), "candidate box clips the stored sphere"

    stored = set(map(tuple, miller))
    assert len(stored) == case.igwx, "stored MillerIndices contain duplicates"
    got = _sphere(cand, gcart, r.meta.xk, ecut_ry)
    extra, missing = got - stored, stored - got
    assert not extra and not missing, (
        f"{case.id}: regenerated sphere != stored sphere; "
        f"{len(extra)} extra, {len(missing)} missing")


@pytest.mark.parametrize("case", CASES, ids=[c.id for c in CASES])
def test_wrong_sign_and_wrong_units_are_detected(case):
    """-xk, xk*2*pi/alat and xk=0 must all FAIL to reproduce the sphere.

    Without these, the test above would be satisfied by an implementation that
    had the sign or the units of the k-point wrong.
    """
    r, ecut_ha = _load(case.prefix, case.ik)
    ecut_ry = 2.0 * ecut_ha
    xk = r.meta.xk
    stored = set(map(tuple, r.miller))
    cand, gcart, _ = _candidate_box(r.meta.sc_cell, r.bg, xk, ecut_ry)

    # (a) wrong SIGN. Same cardinality, different set: a count-only test passes.
    minus = _sphere(cand, gcart, -xk, ecut_ry)
    assert len(minus) == len(stored), (
        "sanity: the -k sphere is the mirror image, so it has the same size -- "
        "this is exactly why comparing counts is not a test")
    assert minus != stored, "-xk reproduced the sphere: the sign is untestable here"
    assert len(minus ^ stored) == case.sym_minus, (
        f"{case.id}: -xk symmetric difference {len(minus ^ stored)} != recorded "
        f"{case.sym_minus}")

    # (b) wrong UNITS: the falsified `xk is in tpiba` premise.
    tpiba = _sphere(cand, gcart, xk * (TWOPI / case.alat), ecut_ry)
    assert tpiba != stored, "xk*2*pi/alat reproduced the sphere"
    assert len(tpiba ^ stored) == case.sym_tpiba

    # (c) ignoring the k-point altogether (v1's Gamma-only assumption).
    zero = _sphere(cand, gcart, np.zeros(3), ecut_ry)
    assert zero != stored, "xk=0 reproduced a finite-k sphere"
    assert len(zero ^ stored) == case.sym_zero


@pytest.mark.parametrize("case", CASES, ids=[c.id for c in CASES])
def test_recorded_K_frac_on_real_files(case):
    """K_frac = solve(bg.T, xk) on real files, against RECORDED values.

    Pins locked item 1 on two cells with very different alat (6.27 vs 8.75
    Bohr), so a reintroduced 2*pi/alat factor cannot hide in one of them, and
    checks the tpiba <-> 1/Bohr relation the reader documents.
    """
    r, _ = _load(case.prefix, case.ik)
    assert r.meta.alat == case.alat
    np.testing.assert_allclose(r.meta.K_frac, case.K_frac, rtol=0, atol=1e-12)
    # the two documented equivalent forms, and the XML cross-check
    np.testing.assert_allclose(
        r.meta.K_frac, np.linalg.solve(np.asarray(r.bg, float).T, r.meta.xk),
        rtol=0, atol=0)
    np.testing.assert_allclose(
        r.meta.K_frac, (r.meta.sc_cell @ r.meta.xk) / TWOPI, rtol=0, atol=1e-14)
    np.testing.assert_allclose(
        r.k_xml_tpiba * (TWOPI / case.alat), r.meta.xk, rtol=1e-12, atol=0)
    # ... and the falsified conversion is NOT what the reader returns
    assert case.alat != TWOPI, "chosen cells must make the bogus factor visible"
    wrong = np.linalg.solve(np.asarray(r.bg, float).T,
                            r.meta.xk * (TWOPI / case.alat))
    assert not np.allclose(r.meta.K_frac, wrong, atol=1e-6)


# --------------------------------------------------------------------------- #
# THE GUARD. Without it this whole module is silently optional.
# --------------------------------------------------------------------------- #
def test_the_real_data_oracle_actually_ran():
    """At least one -- in fact every -- real case must have been READ from disk.

    Deliberately re-loads every case itself (``_load`` is cached, so this costs
    nothing) rather than merely inspecting a counter left behind by the tests
    above. That makes the guard independent of collection order and of ``-k``
    selection: it cannot be satisfied by a session in which no real file was
    ever opened, and it cannot fail spuriously in a session where the tests
    above were deselected.

    ``_load`` fails rather than skips when the data is unreachable, so with a
    bogus ``PZUNFOLD_REAL_QE_RUNS`` this module now turns the suite RED instead
    of reporting "passed, 12 skipped".
    """
    for case in CASES:
        _load(case.prefix, case.ik)
    assert len(_CASES_RUN) == len(CASES), (
        f"only {len(_CASES_RUN)} of {len(CASES)} real finite-k cases were "
        f"actually read from disk: {sorted(_CASES_RUN)}")
