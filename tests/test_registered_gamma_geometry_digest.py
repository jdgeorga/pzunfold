"""FROZEN BYTE FIXTURE for the registered Gamma artifacts' folding geometry.

Why this file exists
--------------------
Thirty production artifacts have their sha256 registered in the campaign's
manifests, and a 30-file gate re-derives them from the original wavefunctions
and compares against those recorded digests. That gate is the real protection --
but it lives OUTSIDE this repository, needs ~95 MB wavefunctions and ~20 minutes
of a compute node, so nothing inside the repo notices if it stops being run.

The in-repo Gamma bit-identity test (``test_folding_finite_k
.test_gamma_geometry_is_bitwise_unchanged_by_default``) does not close that gap,
because it rebuilds its expected ``kfrac_pc``/``kcart`` with the SAME production
helpers it is testing -- ``centered_index``, ``primitive_cell``,
``reciprocal_lattice``, and the same ``frac @ b_pc`` product. A change in
floating-point evaluation order (a numpy version bump, an einsum/matmul swap, a
reassociation of ``inv(M) @ A``) moves BOTH sides of that assertion together, so
it stays green while every registered digest breaks.

This module has no such coupling: every expected value below is a literal
hexadecimal float64, transcribed from the registered artifact itself. Nothing on
the expected side of any assertion is computed by pzunfold. If these bytes stop
reproducing, the 30-file hash gate is already broken -- and you will know here,
in nine milliseconds, instead of after a 20-minute regeneration.

Provenance of the literals (all read, never recomputed)
------------------------------------------------------
* ``A_SC_*`` -- ``output/atomic_structure/cell/{a1,a2,a3}`` of
  ``scratch/runs/b2u_gamma/b2u_gamma.save/data-file-schema.xml``, the 68-atom
  BP/2H-WSe2 supercell (nat=68, alat=43.479348044369011 Bohr), exactly as
  ``np.fromstring(text, sep=" ")`` parses it.
* ``*_KFRAC_PC`` / ``*_KCART`` -- the ``kfrac_pc`` and ``kcart`` datasets of the
  registered outputs, read straight out of the HDF5 files:

      scratch/runs/b2u_unfold/outputs/unfold_bp_2proj.h5     M = diag(5,1,1)
        registered sha256 (data/manifests/b2u_hs68_bp_unfold.json):
        11f1e3eb80c34f6370115d1d350ed3b317aa97041eb0053211f21697ccc20da0
      scratch/runs/b2u_unfold/outputs/unfold_wse2_2proj.h5   M = diag(4,1,1)
        registered sha256 (data/manifests/b2u_hs68_wse2_unfold.json):
        02a52cb07aa979282cdf51ac4adbaa1f0266b14822f7471adc2ead5d4fc5ddeb

  Those two whole-file digests cannot be checked from inside this repository (it
  would mean committing the artifacts, or the 95 MB wavefunctions that produce
  them), so they are recorded here for traceability only. What IS checked is the
  part of those files this repository actually computes: the folding geometry.

Why these two cases
-------------------
* ``M = diag(5, 1, 1)`` is production BP, and 4/5 is the exact pair where
  ``centered_index(4,5)/5`` and ``wrap_centered(4/5)`` differ in the last bit
  (``-0x1.999999999999ap-3`` vs ``-0x1.9999999999998p-3``). The registered files
  store the former. This is the single most likely place for a well-meaning
  "simplification" to silently invalidate 30 digests.
* ``M = diag(4, 1, 1)`` is production WSe2, and it puts a folding point exactly
  on the ``+1/2`` BZ boundary -- pinning the tie direction (positive) that
  ``centered_index``'s ``n <= m // 2`` test chooses, in bytes rather than prose.

Their ``kcart`` x-components differ in the LAST BIT from each other
(``0x1.27f4acb57e2ccp-3`` vs ``0x1.27f4acb57e2cdp-3``) despite describing the
same physical spacing, which is a compact demonstration that these assertions
are sensitive at exactly the resolution the sha256 gate is.
"""
import hashlib

import numpy as np

from pzunfold.folding import Folding


def _f(rows):
    """Build a float64 array from hexadecimal literals (no decimal round-trip)."""
    return np.array([[float.fromhex(x) for x in row] for row in rows],
                    dtype=np.float64)


# --- the supercell, as the registered runs' XML parses ---------------------- #
A_SC = _f([
    ["0x1.5bd5b46d6fbb5p+5", "0x0.0p+0", "0x0.0p+0"],
    ["0x0.0p+0", "0x1.9109e7ef4f667p+2", "0x0.0p+0"],
    ["0x0.0p+0", "0x0.0p+0", "0x1.562e35c7f6740p+6"],
])
ALAT_BOHR = float.fromhex("0x1.5bd5b46d6fbb5p+5")      # 43.47934804436901

# --- BP parent: M = diag(5, 1, 1) ------------------------------------------- #
BP_M = np.diag([5, 1, 1])
BP_KFRAC_PC = _f([
    ["0x0.0p+0", "0x0.0p+0", "0x0.0p+0"],
    ["0x1.999999999999ap-3", "0x0.0p+0", "0x0.0p+0"],
    ["0x1.999999999999ap-2", "0x0.0p+0", "0x0.0p+0"],
    ["-0x1.999999999999ap-2", "0x0.0p+0", "0x0.0p+0"],
    ["-0x1.999999999999ap-3", "0x0.0p+0", "0x0.0p+0"],
])
BP_KCART = _f([
    ["0x0.0p+0", "0x0.0p+0", "0x0.0p+0"],
    ["0x1.27f4acb57e2ccp-3", "0x0.0p+0", "0x0.0p+0"],
    ["0x1.27f4acb57e2ccp-2", "0x0.0p+0", "0x0.0p+0"],
    ["-0x1.27f4acb57e2ccp-2", "0x0.0p+0", "0x0.0p+0"],
    ["-0x1.27f4acb57e2ccp-3", "0x0.0p+0", "0x0.0p+0"],
])
BP_DIGEST = "c64e02bf175fd686b9e0268dc5b03806afd411883c1eee66101ca06f9a095b9a"

# --- WSe2 parent: M = diag(4, 1, 1), with the exact +1/2 boundary point ----- #
WSE2_M = np.diag([4, 1, 1])
WSE2_KFRAC_PC = _f([
    ["0x0.0p+0", "0x0.0p+0", "0x0.0p+0"],
    ["0x1.0000000000000p-2", "0x0.0p+0", "0x0.0p+0"],
    ["0x1.0000000000000p-1", "0x0.0p+0", "0x0.0p+0"],     # +1/2, tie POSITIVE
    ["-0x1.0000000000000p-2", "0x0.0p+0", "0x0.0p+0"],
])
WSE2_KCART = _f([
    ["0x0.0p+0", "0x0.0p+0", "0x0.0p+0"],
    ["0x1.27f4acb57e2cdp-3", "0x0.0p+0", "0x0.0p+0"],
    ["0x1.27f4acb57e2cdp-2", "0x0.0p+0", "0x0.0p+0"],
    ["-0x1.27f4acb57e2cdp-3", "0x0.0p+0", "0x0.0p+0"],
])
WSE2_DIGEST = "31caf8742a9d8126a548df753cf114e821b5f5bae91a2accca73b58b05ca1f3c"

CASES = [("bp_M511", BP_M, BP_KFRAC_PC, BP_KCART, BP_DIGEST),
         ("wse2_M411", WSE2_M, WSE2_KFRAC_PC, WSE2_KCART, WSE2_DIGEST)]


def _folding(M):
    return Folding(A_SC, M)          # default K_frac = 0 -> the frozen branch


def test_registered_artifacts_were_produced_through_the_frozen_gamma_branch():
    """Provenance, kept SEPARATE from the byte assertions below on purpose.

    The byte-identity tests must depend on nothing but the bytes, so that a
    change which alters the branch flag but not the geometry (forcing the
    finite-K expression through K = 0 is exactly such a change -- see
    docs/methods.md §7) shows up here, as the implementation-detail change it is,
    and not as a spurious "the hash gate is broken".
    """
    for name, M, _kfrac, _kcart, _digest in CASES:
        assert _folding(M)._K_is_zero is True, name


def test_registered_gamma_kfrac_pc_reproduces_byte_for_byte():
    for name, M, kfrac, _kcart, _digest in CASES:
        f = _folding(M)
        assert f.nk == kfrac.shape[0], name
        assert f.kfrac_pc.tobytes() == kfrac.tobytes(), (
            f"{name}: kfrac_pc no longer reproduces the REGISTERED bytes.\n"
            f"got      {[x.hex() for x in f.kfrac_pc[:, 0]]}\n"
            f"expected {[x.hex() for x in kfrac[:, 0]]}\n"
            "The 30-file sha256 gate is broken by this change.")


def test_registered_gamma_kcart_reproduces_byte_for_byte():
    for name, M, _kfrac, kcart, _digest in CASES:
        f = _folding(M)
        assert f.kcart.tobytes() == kcart.tobytes(), (
            f"{name}: kcart no longer reproduces the REGISTERED bytes.\n"
            f"got      {[x.hex() for x in f.kcart[:, 0]]}\n"
            f"expected {[x.hex() for x in kcart[:, 0]]}\n"
            "The 30-file sha256 gate is broken by this change.")


def test_registered_gamma_geometry_digest():
    """One hardcoded sha256 per case, over the exact bytes the writer stores.

    The digest is the same kind of object the manifests hold, computed over the
    same bytes, so a change that would move a registered file's sha256 moves
    this one -- without needing the wavefunction.
    """
    for name, M, _kfrac, _kcart, digest in CASES:
        f = _folding(M)
        got = hashlib.sha256(f.kfrac_pc.tobytes() + f.kcart.tobytes()).hexdigest()
        assert got == digest, (
            f"{name}: folding-geometry digest changed: {got} != {digest}. "
            "Every registered sha256 for this M is now stale.")


def test_the_literals_are_not_reachable_by_the_rejected_alternative():
    """Meta-test: these bytes really do discriminate the wrapping hazard.

    Building the BP representative as ``wrap_centered(raw_residue/m)`` instead of
    ``centered_index(n,m)/m`` is value-identical to 16 digits and passes every
    tolerance-based assertion in the suite -- but it does NOT reproduce these
    bytes. If this test ever fails, the frozen literals above have stopped being
    a real constraint and this whole module is decoration.
    """
    from pzunfold.folding import wrap_centered

    alt = np.zeros_like(BP_KFRAC_PC)
    alt[:, 0] = wrap_centered(np.arange(5) / 5.0)
    assert np.allclose(alt, BP_KFRAC_PC, atol=1e-15), (
        "the alternative is not even value-equal; this meta-test is wrong")
    assert alt.tobytes() != BP_KFRAC_PC.tobytes(), (
        "wrapping the raw residue now reproduces the registered bytes, so these "
        "literals no longer pin the evaluation order the hash gate depends on")


def test_alat_matches_the_registered_attribute():
    """Belt-and-braces: A_SC[0,0] IS alat for this cell, as the artifacts record.

    Ties the transcribed cell to the ``alat_bohr`` attribute of the registered
    files (43.47934804436901), so a wrong-cell transcription cannot masquerade as
    a code regression.
    """
    assert A_SC[0, 0] == ALAT_BOHR
    assert ALAT_BOHR.hex() == "0x1.5bd5b46d6fbb5p+5"
