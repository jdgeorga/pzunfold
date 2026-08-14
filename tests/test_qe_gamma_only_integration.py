"""End-to-end integration test for Task 6 (gamma_only half-sphere reconstruction).

Unlike tests/test_halfsphere.py (unit tests on reconstruct_miller/reconstruct_coeffs
in isolation) and tests/test_qe_reader.py (full-sphere fixture only), this test
builds a MINIMAL gamma_only=true half-sphere wfc HDF5 + XML on disk and drives it
through QEHDF5Reader end to end, proving the wiring in io/qe.py -- reading
gamma_only from the XML, detecting half-sphere storage via needs_reconstruction,
and reconstructing .miller/.coeffs()/.meta.igwx -- actually happens when a real
gamma_only file is read, not just when the reconstruction functions are called
directly.
"""
import os

import h5py
import numpy as np
import pytest

from pzunfold.io.qe import QEHDF5Reader
from pzunfold.folding import bin_of_miller

# Reuse the well-conditioned PC cell from make_synthetic_wfc.py so the XML
# geometry loader (load_sc_cell_from_xml) doesn't choke on degenerate input.
A_PC = np.array([
    [6.150000, 0.000000, 0.000000],
    [-3.075000, 5.325000, 0.000000],
    [0.000000, 0.000000, 20.000000],
])
ALAT = float(np.linalg.norm(A_PC[0]))

# Half-sphere G-set: G=0 plus three +G's, NO -G partners stored on disk.
MILLER_HALF = np.array(
    [[0, 0, 0], [1, 0, 0], [2, 2, 0], [3, 0, 0]], dtype=np.int32
)
IGWX_HALF = MILLER_HALF.shape[0]  # 4
NPOL = 1
NBND = 2
M666 = np.diag([6, 6, 1])


def _fmt_vec(v):
    return f"{v[0]:.10f} {v[1]:.10f} {v[2]:.10f}"


def _write_fixture(save_dir):
    """Write <save_dir>/wfc1.hdf5 and data-file-schema.xml for the half-sphere fixture."""
    os.makedirs(save_dir, exist_ok=True)
    wfc_path = os.path.join(save_dir, "wfc1.hdf5")
    xml_path = os.path.join(save_dir, "data-file-schema.xml")

    rng = np.random.default_rng(1234)
    evc = np.empty((NBND, NPOL, IGWX_HALF), dtype=np.complex128)
    for b in range(NBND):
        c = rng.standard_normal(IGWX_HALF) + 1j * rng.standard_normal(IGWX_HALF)
        # G=0 amplitude set to exactly 0 so the negative-control half-sphere
        # sum below (Z + S with Z=|c0|^2, S=sum(|c[1:]|^2)) is EXACTLY 0.5,
        # not merely close to it: with Z=0, full-sphere norm=1 forces S=0.5
        # exactly, and the raw (unreconstructed) half-sphere sum is Z+S=0.5.
        c[0] = 0.0
        # Gamma-trick normalization: full-sphere norm = |c0|^2 + 2*sum(|c[1:]|^2).
        norm = np.abs(c[0]) ** 2 + 2 * np.sum(np.abs(c[1:]) ** 2)
        c = c / np.sqrt(norm)
        evc[b, 0, :] = c

    evc_flat_complex = evc.reshape(NBND, NPOL * IGWX_HALF)
    evc_float = evc_flat_complex.view(np.float64)

    with h5py.File(wfc_path, "w") as f:
        f.create_dataset("evc", data=evc_float)
        f.create_dataset("MillerIndices", data=MILLER_HALF)
        f.attrs["npol"] = NPOL
        f.attrs["igwx"] = IGWX_HALF
        f.attrs["nbnd"] = NBND
        f.attrs["ngw"] = IGWX_HALF
        f.attrs["xk"] = np.array([0.0, 0.0, 0.0])

    energies_hartree = np.array([-0.3, -0.1])
    hol_hartree = energies_hartree[-1]
    xml_content = f"""<?xml version="1.0" encoding="UTF-8"?>
<synthetic_qe_output>
  <output>
    <atomic_structure alat="{ALAT:.10f}">
      <cell>
        <a1>{_fmt_vec(A_PC[0])}</a1>
        <a2>{_fmt_vec(A_PC[1])}</a2>
        <a3>{_fmt_vec(A_PC[2])}</a3>
      </cell>
    </atomic_structure>
    <basis_set>
      <gamma_only>true</gamma_only>
    </basis_set>
    <band_structure>
      <ks_energies>
        <eigenvalues>{" ".join(f"{e:.10f}" for e in energies_hartree)}</eigenvalues>
      </ks_energies>
      <highestOccupiedLevel>{hol_hartree:.10f}</highestOccupiedLevel>
    </band_structure>
  </output>
</synthetic_qe_output>
"""
    with open(xml_path, "w") as f:
        f.write(xml_content)

    return evc


def _prefix(tmp_path):
    save_dir = tmp_path / "gonly.save"
    _write_fixture(str(save_dir))
    return str(tmp_path / "gonly")


def test_gamma_only_halfsphere_reconstructed_end_to_end(tmp_path):
    prefix = _prefix(tmp_path)

    reader = QEHDF5Reader(prefix)

    assert reader.meta.gamma_only is True

    # Half-sphere (igwx=4: G=0 + 3 +G's) reconstructed to full sphere:
    # G=0 once + 3 (G, -G) pairs = 7.
    assert reader.miller.shape[0] == 1 + 2 * 3 == 7
    assert reader.meta.igwx == 7

    # Sum rule restored by reconstruction: for each band, full-sphere
    # sum(|C|^2) == 1 (NOT ~0.5, which is what the raw half-sphere gives).
    for b in range(NBND):
        c = reader.coeffs([b])[0]
        total = float((np.abs(c) ** 2).sum())
        assert np.isclose(total, 1.0, atol=1e-9), (b, total)

    # -G partner of stored +G (2,2,0) is (-2,-2,0); bin_of_miller with
    # M=diag(6,6,1) puts (2,2,0) in bin 14 and (-2,-2,0) in bin 28 -- proving
    # the reconstructed -G plane wave is really present and lands in a
    # DIFFERENT bin than its +G partner.
    bins = bin_of_miller(reader.miller, M666)
    assert 14 in bins
    assert 28 in bins


def _patch_to_finite_k(prefix, xk):
    """Give the half-sphere fixture a nonzero xk (and the mandatory bg attrs)."""
    from pzunfold.geometry import reciprocal_lattice
    B = reciprocal_lattice(A_PC)
    with h5py.File(prefix + ".save/wfc1.hdf5", "r+") as f:
        f.attrs["xk"] = np.asarray(xk, dtype=float)
        for j in (1, 2, 3):
            f["MillerIndices"].attrs[f"bg{j}"] = B[j - 1]
    return B


@pytest.mark.parametrize("xk", [
    [0.1, 0.0, 0.0], [0.0, 0.0, 1e-14], [-0.05, 0.2, 0.0],
])
def test_gamma_only_reconstruction_refused_at_nonzero_xk(tmp_path, xk):
    """C(-G) = C(G)* holds ONLY at Gamma, so half-sphere storage + xk != 0 is
    malformed metadata and must raise -- not fabricate the missing half.

    This is the dangerous case precisely because the fabricated half is a
    COMPLETE partition of plane waves: the weights would still sum to 1 and the
    sum rule, the norm and every "weights in [0,1]" check would pass, so nothing
    downstream could detect that half the coefficients were invented. Both the
    HDF5 and the XML here claim gamma_only=true, i.e. they AGREE -- the existing
    h5-vs-xml mismatch check cannot see this.
    """
    prefix = _prefix(tmp_path)
    _patch_to_finite_k(prefix, xk)
    with pytest.raises(ValueError, match="not exactly zero"):
        QEHDF5Reader(prefix)


def test_gamma_only_at_nonzero_xk_is_readable_with_reconstruction_gated_off(tmp_path):
    """The refusal is scoped to RECONSTRUCTION, not to reading the file.

    With allow_reconstruct=False no coefficient is invented, so there is nothing
    to be wrong about; the caller gets the raw half sphere it asked for.
    """
    prefix = _prefix(tmp_path)
    B = _patch_to_finite_k(prefix, [0.1, 0.0, 0.0])
    r = QEHDF5Reader(prefix, allow_reconstruct=False)
    assert r.miller.shape[0] == IGWX_HALF
    np.testing.assert_allclose(
        r.meta.K_frac, np.linalg.solve(B.T, np.array([0.1, 0.0, 0.0])),
        rtol=0, atol=1e-14)


def test_gamma_only_reconstruction_gated_off_by_allow_reconstruct(tmp_path):
    prefix = _prefix(tmp_path)

    reader = QEHDF5Reader(prefix, allow_reconstruct=False)

    # Reconstruction correctly gated off: miller stays at the raw half-sphere
    # count, and the sum rule is NOT restored (~0.5, not 1.0). This is the
    # negative control proving the sum-rule assertion above is not vacuous.
    assert reader.miller.shape[0] == IGWX_HALF == 4

    for b in range(NBND):
        c = reader.coeffs([b])[0]
        total = float((np.abs(c) ** 2).sum())
        assert np.isclose(total, 0.5, atol=1e-9), (b, total)
