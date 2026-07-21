#!/usr/bin/env python3
"""
make_synthetic_wfc.py -- generate a small, fully-deterministic fake QE
wavefunction save directory that EXACTLY matches the on-disk layout
unfold_kernel.py reads (INTERFACE.md section 6), with a KNOWN ground-truth
unfolding result baked in by construction.

Output:
    tests/fixtures/synthetic_wfc/MoS2-WSe2-synthetic.save/wfc1.hdf5
    tests/fixtures/synthetic_wfc/MoS2-WSe2-synthetic.save/data-file-schema.xml

Ground truth (INTERFACE.md sections 2-3, bin b = (h%6)*6 + (k%6)):
    band 0: pure primitive Bloch state at PC (n1,n2)=(2,2) == K == bin 14.
            -> weight[0, 14] = 1, weight[0, other] = 0.
    band 1: 70/30 superposition of Gamma-bin (bin 0) and M-bin (bin 18).
            -> weight[1, 0] = 0.7, weight[1, 18] = 0.3, weight[1, other] = 0.
    band 2: pure spinor-up, Gamma bin (bin 0), spinor-down == 0.
            -> weight[2, 0] = 1, weight_sz[2, 0] = +1.
    band 3: pure spinor-down, Gamma bin (bin 0), spinor-up == 0.
            -> weight[3, 0] = 1, weight_sz[3, 0] = -1.
    bands 4..nbnd-1: generic random normalized states (fill so the kernel's
            own internal sum-rule assertion -- which applies to EVERY band,
            not just 0..3 -- does not trip).

The binning used to build this ground truth is reimplemented HERE
independently (via np.mod on the Miller indices, not by importing
unfold_geometry.bin_of_miller), and the per-band sums are asserted to equal
1 (and the targeted bins to hold their designed weights) BEFORE anything is
written to disk -- so the file is trustworthy ground truth for
test_kernel_synthetic.sh regardless of what unfold_kernel.py does with it.
"""

import os

import h5py
import numpy as np

from pzunfold.geometry import primitive_cell  # noqa: E402  (only used for a small PC cell)

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
_HERE = os.path.dirname(os.path.abspath(__file__))

OUT_DIR = os.path.join(_HERE, "fixtures", "synthetic_wfc")
SAVE_DIR = os.path.join(OUT_DIR, "MoS2-WSe2-synthetic.save")
WFC_PATH = os.path.join(SAVE_DIR, "wfc1.hdf5")
XML_PATH = os.path.join(SAVE_DIR, "data-file-schema.xml")

SEED = 42

# --------------------------------------------------------------------------- #
# Independent (local) reimplementation of the binning rule, per
# INTERFACE.md section 2-3: b = (h%6)*6 + (k%6), floor-mod, l unrestricted.
# --------------------------------------------------------------------------- #
M1 = 6
M2 = 6


def local_bin_of_miller(h, k):
    h = np.asarray(h)
    k = np.asarray(k)
    n1 = np.mod(h, M1)
    n2 = np.mod(k, M2)
    return (n1 * M2 + n2).astype(np.int64)


BIN_GAMMA = int(local_bin_of_miller(np.array([0]), np.array([0]))[0])   # 0
BIN_M = int(local_bin_of_miller(np.array([3]), np.array([0]))[0])       # 18
BIN_K = int(local_bin_of_miller(np.array([2]), np.array([2]))[0])       # 14
assert (BIN_GAMMA, BIN_M, BIN_K) == (0, 18, 14), (BIN_GAMMA, BIN_M, BIN_K)


def main():
    rng = np.random.default_rng(SEED)

    # ----------------------------------------------------------------- #
    # 1) Build the small G-set: all (h,k,l) with h,k in [-6,6], l in [-1,1].
    # ----------------------------------------------------------------- #
    hs = np.arange(-6, 7)
    ks = np.arange(-6, 7)
    ls = np.arange(-1, 2)
    H, K, L = np.meshgrid(hs, ks, ls, indexing="ij")
    miller = np.stack([H.ravel(), K.ravel(), L.ravel()], axis=1).astype(np.int32)
    igwx = miller.shape[0]
    print(f"G-set size igwx = {igwx}  (13*13*3 = {13 * 13 * 3})")
    assert igwx == 13 * 13 * 3

    bins = local_bin_of_miller(miller[:, 0], miller[:, 1])  # (igwx,)
    # sanity: every bin 0..35 is represented at least once (3 l's * at least
    # one (h,k) pair per residue class -> guaranteed since h,k range over
    # 13 consecutive integers, covering all residues mod 6 more than twice).
    assert set(np.unique(bins).tolist()) == set(range(36))

    npol = 2
    nbnd = 8

    evc = np.zeros((nbnd, npol, igwx), dtype=np.complex128)

    def random_unit(n):
        return rng.standard_normal(n) + 1j * rng.standard_normal(n)

    def fill_pure_bin(iband, target_bin, spinor="both"):
        """Put ALL amplitude of band `iband` onto G's in `target_bin`."""
        idx = np.where(bins == target_bin)[0]
        cu = random_unit(len(idx)) if spinor in ("both", "up") else np.zeros(len(idx), complex)
        cd = random_unit(len(idx)) if spinor in ("both", "down") else np.zeros(len(idx), complex)
        norm = np.sqrt(np.sum(np.abs(cu) ** 2) + np.sum(np.abs(cd) ** 2))
        evc[iband, 0, idx] = cu / norm
        evc[iband, 1, idx] = cd / norm

    def fill_split_bins(iband, bin_frac_pairs):
        """Distribute band `iband` norm across several bins with given fractions."""
        for target_bin, frac in bin_frac_pairs:
            idx = np.where(bins == target_bin)[0]
            cu = random_unit(len(idx))
            cd = random_unit(len(idx))
            norm = np.sqrt(np.sum(np.abs(cu) ** 2) + np.sum(np.abs(cd) ** 2))
            scale = np.sqrt(frac) / norm
            evc[iband, 0, idx] = cu * scale
            evc[iband, 1, idx] = cd * scale

    # Band 0: pure K-bin (bin 14), both spinors populated, random coeffs,
    # normalized to unit norm over both spinors.
    fill_pure_bin(0, BIN_K, spinor="both")

    # Band 1: 70% Gamma-bin (0) / 30% M-bin (18).
    fill_split_bins(1, [(BIN_GAMMA, 0.7), (BIN_M, 0.3)])

    # Band 2: pure spinor-up on Gamma bin, spinor-down == 0.
    fill_pure_bin(2, BIN_GAMMA, spinor="up")

    # Band 3: pure spinor-down on Gamma bin, spinor-up == 0.
    fill_pure_bin(3, BIN_GAMMA, spinor="down")

    # Bands 4..nbnd-1: generic normalized states spread over ALL G's (both
    # spinors), just so every band satisfies the sum rule -- values not
    # asserted by the tests, but the kernel checks EVERY band's row sums to 1.
    for iband in range(4, nbnd):
        cu = random_unit(igwx)
        cd = random_unit(igwx)
        norm = np.sqrt(np.sum(np.abs(cu) ** 2) + np.sum(np.abs(cd) ** 2))
        evc[iband, 0, :] = cu / norm
        evc[iband, 1, :] = cd / norm

    # ----------------------------------------------------------------- #
    # 2) Ground-truth cross-check, using ONLY the local (independent)
    #    binning above, BEFORE writing anything to disk.
    # ----------------------------------------------------------------- #
    print("\nExpected weight table (ground truth, computed independently here):")
    print(f"{'band':>4} {'sum|C|^2':>10} {'notes'}")
    expected_rows = []
    for iband in range(nbnd):
        w_up = np.abs(evc[iband, 0, :]) ** 2
        w_dn = np.abs(evc[iband, 1, :]) ** 2
        w = w_up + w_dn
        total = float(w.sum())
        assert abs(total - 1.0) < 1e-9, f"band {iband} not normalized: total={total}"

        per_bin = np.bincount(bins, weights=w, minlength=36)
        per_bin_sz = np.bincount(bins, weights=w_up - w_dn, minlength=36)
        expected_rows.append((per_bin, per_bin_sz))

        if iband == 0:
            assert abs(per_bin[BIN_K] - 1.0) < 1e-9, per_bin[BIN_K]
            other = per_bin.sum() - per_bin[BIN_K]
            assert abs(other) < 1e-9, other
            note = f"pure K (bin {BIN_K}): weight={per_bin[BIN_K]:.6f}"
        elif iband == 1:
            assert abs(per_bin[BIN_GAMMA] - 0.7) < 1e-9, per_bin[BIN_GAMMA]
            assert abs(per_bin[BIN_M] - 0.3) < 1e-9, per_bin[BIN_M]
            note = (f"70/30 Gamma(bin {BIN_GAMMA})/M(bin {BIN_M}): "
                    f"{per_bin[BIN_GAMMA]:.6f}/{per_bin[BIN_M]:.6f}")
        elif iband == 2:
            assert abs(per_bin[BIN_GAMMA] - 1.0) < 1e-9, per_bin[BIN_GAMMA]
            assert abs(per_bin_sz[BIN_GAMMA] - 1.0) < 1e-9, per_bin_sz[BIN_GAMMA]
            note = f"pure spin-up @ Gamma: weight={per_bin[BIN_GAMMA]:.6f}, sz={per_bin_sz[BIN_GAMMA]:+.6f}"
        elif iband == 3:
            assert abs(per_bin[BIN_GAMMA] - 1.0) < 1e-9, per_bin[BIN_GAMMA]
            assert abs(per_bin_sz[BIN_GAMMA] - (-1.0)) < 1e-9, per_bin_sz[BIN_GAMMA]
            note = f"pure spin-down @ Gamma: weight={per_bin[BIN_GAMMA]:.6f}, sz={per_bin_sz[BIN_GAMMA]:+.6f}"
        else:
            note = "generic random state (unchecked)"
        print(f"{iband:>4} {total:>10.6f}   {note}")

    print("\nGround-truth self-check PASSED (all bands sum to 1; targeted bins match design).")

    # ----------------------------------------------------------------- #
    # 3) Write the wfc HDF5 file, per INTERFACE.md section 6:
    #    evc: (nbnd, 2*npol*igwx) float64, interleaved real/imag (i.e. the
    #    complex128 array viewed as float64).
    # ----------------------------------------------------------------- #
    evc_flat_complex = evc.reshape(nbnd, npol * igwx)          # (nbnd, npol*igwx) complex128
    evc_float = evc_flat_complex.view(np.float64)               # (nbnd, 2*npol*igwx) float64
    assert evc_float.shape == (nbnd, 2 * npol * igwx)

    os.makedirs(SAVE_DIR, exist_ok=True)
    with h5py.File(WFC_PATH, "w") as f:
        f.create_dataset("evc", data=evc_float)
        f.create_dataset("MillerIndices", data=miller)
        f.attrs["npol"] = npol
        f.attrs["igwx"] = igwx
        f.attrs["nbnd"] = nbnd
        f.attrs["ngw"] = igwx
        f.attrs["xk"] = np.array([0.0, 0.0, 0.0])
    print(f"\nWrote {WFC_PATH}")
    print(f"  evc shape={evc_float.shape} dtype={evc_float.dtype}")
    print(f"  MillerIndices shape={miller.shape} dtype={miller.dtype}")
    print(f"  attrs: npol={npol}, igwx={igwx}, nbnd={nbnd}, ngw={igwx}, xk=[0,0,0]")

    # Read-back sanity check: round-trip through HDF5 and re-verify the
    # targeted weights exactly as the kernel would compute them.
    with h5py.File(WFC_PATH, "r") as f:
        evc_rb = f["evc"][()].view(np.complex128).reshape(nbnd, npol, igwx)
        miller_rb = f["MillerIndices"][()]
    bins_rb = local_bin_of_miller(miller_rb[:, 0], miller_rb[:, 1])
    assert np.array_equal(bins_rb, bins)
    w0 = np.abs(evc_rb[0, 0, :]) ** 2 + np.abs(evc_rb[0, 1, :]) ** 2
    p0 = np.bincount(bins_rb, weights=w0, minlength=36)
    assert abs(p0[BIN_K] - 1.0) < 1e-9, "read-back mismatch for band 0"
    print("Read-back verification OK.")

    # ----------------------------------------------------------------- #
    # 4) Write a minimal data-file-schema.xml so the kernel's XML readers
    #    (unfold_geometry.load_sc_cell_from_xml / load_eigenvalues_from_xml)
    #    succeed. We use the PC cell (small, well-conditioned, physically
    #    the real MoS2/WSe2 hexagonal PC, ~6.15 Bohr / 120deg) here so the
    #    linear-algebra in the geometry loaders doesn't choke on anything --
    #    NOTE: this makes kfrac_pc/kcart in the kernel's output geometrically
    #    meaningless for this tiny synthetic system (the kernel will treat
    #    this small cell as if it were the SUPERCELL cell and further divide
    #    it by M=diag(6,6,1)). That is fine: this synthetic test validates
    #    ONLY weight/weight_sz/energy, which depend solely on MillerIndices
    #    and evc, not on the cell.
    # ----------------------------------------------------------------- #
    A_N0 = np.array([
        [36.9039484, 0.0, 0.0],
        [-18.43354066, 31.92782899, 0.0],
        [0.0, 0.0, 56.69178374],
    ])
    a_pc = primitive_cell(A_N0, np.diag([6, 6, 1]))
    alat = float(np.linalg.norm(a_pc[0]))

    energies_hartree = np.linspace(-0.5, 0.2, nbnd)  # arbitrary, monotonic, small
    hol_hartree = energies_hartree[0]  # vbm_index=0 is used explicitly by the test invocation

    def fmt_vec(v):
        return f"{v[0]:.10f} {v[1]:.10f} {v[2]:.10f}"

    xml_content = f"""<?xml version="1.0" encoding="UTF-8"?>
<synthetic_qe_output>
  <output>
    <atomic_structure alat="{alat:.10f}">
      <cell>
        <a1>{fmt_vec(a_pc[0])}</a1>
        <a2>{fmt_vec(a_pc[1])}</a2>
        <a3>{fmt_vec(a_pc[2])}</a3>
      </cell>
    </atomic_structure>
    <band_structure>
      <ks_energies>
        <eigenvalues>{" ".join(f"{e:.10f}" for e in energies_hartree)}</eigenvalues>
      </ks_energies>
      <highestOccupiedLevel>{hol_hartree:.10f}</highestOccupiedLevel>
    </band_structure>
  </output>
</synthetic_qe_output>
"""
    with open(XML_PATH, "w") as f:
        f.write(xml_content)
    print(f"Wrote {XML_PATH}")
    print(f"  alat={alat:.6f} Bohr, cell=PC (~6.15 Bohr hexagonal), nbnd={nbnd} fake eigenvalues (Hartree)")

    print("\nSYNTHETIC WFC GENERATION OK")
    print(f"prefix for the kernel: {os.path.join(OUT_DIR, 'MoS2-WSe2-synthetic')}")


if __name__ == "__main__":
    main()
