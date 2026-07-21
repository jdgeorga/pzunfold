"""Spatial/region projectors for the unfolded weight (weight_proj axis).

A Projector maps a supercell band's plane-wave coefficients to an (nk, nproj)
array that sums, over proj, to the scalar per-bin weight. LayerZProjector is the
built-in: it partitions the out-of-plane (z) density into N labeled intervals via
a rigorous 1-D Parseval factorization (G-space bins and the z-projection commute
because bin membership depends only on in-plane (h,k)).

Sz is NOT a spatial projector; it is computed natively by the unfolder and stored
in `weight_sz`. SzProjector is a thin convenience for users who want Sz expressed
through the uniform weight_proj interface.
"""
from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class Projector(Protocol):
    @property
    def labels(self) -> tuple: ...
    def precompute(self, miller, folding, meta) -> dict: ...
    def compute(self, coeffs_band, bins, meta, pre) -> np.ndarray: ...  # (nk, nproj)


def layer_boundaries_from_atoms(z_positions_frac):
    """Midpoint boundaries between sorted fractional-z atom groups (example helper)."""
    z = np.sort(np.asarray(z_positions_frac))
    return list((z[:-1] + z[1:]) / 2.0)


class LayerZProjector:
    """Partition z-density into len(labels) intervals bounded by boundaries_frac.

    boundaries_frac: interior fractional-z split points (len = nlayers - 1), in (0,1).
    labels: nlayers names. nz: out-of-plane FFT length (must match the wfc's fftgrid[2]
    so that l mod nz has no aliasing).
    """
    def __init__(self, boundaries_frac, labels, nz):
        self._labels = tuple(labels)
        self.nz = int(nz)
        b = [0.0] + sorted(float(x) for x in boundaries_frac) + [1.0]
        if len(b) != len(self._labels) + 1:
            raise ValueError(
                "LayerZProjector: need len(labels)-1 interior boundaries in "
                "(0,1); got {} boundaries for {} labels".format(
                    len(b) - 2, len(self._labels)
                )
            )
        # z-mask per layer over the nz grid (fractional-z of grid point j is j/nz).
        zj = (np.arange(self.nz) + 0.5) / self.nz
        self._masks = np.stack(
            [((zj >= b[i]) & (zj < b[i + 1])).astype(float) for i in range(len(self._labels))]
        )  # (nlayers, nz); partition of unity by construction

    @property
    def labels(self):
        return self._labels

    def precompute(self, miller, folding, meta):
        miller = np.asarray(miller)
        unique_hk, col_of_g = np.unique(miller[:, :2], axis=0, return_inverse=True)
        col_of_g = col_of_g.reshape(-1)
        n_col = unique_hk.shape[0]
        lz = np.mod(miller[:, 2], self.nz)
        # Guard against z-aliasing: two plane waves colliding onto the same
        # (column, lz) cell would silently clobber a coefficient in
        # `phi[col_of_g, lz] = ...` below (e.g. if nz is smaller than the
        # actual l-range of this wavefunction's FFT grid).
        flat = col_of_g.astype(np.int64) * self.nz + lz.astype(np.int64)
        if np.unique(flat).size != miller.shape[0]:
            raise ValueError(
                f"LayerZProjector: nz={self.nz} too small for the l-range — "
                "(column, l mod nz) collisions detected; set nz to the FFT grid's z length."
            )
        # bin depends only on (h,k); derive per-column bin via the folding's own rule.
        bins = folding.bins_of(miller)
        bin_of_col = np.empty(n_col, dtype=int)
        bin_of_col[col_of_g] = bins
        return {"col_of_g": col_of_g, "lz": lz, "n_col": n_col,
                "bin_of_col": bin_of_col, "nk": folding.nk}

    def compute(self, coeffs_band, bins, meta, pre):
        npol = coeffs_band.shape[0]
        nk = pre["nk"]
        col_of_g, lz, n_col, bin_of_col = (
            pre["col_of_g"], pre["lz"], pre["n_col"], pre["bin_of_col"]
        )
        rho_bin = np.zeros((nk, self.nz))
        for s in range(npol):
            phi = np.zeros((n_col, self.nz), dtype=np.complex128)
            phi[col_of_g, lz] = coeffs_band[s]
            phi_z = np.fft.ifft(phi, axis=1) * self.nz
            rho_col = phi_z.real ** 2 + phi_z.imag ** 2
            np.add.at(rho_bin, bin_of_col, rho_col)
        # Parseval rescale so sum over (z,bin) == this band's total |C|^2 exactly.
        total_c2 = float((np.abs(coeffs_band) ** 2).sum())
        rho_tot = rho_bin.sum()
        scale = total_c2 / rho_tot if rho_tot > 0 else 0.0
        return (rho_bin[:, None, :] * self._masks[None, :, :]).sum(axis=2) * scale  # (nk, nlayers)


class SzProjector:
    """Sz expressed through the projector interface (npol=2 only)."""
    labels = ("Sz",)

    def precompute(self, miller, folding, meta):
        return {"nk": folding.nk}

    def compute(self, coeffs_band, bins, meta, pre):
        if coeffs_band.shape[0] != 2:
            raise ValueError("SzProjector requires npol=2")
        nk = pre["nk"]
        up = np.abs(coeffs_band[0]) ** 2
        dn = np.abs(coeffs_band[1]) ** 2
        return np.bincount(bins, weights=up - dn, minlength=nk)[:, None]
