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

from .folding import n_bins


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
        assert len(b) == len(self._labels) + 1, "need len(labels)-1 interior boundaries"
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
        lz = np.mod(miller[:, 2], self.nz)
        return {"col_of_g": col_of_g, "lz": lz, "n_col": unique_hk.shape[0],
                "unique_hk": unique_hk}

    def compute(self, coeffs_band, bins, meta, pre):
        npol = coeffs_band.shape[0]
        nk = int(bins.max()) + 1 if bins.size else n_bins(np.diag([1, 1, 1]))
        nk = max(nk, 36)
        col_of_g, lz, n_col = pre["col_of_g"], pre["lz"], pre["n_col"]
        # bin of each unique column: take bins at first occurrence of each column.
        bin_of_col = np.zeros(n_col, dtype=int)
        seen = np.full(n_col, False)
        for g, col in enumerate(col_of_g):
            if not seen[col]:
                bin_of_col[col] = bins[g]; seen[col] = True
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
        return {}

    def compute(self, coeffs_band, bins, meta, pre):
        nk = max(int(bins.max()) + 1 if bins.size else 36, 36)
        up = np.abs(coeffs_band[0]) ** 2
        dn = np.abs(coeffs_band[1]) ** 2 if coeffs_band.shape[0] > 1 else 0.0
        return np.bincount(bins, weights=up - dn, minlength=nk)[:, None]
