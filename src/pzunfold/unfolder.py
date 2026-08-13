"""Numpy-only unfolding loop (no MPI, no matplotlib).

K-INDEPENDENT BY CONSTRUCTION: the bin assignment is Miller-index-mod-M, which
does not depend on the SC k-point (the K_i terms cancel in the mod-m_i
comparison -- see pzunfold.folding's module docstring). Nothing in this loop
needs to know K; the SC k-point only moves the coset REPRESENTATIVE that
`Folding` reports as kfrac_pc/kcart.
"""
import warnings
from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class UnfoldResult:
    weight: np.ndarray                    # (nbnd, nk)
    weight_sz: Optional[np.ndarray]       # (nbnd, nk) or None
    weight_proj: Optional[np.ndarray]     # (nbnd, nk, nproj) or None
    proj_labels: tuple                    # ("MoS2","WSe2",...) or ()
    energy: np.ndarray                    # (nbnd,) eV
    folding: object
    meta: object
    vbm_index: int
    e_vbm_eV: float
    band_start: int
    band_end: int


def unfold(reader, folding, projectors=(), bands=None, batch_size=8, vbm_index=None):
    meta = reader.meta
    miller = reader.miller
    bins = folding.bins_of(miller)
    nk = folding.nk
    npol = meta.npol

    if bands is None:
        bands = list(range(meta.nbnd))
    band_start, band_end = bands[0], bands[-1] + 1
    nb = len(bands)

    weight = np.zeros((nb, nk))
    weight_sz = np.zeros((nb, nk)) if npol >= 2 else None

    pre = [p.precompute(miller, folding, meta) for p in projectors]
    proj_labels = tuple(lbl for p in projectors for lbl in p.labels)
    nproj = len(proj_labels)
    weight_proj = np.zeros((nb, nk, nproj)) if nproj else None

    for lo in range(0, nb, batch_size):
        chunk = bands[lo:lo + batch_size]
        c = reader.coeffs(chunk)   # (len(chunk), npol, igwx)
        for j in range(len(chunk)):
            cj = c[j]
            abs2 = (cj.real ** 2 + cj.imag ** 2)     # (npol, igwx)
            w_scalar = abs2.sum(axis=0)
            weight[lo + j] = np.bincount(bins, weights=w_scalar, minlength=nk)
            if weight_sz is not None:
                w_sz = abs2[0] - abs2[1]
                weight_sz[lo + j] = np.bincount(bins, weights=w_sz, minlength=nk)
            if weight_proj is not None:
                col = 0
                for p, pr in zip(projectors, pre):
                    out = p.compute(cj, bins, meta, pr)  # (nk, p_nproj)
                    weight_proj[lo + j, :, col:col + out.shape[1]] = out
                    col += out.shape[1]

    row_sums = weight.sum(axis=1)
    if not np.allclose(row_sums, 1.0, atol=1e-6):
        raise ValueError(f"sum rule violated: rows in [{row_sums.min()}, {row_sums.max()}]")

    energy = reader.eigenvalues_eV[np.asarray(bands, dtype=int)]
    if vbm_index is None:
        warnings.warn(
            "vbm_index not provided; defaulting to band 0 — "
            "energy-relative-to-VBM plots will be referenced to the lowest band",
            stacklevel=2,
        )
        vbm_index = 0
    return UnfoldResult(weight, weight_sz, weight_proj, proj_labels, energy,
                        folding, meta, vbm_index, reader.e_vbm_eV(vbm_index),
                        band_start, band_end)
