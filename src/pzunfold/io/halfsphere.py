"""Reconstruct a full G-sphere from QE gamma_only half-sphere storage.

QE's gamma-trick stores only one of each (G, -G) pair plus G=0, using the
reality condition C(-G) = conj(C(G)) for a Gamma-point state. The Popescu-Zunger
binning assumes the full sphere: -G partners land in a DIFFERENT bin, and the
sum rule needs both halves. This module rebuilds the full sphere so binning and
Sigma_k P = 1 are correct.

Detection: half-sphere storage contains G=0 exactly once and no -G partner for
any nonzero G. Full-sphere storage contains both G and -G.
"""
import numpy as np


def _is_zero(miller):
    return np.all(miller == 0, axis=1)


def needs_reconstruction(miller):
    """True if `miller` looks like half-sphere (no -G partners present)."""
    miller = np.asarray(miller)
    nz = ~_is_zero(miller)
    if not np.any(nz):
        return False
    keys = {tuple(g) for g in miller[nz]}
    neg_present = any((-g[0], -g[1], -g[2]) in keys for g in miller[nz])
    return not neg_present


def reconstruct_miller(miller):
    """Full-sphere Miller indices: G=0 once, then G and -G for each nonzero G."""
    miller = np.asarray(miller)
    zero = miller[_is_zero(miller)]
    pos = miller[~_is_zero(miller)]
    return np.vstack([zero, pos, -pos]).astype(miller.dtype)

def reconstruct_coeffs(coeffs, miller):
    """Full-sphere coefficients aligned with reconstruct_miller ordering.

    coeffs: (nb, npol, igwx_half) complex128 in the SAME order as `miller`.
    Returns (nb, npol, igwx_full) with C(-G) = conj(C(G)); G=0 unchanged.
    """
    miller = np.asarray(miller)
    zmask = _is_zero(miller)
    c_zero = coeffs[:, :, zmask]
    c_pos = coeffs[:, :, ~zmask]
    return np.concatenate([c_zero, c_pos, np.conj(c_pos)], axis=2)
