"""Bin assignment and folding-k-point geometry for diagonal-M Gamma unfolding.

For M = diag(m1,m2,m3) and supercell K=0 the Popescu-Zunger weight collapses to
binning plane waves by Miller index mod M (INTERFACE contract). This module owns
that rule and the det(M) folding k-points; geometry.py owns the lattice math.
"""
import numpy as np

from .geometry import (
    primitive_cell, reciprocal_lattice, centered_index, high_symmetry_fracs,
)


def diag_M(M):
    M = np.asarray(M)
    if M.shape != (3, 3):
        raise ValueError("M must be 3x3")
    if np.any(M - np.diag(np.diag(M)) != 0):
        raise NotImplementedError("pzunfold v1 supports diagonal M only.")
    m = np.diag(M).astype(int)
    if np.any(m <= 0):
        raise ValueError("M diagonal entries must be positive integers")
    return int(m[0]), int(m[1]), int(m[2])


def n_bins(M):
    m1, m2, m3 = diag_M(M)
    return m1 * m2 * m3


def bin_of_miller(miller, M):
    """Flat bin index b = (n1*m2 + n2)[*m3 + n3] for each plane wave (floor-mod)."""
    m1, m2, m3 = diag_M(M)
    miller = np.asarray(miller)
    n1 = np.mod(miller[:, 0], m1)
    n2 = np.mod(miller[:, 1], m2)
    if m3 != 1:
        n3 = np.mod(miller[:, 2], m3)
        return (n1 * m2 + n2) * m3 + n3
    return n1 * m2 + n2


class Folding:
    """The det(M) primitive k-points that fold to supercell K (v1: K=0)."""

    def __init__(self, sc_cell, M, K_frac=(0.0, 0.0, 0.0)):
        self.sc_cell = np.asarray(sc_cell, dtype=float)
        self.M = np.asarray(M)
        self.K_frac = np.asarray(K_frac, dtype=float)
        if not np.allclose(self.K_frac, 0.0, atol=1e-8):
            raise ValueError(
                f"pzunfold v1 is Gamma-only; K_frac={self.K_frac} != 0. "
                "Finite-k unfolding is on the roadmap (docs/roadmap.md)."
            )
        self._build()

    def _build(self):
        m1, m2, m3 = diag_M(self.M)
        a_pc = primitive_cell(self.sc_cell, self.M)
        b_pc = reciprocal_lattice(a_pc)
        recs = []
        for n1 in range(m1):
            for n2 in range(m2):
                for n3 in range(m3):
                    b = (n1 * m2 + n2) * m3 + n3 if m3 != 1 else n1 * m2 + n2
                    nc = np.array([centered_index(n1, m1),
                                   centered_index(n2, m2),
                                   centered_index(n3, m3)])
                    frac = nc / np.array([m1, m2, m3], dtype=float)
                    recs.append((b, (n1, n2, n3), tuple(nc), tuple(frac),
                                 tuple(frac @ b_pc)))
        recs.sort(key=lambda r: r[0])
        self.nk = len(recs)
        self.n_raw = np.array([r[1] for r in recs], dtype=int)
        self.n_centered = np.array([r[2] for r in recs], dtype=int)
        self.kfrac_pc = np.array([r[3] for r in recs], dtype=float)
        self.kcart = np.array([r[4] for r in recs], dtype=float)
        self.bin_n1n2 = self.n_raw[:, :2].astype(np.int32)
        self._b_pc = b_pc

    def bins_of(self, miller):
        return bin_of_miller(miller, self.M)

    def high_symmetry_path(self, corners=("G", "M", "K", "G"), tol=1e-6):
        """Subset of folding points on the piecewise-linear HS path (arc-length ordered)."""
        hs = high_symmetry_fracs()
        corner_cart = [hs[c] @ self._b_pc for c in corners]
        picked, ticks, x0 = [], [], 0.0
        for seg in range(len(corner_cart) - 1):
            p, q = corner_cart[seg], corner_cart[seg + 1]
            seg_vec = q - p
            seg_len = np.linalg.norm(seg_vec)
            if seg_len < tol:
                continue
            u = seg_vec / seg_len
            ticks.append((x0, corners[seg]))
            on_seg = []
            for i in range(self.nk):
                r = self.kcart[i] - p
                t = r @ u
                if -tol <= t <= seg_len + tol and np.linalg.norm(r - t * u) < 1e-4:
                    on_seg.append((t, i))
            on_seg.sort(key=lambda z: z[0])
            for t, i in on_seg:
                if picked and abs((x0 + t) - picked[-1][0]) < 1e-8 and i == picked[-1][1]:
                    continue
                picked.append((x0 + t, i))
            x0 += seg_len
        ticks.append((x0, corners[-1]))
        dedup = []
        for x, i in picked:
            if dedup and dedup[-1][1] == i and abs(dedup[-1][0] - x) < 1e-8:
                continue
            dedup.append((x, i))
        return {
            "idx": np.array([i for _, i in dedup], dtype=int),
            "xpath": np.array([x for x, _ in dedup], dtype=float),
            "labels": ticks,
            "corner_names": list(corners),
        }
