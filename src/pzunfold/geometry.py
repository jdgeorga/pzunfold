"""Pure-numpy lattice geometry for supercell band unfolding.

No I/O, no MPI, no DFT-code specifics. Single source of truth for lattice
conventions shared by folding.py, the unfolder, plotting, and tests.
"""
import numpy as np


def reciprocal_lattice(cell):
    """Reciprocal lattice (2*pi convention), rows = b1,b2,b3; b_i . a_j = 2*pi delta_ij."""
    cell = np.asarray(cell, dtype=float)
    return 2.0 * np.pi * np.linalg.inv(cell).T


def primitive_cell(sc_cell, M):
    """Primitive lattice vectors a = M^{-1} A (rows are lattice vectors)."""
    sc_cell = np.asarray(sc_cell, dtype=float)
    M = np.asarray(M, dtype=float)
    return np.linalg.inv(M) @ sc_cell


def centered_index(n, m):
    """Map n in [0,m) to the representative closest to 0 in (-m/2, m/2]."""
    n = int(n)
    return n if n <= m // 2 else n - m


def high_symmetry_fracs():
    """Standard hexagonal high-symmetry points in PC-fractional (b1,b2) coords."""
    return {
        "G": np.array([0.0, 0.0, 0.0]),
        "M": np.array([0.5, 0.0, 0.0]),
        "K": np.array([1.0 / 3.0, 1.0 / 3.0, 0.0]),
        "Kp": np.array([2.0 / 3.0, 2.0 / 3.0, 0.0]),
    }
