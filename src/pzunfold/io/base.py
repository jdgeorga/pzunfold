"""Backend-agnostic wavefunction reader interface."""
from dataclasses import dataclass, field
from typing import Protocol, Sequence, runtime_checkable

import numpy as np


@dataclass
class ReaderMeta:
    npol: int
    igwx: int
    nbnd: int
    xk: np.ndarray          # (3,) ABSOLUTE Cartesian k of the wfc, 1/Bohr,
                            # 2*pi convention (NOT tpiba -- see io/qe.py)
    gamma_only: bool        # True if half-sphere gamma-trick storage was used
    sc_cell: np.ndarray     # (3,3) supercell lattice, Bohr
    alat: float             # Bohr
    # (3,) SC-fractional coordinates of xk in the SC reciprocal basis, NOT
    # reduced mod 1. Exactly-Gamma wavefunctions carry a literal +0.0 triple.
    K_frac: np.ndarray = field(default_factory=lambda: np.zeros(3))
    ik: int = 1             # 1-based QE k-point index (wfc<ik>.hdf5)


@runtime_checkable
class WavefunctionReader(Protocol):
    @property
    def meta(self) -> ReaderMeta: ...
    @property
    def miller(self) -> np.ndarray: ...            # (igwx, 3) int
    def coeffs(self, bands: Sequence[int]) -> np.ndarray: ...  # (nb, npol, igwx) complex128
    @property
    def eigenvalues_eV(self) -> np.ndarray: ...    # (nbnd,)
    def e_vbm_eV(self, vbm_index: int) -> float: ...
