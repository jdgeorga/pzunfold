"""Backend-agnostic wavefunction reader interface."""
from dataclasses import dataclass
from typing import Protocol, Sequence, runtime_checkable

import numpy as np


@dataclass
class ReaderMeta:
    npol: int
    igwx: int
    nbnd: int
    xk: np.ndarray          # (3,) crystal/cartesian k of the wfc; v1 requires ~0
    gamma_only: bool        # True if half-sphere gamma-trick storage was used
    sc_cell: np.ndarray     # (3,3) supercell lattice, Bohr
    alat: float             # Bohr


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
