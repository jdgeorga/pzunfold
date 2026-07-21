"""Quantum ESPRESSO HDF5 wavefunction reader.

Reads <prefix>.save/{wfc1.hdf5, data-file-schema.xml}. Asserts the wavefunction
is at Gamma (v1 is Gamma-only). Full-sphere storage (noncollinear/SOC, or any
non-gamma_only run) is read directly; gamma_only half-sphere storage is
reconstructed (see reconstruct_full_sphere, Task 6).
"""
import xml.etree.ElementTree as ET

import numpy as np
import h5py

from ..constants import HARTREE_EV
from .base import ReaderMeta


class NonGammaError(ValueError):
    """Raised when the wavefunction is not at Gamma (unsupported in v1)."""


def load_sc_cell_from_xml(xml_path):
    tree = ET.parse(xml_path)
    node = tree.find("output/atomic_structure")
    if node is None:
        raise ValueError(f"no output/atomic_structure in {xml_path}")
    alat = float(node.attrib["alat"])
    rows = [np.fromstring(c.text, sep=" ")
            for c in tree.findall("output/atomic_structure/cell/")]
    A = np.array(rows, dtype=float)
    if A.shape != (3, 3):
        raise ValueError(f"bad cell shape {A.shape} from {xml_path}")
    return A, alat


def load_eigenvalues_from_xml(xml_path):
    tree = ET.parse(xml_path)
    evs = [np.fromstring(n.text, sep=" ")
           for n in tree.findall("output/band_structure/ks_energies/eigenvalues")]
    if not evs:
        raise ValueError(f"no eigenvalues in {xml_path}")
    ev = np.array(evs, dtype=float)[0] * HARTREE_EV  # Gamma: single k row
    hol_node = tree.find("output/band_structure/highestOccupiedLevel")
    hol = float(hol_node.text) * HARTREE_EV if hol_node is not None else None
    return ev, hol


def _read_gamma_only(xml_path):
    tree = ET.parse(xml_path)
    for tag in tree.iter():
        if tag.tag.endswith("gamma_only") and tag.text:
            return tag.text.strip().lower() in ("true", ".true.", "1")
    return False


class QEHDF5Reader:
    def __init__(self, prefix, *, allow_reconstruct=True, k_tol=1e-6):
        self.prefix = prefix
        self._wfc = f"{prefix}.save/wfc1.hdf5"
        self._xml = f"{prefix}.save/data-file-schema.xml"
        self.allow_reconstruct = allow_reconstruct

        with h5py.File(self._wfc, "r") as f:
            npol = int(f.attrs["npol"])
            igwx = int(f.attrs["igwx"])
            nbnd = int(f["evc"].shape[0])
            if "xk" not in f.attrs:
                raise NonGammaError(
                    "wfc HDF5 has no 'xk' attribute; cannot confirm this is a "
                    "Gamma-point calculation"
                )
            xk = np.array(f.attrs["xk"], dtype=float)
            miller = f["MillerIndices"][()].astype(np.int64)
        if np.linalg.norm(xk) > k_tol:
            raise NonGammaError(
                f"pzunfold v1 is Gamma-only; this wfc is at xk={xk}. "
                "Finite-k unfolding is on the roadmap (docs/roadmap.md)."
            )
        gamma_only = _read_gamma_only(self._xml)
        # half-sphere reconstruction (npol must be 1 for gamma-trick) -> Task 6
        self._reconstructed = False
        self._miller = miller
        self._igwx_raw = igwx
        if gamma_only and allow_reconstruct and npol == 1:
            from .halfsphere import needs_reconstruction
            if needs_reconstruction(miller):
                self._reconstructed = True  # coeffs() mirrors on read (Task 6)

        A, alat = load_sc_cell_from_xml(self._xml)
        self._meta = ReaderMeta(npol=npol, igwx=self.miller.shape[0], nbnd=nbnd,
                                xk=xk, gamma_only=gamma_only, sc_cell=A, alat=alat)

    @property
    def meta(self):
        return self._meta

    @property
    def miller(self):
        if self._reconstructed:
            from .halfsphere import reconstruct_miller
            return reconstruct_miller(self._miller)
        return self._miller

    def coeffs(self, bands):
        bands = list(bands)
        with h5py.File(self._wfc, "r") as f:
            evc = f["evc"]
            npol = int(f.attrs["npol"])
            igwx = self._igwx_raw
            out = np.empty((len(bands), npol, igwx), dtype=np.complex128)
            for i, b in enumerate(bands):
                out[i] = evc[b].view(np.complex128).reshape(npol, igwx)
        if self._reconstructed:
            from .halfsphere import reconstruct_coeffs
            out = reconstruct_coeffs(out, self._miller)
        return out

    @property
    def eigenvalues_eV(self):
        ev, _ = load_eigenvalues_from_xml(self._xml)
        return ev

    def e_vbm_eV(self, vbm_index):
        ev, hol = load_eigenvalues_from_xml(self._xml)
        if 0 <= vbm_index < ev.shape[0]:
            return float(ev[vbm_index])
        return float(hol) if hol is not None else float("nan")
