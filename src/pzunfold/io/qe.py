"""Quantum ESPRESSO HDF5 wavefunction reader.

Reads ``<prefix>.save/{wfc<ik>.hdf5, data-file-schema.xml}`` at an arbitrary
k-point index and derives that k-point's SC-fractional coordinate ``K_frac``
(see :meth:`QEHDF5Reader.__init__`). Full-sphere storage (noncollinear/SOC, or
any non-gamma_only run) is read directly; gamma_only half-sphere storage is
reconstructed (see ``reconstruct_full_sphere``).

Units of the HDF5 ``xk`` attribute -- MEASURED, not assumed
-----------------------------------------------------------
``wfc<ik>.hdf5``'s ``xk`` attribute is **already absolute Cartesian reciprocal
space in 1/Bohr with the 2*pi convention**. It is NOT in tpiba (2*pi/alat)
units, so it must NOT be multiplied by ``2*pi/alat``. The XML's
``<k_point>`` IS in tpiba, and the two are related by

    xk[1/Bohr] = xml_k_point[tpiba] * (2*pi/alat)

Measured on real production files (BP primitive, alat = 8.752055048 Bohr):
XML ``<k_point>`` row 2 = ``0.05`` -> HDF5 ``wfc3.hdf5`` ``xk[0]`` =
``0.03589549`` = ``0.05 * 2*pi/8.752055048``. Confirmed independently on the
WSe2 primitive and on the 68-atom supercell (alat = 43.479348 Bohr), i.e.
across very different ``alat``. :meth:`_kfrac_from_xk` therefore converts with

    K_frac = solve(B.T, xk)        equivalently  (A_sc @ xk) / (2*pi)

and :meth:`__init__` asserts the tpiba<->1/Bohr relation above as a live
cross-check on every read.
"""
import operator
import xml.etree.ElementTree as ET

import numpy as np
import h5py

from ..constants import HARTREE_EV
from ..geometry import reciprocal_lattice
from .base import ReaderMeta


class NonGammaError(ValueError):
    """Raised when the wavefunction's k-point cannot be determined at all.

    Historically (v1, Gamma-only) this also fired for any ``xk != 0``. Finite-k
    unfolding is now supported, so a nonzero ``xk`` is accepted and threaded
    through as ``K_frac``; this exception now only signals that ``xk`` is
    *missing*, i.e. the k-point is unknowable and must not be assumed to be
    Gamma.
    """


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


def load_eigenvalues_from_xml(xml_path, ik_row=0):
    """Eigenvalues (eV) for ONE k-point row, plus the global highestOccupiedLevel.

    ``ik_row`` is the ZERO-BASED index of the ``<ks_energies>`` block, i.e. the
    public 1-based ``ik`` minus 1 (see :class:`QEHDF5Reader` for the single
    conversion point). Selecting the wrong row here is silent and produces a
    PASSING sum rule with wrong energies, so the row is an explicit argument
    rather than a hardcoded ``[0]``.
    """
    tree = ET.parse(xml_path)
    evs = [np.fromstring(n.text, sep=" ")
           for n in tree.findall("output/band_structure/ks_energies/eigenvalues")]
    if not evs:
        raise ValueError(f"no eigenvalues in {xml_path}")
    if not 0 <= ik_row < len(evs):
        raise IndexError(
            f"ik_row={ik_row} out of range: {xml_path} has {len(evs)} "
            f"ks_energies block(s) (valid public ik: 1..{len(evs)})"
        )
    ev = np.array(evs[ik_row], dtype=float) * HARTREE_EV
    hol_node = tree.find("output/band_structure/highestOccupiedLevel")
    hol = float(hol_node.text) * HARTREE_EV if hol_node is not None else None
    return ev, hol


def load_kpoints_from_xml(xml_path):
    """All ``<ks_energies>/<k_point>`` rows, in tpiba (2*pi/alat) units.

    Returns ``None`` if the XML carries no ``<k_point>`` elements at all (some
    reduced/synthetic XMLs omit them), so callers can skip the cross-check
    rather than crash.
    """
    tree = ET.parse(xml_path)
    nodes = tree.findall("output/band_structure/ks_energies/k_point")
    if not nodes:
        return None
    return np.array([np.fromstring(n.text, sep=" ") for n in nodes], dtype=float)


def _read_gamma_only(xml_path):
    tree = ET.parse(xml_path)
    for tag in tree.iter():
        if tag.tag.endswith("gamma_only") and tag.text:
            return tag.text.strip().lower() in ("true", ".true.", "1")
    return False


def _as_bool_flag(value):
    """Interpret a QE HDF5 logical attribute (b'.TRUE.' / '.FALSE.' / 0 / 1)."""
    if isinstance(value, bytes):
        value = value.decode()
    if isinstance(value, str):
        return value.strip().lower() in ("true", ".true.", "t", "1")
    return bool(np.asarray(value).ravel()[0])


class QEHDF5Reader:
    """Read one k-point of a QE HDF5 wavefunction.

    ``ik`` is **1-based**, matching Quantum ESPRESSO's own numbering: it is the
    ``N`` in ``wfc<N>.hdf5`` and the value QE stores in the file's ``ik``
    attribute. That is the single public indexing convention, and it is
    converted to the zero-based XML ``<ks_energies>`` row exactly once, here::

        self.ik_row = ik - 1

    ``ik`` then drives ALL FOUR consumers -- the ``wfc<ik>.hdf5`` filename, the
    XML eigenvalue row (:attr:`eigenvalues_eV`), the XML k-point cross-check,
    and :meth:`e_vbm_eV` -- because threading it through only some of them
    yields wrong energies with a PASSING sum rule.

    ``ik`` is validated with :func:`operator.index`, not ``int()`` -- see the
    ``__init__`` comment for why truncation, string parsing and ``bool`` are all
    silently wrong rather than merely sloppy.

    Refusals, all of which would otherwise produce a PASSING sum rule (see
    ``docs/methods.md`` §7 "What the reader refuses"):

    * a PARTIAL ``bg1``/``bg2``/``bg3`` set -- all three or none;
    * no ``bg`` attributes at all when ``xk`` is not exactly zero (the XML-cell
      fallback is legacy compatibility for exactly-Gamma files only);
    * ``gamma_only`` half-sphere storage when ``xk`` is not exactly zero, since
      ``C(-G) = C(G)*`` holds only for the real wavefunction at Gamma.

    ``k_tol`` is retained for API compatibility but **no longer gates anything**:
    it existed only for the v1 "is this really Gamma?" assertion, which finite-k
    support removed. The consistency cross-checks performed here (bg vs the XML
    cell, and HDF5 ``xk`` vs the XML ``<k_point>``) use their own fixed
    rtol/atol of 1e-8, not ``k_tol``.
    """

    def __init__(self, prefix, *, ik=1, allow_reconstruct=True, k_tol=1e-6):
        # operator.index(), NOT int(): `int()` truncates (ik=1.9 -> 1), accepts
        # numeric strings ("2" -> 2) and accepts bools (True -> 1). Each of
        # those silently selects a DIFFERENT k-point than the caller asked for,
        # and every downstream check would still pass because the filename, the
        # HDF5 attribute and the XML row would all be consistent with the wrong
        # index. `operator.index` accepts only genuine integers.
        if isinstance(ik, (bool, np.bool_)):
            raise TypeError(f"ik must be an integer, not a bool; got ik={ik!r}")
        try:
            ik = operator.index(ik)
        except TypeError:
            raise TypeError(
                f"ik must be an integer (1-based QE convention); got "
                f"{type(ik).__name__} {ik!r}. Values are not truncated, parsed "
                "or rounded for you."
            ) from None
        if ik < 1:
            raise ValueError(f"ik is 1-based (QE convention); got ik={ik}")
        self.prefix = prefix
        self.ik = ik
        self.ik_row = ik - 1          # the ONE public->XML index conversion
        self._wfc = f"{prefix}.save/wfc{ik}.hdf5"
        self._xml = f"{prefix}.save/data-file-schema.xml"
        self.allow_reconstruct = allow_reconstruct

        with h5py.File(self._wfc, "r") as f:
            npol = int(f.attrs["npol"])
            igwx = int(f.attrs["igwx"])
            nbnd = int(f["evc"].shape[0])
            if "xk" not in f.attrs:
                raise NonGammaError(
                    "wfc HDF5 has no 'xk' attribute; the k-point is unknowable "
                    "and must not be assumed to be Gamma"
                )
            xk = np.array(f.attrs["xk"], dtype=float)
            ik_attr = int(f.attrs["ik"]) if "ik" in f.attrs else None
            gamma_only_h5 = (_as_bool_flag(f.attrs["gamma_only"])
                             if "gamma_only" in f.attrs else None)
            mi = f["MillerIndices"]
            miller = mi[()].astype(np.int64)
            # PRIMARY reciprocal basis: read from the SAME dataset as the Miller
            # indices, so K_frac and the Miller indices provably come from one
            # file and one basis. QE writes bg1/bg2/bg3 here in absolute 1/Bohr
            # (2*pi convention), matching xk.
            # ALL THREE or NONE -- a partial set is corruption, not a legacy
            # file, and quietly falling back to the XML cell for it would
            # destroy the very property this read exists to establish.
            present = [f"bg{i}" in mi.attrs for i in (1, 2, 3)]
            if all(present):
                bg = np.array([np.asarray(mi.attrs[f"bg{i}"], dtype=float)
                               for i in (1, 2, 3)])
            elif any(present):
                missing = [f"bg{i}" for i, p in zip((1, 2, 3), present) if not p]
                raise ValueError(
                    f"{self._wfc} MillerIndices carries a PARTIAL reciprocal "
                    f"basis (missing {', '.join(missing)}). bg1/bg2/bg3 must be "
                    "all present or all absent; a partial set means the file is "
                    "corrupt or was written by an unknown code path, and must "
                    "not be silently replaced by the XML cell."
                )
            else:
                bg = None

        if xk.shape != (3,):
            raise ValueError(f"wfc HDF5 'xk' must have shape (3,), got {xk.shape}")
        if not np.all(np.isfinite(xk)):
            raise ValueError(f"wfc HDF5 'xk' is not finite: {xk}")

        # The HDF5 'ik' attribute, the filename and the XML row are ONE coupled
        # record -- disagreement means the caller is about to pair one k-point's
        # coefficients with another k-point's energies.
        if ik_attr is not None and ik_attr != ik:
            raise ValueError(
                f"k-point index mismatch: {self._wfc} carries ik={ik_attr} but "
                f"was opened as ik={ik}. The filename, the HDF5 'ik' attribute "
                "and the XML eigenvalue row must all refer to the same k-point."
            )

        # Cell BEFORE the k-point work: the reciprocal basis (and hence K_frac
        # and the tpiba cross-check) needs A and alat.
        A, alat = load_sc_cell_from_xml(self._xml)
        B_xml = reciprocal_lattice(A)
        if bg is None:
            # LEGACY COMPATIBILITY, GAMMA ONLY. Older/synthetic files carry no
            # bg attrs. At exactly-zero xk that is harmless: K_frac is the
            # literal +0.0 triple regardless of which basis is used, so the XML
            # cell cannot introduce a basis mismatch into any k-point label.
            #
            # At FINITE K it is not harmless. K_frac = solve(B.T, xk) is only
            # meaningful if B is the SAME basis the stored MillerIndices are
            # expressed in; taking B from the XML cell instead ASSUMES that
            # equality rather than reading it, which is exactly the proof
            # (locked item 2) that the finite-K path rests on. A cell that is
            # correct to 6 printed digits but not to the last bit would shift
            # every K_frac by an amount no sum rule can see. So: refuse.
            if not np.all(xk == 0.0):
                raise ValueError(
                    f"{self._wfc} has no MillerIndices bg1/bg2/bg3 attributes "
                    f"and xk={xk} is not exactly zero. At finite K the "
                    "reciprocal basis MUST come from the same dataset as the "
                    "Miller indices, so that K_frac and the indices provably "
                    "share one basis; deriving it from the XML cell instead is "
                    "an unverifiable assumption. The XML-cell fallback is "
                    "permitted only at exactly-Gamma (legacy compatibility)."
                )
            B = B_xml
            self.bg_source = "xml_cell"
        else:
            if bg.shape != (3, 3):
                raise ValueError(f"MillerIndices bg attrs have bad shape {bg.shape}")
            # allclose, NOT byte equality: QE's bg and 2*pi*inv(A).T are the same
            # basis computed by different code paths and differ in the last bits
            # (measured max |diff| ~1e-17 for BP, ~4e-16 for the 68-atom cell).
            if not np.allclose(bg, B_xml, rtol=1e-8, atol=1e-8):
                raise ValueError(
                    "MillerIndices bg1/bg2/bg3 disagree with the XML cell's "
                    f"reciprocal lattice:\n bg=\n{bg}\n 2*pi*inv(A).T=\n{B_xml}\n"
                    f" max|diff|={np.abs(bg - B_xml).max():.3e}"
                )
            B = bg
            self.bg_source = "h5_MillerIndices_attrs"
        self.bg = B

        K_frac = self._kfrac_from_xk(xk, B)

        # Live cross-check of the units finding in this module's docstring, and
        # simultaneously a check that the XML row really is this k-point.
        kpts_tpiba = load_kpoints_from_xml(self._xml)
        self.k_xml_tpiba = None
        if kpts_tpiba is not None:
            if not 0 <= self.ik_row < kpts_tpiba.shape[0]:
                raise IndexError(
                    f"ik={ik} has no XML k_point row (XML lists "
                    f"{kpts_tpiba.shape[0]} k-point(s))"
                )
            self.k_xml_tpiba = kpts_tpiba[self.ik_row]
            xk_from_xml = self.k_xml_tpiba * (2.0 * np.pi / alat)
            if not np.allclose(xk_from_xml, xk, rtol=1e-8, atol=1e-8):
                raise ValueError(
                    f"k-point mismatch between {self._wfc} and XML row "
                    f"{self.ik_row}: HDF5 xk={xk} (1/Bohr) but XML k_point="
                    f"{self.k_xml_tpiba} (tpiba) -> {xk_from_xml} (1/Bohr). "
                    "Either the files are from different runs, or xk is not in "
                    "the units this reader documents."
                )

        gamma_only_xml = _read_gamma_only(self._xml)
        if gamma_only_h5 is None:
            gamma_only = gamma_only_xml
        else:
            # Stop ignoring the HDF5 flag: it describes the storage layout of
            # THIS file, which is what half-sphere reconstruction depends on.
            if gamma_only_h5 != gamma_only_xml:
                raise ValueError(
                    f"gamma_only mismatch: {self._wfc} says {gamma_only_h5} but "
                    f"{self._xml} says {gamma_only_xml}. The storage layout of "
                    "the wavefunction file is ambiguous; refusing to guess."
                )
            gamma_only = gamma_only_h5

        # half-sphere reconstruction (npol must be 1 for gamma-trick)
        self._reconstructed = False
        self._miller = miller
        self._igwx_raw = igwx
        if gamma_only and allow_reconstruct and npol == 1:
            from .halfsphere import needs_reconstruction
            if needs_reconstruction(miller):
                # The gamma trick reconstructs the missing half sphere from
                # C(-G) = C(G)*. That identity follows from the wavefunction
                # being REAL, which holds ONLY at K = 0. At any other k-point
                # C(-G) is unrelated to C(G)*, so mirroring would invent
                # coefficients -- and the invented half is a complete partition
                # of plane waves, so the weights would still sum to 1 and no sum
                # rule would notice. Exact ==, not a tolerance: the identity is
                # exact or it is wrong.
                if not np.all(xk == 0.0):
                    raise ValueError(
                        f"{self._wfc} declares gamma_only=True and stores only "
                        f"a half sphere, but xk={xk} is not exactly zero. "
                        "Half-sphere reconstruction uses C(-G) = C(G)*, which "
                        "is valid only for the real wavefunction at Gamma. The "
                        "metadata is inconsistent (mixed or malformed); "
                        "refusing to reconstruct rather than fabricate "
                        "coefficients that would still satisfy the sum rule."
                    )
                self._reconstructed = True  # coeffs() mirrors on read

        self.k_tol = k_tol
        self._meta = ReaderMeta(npol=npol, igwx=self.miller.shape[0], nbnd=nbnd,
                                xk=xk, gamma_only=gamma_only, sc_cell=A, alat=alat,
                                K_frac=K_frac, ik=ik)

    @staticmethod
    def _kfrac_from_xk(xk, B):
        """SC-fractional k from absolute (1/Bohr, 2*pi convention) Cartesian xk.

        ``xk = K_frac @ B`` with B's ROWS = b1,b2,b3, hence
        ``K_frac = solve(B.T, xk)``, equivalently ``(A_sc @ xk) / (2*pi)``.
        NOT ``xk * 2*pi/alat`` -- see the module docstring.

        ``K_frac`` is deliberately NOT reduced mod 1. With ``K_i = q + f``
        (integer q, fractional f) and ``n_i = m_i p + r``, the PC-fractional
        momentum is ``kappa_i = p + (q + r + f)/m_i``: dropping ``q`` without
        cyclically shifting ``r -> (r + q) mod m_i`` would relabel every bin by
        ``q`` grid steps. xk, MillerIndices and ``ik`` are one coupled record.

        Exactly-Gamma files return a LITERAL ``+0.0`` triple rather than the
        output of the solve, which can carry signed zeros that the writer would
        serialise as ``-0.0`` into the ``K_frac`` attribute.
        """
        if np.all(xk == 0.0):          # exact ==, and -0.0 == 0.0 is True
            return np.zeros(3, dtype=float)
        # `+ 0.0` canonicalises any -0.0 the solve produced; value-identical for
        # every finite input, and this branch never runs for Gamma files.
        return np.linalg.solve(np.asarray(B, dtype=float).T, xk) + 0.0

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
        ev, _ = load_eigenvalues_from_xml(self._xml, self.ik_row)
        return ev

    def e_vbm_eV(self, vbm_index):
        ev, hol = load_eigenvalues_from_xml(self._xml, self.ik_row)
        if 0 <= vbm_index < ev.shape[0]:
            return float(ev[vbm_index])
        return float(hol) if hol is not None else float("nan")
