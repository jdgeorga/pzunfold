"""Bin assignment and folding-k-point geometry for diagonal-M unfolding.

For M = diag(m1,m2,m3) the Popescu-Zunger weight collapses to binning plane
waves by Miller index mod M (INTERFACE contract). This module owns that rule and
the det(M) folding k-points; geometry.py owns the lattice math.

Why the binning rule is K-INDEPENDENT
-------------------------------------
For diagonal M the PC reciprocal vectors are ``b_i = m_i B_i`` (equivalently
``B_i = b_i / m_i``: the SC reciprocal lattice is m_i times FINER). A plane wave
of the SC calculation at SC k-point ``K`` with Miller index ``n`` sits at

    kappa_i = (K_i + n_i) / m_i        [PC-fractional]

so two plane waves share a PC k-point iff ``(K_i + n_i) - (K_i + n'_i)`` is an
integer multiple of ``m_i``, i.e. iff ``n_i == n'_i (mod m_i)`` -- **K cancels**.
Hence :func:`bin_of_miller`, :func:`n_bins`, :meth:`Folding.bins_of` and the
whole of ``unfolder.py`` need no K-dependence at all. Only the coset
REPRESENTATIVE moves, from ``n_c/M`` to ``(K + n_c)/M``, in :meth:`Folding._build`.
"""
import numpy as np

from .geometry import (
    primitive_cell, reciprocal_lattice, centered_index, high_symmetry_fracs,
)


def diag_M(M):
    M = np.asarray(M)
    if M.shape != (3, 3):
        raise ValueError("M must be 3x3")
    # BEFORE the float cast: numpy would merely warn (ComplexWarning) and drop
    # the imaginary part, so diag([1+1j, 1, 1]) would be accepted as (1, 1, 1).
    # A complex M is not a supercell transform; it is a caller error.
    if np.issubdtype(M.dtype, np.complexfloating):
        raise TypeError(
            f"M must be real; got complex dtype {M.dtype}. The imaginary part "
            "is not discarded for you."
        )
    if M.dtype == object:
        raise TypeError(f"M must be a numeric array; got dtype {M.dtype}")
    Mf = np.asarray(M, dtype=float)
    if not np.all(np.isfinite(Mf)):
        raise ValueError(f"M entries must be finite, got\n{M}")
    if np.any(M - np.diag(np.diag(M)) != 0):
        raise NotImplementedError("pzunfold supports diagonal M only.")
    d = np.diag(Mf)
    # Integrality BEFORE the int cast: `.astype(int)` truncates, so without this
    # check diag([1.9, 1, 1]) would be silently accepted as (1, 1, 1).
    if not np.all(d == np.rint(d)):
        raise ValueError(
            f"M diagonal entries must be integers, got {tuple(d)}; "
            "they are not rounded or truncated for you"
        )
    m = np.rint(d).astype(int)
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


def wrap_centered(frac):
    """Canonicalise PC-fractional coordinates into the half-open window (-0.5, +0.5].

    CONVENTION (explicit, because the boundary is where implementations diverge):
    the window is **half-open with the tie going POSITIVE**, so an exact
    half-integer maps to ``+0.5``: ``-0.5 -> +0.5``, ``+0.5 -> +0.5``,
    ``+1.5 -> +0.5``, ``-1.5 -> +0.5``. This matches
    :func:`pzunfold.geometry.centered_index`, whose ``n <= m // 2`` test sends
    ``m = 6, n = 3`` to ``+3`` (i.e. ``+0.5``), not ``-3``, so the K=0 and
    finite-K conventions agree at the BZ boundary.

    Implemented as ``frac - ceil(frac - 0.5)``. Do NOT use
    ``frac - np.round(frac)``: numpy's round is ties-to-EVEN, so it is not a
    consistent canonicalisation at half-integers -- it sends ``0.5 -> +0.5`` but
    ``1.5 -> -0.5`` and ``-0.5 -> -0.5``, i.e. the boundary representative
    alternates with the integer part.
    """
    frac = np.asarray(frac, dtype=float)
    return frac - np.ceil(frac - 0.5)


class Folding:
    """The det(M) primitive k-points that fold to supercell k-point ``K_frac``.

    ``K_frac`` is the SC-fractional coordinate of the supercell k-point (see
    ``pzunfold.io.qe``), NOT reduced mod 1 and NOT in tpiba units. ``K_frac=0``
    is the Gamma case and is handled on a separate, bit-for-bit frozen branch --
    see :meth:`_build`.
    """

    def __init__(self, sc_cell, M, K_frac=(0.0, 0.0, 0.0)):
        self.sc_cell = np.asarray(sc_cell, dtype=float)
        self.M = np.asarray(M)
        self.K_frac = np.asarray(K_frac, dtype=float)
        if self.K_frac.shape != (3,):
            raise ValueError(
                f"K_frac must have shape (3,), got {self.K_frac.shape}"
            )
        # isfinite, not norm(...) > tol: norm(NaN) > tol is False, so a NaN
        # K_frac would evade a tolerance check entirely.
        if not np.all(np.isfinite(self.K_frac)):
            raise ValueError(f"K_frac must be finite, got {self.K_frac}")
        # EXACT ==, never allclose: this switch decides whether the Gamma
        # geometry expression below runs unchanged (and therefore whether
        # existing Gamma outputs stay bit-for-bit reproducible). -0.0 == 0.0 is
        # True, so signed zeros still take the Gamma branch.
        self._K_is_zero = bool(np.all(self.K_frac == 0.0))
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
                    if self._K_is_zero:
                        # FROZEN: literally the expression that shipped, with no
                        # `+ 0.0` and no re-wrap, so the recorded sha256 of every
                        # Gamma output reproduces bit-for-bit by construction
                        # rather than by a floating-point coincidence.
                        #
                        # centered_index must NOT be replaced by wrapping the RAW
                        # residue: `centered_index(n,m)/m` and
                        # `wrap_centered(n/m)` differ in the last bit in 141 of
                        # the 528 (m,n) pairs with m <= 32 -- including m=5, n=4,
                        # which IS production BP (M = diag(5,1,1)), where they are
                        # -0x1.999999999999ap-3 vs -0x1.9999999999998p-3 and the
                        # registered files store the former. Every
                        # value-tolerance test passes either way, so only the hash
                        # gate would catch it. (Wrapping the ALREADY-centered
                        # nc/m happens to be bitwise identical in all 528 cases,
                        # but this branch does not rely on that.)
                        frac = nc / np.array([m1, m2, m3], dtype=float)
                    else:
                        # kappa_i = (K_i + n_i)/m_i: the coset representative is
                        # offset by K, then canonicalised into (-0.5, +0.5].
                        # Only the COMPLETED quotient is wrapped.
                        frac = wrap_centered(
                            (self.K_frac + nc) / np.array([m1, m2, m3], dtype=float)
                        )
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
        """Subset of folding points on the piecewise-linear HS path (arc-length ordered).

        Selection is by proximity in Cartesian reciprocal space and so already
        accounts for a finite-K offset (it works from ``kcart``). But note that a
        finite-K grid generally contains no point sitting exactly ON a
        high-symmetry point, so for ``K_frac != 0`` this can legitimately return
        an empty or very sparse subset -- that is the geometry, not a failure.
        """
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
