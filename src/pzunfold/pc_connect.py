"""Primitive-cell (PC) band untangling for the PC-overlay feature.

`plot_ebs_pc_overlay.py`-style scripts draw the PC bands.x dispersion by
connecting eigenvalues in raw INDEX order at each k-point. At band crossings
the index ordering flips (two bands swap places in the sorted-eigenvalue
list) so the naive index-connected lines jump between physically unrelated
bands right at the crossing, producing a tangled plot.

This module tracks bands through crossings using the PERIODIC-PART
PLANE-WAVE COEFFICIENTS (the `evc` arrays in the PC wfc*.hdf5 files) to build
an adjacent-k overlap matrix

    O[n, m] = | sum_{G in common(k, k+1)} sum_{spinor} conj(C_n^k(G,s)) C_m^{k+1}(G,s) |

restricted to the Miller-index G-vectors common to both k and k+1 (the
kinetic-energy sphere -- and hence the G-vector set / igwx -- changes with k,
so only the shared subset is a meaningful overlap), with each band's
coefficient vector normalized to unit norm over that common subset before
the overlap. A Hungarian assignment (scipy.optimize.linear_sum_assignment)
on cost = -O gives the best 1-1 pairing of bands at k to bands at k+1;
chaining these pairings from k=0 across all k-points yields, for each
"smooth band" index b, the sequence of original band indices n_b(k) whose
eigenvalues trace out a continuous line even through crossings.
"""
import numpy as np
import h5py
import xml.etree.ElementTree as ET
from .constants import HARTREE_EV


# --------------------------------------------------------------------------- #
# PC eigenvalues + k-path + VBM, from data-file-schema.xml
# --------------------------------------------------------------------------- #
def load_pc_bands_xml(xml_path):
    """Return (kdist, eig_eV, pc_vbm_eV, n_k, nbnd).

    kdist   : (n_k,) cumulative Cartesian k-path distance (arbitrary but
              self-consistent units -- only used after rescaling onto the
              SC path length), built from the k_point Cartesian coordinates
              printed for each ks_energies block (same units for all k).
    eig_eV  : (n_k, nbnd) eigenvalues in eV, raw index order per k-point
              (as printed, i.e. already energy-sorted at each individual k
              by pw.x, but NOT band-connected across k).
    pc_vbm_eV : highestOccupiedLevel, Hartree -> eV.
    """
    tree = ET.parse(xml_path)
    ks_nodes = tree.findall("output/band_structure/ks_energies")
    if not ks_nodes:
        raise ValueError(f"no ks_energies in {xml_path}")
    kpts, eigs = [], []
    for node in ks_nodes:
        kpts.append(np.fromstring(node.find("k_point").text, sep=" "))
        eigs.append(np.fromstring(node.find("eigenvalues").text, sep=" "))
    # (n_k, 3) Cartesian in tpiba (2*pi/alat) units -- that is what the XML
    # <k_point> carries, UNLIKE the wfc HDF5 'xk' attribute, which is absolute
    # 1/Bohr (see pzunfold.io.qe). Only used below for path arc-length, which is
    # scale-invariant, so the tpiba scale never leaves this function.
    kpts = np.array(kpts, dtype=float)
    eig_eV = np.array(eigs, dtype=float) * HARTREE_EV   # (n_k, nbnd)

    d = np.zeros(len(kpts))
    d[1:] = np.cumsum(np.linalg.norm(np.diff(kpts, axis=0), axis=1))

    hol_node = tree.find("output/band_structure/highestOccupiedLevel")
    if hol_node is None:
        raise ValueError(f"no highestOccupiedLevel in {xml_path}")
    pc_vbm_eV = float(hol_node.text) * HARTREE_EV

    n_k, nbnd = eig_eV.shape
    return d, eig_eV, pc_vbm_eV, n_k, nbnd


# --------------------------------------------------------------------------- #
# PC eigenvectors, from wfc*.hdf5
# --------------------------------------------------------------------------- #
def load_wfc(path):
    """Load one PC wfc*.hdf5 file.

    Returns (evc, miller_dict, nbnd) where
      evc         : (nbnd, npol, igwx) complex64, periodic-part PW coefficients
      miller_dict : dict (h,k,l) -> row index into the igwx axis
      nbnd        : number of bands
    """
    with h5py.File(path, "r") as f:
        evc_raw = f["evc"][()]                      # (nbnd, 2*npol*igwx) float64
        miller = f["MillerIndices"][()].astype(np.int64)  # (igwx, 3)
        npol = int(f.attrs["npol"])
        igwx = int(f.attrs["igwx"])
        nbnd = int(f.attrs["nbnd"])
    complex_flat = evc_raw[:, 0::2] + 1j * evc_raw[:, 1::2]   # (nbnd, npol*igwx)
    evc = complex_flat.reshape(nbnd, npol, igwx).astype(np.complex64)
    miller_dict = {(int(h), int(k), int(l)): i for i, (h, k, l) in enumerate(miller)}
    return evc, miller_dict, nbnd


def overlap_matrix(evcA, dictA, evcB, dictB):
    """Adjacent-k periodic-part coefficient overlap, restricted to common G.

    O[n, m] = | sum_{G common, spinor} conj(C_n^A) C_m^B |, each band's
    coefficient vector normalized to unit norm over the common-G subset
    before the overlap (so O in [0, 1], invariant to the total norm each
    band happens to carry outside the shared sphere).
    """
    common = dictA.keys() & dictB.keys()
    idxA = np.fromiter((dictA[g] for g in common), dtype=np.int64, count=len(common))
    idxB = np.fromiter((dictB[g] for g in common), dtype=np.int64, count=len(common))

    nbnd = evcA.shape[0]
    A = evcA[:, :, idxA].reshape(nbnd, -1)
    B = evcB[:, :, idxB].reshape(nbnd, -1)
    An = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-300)
    Bn = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-300)
    O = np.abs(np.conj(An) @ Bn.T).astype(np.float64)
    return O, idxA.size


def greedy_assignment(O):
    """Fallback for when scipy is unavailable: greedy row-max matching with
    uniqueness (process rows in descending order of their best overlap so the
    most confident matches are locked in first)."""
    nbnd = O.shape[0]
    perm = -np.ones(nbnd, dtype=int)
    used_cols = np.zeros(nbnd, dtype=bool)
    row_best = O.max(axis=1)
    row_order = np.argsort(-row_best)
    Ow = O.copy()
    for n in row_order:
        m = np.argmax(np.where(used_cols, -np.inf, Ow[n]))
        perm[n] = m
        used_cols[m] = True
    return perm


def _have_scipy():
    try:
        import scipy.optimize  # noqa: F401
        return True
    except ImportError:
        return False


def track_bands(wfc_files, eig_eV):
    """Chain adjacent-k assignments across all k. Returns (orig_idx, stats).

    orig_idx[k, b] = raw band index at k that belongs to smooth band b
    (orig_idx[0] = arange(nbnd)). eig_eV (n_k, nbnd) is the raw index-order
    eigenvalue array (passed in so this is testable without the XML)."""
    n_k = len(wfc_files)
    prev_evc, prev_dict, nbnd = load_wfc(wfc_files[0])
    orig_idx = np.zeros((n_k, nbnd), dtype=int)
    orig_idx[0] = np.arange(nbnd)
    use_scipy = _have_scipy()
    if use_scipy:
        from scipy.optimize import linear_sum_assignment
    n_swaps_total = 0
    for k in range(1, n_k):
        cur_evc, cur_dict, _ = load_wfc(wfc_files[k])
        O, _ = overlap_matrix(prev_evc, prev_dict, cur_evc, cur_dict)
        if use_scipy:
            row, col = linear_sum_assignment(-O)
            perm = np.empty(nbnd, dtype=int); perm[row] = col
        else:
            perm = greedy_assignment(O)
        n_swaps_total += int(np.sum(perm != np.arange(nbnd)))
        orig_idx[k] = perm[orig_idx[k - 1]]
        prev_evc, prev_dict = cur_evc, cur_dict
    E_smooth = np.take_along_axis(eig_eV, orig_idx, axis=1)
    stats = {
        "n_swaps_total": n_swaps_total,
        "max_jump_before_eV": float(np.abs(np.diff(eig_eV, axis=0)).max()),
        "max_jump_after_eV": float(np.abs(np.diff(E_smooth, axis=0)).max()),
    }
    return orig_idx, stats


SCHEMA_VERSION = "1.0"


def write_connected_h5(path, kdist, energy_eV, orig_idx, pc_vbm_eV, stats, pc_prefix):
    import os
    from . import __version__
    d = os.path.dirname(os.path.abspath(path))
    if d:
        os.makedirs(d, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.create_dataset("kdist", data=np.asarray(kdist, dtype=float))
        f.create_dataset("energy_eV", data=np.asarray(energy_eV, dtype=float))
        f.create_dataset("orig_idx", data=np.asarray(orig_idx, dtype=int))
        a = f.attrs
        a["schema_version"] = SCHEMA_VERSION
        a["kind"] = "pc_connected"
        a["pzunfold_version"] = __version__
        a["pc_vbm_eV"] = float(pc_vbm_eV)
        a["n_k"] = int(energy_eV.shape[0])
        a["n_bnd"] = int(energy_eV.shape[1])
        a["n_swaps_total"] = int(stats["n_swaps_total"])
        a["max_jump_before_eV"] = float(stats["max_jump_before_eV"])
        a["max_jump_after_eV"] = float(stats["max_jump_after_eV"])
        a["pc_prefix"] = str(pc_prefix)


def read_connected_h5(path):
    with h5py.File(path, "r") as f:
        out = {k: f[k][()] for k in ("kdist", "energy_eV", "orig_idx")}
        out["attrs"] = {k: (v.decode() if isinstance(v, bytes) else v)
                        for k, v in f.attrs.items()}
    return out


def run_pc_connect(args):
    import os
    xml = f"{args.pc_prefix}.save/data-file-schema.xml"
    kdist, eig_eV, pc_vbm, n_k, nbnd = load_pc_bands_xml(xml)
    n_wfc = args.n_wfc if getattr(args, "n_wfc", None) else n_k
    wfc_files = [f"{args.pc_prefix}.save/wfc{i}.hdf5" for i in range(1, n_wfc + 1)]
    for p in wfc_files:
        if not os.path.exists(p):
            raise SystemExit(f"missing PC wfc file: {p}")
    if len(wfc_files) != n_k:
        raise SystemExit(f"n_wfc={len(wfc_files)} != n_k from xml ({n_k})")
    orig_idx, stats = track_bands(wfc_files, eig_eV)
    E_smooth = np.take_along_axis(eig_eV, orig_idx, axis=1)
    write_connected_h5(args.output, kdist, E_smooth, orig_idx, pc_vbm, stats, args.pc_prefix)
    print(f"pc-connect: n_k={n_k} nbnd={nbnd} swaps={stats['n_swaps_total']} "
          f"raw diagnostics -- adjacent|dE| max: index-order (before)="
          f"{stats['max_jump_before_eV']*1e3:.1f} meV, smooth-order (after)="
          f"{stats['max_jump_after_eV']*1e3:.1f} meV "
          f"(NOT a pass/fail check: at a genuine crossing the raw index order "
          f"is a kinked-but-continuous envelope, while the tracked smooth bands "
          f"cross steeply, so after can legitimately exceed before) "
          f"-> {args.output}")
    return 0
