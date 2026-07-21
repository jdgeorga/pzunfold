import os
import numpy as np
import h5py
import pytest
from pzunfold import pc_connect as pcc


def _write_fake_pc_save(save_dir, cA, cB, miller, eigs_sorted, kpts):
    """Write fake wfc{1..n_k}.hdf5 + data-file-schema.xml for a 2-band PC calc.

    At each k the wfc stores eigenvectors in ASCENDING-energy (pw.x) order, so
    evc[0] is the eigenvector of the lower eigenvalue at that k. eigs_sorted is
    (n_k, 2) already ascending; `order[k]` says which physical band (A=0,B=1)
    is lower at k.
    """
    os.makedirs(save_dir, exist_ok=True)
    npol, igwx = 1, miller.shape[0]
    n_k = eigs_sorted.shape[0]
    vecs = {0: cA, 1: cB}
    # which physical band is lower at each k (from the pre-sorted design)
    for k in range(n_k):
        # caller passes eigs_sorted already ascending; we also need the vector
        # order: evc row i holds the eigenvector of eigs_sorted[k, i].
        lower_is_A = _LOWER_IS_A[k]
        rows = [vecs[0], vecs[1]] if lower_is_A else [vecs[1], vecs[0]]
        evc = np.zeros((2, npol, igwx), dtype=np.complex128)
        for i, v in enumerate(rows):
            evc[i, 0, :] = v
        evc_f = evc.reshape(2, npol * igwx).view(np.float64)
        with h5py.File(os.path.join(save_dir, f"wfc{k+1}.hdf5"), "w") as f:
            f.create_dataset("evc", data=evc_f)
            f.create_dataset("MillerIndices", data=miller.astype(np.int32))
            f.attrs["npol"] = npol; f.attrs["igwx"] = igwx; f.attrs["nbnd"] = 2
    ks = "\n".join(
        f'<ks_energies><k_point>{kpts[k,0]} {kpts[k,1]} {kpts[k,2]}</k_point>'
        f'<eigenvalues>{eigs_sorted[k,0]/pcc.HARTREE_EV} {eigs_sorted[k,1]/pcc.HARTREE_EV}</eigenvalues>'
        f'</ks_energies>' for k in range(n_k))
    xml = (f'<?xml version="1.0"?><q><output><band_structure>{ks}'
           f'<highestOccupiedLevel>{0.0/pcc.HARTREE_EV}</highestOccupiedLevel>'
           f'</band_structure></output></q>')
    with open(os.path.join(save_dir, "data-file-schema.xml"), "w") as f:
        f.write(xml)


# physical bands: EA rising, EB falling, cross at k~1.8 (between grid pts 1 and 2)
_KGRID = np.arange(5)
_EA = -1.0 + 0.5 * _KGRID          # [-1,-0.5, 0, 0.5, 1]  strictly increasing
_EB = 0.8 - 0.5 * _KGRID           # [0.8,0.3,-0.2,-0.7,-1.2] strictly decreasing
_LOWER_IS_A = _EA < _EB            # [T,T,F,F,F]
_EIGS_SORTED = np.sort(np.stack([_EA, _EB], axis=1), axis=1)   # ascending per k
_KPTS = np.stack([_KGRID * 0.1, np.zeros(5), np.zeros(5)], axis=1)
# two orthonormal single-plane-wave-ish characters over 4 G's
_CA = np.array([1, 0, 1, 0], dtype=np.complex128) / np.sqrt(2)
_CB = np.array([0, 1, 0, 1], dtype=np.complex128) / np.sqrt(2)
_MILLER = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]])


def test_track_bands_untangles_crossing(tmp_path):
    save = tmp_path / "pc.save"
    _write_fake_pc_save(str(save), _CA, _CB, _MILLER, _EIGS_SORTED, _KPTS)
    wfc_files = [str(save / f"wfc{k+1}.hdf5") for k in range(5)]
    orig_idx, stats = pcc.track_bands(wfc_files, _EIGS_SORTED)

    # smooth band 0 starts on the lower band at k=0 (A) and, after the crossing,
    # A is the UPPER (index-1) state -> a swap must have been applied.
    assert orig_idx[0, 0] == 0
    assert orig_idx[-1, 0] == 1, "expected a character swap after the crossing"
    assert stats["n_swaps_total"] >= 1

    E_smooth = np.take_along_axis(_EIGS_SORTED, orig_idx, axis=1)
    # recovered the straight physical bands EA (increasing) and EB (decreasing)
    assert np.all(np.diff(E_smooth[:, 0]) > 0), E_smooth[:, 0]
    assert np.all(np.diff(E_smooth[:, 1]) < 0), E_smooth[:, 1]
    # raw index-order lower band is NON-monotonic (the tangle we fixed)
    raw_lower = _EIGS_SORTED[:, 0]
    assert not (np.all(np.diff(raw_lower) > 0) or np.all(np.diff(raw_lower) < 0))


def test_track_bands_greedy_matches_hungarian(tmp_path, monkeypatch):
    save = tmp_path / "pc.save"
    _write_fake_pc_save(str(save), _CA, _CB, _MILLER, _EIGS_SORTED, _KPTS)
    wfc_files = [str(save / f"wfc{k+1}.hdf5") for k in range(5)]
    monkeypatch.setattr(pcc, "_have_scipy", lambda: False)   # force greedy fallback
    orig_idx, _ = pcc.track_bands(wfc_files, _EIGS_SORTED)
    assert orig_idx[-1, 0] == 1


def test_connected_h5_roundtrip(tmp_path):
    kdist = np.linspace(0, 1, 5)
    energy = np.take_along_axis(_EIGS_SORTED, np.zeros((5, 2), int), axis=1)
    orig_idx = np.zeros((5, 2), int)
    out = tmp_path / "c.h5"
    pcc.write_connected_h5(str(out), kdist, energy, orig_idx, pc_vbm_eV=0.0,
                           stats={"n_swaps_total": 0, "max_jump_before_eV": 0.5,
                                  "max_jump_after_eV": 0.5}, pc_prefix="x")
    d = pcc.read_connected_h5(str(out))
    assert d["attrs"]["kind"] == "pc_connected"
    assert d["attrs"]["schema_version"] == "1.0"
    assert np.allclose(d["kdist"], kdist)
    assert np.allclose(d["energy_eV"], energy)
