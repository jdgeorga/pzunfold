import os
import numpy as np
import pytest
from pzunfold.io.qe import QEHDF5Reader, NonGammaError

FIX = os.path.join(os.path.dirname(__file__), "fixtures", "synthetic_wfc",
                   "MoS2-WSe2-synthetic")


def test_reads_metadata():
    r = QEHDF5Reader(FIX)
    assert r.meta.npol == 2 and r.meta.igwx == 13 * 13 * 3 and r.meta.nbnd == 8
    assert r.miller.shape == (r.meta.igwx, 3)


def test_coeffs_shape_and_norm():
    r = QEHDF5Reader(FIX)
    c = r.coeffs([0, 1, 2])
    assert c.shape == (3, 2, r.meta.igwx) and c.dtype == np.complex128
    assert np.isclose((np.abs(c[0]) ** 2).sum(), 1.0, atol=1e-9)


def test_eigenvalues_in_eV():
    r = QEHDF5Reader(FIX)
    ev = r.eigenvalues_eV
    assert ev.shape == (8,) and ev[0] < ev[-1]


def test_non_gamma_accepted(tmp_path):
    # Was `test_non_gamma_rejected`. Finite-k unfolding is now supported, so a
    # nonzero xk is READ (and converted to SC-fractional K_frac) instead of
    # raising NonGammaError. See docs/methods.md section 7.
    import h5py, shutil
    from pzunfold.geometry import reciprocal_lattice
    save = tmp_path / "k.save"
    save.mkdir()
    shutil.copy(FIX + ".save/wfc1.hdf5", save / "wfc1.hdf5")
    xk = np.array([0.1, 0.0, 0.0])           # absolute 1/Bohr, NOT tpiba
    with h5py.File(save / "wfc1.hdf5", "r+") as f:
        f.attrs["xk"] = xk
    shutil.copy(FIX + ".save/data-file-schema.xml", save / "data-file-schema.xml")
    r = QEHDF5Reader(str(save)[:-5])         # strip ".save"
    assert np.allclose(r.meta.xk, xk, atol=0)
    want = np.linalg.solve(reciprocal_lattice(r.meta.sc_cell).T, xk)
    assert np.allclose(r.meta.K_frac, want, atol=1e-14)
    assert np.linalg.norm(r.meta.K_frac) > 0


def test_missing_xk_rejected(tmp_path):
    # A wfc HDF5 with no 'xk' attribute at all must not silently default to
    # Gamma -- it should raise, not assume K=0.
    import h5py, shutil
    save = tmp_path / "noxk.save"
    save.mkdir()
    shutil.copy(FIX + ".save/wfc1.hdf5", save / "wfc1.hdf5")
    with h5py.File(save / "wfc1.hdf5", "r+") as f:
        del f.attrs["xk"]
    shutil.copy(FIX + ".save/data-file-schema.xml", save / "data-file-schema.xml")
    with pytest.raises(NonGammaError):
        QEHDF5Reader(str(save)[:-5])  # strip ".save"
