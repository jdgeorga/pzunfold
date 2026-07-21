"""Versioned HDF5 writer/reader for unfolding results (docs/schema.md)."""
import os
import warnings

import numpy as np
import h5py

from . import __version__

SCHEMA_VERSION = "1.0"


def write_h5(result, path):
    r = result
    if not np.allclose(r.weight.sum(axis=1), 1.0, atol=1e-6):
        raise ValueError("refusing to write: weight rows do not sum to 1")
    if r.weight_proj is not None:
        per_bin = r.weight_proj.sum(axis=2)
        if not np.allclose(per_bin, r.weight, atol=1e-6):
            raise ValueError("refusing to write: sum_proj != weight per bin")
    out_dir = os.path.dirname(os.path.abspath(path))
    os.makedirs(out_dir, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.create_dataset("weight", data=r.weight)
        if r.weight_sz is not None:
            f.create_dataset("weight_sz", data=r.weight_sz)
        if r.weight_proj is not None:
            f.create_dataset("weight_proj", data=r.weight_proj)
            f.create_dataset("proj_labels",
                             data=np.array(r.proj_labels, dtype=h5py.string_dtype()))
        f.create_dataset("energy", data=r.energy)
        f.create_dataset("kfrac_pc", data=r.folding.kfrac_pc)
        f.create_dataset("kcart", data=r.folding.kcart)
        f.create_dataset("bin_n1n2", data=r.folding.bin_n1n2)
        a = f.attrs
        a["schema_version"] = SCHEMA_VERSION
        a["source_code"] = "QE"
        a["pzunfold_version"] = __version__
        a["M"] = np.asarray(r.folding.M, dtype=int)
        a["K_frac"] = np.asarray(r.folding.K_frac, dtype=float)
        a["npol"] = r.meta.npol
        a["igwx"] = r.meta.igwx
        a["nbnd"] = r.weight.shape[0]
        a["nk"] = r.folding.nk
        a["vbm_index"] = r.vbm_index
        a["e_vbm_eV"] = r.e_vbm_eV
        a["alat_bohr"] = r.meta.alat


def read_h5(path):
    with h5py.File(path, "r") as f:
        out = {k: f[k][()] for k in f.keys()}
        out["attrs"] = {k: (v.decode() if isinstance(v, bytes) else v)
                        for k, v in f.attrs.items()}
    if "proj_labels" in out:
        out["proj_labels"] = [s.decode() if isinstance(s, bytes) else s
                              for s in out["proj_labels"]]
    file_version = out["attrs"].get("schema_version")
    if file_version != SCHEMA_VERSION:
        warnings.warn(
            f"schema_version {file_version} != reader's {SCHEMA_VERSION}; "
            "fields may differ"
        )
    return out
