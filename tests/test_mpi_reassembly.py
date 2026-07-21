"""Unit tests for pzunfold.drivers.mpi.reassemble -- the pure, MPI-free
rank-0 gather-reassembly logic. No real MPI runtime is needed: we build the
`gathered` list by hand (as comm.gather would have returned it) and check
the reassembled UnfoldResult against a plain contiguous `unfold(...)` call
over the same bands.
"""
import os

import numpy as np

from pzunfold.io.qe import QEHDF5Reader
from pzunfold.folding import Folding
from pzunfold.unfolder import unfold
from pzunfold.drivers.mpi import reassemble

FIX = os.path.join(os.path.dirname(__file__), "fixtures", "synthetic_wfc",
                   "MoS2-WSe2-synthetic")
M = np.diag([6, 6, 1])


def test_reassemble_matches_contiguous_full_unfold():
    r = QEHDF5Reader(FIX)
    f = Folding(r.meta.sc_cell, M)
    all_bands = list(range(8))

    # Round-robin band slices, as run_unfold_mpi's `all_bands[rank::size]`
    # would produce for size=2: rank0 gets evens, rank1 gets odds.
    bands0 = [0, 2, 4, 6]
    bands1 = [1, 3, 5, 7]
    res0 = unfold(r, f, bands=bands0, vbm_index=0)
    res1 = unfold(r, f, bands=bands1, vbm_index=0)
    gathered = [(bands0, res0), (bands1, res1)]

    vbm_index = 0
    e_vbm_eV = r.e_vbm_eV(vbm_index)
    merged = reassemble(gathered, all_bands, f, r.meta, vbm_index, e_vbm_eV, 0, 8)

    full = unfold(r, f, bands=all_bands, vbm_index=0)

    assert merged.weight.shape == full.weight.shape
    assert np.allclose(merged.weight, full.weight, atol=1e-12)
    assert merged.weight_sz is not None and full.weight_sz is not None
    assert np.allclose(merged.weight_sz, full.weight_sz, atol=1e-12)
    assert np.allclose(merged.energy, full.energy, atol=1e-12)


def test_reassemble_skips_empty_rank():
    # One rank got no bands at all (my_bands == [] -> res_local is None in
    # run_unfold_mpi); reassemble must skip that entry, not crash on it.
    r = QEHDF5Reader(FIX)
    f = Folding(r.meta.sc_cell, M)
    all_bands = list(range(8))

    res_full = unfold(r, f, bands=all_bands, vbm_index=0)
    gathered = [(all_bands, res_full), ([], None)]

    vbm_index = 0
    e_vbm_eV = r.e_vbm_eV(vbm_index)
    merged = reassemble(gathered, all_bands, f, r.meta, vbm_index, e_vbm_eV, 0, 8)

    assert np.allclose(merged.weight, res_full.weight, atol=1e-12)
    assert np.allclose(merged.weight_sz, res_full.weight_sz, atol=1e-12)
    assert np.allclose(merged.energy, res_full.energy, atol=1e-12)
