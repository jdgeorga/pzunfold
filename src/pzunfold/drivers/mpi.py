"""MPI band-parallel driver. mpi4py is imported lazily inside run_unfold_mpi so
the core stays import-clean on machines without an MPI runtime."""
import numpy as np

from ..io.qe import QEHDF5Reader
from ..folding import Folding
from ..unfolder import unfold, UnfoldResult
from ..writer import write_h5
from .serial import _parse_M, _build_projectors


def reassemble(gathered, all_bands, folding, meta, vbm_index, e_vbm_eV,
               band_start, band_end):
    """Pure (no MPI, no I/O) reassembly of per-rank `unfold(...)` fragments into
    one global-band-order `UnfoldResult`. Unit-tested directly in
    tests/test_mpi_reassembly.py without any real MPI runtime.

    gathered: list of (bands_i, res_i) tuples, one per rank -- `bands_i` are the
    *global* band indices covered by that rank's `res_i` (an UnfoldResult, in
    the same row order as `bands_i`), or `res_i is None` for a rank that had
    no bands assigned (skipped).
    all_bands: the full, ordered list of global band indices being unfolded;
    defines both the row order and the index-lookup for `bands_i`.
    """
    nk = folding.nk
    weight = np.zeros((len(all_bands), nk))
    weight_sz = np.zeros((len(all_bands), nk)) if meta.npol >= 2 else None
    energy = np.zeros(len(all_bands))
    proj_labels, weight_proj = (), None
    index = {b: i for i, b in enumerate(all_bands)}
    for bands_i, res_i in gathered:
        if res_i is None:
            continue
        proj_labels = res_i.proj_labels
        if res_i.weight_proj is not None and weight_proj is None:
            weight_proj = np.zeros((len(all_bands), nk, res_i.weight_proj.shape[2]))
        for j, b in enumerate(bands_i):
            gi = index[b]
            weight[gi] = res_i.weight[j]
            if weight_sz is not None:
                weight_sz[gi] = res_i.weight_sz[j]
            if weight_proj is not None:
                weight_proj[gi] = res_i.weight_proj[j]
            energy[gi] = res_i.energy[j]

    return UnfoldResult(weight, weight_sz, weight_proj, proj_labels, energy,
                        folding, meta, vbm_index, e_vbm_eV, band_start, band_end)


def run_unfold_mpi(args):
    from mpi4py import MPI  # lazy: only when --parallel is requested
    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()

    reader = QEHDF5Reader(args.prefix, ik=getattr(args, "ik", 1))
    M = _parse_M(args.M)
    # Same contract as the serial driver: K_frac is taken from the selected
    # wavefunction, and is a literal (+0.0, +0.0, +0.0) for Gamma files.
    folding = Folding(reader.meta.sc_cell, M, K_frac=reader.meta.K_frac)
    nbnd = reader.meta.nbnd
    b0 = args.band_start or 0
    b1 = args.band_end if args.band_end is not None else nbnd

    all_bands = list(range(b0, b1))
    my_bands = all_bands[rank::size]  # round-robin; contiguous also fine
    projs = _build_projectors(args)
    res_local = unfold(reader, folding, projectors=projs, bands=my_bands,
                       batch_size=args.batch_size, vbm_index=args.vbm_index) \
        if my_bands else None

    gathered = comm.gather((my_bands, res_local), root=0)
    if rank != 0:
        return 0

    # Reassemble in global band order on rank 0.
    vbm_index = 0 if args.vbm_index is None else args.vbm_index
    merged = reassemble(gathered, all_bands, folding, reader.meta, vbm_index,
                        reader.e_vbm_eV(args.vbm_index or 0), b0, b1)
    write_h5(merged, args.output)
    print(f"[rank 0] wrote {args.output}: weight {merged.weight.shape}")
    return 0
