"""Serial (numpy-only) unfolding driver."""
import numpy as np

from ..io.qe import QEHDF5Reader
from ..folding import Folding
from ..unfolder import unfold
from ..writer import write_h5
from ..projectors import LayerZProjector


def _parse_M(s):
    parts = [int(x.strip()) for x in s.split(",")]
    if len(parts) != 3:
        raise ValueError(f"--M needs 3 comma-separated ints, got {s!r}")
    return np.diag(parts)


def _build_projectors(args):
    projs = []
    if args.layer:
        if args.nz is None:
            raise SystemExit("--layer requires --nz (the FFT-grid z length used when the wavefunction was generated)")
        boundaries = [float(x.strip()) for x in args.layer_boundaries.split(",")] if args.layer_boundaries else [0.5]
        labels = [s.strip() for s in args.layer_labels.split(",")] if args.layer_labels else ["layer0", "layer1"]
        projs.append(LayerZProjector(boundaries, labels, nz=args.nz))
    return projs


def run_unfold(args):
    reader = QEHDF5Reader(args.prefix)
    M = _parse_M(args.M)
    folding = Folding(reader.meta.sc_cell, M)
    bands = None
    if args.band_start is not None or args.band_end is not None:
        b0 = args.band_start if args.band_start is not None else 0
        b1 = args.band_end if args.band_end is not None else reader.meta.nbnd
        bands = list(range(b0, b1))
    res = unfold(reader, folding, projectors=_build_projectors(args),
                 bands=bands, batch_size=args.batch_size, vbm_index=args.vbm_index)
    write_h5(res, args.output)
    print(f"wrote {args.output}: weight {res.weight.shape}, e_vbm={res.e_vbm_eV:.4f} eV")
    return 0
