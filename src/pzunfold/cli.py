"""pzunfold command-line interface (console_script 'pzunfold')."""
import argparse


def _add_unfold(sub):
    p = sub.add_parser("unfold", help="unfold a supercell wavefunction at one k-point")
    p.add_argument("--prefix", required=True, help="QE save prefix WITHOUT .save")
    p.add_argument("--M", default="6,6,1", help="diagonal SC->PC transform, e.g. 6,6,1")
    p.add_argument("--ik", type=int, default=1,
                   help="1-BASED QE k-point index (the N in wfc<N>.hdf5, and the "
                        "file's own 'ik' attribute); selects the wavefunction, "
                        "the XML eigenvalue row and the VBM energy together. "
                        "Default 1 = the first k-point (Gamma for a Gamma-only run)")
    p.add_argument("-o", "--output", required=True, help="output HDF5 path")
    p.add_argument("--vbm-index", type=int, default=None, dest="vbm_index")
    p.add_argument("--band-start", type=int, default=None, dest="band_start")
    p.add_argument("--band-end", type=int, default=None, dest="band_end")
    p.add_argument("--batch-size", type=int, default=8, dest="batch_size")
    p.add_argument("--layer", action="store_true", help="add layer projection")
    p.add_argument("--layer-boundaries", default=None, dest="layer_boundaries",
                   help="interior fractional-z split points, comma-separated")
    p.add_argument("--layer-labels", default=None, dest="layer_labels")
    p.add_argument("--nz", type=int, default=None, help="z FFT length (required with --layer)")
    p.add_argument("--parallel", action="store_true", help="use MPI driver (needs mpi4py)")


def _add_plot(sub):
    p = sub.add_parser("plot", help="plot an unfolding result HDF5")
    p.add_argument("--input", required=True)
    p.add_argument("--kind", default="path", choices=["path", "grid", "spin", "proj", "overlay"])
    p.add_argument("--outdir", default=None)
    p.add_argument("--emin", type=float, default=None)
    p.add_argument("--emax", type=float, default=None)
    p.add_argument("--connected", default=None, help="connected-bands HDF5 (for --kind overlay)")
    p.add_argument("--wthr", type=float, default=0.2, help="min SC weight to draw a bar (overlay)")
    p.add_argument("--ematch", type=float, default=0.05, help="eV tol for borrowing SC layer color (overlay)")
    p.add_argument("--tick-halfwidth", type=float, default=None, dest="tick_halfwidth",
                   help="half-width of unfolded bars in path x-units (overlay; default 0.02*path length)")


def _add_pc_connect(sub):
    p = sub.add_parser("pc-connect",
                       help="untangle PC reference bands via eigenvector overlaps")
    p.add_argument("--pc-prefix", required=True, dest="pc_prefix",
                   help="PC bands-calc save prefix WITHOUT .save")
    p.add_argument("--n-wfc", type=int, default=None, dest="n_wfc",
                   help="number of wfc files (default: inferred from the XML)")
    p.add_argument("-o", "--output", required=True, help="connected-bands HDF5 output")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="pzunfold")
    sub = parser.add_subparsers(dest="cmd", required=True)
    _add_unfold(sub)
    _add_plot(sub)
    _add_pc_connect(sub)
    args = parser.parse_args(argv)

    if args.cmd == "unfold":
        if args.parallel:
            from .drivers.mpi import run_unfold_mpi
            return run_unfold_mpi(args)
        from .drivers.serial import run_unfold
        return run_unfold(args)
    if args.cmd == "plot":
        from .plot import run_plot
        return run_plot(args)
    if args.cmd == "pc-connect":
        from .pc_connect import run_pc_connect
        return run_pc_connect(args)
    return 1
