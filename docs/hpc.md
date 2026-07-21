# Running on HPC (Perlmutter-style recipe)

`pzunfold`'s default execution model is **serial numpy**: the algorithm is
embarrassingly parallel over bands (a `bincount` over G-vectors per band, see
`pzunfold.unfolder`), so `pzunfold unfold` runs on a laptop with no MPI, no
job scheduler, and no HPC allocation at all — that is exactly what
`examples/synthetic/` demonstrates.

**MPI is only needed to speed up reading a large wavefunction file** — e.g.
the MoS₂/WSe₂ 6×6 example's `evc` dataset is tens of GB. `pzunfold`'s `[mpi]`
extra and `--parallel` flag exist purely to parallelize that I/O-bound read
across ranks (`pzunfold.drivers.mpi`, lazily imported — `mpi4py` is never
imported unless `--parallel` is passed). If your wavefunction fits
comfortably in memory on one node, you do not need any of this page; just run
`pzunfold unfold --prefix ... --M ...` directly.

This page is a **generic recipe template** for a Slurm-based Cray/HPE HPC
system (the pattern used for Perlmutter-class machines: `salloc`/`srun` +
environment `module`s). Every site-specific value below is a placeholder —
fill in your own account, paths, and module names. **No specific account,
allocation, or filesystem path is committed here.**

## 1. Environment

```bash
module load <PYTHON_MODULE>          # e.g. a Cray-provided cpython with MPI support
module load <QE_MODULE>              # only needed if you are also running pw.x on this system
export PYTHONNOUSERSITE=1            # avoid picking up a stray ~/.local site-packages
export OMP_NUM_THREADS=1             # avoid oversubscription when MPI ranks also thread
export MPLBACKEND=Agg                # headless plotting (no X server on compute/login nodes)
```

Install `pzunfold` itself the normal way (into a venv, a user site, or a
site-provided Python environment) — see the top-level `README.md` and
`CONTRIBUTING.md`. `pip install pzunfold[mpi]` (or `pip install -e .[mpi]`
from a source checkout) pulls in `mpi4py` for the `--parallel` driver;
`pip install pzunfold[plot]` pulls in `matplotlib` for `pzunfold plot`.

## 2. Interactive allocation (preferred for iteration)

Request an interactive allocation without a captive shell, then `srun`
against the job id as many times as you like (fast iteration: no waiting in
the batch queue between commands):

```bash
# allocate N nodes for T time, return immediately (nodes held under JOBID)
salloc -N <NNODES> -t <HH:MM:SS> -C cpu -q interactive -A <ACCOUNT> --no-shell
# -> prints "salloc: Granted job allocation <JOBID>"

# run pzunfold's MPI-parallel read against that allocation (repeat as needed)
srun --jobid=<JOBID> -N <NNODES> -n <NRANKS> -c <NCPUS_PER_RANK> --cpu-bind=cores \
    env PYTHONNOUSERSITE=1 \
    python3 -m pzunfold unfold --prefix <QE_PREFIX> --M <m1,m2,m3> \
    --parallel -o <OUTPUT>.h5

# release the allocation when done
scancel <JOBID>
```

Notes:
- Rank count matters mainly for the wavefunction **read** (I/O-bound); the
  binning itself is fast per-band numpy. A large node count (e.g. 128
  physical cores/node × several nodes) is useful mainly if the wavefunction
  file is large enough that a serial read is the bottleneck.
- Small examples (like `examples/synthetic/`) need no allocation at all —
  run them directly, serial, on a login node or your laptop.

## 3. Batch (unattended) alternative

For long or unattended runs, wrap the same command in an `sbatch` script:

```bash
#!/bin/bash
#SBATCH -N <NNODES>
#SBATCH -t <HH:MM:SS>
#SBATCH -C cpu
#SBATCH -q regular
#SBATCH -A <ACCOUNT>

module load <PYTHON_MODULE>
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1

srun -n <NRANKS> -c <NCPUS_PER_RANK> --cpu-bind=cores \
    python3 -m pzunfold unfold --prefix <QE_PREFIX> --M <m1,m2,m3> \
    --parallel -o <OUTPUT>.h5
```

Submit with `sbatch <script>.sh`.

## 4. Producing the wavefunction in the first place

If you also need to run the underlying Quantum ESPRESSO SCF calculation
(rather than starting from an existing `<prefix>.save/`), that is a normal
`pw.x` job — see `examples/mos2_wse2_6x6/qe/` for a worked-example deck
(sanitized to placeholders) and `examples/mos2_wse2_6x6/run_unfold.sh` for
the placeholder-driven pipeline shape (`pw.x` → `pzunfold unfold` →
`pzunfold plot`). That pipeline uses the exact same `salloc`/`srun` pattern
above for the `pw.x` step; `pzunfold` itself only ever needs MPI for its own
read, as described above.

## 5. Placeholders used on this page

| Placeholder | Meaning |
|---|---|
| `<ACCOUNT>` | Your HPC allocation/charge account. |
| `<NNODES>`, `<NRANKS>`, `<NCPUS_PER_RANK>` | Node/rank/thread counts sized to your allocation and wavefunction size. |
| `<PYTHON_MODULE>`, `<QE_MODULE>` | Site-specific environment module names. |
| `<QE_PREFIX>` | Path (minus `.save`) to the QE output you are unfolding. |
| `<OUTPUT>.h5` | Where `pzunfold unfold` writes its result (`docs/schema.md`). |
| `<m1,m2,m3>` | Your diagonal SC→PC transform, e.g. `6,6,1`. |

No hardcoded HPC charge account, no absolute scratch-filesystem path, and no
repo-local package cache appear anywhere in this file or elsewhere in the
committed `pzunfold` tree — those were specific to the internal project this
tool was extracted from and are not part of the public package.
