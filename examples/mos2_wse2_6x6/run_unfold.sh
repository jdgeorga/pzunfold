#!/usr/bin/env bash
# Driver for the MoS2/WSe2 6x6 Gamma-only unfolding example. Mirrors the
# pw.x -> pzunfold pipeline used to produce the results described in
# examples/mos2_wse2_6x6/README.md, generalized to placeholder env vars so
# it contains NO site-specific account, filesystem path, or scheduler
# option. Fill in the placeholders below (or export them) before running.
#
# This script does NOT ship or download any wavefunction/output data --
# everything is regenerated from examples/mos2_wse2_6x6/qe/*.in. The SC
# wavefunction (~tens of GB for nbnd=2450, npol=2, igwx~8e5) is the
# expensive step; the unfolding itself (pzunfold) is cheap and runs
# serial-numpy unless --parallel is requested (see docs/hpc.md).
set -euo pipefail
cd "$(dirname "$0")"

: "${QE_PREFIX:?set QE_PREFIX to the .save prefix (without .save) of the SC pw.x run, e.g. tmp/MoS2-WSe2-6x6}"
: "${OUTDIR:=./mos2_wse2_6x6_out}"
VBM_INDEX="${VBM_INDEX:-2375}"       # 0-based SC VBM band index (nelec/2 - 1 for this 216-atom, npol=2 cell)
NZ="${NZ:-324}"                       # out-of-plane FFT grid length (QE "FFT dimensions", third entry)
LAYER_BOUNDARY="${LAYER_BOUNDARY:-0.4016}"  # fractional-z split between the MoS2 and WSe2 atom groups
M="${M:-6,6,1}"

mkdir -p "$OUTDIR"

# --- Step 1: SC SCF (produces <QE_PREFIX>.save/{wfc1.hdf5,data-file-schema.xml}) ---
# On an HPC system this is a large parallel pw.x job -- see docs/hpc.md for
# the generic salloc/srun/module recipe (ACCOUNT/NNODES/NRANKS placeholders
# there). Skip this step if <QE_PREFIX>.save/ already exists from a prior run.
if [ ! -f "${QE_PREFIX}.save/data-file-schema.xml" ]; then
    echo "=== [scf] running pw.x on qe/scf_6x6.in (fill in <PSEUDO_DIR>/<OUTDIR> first!) ==="
    pw.x -in qe/scf_6x6.in > "${OUTDIR}/scf_6x6.out"
fi

# --- Step 2: unfold (scalar + Sz + layer projection) ---
echo "=== [unfold] pzunfold unfold ==="
pzunfold unfold --prefix "$QE_PREFIX" --M "$M" --vbm-index "$VBM_INDEX" \
    --layer --nz "$NZ" --layer-boundaries "$LAYER_BOUNDARY" \
    --layer-labels "MoS2,WSe2" \
    -o "${OUTDIR}/unfold_weights_6x6.h5"
# Add --parallel (and run under srun, see docs/hpc.md) if the wavefunction
# read is the bottleneck on your system; the flag requires the [mpi] extra.

# --- Step 3: plots (path EBS, spin texture, layer character) ---
echo "=== [plot] pzunfold plot ==="
export MPLBACKEND=Agg
pzunfold plot --input "${OUTDIR}/unfold_weights_6x6.h5" --kind path --outdir "$OUTDIR" \
    --emin -2.5 --emax 2.0
pzunfold plot --input "${OUTDIR}/unfold_weights_6x6.h5" --kind spin --outdir "$OUTDIR" \
    --emin -2.5 --emax 2.0
pzunfold plot --input "${OUTDIR}/unfold_weights_6x6.h5" --kind proj --outdir "$OUTDIR" \
    --emin -2.5 --emax 2.0

echo "=== DONE: see ${OUTDIR}/ebs_{path,spin,proj}_*.png and ${OUTDIR}/unfold_weights_6x6.h5 ==="
echo "(Optional) PC-reference overlay: run qe/pc_reference/{scf_pc,bands_pc}.in -> bands.x"
echo "qe/pc_reference/bands_pp.in, then compare against the gold curve already"
echo "committed at qe/pc_reference/pc_bands.dat.gnu -- see README.md 'PC overlay'."
