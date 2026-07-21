#!/usr/bin/env bash
# The 60-second, fully offline pzunfold quickstart: regenerate a small
# deterministic synthetic "QE .save" fixture with a KNOWN ground-truth
# unfolding result baked in, unfold it, then plot the effective band
# structure (EBS). No QE, no MPI, no network, no HPC allocation.
#
# See examples/synthetic/README.md for the ground truth this reproduces.
set -euo pipefail
cd "$(dirname "$0")/../.."

python tests/make_synthetic_wfc.py

FIX=tests/fixtures/synthetic_wfc/MoS2-WSe2-synthetic
pzunfold unfold --prefix "$FIX" --M 6,6,1 --vbm-index 0 -o /tmp/synthetic_unfold.h5

MPLBACKEND=Agg pzunfold plot --input /tmp/synthetic_unfold.h5 --kind path --outdir /tmp

echo "Wrote /tmp/synthetic_unfold.h5 and /tmp/ebs_path_*.png"
