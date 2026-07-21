#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
# Offline demo against the shipped fixtures (band-windowed to +-2.5 eV around
# the VBM, so the demo plot only shows bands within that window):
MPLBACKEND=Agg pzunfold plot --kind overlay \
    --input weights_n0_window.h5 --connected connected_n0.h5 --outdir .
echo "wrote ebs_overlay_*.png"
# To regenerate the connected file from your own PC bands calc:
#   pzunfold pc-connect --pc-prefix <PC_PREFIX> -o connected.h5
