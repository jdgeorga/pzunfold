# `examples/synthetic/` — the 60-second offline quickstart

This example runs entirely offline, in seconds, with no Quantum ESPRESSO, no
MPI, no HPC allocation, and no data download. It is the same commands the
top-level `README.md` quickstart uses.

```bash
bash examples/synthetic/run.sh
```

which does exactly three things (see `run.sh`):

1. `python tests/make_synthetic_wfc.py` — generate a small (~100 KB)
   deterministic fake QE `<prefix>.save/{wfc1.hdf5,data-file-schema.xml}`
   with a **known, by-construction** unfolding result (see below).
2. `pzunfold unfold --prefix ... --M 6,6,1 --vbm-index 0 -o /tmp/synthetic_unfold.h5`
   — unfold it.
3. `pzunfold plot --input /tmp/synthetic_unfold.h5 --kind path --outdir /tmp`
   — render the Γ-M-K-Γ effective band structure to
   `/tmp/ebs_path_*.png`.

## The known ground truth

`tests/make_synthetic_wfc.py` builds a tiny (`nbnd=8`, `npol=2`) fake
noncollinear wavefunction on a `13×13×3` Miller-index grid, with `M =
diag(6,6,1)` (so `N = 36` folding bins, flat bin `b = (h mod 6)*6 + (k mod
6)`; Γ = bin 0, M = bin 18, K = bin 14 — see `docs/methods.md` §6). The first
four bands are constructed by hand so their unfolded weight is exactly known
*before* `pzunfold unfold` ever runs — the plane-wave coefficients for each
band are placed entirely within specific bins, then independently
bincounted and asserted (in the generator script itself) before anything is
written to disk:

| Band | Ground truth |
|---|---|
| 0 | Pure primitive Bloch state at **K** (bin 14): `weight[0, 14] = 1`, zero everywhere else. |
| 1 | **70/30 Γ/M split**: `weight[1, 0] = 0.7` (Γ), `weight[1, 18] = 0.3` (M), zero elsewhere. |
| 2 | Pure spin-**up** at Γ: `weight[2, 0] = 1`, `weight_sz[2, 0] = +1`. |
| 3 | Pure spin-**down** at Γ: `weight[3, 0] = 1`, `weight_sz[3, 0] = -1`. |
| 4–7 | Generic random normalized states (unchecked; present only so every band satisfies the sum rule the kernel itself enforces). |

This is what `tests/test_writer.py`, `tests/test_cli_unfold.py`,
`tests/test_plot_smoke.py`, and `tests/test_examples.py` all exercise, and
what makes this example useful as a first sanity check when you point
`pzunfold` at your own, real Γ-only supercell wavefunction: if your
unfolding of *this* fixture doesn't reproduce the table above, something in
your local install/environment (not the physics) is broken.

For a real, physically meaningful worked example (a Γ-only 6×6 MoS₂/WSe₂
heterobilayer, run through actual `pw.x` and `pzunfold`, with a
primitive-cell reference overlay), see `examples/mos2_wse2_6x6/`.
