# `examples/mos2_wse2_6x6/` — MoS₂/WSe₂ aligned 6×6 heterobilayer

A real, physically meaningful worked example: a Γ-only, noncollinear+SOC
Quantum ESPRESSO supercell (SC) calculation of an aligned (0°) MoS₂/WSe₂
heterobilayer, built as a **6×6 in-plane repetition** of a single 6-atom
(Mo, S, S, W, Se, Se) primitive column (`M = diag(6, 6, 1)`, `det(M) = 36`
folding primitive-cell (PC) k-points, `nbnd = 2450`). This is the calculation
`pzunfold` was originally extracted from and validated against.

**No large data is shipped here.** Only the QE input decks (`qe/`) are
committed; the SC wavefunction (`nbnd=2450`, `npol=2`, `igwx ≈ 8×10⁵` — tens
of GB) and the primitive-cell reference wavefunction are **regenerated** by
running `pw.x` yourself (see "Pipeline" below). If you just want something
that runs immediately with no QE installation, see `examples/synthetic/`
instead.

## The physics story

Unfolding this Γ-only SC calculation with `pzunfold` (`M=diag(6,6,1)`,
`--layer` for the MoS₂/WSe₂ z-partition, native Sz from the noncollinear
spinors) reproduces the well-known electronic structure of an aligned
MoS₂/WSe₂ heterobilayer:

- **Type-II band alignment.** The valence-band maximum (VBM) sits at the K
  point and is **WSe₂**-layer-polarized; the conduction-band minimum (CBM)
  also sits at K but is **MoS₂**-layer-polarized. Electrons and holes are
  therefore driven into *opposite* layers — the defining feature of a
  type-II heterojunction and the reason this system is studied for
  interlayer-exciton physics.
- **Spin-valley locking.** Each monolayer breaks inversion symmetry, and
  strong spin-orbit coupling (SOC; `noncolin=.true., lspinorb=.true.` in the
  QE decks) locks the spin polarization to the valley: K and K' carry
  opposite `Sz` for the band-edge states, reproduced here directly from
  `weight_sz` (`docs/methods.md` §3) with no extra calculation — it comes
  for free from the same per-bin sum that produces the scalar weight.
- **Layer character away from the band edges.** The `--layer` projection
  (`pzunfold.projectors.LayerZProjector`, a rigorous 1-D Parseval
  factorization of the out-of-plane density per folding bin — see
  `docs/methods.md` §7 in spirit, and the module docstring in
  `src/pzunfold/projectors.py`) resolves how hybridized vs. layer-pure a
  given band is as a function of `k` and energy, beyond just the band edges.
- **Sub-meV agreement with an independent primitive-cell calculation.** For
  the *unrelaxed, undoped* (`n=0`) case, the SC is by construction 36 exact
  copies of the 6-atom PC column, so Bloch's theorem guarantees every SC Γ
  state folds onto a *single* PC k-point with unit weight (no smearing
  across bins) — a genuine primitive-cell band structure, computed
  independently and directly (`qe/pc_reference/`, `nbnd=90`,
  `K_POINTS crystal_b` along Γ→M→K→Γ), must therefore reproduce the unfolded
  EBS exactly at every k-point where the two are comparable. In the original
  study this "trivial-case" check held to **≈0.5 meV mean / ≈2.1 meV max**
  deviation between the two independently-run DFT calculations (VBM-aligned)
  — well below any physically meaningful energy scale, and the standard
  correctness check before trusting the unfolding on a relaxed/doped
  supercell where the folding is no longer exact by symmetry. The gold
  reference curve for this check is committed at
  `qe/pc_reference/pc_bands.dat.gnu` (QE `bands.x` gnuplot output,
  k-path-distance vs. energy per band). `pzunfold plot --kind overlay` (see
  "Overlay" below) renders this comparison directly — connected, untangled
  PC reference bands plus the unfolded SC states as layer-colored bars on the
  same Γ-M-K-Γ axes — rather than requiring you to load both files yourself
  and align on VBM by hand.

See `docs/methods.md` for the general derivation and `docs/schema.md` for
exactly what `pzunfold unfold` writes.

## Pipeline: `pw.x` → `pzunfold`

1. **SC SCF** (`qe/scf_6x6.in`): 216-atom, noncollinear+SOC, Γ-only,
   `ecutwfc=80 Ry`/`ecutrho=320 Ry`, `nbnd=2450`. Fill in `<PSEUDO_DIR>` and
   `<OUTDIR>` (stripped from the original absolute paths) and run with
   `pw.x -in scf_6x6.in`. This is the expensive step (large HPC job); see
   `docs/hpc.md` for a generic `salloc`/`srun`/`module` recipe.
2. **Unfold** (`pzunfold unfold --prefix <QE_PREFIX> --M 6,6,1 --vbm-index
   2375 --layer --nz <NZ> --layer-boundaries <FRAC_Z> --layer-labels
   MoS2,WSe2 -o unfold_weights_6x6.h5`) — cheap, serial numpy by default; add
   `--parallel` only if the wavefunction read itself is the bottleneck
   (`docs/hpc.md`). `<NZ>` is the out-of-plane FFT grid length QE reports for
   this cell/cutoff (324 for this system); `<FRAC_Z>` is the fractional-z
   midpoint between the MoS₂ (Mo, S, S) and WSe₂ (W, Se, Se) atom groups
   (≈0.40 for this geometry — see `pzunfold.projectors.layer_boundaries_from_atoms`
   for how to derive it from your own atomic positions).
3. **Plot** (`pzunfold plot --input unfold_weights_6x6.h5 --kind {path,spin,proj}`)
   — the Γ-M-K-Γ EBS, the Sz-resolved spin texture, and the layer-projected
   character, respectively.
4. **(Optional) PC reference** (`qe/pc_reference/{scf_pc,bands_pc}.in` →
   `bands.x qe/pc_reference/bands_pp.in`): an independent 6-atom
   primitive-cell calculation along Γ→M→K→Γ, for the sub-meV correctness
   check described above. Its gold output is already committed
   (`qe/pc_reference/pc_bands.dat.gnu`) so you don't have to re-run it just
   to see the reference curve shape; re-run it yourself only if you want to
   reproduce the DFT calculation from scratch.
5. **(Optional) Overlay** — untangle the PC reference into a connected-bands
   file and plot it against the unfolded SC states directly; see "Overlay"
   below.

`examples/mos2_wse2_6x6/run_unfold.sh` runs steps 1–3 end to end with the
placeholders above exposed as environment variables (`QE_PREFIX`, `OUTDIR`,
`VBM_INDEX`, `NZ`, `LAYER_BOUNDARY`, `M`) — no absolute scratch-filesystem
path, no hardcoded HPC allocation flag, and no repo-local package cache
baked in.

## Overlay

`pzunfold plot --kind overlay` overlays the SC-unfolded EBS with the PC
reference band structure directly, as the sub-meV correctness check for this
system (see "Sub-meV agreement" above) rather than a manual
`read_h5`/`numpy.loadtxt` comparison. It is a two-step pipeline:

1. **`pc-connect`** untangles the PC reference's raw index-ordered
   eigenvalues (which flip index at band crossings) into continuous bands,
   using eigenvector-overlap tracking across the PC calculation's own
   `wfc*.hdf5` files:
   ```bash
   pzunfold pc-connect --pc-prefix <PC_PREFIX> -o connected.h5
   ```
   `<PC_PREFIX>` is the PC bands-calc save prefix without `.save` (i.e. the
   same PC reference calculation described in Pipeline step 4 above,
   `qe/pc_reference/`). This step benefits from the optional `[connect]`
   extra (`scipy`, for the Hungarian assignment); without it, `pc-connect`
   falls back to a greedy assignment.
2. **`plot --kind overlay`** draws the connected PC bands (layer-colored by
   the SC-unfolded layer fraction borrowed from the nearest folding point)
   together with the unfolded SC states as horizontal layer-colored bars:
   ```bash
   pzunfold plot --kind overlay --input unfold_weights_6x6.h5 --connected connected.h5
   ```

**Runs offline against the shipped fixtures.** `overlay/connected_n0.h5` (the
`pc-connect` output for this system's *undoped* `n=0` case) and
`overlay/weights_n0_window.h5` (the matching unfolded SC weights, in
`pzunfold` schema with a 2-projector layer split) are committed small
fixtures, so `overlay/run_overlay.sh` demonstrates the `plot --kind overlay`
step with no QE installation or large data regeneration needed:

```bash
cd overlay && ./run_overlay.sh
```

Note the shipped `weights_n0_window.h5` is **band-windowed to ±2.5 eV**
around the VBM (to keep the fixture small — see `tests/test_overlay_fixtures.py`),
so the demo overlay renders bands only within that ±2.5 eV range, not the
full `nbnd=2450`-band spectrum of a real production run.

**Provenance of `connected_n0.h5`.** This fixture was converted from the
original reference implementation's (`unfolding_gamma`) cached PC bands for
this system, not regenerated by running `pzunfold pc-connect` against the
shipped example (doing so would require the large PC wavefunction
`wfc*.hdf5` files, which are not shipped — only the sanitized QE input decks
are). Its diagnostic attrs (`n_swaps_total`, `max_jump_before_eV`,
`max_jump_after_eV`) are therefore provenance carried over from that
original run of the same ported algorithm, not freshly computed by this
repo's `pc-connect` CLI. The band energies and `orig_idx` ordering it
contains are the physical smooth-order PC bands actually used by the
overlay plot above; only the diagnostic attrs are of external provenance.

**Regenerating `connected.h5` from your own PC bands calculation:** run
`pc-connect` (step 1 above) against your own `qe/pc_reference/`-style PC
bands-calc `.save/` prefix, then re-run `plot --kind overlay` with `--input`
pointing at your own (non-windowed) `unfold_weights_6x6.h5` from Pipeline
step 2. `overlay/run_overlay.sh` has this as a commented line.

## Files

```
examples/mos2_wse2_6x6/
├── README.md              this file
├── run_unfold.sh           driver: pw.x (optional) -> pzunfold unfold -> pzunfold plot
├── overlay/
│   ├── run_overlay.sh          driver: pzunfold plot --kind overlay (offline demo)
│   ├── connected_n0.h5         shipped fixture: pc-connect output for the n=0 case
│   └── weights_n0_window.h5    shipped fixture: matching unfolded SC weights, ±2.5 eV window
└── qe/
    ├── scf_6x6.in          216-atom SC SCF deck (sanitized: <PSEUDO_DIR>, <OUTDIR>)
    └── pc_reference/
        ├── scf_pc.in       6-atom PC SCF deck (sanitized)
        ├── bands_pc.in     PC bands deck, K_POINTS crystal_b Gamma-M-K-Gamma
        ├── bands_pp.in     bands.x post-processing namelist (writes pc_bands.dat)
        └── pc_bands.dat.gnu  gold PC reference curve (k-path distance, energy per band)
```

All pseudopotential directories, scratch/output directories, and QE
`outdir`/`pseudo_dir` values in the decks above are placeholders
(`<PSEUDO_DIR>`, `<OUTDIR>`) — fill in your own before running `pw.x`. No
`.upf` pseudopotential files are committed; use the ONCV fully-relativistic
(`_FR`) PBE pseudopotentials for Mo, S, W, Se (as named in `ATOMIC_SPECIES`
in the decks) from your own pseudopotential library.
