# pzunfold PC-Overlay Bandstructure Plot — Design Spec

**Date:** 2026-07-21
**Status:** Approved (design), pending spec review → implementation plan
**Author:** J. Georgaras

## 1. Purpose

Add a first-class plot that overlays the independent **primitive-cell (PC) reference band
structure** on the **Γ-only unfolded effective band structure (EBS)**, with:

1. unfolded supercell states drawn as **horizontal bars** (layer-colored ticks) at each folding k-point;
2. the **PC bands drawn as continuous lines** connecting/threading through those bars;
3. both bars and PC lines **colored by layer projection** (2-layer, e.g. MoS₂/WSe₂);
4. PC bands **untangled** so each line traces continuous eigencharacter through crossings.

This functionality exists in matplotlib in the original `unfolding_gamma` repo
(`plot_ebs_pc_overlay_connected.py` + `plot_ebs_pc_overlay_layer.py`, cached to
`pc_bands_connected.npz`) but was deliberately deferred from `pzunfold` v1 (the `overlay` plot
kind is currently a `SystemExit` stub). This spec ports + polishes it into `pzunfold` as a
first-class, matplotlib feature, adapted to the pzunfold HDF5 schema (`weight_proj`/`proj_labels`,
schema-only path reconstruction) with no site-locked paths.

Scope: **single-case** overlay (one unfolded case at a time). The multi-density "alpha overlay"
(Plotly mockup) is out of scope.

## 2. Two-step architecture

The expensive band-tracking (needs the large PC wavefunction files) is separated from the cheap,
offline plotting (needs only a small cached file + the unfold-weights HDF5).

```
PC bands calc (wfc1..N.hdf5 + xml)  --pc-connect-->  connected-bands.h5 (~130 KB)
                                                              |
unfold-weights.h5 (weight, weight_proj, ...) ----------------+--> plot --kind overlay --> PNG
```

### 2a. `pzunfold pc-connect` — untangle PC bands (new subcommand, new module `pc_connect.py`)

- **Input:** `--pc-prefix <dir>/<name>` pointing at `<name>.save/{wfc1..N.hdf5, data-file-schema.xml}`
  (a PC bands-path calculation). `--n-wfc N` (default: inferred from the number of `ks_energies`
  blocks in the XML). Optional `--emin/--emax` are NOT needed here (tracking is global).
- **Algorithm (ported from `plot_ebs_pc_overlay_connected.py`):**
  - Read per-k eigenvalues + Cartesian k-points + `highestOccupiedLevel` (VBM) from the XML.
  - For each adjacent k-pair (k, k+1): load `evc` + `MillerIndices` from both wfc files; restrict
    to the **common** Miller-G set; unit-normalize each band's coefficient vector over that subset;
    build overlap `O[n,m] = |Σ_{G common, spinor} conj(Cₙᵏ)·Cₘᵏ⁺¹|`.
  - Solve the assignment `argmax Σ O` via `scipy.optimize.linear_sum_assignment(-O)` if scipy is
    importable, else a **greedy numpy fallback** (row-max with uniqueness, most-confident first).
  - Chain the permutations from k=0 so `orig_idx[k, b]` = the raw band index at k that belongs to
    smooth band b (`orig_idx[0] = arange(nbnd)`); `E_smooth[k,b] = eig[k, orig_idx[k,b]]`.
- **Output** (`--out connected.h5`): an HDF5 with
  - datasets: `kdist` (n_k,) PC cumulative path distance (PC units); `energy_eV` (n_k, n_bnd)
    smooth-order eigenvalues; `orig_idx` (n_k, n_bnd) int.
  - root attrs: `schema_version="1.0"`, `kind="pc_connected"`, `pzunfold_version`, `pc_vbm_eV`,
    `n_k`, `n_bnd`, `n_swaps_total`, `max_jump_before_eV`, `max_jump_after_eV`, `pc_prefix`.
- **Reporting:** print adjacent-|ΔE| max/mean before vs after tracking and total swaps (proves the
  untangling reduced discontinuities).

### 2b. `pzunfold plot --kind overlay` — render (replaces the stub in `plot.py`)

- **New CLI args on the `plot` subcommand:** `--connected <connected.h5>` (required for `overlay`),
  `--wthr` (min SC weight to draw a state; default 0.2), `--ematch` (eV tolerance matching a PC band
  to an SC state for color borrowing; default 0.05), `--tick-halfwidth` (x-units; **default =
  0.02 × total path length**, so it generalizes across cells rather than a fixed absolute width),
  `--emin/--emax` (reuse existing).
- **Path geometry:** reuse `plot.py`'s existing schema-only reconstruction — `build_hs_path` from
  the weights file's `kfrac_pc` + `kcart` gives the SC Γ-M-K-Γ path x-positions (`xk`) of the folding
  points, corner tick positions/labels, and the total path length. Rescale the connected file's PC
  `kdist` onto `[xk_min, xk_max]` via `scale = path_len / kdist.max()`.
- **Rendering (matplotlib, `matplotlib.use(MPLBACKEND|Agg)` already set at plot.py import):**
  - **PC lines:** one `LineCollection` per smooth band over `(kdist_scaled, energy_eV − pc_vbm)`,
    segment colors = layer fraction (see §3); segments with no borrowed color drawn grey.
  - **Unfolded bars:** for each folding point i (path x = `xk[i]`, bin = its bin index), for each SC
    band with `weight[:, bin] > wthr` and energy in `[emin, emax]`: draw a horizontal tick
    `ax.plot([x−hw, x+hw], [E, E], lw=3, color=layer_rgb(f_sc), solid_capstyle="butt")` where
    `E = energy − e_vbm_eV` and `f_sc = weight_proj[band, bin, 0]/weight[band, bin]`.
  - VBM=0 dashed line; Γ/M/K/Γ corner vlines + ticklabels; energy window; a layer colorbar with ends
    labeled from `proj_labels` (`proj_labels[1]` at f=0 / blue, `proj_labels[0]` at f=1 / red) and
    "50/50" at the midpoint.
  - Output `ebs_overlay_<tag>.png` in `--outdir` (default alongside `--input`).
- **Preconditions / clear errors:** `overlay` requires `--connected`; requires `weight_proj` +
  `proj_labels` in the weights file with **exactly 2** projectors (raise a clear `SystemExit`
  otherwise, naming the requirement).

## 3. Layer coloring (borrow + interpolate)

`f` = fraction of the **first** projector (`weight_proj[...,0]/weight`), in [0,1]. Colormap: soft
diverging **blue (f=0) → deep purple (0.5) → red (f=1)** (`LinearSegmentedColormap`, the
`SOFT_BLUE/DARK_PURPLE/SOFT_RED` triple from the original). Bars are colored by their own `f_sc`
directly. PC lines borrow color:

- For each folding point i (path x, bin j, nearest PC k-index `kf`): collect SC bands with
  `weight[:,j] > wthr`, their energies `Esc` and fractions `f_sc`; for each smooth PC band b, if
  `min|Esc − Epc[kf,b]| ≤ ematch`, set `f_node[b,i] = f_sc(argmin)`.
- Along each band b, `np.interp` `f_node[b, known folding x]` onto all PC k between the first and
  last known folding point; segments outside the known range stay grey.

## 4. Connected-bands file schema — `docs/schema.md` addition

Document the `pc-connect` output (§2a) as a second, small, versioned HDF5 alongside the main
unfold-weights schema. It is NOT produced by `unfold`; only by `pc-connect`.

## 5. Example + shippable fixtures (offline-runnable)

Under `examples/mos2_wse2_6x6/overlay/`. **`.gitignore` needs a new allowlist entry** — the current
rules allowlist `tests/fixtures/**` and `examples/**/*.dat.gnu` but `*.h5`/`*.hdf5` under `examples/`
are still ignored; add `!examples/**/*.h5` (scoped to the overlay fixtures) so these two files are
trackable, and verify with `git check-ignore` before committing.
- `connected_n0.h5` — the n=0 PC connected bands, ~130 KB, produced by converting the existing
  `unfolding_gamma/production/pc_bands_connected.npz` into the §2a HDF5 format (one-off conversion
  during implementation; the npz already holds `kdist`, `energy_eV`, `pc_vbm_eV`, `orig_idx`,
  jump/swaps stats).
- `weights_n0_window.h5` — a **band-windowed** n=0 layer-weights file in pzunfold schema, well under
  ~1 MB: converted from `unfolding_gamma/production/unfold_weights_6x6_layer.h5` by (a) renaming
  `weight_layer`→`weight_proj`, adding `proj_labels=["MoS2","WSe2"]`, (b) adding `kfrac_pc/kcart/
  bin_n1n2` (from `Folding` on the SC cell) + the required attrs, (c) keeping only bands with energy
  in ~[VBM−3, VBM+3] eV. The fixture is emitted via `write_h5` from a constructed `UnfoldResult`
  (or written directly with the identical schema); band-windowing keeps whole per-band rows, so
  `write_h5`'s sum-rule and per-bin `Σ_proj == weight` self-checks still hold on every retained band.
- `run_overlay.sh` — env-placeholder driver: `pzunfold pc-connect --pc-prefix <PC_PREFIX> --out
  connected.h5` then `pzunfold plot --kind overlay --input <WEIGHTS> --connected connected.h5`, plus
  a note that the shipped `connected_n0.h5`/`weights_n0_window.h5` let it run offline.

## 6. Testing (laptop, no HPC/large data)

- **`tests/test_pc_connect.py` — untangling unit test.** Build a tiny synthetic PC-like wfc set
  (a helper writing 3–5 fake `wfcN.hdf5` + a minimal XML): 2 bands over a few k-points where the two
  bands cross so raw energy-sorted index order flips at the crossing, but each band's plane-wave
  coefficients stay continuous. Assert `track_bands` recovers the crossing (non-identity `orig_idx`
  permutation at the crossing; `E_smooth` adjacent-|ΔE| strictly smaller than the raw index-order
  |ΔE|; smooth energies monotonic where designed). Runs with the greedy fallback (no scipy required).
- **`tests/test_plot_overlay_smoke.py` — overlay smoke.** Using the shipped `connected_n0.h5` +
  `weights_n0_window.h5`, call `run_plot(kind="overlay", ...)` and assert an `ebs_overlay_*.png` is
  written. Skip if matplotlib absent (`importorskip`).
- Import hygiene unchanged: `pc_connect` imports numpy/h5py (+ optional scipy lazily inside the
  Hungarian branch); no matplotlib at module scope. `plot.py` stays the only matplotlib importer.

## 7. Deps / packaging

- `scipy` added as an optional extra `[connect]` (`scipy>=1.7`). `pc_connect` imports it lazily
  inside the assignment step; greedy numpy fallback runs when it's absent. Core deps unchanged
  (numpy, h5py). `[dev]` gains `scipy` so the untangling test exercises the Hungarian path too
  (with a greedy-fallback assertion path when scipy is not installed).

## 8. Docs

- `docs/roadmap.md`: move `overlay` from deferred to **implemented** (single-case; layer color
  borrowed from SC).
- `docs/schema.md`: add the connected-bands file schema (§4).
- `README.md`: add `overlay` to the plot-kind list (drop the "deferred stub" note) and a one-line
  pointer to the overlay example; `examples/mos2_wse2_6x6/README.md`: an Overlay section.

## 9. Non-goals (this spec)

- Multi-density alpha overlay (Plotly mockup).
- PC-side layer projection (color is borrowed from SC, not computed from PC wfc).
- >2-layer projector overlay coloring (clear error if `nproj≠2`).
- Shipping the large PC wfc data (band-tracking runs on the user's own PC calc; only the ~130 KB
  connected file is shipped).

## 10. What is ported vs new

**Ported (adapted to pzunfold schema, no site-locked paths):** `overlap_matrix`, `greedy_assignment`,
`track_bands`, `load_pc_bands_xml`, `load_wfc` (→ `pc_connect.py`); the layer-tick + `LineCollection`
borrowed-color rendering (→ `plot.py` overlay path); the soft blue-purple-red colormap.

**New:** the `pc-connect` CLI subcommand + versioned connected-bands HDF5; the `overlay` CLI args in
`plot.py`; the synthetic-multi-k untangling unit test; the fixture conversions + `run_overlay.sh`;
the `[connect]` extra.
