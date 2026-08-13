# Output schema: `pzunfold` unfolding-result HDF5 (`schema_version = "1.0"`)

This is the **versioned, self-validating** on-disk contract written by
`pzunfold.writer.write_h5` and read by `pzunfold.writer.read_h5` /
`pzunfold.plot`. It documents *exactly* what is on disk today (Task 12's
`src/pzunfold/writer.py`), not an aspirational superset — every dataset and
attribute below is one you will find with `h5dump`/`h5py` on a real output
file. See `docs/methods.md` for the physics behind `weight`/`weight_sz`, and
`pzunfold.unfolder.UnfoldResult` for the in-memory object this schema
serializes.

Before writing, `write_h5` **self-validates**:
- every row of `weight` sums to 1 (the PZ sum rule, `atol=1e-6`) — see
  `docs/methods.md` §2;
- if `weight_proj` is present, `weight_proj.sum(axis=2) == weight` per bin
  (`atol=1e-6`) — a projector must exactly re-partition the same scalar
  weight, never add or lose weight.

`write_h5` raises `ValueError` and refuses to write if either check fails —
there is no silent "write anyway" mode.

## Datasets

| Name | Shape | dtype | Always present? | Meaning |
|---|---|---|---|---|
| `weight` | `(nbnd, nk)` | float64 | always | Scalar spectral weight `P_m(k_j)` (§2, `docs/methods.md`); rows sum to 1. |
| `weight_sz` | `(nbnd, nk)` | float64 | **only if `npol >= 2`** (`result.weight_sz is not None`) | Sz-resolved weight `P^{Sz}_m(k_j) = Σ_bin(\|C↑\|² − \|C↓\|²)`. Absent (no dataset at all) for scalar/collinear (`npol=1`) runs. **Sz sign caveat:** the sign of `weight_sz` (and thus `⟨Sz⟩ = Σ_k weight_sz`) depends on Quantum ESPRESSO's spinor-component storage convention (which stored component is spin-up along +z). Confirm the sign against a known spin–orbit splitting before asserting it in a publication; `pzunfold` does not independently verify the convention. |
| `weight_proj` | `(nbnd, nk, nproj)` | float64 | **only if at least one spatial `Projector` was passed to `unfold(...)`** (e.g. `--layer` on the CLI) | Generic projector-resolved weight; `weight_proj.sum(axis=2) == weight` per bin. Absent unless a `Projector` (e.g. `LayerZProjector`) was used — Sz is never stored here (see below). |
| `proj_labels` | `(nproj,)` | variable-length UTF-8 string (`h5py.string_dtype()`) | **only alongside `weight_proj`** | Human-readable label per projector column, e.g. `("MoS2", "WSe2")` for a 2-interval `LayerZProjector`. |
| `energy` | `(nbnd,)` | float64 | always | SC eigenvalues in eV, **raw / unshifted** (i.e. *not* relative to the VBM — subtract `e_vbm_eV` yourself, or let `pzunfold plot` do it). |
| `kfrac_pc` | `(nk, 3)` | float64 | always | BZ-centered PC-fractional k-point coordinates (`docs/methods.md` §5), in the half-open window `(-0.5, +0.5]` (ties positive). For finite `K_frac` these are the **offset** representatives `(K_frac + n_c)/diag(M)`, wrapped into that same window (`docs/methods.md` §7) — i.e. the centering contract is unchanged, only the grid is shifted. |
| `kcart` | `(nk, 3)` | float64 | always | Cartesian reciprocal-space k-point coordinates, **absolute 1/Bohr**, 2π convention. NOT in units of `2π/alat_bohr` (tpiba) — any statement to the contrary is wrong. Computed as `kfrac_pc @ b_pc` with `b_pc = 2π·inv(a_pc)ᵀ`; the QE wfc HDF5 `xk` attribute is in these same absolute 1/Bohr units, whereas the QE XML `<k_point>` is in tpiba. |
| `bin_n1n2` | `(nk, 2)` | int32 | always | Raw (uncentered) `(n1, n2)` bin residues per folding k-point, in flat-bin order (`docs/methods.md` §4). Only the in-plane pair is stored (v1's worked examples all have `m3 = 1`; the third residue is not persisted). |

`nbnd` = number of bands actually unfolded (`weight.shape[0]`; may be a
sub-range if `--band-start`/`--band-end` was used). `nk` = `det(M)`, the
number of folding PC k-points (`Folding.nk`).

## Root attributes (`h5py.File(...).attrs`)

| Attribute | Type | Meaning |
|---|---|---|
| `schema_version` | str, `"1.0"` | This document's version. Bump on any breaking change to the datasets/attrs above; additive-only changes (a new optional dataset) do not require a bump. |
| `source_code` | str, `"QE"` | Which DFT code produced the wavefunction (`pzunfold.io.qe.QEHDF5Reader` in v1; a future VASP reader would write `"VASP"`). |
| `pzunfold_version` | str | `pzunfold.__version__` at write time. |
| `M` | int, `(3, 3)` | The full SC→PC transform matrix (diagonal in v1; stored as a full 3×3 so a future non-diagonal-M writer needs no schema change). |
| `K_frac` | float, `(3,)` | The SC k-point this unfolding was performed at, in **SC-fractional** coordinates (coefficients in the SC reciprocal basis), **not reduced mod 1** and not in tpiba units. `(0, 0, 0)` for a Γ unfolding, where it is written as a literal `+0.0` triple (never a signed zero from a matrix solve). For finite `K` it is derived from the selected wavefunction's `xk` as `solve(B.T, xk)`; the PC-fractional offset actually applied to the folding grid is `K_frac/diag(M)` (`docs/methods.md` §7). |
| `npol` | int | 1 (scalar/collinear) or 2 (noncollinear/SOC) — determines whether `weight_sz` exists. |
| `igwx` | int | Number of plane waves per band in the wavefunction *as read* (post half-sphere reconstruction if that applied — see `docs/methods.md` §3). |
| `nbnd` | int | Same as `weight.shape[0]` (duplicated as an attribute for convenience when only reading `f.attrs`, without opening the datasets). |
| `nk` | int | Same as `weight.shape[1]` / `Folding.nk` = `det(M)`. |
| `vbm_index` | int | 0-based band index used as the valence-band-maximum reference (`--vbm-index` on the CLI; user-supplied, not auto-detected). |
| `e_vbm_eV` | float | The eigenvalue (eV) at `vbm_index`, i.e. `energy[vbm_index]` reproduced as an attribute so consumers don't need to re-index `energy`. Used by `pzunfold plot` to build the VBM-relative energy axis. |
| `alat_bohr` | float | The QE `alat` lattice parameter (Bohr) of the *supercell* structure, taken from `data-file-schema.xml`. |

Note: a `prefix` root attribute (recording which `--prefix` produced a
given output) was considered during design but the current `writer.py`
does **not** write it (this document describes the actual on-disk file,
not an aspirational one). If you need to record which `--prefix` produced
a given output, capture it externally (filename, or your own driver
script) for now — this is a candidate additive attribute for a future
schema revision.

## None-conditional datasets, summarized

Two datasets are **conditionally absent**, not just "possibly empty":

- `weight_sz` / — present iff `attrs["npol"] >= 2`. A scalar/collinear
  (`npol=1`) run's output has no `weight_sz` key at all; `"weight_sz" in
  read_h5(path)` is `False`, not an all-zero array.
- `weight_proj` **and** `proj_labels` — present iff `unfold(...)` was called
  with a non-empty `projectors=(...)` tuple (CLI: `--layer` currently the
  only built-in). If either is present, both are (they are written together
  in `write_h5`); if projectors was empty, both are absent.

`pzunfold.plot.run_plot` enforces this via `_require(h5data, key, ...)`: the
`spin` plot kind requires `weight_sz`, the `proj` kind requires both
`weight_proj` and `proj_labels`, and each raises a clear `SystemExit`
pointing back at this document if the input file lacks them (rather than a
raw `KeyError`).

## Minimal reader example

```python
from pzunfold.writer import read_h5

d = read_h5("unfold.h5")
d["weight"]            # (nbnd, nk) float64
d["attrs"]["e_vbm_eV"] # float
"weight_sz" in d        # True only if npol was 2
```

`read_h5` decodes byte-string attributes/`proj_labels` to `str` for you; all
numeric datasets come back as plain `numpy.ndarray`.

## Connected-bands file (`pc-connect` output)

`pzunfold pc-connect` reads an independently-computed primitive-cell (PC)
reference bands calculation (QE `data-file-schema.xml` + `wfc*.hdf5`) and
writes a **separate** HDF5 file — not a `pzunfold unfold` output, and not
part of the schema above — that untangles the raw index-ordered eigenvalues
into continuous "smooth bands" through crossings, using adjacent-k
eigenvector-overlap tracking (`pzunfold.pc_connect.track_bands`; see the
module docstring for the overlap-matrix/Hungarian-assignment method). This is
the input `pzunfold plot --kind overlay --connected <this file>` needs for
the PC-reference line curves. Written by `pzunfold.pc_connect.write_connected_h5`,
read by `pzunfold.pc_connect.read_connected_h5`.

### Datasets

| Name | Shape | dtype | Meaning |
|---|---|---|---|
| `kdist` | `(n_k,)` | float64 | Cumulative Cartesian k-path distance (arbitrary but self-consistent units — the `overlay` plot kind rescales this onto the SC unfolded-EBS path length before drawing). |
| `energy_eV` | `(n_k, n_bnd)` | float64 | Smooth-band eigenvalues in eV, **raw / unshifted** (not VBM-relative — subtract `pc_vbm_eV` yourself, or let `pzunfold plot --kind overlay` do it), reordered per band index `b` via `orig_idx` so each column traces one continuous curve through crossings. |
| `orig_idx` | `(n_k, n_bnd)` | int | `orig_idx[k, b]` = the raw (as-printed-by-pw.x, energy-sorted-per-k but not band-connected) band index at k-point `k` that belongs to smooth band `b`. `orig_idx[0] = arange(n_bnd)` by construction. |

### Attributes (`h5py.File(...).attrs`)

| Attribute | Type | Meaning |
|---|---|---|
| `schema_version` | str, `"1.0"` | This section's version (independent of the main unfolding-result schema's `schema_version` above — same string value in v1, but a different file `kind`). |
| `kind` | str, `"pc_connected"` | Discriminator so a reader can tell this apart from a `pzunfold unfold` output (which has no `kind` attribute at all) before assuming any dataset names. |
| `pzunfold_version` | str | `pzunfold.__version__` at write time. |
| `pc_vbm_eV` | float | The PC calculation's `highestOccupiedLevel` (from `data-file-schema.xml`), Hartree converted to eV. Used by `pzunfold plot --kind overlay` to VBM-align the PC reference curves the same way the SC side is VBM-aligned. |
| `n_k` | int | Same as `energy_eV.shape[0]` / `kdist.shape[0]`. |
| `n_bnd` | int | Same as `energy_eV.shape[1]`. |
| `n_swaps_total` | int | Count of per-adjacent-k-pair permutation entries that deviate from the identity, summed over all adjacent-k pairings (`track_bands`) — a "how tangled was the raw ordering" heuristic, not a canonical/minimal swap count. `0` means no reordering was applied by the assignment at any k-pair; a nonzero value is just a rough magnitude indicator of how much reordering occurred, not a quality score. |
| `max_jump_before_eV` | float | `max` over all bands and adjacent k-pairs of `\|E[k+1] - E[k]\|` in the **raw**, index-sorted-per-k (not band-connected) ordering — a raw diagnostic of the naive index-order dispersion, not a pass/fail smoothness metric. |
| `max_jump_after_eV` | float | Same quantity in the **smooth**, tracked (`orig_idx`-reordered) ordering — also a raw diagnostic, not a pass/fail smoothness metric. **This can legitimately be *larger* than `max_jump_before_eV`**, and often is right at a genuine band crossing: the raw index order is the lower/upper *envelope* of the crossing (kinked but continuous, so its adjacent |ΔE| stays small), whereas the physically correct smooth bands cross each other steeply (large adjacent |ΔE| right at the crossing). "After > before" is therefore normal and does not indicate the tracking failed. |
| `pc_prefix` | str | The `--pc-prefix` value the connected file was built from (i.e. which PC bands-calc `.save/` directory produced it), recorded for provenance. |

### Minimal reader example

```python
from pzunfold.pc_connect import read_connected_h5

c = read_connected_h5("connected.h5")
c["kdist"]              # (n_k,) float64
c["energy_eV"]           # (n_k, n_bnd) float64, band-connected
c["attrs"]["pc_vbm_eV"]  # float
c["attrs"]["kind"]       # "pc_connected"
```
