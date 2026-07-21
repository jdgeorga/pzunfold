# Roadmap

`pzunfold` v1 is deliberately narrow: Γ-only supercell (SC) calculations,
diagonal SC→PC transform `M`, Quantum ESPRESSO wavefunctions only. This scope
was chosen because it is exactly what the tool has been validated against
(the MoS₂/WSe₂ 6×6 heterobilayer study it was extracted from) and because the
architecture was deliberately shaped with "generalization seams" so every
item below is an **additive** extension — a new class, a relaxed
validation, a new optional dataset — never a breaking change to the
schema (`docs/schema.md`) or the public API.

Items are roughly in the order they'd be tackled, not a commitment or
timeline.

## Done (for context — not on the roadmap, already shipped)

- **`gamma_only` half-sphere reconstruction.** QE's scalar `gamma_only=.true.`
  storage convention (only one of each `±G` pair, plus `G=0`) is detected and
  the full G-sphere is reconstructed (`C(-G) = conj(C(G))`) before binning —
  see `pzunfold.io.halfsphere` and `docs/methods.md` §3. Both the
  noncollinear/SOC full-sphere path and the scalar gamma-trick half-sphere
  path are correct and tested (`tests/test_halfsphere.py`,
  `tests/test_qe_gamma_only_integration.py`).
- **`overlay` plot kind (PC-reference band overlay), single-case.**
  `pzunfold plot --kind overlay` draws an independently-computed
  primitive-cell (PC) reference band structure — untangled through band
  crossings by `pzunfold pc-connect` (`pzunfold.pc_connect`, eigenvector-overlap
  band tracking + a Hungarian/greedy adjacent-k assignment) into a
  `pc_connected` HDF5 file (`docs/schema.md`) — as connected line curves,
  colored by the SC-unfolded layer fraction borrowed from the nearest folding
  k-point/band and interpolated between borrow points, overlaid with the
  unfolded SC states themselves as horizontal layer-colored bars. This is the
  single case the MoS₂/WSe₂ example's sub-meV correctness check needed
  (`examples/mos2_wse2_6x6/README.md` "Overlay"); still future, not covered by
  this implementation: finite-`k` PC references, non-diagonal-`M` PC
  references, VASP PC references, and atom-group (rather than layer-only)
  borrowed coloring — see items 1–4 below, which apply to `overlay` exactly as
  they apply to the rest of `pzunfold`.

## 1. Finite-k unfolding (general SC `K`, not just Γ)

**What's missing:** `pzunfold.folding.Folding.__init__` currently raises
`ValueError` for any `K_frac` not `≈ (0,0,0)`
(`if not np.allclose(self.K_frac, 0.0, ...): raise ValueError(...)`), and
`pzunfold.io.qe.QEHDF5Reader` raises `NonGammaError` if the wavefunction's
`xk` is not `≈ 0`. Both are v1 correctness guards, not architectural limits:
`K_frac` is already a first-class parameter threaded through `Folding` and
stored in the output schema (`K_frac` root attribute, currently always
`(0,0,0)` — see `docs/schema.md`).

**What it would take:**
- Relax the two assertions above to accept `K_frac != 0`, once the binning
  rule below is implemented (relaxing them first would silently produce
  wrong output).
- Generalize `pzunfold.folding.bin_of_miller`: for `K != 0`, a plane wave's
  PC-k-point assignment is `K_frac + (mod-M residue)/M`, i.e. the folding
  point set becomes an **offset** grid — the same `N = det(M)` bins, but each
  bin's PC-fractional coordinate is now `K_frac`-shifted rather than
  centered at a multiple of `1/M`. This does not change the *binning rule*
  itself (still Miller-index-mod-`M`, since that part only depended on `M`
  being diagonal and the periodicity of the lattice, not on `K`); it only
  changes the **k-point geometry** (`Folding.kfrac_pc`/`kcart`) associated
  with each bin. `pzunfold.geometry.centered_index` and the high-symmetry-path
  lookup (`Folding.high_symmetry_path`, `pzunfold.plot.build_hs_path`) need a
  `K_frac` offset added to their fractional-coordinate arithmetic.
- Multiple SC `K`-points (a genuine supercell k-mesh, not just Γ) would then
  each produce their own `N`-point offset grid; the union of grids across all
  SC `K`-points, deduplicated, gives the effective full PC EBS. This is a
  natural, purely additive generalization once single-finite-`K` works.
- Add a synthetic finite-`K` fixture (mirroring
  `tests/make_synthetic_wfc.py`'s known-ground-truth pattern) and a test
  asserting the same sum rule holds with the offset geometry.

## 2. Non-diagonal `M`

**What's missing:** `pzunfold.folding.diag_M` explicitly raises
`NotImplementedError("pzunfold v1 supports diagonal M only.")` for any `M`
with off-diagonal entries. The writer already stores the *full* 3×3 `M`
(`docs/schema.md`), specifically so this is a non-breaking addition later.

**What it would take:**
- For non-diagonal integer `M`, the SC and PC reciprocal lattices are related
  by `B = (M^{-1})^T b` — no longer a simple per-axis integer scaling, so
  "Miller index mod `m_i`" no longer directly identifies the coset. The
  standard approach is the **Smith normal form** `M = U D V` (`U`, `V`
  unimodular integer matrices, `D` diagonal, det`(D)` = det`(M)`): apply the
  unimodular row/column operations to re-express any SC Miller index in a
  transformed integer basis where the now-diagonal `D` reduces to exactly
  the mod-`M` rule already implemented (`bin_of_miller`), then map the
  result back through `U`/`V`. This is the natural next step and keeps the
  binning *algorithm* (integer arithmetic, no overlap integrals) intact.
- `pzunfold.geometry.primitive_cell` (`a = M^{-1} A`) and
  `reciprocal_lattice` already work for general invertible `M` — only the
  *bin assignment* (`diag_M`/`bin_of_miller`) and the raw-residue → PC-k
  centering (`centered_index`, currently a scalar-per-axis helper) are
  diagonal-only today.

## 3. VASP `WAVECAR` reader

**What's missing:** the only `WavefunctionReader` implementation is
`pzunfold.io.qe.QEHDF5Reader`. `pzunfold.io.base.WavefunctionReader` is
already a `Protocol` (`meta`, `miller`, `coeffs(bands)`, `eigenvalues_eV`,
`e_vbm_eV(vbm_index)`) precisely so a new backend is a new class, not a core
edit — `pzunfold.unfolder.unfold(reader, folding, ...)` only depends on the
protocol, never on QE-specific parsing.

**What it would take:**
- A `pzunfold.io.vasp.WAVECARReader` (or similar) implementing the same
  protocol: parse `WAVECAR`'s binary plane-wave coefficient records, derive
  each plane wave's `(h, k, l)` Miller indices from VASP's own reciprocal-cell
  + energy-cutoff convention (VASP does not store Miller indices directly —
  they must be regenerated from the k-point, cell, and `ENCUT`, matching
  VASP's G-vector generation order), and expose `ReaderMeta` (`npol`, `igwx`,
  `nbnd`, `xk`, `gamma_only`, `sc_cell`, `alat`).
- VASP's own `LNONCOLLINEAR`/`LSORBIT`-flagged half/full spinor storage and
  any VASP-specific gamma-only convention (`WAVECAR` with `LGAMMA`-style
  half-sphere storage exists for VASP too) would need their own
  detection/reconstruction, analogous to `pzunfold.io.halfsphere` (which is
  QE-specific and lives under `pzunfold.io`, not baked into `unfolder.py`).
- No change to `pzunfold.unfolder`, `pzunfold.folding`, or the output schema
  (`docs/schema.md`) is anticipated; `source_code` would simply become
  `"VASP"` for outputs produced this way.

## 4. Atom-group projector

**What's missing:** the only spatial `Projector` implementation is
`pzunfold.projectors.LayerZProjector`, which partitions weight by intervals
of fractional out-of-plane coordinate `z`. There is no projector that
partitions by *atom identity or species* (e.g. "weight on Mo atoms" vs.
"weight on S atoms", independent of z-layering) — useful for alloys, defects,
or dopant-resolved EBS, which is closer to the original Popescu–Zunger
alloy use case than the layer-heterostructure case this tool was extracted
from.

**What it would take:**
- A new `Projector` (matching `pzunfold.projectors.Projector`'s
  `precompute(miller, folding, meta)` / `compute(coeffs_band, bins, meta,
  pre)` interface) that, instead of an FFT-based z-density factorization,
  projects onto a real-space atom-centered basis (e.g. a PAW/pseudopotential
  atomic-orbital projector — the same machinery DFT codes use for
  Löwdin/Mulliken-style population analysis) for a user-specified group of
  atoms, then bins that per-plane-wave-decomposed quantity the same way
  `LayerZProjector` does (bin membership depends only on the plane wave's
  in-plane Miller indices, which is generic to any spatial projector, not
  layer-specific).
- Requires the DFT code's pseudopotential projector functions/PAW
  augmentation data as an additional input beyond the plane-wave
  coefficients already read by `WavefunctionReader` — a heavier I/O
  dependency than the current z-only projector, and the main reason this is
  scoped as future work rather than v1.
- Should re-use the same Parseval-rescale discipline as `LayerZProjector`
  (`weight_proj.sum(axis=2) == weight` exactly, enforced by
  `pzunfold.writer.write_h5`) so the schema's invariant continues to hold
  for any future projector, not just the layer one.

## 5. `overlay` plot kind: finite-`k`/non-diagonal-`M`/VASP/atom-group PC references

**What's missing:** the `overlay` plot kind itself is implemented (see "Done"
above) for the v1 single case — a Γ-only, diagonal-`M` SC unfolding overlaid
with a PC reference computed along the same high-symmetry path, layer-colored.
The four items below are exactly items 1–4 of this roadmap, applied to the PC
reference side of `overlay` rather than the unfolded-SC side:

- **Finite-`k` PC references** (item 1): `pzunfold.pc_connect.load_pc_bands_xml`
  reads a Γ-M-K-Γ-style path unconditionally; a PC reference computed at a
  finite SC `K_frac` offset would need the same `K_frac`-shifted k-point
  geometry as item 1 above, threaded through `build_hs_path` for the overlay
  x-axis to line up.
- **Non-diagonal `M`** (item 2): the overlay's borrow step
  (`pzunfold.plot.plot_overlay`, nearest-`kdist` lookup) doesn't care about
  `M`'s structure directly, but the SC-side unfolded weights it borrows from
  do — once item 2 lands, `overlay` needs no changes beyond accepting the
  resulting `weight`/`weight_proj` shapes.
- **VASP PC references** (item 3): `pzunfold.pc_connect.load_wfc`/
  `load_pc_bands_xml` are QE-`data-file-schema.xml`/`wfc*.hdf5`-specific; a
  VASP PC reference would need its own loader pair emitting the same
  `(kdist, eig_eV, pc_vbm_eV, n_k, nbnd)` / `(evc, miller_dict, nbnd)` shapes
  so `track_bands`/`write_connected_h5` need no changes.
- **Atom-group borrowed coloring** (item 4): `plot_overlay`'s layer-fraction
  coloring is hardwired to a 2-column `weight_proj`/`proj_labels` (the
  `LayerZProjector` convention); an atom-group projector producing more than
  two columns would need either a different overlay coloring scheme or a
  reduction to 2 groups before borrowing.
