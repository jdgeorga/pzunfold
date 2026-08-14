# Roadmap

`pzunfold` is deliberately narrow: **one** supercell (SC) k-point per output file
(Γ or finite `K` — see item 1, implemented; a genuine SC k-*mesh* is still
future), diagonal SC→PC transform `M`, Quantum ESPRESSO wavefunctions only. This
scope was chosen because it is close to what the tool has been validated against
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

## 1. Finite-k unfolding (general SC `K`, not just Γ) — **IMPLEMENTED**

Single-`K` finite-k unfolding is now implemented; `docs/methods.md` §7 is the
normative description and the notes below record what changed and why.

**What used to be missing:** `pzunfold.folding.Folding.__init__` raised
`ValueError` for any `K_frac` not `≈ (0,0,0)`, and
`pzunfold.io.qe.QEHDF5Reader` raised `NonGammaError` if the wavefunction's
`xk` was not `≈ 0`. Both were v1 correctness guards, not architectural limits:
`K_frac` was already a first-class parameter threaded through `Folding` and
stored in the output schema (`K_frac` root attribute — see `docs/schema.md`).

**What it took:**
- Both guards dropped. `QEHDF5Reader` now derives `K_frac` from the selected
  wavefunction and still refuses to *guess*: a missing `xk` attribute remains a
  `NonGammaError`, because an unknowable k-point must not default to Γ.
- **Units.** The wfc HDF5 `xk` attribute is already absolute Cartesian
  reciprocal space in 1/Bohr (2π convention); it is *not* in tpiba, and must
  *not* be multiplied by `2π/alat`. The conversion is
  `K_frac = solve(B.T, xk)`, equivalently `(A_sc @ xk)/(2π)`. See
  `pzunfold.io.qe`'s module docstring for the measurements.
- **No change to the binning rule.** For `K != 0` a plane wave's PC-fractional
  momentum is `κ_i = (K_i + n_i)/m_i`, so two plane waves share a PC k-point
  iff `n_i ≡ n'_i (mod m_i)` — `K_i` cancels. `bin_of_miller`, `n_bins`,
  `bins_of` and all of `unfolder.py` are therefore K-independent and were left
  numerically untouched. Only the coset **representative** moves, from `n_c/M`
  to `(K + n_c)/M`, in `Folding._build`.
- **The offset, in explicit units.** The offset added to the existing
  PC-fractional representative `n_c/M` is `K_frac/diag(M)`, i.e. `K_i/m_i` —
  *not* `K_frac` itself. Writing the shift as "`K_frac + (mod-M residue)/M`" is
  only correct if `K_frac` has already been converted to PC-fractional units;
  `K_frac` as read from the wavefunction is **SC**-fractional, and the
  SC-fractional offset is `K_frac/diag(M)`. Equivalently, and as implemented:
  `κ = (K_frac + n_c)/diag(M)`.
- **`centered_index` was deliberately NOT touched.** Its `int -> int` contract
  is exhaustively pinned by tests, and wrapping the **raw** residue
  (`wrap_centered(n/m)`) is value-identical to `centered_index(n,m)/m` but not
  bitwise identical in 141 of 528 cases for `m <= 32` — including `m = 5, n = 4`,
  i.e. production BP with `M = diag(5,1,1)`. The `K` offset is applied in
  `Folding._build` instead, and `K_frac == 0` takes a separate frozen branch.
  Note honestly what that branch is and is not: wrapping the **already-centered**
  value is bitwise identical in 0 of 528 cases, so the branch is
  belt-and-braces rather than strictly necessary (forcing the finite-`K`
  expression through `K = 0` passes the suite *and* reproduces every registered
  sha256). It is kept because it decouples 30 registered digests from any future
  change to `wrap_centered` — a maintenance guarantee, not a numerical necessity.
  See `docs/methods.md` §7.
- **ONE wrapping convention**, `pzunfold.folding.wrap_centered`: the completed
  quotient is canonicalised into the half-open window `(-0.5, +0.5]` with ties
  going positive, matching `centered_index`. `frac - np.round(frac)` is *not*
  used: numpy's round is ties-to-even, so it is not a consistent
  canonicalisation at half-integers. `pzunfold.plot._wrap_frac` **delegates** to
  it rather than reimplementing it; it previously used the `np.round` form, which
  returns `-0.5` where `wrap_centered` returns `+0.5`, so the plotter could look
  for a boundary point the writer had labelled with the opposite representative.
- **In-repo byte fixture for the hash gate.**
  `tests/test_registered_gamma_geometry_digest.py` freezes the `kfrac_pc`/`kcart`
  bytes (as hexadecimal float64 literals transcribed from the registered
  artifacts, plus a hardcoded sha256) for the two production Γ cases
  `M = diag(5,1,1)` and `M = diag(4,1,1)`. Unlike the other Γ bit-identity test
  it does **not** rebuild its expectations with the production helpers, so a
  change in floating-point evaluation order cannot move both sides of the
  assertion together while the registered digests break.

**Still future:**
- Multiple SC `K`-points (a genuine supercell k-mesh) each produce their own
  `N`-point offset grid; the union of grids across all SC `K`-points,
  deduplicated, gives the effective full PC EBS. Purely additive from here —
  `--ik` already selects one k-point of a multi-k run.
- `Folding.high_symmetry_path` / `pzunfold.plot.build_hs_path` still select
  path points by proximity in Cartesian reciprocal space. That remains correct
  for an offset grid (it works from `kcart`, which carries the offset), but a
  finite-`K` grid generally has no point exactly *on* a high-symmetry point, so
  the returned subset can be empty or sparse.
**Landed since, no longer future:**
- The synthetic finite-`K` fixture. `tests/make_asymmetric_finite_k_wfc.py`
  builds an *asymmetric* one — non-orthogonal cell, `M = diag(2,3,1)` so the two
  folded axes have different fold factors, `K = (0.25, 0.5, 0)`, the designed
  k-point at `ik = 2` of three rows with three different eigenvalue ladders, and
  one folding point on the exact `+1/2` boundary. It imports nothing from
  `pzunfold`; every expectation in
  `tests/test_asymmetric_finite_k_fixture.py` is a closed-form literal derived on
  paper, including a hand-computed **transposed-solve** negative control and a
  meta-test proving the weight table is not invariant under any plausible wrong
  bin labelling. That is a falsification oracle, not just a sum-rule assertion.
- Two further finite-`K` oracles beyond it: exact G-sphere set equality against
  real QE wavefunctions with `−xk` / `xk·2π/alat` / `xk = 0` negative controls
  (`tests/test_gsphere_real_finite_k.py` — this one FAILS rather than skips if
  the real runs are unreachable, deliberately), and gauge covariance under
  `(K, n) → (K + q, n − q)` (`tests/test_gauge_covariance.py`).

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
