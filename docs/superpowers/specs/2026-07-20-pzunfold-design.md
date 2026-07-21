# pzunfold — Γ-only Supercell Band Unfolding: Design Spec

**Date:** 2026-07-20
**Status:** Approved (design), pending spec review → implementation plan
**Author:** J. Georgaras (with an Opus+Sonnet review committee)

## 1. Purpose and scope

`pzunfold` recovers a primitive-cell **effective band structure** (EBS, E vs **k**) from a
**Γ-only supercell** DFT calculation using the Popescu–Zunger method
(Phys. Rev. B **85**, 085201 (2012)), **without recomputing the primitive cell**.

The tool exists today as a mature, validated but site-locked set of scripts in
`.../cdft_fr_6x6_density_80Ry/unfolding_gamma/` (a constrained-DFT valley-density study of an
aligned MoS₂/WSe₂ 6×6 heterobilayer). This project repackages that work into a clean,
documented, pip-installable, laptop-runnable public GitHub repository, generalized so the
MoS₂/WSe₂ 6×6 case is **one example**, not the hardcoded core.

### v1 scope (this release)
- **Code:** Quantum ESPRESSO wavefunctions (`<prefix>.save/wfc1.hdf5` + `data-file-schema.xml`).
- **k:** Γ-only supercell (**K = 0**).
- **M:** diagonal integer supercell→primitive transform, `M = diag(m1, m2, m3)`.
- **Wavefunction storage:** correct on **full G-sphere** (noncollinear/SOC, `npol=2`) **and**
  scalar `gamma_only=.true.` (half-sphere, reconstructed — see §4).
- Scalar/collinear (`npol=1`), noncollinear (`npol=2`), Sz-resolved and generic projected weights.

### Non-goals (roadmapped, `docs/roadmap.md`)
- Finite-k supercell unfolding (general **K**, full PZ overlap sum).
- Non-diagonal M.
- Non-QE readers (VASP `WAVECAR`, Wannier).

These are deliberately excluded from v1 but the API/schema are shaped so they land as
**additive** features, never a breaking change (approach B, §3).

### The core physics (why Γ-only collapses to binning)
For **K = 0** and **diagonal M**, the Popescu–Zunger spectral weight Eq. (15),
`P_{K,m}(k_j) = Σ_g |C_{K,m}(g + G_j)|²`, reduces to **binning the supercell plane-wave
coefficients by their Miller indices mod M**:

    P_m(n1,n2) = Σ_{G : (h mod m1, k mod m2) = (n1,n2)} ( |C↑(G)|² + |C↓(G)|² )

Each supercell band's weight is partitioned among the `det(M)` primitive k-points that fold
to Γ. No overlap integrals, no primitive-cell eigenvectors. This is exact (not an
approximation) because the single spherical-cutoff SC plane-wave set, residue-partitioned,
reproduces the PC plane-wave set at each folding k-point. **No new theory is claimed.**

## 2. Architecture — approach B (clean seams)

Split the current monolithic MPI kernel into well-bounded units so Γ-only is the simple
special case and future generalization is additive.

```
pzunfold/
├── pyproject.toml            PEP 621; extras [qe] [plot] [mpi]; console_scripts
├── LICENSE                   BSD-3-Clause
├── CITATION.cff              Popescu–Zunger + method refs (no DOI yet)
├── README.md                 general tool; MoS₂/WSe₂ as ONE example
├── CONTRIBUTING.md
├── .gitignore                *.h5 *.hdf5 *.png *.html __pycache__ *.pyc tmp/ *.save/ slurm-*
├── docs/
│   ├── methods.md            PZ derivation + Γ/diagonal collapse (from INTERFACE.md)
│   ├── schema.md             versioned HDF5 output contract (generalized)
│   ├── roadmap.md            finite-k, non-diagonal M, VASP reader
│   └── hpc.md                Perlmutter salloc/srun/module recipe (demoted from README)
├── src/pzunfold/
│   ├── __init__.py           __version__, top-level public API re-exports
│   ├── constants.py          HARTREE_EV (one place)
│   ├── geometry.py           pure numpy: cells, reciprocal, primitive_cell, bins, HS path
│   ├── folding.py            SC-G → (k_pc, bin); K_frac threaded & validated ≈0; diag fast path
│   ├── projectors.py         Projector protocol; SzProjector, LayerZProjector (N z-intervals)
│   ├── unfolder.py           numpy-only per-band bincount loop (NO mpi4py)
│   ├── io/
│   │   ├── base.py           WavefunctionReader protocol (kpoints/gvectors/coeffs/meta)
│   │   └── qe.py             QEHDF5Reader: all QE parsing (evc, MillerIndices, XML XPaths)
│   ├── drivers/
│   │   ├── serial.py         default entry point
│   │   └── mpi.py            lazy mpi4py import, only with --parallel
│   ├── writer.py             HDF5 writer: schema_version + provenance attrs + self-validation
│   └── plot.py               path / grid / spin / proj / overlay subcommands
├── examples/
│   ├── synthetic/            minimal, laptop, no-download, known-ground-truth quickstart
│   └── mos2_wse2_6x6/        QE decks + driver (regenerates its own data), env placeholders
├── tests/
│   ├── test_geometry.py      geometry unit tests (+ a non-hex toy fixture)
│   ├── make_synthetic_wfc.py deterministic known-ground-truth generator
│   ├── test_kernel_synthetic.py + _check_kernel_synthetic_output.py
│   ├── test_sumrule.py
│   ├── test_halfsphere.py    gamma_only reconstruction + non-Γ reject
│   └── fixtures/             synthetic_wfc (~150 KB) + tiny weights .h5
└── .github/workflows/ci.yml  numpy only; no HPC/MPI/QE
```

### Public API (Python)
- `pzunfold.geometry`: `reciprocal_lattice`, `primitive_cell`, `Folding(sc_cell, M, K_frac=(0,0,0))`
  exposing `bins`, `kfrac_pc`, `kcart`, `high_symmetry_path(corners)`.
- `pzunfold.io.qe.QEHDF5Reader(prefix)` implementing the `WavefunctionReader` protocol:
  `.meta` (npol, igwx, nbnd, xk, gamma_only, cell, alat), `.miller`, `.coeffs(bands)`,
  `.eigenvalues_eV`.
- `pzunfold.unfolder.unfold(reader, folding, projectors=(...))` → in-memory result object.
- `pzunfold.writer.write_h5(result, path)` / `read_h5(path)`.
- `pzunfold.projectors`: `SzProjector`, `LayerZProjector(z_intervals, labels)`.

### CLI (console_scripts)
- `pzunfold unfold --prefix ... --M 6,6,1 [--projector sz] [--projector layer:...] -o out.h5`
  (serial default).
- `pzunfold unfold ... --parallel` (lazy-imports mpi4py; run under `srun`).
- `pzunfold plot --input out.h5 [path|grid|spin|proj|overlay] ...`.

## 3. Generalization seams (the reason for approach B)

- **Explicit `K_frac`** threaded through `Folding`/binning, **validated to ≈0** in v1. Finite-k
  later only relaxes the validation + adds the offset; no signature change.
- **`WavefunctionReader` protocol** isolates every QE-specific assumption (evc float64→complex
  view, `MillerIndices`, XML XPaths, spinor layout). A VASP backend is a new class, not a core
  edit. All QE parsing (currently duplicated across geometry + kernel + every plotter) is
  centralized in `io/qe.py`.
- **`Projector` protocol** returns `weight_proj (nbnd, nk, nproj)` + `proj_labels`. Projection is
  orthogonal to unfolding and is not welded into the band loop. This also removes the hardcoded
  size-2 layer axis from the schema before it hardens.
- **Full 3×3 `M`** stored; diagonal is a fast path, off-diagonal raises `NotImplementedError`
  (already the current behavior) — the seam for non-diagonal M is explicit.

## 4. Correctness guards (release blocker)

The current kernel bins every stored G once and never checks `xk` or the gamma-trick flag, so
it silently produces a **wrong EBS** on (a) scalar `gamma_only=.true.` half-sphere runs and
(b) any non-Γ wavefunction. v1 fixes this:

1. `QEHDF5Reader` reads `xk` and **asserts ‖K‖ ≈ 0** (clear error otherwise: "pzunfold v1 is
   Γ-only; this wfc is at k=…").
2. Detect wavefunction storage convention (gamma_only flag / single G=0 / absence of −G
   partners). For scalar `gamma_only`, **reconstruct the full sphere**: add C(−G)=C*(G),
   count G=0 exactly once, and assign the reconstructed −G partner to its correct bin. After
   reconstruction the sum rule Σ_k P_m = 1 holds and the EBS is correct.
3. Tests: a synthetic half-sphere fixture (reconstruction reproduces the full-sphere ground
   truth) and a non-Γ wfc (clear reject).

## 5. On-disk schema (generalized, versioned) — `docs/schema.md`

Datasets:
- `weight` — `(nbnd, nk)` float64; rows sum to 1.
- `weight_sz` — `(nbnd, nk)` float64 (present when npol=2).
- `weight_proj` — `(nbnd, nk, nproj)` float64 (optional); `proj_labels` — `(nproj,)` str.
- `energy` — `(nbnd,)` float64, eV, raw (unshifted).
- `kfrac_pc` — `(nk, 3)` float64, BZ-centered PC-fractional.
- `kcart` — `(nk, 3)` float64, Cartesian recip (1/Bohr, 2π conv).
- `bin_index` / `bin_n1n2` — flat bin bookkeeping.

Root attrs: `schema_version`, `source_code` ("QE"), `pzunfold_version`, `M` (3×3 int),
`K_frac` (3,), `npol`, `igwx`, `nbnd`, `nk`, `vbm_index`, `e_vbm_eV`, `alat_bohr`, `prefix`.

The current 36-bin, 2-layer Γ output is exactly the `nk=36`, `nproj=2` special case. Writer
self-validates (sum rule; per-bin Σ_proj == weight) before writing, as today.

## 6. Execution model

- **Serial numpy is the default.** The algorithm is embarrassingly parallel over bands
  (`bincount` over G), so it runs on a laptop with no MPI. `unfolder.py` imports **only numpy**.
- **MPI is an optional `[mpi]` extra**, lazily imported in `drivers/mpi.py`, invoked with
  `--parallel` under `srun` — needed only to speed the 59 GB read on HPC.
- No site-locked values in library code: Perlmutter `salloc/srun/module` recipe lives in
  `docs/hpc.md`; no `-A m2651`, `$HOME/fonts`, or `.local_pkgs_311`.

## 7. Projectors

- `SzProjector` — `Σ_bin (|C↑|² − |C↓|²)`; free from the same bin sum (npol=2 only).
  **Canonical storage:** Sz always lands in its own `weight_sz` dataset when npol=2 (not in
  `weight_proj`); `SzProjector` is a thin convenience wrapper over that same quantity. The
  generic `Projector`/`weight_proj` axis is reserved for **spatial/region** projections
  (layer, atom-group), keeping the spinor Sz on its dedicated, backward-compatible dataset.
- `LayerZProjector(z_intervals, labels)` — generalizes the MoS₂/WSe₂ z-mask decomposition to
  **N user-defined z-intervals**. Rigorous Parseval factorization (per current `--layer`
  algorithm): 1-D ifft over the l-index per unique in-plane (h,k) column, scatter-add into
  per-bin z-density, integrate against z-masks, single global Parseval rescale so
  Σ_proj == weight per bin to float64 eps.
- MoS₂/WSe₂ is a **2-interval config in `examples/mos2_wse2_6x6/`**, not core.
- **Sz sign caveat:** the reported Sz sign depends on QE's spinor-component convention. v1
  reports Sz and documents the convention dependence; the sign must be confirmed against a
  known SOC splitting before being asserted in a publication.

## 8. Examples

### `examples/synthetic/` — minimal quickstart (primary; also the CI smoke test)
From `make_synthetic_wfc.py`: a ~150 KB fake QE `.save` with **known analytic ground truth**
(band 0 → K/bin 14; band 1 → 70/30 Γ/M; bands 2,3 → pure spin-↑/↓). Runs `pzunfold unfold`
→ `pzunfold plot` end-to-end **in seconds, serial, no QE/MPI/data download**. This is the
"try it in 60 seconds" path in the README.

### `examples/mos2_wse2_6x6/` — real worked example
QE input decks (SCF + PC-reference bands decks) + a driver with env placeholders that
**regenerates its own data** and reproduces: the type-II EBS (VBM at K = WSe₂, CBM at K =
MoS₂), the spin-valley-locked Sz texture, the layer character, and the **sub-meV PC-reference
overlay** (0.5 meV mean / 2.1 meV max) — documenting how unfolding plugs into the QE pipeline
(`pw.x` SCF → `pzunfold`), exactly as done in `cdft_fr_6x6_density_80Ry`. No large binaries are
committed; the decks regenerate everything (per the "ship QE decks" data decision).

## 9. Tests & CI

Port cleanly to a laptop with no allocation / no QE / no MPI:
- `test_geometry.py` — geometry unit tests + a non-hexagonal toy fixture (guards against
  hex-only assumptions).
- `make_synthetic_wfc.py` + `test_kernel_synthetic.py` — known-ground-truth kernel test.
- `test_sumrule.py` — Σ_k P = 1 for any output.
- `test_halfsphere.py` — gamma_only reconstruction vs full-sphere; non-Γ reject.
- plot smoke test on the tiny fixture.

`.github/workflows/ci.yml`: pure numpy (+ h5py, matplotlib for plot smoke), no HPC/MPI/QE.

## 10. What ports from the existing code

**Include (adapt):** `unfold_geometry.py` → `geometry.py` (single source of truth);
`unfold_kernel.py` binning → `unfolder.py` (numpy) + `io/qe.py` + `drivers/mpi.py`;
`INTERFACE.md` derivation → `docs/methods.md` + `docs/schema.md`; the full CI-able test suite;
the `~150 KB` synthetic fixture; `plot_ebs.py` → consolidated `plot.py`; PC-reference **QE decks
only** (`.in`, `pc_bands.dat.gnu` gold); LICENSE/CITATION/pyproject/.gitignore/CONTRIBUTING/CI
(all currently absent).

**Exclude:** `tests/pc_reference/tmp_pc` (5.6 GB QE scratch); `production/*.h5` (~18 MB) and
`production/*.png`; `production/mockups/` (33 MB exploratory HTML); `scripts/mockup_density_shift.py`
(plotly one-off); overlapping `plot_ebs_pc_overlay*.py` / `plot_compare_cases.py` (fold into
`plot.py`/examples); `__pycache__`; `production/more_cb/` QE nscf outputs + `slurm_*.out`;
hardcoded site values (`REPO=/pscratch/...`, `-A m2651`, `$HOME/fonts`, `REPO_ROOT='../..'`
`DEFAULT_XML`); MoS₂/WSe₂ numeric argparse defaults (become required/derived).

## 11. Release logistics

- Local repo: `/pscratch/sd/j/jdgeorga/xct_xct/pzunfold` (git initialized, branch `main`).
- Public release: plain GitHub — LICENSE + CITATION.cff + README + CI. **No Zenodo** for now.
- License: BSD-3-Clause.
- Push: create GitHub repo + push via `gh` after local build is complete and reviewed; the push
  is confirmed with the user first (needs `gh` auth).
- **Cleanup note:** `docs/superpowers/` (this process spec) is a development artifact — decide at
  push time whether to keep it as internal design docs or strip it from the public tree.

## 12. References (for CITATION.cff + docs/methods.md)

- V. Popescu, A. Zunger, *Phys. Rev. B* **85**, 085201 (2012) — **primary method**; Eq. (15).
- V. Popescu, A. Zunger, *Phys. Rev. Lett.* **104**, 236403 (2010) — foundational EBS/spectral weight.
- W. Ku, T. Berlijn, C.-C. Lee, *Phys. Rev. Lett.* **104**, 216401 (2010) — independent (Wannier/GF) unfolding.
- P. B. Allen, T. Berlijn, D. A. Casavant, J. M. Soler, *Phys. Rev. B* **87**, 085322 (2013); Erratum **87**, 239904 — general A(k,E) formalism.
- P. V. C. Medeiros, S. Stafström, J. Björk, *Phys. Rev. B* **89**, 041407(R) (2014) — BandUP.
- P. V. C. Medeiros, S. S. Tsirkin, S. Stafström, J. Björk, *Phys. Rev. B* **91**, 041116(R) (2015) — unfolding-density operator (Sz/spinor projections).
- B. Zhu, S. R. Kavanagh, D. O. Scanlon, *J. Open Source Softw.* **9**(93), 5974 (2024) — easyunfold (packaging/architecture comparator).
- P. Giannozzi et al., *J. Phys.: Condens. Matter* **21**, 395502 (2009); **29**, 465901 (2017) — Quantum ESPRESSO (wfc/spinor storage format).
- KPROJ, arXiv:2410.10910 (2024) — closest prior art (layer-projected moiré/heterostructure unfolding).
- Twisted-bilayer unfolding: arXiv:1606.01858; *Phys. Rev. B* **95**, 085420 (2017) — Γ-centric moiré unfolding as known physics.
- Related codes (positioning): BandUP, banduppy, VaspBandUnfolding, fold2Bloch, PyProcar unfold, bands4vasp.
