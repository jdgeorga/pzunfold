# pzunfold

`pzunfold` recovers a **primitive-cell effective band structure (EBS)** from
a **supercell** density-functional-theory (DFT) calculation at a single
supercell k-point — Γ **or any finite `K`** — using the Popescu–Zunger method,
**without recomputing the primitive cell**.

Concretely: you ran a large supercell calculation (a moiré superlattice, an
alloy supercell, a heterostructure repeat cell — anything that is an integer
repetition of some smaller primitive cell), and you want an
E-vs-k band structure in the *primitive*-cell Brillouin zone, the way you'd
get it if you had run the small cell directly. `pzunfold` reads the
supercell's plane-wave wavefunction, partitions its plane-wave coefficients
by Miller index modulo the supercell→primitive transform `M`, and writes an
HDF5 file of per-band, per-primitive-k-point spectral weight — the
Popescu–Zunger spectral function, specialized (exactly, not
approximately) to the single-`K` + diagonal-`M` case. See `docs/methods.md`
for the full derivation.

At Γ the `det(M)` primitive k-points are `n_c/diag(M)`; at finite `K` they are
the same grid **offset** by `K/diag(M)`, i.e. `κ = (K + n_c)/diag(M)`. `K` is
read from the wavefunction (`--ik` selects the k-point), is SC-fractional, and is
never reduced mod 1 — see `docs/methods.md` §7. Unfolding a genuine supercell
k-*mesh* (the union of one offset grid per `K`) is still future work.

- **Method:** V. Popescu and A. Zunger, Phys. Rev. B **85**, 085201 (2012).
  `pzunfold` claims **no new theory** — see "Relation to prior art" below.
- **Scope:** Quantum ESPRESSO wavefunctions, diagonal integer
  `M = diag(m1, m2, m3)`, scalar/collinear and noncollinear/SOC, at **any single
  supercell k-point** — Γ (`K = 0`) or finite `K` (`--ik` selects which k-point
  of the run; `docs/methods.md` §7). Combining several supercell `K`-points into
  one EBS, non-diagonal `M`, and other DFT codes are on the roadmap
  (`docs/roadmap.md`) but not implemented.
- **Runs on a laptop.** The core unfolding loop (`pzunfold.unfolder`) is
  numpy-only; MPI is an optional extra needed only to speed up reading a
  very large wavefunction file, never for the algorithm itself
  (`docs/hpc.md`).

## 60-second quickstart (fully offline)

No Quantum ESPRESSO, no MPI, no HPC allocation, no network access. This
regenerates a small (~100 KB) synthetic fixture with a **known** unfolding
result baked in, unfolds it, and plots the effective band structure:

```bash
pip install -e ".[plot]"   # from a source checkout; see Install below for a plain `pip install pzunfold`

python tests/make_synthetic_wfc.py
FIX=tests/fixtures/synthetic_wfc/MoS2-WSe2-synthetic
pzunfold unfold --prefix "$FIX" --M 6,6,1 --vbm-index 0 -o /tmp/synthetic_unfold.h5
MPLBACKEND=Agg pzunfold plot --input /tmp/synthetic_unfold.h5 --kind path --outdir /tmp
```

This is exactly `examples/synthetic/run.sh` — see `examples/synthetic/README.md`
for the ground truth it reproduces (band 0 unfolds purely to K; band 1 splits
70/30 between Γ and M; bands 2 and 3 are pure spin-↑/↓ at Γ) and what it's
useful for as a local sanity check.

Equivalently, without installing the console script:
`python -m pzunfold unfold --prefix "$FIX" --M 6,6,1 --vbm-index 0 -o out.h5`.

## Install

```bash
pip install pzunfold             # core: numpy + h5py only
pip install "pzunfold[plot]"     # + matplotlib, for `pzunfold plot`
pip install "pzunfold[mpi]"      # + mpi4py, for `pzunfold unfold --parallel`
```

From a source checkout (editable, for development): `pip install -e ".[dev]"`
— see `CONTRIBUTING.md`.

## Usage

```bash
pzunfold unfold --prefix <QE_PREFIX> --M 6,6,1 --vbm-index <VBM_BAND_INDEX> \
    [--layer --nz <NZ> --layer-boundaries <FRAC_Z> --layer-labels A,B] \
    [--parallel] \
    -o out.h5

pzunfold plot --input out.h5 --kind {path,grid,spin,proj,overlay} [--emin E --emax E]
```

`overlay` (PC-reference band overlay) draws an independently-computed
primitive-cell (PC) reference band structure — untangled through band
crossings by `pzunfold pc-connect` — as connected line curves, layer-colored
by the SC-unfolded layer fraction borrowed from the nearest folding point and
interpolated between borrow points, together with the unfolded SC states as
horizontal layer-colored bars. It needs a **2-projector** unfolding output
(e.g. `--layer` at `unfold` time) and a `pc-connect`-produced connected-bands
file:

```bash
pzunfold pc-connect --pc-prefix <PC_PREFIX> -o connected.h5
pzunfold plot --kind overlay --input weights.h5 --connected connected.h5
```

`pc-connect`'s Hungarian-assignment band tracking needs the optional
`[connect]` extra (`scipy`) — `pip install "pzunfold[connect]"`; without it,
`pc-connect` falls back to a greedy (still correct, just less globally
optimal) assignment.

`<QE_PREFIX>` is the path to a `<QE_PREFIX>.save/` directory (without
`.save`) written by `pw.x`. Full CLI reference: `pzunfold unfold --help` /
`pzunfold plot --help`. On-disk output contract: `docs/schema.md`.

## Python API

The core (numpy + h5py only, no matplotlib/mpi4py at import time) is also
usable directly as a library — the CLI is a thin wrapper around it:

```python
import numpy as np
from pzunfold import QEHDF5Reader, Folding, unfold, write_h5

reader = QEHDF5Reader("path/to/prefix", ik=1)      # <prefix>.save/wfc<ik>.hdf5
# ALWAYS pass K_frac=reader.meta.K_frac. It defaults to (0, 0, 0) for backwards
# compatibility, so OMITTING it at a finite-K wavefunction silently builds Gamma
# geometry: correct weights attached to the wrong primitive k-points, with a
# passing sum rule and nothing else to warn you. `pzunfold unfold` (the CLI)
# always threads it through; do the same in library code.
folding = Folding(reader.meta.sc_cell, np.diag([6, 6, 1]),
                  K_frac=reader.meta.K_frac)
result = unfold(reader, folding, vbm_index=0)      # UnfoldResult
write_h5(result, "out.h5")                          # docs/schema.md contract
```

See `docs/schema.md` for what `write_h5`/`read_h5` produce, and
`pzunfold.projectors.LayerZProjector`/`SzProjector` for the optional
`projectors=(...)` argument to `unfold(...)`.

## Relation to prior art

**`pzunfold` claims no new unfolding theory.** The method is entirely due to
Popescu and Zunger (2010, 2012; see References). Several excellent,
more general tools already implement Popescu–Zunger-style unfolding for
arbitrary k and general (non-diagonal) `M`, most notably
**[BandUP](https://arxiv.org/abs/1310.6981)/[banduppy](https://github.com/BandUP/banduppy)** and
**[easyunfold](https://doi.org/10.21105/joss.05974)**, and
**[KPROJ](https://arxiv.org/abs/2410.10910)** does layer-projected
moiré/heterostructure unfolding specifically. `pzunfold`'s reason to exist
alongside them is narrower and more specific: it targets exactly the
**diagonal-`M`, single-supercell-k-point** case — the common situation for a
large, Γ-point-sampled supercell (moiré superlattice, alloy supercell, aligned
heterobilayer) — where the general Popescu–Zunger overlap-sum construction
collapses to **integer binning of plane-wave Miller indices**
(`docs/methods.md`). That collapse means `pzunfold` needs **no primitive-cell
DFT recompute, no wavefunction overlap integrals, and no dependency beyond
numpy+h5py for the core algorithm** — it runs on a laptop in seconds on a
small system, and reads only the one supercell wavefunction file you already
have. If you need a full supercell k-mesh combined into one EBS, non-diagonal
`M`, or a DFT code other than Quantum ESPRESSO today, reach for BandUP/banduppy
or easyunfold instead; `pzunfold`'s roadmap (`docs/roadmap.md`) tracks
whether/how those cases get added here without breaking the lightweight
single-k path.

## Worked example: MoS₂/WSe₂ aligned 6×6 heterobilayer

`examples/mos2_wse2_6x6/` is the real system `pzunfold` was extracted from and
validated against: a noncollinear+SOC, Γ-only, 216-atom (6×6) supercell
calculation of an aligned MoS₂/WSe₂ heterobilayer. Unfolding it reproduces
the type-II band alignment (VBM at K, WSe₂-polarized; CBM at K,
MoS₂-polarized), spin-valley-locked Sz texture, layer character away from the
band edges, and (for the undoped case) sub-meV agreement with an
independently-computed primitive-cell reference band structure. See
`examples/mos2_wse2_6x6/README.md` for the physics story and the `pw.x` →
`pzunfold` pipeline (QE input decks included; large wavefunction data is
regenerated, never shipped).

## Documentation

- `docs/methods.md` — the Popescu–Zunger derivation and the Γ/diagonal-`M`
  collapse to the binning rule.
- `docs/schema.md` — the on-disk HDF5 output contract.
- `docs/roadmap.md` — finite-k, non-diagonal `M`, VASP reader, atom-group
  projector.
- `docs/hpc.md` — a generic Slurm `salloc`/`srun`/`module` recipe (no
  site-specific values).

## References

- V. Popescu, A. Zunger, *Extracting E versus k effective band structure
  from supercell calculations on alloys and impurities*, Phys. Rev. B **85**,
  085201 (2012). — primary method (Eq. 15).
- V. Popescu, A. Zunger, *Effective Band Structure of Random Alloys*,
  Phys. Rev. Lett. **104**, 236403 (2010). — foundational EBS/spectral weight.
- W. Ku, T. Berlijn, C.-C. Lee, *Unfolding First-Principles Band Structures*,
  Phys. Rev. Lett. **104**, 216401 (2010). — independent (Wannier/Green's
  function) unfolding approach.
- P. B. Allen, T. Berlijn, D. A. Casavant, J. M. Soler, *Recovering hidden
  Bloch character: Unfolding electrons, phonons, and slabs*, Phys. Rev. B
  **87**, 085322 (2013); Erratum **87**, 239904. — general A(k,E) formalism.
- P. V. C. Medeiros, S. Stafström, J. Björk, *Effects of extrinsic and
  intrinsic perturbations on the electronic structure of graphene: Retaining
  an effective primitive cell band structure by band unfolding*,
  Phys. Rev. B **89**, 041407(R) (2014). — BandUP.
- P. V. C. Medeiros, S. S. Tsirkin, S. Stafström, J. Björk, *Unfolding
  spinor wave functions and expectation values of general operators:
  Introducing the unfolding-density operator*, Phys. Rev. B **91**,
  041116(R) (2015). — spinor/Sz-resolved unfolding-density operator.
- B. Zhu, S. R. Kavanagh, D. O. Scanlon, *easyunfold: A Python package for
  unfolding electronic band structures*, J. Open Source Softw. **9**(93),
  5974 (2024). doi:10.21105/joss.05974
- P. Giannozzi et al., *QUANTUM ESPRESSO: a modular and open-source software
  project for quantum simulations of materials*, J. Phys.: Condens. Matter
  **21**, 395502 (2009); *Advanced capabilities for materials modelling with
  Quantum ESPRESSO*, J. Phys.: Condens. Matter **29**, 465901 (2017).
- KPROJ: layer-projected moiré/heterostructure band unfolding,
  arXiv:2410.10910 (2024).
- Twisted-bilayer unfolding as known Γ-centric moiré physics:
  arXiv:1606.01858; Phys. Rev. B **95**, 085420 (2017).
- Related codes (positioning, not exhaustive): BandUP, banduppy,
  VaspBandUnfolding, fold2Bloch, PyProcar `unfold`, bands4vasp.

## License

BSD-3-Clause — see `LICENSE`. If you use `pzunfold` in published work, please
cite it (`CITATION.cff`) **and** the Popescu–Zunger method papers above.
