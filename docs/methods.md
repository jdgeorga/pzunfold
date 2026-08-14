# Methods: diagonal-M supercell unfolding (Popescu–Zunger)

This document derives the rule `pzunfold` actually implements: how the general
Popescu–Zunger (PZ) effective-band-structure (EBS) construction specializes,
**exactly** (no approximation beyond the ones already made by the DFT
calculation itself), to a simple binning of plane-wave coefficients when the
supercell (SC) calculation is at the Γ point and the SC→primitive-cell (PC)
transform `M` is diagonal. It generalizes the derivation that has lived in
`unfolding_gamma/INTERFACE.md` (an internal, site-specific project note) to
arbitrary diagonal `M`, not just `M = diag(6, 6, 1)`.

No new theory is claimed anywhere in this document or in the code. The method
is entirely due to Popescu and Zunger:

> V. Popescu and A. Zunger, *Extracting E versus k effective band structure
> from supercell calculations on alloys and impurities*, Phys. Rev. B **85**,
> 085201 (2012).

and its precursor

> V. Popescu and A. Zunger, *Effective Band Structure of Random Alloys*,
> Phys. Rev. Lett. **104**, 236403 (2010).

## 1. Physical setup

A DFT calculation is run on a supercell (SC) that is an integer replication of
some underlying primitive cell (PC) — e.g. a moiré superlattice, an alloy
supercell, a slab with a lateral repeat, or (as in `examples/mos2_wse2_6x6/`) a
6×6 in-plane repetition of a two-layer heterobilayer column. The SC lattice
vectors `A_i` and PC lattice vectors `a_i` are related by an integer 3×3
matrix `M`:

```
A = M a          (rows are lattice vectors)
```

`pzunfold` v1 requires:

- **`M` diagonal**, `M = diag(m1, m2, m3)`, `mi` positive integers. Each PC
  lattice vector is simply an SC lattice vector divided by an integer:
  `a_i = A_i / m_i`. (A general integer `M` is on the roadmap — see
  `docs/roadmap.md`.)
- **The SC calculation is at Γ** (`K = 0` in the SC Brillouin zone). This is
  the practically common case: a large SC is normally sampled at Γ only,
  because folding already packs `det(M)` PC k-points into that single SC
  calculation. (Finite SC `K` is on the roadmap.)

The number of distinct PC k-points that a Γ-only SC state can fold onto is
exactly `N = det(M) = m1 · m2 · m3`.

## 2. The general Popescu–Zunger construction

PZ define the spectral weight of an SC eigenstate `|K, m⟩` (SC k-point `K`,
band `m`) at a PC k-point `k_j` (one of the `N` PC k-points compatible with
`K` under the folding relation `K = k_j mod` reciprocal-PC-lattice) as a sum
of `|coefficient|²` over the subset of SC plane waves that, when re-expressed
in the PC reciprocal basis, differ from `k_j` by a PC reciprocal lattice
vector. In the plane-wave basis this is PZ Eq. (15):

```
P_{K,m}(k_j) = Σ_g |C_{K,m}(g + G_j)|²
```

where `C_{K,m}(G)` are the SC plane-wave expansion coefficients of state
`|K, m⟩` (`G` an SC reciprocal lattice vector), and the sum runs over PC
reciprocal lattice vectors `g` such that `g + G_j` reproduces the PC
plane-wave set belonging to `k_j`; `G_j` is a fixed SC reciprocal vector
representative of the coset for `k_j`. `P_{K,m}(k_j)` is the probability that
SC state `|K, m⟩`, decomposed onto PC Bloch states, is found at PC k-point
`k_j`. By construction (completeness of the PC plane-wave sets over all `N`
cosets),

```
Σ_j P_{K,m}(k_j) = Σ_G |C_{K,m}(G)|² = 1
```

for a normalized SC wavefunction — the **sum rule** that `pzunfold` checks
before writing any output (see `docs/schema.md` and `unfolder.py`).

The EBS spectral function is then a sum of delta functions at
`(k_j, E_{K,m})` weighted by `P_{K,m}(k_j)`, over every SC band `m` and every
compatible PC k-point `k_j` — this is what the `pzunfold plot path` figure
visualizes (as a broadened heatmap and a raw scatter).

**Degeneracy caveat:** within a degenerate eigenspace (two or more SC bands
at the same energy) the per-band unfolded weight `P_{K,m}(k_j)` is
gauge-dependent — an arbitrary unitary rotation among the degenerate
eigenvectors redistributes weight between them — so only the *sum* over the
degenerate partners (equivalently, the energy×k spectral-function/intensity
map) is physically meaningful; do not read significance into how weight
splits between individual degenerate bands.

In general, evaluating Eq. (15) requires knowing, for every SC plane wave
`G`, which PC coset (`g`, `G_j`) it belongs to — a nontrivial reciprocal-space
bookkeeping problem for general `K` and general `M`. **The Γ + diagonal-M
special case collapses this bookkeeping to integer arithmetic on Miller
indices.**

## 3. The diagonal-M collapse: binning by Miller index mod M

Fix `M = diag(m1, m2, m3)`. §3–§6 also fix `K = 0` (Γ) for concreteness; §7
lifts that and shows the binning rule is `K`-independent, so only the reported
k-point *coordinates* change for finite `K`.

Every SC reciprocal lattice vector `G` has integer coordinates (Miller
indices) `(h, k, l)` in the SC reciprocal basis `B_1, B_2, B_3`:
`G = h B_1 + k B_2 + l B_3`. Because `M` is diagonal, the SC and PC
reciprocal lattices are related simply: `B_i = b_i / m_i`, equivalently
`b_i = m_i B_i` (the SC reciprocal lattice is `m_i`-times finer along
direction `i` than the PC reciprocal lattice — a real-space cell `m_i` times
*larger* gives a reciprocal cell `m_i` times *smaller*). Consequently, every
SC `G` decomposes **uniquely** as

```
G = g + G_j,     g = n_i b_i  (a PC reciprocal lattice vector, n_i integer)
                 G_j = residual, determined by (h mod m1, k mod m2, l mod m3)
```

i.e. the *quotient* `(h // m1, k // m2, l // m3)` gives the PC reciprocal
vector `g`, and the *remainder* `(h mod m1, k mod m2, l mod m3)` gives which
of the `N = m1·m2·m3` cosets (equivalently, which folding PC k-point `k_j`)
`G` belongs to. Because `K = 0`, this coset assignment is **independent of
the plane wave's magnitude or the band index** — it is a pure integer
function of `(h, k, l)`.

So PZ Eq. (15), for Γ and diagonal `M`, becomes exactly:

```
P_m(n1, n2, n3) = Σ_{G : (h mod m1, k mod m2, l mod m3) = (n1,n2,n3)} |C_m(G)|²
```

**a binning of the SC plane-wave coefficients by their Miller indices modulo
`M`.** No overlap integrals, no primitive-cell eigenvectors, no separate
primitive-cell DFT calculation are needed. This is exact (given the SC
calculation), not an approximation — the single spherical-cutoff SC
plane-wave set, residue-partitioned by `(h, k, l) mod (m1, m2, m3)`, exactly
reproduces the union of the PC plane-wave sets at each of the `N` folding PC
k-points (this is precisely the reciprocal-space content of "an integer
supercell of a primitive cell").

If the calculation is noncollinear/spinor (`npol = 2`, spin-orbit coupling
allowed), each plane wave carries two spinor components `C↑(G), C↓(G)`, and
the weight sums over both:

```
P_m(n1,n2,n3) = Σ_{G in bin} ( |C↑(G)|² + |C↓(G)|² )
```

This is the rule implemented in `pzunfold.folding.bin_of_miller` /
`pzunfold.unfolder.unfold`.

### Spin-resolved (Sz) weight — free from the same sum

For `npol = 2`, the same per-G, per-bin loop also gives the Sz-resolved
weight at essentially no extra cost:

```
P^{Sz}_m(n1,n2,n3) = Σ_{G in bin} ( |C↑(G)|² − |C↓(G)|² )
```

`Σ_j P^{Sz}_m(j) = ⟨S_z⟩` of band `m`, in units of ħ/2 up to the DFT code's
spinor storage convention. **Sz sign caveat:** the sign of `weight_sz` (and
thus `⟨Sz⟩`) depends on Quantum ESPRESSO's spinor-component storage
convention (which stored component is spin-up along +z). Confirm the sign
against a known spin–orbit splitting before asserting it in a publication;
`pzunfold` does not independently verify the convention (see the `weight_sz`
entry in `docs/schema.md` for the same caveat, stated against the on-disk
dataset). This is stored in the `weight_sz` dataset, distinct from the
generic projector axis `weight_proj` (see §5 below and `pzunfold.projectors`).

### Correctness requirement: the wavefunction must be on the full G-sphere

Eq. (15)'s sum over `g` implicitly assumes the *full* set of SC plane waves
`{G : |k+G| < G_cut}` is available (both `G` and `−G` for every nonzero `G`,
plus `G=0`). Quantum ESPRESSO's `gamma_only=.true.` scalar run stores only a
*half*-sphere (`C(−G) = C(G)*`, so only one of each `±G` pair plus `G=0` is
written) to halve memory — this half-sphere set, binned directly, silently
splits each `±G` pair across *different* bins and violates the sum rule.
`pzunfold` detects this storage convention and reconstructs the full sphere
(`C(−G) = conj(C(G))`, `G=0` counted once) before binning — see
`pzunfold.io.halfsphere` and `tests/test_halfsphere.py`. Noncollinear/SOC
(`npol=2`) runs always store the full sphere and need no reconstruction.

## 4. Canonical bin indexing

- The three residues `n1 ∈ {0..m1−1}`, `n2 ∈ {0..m2−1}`, `n3 ∈ {0..m3−1}` are
  computed with **floor-mod** (`np.mod`, always non-negative), never
  truncating (C-style) mod.
- **Flat bin index**: `b = (n1 * m2 + n2) * m3 + n3` (row-major over
  `(n1, n2, n3)`), so `b ∈ {0 .. N−1}`, `N = m1·m2·m3`. The out-of-plane
  direction typically has `m3 = 1` for a 2-D (in-plane) supercell such as a
  moiré heterobilayer, in which case this reduces to the flat 2-D form
  `b = n1 * m2 + n2` used throughout `examples/mos2_wse2_6x6/` (with
  `M = diag(6, 6, 1)`, `N = 36`).
- `bin_n1n2[b] = (n1, n2)` is stored for bookkeeping (see `docs/schema.md`);
  the out-of-plane residue `n3` is not separately stored in v1 because v1's
  worked example always has `m3 = 1` (out-of-plane is not folded), but the
  binning itself is implemented for general `m3` in `pzunfold.folding`.

## 5. Brillouin-zone centering (for plotting, not for binning)

Binning always uses the raw residues `n_i ∈ {0, ..., m_i − 1}` — this is the
partition of plane waves into cosets, and must never be re-centered. For
**physical k-space position** (used only when plotting or reporting
`kfrac_pc`/`kcart`), each raw residue `n ∈ {0, ..., m−1}` is mapped to the PC
Brillouin-zone representative closest to Γ:

```
n_centered = n            if n <= m // 2
           = n - m        otherwise
```

e.g. for `m = 6`: `{0,1,2,3,4,5} → {0,1,2,3,-2,-1}`.

- PC-fractional coordinates (in the PC reciprocal basis `b_1, b_2, b_3`):
  `(n1c/m1, n2c/m2, n3c/m3)`.
- Cartesian reciprocal-space coordinates (2π convention):
  `k = (n1c/m1) b_1 + (n2c/m2) b_2 + (n3c/m3) b_3`, equivalently
  `n1c B_1 + n2c B_2 + n3c B_3` in the SC reciprocal basis — because
  `b_i = m_i B_i`, the factors of `m_i` cancel exactly:
  `(n_ic/m_i) b_i = (n_ic/m_i)(m_i B_i) = n_ic B_i`. `pzunfold.geometry` and
  `pzunfold.folding.Folding` compute this directly from the PC reciprocal
  lattice (`pzunfold.geometry.reciprocal_lattice(primitive_cell(sc_cell, M))`)
  — no separate primitive-cell DFT run is needed to get the PC lattice
  vectors, since `a_i = A_i / m_i` is exact for diagonal `M`.

This centering is exactly `pzunfold.geometry.centered_index` and is applied
when `Folding` builds `kfrac_pc`/`kcart` (see `pzunfold/folding.py`); it never
touches the bin assignment used for the weight arrays.

## 6. High-symmetry points (hexagonal PC example)

For a hexagonal PC (as in the MoS₂/WSe₂ example, `docs/../examples/mos2_wse2_6x6/`),
the standard high-symmetry points in PC-fractional `(b1, b2)` coordinates are:

| Point | PC frac (b1, b2) |
|-------|-------------------|
| Γ     | (0, 0)            |
| M     | (1/2, 0)          |
| K     | (1/3, 1/3)        |
| K'    | (2/3, 2/3)        |

For `M = diag(6, 6, 1)` these land exactly on the folding grid at
`(n1, n2) = (0,0), (3,0), (2,2), (4,4)` respectively (flat bins `0, 18, 14, 28`
with the `b = n1*6 + n2` convention). Not every high-symmetry point lands
exactly on the folding grid for an arbitrary `M` — e.g. K generally requires
`m1, m2` divisible by 3 to fall on the grid exactly. `pzunfold.plot.build_hs_path`
and `pzunfold.folding.Folding.high_symmetry_path` both look these up directly
from the stored/derived `kfrac_pc`, and simply omit an annotation point that
does not land on the grid for the given `M`, rather than approximating it.

## 7. Finite supercell `K` (the general single-`K` case)

§3–§6 fixed `K = 0`. Nothing in the *binning* rule actually required that.

For diagonal `M` a plane wave of the SC calculation at SC k-point `K` with
Miller index `n = (h, k, l)` sits at PC-fractional momentum

```
κ_i = (K_i + n_i) / m_i
```

where `K_i` are the **SC-fractional** coordinates of `K` (its coefficients in
the SC reciprocal basis `B_1, B_2, B_3`). Two plane waves `n`, `n'` therefore
share a PC k-point iff `(K_i + n_i) − (K_i + n'_i) = n_i − n'_i` is a multiple
of `m_i`, i.e. iff

```
n_i ≡ n'_i   (mod m_i)          ← K_i CANCELS
```

**The mod-`M` binning rule is K-independent.** `bin_of_miller`, `n_bins`,
`Folding.bins_of` and the whole weight loop in `pzunfold/unfolder.py` are
unchanged and unchanged*able* by `K`. What moves is only the *coset
representative* — the PC k-point coordinate reported for each bin:

```
K = 0 :   κ = n_c / diag(M)                 (§5)
K ≠ 0 :   κ = (K_frac + n_c) / diag(M)      wrapped into (−0.5, +0.5]
```

so the folding point set is the same `N = det(M)` bins on a grid **offset** by
`K_frac/diag(M)`. Note the units carefully: the offset added to the §5
representative is `K_frac/diag(M)` (i.e. `K_i/m_i`), **not** `K_frac` — writing
the shift as `K_frac + n_c/diag(M)` is only correct if `K_frac` has already
been converted to PC-fractional units.

**Wrapping convention.** `pzunfold.folding.wrap_centered` canonicalises the
completed quotient into the half-open window `(−0.5, +0.5]`, ties going
*positive*, so `−0.5`, `+0.5`, `+1.5` and `−1.5` all map to `+0.5`. This agrees
with `centered_index` (§5), whose `n <= m // 2` test sends `m = 6, n = 3` to
`+3`. It is implemented as `frac − ceil(frac − 0.5)`, deliberately *not* as
`frac − round(frac)`: numpy's `round` is ties-to-even, which sends `0.5 → +0.5`
but `1.5 → −0.5`, so the boundary representative would alternate with the
integer part.

**`K_frac` is not reduced mod 1**, and `centered_index` is not modified. With
`K_i = q + f` (integer `q`) and `n_i = m_i p + r`, `κ_i = p + (q + r + f)/m_i`:
dropping `q` without cyclically shifting `r → (r + q) mod m_i` would relabel
every bin by `q` grid steps. The stored `K_frac` attribute is the unreduced
SC-fractional value, and `xk`, `MillerIndices` and `ik` are treated as one
coupled record read from a single wavefunction.

**Units of the k-point as stored by QE.** The wfc HDF5 `xk` attribute is
absolute Cartesian reciprocal space in **1/Bohr** with the 2π convention — it is
*not* in tpiba units and must not be multiplied by `2π/alat`. The XML
`<k_point>` *is* in tpiba, and `xk = xml_k_point × 2π/alat`. Hence

```
K_frac = solve(B.T, xk)      equivalently   (A_sc @ xk) / (2π)
```

`pzunfold.io.qe` reads its reciprocal basis `B` from the `bg1/bg2/bg3`
attributes of the same `MillerIndices` dataset the Miller indices come from, so
`K_frac` and the indices provably share one basis, and cross-checks it against
`2π·inv(A_xml)ᵀ` with `allclose` (they are the same basis via different code
paths and are not bit-identical).

**What the reader refuses, and why each refusal is not optional.** Every one of
these failure modes produces output whose weights sum to 1, so the sum rule
cannot be the thing that catches them:

- **A partial `bg1`/`bg2`/`bg3` set.** All three or none. A partial set means the
  file is corrupt or came from an unknown writer; treating it as "absent" would
  quietly substitute a different reciprocal basis on the strength of a file
  already known to be malformed.
- **No `bg` attributes at finite `K`.** The XML-cell fallback is permitted **only
  at exactly-zero `xk`**, as legacy compatibility for pre-`bg` files (there,
  `K_frac` is the literal `+0.0` triple whichever basis is used, so no k-point
  label can be corrupted). At finite `K`, `K_frac = solve(Bᵀ, xk)` is meaningful
  only if `B` is the basis the stored Miller indices are actually expressed in;
  taking it from the XML instead *assumes* the very equality this read exists to
  establish.
- **`gamma_only` half-sphere storage with `xk ≠ 0`.** Reconstruction uses
  `C(−G) = C(G)*`, which follows from the wavefunction being real and therefore
  holds only at `K = 0`. Elsewhere it would invent half the coefficients — and
  the invented half is a complete partition of plane waves, so the sum rule would
  still pass. Exact `==` on `xk`, because the identity is exact or it is wrong.
- **A non-integral `ik`.** Validated with `operator.index`, not `int()`: `int()`
  truncates (`1.9 → 1`), parses strings (`"2" → 2`) and accepts `bool`
  (`True → 1`). Each silently selects a *different* k-point, and nothing
  downstream notices, because the filename, the HDF5 `ik` attribute and the XML
  row would all agree with each other on the wrong index.

**Γ stays bit-for-bit.** `K_frac == 0` (exact `==`, never `allclose`) selects a
frozen branch that runs the original `n_c/diag(M)` expression with no added
`+0.0` and no re-wrap.

The floating-point hazard this protects against is specifically about **which
quantity is wrapped**, measured exhaustively over all 528 `(m, n)` pairs with
`m ≤ 32`:

| candidate expression | vs. shipped `centered_index(n,m)/m` |
|---|---|
| `wrap_centered(n/m)` — the **raw** residue | differs in the last bit in **141 of 528** |
| `wrap_centered(centered_index(n,m)/m)` — the **already-centered** value | differs in **0 of 528** |

So it is wrapping the *raw* residue that is unsafe — including `m = 5, n = 4`,
i.e. production BP with `M = diag(5,1,1)`, where the two are
`-0x1.999999999999ap-3` and `-0x1.9999999999998p-3` and the registered files
store the former. Re-wrapping the already-centered value is bitwise identical in
every measured case, and `centered_index` is left untouched for this reason. Both
figures are pinned by
`tests/test_folding_finite_k.py::test_why_centered_index_must_not_be_replaced_by_wrapping_raw_residues`.

**Honest scope of the frozen Γ branch.** Because re-wrapping the already-centered
value is bitwise identical, the exact-zero branch is **belt-and-braces, not
strictly necessary**: forcing the finite-K expression `wrap_centered((K + n_c)/M)`
through `K = 0` passes the entire test suite *and* reproduces every registered
sha256 in the 30-file gate (verified by deliberate mutation). The branch is kept
anyway, for one reason worth stating plainly: it **decouples 30 registered
digests from the future of `wrap_centered`**. Without it, any later change to the
canonicalisation — a different tie rule, a `floor`-based rewrite, a vectorisation
that reassociates the arithmetic — would silently invalidate every recorded Γ
artifact. With it, `wrap_centered` can evolve and the Γ artifacts cannot move.
That is a maintenance guarantee, not a numerical necessity, and it should not be
described as one.

## 8. What this method does *not* do (see `docs/roadmap.md`)

- It does not recompute the primitive cell. The PC "reference" band structure
  in `examples/mos2_wse2_6x6/` is an independent, optional sanity check
  (§ "trivial-case" test), not a required input to unfolding.
- It does not handle non-diagonal `M` or non-QE wavefunction storage. These are
  structurally reserved seams in the code (the `WavefunctionReader` protocol)
  but are not implemented; see `docs/roadmap.md`.
- It unfolds **one** supercell `K` per output file (`--ik` selects which). A
  genuine SC k-mesh is the union of one such offset grid per `K`; combining them
  is not implemented.
