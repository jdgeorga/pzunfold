# PC-Overlay Bandstructure Plot — Implementation Plan

> **For agentic workers:** implement this plan task-by-task — test-first, one reviewable commit per task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a PC-reference band overlay to `pzunfold`: `pzunfold pc-connect` untangles primitive-cell bands through crossings via eigenvector overlaps, and `pzunfold plot --kind overlay` draws unfolded states as horizontal layer-colored bars with the connected PC bands threading through them.

**Architecture:** Two steps. `pc_connect.py` (new; numpy/h5py + lazy scipy) reads a PC bands calc's wfc files, tracks bands with adjacent-k periodic-part overlaps + Hungarian/greedy assignment, and writes a small connected-bands HDF5. `plot.py` gains an `overlay` renderer that consumes that file + an unfold-weights file, reusing the existing schema-only `build_hs_path`. A one-off conversion produces two small committed n=0 fixtures so the example + smoke test run offline.

**Tech Stack:** Python ≥3.9, numpy, h5py (core); scipy (optional `[connect]` extra, greedy numpy fallback); matplotlib (`[plot]`, only in `plot.py`); pytest.

## Global Constraints

- Package `pzunfold`, `src/` layout; run everything as `env -u PYTHONPATH PYTHONNOUSERSITE=1 .venv/bin/python ...` (a stray `PYTHONPATH` otherwise injects broken `.pth` startup noise → non-pristine output).
- `HARTREE_EV = 27.211386245988` — import from `pzunfold.constants`, never re-hardcode.
- Core import hygiene: `pc_connect.py` imports numpy + h5py only at module scope; **scipy is imported lazily inside the assignment function**; NO matplotlib/mpi4py at module scope. `matplotlib` stays imported ONLY in `plot.py`. `import pzunfold` must not pull in matplotlib/mpi4py (existing `tests/test_import_hygiene.py` must still pass).
- Layer fraction convention: `f = weight_proj[..., 0] / weight` in [0,1]; `f=1` → red (`proj_labels[0]`), `f=0` → blue (`proj_labels[1]`); midpoint deep purple. Overlay layer coloring requires **exactly 2** projectors — clear `SystemExit` otherwise.
- Connected-bands HDF5: `schema_version="1.0"`, `kind="pc_connected"`; datasets `kdist (n_k,)`, `energy_eV (n_k,n_bnd)`, `orig_idx (n_k,n_bnd)`; attrs `pzunfold_version, pc_vbm_eV, n_k, n_bnd, n_swaps_total, max_jump_before_eV, max_jump_after_eV, pc_prefix`.
- No site-locked paths (`/pscratch`, `-A m2651`, `$HOME/fonts`, `.local_pkgs`) in any committed file.
- Source of ported code (available on this machine during the build): `SRC=/pscratch/sd/j/jdgeorga/xct_xct/cdft_fr_6x6_density_80Ry/unfolding_gamma`; old production data for the fixture conversion: `PROD=$SRC/production` (`pc_bands_connected.npz`, `unfold_weights_6x6_layer.h5`).
- Commit with the repo-local git identity; do NOT `git config`, branch, or push. Do NOT touch `docs/design/` or `.superpowers/`.
- Every task ends green and committed. `scipy` IS installed in `.venv` (controller pre-installed it), so the untangling test exercises the real Hungarian path; a fallback test forces the greedy path.

### Interface summary (names later tasks rely on)

```
pc_connect.py   HARTREE_EV (imported)
                load_pc_bands_xml(xml)->(kdist,eig_eV,pc_vbm_eV,n_k,nbnd)
                load_wfc(path)->(evc,miller_dict,nbnd)
                overlap_matrix(evcA,dictA,evcB,dictB)->(O,n_common)
                greedy_assignment(O)->perm
                track_bands(wfc_files)->(orig_idx(n_k,nbnd), stats: dict
                    {n_swaps_total,max_jump_before_eV,max_jump_after_eV})   # eig read inside
                    -- NOTE track_bands takes wfc_files AND eig_eV; see signature below
                write_connected_h5(path, kdist, energy_eV, orig_idx, pc_vbm_eV, stats, pc_prefix)->None
                read_connected_h5(path)->dict{kdist,energy_eV,orig_idx,attrs}
                run_pc_connect(args)->int
plot.py         _overlay_cmap()->LinearSegmentedColormap
                plot_overlay(h5data, connected, path, e_vbm_eV, emin, emax,
                             wthr, ematch, tick_hw, outpath, dpi)->outpath
                (run_plot overlay branch calls it)
cli.py          _add_pc_connect(sub); pc-connect dispatch -> pc_connect.run_pc_connect
                _add_plot gains --connected/--wthr/--ematch/--tick-halfwidth
```

---

### Task 1: `pc_connect.py` — PC band untangling core + connected-file I/O

**Files:**
- Create: `src/pzunfold/pc_connect.py`
- Modify: `pyproject.toml` (add `[connect]` extra + scipy to `[dev]`)
- Test: `tests/test_pc_connect.py`

**Interfaces:**
- Consumes: `pzunfold.constants.HARTREE_EV`.
- Produces: the `pc_connect.py` functions in the Interface summary. Exact signatures:
  - `track_bands(wfc_files, eig_eV) -> (orig_idx, stats)` where `eig_eV (n_k,nbnd)` is the raw index-order eigenvalue array (so tests can pass a synthetic one); `stats` is a dict with `n_swaps_total`, `max_jump_before_eV`, `max_jump_after_eV`.
  - `run_pc_connect(args)` reads `args.pc_prefix`, `args.n_wfc`, `args.output`.

- [ ] **Step 1: Write the failing test** — synthetic 2-band crossing (no scipy needed; also forces greedy)

`tests/test_pc_connect.py`:
```python
import os
import numpy as np
import h5py
import pytest
from pzunfold import pc_connect as pcc


def _write_fake_pc_save(save_dir, cA, cB, miller, eigs_sorted, kpts):
    """Write fake wfc{1..n_k}.hdf5 + data-file-schema.xml for a 2-band PC calc.

    At each k the wfc stores eigenvectors in ASCENDING-energy (pw.x) order, so
    evc[0] is the eigenvector of the lower eigenvalue at that k. eigs_sorted is
    (n_k, 2) already ascending; `order[k]` says which physical band (A=0,B=1)
    is lower at k.
    """
    os.makedirs(save_dir, exist_ok=True)
    npol, igwx = 1, miller.shape[0]
    n_k = eigs_sorted.shape[0]
    vecs = {0: cA, 1: cB}
    # which physical band is lower at each k (from the pre-sorted design)
    for k in range(n_k):
        # caller passes eigs_sorted already ascending; we also need the vector
        # order: evc row i holds the eigenvector of eigs_sorted[k, i].
        lower_is_A = _LOWER_IS_A[k]
        rows = [vecs[0], vecs[1]] if lower_is_A else [vecs[1], vecs[0]]
        evc = np.zeros((2, npol, igwx), dtype=np.complex128)
        for i, v in enumerate(rows):
            evc[i, 0, :] = v
        evc_f = evc.reshape(2, npol * igwx).view(np.float64)
        with h5py.File(os.path.join(save_dir, f"wfc{k+1}.hdf5"), "w") as f:
            f.create_dataset("evc", data=evc_f)
            f.create_dataset("MillerIndices", data=miller.astype(np.int32))
            f.attrs["npol"] = npol; f.attrs["igwx"] = igwx; f.attrs["nbnd"] = 2
    ks = "\n".join(
        f'<ks_energies><k_point>{kpts[k,0]} {kpts[k,1]} {kpts[k,2]}</k_point>'
        f'<eigenvalues>{eigs_sorted[k,0]/pcc.HARTREE_EV} {eigs_sorted[k,1]/pcc.HARTREE_EV}</eigenvalues>'
        f'</ks_energies>' for k in range(n_k))
    xml = (f'<?xml version="1.0"?><q><output><band_structure>{ks}'
           f'<highestOccupiedLevel>{0.0/pcc.HARTREE_EV}</highestOccupiedLevel>'
           f'</band_structure></output></q>')
    with open(os.path.join(save_dir, "data-file-schema.xml"), "w") as f:
        f.write(xml)


# physical bands: EA rising, EB falling, cross at k~1.8 (between grid pts 1 and 2)
_KGRID = np.arange(5)
_EA = -1.0 + 0.5 * _KGRID          # [-1,-0.5, 0, 0.5, 1]  strictly increasing
_EB = 0.8 - 0.5 * _KGRID           # [0.8,0.3,-0.2,-0.7,-1.2] strictly decreasing
_LOWER_IS_A = _EA < _EB            # [T,T,F,F,F]
_EIGS_SORTED = np.sort(np.stack([_EA, _EB], axis=1), axis=1)   # ascending per k
_KPTS = np.stack([_KGRID * 0.1, np.zeros(5), np.zeros(5)], axis=1)
# two orthonormal single-plane-wave-ish characters over 4 G's
_CA = np.array([1, 0, 1, 0], dtype=np.complex128) / np.sqrt(2)
_CB = np.array([0, 1, 0, 1], dtype=np.complex128) / np.sqrt(2)
_MILLER = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]])


def test_track_bands_untangles_crossing(tmp_path):
    save = tmp_path / "pc.save"
    _write_fake_pc_save(str(save), _CA, _CB, _MILLER, _EIGS_SORTED, _KPTS)
    wfc_files = [str(save / f"wfc{k+1}.hdf5") for k in range(5)]
    orig_idx, stats = pcc.track_bands(wfc_files, _EIGS_SORTED)

    # smooth band 0 starts on the lower band at k=0 (A) and, after the crossing,
    # A is the UPPER (index-1) state -> a swap must have been applied.
    assert orig_idx[0, 0] == 0
    assert orig_idx[-1, 0] == 1, "expected a character swap after the crossing"
    assert stats["n_swaps_total"] >= 1

    E_smooth = np.take_along_axis(_EIGS_SORTED, orig_idx, axis=1)
    # recovered the straight physical bands EA (increasing) and EB (decreasing)
    assert np.all(np.diff(E_smooth[:, 0]) > 0), E_smooth[:, 0]
    assert np.all(np.diff(E_smooth[:, 1]) < 0), E_smooth[:, 1]
    # raw index-order lower band is NON-monotonic (the tangle we fixed)
    raw_lower = _EIGS_SORTED[:, 0]
    assert not (np.all(np.diff(raw_lower) > 0) or np.all(np.diff(raw_lower) < 0))


def test_track_bands_greedy_matches_hungarian(tmp_path, monkeypatch):
    save = tmp_path / "pc.save"
    _write_fake_pc_save(str(save), _CA, _CB, _MILLER, _EIGS_SORTED, _KPTS)
    wfc_files = [str(save / f"wfc{k+1}.hdf5") for k in range(5)]
    monkeypatch.setattr(pcc, "_have_scipy", lambda: False)   # force greedy fallback
    orig_idx, _ = pcc.track_bands(wfc_files, _EIGS_SORTED)
    assert orig_idx[-1, 0] == 1


def test_connected_h5_roundtrip(tmp_path):
    kdist = np.linspace(0, 1, 5)
    energy = np.take_along_axis(_EIGS_SORTED, np.zeros((5, 2), int), axis=1)
    orig_idx = np.zeros((5, 2), int)
    out = tmp_path / "c.h5"
    pcc.write_connected_h5(str(out), kdist, energy, orig_idx, pc_vbm_eV=0.0,
                           stats={"n_swaps_total": 0, "max_jump_before_eV": 0.5,
                                  "max_jump_after_eV": 0.5}, pc_prefix="x")
    d = pcc.read_connected_h5(str(out))
    assert d["attrs"]["kind"] == "pc_connected"
    assert d["attrs"]["schema_version"] == "1.0"
    assert np.allclose(d["kdist"], kdist)
    assert np.allclose(d["energy_eV"], energy)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `env -u PYTHONPATH PYTHONNOUSERSITE=1 .venv/bin/python -m pytest tests/test_pc_connect.py -v`
Expected: FAIL, `ModuleNotFoundError: No module named 'pzunfold.pc_connect'`.

- [ ] **Step 3: Write `src/pzunfold/pc_connect.py`**

Port `load_pc_bands_xml`, `load_wfc`, `overlap_matrix`, `greedy_assignment` VERBATIM from
`$SRC/scripts/plot_ebs_pc_overlay_connected.py` (lines ~60-153), with two edits: (a) replace the
module-level `HARTREE_EV = ...` with `from .constants import HARTREE_EV`; (b) remove the top-level
`from scipy.optimize import linear_sum_assignment` / `HAVE_SCIPY` block. Then add the following NEW
code (scipy lazy; track_bands takes eig_eV; connected-file writer/reader; run_pc_connect):

```python
def _have_scipy():
    try:
        import scipy.optimize  # noqa: F401
        return True
    except ImportError:
        return False


def track_bands(wfc_files, eig_eV):
    """Chain adjacent-k assignments across all k. Returns (orig_idx, stats).

    orig_idx[k, b] = raw band index at k that belongs to smooth band b
    (orig_idx[0] = arange(nbnd)). eig_eV (n_k, nbnd) is the raw index-order
    eigenvalue array (passed in so this is testable without the XML)."""
    n_k = len(wfc_files)
    prev_evc, prev_dict, nbnd = load_wfc(wfc_files[0])
    orig_idx = np.zeros((n_k, nbnd), dtype=int)
    orig_idx[0] = np.arange(nbnd)
    use_scipy = _have_scipy()
    if use_scipy:
        from scipy.optimize import linear_sum_assignment
    n_swaps_total = 0
    for k in range(1, n_k):
        cur_evc, cur_dict, _ = load_wfc(wfc_files[k])
        O, _ = overlap_matrix(prev_evc, prev_dict, cur_evc, cur_dict)
        if use_scipy:
            row, col = linear_sum_assignment(-O)
            perm = np.empty(nbnd, dtype=int); perm[row] = col
        else:
            perm = greedy_assignment(O)
        n_swaps_total += int(np.sum(perm != np.arange(nbnd)))
        orig_idx[k] = perm[orig_idx[k - 1]]
        prev_evc, prev_dict = cur_evc, cur_dict
    E_smooth = np.take_along_axis(eig_eV, orig_idx, axis=1)
    stats = {
        "n_swaps_total": n_swaps_total,
        "max_jump_before_eV": float(np.abs(np.diff(eig_eV, axis=0)).max()),
        "max_jump_after_eV": float(np.abs(np.diff(E_smooth, axis=0)).max()),
    }
    return orig_idx, stats


SCHEMA_VERSION = "1.0"


def write_connected_h5(path, kdist, energy_eV, orig_idx, pc_vbm_eV, stats, pc_prefix):
    import os
    from . import __version__
    d = os.path.dirname(os.path.abspath(path))
    if d:
        os.makedirs(d, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.create_dataset("kdist", data=np.asarray(kdist, dtype=float))
        f.create_dataset("energy_eV", data=np.asarray(energy_eV, dtype=float))
        f.create_dataset("orig_idx", data=np.asarray(orig_idx, dtype=int))
        a = f.attrs
        a["schema_version"] = SCHEMA_VERSION
        a["kind"] = "pc_connected"
        a["pzunfold_version"] = __version__
        a["pc_vbm_eV"] = float(pc_vbm_eV)
        a["n_k"] = int(energy_eV.shape[0])
        a["n_bnd"] = int(energy_eV.shape[1])
        a["n_swaps_total"] = int(stats["n_swaps_total"])
        a["max_jump_before_eV"] = float(stats["max_jump_before_eV"])
        a["max_jump_after_eV"] = float(stats["max_jump_after_eV"])
        a["pc_prefix"] = str(pc_prefix)


def read_connected_h5(path):
    with h5py.File(path, "r") as f:
        out = {k: f[k][()] for k in ("kdist", "energy_eV", "orig_idx")}
        out["attrs"] = {k: (v.decode() if isinstance(v, bytes) else v)
                        for k, v in f.attrs.items()}
    return out


def run_pc_connect(args):
    import os
    xml = f"{args.pc_prefix}.save/data-file-schema.xml"
    kdist, eig_eV, pc_vbm, n_k, nbnd = load_pc_bands_xml(xml)
    n_wfc = args.n_wfc if getattr(args, "n_wfc", None) else n_k
    wfc_files = [f"{args.pc_prefix}.save/wfc{i}.hdf5" for i in range(1, n_wfc + 1)]
    for p in wfc_files:
        if not os.path.exists(p):
            raise SystemExit(f"missing PC wfc file: {p}")
    if len(wfc_files) != n_k:
        raise SystemExit(f"n_wfc={len(wfc_files)} != n_k from xml ({n_k})")
    orig_idx, stats = track_bands(wfc_files, eig_eV)
    E_smooth = np.take_along_axis(eig_eV, orig_idx, axis=1)
    write_connected_h5(args.output, kdist, E_smooth, orig_idx, pc_vbm, stats, args.pc_prefix)
    print(f"pc-connect: n_k={n_k} nbnd={nbnd} swaps={stats['n_swaps_total']} "
          f"adjacent|dE| max before={stats['max_jump_before_eV']*1e3:.1f} meV "
          f"after={stats['max_jump_after_eV']*1e3:.1f} meV -> {args.output}")
    return 0
```

Module top imports: `import numpy as np`, `import h5py`, `import xml.etree.ElementTree as ET`, `from .constants import HARTREE_EV`. (No scipy at module scope.)

- [ ] **Step 4: Add the `[connect]` extra to `pyproject.toml`**

Under `[project.optional-dependencies]` add `connect = ["scipy>=1.7"]` and append `"scipy>=1.7"` to the existing `dev = [...]` list.

- [ ] **Step 5: Run tests to verify they pass**

Run: `env -u PYTHONPATH PYTHONNOUSERSITE=1 .venv/bin/python -m pytest tests/test_pc_connect.py -v`
Expected: 3 passed (Hungarian path if scipy present; greedy forced in one test).

- [ ] **Step 6: Confirm import hygiene unaffected + commit**

Run: `env -u PYTHONPATH PYTHONNOUSERSITE=1 .venv/bin/python -m pytest tests/test_import_hygiene.py -q` → passes.
```bash
git add src/pzunfold/pc_connect.py tests/test_pc_connect.py pyproject.toml
git commit -m "feat: pc_connect — PC band untangling via eigenvector overlaps + connected-bands HDF5"
```

---

### Task 2: `pzunfold pc-connect` CLI subcommand

**Files:**
- Modify: `src/pzunfold/cli.py`
- Test: `tests/test_cli_pc_connect.py`

**Interfaces:**
- Consumes: `pc_connect.run_pc_connect`, and the Task-1 test's `_write_fake_pc_save` pattern (re-inlined here).
- Produces: `pc-connect` subcommand (`--pc-prefix` required, `--n-wfc` int default None, `-o/--output` required).

- [ ] **Step 1: Write the failing test**

`tests/test_cli_pc_connect.py`:
```python
import os
import numpy as np
import h5py
from pzunfold.cli import main
from pzunfold import pc_connect as pcc

# reuse the synthetic-PC builder from the unit test module
from test_pc_connect import (_write_fake_pc_save, _CA, _CB, _MILLER,
                             _EIGS_SORTED, _KPTS)


def test_cli_pc_connect_end_to_end(tmp_path):
    save = tmp_path / "pc.save"
    _write_fake_pc_save(str(save), _CA, _CB, _MILLER, _EIGS_SORTED, _KPTS)
    prefix = str(save)[:-5]           # strip ".save"
    out = tmp_path / "connected.h5"
    rc = main(["pc-connect", "--pc-prefix", prefix, "-o", str(out)])
    assert rc == 0 and out.exists()
    d = pcc.read_connected_h5(str(out))
    assert d["attrs"]["kind"] == "pc_connected" and d["energy_eV"].shape == (5, 2)
```
(For the cross-module import to work, `tests/` is already a package with `tests/__init__.py`; pytest's rootdir puts `tests/` on `sys.path`. If the import fails under the runner, add `conftest.py` adding the tests dir to sys.path — but do not duplicate the builder.)

- [ ] **Step 2: Run test to verify it fails**

Run: `env -u PYTHONPATH PYTHONNOUSERSITE=1 .venv/bin/python -m pytest tests/test_cli_pc_connect.py -v`
Expected: FAIL — `pc-connect` is not a valid subcommand (argparse error / SystemExit 2).

- [ ] **Step 3: Add the subcommand to `cli.py`**

Add:
```python
def _add_pc_connect(sub):
    p = sub.add_parser("pc-connect",
                       help="untangle PC reference bands via eigenvector overlaps")
    p.add_argument("--pc-prefix", required=True, dest="pc_prefix",
                   help="PC bands-calc save prefix WITHOUT .save")
    p.add_argument("--n-wfc", type=int, default=None, dest="n_wfc",
                   help="number of wfc files (default: inferred from the XML)")
    p.add_argument("-o", "--output", required=True, help="connected-bands HDF5 output")
```
Call `_add_pc_connect(sub)` in `main` (after `_add_plot(sub)`), and add the dispatch branch before the final `return 1`:
```python
    if args.cmd == "pc-connect":
        from .pc_connect import run_pc_connect
        return run_pc_connect(args)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `env -u PYTHONPATH PYTHONNOUSERSITE=1 .venv/bin/python -m pytest tests/test_cli_pc_connect.py -v`
Expected: 1 passed.

- [ ] **Step 5: Commit**

```bash
git add src/pzunfold/cli.py tests/test_cli_pc_connect.py
git commit -m "feat: pzunfold pc-connect CLI subcommand"
```

---

### Task 3: Example fixtures (convert n=0 data) + `.gitignore` allowlist

**Files:**
- Modify: `.gitignore`
- Create (committed data): `examples/mos2_wse2_6x6/overlay/connected_n0.h5`, `examples/mos2_wse2_6x6/overlay/weights_n0_window.h5`
- Test: `tests/test_overlay_fixtures.py`

**Interfaces:**
- Consumes: `pc_connect.read_connected_h5`, `writer.read_h5`, `writer.write_h5`, `unfolder.UnfoldResult`, `folding.Folding`.
- Produces: two committed fixtures used by Task 4's smoke test.

- [ ] **Step 1: Fix `.gitignore` so example `*.h5` fixtures are trackable**

Append under the "Explicit allowlist" block (after `!examples/**/*.dat.gnu`):
```
!examples/**/*.h5
```
Verify after creating the files (Step 3): `git check-ignore -v examples/mos2_wse2_6x6/overlay/connected_n0.h5` must report the file as NOT ignored (a printed `!`-pattern line, or empty). If git still ignores it because a parent dir is excluded, also add `!examples/mos2_wse2_6x6/overlay/` before the file globs.

- [ ] **Step 2: Write the conversion script (run once; NOT committed) → produces the two fixtures**

Write to the scratch dir and run it (do not commit the script). It converts the old-format production artifacts into pzunfold fixtures:
```python
# convert_overlay_fixtures.py  (run from the pzunfold repo root)
import numpy as np, h5py, os
from pzunfold.folding import Folding
from pzunfold.unfolder import UnfoldResult
from pzunfold.writer import write_h5
from pzunfold import pc_connect as pcc

SRC = "/pscratch/sd/j/jdgeorga/xct_xct/cdft_fr_6x6_density_80Ry/unfolding_gamma"
OUT = "examples/mos2_wse2_6x6/overlay"; os.makedirs(OUT, exist_ok=True)
A_N0 = np.array([[36.9039484,0,0],[-18.43354066,31.92782899,0],[0,0,56.69178374]])
M = np.diag([6,6,1])

# (a) connected bands: npz -> connected_n0.h5
d = np.load(f"{SRC}/production/pc_bands_connected.npz")
pcc.write_connected_h5(
    f"{OUT}/connected_n0.h5", d["kdist"], d["energy_eV"], d["orig_idx"].astype(int),
    float(d["pc_vbm_eV"]),
    {"n_swaps_total": int(d["n_swaps_total"]),
     "max_jump_before_eV": float(d["max_jump_before_eV"]),
     "max_jump_after_eV": float(d["max_jump_after_eV"])},
    pc_prefix="MoS2-WSe2-pc")

# (b) band-windowed layer weights: old weight_layer -> weight_proj, add geometry+attrs
with h5py.File(f"{SRC}/production/unfold_weights_6x6_layer.h5", "r") as f:
    w = f["weight"][()]; wl = f["weight_layer"][()]
    wsz = f["weight_sz"][()] if "weight_sz" in f else None
    e = f["energy"][()]; e_vbm = float(f.attrs["e_vbm_eV"])
    vbm_index = int(f.attrs["vbm_index"]) if "vbm_index" in f.attrs else 2375
sel = np.where((e - e_vbm >= -3.2) & (e - e_vbm <= 3.2))[0]   # plot window
fold = Folding(A_N0, M)
res = UnfoldResult(
    weight=w[sel], weight_sz=(wsz[sel] if wsz is not None else None),
    weight_proj=wl[sel], proj_labels=("MoS2", "WSe2"), energy=e[sel],
    folding=fold, meta=type("M", (), {"npol": 2, "igwx": 0, "alat": float(np.linalg.norm(A_N0[0]))})(),
    vbm_index=0, e_vbm_eV=e_vbm, band_start=0, band_end=len(sel))
write_h5(res, f"{OUT}/weights_n0_window.h5")
print("wrote fixtures:", os.path.getsize(f"{OUT}/connected_n0.h5"),
      os.path.getsize(f"{OUT}/weights_n0_window.h5"), "bytes")
```
Run it: `env -u PYTHONPATH PYTHONNOUSERSITE=1 .venv/bin/python /tmp/.../convert_overlay_fixtures.py`.
Confirm both files are well under ~1 MB (band-windowing to ±3.2 eV drops from 2450 to a few hundred bands). If `weights_n0_window.h5` is still large, tighten the window or store only `weight`/`weight_proj`/`energy` (the overlay uses only those + geometry).

- [ ] **Step 3: Write the fixture-sanity test**

`tests/test_overlay_fixtures.py`:
```python
import os
import numpy as np
from pzunfold.writer import read_h5
from pzunfold import pc_connect as pcc

BASE = os.path.join(os.path.dirname(__file__), "..", "examples", "mos2_wse2_6x6", "overlay")


def test_connected_fixture_loads():
    d = pcc.read_connected_h5(os.path.join(BASE, "connected_n0.h5"))
    assert d["attrs"]["kind"] == "pc_connected"
    assert d["energy_eV"].shape[0] == d["kdist"].shape[0]


def test_weights_fixture_schema():
    d = read_h5(os.path.join(BASE, "weights_n0_window.h5"))
    assert "weight_proj" in d and d["proj_labels"][0] == "MoS2"
    assert np.allclose(d["weight"].sum(axis=1), 1.0, atol=1e-6)   # sum rule survived windowing
    assert d["weight_proj"].shape[2] == 2
```

- [ ] **Step 4: Run tests + verify tracked**

Run: `env -u PYTHONPATH PYTHONNOUSERSITE=1 .venv/bin/python -m pytest tests/test_overlay_fixtures.py -v` → 2 passed.
Run: `git check-ignore -v examples/mos2_wse2_6x6/overlay/*.h5` (confirm not ignored) and `git add -n examples/mos2_wse2_6x6/overlay/` (confirm both stage).

- [ ] **Step 5: Commit**

```bash
git add .gitignore examples/mos2_wse2_6x6/overlay/connected_n0.h5 \
        examples/mos2_wse2_6x6/overlay/weights_n0_window.h5 tests/test_overlay_fixtures.py
git commit -m "test: committed n=0 overlay fixtures (connected bands + windowed layer weights)"
```

---

### Task 4: `plot --kind overlay` renderer + CLI args + smoke test

**Files:**
- Modify: `src/pzunfold/plot.py` (add `_overlay_cmap`, `plot_overlay`, wire overlay branch)
- Modify: `src/pzunfold/cli.py` (`_add_plot` gains overlay args)
- Test: `tests/test_plot_overlay_smoke.py`

**Interfaces:**
- Consumes: `plot.build_hs_path`, `plot.infer_tag`, `writer.read_h5`, `pc_connect.read_connected_h5`, the Task-3 fixtures.
- Produces: `plot_overlay(...)`; `run_plot` handles `kind=="overlay"`.

- [ ] **Step 1: Write the failing smoke test**

`tests/test_plot_overlay_smoke.py`:
```python
import os
import pytest
pytest.importorskip("matplotlib")
from pzunfold.plot import run_plot

BASE = os.path.join(os.path.dirname(__file__), "..", "examples", "mos2_wse2_6x6", "overlay")


class _Args:
    def __init__(self, inp, connected, outdir):
        self.input = inp; self.connected = connected; self.kind = "overlay"
        self.outdir = outdir; self.emin = None; self.emax = None
        self.wthr = 0.2; self.ematch = 0.05; self.tick_halfwidth = None


def test_overlay_smoke(tmp_path):
    os.environ["MPLBACKEND"] = "Agg"
    a = _Args(os.path.join(BASE, "weights_n0_window.h5"),
              os.path.join(BASE, "connected_n0.h5"), str(tmp_path))
    rc = run_plot(a)
    assert rc == 0
    assert any(f.startswith("ebs_overlay") and f.endswith(".png")
               for f in os.listdir(tmp_path))


def test_overlay_requires_connected(tmp_path):
    a = _Args(os.path.join(BASE, "weights_n0_window.h5"), None, str(tmp_path))
    with pytest.raises(SystemExit):
        run_plot(a)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `env -u PYTHONPATH PYTHONNOUSERSITE=1 MPLBACKEND=Agg .venv/bin/python -m pytest tests/test_plot_overlay_smoke.py -v`
Expected: FAIL — the overlay branch still raises the v1 stub `SystemExit`, and `run_plot` doesn't read `args.connected`.

- [ ] **Step 3: Add `_overlay_cmap` + `plot_overlay` to `plot.py`**

Add near the other colormap helpers:
```python
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

# soft WSe2(blue, f=0) -> deep purple (0.5) -> MoS2(red, f=1)
_OVERLAY_CMAP = LinearSegmentedColormap.from_list(
    "pz_layer", [(0.0, (0.26, 0.45, 0.78)), (0.5, (0.33, 0.10, 0.45)),
                 (1.0, (0.84, 0.30, 0.31))])


def _f_to_rgb(f):
    f = np.clip(np.asarray(f, dtype=float), 0.0, 1.0)
    return np.asarray(_OVERLAY_CMAP(f))[..., :3]


def plot_overlay(h5data, connected, path, e_vbm_eV, emin, emax,
                 wthr, ematch, tick_hw, outpath, dpi):
    """Connected PC bands (layer-colored, borrowed+interpolated from SC) +
    unfolded SC states as horizontal layer-colored bars."""
    eps = 1e-12
    weight = h5data["weight"]; wp = h5data["weight_proj"]
    proj_labels = h5data["proj_labels"]
    Esc = h5data["energy"] - e_vbm_eV
    xk = path["xpath"]; idx = path["idx"]; ticks = path["labels"]

    # connected PC bands, VBM-aligned, PC kdist rescaled onto the SC path length
    kd = np.asarray(connected["kdist"], dtype=float)
    Epc = np.asarray(connected["energy_eV"], dtype=float) - float(connected["attrs"]["pc_vbm_eV"])
    x_lo, x_hi = float(xk.min()), float(xk.max())
    kd_scaled = x_lo + (kd - kd.min()) * (x_hi - x_lo) / (kd.max() - kd.min())
    nk, nb = Epc.shape

    # borrow SC layer fraction at each folding point, per connected band
    kf_idx = np.array([int(np.argmin(np.abs(kd_scaled - x))) for x in xk])
    f_node = np.full((nb, len(xk)), np.nan)
    for i, col in enumerate(idx):
        sc = np.where(weight[:, col] > wthr)[0]
        if sc.size == 0:
            continue
        sc_f = wp[sc, col, 0] / np.maximum(weight[sc, col], eps)
        for b in range(nb):
            de = np.abs(Esc[sc] - Epc[kf_idx[i], b])
            m = int(np.argmin(de))
            if de[m] <= ematch:
                f_node[b, i] = sc_f[m]
    # interpolate f along each band between known folding x
    f_k = np.full((nk, nb), np.nan)
    for b in range(nb):
        known = np.where(np.isfinite(f_node[b]))[0]
        if known.size == 0:
            continue
        xk_known = xk[known]; f_known = f_node[b, known]
        order = np.argsort(xk_known); xk_known, f_known = xk_known[order], f_known[order]
        inside = (kd_scaled >= xk_known[0] - 1e-9) & (kd_scaled <= xk_known[-1] + 1e-9)
        f_k[inside, b] = (f_known[0] if known.size == 1
                          else np.interp(kd_scaled[inside], xk_known, f_known))

    fig, ax = plt.subplots(figsize=(7.8, 8.2))
    grey = (0.72, 0.72, 0.72)
    for b in range(nb):
        pts = np.column_stack([kd_scaled, Epc[:, b]])
        segs = np.stack([pts[:-1], pts[1:]], axis=1)
        fmid = 0.5 * (f_k[:-1, b] + f_k[1:, b])
        cols = np.empty((segs.shape[0], 3)); valid = np.isfinite(fmid)
        cols[valid] = _f_to_rgb(fmid[valid]); cols[~valid] = grey
        ax.add_collection(LineCollection(segs, colors=cols, linewidths=1.6, zorder=2))

    for i, col in enumerate(idx):
        sc = np.where(weight[:, col] > wthr)[0]
        for b in sc:
            E = Esc[b]
            if not (emin <= E <= emax):
                continue
            fr = wp[b, col, 0] / max(weight[b, col], eps)
            ax.plot([xk[i] - tick_hw, xk[i] + tick_hw], [E, E],
                    color=_f_to_rgb(np.array(fr)), lw=3.0, solid_capstyle="butt", zorder=4)

    _draw_path_corners(ax, ticks, "k", absolute=False)
    ax.set_xlim(xk.min(), xk.max()); ax.set_ylim(emin, emax)
    ax.set_ylabel(r"Energy $-\, E_{\mathrm{VBM}}$ (eV)")
    ax.set_title("PC-reference overlay: connected PC bands + unfolded bars (layer-colored)")
    hi = proj_labels[0]; lo = proj_labels[1]
    sm = plt.cm.ScalarMappable(cmap=_OVERLAY_CMAP, norm=Normalize(0, 1)); sm.set_array([])
    cb = fig.colorbar(sm, ax=ax, pad=0.02); cb.set_ticks([0, 0.5, 1])
    cb.set_ticklabels([lo, "50/50", hi]); cb.set_label("layer fraction")
    fig.tight_layout(); fig.savefig(outpath, dpi=dpi, bbox_inches="tight"); plt.close(fig)
    return outpath
```

- [ ] **Step 4: Wire the overlay branch in `run_plot`** (replace the current `elif kind == "overlay":` stub)

```python
    elif kind == "overlay":
        if getattr(args, "connected", None) is None:
            raise SystemExit("--kind overlay requires --connected <connected-bands.h5> "
                             "(produce it with `pzunfold pc-connect`)")
        _require(h5data, "weight_proj", args.input, kind)
        _require(h5data, "proj_labels", args.input, kind)
        if len(h5data["proj_labels"]) != 2:
            raise SystemExit("overlay layer coloring needs exactly 2 projectors "
                             f"(got {len(h5data['proj_labels'])}); rerun unfold with a 2-layer projector")
        from .pc_connect import read_connected_h5
        connected = read_connected_h5(args.connected)
        path = build_hs_path(h5data["kfrac_pc"], h5data["kcart"])
        emin, emax = resolve_ewindow(args, e_vbm_eV)
        tick_hw = args.tick_halfwidth if getattr(args, "tick_halfwidth", None) \
            else 0.02 * (float(path["xpath"].max()) - float(path["xpath"].min()))
        plot_overlay(h5data, connected, path, e_vbm_eV, emin, emax,
                     getattr(args, "wthr", 0.2), getattr(args, "ematch", 0.05),
                     tick_hw, outpath, DEFAULT_DPI)
```

- [ ] **Step 5: Add overlay args to `cli.py` `_add_plot`**

```python
    p.add_argument("--connected", default=None, help="connected-bands HDF5 (for --kind overlay)")
    p.add_argument("--wthr", type=float, default=0.2, help="min SC weight to draw a bar (overlay)")
    p.add_argument("--ematch", type=float, default=0.05, help="eV tol for borrowing SC layer color (overlay)")
    p.add_argument("--tick-halfwidth", type=float, default=None, dest="tick_halfwidth",
                   help="half-width of unfolded bars in path x-units (overlay; default 0.02*path length)")
```

- [ ] **Step 6: Run tests to verify they pass**

Run: `env -u PYTHONPATH PYTHONNOUSERSITE=1 MPLBACKEND=Agg .venv/bin/python -m pytest tests/test_plot_overlay_smoke.py -v`
Expected: 2 passed (smoke produces `ebs_overlay_*.png`; missing-connected raises).

- [ ] **Step 7: Commit**

```bash
git add src/pzunfold/plot.py src/pzunfold/cli.py tests/test_plot_overlay_smoke.py
git commit -m "feat: plot --kind overlay (horizontal layer bars + connected PC bands)"
```

---

### Task 5: Docs + example driver + full-suite gate

**Files:**
- Modify: `docs/roadmap.md`, `docs/schema.md`, `README.md`, `examples/mos2_wse2_6x6/README.md`
- Create: `examples/mos2_wse2_6x6/overlay/run_overlay.sh`

**Interfaces:** none (docs/example). No new code.

- [ ] **Step 1: `docs/roadmap.md`** — move the `overlay` plot kind from deferred to **implemented** (single-case; PC lines colored by SC-borrowed+interpolated layer fraction; needs a `pc-connect` connected-bands file). Keep finite-k / non-diagonal M / VASP / atom-group as still-future.

- [ ] **Step 2: `docs/schema.md`** — add a "Connected-bands file (`pc-connect` output)" section documenting the datasets (`kdist`, `energy_eV`, `orig_idx`) and attrs (`schema_version`, `kind="pc_connected"`, `pc_vbm_eV`, `n_k`, `n_bnd`, `n_swaps_total`, `max_jump_before/after_eV`, `pc_prefix`).

- [ ] **Step 3: `README.md`** — add `overlay` to the `--kind` list without the "deferred stub" caveat; add a short two-command snippet (`pzunfold pc-connect --pc-prefix ... -o connected.h5` then `pzunfold plot --kind overlay --input weights.h5 --connected connected.h5`); note the `[connect]` extra (scipy) for the Hungarian solve.

- [ ] **Step 4: `examples/mos2_wse2_6x6/README.md`** — add an "Overlay" section explaining the two-step pipeline, that the shipped `overlay/connected_n0.h5` + `overlay/weights_n0_window.h5` let it run offline, and how to regenerate the connected file from the user's own PC bands calc.

- [ ] **Step 5: `examples/mos2_wse2_6x6/overlay/run_overlay.sh`**

```bash
#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
# Offline demo against the shipped fixtures:
MPLBACKEND=Agg pzunfold plot --kind overlay \
    --input weights_n0_window.h5 --connected connected_n0.h5 --outdir .
echo "wrote ebs_overlay_*.png"
# To regenerate the connected file from your own PC bands calc:
#   pzunfold pc-connect --pc-prefix <PC_PREFIX> -o connected.h5
```

- [ ] **Step 6: No-leak check + full suite + commit**

Run: `git ls-files | grep -v '^docs/design/' | xargs grep -lnE '/pscratch|m2651|\.local_pkgs' 2>/dev/null` → only `.gitignore` (the `.local_pkgs*` ignore pattern) is acceptable; no other hit.
Run the whole suite: `env -u PYTHONPATH PYTHONNOUSERSITE=1 MPLBACKEND=Agg .venv/bin/python -m pytest -q` → ALL pass (report count; should be prior 61 + the new pc_connect/cli/fixtures/overlay tests).
```bash
git add docs/roadmap.md docs/schema.md README.md examples/mos2_wse2_6x6/README.md \
        examples/mos2_wse2_6x6/overlay/run_overlay.sh
git commit -m "docs: overlay implemented (roadmap/schema/README/example) + run_overlay.sh"
```

---

## Self-Review

**Spec coverage:** pc-connect untangling (Task 1) · pc-connect CLI (Task 2) · connected-bands HDF5 schema (Task 1 + docs Task 5) · overlay renderer with bars + connected lines + borrowed/interpolated layer color (Task 4) · 2-projector guard + `--connected` guard (Task 4) · schema-only path reuse (Task 4 via build_hs_path) · `[connect]` scipy extra + greedy fallback (Task 1) · small shippable fixtures + `.gitignore` allowlist (Task 3) · synthetic untangling unit test + overlay smoke (Tasks 1,4) · docs/example (Task 5). All spec sections map to a task.

**Placeholder scan:** all code steps show full code or a verbatim copy-from-`$SRC` with an explicit edit list; every test step has complete code; commands have expected results. No TBD/"handle edge cases".

**Type consistency:** `track_bands(wfc_files, eig_eV)->(orig_idx, stats)` used identically in Task 1 test, `run_pc_connect`, and Task 3 conversion. `write_connected_h5`/`read_connected_h5` signatures match across Tasks 1,3,4. `plot_overlay(...)` args match the `run_plot` overlay branch (Task 4). CLI dests (`pc_prefix`, `n_wfc`, `connected`, `wthr`, `ematch`, `tick_halfwidth`) match between `cli.py` and `plot.py`/`pc_connect.py`. Layer fraction `weight_proj[...,0]/weight` and colorbar (`proj_labels[0]`=hi/red, `[1]`=lo/blue) consistent with the existing `_add_proj_colorbar` convention.
