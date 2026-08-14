# Contributing to pzunfold

Thanks for your interest in contributing. `pzunfold` is a small, focused
tool (Γ-only supercell band unfolding); most useful contributions are
either bug fixes, roadmap items (`docs/roadmap.md`), or documentation
improvements.

## Dev setup

From a source checkout:

```bash
pip install -e ".[dev]"
```

This installs `pzunfold` in editable mode plus `pytest` and `matplotlib`
(the `dev` extra in `pyproject.toml`). The core library (`pzunfold.geometry`,
`pzunfold.folding`, `pzunfold.unfolder`, `pzunfold.writer`,
`pzunfold.io.qe`, `pzunfold.projectors`) depends only on `numpy` + `h5py`;
`matplotlib` is imported only inside `pzunfold.plot`, and `mpi4py` is
imported only inside `pzunfold.drivers.mpi` when `--parallel` is passed —
neither is a hard dependency of the package (see `[project.optional-dependencies]`
in `pyproject.toml`, and `tests/test_mpi_import_guard.py`).

## Running the tests

```bash
pytest
```

or, matching CI/the exact interpreter used in development:

```bash
env -u PYTHONPATH PYTHONNOUSERSITE=1 MPLBACKEND=Agg python -m pytest -v
```

The suite needs no QE run, no MPI, no HPC allocation and no network access, and
runs in well under a minute — see `tests/make_synthetic_wfc.py` for the small
deterministic fixture most tests build on, and `examples/synthetic/` for the same
fixture used as a documented, runnable quickstart.

### One exception: `tests/test_gsphere_real_finite_k.py` needs real QE data

That module regenerates Quantum ESPRESSO's own plane-wave set from `xk` and
demands **exact set equality**, with `−xk`, `xk·2π/alat` and `xk = 0` as negative
controls. It is the only test in the repository that pins the **sign** and the
**units** of the k-point against real output, so it **fails** — it does not skip
— when the wavefunctions are unreachable. Point it somewhere else with
`PZUNFOLD_REAL_QE_RUNS=/path/to/runs`, or opt out deliberately:

```bash
PZUNFOLD_ALLOW_MISSING_REAL_QE_RUNS=1 pytest
```

Opting out is a decision, not a default: a bogus path used to yield
"passed, 12 skipped" and exit 0, which meant a sign or units regression could
ship green. If you set that variable, you have not tested either property.

## Making a change

- Keep the core (`pzunfold.geometry`, `.folding`, `.unfolder`, `.writer`,
  `.io.*`, `.projectors`) free of `matplotlib`/`mpi4py` imports at module
  scope — this is enforced by `tests/test_mpi_import_guard.py` and (once
  Task 14 lands) `tests/test_import_hygiene.py`. `pzunfold` should always be
  usable on a laptop with just `numpy`+`h5py` installed.
- If you change the on-disk HDF5 schema (`pzunfold.writer.write_h5`), update
  `docs/schema.md` in the same change, and bump `SCHEMA_VERSION` in
  `src/pzunfold/writer.py` for any breaking change (new required dataset,
  changed shape/dtype/meaning of an existing one). Purely additive changes
  (a new optional dataset) do not require a version bump.
- Add or update a test alongside any behavior change — this project follows
  test-driven development: write the test first, watch it fail, then
  implement the minimal change that makes it pass.
- No site-specific paths, accounts, or environment assumptions in anything
  committed (`docs/hpc.md` uses only placeholders like `<ACCOUNT>`; example
  QE decks use placeholders like `<PSEUDO_DIR>`/`<OUTDIR>`) — this is a
  public tool, not an internal script.
- Large/regenerable data (wavefunctions, `.save/` directories, figures,
  slurm logs) should never be committed; see `.gitignore`. Small, genuinely
  useful fixtures/gold files (the synthetic test fixture, the PC-reference
  `pc_bands.dat.gnu` gold curve) are explicitly allowlisted in `.gitignore`
  and are fine to commit.

## Pull requests

- Keep PRs focused (one roadmap item or bug fix at a time) with a clear
  description of *why*, not just *what*.
- Make sure `pytest` passes locally before opening the PR.
- If your change touches the physics (binning rule, sum-rule checks,
  projector math), explain the reasoning in the PR description — a
  correctness regression here is silent (wrong numbers, not a crash), so
  reviewers need to understand the invariant you're preserving, not just
  read a diff.
