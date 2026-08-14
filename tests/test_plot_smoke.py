import os
import numpy as np
import pytest

pytest.importorskip("matplotlib")
from pzunfold.io.qe import QEHDF5Reader
from pzunfold.folding import Folding
from pzunfold.unfolder import unfold
from pzunfold.writer import write_h5
from pzunfold.plot import run_plot

FIX = os.path.join(os.path.dirname(__file__), "fixtures", "synthetic_wfc",
                   "MoS2-WSe2-synthetic")


class _Args:
    def __init__(self, inp, kind, outdir):
        self.input, self.kind, self.outdir = inp, kind, outdir
        self.emin = self.emax = None


# --------------------------------------------------------------------------- #
# ONE canonicaliser. The plotter must not carry a second one.
#
# plot._wrap_frac used to be `frac - np.round(frac)` while its docstring claimed
# (-0.5, +0.5]. numpy's round is ties-to-EVEN, so that implementation returns
# -0.5 exactly where folding.wrap_centered (which the writer's stored kfrac_pc
# follows) returns +0.5. Two canonicalisers means the plotter can go looking for
# a stored point that the writer labelled with the opposite boundary
# representative, and `build_hs_path` then raises "no stored folding k-point
# within tol of HS point" -- or, worse, silently snaps to a different bin.
# --------------------------------------------------------------------------- #
def test_plot_uses_the_single_wrapping_convention():
    from pzunfold.folding import wrap_centered
    from pzunfold.plot import _wrap_frac

    rng = np.random.default_rng(7)
    probes = np.concatenate([
        rng.uniform(-4.0, 4.0, 2000),
        np.arange(-8, 9) + 0.5,                 # every half-integer boundary
        np.arange(-8, 9).astype(float),         # every integer
        np.array([1.0 / 3.0, 2.0 / 3.0, -1.0 / 3.0, -2.0 / 3.0]),
    ])
    got = _wrap_frac(probes)
    assert np.array_equal(got, wrap_centered(probes)), (
        "plot._wrap_frac has diverged from folding.wrap_centered")
    assert np.all(got > -0.5) and np.all(got <= 0.5), "docstring window violated"

    # ... and the rejected implementation really is different, so this is a test
    # and not a tautology. It differs at 1.5, -0.5, 2.5, ... (ties-to-even).
    naive = probes - np.round(probes)
    assert not np.array_equal(naive, got)
    assert _wrap_frac(1.5) == 0.5 and (1.5 - np.round(1.5)) == -0.5
    assert _wrap_frac(-0.5) == 0.5 and (-0.5 - np.round(-0.5)) == -0.5


def test_switching_the_convention_does_not_move_any_HS_point():
    """No plot output changes: all four HS corners are unaffected by the swap.

    G=(0,0), M=(1/2,0), K=(1/3,1/3), K'=(2/3,2/3): the only boundary component is
    M's exact 1/2, and ties-to-even leaves 0.5 alone (round(0.5) == 0.0), so the
    old and new canonicalisers agree on every corner this plotter uses. Recorded
    so the FIX is known to be behaviour-preserving here rather than assumed to be.
    """
    from pzunfold.geometry import high_symmetry_fracs
    from pzunfold.plot import _wrap_frac

    for name, frac in high_symmetry_fracs().items():
        old = frac[:2] - np.round(frac[:2])
        assert np.array_equal(_wrap_frac(frac[:2]), old), name


def test_plot_path_smoke(tmp_path):
    os.environ["MPLBACKEND"] = "Agg"
    r = QEHDF5Reader(FIX)
    res = unfold(r, Folding(r.meta.sc_cell, np.diag([6, 6, 1])), vbm_index=0)
    h5 = tmp_path / "p.h5"; write_h5(res, str(h5))
    rc = run_plot(_Args(str(h5), "path", str(tmp_path)))
    assert rc == 0
    assert any(f.startswith("ebs_path") and f.endswith(".png")
               for f in os.listdir(tmp_path))


def test_plot_grid_smoke(tmp_path):
    os.environ["MPLBACKEND"] = "Agg"
    r = QEHDF5Reader(FIX)
    res = unfold(r, Folding(r.meta.sc_cell, np.diag([6, 6, 1])), vbm_index=0)
    h5 = tmp_path / "g.h5"; write_h5(res, str(h5))
    rc = run_plot(_Args(str(h5), "grid", str(tmp_path)))
    assert rc == 0
    assert any(f.startswith("ebs_grid") and f.endswith(".png")
               for f in os.listdir(tmp_path))


def test_plot_spin_smoke(tmp_path):
    os.environ["MPLBACKEND"] = "Agg"
    r = QEHDF5Reader(FIX)
    res = unfold(r, Folding(r.meta.sc_cell, np.diag([6, 6, 1])), vbm_index=0)
    h5 = tmp_path / "s.h5"; write_h5(res, str(h5))
    rc = run_plot(_Args(str(h5), "spin", str(tmp_path)))
    assert rc == 0
    assert any(f.startswith("ebs_spin") and f.endswith(".png")
               for f in os.listdir(tmp_path))


def test_plot_proj_smoke(tmp_path):
    from pzunfold.projectors import LayerZProjector

    os.environ["MPLBACKEND"] = "Agg"
    r = QEHDF5Reader(FIX)
    res = unfold(r, Folding(r.meta.sc_cell, np.diag([6, 6, 1])),
                 projectors=[LayerZProjector([0.5], ["MoS2", "WSe2"], nz=4)],
                 vbm_index=0)
    h5 = tmp_path / "pr.h5"; write_h5(res, str(h5))
    rc = run_plot(_Args(str(h5), "proj", str(tmp_path)))
    assert rc == 0
    assert any(f.startswith("ebs_proj") and f.endswith(".png")
               for f in os.listdir(tmp_path))
