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
