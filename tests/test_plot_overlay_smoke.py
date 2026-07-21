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
