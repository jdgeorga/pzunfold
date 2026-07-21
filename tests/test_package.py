import pzunfold
from pzunfold.constants import HARTREE_EV


def test_version_present():
    assert isinstance(pzunfold.__version__, str)
    assert pzunfold.__version__.count(".") >= 2


def test_hartree_constant():
    assert abs(HARTREE_EV - 27.211386245988) < 1e-9


def test_core_has_no_heavy_imports():
    # Core must import without matplotlib/mpi4py present at import time.
    # Checked in a FRESH subprocess: pytest's own collection step imports
    # every test module up front (including test_plot_smoke.py, which
    # imports pzunfold.plot -> matplotlib), so an in-process sys.modules
    # check here would spuriously fail depending on which other test files
    # happen to be collected in the same session -- that is a pytest
    # collection artifact, not a real import-hygiene regression in
    # pzunfold itself (matplotlib is still imported only by plot.py).
    import subprocess
    import sys
    code = (
        "import pzunfold, pzunfold.constants, sys; "
        "assert 'mpi4py' not in sys.modules; "
        "assert 'matplotlib' not in sys.modules"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
