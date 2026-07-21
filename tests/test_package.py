import pzunfold
from pzunfold.constants import HARTREE_EV


def test_version_present():
    assert isinstance(pzunfold.__version__, str)
    assert pzunfold.__version__.count(".") >= 2


def test_hartree_constant():
    assert abs(HARTREE_EV - 27.211386245988) < 1e-9


def test_core_has_no_heavy_imports():
    # Core must import without matplotlib/mpi4py present at import time.
    import sys
    import importlib
    for mod in ("pzunfold", "pzunfold.constants"):
        importlib.import_module(mod)
    assert "mpi4py" not in sys.modules
    assert "matplotlib" not in sys.modules
