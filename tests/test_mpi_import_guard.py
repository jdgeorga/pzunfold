import sys
import importlib


def test_importing_mpi_driver_module_does_not_import_mpi4py():
    # The module can be imported; mpi4py must not load until run_unfold_mpi is called.
    for m in list(sys.modules):
        if m.startswith("mpi4py"):
            del sys.modules[m]
    importlib.import_module("pzunfold.drivers.mpi")
    assert "mpi4py" not in sys.modules, "mpi4py must be imported lazily, inside the function"
