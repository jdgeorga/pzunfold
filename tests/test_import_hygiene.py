import subprocess
import sys


def test_core_imports_without_mpi_or_matplotlib():
    code = (
        "import sys, pzunfold, pzunfold.geometry, pzunfold.folding, "
        "pzunfold.unfolder, pzunfold.writer, pzunfold.io.qe, pzunfold.projectors; "
        "assert 'mpi4py' not in sys.modules; assert 'matplotlib' not in sys.modules; "
        "print('clean')"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          timeout=30)
    assert out.returncode == 0, out.stderr
    assert "clean" in out.stdout
