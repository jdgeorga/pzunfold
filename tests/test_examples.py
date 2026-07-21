"""Integration test for the examples/synthetic quickstart (README Step 1).

Regenerates the synthetic fixture, then runs the unfold CLI via
``python -m pzunfold`` (src/pzunfold/__main__.py), exactly the invocation
documented in examples/synthetic/run.sh and the README quickstart. This is
NOT ``python -m pzunfold.cli`` -- cli.py has no ``if __name__ == "__main__"``
guard, so running it as a module would import main() but never call it;
__main__.py is what makes ``python -m pzunfold`` the correct entry point.
"""
import os
import subprocess
import sys


def test_synthetic_example_runs(tmp_path):
    root = os.path.dirname(os.path.dirname(__file__))
    env = dict(os.environ, PYTHONNOUSERSITE="1", MPLBACKEND="Agg")
    # Regenerate fixture, unfold -- the offline quickstart, minus the plot step
    # (plot smoke-tested separately in tests/test_plot_smoke.py).
    subprocess.run([sys.executable, "tests/make_synthetic_wfc.py"],
                    cwd=root, check=True, env=env)
    fix = "tests/fixtures/synthetic_wfc/MoS2-WSe2-synthetic"
    out = str(tmp_path / "syn.h5")
    subprocess.run([sys.executable, "-m", "pzunfold", "unfold",
                    "--prefix", fix, "--M", "6,6,1", "--vbm-index", "0", "-o", out],
                   cwd=root, check=True, env=env)
    assert os.path.exists(out)
