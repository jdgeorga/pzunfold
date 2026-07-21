import os
import numpy as np
from pzunfold.cli import main
from pzunfold.writer import read_h5

FIX = os.path.join(os.path.dirname(__file__), "fixtures", "synthetic_wfc",
                   "MoS2-WSe2-synthetic")


def test_cli_unfold_end_to_end(tmp_path):
    out = tmp_path / "cli.h5"
    rc = main(["unfold", "--prefix", FIX, "--M", "6,6,1",
               "--vbm-index", "0", "-o", str(out)])
    assert rc == 0 and out.exists()
    d = read_h5(str(out))
    assert d["weight"].shape == (8, 36)
    assert np.isclose(d["weight"][0, 14], 1.0, atol=1e-9)


def test_cli_layer_requires_nz(tmp_path):
    import pytest
    out = tmp_path / "x.h5"
    with pytest.raises(SystemExit):
        main(["unfold", "--prefix", FIX, "--M", "6,6,1", "--layer", "-o", str(out)])
