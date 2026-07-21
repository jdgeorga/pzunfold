import os
import numpy as np
import pytest
from pzunfold.io.qe import QEHDF5Reader
from pzunfold.folding import Folding
from pzunfold.unfolder import unfold
from pzunfold.writer import write_h5, read_h5, SCHEMA_VERSION

FIX = os.path.join(os.path.dirname(__file__), "fixtures", "synthetic_wfc",
                   "MoS2-WSe2-synthetic")


def test_write_read_roundtrip(tmp_path):
    r = QEHDF5Reader(FIX)
    f = Folding(r.meta.sc_cell, np.diag([6, 6, 1]))
    res = unfold(r, f, vbm_index=0)
    out = tmp_path / "w.h5"
    write_h5(res, str(out))
    d = read_h5(str(out))
    assert d["attrs"]["schema_version"] == SCHEMA_VERSION
    assert d["attrs"]["nk"] == 36 and d["attrs"]["npol"] == 2
    assert np.allclose(d["weight"], res.weight)
    assert np.allclose(d["kfrac_pc"], f.kfrac_pc)
    assert d["attrs"]["source_code"] == "QE"


def test_write_refuses_bad_weight_sum(tmp_path):
    r = QEHDF5Reader(FIX)
    f = Folding(r.meta.sc_cell, np.diag([6, 6, 1]))
    res = unfold(r, f, vbm_index=0)
    res.weight[0, 0] += 0.5  # row 0 no longer sums to 1 -> sum-rule violation
    with pytest.raises(ValueError):
        write_h5(res, str(tmp_path / "x.h5"))


def test_write_refuses_bad_weight_proj(tmp_path):
    from pzunfold.projectors import LayerZProjector

    r = QEHDF5Reader(FIX)
    f = Folding(r.meta.sc_cell, np.diag([6, 6, 1]))
    res = unfold(r, f, projectors=[LayerZProjector([0.5], ["A", "B"], nz=4)],
                 vbm_index=0)
    res.weight_proj[0, 0, 0] += 0.5  # sum(weight_proj, axis=2) != weight now
    with pytest.raises(ValueError):
        write_h5(res, str(tmp_path / "x.h5"))
