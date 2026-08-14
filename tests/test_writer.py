import os
import numpy as np
import pytest
from pzunfold.io.qe import QEHDF5Reader
from pzunfold.folding import Folding, wrap_centered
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


# --------------------------------------------------------------------------- #
# Locked item 6 AT THE SERIALISATION BOUNDARY.
#
# Every other guard on "K_frac is never reduced mod 1" lives upstream, in the
# reader and in Folding. That left write_h5 unguarded: a mutation that reduces
# K_frac mod 1 on the way into the HDF5 attribute passed the entire suite AND
# the 30-file bit-identity hash gate (the registered artifacts are all at Gamma,
# where mod 1 is a no-op). The consequence is silent and total: the file would
# carry a WRONG supercell k-point label with correct weights, correct geometry
# and a passing sum rule, so nothing downstream could ever recover the truth.
#
# These cases all have a NONZERO INTEGER PART, because that is the only kind of
# K_frac that mod 1 changes. (0.25, 0.5, 0) -- the asymmetric fixture's K -- is
# INVARIANT under mod 1 and therefore cannot detect this at all.
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("K", [
    (1.25, 0.5, 0.0),        # the plain unreduced case
    (1.0, 0.5, 0.0),         # integer part with an exact +1/2 boundary component
    (-2.0, 3.5, 0.0),        # negative integer part (floor vs trunc differ)
    (7.0, 0.0, 0.0),         # pure integer: mod 1 would send it to Gamma
])
def test_write_h5_stores_K_frac_unreduced(tmp_path, K):
    r = QEHDF5Reader(FIX)
    K = np.asarray(K, dtype=float)
    f = Folding(r.meta.sc_cell, np.diag([6, 6, 1]), K_frac=K)
    assert f._K_is_zero is False
    res = unfold(r, f, vbm_index=0)
    # the sum rule is blind to the label -- that is the entire problem
    assert np.allclose(res.weight.sum(axis=1), 1.0, atol=1e-12)

    out = str(tmp_path / "unreduced.h5")
    write_h5(res, out)
    got = np.asarray(read_h5(out)["attrs"]["K_frac"], dtype=float)

    # BITWISE: the written attribute is the value handed in, not a "normalised"
    # relabelling of it.
    assert got.tobytes() == K.tobytes(), f"K_frac was altered on write: {got} != {K}"

    # NEGATIVE CONTROLS: none of the plausible "normalisations" a future
    # contributor might apply at this boundary may be what came back.
    for name, wrong in (
        ("floor (mod 1 into [0,1))", K - np.floor(K)),
        ("np.mod", np.mod(K, 1.0)),
        ("centered wrap into (-0.5,+0.5]", wrap_centered(K)),
    ):
        assert not np.allclose(got, wrong, atol=1e-12), (
            f"write_h5 applied '{name}' to K_frac: the supercell k-point label "
            f"is destroyed while the weights and the sum rule stay valid")


def test_write_refuses_bad_weight_proj(tmp_path):
    from pzunfold.projectors import LayerZProjector

    r = QEHDF5Reader(FIX)
    f = Folding(r.meta.sc_cell, np.diag([6, 6, 1]))
    res = unfold(r, f, projectors=[LayerZProjector([0.5], ["A", "B"], nz=4)],
                 vbm_index=0)
    res.weight_proj[0, 0, 0] += 0.5  # sum(weight_proj, axis=2) != weight now
    with pytest.raises(ValueError):
        write_h5(res, str(tmp_path / "x.h5"))
