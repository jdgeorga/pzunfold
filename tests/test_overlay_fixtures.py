import os
import numpy as np
from pzunfold.writer import read_h5
from pzunfold import pc_connect as pcc

BASE = os.path.join(os.path.dirname(__file__), "..", "examples", "mos2_wse2_6x6", "overlay")


def test_connected_fixture_loads():
    d = pcc.read_connected_h5(os.path.join(BASE, "connected_n0.h5"))
    assert d["attrs"]["kind"] == "pc_connected"
    assert d["energy_eV"].shape[0] == d["kdist"].shape[0]


def test_weights_fixture_schema():
    d = read_h5(os.path.join(BASE, "weights_n0_window.h5"))
    assert "weight_proj" in d and d["proj_labels"][0] == "MoS2"
    assert np.allclose(d["weight"].sum(axis=1), 1.0, atol=1e-6)   # sum rule survived windowing
    assert d["weight_proj"].shape[2] == 2
