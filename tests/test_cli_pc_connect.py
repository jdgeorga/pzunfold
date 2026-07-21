import os
import numpy as np
import h5py
from pzunfold.cli import main
from pzunfold import pc_connect as pcc

# reuse the synthetic-PC builder from the unit test module
from test_pc_connect import (_write_fake_pc_save, _CA, _CB, _MILLER,
                             _EIGS_SORTED, _KPTS)


def test_cli_pc_connect_end_to_end(tmp_path):
    save = tmp_path / "pc.save"
    _write_fake_pc_save(str(save), _CA, _CB, _MILLER, _EIGS_SORTED, _KPTS)
    prefix = str(save)[:-5]           # strip ".save"
    out = tmp_path / "connected.h5"
    rc = main(["pc-connect", "--pc-prefix", prefix, "-o", str(out)])
    assert rc == 0 and out.exists()
    d = pcc.read_connected_h5(str(out))
    assert d["attrs"]["kind"] == "pc_connected" and d["energy_eV"].shape == (5, 2)
