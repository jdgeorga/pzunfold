import numpy as np
from pzunfold.io.base import ReaderMeta, WavefunctionReader


class _DummyReader:
    def __init__(self):
        self._m = ReaderMeta(npol=1, igwx=3, nbnd=2, xk=np.zeros(3),
                             gamma_only=False, sc_cell=np.eye(3), alat=1.0)

    @property
    def meta(self): return self._m
    @property
    def miller(self): return np.zeros((3, 3), int)
    def coeffs(self, bands): return np.zeros((len(bands), 1, 3), complex)
    @property
    def eigenvalues_eV(self): return np.zeros(2)
    def e_vbm_eV(self, vbm_index): return 0.0


def test_dummy_satisfies_protocol():
    assert isinstance(_DummyReader(), WavefunctionReader)


def test_reader_meta_fields():
    m = ReaderMeta(npol=2, igwx=5, nbnd=10, xk=np.zeros(3),
                   gamma_only=False, sc_cell=np.eye(3), alat=1.0)
    assert m.npol == 2 and m.igwx == 5 and m.gamma_only is False
