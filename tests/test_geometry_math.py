import numpy as np
from pzunfold.geometry import (
    reciprocal_lattice, primitive_cell, high_symmetry_fracs, centered_index,
)

A_N0 = np.array([[36.9039484, 0.0, 0.0],
                 [-18.43354066, 31.92782899, 0.0],
                 [0.0, 0.0, 56.69178374]])
M = np.diag([6, 6, 1])


def test_reciprocal_is_2pi_dual():
    b = reciprocal_lattice(A_N0)
    assert np.allclose(A_N0 @ b.T, 2 * np.pi * np.eye(3), atol=1e-8)


def test_primitive_cell_determinant_sum_rule():
    a_pc = primitive_cell(A_N0, M)
    assert np.isclose(np.linalg.det(a_pc) * 36, np.linalg.det(A_N0), rtol=1e-10)


def test_primitive_cell_hex_lengths_and_angle():
    a_pc = primitive_cell(A_N0, M)
    l0, l1 = np.linalg.norm(a_pc[0]), np.linalg.norm(a_pc[1])
    assert abs(l0 - 6.15) < 0.05 and abs(l1 - 6.15) < 0.05
    ang = np.degrees(np.arccos(a_pc[0] @ a_pc[1] / (l0 * l1)))
    assert abs(ang - 120.0) < 0.1


def test_centered_index():
    assert [centered_index(n, 6) for n in range(6)] == [0, 1, 2, 3, -2, -1]


def test_high_symmetry_fracs():
    hs = high_symmetry_fracs()
    assert np.allclose(hs["K"][:2], [1/3, 1/3])
    assert np.allclose(hs["M"][:2], [0.5, 0.0])
