import numpy as np
import pytest

from crystallography.lattice import (
    bcc_atom_positions,
    bcc_shell_positions,
    bcc_supercell_positions,
    rotation_matrix,
    transform_points,
)


def test_supercell_matches_single_cell():
    single = bcc_atom_positions(1.0)
    block = bcc_supercell_positions(1.0, (1, 1, 1))
    assert block.shape == (9, 3)
    # Same sites (order may differ)
    for p in single:
        assert np.any(np.all(np.isclose(block, p, atol=1e-10), axis=1))


def test_supercell_unique_2x1x1():
    # 2×1×1: 12 corners on the 3×2×2 grid + 2 body centers = 14
    atoms = bcc_supercell_positions(1.0, (2, 1, 1))
    assert atoms.shape == (14, 3)
    # No duplicates
    rounded = np.round(atoms, decimals=10)
    assert len({tuple(r) for r in rounded}) == 14


def test_supercell_origin_offset():
    atoms = bcc_supercell_positions(1.0, (1, 1, 1), origin=(-2.0, 0.5, 1.0))
    assert np.any(np.all(np.isclose(atoms, [-2.0, 0.5, 1.0], atol=1e-10), axis=1))
    assert np.any(np.all(np.isclose(atoms, [-1.5, 1.0, 1.5], atol=1e-10), axis=1))


def test_supercell_rejects_bad_n():
    with pytest.raises(ValueError):
        bcc_supercell_positions(1.0, (0, 1, 1))


def test_rotation_matrix_90_about_z():
    R = rotation_matrix((0.0, 0.0, 1.0), np.pi / 2)
    v = transform_points(np.array([[1.0, 0.0, 0.0]]), rotation=R)
    np.testing.assert_allclose(v[0], [0.0, 1.0, 0.0], atol=1e-10)


def test_transform_about_pivot():
    R = rotation_matrix((0.0, 0.0, 1.0), np.pi)
    pts = np.array([[1.0, 0.0, 0.0]])
    out = transform_points(pts, rotation=R, about=(1.0, 1.0, 0.0))
    # Point (1,0,0) relative to (1,1,0) is (0,-1,0); 180° about z → (0,1,0)
    # then + pivot → (1, 2, 0)
    np.testing.assert_allclose(out[0], [1.0, 2.0, 0.0], atol=1e-10)


def test_transform_with_translation():
    pts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    out = transform_points(pts, translation=(0.0, 2.0, -1.0))
    np.testing.assert_allclose(out, [[0.0, 2.0, -1.0], [1.0, 2.0, -1.0]])


def test_rotation_rejects_zero_axis():
    with pytest.raises(ValueError):
        rotation_matrix((0.0, 0.0, 0.0), 0.1)


def test_bcc_shells_partition_unique():
    shells = bcc_shell_positions(1.0, max_shell=1)
    assert len(shells) == 2
    assert shells[0].shape[0] == 9  # seed conventional cell
    # Combined unique count matches 3×3×3 supercell
    all_pts = np.vstack(shells)
    unique = {tuple(np.round(p, decimals=8)) for p in all_pts}
    expected = bcc_supercell_positions(1.0, (3, 3, 3), origin=(-1.0, -1.0, -1.0))
    assert len(unique) == expected.shape[0]
    assert shells[0].shape[0] + shells[1].shape[0] == expected.shape[0]


def test_bcc_shells_seed_corner():
    shells = bcc_shell_positions(2.0, max_shell=0, seed_corner=(1.0, -2.0, 0.5))
    assert shells[0].shape == (9, 3)
    # Body center of that cell
    assert np.any(np.all(np.isclose(shells[0], [2.0, -1.0, 1.5], atol=1e-10), axis=1))


def test_bcc_shells_rejects_negative():
    with pytest.raises(ValueError):
        bcc_shell_positions(1.0, max_shell=-1)
