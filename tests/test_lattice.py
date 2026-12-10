import numpy as np
import pytest

from crystallography.lattice import (
    bcc_atom_positions,
    bcc_nearest_neighbor_distance,
    cubic_lattice,
    nearest_neighbor_bonds,
    unit_cell_edge_segments,
)


def test_cubic_lattice_vectors():
    lat = cubic_lattice(2.0)
    assert lat.vectors.shape == (3, 3)
    np.testing.assert_allclose(lat.a_vec, [2.0, 0.0, 0.0])


def test_bcc_atom_count_and_center():
    atoms = bcc_atom_positions(1.0)
    assert atoms.shape == (9, 3)
    np.testing.assert_allclose(atoms[-1], [0.5, 0.5, 0.5])
    # All corners present
    assert np.any(np.all(atoms == [0.0, 0.0, 0.0], axis=1))
    assert np.any(np.all(atoms == [1.0, 1.0, 1.0], axis=1))


def test_unit_cell_has_twelve_edges():
    edges = unit_cell_edge_segments(1.0)
    assert edges.shape == (12, 2, 3)
    lengths = np.linalg.norm(edges[:, 1] - edges[:, 0], axis=1)
    np.testing.assert_allclose(lengths, 1.0)


def test_nearest_neighbor_bonds():
    a = 2.0
    bonds = nearest_neighbor_bonds(a)
    assert bonds.shape == (8, 2, 3)
    expected = bcc_nearest_neighbor_distance(a)
    lengths = np.linalg.norm(bonds[:, 1] - bonds[:, 0], axis=1)
    np.testing.assert_allclose(lengths, expected)


def test_rejects_nonpositive_a():
    with pytest.raises(ValueError):
        cubic_lattice(0.0)
