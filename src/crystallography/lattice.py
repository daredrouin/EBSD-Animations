"""Cubic lattice helpers (BCC-first) for didactic animations."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

Array = np.ndarray


@dataclass(frozen=True)
class Lattice:
    """Crystal lattice defined by three column vectors (Cartesian)."""

    vectors: Array  # shape (3, 3), columns are a, b, c

    def __post_init__(self) -> None:
        arr = np.asarray(self.vectors, dtype=float)
        if arr.shape != (3, 3):
            raise ValueError("Lattice.vectors must have shape (3, 3)")
        object.__setattr__(self, "vectors", arr)

    @property
    def a_vec(self) -> Array:
        return self.vectors[:, 0]

    @property
    def b_vec(self) -> Array:
        return self.vectors[:, 1]

    @property
    def c_vec(self) -> Array:
        return self.vectors[:, 2]

    def fractional_to_cartesian(self, frac: Array) -> Array:
        frac = np.asarray(frac, dtype=float)
        return frac @ self.vectors.T


def cubic_lattice(a: float = 1.0) -> Lattice:
    """Return a primitive cubic cell with edge length ``a``."""
    if a <= 0:
        raise ValueError("Lattice parameter a must be positive")
    return Lattice(np.eye(3) * float(a))


def bcc_atom_positions(a: float = 1.0) -> Array:
    """Cartesian positions for one conventional BCC unit cell (9 sites).

    Includes the eight corners and the body center. Corner atoms that are
    shared with neighboring cells are still listed so a single-cell drawing
    looks complete (standard teaching visualization).
    """
    lattice = cubic_lattice(a)
    frac = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 0.0],
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.5, 0.5, 0.5],
        ],
        dtype=float,
    )
    return lattice.fractional_to_cartesian(frac)


def unit_cell_edge_segments(a: float = 1.0) -> Array:
    """Return the 12 edges of a cubic cell as endpoint pairs, shape (12, 2, 3)."""
    corners = {
        (0, 0, 0): np.array([0.0, 0.0, 0.0]),
        (1, 0, 0): np.array([a, 0.0, 0.0]),
        (0, 1, 0): np.array([0.0, a, 0.0]),
        (0, 0, 1): np.array([0.0, 0.0, a]),
        (1, 1, 0): np.array([a, a, 0.0]),
        (1, 0, 1): np.array([a, 0.0, a]),
        (0, 1, 1): np.array([0.0, a, a]),
        (1, 1, 1): np.array([a, a, a]),
    }
    edge_keys = [
        ((0, 0, 0), (1, 0, 0)),
        ((0, 0, 0), (0, 1, 0)),
        ((0, 0, 0), (0, 0, 1)),
        ((1, 0, 0), (1, 1, 0)),
        ((1, 0, 0), (1, 0, 1)),
        ((0, 1, 0), (1, 1, 0)),
        ((0, 1, 0), (0, 1, 1)),
        ((0, 0, 1), (1, 0, 1)),
        ((0, 0, 1), (0, 1, 1)),
        ((1, 1, 0), (1, 1, 1)),
        ((1, 0, 1), (1, 1, 1)),
        ((0, 1, 1), (1, 1, 1)),
    ]
    return np.array([[corners[u], corners[v]] for u, v in edge_keys], dtype=float)


def nearest_neighbor_bonds(a: float = 1.0) -> Array:
    """Bonds from the BCC body center to the eight corners, shape (8, 2, 3).

    In BCC the nearest-neighbor distance is ``(√3 / 2) * a`` from the body
    center to each corner of the conventional cell.
    """
    atoms = bcc_atom_positions(a)
    center = atoms[-1]
    corners = atoms[:-1]
    return np.stack([np.stack([center, c]) for c in corners], axis=0)


def bcc_nearest_neighbor_distance(a: float = 1.0) -> float:
    """Nearest-neighbor distance in a conventional BCC cell."""
    return float(np.sqrt(3.0) * a / 2.0)
