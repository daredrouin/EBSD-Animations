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


def bcc_supercell_positions(
    a: float = 1.0,
    n_cells: tuple[int, int, int] = (1, 1, 1),
    *,
    origin: Array | tuple[float, float, float] | None = None,
) -> Array:
    """Unique BCC sites for an ``n_x × n_y × n_z`` block of conventional cells.

    Corner-type sites sit on the integer grid spanning the block; body centers
    sit once per conventional cell. Shared faces/edges/corners are not
    duplicated.
    """
    if a <= 0:
        raise ValueError("Lattice parameter a must be positive")
    nx, ny, nz = (int(v) for v in n_cells)
    if nx < 1 or ny < 1 or nz < 1:
        raise ValueError("n_cells entries must be >= 1")

    origin_arr = np.zeros(3, dtype=float) if origin is None else np.asarray(origin, dtype=float)
    if origin_arr.shape != (3,):
        raise ValueError("origin must have shape (3,)")

    corners = [
        np.array([i, j, k], dtype=float) * a
        for i in range(nx + 1)
        for j in range(ny + 1)
        for k in range(nz + 1)
    ]
    centers = [
        np.array([i + 0.5, j + 0.5, k + 0.5], dtype=float) * a
        for i in range(nx)
        for j in range(ny)
        for k in range(nz)
    ]
    return origin_arr + np.vstack([np.stack(corners), np.stack(centers)])


def rotation_matrix(
    axis: Array | tuple[float, float, float],
    angle: float,
) -> Array:
    """Return a 3×3 Rodrigues rotation matrix for ``angle`` (radians)."""
    axis_arr = np.asarray(axis, dtype=float)
    if axis_arr.shape != (3,):
        raise ValueError("axis must have shape (3,)")
    norm = np.linalg.norm(axis_arr)
    if norm < 1e-12:
        raise ValueError("axis must be non-zero")
    x, y, z = axis_arr / norm
    c = float(np.cos(angle))
    s = float(np.sin(angle))
    C = 1.0 - c
    return np.array(
        [
            [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
            [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
            [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
        ],
        dtype=float,
    )


def transform_points(
    points: Array,
    *,
    rotation: Array | None = None,
    translation: Array | None = None,
    about: Array | tuple[float, float, float] | None = None,
) -> Array:
    """Apply a rigid transform: ``R @ (p - about) + about + translation``."""
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[-1] != 3:
        raise ValueError("points must have shape (N, 3)")

    out = pts
    if rotation is not None:
        R = np.asarray(rotation, dtype=float)
        if R.shape != (3, 3):
            raise ValueError("rotation must have shape (3, 3)")
        pivot = np.zeros(3, dtype=float) if about is None else np.asarray(about, dtype=float)
        out = (out - pivot) @ R.T + pivot
    if translation is not None:
        t = np.asarray(translation, dtype=float)
        if t.shape != (3,):
            raise ValueError("translation must have shape (3,)")
        out = out + t
    return out


def bcc_shell_positions(
    a: float = 1.0,
    max_shell: int = 1,
    *,
    seed_corner: Array | tuple[float, float, float] | None = None,
) -> list[Array]:
    """Partition unique BCC sites into Chebyshev shells around a seed cell.

    Shell ``0`` is the conventional cell with corner at ``seed_corner``.
    Shell ``s`` contains sites that first appear in a neighboring cell whose
    Chebyshev index from the seed is ``s`` (shared corners/edges keep the
    lowest shell). Returns ``max_shell + 1`` arrays (some may be empty only if
    ``max_shell < 0``, which is rejected).
    """
    if a <= 0:
        raise ValueError("Lattice parameter a must be positive")
    if max_shell < 0:
        raise ValueError("max_shell must be >= 0")

    seed = np.zeros(3, dtype=float) if seed_corner is None else np.asarray(seed_corner, dtype=float)
    if seed.shape != (3,):
        raise ValueError("seed_corner must have shape (3,)")

    # Map rounded world position -> (position, lowest shell)
    best: dict[tuple[float, float, float], tuple[Array, int]] = {}
    unit = bcc_atom_positions(a)
    for di in range(-max_shell, max_shell + 1):
        for dj in range(-max_shell, max_shell + 1):
            for dk in range(-max_shell, max_shell + 1):
                shell = max(abs(di), abs(dj), abs(dk))
                corner = seed + a * np.array([di, dj, dk], dtype=float)
                for pos in unit + corner:
                    key = tuple(np.round(pos, decimals=8))
                    prev = best.get(key)
                    if prev is None or shell < prev[1]:
                        best[key] = (np.asarray(key, dtype=float), shell)

    shells: list[list[Array]] = [[] for _ in range(max_shell + 1)]
    for pos, shell in best.values():
        shells[shell].append(pos)
    return [
        np.stack(entries) if entries else np.zeros((0, 3), dtype=float) for entries in shells
    ]
