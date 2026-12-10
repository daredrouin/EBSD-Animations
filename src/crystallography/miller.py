"""Miller-index helpers for plane normals and {hkl} families (cubic first)."""

from __future__ import annotations

import itertools
import math
from typing import Iterable, List, Sequence, Tuple

import numpy as np

Array = np.ndarray
Miller = Tuple[int, int, int]


def normalize_miller(hkl: Sequence[int] | Iterable[int]) -> Miller:
    """Return integer Miller indices with a non-negative leading nonzero."""
    vals = tuple(int(x) for x in hkl)
    if len(vals) != 3:
        raise ValueError("Miller indices must have length 3")
    if vals == (0, 0, 0):
        raise ValueError("Miller indices (0, 0, 0) are undefined")

    g = math.gcd(math.gcd(abs(vals[0]), abs(vals[1])), abs(vals[2]))
    h, k, l = (v // g for v in vals)

    # Canonical sign: first nonzero component positive.
    for component in (h, k, l):
        if component > 0:
            break
        if component < 0:
            h, k, l = -h, -k, -l
            break
    return h, k, l


def format_miller(hkl: Sequence[int], *, family: bool = False) -> str:
    """Format Miller indices as ``(hkl)`` or family braces ``{hkl}``.

    Negative indices use an overbar-style leading minus, e.g. ``(1-10)``.
    """
    h, k, l = (int(x) for x in hkl)
    body = f"{h}{k}{l}"
    return f"{{{body}}}" if family else f"({body})"


def miller_plane_normal(hkl: Sequence[int], a: float = 1.0) -> Array:
    """Unit Cartesian normal for plane (hkl) in a cubic crystal of edge ``a``.

    For cubic lattices the reciprocal basis is orthogonal, so the plane normal
    is parallel to ``(h, k, l)`` in Cartesian coordinates.
    """
    if a <= 0:
        raise ValueError("Lattice parameter a must be positive")
    h, k, l = normalize_miller(hkl)
    n = np.array([h, k, l], dtype=float)
    norm = np.linalg.norm(n)
    return n / norm


def interplanar_spacing_cubic(hkl: Sequence[int], a: float = 1.0) -> float:
    """Interplanar spacing ``d_hkl = a / sqrt(h² + k² + l²)`` for cubic cells."""
    if a <= 0:
        raise ValueError("Lattice parameter a must be positive")
    h, k, l = normalize_miller(hkl)
    return float(a / math.sqrt(h * h + k * k + l * l))


def cubic_plane_family(
    hkl: Sequence[int],
    *,
    include_opposite: bool = False,
) -> List[Miller]:
    """Return all planes in the cubic ``{hkl}`` family.

    Generates all distinct signed permutations of ``(h, k, l)`` under the
    cubic point group (m-3m). By default ``(hkl)`` and ``(-h -k -l)`` are
    treated as the same orientation and only the canonical sign from
    :func:`normalize_miller` is kept — useful for midplane drawings.

    Parameters
    ----------
    hkl:
        Prototype Miller indices for the family.
    include_opposite:
        If True, keep both ``(hkl)`` and ``(-h -k -l)`` when they are distinct
        (full face count: 6 for {100}, 12 for {110}, 8 for {111}).
    """
    h, k, l = normalize_miller(hkl)
    raw: set[Miller] = set()
    for perm in set(itertools.permutations((h, k, l))):
        for signs in itertools.product((-1, 1), repeat=3):
            candidate = (signs[0] * perm[0], signs[1] * perm[1], signs[2] * perm[2])
            if candidate == (0, 0, 0):
                continue
            if include_opposite:
                # Reduce by gcd only; keep sign so opposites stay distinct.
                g = math.gcd(math.gcd(abs(candidate[0]), abs(candidate[1])), abs(candidate[2]))
                raw.add((candidate[0] // g, candidate[1] // g, candidate[2] // g))
            else:
                raw.add(normalize_miller(candidate))
    return sorted(raw, key=lambda t: (t[0], t[1], t[2]))


def plane_point_on_cubic_midplane(hkl: Sequence[int], a: float = 1.0) -> Array:
    """A point on the (hkl) midplane through the cubic cell center."""
    if a <= 0:
        raise ValueError("Lattice parameter a must be positive")
    return np.array([0.5 * a, 0.5 * a, 0.5 * a], dtype=float)


def cube_plane_intersection(
    normal: Sequence[float],
    point: Sequence[float],
    a: float = 1.0,
    *,
    atol: float = 1e-9,
) -> Array:
    """Ordered polygon vertices for plane ∩ axis-aligned cube ``[0, a]³``.

    The plane is ``n · (r - point) = 0``. Vertices are ordered counter-clockwise
    around ``normal`` so they can be used directly as a mesh face. Returns an
    empty ``(0, 3)`` array when the plane misses the cube (or only grazes an
    edge/corner with fewer than three distinct hits).
    """
    if a <= 0:
        raise ValueError("Lattice parameter a must be positive")
    n = np.asarray(normal, dtype=float).reshape(3)
    n_norm = np.linalg.norm(n)
    if n_norm < atol:
        raise ValueError("normal must be non-zero")
    n = n / n_norm
    p0 = np.asarray(point, dtype=float).reshape(3)

    corners = {
        (i, j, k): np.array([i * a, j * a, k * a], dtype=float)
        for i in (0, 1)
        for j in (0, 1)
        for k in (0, 1)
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

    hits: List[Array] = []
    for u_key, v_key in edge_keys:
        u = corners[u_key]
        v = corners[v_key]
        du = float(np.dot(n, u - p0))
        dv = float(np.dot(n, v - p0))
        if abs(du) < atol and abs(dv) < atol:
            # Entire edge lies in the plane — keep endpoints.
            hits.append(u)
            hits.append(v)
            continue
        if abs(du) < atol:
            hits.append(u)
            continue
        if abs(dv) < atol:
            hits.append(v)
            continue
        if du * dv > 0:
            continue
        t = du / (du - dv)
        hits.append(u + t * (v - u))

    if not hits:
        return np.zeros((0, 3), dtype=float)

    pts = np.unique(np.round(np.stack(hits, axis=0), decimals=10), axis=0)
    if pts.shape[0] < 3:
        return np.zeros((0, 3), dtype=float)

    # Orthonormal frame in the plane for angular sort.
    ref = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(n, ref)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    centroid = pts.mean(axis=0)
    rel = pts - centroid
    angles = np.arctan2(rel @ e2, rel @ e1)
    order = np.argsort(angles)
    return pts[order]


def cubic_family_midplane_polygons(
    hkl: Sequence[int],
    a: float = 1.0,
    *,
    include_opposite: bool = False,
) -> List[Tuple[Miller, Array]]:
    """Midplane ∩ cube polygons for every member of cubic ``{hkl}``.

    Each entry is ``((h, k, l), vertices)`` with ``vertices`` shape ``(N, 3)``.
    Planes that miss the cube (should not happen for midplanes of {100}/{110}/
    {111}) are omitted.
    """
    center = plane_point_on_cubic_midplane(hkl, a)
    out: List[Tuple[Miller, Array]] = []
    for member in cubic_plane_family(hkl, include_opposite=include_opposite):
        # Use the signed member for the normal so opposite faces differ when requested.
        normal = np.array(member, dtype=float)
        poly = cube_plane_intersection(normal, center, a)
        if poly.shape[0] >= 3:
            out.append((member, poly))
    return out
