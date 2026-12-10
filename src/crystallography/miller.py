"""Miller-index helpers for plane normals (cubic crystals first)."""

from __future__ import annotations

import math
from typing import Iterable, Sequence, Tuple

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
