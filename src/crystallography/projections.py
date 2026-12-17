"""Orientation-space projections for didactic pole figures.

Stereographic and Lambert azimuthal equal-area projections map 3D directions
(plane normals or crystal directions) onto a 2D disk. Both conventions place
the equator on the unit circle so teaching overlays share the same rim.
"""

from __future__ import annotations

from typing import Iterable, List, Literal, Sequence, Tuple

import numpy as np

from .miller import Miller, cubic_plane_family, normalize_miller

Array = np.ndarray
ProjectionKind = Literal["stereographic", "equal_area"]
Hemisphere = Literal["upper", "lower", "both"]


def _unit_vectors(vectors: Array) -> Array:
    v = np.asarray(vectors, dtype=float)
    if v.shape[-1] != 3:
        raise ValueError("vectors must have final dimension 3")
    norms = np.linalg.norm(v, axis=-1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("zero-length vectors cannot be projected")
    return v / norms


def _apply_hemisphere(u: Array, hemisphere: str) -> Array:
    if hemisphere == "upper":
        flip = u[..., 2] < 0
        return np.where(flip[..., None], -u, u)
    if hemisphere == "lower":
        flip = u[..., 2] > 0
        return np.where(flip[..., None], -u, u)
    if hemisphere == "both":
        return u
    raise ValueError("hemisphere must be 'upper', 'lower', or 'both'")


def stereographic_projection(
    vectors: Array,
    *,
    hemisphere: Hemisphere = "upper",
) -> Array:
    """Project 3D direction vectors to the stereographic plane (x, y).

    Parameters
    ----------
    vectors:
        Array of shape (..., 3). Need not be unit length.
    hemisphere:
        ``\"upper\"`` keeps z >= 0 (southern vectors are flipped before
        projection). ``\"lower\"`` keeps z <= 0. ``\"both\"`` projects as-is
        and may place points at infinity for z == -1.

    Returns
    -------
    Array of shape (..., 2) with stereographic coordinates. Points with
    projection pole singularity (denominator ~ 0) become NaN. The equator
    maps to the unit circle.
    """
    u = _apply_hemisphere(_unit_vectors(vectors), hemisphere)
    denom = 1.0 + u[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        x = u[..., 0] / denom
        y = u[..., 1] / denom
    out = np.stack([x, y], axis=-1)
    out[~np.isfinite(out)] = np.nan
    return out


def equal_area_projection(
    vectors: Array,
    *,
    hemisphere: Hemisphere = "upper",
) -> Array:
    """Lambert azimuthal equal-area projection to the plane (x, y).

    Uses the unit-disk normalization common in materials teaching overlays:
    ``(x, y) = (u_x, u_y) / sqrt(1 + u_z)`` after hemisphere folding. The
    equator maps to the unit circle, matching :func:`stereographic_projection`.
    """
    u = _apply_hemisphere(_unit_vectors(vectors), hemisphere)
    denom = np.sqrt(np.clip(1.0 + u[..., 2], 0.0, None))
    with np.errstate(divide="ignore", invalid="ignore"):
        x = u[..., 0] / denom
        y = u[..., 1] / denom
    out = np.stack([x, y], axis=-1)
    out[~np.isfinite(out)] = np.nan
    return out


def project_directions(
    vectors: Array,
    *,
    kind: ProjectionKind = "stereographic",
    hemisphere: Hemisphere = "upper",
) -> Array:
    """Project directions with either stereographic or equal-area mapping."""
    if kind == "stereographic":
        return stereographic_projection(vectors, hemisphere=hemisphere)
    if kind == "equal_area":
        return equal_area_projection(vectors, hemisphere=hemisphere)
    raise ValueError("kind must be 'stereographic' or 'equal_area'")


def pole_figure_rim(n_points: int = 128) -> Array:
    """Closed unit-circle polyline for a pole-figure outer rim, shape (N, 2)."""
    if n_points < 3:
        raise ValueError("n_points must be >= 3")
    theta = np.linspace(0.0, 2.0 * np.pi, n_points, endpoint=False)
    pts = np.column_stack([np.cos(theta), np.sin(theta)])
    return np.vstack([pts, pts[:1]])


def cubic_plane_family_poles(
    hkl: Sequence[int],
    *,
    kind: ProjectionKind = "stereographic",
    hemisphere: Hemisphere = "upper",
    include_opposite: bool = True,
    unique: bool = True,
    atol: float = 1e-9,
) -> List[Tuple[Miller, Array]]:
    """Stereographic / equal-area poles for cubic ``{hkl}`` plane normals.

    Each entry is ``((h, k, l), xy)`` with ``xy`` shape ``(2,)``. With
    ``unique=True`` (default), poles that collapse to the same projected
    point after hemisphere folding are deduplicated (typical teaching pole
    figure). Set ``unique=False`` to keep one entry per family member.
    """
    members = cubic_plane_family(hkl, include_opposite=include_opposite)
    # Prefer the signed member as the normal so opposite faces stay distinct
    # before hemisphere folding.
    signed_normals = np.array(members, dtype=float)
    signed_normals /= np.linalg.norm(signed_normals, axis=-1, keepdims=True)
    pts = project_directions(signed_normals, kind=kind, hemisphere=hemisphere)

    out: List[Tuple[Miller, Array]] = []
    seen: List[Array] = []
    for member, xy in zip(members, pts):
        if not np.all(np.isfinite(xy)):
            continue
        if unique and any(np.allclose(xy, prev, atol=atol) for prev in seen):
            continue
        seen.append(xy)
        out.append((normalize_miller(member) if not include_opposite else member, xy.copy()))
    return out


def cubic_families_pole_dict(
    families: Iterable[Sequence[int]],
    *,
    kind: ProjectionKind = "stereographic",
    hemisphere: Hemisphere = "upper",
    include_opposite: bool = True,
    unique: bool = True,
) -> dict[Miller, List[Tuple[Miller, Array]]]:
    """Map each prototype ``(h,k,l)`` to its projected family poles."""
    result: dict[Miller, List[Tuple[Miller, Array]]] = {}
    for proto in families:
        key = normalize_miller(proto)
        result[key] = cubic_plane_family_poles(
            key,
            kind=kind,
            hemisphere=hemisphere,
            include_opposite=include_opposite,
            unique=unique,
        )
    return result
