"""Orientation-space projections (stereographic first) for pole figures."""

from __future__ import annotations

import numpy as np

Array = np.ndarray


def stereographic_projection(
    vectors: Array,
    *,
    hemisphere: str = "upper",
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
    projection pole singularity (denominator ~ 0) become NaN.
    """
    v = np.asarray(vectors, dtype=float)
    if v.shape[-1] != 3:
        raise ValueError("vectors must have final dimension 3")

    norms = np.linalg.norm(v, axis=-1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("zero-length vectors cannot be projected")
    u = v / norms

    if hemisphere == "upper":
        flip = u[..., 2] < 0
        u = np.where(flip[..., None], -u, u)
    elif hemisphere == "lower":
        flip = u[..., 2] > 0
        u = np.where(flip[..., None], -u, u)
    elif hemisphere != "both":
        raise ValueError("hemisphere must be 'upper', 'lower', or 'both'")

    denom = 1.0 + u[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        x = u[..., 0] / denom
        y = u[..., 1] / denom
    out = np.stack([x, y], axis=-1)
    out[~np.isfinite(out)] = np.nan
    return out
