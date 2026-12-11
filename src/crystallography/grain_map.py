"""2D polycrystalline grain-map helpers for didactic process animations.

Teaching visualization only — approximate morphology driven by simple
parameter timelines, not materials-accurate FEA or Monte Carlo Potts models.

Core representation
-------------------
A ``GrainMap2D`` holds seed points (one per grain), optional site weights
(additively weighted Voronoi / power-diagram style growth), optional
orientation angles for flat didactic colors, and a rectangular domain.

Operators
---------
- ``tessellate`` — clip Voronoi (or weighted) cells to the domain
- ``grow_grains`` — bump selected grain weights so boundaries migrate
- ``apply_strain`` — affine stretch of seeds (swaging / drawing schematic)
- ``nucleate_grains`` — drop new seeds (recrystallization)
- ``sample_timeline`` — interpolate keyframes for scripted demos
- ``sample_recrystallization`` — deformed parents → nuclei → growth sequence
- ``sample_swaging_drawing`` — annealed → elongate along drawing axis
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Iterable, Sequence

import numpy as np

ArrayLike = np.ndarray | Sequence[float] | Sequence[Sequence[float]]


# ---------------------------------------------------------------------------
# Geometry primitives
# ---------------------------------------------------------------------------


def _as_seeds(seeds: ArrayLike) -> np.ndarray:
    arr = np.asarray(seeds, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"seeds must have shape (N, 2); got {arr.shape}")
    if arr.shape[0] < 1:
        raise ValueError("need at least one seed")
    return arr


def _as_weights(weights: ArrayLike | None, n: int) -> np.ndarray:
    if weights is None:
        return np.zeros(n, dtype=float)
    arr = np.asarray(weights, dtype=float).reshape(-1)
    if arr.shape[0] != n:
        raise ValueError(f"weights length {arr.shape[0]} != number of seeds {n}")
    return arr


def _bbox_polygon(width: float, height: float) -> np.ndarray:
    """Closed-open rectangle polygon as (4, 2) CCW vertices."""
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")
    return np.array(
        [
            [0.0, 0.0],
            [width, 0.0],
            [width, height],
            [0.0, height],
        ],
        dtype=float,
    )


def clip_polygon_halfplane(
    polygon: np.ndarray,
    point: ArrayLike,
    inward_normal: ArrayLike,
    *,
    eps: float = 1e-9,
) -> np.ndarray:
    """Sutherland–Hodgman clip of a polygon against a closed half-plane.

    Keeps the side where ``dot(x - point, inward_normal) >= 0``.
    Returns an (M, 2) array (possibly empty).
    """
    poly = np.asarray(polygon, dtype=float)
    if poly.size == 0:
        return poly.reshape(0, 2)
    if poly.ndim != 2 or poly.shape[1] != 2:
        raise ValueError("polygon must be (N, 2)")

    p0 = np.asarray(point, dtype=float).reshape(2)
    n = np.asarray(inward_normal, dtype=float).reshape(2)
    n_norm = float(np.linalg.norm(n))
    if n_norm < eps:
        return poly.copy()
    n = n / n_norm

    def inside(pt: np.ndarray) -> bool:
        return float(np.dot(pt - p0, n)) >= -eps

    def intersection(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        ab = b - a
        denom = float(np.dot(ab, n))
        if abs(denom) < eps:
            return a.copy()
        t = float(np.dot(p0 - a, n)) / denom
        t = min(1.0, max(0.0, t))
        return a + t * ab

    output: list[np.ndarray] = []
    prev = poly[-1]
    prev_in = inside(prev)
    for curr in poly:
        curr_in = inside(curr)
        if curr_in:
            if not prev_in:
                output.append(intersection(prev, curr))
            output.append(curr.copy())
        elif prev_in:
            output.append(intersection(prev, curr))
        prev = curr
        prev_in = curr_in

    if not output:
        return np.zeros((0, 2), dtype=float)
    return np.asarray(output, dtype=float)


def polygon_area(polygon: np.ndarray) -> float:
    """Signed polygon area (positive for CCW)."""
    poly = np.asarray(polygon, dtype=float)
    if len(poly) < 3:
        return 0.0
    x = poly[:, 0]
    y = poly[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def polygon_centroid(polygon: np.ndarray) -> np.ndarray:
    poly = np.asarray(polygon, dtype=float)
    if len(poly) < 3:
        if len(poly) == 0:
            return np.zeros(2, dtype=float)
        return np.mean(poly, axis=0)
    area = polygon_area(poly)
    if abs(area) < 1e-14:
        return np.mean(poly, axis=0)
    x = poly[:, 0]
    y = poly[:, 1]
    x_next = np.roll(x, -1)
    y_next = np.roll(y, -1)
    cross = x * y_next - x_next * y
    cx = float(np.sum((x + x_next) * cross)) / (6.0 * area)
    cy = float(np.sum((y + y_next) * cross)) / (6.0 * area)
    return np.array([cx, cy], dtype=float)


def orientation_color(angle_rad: float) -> tuple[float, float, float, float]:
    """Map a scalar orientation angle to a flat didactic RGBA color (HSV-like)."""
    # Wrap to [0, 1)
    h = (float(angle_rad) / (2.0 * np.pi)) % 1.0
    s = 0.55
    v = 0.88
    i = int(h * 6.0) % 6
    f = h * 6.0 - int(h * 6.0)
    p = v * (1.0 - s)
    q = v * (1.0 - f * s)
    t = v * (1.0 - (1.0 - f) * s)
    if i == 0:
        r, g, b = v, t, p
    elif i == 1:
        r, g, b = q, v, p
    elif i == 2:
        r, g, b = p, v, t
    elif i == 3:
        r, g, b = p, q, v
    elif i == 4:
        r, g, b = t, p, v
    else:
        r, g, b = v, p, q
    return (float(r), float(g), float(b), 1.0)


def didactic_grain_colors(orientations: ArrayLike) -> list[tuple[float, float, float, float]]:
    angles = np.asarray(orientations, dtype=float).reshape(-1)
    return [orientation_color(a) for a in angles]


# ---------------------------------------------------------------------------
# Grain map
# ---------------------------------------------------------------------------


@dataclass
class GrainMap2D:
    """Schematic 2D polycrystalline map (seeds + optional weights/orientations)."""

    width: float
    height: float
    seeds: np.ndarray
    grain_ids: np.ndarray
    weights: np.ndarray = field(default_factory=lambda: np.zeros(0))
    orientations: np.ndarray = field(default_factory=lambda: np.zeros(0))

    def __post_init__(self) -> None:
        self.seeds = _as_seeds(self.seeds)
        n = self.seeds.shape[0]
        self.grain_ids = np.asarray(self.grain_ids, dtype=int).reshape(-1)
        if self.grain_ids.shape[0] != n:
            raise ValueError("grain_ids length must match seeds")
        if self.weights.size == 0:
            self.weights = np.zeros(n, dtype=float)
        else:
            self.weights = _as_weights(self.weights, n)
        if self.orientations.size == 0:
            # Spread hues evenly for a colorful didactic map
            self.orientations = (2.0 * np.pi * np.arange(n) / max(n, 1)).astype(float)
        else:
            self.orientations = np.asarray(self.orientations, dtype=float).reshape(-1)
            if self.orientations.shape[0] != n:
                raise ValueError("orientations length must match seeds")
        if self.width <= 0 or self.height <= 0:
            raise ValueError("width and height must be positive")

    @property
    def n_grains(self) -> int:
        return int(self.seeds.shape[0])

    def copy(self) -> "GrainMap2D":
        return GrainMap2D(
            width=self.width,
            height=self.height,
            seeds=self.seeds.copy(),
            grain_ids=self.grain_ids.copy(),
            weights=self.weights.copy(),
            orientations=self.orientations.copy(),
        )


def random_grain_map(
    n_grains: int,
    width: float = 1.0,
    height: float = 1.0,
    *,
    seed: int = 0,
    margin: float = 0.05,
) -> GrainMap2D:
    """Generate a random seed set for a didactic polycrystalline map."""
    if n_grains < 1:
        raise ValueError("n_grains must be >= 1")
    rng = np.random.default_rng(seed)
    lo_x, hi_x = margin * width, (1.0 - margin) * width
    lo_y, hi_y = margin * height, (1.0 - margin) * height
    seeds = np.column_stack(
        [
            rng.uniform(lo_x, hi_x, size=n_grains),
            rng.uniform(lo_y, hi_y, size=n_grains),
        ]
    )
    orientations = rng.uniform(0.0, 2.0 * np.pi, size=n_grains)
    return GrainMap2D(
        width=width,
        height=height,
        seeds=seeds,
        grain_ids=np.arange(n_grains, dtype=int),
        orientations=orientations,
    )


def voronoi_cell(
    seed_index: int,
    seeds: ArrayLike,
    width: float,
    height: float,
    *,
    weights: ArrayLike | None = None,
) -> np.ndarray:
    """Compute one (optionally additively weighted) Voronoi cell clipped to the box.

    For weights ``w``, site ``i`` owns points ``x`` where
    ``|x - s_i|^2 - w_i <= |x - s_j|^2 - w_j`` for all ``j``.
    The bisector between ``i`` and ``j`` is the line
    ``2(s_j - s_i)·x = |s_j|^2 - |s_i|^2 - (w_j - w_i)``.
    """
    pts = _as_seeds(seeds)
    n = pts.shape[0]
    if not 0 <= seed_index < n:
        raise IndexError("seed_index out of range")
    w = _as_weights(weights, n)
    poly = _bbox_polygon(width, height)
    si = pts[seed_index]
    wi = w[seed_index]

    for j in range(n):
        if j == seed_index:
            continue
        sj = pts[j]
        wj = w[j]
        diff = sj - si
        diff_norm = float(np.linalg.norm(diff))
        if diff_norm < 1e-12:
            # Coincident seeds: keep the lower index (deterministic tie-break)
            if j < seed_index:
                return np.zeros((0, 2), dtype=float)
            continue
        # Midpoint of ordinary Voronoi, shifted by weight difference along the join.
        # Derived from |x-si|^2 - wi = |x-sj|^2 - wj.
        mid = 0.5 * (si + sj) - 0.5 * ((wj - wi) / (diff_norm**2)) * diff
        # Inward normal points toward site i (away from j)
        inward = si - sj
        poly = clip_polygon_halfplane(poly, mid, inward)
        if len(poly) < 3:
            return np.zeros((0, 2), dtype=float)
    return poly


def tessellate(grain_map: GrainMap2D) -> list[dict]:
    """Return per-grain cell dicts: id, polygon (M,2), area, centroid, color, orientation."""
    cells: list[dict] = []
    colors = didactic_grain_colors(grain_map.orientations)
    for i in range(grain_map.n_grains):
        poly = voronoi_cell(
            i,
            grain_map.seeds,
            grain_map.width,
            grain_map.height,
            weights=grain_map.weights,
        )
        area = abs(polygon_area(poly)) if len(poly) >= 3 else 0.0
        centroid = polygon_centroid(poly) if len(poly) else grain_map.seeds[i].copy()
        cells.append(
            {
                "grain_id": int(grain_map.grain_ids[i]),
                "index": i,
                "polygon": poly,
                "area": area,
                "centroid": centroid,
                "color": colors[i],
                "orientation": float(grain_map.orientations[i]),
                "weight": float(grain_map.weights[i]),
                "seed": grain_map.seeds[i].copy(),
            }
        )
    return cells


def grain_boundary_segments(cells: Sequence[dict], *, min_length: float = 1e-6) -> list[np.ndarray]:
    """Collect unique edge segments from tessellated cell polygons (for drawing GBs)."""
    seen: set[tuple[tuple[float, float], tuple[float, float]]] = set()
    segments: list[np.ndarray] = []
    quant = 1e6  # quantize to merge nearly identical endpoints

    def key_pt(p: np.ndarray) -> tuple[float, float]:
        return (round(float(p[0]) * quant) / quant, round(float(p[1]) * quant) / quant)

    for cell in cells:
        poly = np.asarray(cell["polygon"], dtype=float)
        if len(poly) < 2:
            continue
        for i in range(len(poly)):
            a = poly[i]
            b = poly[(i + 1) % len(poly)]
            if float(np.linalg.norm(b - a)) < min_length:
                continue
            ka, kb = key_pt(a), key_pt(b)
            edge = (ka, kb) if ka <= kb else (kb, ka)
            if edge in seen:
                continue
            # Skip pure domain-boundary edges (axis-aligned on the outer box)
            # — keep them; didactic maps often show a frame. Caller can filter.
            seen.add(edge)
            segments.append(np.vstack([a, b]))
    return segments


# ---------------------------------------------------------------------------
# Process operators (approximate / schematic)
# ---------------------------------------------------------------------------


def grow_grains(
    grain_map: GrainMap2D,
    *,
    growth: ArrayLike | None = None,
    grow_ids: Iterable[int] | None = None,
    amount: float = 0.02,
) -> GrainMap2D:
    """Increase site weights so selected grains expand (schematic grain growth).

    Parameters
    ----------
    growth
        Per-grain weight increments (length N). Overrides ``grow_ids``/``amount``.
    grow_ids
        Grain IDs to grow by ``amount`` each when ``growth`` is omitted.
    amount
        Default weight bump for each id in ``grow_ids``.
    """
    out = grain_map.copy()
    if growth is not None:
        delta = np.asarray(growth, dtype=float).reshape(-1)
        if delta.shape[0] != out.n_grains:
            raise ValueError("growth length must match number of grains")
        out.weights = out.weights + delta
        return out

    if grow_ids is None:
        # Default didactic choice: grow the largest current cells a bit more
        cells = tessellate(out)
        areas = np.array([c["area"] for c in cells], dtype=float)
        if areas.sum() <= 0:
            return out
        # Top third by area
        order = np.argsort(areas)
        n_grow = max(1, out.n_grains // 3)
        grow_idx = order[-n_grow:]
        out.weights[grow_idx] += float(amount)
        return out

    id_set = {int(g) for g in grow_ids}
    for i, gid in enumerate(out.grain_ids):
        if int(gid) in id_set:
            out.weights[i] += float(amount)
    return out


def apply_strain(
    grain_map: GrainMap2D,
    *,
    stretch_x: float = 1.0,
    stretch_y: float = 1.0,
    origin: ArrayLike | None = None,
    keep_bounds: bool = True,
) -> GrainMap2D:
    """Affine stretch of seeds (schematic process operator).

    When ``keep_bounds`` is True the domain size is unchanged and seeds that
    leave the box are clamped — a teaching shorthand for material leaving the
    field of view under drawing strain.

    Note: Euclidean Voronoi *cell* aspect ratio moves opposite to seed
    spacing. For drawing-axis grain elongation along +x, prefer
    ``sample_swaging_drawing`` (or invert morphology factors before calling
    this helper).
    """
    if stretch_x <= 0 or stretch_y <= 0:
        raise ValueError("stretch factors must be positive")
    out = grain_map.copy()
    if origin is None:
        origin_arr = np.array([0.5 * out.width, 0.5 * out.height], dtype=float)
    else:
        origin_arr = np.asarray(origin, dtype=float).reshape(2)

    centered = out.seeds - origin_arr
    centered[:, 0] *= float(stretch_x)
    centered[:, 1] *= float(stretch_y)
    out.seeds = centered + origin_arr

    if keep_bounds:
        out.seeds[:, 0] = np.clip(out.seeds[:, 0], 1e-6, out.width - 1e-6)
        out.seeds[:, 1] = np.clip(out.seeds[:, 1], 1e-6, out.height - 1e-6)
    else:
        out.width = out.width * float(stretch_x)
        out.height = out.height * float(stretch_y)
        # Re-origin seeds into the new box from (0,0) — origin was pre-stretch center
        # After scaling bounds from corner (0,0):
        out.seeds = out.seeds  # already stretched about origin; if origin was center,
        # for corner-anchored teaching maps prefer origin=(0,0).
    return out


def nucleate_grains(
    grain_map: GrainMap2D,
    positions: ArrayLike,
    *,
    orientations: ArrayLike | None = None,
    weight: float = 0.0,
) -> GrainMap2D:
    """Insert new grains (recrystallization nucleation stub)."""
    new_seeds = _as_seeds(positions)
    k = new_seeds.shape[0]
    out = grain_map.copy()
    next_id = int(out.grain_ids.max()) + 1 if out.n_grains else 0
    new_ids = np.arange(next_id, next_id + k, dtype=int)
    if orientations is None:
        rng = np.random.default_rng(next_id + 17)
        new_ori = rng.uniform(0.0, 2.0 * np.pi, size=k)
    else:
        new_ori = np.asarray(orientations, dtype=float).reshape(-1)
        if new_ori.shape[0] != k:
            raise ValueError("orientations length must match new positions")
    out.seeds = np.vstack([out.seeds, new_seeds])
    out.grain_ids = np.concatenate([out.grain_ids, new_ids])
    out.weights = np.concatenate([out.weights, np.full(k, float(weight))])
    out.orientations = np.concatenate([out.orientations, new_ori])
    return out


def shrink_grains(
    grain_map: GrainMap2D,
    *,
    shrink_ids: Iterable[int],
    amount: float = 0.02,
) -> GrainMap2D:
    """Decrease site weights so selected grains shrink (companion to growth)."""
    out = grain_map.copy()
    id_set = {int(g) for g in shrink_ids}
    for i, gid in enumerate(out.grain_ids):
        if int(gid) in id_set:
            out.weights[i] -= float(amount)
    return out


# ---------------------------------------------------------------------------
# Parameter timeline
# ---------------------------------------------------------------------------


@dataclass
class GrainMapKeyframe:
    """One timeline sample: blendable growth weights + optional strain."""

    t: float
    weight_delta: np.ndarray | None = None
    stretch_x: float = 1.0
    stretch_y: float = 1.0
    label: str = ""


def _lerp(a: float, b: float, u: float) -> float:
    return (1.0 - u) * a + u * b


def sample_timeline(
    base: GrainMap2D,
    keyframes: Sequence[GrainMapKeyframe],
    t: float,
) -> tuple[GrainMap2D, str]:
    """Interpolate a schematic process timeline and return ``(map, label)``.

    Keyframes are sorted by ``t``. Between keys we linearly interpolate
    per-grain ``weight_delta`` and stretch factors, then apply them to a
    copy of ``base`` (strain after growth weights).
    """
    if not keyframes:
        return base.copy(), ""
    keys = sorted(keyframes, key=lambda k: k.t)
    if t <= keys[0].t:
        return _apply_keyframe(base, keys[0]), keys[0].label
    if t >= keys[-1].t:
        return _apply_keyframe(base, keys[-1]), keys[-1].label

    for i in range(len(keys) - 1):
        k0, k1 = keys[i], keys[i + 1]
        if k0.t <= t <= k1.t:
            span = k1.t - k0.t
            u = 0.0 if span <= 1e-12 else (t - k0.t) / span
            blended = _blend_keyframes(k0, k1, u)
            return _apply_keyframe(base, blended), blended.label
    return base.copy(), ""


def _blend_keyframes(k0: GrainMapKeyframe, k1: GrainMapKeyframe, u: float) -> GrainMapKeyframe:
    w0 = k0.weight_delta
    w1 = k1.weight_delta
    if w0 is None and w1 is None:
        w = None
    else:
        if w0 is None:
            w0 = np.zeros_like(w1, dtype=float)
        if w1 is None:
            w1 = np.zeros_like(w0, dtype=float)
        w = (1.0 - u) * np.asarray(w0, dtype=float) + u * np.asarray(w1, dtype=float)
    label = k0.label if u < 0.5 else k1.label
    return GrainMapKeyframe(
        t=_lerp(k0.t, k1.t, u),
        weight_delta=w,
        stretch_x=_lerp(k0.stretch_x, k1.stretch_x, u),
        stretch_y=_lerp(k0.stretch_y, k1.stretch_y, u),
        label=label,
    )


def _apply_keyframe(base: GrainMap2D, key: GrainMapKeyframe) -> GrainMap2D:
    out = base.copy()
    if key.weight_delta is not None:
        delta = np.asarray(key.weight_delta, dtype=float).reshape(-1)
        if delta.shape[0] != out.n_grains:
            raise ValueError("weight_delta length must match base grain count")
        out.weights = out.weights + delta
    if key.stretch_x != 1.0 or key.stretch_y != 1.0:
        out = apply_strain(out, stretch_x=key.stretch_x, stretch_y=key.stretch_y)
    return out


def growth_demo_timeline(n_grains: int, *, grow_fraction: float = 0.35) -> list[GrainMapKeyframe]:
    """Preset timeline: hold → mild growth of the first ~fraction of grains → hold."""
    n_grow = max(1, int(round(n_grains * grow_fraction)))
    delta = np.zeros(n_grains, dtype=float)
    # Prefer growing lower-index grains; demos pair this with a fixed RNG map
    # where large cells are not guaranteed — weights alone drive morphology.
    delta[:n_grow] = 0.08
    return [
        GrainMapKeyframe(t=0.0, weight_delta=np.zeros(n_grains), label="polycrystal"),
        GrainMapKeyframe(t=0.25, weight_delta=np.zeros(n_grains), label="polycrystal"),
        GrainMapKeyframe(t=0.85, weight_delta=delta, label="grain growth (schematic)"),
        GrainMapKeyframe(t=1.0, weight_delta=delta, label="grain growth (schematic)"),
    ]


def strain_demo_timeline(n_grains: int) -> list[GrainMapKeyframe]:
    """Preset timeline: hold → elongate cells in x / shrink in y (drawing schematic).

    Keyframe ``stretch_*`` values are seed factors for ``apply_strain``. Euclidean
    Voronoi cell aspect moves opposite to seed spacing, so seeds are compressed
    in x / expanded in y to produce horizontal (drawing-axis) grain elongation.
    """
    zero = np.zeros(n_grains, dtype=float)
    # Morphology target ~ (1.8, 0.55) → seed factors (1/1.8, 1/0.55)
    seed_sx, seed_sy = 1.0 / 1.8, 1.0 / 0.55
    return [
        GrainMapKeyframe(t=0.0, weight_delta=zero, stretch_x=1.0, stretch_y=1.0, label="annealed"),
        GrainMapKeyframe(t=0.2, weight_delta=zero, stretch_x=1.0, stretch_y=1.0, label="annealed"),
        GrainMapKeyframe(
            t=0.9,
            weight_delta=zero,
            stretch_x=seed_sx,
            stretch_y=seed_sy,
            label="drawing strain (schematic)",
        ),
        GrainMapKeyframe(
            t=1.0,
            weight_delta=zero,
            stretch_x=seed_sx,
            stretch_y=seed_sy,
            label="drawing strain (schematic)",
        ),
    ]


# ---------------------------------------------------------------------------
# Swaging / hand-drawing strain (schematic morphology)
# ---------------------------------------------------------------------------

# Normalized timeline beats for VO / Blender demos (t in [0, 1]).
SWAGE_T_ANNEALED_HOLD = 0.22
SWAGE_T_DRAW_START = 0.28
SWAGE_T_DRAW_END = 0.82
SWAGE_T_HOLD_END = 1.0


def annealed_polycrystal_map(
    n_grains: int = 26,
    *,
    width: float = 1.6,
    height: float = 1.0,
    seed: int = 21,
) -> GrainMap2D:
    """Equiaxed starting polycrystal for drawing / swaging demos."""
    return random_grain_map(
        n_grains,
        width=width,
        height=height,
        seed=seed,
        margin=0.06,
    )


def sample_swaging_drawing(
    t: float,
    *,
    n_grains: int = 26,
    width: float = 1.6,
    height: float = 1.0,
    seed: int = 21,
    stretch_x_final: float = 2.0,
    stretch_y_final: float = 0.48,
    mild_shrink: bool = True,
    shrink_fraction: float = 0.3,
    shrink_amount: float = 0.035,
) -> tuple[GrainMap2D, str]:
    """Schematic swaging / hand-drawing morphology at normalized time ``t`` in [0, 1].

    Beats (teaching labels, not constitutive models):
    - annealed / equiaxed polycrystal
    - drawing strain — grains elongate along the drawing axis (x)
    - elongated hold (optional mild shrink of some grains)

    ``stretch_x_final`` / ``stretch_y_final`` describe the *desired cell*
    aspect change (drawing-axis elongation / transverse shrink). Because
    Euclidean Voronoi cell aspect moves opposite to seed spacing, those
    morphology factors are inverted before ``apply_strain``.

    Uses ``apply_strain`` (+ optional ``shrink_grains``) — approximate morphology only.
    """
    t = float(np.clip(t, 0.0, 1.0))
    base = annealed_polycrystal_map(
        n_grains,
        width=width,
        height=height,
        seed=seed,
    )

    if t < SWAGE_T_DRAW_START:
        return base, "annealed polycrystal"

    span = max(SWAGE_T_DRAW_END - SWAGE_T_DRAW_START, 1e-9)
    u = min(1.0, max(0.0, (t - SWAGE_T_DRAW_START) / span))
    # Smoothstep for gentler VO pacing
    u_ease = u * u * (3.0 - 2.0 * u)
    morph_sx = 1.0 + (float(stretch_x_final) - 1.0) * u_ease
    morph_sy = 1.0 + (float(stretch_y_final) - 1.0) * u_ease
    # Invert for Voronoi seeds so cells elongate along +x (drawing axis).
    seed_sx = 1.0 / morph_sx
    seed_sy = 1.0 / morph_sy
    out = apply_strain(base, stretch_x=seed_sx, stretch_y=seed_sy)

    if mild_shrink and u_ease > 0.35:
        # Mild weight drop on a deterministic subset — teaching cue that some
        # grains thin / lose area under drawing, not a volume-conserving FEA.
        n_shrink = max(1, int(round(out.n_grains * float(shrink_fraction))))
        shrink_ids = [int(gid) for gid in out.grain_ids[:n_shrink]]
        # Ramp shrink with the second half of the draw
        shrink_u = min(1.0, max(0.0, (u_ease - 0.35) / 0.65))
        out = shrink_grains(out, shrink_ids=shrink_ids, amount=float(shrink_amount) * shrink_u)

    if u_ease >= 0.999:
        label = "elongated (swaging / drawing)"
    else:
        label = "drawing strain (schematic)"
    return out, label


def swaging_drawing_demo_sequence(
    n_samples: int = 12,
    **kwargs,
) -> list[tuple[float, GrainMap2D, str]]:
    """Discrete ``(t, map, label)`` samples for Blender visibility windows / tests."""
    if n_samples < 2:
        raise ValueError("n_samples must be >= 2")
    out: list[tuple[float, GrainMap2D, str]] = []
    for i in range(n_samples):
        t = i / (n_samples - 1)
        gmap, label = sample_swaging_drawing(t, **kwargs)
        out.append((t, gmap, label))
    return out


# ---------------------------------------------------------------------------
# Recrystallization (schematic morphology)
# ---------------------------------------------------------------------------

# Normalized timeline beats for VO / Blender demos (t in [0, 1]).
RX_T_PARENT_HOLD = 0.22
RX_T_NUCLEATE = 0.30
RX_T_GROW_START = 0.38
RX_T_GROW_END = 0.88


def recrystallization_nucleus_positions(
    parent: GrainMap2D,
    n_nuclei: int,
    *,
    seed: int = 0,
    margin: float = 0.08,
    min_sep: float = 0.12,
) -> np.ndarray:
    """Place new nuclei away from existing parent seeds (teaching placement)."""
    if n_nuclei < 1:
        raise ValueError("n_nuclei must be >= 1")
    rng = np.random.default_rng(seed)
    lo_x, hi_x = margin * parent.width, (1.0 - margin) * parent.width
    lo_y, hi_y = margin * parent.height, (1.0 - margin) * parent.height
    chosen: list[np.ndarray] = []
    existing = [parent.seeds[i].copy() for i in range(parent.n_grains)]
    attempts = 0
    max_attempts = max(500, n_nuclei * 80)
    while len(chosen) < n_nuclei and attempts < max_attempts:
        attempts += 1
        cand = np.array(
            [rng.uniform(lo_x, hi_x), rng.uniform(lo_y, hi_y)],
            dtype=float,
        )
        refs = existing + chosen
        if any(float(np.linalg.norm(cand - p)) < min_sep for p in refs):
            continue
        chosen.append(cand)
    if len(chosen) < n_nuclei:
        # Fallback: fill remaining without separation constraint
        while len(chosen) < n_nuclei:
            chosen.append(
                np.array(
                    [rng.uniform(lo_x, hi_x), rng.uniform(lo_y, hi_y)],
                    dtype=float,
                )
            )
    return np.vstack(chosen)


def deformed_parent_map(
    n_grains: int = 22,
    *,
    width: float = 1.6,
    height: float = 1.0,
    seed: int = 11,
    stretch_x: float = 1.55,
    stretch_y: float = 0.65,
) -> GrainMap2D:
    """Parent polycrystal elongated as a schematic deformed microstructure."""
    base = random_grain_map(
        n_grains,
        width=width,
        height=height,
        seed=seed,
        margin=0.06,
    )
    return apply_strain(base, stretch_x=stretch_x, stretch_y=stretch_y)


def sample_recrystallization(
    t: float,
    *,
    n_parent: int = 22,
    n_nuclei: int = 7,
    width: float = 1.6,
    height: float = 1.0,
    seed: int = 11,
    stretch_x: float = 1.55,
    stretch_y: float = 0.65,
) -> tuple[GrainMap2D, str]:
    """Schematic recrystallization morphology at normalized time ``t`` in [0, 1].

    Beats (teaching labels, not kinetics):
    - deformed parent grains
    - nuclei appear (tiny weighted sites)
    - nuclei grow / consume parents
    - recrystallized hold

    Uses ``nucleate_grains`` + weight bumps — approximate morphology only.
    """
    t = float(np.clip(t, 0.0, 1.0))
    parent = deformed_parent_map(
        n_parent,
        width=width,
        height=height,
        seed=seed,
        stretch_x=stretch_x,
        stretch_y=stretch_y,
    )

    if t < RX_T_NUCLEATE:
        return parent, "deformed parent grains"

    positions = recrystallization_nucleus_positions(
        parent,
        n_nuclei,
        seed=seed + 99,
        margin=0.08,
        min_sep=0.11,
    )
    rng = np.random.default_rng(seed + 17)
    # Distinct hues so new grains read as a new population
    orientations = rng.uniform(0.0, 2.0 * np.pi, size=n_nuclei)

    if t < RX_T_GROW_START:
        # Just nucleated: strongly negative weight → tiny cells that "appear"
        nuc_w = -0.10
        parent_delta = 0.0
        label = "nuclei appear"
    else:
        span = max(RX_T_GROW_END - RX_T_GROW_START, 1e-9)
        u = min(1.0, max(0.0, (t - RX_T_GROW_START) / span))
        # Smoothstep for gentler VO pacing
        u_ease = u * u * (3.0 - 2.0 * u)
        nuc_w = -0.10 + 0.28 * u_ease  # tiny → consuming
        parent_delta = -0.05 * u_ease
        if u_ease >= 0.999:
            label = "recrystallized (schematic)"
        else:
            label = "nuclei grow (schematic)"

    out = nucleate_grains(
        parent,
        positions,
        orientations=orientations,
        weight=float(nuc_w),
    )
    if parent_delta != 0.0:
        out.weights[: parent.n_grains] = out.weights[: parent.n_grains] + float(parent_delta)
    return out, label


def recrystallization_demo_sequence(
    n_samples: int = 12,
    **kwargs,
) -> list[tuple[float, GrainMap2D, str]]:
    """Discrete ``(t, map, label)`` samples for Blender visibility windows / tests."""
    if n_samples < 2:
        raise ValueError("n_samples must be >= 2")
    out: list[tuple[float, GrainMap2D, str]] = []
    for i in range(n_samples):
        t = i / (n_samples - 1)
        gmap, label = sample_recrystallization(t, **kwargs)
        out.append((t, gmap, label))
    return out
