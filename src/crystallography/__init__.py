"""Blender-agnostic crystallography helpers for EBSD teaching animations."""

from .grain_map import (
    GrainMap2D,
    GrainMapKeyframe,
    apply_strain,
    didactic_grain_colors,
    grow_grains,
    growth_demo_timeline,
    nucleate_grains,
    random_grain_map,
    sample_timeline,
    shrink_grains,
    strain_demo_timeline,
    tessellate,
)
from .lattice import (
    Lattice,
    bcc_atom_positions,
    cubic_lattice,
    nearest_neighbor_bonds,
    unit_cell_edge_segments,
)
from .miller import (
    cube_plane_intersection,
    cubic_family_midplane_polygons,
    cubic_plane_family,
    format_miller,
    interplanar_spacing_cubic,
    miller_plane_normal,
    normalize_miller,
)
from .projections import stereographic_projection

__all__ = [
    "GrainMap2D",
    "GrainMapKeyframe",
    "Lattice",
    "apply_strain",
    "bcc_atom_positions",
    "cube_plane_intersection",
    "cubic_family_midplane_polygons",
    "cubic_lattice",
    "cubic_plane_family",
    "didactic_grain_colors",
    "format_miller",
    "grow_grains",
    "growth_demo_timeline",
    "interplanar_spacing_cubic",
    "miller_plane_normal",
    "nearest_neighbor_bonds",
    "normalize_miller",
    "nucleate_grains",
    "random_grain_map",
    "sample_timeline",
    "shrink_grains",
    "stereographic_projection",
    "strain_demo_timeline",
    "tessellate",
    "unit_cell_edge_segments",
]
