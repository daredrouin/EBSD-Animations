"""Blender-agnostic crystallography helpers for EBSD teaching animations."""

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
    "Lattice",
    "bcc_atom_positions",
    "cube_plane_intersection",
    "cubic_family_midplane_polygons",
    "cubic_lattice",
    "cubic_plane_family",
    "format_miller",
    "interplanar_spacing_cubic",
    "miller_plane_normal",
    "nearest_neighbor_bonds",
    "normalize_miller",
    "stereographic_projection",
    "unit_cell_edge_segments",
]
