"""Blender-agnostic crystallography helpers for EBSD teaching animations."""

from .lattice import (
    Lattice,
    bcc_atom_positions,
    bcc_nearest_neighbor_distance,
    bcc_shell_positions,
    bcc_supercell_positions,
    cubic_lattice,
    nearest_neighbor_bonds,
    rotation_matrix,
    transform_points,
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
    "bcc_nearest_neighbor_distance",
    "bcc_shell_positions",
    "bcc_supercell_positions",
    "cube_plane_intersection",
    "cubic_family_midplane_polygons",
    "cubic_lattice",
    "cubic_plane_family",
    "format_miller",
    "interplanar_spacing_cubic",
    "miller_plane_normal",
    "nearest_neighbor_bonds",
    "normalize_miller",
    "rotation_matrix",
    "stereographic_projection",
    "transform_points",
    "unit_cell_edge_segments",
]
