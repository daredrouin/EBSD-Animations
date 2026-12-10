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
from .projections import (
    cubic_families_pole_dict,
    cubic_plane_family_poles,
    equal_area_projection,
    pole_figure_rim,
    project_directions,
    stereographic_projection,
)

__all__ = [
    "Lattice",
    "bcc_atom_positions",
    "cube_plane_intersection",
    "cubic_families_pole_dict",
    "cubic_family_midplane_polygons",
    "cubic_lattice",
    "cubic_plane_family",
    "cubic_plane_family_poles",
    "equal_area_projection",
    "format_miller",
    "interplanar_spacing_cubic",
    "miller_plane_normal",
    "nearest_neighbor_bonds",
    "normalize_miller",
    "pole_figure_rim",
    "project_directions",
    "stereographic_projection",
    "unit_cell_edge_segments",
]
