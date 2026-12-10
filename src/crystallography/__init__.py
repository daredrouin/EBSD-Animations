"""Blender-agnostic crystallography helpers for EBSD teaching animations."""

from .lattice import (
    Lattice,
    bcc_atom_positions,
    cubic_lattice,
    nearest_neighbor_bonds,
    unit_cell_edge_segments,
)
from .miller import miller_plane_normal, normalize_miller
from .projections import stereographic_projection

__all__ = [
    "Lattice",
    "bcc_atom_positions",
    "cubic_lattice",
    "miller_plane_normal",
    "nearest_neighbor_bonds",
    "normalize_miller",
    "stereographic_projection",
    "unit_cell_edge_segments",
]
