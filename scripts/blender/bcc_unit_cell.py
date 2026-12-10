"""
BCC unit-cell didactic animation for Blender 4.2 LTS.

Builds atoms, cell edges, nearest-neighbor bonds, and a slow camera orbit.
Works with or without ``assets/template.blend`` (self-bootstraps scene setup).

Usage (from repo root)::

    # Preview / build scene only
    blender -b -P scripts/blender/bcc_unit_cell.py

    # With optional template
    blender -b assets/template.blend -P scripts/blender/bcc_unit_cell.py

    # Render animation + still
    blender -b -P scripts/blender/bcc_unit_cell.py -- --render

    # Still only
    blender -b -P scripts/blender/bcc_unit_cell.py -- --still
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import bpy

# Ensure scripts/blender is importable when launched via blender -P
_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from scene_utils import (
    add_fill,
    add_sun,
    clear_scene,
    configure_eevee_didactic,
    cylinder_between,
    ensure_camera,
    ensure_src_on_path,
    flat_material,
    look_at,
    parse_argv_after_double_dash,
    repo_root,
    setup_didactic_world,
    uv_sphere,
)

ensure_src_on_path()

from crystallography.lattice import (  # noqa: E402
    bcc_atom_positions,
    nearest_neighbor_bonds,
    unit_cell_edge_segments,
)

# --- didactic parameters ----------------------------------------------------
A = 1.0
ATOM_RADIUS = 0.12
EDGE_RADIUS = 0.018
BOND_RADIUS = 0.028
ORBIT_FRAMES = 72  # 3 seconds at 24 fps
CENTER = (0.5 * A, 0.5 * A, 0.5 * A)
ORBIT_RADIUS = 4.2
ORBIT_HEIGHT = 2.35

# Flat teaching palette (sRGB-ish floats for Principled Base Color)
COLOR_CORNER = (0.22, 0.45, 0.72, 1.0)  # steel blue
COLOR_CENTER = (0.85, 0.45, 0.18, 1.0)  # warm accent for body center
COLOR_EDGE = (0.35, 0.38, 0.42, 1.0)
COLOR_BOND = (0.55, 0.58, 0.62, 1.0)


def build_bcc_scene(*, include_bonds: bool = True) -> None:
    clear_scene(bpy)
    setup_didactic_world(bpy)
    configure_eevee_didactic(bpy)

    mat_corner = flat_material(bpy, "AtomCorner", COLOR_CORNER)
    mat_center = flat_material(bpy, "AtomCenter", COLOR_CENTER)
    mat_edge = flat_material(bpy, "CellEdge", COLOR_EDGE)
    mat_bond = flat_material(bpy, "NNBond", COLOR_BOND)

    atoms = bcc_atom_positions(A)
    for i, pos in enumerate(atoms):
        is_center = i == len(atoms) - 1
        uv_sphere(
            bpy,
            name="AtomBodyCenter" if is_center else f"AtomCorner_{i:02d}",
            location=tuple(pos),
            radius=ATOM_RADIUS,
            material=mat_center if is_center else mat_corner,
        )

    for i, (p0, p1) in enumerate(unit_cell_edge_segments(A)):
        cylinder_between(
            bpy,
            name=f"Edge_{i:02d}",
            p0=p0,
            p1=p1,
            radius=EDGE_RADIUS,
            material=mat_edge,
        )

    if include_bonds:
        for i, (p0, p1) in enumerate(nearest_neighbor_bonds(A)):
            cylinder_between(
                bpy,
                name=f"Bond_{i:02d}",
                p0=p0,
                p1=p1,
                radius=BOND_RADIUS,
                material=mat_bond,
            )

    add_sun(bpy)
    add_fill(bpy)
    cam = ensure_camera(bpy)
    _animate_orbit(cam)


def _animate_orbit(cam) -> None:
    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = ORBIT_FRAMES
    cx, cy, cz = CENTER

    for frame in range(1, ORBIT_FRAMES + 1):
        t = (frame - 1) / ORBIT_FRAMES
        angle = 2.0 * math.pi * t
        x = cx + ORBIT_RADIUS * math.cos(angle)
        y = cy + ORBIT_RADIUS * math.sin(angle)
        z = cz + ORBIT_HEIGHT
        cam.location = (x, y, z)
        look_at(cam, CENTER)
        cam.keyframe_insert(data_path="location", frame=frame)
        cam.keyframe_insert(data_path="rotation_euler", frame=frame)

    # Linear interpolation for a steady teaching orbit
    if cam.animation_data and cam.animation_data.action:
        for fcurve in cam.animation_data.action.fcurves:
            for kp in fcurve.keyframe_points:
                kp.interpolation = "LINEAR"


def _output_paths() -> tuple[Path, Path]:
    out_dir = repo_root() / "renders"
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir / "bcc_unit_cell.mp4", out_dir / "bcc_unit_cell_still.png"


def render_outputs(*, animation: bool, still: bool) -> None:
    anim_path, still_path = _output_paths()
    scene = bpy.context.scene

    if still:
        scene.frame_set(1)
        scene.render.image_settings.file_format = "PNG"
        scene.render.filepath = str(still_path)
        bpy.ops.render.render(write_still=True)
        print(f"Wrote still: {still_path}")

    if animation:
        scene.render.image_settings.file_format = "FFMPEG"
        scene.render.ffmpeg.format = "MPEG4"
        scene.render.ffmpeg.codec = "H264"
        # Filepath without extension; Blender appends based on format
        scene.render.filepath = str(anim_path.with_suffix(""))
        bpy.ops.render.render(animation=True)
        print(f"Wrote animation under: {anim_path.with_suffix('')}")


def main() -> None:
    args = parse_argv_after_double_dash()
    do_render = "--render" in args
    do_still = "--still" in args or do_render
    do_anim = "--render" in args and "--still-only" not in args
    if "--still-only" in args:
        do_still = True
        do_anim = False

    build_bcc_scene(include_bonds=True)

    if do_render or do_still or do_anim:
        render_outputs(animation=do_anim, still=do_still)
    else:
        # Save a working .blend next to renders for GUI inspection
        blend_out = repo_root() / "renders" / "bcc_unit_cell.blend"
        blend_out.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(blend_out))
        print(f"Scene built. Saved {blend_out}")
        print("Re-run with -- --render to export MP4 + still.")


if __name__ == "__main__":
    main()
