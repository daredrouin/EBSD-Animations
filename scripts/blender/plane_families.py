"""
Crystal plane families didactic animation for Blender 4.2 LTS.

Shows cubic ``{100}``, ``{110}``, and ``{111}`` midplanes cutting a BCC cell.
Members of each family share a color so equivalence is visually obvious.

Usage (from repo root)::

    blender -b assets/template.blend -P scripts/blender/plane_families.py
    blender -b -P scripts/blender/plane_families.py -- --render
    blender -b -P scripts/blender/plane_families.py -- --still-only
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import bpy

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from scene_utils import (
    add_fill,
    add_sun,
    clear_scene,
    configure_eevee_didactic,
    cylinder_between,
    didactic_label,
    ensure_camera,
    ensure_src_on_path,
    flat_material,
    look_at,
    mesh_from_polygon,
    parse_argv_after_double_dash,
    repo_root,
    set_visibility_keyframes,
    setup_didactic_world,
    uv_sphere,
)

ensure_src_on_path()

from crystallography.lattice import (  # noqa: E402
    bcc_atom_positions,
    unit_cell_edge_segments,
)
from crystallography.miller import (  # noqa: E402
    cubic_family_midplane_polygons,
    format_miller,
)

# --- didactic parameters ----------------------------------------------------
A = 1.0
ATOM_RADIUS = 0.10
EDGE_RADIUS = 0.016
PLANE_EXTRUDE = 0.012
ORBIT_FRAMES = 96  # 4 s at 24 fps
FRAMES_PER_FAMILY = 32
STILL_FRAME = 16  # mid-{100}, quarter orbit — clearer than axis-aligned frame 1
CENTER = (0.5 * A, 0.5 * A, 0.5 * A)
ORBIT_RADIUS = 4.4
ORBIT_HEIGHT = 2.45
# Slightly in front of the cell top so the curly-brace family label stays in frame
LABEL_LOCATION = (0.5 * A, -0.05 * A, A + 0.42)

COLOR_CORNER = (0.22, 0.45, 0.72, 1.0)
COLOR_CENTER = (0.85, 0.45, 0.18, 1.0)
COLOR_EDGE = (0.35, 0.38, 0.42, 1.0)
COLOR_LABEL = (0.12, 0.14, 0.18, 1.0)

# Distinct flat colors per family (same color ⇒ equivalence within family)
FAMILY_COLORS = {
    (1, 0, 0): (0.18, 0.52, 0.78, 0.62),  # blue  {100}
    (1, 1, 0): (0.18, 0.60, 0.38, 0.62),  # green {110}
    (1, 1, 1): (0.78, 0.36, 0.20, 0.62),  # coral {111}
}

FAMILIES = ((1, 0, 0), (1, 1, 0), (1, 1, 1))


def _translucent_plane_material(bpy, name: str, color):
    """Matte translucent plane material (alpha blend) for didactic overlays."""
    mat = flat_material(bpy, name, color)
    if hasattr(mat, "blend_method"):
        mat.blend_method = "BLEND"
    if hasattr(mat, "shadow_method"):
        mat.shadow_method = "NONE"
    nodes = mat.node_tree.nodes
    bsdf = nodes.get("Principled BSDF")
    if bsdf is not None:
        if "Alpha" in bsdf.inputs:
            bsdf.inputs["Alpha"].default_value = float(color[3])
        if "Transmission Weight" in bsdf.inputs:
            bsdf.inputs["Transmission Weight"].default_value = 0.35
        elif "Transmission" in bsdf.inputs:
            bsdf.inputs["Transmission"].default_value = 0.35
    return mat


def _family_frame_window(index: int) -> tuple[int, int]:
    start = 1 + index * FRAMES_PER_FAMILY
    end = start + FRAMES_PER_FAMILY - 1
    return start, end


def build_plane_families_scene() -> None:
    clear_scene(bpy)
    setup_didactic_world(bpy)
    configure_eevee_didactic(bpy)

    mat_corner = flat_material(bpy, "AtomCorner", COLOR_CORNER)
    mat_center = flat_material(bpy, "AtomCenter", COLOR_CENTER)
    mat_edge = flat_material(bpy, "CellEdge", COLOR_EDGE)
    mat_label = flat_material(bpy, "LabelInk", COLOR_LABEL)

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

    family_plane_objects: dict[tuple[int, int, int], list] = {}
    family_labels: dict[tuple[int, int, int], object] = {}

    for proto in FAMILIES:
        color = FAMILY_COLORS[proto]
        mat = _translucent_plane_material(
            bpy, f"PlaneFam_{format_miller(proto, family=True)}", color
        )
        objs = []
        for member, verts in cubic_family_midplane_polygons(proto, a=A):
            name = f"Plane_{format_miller(member).strip('()')}"
            obj = mesh_from_polygon(
                bpy, name=name, vertices=verts, material=mat, extrude=PLANE_EXTRUDE
            )
            if obj is not None:
                objs.append(obj)
        family_plane_objects[proto] = objs

        label = didactic_label(
            bpy,
            name=f"Label_{format_miller(proto, family=True)}",
            text=format_miller(proto, family=True),
            location=LABEL_LOCATION,
            size=0.26,
            material=mat_label,
        )
        family_labels[proto] = label

    _keyframe_family_visibility(family_plane_objects, family_labels)

    add_sun(bpy)
    add_fill(bpy)
    cam = ensure_camera(bpy)
    _animate_orbit(cam, labels=list(family_labels.values()))


def _keyframe_family_visibility(plane_objs, labels) -> None:
    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = ORBIT_FRAMES

    for index, proto in enumerate(FAMILIES):
        start, end = _family_frame_window(index)
        # Visible during this family's window; hidden otherwise.
        # Hold one frame before/after for clean cuts.
        vis_keys = [
            (1, False),
            (start, True),
            (end, True),
            (min(end + 1, ORBIT_FRAMES), False),
        ]
        # First family also visible at frame 1 for the still.
        if index == 0:
            vis_keys = [(1, True), (end, True), (min(end + 1, ORBIT_FRAMES), False)]
        # Last family: stay visible through the final frame.
        if index == len(FAMILIES) - 1:
            vis_keys = [
                (1, False),
                (start, True),
                (ORBIT_FRAMES, True),
            ]

        for obj in plane_objs[proto]:
            set_visibility_keyframes(obj, vis_keys)
        set_visibility_keyframes(labels[proto], vis_keys)


def _animate_orbit(cam, labels: list | None = None) -> None:
    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = ORBIT_FRAMES
    cx, cy, cz = CENTER
    labels = labels or []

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
        # Keep family labels facing the camera so braces stay readable.
        for label in labels:
            look_at(label, cam.location)
            label.keyframe_insert(data_path="rotation_euler", frame=frame)

    objs = [cam, *labels]
    for obj in objs:
        if obj.animation_data and obj.animation_data.action:
            for fcurve in obj.animation_data.action.fcurves:
                for kp in fcurve.keyframe_points:
                    kp.interpolation = "LINEAR"


def _output_paths() -> tuple[Path, Path]:
    out_dir = repo_root() / "renders"
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir / "plane_families.mp4", out_dir / "plane_families_still.png"


def render_outputs(*, animation: bool, still: bool) -> None:
    anim_path, still_path = _output_paths()
    scene = bpy.context.scene

    if still:
        scene.frame_set(STILL_FRAME)
        scene.render.image_settings.file_format = "PNG"
        scene.render.filepath = str(still_path)
        bpy.ops.render.render(write_still=True)
        print(f"Wrote still: {still_path}")

    if animation:
        scene.render.image_settings.file_format = "FFMPEG"
        scene.render.ffmpeg.format = "MPEG4"
        scene.render.ffmpeg.codec = "H264"
        # Include .mp4 so Blender writes a stable name (no ####-#### suffix).
        scene.render.filepath = str(anim_path)
        bpy.ops.render.render(animation=True)
        print(f"Wrote animation: {anim_path}")


def main() -> None:
    args = parse_argv_after_double_dash()
    do_render = "--render" in args
    do_still = "--still" in args or do_render
    do_anim = "--render" in args and "--still-only" not in args
    if "--still-only" in args:
        do_still = True
        do_anim = False

    build_plane_families_scene()

    if do_render or do_still or do_anim:
        render_outputs(animation=do_anim, still=do_still)
    else:
        blend_out = repo_root() / "renders" / "plane_families.blend"
        blend_out.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(blend_out))
        print(f"Scene built. Saved {blend_out}")
        print("Re-run with -- --render to export MP4 + still.")


if __name__ == "__main__":
    main()
