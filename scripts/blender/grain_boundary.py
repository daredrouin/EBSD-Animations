"""
Grain-boundary didactic animation for Blender 4.2 LTS.

Teaching beats (VO-friendly):

1. Two BCC tungsten unit cells separated in space
2. Rotate one cell by a clear misorientation angle
3. Expand each crystal with surrounding atoms until they meet
4. Hold — “this is a grain boundary”

Works with or without ``assets/template.blend`` (self-bootstraps scene setup).

Usage (from repo root)::

    blender -b -P scripts/blender/grain_boundary.py
    blender -b assets/template.blend -P scripts/blender/grain_boundary.py -- --render
    blender -b -P scripts/blender/grain_boundary.py -- --still-only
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
    keyframe_alpha,
    keyframe_location_rotation,
    mesh_from_polygon,
    parse_argv_after_double_dash,
    repo_root,
    set_visibility_keyframes,
    setup_didactic_world,
    uv_sphere,
)

ensure_src_on_path()

from crystallography.lattice import (  # noqa: E402
    bcc_shell_positions,
    unit_cell_edge_segments,
)

# --- didactic / VO timing (24 fps) — tweak these for narration ------------
A = 1.0
ATOM_RADIUS = 0.11
EDGE_RADIUS = 0.018
MAX_SHELL = 2  # seed + two expansion shells (5×5×5 cells per grain)
# Distance between seed unit-cell centers (world units). Large enough to read
# as “separated”, small enough that shells meet by MAX_SHELL.
SEPARATION = 2.6 * A
MISORIENTATION_DEG = 45.0  # clear tilt of grain B about +Z (readable on camera)

# Camera
CAMERA_DISTANCE = 7.2
CAMERA_ELEVATION = 2.8
CAMERA_AZIMUTH = math.radians(28.0)
CAMERA_TARGET = (0.0, 0.0, 0.0)

FRAME_START = 1
# Beat 1 — two separated unit cells
FRAME_SEPARATED_HOLD_END = 48  # ~2.0 s
# Beat 2 — rotate grain B (misorientation)
FRAME_ROTATE_START = 48
FRAME_ROTATE_END = 96  # ~2.0 s
FRAME_MISORI_HOLD_END = 120  # ~1.0 s hold after rotation
# Beat 3 — expand shells until crystals meet
FRAME_EXPAND_START = 120
FRAME_EXPAND_END = 216  # ~4.0 s across shells
# Beat 4 — hold for “this is a grain boundary”
FRAME_GB_LABEL_START = 216
FRAME_GB_LABEL_END = 240  # ~1.0 s label/plane fade
FRAME_END = 288  # ~2.0 s narration hold after label (~12 s total)

STILL_FRAME = 252  # mid-hold with boundary visible

# Tungsten didactic palette — two close metal tints so grains stay readable
COLOR_GRAIN_A = (0.55, 0.58, 0.62, 1.0)  # cool silver-blue (matches BCC demo)
COLOR_GRAIN_B = (0.62, 0.56, 0.48, 1.0)  # warmer bronze-silver
COLOR_EDGE_A = (0.38, 0.42, 0.48, 1.0)
COLOR_EDGE_B = (0.48, 0.40, 0.34, 1.0)
COLOR_GB_PLANE = (0.75, 0.35, 0.22, 0.35)
COLOR_LABEL = (0.14, 0.16, 0.20, 1.0)


def _grain_centers() -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    half = 0.5 * SEPARATION
    return (-half, 0.0, 0.0), (half, 0.0, 0.0)


def _seed_corner(center: tuple[float, float, float]) -> tuple[float, float, float]:
    cx, cy, cz = center
    return (cx - 0.5 * A, cy - 0.5 * A, cz - 0.5 * A)


def _camera_position() -> tuple[float, float, float]:
    tx, ty, tz = CAMERA_TARGET
    x = tx + CAMERA_DISTANCE * math.cos(CAMERA_AZIMUTH)
    y = ty - CAMERA_DISTANCE * math.sin(CAMERA_AZIMUTH)
    z = tz + CAMERA_ELEVATION
    return (x, y, z)


def _shell_fade_window(shell: int) -> tuple[int, int]:
    """Return (fade_start, fade_end) for expansion shell ``shell`` (>= 1)."""
    if shell < 1:
        raise ValueError("shell fade window is for expansion shells (>= 1)")
    n = MAX_SHELL
    span = FRAME_EXPAND_END - FRAME_EXPAND_START
    # Stagger shells across the expand window with slight overlap.
    slot = span / n
    start = int(round(FRAME_EXPAND_START + (shell - 1) * slot))
    end = int(round(FRAME_EXPAND_START + shell * slot))
    return start, max(end, start + 1)


def _make_parent(bpy, name: str, location) -> object:
    empty = bpy.data.objects.new(name, None)
    empty.empty_display_type = "PLAIN_AXES"
    empty.empty_display_size = 0.25
    empty.location = location
    bpy.context.collection.objects.link(empty)
    return empty


def _add_atoms_for_shells(
    bpy,
    *,
    grain: str,
    shells: list,
    materials: list,
    parent=None,
    local_origin=(0.0, 0.0, 0.0),
) -> None:
    ox, oy, oz = local_origin
    for shell_idx, positions in enumerate(shells):
        mat = materials[shell_idx]
        for i, pos in enumerate(positions):
            # Parent space: store coords relative to parent location.
            loc = (float(pos[0] - ox), float(pos[1] - oy), float(pos[2] - oz))
            obj = uv_sphere(
                bpy,
                name=f"Atom_{grain}_s{shell_idx}_{i:03d}",
                location=loc if parent is not None else tuple(pos),
                radius=ATOM_RADIUS,
                material=mat,
            )
            if parent is not None:
                obj.parent = parent


def _add_seed_edges(bpy, *, grain: str, seed_corner, material, parent=None, local_origin=(0.0, 0.0, 0.0)):
    ox, oy, oz = local_origin
    edges = unit_cell_edge_segments(A)
    for i, (p0, p1) in enumerate(edges):
        w0 = p0 + seed_corner
        w1 = p1 + seed_corner
        if parent is not None:
            a = (float(w0[0] - ox), float(w0[1] - oy), float(w0[2] - oz))
            b = (float(w1[0] - ox), float(w1[1] - oy), float(w1[2] - oz))
        else:
            a = tuple(float(v) for v in w0)
            b = tuple(float(v) for v in w1)
        obj = cylinder_between(
            bpy,
            name=f"Edge_{grain}_{i:02d}",
            p0=a,
            p1=b,
            radius=EDGE_RADIUS,
            material=material,
        )
        if obj is not None and parent is not None:
            obj.parent = parent


def _gb_plane_vertices() -> list[tuple[float, float, float]]:
    # Vertical midplane at x=0 covering the expanded crystal height/depth.
    extent = (MAX_SHELL + 0.6) * A
    return [
        (0.0, -extent, -extent),
        (0.0, extent, -extent),
        (0.0, extent, extent),
        (0.0, -extent, extent),
    ]


def _translucent_plane_material(bpy, name: str, color):
    mat = flat_material(bpy, name, color, alpha=0.0, fadeable=True)
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None and "Transmission Weight" in bsdf.inputs:
        bsdf.inputs["Transmission Weight"].default_value = 0.4
    elif bsdf is not None and "Transmission" in bsdf.inputs:
        bsdf.inputs["Transmission"].default_value = 0.4
    return mat


def build_grain_boundary_scene() -> None:
    clear_scene(bpy)
    setup_didactic_world(bpy)
    # Slightly fewer samples than the shared default — flat metals converge fast,
    # and the grain-boundary clip is longer (~12 s) for VO holds.
    configure_eevee_didactic(bpy)
    if hasattr(bpy.context.scene, "eevee") and hasattr(bpy.context.scene.eevee, "taa_render_samples"):
        bpy.context.scene.eevee.taa_render_samples = 4

    center_a, center_b = _grain_centers()
    corner_a = _seed_corner(center_a)
    corner_b = _seed_corner(center_b)

    shells_a = bcc_shell_positions(A, MAX_SHELL, seed_corner=corner_a)
    shells_b = bcc_shell_positions(A, MAX_SHELL, seed_corner=corner_b)

    # Materials: shell 0 opaque; expansion shells fadeable (shared alpha per shell).
    mats_a = [
        flat_material(
            bpy,
            f"GrainA_s{s}",
            COLOR_GRAIN_A,
            alpha=(1.0 if s == 0 else 0.0),
            fadeable=(s > 0),
        )
        for s in range(MAX_SHELL + 1)
    ]
    mats_b = [
        flat_material(
            bpy,
            f"GrainB_s{s}",
            COLOR_GRAIN_B,
            alpha=(1.0 if s == 0 else 0.0),
            fadeable=(s > 0),
        )
        for s in range(MAX_SHELL + 1)
    ]
    mat_edge_a = flat_material(bpy, "EdgeA", COLOR_EDGE_A)
    mat_edge_b = flat_material(bpy, "EdgeB", COLOR_EDGE_B)
    mat_plane = _translucent_plane_material(bpy, "GrainBoundaryPlane", COLOR_GB_PLANE)
    # Opaque label; visibility keyframes (curve Alpha fades are unreliable on fonts).
    mat_label = flat_material(bpy, "GBLabel", COLOR_LABEL)

    parent_b = _make_parent(bpy, "GrainB_Root", center_b)

    _add_atoms_for_shells(
        bpy, grain="A", shells=shells_a, materials=mats_a, parent=None
    )
    _add_atoms_for_shells(
        bpy,
        grain="B",
        shells=shells_b,
        materials=mats_b,
        parent=parent_b,
        local_origin=center_b,
    )
    _add_seed_edges(
        bpy, grain="A", seed_corner=corner_a, material=mat_edge_a, parent=None
    )
    _add_seed_edges(
        bpy,
        grain="B",
        seed_corner=corner_b,
        material=mat_edge_b,
        parent=parent_b,
        local_origin=center_b,
    )

    plane = mesh_from_polygon(
        bpy,
        name="GrainBoundaryPlane",
        vertices=_gb_plane_vertices(),
        material=mat_plane,
        extrude=0.01,
    )
    # Park the label on the camera→target ray (midway), nudged up within the frame.
    cam_pos = _camera_position()
    t = 0.42  # 0 at camera, 1 at target
    label_loc = (
        (1.0 - t) * cam_pos[0] + t * CAMERA_TARGET[0],
        (1.0 - t) * cam_pos[1] + t * CAMERA_TARGET[1],
        (1.0 - t) * cam_pos[2] + t * CAMERA_TARGET[2] + 0.55,
    )
    label = didactic_label(
        bpy,
        name="Label_GrainBoundary",
        text="grain boundary",
        location=label_loc,
        size=0.22,
        material=mat_label,
    )

    add_sun(bpy, energy=3.2)
    add_fill(bpy, location=(-4.0, -3.5, 3.0), energy=220.0)
    cam = ensure_camera(bpy, location=_camera_position(), lens=45.0)

    _animate(
        cam=cam,
        parent_b=parent_b,
        mats_a=mats_a,
        mats_b=mats_b,
        mat_plane=mat_plane,
        plane=plane,
        label=label,
    )


def _set_fcurve_interpolation(obj, interpolation: str) -> None:
    if not (obj.animation_data and obj.animation_data.action):
        return
    for fcurve in obj.animation_data.action.fcurves:
        for kp in fcurve.keyframe_points:
            kp.interpolation = interpolation
            if interpolation == "BEZIER":
                kp.easing = "EASE_IN_OUT"


def _animate(*, cam, parent_b, mats_a, mats_b, mat_plane, plane, label) -> None:
    scene = bpy.context.scene
    scene.frame_start = FRAME_START
    scene.frame_end = FRAME_END

    # --- camera: steady didactic framing ---------------------------------
    cam.location = _camera_position()
    keyframe_location_rotation(cam, FRAME_START, CAMERA_TARGET)
    cam.location = _camera_position()
    keyframe_location_rotation(cam, FRAME_END, CAMERA_TARGET)

    # Face text +Z toward the camera (readable), then hold.
    import mathutils

    for frame in (FRAME_START, FRAME_END):
        direction = mathutils.Vector(cam.location) - label.location
        label.rotation_euler = direction.to_track_quat("Z", "Y").to_euler()
        label.keyframe_insert(data_path="rotation_euler", frame=frame)

    # --- beat 2: misorientation of grain B about +Z ----------------------
    parent_b.rotation_mode = "XYZ"
    parent_b.rotation_euler = (0.0, 0.0, 0.0)
    parent_b.keyframe_insert(data_path="rotation_euler", frame=FRAME_ROTATE_START)
    parent_b.rotation_euler = (0.0, 0.0, math.radians(MISORIENTATION_DEG))
    parent_b.keyframe_insert(data_path="rotation_euler", frame=FRAME_ROTATE_END)
    _set_fcurve_interpolation(parent_b, "BEZIER")

    # --- beat 3: expansion shell fades -----------------------------------
    for shell in range(1, MAX_SHELL + 1):
        fade_start, fade_end = _shell_fade_window(shell)
        for mat in (mats_a[shell], mats_b[shell]):
            keyframe_alpha(mat, FRAME_START, 0.0)
            keyframe_alpha(mat, fade_start, 0.0)
            keyframe_alpha(mat, fade_end, 1.0)

    # --- beat 4: grain-boundary plane + label ----------------------------
    keyframe_alpha(mat_plane, FRAME_START, 0.0)
    keyframe_alpha(mat_plane, FRAME_GB_LABEL_START, 0.0)
    keyframe_alpha(mat_plane, FRAME_GB_LABEL_END, float(COLOR_GB_PLANE[3]))

    if plane is not None:
        set_visibility_keyframes(
            plane,
            [
                (FRAME_START, False),
                (FRAME_GB_LABEL_START, True),
                (FRAME_END, True),
            ],
        )
    # Pop the label on at the hold (no alpha fade — font materials are finicky).
    set_visibility_keyframes(
        label,
        [
            (FRAME_START, False),
            (FRAME_GB_LABEL_START, False),
            (FRAME_GB_LABEL_START + 1, True),
            (FRAME_END, True),
        ],
    )


def _output_paths() -> tuple[Path, Path]:
    out_dir = repo_root() / "renders"
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir / "grain_boundary.mp4", out_dir / "grain_boundary_still.png"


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

    build_grain_boundary_scene()

    if do_render or do_still or do_anim:
        render_outputs(animation=do_anim, still=do_still)
    else:
        blend_out = repo_root() / "renders" / "grain_boundary.blend"
        blend_out.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(blend_out))
        print(f"Scene built. Saved {blend_out}")
        print("Re-run with -- --render to export MP4 + still.")


if __name__ == "__main__":
    main()
