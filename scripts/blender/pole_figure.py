"""
Pole-figure didactic animation for Blender 4.2 LTS.

Links a BCC unit cell (with plane-normal arrows) to a stereographic pole
figure. As each cubic family ``{100}`` → ``{110}`` → ``{111}`` is introduced,
matching poles appear on the 2D figure.

Usage (from repo root)::

    blender -b assets/template.blend -P scripts/blender/pole_figure.py
    blender -b -P scripts/blender/pole_figure.py -- --render
    blender -b -P scripts/blender/pole_figure.py -- --still-only
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import bpy
import mathutils
import numpy as np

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
from crystallography.miller import format_miller  # noqa: E402
from crystallography.projections import (  # noqa: E402
    cubic_plane_family_poles,
    pole_figure_rim,
)

# --- didactic parameters ----------------------------------------------------
A = 1.0
ATOM_RADIUS = 0.08
EDGE_RADIUS = 0.014
ARROW_RADIUS = 0.018
ARROW_HEAD = 0.05
POLE_RADIUS = 0.055
RIM_RADIUS = 0.02
PF_SCALE = 1.15  # world units for unit-disk radius
ORBIT_FRAMES = 96  # 4 s at 24 fps
FRAMES_PER_FAMILY = 32
STILL_FRAME = 48  # mid-{110}: cell + PF both readable
CELL_ORIGIN = mathutils.Vector((-1.55, 0.0, 0.0))
CELL_CENTER_LOCAL = mathutils.Vector((0.5 * A, 0.5 * A, 0.5 * A))
PF_CENTER = mathutils.Vector((1.85, 0.5 * A, 0.5 * A))
# Pole figure lies in a plane facing +Y (camera approaches from -Y/-Z-ish).
# Map stereographic (x, y) → world (PF_CENTER + scale*(x, 0, y)).
CAMERA_TARGET = (0.15, 0.5 * A, 0.45)
ORBIT_RADIUS = 5.8
ORBIT_HEIGHT = 2.55
ORBIT_YAW0 = -0.45  # radians offset so both panels stay in frame

COLOR_CORNER = (0.22, 0.45, 0.72, 1.0)
COLOR_CENTER = (0.85, 0.45, 0.18, 1.0)
COLOR_EDGE = (0.35, 0.38, 0.42, 1.0)
COLOR_RIM = (0.25, 0.28, 0.32, 1.0)
COLOR_CROSS = (0.55, 0.58, 0.62, 1.0)
COLOR_LABEL = (0.12, 0.14, 0.18, 1.0)
COLOR_PF_TITLE = (0.12, 0.14, 0.18, 1.0)

FAMILY_COLORS = {
    (1, 0, 0): (0.18, 0.52, 0.78, 1.0),  # blue  {100}
    (1, 1, 0): (0.18, 0.60, 0.38, 1.0),  # green {110}
    (1, 1, 1): (0.78, 0.36, 0.20, 1.0),  # coral {111}
}

FAMILIES = ((1, 0, 0), (1, 1, 0), (1, 1, 1))
NORMAL_LENGTH = 0.85


def _family_frame_window(index: int) -> tuple[int, int]:
    start = 1 + index * FRAMES_PER_FAMILY
    end = start + FRAMES_PER_FAMILY - 1
    return start, end


def _pf_world(xy) -> tuple[float, float, float]:
    x, y = float(xy[0]), float(xy[1])
    return (
        PF_CENTER.x + PF_SCALE * x,
        PF_CENTER.y,
        PF_CENTER.z + PF_SCALE * y,
    )


def _cell_world(local) -> mathutils.Vector:
    return CELL_ORIGIN + mathutils.Vector(local)


def _arrow(bpy_mod, name: str, direction, material, *, length: float = NORMAL_LENGTH):
    """Cylinder + tip sphere from cell center along a unit direction."""
    d = np.asarray(direction, dtype=float)
    d = d / np.linalg.norm(d)
    start = _cell_world(CELL_CENTER_LOCAL)
    end = start + mathutils.Vector(d) * length
    shaft = cylinder_between(
        bpy_mod,
        name=f"{name}_shaft",
        p0=start,
        p1=end,
        radius=ARROW_RADIUS,
        material=material,
    )
    tip = uv_sphere(
        bpy_mod,
        name=f"{name}_tip",
        location=tuple(end),
        radius=ARROW_HEAD,
        material=material,
    )
    return [obj for obj in (shaft, tip) if obj is not None]


def _build_pole_figure_frame(mat_rim, mat_cross) -> list:
    """Unit-circle rim + crosshairs on the PF plane."""
    objs = []
    rim = pole_figure_rim(96)
    for i in range(len(rim) - 1):
        p0 = _pf_world(rim[i])
        p1 = _pf_world(rim[i + 1])
        obj = cylinder_between(
            bpy, name=f"PF_Rim_{i:03d}", p0=p0, p1=p1, radius=RIM_RADIUS, material=mat_rim
        )
        if obj is not None:
            objs.append(obj)

    # Crosshairs through center (ND up = +Z on the figure).
    for name, a, b in (
        ("PF_Cross_X", (-1.0, 0.0), (1.0, 0.0)),
        ("PF_Cross_Y", (0.0, -1.0), (0.0, 1.0)),
    ):
        obj = cylinder_between(
            bpy,
            name=name,
            p0=_pf_world(a),
            p1=_pf_world(b),
            radius=RIM_RADIUS * 0.7,
            material=mat_cross,
        )
        if obj is not None:
            objs.append(obj)

    # Small center mark
    objs.append(
        uv_sphere(
            bpy,
            name="PF_CenterDot",
            location=_pf_world((0.0, 0.0)),
            radius=POLE_RADIUS * 0.45,
            material=mat_rim,
        )
    )
    return objs


def build_pole_figure_scene() -> None:
    clear_scene(bpy)
    setup_didactic_world(bpy)
    configure_eevee_didactic(bpy)

    mat_corner = flat_material(bpy, "AtomCorner", COLOR_CORNER)
    mat_center = flat_material(bpy, "AtomCenter", COLOR_CENTER)
    mat_edge = flat_material(bpy, "CellEdge", COLOR_EDGE)
    mat_rim = flat_material(bpy, "PFRim", COLOR_RIM)
    mat_cross = flat_material(bpy, "PFCross", COLOR_CROSS)
    mat_label = flat_material(bpy, "LabelInk", COLOR_LABEL)
    mat_title = flat_material(bpy, "PFTitle", COLOR_PF_TITLE)

    # --- BCC cell (left panel) ---------------------------------------------
    atoms = bcc_atom_positions(A)
    for i, pos in enumerate(atoms):
        is_center = i == len(atoms) - 1
        loc = _cell_world(pos)
        uv_sphere(
            bpy,
            name="AtomBodyCenter" if is_center else f"AtomCorner_{i:02d}",
            location=tuple(loc),
            radius=ATOM_RADIUS,
            material=mat_center if is_center else mat_corner,
        )

    for i, (p0, p1) in enumerate(unit_cell_edge_segments(A)):
        cylinder_between(
            bpy,
            name=f"Edge_{i:02d}",
            p0=_cell_world(p0),
            p1=_cell_world(p1),
            radius=EDGE_RADIUS,
            material=mat_edge,
        )

    # --- Pole figure frame (right panel) -----------------------------------
    _build_pole_figure_frame(mat_rim, mat_cross)
    title = didactic_label(
        bpy,
        name="Label_PF_Title",
        text="Stereographic PF",
        location=(PF_CENTER.x, PF_CENTER.y - 0.05, PF_CENTER.z + PF_SCALE + 0.28),
        size=0.20,
        material=mat_title,
    )

    family_objects: dict[tuple[int, int, int], list] = {}
    family_labels: dict[tuple[int, int, int], object] = {}

    for proto in FAMILIES:
        color = FAMILY_COLORS[proto]
        mat = flat_material(bpy, f"Fam_{format_miller(proto, family=True)}", color)
        objs: list = []
        poles = cubic_plane_family_poles(
            proto, kind="stereographic", include_opposite=True, unique=True
        )
        for member, xy in poles:
            tag = format_miller(member).strip("()")
            # Arrow uses the upper-hemisphere representative so it matches the pole.
            direction = np.array(member, dtype=float)
            if direction[2] < 0:
                direction = -direction
            objs.extend(_arrow(bpy, name=f"N_{tag}", direction=direction, material=mat))
            # Pole marker on the figure.
            objs.append(
                uv_sphere(
                    bpy,
                    name=f"Pole_{tag}",
                    location=_pf_world(xy),
                    radius=POLE_RADIUS,
                    material=mat,
                )
            )

        family_objects[proto] = objs
        label = didactic_label(
            bpy,
            name=f"Label_{format_miller(proto, family=True)}",
            text=format_miller(proto, family=True),
            location=(
                CELL_ORIGIN.x + 0.5 * A,
                CELL_ORIGIN.y - 0.15,
                CELL_ORIGIN.z + A + 0.45,
            ),
            size=0.26,
            material=mat_label,
        )
        family_labels[proto] = label

    _keyframe_family_visibility(family_objects, family_labels)

    add_sun(bpy, energy=2.8, rotation_euler=(0.95, 0.15, 0.55))
    add_fill(bpy, energy=180.0, location=(-2.5, -3.0, 2.5))
    cam = ensure_camera(bpy, location=(0.2, -5.2, 3.0), lens=45.0)
    labels = [title, *family_labels.values()]
    _animate_orbit(cam, labels=labels)


def _visibility_keys(index: int) -> list[tuple[int, bool]]:
    start, end = _family_frame_window(index)
    if index == 0:
        return [(1, True), (end, True), (min(end + 1, ORBIT_FRAMES), False)]
    if index == len(FAMILIES) - 1:
        return [(1, False), (start, True), (ORBIT_FRAMES, True)]
    return [
        (1, False),
        (start, True),
        (end, True),
        (min(end + 1, ORBIT_FRAMES), False),
    ]


def _keyframe_family_visibility(plane_objs, labels) -> None:
    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = ORBIT_FRAMES

    for index, proto in enumerate(FAMILIES):
        vis_keys = _visibility_keys(index)
        for obj in plane_objs[proto]:
            set_visibility_keyframes(obj, vis_keys)
        set_visibility_keyframes(labels[proto], vis_keys)


def _animate_orbit(cam, labels: list | None = None) -> None:
    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = ORBIT_FRAMES
    cx, cy, cz = CAMERA_TARGET
    labels = labels or []

    for frame in range(1, ORBIT_FRAMES + 1):
        t = (frame - 1) / ORBIT_FRAMES
        # Gentle yaw so both panels stay readable (not a full spin).
        angle = ORBIT_YAW0 + 0.7 * math.sin(2.0 * math.pi * t)
        x = cx + ORBIT_RADIUS * math.sin(angle)
        y = cy - ORBIT_RADIUS * math.cos(angle)
        z = cz + ORBIT_HEIGHT
        cam.location = (x, y, z)
        look_at(cam, CAMERA_TARGET)
        cam.keyframe_insert(data_path="location", frame=frame)
        cam.keyframe_insert(data_path="rotation_euler", frame=frame)
        for label in labels:
            look_at(label, cam.location)
            label.keyframe_insert(data_path="rotation_euler", frame=frame)

    for obj in [cam, *labels]:
        if obj.animation_data and obj.animation_data.action:
            for fcurve in obj.animation_data.action.fcurves:
                for kp in fcurve.keyframe_points:
                    kp.interpolation = "LINEAR"


def _output_paths() -> tuple[Path, Path]:
    out_dir = repo_root() / "renders"
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir / "pole_figure.mp4", out_dir / "pole_figure_still.png"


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

    build_pole_figure_scene()

    if do_render or do_still or do_anim:
        render_outputs(animation=do_anim, still=do_still)
    else:
        blend_out = repo_root() / "renders" / "pole_figure.blend"
        blend_out.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(blend_out))
        print(f"Scene built. Saved {blend_out}")
        print("Re-run with -- --render to export MP4 + still.")


if __name__ == "__main__":
    main()
