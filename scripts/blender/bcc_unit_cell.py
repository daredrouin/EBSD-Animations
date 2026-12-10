"""
BCC unit-cell didactic animation for Blender 4.2 LTS.

Default mode is a **narrated reveal** matching teaching VO:

1. Close on a single tungsten atom (BCC body center)
2. Slight zoom out
3. Eight corner tungsten atoms fade in
4. Hold — “this is a BCC unit cell”
5. Nearest-neighbor bond cylinders fade in

Alternate ``--orbit`` keeps the continuous camera orbit of the full cell.

Works with or without ``assets/template.blend`` (self-bootstraps scene setup).

Usage (from repo root)::

    blender -b -P scripts/blender/bcc_unit_cell.py
    blender -b assets/template.blend -P scripts/blender/bcc_unit_cell.py -- --render
    blender -b -P scripts/blender/bcc_unit_cell.py -- --orbit --render
    blender -b -P scripts/blender/bcc_unit_cell.py -- --still-only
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
    keyframe_alpha,
    keyframe_location_rotation,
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
)

# --- didactic parameters ----------------------------------------------------
A = 1.0
ATOM_RADIUS = 0.13
BOND_RADIUS = 0.024
CENTER = (0.5 * A, 0.5 * A, 0.5 * A)

# Camera distances (world units from cell center)
CLOSE_DISTANCE = 1.55
WIDE_DISTANCE = 3.15
CAMERA_ELEVATION = 0.55  # slight high angle so the cube reads in depth
CAMERA_AZIMUTH = math.radians(38.0)

# Narration timing at 24 fps (~9 s total — room for VO)
# Beat A: single W atom, tight frame
FRAME_START = 1
FRAME_CLOSE_HOLD_END = 48  # ~2.0 s
# Beat B: zoom out a tiny bit
FRAME_ZOOM_END = 72  # ~1.0 s zoom
# Beat C: eight corners fade in
FRAME_CORNERS_FADE_START = 72
FRAME_CORNERS_FADE_END = 108  # ~1.5 s
# Beat D: hold on BCC shape ("this is a BCC unit cell")
FRAME_UNIT_CELL_HOLD_END = 144  # ~1.5 s
# Beat E: bonds fade in
FRAME_BONDS_FADE_START = 144
FRAME_BONDS_FADE_END = 180  # ~1.5 s
# Beat F: hold complete
FRAME_END = 216  # ~1.5 s hold

ORBIT_FRAMES = 72  # alternate --orbit mode

# Tungsten didactic palette — all atoms same metal (matte silver-blue)
COLOR_TUNGSTEN = (0.55, 0.58, 0.62, 1.0)
COLOR_BOND = (0.42, 0.44, 0.48, 1.0)


def _camera_position(distance: float) -> tuple[float, float, float]:
    cx, cy, cz = CENTER
    x = cx + distance * math.cos(CAMERA_AZIMUTH)
    y = cy - distance * math.sin(CAMERA_AZIMUTH)
    z = cz + distance * CAMERA_ELEVATION * 0.45 + 0.35
    return (x, y, z)


def build_bcc_scene(*, mode: str = "narration") -> None:
    clear_scene(bpy)
    setup_didactic_world(bpy)
    configure_eevee_didactic(bpy)

    mat_w = flat_material(bpy, "TungstenAtom", COLOR_TUNGSTEN)
    mat_corner = flat_material(
        bpy, "TungstenCorner", COLOR_TUNGSTEN, alpha=0.0, fadeable=True
    )
    mat_bond = flat_material(bpy, "NNBond", COLOR_BOND, alpha=0.0, fadeable=True)

    atoms = bcc_atom_positions(A)
    center_pos = atoms[-1]
    corner_positions = atoms[:-1]

    uv_sphere(
        bpy,
        name="AtomTungsten_BodyCenter",
        location=tuple(center_pos),
        radius=ATOM_RADIUS,
        material=mat_w,
    )

    for i, pos in enumerate(corner_positions):
        uv_sphere(
            bpy,
            name=f"AtomTungsten_Corner_{i:02d}",
            location=tuple(pos),
            radius=ATOM_RADIUS,
            material=mat_corner,
        )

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

    if mode == "orbit":
        # Show full cell immediately for the orbit alternate.
        keyframe_alpha(mat_corner, FRAME_START, 1.0)
        keyframe_alpha(mat_bond, FRAME_START, 1.0)
        _animate_orbit(cam)
    else:
        _animate_narration(cam, mat_corner, mat_bond)


def _animate_narration(cam, mat_corner, mat_bond) -> None:
    scene = bpy.context.scene
    scene.frame_start = FRAME_START
    scene.frame_end = FRAME_END

    # Corners + bonds start invisible
    keyframe_alpha(mat_corner, FRAME_START, 0.0)
    keyframe_alpha(mat_bond, FRAME_START, 0.0)
    keyframe_alpha(mat_corner, FRAME_CORNERS_FADE_START, 0.0)
    keyframe_alpha(mat_corner, FRAME_CORNERS_FADE_END, 1.0)
    keyframe_alpha(mat_bond, FRAME_BONDS_FADE_START, 0.0)
    keyframe_alpha(mat_bond, FRAME_BONDS_FADE_END, 1.0)

    # Camera: close hold → slight zoom out → hold through fades
    cam.location = _camera_position(CLOSE_DISTANCE)
    keyframe_location_rotation(cam, FRAME_START, CENTER)
    cam.location = _camera_position(CLOSE_DISTANCE)
    keyframe_location_rotation(cam, FRAME_CLOSE_HOLD_END, CENTER)
    cam.location = _camera_position(WIDE_DISTANCE)
    keyframe_location_rotation(cam, FRAME_ZOOM_END, CENTER)
    # Keep framing steady while atoms/bonds appear
    cam.location = _camera_position(WIDE_DISTANCE)
    keyframe_location_rotation(cam, FRAME_END, CENTER)

    _set_fcurve_interpolation(cam, "BEZIER")


def _set_fcurve_interpolation(obj, interpolation: str) -> None:
    if not (obj.animation_data and obj.animation_data.action):
        return
    for fcurve in obj.animation_data.action.fcurves:
        for kp in fcurve.keyframe_points:
            kp.interpolation = interpolation
            if interpolation == "BEZIER":
                kp.easing = "EASE_IN_OUT"


def _animate_orbit(cam) -> None:
    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = ORBIT_FRAMES
    cx, cy, cz = CENTER
    orbit_radius = 4.2
    orbit_height = 2.35

    for frame in range(1, ORBIT_FRAMES + 1):
        t = (frame - 1) / ORBIT_FRAMES
        angle = 2.0 * math.pi * t
        x = cx + orbit_radius * math.cos(angle)
        y = cy + orbit_radius * math.sin(angle)
        z = cz + orbit_height
        cam.location = (x, y, z)
        look_at(cam, CENTER)
        cam.keyframe_insert(data_path="location", frame=frame)
        cam.keyframe_insert(data_path="rotation_euler", frame=frame)

    if cam.animation_data and cam.animation_data.action:
        for fcurve in cam.animation_data.action.fcurves:
            for kp in fcurve.keyframe_points:
                kp.interpolation = "LINEAR"


def _output_paths(mode: str) -> tuple[Path, Path]:
    out_dir = repo_root() / "renders"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = "bcc_unit_cell_orbit" if mode == "orbit" else "bcc_narration_reveal"
    return out_dir / f"{stem}.mp4", out_dir / f"{stem}_still.png"


def render_outputs(*, animation: bool, still: bool, mode: str) -> None:
    anim_path, still_path = _output_paths(mode)
    scene = bpy.context.scene

    if still:
        # Representative still: after corners in, before/at bonds for narration
        still_frame = FRAME_UNIT_CELL_HOLD_END if mode == "narration" else 1
        scene.frame_set(still_frame)
        scene.render.image_settings.file_format = "PNG"
        scene.render.filepath = str(still_path)
        bpy.ops.render.render(write_still=True)
        print(f"Wrote still: {still_path}")

    if animation:
        scene.render.image_settings.file_format = "FFMPEG"
        scene.render.ffmpeg.format = "MPEG4"
        scene.render.ffmpeg.codec = "H264"
        scene.render.filepath = str(anim_path.with_suffix(""))
        bpy.ops.render.render(animation=True)
        print(f"Wrote animation under: {anim_path.with_suffix('')}")


def main() -> None:
    args = parse_argv_after_double_dash()
    mode = "orbit" if "--orbit" in args else "narration"
    do_render = "--render" in args
    do_still = "--still" in args or do_render
    do_anim = "--render" in args and "--still-only" not in args
    if "--still-only" in args:
        do_still = True
        do_anim = False

    build_bcc_scene(mode=mode)

    if do_render or do_still or do_anim:
        render_outputs(animation=do_anim, still=do_still, mode=mode)
    else:
        blend_out = repo_root() / "renders" / f"bcc_{mode}.blend"
        blend_out.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(blend_out))
        print(f"Scene built ({mode}). Saved {blend_out}")
        print("Re-run with -- --render to export MP4 + still.")


if __name__ == "__main__":
    main()
