"""
2D recrystallization didactic animation for Blender 4.2 LTS.

Uses the grain-map template helpers: deformed/parent grains → new nuclei
appear → nuclei grow and consume the parent structure (schematic morphology,
not FEA / Potts / phase-field).

VO-friendly timing constants live at the top of this file.

Usage (from repo root)::

    blender -b -P scripts/blender/recrystallization.py
    blender -b -P scripts/blender/recrystallization.py -- --render
    blender -b -P scripts/blender/recrystallization.py -- --still-only
"""

from __future__ import annotations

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
    ensure_src_on_path,
    flat_material,
    look_at,
    mesh_from_polygon,
    parse_argv_after_double_dash,
    repo_root,
    setup_didactic_world,
)

ensure_src_on_path()

from crystallography.grain_map import (  # noqa: E402
    grain_boundary_segments,
    sample_recrystallization,
    tessellate,
)

# --- map / look -------------------------------------------------------------
MAP_WIDTH = 1.6
MAP_HEIGHT = 1.0
N_PARENT = 22
N_NUCLEI = 7
MAP_SEED = 11
Z_PLANE = 0.0
GRAIN_EXTRUDE = 0.008
BOUNDARY_RADIUS = 0.006
BOUNDARY_Z = 0.012
COLOR_BOUNDARY = (0.12, 0.14, 0.18, 1.0)
COLOR_LABEL = (0.12, 0.14, 0.18, 1.0)
COLOR_FRAME = (0.45, 0.48, 0.52, 1.0)

# --- VO-friendly timing (24 fps) --------------------------------------------
# Beat A (~2.0 s): hold deformed parent grains
# Beat B (~1.0 s): nuclei appear
# Beat C (~3.0 s): nuclei grow / consume parents
# Beat D (~1.0 s): hold recrystallized map
# Total ~7.0 s — room for short narration between labels.
FPS = 24
FRAME_START = 1
FRAME_PARENT_HOLD_END = 48  # end of deformed-parent hold
FRAME_NUCLEATION_END = 72  # nuclei visible
FRAME_GROWTH_END = 144  # growth largely complete
FRAME_END = 168  # recrystallized hold
ANIM_FRAMES = FRAME_END
STILL_FRAME = 128  # mid/late growth — clear RX morphology for the still
N_SAMPLES = 28  # discrete morphology samples across the clip


def _ortho_camera(bpy_mod, *, name: str = "Camera"):
    cam_data = bpy_mod.data.cameras.new(name)
    cam_data.type = "ORTHO"
    cam_data.ortho_scale = max(MAP_WIDTH, MAP_HEIGHT) * 1.55
    cam = bpy_mod.data.objects.new(name, cam_data)
    bpy_mod.context.collection.objects.link(cam)
    cx = 0.5 * MAP_WIDTH
    cy = 0.5 * MAP_HEIGHT - 0.06
    cam.location = (cx, cy, 2.8)
    look_at(cam, (cx, cy, Z_PLANE))
    bpy_mod.context.scene.camera = cam
    return cam


def _flat_top_light(bpy_mod) -> None:
    add_sun(bpy_mod, name="KeySun", energy=2.2, rotation_euler=(0.15, 0.05, 0.2))
    add_fill(bpy_mod, name="Fill", energy=120.0, location=(0.2, -0.4, 2.0))


def _grain_mesh_vertices(polygon, z: float = Z_PLANE):
    return [(float(x), float(y), z) for x, y in polygon]


def _draw_frame(bpy_mod, mat) -> None:
    corners = [
        (0.0, 0.0, Z_PLANE),
        (MAP_WIDTH, 0.0, Z_PLANE),
        (MAP_WIDTH, MAP_HEIGHT, Z_PLANE),
        (0.0, MAP_HEIGHT, Z_PLANE),
    ]
    for i in range(4):
        cylinder_between(
            bpy_mod,
            name=f"FrameEdge_{i:02d}",
            p0=corners[i],
            p1=corners[(i + 1) % 4],
            radius=BOUNDARY_RADIUS * 1.15,
            material=mat,
        )


def _set_visibility_window(obj, f0: int, f1: int) -> None:
    """Show ``obj`` only on frames ``f0``..``f1`` (inclusive)."""
    obj.hide_viewport = True
    obj.hide_render = True
    if f0 > FRAME_START:
        obj.keyframe_insert(data_path="hide_viewport", frame=f0 - 1)
        obj.keyframe_insert(data_path="hide_render", frame=f0 - 1)

    obj.hide_viewport = False
    obj.hide_render = False
    obj.keyframe_insert(data_path="hide_viewport", frame=f0)
    obj.keyframe_insert(data_path="hide_render", frame=f0)

    if f1 < ANIM_FRAMES:
        obj.hide_viewport = True
        obj.hide_render = True
        obj.keyframe_insert(data_path="hide_viewport", frame=f1 + 1)
        obj.keyframe_insert(data_path="hide_render", frame=f1 + 1)

    if obj.animation_data and obj.animation_data.action:
        for fcurve in obj.animation_data.action.fcurves:
            if fcurve.data_path.startswith("hide_"):
                for kp in fcurve.keyframe_points:
                    kp.interpolation = "CONSTANT"


def _sample_frame_window(sample_index: int, n_samples: int) -> tuple[int, int]:
    if sample_index == 0:
        f0 = FRAME_START
    else:
        f0 = FRAME_START + int(
            round(((sample_index - 0.5) / (n_samples - 1)) * (ANIM_FRAMES - FRAME_START))
        )
    if sample_index == n_samples - 1:
        f1 = ANIM_FRAMES
    else:
        f1 = FRAME_START + int(
            round(((sample_index + 0.5) / (n_samples - 1)) * (ANIM_FRAMES - FRAME_START))
        )
    return f0, f1


def _normalized_time_for_frame(frame: int) -> float:
    """Map animation frame → process time with VO beat pauses held in place."""
    f = float(frame)
    if f <= FRAME_PARENT_HOLD_END:
        # Hold early deformed state
        return 0.12
    if f <= FRAME_NUCLEATION_END:
        # Span nucleation beat
        u = (f - FRAME_PARENT_HOLD_END) / max(FRAME_NUCLEATION_END - FRAME_PARENT_HOLD_END, 1.0)
        return 0.22 + u * (0.34 - 0.22)
    if f <= FRAME_GROWTH_END:
        u = (f - FRAME_NUCLEATION_END) / max(FRAME_GROWTH_END - FRAME_NUCLEATION_END, 1.0)
        return 0.38 + u * (0.88 - 0.38)
    return 1.0


def build_recrystallization_scene() -> None:
    clear_scene(bpy)
    setup_didactic_world(bpy, color=(0.94, 0.95, 0.96, 1.0), strength=0.85)
    configure_eevee_didactic(bpy, resolution_x=1280, resolution_y=720, fps=FPS)
    _flat_top_light(bpy)
    _ortho_camera(bpy)

    mat_boundary = flat_material(bpy, "GrainBoundary", COLOR_BOUNDARY)
    mat_label = flat_material(bpy, "LabelInk", COLOR_LABEL)
    mat_frame = flat_material(bpy, "MapFrame", COLOR_FRAME)
    _draw_frame(bpy, mat_frame)

    scene = bpy.context.scene
    scene.frame_start = FRAME_START
    scene.frame_end = ANIM_FRAMES

    for s in range(N_SAMPLES):
        # Sample times follow VO beat mapping via representative frames
        mid_frame = FRAME_START + int(round((s / (N_SAMPLES - 1)) * (ANIM_FRAMES - FRAME_START)))
        u = _normalized_time_for_frame(mid_frame)
        f0, f1 = _sample_frame_window(s, N_SAMPLES)
        gmap, label = sample_recrystallization(
            u,
            n_parent=N_PARENT,
            n_nuclei=N_NUCLEI,
            width=MAP_WIDTH,
            height=MAP_HEIGHT,
            seed=MAP_SEED,
        )
        cells = tessellate(gmap)
        sample_objs = []

        for cell in cells:
            poly = cell["polygon"]
            if len(poly) < 3 or cell["area"] <= 1e-8:
                continue
            mat = flat_material(
                bpy,
                f"S{s:02d}_GrainMat_{cell['grain_id']:03d}",
                cell["color"],
            )
            obj = mesh_from_polygon(
                bpy,
                name=f"S{s:02d}_Grain_{cell['grain_id']:03d}",
                vertices=_grain_mesh_vertices(poly),
                material=mat,
                extrude=GRAIN_EXTRUDE,
            )
            if obj is not None:
                sample_objs.append(obj)

        for i, seg in enumerate(grain_boundary_segments(cells)):
            p0 = (float(seg[0, 0]), float(seg[0, 1]), BOUNDARY_Z)
            p1 = (float(seg[1, 0]), float(seg[1, 1]), BOUNDARY_Z)
            obj = cylinder_between(
                bpy,
                name=f"S{s:02d}_GB_{i:04d}",
                p0=p0,
                p1=p1,
                radius=BOUNDARY_RADIUS,
                material=mat_boundary,
            )
            if obj is not None:
                sample_objs.append(obj)

        lbl = didactic_label(
            bpy,
            name=f"S{s:02d}_Label",
            text=label or "recrystallization",
            location=(0.5 * MAP_WIDTH, -0.08, 0.05),
            size=0.055,
            material=mat_label,
        )
        lbl.rotation_euler = (0.0, 0.0, 0.0)
        sample_objs.append(lbl)

        for obj in sample_objs:
            _set_visibility_window(obj, f0, f1)

    scene.frame_set(STILL_FRAME)


def _output_paths() -> tuple[Path, Path]:
    out_dir = repo_root() / "renders"
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir / "recrystallization.mp4", out_dir / "recrystallization_still.png"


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

    build_recrystallization_scene()

    if do_render or do_still or do_anim:
        render_outputs(animation=do_anim, still=do_still)
    else:
        blend_out = repo_root() / "renders" / "recrystallization.blend"
        blend_out.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(blend_out))
        print(f"Scene built. Saved {blend_out}")
        print("Re-run with -- --render to export MP4 + still.")


if __name__ == "__main__":
    main()
