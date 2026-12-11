"""
2D polycrystalline grain-map template for Blender 4.2 LTS.

Renders a flat didactic map with orientation-tinted grains and dark
boundaries. Parameter timelines drive schematic process clips
(grain growth by default; ``--strain`` for drawing/swaging elongation).

Usage (from repo root)::

    blender -b -P scripts/blender/grain_map_2d.py
    blender -b -P scripts/blender/grain_map_2d.py -- --render
    blender -b -P scripts/blender/grain_map_2d.py -- --still-only
    blender -b -P scripts/blender/grain_map_2d.py -- --strain --render
"""

from __future__ import annotations

import sys
from pathlib import Path

import bpy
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
    GrainMapKeyframe,
    grain_boundary_segments,
    random_grain_map,
    sample_timeline,
    strain_demo_timeline,
    tessellate,
)

# --- didactic parameters ----------------------------------------------------
MAP_WIDTH = 1.6
MAP_HEIGHT = 1.0
N_GRAINS = 28
MAP_SEED = 42
Z_PLANE = 0.0
GRAIN_EXTRUDE = 0.008
BOUNDARY_RADIUS = 0.006
BOUNDARY_Z = 0.012
FPS = 24
ANIM_FRAMES = 96  # 4 s
STILL_FRAME = 72  # late growth / strain for a clear still
N_SAMPLES = 24
COLOR_BOUNDARY = (0.12, 0.14, 0.18, 1.0)
COLOR_LABEL = (0.12, 0.14, 0.18, 1.0)
COLOR_FRAME = (0.45, 0.48, 0.52, 1.0)


def _ortho_camera(bpy_mod, *, name: str = "Camera"):
    """Top-down orthographic camera framing the 2D map."""
    cam_data = bpy_mod.data.cameras.new(name)
    cam_data.type = "ORTHO"
    # Extra vertical pad so the process label under the map stays in frame (16:9).
    cam_data.ortho_scale = max(MAP_WIDTH, MAP_HEIGHT) * 1.55
    cam = bpy_mod.data.objects.new(name, cam_data)
    bpy_mod.context.collection.objects.link(cam)
    cx = 0.5 * MAP_WIDTH
    cy = 0.5 * MAP_HEIGHT - 0.06  # bias slightly toward the label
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


def _growth_keyframes(base) -> list[GrainMapKeyframe]:
    """Mild growth of the currently largest grains (clear didactic still)."""
    cells0 = tessellate(base)
    areas = sorted(enumerate(cells0), key=lambda ic: ic[1]["area"], reverse=True)
    n_grow = max(1, base.n_grains // 4)
    grow_idx = [i for i, _ in areas[:n_grow]]
    zero = np.zeros(base.n_grains, dtype=float)
    delta = zero.copy()
    delta[grow_idx] = 0.09
    return [
        GrainMapKeyframe(t=0.0, weight_delta=zero.copy(), label="polycrystal"),
        GrainMapKeyframe(t=0.2, weight_delta=zero.copy(), label="polycrystal"),
        GrainMapKeyframe(t=0.85, weight_delta=delta, label="grain growth (schematic)"),
        GrainMapKeyframe(t=1.0, weight_delta=delta.copy(), label="grain growth (schematic)"),
    ]


def _set_visibility_window(obj, f0: int, f1: int) -> None:
    """Show ``obj`` only on frames ``f0``..``f1`` (inclusive)."""
    obj.hide_viewport = True
    obj.hide_render = True
    if f0 > 1:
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
        f0 = 1
    else:
        f0 = 1 + int(round(((sample_index - 0.5) / (n_samples - 1)) * (ANIM_FRAMES - 1)))
    if sample_index == n_samples - 1:
        f1 = ANIM_FRAMES
    else:
        f1 = 1 + int(round(((sample_index + 0.5) / (n_samples - 1)) * (ANIM_FRAMES - 1)))
    return f0, f1


def build_grain_map_scene(*, mode: str = "growth") -> None:
    clear_scene(bpy)
    setup_didactic_world(bpy, color=(0.94, 0.95, 0.96, 1.0), strength=0.85)
    configure_eevee_didactic(bpy, resolution_x=1280, resolution_y=720, fps=FPS)
    _flat_top_light(bpy)
    _ortho_camera(bpy)

    mat_boundary = flat_material(bpy, "GrainBoundary", COLOR_BOUNDARY)
    mat_label = flat_material(bpy, "LabelInk", COLOR_LABEL)
    mat_frame = flat_material(bpy, "MapFrame", COLOR_FRAME)
    _draw_frame(bpy, mat_frame)

    base = random_grain_map(
        N_GRAINS,
        width=MAP_WIDTH,
        height=MAP_HEIGHT,
        seed=MAP_SEED,
        margin=0.06,
    )
    keyframes = strain_demo_timeline(base.n_grains) if mode == "strain" else _growth_keyframes(base)

    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = ANIM_FRAMES

    # Discrete morphology samples with visibility windows (stable headless path).
    for s in range(N_SAMPLES):
        u = s / (N_SAMPLES - 1)
        f0, f1 = _sample_frame_window(s, N_SAMPLES)
        gmap, label = sample_timeline(base, keyframes, u)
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
            text=label or "2D grain map",
            location=(0.5 * MAP_WIDTH, -0.08, 0.05),
            size=0.055,
            material=mat_label,
        )
        lbl.rotation_euler = (0.0, 0.0, 0.0)
        sample_objs.append(lbl)

        for obj in sample_objs:
            _set_visibility_window(obj, f0, f1)

    scene.frame_set(STILL_FRAME)


def _output_paths(mode: str) -> tuple[Path, Path]:
    out_dir = repo_root() / "renders"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = "grain_map_2d_strain" if mode == "strain" else "grain_map_2d"
    return out_dir / f"{stem}.mp4", out_dir / f"{stem}_still.png"


def render_outputs(*, animation: bool, still: bool, mode: str) -> None:
    anim_path, still_path = _output_paths(mode)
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
    mode = "strain" if "--strain" in args else "growth"
    do_render = "--render" in args
    do_still = "--still" in args or do_render
    do_anim = "--render" in args and "--still-only" not in args
    if "--still-only" in args:
        do_still = True
        do_anim = False

    build_grain_map_scene(mode=mode)

    if do_render or do_still or do_anim:
        render_outputs(animation=do_anim, still=do_still, mode=mode)
    else:
        blend_out = repo_root() / "renders" / f"grain_map_2d_{mode}.blend"
        blend_out.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(blend_out))
        print(f"Scene built ({mode}). Saved {blend_out}")
        print("Re-run with -- --render to export MP4 + still.")


if __name__ == "__main__":
    main()
