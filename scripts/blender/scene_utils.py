"""Shared bpy helpers for didactic EBSD animations (Blender 4.2)."""

from __future__ import annotations

import math
import sys
from pathlib import Path


def repo_root() -> Path:
    """Return repository root assuming this file lives in scripts/blender/."""
    return Path(__file__).resolve().parents[2]


def ensure_src_on_path() -> Path:
    """Put ``src/`` on ``sys.path`` so ``import crystallography`` works in Blender."""
    root = repo_root()
    src = root / "src"
    src_str = str(src)
    if src_str not in sys.path:
        sys.path.insert(0, src_str)
    return root


def parse_argv_after_double_dash(argv: list[str] | None = None) -> list[str]:
    """Return args after ``--`` (Blender forwards user args that way)."""
    if argv is None:
        argv = sys.argv
    if "--" in argv:
        return argv[argv.index("--") + 1 :]
    return []


def clear_scene(bpy) -> None:
    """Remove all objects, orphan meshes, and materials from the current file."""
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    for block in list(bpy.data.meshes):
        bpy.data.meshes.remove(block)
    for block in list(bpy.data.materials):
        bpy.data.materials.remove(block)
    for block in list(bpy.data.curves):
        bpy.data.curves.remove(block)


def setup_didactic_world(bpy, *, color=(0.92, 0.93, 0.95, 1.0), strength: float = 0.6) -> None:
    world = bpy.data.worlds.get("World") or bpy.data.worlds.new("World")
    bpy.context.scene.world = world
    world.use_nodes = True
    nodes = world.node_tree.nodes
    links = world.node_tree.links
    nodes.clear()
    bg = nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = color
    bg.inputs["Strength"].default_value = strength
    out = nodes.new("ShaderNodeOutputWorld")
    links.new(bg.outputs["Background"], out.inputs["Surface"])


def flat_material(
    bpy,
    name: str,
    color: tuple[float, float, float, float],
    *,
    alpha: float = 1.0,
    fadeable: bool = False,
):
    """Create a matte Principled material for a clean teaching look.

    When ``fadeable`` is True, enable alpha blending so Alpha can be keyframed
    for didactic fade-ins (Eevee / Eevee Next).
    """
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    bsdf = nodes.get("Principled BSDF")
    if bsdf is None:
        bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = color
    # Blender 4.x Principled sockets
    if "Roughness" in bsdf.inputs:
        bsdf.inputs["Roughness"].default_value = 0.85
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.15
    elif "Specular" in bsdf.inputs:
        bsdf.inputs["Specular"].default_value = 0.15
    if "Metallic" in bsdf.inputs:
        bsdf.inputs["Metallic"].default_value = 0.0
    if "Alpha" in bsdf.inputs:
        bsdf.inputs["Alpha"].default_value = float(alpha)

    if fadeable:
        # Blender 4.2 Eevee Next
        if hasattr(mat, "surface_render_method"):
            mat.surface_render_method = "BLENDED"
        if hasattr(mat, "blend_method"):
            mat.blend_method = "BLEND"
        if hasattr(mat, "use_backface_culling"):
            mat.use_backface_culling = False
        if hasattr(mat, "show_transparent_back"):
            mat.show_transparent_back = False
    return mat


def principled_bsdf(mat):
    """Return the Principled BSDF node for a material, if present."""
    if not mat or not mat.use_nodes:
        return None
    node = mat.node_tree.nodes.get("Principled BSDF")
    if node is not None:
        return node
    for candidate in mat.node_tree.nodes:
        if candidate.type == "BSDF_PRINCIPLED":
            return candidate
    return None


def keyframe_alpha(mat, frame: int, value: float, *, interpolation: str = "BEZIER") -> None:
    """Keyframe material Alpha for fade in/out."""
    bsdf = principled_bsdf(mat)
    if bsdf is None or "Alpha" not in bsdf.inputs:
        raise RuntimeError(f"Material {mat.name!r} has no Alpha input to keyframe")
    bsdf.inputs["Alpha"].default_value = float(value)
    bsdf.inputs["Alpha"].keyframe_insert("default_value", frame=frame)
    # Soft ease for didactic fades
    action = mat.node_tree.animation_data.action if mat.node_tree.animation_data else None
    if action is not None:
        for fcurve in action.fcurves:
            if fcurve.data_path.endswith("default_value"):
                for kp in fcurve.keyframe_points:
                    if int(kp.co[0]) == int(frame):
                        kp.interpolation = interpolation
                        if interpolation == "BEZIER":
                            kp.easing = "EASE_IN_OUT"


def keyframe_location_rotation(obj, frame: int, target=(0.5, 0.5, 0.5)) -> None:
    """Insert location + rotation keyframes, aiming ``obj`` at ``target``."""
    look_at(obj, target)
    obj.keyframe_insert(data_path="location", frame=frame)
    obj.keyframe_insert(data_path="rotation_euler", frame=frame)


def add_sun(bpy, name: str = "KeySun", energy: float = 3.0, rotation_euler=(0.9, 0.2, 0.4)):
    light_data = bpy.data.lights.new(name=name, type="SUN")
    light_data.energy = energy
    light_data.angle = math.radians(5.0)
    obj = bpy.data.objects.new(name, light_data)
    bpy.context.collection.objects.link(obj)
    obj.rotation_euler = rotation_euler
    return obj


def add_fill(bpy, name: str = "Fill", energy: float = 200.0, location=(-3.0, -2.5, 2.0)):
    light_data = bpy.data.lights.new(name=name, type="AREA")
    light_data.energy = energy
    light_data.size = 4.0
    obj = bpy.data.objects.new(name, light_data)
    bpy.context.collection.objects.link(obj)
    obj.location = location
    return obj


def ensure_camera(bpy, name: str = "Camera", location=(3.4, -3.4, 2.4), lens: float = 50.0):
    cam_data = bpy.data.cameras.new(name)
    cam_data.lens = lens
    cam = bpy.data.objects.new(name, cam_data)
    bpy.context.collection.objects.link(cam)
    cam.location = location
    bpy.context.scene.camera = cam
    return cam


def look_at(obj, target=(0.5, 0.5, 0.5)) -> None:
    """Point ``obj`` -Z axis toward ``target`` (Blender camera convention)."""
    import mathutils

    loc = obj.location
    direction = mathutils.Vector(target) - loc
    obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def configure_eevee_didactic(bpy, *, resolution_x: int = 1280, resolution_y: int = 720, fps: int = 24):
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE_NEXT"
    # Fallback name used by some builds / docs
    if scene.render.engine not in {"BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"}:
        try:
            scene.render.engine = "BLENDER_EEVEE"
        except Exception:
            pass
    scene.render.resolution_x = resolution_x
    scene.render.resolution_y = resolution_y
    scene.render.resolution_percentage = 100
    scene.render.fps = fps
    scene.render.image_settings.file_format = "FFMPEG"
    scene.render.ffmpeg.format = "MPEG4"
    scene.render.ffmpeg.codec = "H264"
    scene.render.ffmpeg.constant_rate_factor = "MEDIUM"
    scene.render.film_transparent = False
    # Soft flat background via world; disable bloom-like extras if present
    if hasattr(scene, "eevee"):
        eevee = scene.eevee
        for attr, value in (
            ("use_bloom", False),
            ("use_gtao", True),
            ("taa_render_samples", 8),  # flat didactic look; keep renders fast
        ):
            if hasattr(eevee, attr):
                setattr(eevee, attr, value)


def cylinder_between(bpy, name: str, p0, p1, radius: float, material):
    """Create a cylinder mesh between two points (teaching bond / edge)."""
    import mathutils

    p0 = mathutils.Vector(p0)
    p1 = mathutils.Vector(p1)
    direction = p1 - p0
    length = direction.length
    if length < 1e-8:
        return None

    bpy.ops.mesh.primitive_cylinder_add(radius=radius, depth=length, location=(0, 0, 0))
    obj = bpy.context.active_object
    obj.name = name
    obj.rotation_mode = "QUATERNION"
    obj.rotation_quaternion = direction.to_track_quat("Z", "Y")
    obj.location = (p0 + p1) / 2.0
    if obj.data.materials:
        obj.data.materials[0] = material
    else:
        obj.data.materials.append(material)
    return obj


def uv_sphere(bpy, name: str, location, radius: float, material):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=radius, location=location, segments=32, ring_count=16)
    obj = bpy.context.active_object
    obj.name = name
    if obj.data.materials:
        obj.data.materials[0] = material
    else:
        obj.data.materials.append(material)
    bpy.ops.object.shade_smooth()
    return obj


def mesh_from_polygon(bpy, name: str, vertices, material, *, extrude: float = 0.0):
    """Create a flat (optionally thin) mesh face from ordered polygon vertices."""
    import bmesh
    import mathutils

    verts = [mathutils.Vector(v) for v in vertices]
    if len(verts) < 3:
        return None

    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)

    bm = bmesh.new()
    bm_verts = [bm.verts.new(v) for v in verts]
    face = bm.faces.new(bm_verts)
    bm.normal_update()
    if extrude > 0:
        # Slight thickness so Eevee catches the plane from both sides cleanly.
        normal = face.normal.copy()
        result = bmesh.ops.extrude_face_region(bm, geom=[face])
        extruded = [ele for ele in result["geom"] if isinstance(ele, bmesh.types.BMVert)]
        bmesh.ops.translate(bm, verts=extruded, vec=normal * extrude)
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()

    if obj.data.materials:
        obj.data.materials[0] = material
    else:
        obj.data.materials.append(material)
    return obj


def didactic_label(
    bpy,
    name: str,
    text: str,
    *,
    location=(0.0, 0.0, 0.0),
    size: float = 0.28,
    material=None,
    track_to=None,
):
    """Create a flat 3D text object for teaching labels."""
    curve = bpy.data.curves.new(name=name, type="FONT")
    curve.body = text
    curve.size = size
    curve.align_x = "CENTER"
    curve.align_y = "CENTER"
    obj = bpy.data.objects.new(name, curve)
    bpy.context.collection.objects.link(obj)
    obj.location = location
    if material is not None:
        if obj.data.materials:
            obj.data.materials[0] = material
        else:
            obj.data.materials.append(material)
    if track_to is not None:
        look_at(obj, track_to)
    return obj


def set_visibility_keyframes(obj, visible_frames: list[tuple[int, bool]]) -> None:
    """Key hide_viewport / hide_render at ``(frame, visible)`` pairs."""
    for frame, visible in visible_frames:
        obj.hide_viewport = not visible
        obj.hide_render = not visible
        obj.keyframe_insert(data_path="hide_viewport", frame=frame)
        obj.keyframe_insert(data_path="hide_render", frame=frame)
    if obj.animation_data and obj.animation_data.action:
        for fcurve in obj.animation_data.action.fcurves:
            if fcurve.data_path.startswith("hide_"):
                for kp in fcurve.keyframe_points:
                    kp.interpolation = "CONSTANT"
