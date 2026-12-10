"""
Create ``assets/template.blend`` for Blender 4.2 (didactic camera/lights/world).

Run once after installing Blender::

    blender -b -P scripts/blender/create_template.py

Demo scripts also self-bootstrap when this file is missing.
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
    ensure_camera,
    look_at,
    repo_root,
    setup_didactic_world,
)


def main() -> None:
    clear_scene(bpy)
    setup_didactic_world(bpy)
    configure_eevee_didactic(bpy)
    add_sun(bpy)
    add_fill(bpy)
    cam = ensure_camera(bpy, location=(3.4, -3.4, 2.4))
    look_at(cam, (0.5, 0.5, 0.5))

    assets = repo_root() / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    out = assets / "template.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(out))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
