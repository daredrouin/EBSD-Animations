#!/usr/bin/env bash
# Headless render helpers for Blender 4.2 LTS.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

BLENDER_BIN="${BLENDER_BIN:-blender}"
DEMO="${1:-bcc}"

if ! command -v "$BLENDER_BIN" >/dev/null 2>&1; then
  echo "Blender not found (looked for: $BLENDER_BIN)." >&2
  echo "Install Blender 4.2 LTS and ensure it is on PATH, or set BLENDER_BIN." >&2
  exit 127
fi

TEMPLATE="$ROOT/assets/template.blend"

run_demo() {
  local script="$1"
  if [[ -f "$TEMPLATE" ]]; then
    exec "$BLENDER_BIN" -b "$TEMPLATE" -P "$script" -- --render
  else
    echo "Note: assets/template.blend missing; script will self-bootstrap the scene."
    exec "$BLENDER_BIN" -b -P "$script" -- --render
  fi
}

case "$DEMO" in
  bcc|bcc_unit_cell)
    run_demo "$ROOT/scripts/blender/bcc_unit_cell.py"
    ;;
  planes|plane_families|plane-families)
    run_demo "$ROOT/scripts/blender/plane_families.py"
    ;;
  grain-map|grain_map|grain-map-2d|grains)
    run_demo "$ROOT/scripts/blender/grain_map_2d.py"
    ;;
  grain-map-strain|grain_map_strain|strain)
    if [[ -f "$TEMPLATE" ]]; then
      exec "$BLENDER_BIN" -b "$TEMPLATE" -P "$ROOT/scripts/blender/grain_map_2d.py" -- --strain --render
    else
      echo "Note: assets/template.blend missing; script will self-bootstrap the scene."
      exec "$BLENDER_BIN" -b -P "$ROOT/scripts/blender/grain_map_2d.py" -- --strain --render
    fi
    ;;
  recrystallization|rx|recrystallize)
    run_demo "$ROOT/scripts/blender/recrystallization.py"
    ;;
  swaging|swaging-drawing|drawing|swage)
    run_demo "$ROOT/scripts/blender/swaging_drawing.py"
    ;;
  template)
    exec "$BLENDER_BIN" -b -P "$ROOT/scripts/blender/create_template.py"
    ;;
  *)
    echo "Usage: $0 [bcc|planes|grain-map|grain-map-strain|recrystallization|swaging|template]" >&2
    exit 2
    ;;
esac
