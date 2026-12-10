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
SCRIPT="$ROOT/scripts/blender/bcc_unit_cell.py"

case "$DEMO" in
  bcc|bcc_unit_cell)
    if [[ -f "$TEMPLATE" ]]; then
      exec "$BLENDER_BIN" -b "$TEMPLATE" -P "$SCRIPT" -- --render
    else
      echo "Note: assets/template.blend missing; script will self-bootstrap the scene."
      exec "$BLENDER_BIN" -b -P "$SCRIPT" -- --render
    fi
    ;;
  template)
    exec "$BLENDER_BIN" -b -P "$ROOT/scripts/blender/create_template.py"
    ;;
  *)
    echo "Usage: $0 [bcc|template]" >&2
    exit 2
    ;;
esac
