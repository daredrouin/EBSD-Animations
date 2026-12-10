# EBSD-Animations

Didactic crystallography / EBSD teaching animations with **Python + Blender 4.2 LTS**.

Math lives in Blender-agnostic helpers (`src/crystallography/`, NumPy). Scene scripts under `scripts/blender/` build meshes and keyframes with a clean flat teaching look.

## Requirements

- Python ≥ 3.10 with NumPy (and pytest for tests)
- [Blender 4.2 LTS](https://www.blender.org/download/lts/4-2/) on `PATH` as `blender` (or set `BLENDER_BIN`)

```bash
python -m pip install -r requirements.txt
# or: pip install -e ".[dev]"
```

## Layout

```text
src/crystallography/     # lattices, Miller indices, stereographic projection
scripts/blender/         # bpy demos (BCC unit cell first)
assets/                  # optional template.blend (generate locally)
tests/                   # pytest for helpers
renders/                 # gitignored outputs
```

## Crystallography helpers (no Blender)

```bash
pytest
```

## Blender: BCC unit cell (first demo)

Scripts **self-bootstrap** camera, lights, and world when `assets/template.blend` is missing.

```bash
# Build scene and save renders/bcc_unit_cell.blend
blender -b -P scripts/blender/bcc_unit_cell.py

# Render MP4 + still into renders/
blender -b -P scripts/blender/bcc_unit_cell.py -- --render

# Still only
blender -b -P scripts/blender/bcc_unit_cell.py -- --still-only

# Wrapper
./scripts/render.sh bcc
```

### Optional template

```bash
blender -b -P scripts/blender/create_template.py
blender -b assets/template.blend -P scripts/blender/bcc_unit_cell.py -- --render
```

Open the same scripts in the Blender 4.2 GUI (Scripting workspace) for interactive lighting tweaks.

## Animation roadmap

1. **BCC unit cell** (this repo) — atoms, edges, NN bonds, orbit camera  
2. Crystal plane families `{hkl}`  
3. Pole figure generation  

## Notes

- Target look: flat colors, clear geometry, not cinematic.
- Prefer Eevee for fast didactic clips; switch engines in the scene script if needed.
- Large renders stay out of git (`renders/`).
