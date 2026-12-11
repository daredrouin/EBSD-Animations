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
src/crystallography/     # lattices, Miller planes, projections, 2D grain maps
scripts/blender/         # bpy demos (BCC cell, plane families, 2D grain map, …)
assets/                  # optional template.blend (generate locally)
tests/                   # pytest for helpers
renders/                 # gitignored outputs
```

## Crystallography helpers (no Blender)

```bash
pytest
```

## Blender demos

Default animation is a **narrated tungsten BCC reveal**:

1. Close on one tungsten atom (body center)
2. Slight zoom out
3. Eight corner atoms fade in
4. Hold — “this is a BCC unit cell”
5. Nearest-neighbor bonds fade in

Scripts **self-bootstrap** camera, lights, and world when `assets/template.blend` is missing.

### BCC unit cell

```bash
# Build narrated scene and save renders/bcc_narration.blend
blender -b -P scripts/blender/bcc_unit_cell.py

# Render narrated MP4 + still into renders/
blender -b -P scripts/blender/bcc_unit_cell.py -- --render

# Continuous orbit of the full cell (alternate)
blender -b -P scripts/blender/bcc_unit_cell.py -- --orbit --render

# Still only
blender -b -P scripts/blender/bcc_unit_cell.py -- --still-only

./scripts/render.sh bcc
```

### Crystal plane families `{100}` / `{110}` / `{111}`

Midplanes cut the BCC cell; members of one family share a color so equivalence is obvious. The clip cycles families while the camera orbits.

```bash
blender -b -P scripts/blender/plane_families.py -- --render
blender -b -P scripts/blender/plane_families.py -- --still-only
./scripts/render.sh planes
```

### 2D grain-map template (polycrystal processes)

Reusable **schematic** polycrystalline map (weighted Voronoi seeds + parameter timelines). Teaching morphology only — not FEA.

Helpers (`src/crystallography/grain_map.py`):

| Piece | Role |
| --- | --- |
| `GrainMap2D` / `random_grain_map` | Seeds, grain IDs, orientation colors, domain |
| `tessellate` | Clipped Voronoi / weighted cells + boundary segments |
| `grow_grains` / `shrink_grains` | Weight bumps → boundary migration (grain growth) |
| `apply_strain` | Affine stretch (swaging / drawing elongation) |
| `nucleate_grains` | New seeds (recrystallization stub) |
| `GrainMapKeyframe` / `sample_timeline` | Drive a process from a short parameter curve |

**Author a new process clip**

1. Build or load a base map (`random_grain_map` or your own seeds).
2. Write a list of `GrainMapKeyframe(t, weight_delta=…, stretch_x=…, stretch_y=…, label=…)`.
3. Either call `sample_timeline` from a thin Blender script (see `grain_map_2d.py`) or extend that script’s `mode` branch.
4. Keep labels short and schematic (`grain growth (schematic)`, etc.).

Demo (mild grain growth by default; `--strain` for drawing-style elongation):

```bash
blender -b -P scripts/blender/grain_map_2d.py -- --render
blender -b -P scripts/blender/grain_map_2d.py -- --still-only
blender -b -P scripts/blender/grain_map_2d.py -- --strain --render
./scripts/render.sh grain-map
./scripts/render.sh grain-map-strain
```

### Recrystallization (2D grain map)

Schematic **deformed parents → nuclei appear → nuclei grow / consume parents**. Teaching morphology only (weighted Voronoi + `nucleate_grains` / weight bumps).

VO timing constants (`FRAME_PARENT_HOLD_END`, `FRAME_NUCLEATION_END`, `FRAME_GROWTH_END`, `FRAME_END`, …) live at the top of `scripts/blender/recrystallization.py` (~7 s at 24 fps).

```bash
blender -b -P scripts/blender/recrystallization.py -- --render
blender -b -P scripts/blender/recrystallization.py -- --still-only
./scripts/render.sh recrystallization
```

### Swaging / hand-drawing strain (2D grain map)

Schematic **annealed polycrystal → elongate along the drawing axis (x) / shrink transverse (y)**, with optional mild shrink of some grains. Teaching morphology only (`apply_strain` + `shrink_grains` — not FEA).

VO timing constants (`FRAME_ANNEALED_HOLD_END`, `FRAME_DRAW_END`, `FRAME_END`, …) live at the top of `scripts/blender/swaging_drawing.py` (~6.5 s at 24 fps).

```bash
blender -b -P scripts/blender/swaging_drawing.py -- --render
blender -b -P scripts/blender/swaging_drawing.py -- --still-only
./scripts/render.sh swaging
```

### Optional template

```bash
blender -b -P scripts/blender/create_template.py
blender -b assets/template.blend -P scripts/blender/plane_families.py -- --render
```

Open the same scripts in the Blender 4.2 GUI (Scripting workspace) for interactive lighting tweaks.

## Animation roadmap

1. **BCC unit cell** — atoms, edges, NN bonds, orbit / narrated reveal  
2. **Crystal plane families `{hkl}`** — midplanes cutting the cell with family labels  
3. Pole figure generation  
4. Grain boundary (two-crystal misorientation sketch)  
5. **2D grain-map template** — growth / strain process clips  
6. **Recrystallization** — nuclei appear and grow on a deformed parent map  
7. **Swaging / drawing strain** — equiaxed → elongated grains along the drawing axis  

## Notes

- Target look: flat colors, clear geometry, not cinematic.
- Prefer Eevee for fast didactic clips; switch engines in the scene script if needed.
- Large renders stay out of git (`renders/`).
