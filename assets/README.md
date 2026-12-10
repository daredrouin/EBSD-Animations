# Assets

## `template.blend` (optional)

Shared didactic camera, lights, and world for Blender **4.2 LTS**.

Generate it locally (file is not required for demos — scripts self-bootstrap):

```bash
blender -b -P scripts/blender/create_template.py
# or
./scripts/render.sh template
```

Then run demos with:

```bash
blender -b assets/template.blend -P scripts/blender/bcc_unit_cell.py -- --render
blender -b assets/template.blend -P scripts/blender/plane_families.py -- --render
```

`*.blend` templates may be committed once generated; Blender backup files (`*.blend1`) stay gitignored.
