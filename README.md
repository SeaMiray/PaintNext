# 3D Blend Painter (`blend_painter_3d`)

A Blender 5.3+ procedural material authoring, bounded 3D decal projection, EEVEE/Cycles DLSS preview, and PBR texture baking extension.

Maintained by **PainterNext** · Licensed under **GPL-3.0-or-later**.

---

## Features

- **Lightweight Procedural Layer Stack (`core/node_builders.py`)**:
  - `BP Layer` / `BP Layer Full`, `BP Mix Layers` / `BP Mix Layers Full`, `BP Dynamic Mixer` (2–32 slots), `BP Height Stack` (single-bump height combiner), `BP Mask Adjust`, and `BP Attr` nodes built natively for Blender 5.3+ (`Principled BSDF` socket-name mapping, zero deprecated shader nodes).
  - Smart 2/3-layer stack assembly, 1-click *Expand to 2 Layers*, *Swap Layers*, *Smart Auto-Connect*, and lane *Auto-Frame* (`Color`, `Decals`, `Roughness`, `Normal`, `Masks`).
- **Clean-Room Built-In Utility Node Library (`core/utility_nodes.py`)**:
  - Built-in procedural nodes (`BP Grunge`, `Edges`, `Cavity`, `All Edges`, `Plane Borders`, `Normal Edge`, `Slope`, `Altitude`, `Directional Mask`, `Streaks Mask`, `Local Mask`, `Painted Mask`, `BP Weathering`, math/blend nodes, physical metal color presets, `Image Data Extractor`, and decal coordinate modules).
  - Searchable Node Library panel with bilingual keywords, Favorites, Recent history, and optional external `.blend` library folder support.
- **Viewport Preview & EEVEE Budget (`core/preview_engine.py`, `core/shader_stats.py`, `core/node_viewer.py`)**:
  - One-click toggle between **EEVEE Fast** and **Cycles DLSS** (`Ctrl+Shift+F`).
  - Reachable shader node budget analyzer (`SAFE` / `MEDIUM` / `HEAVY` / `RISK`) and nested **Solo** node viewer (`Ctrl+Alt+LMB`).
- **Bounded 3D Decal Projection (`core/decal_engine.py`, `core/decal_placer.py`)**:
  - Z-bounded, normal-angle and backface-culled cube projectors organized in per-scene `BP_Decals` collections with interactive surface placement, Ctrl+Click stamping, and modular `Bump`, `Grid Array`, `Symmetry`, and `Circular Array` transforms.
- **Masks & Geometry Tools (`core/curvature.py`, `core/streaks.py`, `core/id_masks.py`, `core/wear_dirt.py`, `core/paint_masks.py`, `core/color_attributes.py`, `core/bevel_repair.py`)**:
  - Fast EEVEE geometry curvature (`bp_edges`, `bp_cavity`, `bp_curvature`), Streaks attributes (`bp_vertical_gradient`, `bp_no_covered`), per-object ID Color Masks (with UDIM support and 3D Viewport eyedropper), Wear & Proximity Dirt masks, Texture Paint masks with `Alt+M` Material/Mask display toggle, Color Attribute Mask Reader, and Edit Mode **Repair Bevel** (`Y`).
- **Fast PBR Baker & Smart Cache (`core/baker.py`, `core/bake_presets.py`, `core/cache_management.py`)**:
  - Multi-pass PBR baking (Color, Roughness, Metallic, Normal GL/DX, AO, Alpha, Emission, Height, Subsurface, ORM packing, UDIM), game-engine export presets (Unreal Engine 5, Unity URP/HDRP, glTF, Godot, Blender PBR), and per-node Smart Cache / Freeze Layer.
- **Saved User Materials & Layer Presets (`core/user_materials.py`, `core/layer_presets.py`, `core/asset_library.py`)**:
  - Save/apply/append reusable materials and layer presets with native Blender Asset Browser catalog integration.

---

## Requirements

- **Blender 5.3.0 or newer** (uses Blender 5.3 `Principled BSDF` socket APIs, `NodeTreeInterface`, and Blender Extensions packaging).
- Zero external Python dependencies (built solely with Python standard library, Blender API, and Blender's bundled `NumPy`).

---

## Installation

### From a Built Extension Archive

1. Build the extension archive (or grab a release zip from Releases).
2. In Blender 5.3+, open **Edit → Preferences → Get Extensions → Install from Disk...** and select `dist/3d_blend_painter_<version>.zip`.
3. Enable **3D Blend Painter** in Add-ons / Extensions.

### External Node Library Setup (Optional)

`3D Blend Painter` includes all core utility, mask, blend, metal, and decal nodes built-in. To browse your own custom `.blend` node-group packs (with optional `.png`/`.jpg`/`.bip` thumbnails or `thumbnails/index.json`):

1. Open **Edit → Preferences → Add-ons / Extensions → 3D Blend Painter → Library Categories**.
2. Set **External Node Library Folder** to your `.blend` folder or `.blend` file.
3. Click **Refresh Library** (or use the refresh button in the Shader Editor *Node Library* panel).

---

## Building the Extension Package

Run the packaging script (requires Blender 5.3+ in `PATH` or specified via `BLENDER_EXE`):

```bash
python scripts/build_extension.py
```

The built extension archive is written to `dist/3d_blend_painter_<version>.zip`.

To regenerate the 35 monochrome UI icons (requires `numpy` and `Pillow`):

```bash
python scripts/generate_icons.py
```

---

## Running Tests

Run the regression suite against Blender 5.3+:

```bash
BLENDER_EXE="/path/to/blender" python tests/run_all_tests.py
```

On Windows PowerShell:

```powershell
$env:BLENDER_EXE = "C:\Path\To\blender.exe"
python tests/run_all_tests.py
```

If `blender` is already on your `PATH`, setting `BLENDER_EXE` is optional.

---

## License

This project is licensed under the **GNU General Public License v3.0 or later** (`GPL-3.0-or-later`). See [LICENSE](LICENSE) for the full license text.
