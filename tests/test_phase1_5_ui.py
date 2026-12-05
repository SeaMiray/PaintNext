"""Phase 1.5 Verification Gate: Refreshed UI registration, icons, operator wiring & poll safety."""

from __future__ import annotations

import ast
import re
import sys
import warnings
from pathlib import Path

import bpy

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = WORKSPACE_ROOT / "src"
PKG_DIR = SRC_DIR / "blend_painter_3d"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def _valid_blender_icons() -> set[str]:
    prop = bpy.types.UILayout.bl_rna.functions["label"].parameters["icon"]
    return {item.identifier for item in prop.enum_items}


def _extract_str_branches(expr: ast.AST | None) -> list[str]:
    """Extract string constant branches from a literal or conditional IfExp."""
    if expr is None:
        return []
    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        return [expr.value]
    if isinstance(expr, ast.IfExp):
        return _extract_str_branches(expr.body) + _extract_str_branches(expr.orelse)
    return []


def _scan_ui_sources() -> tuple[set[str], set[str], set[str], set[str], set[str]]:
    """Inspect .py files in src/blend_painter_3d for icons (Blender & custom), operators, menus, popovers."""
    from blend_painter_3d.constants import LIBRARY_CATEGORIES

    icons_used: set[str] = set()
    custom_icons_used: set[str] = set()
    ops_used: set[str] = set()
    menus_used: set[str] = set()
    popovers_used: set[str] = set()
    hardcoded_icon_values: list[str] = []

    ui_parts = {"ui", "preferences.py"}

    for py_path in PKG_DIR.rglob("*.py"):
        text = py_path.read_text(encoding="utf-8")
        if re.search(r"icon_value\s*=\s*\d+", text):
            hardcoded_icon_values.append(str(py_path))

        rel_parts = set(py_path.relative_to(PKG_DIR).parts)
        is_ui_source = bool(rel_parts & ui_parts)

        tree = ast.parse(text, filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Attribute):
                    fname = node.func.attr
                    if fname == "operator" and node.args and isinstance(node.args[0], ast.Constant):
                        if isinstance(node.args[0].value, str):
                            ops_used.add(node.args[0].value)
                    elif fname == "menu" and node.args and isinstance(node.args[0], ast.Constant):
                        if isinstance(node.args[0].value, str):
                            menus_used.add(node.args[0].value)
                    elif fname == "popover":
                        for kw in node.keywords:
                            if kw.arg == "panel" and isinstance(kw.value, ast.Constant):
                                popovers_used.add(str(kw.value.value))
                else:
                    fname = node.func.id if isinstance(node.func, ast.Name) else ""

                if fname in {"icon_kw", "get_ui_icon_id"}:
                    if node.args:
                        custom_icons_used.update(
                            s for s in _extract_str_branches(node.args[0]) if s.startswith("bp_")
                        )
                    if len(node.args) >= 2:
                        icons_used.update(
                            s for s in _extract_str_branches(node.args[1]) if s and s != "NONE"
                        )
                    for kw in node.keywords:
                        if kw.arg == "fallback":
                            icons_used.update(
                                s for s in _extract_str_branches(kw.value) if s and s != "NONE"
                            )

                for kw in node.keywords:
                    if kw.arg == "icon":
                        icons_used.update(
                            s for s in _extract_str_branches(kw.value) if s and s != "NONE"
                        )
            elif is_ui_source and isinstance(node, ast.Tuple):
                elts = node.elts
                for idx, elt in enumerate(elts):
                    if isinstance(elt, ast.Constant) and isinstance(elt.value, str) and elt.value.startswith("bp_"):
                        custom_icons_used.add(elt.value)
                        if idx + 1 < len(elts):
                            nxt = elts[idx + 1]
                            if isinstance(nxt, ast.Constant) and isinstance(nxt.value, str) and nxt.value != "NONE":
                                icons_used.add(nxt.value)

    for _cat_id, _lbl, cat_fallback, _def in LIBRARY_CATEGORIES:
        icons_used.add(cat_fallback)

    assert not hardcoded_icon_values, f"Hardcoded numeric icon_value found: {hardcoded_icon_values}"
    return icons_used, ops_used, menus_used, popovers_used, custom_icons_used


def _check_pie_menu_structure() -> None:
    """Enforce strictly <=4 cardinal slots and no submenu inside aligned rows in BP_MT_PieMenu.draw."""
    pie_path = PKG_DIR / "ui" / "pie_menu.py"
    tree = ast.parse(pie_path.read_text(encoding="utf-8"), filename=str(pie_path))

    draw_fn = None
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "BP_MT_PieMenu":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "draw":
                    draw_fn = item
                    break
    assert draw_fn is not None, "BP_MT_PieMenu.draw not found"

    pie_slot_methods = {"box", "column", "row", "operator", "menu", "label", "separator", "split"}
    pie_slot_calls = 0
    row_submenu_calls: list[str] = []

    for sub in ast.walk(draw_fn):
        if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
            recv = sub.func.value
            if isinstance(recv, ast.Name) and recv.id == "pie" and sub.func.attr in pie_slot_methods:
                pie_slot_calls += 1
            if sub.func.attr == "menu" and isinstance(recv, ast.Name) and recv.id in {"row", "frow"}:
                row_submenu_calls.append(f"{recv.id}.menu(...) line {sub.lineno}")

    assert pie_slot_calls == 4, (
        f"BP_MT_PieMenu.draw must populate strictly 4 cardinal pie slots (found {pie_slot_calls})"
    )
    assert not row_submenu_calls, f"Submenus must sit on their own column line, not in rows: {row_submenu_calls}"
    print(f"[PASS] BP_MT_PieMenu structural guard passed ({pie_slot_calls} cardinal slots, 0 row submenus)")


def run_tests() -> None:
    import blend_painter_3d
    from blend_painter_3d.ui import UI_CLASSES
    from blend_painter_3d.ui.common import estimate_bake_mb
    from blend_painter_3d.core.context_utils import get_scene_props

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        blend_painter_3d.register()
        blend_painter_3d.unregister()
        blend_painter_3d.register()

    dep_warnings = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert not dep_warnings, f"DeprecationWarnings on UI register: {[str(w.message) for w in dep_warnings]}"

    # 1. Check unique bl_idname across all registered classes
    seen_ids: set[str] = set()
    for cls in blend_painter_3d.CLASSES:
        bid = getattr(cls, "bl_idname", None)
        if bid:
            assert bid not in seen_ids, f"Duplicate bl_idname: {bid}"
            seen_ids.add(bid)

    # 2. Check all icon literals, custom icons, operators, menus, and popovers exist in Blender 5.3
    icons_used, ops_used, menus_used, popovers_used, custom_icons_used = _scan_ui_sources()
    valid_icons = _valid_blender_icons()
    bad_icons = sorted(i for i in icons_used if i not in valid_icons)
    assert not bad_icons, f"Invalid Blender 5.3 icon literals: {bad_icons}"

    from blend_painter_3d.core import previews

    assets_dir = PKG_DIR / "assets"
    assert not (assets_dir / "library.blend").exists(), "Commercial library.blend must not be shipped"
    assert not (assets_dir / "thumbnails").exists(), "Commercial thumbnails folder must not be shipped"
    assert (PKG_DIR / "LICENSE").is_file(), "Package LICENSE file missing"

    icons_dir = assets_dir / "icons"

    disk_custom_icons = {p.stem for p in icons_dir.glob("*.png")}
    missing_custom = sorted(custom_icons_used - disk_custom_icons)
    orphan_custom = sorted(disk_custom_icons - custom_icons_used)
    assert len(custom_icons_used) == 35, f"Expected 35 curated monochrome icons, got {len(custom_icons_used)}: {sorted(custom_icons_used)}"
    assert not missing_custom, f"Referenced custom icons missing on disk: {missing_custom}"
    assert not orphan_custom, f"Orphan unreferenced PNGs in assets/icons: {orphan_custom}"

    loaded_icons = previews.load_ui_icons()
    for cname in sorted(custom_icons_used):
        prev = loaded_icons.get(cname)
        assert prev is not None, f"Custom icon '{cname}' failed to load into ImagePreviewCollection"
        assert tuple(prev.icon_size) == (32, 32), f"Unexpected icon_size for {cname}: {tuple(prev.icon_size)}"
        assert prev.image_size[0] >= 64 and prev.image_size[1] >= 64, (
            f"Custom icon '{cname}' image_size too small: {tuple(prev.image_size)}"
        )
        assert any(((px >> 24) & 0xFF) != 0 for px in prev.icon_pixels), (
            f"Custom icon '{cname}' has all-zero alpha pixels"
        )

    # Verify icon_kw background fallback and non-zero GUI icon_id routing
    assert previews.icon_kw("bp_logo", "SHADING_TEXTURE") == {"icon": "SHADING_TEXTURE"}
    assert previews.icon_kw("bp_paint_multiply", "NONE") == {}
    orig_get_id = previews.get_ui_icon_id
    try:
        previews.get_ui_icon_id = lambda _name: 9999
        assert previews.icon_kw("bp_logo", "SHADING_TEXTURE") == {"icon_value": 9999}
    finally:
        previews.get_ui_icon_id = orig_get_id

    for op_id in sorted(ops_used):
        mod_name, fn_name = op_id.split(".", 1)
        assert hasattr(bpy.ops, mod_name) and hasattr(getattr(bpy.ops, mod_name), fn_name), (
            f"UI references unregistered operator '{op_id}'"
        )

    for menu_id in sorted(menus_used):
        assert hasattr(bpy.types, menu_id), f"UI references unregistered menu '{menu_id}'"

    for pop_id in sorted(popovers_used):
        assert hasattr(bpy.types, pop_id), f"UI references unregistered popover '{pop_id}'"

    print(
        f"[PASS] Audited {len(custom_icons_used)} custom icons, {len(icons_used)} fallback/UI icons, "
        f"{len(ops_used)} operators, {len(menus_used)} menus, {len(popovers_used)} popovers: 0 errors"
    )
    assert "bp.upgrade_to_2_layers" in ops_used, "bp.upgrade_to_2_layers missing from UI sources!"
    assert "bp.repair_bevel" in ops_used, "bp.repair_bevel missing from UI sources!"
    assert "bp.search_ior" not in ops_used, "Removed bp.search_ior still referenced in UI sources!"
    assert hasattr(bpy.types, "BP_PT_View3DModeling"), "BP_PT_View3DModeling panel not registered!"
    assert hasattr(bpy.types, "BP_PT_View3DPaintMasks"), "BP_PT_View3DPaintMasks panel not registered!"
    from blend_painter_3d.properties import BPSceneProps
    for legacy_show in (
        "show_bake_setting", "show_bake_pbr", "show_bake_speed",
        "show_bake_pack", "show_bake_highlow", "show_bake_udim",
    ):
        assert not hasattr(BPSceneProps, legacy_show), f"Legacy Undo-polluting '{legacy_show}' still on BPSceneProps!"
    pie_src = (PKG_DIR / "ui" / "pie_menu.py").read_text(encoding="utf-8")
    left_block = pie_src.split("# 1. LEFT:", 1)[1].split("# 2. RIGHT:", 1)[0]
    top_block = pie_src.split("# 4. TOP:", 1)[1]
    assert 'preset_type = "BP_DYNAMIC_MIXER"' in left_block and "scale_y = 1.45" in left_block, (
        "Decal Mixer / hero scaling missing from LEFT Layers card!"
    )
    assert '"Normal Mixer"' in top_block and 'preset_type = "BP_DYNAMIC_MIXER"' not in top_block, (
        "TOP Decals card should show Normal Mixer without Decal Mixer!"
    )
    _check_pie_menu_structure()

    # Verify BP_MT_PieMenu.draw and panel draws execute without errors
    class _DummyLayout:
        def __getattr__(self, _name):
            return lambda *_a, **_kw: _DummyLayout()

        def panel(self, *_a, **_kw):
            return (_DummyLayout(), _DummyLayout())

    from blend_painter_3d.ui.pie_menu import BP_MT_PieMenu
    from blend_painter_3d.ui.shader_panels import (
        BP_PT_ShaderGeoMasks,
        BP_PT_ShaderLibrary,
        BP_PT_ShaderPreview,
        BP_PT_ShaderQuickTools,
    )
    from blend_painter_3d.ui.view3d_panels import (
        BP_PT_View3DBaker,
        BP_PT_View3DDecals,
        BP_PT_View3DMasks,
        BP_PT_View3DModeling,
        BP_PT_View3DPaintMasks,
        BP_PT_View3DPreview,
        BP_PT_View3DUserMaterials,
        draw_paint_display_tool_header,
    )
    from blend_painter_3d.ui.common import draw_mask_favorite_button
    from types import SimpleNamespace

    dummy_self = SimpleNamespace(layout=_DummyLayout())
    for cls in UI_CLASSES:
        if hasattr(cls, "draw_header"):
            cls.draw_header(dummy_self, bpy.context)

    cat_items = previews.get_category_enum_items(None, bpy.context)
    assert cat_items and cat_items[0][0] == "ALL", f"Unexpected category items: {cat_items}"

    BP_MT_PieMenu.draw(dummy_self, bpy.context)
    BP_PT_View3DPreview.draw(dummy_self, bpy.context)
    BP_PT_View3DModeling.draw(dummy_self, bpy.context)
    BP_PT_View3DBaker.draw(dummy_self, bpy.context)
    BP_PT_View3DDecals.draw(dummy_self, bpy.context)
    BP_PT_View3DPaintMasks.draw(dummy_self, bpy.context)
    BP_PT_View3DMasks.draw(dummy_self, bpy.context)
    BP_PT_View3DUserMaterials.draw(dummy_self, bpy.context)
    draw_paint_display_tool_header(dummy_self, bpy.context)
    BP_PT_ShaderPreview.draw(dummy_self, bpy.context)
    BP_PT_ShaderLibrary.draw(dummy_self, bpy.context)
    BP_PT_ShaderQuickTools.draw(dummy_self, bpy.context)
    BP_PT_ShaderGeoMasks.draw(dummy_self, bpy.context)
    bpy.context.scene.render.engine = "CYCLES"
    BP_MT_PieMenu.draw(dummy_self, bpy.context)
    for mid in (
        "CURVATURE", "EDGES", "CAVITY", "ALL_EDGES", "PLANE_BORDERS",
        "N_EDGE", "SLOPE", "ALTITUDE", "STREAKS", "DIRECTIONAL", "LOCAL", "PAINT", "COLOR",
        "ID_MAP", "WEAR_DIRT", "NONE",
    ):
        draw_mask_favorite_button(_DummyLayout(), mid, {}, compact=True)
        draw_mask_favorite_button(_DummyLayout(), mid, {}, compact=False)
    print("[PASS] BP_MT_PieMenu, all panel draw/draw_header & dynamic icon callbacks executed cleanly")

    # 3. Verify poll() safety when active_object / material is None or non-mesh
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for cls in UI_CLASSES:
        if hasattr(cls, "poll"):
            res = cls.poll(bpy.context)
            assert isinstance(res, bool), f"{cls.__name__}.poll did not return bool"

    empty = bpy.data.objects.new("TestEmpty", None)
    bpy.context.scene.collection.objects.link(empty)
    bpy.context.view_layer.objects.active = empty
    for cls in UI_CLASSES:
        if hasattr(cls, "poll"):
            res = cls.poll(bpy.context)
            assert isinstance(res, bool)

    print("[PASS] All UI poll() methods safe under None and non-mesh contexts")

    # 4. Verify live bake size estimator behavior
    props = get_scene_props()
    props.map_size = "4096"
    props.bake_image_format = "PNG"
    props.bake_half_res_grayscale = True
    png_opt, naive = estimate_bake_mb(props)
    props.bake_image_format = "WEBP"
    webp_opt, _ = estimate_bake_mb(props)
    assert 0 < webp_opt < png_opt < naive, f"Unexpected size ranking: webp={webp_opt}, png={png_opt}, naive={naive}"
    print(f"[PASS] Size estimator verified (4K): WebP={webp_opt:.1f}MB < PNG={png_opt:.1f}MB < Naive={naive:.1f}MB")

    # 4b. Bug #110: UDIM tile count scales BOTH optimized and naive estimates proportionally
    props.map_size = "256"
    props.bake_image_format = "PNG"
    props.udim_baking = False
    opt_1x, naive_1x = estimate_bake_mb(props)
    props.udim_baking = True
    props.udim_count = 8
    opt_8x, naive_8x = estimate_bake_mb(props)
    props.udim_baking = False
    props.udim_count = 1
    assert abs(opt_8x - opt_1x * 8.0) < 1e-4 and abs(naive_8x - naive_1x * 8.0) < 1e-4, (
        f"Bug #110: UDIM 8x scaling failed: 1x=({opt_1x:.4f},{naive_1x:.4f}) vs 8x=({opt_8x:.4f},{naive_8x:.4f})"
    )
    print(f"[PASS] Bug #110 verified: UDIM estimator scaled 8x cleanly ({opt_1x:.3f} -> {opt_8x:.3f} MB)")

    # 5. Test favorite toggle + clear search operators + UI property bleed guard (Bug #16)
    props.library_search = "scratches"
    bpy.ops.bp.clear_library_search()
    assert props.library_search == ""
    print("[PASS] Library search clear operator works")

    bpy.ops.mesh.primitive_cube_add(size=1.0)
    u_obj = bpy.context.active_object
    u_mat = bpy.data.materials.new("SkipSaveVerifyMat")
    u_obj.data.materials.append(u_mat)
    u_nt = u_mat.node_tree

    # Simulate real Blender UI clicks (undo=True) preserving/not preserving SKIP_SAVE args
    assert bpy.ops.bp.add_node("INVOKE_DEFAULT", True, preset_type="BP_LAYER") == {"FINISHED"}
    assert u_nt.nodes.active.node_tree.name == "BP Layer"
    for expected_mask in ("Edges", "Cavity", "BP Weathering", "BP Grunge"):
        assert bpy.ops.bp.add_node("INVOKE_DEFAULT", True, node_name=expected_mask) == {"FINISHED"}
        got = u_nt.nodes.active
        assert got is not None and got.type == "GROUP" and got.node_tree.name == expected_mask, (
            f"Operator property bleed! Requested '{expected_mask}', got '{got.node_tree.name if got else None}'"
        )
    print("[PASS] SKIP_SAVE guard verified: BP_LAYER -> Edges/Cavity/BP Weathering/BP Grunge without property bleed")

    # 6. Bug #112: User group labeled "Cache ..." is NOT treated as a Smart Cache wrapper by Pie Menu or Poll
    from blend_painter_3d.core import baker
    from blend_painter_3d.operators import bake_ops

    fake_cache_nt = bpy.data.node_groups.new("UserNoiseCacheFake_112", "ShaderNodeTree")
    fake_cache_node = u_nt.nodes.new("ShaderNodeGroup")
    fake_cache_node.node_tree = fake_cache_nt
    fake_cache_node.label = "Cache mask"
    u_nt.nodes.active = fake_cache_node
    with bpy.context.temp_override(active_node=fake_cache_node):
        assert baker.is_smart_cache_node(fake_cache_node) is False
        assert bake_ops.BP_OT_CacheRevert.poll(bpy.context) is False
        assert bake_ops.BP_OT_CacheNode.poll(bpy.context) is True
    print("[PASS] Bug #112 verified: user group labeled 'Cache mask' treated as cacheable normal group")

    # 7. Bug #106: Failed extension rebuild preserves pre-existing valid ZIP untouched
    import shutil
    import subprocess
    import tempfile

    with tempfile.TemporaryDirectory() as td106:
        root106 = Path(td106)
        (root106 / "scripts").mkdir()
        (root106 / "dist").mkdir()
        (root106 / "src" / "blend_painter_3d").mkdir(parents=True)
        shutil.copy2(WORKSPACE_ROOT / "scripts" / "build_extension.py", root106 / "scripts" / "build_extension.py")
        prior_zip = root106 / "dist" / "3d_blend_painter_1_0_0.zip"
        sentinel_bytes = b"VALID_PREVIOUS_EXTENSION_ZIP_106"
        prior_zip.write_bytes(sentinel_bytes)
        (root106 / "src" / "blend_painter_3d" / "blender_manifest.toml").write_text("broken = [invalid toml\n", encoding="utf-8")
        (root106 / "src" / "blend_painter_3d" / "__init__.py").write_text("", encoding="utf-8")

        res106 = subprocess.run(
            [sys.executable, str(root106 / "scripts" / "build_extension.py")],
            capture_output=True,
            text=True,
        )
        assert res106.returncode != 0
        assert prior_zip.exists() and prior_zip.read_bytes() == sentinel_bytes, (
            "Bug #106: failed extension build deleted or altered prior valid ZIP!"
        )
    print("[PASS] Bug #106 verified: failed extension build preserved existing ZIP byte-for-byte")

    # 8. Codex P3: Narrow 150px panel @ 150% & 200% UI scale keeps export summary tokens intact within width budget
    import blf
    from blend_painter_3d.ui.common import draw_export_summary_header, draw_wrapped_label

    emitted_narrow: list[str] = []

    class _WrapRecLayout:
        def column(self, **_kw):
            return self

        def label(self, text: str = "", **_kw):
            if text:
                emitted_narrow.append(str(text))

    narrow_ctx = SimpleNamespace(
        region=SimpleNamespace(width=150),
        preferences=SimpleNamespace(system=SimpleNamespace(ui_scale=1.5)),
    )
    draw_wrapped_label(_WrapRecLayout(), "Will Export (256px PNG):", narrow_ctx, icon="NONE")
    assert emitted_narrow, "draw_wrapped_label emitted no lines!"
    blf.size(0, int(round(11.0 * 1.5)))
    max_allowed_px = 150.0 - 34.0 * 1.5 + 0.5
    widths_px = [blf.dimensions(0, ln)[0] for ln in emitted_narrow]
    assert all(w <= max_allowed_px for w in widths_px), (
        f"Codex P3: narrow 150px @ 150% label overflowed {max_allowed_px:.1f}px: lines={emitted_narrow}, widths={widths_px}"
    )

    # 150px @ 200% vertical export summary keeps 8192px, EXR, and 4 UDIM intact on separate rows
    emitted_narrow.clear()
    narrow_200_ctx = SimpleNamespace(
        region=SimpleNamespace(width=150),
        preferences=SimpleNamespace(system=SimpleNamespace(ui_scale=2.0)),
    )
    draw_export_summary_header(_WrapRecLayout(), narrow_200_ctx, "8192", "OPEN_EXR", True, 4)
    assert "8192px" in emitted_narrow and "EXR" in emitted_narrow and "4 UDIM" in emitted_narrow, (
        f"Codex P3: 150px @ 200% split export values unexpectedly: {emitted_narrow}"
    )
    blf.size(0, int(round(11.0 * 2.0)))
    max_200_px = 150.0 - 34.0 * 2.0 + 0.5
    widths_200 = [blf.dimensions(0, ln)[0] for ln in emitted_narrow]
    assert all(w <= max_200_px for w in widths_200), (
        f"Codex P3: 150px @ 200% export header overflowed {max_200_px:.1f}px: lines={emitted_narrow}, widths={widths_200}"
    )

    # Delimiter-aware wrapping avoids ugly mid-word splits like OPEN_E / XR
    emitted_narrow.clear()
    draw_wrapped_label(_WrapRecLayout(), "OPEN_EXR", narrow_200_ctx, icon="NONE")
    assert emitted_narrow == ["OPEN_", "EXR"], f"Expected clean underscore break for OPEN_EXR, got {emitted_narrow}"
    print(f"[PASS] Codex P3 narrow HiDPI wrap & vertical export summary verified: @200% <= {max_200_px:.1f}px")

    blend_painter_3d.unregister()
    print("[PASS] Phase 1.5 all checks succeeded!")


if __name__ == "__main__":
    run_tests()
