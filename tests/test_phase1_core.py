"""Phase 1 Verification Gate: Core foundation, asset library, BIP2 previews & 5.3 compatibility."""

from __future__ import annotations

import math
import sys
import time
import warnings
from pathlib import Path

import bpy

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = WORKSPACE_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def _valid_blender_icons() -> set[str]:
    prop = bpy.types.UILayout.bl_rna.functions["label"].parameters["icon"]
    return {item.identifier for item in prop.enum_items}


def run_tests() -> None:
    import struct
    import tempfile
    import zlib
    from types import SimpleNamespace
    import numpy as np
    import blend_painter_3d
    from blend_painter_3d.constants import LIBRARY_CATEGORIES
    from blend_painter_3d.core import context_utils, library_loader, previews, utility_nodes

    # 1. Verify register / unregister / re-register lifecycle without warnings or errors
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        blend_painter_3d.register()
        assert hasattr(bpy.types.Scene, "bp_props"), "Scene.bp_props not registered"
        blend_painter_3d.unregister()
        assert not hasattr(bpy.types.Scene, "bp_props"), "Scene.bp_props leaked on unregister"
        blend_painter_3d.register()

    dep_warnings = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert not dep_warnings, f"Unexpected DeprecationWarnings: {[str(w.message) for w in dep_warnings]}"

    # 2. Verify icon names in constants are valid in Blender 5.3
    valid_icons = _valid_blender_icons()
    for cat_id, label, icon_name, _default in LIBRARY_CATEGORIES:
        assert icon_name in valid_icons, f"Invalid Blender 5.3 icon '{icon_name}' for category '{cat_id}'"

    # 3. Verify preferences & scene properties
    props = context_utils.get_scene_props()
    assert props is not None, "bp_props missing on active scene"
    max_angle = props.bl_rna.properties["angle_threshold"].hard_max
    assert abs(max_angle - math.radians(180.0)) < 1e-4, f"Unexpected angle_threshold max: {max_angle}"

    prefs = context_utils.get_addon_preferences()
    enabled_cats = [cid for cid, _lbl, _ico in context_utils.get_enabled_categories(prefs)]
    assert "grunges" in enabled_cats and "decals" in enabled_cats
    assert "space" not in enabled_cats and "environment" not in enabled_cats
    print(f"[PASS] Category defaults verified: enabled={len(enabled_cats)} / 15")

    # 4. Verify built-in clean-room utility index + external BIP2 lazy preview decode
    index = previews.scan_thumbnail_index()
    assert len(index) == len(utility_nodes.BUILTIN_UTILITY_SPECS), (
        f"Expected {len(utility_nodes.BUILTIN_UTILITY_SPECS)} built-in utilities, got {len(index)}"
    )
    sample_cat, sample_name, sample_path = index[0]
    prev = previews.get_thumb_preview(sample_name, sample_path, cat_id=sample_cat)
    assert tuple(prev.icon_size) == (32, 32), f"Unexpected icon_size: {tuple(prev.icon_size)}"
    assert prev.image_size[0] >= 64 and prev.image_size[1] >= 64
    print(f"[PASS] Built-in utility preview loaded ({sample_cat}/{sample_name}): icon_size={tuple(prev.icon_size)}, image_size={tuple(prev.image_size)}")

    # 5. Verify library search & filter callbacks (including bilingual tags)
    props.library_section = "ALL"
    props.library_search = ""
    items_all = previews.get_filtered_library_items(props, bpy.context)
    names_all = {it[0] for it in items_all}
    assert "BP Grunge" in names_all and "Edges" in names_all

    props.library_search = "汚れ"
    items_search = previews.get_filtered_library_items(props, bpy.context)
    names_search = {it[0] for it in items_search}
    assert "BP Grunge" in names_search, "Bilingual search should find 'BP Grunge'"
    props.library_search = ""
    print(f"[PASS] Library filter/search verified: enabled_unique={len(names_all)}, search('汚れ')={len(names_search)}")

    # 6. Verify fast clean-room utility node creation via library_loader
    mat = bpy.data.materials.new("Phase1TestMat")
    tree = context_utils.ensure_material_node_tree(mat)
    t0 = time.perf_counter()
    node = library_loader.append_node_group("BP Grunge", tree, location=(0.0, 0.0))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert node is not None and node.node_tree is not None and node.node_tree.name == "BP Grunge"
    assert elapsed_ms < 500.0, f"Node build took too long: {elapsed_ms:.1f}ms"
    print(f"[PASS] Fast library_loader created 'BP Grunge' in {elapsed_ms:.2f} ms")

    # 6b. Verify BP Grunge Scale & Contrast responsiveness out-of-box
    bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, radius=1.0)
    sphere = bpy.context.active_object
    sphere.data.materials.append(mat)

    out_node = context_utils.get_node_by_type(tree.nodes, "OUTPUT_MATERIAL") or tree.nodes.new("ShaderNodeOutputMaterial")
    emi_node = tree.nodes.new("ShaderNodeEmission")
    tree.links.new(node.outputs["Result"], emi_node.inputs["Color"])
    tree.links.new(emi_node.outputs["Emission"], out_node.inputs["Surface"])

    bake_img = bpy.data.images.new("__bp_grunge_test", width=32, height=32)
    tex_node = tree.nodes.new("ShaderNodeTexImage")
    tex_node.image = bake_img
    tree.nodes.active = tex_node

    scn = bpy.context.scene
    prev_engine = scn.render.engine
    scn.render.engine = "CYCLES"
    scn.cycles.device = "CPU"
    scn.cycles.samples = 1

    def _bake_grunge(sc: float, ct: float) -> np.ndarray:
        node.inputs["Scale"].default_value = sc
        node.inputs["Contrast"].default_value = ct
        bpy.ops.object.bake(type="EMIT")
        buf = np.empty(32 * 32 * 4, dtype=np.float32)
        bake_img.pixels.foreach_get(buf)
        return buf.reshape((32, 32, 4))[:, :, 0].copy()

    try:
        arr_lo_s = _bake_grunge(1.0, 1.5)
        arr_hi_s = _bake_grunge(12.0, 1.5)
        arr_lo_c = _bake_grunge(3.0, 0.2)
        arr_hi_c = _bake_grunge(3.0, 4.0)
    finally:
        scn.render.engine = prev_engine
        bpy.data.images.remove(bake_img, do_unlink=True)
        bpy.data.objects.remove(sphere, do_unlink=True)

    diff_s = float(np.abs(arr_lo_s - arr_hi_s).max())
    diff_c = float(np.abs(arr_lo_c - arr_hi_c).max())
    assert diff_s > 0.15, f"BP Grunge Scale barely affected output (max_diff={diff_s:.4f})"
    assert diff_c > 0.15, f"BP Grunge Contrast barely affected output (max_diff={diff_c:.4f})"
    print(f"[PASS] BP Grunge Scale/Contrast responsive out-of-box (diff_scale={diff_s:.3f}, diff_contrast={diff_c:.3f})")

    # 6b-2. Bug #71 (Library collision): user group named "BP Grunge" must NOT hijack append
    user_grunge = bpy.data.node_groups.new("BP Grunge", "ShaderNodeTree")
    g_node2 = library_loader.append_node_group("BP Grunge", tree, location=(300.0, 0.0))
    assert g_node2.node_tree != user_grunge, "Bug #71: user-created 'BP Grunge' hijacked library append!"
    assert g_node2.node_tree.get("bp_library_group") == "BP Grunge"
    assert len(g_node2.outputs) > 0 and len(user_grunge.nodes) == 0
    bpy.data.node_groups.remove(user_grunge)
    print("[PASS] Bug #71 (Library) verified: same-name user group never hijacked built-in asset")

    # 6b-3. Bug #96: Library filter changes keep valid active item & preserve stable enum ID
    bpy.ops.mesh.primitive_cube_add(size=1.0)
    lib_obj = bpy.context.active_object
    lib_obj.data.materials.append(mat)
    props.library_auto_add = False
    props.library_section = "ALL"
    props.library_favorites_only = False
    props.library_search = "BP Grunge"
    props.library_active_item = "BP Grunge"
    props.library_search = ""
    assert props.library_active_item == "BP Grunge", (
        f"Bug #96: clearing search corrupted selection to '{props.library_active_item}' instead of 'BP Grunge'!"
    )
    items_full = previews.get_filtered_library_items(props, bpy.context)
    last_item = items_full[-1][0]
    props.library_active_item = last_item
    props.library_search = "BP Grunge"
    assert props.library_active_item == "BP Grunge", (
        f"Bug #96: filtering from bottom item gave '{props.library_active_item}' instead of 'BP Grunge'!"
    )
    assert "FINISHED" in bpy.ops.bp.add_node(node_name=props.library_active_item, from_library=True)
    props.library_search = ""
    bpy.data.objects.remove(lib_obj, do_unlink=True)
    print("[PASS] Bug #96 verified: Library filter changes preserve selected item and keep valid candidates")

    # 6c. External .blend library + BIP2 lazy decode + Codex #18 edit protection + zero deprecated nodes
    def _encode_test_bip2(w_full: int = 256) -> bytes:
        icon_raw = np.full((32, 32, 4), 200, dtype=np.uint8).tobytes()
        full_raw = np.full((w_full, w_full, 4), 128, dtype=np.uint8).tobytes()
        iz = zlib.compress(icon_raw, level=6)
        fz = zlib.compress(full_raw, level=6)
        hdr = bytearray(b"BIP2")
        hdr.extend(struct.pack(">B", 2))
        hdr.extend(struct.pack(">HHI", 32, 32, len(iz)))
        hdr.extend(struct.pack(">HHI", w_full, w_full, len(fz)))
        return bytes(hdr) + iz + fz

    with tempfile.TemporaryDirectory() as ext_td:
        ext_root = Path(ext_td)
        # Build external .blend with a shared helper subgroup + parent group using Value & ColorRamp
        helper_ng = bpy.data.node_groups.new("ExtSharedHelper", "ShaderNodeTree")
        helper_ng.interface.new_socket("Out", in_out="OUTPUT", socket_type="NodeSocketFloat")
        h_val = helper_ng.nodes.new("ShaderNodeValue")
        h_val.outputs[0].default_value = 0.42
        h_out = helper_ng.nodes.new("NodeGroupOutput")
        helper_ng.links.new(h_val.outputs[0], h_out.inputs["Out"])

        ext_ng = bpy.data.node_groups.new("ExtCustomGroup", "ShaderNodeTree")
        ext_ng.interface.new_socket("Out", in_out="OUTPUT", socket_type="NodeSocketColor")
        sub_inst = ext_ng.nodes.new("ShaderNodeGroup")
        sub_inst.node_tree = helper_ng
        cr_ext = ext_ng.nodes.new("ShaderNodeValToRGB")
        ext_ng.links.new(sub_inst.outputs["Out"], cr_ext.inputs["Fac"])
        ext_out = ext_ng.nodes.new("NodeGroupOutput")
        ext_ng.links.new(cr_ext.outputs["Color"], ext_out.inputs["Out"])

        hidden_ng = bpy.data.node_groups.new("ExtSpacePlanet", "ShaderNodeTree")
        hidden_ng.interface.new_socket("Out", in_out="OUTPUT", socket_type="NodeSocketFloat")
        hidden_ng.nodes.new("NodeGroupOutput")

        bpy.data.libraries.write(str(ext_root / "custom_pack.blend"), {ext_ng, hidden_ng}, fake_user=True)
        bpy.data.node_groups.remove(ext_ng, do_unlink=True)
        bpy.data.node_groups.remove(helper_ng, do_unlink=True)
        bpy.data.node_groups.remove(hidden_ng, do_unlink=True)

        thumbs_dir = ext_root / "thumbnails"
        blobs_dir = thumbs_dir / "blobs"
        blobs_dir.mkdir(parents=True)
        (blobs_dir / "ext_sample.bip").write_bytes(_encode_test_bip2(256))
        import json
        (thumbs_dir / "index.json").write_text(
            json.dumps({
                "version": 1,
                "entries": [
                    {"category": "grunges", "name": "ExtCustomGroup", "blob": "blobs/ext_sample.bip", "tags": ["custom", "noise"]},
                    {"category": "space", "name": "ExtSpacePlanet", "blob": "blobs/ext_sample.bip", "tags": ["planet", "space"]},
                ],
            }),
            encoding="utf-8",
        )

        mock_prefs = SimpleNamespace(
            node_library_dir=str(ext_root),
            favorites_csv="",
            recent_nodes_csv="",
            **{f"cat_{cid}": default_en for cid, _lbl, _ico, default_en in LIBRARY_CATEGORIES},
        )
        orig_p_prefs = previews.get_addon_preferences
        orig_l_prefs = library_loader.get_addon_preferences
        try:
            previews.get_addon_preferences = lambda _ctx=None: mock_prefs
            library_loader.get_addon_preferences = lambda _ctx=None: mock_prefs
            previews.clear_all_previews()
            previews.scan_thumbnail_index(force=True)

            props.library_section = "ALL"
            props.library_search = ""
            items_lazy = previews.get_filtered_library_items(props, bpy.context)
            names_lazy = {it[0] for it in items_lazy}
            assert "ExtCustomGroup" in names_lazy
            assert "ExtSpacePlanet" not in names_lazy, "Hidden category 'space' leaked into unfiltered ALL list"

            props.library_search = "planet"
            assert "ExtSpacePlanet" in {it[0] for it in previews.get_filtered_library_items(props, bpy.context)}
            props.library_search = ""

            p_col = previews._thumb_preview_collection
            assert p_col is not None
            key_ext = "grunges/ExtCustomGroup"
            assert tuple(p_col[key_ext].icon_size) == (32, 32)
            assert tuple(p_col[key_ext].image_size) == (32, 32), (
                f"Codex #17: expected lazy (32, 32) before selection, got {tuple(p_col[key_ext].image_size)}"
            )
            previews.ensure_thumb_full_preview("ExtCustomGroup")
            assert tuple(p_col[key_ext].image_size) == (256, 256), (
                f"Codex #17: ensure_thumb_full_preview did not hydrate (256, 256): {tuple(p_col[key_ext].image_size)}"
            )

            # Codex #18: Editing inner node defaults or ColorRamp stops prevents reuse
            ext_n1 = library_loader.append_node_group("ExtCustomGroup", tree, location=(-500.0, 0.0))
            cr_n1 = next(n for n in ext_n1.node_tree.nodes if n.type == "VALTORGB")
            cr_n1.color_ramp.elements[0].color = (0.123, 0.456, 0.789, 1.0)
            ext_n2 = library_loader.append_node_group("ExtCustomGroup", tree, location=(-700.0, 0.0))
            assert ext_n2.node_tree != ext_n1.node_tree, "Codex #18: edited ColorRamp reused modified group!"

            # Legacy unhashed copy whose inner Value was edited must never be reused either
            legacy_ext = ext_n2.node_tree
            del legacy_ext["bp_library_hash"]
            ext_n3 = library_loader.append_node_group("ExtCustomGroup", tree, location=(-900.0, 0.0))
            assert ext_n3.node_tree != legacy_ext, "Codex P2: unhashed group was reused!"
            assert ext_n3.node_tree.get("bp_library_hash")

            # Editing an internal Math input on built-in BP Grunge also invalidates hash reuse
            bg_n1 = library_loader.append_node_group("BP Grunge", tree, location=(-300.0, -300.0))
            bg_math = next(n for n in bg_n1.node_tree.nodes if n.type == "MATH")
            bg_math.inputs[0].default_value = 99.5
            bg_n2 = library_loader.append_node_group("BP Grunge", tree, location=(-500.0, -300.0))
            assert bg_n2.node_tree != bg_n1.node_tree, "Codex #18: edited BP Grunge reused modified group!"
            print("[PASS] External .blend + BIP2 lazy decode + Codex #18 hash protection verified")
        finally:
            previews.get_addon_preferences = orig_p_prefs
            library_loader.get_addon_preferences = orig_l_prefs
            previews.clear_all_previews()

    # 6d. Instantiate ALL 34 clean-room built-in utilities & verify zero deprecated nodes / zero invalid links
    bpy.ops.wm.read_factory_settings(use_empty=True)
    audit_mat = bpy.data.materials.new("UtilityAuditMat")
    audit_nt = context_utils.ensure_material_node_tree(audit_mat)
    for gname in utility_nodes.BUILTIN_UTILITY_SPECS:
        library_loader.append_node_group(gname, audit_nt)

    deprecated_bl = {"NodeUndefined", "ShaderNodeMixRGB", "ShaderNodeTexMusgrave", "ShaderNodeCombineRGB", "ShaderNodeSeparateRGB"}
    found_deprecated = [
        (ng.name, n.name, n.bl_idname)
        for ng in bpy.data.node_groups
        for n in ng.nodes
        if n.bl_idname in deprecated_bl
    ]
    assert not found_deprecated, f"Deprecated Blender nodes found in clean-room utilities: {found_deprecated}"
    bad_disabled_links = [
        (ng.name, lk.from_node.name, lk.to_node.name, lk.to_socket.name)
        for ng in bpy.data.node_groups
        for lk in ng.links
        if (not lk.is_valid) and (lk.to_socket is not None) and (not lk.to_socket.enabled)
    ]
    assert not bad_disabled_links, f"Found orphaned invalid disabled-socket links: {bad_disabled_links[:10]}"
    print(f"[PASS] Verified 0 deprecated nodes and 0 invalid links across all {len(utility_nodes.BUILTIN_UTILITY_SPECS)} clean-room utilities")

    # 7. Clean unregister at end
    blend_painter_3d.unregister()
    print("[PASS] Phase 1 all checks succeeded!")


if __name__ == "__main__":
    run_tests()
