"""Phase 4 Verification Gate: Workflow accelerators, Streaks BFS/seam safety, NumPy Color Mask & Search."""

from __future__ import annotations

import math
import sys
import tempfile
import time
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Vector

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = WORKSPACE_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def run_tests() -> None:
    import blend_painter_3d
    from blend_painter_3d.core import (
        color_attributes,
        decal_engine,
        library_loader,
        node_builders,
        paint_masks,
        previews,
        streaks,
    )
    from blend_painter_3d.core.context_utils import (
        deselect_nodes,
        ensure_material_node_tree,
        get_node_by_type,
        get_scene_props,
        list_mesh_mask_attributes,
    )

    blend_painter_3d.register()
    try:
        # 1. Attribute Mask Picker (Japanese attribute names)
        mesh = bpy.data.meshes.new("AttrMesh")
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=1.0)
        bm.loops.layers.uv.new("UVMap")
        bm.to_mesh(mesh)
        bm.free()

        for jp_name in ("ラベル", "メタル", "ボディ", "装飾"):
            mesh.color_attributes.new(name=jp_name, type="BYTE_COLOR", domain="CORNER")
        mesh.attributes.new(name="bp_edges", type="FLOAT", domain="POINT")
        mesh.attributes.new(name=".internal_hidden", type="FLOAT", domain="POINT")

        obj = bpy.data.objects.new("AttrObj", mesh)
        bpy.context.scene.collection.objects.link(obj)
        mat = bpy.data.materials.new("Phase4Mat")
        obj.data.materials.append(mat)
        bpy.context.view_layer.objects.active = obj
        tree = ensure_material_node_tree(mat)

        discovered = [name for name, _k in list_mesh_mask_attributes(obj)]
        for jp_name in ("ラベル", "メタル", "ボディ", "装飾", "bp_edges"):
            assert jp_name in discovered, f"Missing '{jp_name}' in {discovered}"
        assert ".internal_hidden" not in discovered and "UVMap" not in discovered and "position" not in discovered

        bpy.ops.bp.add_attribute_mask(attribute_name="ラベル")
        attr_node = tree.nodes.active
        assert attr_node is not None and attr_node.label == "Attr: ラベル"
        inner_attr = next(n for n in attr_node.node_tree.nodes if n.type == "ATTRIBUTE")
        assert inner_attr.attribute_name == "ラベル"
        print(f"[PASS] Attribute Mask Picker discovered {discovered} and spawned 'Attr: ラベル'")

        # 2. Auto-Frame Organizer
        n_a = node_builders.instantiate_core_node(tree, "BP_MASK_ADJUST")
        deselect_nodes(tree.nodes)
        attr_node.select = True
        n_a.select = True
        bpy.ops.bp.auto_frame(frame_preset="COLOR")
        frame = next((n for n in tree.nodes if n.type == "FRAME" and n.label == "Color"), None)
        assert frame is not None and attr_node.parent == frame and n_a.parent == frame
        print("[PASS] Auto-Frame grouped selection into colored 'Color' NodeFrame")

        # 3. Smart Auto-Connect: 5 decals -> 4-slot BP Dynamic Mixer (auto-expands to 6!)
        with tempfile.TemporaryDirectory() as tmp:
            png_p = Path(tmp) / "tiny.png"
            im = bpy.data.images.new("__tiny", 16, 16, alpha=True)
            im.pixels.foreach_set(np.ones(16 * 16 * 4, dtype=np.float32))
            bpy.context.scene.render.image_settings.file_format = "PNG"
            bpy.context.scene.render.image_settings.color_mode = "RGBA"
            im.save_render(filepath=str(png_p), scene=bpy.context.scene)
            bpy.data.images.remove(im, do_unlink=True)

            decals = []
            for _ in range(5):
                assert decal_engine.create_decal_from_operator(bpy.context, mode="BASIC", filepath=str(png_p))
                decals.append(tree.nodes.active)

        mixer = node_builders.instantiate_core_node(tree, "BP_DYNAMIC_MIXER")
        deselect_nodes(tree.nodes)
        for d in decals:
            d.select = True
        mixer.select = True
        tree.nodes.active = mixer
        bpy.ops.bp.auto_connect()
        for idx in range(1, 6):
            assert f"Color {idx}" in mixer.inputs and mixer.inputs[f"Color {idx}"].is_linked, f"Color {idx} missing link"
            assert f"Mask {idx}" in mixer.inputs and mixer.inputs[f"Mask {idx}"].is_linked, f"Mask {idx} missing link"
        print("[PASS] Auto-Connect wired 5 Decals into BP Dynamic Mixer (auto-expanded 4 -> 6 slots)")

        # 4. Streaks on >5,000-face sphere WITHOUT RecursionError & preserving UV seams
        hi_mesh = bpy.data.meshes.new("HighPolySphere")
        bm2 = bmesh.new()
        bmesh.ops.create_icosphere(bm2, subdivisions=5, radius=1.0)  # 5120 faces!
        bm2.edges.ensure_lookup_table()
        assert len(bm2.faces) > 5000, f"Expected >5000 faces, got {len(bm2.faces)}"
        seam_indices = list(range(0, 100, 2))
        for ei in seam_indices:
            bm2.edges[ei].seam = True
        bm2.to_mesh(hi_mesh)
        bm2.free()

        hi_obj = bpy.data.objects.new("HighPolySphereObj", hi_mesh)
        bpy.context.scene.collection.objects.link(hi_obj)
        hi_mat = bpy.data.materials.new("StreaksMat")
        hi_obj.data.materials.append(hi_mat)
        bpy.context.view_layer.objects.active = hi_obj

        t0 = time.perf_counter()
        streaks.generate_streaks(bpy.context, hi_obj, insert_node=True)
        streak_ms = (time.perf_counter() - t0) * 1000.0
        assert "bp_vertical_gradient" in hi_mesh.attributes or "bp_vertical_gradient" in hi_mesh.float_layers if hasattr(hi_mesh, "float_layers") else True
        # Check via bmesh that seams survived and layers exist
        bm_chk = bmesh.new()
        bm_chk.from_mesh(hi_mesh)
        bm_chk.edges.ensure_lookup_table()
        assert bm_chk.loops.layers.float.get("bp_vertical_gradient") is not None
        assert bm_chk.verts.layers.int.get("bp_no_covered") is not None
        for ei in seam_indices:
            assert bm_chk.edges[ei].seam is True, f"UV seam {ei} was destroyed!"
        bm_chk.free()
        assert any(n.type == "GROUP" and n.node_tree and n.node_tree.name == "Streaks Mask" for n in hi_mat.node_tree.nodes)
        print(f"[PASS] Streaks ran on {len(hi_mesh.polygons)} faces in {streak_ms:.1f} ms with 0 RecursionErrors and 100% preserved UV seams")

        # 5. NumPy Color Attribute Reader (3 colors, zero MixRGB, accurate shader output)
        cmesh = bpy.data.meshes.new("ColorAttrMesh")
        bm3 = bmesh.new()
        # 3 separate faces with 3 colors
        for fi, xoff in enumerate((0.0, 2.0, 4.0)):
            vs = [bm3.verts.new((xoff, 0, 0)), bm3.verts.new((xoff + 1, 0, 0)), bm3.verts.new((xoff + 1, 1, 0)), bm3.verts.new((xoff, 1, 0))]
            bm3.faces.new(vs)
        bm3.to_mesh(cmesh)
        bm3.free()

        ca = cmesh.color_attributes.new(name="ID_Map", type="FLOAT_COLOR", domain="CORNER")
        c_palette = [(1.0, 0.0, 0.0, 1.0), (0.0, 1.0, 0.0, 1.0), (0.0, 0.0, 1.0, 1.0)]
        for fi in range(3):
            for li in range(4):
                ca.data[fi * 4 + li].color = c_palette[fi]
        cmesh.color_attributes.active_color = ca

        cobj = bpy.data.objects.new("ColorAttrObj", cmesh)
        bpy.context.scene.collection.objects.link(cobj)
        cmat = bpy.data.materials.new("ColorAttrMat")
        cobj.data.materials.append(cmat)
        for o in bpy.context.selected_objects:
            o.select_set(False)
        cobj.select_set(True)
        bpy.context.view_layer.objects.active = cobj

        assert color_attributes.build_or_update_color_mask(bpy.context)
        cnode = cmat.node_tree.nodes.active
        assert cnode is not None and len(cnode.outputs) == 4  # Mask 0..2 + Values per color
        mixrgb = [n for n in cnode.node_tree.nodes if n.bl_idname == "ShaderNodeMixRGB"]
        assert not mixrgb, "Legacy ShaderNodeMixRGB found in Color Mask group!"
        print("[PASS] NumPy Color Attribute Reader built 3-mask group with 0 ShaderNodeMixRGB")

        # 6. Verify obsolete Search IOR operator was removed cleanly
        bpy.context.view_layer.objects.active = obj
        assert not hasattr(bpy.types, "BP_OT_search_ior") and "search_ior" not in dir(bpy.ops.bp), (
            "Obsolete bp.search_ior operator is still registered!"
        )
        print("[PASS] Obsolete bp.search_ior cleanly removed")

        # 7. Favorites filtering in Library
        props = get_scene_props()
        previews.set_favorites_set({"BP Grunge"}, prefs=None)
        # Note: in headless --factory-startup without extension install, prefs may be None,
        # so verify toggle_favorite logic with a lightweight mock prefs object.
        class _MockPrefs:
            favorites_csv = ""
        mp = _MockPrefs()
        assert previews.toggle_favorite_node("BP Grunge", mp) is True
        assert previews.is_favorite_node("BP Grunge", mp) is True
        assert previews.toggle_favorite_node("BP Grunge", mp) is False
        print("[PASS] Favorite star persistence helper verified")

        # 8. Bug #13: Paint Mask auto-restores original Material Output Surface when leaving Texture Paint
        for o in bpy.context.selected_objects:
            o.select_set(False)
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        if obj.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")

        p_mat = bpy.data.materials.new("PaintRestoreMat")
        obj.data.materials[0] = p_mat
        p_tree = ensure_material_node_tree(p_mat)
        p_out = get_node_by_type(p_tree.nodes, "OUTPUT_MATERIAL")
        p_bsdf = get_node_by_type(p_tree.nodes, "BSDF_PRINCIPLED")
        assert p_out.inputs["Surface"].is_linked and p_out.inputs["Surface"].links[0].from_node == p_bsdf

        assert paint_masks.create_painted_mask(bpy.context, mode="Painted Mask")
        paint_node = p_tree.nodes.active
        assert obj.mode == "TEXTURE_PAINT"
        assert p_out.inputs["Surface"].links[0].from_node == paint_node
        bpy.ops.object.mode_set(mode="OBJECT")
        bpy.context.view_layer.update()
        assert p_out.inputs["Surface"].is_linked and p_out.inputs["Surface"].links[0].from_node == p_bsdf, (
            "Material Output Surface remained on Painted Mask after exiting Texture Paint!"
        )

        # Also verify edit_painted_mask round-trip restore
        deselect_nodes(p_tree.nodes)
        paint_node.select = True
        p_tree.nodes.active = paint_node
        assert paint_masks.edit_painted_mask(bpy.context)
        assert obj.mode == "TEXTURE_PAINT"
        bpy.ops.object.mode_set(mode="OBJECT")
        bpy.context.view_layer.update()
        assert p_out.inputs["Surface"].links[0].from_node == p_bsdf
        print("[PASS] Paint Mask create & edit auto-restored Material Output on Texture Paint exit")

        # 9. Bug #24: Image Extractor preserves Vector input, Color & Alpha outgoing links
        ex_mat = bpy.data.materials.new("ExtractorLinkMat")
        ex_tree = ensure_material_node_tree(ex_mat)
        ex_bsdf = get_node_by_type(ex_tree.nodes, "BSDF_PRINCIPLED")
        obj.data.materials[0] = ex_mat
        uv_node = ex_tree.nodes.new("ShaderNodeUVMap")
        ex_tex = ex_tree.nodes.new("ShaderNodeTexImage")
        ex_img = bpy.data.images.new("ExtractorSrcImg", 16, 16)
        ex_tex.image = ex_img
        ex_tree.links.new(uv_node.outputs["UV"], ex_tex.inputs["Vector"])
        ex_tree.links.new(ex_tex.outputs["Color"], ex_bsdf.inputs["Base Color"])
        ex_tree.links.new(ex_tex.outputs["Alpha"], ex_bsdf.inputs["Alpha"])
        deselect_nodes(ex_tree.nodes)
        ex_tex.select = True
        ex_tree.nodes.active = ex_tex
        assert bpy.ops.bp.image_extractor() == {"FINISHED"}
        ext_grp = ex_tree.nodes.active
        assert ext_grp.type == "GROUP"
        assert ex_bsdf.inputs["Base Color"].is_linked and ex_bsdf.inputs["Base Color"].links[0].from_node == ext_grp
        assert ex_bsdf.inputs["Alpha"].is_linked and ex_bsdf.inputs["Alpha"].links[0].from_node == ext_grp
        assert "Vector" in ext_grp.inputs and ext_grp.inputs["Vector"].is_linked
        assert ext_grp.inputs["Vector"].links[0].from_node == uv_node
        print("[PASS] Bug #24 verified: Image Extractor preserved UV Vector, Color, and Alpha links")

        # 10. Bugs #25 & #26: Color Mask Reader float32 quantization & active object attribute name scoping
        cm_m1 = bpy.data.meshes.new("CMMesh1")
        bm_c1 = bmesh.new()
        bmesh.ops.create_cube(bm_c1, size=1.0)
        bm_c1.to_mesh(cm_m1)
        bm_c1.free()
        ca1 = cm_m1.color_attributes.new(name="Tint", type="FLOAT_COLOR", domain="CORNER")
        ca1.data.foreach_set("color", [0.2, 0.4, 0.6, 1.0] * len(ca1.data))
        cm_m1.color_attributes.active_color = ca1
        cm_o1 = bpy.data.objects.new("CMObj1", cm_m1)
        bpy.context.scene.collection.objects.link(cm_o1)

        cm_m2 = bpy.data.meshes.new("CMMesh2")
        bm_c2 = bmesh.new()
        bmesh.ops.create_cube(bm_c2, size=1.0)
        bm_c2.to_mesh(cm_m2)
        bm_c2.free()
        ca2 = cm_m2.color_attributes.new(name="Damage", type="FLOAT_COLOR", domain="CORNER")
        ca2.data.foreach_set("color", [0.9, 0.1, 0.1, 1.0] * len(ca2.data))
        cm_m2.color_attributes.active_color = ca2
        cm_o2 = bpy.data.objects.new("CMObj2", cm_m2)
        bpy.context.scene.collection.objects.link(cm_o2)

        cm_mat = bpy.data.materials.new("CMMultiMat")
        ensure_material_node_tree(cm_mat)
        cm_o1.data.materials.append(cm_mat)
        cm_o2.data.materials.append(cm_mat)

        # Select both cm_o1 (Tint) and cm_o2 (Damage), make cm_o1 active -> must ONLY read Tint (0.2,0.4,0.6)
        for o in bpy.context.selected_objects:
            o.select_set(False)
        cm_o1.select_set(True)
        cm_o2.select_set(True)
        bpy.context.view_layer.objects.active = cm_o1
        assert color_attributes.build_or_update_color_mask(bpy.context, update_existing=False)
        cm_tree = ensure_material_node_tree(cm_mat)
        cm_grp = cm_tree.nodes.active
        out_count_0 = len(cm_grp.outputs)
        assert out_count_0 == 2, f"Bug #26: leaked Damage colors into Tint group! outputs={out_count_0}"
        # Repeat Shift-update 3 times with identical float32 values -> outputs must stay 2!
        cm_o2.select_set(False)
        for _ in range(3):
            assert color_attributes.build_or_update_color_mask(bpy.context, update_existing=True)
        assert len(cm_grp.outputs) == out_count_0, f"Bug #25: duplicate float32 color added ({len(cm_grp.outputs)})"
        print("[PASS] Bugs #25 & #26 verified: zero float32 duplicates & active attribute name isolation")

        # 11. Bug #27: Streaks vertical gradient invariant before and after Scale transform_apply
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(10.0, 0.0, 0.0))
        stk_obj = bpy.context.active_object
        stk_obj.name = "StreakScaleCube"
        stk_obj.scale = (1.0, 1.0, 2.0)
        bpy.context.view_layer.update()
        streaks.generate_streaks_attributes(bpy.context, stk_obj, auto_mid=False)
        bm_s1 = bmesh.new()
        bm_s1.from_mesh(stk_obj.data)
        gl1 = bm_s1.loops.layers.float["bp_vertical_gradient"]
        vals_before = sorted([round(lp[gl1], 4) for f in bm_s1.faces for lp in f.loops])
        bm_s1.free()

        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        streaks.generate_streaks_attributes(bpy.context, stk_obj, auto_mid=False)
        bm_s2 = bmesh.new()
        bm_s2.from_mesh(stk_obj.data)
        gl2 = bm_s2.loops.layers.float["bp_vertical_gradient"]
        vals_after = sorted([round(lp[gl2], 4) for f in bm_s2.faces for lp in f.loops])
        bm_s2.free()
        assert vals_before == vals_after, f"Bug #27: scale apply changed gradient! {vals_before[:4]} vs {vals_after[:4]}"
        assert min(vals_before) < 0.05 and max(vals_before) > 0.95
        print(f"[PASS] Bug #27 verified: world-space Streaks gradient invariant across Apply Scale ({min(vals_before)}..{max(vals_before)})")

        # 11b. Bug #50: Color Mask Reader Shift-update targets selected/active bp_is_color_mask reader only
        b50_mesh = bpy.data.meshes.new("Bug50Mesh")
        bm_50 = bmesh.new()
        bmesh.ops.create_cube(bm_50, size=1.0)
        bm_50.to_mesh(b50_mesh)
        bm_50.free()
        ca_tint = b50_mesh.color_attributes.new(name="Tint", type="FLOAT_COLOR", domain="CORNER")
        ca_tint.data.foreach_set("color", [0.1, 0.2, 0.3, 1.0] * len(ca_tint.data))
        ca_dmg = b50_mesh.color_attributes.new(name="Damage", type="FLOAT_COLOR", domain="CORNER")
        n_c50 = len(ca_dmg.data)
        ca_dmg.data.foreach_set("color", [0.9, 0.1, 0.1, 1.0] * n_c50)
        b50_obj = bpy.data.objects.new("Bug50Obj", b50_mesh)
        bpy.context.scene.collection.objects.link(b50_obj)
        b50_mat = bpy.data.materials.new("Bug50Mat")
        b50_obj.data.materials.append(b50_mat)
        b50_tree = ensure_material_node_tree(b50_mat)

        # Put a hand-made group named "Value by vertex color artist" containing a Noise node FIRST in the tree
        handmade_ng = bpy.data.node_groups.new("Value by vertex color artist", "ShaderNodeTree")
        handmade_noise = handmade_ng.nodes.new("ShaderNodeTexNoise")
        handmade_node = b50_tree.nodes.new("ShaderNodeGroup")
        handmade_node.node_tree = handmade_ng

        for o in bpy.context.selected_objects:
            o.select_set(False)
        b50_obj.select_set(True)
        bpy.context.view_layer.objects.active = b50_obj

        b50_mesh.color_attributes.active_color = ca_tint
        assert color_attributes.build_or_update_color_mask(bpy.context, update_existing=False)
        tint_reader = b50_tree.nodes.active

        b50_mesh.color_attributes.active_color = ca_dmg
        assert color_attributes.build_or_update_color_mask(bpy.context, update_existing=False)
        dmg_reader = b50_tree.nodes.active

        # Selecting handmade group and running Shift-update must safely refuse without clearing its Noise node
        deselect_nodes(b50_tree.nodes)
        handmade_node.select = True
        b50_tree.nodes.active = handmade_node
        assert color_attributes.build_or_update_color_mask(bpy.context, update_existing=True) is False
        assert len(handmade_ng.nodes) == 1 and handmade_ng.nodes[0] == handmade_noise, (
            "Bug #50: Shift-update cleared handmade group nodes!"
        )

        # Add a second color to Damage and Shift-update the selected Damage reader
        dmg_cols = [0.9, 0.1, 0.1, 1.0] * (n_c50 // 2) + [0.2, 0.8, 0.2, 1.0] * (n_c50 - n_c50 // 2)
        ca_dmg.data.foreach_set("color", dmg_cols)
        deselect_nodes(b50_tree.nodes)
        dmg_reader.select = True
        b50_tree.nodes.active = dmg_reader
        assert color_attributes.build_or_update_color_mask(bpy.context, update_existing=True) is True
        tint_attr_n = next(n for n in tint_reader.node_tree.nodes if n.type == "ATTRIBUTE")
        assert tint_attr_n.attribute_name == "Tint", f"Bug #50: Tint reader mutated to {tint_attr_n.attribute_name}!"
        assert len(tint_reader.outputs) == 2
        assert len(dmg_reader.outputs) == 3, f"Bug #50: Damage reader did not gain new color ({len(dmg_reader.outputs)})"
        print("[PASS] Bug #50 verified: Color Mask Shift-update targeted selected reader & protected Tint/handmade groups")

        # 11c. Bug #60: Image Extractor preserves extension (CLIP), interpolation (Closest), projection (BOX)
        b60_mesh = bpy.data.meshes.new("Bug60Mesh")
        bm_60 = bmesh.new()
        uv_60 = bm_60.loops.layers.uv.new("UVMap")
        v60 = [bm_60.verts.new((-1, -1, 0)), bm_60.verts.new((1, -1, 0)), bm_60.verts.new((1, 1, 0)), bm_60.verts.new((-1, 1, 0))]
        f60 = bm_60.faces.new(v60)
        for lp in f60.loops:
            lp[uv_60].uv = (1.5, 0.5)
        bm_60.to_mesh(b60_mesh)
        bm_60.free()
        b60_obj = bpy.data.objects.new("Bug60Obj", b60_mesh)
        bpy.context.scene.collection.objects.link(b60_obj)
        b60_mat = bpy.data.materials.new("Bug60Mat")
        b60_obj.data.materials.append(b60_mat)
        b60_tree = ensure_material_node_tree(b60_mat)
        b60_out = get_node_by_type(b60_tree.nodes, "OUTPUT_MATERIAL")
        b60_emit = b60_tree.nodes.new("ShaderNodeEmission")
        b60_tex = b60_tree.nodes.new("ShaderNodeTexImage")
        b60_img = bpy.data.images.new("Bug60ClipImg", 16, 16, alpha=True)
        b60_img.pixels[:] = [1.0, 0.2, 0.2, 1.0] * (16 * 16)
        b60_tex.image = b60_img
        b60_tex.extension = "CLIP"
        b60_tex.interpolation = "Closest"
        b60_tex.projection = "BOX"
        b60_tex.projection_blend = 0.35
        b60_tree.links.new(b60_tex.outputs["Alpha"], b60_emit.inputs["Color"])
        b60_tree.links.new(b60_emit.outputs["Emission"], b60_out.inputs["Surface"])

        for o in bpy.context.selected_objects:
            o.select_set(False)
        b60_obj.select_set(True)
        bpy.context.view_layer.objects.active = b60_obj
        deselect_nodes(b60_tree.nodes)
        b60_tex.select = True
        b60_tree.nodes.active = b60_tex
        assert bpy.ops.bp.image_extractor() == {"FINISHED"}
        b60_grp = b60_tree.nodes.active
        inner_t60 = next(n for n in b60_grp.node_tree.nodes if n.type == "TEX_IMAGE")
        assert inner_t60.extension == "CLIP", f"Bug #60: extension={inner_t60.extension}"
        assert inner_t60.interpolation == "Closest", f"Bug #60: interpolation={inner_t60.interpolation}"
        assert inner_t60.projection == "BOX", f"Bug #60: projection={inner_t60.projection}"
        assert abs(inner_t60.projection_blend - 0.35) < 1e-4

        # Verify actual Cycles EMIT bake of Alpha at UV (1.5, 0.5) is clipped to 0.0 (not 1.0)
        b60_chk = bpy.data.images.new("Bug60BakeChk", 16, 16, alpha=False, float_buffer=True)
        b60_chk.colorspace_settings.name = "Non-Color"
        b60_chk_node = b60_tree.nodes.new("ShaderNodeTexImage")
        b60_chk_node.image = b60_chk
        b60_tree.nodes.active = b60_chk_node
        bpy.context.scene.render.engine = "CYCLES"
        bpy.context.scene.cycles.device = "CPU"
        bpy.context.scene.cycles.samples = 1
        bpy.ops.object.bake(type="EMIT")
        buf60 = np.empty(16 * 16 * 4, dtype=np.float32)
        b60_chk.pixels.foreach_get(buf60)
        alpha_uv_outside = float(buf60.reshape((16, 16, 4))[:, :, 0].mean())
        bpy.data.images.remove(b60_chk, do_unlink=True)
        bpy.context.scene.render.engine = "BLENDER_EEVEE"
        assert alpha_uv_outside < 0.02, f"Bug #60: UV (1.5, 0.5) was not clipped ({alpha_uv_outside})!"
        print(f"[PASS] Bug #60 verified: Image Extractor preserved CLIP/Closest/BOX (outside Alpha={alpha_uv_outside:.4f})")

        # 11d. Bugs #67 & #77: Paint Mask restore tracks exact material datablock, Output node, and source node across renames / output switches
        from blend_painter_3d.core import curvature as core_curv

        bpy.ops.mesh.primitive_plane_add(size=1.0, location=(20.0, 0.0, 0.0))
        pm_obj = bpy.context.active_object
        pm_obj.name = "PMObj67"
        pm_mat = bpy.data.materials.new("Mat67")
        pm_obj.data.materials.append(pm_mat)
        pm_tree = ensure_material_node_tree(pm_mat)
        out_a = get_node_by_type(pm_tree.nodes, "OUTPUT_MATERIAL")
        out_a.name = "Output_A"
        out_a.is_active_output = True
        bsdf_67 = get_node_by_type(pm_tree.nodes, "BSDF_PRINCIPLED")
        bsdf_67.name = "OrigBSDF_67"
        out_b = pm_tree.nodes.new("ShaderNodeOutputMaterial")
        out_b.name = "Output_B"
        out_b.is_active_output = False
        em_b = pm_tree.nodes.new("ShaderNodeEmission")
        pm_tree.links.new(em_b.outputs["Emission"], out_b.inputs["Surface"])

        assert paint_masks.create_painted_mask(bpy.context, mode="Painted Mask")
        assert pm_obj.mode == "TEXTURE_PAINT"
        # Rename mat, create impostor with old name, rename source node, AND switch active output to Output B
        pm_mat.name = "Mat67_Renamed"
        impostor_mat = bpy.data.materials.new("Mat67")
        imp_tree = ensure_material_node_tree(impostor_mat)
        imp_out = get_node_by_type(imp_tree.nodes, "OUTPUT_MATERIAL")
        imp_em = imp_tree.nodes.new("ShaderNodeEmission")
        imp_tree.links.new(imp_em.outputs["Emission"], imp_out.inputs["Surface"])

        bsdf_67.name = "RenamedBSDF_77"
        out_a.is_active_output = False
        out_b.is_active_output = True

        bpy.ops.object.mode_set(mode="OBJECT")
        bpy.context.view_layer.update()
        assert out_a.inputs["Surface"].is_linked and out_a.inputs["Surface"].links[0].from_node == bsdf_67, (
            "Bug #67/#77: Output A was not restored to renamed Principled BSDF!"
        )
        assert out_b.inputs["Surface"].is_linked and out_b.inputs["Surface"].links[0].from_node == em_b, (
            "Bug #77: inactive Output B was corrupted during restore!"
        )
        assert imp_out.inputs["Surface"].links[0].from_node == imp_em, (
            "Bug #67: impostor material sharing old name had its Surface altered!"
        )
        print("[PASS] Bugs #67 & #77 verified: Paint Mask restore survived material/node rename & active Output switch")

        # 11e. Bug #74: Paint Mask resolution & UDIM exposed in UI & properties
        from blend_painter_3d.ui import shader_panels, view3d_panels
        from blend_painter_3d.operators import mask_ops

        class _RecLayout:
            def __init__(self, log):
                self.log = log
            def row(self, **_kw):
                return _RecLayout(self.log)
            def column(self, **_kw):
                return _RecLayout(self.log)
            def box(self):
                return _RecLayout(self.log)
            def grid_flow(self, **_kw):
                return _RecLayout(self.log)
            def panel(self, *_a, **_kw):
                return (_RecLayout(self.log), _RecLayout(self.log))
            def prop(self, data, prop_name, **_kw):
                self.log.append(prop_name)
            def label(self, **_kw):
                pass
            def separator(self):
                pass
            def operator(self, *_a, **_kw):
                return type("_Op", (), {})()
            def menu(self, *_a, **_kw):
                pass

        drawn_props_3d: list[str] = []
        drawn_props_baker: list[str] = []
        drawn_props_sh: list[str] = []
        drawn_props_op: list[str] = []
        view3d_panels.BP_PT_View3DPaintMasks.draw(type("_P", (), {"layout": _RecLayout(drawn_props_3d)})(), bpy.context)
        view3d_panels.BP_PT_View3DBaker.draw(type("_P", (), {"layout": _RecLayout(drawn_props_baker)})(), bpy.context)
        shader_panels.BP_PT_ShaderGeoMasks.draw(type("_P", (), {"layout": _RecLayout(drawn_props_sh)})(), bpy.context)
        mask_ops.BP_OT_NewPaintedMask.draw(type("_O", (), {"layout": _RecLayout(drawn_props_op)})(), bpy.context)
        for req in ("udim_paint_size", "udim_paint_baking"):
            assert req in drawn_props_3d, f"Bug #74: '{req}' missing from 3D Paint Masks panel"
            assert req not in drawn_props_baker, f"Panel Cleanup: '{req}' leaked into Baker UDIM panel"
            assert req in drawn_props_sh, f"Bug #74: '{req}' missing from Shader Geo/Paint panel"
            assert req in drawn_props_op, f"Bug #74: '{req}' missing from Paint Mask dialog"
        print("[PASS] Bug #74 verified: Paint Mask resolution & UDIM exposed across 3D Panel, Shader Panel & dialog")

        # 11f. Bugs #75 & #76: Single Image mode canvas sync + UDIM 1002+ tiles have full pixel buffers & save cleanly
        bpy.ops.mesh.primitive_plane_add(size=1.0, location=(22.0, 0.0, 0.0))
        upm_obj = bpy.context.active_object
        upm_mat = bpy.data.materials.new("UDIMPaintMat")
        upm_obj.data.materials.append(upm_mat)
        upm_tree = ensure_material_node_tree(upm_mat)

        ext_canvas = bpy.data.images.new("ExternalCanvas_75", 64, 64)
        ipaint = bpy.context.scene.tool_settings.image_paint
        ipaint.mode = "IMAGE"
        ipaint.canvas = ext_canvas

        props.udim_paint_size = "512"
        props.udim_paint_baking = True
        props.udim_paint_count = 3
        try:
            assert paint_masks.create_painted_mask(bpy.context, mode="Painted Mask")
            pm_grp_76 = upm_tree.nodes.active
            pm_tex_76 = next(n for n in pm_grp_76.node_tree.nodes if n.type == "TEX_IMAGE")
            pm_img_76 = pm_tex_76.image
            assert pm_img_76 is not None
            assert ipaint.canvas == pm_img_76, (
                f"Bug #75: Single Image mode kept canvas='{ipaint.canvas.name if ipaint.canvas else None}' instead of '{pm_img_76.name}'!"
            )
            assert pm_img_76.source == "TILED" and len(pm_img_76.tiles) == 3
            for tile in pm_img_76.tiles:
                assert tuple(tile.size) == (512, 512), (
                    f"Bug #76: Paint Mask UDIM tile {tile.number} had size {tuple(tile.size)} instead of (512, 512)!"
                )
            with tempfile.TemporaryDirectory() as udim_td:
                pm_img_76.filepath_raw = str(Path(udim_td) / "mask_76.<UDIM>.png")
                pm_img_76.save()
                for tnum in (1001, 1002, 1003):
                    assert (Path(udim_td) / f"mask_76.{tnum}.png").exists(), (
                        f"Bug #76: failed to save tile {tnum} PNG!"
                    )
            bpy.ops.object.mode_set(mode="OBJECT")
        finally:
            ipaint.mode = "MATERIAL"
            props.udim_paint_baking = False
            props.udim_paint_count = 1
            props.udim_paint_size = "2048"
        print("[PASS] Bugs #75 & #76 verified: Single Image canvas synced & 3-tile UDIM Paint Mask (512x512) saved cleanly")

        # 11g. Bug #78: Color Mask Reader distinguishes per-channel Alpha AND subtle Blue differences
        def _bake_emit_scalar(target_obj: bpy.types.Object, target_mat: bpy.types.Material, out_sock) -> float:
            t = target_mat.node_tree
            mo = get_node_by_type(t.nodes, "OUTPUT_MATERIAL")
            em = get_node_by_type(t.nodes, "EMISSION") or t.nodes.new("ShaderNodeEmission")
            t.links.new(out_sock, em.inputs["Color"])
            t.links.new(em.outputs["Emission"], mo.inputs["Surface"])
            img_b = bpy.data.images.new("__cm_chk_78", 16, 16, alpha=False, float_buffer=True)
            img_b.colorspace_settings.name = "Non-Color"
            tn = t.nodes.new("ShaderNodeTexImage")
            tn.image = img_b
            t.nodes.active = tn
            bpy.context.scene.render.engine = "CYCLES"
            bpy.context.scene.cycles.device = "CPU"
            bpy.context.scene.cycles.samples = 1
            for o in bpy.context.selected_objects:
                o.select_set(False)
            target_obj.select_set(True)
            bpy.context.view_layer.objects.active = target_obj
            bpy.ops.object.bake(type="EMIT")
            buf = np.empty(16 * 16 * 4, dtype=np.float32)
            img_b.pixels.foreach_get(buf)
            val = float(buf.reshape((16, 16, 4))[8, 8, 0])
            t.nodes.remove(tn)
            bpy.data.images.remove(img_b, do_unlink=True)
            bpy.context.scene.render.engine = "BLENDER_EEVEE"
            return val

        # Case 1: Same RGB (1,0,0), Alpha 0 vs 1
        bpy.ops.mesh.primitive_plane_add(size=1.0, location=(24.0, 0.0, 0.0))
        c78a_obj = bpy.context.active_object
        ca_78a = c78a_obj.data.color_attributes.new(name="AlphaTest", type="FLOAT_COLOR", domain="CORNER")
        ca_78a.data[0].color = (1.0, 0.0, 0.0, 0.0)
        for li in range(1, len(ca_78a.data)):
            ca_78a.data[li].color = (1.0, 0.0, 0.0, 1.0)
        c78a_obj.data.color_attributes.active_color = ca_78a
        c78a_mat = bpy.data.materials.new("ColorMask78A")
        c78a_obj.data.materials.append(c78a_mat)
        ensure_material_node_tree(c78a_mat)
        assert color_attributes.build_or_update_color_mask(bpy.context)
        c78a_grp = c78a_mat.node_tree.nodes.active
        for li in range(len(ca_78a.data)):
            ca_78a.data[li].color = (1.0, 0.0, 0.0, 1.0)
        a_m0 = _bake_emit_scalar(c78a_obj, c78a_mat, c78a_grp.outputs["Mask 0"])
        a_m1 = _bake_emit_scalar(c78a_obj, c78a_mat, c78a_grp.outputs["Mask 1"])
        assert a_m0 < 0.05 and a_m1 > 0.95, f"Bug #78 Alpha failed: Mask0={a_m0:.3f}, Mask1={a_m1:.3f}"

        # Case 2: Same Alpha (1.0), Blue 0.0 vs 0.2
        bpy.ops.mesh.primitive_plane_add(size=1.0, location=(26.0, 0.0, 0.0))
        c78b_obj = bpy.context.active_object
        ca_78b = c78b_obj.data.color_attributes.new(name="BlueTest", type="FLOAT_COLOR", domain="CORNER")
        ca_78b.data[0].color = (0.0, 0.0, 0.0, 1.0)
        for li in range(1, len(ca_78b.data)):
            ca_78b.data[li].color = (0.0, 0.0, 0.2, 1.0)
        c78b_obj.data.color_attributes.active_color = ca_78b
        c78b_mat = bpy.data.materials.new("ColorMask78B")
        c78b_obj.data.materials.append(c78b_mat)
        ensure_material_node_tree(c78b_mat)
        assert color_attributes.build_or_update_color_mask(bpy.context)
        c78b_grp = c78b_mat.node_tree.nodes.active
        for li in range(len(ca_78b.data)):
            ca_78b.data[li].color = (0.0, 0.0, 0.2, 1.0)
        b_m0 = _bake_emit_scalar(c78b_obj, c78b_mat, c78b_grp.outputs["Mask 0"])
        b_m1 = _bake_emit_scalar(c78b_obj, c78b_mat, c78b_grp.outputs["Mask 1"])
        assert b_m0 < 0.05 and b_m1 > 0.95, f"Bug #78 Blue failed: Mask0={b_m0:.3f}, Mask1={b_m1:.3f}"
        print(f"[PASS] Bug #78 verified: RGBA per-channel Color Mask Reader (Alpha={a_m0:.2f}/{a_m1:.2f}, Blue={b_m0:.2f}/{b_m1:.2f})")

        # 11h. Bug #81: Edit Mode Curvature Bake succeeds cleanly with all 3 attributes
        bpy.ops.mesh.primitive_plane_add(size=1.0, location=(28.0, 0.0, 0.0))
        ed_obj = bpy.context.active_object
        bpy.ops.object.mode_set(mode="EDIT")
        res_curv_ed = bpy.ops.bp.bake_curvature_attrs()
        assert "FINISHED" in res_curv_ed
        bpy.ops.object.mode_set(mode="OBJECT")
        for aname in ("bp_edges", "bp_cavity", "bp_curvature"):
            assert aname in ed_obj.data.attributes, f"Bug #81: missing '{aname}' after Edit Mode curvature bake!"
            assert len(ed_obj.data.attributes[aname].data) == len(ed_obj.data.vertices)
        print("[PASS] Bug #81 verified: Edit Mode curvature bake wrote all 3 attributes consistently")

        # 11i. Bug #82: Streaks occlusion ray offset uses inverse-transpose normal (invariant across Apply Scale)
        bm_82 = bmesh.new()
        verts_82 = [
            bm_82.verts.new((-0.4, -0.4, -0.4)),
            bm_82.verts.new((0.4, -0.4, 0.4)),
            bm_82.verts.new((0.4, 0.4, 0.4)),
            bm_82.verts.new((-0.4, 0.4, -0.4)),
        ]
        bm_82.faces.new(verts_82)
        m_82 = bpy.data.meshes.new("StreakSlopeMesh82")
        bm_82.to_mesh(m_82)
        bm_82.free()
        o_82 = bpy.data.objects.new("StreakSlope82", m_82)
        bpy.context.scene.collection.objects.link(o_82)
        o_82.location = (50.0, 0.0, 0.0)
        o_82.scale = (4.0, 1.0, 0.25)

        # Bottom-left vertex world pos = (50 - 1.6, -0.4, -0.1) = (48.4, -0.4, -0.1)
        bpy.ops.mesh.primitive_plane_add(size=0.014, location=(48.398, -0.4, 0.9))
        occ_82 = bpy.context.active_object
        occ_82.name = "StreakOccluder82"
        bpy.context.view_layer.update()

        for o in bpy.context.selected_objects:
            o.select_set(False)
        o_82.select_set(True)
        bpy.context.view_layer.objects.active = o_82
        streaks.generate_streaks_attributes(bpy.context, o_82, auto_mid=False)
        bm_c1 = bmesh.new()
        bm_c1.from_mesh(m_82)
        bm_c1.verts.ensure_lookup_table()
        cov_before = int(bm_c1.verts[0][bm_c1.verts.layers.int["bp_no_covered"]])
        bm_c1.free()

        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        streaks.generate_streaks_attributes(bpy.context, o_82, auto_mid=False)
        bm_c2 = bmesh.new()
        bm_c2.from_mesh(m_82)
        bm_c2.verts.ensure_lookup_table()
        cov_after = int(bm_c2.verts[0][bm_c2.verts.layers.int["bp_no_covered"]])
        bm_c2.free()
        assert cov_before == cov_after == 0, (
            f"Bug #82: Streaks occlusion changed across Apply Scale: before={cov_before}, after={cov_after}!"
        )
        print(f"[PASS] Bug #82 verified: Streaks occlusion invariant across Apply Scale (before={cov_before}, after={cov_after})")

        # 11j. Bug #71 (Image Extractor): same-name user group & invalid extractor never delete Image Texture/links
        bpy.ops.mesh.primitive_plane_add(size=1.0, location=(52.0, 0.0, 0.0))
        obj71 = bpy.context.active_object
        mat71 = bpy.data.materials.new("ExtractorCollisionMat71")
        obj71.data.materials.append(mat71)
        t71 = ensure_material_node_tree(mat71)
        bsdf71 = get_node_by_type(t71.nodes, "BSDF_PRINCIPLED")

        # Create outputless decoy group reusing "Image Data Extractor"
        real_loaded_ext = next((g for g in bpy.data.node_groups if g.get("bp_library_group") == "Image Data Extractor"), None)
        if real_loaded_ext is not None:
            real_loaded_ext.name = "OldRealExt_71"
            del real_loaded_ext["bp_library_group"]
        decoy_ext = bpy.data.node_groups.new("Image Data Extractor", "ShaderNodeTree")

        tex71 = t71.nodes.new("ShaderNodeTexImage")
        t71.links.new(tex71.outputs["Color"], bsdf71.inputs["Base Color"])
        deselect_nodes(t71.nodes)
        tex71.select = True
        t71.nodes.active = tex71
        assert bpy.ops.bp.image_extractor() == {"FINISHED"}
        ext_res71 = t71.nodes.active
        assert ext_res71.node_tree != decoy_ext
        assert ext_res71.node_tree.get("bp_library_group") == "Image Data Extractor"
        assert bsdf71.inputs["Base Color"].is_linked and bsdf71.inputs["Base Color"].links[0].from_node == ext_res71

        # Now also verify fail-safe cancel if library group itself has no outputs/TEX_IMAGE
        broken_tag_ng = ext_res71.node_tree
        saved_lib_tag = broken_tag_ng["bp_library_group"]
        decoy_ext["bp_library_group"] = "Image Data Extractor"
        decoy_ext["bp_library_hash"] = library_loader._compute_library_group_hash(decoy_ext)
        del broken_tag_ng["bp_library_group"]
        try:
            tex71_b = t71.nodes.new("ShaderNodeTexImage")
            t71.links.new(tex71_b.outputs["Color"], bsdf71.inputs["Base Color"])
            deselect_nodes(t71.nodes)
            tex71_b.select = True
            t71.nodes.active = tex71_b
            res_fail71 = bpy.ops.bp.image_extractor()
            assert "CANCELLED" in res_fail71
            assert tex71_b.name in t71.nodes, "Bug #71: original Image Texture deleted when Extractor failed!"
            assert bsdf71.inputs["Base Color"].is_linked and bsdf71.inputs["Base Color"].links[0].from_node == tex71_b
        finally:
            del decoy_ext["bp_library_group"]
            if "bp_library_hash" in decoy_ext:
                del decoy_ext["bp_library_hash"]
            broken_tag_ng["bp_library_group"] = saved_lib_tag
        print("[PASS] Bug #71 (Image Extractor) verified: decoy group ignored & fail-safe keeps original node/links")

        # 11k. Bugs #121, #122 & #132: Multi-output Paint Mask restore, Shader reject in Multiply, & Muted Surface restore
        bpy.ops.mesh.primitive_plane_add(size=1.0, location=(56.0, 0.0, 0.0))
        pm_o121 = bpy.context.active_object
        pm_m121 = bpy.data.materials.new("MultiOutPaint121")
        pm_o121.data.materials.append(pm_m121)
        t121 = ensure_material_node_tree(pm_m121)
        out_a121 = get_node_by_type(t121.nodes, "OUTPUT_MATERIAL")
        bsdf_121 = get_node_by_type(t121.nodes, "BSDF_PRINCIPLED")
        out_b121 = t121.nodes.new("ShaderNodeOutputMaterial")
        out_b121.is_active_output = False
        em_121 = t121.nodes.new("ShaderNodeEmission")
        t121.links.new(em_121.outputs["Emission"], out_b121.inputs["Surface"])

        assert paint_masks.create_painted_mask(bpy.context, mode="Painted Mask")
        assert pm_o121.mode == "TEXTURE_PAINT"
        out_a121.is_active_output = False
        out_b121.is_active_output = True
        assert paint_masks.create_painted_mask(bpy.context, mode="Painted Mask")
        bpy.ops.object.mode_set(mode="OBJECT")
        bpy.context.view_layer.update()
        assert out_a121.inputs["Surface"].is_linked and out_a121.inputs["Surface"].links[0].from_node == bsdf_121, (
            "Bug #121: Output A was not restored when second Paint Mask preview started on Output B!"
        )
        assert out_b121.inputs["Surface"].is_linked and out_b121.inputs["Surface"].links[0].from_node == em_121, (
            "Bug #121: Output B was not restored when exiting Texture Paint!"
        )

        # Bug #122: Selecting Principled BSDF for MULTIPLY Paint rejects cleanly without mutating Surface
        deselect_nodes(t121.nodes)
        bsdf_121.select = True
        t121.nodes.active = bsdf_121
        out_b121.is_active_output = False
        out_a121.is_active_output = True
        mult_nodes_before = [n for n in t121.nodes if n.type == "GROUP" and n.node_tree and n.node_tree.name.startswith("Multiply")]
        assert paint_masks.create_painted_mask(bpy.context, mode="MULTIPLY") is False
        bpy.context.view_layer.update()
        assert pm_o121.mode == "OBJECT"
        assert out_a121.inputs["Surface"].links[0].from_node == bsdf_121
        mult_nodes_after = [n for n in t121.nodes if n.type == "GROUP" and n.node_tree and n.node_tree.name.startswith("Multiply")]
        assert len(mult_nodes_after) == len(mult_nodes_before), "Bug #122: Multiply node created for incompatible Shader output!"

        # Bug #132: Muted Surface link stays muted after Paint Mask exits
        surf_lk132 = out_a121.inputs["Surface"].links[0]
        surf_lk132.is_muted = True
        deselect_nodes(t121.nodes)
        assert paint_masks.create_painted_mask(bpy.context, mode="Painted Mask")
        bpy.ops.object.mode_set(mode="OBJECT")
        bpy.context.view_layer.update()
        assert out_a121.inputs["Surface"].is_linked and out_a121.inputs["Surface"].links[0].from_node == bsdf_121
        assert out_a121.inputs["Surface"].links[0].is_muted is True, "Bug #132: Surface link was unmuted after exiting Paint Mask!"
        print("[PASS] Bugs #121, #122 & #132 verified: multi-output restore, Shader multiply reject, & muted Surface preserved")

        # 11l. Bugs #130 & #131: Tight Color Mask quantization (0.200 vs 0.204) & editable Alpha input socket
        bpy.ops.mesh.primitive_plane_add(size=1.0, location=(60.0, 0.0, 0.0))
        c130_obj = bpy.context.active_object
        ca130 = c130_obj.data.color_attributes.new(name="CloseRGBA130", type="FLOAT_COLOR", domain="CORNER")
        ca130.data[0].color = (0.200, 0.250, 0.200, 1.0)
        for li in range(1, len(ca130.data)):
            ca130.data[li].color = (0.204, 0.250, 0.200, 1.0)
        c130_obj.data.color_attributes.active_color = ca130
        c130_mat = bpy.data.materials.new("ColorMask130Mat")
        c130_obj.data.materials.append(c130_mat)
        ensure_material_node_tree(c130_mat)
        assert color_attributes.build_or_update_color_mask(bpy.context)
        c130_grp = c130_mat.node_tree.nodes.active
        for li in range(len(ca130.data)):
            ca130.data[li].color = (0.204, 0.250, 0.200, 1.0)
        m130_0 = _bake_emit_scalar(c130_obj, c130_mat, c130_grp.outputs["Mask 0"])
        m130_1 = _bake_emit_scalar(c130_obj, c130_mat, c130_grp.outputs["Mask 1"])
        assert m130_0 < 0.05 and m130_1 > 0.95, f"Bug #130: close colors collided! Mask0={m130_0:.3f}, Mask1={m130_1:.3f}"

        # Bug #131: Bidirectional Color {i}[3] <-> Alpha {i} sync & immediate Cycles bake reflection
        bpy.ops.mesh.primitive_plane_add(size=1.0, location=(64.0, 0.0, 0.0))
        c131_obj = bpy.context.active_object
        ca131 = c131_obj.data.color_attributes.new(name="EditAlpha131", type="FLOAT_COLOR", domain="CORNER")
        ca131.data[0].color = (1.0, 0.0, 0.0, 0.0)
        for li in range(1, len(ca131.data)):
            ca131.data[li].color = (1.0, 0.0, 0.0, 1.0)
        c131_obj.data.color_attributes.active_color = ca131
        c131_mat = bpy.data.materials.new("ColorMask131Mat")
        c131_obj.data.materials.append(c131_mat)
        t131 = ensure_material_node_tree(c131_mat)
        assert color_attributes.build_or_update_color_mask(bpy.context)
        c131_grp = t131.nodes.active
        assert "Alpha 0" in c131_grp.inputs and "Alpha 1" in c131_grp.inputs
        assert abs(c131_grp.inputs["Color 0"].default_value[3] - 0.0) < 1e-5
        assert abs(c131_grp.inputs["Alpha 0"].default_value - 0.0) < 1e-5
        assert abs(c131_grp.inputs["Color 1"].default_value[3] - 1.0) < 1e-5
        assert abs(c131_grp.inputs["Alpha 1"].default_value - 1.0) < 1e-5

        # Shift-update preserves existing slots cleanly with 0 duplicates
        assert color_attributes.build_or_update_color_mask(bpy.context, update_existing=True)
        assert len(c131_grp.outputs) == 3  # Mask 0, Mask 1, Values per color

        # Pure pre-wired bake setup so we test immediate bake WITHOUT view_layer.update() or graph edits
        mo131 = get_node_by_type(t131.nodes, "OUTPUT_MATERIAL")
        em131 = t131.nodes.new("ShaderNodeEmission")
        t131.links.new(c131_grp.outputs["Mask 1"], em131.inputs["Color"])
        t131.links.new(em131.outputs["Emission"], mo131.inputs["Surface"])
        img131 = bpy.data.images.new("__cm_chk_131", 16, 16, alpha=False, float_buffer=True)
        img131.colorspace_settings.name = "Non-Color"
        tex131 = t131.nodes.new("ShaderNodeTexImage")
        tex131.image = img131
        t131.nodes.active = tex131

        def _pure_bake_131() -> float:
            bpy.ops.object.bake(type="EMIT")
            buf = np.empty(16 * 16 * 4, dtype=np.float32)
            img131.pixels.foreach_get(buf)
            return float(buf.reshape((16, 16, 4))[8, 8, 0])

        for o in bpy.context.selected_objects:
            o.select_set(False)
        c131_obj.select_set(True)
        bpy.context.view_layer.objects.active = c131_obj
        for li in range(len(ca131.data)):
            ca131.data[li].color = (1.0, 0.0, 0.0, 1.0)
        bpy.context.scene.render.engine = "CYCLES"
        bpy.context.scene.cycles.device = "CPU"
        bpy.context.scene.cycles.samples = 1
        bpy.context.view_layer.update()

        # Repro: Change ONLY Color 1 picker alpha to 0.0 (no Alpha 1 edit, no view_layer.update())
        c131_grp.inputs["Color 1"].default_value = (1.0, 0.0, 0.0, 0.0)
        v131_col0_a1 = _pure_bake_131()
        assert abs(c131_grp.inputs["Alpha 1"].default_value - 0.0) < 1e-5
        for li in range(len(ca131.data)):
            ca131.data[li].color = (1.0, 0.0, 0.0, 0.0)
        v131_col0_a0 = _pure_bake_131()
        assert v131_col0_a1 < 0.05 and v131_col0_a0 > 0.95, (
            f"Bug #131: Color 1 alpha=0.0 failed! attr_a1={v131_col0_a1:.3f}, attr_a0={v131_col0_a0:.3f}"
        )

        # Element-index edit on Color 1[3] back to 1.0 (no view_layer.update())
        c131_grp.inputs["Color 1"].default_value[3] = 1.0
        v131_idx1_a0 = _pure_bake_131()
        assert abs(c131_grp.inputs["Alpha 1"].default_value - 1.0) < 1e-5
        for li in range(len(ca131.data)):
            ca131.data[li].color = (1.0, 0.0, 0.0, 1.0)
        v131_idx1_a1 = _pure_bake_131()
        assert v131_idx1_a0 < 0.05 and v131_idx1_a1 > 0.95, (
            f"Bug #131: Color 1[3]=1.0 failed! attr_a0={v131_idx1_a0:.3f}, attr_a1={v131_idx1_a1:.3f}"
        )

        # Reverse sync: Change ONLY Alpha 1 socket to 0.0 (no view_layer.update())
        c131_grp.inputs["Alpha 1"].default_value = 0.0
        v131_rev_a1 = _pure_bake_131()
        assert abs(c131_grp.inputs["Color 1"].default_value[3] - 0.0) < 1e-5
        for li in range(len(ca131.data)):
            ca131.data[li].color = (1.0, 0.0, 0.0, 0.0)
        v131_rev_a0 = _pure_bake_131()
        assert v131_rev_a1 < 0.05 and v131_rev_a0 > 0.95, (
            f"Bug #131: Alpha 1 -> Color 1 reverse sync failed! attr_a1={v131_rev_a1:.3f}, attr_a0={v131_rev_a0:.3f}"
        )

        t131.nodes.remove(tex131)
        bpy.data.images.remove(img131, do_unlink=True)
        bpy.context.scene.render.engine = "BLENDER_EEVEE"

        # Nested ShaderNodeTree + independent multi-instance sync
        outer_ng131 = bpy.data.node_groups.new("OuterMask131", "ShaderNodeTree")
        outer_ng131.interface.new_socket("OutMask1", in_out="OUTPUT", socket_type="NodeSocketFloat")
        inner_grp131 = outer_ng131.nodes.new("ShaderNodeGroup")
        inner_grp131.node_tree = c131_grp.node_tree
        outer_go131 = outer_ng131.nodes.new("NodeGroupOutput")
        outer_ng131.links.new(inner_grp131.outputs["Mask 1"], outer_go131.inputs["OutMask1"])
        outer_node131 = t131.nodes.new("ShaderNodeGroup")
        outer_node131.node_tree = outer_ng131

        c131_grp2 = t131.nodes.new("ShaderNodeGroup")
        c131_grp2.node_tree = c131_grp.node_tree
        bpy.context.view_layer.update()

        inner_grp131.inputs["Color 1"].default_value = (1.0, 0.0, 0.0, 0.0)
        c131_grp2.inputs["Color 1"].default_value = (1.0, 0.0, 0.0, 1.0)
        for li in range(len(ca131.data)):
            ca131.data[li].color = (1.0, 0.0, 0.0, 1.0)
        v131_nested = _bake_emit_scalar(c131_obj, c131_mat, outer_node131.outputs["OutMask1"])
        v131_inst2 = _bake_emit_scalar(c131_obj, c131_mat, c131_grp2.outputs["Mask 1"])
        assert abs(inner_grp131.inputs["Alpha 1"].default_value - 0.0) < 1e-5
        assert abs(c131_grp2.inputs["Alpha 1"].default_value - 1.0) < 1e-5
        assert v131_nested < 0.05 and v131_inst2 > 0.95, (
            f"Bug #131: nested/multi-instance sync failed! nested={v131_nested:.3f}, inst2={v131_inst2:.3f}"
        )

        # Legacy pre-v2 hydration: Alpha socket wins when Color[3] still holds legacy default 1.0
        c131_grp.node_tree.pop("bp_color_mask_ver", None)
        c131_grp.pop("bp_synced_alphas", None)
        c131_grp.inputs["Color 0"].default_value = (1.0, 0.0, 0.0, 1.0)
        c131_grp.inputs["Alpha 0"].default_value = 0.0
        color_attributes.sync_color_mask_alphas()
        assert abs(c131_grp.inputs["Alpha 0"].default_value - 0.0) < 1e-5, "Bug #131: legacy Alpha 0 was clobbered!"
        assert abs(c131_grp.inputs["Color 0"].default_value[3] - 0.0) < 1e-5, "Bug #131: legacy Color 0[3] did not align to Alpha 0!"

        # Color Mask v3 upgrade -> incremental append initializes instance socket defaults on existing node
        t131.nodes.active = c131_grp
        for n in t131.nodes:
            n.select = (n == c131_grp)
        for li in range(len(ca131.data)):
            ca131.data[li].color = (0.0, 1.0, 0.0, 1.0)
        assert color_attributes.build_or_update_color_mask(bpy.context, update_existing=True)
        assert c131_grp.node_tree.get("bp_color_mask_ver") == 3
        v3_cnt = len(c131_grp.node_tree.nodes)
        for li in range(len(ca131.data)):
            ca131.data[li].color = (0.0, 0.0, 1.0, 0.5)
        assert color_attributes.build_or_update_color_mask(bpy.context, update_existing=True)
        assert len(c131_grp.node_tree.nodes) == v3_cnt + 9
        assert abs(c131_grp.inputs["Value 3"].default_value - 1.0) < 1e-5
        assert abs(c131_grp.inputs["Alpha 3"].default_value - 0.5) < 1e-3
        c131_grp.inputs["Value 3"].default_value = 0.75
        assert _bake_emit_scalar(c131_obj, c131_mat, c131_grp.outputs["Mask 3"]) > 0.95, "v3 incremental append Mask 3 failed!"
        assert abs(_bake_emit_scalar(c131_obj, c131_mat, c131_grp.outputs["Values per color"]) - 0.75) < 0.05, "v3 incremental append Values per color failed!"

        # Codex #11 (P2): Removing internal Mask 0 link inside v3 Reader is detected and repaired on Shift-update
        v3_ng = c131_grp.node_tree
        v3_gout = next(n for n in v3_ng.nodes if n.type == "GROUP_OUTPUT")
        m0_in = v3_gout.inputs.get("Mask 0")
        assert m0_in is not None and m0_in.is_linked
        for lk in list(m0_in.links):
            v3_ng.links.remove(lk)
        a0_cur = float(c131_grp.inputs["Alpha 0"].default_value)
        for li in range(len(ca131.data)):
            ca131.data[li].color = (1.0, 0.0, 0.0, a0_cur)
        assert _bake_emit_scalar(c131_obj, c131_mat, c131_grp.outputs["Mask 0"]) < 0.05
        assert color_attributes.build_or_update_color_mask(bpy.context, update_existing=True)
        v3_gout_after = next(n for n in c131_grp.node_tree.nodes if n.type == "GROUP_OUTPUT")
        assert v3_gout_after.inputs["Mask 0"].is_linked, "Codex #11: Shift-update skipped repairing broken Mask 0 link!"
        assert _bake_emit_scalar(c131_obj, c131_mat, c131_grp.outputs["Mask 0"]) > 0.95, (
            "Codex #11: Mask 0 evaluation remained broken after Shift-update repair!"
        )
        assert abs(c131_grp.inputs["Value 3"].default_value - 0.75) < 1e-5, "Repair overwrote existing instance Value 3!"
        print(
            f"[PASS] Bugs #130 & #131 verified: close RGB ({m130_0:.2f}/{m130_1:.2f}), "
            f"Color picker alpha ({v131_col0_a1:.2f}/{v131_col0_a0:.2f}), "
            f"reverse ({v131_rev_a1:.2f}/{v131_rev_a0:.2f}), nested/inst2 ({v131_nested:.2f}/{v131_inst2:.2f})"
        )

        # 12. Bug #32: Opening another .blend clears stale paint preview state from previous file
        with tempfile.TemporaryDirectory() as td32:
            td32_p = Path(td32)
            # Create File B first (same obj/mat names as A, Emission wired to Surface)
            bpy.ops.wm.read_factory_settings(use_empty=True)
            bpy.ops.mesh.primitive_cube_add()
            b_obj = bpy.context.active_object
            b_obj.name = "SameCube"
            b_mat = bpy.data.materials.new("SameMat")
            b_obj.data.materials.append(b_mat)
            b_tree = ensure_material_node_tree(b_mat)
            b_out = get_node_by_type(b_tree.nodes, "OUTPUT_MATERIAL")
            b_em = b_tree.nodes.new("ShaderNodeEmission")
            b_tree.links.new(b_em.outputs["Emission"], b_out.inputs["Surface"])
            fp_b = td32_p / "file_b.blend"
            bpy.ops.wm.save_as_mainfile(filepath=str(fp_b))

            # Create File A with Principled wired, start Paint Mask preview while staying in Texture Paint
            bpy.ops.wm.read_factory_settings(use_empty=True)
            bpy.ops.mesh.primitive_cube_add()
            a_obj = bpy.context.active_object
            a_obj.name = "SameCube"
            a_mat = bpy.data.materials.new("SameMat")
            a_obj.data.materials.append(a_mat)
            ensure_material_node_tree(a_mat)
            assert paint_masks.create_painted_mask(bpy.context, mode="Painted Mask")
            assert a_obj.mode == "TEXTURE_PAINT"

            # Open File B directly without leaving Texture Paint -> add a cube to trigger depsgraph
            bpy.ops.wm.open_mainfile(filepath=str(fp_b))
            bpy.ops.mesh.primitive_cube_add()
            bpy.context.view_layer.update()
            b_out_reloaded = get_node_by_type(bpy.data.materials["SameMat"].node_tree.nodes, "OUTPUT_MATERIAL")
            assert b_out_reloaded.inputs["Surface"].links[0].from_node.type == "EMISSION", (
                f"Bug #32: File A overwrote File B surface with {b_out_reloaded.inputs['Surface'].links[0].from_node.type}!"
            )
        print("[PASS] Bug #32 verified: cross-.blend load cleared stale paint preview state")

        # 13. Edit Mode Repair Bevel (Open overshot chain, Inset bowties, Global clamp, Merge, Quad strip, Y keymap)
        from blend_painter_3d.core import bevel_repair
        from blend_painter_3d.preferences import AddonKeymaps

        assert AddonKeymaps._definitions.get("Repair Bevel (Edit Mode)") == (
            "bp.repair_bevel",
            None,
            "Mesh",
            "EMPTY",
            "WINDOW",
            "Y",
            "PRESS",
            False,
            False,
            False,
        ), f"Unexpected Repair Bevel keymap definition: {AddonKeymaps._definitions.get('Repair Bevel (Edit Mode)')}"

        # 13a. Overshot open bevel chain: untangles, fixes endpoints, supports Tension 1.0/0.0 & Slide 0.5
        m13a = bpy.data.meshes.new("RepairOpen13a")
        bm13a = bmesh.new()
        raw13a = [(-2.0, 0.0, 0.0), (0.35, 0.0, 0.0), (0.25, 0.25, 0.0), (-0.15, -0.15, 0.0), (0.0, -0.35, 0.0), (0.0, 2.0, 0.0)]
        vs13a = [bm13a.verts.new(c) for c in raw13a]
        for k in range(len(vs13a) - 1):
            bm13a.edges.new((vs13a[k], vs13a[k + 1])).select = True
        assert bevel_repair.count_2d_self_intersections([Vector(c) for c in raw13a], closed=False) > 0
        bm13a.to_mesh(m13a)
        bm13a.free()
        o13a = bpy.data.objects.new("RepairOpenObj", m13a)
        bpy.context.scene.collection.objects.link(o13a)
        for o in bpy.context.selected_objects:
            o.select_set(False)
        o13a.select_set(True)
        bpy.context.view_layer.objects.active = o13a
        bpy.ops.object.mode_set(mode="EDIT")
        bm_ed = bmesh.from_edit_mesh(m13a)
        for e in bm_ed.edges:
            e.select = True
        bmesh.update_edit_mesh(m13a)

        assert bpy.ops.bp.repair_bevel(width=1.0, tension=1.0, slide=0.0, clamp_overlap=True) == {"FINISHED"}
        bpy.ops.object.mode_set(mode="OBJECT")
        pts13a = [v.co.copy() for v in m13a.vertices]
        assert bevel_repair.count_2d_self_intersections(pts13a, closed=False) == 0
        assert (pts13a[0] - Vector((-2.0, 0.0, 0.0))).length < 1e-5
        assert (pts13a[-1] - Vector((0.0, 2.0, 0.0))).length < 1e-5

        # Circular arc check on corner tangent endpoints at tension=1.0 (use clean 5-vert 90-deg corner for exact radius test)
        bpy.ops.object.mode_set(mode="OBJECT")
        m13c = bpy.data.meshes.new("RepairCircle13c")
        bm13c = bmesh.new()
        raw13c = [(-2.0, 0.0, 0.0), (0.2, 0.0, 0.0), (0.1, 0.1, 0.0), (0.0, -0.2, 0.0), (0.0, 2.0, 0.0)]
        vs13c = [bm13c.verts.new(c) for c in raw13c]
        for k in range(len(vs13c) - 1):
            bm13c.edges.new((vs13c[k], vs13c[k + 1])).select = True
        bm13c.to_mesh(m13c)
        bm13c.free()
        o13c = bpy.data.objects.new("RepairCircleObj", m13c)
        bpy.context.scene.collection.objects.link(o13c)
        for o in bpy.context.selected_objects:
            o.select_set(False)
        o13c.select_set(True)
        bpy.context.view_layer.objects.active = o13c
        bpy.ops.object.mode_set(mode="EDIT")
        bm_ed_c = bmesh.from_edit_mesh(m13c)
        for e in bm_ed_c.edges:
            e.select = True
        bmesh.update_edit_mesh(m13c)

        assert bpy.ops.bp.repair_bevel(width=1.0, tension=1.0, slide=0.0, clamp_overlap=True) == {"FINISHED"}
        # Sync edit mesh cleanly so m13c.vertices reflects updated coordinates
        bpy.ops.object.mode_set(mode="OBJECT")
        p1_c, p2_c, p3_c = m13c.vertices[1].co, m13c.vertices[2].co, m13c.vertices[3].co
        center_c = Vector((p1_c.x, p3_c.y, 0.0))
        rad_exp = abs(p1_c.x)
        assert abs((p2_c - center_c).length - rad_exp) < rad_exp * 0.01, (
            f"Circular arc tension=1.0 deviation: r_mid={(p2_c - center_c).length:.5f}, exp={rad_exp:.5f}"
        )

        # Slide shifts midpoint toward end; tension=0.0 straight chamfer places midpoint on segment chord
        bpy.ops.object.mode_set(mode="EDIT")
        assert bpy.ops.bp.repair_bevel(width=1.0, tension=0.0, slide=0.0, clamp_overlap=True) == {"FINISHED"}
        bpy.ops.object.mode_set(mode="OBJECT")
        q1_c, q2_c, q3_c = m13c.vertices[1].co, m13c.vertices[2].co, m13c.vertices[3].co
        assert (q2_c - (q1_c + q3_c) * 0.5).length < 1e-4, "Tension=0.0 should place midpoint linearly on chamfer chord"

        bpy.ops.object.mode_set(mode="EDIT")
        assert bpy.ops.bp.repair_bevel(width=1.0, tension=0.0, slide=0.5, clamp_overlap=True) == {"FINISHED"}
        bpy.ops.object.mode_set(mode="OBJECT")
        s1_c, s2_c, s3_c = m13c.vertices[1].co, m13c.vertices[2].co, m13c.vertices[3].co
        frac_slide = (s2_c - s1_c).length / max(1e-8, (s3_c - s1_c).length)
        assert frac_slide > 0.58, f"Slide=0.5 should bias midpoint toward end (>0.58), got {frac_slide:.3f}"

        # 13b. Crossed closed Inset face (beveled cube + deep inset_region) + extreme width global clamping
        bpy.ops.mesh.primitive_cube_add(size=2.0)
        o13b = bpy.context.active_object
        bm13b = bmesh.new()
        bm13b.from_mesh(o13b.data)
        bm13b.edges.ensure_lookup_table()
        ve13b = [e for e in bm13b.edges if abs(e.verts[0].co.z - e.verts[1].co.z) > 1.0]
        bmesh.ops.bevel(bm13b, geom=ve13b, offset=0.4, segments=4, profile=0.5, affect="EDGES", clamp_overlap=False)
        bm13b.faces.ensure_lookup_table()
        top13b = max(bm13b.faces, key=lambda f: f.calc_center_median().z)
        bmesh.ops.inset_region(bm13b, faces=[top13b], thickness=0.65, depth=0.0)
        bm13b.faces.ensure_lookup_table()
        in13b = max(bm13b.faces, key=lambda f: (1 if f.calc_center_median().z > 0.99 else 0, -f.calc_center_median().xy.length))
        for elem in list(bm13b.verts) + list(bm13b.edges) + list(bm13b.faces):
            elem.select = False
        in13b.select = True
        bm13b.select_flush(True)
        in_idx13b = in13b.index
        assert bevel_repair.count_2d_self_intersections([v.co.copy() for v in in13b.verts], closed=True) == 4
        bm13b.to_mesh(o13b.data)
        bm13b.free()

        bpy.ops.object.mode_set(mode="EDIT")
        assert bpy.ops.bp.repair_bevel("INVOKE_DEFAULT") == {"FINISHED"}
        bpy.ops.object.mode_set(mode="OBJECT")
        loop13b = [o13b.data.vertices[vi].co.copy() for vi in o13b.data.polygons[in_idx13b].vertices]
        assert bevel_repair.count_2d_self_intersections(loop13b, closed=True) == 0, "Inset bowties remained crossed!"

        # Extreme width=5.0 with clamp_overlap=True must still have 0 crossings via shared-rail neighbor budget
        bpy.ops.object.mode_set(mode="EDIT")
        assert bpy.ops.bp.repair_bevel(width=5.0, tension=1.0, clamp_overlap=True) == {"FINISHED"}
        bpy.ops.object.mode_set(mode="OBJECT")
        loop13b_w5 = [o13b.data.vertices[vi].co.copy() for vi in o13b.data.polygons[in_idx13b].vertices]
        assert bevel_repair.count_2d_self_intersections(loop13b_w5, closed=True) == 0, "Global neighbor clamp failed at width=5.0!"

        # Merge corner collapses 20-vert inset bevel cleanly down to 4 corner verts (-16 verts)
        v_before_merge = len(o13b.data.vertices)
        bpy.ops.object.mode_set(mode="EDIT")
        assert bpy.ops.bp.repair_bevel(merge_corner=True) == {"FINISHED"}
        bpy.ops.object.mode_set(mode="OBJECT")
        v_after_merge = len(o13b.data.vertices)
        assert v_before_merge - v_after_merge == 16, (
            f"Merge Corner expected -16 verts (20->4 on inset face), got delta={v_before_merge - v_after_merge}"
        )

        # 13c. Quad bevel face strip + Hermite parallel fallback + Empty selection CANCELLED
        m13d = bpy.data.meshes.new("RepairQuad13d")
        bm13d = bmesh.new()
        qa = [bm13d.verts.new(c) for c in ((-2.0, 0.0, 0.0), (0.3, 0.0, 0.0), (0.15, -0.15, 0.0), (0.0, -0.3, 0.0), (0.0, 2.0, 0.0))]
        qb = [bm13d.verts.new((v.co.x, v.co.y, 1.0)) for v in qa]
        for k in range(len(qa) - 1):
            bm13d.faces.new((qa[k], qa[k + 1], qb[k + 1], qb[k])).select = True
        bm13d.select_flush(True)
        bm13d.to_mesh(m13d)
        bm13d.free()
        o13d = bpy.data.objects.new("RepairQuadObj", m13d)
        bpy.context.scene.collection.objects.link(o13d)
        for o in bpy.context.selected_objects:
            o.select_set(False)
        o13d.select_set(True)
        bpy.context.view_layer.objects.active = o13d
        bpy.ops.object.mode_set(mode="EDIT")
        # Using INVOKE_DEFAULT after merge_corner=True also verifies SKIP_SAVE prevents property bleed
        assert bpy.ops.bp.repair_bevel("INVOKE_DEFAULT", True) == {"FINISHED"}
        bpy.ops.object.mode_set(mode="OBJECT")
        assert len(m13d.vertices) == 10, "SKIP_SAVE leak caused merge_corner=True to bleed into next Repair Bevel call!"
        assert bevel_repair.count_2d_self_intersections([m13d.vertices[k].co.copy() for k in range(0, 10, 2)], closed=False) == 0
        assert bevel_repair.count_2d_self_intersections([m13d.vertices[k].co.copy() for k in range(1, 10, 2)], closed=False) == 0

        # Empty selection in Edit Mode -> CANCELLED; parallel Hermite chain -> FINISHED with zero NaN
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="DESELECT")
        assert bpy.ops.bp.repair_bevel() == {"CANCELLED"}
        bpy.ops.object.mode_set(mode="OBJECT")

        m13e = bpy.data.meshes.new("RepairParallel13e")
        bm13e = bmesh.new()
        vp = [bm13e.verts.new(c) for c in ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.0, 0.5, 0.0), (3.0, 0.0, 0.0), (4.0, 0.0, 0.0))]
        for k in range(len(vp) - 1):
            bm13e.edges.new((vp[k], vp[k + 1])).select = True
        bm13e.to_mesh(m13e)
        bm13e.free()
        o13e = bpy.data.objects.new("RepairParallelObj", m13e)
        bpy.context.scene.collection.objects.link(o13e)
        for o in bpy.context.selected_objects:
            o.select_set(False)
        o13e.select_set(True)
        bpy.context.view_layer.objects.active = o13e
        bpy.ops.object.mode_set(mode="EDIT")
        assert bpy.ops.bp.repair_bevel() == {"FINISHED"}
        bpy.ops.object.mode_set(mode="OBJECT")
        assert all(math.isfinite(coord) for v in m13e.vertices for coord in v.co)

        # Bug #139: Merge Corner must weld strictly per corner span, never across separate nearby corners/islands
        m13f = bpy.data.meshes.new("RepairMultiSpan13f")
        bm13f = bmesh.new()
        pts_a = ((-1.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0))
        pts_b = ((1.0, 5e-5, 0.0), (0.0, 5e-5, 0.0), (0.0, 5e-5, 0.0), (0.0, 5e-5, 0.0), (0.0, -1.0, 0.0))
        va = [bm13f.verts.new(c) for c in pts_a]
        vb = [bm13f.verts.new(c) for c in pts_b]
        for k in range(4):
            bm13f.edges.new((va[k], va[k + 1])).select = True
            bm13f.edges.new((vb[k], vb[k + 1])).select = True
        bm13f.to_mesh(m13f)
        bm13f.free()
        o13f = bpy.data.objects.new("RepairMultiSpanObj", m13f)
        bpy.context.scene.collection.objects.link(o13f)
        for o in bpy.context.selected_objects:
            o.select_set(False)
        o13f.select_set(True)
        bpy.context.view_layer.objects.active = o13f
        bpy.ops.object.mode_set(mode="EDIT")
        assert bpy.ops.bp.repair_bevel(merge_corner=True) == {"FINISHED"}
        bpy.ops.object.mode_set(mode="OBJECT")
        assert len(m13f.vertices) == 6, (
            f"Bug #139: Expected 6 verts (each 3-vert corner merges independently; -4), got {len(m13f.vertices)}"
        )
        print("[PASS] Edit Mode Repair Bevel verified: Open/Closed bowties, Global clamp, Merge Corner (#139), Quad strip & Y keymap")

    finally:
        blend_painter_3d.unregister()
        for h_name in ("depsgraph_update_pre", "frame_change_post", "render_pre", "save_pre", "load_post"):
            assert color_attributes.sync_color_mask_alphas not in getattr(bpy.app.handlers, h_name), (
                f"Handler sync_color_mask_alphas leaked in bpy.app.handlers.{h_name}!"
            )

    print("[PASS] Phase 4 all checks succeeded!")


if __name__ == "__main__":
    run_tests()
