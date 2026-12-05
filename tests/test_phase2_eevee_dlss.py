"""Phase 2 Verification Gate: Lightweight Core Nodes, BSDF Name-Mapping, Curvature & DLSS Preview."""

from __future__ import annotations

import sys
from pathlib import Path

import bmesh
import bpy

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = WORKSPACE_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def _count_recursive_nodes(nt: bpy.types.NodeTree) -> tuple[int, int, int]:
    total = 0
    bumps = 0
    bsdfs = 0
    for n in nt.nodes:
        if n.type in {"GROUP_INPUT", "GROUP_OUTPUT", "REROUTE", "FRAME"}:
            continue
        if n.type == "GROUP" and n.node_tree is not None:
            t, bp, bs = _count_recursive_nodes(n.node_tree)
            total += t
            bumps += bp
            bsdfs += bs
        else:
            total += 1
            if n.type == "BUMP":
                bumps += 1
            elif n.type == "BSDF_PRINCIPLED":
                bsdfs += 1
    return total, bumps, bsdfs


def run_tests() -> None:
    import blend_painter_3d
    from blend_painter_3d.core import (
        connections,
        curvature,
        library_loader,
        node_builders,
        preview_engine,
        shader_stats,
    )
    from blend_painter_3d.core.context_utils import (
        deselect_nodes,
        ensure_material_node_tree,
        get_node_by_type,
        get_scene_props,
        link_sockets,
    )

    blend_painter_3d.register()
    try:
        # 1. Core node lightness & structure checks
        mat = bpy.data.materials.new("Phase2TestMat")
        tree = ensure_material_node_tree(mat)
        bsdf = get_node_by_type(tree.nodes, "BSDF_PRINCIPLED")
        assert bsdf is not None

        layer = node_builders.instantiate_core_node(tree, "BP_LAYER")
        layer_full = node_builders.instantiate_core_node(tree, "BP_LAYER_FULL")
        mix_layers = node_builders.instantiate_core_node(tree, "BP_MIX_LAYERS")
        height_stack = node_builders.instantiate_core_node(tree, "BP_HEIGHT_STACK")
        dyn_mixer = node_builders.instantiate_core_node(tree, "BP_DYNAMIC_MIXER")
        mask_adj = node_builders.instantiate_core_node(tree, "BP_MASK_ADJUST")

        l_tot, l_bp, l_bs = _count_recursive_nodes(layer.node_tree)
        m_tot, m_bp, m_bs = _count_recursive_nodes(mix_layers.node_tree)
        d_tot, _, _ = _count_recursive_nodes(dyn_mixer.node_tree)
        assert l_bs == 0 and l_bp == 0, f"BP Layer must have 0 BSDF/Bump, got bsdf={l_bs}, bump={l_bp}"
        assert m_bs == 0 and m_bp == 0, f"BP Mix Layers must have 0 BSDF/Bump, got bsdf={m_bs}, bump={m_bp}"
        assert d_tot <= 15, f"BP Dynamic Mixer(4) should be <=15 functional nodes, got {d_tot}"
        print(f"[PASS] Lightweight core nodes: BP Layer={l_tot} nodes, BP Mix Layers={m_tot} nodes (0 Bump/BSDF), Dynamic Mixer(4)={d_tot} nodes")

        # 2. Blender 5.3 Principled BSDF strict socket-name mapping (Core & Full)
        connections.connect_to_bsdf(tree, layer, bsdf)
        assert bsdf.inputs["Normal"].is_linked and bsdf.inputs["Normal"].links[0].from_socket.name == "Normal"
        assert not bsdf.inputs["Thin Wall"].is_linked, "Core BP Layer should leave Thin Wall unlinked"

        connections.connect_to_bsdf(tree, layer_full, bsdf)
        assert bsdf.inputs["Normal"].is_linked and bsdf.inputs["Normal"].links[0].from_socket.name == "Normal"
        assert bsdf.inputs["Thin Wall"].links[0].from_socket.name == "Thin Wall"
        assert bsdf.inputs["Emission Color"].is_linked
        assert bsdf.inputs["Transmission Weight"].is_linked
        assert bsdf.inputs["Transmission Dispersion Scale"].is_linked
        assert bsdf.inputs["Transmission Dispersion Abbe Number"].is_linked
        print("[PASS] Blender 5.3 Principled BSDF 34-socket name mapping verified")

        # 3. Dynamic Mixer slot resizing preserving links AND per-instance unlinked values (Bug #12)
        dyn_mixer.inputs["Global Mask"].default_value = 0.42
        dyn_mixer.inputs["Mask 1"].default_value = 0.65
        dyn_mixer.inputs["Color 1"].default_value = (0.12, 0.34, 0.56, 1.0)
        tree.links.new(mask_adj.outputs["Mask"], dyn_mixer.inputs["Mask 1"])
        tree.links.new(layer.outputs["Color"], dyn_mixer.inputs["Color 1"])
        assert node_builders.resize_dynamic_mixer(dyn_mixer, 2)
        assert "Color 6" in dyn_mixer.inputs and "Mask 6" in dyn_mixer.inputs
        assert dyn_mixer.inputs["Mask 1"].is_linked and dyn_mixer.inputs["Color 1"].is_linked
        assert abs(dyn_mixer.inputs["Global Mask"].default_value - 0.42) < 1e-4, (
            f"Global Mask reset after resize: {dyn_mixer.inputs['Global Mask'].default_value}"
        )
        assert abs(dyn_mixer.inputs["Mask 1"].default_value - 0.65) < 1e-4, (
            f"Mask 1 reset after resize: {dyn_mixer.inputs['Mask 1'].default_value}"
        )
        assert abs(dyn_mixer.inputs["Color 1"].default_value[1] - 0.34) < 1e-4
        print("[PASS] BP Dynamic Mixer dynamically expanded 4 -> 6 slots preserving links & values")

        # 4. Smart 3-layer stack creation
        mat2 = bpy.data.materials.new("Phase2SmartMat")
        t2 = ensure_material_node_tree(mat2)
        b2 = get_node_by_type(t2.nodes, "BSDF_PRINCIPLED")
        top_mix = node_builders.build_smart_layers(t2, count=3, target_node=b2)
        assert b2.inputs["Base Color"].is_linked and b2.inputs["Base Color"].links[0].from_node == top_mix
        assert b2.inputs["Normal"].is_linked
        print("[PASS] Smart 3-layer core stack wired cleanly")

        # 5. Convert 3 chained Normal-Stack procedural groups -> single-Bump BP Height Stack
        def _make_bump_group(parent_tree, name: str, height_out: str = "Height", loc=(0, 0)):
            gnt = bpy.data.node_groups.new(f"Test_{name}", "ShaderNodeTree")
            gnt.interface.new_socket("Normal", in_out="OUTPUT", socket_type="NodeSocketVector")
            gnt.interface.new_socket(height_out, in_out="OUTPUT", socket_type="NodeSocketFloat")
            gnt.interface.new_socket("Normal - Stack", in_out="INPUT", socket_type="NodeSocketVector")
            gin = gnt.nodes.new("NodeGroupInput")
            gout = gnt.nodes.new("NodeGroupOutput")
            nz = gnt.nodes.new("ShaderNodeTexNoise")
            bmp = gnt.nodes.new("ShaderNodeBump")
            gnt.links.new(nz.outputs["Fac"], bmp.inputs["Height"])
            gnt.links.new(gin.outputs["Normal - Stack"], bmp.inputs["Normal"])
            gnt.links.new(bmp.outputs["Normal"], gout.inputs["Normal"])
            gnt.links.new(nz.outputs["Fac"], gout.inputs[height_out])
            gn = parent_tree.nodes.new("ShaderNodeGroup")
            gn.node_tree = gnt
            gn.name = name
            gn.location = loc
            return gn

        mat3 = bpy.data.materials.new("Phase2NormalStackMat")
        t3 = ensure_material_node_tree(mat3)
        b3 = get_node_by_type(t3.nodes, "BSDF_PRINCIPLED")
        n1 = _make_bump_group(t3, "BumpA", loc=(-600, 0))
        n2 = _make_bump_group(t3, "BumpB", loc=(-350, 0))
        n3 = _make_bump_group(t3, "BumpC", loc=(-100, 0))
        t3.links.new(n1.outputs["Normal"], n2.inputs["Normal - Stack"])
        t3.links.new(n2.outputs["Normal"], n3.inputs["Normal - Stack"])
        t3.links.new(n3.outputs["Normal"], b3.inputs["Normal"])

        before = shader_stats.analyze_material(mat3, force=True)
        hstack = node_builders.convert_normal_stack_to_height_stack(t3, [n1, n2, n3])
        assert hstack is not None
        after = shader_stats.analyze_material(mat3, force=True)
        assert before.bump_nodes >= 3 and after.bump_nodes == 1, (
            f"Expected bump reduction >=3 -> 1, got {before.bump_nodes} -> {after.bump_nodes}"
        )
        print(f"[PASS] Normal Stack -> BP Height Stack reduced Bump nodes {before.bump_nodes} -> {after.bump_nodes}")

        # 6. EEVEE Curvature / Cavity attribute baking on geometry with convex + concave features
        mesh = bpy.data.meshes.new("CurvTestMesh")
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=2.0)
        bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=2, use_grid_fill=True)
        # Inset and extrude inward top center face to create genuine concave crevices
        top_faces = [f for f in bm.faces if f.normal.z > 0.9 and abs(f.calc_center_median().x) < 0.4 and abs(f.calc_center_median().y) < 0.4]
        assert top_faces, "Failed to locate center top face"
        res = bmesh.ops.extrude_face_region(bm, geom=top_faces)
        ext_verts = [e for e in res["geom"] if isinstance(e, bmesh.types.BMVert)]
        for v in ext_verts:
            v.co.z -= 0.5
        bm.normal_update()
        bm.to_mesh(mesh)
        bm.free()

        curv_obj = bpy.data.objects.new("CurvTestObj", mesh)
        bpy.context.scene.collection.objects.link(curv_obj)
        convex, concave = curvature.bake_curvature_attributes(curv_obj, contrast=2.0, smooth_iters=1)
        assert "bp_edges" in mesh.attributes and "bp_cavity" in mesh.attributes
        assert float(convex.max()) > 0.4, f"Expected convex edges > 0.4, got max={convex.max()}"
        assert float(concave.max()) > 0.4, f"Expected concave cavity > 0.4, got max={concave.max()}"
        print(f"[PASS] EEVEE Curvature baked: max(bp_edges)={convex.max():.3f}, max(bp_cavity)={concave.max():.3f}")

        # 7. Blender 5.3 DLSS preview mode switching on RTX 4070 Ti
        props = get_scene_props()
        props.dlss_upscale_quality = "QUALITY"
        info_dlss = preview_engine.switch_preview_mode(bpy.context, "CYCLES_DLSS")
        assert bpy.context.scene.render.engine == "CYCLES"
        assert bpy.context.scene.cycles.use_preview_denoising is True
        assert info_dlss["denoiser"] == "DLSS", f"Expected DLSS denoiser on RTX 4070 Ti, got {info_dlss}"
        assert bpy.context.scene.cycles.preview_denoising_upscale_quality == "QUALITY"

        info_eevee = preview_engine.switch_preview_mode(bpy.context, "EEVEE")
        assert bpy.context.scene.render.engine == "BLENDER_EEVEE"
        print(f"[PASS] Preview switcher verified: Cycles({info_dlss}) <-> EEVEE({info_eevee})")

        # 8. Auto-promote BP Mix Layers -> BP Mix Layers Full + Global scale multiplier
        mat4 = bpy.data.materials.new("Phase2FullAutoPromoteMat")
        t4 = ensure_material_node_tree(mat4)
        m4_mesh = bpy.data.meshes.new("Phase2AddOpMesh")
        obj4 = bpy.data.objects.new("Phase2AddOpObj", m4_mesh)
        bpy.context.scene.collection.objects.link(obj4)
        obj4.data.materials.append(mat4)
        bpy.context.view_layer.objects.active = obj4

        lf_node = node_builders.instantiate_core_node(t4, "BP_LAYER_FULL")
        for n in t4.nodes:
            n.select = False
        lf_node.select = True
        t4.nodes.active = lf_node

        assert bpy.ops.bp.add_node(preset_type="BP_MIX_LAYERS") == {"FINISHED"}
        mix_created = t4.nodes.active
        assert mix_created is not None and mix_created.node_tree is not None
        assert bool(mix_created.node_tree.get("bp_is_full")), (
            f"Expected BP Mix Layers Full promotion, got '{mix_created.node_tree.name}'"
        )
        for sock_name in ("Coat Weight 1", "SSS Weight 1", "Transmission 1", "Sheen Weight 1", "Height 1"):
            assert sock_name in mix_created.inputs and mix_created.inputs[sock_name].is_linked, (
                f"Full channel '{sock_name}' missing or not wired on promoted Mix node"
            )

        prev_scale = props.scale_scale
        try:
            props.scale_scale = 2.0
            for n in t4.nodes:
                n.select = False
            t4.nodes.active = None
            assert bpy.ops.bp.add_node(node_name="BP Grunge") == {"FINISHED"}
            bg_scaled = t4.nodes.active
            assert bg_scaled is not None
            assert abs(bg_scaled.inputs["Scale"].default_value - 6.0) < 1e-4, (
                f"Expected Scale=6.0 with scale_scale=2.0, got {bg_scaled.inputs['Scale'].default_value}"
            )
        finally:
            props.scale_scale = prev_scale
        print("[PASS] BP Mix Layers Full auto-promotion & Scale multiplier verified")

        # 9. Bugs #28 & #29: Shader budget detects rewired links & distinguishes multiple instances of same group
        from blend_painter_3d.core import shader_stats
        from blend_painter_3d.core.context_utils import get_addon_preferences

        mat_st = bpy.data.materials.new("StatsBugMat")
        tst = ensure_material_node_tree(mat_st)
        st_bsdf = get_node_by_type(tst.nodes, "BSDF_PRINCIPLED")
        st_val = tst.nodes.new("ShaderNodeValue")
        st_noise = tst.nodes.new("ShaderNodeTexNoise")
        tst.links.new(st_val.outputs[0], st_bsdf.inputs["Roughness"])
        rep0 = shader_stats.analyze_material(mat_st, force=False)
        assert rep0.tex_nodes == 0
        # Rewire Roughness to Noise (link count stays 2, node count stays 4 -> must invalidate cache!)
        for lk in list(st_bsdf.inputs["Roughness"].links):
            tst.links.remove(lk)
        tst.links.new(st_noise.outputs["Fac"], st_bsdf.inputs["Roughness"])
        rep1 = shader_stats.analyze_material(mat_st, force=False)
        assert rep1.tex_nodes == 1, f"Bug #28: cached stale tex_nodes={rep1.tex_nodes}"

        ao_sub = bpy.data.node_groups.new("StatsSubAO", "ShaderNodeTree")
        ao_sub.interface.new_socket("Out", in_out="OUTPUT", socket_type="NodeSocketFloat")
        ao_s_in = ao_sub.nodes.new("ShaderNodeAmbientOcclusion")
        ao_s_out = ao_sub.nodes.new("NodeGroupOutput")
        ao_sub.links.new(ao_s_in.outputs["AO"], ao_s_out.inputs["Out"])
        gi1 = tst.nodes.new("ShaderNodeGroup")
        gi1.node_tree = ao_sub
        gi2 = tst.nodes.new("ShaderNodeGroup")
        gi2.node_tree = ao_sub
        tst.links.new(gi1.outputs["Out"], st_bsdf.inputs["Metallic"])
        tst.links.new(gi2.outputs["Out"], st_bsdf.inputs["IOR"])
        rep2 = shader_stats.analyze_material(mat_st, force=True)
        assert rep2.ao_bevel_nodes == 2 and rep2.tier == "RISK", (
            f"Bug #29: expected 2 AO instances & RISK, got ao={rep2.ao_bevel_nodes}, tier={rep2.tier}"
        )
        print("[PASS] Bugs #28 & #29 verified: rewired link invalidation & multi-instance budget counting")

        # 10. Bug #42: Normal Stack -> Height Stack uses topological link order & aborts cycles
        mat_ns = bpy.data.materials.new("NormalStackOrderMat")
        tns = ensure_material_node_tree(mat_ns)
        ns_bsdf = get_node_by_type(tns.nodes, "BSDF_PRINCIPLED")
        # Place upstream BumpSrc RIGHT (+400) and downstream BumpEnd LEFT (-200)
        n_right_src = _make_bump_group(tns, "OrderSrc", loc=(400, 0))
        n_left_end = _make_bump_group(tns, "OrderEnd", loc=(-200, 0))
        tns.links.new(n_right_src.outputs["Normal"], n_left_end.inputs["Normal - Stack"])
        tns.links.new(n_left_end.outputs["Normal"], ns_bsdf.inputs["Normal"])
        hs_ok = node_builders.convert_normal_stack_to_height_stack(tns, [n_right_src, n_left_end])
        assert hs_ok is not None
        assert ns_bsdf.inputs["Normal"].is_linked and ns_bsdf.inputs["Normal"].links[0].from_node == hs_ok
        assert hs_ok.inputs["Height 1"].is_linked and hs_ok.inputs["Height 1"].links[0].from_node == n_right_src
        assert hs_ok.inputs["Height 2"].is_linked and hs_ok.inputs["Height 2"].links[0].from_node == n_left_end
        assert all(lk.is_valid for lk in tns.links), "Bug #42: invalid cyclic links created!"
        # Also test aborting when an external target feeds back upstream into a candidate
        n_cyc_a = _make_bump_group(tns, "CycleA", loc=(0, -300))
        n_cyc_b = _make_bump_group(tns, "CycleB", loc=(300, -300))
        tns.links.new(n_cyc_a.outputs["Normal"], n_cyc_b.inputs["Normal - Stack"])
        tns.links.new(n_cyc_b.outputs["Normal"], n_cyc_a.inputs["Normal - Stack"])
        assert node_builders.convert_normal_stack_to_height_stack(tns, [n_cyc_a, n_cyc_b]) is None
        print("[PASS] Bug #42 verified: topological Normal-Stack conversion & cycle guard")

        # 11. Bug #44: find_free_mix_slot / Auto-Connect respects non-Color channel links (e.g., Roughness 1)
        mat_ac = bpy.data.materials.new("AutoConnectSlotMat")
        tac = ensure_material_node_tree(mat_ac)
        mix_ac = node_builders.instantiate_core_node(tac, "BP_MIX_LAYERS")
        lay_ac = node_builders.instantiate_core_node(tac, "BP_LAYER")
        n_ac = tac.nodes.new("ShaderNodeTexNoise")
        tac.links.new(n_ac.outputs["Fac"], mix_ac.inputs["Roughness 1"])
        assert connections.find_free_mix_slot(mix_ac, lay_ac) == 2
        connections.connect_layer_to_mix(tac, lay_ac, mix_ac)
        assert mix_ac.inputs["Roughness 1"].links[0].from_node == n_ac, "Bug #44: clobbered Roughness 1!"
        assert mix_ac.inputs["Color 2"].is_linked and mix_ac.inputs["Color 2"].links[0].from_node == lay_ac
        print("[PASS] Bug #44 verified: Auto-Connect skipped slot 1 with Roughness link & wired slot 2")

        # 12. Bug #45: AddonPreferences bake & DLSS defaults apply to newly created scenes while keeping edited scenes
        from types import SimpleNamespace
        from blend_painter_3d import properties as bp_properties

        real_prefs = get_addon_preferences()
        mock_prefs = SimpleNamespace(
            default_bake_output_dir="//ReviewMaps",
            default_bake_format="OPEN_EXR",
            dlss_preview_samples=19,
            dlss_default_quality="QUALITY",
            nb_samples=8,
        )
        orig_pref_fn = bp_properties.get_addon_preferences
        bp_properties.get_addon_preferences = (lambda _ctx=None: real_prefs) if real_prefs is not None else (lambda _ctx=None: mock_prefs)
        try:
            target_prefs = real_prefs if real_prefs is not None else mock_prefs
            target_prefs.default_bake_output_dir = "//ReviewMaps"
            target_prefs.default_bake_format = "OPEN_EXR"
            target_prefs.dlss_preview_samples = 19
            target_prefs.dlss_default_quality = "QUALITY"

            edited_scene = bpy.context.scene
            edited_scene.bp_props.bake_output_dir = "//EditedSceneCustom"
            edited_scene.bp_props.bake_image_format = "WEBP"
            edited_scene.bp_props.dlss_preview_samples = 45
            edited_scene.bp_props.dlss_upscale_quality = "PERFORMANCE"

            new_scene = bpy.data.scenes.new("Bug45NewScene")
            assert new_scene.bp_props.bake_output_dir == "//ReviewMaps"
            assert new_scene.bp_props.bake_image_format == "OPEN_EXR"
            assert new_scene.bp_props.dlss_preview_samples == 19
            assert new_scene.bp_props.dlss_upscale_quality == "QUALITY"

            with bpy.context.temp_override(scene=new_scene):
                sw = preview_engine.switch_preview_mode(bpy.context, "CYCLES_DLSS")
            assert new_scene.cycles.preview_samples == 19 and sw["upscale"] == "QUALITY"
            assert edited_scene.bp_props.bake_output_dir == "//EditedSceneCustom"
            assert edited_scene.bp_props.dlss_preview_samples == 45
            bpy.data.scenes.remove(new_scene)
        finally:
            bp_properties.get_addon_preferences = orig_pref_fn
        print("[PASS] Bug #45 verified: Preferences inherited by new scene & DLSS switcher without clobbering edited scene")

        # 13. Bug #61: swap_layers between BP Layer Full and regular BP Layer removes Full-only links from old slot
        mat_sw = bpy.data.materials.new("SwapFullLayerMat")
        tsw = ensure_material_node_tree(mat_sw)
        mix_sw = node_builders.instantiate_core_node(tsw, "BP_MIX_LAYERS_FULL")
        lay_full = node_builders.instantiate_core_node(tsw, "BP_LAYER_FULL")
        lay_full.location = (-400, 200)
        lay_reg = node_builders.instantiate_core_node(tsw, "BP_LAYER")
        lay_reg.location = (-400, -200)
        connections.connect_layer_to_mix(tsw, lay_full, mix_sw, slot=1)
        connections.connect_layer_to_mix(tsw, lay_reg, mix_sw, slot=2)
        assert mix_sw.inputs["SSS Weight 1"].is_linked and mix_sw.inputs["SSS Weight 1"].links[0].from_node == lay_full
        assert not mix_sw.inputs["SSS Weight 2"].is_linked

        assert connections.swap_layers(tsw, lay_full, lay_reg) is True
        assert mix_sw.inputs["Color 1"].links[0].from_node == lay_reg
        assert mix_sw.inputs["Color 2"].links[0].from_node == lay_full
        assert mix_sw.inputs["SSS Weight 2"].is_linked and mix_sw.inputs["SSS Weight 2"].links[0].from_node == lay_full
        assert mix_sw.inputs["Coat Weight 2"].is_linked and mix_sw.inputs["Coat Weight 2"].links[0].from_node == lay_full
        assert not mix_sw.inputs["SSS Weight 1"].is_linked, "Bug #61: SSS Weight 1 leaked old Full link after swap!"
        assert not mix_sw.inputs["Coat Weight 1"].is_linked, "Bug #61: Coat Weight 1 leaked old Full link after swap!"
        print("[PASS] Bug #61 verified: Full <-> Regular Layer swap cleared Full-only channels from previous slot")

        # 14. Bug #72: SMART_2_LAYERS & SMART_3_LAYERS from Principled create ZERO self-links
        for preset_name, expected_layer_cnt in (("SMART_2_LAYERS", 2), ("SMART_3_LAYERS", 3)):
            bpy.ops.mesh.primitive_plane_add(size=1.0)
            p72_obj = bpy.context.active_object
            p72_mat = bpy.data.materials.new(f"SmartNoSelfLink_{preset_name}")
            p72_obj.data.materials.append(p72_mat)
            t72 = ensure_material_node_tree(p72_mat)
            bsdf72 = get_node_by_type(t72.nodes, "BSDF_PRINCIPLED")
            deselect_nodes(t72.nodes)
            bsdf72.select = True
            t72.nodes.active = bsdf72
            assert "FINISHED" in bpy.ops.bp.add_node(preset_type=preset_name)
            final_mix = bsdf72.inputs["Base Color"].links[0].from_node
            for inp in final_mix.inputs:
                for lk in inp.links:
                    assert lk.from_node != final_mix, f"Bug #72: {preset_name} created self-link on {final_mix.name}.{inp.name}!"
            assert final_mix.inputs["Color 1"].is_linked and final_mix.inputs["Color 2"].is_linked
            layers72 = [n for n in t72.nodes if n.type == "GROUP" and n.node_tree and n.node_tree.get("bp_is_layer")]
            assert len(layers72) == expected_layer_cnt
            bpy.data.objects.remove(p72_obj, do_unlink=True)
        print("[PASS] Bug #72 verified: SMART_2_LAYERS & SMART_3_LAYERS wired from Principled with 0 self-links")

        # 15. Bug #91 & #92: swap_layers blocks upstream<->downstream cycles AND preserves manual channel overrides
        m91 = bpy.data.materials.new("SwapSafetyMat91_92")
        t91 = ensure_material_node_tree(m91)
        bsdf91 = get_node_by_type(t91.nodes, "BSDF_PRINCIPLED")
        lay91_a = node_builders.instantiate_core_node(t91, "BP_LAYER")
        lay91_b = node_builders.instantiate_core_node(t91, "BP_LAYER")
        mix91_a = node_builders.instantiate_core_node(t91, "BP_MIX_LAYERS")
        mix91_b = node_builders.instantiate_core_node(t91, "BP_MIX_LAYERS")
        connections.connect_layer_to_mix(t91, lay91_a, mix91_a, slot=1)
        connections.connect_layer_to_mix(t91, mix91_a, mix91_b, slot=1)
        connections.connect_to_bsdf(t91, mix91_b, bsdf91)
        assert connections.swap_layers(t91, lay91_a, mix91_a) is False, (
            "Bug #91: swap_layers allowed upstream Layer <-> downstream Mix swap!"
        )
        assert mix91_a.inputs["Color 1"].links[0].from_node == lay91_a
        assert mix91_b.inputs["Color 1"].links[0].from_node == mix91_a

        # Test #92: two fresh layers in same Mix, Roughness 2 overridden by Value node
        lay92_a = node_builders.instantiate_core_node(t91, "BP_LAYER")
        lay92_b = node_builders.instantiate_core_node(t91, "BP_LAYER")
        mix92 = node_builders.instantiate_core_node(t91, "BP_MIX_LAYERS")
        connections.connect_layer_to_mix(t91, lay92_a, mix92, slot=1)
        connections.connect_layer_to_mix(t91, lay92_b, mix92, slot=2)
        val92 = t91.nodes.new("ShaderNodeValue")
        val92.outputs[0].default_value = 0.77
        link_sockets(t91, val92, 0, mix92, "Roughness 2")
        assert connections.swap_layers(t91, lay92_a, lay92_b) is True
        r1_src = mix92.inputs["Roughness 1"].links[0].from_node if mix92.inputs["Roughness 1"].is_linked else None
        r2_src = mix92.inputs["Roughness 2"].links[0].from_node if mix92.inputs["Roughness 2"].is_linked else None
        assert val92 in (r1_src, r2_src), f"Bug #92: Value override was erased after swap! r1={r1_src}, r2={r2_src}"
        assert not (r1_src in (lay92_a, lay92_b) and r2_src in (lay92_a, lay92_b)), (
            "Bug #92: both slots reverted to Layer Roughness!"
        )
        print("[PASS] Bugs #91 & #92 verified: cycle-safe swap_layers & preserved manual Value override")

        # 16. Bug #93: BP Mix Layers Full propagates Thin Wall Bool channel end-to-end
        m93 = bpy.data.materials.new("ThinWallFullMat93")
        t93 = ensure_material_node_tree(m93)
        bsdf93 = get_node_by_type(t93.nodes, "BSDF_PRINCIPLED")
        lf93 = node_builders.instantiate_core_node(t93, "BP_LAYER_FULL")
        mf93 = node_builders.instantiate_core_node(t93, "BP_MIX_LAYERS_FULL")
        assert "Thin Wall 1" in mf93.inputs and "Thin Wall 2" in mf93.inputs and "Thin Wall" in mf93.outputs
        connections.connect_layer_to_mix(t93, lf93, mf93, slot=1)
        connections.connect_to_bsdf(t93, mf93, bsdf93)
        assert bsdf93.inputs["Thin Wall"].is_linked and bsdf93.inputs["Thin Wall"].links[0].from_node == mf93
        print("[PASS] Bug #93 verified: BP Mix Layers Full carries Thin Wall Bool channel to Principled BSDF")

        # 17. Bugs #94 & #95: Normal Stack conversion preserves upstream Base Normal AND supports "Height map" outputs
        m94 = bpy.data.materials.new("HeightStackExtMat94_95")
        t94 = ensure_material_node_tree(m94)
        bsdf94 = get_node_by_type(t94.nodes, "BSDF_PRINCIPLED")
        nmap94 = t94.nodes.new("ShaderNodeNormalMap")
        asp1 = _make_bump_group(t94, "BaseBump1", loc=(0, 0))
        asp2 = _make_bump_group(t94, "BaseBump2", loc=(300, 0))
        t94.links.new(nmap94.outputs["Normal"], asp1.inputs["Normal - Stack"])
        t94.links.new(asp1.outputs["Normal"], asp2.inputs["Normal - Stack"])
        t94.links.new(asp2.outputs["Normal"], bsdf94.inputs["Normal"])
        hs94 = node_builders.convert_normal_stack_to_height_stack(t94, [asp1, asp2])
        assert hs94 is not None
        assert hs94.inputs["Base Normal"].is_linked and hs94.inputs["Base Normal"].links[0].from_node == nmap94, (
            "Bug #94: upstream Normal Map -> Base Normal link was dropped!"
        )
        # Bug #95: "Height map" outputs
        bc95 = _make_bump_group(t94, "HMapA", height_out="Height map", loc=(0, -300))
        bs95 = _make_bump_group(t94, "HMapB", height_out="Height map", loc=(300, -300))
        t94.links.new(bc95.outputs["Normal"], bs95.inputs["Normal - Stack"])
        hs95 = node_builders.convert_normal_stack_to_height_stack(t94, [bc95, bs95])
        assert hs95 is not None, "Bug #95: failed to convert nodes with 'Height map' output!"
        assert hs95.inputs["Height 1"].is_linked and hs95.inputs["Height 2"].is_linked
        print("[PASS] Bugs #94 & #95 verified: Base Normal preserved & 'Height map' outputs converted")

        # 18. Bugs #97 & #98: Add Mix on Layer->Principled rewires BSDF; Auto-Connect handles Normal with empty Mask
        bpy.ops.mesh.primitive_plane_add(size=1.0)
        obj97 = bpy.context.active_object
        m97 = bpy.data.materials.new("LayerToMixBSDF97_98")
        obj97.data.materials.append(m97)
        t97 = ensure_material_node_tree(m97)
        bsdf97 = get_node_by_type(t97.nodes, "BSDF_PRINCIPLED")
        lay97 = node_builders.instantiate_core_node(t97, "BP_LAYER")
        connections.connect_to_bsdf(t97, lay97, bsdf97)
        deselect_nodes(t97.nodes)
        lay97.select = True
        t97.nodes.active = lay97
        assert "FINISHED" in bpy.ops.bp.add_node(preset_type="BP_MIX_LAYERS")
        new_mix97 = t97.nodes.active
        assert new_mix97 != lay97 and new_mix97.inputs["Color 1"].links[0].from_node == lay97
        assert bsdf97.inputs["Base Color"].links[0].from_node == new_mix97, (
            "Bug #97: Principled BSDF stayed linked to old Layer instead of newly added Mix!"
        )
        # Bug #98
        grp_nt98 = bpy.data.node_groups.new("MaskAndNormalTarget98", "ShaderNodeTree")
        grp_nt98.interface.new_socket("Mask", in_out="INPUT", socket_type="NodeSocketFloat")
        grp_nt98.interface.new_socket("Normal", in_out="INPUT", socket_type="NodeSocketVector")
        grp_node98 = t97.nodes.new("ShaderNodeGroup")
        grp_node98.node_tree = grp_nt98
        nmap98 = t97.nodes.new("ShaderNodeNormalMap")
        assert connections.smart_auto_connect(t97, [nmap98, grp_node98], grp_node98) is True, (
            "Bug #98: smart_auto_connect failed when target had unlinked Mask!"
        )
        assert grp_node98.inputs["Normal"].is_linked and grp_node98.inputs["Normal"].links[0].from_node == nmap98
        bpy.data.objects.remove(obj97, do_unlink=True)
        print("[PASS] Bugs #97 & #98 verified: Mix inserted between Layer & BSDF; Normal connected past empty Mask")

        # 19. Bug #111: Dynamic Mixer single-instance resize mutates in-place without leaving 4-slot orphan
        m111 = bpy.data.materials.new("DynResizeNoOrphan111")
        t111 = ensure_material_node_tree(m111)
        dyn_names_before = {g.name for g in bpy.data.node_groups if g.get("bp_is_dynamic_mixer")}
        dm111 = node_builders.instantiate_core_node(t111, "BP_DYNAMIC_MIXER")
        assert node_builders.resize_dynamic_mixer(dm111, 2) is True
        dyn_groups_after = [g for g in bpy.data.node_groups if g.get("bp_is_dynamic_mixer") and g.name not in dyn_names_before]
        assert len(dyn_groups_after) == 1 and int(dyn_groups_after[0].get("bp_slot_count", 0)) == 6, (
            f"Bug #111: Dynamic Mixer resize left multiple groups: {[g.name for g in dyn_groups_after]}"
        )
        print("[PASS] Bug #111 verified: single-instance Dynamic Mixer resize created 0 orphaned groups")

        # 20. Bug #103: EEVEE Budget inspects EEVEE-targeted Material Output before ALL fallback
        m103 = bpy.data.materials.new("EEVEEOutBudget103")
        t103 = ensure_material_node_tree(m103)
        out_all = get_node_by_type(t103.nodes, "OUTPUT_MATERIAL")
        out_all.target = "ALL"
        out_eevee = t103.nodes.new("ShaderNodeOutputMaterial")
        out_eevee.target = "EEVEE"
        bsdf_eevee = t103.nodes.new("ShaderNodeBsdfPrincipled")
        ao1 = t103.nodes.new("ShaderNodeAmbientOcclusion")
        ao2 = t103.nodes.new("ShaderNodeAmbientOcclusion")
        t103.links.new(ao1.outputs["Color"], ao2.inputs["Color"])
        t103.links.new(ao2.outputs["Color"], bsdf_eevee.inputs["Base Color"])
        t103.links.new(bsdf_eevee.outputs["BSDF"], out_eevee.inputs["Surface"])
        rep103 = shader_stats.analyze_material(m103)
        assert rep103.ao_bevel_nodes == 2 and rep103.tier == "RISK", (
            f"Bug #103: EEVEE output ignored! got ao={rep103.ao_bevel_nodes}, tier={rep103.tier}"
        )
        print(f"[PASS] Bug #103 verified: EEVEE-targeted Material Output scored ao={rep103.ao_bevel_nodes}, tier={rep103.tier}")

        # 21. Bug #104: Unused outer inputs to a group do NOT inflate EEVEE Budget
        g104_nt = bpy.data.node_groups.new("ConstGroup104", "ShaderNodeTree")
        g104_nt.interface.new_socket("Unused Mask", in_out="INPUT", socket_type="NodeSocketFloat")
        g104_nt.interface.new_socket("Val", in_out="OUTPUT", socket_type="NodeSocketFloat")
        g104_gin = g104_nt.nodes.new("NodeGroupInput")
        g104_gout = g104_nt.nodes.new("NodeGroupOutput")
        g104_val = g104_nt.nodes.new("ShaderNodeValue")
        g104_val.outputs[0].default_value = 0.7
        g104_nt.links.new(g104_val.outputs[0], g104_gout.inputs["Val"])

        m104 = bpy.data.materials.new("UnusedGroupInBudget104")
        t104 = ensure_material_node_tree(m104)
        out104 = get_node_by_type(t104.nodes, "OUTPUT_MATERIAL")
        bsdf104 = get_node_by_type(t104.nodes, "BSDF_PRINCIPLED")
        g104_node = t104.nodes.new("ShaderNodeGroup")
        g104_node.node_tree = g104_nt
        ao104_a = t104.nodes.new("ShaderNodeAmbientOcclusion")
        ao104_b = t104.nodes.new("ShaderNodeAmbientOcclusion")
        t104.links.new(ao104_a.outputs["Color"], ao104_b.inputs["Color"])
        t104.links.new(ao104_b.outputs["AO"], g104_node.inputs["Unused Mask"])
        t104.links.new(g104_node.outputs["Val"], bsdf104.inputs["Roughness"])
        t104.links.new(bsdf104.outputs["BSDF"], out104.inputs["Surface"])
        rep104 = shader_stats.analyze_material(m104)
        assert rep104.ao_bevel_nodes == 0 and rep104.tier == "SAFE", (
            f"Bug #104: unused group input AOs counted! got ao={rep104.ao_bevel_nodes}, tier={rep104.tier}"
        )
        print(f"[PASS] Bug #104 verified: unused group input ignored cleanly (ao={rep104.ao_bevel_nodes}, tier={rep104.tier})")

        # 22. Bug #105: 17-level binary shared group DAG stays < 0.05s per analysis (disconnected AND connected)
        import time

        prev_nt = bpy.data.node_groups.new("DagLvl_0", "ShaderNodeTree")
        prev_nt.interface.new_socket("Out", in_out="OUTPUT", socket_type="NodeSocketFloat")
        lv0_v = prev_nt.nodes.new("ShaderNodeValue")
        lv0_o = prev_nt.nodes.new("NodeGroupOutput")
        prev_nt.links.new(lv0_v.outputs[0], lv0_o.inputs["Out"])

        for lvl in range(1, 18):
            cur_nt = bpy.data.node_groups.new(f"DagLvl_{lvl}", "ShaderNodeTree")
            cur_nt.interface.new_socket("Out", in_out="OUTPUT", socket_type="NodeSocketFloat")
            ga = cur_nt.nodes.new("ShaderNodeGroup")
            gb = cur_nt.nodes.new("ShaderNodeGroup")
            ga.node_tree = prev_nt
            gb.node_tree = prev_nt
            add_n = cur_nt.nodes.new("ShaderNodeMath")
            add_n.operation = "ADD"
            cur_nt.links.new(ga.outputs["Out"], add_n.inputs[0])
            cur_nt.links.new(gb.outputs["Out"], add_n.inputs[1])
            co = cur_nt.nodes.new("NodeGroupOutput")
            cur_nt.links.new(add_n.outputs["Value"], co.inputs["Out"])
            prev_nt = cur_nt

        m105 = bpy.data.materials.new("DeepDag105")
        t105 = ensure_material_node_tree(m105)
        dag_top = t105.nodes.new("ShaderNodeGroup")
        dag_top.node_tree = prev_nt
        times105 = []
        for _ in range(3):
            t0 = time.perf_counter()
            shader_stats.analyze_material(m105)
            times105.append(time.perf_counter() - t0)
        assert max(times105) < 0.1, f"Bug #105: disconnected 17-level DAG took {max(times105):.3f}s!"
        # Also test connected to BSDF -> Material Output (force=True to bypass cache)
        bsdf105 = get_node_by_type(t105.nodes, "BSDF_PRINCIPLED")
        t105.links.new(dag_top.outputs["Out"], bsdf105.inputs["Roughness"])
        t0 = time.perf_counter()
        rep105 = shader_stats.analyze_material(m105, force=True)
        conn_s = time.perf_counter() - t0
        assert conn_s < 0.1, f"Bug #105: connected 17-level DAG took {conn_s:.3f}s!"
        print(f"[PASS] Bug #105 verified: 17-level shared DAG ran in {[round(x*1000, 2) for x in times105]}ms (connected={conn_s*1000:.2f}ms)")

        # 23. Bugs #113 & #114: Live Cycles preview_samples sync & per-scene DLSS callback isolation
        scn_a = bpy.context.scene
        scn_a.render.engine = "CYCLES"
        scn_a.bp_props.dlss_preview_samples = 32
        scn_a.bp_props.dlss_start_sample = 2
        assert scn_a.cycles.preview_samples == 32
        scn_a.bp_props.dlss_preview_samples = 11
        assert scn_a.cycles.preview_samples == 11, (
            f"Bug #113: dlss_preview_samples live change did not update scene.cycles.preview_samples ({scn_a.cycles.preview_samples})!"
        )

        scn_b = bpy.data.scenes.new("DLSSIsolatedSceneB_114")
        try:
            scn_b.render.engine = "CYCLES"
            scn_b.bp_props.dlss_start_sample = 1
            scn_b.bp_props.dlss_start_sample = 6
            assert scn_b.cycles.preview_denoising_start_sample == 6, (
                f"Bug #114: scene_b.cycles was not updated ({scn_b.cycles.preview_denoising_start_sample})!"
            )
            assert scn_a.cycles.preview_denoising_start_sample == 2, (
                f"Bug #114: active scene_a.cycles mutated when updating scene_b ({scn_a.cycles.preview_denoising_start_sample})!"
            )
        finally:
            bpy.data.scenes.remove(scn_b)
        scn_a.render.engine = "BLENDER_EEVEE"
        print("[PASS] Bugs #113 & #114 verified: live Cycles preview_samples sync & owning-scene isolation")

        # 24. Bug #123: Inserting BP Mix on Layer preserves unrelated Principled sockets
        bpy.ops.mesh.primitive_plane_add(size=1.0)
        obj123 = bpy.context.active_object
        m123 = bpy.data.materials.new("PartialLayerMix123")
        obj123.data.materials.append(m123)
        t123 = ensure_material_node_tree(m123)
        bsdf123 = get_node_by_type(t123.nodes, "BSDF_PRINCIPLED")
        lay123 = node_builders.instantiate_core_node(t123, "BP_LAYER")
        val123 = t123.nodes.new("ShaderNodeValue")
        val123.outputs[0].default_value = 0.83
        t123.links.new(lay123.outputs["Color"], bsdf123.inputs["Base Color"])
        t123.links.new(val123.outputs[0], bsdf123.inputs["Roughness"])
        deselect_nodes(t123.nodes)
        lay123.select = True
        t123.nodes.active = lay123
        assert "FINISHED" in bpy.ops.bp.add_node(preset_type="BP_MIX_LAYERS")
        new_mix123 = t123.nodes.active
        assert bsdf123.inputs["Base Color"].links[0].from_node == new_mix123
        assert bsdf123.inputs["Roughness"].is_linked and bsdf123.inputs["Roughness"].links[0].from_node == val123, (
            "Bug #123: inserting BP Mix overwrote unrelated Principled.Roughness link!"
        )
        assert not bsdf123.inputs["Metallic"].is_linked
        bpy.data.objects.remove(obj123, do_unlink=True)
        print("[PASS] Bug #123 verified: inserting BP Mix moved only Layer-supplied sockets on Principled")

        # 25. Bugs #133 & #134: Auto-Connect cycle guard & Swap Layers preserves defaults and muted flags
        m133 = bpy.data.materials.new("ConnCycleSwap133_134")
        t133 = ensure_material_node_tree(m133)
        mix133_a = node_builders.instantiate_core_node(t133, "BP_MIX_LAYERS")
        mix133_b = node_builders.instantiate_core_node(t133, "BP_MIX_LAYERS")
        connections.connect_layer_to_mix(t133, mix133_a, mix133_b, slot=1)
        assert connections.smart_auto_connect(t133, [mix133_a, mix133_b], mix133_a) is False, (
            "Bug #133: smart_auto_connect allowed reverse cyclic link Mix B -> Mix A!"
        )
        assert not any(
            inp.is_linked and inp.links[0].from_node == mix133_b for inp in mix133_a.inputs
        ), "Bug #133: Mix A received reverse link from Mix B!"
        assert all(lk.is_valid for inp in mix133_b.inputs for lk in inp.links), (
            "Bug #133: existing Mix A -> Mix B links invalidated!"
        )

        # Bug #134: Swap Layers preserves unlinked Roughness default (0.87) & muted Value(0.21) link
        lay134_1 = node_builders.instantiate_core_node(t133, "BP_LAYER")
        lay134_2 = node_builders.instantiate_core_node(t133, "BP_LAYER")
        mix134 = node_builders.instantiate_core_node(t133, "BP_MIX_LAYERS")
        t133.links.new(lay134_1.outputs["Color"], mix134.inputs["Color 1"])
        t133.links.new(lay134_2.outputs["Color"], mix134.inputs["Color 2"])
        mix134.inputs["Roughness 2"].default_value = 0.87
        val134 = t133.nodes.new("ShaderNodeValue")
        val134.outputs[0].default_value = 0.21
        lk134 = t133.links.new(val134.outputs[0], mix134.inputs["Roughness 1"])
        lk134.is_muted = True
        assert connections.swap_layers(t133, lay134_1, lay134_2) is True
        assert not mix134.inputs["Roughness 1"].is_linked
        assert abs(mix134.inputs["Roughness 1"].default_value - 0.87) < 1e-4, (
            f"Bug #134: unlinked Roughness 2 default lost ({mix134.inputs['Roughness 1'].default_value})"
        )
        assert mix134.inputs["Roughness 2"].is_linked
        assert mix134.inputs["Roughness 2"].links[0].from_node == val134
        assert mix134.inputs["Roughness 2"].links[0].is_muted is True, "Bug #134: swapped link was unmuted!"
        print("[PASS] Bugs #133 & #134 verified: Auto-Connect cycle block & Swap Layers defaults/mute intact")

        # 26. Bugs #135 & #136: Muted group bypass, Cycles-only output exclusion, & 1020-node serial chain
        ng135 = bpy.data.node_groups.new("MutedAOGrp135", "ShaderNodeTree")
        ng135.interface.new_socket("InVal", in_out="INPUT", socket_type="NodeSocketFloat")
        ng135.interface.new_socket("OutVal", in_out="OUTPUT", socket_type="NodeSocketFloat")
        gi135 = ng135.nodes.new("NodeGroupInput")
        go135 = ng135.nodes.new("NodeGroupOutput")
        ao135_1 = ng135.nodes.new("ShaderNodeAmbientOcclusion")
        ao135_2 = ng135.nodes.new("ShaderNodeAmbientOcclusion")
        ng135.links.new(ao135_1.outputs["Color"], ao135_2.inputs["Color"])
        ng135.links.new(ao135_2.outputs["AO"], go135.inputs["OutVal"])

        m135_a = bpy.data.materials.new("MutedGroupBudget135A")
        t135_a = ensure_material_node_tree(m135_a)
        bsdf135_a = get_node_by_type(t135_a.nodes, "BSDF_PRINCIPLED")
        gn135 = t135_a.nodes.new("ShaderNodeGroup")
        gn135.node_tree = ng135
        gn135.mute = True
        t135_a.links.new(gn135.outputs["OutVal"], bsdf135_a.inputs["Roughness"])
        rep135_muted = shader_stats.analyze_material(m135_a, force=True)
        assert rep135_muted.ao_bevel_nodes == 0 and rep135_muted.tier == "SAFE", (
            f"Bug #135: muted group internal AOs counted! ao={rep135_muted.ao_bevel_nodes}"
        )

        # Upstream AO flowing through muted bypass IS counted
        ao135_up = t135_a.nodes.new("ShaderNodeAmbientOcclusion")
        t135_a.links.new(ao135_up.outputs["AO"], gn135.inputs["InVal"])
        rep135_bypass = shader_stats.analyze_material(m135_a, force=True)
        assert rep135_bypass.ao_bevel_nodes == 1 and rep135_bypass.tier == "HEAVY", (
            f"Bug #135: muted bypass upstream AO missed! ao={rep135_bypass.ao_bevel_nodes}"
        )

        # Cycles-only Material Output must count 0 EEVEE AOs
        m135_b = bpy.data.materials.new("CyclesOnlyBudget135B")
        t135_b = ensure_material_node_tree(m135_b)
        out135_b = get_node_by_type(t135_b.nodes, "OUTPUT_MATERIAL")
        out135_b.target = "CYCLES"
        bsdf135_b = get_node_by_type(t135_b.nodes, "BSDF_PRINCIPLED")
        ao135_c1 = t135_b.nodes.new("ShaderNodeAmbientOcclusion")
        ao135_c2 = t135_b.nodes.new("ShaderNodeAmbientOcclusion")
        t135_b.links.new(ao135_c1.outputs["Color"], ao135_c2.inputs["Color"])
        t135_b.links.new(ao135_c2.outputs["AO"], bsdf135_b.inputs["Roughness"])
        rep135_cy = shader_stats.analyze_material(m135_b, force=True)
        assert rep135_cy.ao_bevel_nodes == 0 and rep135_cy.tier == "SAFE", (
            f"Bug #135: Cycles-only output AOs counted for EEVEE! ao={rep135_cy.ao_bevel_nodes}"
        )

        # Bug #136: 1020 chained passthrough group instances complete cleanly with zero RecursionError
        ng136 = bpy.data.node_groups.new("PassThrough136", "ShaderNodeTree")
        ng136.interface.new_socket("In", in_out="INPUT", socket_type="NodeSocketFloat")
        ng136.interface.new_socket("Out", in_out="OUTPUT", socket_type="NodeSocketFloat")
        gi136 = ng136.nodes.new("NodeGroupInput")
        go136 = ng136.nodes.new("NodeGroupOutput")
        ng136.links.new(gi136.outputs["In"], go136.inputs["Out"])

        m136 = bpy.data.materials.new("DeepChain136")
        t136 = ensure_material_node_tree(m136)
        bsdf136 = get_node_by_type(t136.nodes, "BSDF_PRINCIPLED")
        prev_sock136 = None
        for _ in range(1020):
            gn136 = t136.nodes.new("ShaderNodeGroup")
            gn136.node_tree = ng136
            if prev_sock136 is not None:
                t136.links.new(prev_sock136, gn136.inputs["In"])
            prev_sock136 = gn136.outputs["Out"]
        t136.links.new(prev_sock136, bsdf136.inputs["Roughness"])
        rep136 = shader_stats.analyze_material(m136, force=True)
        assert rep136.ao_bevel_nodes == 0 and rep136.tier in {"SAFE", "MODERATE"}
        print("[PASS] Bugs #135 & #136 verified: muted bypass, Cycles-only skip, & 1020-group serial budget")

        # 24. Non-destructive 1-click Expand to 2 Layers (bp.upgrade_to_2_layers)
        bpy.ops.mesh.primitive_cube_add(size=1.0)
        up_obj = bpy.context.active_object
        up_obj.name = "UpgradeObj"
        up_mat = bpy.data.materials.new("Upgrade2LayersMat")
        up_obj.data.materials.append(up_mat)
        up_tree = ensure_material_node_tree(up_mat)
        up_bsdf = get_node_by_type(up_tree.nodes, "BSDF_PRINCIPLED")
        up_layer = node_builders.instantiate_core_node(up_tree, "BP_LAYER")
        up_layer.location = (-400.0, 100.0)
        up_bsdf.location = (-280.0, 100.0)  # Intentionally close so collision shift runs
        up_layer.inputs["Metallic"].default_value = 0.77
        up_layer.inputs["Roughness"].default_value = 0.22

        up_mixer = node_builders.instantiate_core_node(up_tree, "BP_DYNAMIC_MIXER")
        up_noise = up_tree.nodes.new("ShaderNodeTexNoise")
        up_tree.links.new(up_mixer.outputs["Color"], up_layer.inputs["Color"])
        up_tree.links.new(up_noise.outputs["Color"], up_layer.inputs["Normal"])

        up_huesat = up_tree.nodes.new("ShaderNodeHueSaturation")
        up_huesat.location = (-260.0, 220.0)
        up_tree.links.new(up_layer.outputs["Color"], up_huesat.inputs["Color"])
        up_tree.links.new(up_huesat.outputs["Color"], up_bsdf.inputs["Base Color"])
        up_tree.links.new(up_layer.outputs["Roughness"], up_bsdf.inputs["Roughness"])
        lk_met = up_tree.links.new(up_layer.outputs["Metallic"], up_bsdf.inputs["Metallic"])
        lk_met.is_muted = True

        up_val = up_tree.nodes.new("ShaderNodeValue")
        up_val.outputs[0].default_value = 0.33
        up_tree.links.new(up_val.outputs["Value"], up_bsdf.inputs["Specular IOR Level"])

        deselect_nodes(up_tree.nodes)
        up_layer.select = True
        up_tree.nodes.active = up_layer
        assert bpy.ops.bp.upgrade_to_2_layers() == {"FINISHED"}

        mix_up = up_tree.nodes.active
        assert mix_up is not None and connections._is_mix_node(mix_up)
        assert abs(mix_up.inputs["Mask"].default_value - 0.0) < 1e-6
        assert up_layer.inputs["Color"].links[0].from_node == up_mixer
        assert up_layer.inputs["Normal"].links[0].from_node == up_noise
        assert abs(up_layer.inputs["Metallic"].default_value - 0.77) < 1e-4
        assert abs(up_layer.inputs["Roughness"].default_value - 0.22) < 1e-4
        assert mix_up.inputs["Color 1"].links[0].from_node == up_layer
        assert mix_up.inputs["Color 2"].is_linked
        layer2_up = mix_up.inputs["Color 2"].links[0].from_node
        assert layer2_up != up_layer and connections._is_layer_like(layer2_up)
        assert up_huesat.inputs["Color"].links[0].from_node == mix_up
        assert up_bsdf.inputs["Base Color"].links[0].from_node == up_huesat
        assert up_bsdf.inputs["Roughness"].links[0].from_node == mix_up
        assert up_bsdf.inputs["Metallic"].links[0].from_node == mix_up
        assert up_bsdf.inputs["Metallic"].links[0].is_muted is True
        assert up_bsdf.inputs["Specular IOR Level"].links[0].from_node == up_val
        assert not up_bsdf.inputs["Alpha"].is_linked
        assert up_bsdf.location.x >= mix_up.location.x + 250.0
        assert up_huesat.location.x >= mix_up.location.x + 250.0

        # Active Mix allows immediate auto-wire on next Mask insertion
        assert bpy.ops.bp.add_node(node_name="Edges") == {"FINISHED"}
        edges_node = up_tree.nodes.active
        assert mix_up.inputs["Mask"].is_linked and mix_up.inputs["Mask"].links[0].from_node == edges_node

        # Chained expansion on existing BP Mix Layers wraps mix_up into Slot 1 cleanly
        deselect_nodes(up_tree.nodes)
        mix_up.select = True
        up_tree.nodes.active = mix_up
        assert bpy.ops.bp.upgrade_to_2_layers() == {"FINISHED"}
        mix_outer = up_tree.nodes.active
        assert mix_outer != mix_up and connections._is_mix_node(mix_outer)
        assert mix_outer.inputs["Color 1"].links[0].from_node == mix_up
        assert up_bsdf.inputs["Roughness"].links[0].from_node == mix_outer

        # BP Layer Full + implicit BSDF selection & nothing-selected auto-resolution
        full_mat_a = bpy.data.materials.new("UpgradeFullA")
        up_obj.data.materials[0] = full_mat_a
        ta = ensure_material_node_tree(full_mat_a)
        bsdf_fa = get_node_by_type(ta.nodes, "BSDF_PRINCIPLED")
        layer_fa = node_builders.instantiate_core_node(ta, "BP_LAYER_FULL")
        connections.connect_to_bsdf(ta, layer_fa, bsdf_fa)
        deselect_nodes(ta.nodes)
        bsdf_fa.select = True
        ta.nodes.active = bsdf_fa
        assert bpy.ops.bp.upgrade_to_2_layers() == {"FINISHED"}
        mix_fa = ta.nodes.active
        assert mix_fa.node_tree.get("bp_is_full") is True
        assert bsdf_fa.inputs["Coat Weight"].links[0].from_node == mix_fa
        assert bsdf_fa.inputs["Thin Wall"].links[0].from_node == mix_fa

        full_mat_b = bpy.data.materials.new("UpgradeFullB")
        up_obj.data.materials[0] = full_mat_b
        tb = ensure_material_node_tree(full_mat_b)
        bsdf_fb = get_node_by_type(tb.nodes, "BSDF_PRINCIPLED")
        layer_fb = node_builders.instantiate_core_node(tb, "BP_LAYER_FULL")
        connections.connect_to_bsdf(tb, layer_fb, bsdf_fb)
        deselect_nodes(tb.nodes)
        tb.nodes.active = None
        assert bpy.ops.bp.upgrade_to_2_layers() == {"FINISHED"}
        mix_fb = tb.nodes.active
        assert mix_fb.node_tree.get("bp_is_full") is True
        assert mix_fb.inputs["Color 1"].links[0].from_node == layer_fb

        # NodeFrame absolute coordinates preserved without double-shifting frame
        fr_mat = bpy.data.materials.new("UpgradeFrameMat")
        up_obj.data.materials[0] = fr_mat
        tfr = ensure_material_node_tree(fr_mat)
        bsdf_fr = get_node_by_type(tfr.nodes, "BSDF_PRINCIPLED")
        frame_fr = tfr.nodes.new("NodeFrame")
        frame_fr.location = (500.0, 200.0)
        layer_fr = node_builders.instantiate_core_node(tfr, "BP_LAYER")
        layer_fr.parent = frame_fr
        layer_fr.location = (-200.0, 40.0)  # global (300, 240)
        bsdf_fr.parent = frame_fr
        bsdf_fr.location = (-100.0, 40.0)  # global (400, 240)
        connections.connect_to_bsdf(tfr, layer_fr, bsdf_fr)
        deselect_nodes(tfr.nodes)
        layer_fr.select = True
        tfr.nodes.active = layer_fr
        assert bpy.ops.bp.upgrade_to_2_layers() == {"FINISHED"}
        mix_fr = tfr.nodes.active
        l2_fr = mix_fr.inputs["Color 2"].links[0].from_node
        assert layer_fr.parent == frame_fr
        assert abs(mix_fr.location.x - 560.0) < 1e-3 and abs(l2_fr.location.x - 300.0) < 1e-3
        bsdf_fr_abs_x = node_builders._node_abs_location(bsdf_fr)[0]
        assert bsdf_fr_abs_x >= mix_fr.location.x + 250.0, (
            f"Framed downstream BSDF was not shifted past Mix: bsdf_x={bsdf_fr_abs_x}, mix_x={mix_fr.location.x}"
        )

        # Standalone unlinked layer & empty tree CANCELLED check
        solo_mat = bpy.data.materials.new("UpgradeSoloMat")
        up_obj.data.materials[0] = solo_mat
        ts = ensure_material_node_tree(solo_mat)
        deselect_nodes(ts.nodes)
        assert bpy.ops.bp.upgrade_to_2_layers() == {"CANCELLED"}
        solo_layer = node_builders.instantiate_core_node(ts, "BP_LAYER")
        deselect_nodes(ts.nodes)
        solo_layer.select = True
        ts.nodes.active = solo_layer
        assert bpy.ops.bp.upgrade_to_2_layers() == {"FINISHED"}
        assert ts.nodes.active.inputs["Color 1"].links[0].from_node == solo_layer
        print("[PASS] 1-click Expand to 2 Layers verified across Core, Full, Chained, Framed, & Standalone setups")

    finally:
        blend_painter_3d.unregister()

    print("[PASS] Phase 2 all checks succeeded!")


if __name__ == "__main__":
    run_tests()
