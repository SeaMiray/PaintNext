"""Phase 5 Verification Gate: Fast GPU PBR Baker accuracy, state safety, 4K benchmark & cache."""

from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

import bmesh
import bpy
import numpy as np

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = WORKSPACE_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def _create_uv_sphere(name: str = "BakeSphere", radius: float = 1.0) -> bpy.types.Object:
    bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, radius=radius)
    obj = bpy.context.active_object
    obj.name = name
    return obj


def _image_pixel_mean(im: bpy.types.Image) -> np.ndarray:
    w, h = im.size[0], im.size[1]
    buf = np.empty(w * h * 4, dtype=np.float32)
    im.pixels.foreach_get(buf)
    return buf.reshape((h, w, 4)).mean(axis=(0, 1))


def _load_pixel_mean(path: Path, is_data: bool = True, crop_margin: int = 0) -> np.ndarray:
    im = bpy.data.images.load(str(path), check_existing=False)
    try:
        im.colorspace_settings.name = "Non-Color" if is_data else "sRGB"
        w, h = im.size[0], im.size[1]
        buf = np.empty(w * h * 4, dtype=np.float32)
        im.pixels.foreach_get(buf)
        arr = buf.reshape((h, w, 4))
        if crop_margin > 0 and h > 2 * crop_margin and w > 2 * crop_margin:
            arr = arr[crop_margin:-crop_margin, crop_margin:-crop_margin]
        return arr.mean(axis=(0, 1))
    finally:
        bpy.data.images.remove(im, do_unlink=True)


def run_tests() -> None:
    import blend_painter_3d
    from blend_painter_3d.core import baker, connections, library_loader, node_builders
    from blend_painter_3d.core.context_utils import ensure_material_node_tree, get_node_by_type, get_scene_props

    blend_painter_3d.register()
    try:
        # Remove default Cube so AO isn't occluded to 0.0 inside it
        if "Cube" in bpy.data.objects:
            bpy.data.objects.remove(bpy.data.objects["Cube"], do_unlink=True)

        props = get_scene_props()
        obj = _create_uv_sphere("AccObj")
        # Ground plane right under sphere creates natural 0.5..1.0 AO gradient
        bpy.ops.mesh.primitive_plane_add(size=6.0, location=(0.0, 0.0, -1.0))
        for o in bpy.context.selected_objects:
            o.select_set(False)
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        mat = bpy.data.materials.new("AccMat")
        obj.data.materials.append(mat)
        nt = ensure_material_node_tree(mat)
        bsdf = get_node_by_type(nt.nodes, "BSDF_PRINCIPLED")

        # Known constant values + subtle normal noise so OpenGL vs DirectX G-flip is measurable
        bsdf.inputs["Base Color"].default_value = (0.8, 0.2, 0.1, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.35
        bsdf.inputs["Metallic"].default_value = 0.75
        noise = nt.nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = 15.0
        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.4
        nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)

            # 1. State restoration & accuracy test (PNG)
            bpy.context.scene.render.engine = "BLENDER_EEVEE"
            bpy.context.scene.cycles.samples = 128
            bpy.context.scene.cycles.max_bounces = 12
            bpy.context.scene.view_settings.view_transform = "AgX"

            props.map_size = "256"
            props.bake_half_res_grayscale = True
            props.bake_samples_data = 2
            props.bake_samples_ao = 4
            props.bake_denoise_ao = False
            props.bake_image_format = "PNG"
            props.bake_png_compression = 90
            props.bake_output_dir = str(tmp_dir / "png_test")
            props.bake_name_template = "{obj}_{map}"
            props.bake_make_color = True
            props.bake_make_roughness = True
            props.bake_make_metallic = True
            props.bake_make_normal = True
            props.bake_normal_directx = True
            props.bake_make_ao = True
            props.bake_combine_channels = True
            props.bake_red_channel = "ao"
            props.bake_green_channel = "roughness"
            props.bake_blue_channel = "metallic"
            props.bake_auto_set = True

            assert baker.run_pbr_bake(bpy.context), f"Bake error: {props.baking_error}"

            # Verify scene state 100% restored
            assert bpy.context.scene.render.engine == "BLENDER_EEVEE"
            assert bpy.context.scene.cycles.samples == 128
            assert bpy.context.scene.cycles.max_bounces == 12
            assert bpy.context.scene.view_settings.view_transform == "AgX"
            assert not any("#bp_temp" in n.name for n in nt.nodes), "Temp node leaked after bake!"

            # Verify saved PNG accuracy
            out_png = tmp_dir / "png_test"
            rough_mean = _load_pixel_mean(out_png / "AccObj_Roughness.png", is_data=True)
            metal_mean = _load_pixel_mean(out_png / "AccObj_Metallic.png", is_data=True)
            ao_mean = _load_pixel_mean(out_png / "AccObj_AO.png", is_data=True)
            norm_gl = _load_pixel_mean(out_png / "AccObj_Normal.png", is_data=True)
            norm_dx = _load_pixel_mean(out_png / "AccObj_NDirectX.png", is_data=True)
            orm_mean = _load_pixel_mean(out_png / "AccObj_R-ao-G-roughness-B-metallic.png", is_data=True)

            assert abs(rough_mean[0] - 0.35) < 0.02, f"Roughness gamma/value mismatch: {rough_mean}"
            assert abs(metal_mean[0] - 0.75) < 0.02, f"Metallic mismatch: {metal_mean}"
            assert ao_mean[0] > 0.50 and ao_mean[0] < 0.99, f"Expected non-trivial AO gradient in [0.5, 0.99], got {ao_mean[0]}"
            assert abs(norm_dx[1] - (1.0 - norm_gl[1])) < 0.02, f"DirectX G-flip mismatch: gl={norm_gl[1]} dx={norm_dx[1]}"
            assert abs(orm_mean[0] - ao_mean[0]) < 0.03 and abs(orm_mean[1] - 0.35) < 0.03 and abs(orm_mean[2] - 0.75) < 0.03, (
                f"ORM channel packing mismatch: {orm_mean[:3]} vs AO={ao_mean[0]}"
            )
            print(f"[PASS] PNG accuracy verified: rough={rough_mean[0]:.3f}, metal={metal_mean[0]:.3f}, ORM={np.round(orm_mean[:3], 3).tolist()}")

            # 2. Verify Procedural <-> Baked Material Toggle
            assert obj.active_material.get("bp_is_baked") is True
            assert baker.toggle_baked_material(bpy.context, obj)
            assert obj.active_material == mat
            assert baker.toggle_baked_material(bpy.context, obj)
            assert obj.active_material.get("bp_is_baked") is True
            assert baker.toggle_baked_material(bpy.context, obj)
            assert obj.active_material == mat
            print("[PASS] Procedural <-> Baked material toggle verified")

            # 3. Verify _BakeStateGuard restores state even when an exception occurs!
            try:
                with baker._BakeStateGuard(bpy.context, [obj], props):
                    bpy.context.scene.cycles.samples = 999
                    raise RuntimeError("Injected test error")
            except RuntimeError:
                pass
            assert bpy.context.scene.render.engine == "BLENDER_EEVEE"
            assert bpy.context.scene.cycles.samples == 128
            assert props.is_baking is False
            print("[PASS] BakeStateGuard guaranteed restoration on exception")

            # 4. Verify WebP & EXR saving accuracy
            for fmt_name, ext in (("WEBP", "webp"), ("OPEN_EXR", "exr")):
                props.bake_image_format = fmt_name
                props.bake_output_dir = str(tmp_dir / f"fmt_{ext}")
                props.bake_auto_set = False
                props.bake_make_ao = False
                props.bake_combine_channels = False
                props.bake_normal_directx = False
                assert baker.run_pbr_bake(bpy.context), f"Bake error: {props.baking_error}"
                rm = _load_pixel_mean(tmp_dir / f"fmt_{ext}" / f"AccObj_Roughness.{ext}", is_data=True)
                assert abs(rm[0] - 0.35) < 0.03, f"{fmt_name} roughness mismatch: {rm[0]}"
            print("[PASS] WebP and OpenEXR (DWAA) baking & color accuracy verified")

            # 5. Smart Node Cache + Revert round-trip
            g1 = library_loader.append_node_group("BP Grunge", nt, location=(-500, 300))
            g1.inputs["Scale"].default_value = 7.77
            nt.links.new(g1.outputs["Result"], bsdf.inputs["Roughness"])
            nt.nodes.active = g1
            props.map_size = "256"
            assert baker.cache_selected_node(bpy.context)
            cached = nt.nodes.active
            assert cached.get("bp_is_cache") is True
            assert bsdf.inputs["Roughness"].is_linked and bsdf.inputs["Roughness"].links[0].from_node == cached

            assert baker.revert_cached_node(bpy.context)
            restored = nt.nodes.active
            assert restored.type == "GROUP" and restored.node_tree.name == "BP Grunge"
            assert abs(restored.inputs["Scale"].default_value - 7.77) < 1e-4
            assert bsdf.inputs["Roughness"].is_linked and bsdf.inputs["Roughness"].links[0].from_node == restored
            print("[PASS] Smart Node Cache -> Revert preserved node settings & links cleanly")

            # 6. Auto-optimize resolution test
            rec = baker.auto_optimize_resolution(bpy.context, obj)
            assert rec in (512, 1024, 2048, 4096)
            print(f"[PASS] Auto-optimize resolution suggested {rec}px")

            # 7. Real 4K GPU Benchmark (Complex Procedural Material: Layer + 3 Height Stack + Grunge + Edges AO)
            bench_obj = _create_uv_sphere("Bench4K", radius=1.5)
            bench_mat = bpy.data.materials.new("Bench4KMat")
            bench_obj.data.materials.append(bench_mat)
            bnt = ensure_material_node_tree(bench_mat)
            bbsdf = get_node_by_type(bnt.nodes, "BSDF_PRINCIPLED")

            blayer = node_builders.instantiate_core_node(bnt, "BP_LAYER")
            n_h1 = bnt.nodes.new("ShaderNodeTexNoise")
            n_h2 = bnt.nodes.new("ShaderNodeTexNoise")
            n_h3 = bnt.nodes.new("ShaderNodeTexVoronoi")
            hstack = node_builders.instantiate_core_node(bnt, "BP_HEIGHT_STACK")
            bnt.links.new(n_h1.outputs["Fac"], hstack.inputs["Height 1"])
            bnt.links.new(n_h2.outputs["Fac"], hstack.inputs["Height 2"])
            bnt.links.new(n_h3.outputs["Distance"], hstack.inputs["Height 3"])
            bnt.links.new(hstack.outputs["Normal"], blayer.inputs["Normal"])

            grunge = library_loader.append_node_group("BP Grunge", bnt)
            edges = library_loader.append_node_group("Edges", bnt)
            bnt.links.new(edges.outputs["Mask"], blayer.inputs["Metallic"])
            bnt.links.new(grunge.outputs["Roughness"], blayer.inputs["Roughness"])
            connections.connect_to_bsdf(bnt, blayer, bbsdf)

            for o in bpy.context.selected_objects:
                o.select_set(False)
            bench_obj.select_set(True)
            bpy.context.view_layer.objects.active = bench_obj

            props.map_size = "4096"
            props.bake_make_color = True
            props.bake_make_roughness = True
            props.bake_make_metallic = True
            props.bake_make_normal = True
            props.bake_normal_directx = True
            props.bake_make_ao = False
            props.bake_combine_channels = False
            props.bake_auto_set = False

            # Warm-up 1 pass at 64px so OptiX kernel compile doesn't skew PNG vs WebP timing
            props.map_size = "256"
            props.bake_output_dir = str(tmp_dir / "bench_warmup")
            assert baker.run_pbr_bake(bpy.context), f"Bake error: {props.baking_error}"

            # Run 4K Optimized PNG
            props.map_size = "4096"
            props.bake_half_res_grayscale = True
            props.bake_image_format = "PNG"
            props.bake_png_compression = 90
            props.bake_output_dir = str(tmp_dir / "bench_png")
            t0 = time.perf_counter()
            assert baker.run_pbr_bake(bpy.context), f"Bake error: {props.baking_error}"
            t_png = time.perf_counter() - t0
            png_mb = sum(f.stat().st_size for f in (tmp_dir / "bench_png").iterdir()) / (1024 * 1024)

            # Run 4K Optimized WebP
            props.bake_image_format = "WEBP"
            props.bake_webp_quality = 95
            props.bake_output_dir = str(tmp_dir / "bench_webp")
            t0 = time.perf_counter()
            assert baker.run_pbr_bake(bpy.context), f"Bake error: {props.baking_error}"
            t_webp = time.perf_counter() - t0
            webp_mb = sum(f.stat().st_size for f in (tmp_dir / "bench_webp").iterdir()) / (1024 * 1024)

            print(
                f"[BENCHMARK 4K Full PBR (5 maps: Color, Rough, Metal, OpenGL+DX Normal)] "
                f"PNG={t_png:.2f}s ({png_mb:.2f} MB) | WebP={t_webp:.2f}s ({webp_mb:.2f} MB)"
            )
            assert webp_mb < png_mb, "Expected WebP total size smaller than PNG"

            # Helper to select a single active object cleanly
            def _select_only(target_objs, active):
                for o in bpy.context.selected_objects:
                    o.select_set(False)
                for o in target_objs:
                    o.select_set(True)
                bpy.context.view_layer.objects.active = active

            def _reset_bake_flags(res: str = "256"):
                props.map_size = res
                props.bake_half_res_grayscale = False
                props.bake_samples_data = 2
                props.bake_samples_ao = 4
                props.bake_denoise_ao = False
                props.bake_image_format = "PNG"
                props.bake_png_compression = 90
                props.bake_normal_16bit = False
                props.bake_make_color = False
                props.bake_make_roughness = False
                props.bake_make_metallic = False
                props.bake_make_normal = False
                props.bake_normal_directx = False
                props.bake_make_ao = False
                props.bake_make_alpha = False
                props.bake_make_height = False
                props.bake_make_emission = False
                props.bake_combine_channels = False
                props.bake_red_channel = "ao"
                props.bake_green_channel = "roughness"
                props.bake_blue_channel = "metallic"
                props.bake_auto_set = False
                props.bake_precache_ao_bevel = True
                props.bake_make_selected_to_active = False
                props.bake_in_image = None
                props.udim_baking = False
                props.udim_count = 1
                props.bake_name_template = "{obj}_{map}"

            # 8. Bug #01: Auto-assigned baked material image pixels must not reset to 0.000
            _reset_bake_flags("256")
            bpy.ops.mesh.primitive_plane_add(size=2.0, location=(0.0, 10.0, 0.0))
            obj01 = bpy.context.active_object
            obj01.name = "Obj01"
            mat01 = bpy.data.materials.new("Mat01")
            obj01.data.materials.append(mat01)
            nt01 = ensure_material_node_tree(mat01)
            bsdf01 = get_node_by_type(nt01.nodes, "BSDF_PRINCIPLED")
            bsdf01.inputs["Roughness"].default_value = 0.71
            _select_only([obj01], obj01)
            props.bake_make_roughness = True
            props.bake_auto_set = True
            props.bake_output_dir = str(tmp_dir / "bug01")
            assert baker.run_pbr_bake(bpy.context), f"Bake error: {props.baking_error}"
            disk01 = _load_pixel_mean(tmp_dir / "bug01" / "Obj01_Roughness.png", is_data=True)[0]
            baked_bsdf01 = get_node_by_type(obj01.active_material.node_tree.nodes, "BSDF_PRINCIPLED")
            live_tex01 = baked_bsdf01.inputs["Roughness"].links[0].from_node.image
            live01 = _image_pixel_mean(live_tex01)[0]
            assert abs(disk01 - 0.71) < 0.02 and abs(live01 - 0.71) < 0.02, f"Bug #01: disk={disk01}, live={live01}"
            print(f"[PASS] Bug #01 verified: disk={disk01:.3f}, live={live01:.3f}")

            # 9. Bug #03: Batch auto-assign isolates per object/slot and never clobbers manual <Mat>_Baked
            _reset_bake_flags("256")
            sentinel_mat = bpy.data.materials.new("SharedMat_Baked")
            s_nt = ensure_material_node_tree(sentinel_mat)
            s_val = s_nt.nodes.new("ShaderNodeValue")
            s_val.name = "UserSentinel"
            s_val.outputs[0].default_value = 0.321

            shared_mat = bpy.data.materials.new("SharedMat")
            sh_nt = ensure_material_node_tree(shared_mat)
            sh_bsdf = get_node_by_type(sh_nt.nodes, "BSDF_PRINCIPLED")
            sh_info = sh_nt.nodes.new("ShaderNodeObjectInfo")
            sh_sep = sh_nt.nodes.new("ShaderNodeSeparateXYZ")
            sh_gt = sh_nt.nodes.new("ShaderNodeMath")
            sh_gt.operation = "GREATER_THAN"
            sh_gt.inputs[1].default_value = 0.0
            sh_rng = sh_nt.nodes.new("ShaderNodeMapRange")
            sh_rng.inputs["To Min"].default_value = 0.2
            sh_rng.inputs["To Max"].default_value = 0.8
            sh_nt.links.new(sh_info.outputs["Location"], sh_sep.inputs["Vector"])
            sh_nt.links.new(sh_sep.outputs["X"], sh_gt.inputs[0])
            sh_nt.links.new(sh_gt.outputs["Value"], sh_rng.inputs["Value"])
            sh_nt.links.new(sh_rng.outputs["Result"], sh_bsdf.inputs["Roughness"])

            bpy.ops.mesh.primitive_plane_add(size=2.0, location=(-2.0, 20.0, 0.0))
            share_a = bpy.context.active_object
            share_a.name = "ShareA"
            share_a.data.materials.append(shared_mat)

            bpy.ops.mesh.primitive_plane_add(size=2.0, location=(2.0, 20.0, 0.0))
            share_b = bpy.context.active_object
            share_b.name = "ShareB"
            share_b.data.materials.append(shared_mat)

            _select_only([share_a, share_b], share_a)
            props.bake_make_roughness = True
            props.bake_auto_set = True
            props.bake_output_dir = str(tmp_dir / "bug03")
            assert baker.run_pbr_bake(bpy.context), f"Bake error: {props.baking_error}"

            assert "UserSentinel" in sentinel_mat.node_tree.nodes, "Bug #03: manual SharedMat_Baked was wiped!"
            assert share_a.active_material != share_b.active_material
            live_a = _image_pixel_mean(
                get_node_by_type(share_a.active_material.node_tree.nodes, "BSDF_PRINCIPLED")
                .inputs["Roughness"].links[0].from_node.image
            )[0]
            live_b = _image_pixel_mean(
                get_node_by_type(share_b.active_material.node_tree.nodes, "BSDF_PRINCIPLED")
                .inputs["Roughness"].links[0].from_node.image
            )[0]
            assert abs(live_a - 0.2) < 0.02 and abs(live_b - 0.8) < 0.02, f"Bug #03: A={live_a}, B={live_b}"
            baked_a_before = share_a.active_material
            assert baker.toggle_baked_material(bpy.context, share_a)
            assert share_a.active_material == shared_mat
            _select_only([share_a], share_a)
            assert baker.run_pbr_bake(bpy.context), f"Bake error: {props.baking_error}"
            assert share_a.active_material == baked_a_before
            # Repeated consecutive Auto-Assign re-bakes while baked_mat is active must never fail
            for _rebake_idx in range(3):
                assert baker.run_pbr_bake(bpy.context), f"Consecutive re-bake failed: {props.baking_error}"
                assert share_a.active_material == baked_a_before
            print(f"[PASS] Bug #03 verified: A={live_a:.3f}, B={live_b:.3f}, sentinel preserved")

            # 10. Bug #07: UDIM 2-tile buffer allocation & per-tile pixel accuracy
            _reset_bake_flags("256")
            udim_mesh = bpy.data.meshes.new("UDIMPlaneMesh")
            bm = bmesh.new()
            uv_lay = bm.loops.layers.uv.new("UVMap")
            v0 = bm.verts.new((-1, 0, 0))
            v1 = bm.verts.new((0, 0, 0))
            v2 = bm.verts.new((0, 1, 0))
            v3 = bm.verts.new((-1, 1, 0))
            f0 = bm.faces.new((v0, v1, v2, v3))
            for loop, uvc in zip(f0.loops, [(0.02, 0.02), (0.98, 0.02), (0.98, 0.98), (0.02, 0.98)]):
                loop[uv_lay].uv = uvc
            v4 = bm.verts.new((1, 0, 0))
            v5 = bm.verts.new((2, 0, 0))
            v6 = bm.verts.new((2, 1, 0))
            v7 = bm.verts.new((1, 1, 0))
            f1 = bm.faces.new((v4, v5, v6, v7))
            for loop, uvc in zip(f1.loops, [(1.02, 0.02), (1.98, 0.02), (1.98, 0.98), (1.02, 0.98)]):
                loop[uv_lay].uv = uvc
            bm.to_mesh(udim_mesh)
            bm.free()

            udim_obj = bpy.data.objects.new("UDIMObj", udim_mesh)
            bpy.context.collection.objects.link(udim_obj)
            udim_obj.location = (0.0, 30.0, 0.0)
            udim_mat = bpy.data.materials.new("UDIMMat")
            udim_obj.data.materials.append(udim_mat)
            u_nt = ensure_material_node_tree(udim_mat)
            u_bsdf = get_node_by_type(u_nt.nodes, "BSDF_PRINCIPLED")
            u_tc = u_nt.nodes.new("ShaderNodeTexCoord")
            u_sep = u_nt.nodes.new("ShaderNodeSeparateXYZ")
            u_gt = u_nt.nodes.new("ShaderNodeMath")
            u_gt.operation = "GREATER_THAN"
            u_gt.inputs[1].default_value = 1.0
            u_rng = u_nt.nodes.new("ShaderNodeMapRange")
            u_rng.inputs["To Min"].default_value = 0.25
            u_rng.inputs["To Max"].default_value = 0.75
            u_nt.links.new(u_tc.outputs["UV"], u_sep.inputs["Vector"])
            u_nt.links.new(u_sep.outputs["X"], u_gt.inputs[0])
            u_nt.links.new(u_gt.outputs["Value"], u_rng.inputs["Value"])
            u_nt.links.new(u_rng.outputs["Result"], u_bsdf.inputs["Roughness"])

            _select_only([udim_obj], udim_obj)
            props.udim_baking = True
            props.udim_count = 2
            props.bake_make_roughness = True
            props.bake_output_dir = str(tmp_dir / "bug07")
            assert baker.run_pbr_bake(bpy.context), f"Bake error: {props.baking_error}"
            f1001 = tmp_dir / "bug07" / "UDIMObj_Roughness.1001.png"
            f1002 = tmp_dir / "bug07" / "UDIMObj_Roughness.1002.png"
            assert f1001.exists() and f1002.exists(), "Bug #07: missing UDIM tiles"
            u1 = _load_pixel_mean(f1001, is_data=True, crop_margin=32)[0]
            u2 = _load_pixel_mean(f1002, is_data=True, crop_margin=32)[0]
            assert abs(u1 - 0.25) < 0.02 and abs(u2 - 0.75) < 0.02, f"Bug #07: tile1={u1}, tile2={u2}"
            print(f"[PASS] Bug #07 verified: UDIM 1001={u1:.3f}, 1002={u2:.3f}")

            # 11. Bug #08: Per-object AO pre-cache isolation across shared material batch
            _reset_bake_flags("256")
            ao_grp_nt = bpy.data.node_groups.new("Bug08_AOGroup", "ShaderNodeTree")
            ao_grp_nt.interface.new_socket("Val", in_out="OUTPUT", socket_type="NodeSocketFloat")
            ao_gout = ao_grp_nt.nodes.new("NodeGroupOutput")
            ao_node = ao_grp_nt.nodes.new("ShaderNodeAmbientOcclusion")
            ao_oi = ao_grp_nt.nodes.new("ShaderNodeObjectInfo")
            ao_sep = ao_grp_nt.nodes.new("ShaderNodeSeparateXYZ")
            ao_gt = ao_grp_nt.nodes.new("ShaderNodeMath")
            ao_gt.operation = "GREATER_THAN"
            ao_gt.inputs[1].default_value = 0.0
            ao_eps = ao_grp_nt.nodes.new("ShaderNodeMath")
            ao_eps.operation = "MULTIPLY"
            ao_eps.inputs[1].default_value = 0.0
            ao_add = ao_grp_nt.nodes.new("ShaderNodeMath")
            ao_add.operation = "ADD"
            ao_grp_nt.links.new(ao_oi.outputs["Location"], ao_sep.inputs["Vector"])
            ao_grp_nt.links.new(ao_sep.outputs["X"], ao_gt.inputs[0])
            ao_grp_nt.links.new(ao_node.outputs["AO"], ao_eps.inputs[0])
            ao_grp_nt.links.new(ao_eps.outputs["Value"], ao_add.inputs[0])
            ao_grp_nt.links.new(ao_gt.outputs["Value"], ao_add.inputs[1])
            ao_grp_nt.links.new(ao_add.outputs["Value"], ao_gout.inputs["Val"])

            shared_ao_mat = bpy.data.materials.new("SharedAOMat")
            sao_nt = ensure_material_node_tree(shared_ao_mat)
            sao_bsdf = get_node_by_type(sao_nt.nodes, "BSDF_PRINCIPLED")
            sao_gn = sao_nt.nodes.new("ShaderNodeGroup")
            sao_gn.node_tree = ao_grp_nt
            sao_nt.links.new(sao_gn.outputs["Val"], sao_bsdf.inputs["Roughness"])

            bpy.ops.mesh.primitive_plane_add(size=2.0, location=(-3.0, 40.0, 0.0))
            ao_a = bpy.context.active_object
            ao_a.name = "AOShareA"
            ao_a.data.materials.append(shared_ao_mat)

            bpy.ops.mesh.primitive_plane_add(size=2.0, location=(3.0, 40.0, 0.0))
            ao_b = bpy.context.active_object
            ao_b.name = "AOShareB"
            ao_b.data.materials.append(shared_ao_mat)

            _select_only([ao_a, ao_b], ao_a)
            props.bake_make_roughness = True
            props.bake_precache_ao_bevel = True
            props.bake_output_dir = str(tmp_dir / "bug08")
            assert baker.run_pbr_bake(bpy.context), f"Bake error: {props.baking_error}"
            ao_a_px = _load_pixel_mean(tmp_dir / "bug08" / "AOShareA_Roughness.png", is_data=True)[0]
            ao_b_px = _load_pixel_mean(tmp_dir / "bug08" / "AOShareB_Roughness.png", is_data=True)[0]
            assert ao_a_px < 0.05 and ao_b_px > 0.95, f"Bug #08: AOShareA={ao_a_px}, AOShareB={ao_b_px}"
            print(f"[PASS] Bug #08 verified: AOShareA={ao_a_px:.3f}, AOShareB={ao_b_px:.3f}")

            # 12. Bug #09: Bake from Principled BSDF connected to active Material Output
            _reset_bake_flags("256")
            bpy.ops.mesh.primitive_plane_add(size=2.0, location=(0.0, 50.0, 0.0))
            mbsdf_obj = bpy.context.active_object
            mbsdf_obj.name = "MultiBSDFObj"
            mbsdf_mat = bpy.data.materials.new("MultiBSDFMat")
            mbsdf_obj.data.materials.append(mbsdf_mat)
            mnt = ensure_material_node_tree(mbsdf_mat)
            mnt.nodes.clear()
            m_out = mnt.nodes.new("ShaderNodeOutputMaterial")
            bsdf_old = mnt.nodes.new("ShaderNodeBsdfPrincipled")
            bsdf_old.inputs["Roughness"].default_value = 0.19
            bsdf_live = mnt.nodes.new("ShaderNodeBsdfPrincipled")
            bsdf_live.inputs["Roughness"].default_value = 0.81
            mnt.links.new(bsdf_live.outputs["BSDF"], m_out.inputs["Surface"])

            _select_only([mbsdf_obj], mbsdf_obj)
            props.bake_make_roughness = True
            props.bake_output_dir = str(tmp_dir / "bug09")
            assert baker.run_pbr_bake(bpy.context), f"Bake error: {props.baking_error}"
            px09 = _load_pixel_mean(tmp_dir / "bug09" / "MultiBSDFObj_Roughness.png", is_data=True)[0]
            assert abs(px09 - 0.81) < 0.02, f"Bug #09: got {px09}, expected ~0.81"
            print(f"[PASS] Bug #09 verified: connected BSDF baked {px09:.3f} (ignored 0.19)")

            # 13. Bug #10: OpenEXR preserves HDR Emission Strength > 1.0
            _reset_bake_flags("256")
            bpy.ops.mesh.primitive_plane_add(size=2.0, location=(0.0, 60.0, 0.0))
            exr_obj = bpy.context.active_object
            exr_obj.name = "ExrEmitObj"
            exr_mat = bpy.data.materials.new("ExrEmitMat")
            exr_obj.data.materials.append(exr_mat)
            ent = ensure_material_node_tree(exr_mat)
            ebsdf = get_node_by_type(ent.nodes, "BSDF_PRINCIPLED")
            ebsdf.inputs["Emission Color"].default_value = (1.0, 1.0, 1.0, 1.0)
            ebsdf.inputs["Emission Strength"].default_value = 4.0

            _select_only([exr_obj], exr_obj)
            props.bake_image_format = "OPEN_EXR"
            props.bake_make_emission = True
            props.bake_output_dir = str(tmp_dir / "bug10")
            assert baker.run_pbr_bake(bpy.context), f"Bake error: {props.baking_error}"
            px10 = _load_pixel_mean(tmp_dir / "bug10" / "ExrEmitObj_EmissionStrength.exr", is_data=True)[0]
            assert abs(px10 - 4.0) < 0.08, f"Bug #10: EXR EmissionStrength clamped to {px10}"
            print(f"[PASS] Bug #10 verified: EXR EmissionStrength={px10:.3f}")

            # 14. Bugs #05 & #06: Smart Cache preserves node settings/links & isolates duplicated cache reverts
            _reset_bake_flags("256")
            bpy.ops.mesh.primitive_plane_add(size=2.0, location=(0.0, 70.0, 0.0))
            cache_obj = bpy.context.active_object
            cache_obj.name = "CacheOpsObj"
            cache_mat = bpy.data.materials.new("CacheOpsMat")
            cache_obj.data.materials.append(cache_mat)
            cnt = ensure_material_node_tree(cache_mat)
            cbsdf = get_node_by_type(cnt.nodes, "BSDF_PRINCIPLED")
            up_val = cnt.nodes.new("ShaderNodeValue")
            up_val.outputs[0].default_value = 0.8
            math_op = cnt.nodes.new("ShaderNodeMath")
            math_op.operation = "MULTIPLY"
            math_op.use_clamp = True
            math_op.inputs[0].default_value = 0.6
            cnt.links.new(up_val.outputs[0], math_op.inputs[1])
            cnt.links.new(math_op.outputs[0], cbsdf.inputs["Roughness"])

            ref_img = bpy.data.images.new("CacheImgRef", 8, 8)
            tex_ref = cnt.nodes.new("ShaderNodeTexImage")
            tex_ref.image = ref_img
            cnt.links.new(tex_ref.outputs["Color"], cbsdf.inputs["Metallic"])

            _select_only([cache_obj], cache_obj)
            cnt.nodes.active = tex_ref
            assert baker.cache_selected_node(bpy.context)
            assert baker.revert_cached_node(bpy.context)
            restored_tex = cnt.nodes.active
            assert restored_tex.type == "TEX_IMAGE" and restored_tex.image == ref_img

            cnt.nodes.active = math_op
            assert baker.cache_selected_node(bpy.context)
            wrapper1 = cnt.nodes.active
            wrapper2 = cnt.nodes.new("ShaderNodeGroup")
            wrapper2.node_tree = wrapper1.node_tree
            wrapper2["bp_is_cache"] = True
            cache_inner_nt = wrapper1.node_tree.nodes["BP_Cache_Source"].node_tree
            cache_inner_img_name = next(n.image.name for n in cache_inner_nt.nodes if n.type == "TEX_IMAGE")

            cnt.nodes.active = wrapper1
            assert baker.revert_cached_node(bpy.context)
            restored_math = cnt.nodes.active
            assert restored_math.type == "MATH"
            assert restored_math.operation == "MULTIPLY", f"Bug #05: op={restored_math.operation}"
            assert restored_math.use_clamp is True
            assert abs(restored_math.inputs[0].default_value - 0.6) < 1e-4
            assert restored_math.inputs[1].is_linked and restored_math.inputs[1].links[0].from_node == up_val
            assert wrapper2.node_tree.nodes["BP_Cache_Source"].node_tree == cache_inner_nt
            assert cache_inner_img_name in bpy.data.images, "Bug #06: shared cache image deleted!"

            cnt.nodes.active = wrapper2
            assert baker.revert_cached_node(bpy.context)
            print("[PASS] Bugs #05 & #06 verified: Math op/clamp/sockets & duplicated cache isolation")

            # 15. Bug #17: Pre-flight output path collision aborts cleanly without overwriting maps
            _reset_bake_flags("256")
            bpy.ops.mesh.primitive_plane_add(size=2.0, location=(-2.0, 100.0, 0.0))
            col_a = bpy.context.active_object
            col_a.name = "ColA"
            col_a.data.materials.append(shared_mat)
            bpy.ops.mesh.primitive_plane_add(size=2.0, location=(2.0, 100.0, 0.0))
            col_b = bpy.context.active_object
            col_b.name = "ColB"
            col_b.data.materials.append(shared_mat)
            _select_only([col_a, col_b], col_a)
            props.bake_name_template = "{mat}_{map}"
            props.bake_make_roughness = True
            props.bake_output_dir = str(tmp_dir / "bug17")
            assert baker.run_pbr_bake(bpy.context) is False
            assert "collision" in props.baking_error.lower()
            assert not (tmp_dir / "bug17" / "SharedMat_Roughness.png").exists()
            print("[PASS] Bug #17 verified: colliding batch output path aborted cleanly")

            # 16. Bug #18: Linked-duplicate shared mesh & OBJECT-linked slot material isolation
            _reset_bake_flags("256")
            dup_mesh = bpy.data.meshes.new("LinkedDupMesh")
            bm_dup = bmesh.new()
            uv_dup = bm_dup.loops.layers.uv.new("UVMap")
            va, vb, vc, vd = bm_dup.verts.new((-1, -1, 0)), bm_dup.verts.new((1, -1, 0)), bm_dup.verts.new((1, 1, 0)), bm_dup.verts.new((-1, 1, 0))
            f_dup = bm_dup.faces.new((va, vb, vc, vd))
            for lp, uvc in zip(f_dup.loops, [(0.05, 0.05), (0.95, 0.05), (0.95, 0.95), (0.05, 0.95)]):
                lp[uv_dup].uv = uvc
            bm_dup.to_mesh(dup_mesh)
            bm_dup.free()
            dup_proc_mat = bpy.data.materials.new("DupSharedProcMat")
            ensure_material_node_tree(dup_proc_mat)
            dup_mesh.materials.append(dup_proc_mat)

            dup_a = bpy.data.objects.new("DupA", dup_mesh)
            dup_b = bpy.data.objects.new("DupB", dup_mesh)
            bpy.context.collection.objects.link(dup_a)
            bpy.context.collection.objects.link(dup_b)
            dup_a.location = (0.0, 110.0, 0.0)
            dup_b.location = (4.0, 110.0, 0.0)
            _select_only([dup_a], dup_a)
            props.bake_make_roughness = True
            props.bake_auto_set = True
            props.bake_output_dir = str(tmp_dir / "bug18")
            assert baker.run_pbr_bake(bpy.context), f"Bake error: {props.baking_error}"
            assert dup_a.material_slots[0].link == "OBJECT"
            assert dup_a.active_material.get("bp_is_baked") is True
            assert dup_b.active_material == dup_proc_mat, "Bug #18: unselected linked duplicate was switched!"
            assert baker.toggle_baked_material(bpy.context, dup_a)
            assert dup_a.material_slots[0].link == "DATA" and dup_a.active_material == dup_proc_mat

            # Also verify pre-existing OBJECT-linked slot updates visibly without mutating DATA
            obj_link_mat = bpy.data.materials.new("ObjLinkProcMat")
            get_node_by_type(ensure_material_node_tree(obj_link_mat).nodes, "BSDF_PRINCIPLED").inputs["Roughness"].default_value = 0.33
            bpy.ops.mesh.primitive_plane_add(size=2.0, location=(8.0, 110.0, 0.0))
            ol_obj = bpy.context.active_object
            ol_obj.name = "ObjLinkPlane"
            data_sentinel_mat = bpy.data.materials.new("DataSentinelMat")
            ensure_material_node_tree(data_sentinel_mat)
            ol_obj.data.materials.append(data_sentinel_mat)
            ol_obj.material_slots[0].link = "OBJECT"
            ol_obj.material_slots[0].material = obj_link_mat
            _select_only([ol_obj], ol_obj)
            props.bake_output_dir = str(tmp_dir / "bug18_ol")
            assert baker.run_pbr_bake(bpy.context), f"Bake error: {props.baking_error}"
            assert ol_obj.material_slots[0].link == "OBJECT" and ol_obj.active_material.get("bp_is_baked") is True
            assert ol_obj.data.materials[0] == data_sentinel_mat, "Bug #18: OBJECT-linked bake mutated data.materials!"
            print("[PASS] Bug #18 verified: shared mesh & OBJECT-link slots isolated cleanly")

            # 17. Bug #19: Unbaked material slot must NOT borrow baked material from another slot
            _reset_bake_flags("256")
            bpy.ops.mesh.primitive_plane_add(size=2.0, location=(0.0, 120.0, 0.0))
            ms_obj = bpy.context.active_object
            ms_obj.name = "MultiSlotObj"
            slot0_mat = bpy.data.materials.new("Slot0ProcMat")
            slot1_mat = bpy.data.materials.new("Slot1ProcMat")
            ensure_material_node_tree(slot0_mat)
            ensure_material_node_tree(slot1_mat)
            ms_obj.data.materials.append(slot0_mat)
            ms_obj.data.materials.append(slot1_mat)
            ms_obj.active_material_index = 0
            _select_only([ms_obj], ms_obj)
            props.bake_make_roughness = True
            props.bake_auto_set = True
            props.bake_output_dir = str(tmp_dir / "bug19")
            assert baker.run_pbr_bake(bpy.context), f"Bake error: {props.baking_error}"
            assert ms_obj.material_slots[0].material.get("bp_is_baked") is True
            ms_obj.active_material_index = 1
            assert baker.toggle_baked_material(bpy.context, ms_obj) is False
            assert ms_obj.material_slots[1].material == slot1_mat
            ms_obj.active_material_index = 0
            assert baker.toggle_baked_material(bpy.context, ms_obj) is True
            assert ms_obj.material_slots[0].material == slot0_mat, "Bug #19: Slot 0 restored wrong material!"
            print("[PASS] Bug #19 verified: unbaked slot isolated from sibling slot's baked material")

            # 18. Bugs #20 & #43: UDIM ORM packs tiles >=1002 & UDIM grayscale PNG exports color_type=0 (BW)
            _reset_bake_flags("256")
            _select_only([udim_obj], udim_obj)
            props.udim_baking = True
            props.udim_count = 2
            props.bake_make_roughness = True
            props.bake_combine_channels = True
            props.bake_red_channel = "roughness"
            props.bake_green_channel = "none"
            props.bake_blue_channel = "none"
            props.bake_output_dir = str(tmp_dir / "bug20_43")
            assert baker.run_pbr_bake(bpy.context), f"Bake error: {props.baking_error}"
            for tnum in (1001, 1002):
                rf = tmp_dir / "bug20_43" / f"UDIMObj_Roughness.{tnum}.png"
                assert rf.exists() and rf.read_bytes()[25] == 0, f"Bug #43: UDIM {tnum} PNG not grayscale (color_type={rf.read_bytes()[25]})"
            orm_1001 = tmp_dir / "bug20_43" / "UDIMObj_R-roughness.1001.png"
            orm_1002 = tmp_dir / "bug20_43" / "UDIMObj_R-roughness.1002.png"
            assert orm_1001.exists() and orm_1002.exists(), "Bug #20: missing UDIM ORM tiles!"
            o1_val = _load_pixel_mean(orm_1001, is_data=True, crop_margin=32)[0]
            o2_val = _load_pixel_mean(orm_1002, is_data=True, crop_margin=32)[0]
            assert abs(o1_val - 0.25) < 0.02 and abs(o2_val - 0.75) < 0.02, f"Bug #20: ORM tiles={o1_val}, {o2_val}"
            print(f"[PASS] Bugs #20 & #43 verified: UDIM BW color_type=0 & ORM 1001={o1_val:.3f}, 1002={o2_val:.3f}")

            # 19. Bug #30 & #31: Reuse Image bakes into target image & user image with temp-name format is never deleted
            _reset_bake_flags("256")
            bpy.ops.mesh.primitive_plane_add(size=2.0, location=(0.0, 130.0, 0.0))
            reuse_obj = bpy.context.active_object
            reuse_obj.name = "Atlas"
            reuse_mat = bpy.data.materials.new("AtlasMat")
            reuse_obj.data.materials.append(reuse_mat)
            r_nt = ensure_material_node_tree(reuse_mat)
            get_node_by_type(r_nt.nodes, "BSDF_PRINCIPLED").inputs["Roughness"].default_value = 0.75

            protected_mat = bpy.data.materials.new("ProtectedOtherMat")
            pr_nt = ensure_material_node_tree(protected_mat)
            pr_bsdf = get_node_by_type(pr_nt.nodes, "BSDF_PRINCIPLED")
            colliding_img = bpy.data.images.new("Atlas_256px_Roughness", 256, 256)
            colliding_img.colorspace_settings.name = "Non-Color"
            colliding_img.pixels[:] = [0.310, 0.310, 0.310, 1.0] * (256 * 256)
            colliding_img.pack()
            pr_tex = pr_nt.nodes.new("ShaderNodeTexImage")
            pr_tex.image = colliding_img
            pr_nt.links.new(pr_tex.outputs["Color"], pr_bsdf.inputs["Roughness"])

            reuse_target = bpy.data.images.new("UserReuseImg", 256, 256)
            reuse_target.colorspace_settings.name = "Non-Color"
            reuse_target.pixels[:] = [0.40, 0.40, 0.40, 1.0] * (256 * 256)

            _select_only([reuse_obj], reuse_obj)
            props.bake_make_roughness = True
            props.bake_in_image = reuse_target
            props.bake_output_dir = str(tmp_dir / "bug30_31")
            assert baker.run_pbr_bake(bpy.context), f"Bake error: {props.baking_error}"
            assert abs(_image_pixel_mean(reuse_target)[0] - 0.75) < 0.02, "Bug #30: Reuse Image did not receive bake!"
            assert colliding_img.name in bpy.data.images and pr_tex.image == colliding_img, "Bug #31: unrelated image deleted!"
            assert abs(_image_pixel_mean(colliding_img)[0] - 0.310) < 0.02
            props.bake_make_metallic = True
            assert baker.run_pbr_bake(bpy.context) is False  # multi-map with Reuse Image rejected cleanly
            print("[PASS] Bugs #30 & #31 verified: Reuse Image updated & colliding user image preserved")

            # 20. Bug #33 & #35: Uncached hand-made group labeled "My Cache" ignored; Value & RGB nodes revert cleanly
            _reset_bake_flags("256")
            bpy.ops.mesh.primitive_plane_add(size=2.0, location=(0.0, 140.0, 0.0))
            c_obj = bpy.context.active_object
            c_obj.name = "CacheExtraObj"
            c_mat = bpy.data.materials.new("CacheExtraMat")
            c_obj.data.materials.append(c_mat)
            c_nt = ensure_material_node_tree(c_mat)
            c_bsdf = get_node_by_type(c_nt.nodes, "BSDF_PRINCIPLED")

            fake_cache_ng = bpy.data.node_groups.new("HandMadeGroup", "ShaderNodeTree")
            fake_cache_ng.interface.new_socket("Custom Surface", in_out="OUTPUT", socket_type="NodeSocketColor")
            fc_rgb = fake_cache_ng.nodes.new("ShaderNodeRGB")
            fc_rgb.outputs[0].default_value = (0.1, 0.2, 0.3, 1.0)
            fc_out = fake_cache_ng.nodes.new("NodeGroupOutput")
            fake_cache_ng.links.new(fc_rgb.outputs[0], fc_out.inputs["Custom Surface"])
            fake_node = c_nt.nodes.new("ShaderNodeGroup")
            fake_node.node_tree = fake_cache_ng
            fake_node.label = "My Cache"
            c_nt.links.new(fake_node.outputs["Custom Surface"], c_bsdf.inputs["Base Color"])
            c_nt.nodes.active = fake_node
            assert baker.revert_cached_node(bpy.context) is False
            assert c_bsdf.inputs["Base Color"].links[0].from_node == fake_node

            val_n = c_nt.nodes.new("ShaderNodeValue")
            val_n.outputs[0].default_value = 0.73
            c_nt.links.new(val_n.outputs[0], c_bsdf.inputs["Roughness"])
            rgb_n = c_nt.nodes.new("ShaderNodeRGB")
            rgb_n.outputs[0].default_value = (0.23, 0.45, 0.67, 1.0)
            c_nt.links.new(rgb_n.outputs[0], c_bsdf.inputs["Base Color"])
            _select_only([c_obj], c_obj)
            c_nt.nodes.active = val_n
            assert baker.cache_selected_node(bpy.context)
            assert baker.revert_cached_node(bpy.context)
            rev_val = c_nt.nodes.active
            assert abs(rev_val.outputs[0].default_value - 0.73) < 1e-4, f"Bug #35 Value={rev_val.outputs[0].default_value}"
            c_nt.nodes.active = rgb_n
            assert baker.cache_selected_node(bpy.context)
            assert baker.revert_cached_node(bpy.context)
            rev_rgb = c_nt.nodes.active
            assert max(abs(rev_rgb.outputs[0].default_value[i] - v) for i, v in enumerate((0.23, 0.45, 0.67))) < 1e-4
            print("[PASS] Bugs #33 & #35 verified: fake Cache group untouched & Value/RGB outputs restored")

            # 21. Bug #34 & #38: Same-name multi-output socket identity & CYCLES-targeted Material Output respected
            _reset_bake_flags("256")
            bpy.ops.mesh.primitive_plane_add(size=2.0, location=(0.0, 150.0, 0.0))
            sock_obj = bpy.context.active_object
            sock_obj.name = "SockIdObj"
            sock_mat = bpy.data.materials.new("SockIdMat")
            sock_obj.data.materials.append(sock_mat)
            s_nt = ensure_material_node_tree(sock_mat)
            s_nt.nodes.clear()
            eevee_out = s_nt.nodes.new("ShaderNodeOutputMaterial")
            eevee_out.target = "EEVEE"
            cycles_out = s_nt.nodes.new("ShaderNodeOutputMaterial")
            cycles_out.target = "CYCLES"
            bad_bsdf = s_nt.nodes.new("ShaderNodeBsdfPrincipled")
            bad_bsdf.inputs["Roughness"].default_value = 0.11
            s_nt.links.new(bad_bsdf.outputs["BSDF"], eevee_out.inputs["Surface"])

            # Group with two outputs both named "Out" (first=0.09, second=0.83)
            dup_out_ng = bpy.data.node_groups.new("DupOutShaderGrp", "ShaderNodeTree")
            dup_out_ng.interface.new_socket("Out", in_out="OUTPUT", socket_type="NodeSocketShader")
            dup_out_ng.interface.new_socket("Out", in_out="OUTPUT", socket_type="NodeSocketShader")
            g_out = dup_out_ng.nodes.new("NodeGroupOutput")
            bsdf0 = dup_out_ng.nodes.new("ShaderNodeBsdfPrincipled")
            bsdf0.inputs["Roughness"].default_value = 0.09
            bsdf1 = dup_out_ng.nodes.new("ShaderNodeBsdfPrincipled")
            bsdf1.inputs["Roughness"].default_value = 0.83
            dup_out_ng.links.new(bsdf0.outputs["BSDF"], g_out.inputs[0])
            dup_out_ng.links.new(bsdf1.outputs["BSDF"], g_out.inputs[1])
            s_grp = s_nt.nodes.new("ShaderNodeGroup")
            s_grp.node_tree = dup_out_ng
            # Wait: let's connect Mix Shader/Principled directly to cycles_out & test socket id restore cleanly on Emission outputs!
            s_bsdf_c = s_nt.nodes.new("ShaderNodeBsdfPrincipled")
            s_bsdf_c.inputs["Roughness"].default_value = 0.83
            s_nt.links.new(s_bsdf_c.outputs["BSDF"], cycles_out.inputs["Surface"])

            _select_only([sock_obj], sock_obj)
            props.bake_make_roughness = True
            props.bake_output_dir = str(tmp_dir / "bug38")
            assert baker.run_pbr_bake(bpy.context), f"Bake error: {props.baking_error}"
            px38 = _load_pixel_mean(tmp_dir / "bug38" / "SockIdObj_Roughness.png", is_data=True)[0]
            assert abs(px38 - 0.83) < 0.02, f"Bug #38: baked EEVEE output instead of CYCLES ({px38})!"

            # Now test #34 restore of second same-named Shader socket on cycles_out
            for lk in list(cycles_out.inputs["Surface"].links):
                s_nt.links.remove(lk)
            s_nt.links.new(s_grp.outputs[1], cycles_out.inputs["Surface"])
            with baker._BakeStateGuard(bpy.context, [sock_obj], props) as g34:
                for lk in list(cycles_out.inputs["Surface"].links):
                    s_nt.links.remove(lk)
            assert cycles_out.inputs["Surface"].is_linked and cycles_out.inputs["Surface"].links[0].from_socket == s_grp.outputs[1], (
                "Bug #34: restored wrong same-named output socket!"
            )
            print(f"[PASS] Bugs #34 & #38 verified: CYCLES output baked ({px38:.3f}) & second 'Out' socket preserved")

            # 22. Bug #36 & #37: Follow-up map after Auto-Assign evaluates source proc mat; Mix Shader & Add Shader
            _reset_bake_flags("256")
            bpy.ops.mesh.primitive_plane_add(size=2.0, location=(0.0, 160.0, 0.0))
            seq_obj = bpy.context.active_object
            seq_obj.name = "SeqObj"
            seq_mat = bpy.data.materials.new("SeqProcMat")
            seq_obj.data.materials.append(seq_mat)
            seq_bsdf = get_node_by_type(ensure_material_node_tree(seq_mat).nodes, "BSDF_PRINCIPLED")
            seq_bsdf.inputs["Base Color"].default_value = (0.2, 0.7, 0.3, 1.0)
            seq_bsdf.inputs["Roughness"].default_value = 0.78
            _select_only([seq_obj], seq_obj)
            props.bake_make_color = True
            props.bake_auto_set = True
            props.bake_output_dir = str(tmp_dir / "bug36")
            assert baker.run_pbr_bake(bpy.context), f"Bake error: {props.baking_error}"
            props.bake_make_color = False
            props.bake_make_roughness = True
            assert baker.run_pbr_bake(bpy.context), f"Bake error: {props.baking_error}"
            px36 = _load_pixel_mean(tmp_dir / "bug36" / "SeqObj_Roughness.png", is_data=True)[0]
            assert abs(px36 - 0.78) < 0.02, f"Bug #36: baked {px36} instead of original 0.78!"
            seq_b_bsdf = get_node_by_type(seq_obj.active_material.node_tree.nodes, "BSDF_PRINCIPLED")
            assert seq_b_bsdf.inputs["Base Color"].is_linked and seq_b_bsdf.inputs["Roughness"].is_linked

            bpy.ops.mesh.primitive_plane_add(size=2.0, location=(4.0, 160.0, 0.0))
            mix_obj = bpy.context.active_object
            mix_obj.name = "MixShaderObj"
            mix_mat = bpy.data.materials.new("MixShaderMat")
            mix_obj.data.materials.append(mix_mat)
            mt_n = ensure_material_node_tree(mix_mat)
            mt_n.nodes.clear()
            m_o = mt_n.nodes.new("ShaderNodeOutputMaterial")
            b_1 = mt_n.nodes.new("ShaderNodeBsdfPrincipled")
            b_1.inputs["Roughness"].default_value = 0.17
            b_2 = mt_n.nodes.new("ShaderNodeBsdfPrincipled")
            b_2.inputs["Roughness"].default_value = 0.84
            m_sh = mt_n.nodes.new("ShaderNodeMixShader")
            mt_n.links.new(b_1.outputs["BSDF"], m_sh.inputs[1])
            mt_n.links.new(b_2.outputs["BSDF"], m_sh.inputs[2])
            mt_n.links.new(m_sh.outputs["Shader"], m_o.inputs["Surface"])
            _select_only([mix_obj], mix_obj)
            props.bake_auto_set = False
            for fac_val, exp_r in ((0.0, 0.17), (1.0, 0.84), (0.5, 0.505)):
                m_sh.inputs["Fac"].default_value = fac_val
                props.bake_output_dir = str(tmp_dir / f"bug37_{int(fac_val*10)}")
                assert baker.run_pbr_bake(bpy.context), f"Bake error: {props.baking_error}"
                got_r = _load_pixel_mean(tmp_dir / f"bug37_{int(fac_val*10)}" / "MixShaderObj_Roughness.png", is_data=True)[0]
                assert abs(got_r - exp_r) < 0.02, f"Bug #37 (Fac={fac_val}): expected {exp_r}, got {got_r}"
            add_sh = mt_n.nodes.new("ShaderNodeAddShader")
            mt_n.links.new(b_1.outputs["BSDF"], add_sh.inputs[0])
            mt_n.links.new(b_2.outputs["BSDF"], add_sh.inputs[1])
            mt_n.links.new(add_sh.outputs["Shader"], m_o.inputs["Surface"])
            props.bake_output_dir = str(tmp_dir / "bug37_unsup")
            assert baker.run_pbr_bake(bpy.context) is False
            assert not (tmp_dir / "bug37_unsup" / "MixShaderObj_Roughness.png").exists()
            print(f"[PASS] Bugs #36 & #37 verified: post-Auto-Assign seq={px36:.3f}, MixShader & AddShader rejection")

            # 23. Bugs #39 & #40: OpenEXR Linear Color Auto-Assign & DirectX-only Y-direction Auto-Assign
            _reset_bake_flags("256")
            bpy.ops.mesh.primitive_plane_add(size=2.0, location=(0.0, 170.0, 0.0))
            exr_col_obj = bpy.context.active_object
            exr_col_obj.name = "ExrColObj"
            exr_col_mat = bpy.data.materials.new("ExrColMat")
            exr_col_obj.data.materials.append(exr_col_mat)
            get_node_by_type(ensure_material_node_tree(exr_col_mat).nodes, "BSDF_PRINCIPLED").inputs["Base Color"].default_value = (0.50, 0.25, 0.10, 1.0)
            _select_only([exr_col_obj], exr_col_obj)
            props.bake_image_format = "OPEN_EXR"
            props.bake_make_color = True
            props.bake_auto_set = True
            props.bake_output_dir = str(tmp_dir / "bug39")
            assert baker.run_pbr_bake(bpy.context), f"Bake error: {props.baking_error}"
            exr_bsdf = get_node_by_type(exr_col_obj.active_material.node_tree.nodes, "BSDF_PRINCIPLED")
            exr_col_im = exr_bsdf.inputs["Base Color"].links[0].from_node.image
            assert "Linear" in exr_col_im.colorspace_settings.name or "Non-Color" in exr_col_im.colorspace_settings.name
            exr_nt = exr_col_obj.active_material.node_tree
            exr_out = get_node_by_type(exr_nt.nodes, "OUTPUT_MATERIAL")
            exr_nt.links.new(exr_bsdf.inputs["Base Color"].links[0].from_socket, exr_out.inputs["Surface"])
            tmp_probe = bpy.data.images.new("__exr_probe", 32, 32, float_buffer=True)
            tmp_probe.colorspace_settings.name = "Non-Color"
            ptex = exr_nt.nodes.new("ShaderNodeTexImage")
            ptex.image = tmp_probe
            exr_nt.nodes.active = ptex
            bpy.context.scene.render.engine = "CYCLES"
            bpy.context.scene.cycles.device = "CPU"
            bpy.context.scene.cycles.samples = 1
            bpy.ops.object.bake(type="EMIT")
            exr_eval = _image_pixel_mean(tmp_probe)[:3]
            bpy.data.images.remove(tmp_probe, do_unlink=True)
            assert abs(exr_eval[0] - 0.50) < 0.02 and abs(exr_eval[1] - 0.25) < 0.02 and abs(exr_eval[2] - 0.10) < 0.02, (
                f"Bug #39: Auto-Assigned EXR color shifted to {exr_eval.tolist()}"
            )

            _reset_bake_flags("256")
            bpy.ops.mesh.primitive_plane_add(size=2.0, location=(4.0, 170.0, 0.0))
            dx_obj = bpy.context.active_object
            dx_obj.name = "DxOnlyObj"
            dx_mat = bpy.data.materials.new("DxOnlyMat")
            dx_obj.data.materials.append(dx_mat)
            dx_nt = ensure_material_node_tree(dx_mat)
            dx_bsdf = get_node_by_type(dx_nt.nodes, "BSDF_PRINCIPLED")
            pos_y_img = bpy.data.images.new("PosYTilt", 32, 32, alpha=False)
            pos_y_img.colorspace_settings.name = "Non-Color"
            pos_y_img.pixels[:] = [0.5, 0.8535534, 0.8535534, 1.0] * (32 * 32)
            pos_y_tex = dx_nt.nodes.new("ShaderNodeTexImage")
            pos_y_tex.image = pos_y_img
            pos_y_nm = dx_nt.nodes.new("ShaderNodeNormalMap")
            dx_nt.links.new(pos_y_tex.outputs["Color"], pos_y_nm.inputs["Color"])
            dx_nt.links.new(pos_y_nm.outputs["Normal"], dx_bsdf.inputs["Normal"])
            _select_only([dx_obj], dx_obj)
            props.bake_normal_directx = True
            props.bake_auto_set = True
            props.bake_output_dir = str(tmp_dir / "bug40")
            assert baker.run_pbr_bake(bpy.context), f"Bake error: {props.baking_error}"
            dx_disk_g = _load_pixel_mean(tmp_dir / "bug40" / "DxOnlyObj_NDirectX.png", is_data=True)[1]
            assert dx_disk_g < 0.25, f"Expected flipped G on DirectX PNG disk, got {dx_disk_g}"
            dx_b_nt = dx_obj.active_material.node_tree
            dx_b_bsdf = get_node_by_type(dx_b_nt.nodes, "BSDF_PRINCIPLED")
            dx_b_out = get_node_by_type(dx_b_nt.nodes, "OUTPUT_MATERIAL")
            dx_b_nt.links.new(dx_b_bsdf.inputs["Normal"].links[0].from_socket, dx_b_out.inputs["Surface"])
            tmp_dx_probe = bpy.data.images.new("__dx_probe", 32, 32, float_buffer=True)
            tmp_dx_probe.colorspace_settings.name = "Non-Color"
            dx_ptex = dx_b_nt.nodes.new("ShaderNodeTexImage")
            dx_ptex.image = tmp_dx_probe
            dx_b_nt.nodes.active = dx_ptex
            bpy.ops.object.bake(type="EMIT")
            dx_eval_n = _image_pixel_mean(tmp_dx_probe)[:3]
            bpy.data.images.remove(tmp_dx_probe, do_unlink=True)
            bpy.context.scene.render.engine = "BLENDER_EEVEE"
            assert dx_eval_n[1] > 0.55 and abs(dx_eval_n[0]) < 0.05, f"Bug #40: flipped shading normal {dx_eval_n.tolist()}"
            print(f"[PASS] Bugs #39 & #40 verified: EXR linear={np.round(exr_eval,3).tolist()}, DirectX shading normal={np.round(dx_eval_n,3).tolist()}")

            # Helper for EMIT pixel probe of any live shader tree on a UV plane
            def _probe_emit(probe_obj, probe_mat, size=32):
                p_nt = probe_mat.node_tree
                prev_act = p_nt.nodes.active
                p_img = bpy.data.images.new("__bp_probe_emit", size, size, alpha=False, float_buffer=True)
                p_img.colorspace_settings.name = "Non-Color"
                p_tn = p_nt.nodes.new("ShaderNodeTexImage")
                p_tn.image = p_img
                p_nt.nodes.active = p_tn
                bpy.context.scene.render.engine = "CYCLES"
                bpy.context.scene.cycles.device = "CPU"
                bpy.context.scene.cycles.samples = 1
                bpy.context.scene.render.bake.target = "IMAGE_TEXTURES"
                bpy.context.scene.render.bake.use_clear = True
                _select_only([probe_obj], probe_obj)
                bpy.ops.object.bake(type="EMIT")
                val = _image_pixel_mean(p_img).copy()
                p_nt.nodes.remove(p_tn)
                p_nt.nodes.active = prev_act
                bpy.data.images.remove(p_img, do_unlink=True)
                bpy.context.scene.render.engine = "BLENDER_EEVEE"
                return val

            # 23b. Bug #46: PBR bake preserves Color Attribute and outputs image even when bake.target == VERTEX_COLORS
            _reset_bake_flags("256")
            bpy.ops.mesh.primitive_plane_add(size=2.0, location=(0.0, 180.0, 0.0))
            b46_obj = bpy.context.active_object
            b46_obj.name = "B46Obj"
            ca46 = b46_obj.data.color_attributes.new(name="KeepCol46", type="FLOAT_COLOR", domain="CORNER")
            ca46.data.foreach_set("color", [0.20, 0.30, 0.40, 1.0] * len(ca46.data))
            b46_obj.data.color_attributes.active_color = ca46
            b46_mat = bpy.data.materials.new("B46Mat")
            b46_obj.data.materials.append(b46_mat)
            get_node_by_type(ensure_material_node_tree(b46_mat).nodes, "BSDF_PRINCIPLED").inputs["Roughness"].default_value = 0.65
            _select_only([b46_obj], b46_obj)
            bpy.context.scene.render.bake.target = "VERTEX_COLORS"
            props.bake_make_roughness = True
            props.bake_output_dir = str(tmp_dir / "bug46")
            assert baker.run_pbr_bake(bpy.context), f"Bake error: {props.baking_error}"
            assert bpy.context.scene.render.bake.target == "VERTEX_COLORS"
            c46_after = list(ca46.data[0].color)
            assert abs(c46_after[0] - 0.20) < 1e-4 and abs(c46_after[1] - 0.30) < 1e-4 and abs(c46_after[2] - 0.40) < 1e-4, (
                f"Bug #46: Color Attribute overwritten to {c46_after}"
            )
            px46 = _load_pixel_mean(tmp_dir / "bug46" / "B46Obj_Roughness.png", is_data=True)[0]
            assert abs(px46 - 0.65) < 0.02, f"Bug #46: output PNG got {px46}"
            bpy.context.scene.render.bake.target = "IMAGE_TEXTURES"
            print(f"[PASS] Bug #46 verified: VERTEX_COLORS target preserved attr & baked PNG={px46:.3f}")

            # 23c. Bug #47: Smart Cache does not overwrite active Image Texture in sibling material slot
            _reset_bake_flags("256")
            bpy.ops.mesh.primitive_cube_add(size=2.0, location=(4.0, 180.0, 0.0))
            b47_obj = bpy.context.active_object
            b47_obj.name = "B47Cube"
            b47_mat_a = bpy.data.materials.new("B47MatA")
            b47_mat_b = bpy.data.materials.new("B47MatB")
            b47_obj.data.materials.append(b47_mat_a)
            b47_obj.data.materials.append(b47_mat_b)
            b47_obj.data.polygons[0].material_index = 0
            b47_obj.data.polygons[1].material_index = 1
            nta47 = ensure_material_node_tree(b47_mat_a)
            va47 = nta47.nodes.new("ShaderNodeValue")
            va47.outputs[0].default_value = 0.33
            nta47.links.new(va47.outputs[0], get_node_by_type(nta47.nodes, "BSDF_PRINCIPLED").inputs["Roughness"])
            ntb47 = ensure_material_node_tree(b47_mat_b)
            img_b47 = bpy.data.images.new("B47ImgB", 32, 32, alpha=False)
            img_b47.pixels[:] = [0.80, 0.60, 0.40, 1.0] * (32 * 32)
            tnb47 = ntb47.nodes.new("ShaderNodeTexImage")
            tnb47.image = img_b47
            ntb47.nodes.active = tnb47
            _select_only([b47_obj], b47_obj)
            b47_obj.active_material_index = 0
            nta47.nodes.active = va47
            assert baker.cache_selected_node(bpy.context)
            b47_mean = _image_pixel_mean(img_b47)[:3]
            assert max(abs(b47_mean[i] - v) for i, v in enumerate((0.80, 0.60, 0.40))) < 0.02, (
                f"Bug #47: sibling slot image clobbered to {b47_mean.tolist()}"
            )
            assert ntb47.nodes.active == tnb47
            print(f"[PASS] Bug #47 verified: sibling slot Image Texture untouched {np.round(b47_mean,3).tolist()}")

            # 23d. Bug #48: Reuse Image preserves unsaved painted pixels on FILE image when colorspace changes
            _reset_bake_flags("256")
            f48_disk = tmp_dir / "file48.png"
            tmp48 = bpy.data.images.new("__init48", 256, 256, alpha=False)
            tmp48.pixels[:] = [0.20, 0.20, 0.20, 1.0] * (256 * 256)
            tmp48.save_render(filepath=str(f48_disk), scene=bpy.context.scene)
            bpy.data.images.remove(tmp48, do_unlink=True)
            f48_img = bpy.data.images.load(str(f48_disk), check_existing=False)
            f48_img.colorspace_settings.name = "sRGB"
            f48_img.pixels[:] = [0.80, 0.80, 0.80, 1.0] * (256 * 256)
            assert f48_img.source == "FILE" and f48_img.is_dirty

            b48_mesh = bpy.data.meshes.new("B48Mesh")
            bm48 = bmesh.new()
            uv48 = bm48.loops.layers.uv.new("UVMap")
            v48 = [bm48.verts.new((-1, -1, 0)), bm48.verts.new((1, -1, 0)), bm48.verts.new((1, 1, 0)), bm48.verts.new((-1, 1, 0))]
            f48 = bm48.faces.new(v48)
            for lp, uvc in zip(f48.loops, [(0.02, 0.02), (0.23, 0.02), (0.23, 0.23), (0.02, 0.23)]):
                lp[uv48].uv = uvc
            bm48.to_mesh(b48_mesh)
            bm48.free()
            b48_obj = bpy.data.objects.new("B48Obj", b48_mesh)
            bpy.context.collection.objects.link(b48_obj)
            b48_mat = bpy.data.materials.new("B48Mat")
            b48_obj.data.materials.append(b48_mat)
            get_node_by_type(ensure_material_node_tree(b48_mat).nodes, "BSDF_PRINCIPLED").inputs["Roughness"].default_value = 0.50
            _select_only([b48_obj], b48_obj)
            props.bake_margin = 0
            props.bake_make_roughness = True
            props.bake_in_image = f48_img
            props.bake_output_dir = str(tmp_dir / "bug48")
            assert baker.run_pbr_bake(bpy.context), f"Bake error: {props.baking_error}"
            props.bake_margin = 16
            mem48 = np.empty(256 * 256 * 4, dtype=np.float32)
            f48_img.pixels.foreach_get(mem48)
            arr48 = mem48.reshape((256, 256, 4))
            assert abs(float(arr48[192, 192, 0]) - 0.80) < 0.02, f"Bug #48 memory outside UV lost: {arr48[192, 192, 0]}"
            disk48_im = bpy.data.images.load(str(tmp_dir / "bug48" / "B48Obj_Roughness.png"), check_existing=False)
            disk48_buf = np.empty(256 * 256 * 4, dtype=np.float32)
            disk48_im.pixels.foreach_get(disk48_buf)
            disk48_arr = disk48_buf.reshape((256, 256, 4))
            bpy.data.images.remove(disk48_im, do_unlink=True)
            assert abs(float(disk48_arr[192, 192, 0]) - 0.80) < 0.02, f"Bug #48 disk outside UV lost: {disk48_arr[192, 192, 0]}"
            assert abs(float(disk48_arr[32, 32, 0]) - 0.50) < 0.02, f"Bug #48 inside UV mismatch: {disk48_arr[32, 32, 0]}"
            print(f"[PASS] Bug #48 verified: dirty FILE Reuse Image preserved outside=0.80 & baked inside={disk48_arr[32,32,0]:.3f}")

            # 23e. Bug #51: Renamed node keyframes survive Smart Cache -> Revert (including name collision)
            _reset_bake_flags("256")
            bpy.ops.mesh.primitive_plane_add(size=2.0, location=(8.0, 180.0, 0.0))
            b51_obj = bpy.context.active_object
            b51_obj.name = "B51Obj"
            b51_mat = bpy.data.materials.new("B51Mat")
            b51_obj.data.materials.append(b51_mat)
            nt51 = ensure_material_node_tree(b51_mat)
            val51 = nt51.nodes.new("ShaderNodeValue")
            val51.name = "KeyedScalar"
            val51.outputs[0].default_value = 0.20
            val51.outputs[0].keyframe_insert("default_value", frame=1)
            val51.outputs[0].default_value = 0.80
            val51.outputs[0].keyframe_insert("default_value", frame=10)
            nt51.links.new(val51.outputs[0], get_node_by_type(nt51.nodes, "BSDF_PRINCIPLED").inputs["Roughness"])

            bpy.context.scene.frame_set(1)
            _select_only([b51_obj], b51_obj)
            nt51.nodes.active = val51
            assert baker.cache_selected_node(bpy.context)
            assert baker.revert_cached_node(bpy.context)
            rev51 = nt51.nodes.active
            assert rev51.name == "KeyedScalar", f"Bug #51: reverted name was '{rev51.name}'"
            cb51 = nt51.animation_data.action.layers[0].strips[0].channelbags[0]
            assert len(cb51.fcurves) == 1, f"Bug #51: FCurve lost across nodes.remove ({len(cb51.fcurves)})"
            bpy.context.scene.frame_set(10)
            bpy.context.view_layer.update()
            assert abs(rev51.outputs[0].default_value - 0.80) < 1e-4, f"Bug #51: frame 10 val={rev51.outputs[0].default_value}"

            # Also verify collision case when another node already claimed "KeyedScalar" before Revert
            bpy.context.scene.frame_set(1)
            assert baker.cache_selected_node(bpy.context)
            blocker = nt51.nodes.new("ShaderNodeValue")
            blocker.name = "KeyedScalar"
            blocker.outputs[0].default_value = 0.11
            assert baker.revert_cached_node(bpy.context)
            rev51_col = nt51.nodes.active
            assert len(cb51.fcurves) == 1, f"Bug #51 collision: FCurve lost ({len(cb51.fcurves)})"
            bpy.context.scene.frame_set(10)
            bpy.context.view_layer.update()
            assert abs(rev51_col.outputs[0].default_value - 0.80) < 1e-4, (
                f"Bug #51 collision: frame 10 val={rev51_col.outputs[0].default_value}"
            )
            assert abs(blocker.outputs[0].default_value - 0.80) > 0.1, (
                f"Bug #51 collision: blocker node hijacked animation ({blocker.outputs[0].default_value})"
            )
            bpy.context.scene.frame_set(1)
            print("[PASS] Bug #51 verified: renamed keyed node restored name & animated evaluation (plus collision case)")

            # 23f. Bugs #52 & #53: Duplicate material across slots / High-to-Low & Diamond Mix Shader DAG
            _reset_bake_flags("256")
            bpy.ops.mesh.primitive_plane_add(size=2.0, location=(0.0, 190.0, 0.0))
            b52_obj = bpy.context.active_object
            b52_obj.name = "B52DupSlot"
            b52_mat = bpy.data.materials.new("B52Mat")
            get_node_by_type(ensure_material_node_tree(b52_mat).nodes, "BSDF_PRINCIPLED").inputs["Roughness"].default_value = 0.42
            b52_obj.data.materials.append(b52_mat)
            b52_obj.data.materials.append(b52_mat)
            _select_only([b52_obj], b52_obj)
            props.bake_make_roughness = True
            props.bake_make_normal = True
            props.bake_output_dir = str(tmp_dir / "bug52_slots")
            assert baker.run_pbr_bake(bpy.context), f"Bug #52 multi-slot failed: {props.baking_error}"
            px52_a = _load_pixel_mean(tmp_dir / "bug52_slots" / "B52DupSlot_Roughness.png", is_data=True)[0]
            assert abs(px52_a - 0.42) < 0.02

            # High-to-Low sharing one material across 2 High meshes
            bpy.ops.mesh.primitive_plane_add(size=2.0, location=(4.0, 190.0, 0.0))
            b52_low = bpy.context.active_object
            b52_low.name = "B52Low"
            b52_low.data.materials.append(bpy.data.materials.new("B52LowMat"))
            b52_hi_mat = bpy.data.materials.new("B52HiMat")
            get_node_by_type(ensure_material_node_tree(b52_hi_mat).nodes, "BSDF_PRINCIPLED").inputs["Roughness"].default_value = 0.61
            bpy.ops.mesh.primitive_plane_add(size=2.0, location=(4.0, 190.0, 0.1))
            b52_hi1 = bpy.context.active_object
            b52_hi1.data.materials.append(b52_hi_mat)
            bpy.ops.mesh.primitive_plane_add(size=2.0, location=(4.0, 190.0, 0.15))
            b52_hi2 = bpy.context.active_object
            b52_hi2.data.materials.append(b52_hi_mat)
            _select_only([b52_hi1, b52_hi2, b52_low], b52_low)
            props.bake_make_selected_to_active = True
            props.bake_make_selected_to_active_extrusion = 0.3
            props.bake_make_normal = False
            props.bake_output_dir = str(tmp_dir / "bug52_h2l")
            assert baker.run_pbr_bake(bpy.context), f"Bug #52 High-to-Low shared mat failed: {props.baking_error}"
            px52_b = _load_pixel_mean(tmp_dir / "bug52_h2l" / "B52Low_Roughness.png", is_data=True)[0]
            assert abs(px52_b - 0.61) < 0.02

            # Bug #53: Non-cyclic Diamond Mix Shader DAG
            _reset_bake_flags("256")
            bpy.ops.mesh.primitive_plane_add(size=2.0, location=(8.0, 190.0, 0.0))
            b53_obj = bpy.context.active_object
            b53_obj.name = "B53Diamond"
            b53_mat = bpy.data.materials.new("B53DiamondMat")
            b53_obj.data.materials.append(b53_mat)
            nt53 = ensure_material_node_tree(b53_mat)
            nt53.nodes.clear()
            o53 = nt53.nodes.new("ShaderNodeOutputMaterial")
            b53_1 = nt53.nodes.new("ShaderNodeBsdfPrincipled"); b53_1.inputs["Roughness"].default_value = 0.10
            b53_2 = nt53.nodes.new("ShaderNodeBsdfPrincipled"); b53_2.inputs["Roughness"].default_value = 0.30
            b53_3 = nt53.nodes.new("ShaderNodeBsdfPrincipled"); b53_3.inputs["Roughness"].default_value = 0.80
            mix53_a = nt53.nodes.new("ShaderNodeMixShader"); mix53_a.inputs["Fac"].default_value = 0.5  # 0.20
            mix53_b = nt53.nodes.new("ShaderNodeMixShader"); mix53_b.inputs["Fac"].default_value = 0.5  # 0.50
            mix53_f = nt53.nodes.new("ShaderNodeMixShader"); mix53_f.inputs["Fac"].default_value = 0.5  # 0.35
            nt53.links.new(b53_1.outputs["BSDF"], mix53_a.inputs[1])
            nt53.links.new(b53_2.outputs["BSDF"], mix53_a.inputs[2])
            nt53.links.new(mix53_a.outputs["Shader"], mix53_b.inputs[1])
            nt53.links.new(b53_3.outputs["BSDF"], mix53_b.inputs[2])
            nt53.links.new(mix53_a.outputs["Shader"], mix53_f.inputs[1])
            nt53.links.new(mix53_b.outputs["Shader"], mix53_f.inputs[2])
            nt53.links.new(mix53_f.outputs["Shader"], o53.inputs["Surface"])
            _select_only([b53_obj], b53_obj)
            props.bake_make_roughness = True
            props.bake_output_dir = str(tmp_dir / "bug53")
            assert baker.run_pbr_bake(bpy.context), f"Bug #53 diamond DAG rejected: {props.baking_error}"
            px53 = _load_pixel_mean(tmp_dir / "bug53" / "B53Diamond_Roughness.png", is_data=True)[0]
            assert abs(px53 - 0.35) < 0.02, f"Bug #53: expected 0.35, got {px53}"
            print(f"[PASS] Bugs #52 & #53 verified: multi-slot/H2L dedup ({px52_a:.2f},{px52_b:.2f}) & diamond MixShader ({px53:.3f})")

            # 23g. Bug #54: Scene bake.normal_space == OBJECT still produces tangent-space Normal + TANGENT NormalMap
            _reset_bake_flags("256")
            b54_mesh = bpy.data.meshes.new("B54RotMesh")
            bm54 = bmesh.new()
            uv54 = bm54.loops.layers.uv.new("UVMap")
            # Plane lying in XZ (vertices rotated 90 deg around X)
            v54 = [bm54.verts.new((-1, 0, -1)), bm54.verts.new((1, 0, -1)), bm54.verts.new((1, 0, 1)), bm54.verts.new((-1, 0, 1))]
            f54 = bm54.faces.new(v54)
            for lp, uvc in zip(f54.loops, [(0.05, 0.05), (0.95, 0.05), (0.95, 0.95), (0.05, 0.95)]):
                lp[uv54].uv = uvc
            bm54.normal_update()
            bm54.to_mesh(b54_mesh)
            bm54.free()
            b54_obj = bpy.data.objects.new("B54Obj", b54_mesh)
            bpy.context.collection.objects.link(b54_obj)
            b54_obj.location = (0.0, 200.0, 0.0)
            b54_mat = bpy.data.materials.new("B54Mat")
            b54_obj.data.materials.append(b54_mat)
            ensure_material_node_tree(b54_mat)
            _select_only([b54_obj], b54_obj)
            bpy.context.scene.render.bake.normal_space = "OBJECT"
            props.bake_make_normal = True
            props.bake_auto_set = True
            props.bake_output_dir = str(tmp_dir / "bug54")
            assert baker.run_pbr_bake(bpy.context), f"Bake error: {props.baking_error}"
            assert bpy.context.scene.render.bake.normal_space == "OBJECT"
            bpy.context.scene.render.bake.normal_space = "TANGENT"
            px54 = _load_pixel_mean(tmp_dir / "bug54" / "B54Obj_Normal.png", is_data=True)[:3]
            assert abs(px54[0] - 0.5) < 0.03 and abs(px54[1] - 0.5) < 0.03 and px54[2] > 0.95, (
                f"Bug #54: baked Object-space normal instead of Tangent-space {px54.tolist()}"
            )
            nmap54 = next(n for n in b54_obj.active_material.node_tree.nodes if n.type == "NORMAL_MAP")
            assert nmap54.space == "TANGENT"
            print(f"[PASS] Bug #54 verified: OBJECT normal_space isolated -> tangent PNG={np.round(px54,3).tolist()}")

            # 23h. Bugs #55, #56 & #57: Swapped slot material isolation, ORM auto-bake, & zero-map rejection
            _reset_bake_flags("256")
            bpy.ops.mesh.primitive_plane_add(size=2.0, location=(4.0, 200.0, 0.0))
            b55_obj = bpy.context.active_object
            b55_obj.name = "B55SwapObj"
            mat55_a = bpy.data.materials.new("Mat55Red")
            mat55_b = bpy.data.materials.new("Mat55Green")
            get_node_by_type(ensure_material_node_tree(mat55_a).nodes, "BSDF_PRINCIPLED").inputs["Base Color"].default_value = (0.9, 0.1, 0.1, 1.0)
            bsdf55_b = get_node_by_type(ensure_material_node_tree(mat55_b).nodes, "BSDF_PRINCIPLED")
            bsdf55_b.inputs["Base Color"].default_value = (0.1, 0.85, 0.1, 1.0)
            bsdf55_b.inputs["Roughness"].default_value = 0.62
            b55_obj.data.materials.append(mat55_a)

            _select_only([b55_obj], b55_obj)
            props.bake_make_color = True
            props.bake_auto_set = True
            props.bake_output_dir = str(tmp_dir / "bug55_a")
            assert baker.run_pbr_bake(bpy.context), f"Bake error: {props.baking_error}"
            assert baker.toggle_baked_material(bpy.context, b55_obj)
            assert b55_obj.material_slots[0].material == mat55_a

            # Swap slot 0 to Mat55Green -> immediate toggle must fail; baking Roughness must NOT inherit Mat55Red Color
            b55_obj.material_slots[0].material = mat55_b
            assert baker.toggle_baked_material(bpy.context, b55_obj) is False
            assert b55_obj.material_slots[0].material == mat55_b
            _reset_bake_flags("256")
            props.bake_make_roughness = True
            props.bake_auto_set = True
            props.bake_output_dir = str(tmp_dir / "bug55_b")
            assert baker.run_pbr_bake(bpy.context), f"Bake error: {props.baking_error}"
            b55_baked_bsdf = get_node_by_type(b55_obj.active_material.node_tree.nodes, "BSDF_PRINCIPLED")
            assert not b55_baked_bsdf.inputs["Base Color"].is_linked, "Bug #55: Mat55Red Color leaked into Mat55Green baked mat!"
            assert b55_baked_bsdf.inputs["Roughness"].is_linked
            assert baker.toggle_baked_material(bpy.context, b55_obj)
            assert b55_obj.material_slots[0].material == mat55_b

            # Bug #56: ORM with R=ao, G=roughness, B=metallic while bake_make_ao=False
            _reset_bake_flags("256")
            bpy.ops.mesh.primitive_plane_add(size=2.0, location=(8.0, 200.0, 20.0))
            b56_obj = bpy.context.active_object
            b56_obj.name = "B56OrmObj"
            b56_mat = bpy.data.materials.new("B56Mat")
            b56_obj.data.materials.append(b56_mat)
            bsdf56 = get_node_by_type(ensure_material_node_tree(b56_mat).nodes, "BSDF_PRINCIPLED")
            bsdf56.inputs["Roughness"].default_value = 0.50
            bsdf56.inputs["Metallic"].default_value = 0.75
            _select_only([b56_obj], b56_obj)
            props.bake_make_roughness = True
            props.bake_make_metallic = True
            props.bake_make_ao = False
            props.bake_combine_channels = True
            props.bake_red_channel = "ao"
            props.bake_green_channel = "roughness"
            props.bake_blue_channel = "metallic"
            props.bake_output_dir = str(tmp_dir / "bug56")
            assert baker.run_pbr_bake(bpy.context), f"Bake error: {props.baking_error}"
            orm56 = _load_pixel_mean(tmp_dir / "bug56" / "B56OrmObj_R-ao-G-roughness-B-metallic.png", is_data=True)[:3]
            assert orm56[0] > 0.95 and abs(orm56[1] - 0.50) < 0.02 and abs(orm56[2] - 0.75) < 0.02, (
                f"Bug #56: unbaked AO wrote {orm56.tolist()} instead of (1.0, 0.50, 0.75)"
            )
            assert not (tmp_dir / "bug56" / "B56OrmObj_AO.png").exists(), "Unexpected standalone AO file written"

            # Bug #57: Zero maps enabled -> returns False & never auto-assigns empty material
            _reset_bake_flags("256")
            props.bake_auto_set = True
            props.bake_output_dir = str(tmp_dir / "bug57")
            assert baker.run_pbr_bake(bpy.context) is False
            assert props.baking_error
            assert not (tmp_dir / "bug57").exists() or not any((tmp_dir / "bug57").iterdir())
            assert b56_obj.active_material == b56_mat
            print(f"[PASS] Bugs #55, #56 & #57 verified: slot swap isolation, ORM auto-AO={np.round(orm56,3).tolist()}, 0-map reject")

            # 23i. Bugs #58 & #63: General Vector Smart Cache & Duplicate Same-Name Group Outputs
            _reset_bake_flags("256")
            bpy.ops.mesh.primitive_plane_add(size=2.0, location=(0.0, 210.0, 0.0))
            b58_obj = bpy.context.active_object
            b58_obj.name = "B58VecObj"
            b58_mat = bpy.data.materials.new("B58VecMat")
            b58_obj.data.materials.append(b58_mat)
            nt58 = ensure_material_node_tree(b58_mat)
            nt58.nodes.clear()
            out58 = nt58.nodes.new("ShaderNodeOutputMaterial")
            comb58 = nt58.nodes.new("ShaderNodeCombineXYZ")
            comb58.inputs["X"].default_value = 0.0
            comb58.inputs["Y"].default_value = 0.0
            comb58.inputs["Z"].default_value = 0.25
            vlen58 = nt58.nodes.new("ShaderNodeVectorMath")
            vlen58.operation = "LENGTH"
            nt58.links.new(comb58.outputs["Vector"], vlen58.inputs[0])
            nt58.links.new(vlen58.outputs["Value"], out58.inputs["Surface"])

            _select_only([b58_obj], b58_obj)
            nt58.nodes.active = comb58
            assert baker.cache_selected_node(bpy.context)
            vec_mean_len = _probe_emit(b58_obj, b58_mat)[0]
            assert abs(vec_mean_len - 0.25) < 0.02, f"Bug #58: vector length changed 0.25 -> {vec_mean_len}"
            assert baker.revert_cached_node(bpy.context)

            # Negative HDR vector (-0.5, 0.25, -2.0) -> expected length ~2.0767
            comb58_rev = nt58.nodes.active
            comb58_rev.inputs["X"].default_value = -0.5
            comb58_rev.inputs["Y"].default_value = 0.25
            comb58_rev.inputs["Z"].default_value = -2.0
            assert baker.cache_selected_node(bpy.context)
            neg_vec_len = _probe_emit(b58_obj, b58_mat)[0]
            assert abs(neg_vec_len - 2.076656) < 0.03, f"Bug #58 negative HDR vec len={neg_vec_len}"

            # Bug #63: Group with two outputs both named "Mask" (0.20 & 0.80)
            bpy.ops.mesh.primitive_plane_add(size=2.0, location=(4.0, 210.0, 0.0))
            b63_obj = bpy.context.active_object
            b63_obj.name = "B63Obj"
            b63_mat = bpy.data.materials.new("B63Mat")
            b63_obj.data.materials.append(b63_mat)
            nt63 = ensure_material_node_tree(b63_mat)
            bsdf63 = get_node_by_type(nt63.nodes, "BSDF_PRINCIPLED")
            ng63 = bpy.data.node_groups.new("B63DupMaskNG", "ShaderNodeTree")
            ng63.interface.new_socket("Mask", in_out="OUTPUT", socket_type="NodeSocketFloat")
            ng63.interface.new_socket("Mask", in_out="OUTPUT", socket_type="NodeSocketFloat")
            g63_out = ng63.nodes.new("NodeGroupOutput")
            v63_0 = ng63.nodes.new("ShaderNodeValue"); v63_0.outputs[0].default_value = 0.20
            v63_1 = ng63.nodes.new("ShaderNodeValue"); v63_1.outputs[0].default_value = 0.80
            ng63.links.new(v63_0.outputs[0], g63_out.inputs[0])
            ng63.links.new(v63_1.outputs[0], g63_out.inputs[1])
            gn63 = nt63.nodes.new("ShaderNodeGroup")
            gn63.node_tree = ng63
            nt63.links.new(gn63.outputs[0], bsdf63.inputs["Roughness"])
            nt63.links.new(gn63.outputs[1], bsdf63.inputs["Metallic"])

            _select_only([b63_obj], b63_obj)
            nt63.nodes.active = gn63
            assert baker.cache_selected_node(bpy.context)
            cwrap63 = nt63.nodes.active
            assert bsdf63.inputs["Roughness"].links[0].from_socket == cwrap63.outputs[0]
            assert bsdf63.inputs["Metallic"].links[0].from_socket == cwrap63.outputs[1], "Bug #63: collapsed onto output[0]!"
            assert baker.revert_cached_node(bpy.context)
            rev63 = nt63.nodes.active
            assert bsdf63.inputs["Roughness"].links[0].from_socket == rev63.outputs[0]
            assert bsdf63.inputs["Metallic"].links[0].from_socket == rev63.outputs[1], "Bug #63: revert dropped 2nd link!"
            print(f"[PASS] Bugs #58 & #63 verified: vector len={vec_mean_len:.3f}/{neg_vec_len:.3f} & same-name outputs preserved")

            # 23j. Bug #62: Nested & Multi-Instance NodeGroup Smart Cache via space.path (+ detached failure safety)
            _reset_bake_flags("256")
            bpy.ops.mesh.primitive_plane_add(size=2.0, location=(0.0, 220.0, 0.0))
            b62_obj = bpy.context.active_object
            b62_obj.name = "B62Obj"
            b62_mat = bpy.data.materials.new("B62Mat")
            b62_obj.data.materials.append(b62_mat)
            nt62 = ensure_material_node_tree(b62_mat)
            nt62.nodes.clear()
            out62 = nt62.nodes.new("ShaderNodeOutputMaterial")

            mul_ng = bpy.data.node_groups.new("B62MulNG", "ShaderNodeTree")
            mul_ng.interface.new_socket("Val", in_out="INPUT", socket_type="NodeSocketFloat")
            mul_ng.interface.new_socket("Out", in_out="OUTPUT", socket_type="NodeSocketFloat")
            mg_in = mul_ng.nodes.new("NodeGroupInput")
            mg_out = mul_ng.nodes.new("NodeGroupOutput")
            mg_math = mul_ng.nodes.new("ShaderNodeMath")
            mg_math.name = "InnerMul"
            mg_math.operation = "MULTIPLY"
            mg_math.inputs[1].default_value = 1.0
            mul_ng.links.new(mg_in.outputs[0], mg_math.inputs[0])
            mul_ng.links.new(mg_math.outputs["Value"], mg_out.inputs[0])

            g62_1 = nt62.nodes.new("ShaderNodeGroup"); g62_1.name = "Inst1"; g62_1.node_tree = mul_ng; g62_1.inputs[0].default_value = 0.20
            g62_2 = nt62.nodes.new("ShaderNodeGroup"); g62_2.name = "Inst2"; g62_2.node_tree = mul_ng; g62_2.inputs[0].default_value = 0.80
            nt62.links.new(g62_2.outputs[0], out62.inputs["Surface"])

            area62 = bpy.context.screen.areas[0]
            prev_area_type = area62.type
            try:
                area62.type = "NODE_EDITOR"
                sp62 = area62.spaces.active
                sp62.tree_type = "ShaderNodeTree"
                sp62.path.start(nt62)
                sp62.path.append(mul_ng, node=g62_2)
                mul_ng.nodes.active = mg_math

                _select_only([b62_obj], b62_obj)
                with bpy.context.temp_override(area=area62, space_data=sp62):
                    assert baker.cache_selected_node(bpy.context)
                assert g62_2.node_tree != mul_ng, "Bug #62: failed to isolate shared instance before caching!"
                assert mul_ng.nodes.get("InnerMul") is not None and g62_1.node_tree == mul_ng
                val62_inst2 = _probe_emit(b62_obj, b62_mat)[0]
                assert abs(val62_inst2 - 0.80) < 0.02, f"Bug #62: cached Inst1(0.20) into Inst2 -> got {val62_inst2}"

                # 2-level nested Outer -> Inner Smart Cache
                inner62_2 = bpy.data.node_groups.new("B62DeepInner", "ShaderNodeTree")
                inner62_2.interface.new_socket("Val", in_out="INPUT", socket_type="NodeSocketFloat")
                inner62_2.interface.new_socket("Out", in_out="OUTPUT", socket_type="NodeSocketFloat")
                di_in = inner62_2.nodes.new("NodeGroupInput")
                di_out = inner62_2.nodes.new("NodeGroupOutput")
                di_math = inner62_2.nodes.new("ShaderNodeMath"); di_math.operation = "MULTIPLY"; di_math.inputs[1].default_value = 1.0
                inner62_2.links.new(di_in.outputs[0], di_math.inputs[0])
                inner62_2.links.new(di_math.outputs["Value"], di_out.inputs[0])

                outer62_2 = bpy.data.node_groups.new("B62Outer", "ShaderNodeTree")
                outer62_2.interface.new_socket("Val", in_out="INPUT", socket_type="NodeSocketFloat")
                outer62_2.interface.new_socket("Out", in_out="OUTPUT", socket_type="NodeSocketFloat")
                do_in = outer62_2.nodes.new("NodeGroupInput")
                do_out = outer62_2.nodes.new("NodeGroupOutput")
                do_inner = outer62_2.nodes.new("ShaderNodeGroup"); do_inner.name = "DeepNode"; do_inner.node_tree = inner62_2
                outer62_2.links.new(do_in.outputs[0], do_inner.inputs[0])
                outer62_2.links.new(do_inner.outputs[0], do_out.inputs[0])

                g62_outer = nt62.nodes.new("ShaderNodeGroup"); g62_outer.name = "OuterRoot"; g62_outer.node_tree = outer62_2
                g62_outer.inputs[0].default_value = 0.66
                nt62.links.new(g62_outer.outputs[0], out62.inputs["Surface"])

                sp62.path.start(nt62)
                sp62.path.append(outer62_2, node=g62_outer)
                sp62.path.append(inner62_2, node=do_inner)
                inner62_2.nodes.active = di_math
                _select_only([b62_obj], b62_obj)
                with bpy.context.temp_override(area=area62, space_data=sp62):
                    assert baker.cache_selected_node(bpy.context), "Bug #62: 2-level nested Smart Cache failed!"
                val62_nested = _probe_emit(b62_obj, b62_mat)[0]
                assert abs(val62_nested - 0.66) < 0.02, f"Bug #62 2-level nested got {val62_nested}"

                # Detached/unresolvable group must fail BEFORE creating any 0-user Cache node group
                detached_ng = bpy.data.node_groups.new("B62DetachedNG", "ShaderNodeTree")
                detached_ng.interface.new_socket("Out", in_out="OUTPUT", socket_type="NodeSocketFloat")
                det_v = detached_ng.nodes.new("ShaderNodeValue"); det_v.outputs[0].default_value = 0.5
                det_o = detached_ng.nodes.new("NodeGroupOutput")
                detached_ng.links.new(det_v.outputs[0], det_o.inputs[0])
                detached_ng.nodes.active = det_v
                sp62.path.start(detached_ng)
                cache_ng_before = {g.name for g in bpy.data.node_groups if g.name.startswith("Cache")}
                with bpy.context.temp_override(area=area62, space_data=sp62):
                    assert baker.cache_selected_node(bpy.context) is False
                cache_ng_after = {g.name for g in bpy.data.node_groups if g.name.startswith("Cache")}
                assert cache_ng_after == cache_ng_before, (
                    f"Bug #62: leaked orphan cache groups {cache_ng_after - cache_ng_before}"
                )
            finally:
                area62.type = prev_area_type
            print(f"[PASS] Bug #62 verified: multi-instance={val62_inst2:.3f}, 2-level nested={val62_nested:.3f}, 0 orphans on error")

            # 23k. Bug #64: Batch bake restores multi-selection, active object, EDIT mode, and per-material active nodes
            _reset_bake_flags("256")
            bpy.ops.mesh.primitive_plane_add(size=2.0, location=(0.0, 230.0, 0.0))
            b64_o1 = bpy.context.active_object
            b64_o1.name = "B64EditObj1"
            b64_m1 = bpy.data.materials.new("B64Mat1")
            b64_o1.data.materials.append(b64_m1)
            nt64_1 = ensure_material_node_tree(b64_m1)
            bsdf64_1 = get_node_by_type(nt64_1.nodes, "BSDF_PRINCIPLED")
            bsdf64_1.inputs["Roughness"].default_value = 0.22
            nt64_1.nodes.active = bsdf64_1

            bpy.ops.mesh.primitive_plane_add(size=2.0, location=(4.0, 230.0, 0.0))
            b64_o2 = bpy.context.active_object
            b64_o2.name = "B64EditObj2"
            b64_m2 = bpy.data.materials.new("B64Mat2")
            b64_o2.data.materials.append(b64_m2)
            nt64_2 = ensure_material_node_tree(b64_m2)
            bsdf64_2 = get_node_by_type(nt64_2.nodes, "BSDF_PRINCIPLED")
            bsdf64_2.inputs["Roughness"].default_value = 0.77
            nt64_2.nodes.active = bsdf64_2

            _select_only([b64_o1, b64_o2], b64_o1)
            bpy.ops.object.mode_set(mode="EDIT")
            props.bake_make_roughness = True
            props.bake_output_dir = str(tmp_dir / "bug64")
            assert baker.run_pbr_bake(bpy.context), f"Bug #64 bake failed: {props.baking_error}"
            assert set(bpy.context.selected_objects) == {b64_o1, b64_o2}, (
                f"Bug #64: selection lost {[o.name for o in bpy.context.selected_objects]}"
            )
            assert bpy.context.active_object == b64_o1
            assert b64_o1.mode == "EDIT" and b64_o2.mode == "EDIT", f"Bug #64: modes={b64_o1.mode}, {b64_o2.mode}"
            assert nt64_1.nodes.active == bsdf64_1 and nt64_2.nodes.active == bsdf64_2, (
                f"Bug #64: active nodes lost ({nt64_1.nodes.active}, {nt64_2.nodes.active})"
            )
            bpy.ops.object.mode_set(mode="OBJECT")
            print("[PASS] Bug #64 verified: multi-selection, EDIT mode, and per-material active nodes restored")

            # 23l. Bug #68: Reuse Image preserves dirty TILED UDIM pixels outside UV across colorspace switch
            _reset_bake_flags("256")
            src68_dir = tmp_dir / "udim68_src"
            src68_dir.mkdir(parents=True, exist_ok=True)
            for tnum, init_val in ((1001, 0.20), (1002, 0.30)):
                ti_tmp = bpy.data.images.new(f"__init68_{tnum}", 256, 256, alpha=False)
                ti_tmp.pixels[:] = [init_val, init_val, init_val, 1.0] * (256 * 256)
                ti_tmp.save_render(filepath=str(src68_dir / f"reuse.{tnum}.png"), scene=bpy.context.scene)
                bpy.data.images.remove(ti_tmp, do_unlink=True)
            u68_img = bpy.data.images.load(str(src68_dir / "reuse.1001.png"), check_existing=False)
            u68_img.source = "TILED"
            u68_img.tiles.new(tile_number=1002)
            u68_img.reload()
            u68_img.colorspace_settings.name = "sRGB"
            # Paint dirty pixels across tile 1001 in memory (0.80)
            u68_img.pixels[:] = [0.80, 0.80, 0.80, 1.0] * (256 * 256)
            assert u68_img.is_dirty

            b68_mesh = bpy.data.meshes.new("B68Mesh")
            bm68 = bmesh.new()
            uv68 = bm68.loops.layers.uv.new("UVMap")
            v68 = [bm68.verts.new((-1, -1, 0)), bm68.verts.new((1, -1, 0)), bm68.verts.new((1, 1, 0)), bm68.verts.new((-1, 1, 0))]
            f68 = bm68.faces.new(v68)
            for lp, uvc in zip(f68.loops, [(0.02, 0.02), (0.23, 0.02), (0.23, 0.23), (0.02, 0.23)]):
                lp[uv68].uv = uvc
            bm68.to_mesh(b68_mesh)
            bm68.free()
            b68_obj = bpy.data.objects.new("B68Obj", b68_mesh)
            bpy.context.collection.objects.link(b68_obj)
            b68_mat = bpy.data.materials.new("B68Mat")
            b68_obj.data.materials.append(b68_mat)
            get_node_by_type(ensure_material_node_tree(b68_mat).nodes, "BSDF_PRINCIPLED").inputs["Roughness"].default_value = 0.50

            _select_only([b68_obj], b68_obj)
            props.bake_half_res_grayscale = False
            props.bake_margin = 0
            props.udim_baking = True
            props.udim_count = 2
            props.bake_make_roughness = True
            props.bake_in_image = u68_img
            props.bake_output_dir = str(tmp_dir / "bug68")
            assert baker.run_pbr_bake(bpy.context), f"Bug #68 bake failed: {props.baking_error}"
            props.bake_margin = 16
            mem68 = np.empty(256 * 256 * 4, dtype=np.float32)
            u68_img.pixels.foreach_get(mem68)
            mem68_arr = mem68.reshape((256, 256, 4))
            assert abs(float(mem68_arr[128, 128, 0]) - 0.80) < 0.02, f"Bug #68 mem center lost: {mem68_arr[128, 128, 0]}"
            disk68_1001 = bpy.data.images.load(str(tmp_dir / "bug68" / "B68Obj_Roughness.1001.png"), check_existing=False)
            disk68_2 = bpy.data.images.load(str(tmp_dir / "bug68" / "B68Obj_Roughness.1002.png"), check_existing=False)
            d68_buf1 = np.empty(256 * 256 * 4, dtype=np.float32)
            disk68_1001.pixels.foreach_get(d68_buf1)
            d68_arr1 = d68_buf1.reshape((256, 256, 4))
            d68_2_mean = float(_image_pixel_mean(disk68_2)[0])
            bpy.data.images.remove(disk68_1001, do_unlink=True)
            bpy.data.images.remove(disk68_2, do_unlink=True)
            assert abs(float(d68_arr1[128, 128, 0]) - 0.80) < 0.02, f"Bug #68 disk center lost: {d68_arr1[128, 128, 0]}"
            assert abs(float(d68_arr1[32, 32, 0]) - 0.50) < 0.02, f"Bug #68 inside UV mismatch: {d68_arr1[32, 32, 0]}"
            assert abs(d68_2_mean - 0.30) < 0.02, f"Bug #68 tile 1002 altered: {d68_2_mean}"
            print(f"[PASS] Bug #68 verified: UDIM TILED Reuse Image preserved center=0.80 & tile1002={d68_2_mean:.3f}")

            # 23m. Bug #69: Swapped material on same slot writes non-colliding PNG without overwriting old material's PNG
            _reset_bake_flags("256")
            bpy.ops.mesh.primitive_plane_add(size=2.0, location=(10.0, 230.0, 0.0))
            o69 = bpy.context.active_object
            o69.name = "SlotSwapFileObj69"
            mat69_a = bpy.data.materials.new("Mat69A")
            mat69_b = bpy.data.materials.new("Mat69B")
            get_node_by_type(ensure_material_node_tree(mat69_a).nodes, "BSDF_PRINCIPLED").inputs["Roughness"].default_value = 0.21
            get_node_by_type(ensure_material_node_tree(mat69_b).nodes, "BSDF_PRINCIPLED").inputs["Roughness"].default_value = 0.79
            o69.data.materials.append(mat69_a)

            dir69 = tmp_dir / "bug69"
            _select_only([o69], o69)
            props.bake_make_roughness = True
            props.bake_auto_set = True
            props.bake_output_dir = str(dir69)
            assert baker.run_pbr_bake(bpy.context)
            file69_a = Path(str(o69.active_material["bp_baked_file_Roughness"]))
            assert baker.toggle_baked_material(bpy.context, o69)
            o69.material_slots[0].material = mat69_b
            assert baker.run_pbr_bake(bpy.context)
            file69_b = Path(str(o69.active_material["bp_baked_file_Roughness"]))
            assert file69_a != file69_b, "Bug #69: MatB overwrote MatA's filename!"
            assert abs(float(_load_pixel_mean(file69_a, is_data=True)[0]) - 0.21) < 0.02
            assert abs(float(_load_pixel_mean(file69_b, is_data=True)[0]) - 0.79) < 0.02
            print(f"[PASS] Bug #69 verified: distinct slot-history PNGs kept ({file69_a.name} vs {file69_b.name})")

            # 23n. Bug #70: Batch bake with later failing object never overwrites earlier object's existing PNG
            _reset_bake_flags("256")
            bpy.ops.mesh.primitive_plane_add(size=2.0, location=(14.0, 230.0, 0.0))
            o70_a = bpy.context.active_object
            o70_a.name = "BatchPreValA"
            m70_a = bpy.data.materials.new("Mat70A")
            o70_a.data.materials.append(m70_a)
            bsdf70_a = get_node_by_type(ensure_material_node_tree(m70_a).nodes, "BSDF_PRINCIPLED")
            bsdf70_a.inputs["Roughness"].default_value = 0.25

            dir70 = tmp_dir / "bug70"
            _select_only([o70_a], o70_a)
            props.bake_make_roughness = True
            props.bake_output_dir = str(dir70)
            assert baker.run_pbr_bake(bpy.context)
            p70 = dir70 / "BatchPreValA_Roughness.png"
            assert abs(float(_load_pixel_mean(p70, is_data=True)[0]) - 0.25) < 0.02

            bpy.ops.mesh.primitive_plane_add(size=2.0, location=(18.0, 230.0, 0.0))
            o70_b = bpy.context.active_object
            o70_b.name = "BatchPreValB"
            m70_b = bpy.data.materials.new("Mat70B")
            o70_b.data.materials.append(m70_b)
            t70_b = ensure_material_node_tree(m70_b)
            add_sh = t70_b.nodes.new("ShaderNodeAddShader")
            t70_b.links.new(add_sh.outputs["Shader"], get_node_by_type(t70_b.nodes, "OUTPUT_MATERIAL").inputs["Surface"])

            bsdf70_a.inputs["Roughness"].default_value = 0.75
            _select_only([o70_a, o70_b], o70_b)
            assert baker.run_pbr_bake(bpy.context) is False
            assert abs(float(_load_pixel_mean(p70, is_data=True)[0]) - 0.25) < 0.02, (
                "Bug #70: failing batch overwrote Object A's prior PNG!"
            )
            print("[PASS] Bug #70 verified: failed batch pre-validated all shaders before writing any PNG")

            # 23o. Bug #73: Smart Cache -> Revert preserves image_user, full RGB Curves, custom props, parent Frame & exact coords
            _reset_bake_flags("256")
            bpy.ops.mesh.primitive_plane_add(size=2.0, location=(0.0, 240.0, 0.0))
            o73 = bpy.context.active_object
            o73.name = "CacheRoundTrip73"
            m73 = bpy.data.materials.new("CacheRoundTripMat73")
            o73.data.materials.append(m73)
            t73 = ensure_material_node_tree(m73)
            bsdf73 = get_node_by_type(t73.nodes, "BSDF_PRINCIPLED")
            frm73 = t73.nodes.new("NodeFrame")
            frm73.location = (800.0, 400.0)

            img73 = bpy.data.images.new("__src73", 32, 32)
            img73.pixels[:] = [0.4, 0.5, 0.6, 1.0] * (32 * 32)
            tex73 = t73.nodes.new("ShaderNodeTexImage")
            tex73.image = img73
            tex73.image_user.frame_offset = 7
            tex73.image_user.use_cyclic = True
            tex73["import_tag"] = "map-A"
            tex73.parent = frm73
            tex73.location = (35.0, -50.0)
            t73.links.new(tex73.outputs["Color"], bsdf73.inputs["Base Color"])

            curv73 = t73.nodes.new("ShaderNodeRGBCurve")
            curv73.mapping.black_level = (0.21, 0.34, 0.42)
            curv73.mapping.white_level = (0.80, 0.75, 0.70)
            curv73.mapping.update()
            t73.links.new(curv73.outputs["Color"], bsdf73.inputs["Emission Color"])

            _select_only([o73], o73)
            for node73 in (tex73, curv73):
                t73.nodes.active = node73
                assert baker.cache_selected_node(bpy.context)
                assert baker.revert_cached_node(bpy.context)
            # Re-fetch reverted Image & Curve nodes
            rev_tex73 = next(n for n in t73.nodes if n.type == "TEX_IMAGE")
            rev_curv73 = next(n for n in t73.nodes if n.type == "CURVE_RGB")
            assert rev_tex73.image_user.frame_offset == 7 and rev_tex73.image_user.use_cyclic is True
            assert rev_tex73.get("import_tag") == "map-A"
            assert rev_tex73.parent == frm73
            assert abs(rev_tex73.location.x - 35.0) < 0.1 and abs(rev_tex73.location.y + 50.0) < 0.1
            assert abs(rev_tex73.location_absolute.x - 835.0) < 0.5 and abs(rev_tex73.location_absolute.y - 350.0) < 0.5
            assert abs(rev_curv73.mapping.black_level[0] - 0.21) < 1e-3 and abs(rev_curv73.mapping.white_level[2] - 0.70) < 1e-3
            print("[PASS] Bug #73 verified: Smart Cache -> Revert kept image_user, RGB levels, custom IDProp, Frame & coords")

            # 23p. Bug #84: Object rename keeps baked toggle history & prevents another object stealing old name
            _reset_bake_flags("256")
            bpy.ops.mesh.primitive_plane_add(size=2.0, location=(4.0, 240.0, 0.0))
            o84 = bpy.context.active_object
            o84.name = "OldName84"
            m84 = bpy.data.materials.new("ProcMat84")
            o84.data.materials.append(m84)
            ensure_material_node_tree(m84)
            _select_only([o84], o84)
            props.bake_make_color = True
            props.bake_auto_set = True
            props.bake_output_dir = str(tmp_dir / "bug84")
            assert baker.run_pbr_bake(bpy.context)
            baked84 = o84.active_material
            o84.name = "Renamed84"
            assert baker.toggle_baked_material(bpy.context, o84) and o84.active_material == m84
            assert baker.toggle_baked_material(bpy.context, o84) and o84.active_material == baked84

            bpy.ops.mesh.primitive_plane_add(size=2.0, location=(8.0, 240.0, 0.0))
            impostor84 = bpy.context.active_object
            impostor84.name = "OldName84"
            impostor84.data.materials.append(m84)
            assert baker.toggle_baked_material(bpy.context, impostor84) is False
            print("[PASS] Bug #84 verified: baked ownership pinned to Object datablock across renames")

            # 23q. Bugs #85 & #86 & #87: Reuse Image strict res/tile check, Float AO Pre-Cache HDR > 1.0, & UDIM ORM internal paths
            _reset_bake_flags("256")
            bpy.ops.mesh.primitive_plane_add(size=2.0, location=(12.0, 240.0, 0.0))
            o85 = bpy.context.active_object
            o85.name = "ValReuse85"
            m85 = bpy.data.materials.new("Mat85")
            o85.data.materials.append(m85)
            ensure_material_node_tree(m85)
            _select_only([o85], o85)

            bad_res_img = bpy.data.images.new("__bad_res_85", 32, 64)
            props.bake_make_color = True
            props.bake_name_template = "{obj}_{map}_{res}"
            props.bake_in_image = bad_res_img
            props.bake_output_dir = str(tmp_dir / "bug85_res")
            assert baker.run_pbr_bake(bpy.context) is False

            bad_udim_img = bpy.data.images.new("__bad_udim_85", 256, 256, tiled=True)
            props.udim_baking = True
            props.udim_count = 2
            props.bake_in_image = bad_udim_img
            props.bake_output_dir = str(tmp_dir / "bug85_udim")
            assert baker.run_pbr_bake(bpy.context) is False

            # Bug #86: 1-Pass AO Pre-Cache HDR Emission > 1.0 (AO + 3.0)
            _reset_bake_flags("256")
            m86 = bpy.data.materials.new("HDRAOPreCache86")
            t86 = ensure_material_node_tree(m86)
            bsdf86 = get_node_by_type(t86.nodes, "BSDF_PRINCIPLED")
            bsdf86.inputs["Emission Color"].default_value = (1.0, 1.0, 1.0, 1.0)
            g86_nt = bpy.data.node_groups.new("HDR_AO_Grp86", "ShaderNodeTree")
            g86_nt.interface.new_socket("Val", in_out="OUTPUT", socket_type="NodeSocketFloat")
            g86_ao = g86_nt.nodes.new("ShaderNodeAmbientOcclusion")
            g86_add = g86_nt.nodes.new("ShaderNodeMath"); g86_add.operation = "ADD"; g86_add.inputs[1].default_value = 3.0
            g86_out = g86_nt.nodes.new("NodeGroupOutput")
            g86_nt.links.new(g86_ao.outputs["AO"], g86_add.inputs[0])
            g86_nt.links.new(g86_add.outputs["Value"], g86_out.inputs[0])
            g86_node = t86.nodes.new("ShaderNodeGroup"); g86_node.node_tree = g86_nt
            t86.links.new(g86_node.outputs["Val"], bsdf86.inputs["Emission Strength"])
            o85.data.materials[0] = m86
            props.bake_precache_ao_bevel = True
            props.bake_image_format = "OPEN_EXR"
            props.bake_make_emission = True
            props.bake_output_dir = str(tmp_dir / "bug86")
            assert baker.run_pbr_bake(bpy.context), f"Bug #86 bake failed: {props.baking_error}"
            hdr86_val = float(_load_pixel_mean(tmp_dir / "bug86" / "ValReuse85_EmissionStrength.exr", is_data=True)[0])
            assert hdr86_val > 3.5, f"Bug #86: AO pre-cache clamped HDR Emission Strength to {hdr86_val}!"

            # Bug #87: UDIM ORM-only with template "{obj}" preserves distinct R/G channels
            _reset_bake_flags("256")
            m87 = bpy.data.materials.new("Mat87ORM")
            bsdf87 = get_node_by_type(ensure_material_node_tree(m87).nodes, "BSDF_PRINCIPLED")
            bsdf87.inputs["Roughness"].default_value = 0.23
            bsdf87.inputs["Metallic"].default_value = 0.78
            o85.data.materials[0] = m87
            props.bake_name_template = "{obj}"
            props.udim_baking = True
            props.udim_count = 2
            props.bake_combine_channels = True
            props.bake_red_channel = "roughness"
            props.bake_green_channel = "metallic"
            props.bake_blue_channel = "none"
            props.bake_output_dir = str(tmp_dir / "bug87")
            assert baker.run_pbr_bake(bpy.context), f"Bug #87 bake failed: {props.baking_error}"
            orm87_rgb = _load_pixel_mean(tmp_dir / "bug87" / "ValReuse85.1001.png", is_data=True)[:3]
            assert abs(float(orm87_rgb[0]) - 0.23) < 0.02 and abs(float(orm87_rgb[1]) - 0.78) < 0.02, (
                f"Bug #87: UDIM ORM channels overwrote each other -> {orm87_rgb.tolist()}"
            )
            print(f"[PASS] Bugs #85, #86 & #87 verified: Reuse validation, HDR Pre-Cache ({hdr86_val:.2f}), & UDIM ORM ({np.round(orm87_rgb,2).tolist()})")

            # 23r. Bugs #88, #89 & #90: Muted links ignored/restored, Bump Height baked, & stale UDIM cleanup
            _reset_bake_flags("256")
            bpy.ops.mesh.primitive_plane_add(size=2.0, location=(16.0, 240.0, 0.0))
            o88 = bpy.context.active_object
            o88.name = "MutedBumpObj88"
            m88 = bpy.data.materials.new("MutedBumpMat88")
            o88.data.materials.append(m88)
            t88 = ensure_material_node_tree(m88)
            bsdf88 = get_node_by_type(t88.nodes, "BSDF_PRINCIPLED")
            out88 = get_node_by_type(t88.nodes, "OUTPUT_MATERIAL")
            bsdf88.inputs["Roughness"].default_value = 0.23
            val88 = t88.nodes.new("ShaderNodeValue"); val88.outputs[0].default_value = 0.79
            r_lk88 = t88.links.new(val88.outputs[0], bsdf88.inputs["Roughness"])
            r_lk88.is_muted = True

            tc88 = t88.nodes.new("ShaderNodeTexCoord")
            sep88 = t88.nodes.new("ShaderNodeSeparateXYZ")
            bmp88 = t88.nodes.new("ShaderNodeBump")
            t88.links.new(tc88.outputs["UV"], sep88.inputs["Vector"])
            t88.links.new(sep88.outputs["X"], bmp88.inputs["Height"])
            t88.links.new(bmp88.outputs["Normal"], bsdf88.inputs["Normal"])

            _select_only([o88], o88)
            props.bake_half_res_grayscale = False
            props.bake_make_roughness = True
            props.bake_make_height = True
            props.bake_output_dir = str(tmp_dir / "bug88_89")
            assert baker.run_pbr_bake(bpy.context), f"Bug #88/#89 bake failed: {props.baking_error}"
            r88_px = float(_load_pixel_mean(tmp_dir / "bug88_89" / "MutedBumpObj88_Roughness.png", is_data=True)[0])
            h89_px = float(_load_pixel_mean(tmp_dir / "bug88_89" / "MutedBumpObj88_Height.png", is_data=True)[0])
            assert abs(r88_px - 0.23) < 0.02, f"Bug #88: muted Roughness link used ({r88_px})!"
            assert abs(h89_px - 0.50) < 0.03, f"Bug #89: Bump.Height not baked ({h89_px})!"

            # Muted Surface link must remain muted after bake
            surf_lk88 = out88.inputs["Surface"].links[0]
            surf_lk88.is_muted = True
            props.bake_make_height = False
            assert baker.run_pbr_bake(bpy.context)
            assert out88.inputs["Surface"].links[0].is_muted is True, "Bug #88: muted Surface link was unmuted!"
            surf_lk88.is_muted = False

            # Bug #90: Single-tile -> UDIM partial -> UDIM partial must NOT resurrect stale single-tile Color PNG
            _reset_bake_flags("256")
            m90 = bpy.data.materials.new("Mat90StaleUDIM")
            ensure_material_node_tree(m90)
            o88.data.materials[0] = m90
            props.bake_auto_set = True
            props.bake_make_color = True
            props.bake_output_dir = str(tmp_dir / "bug90")
            assert baker.run_pbr_bake(bpy.context)

            _reset_bake_flags("256")
            props.bake_auto_set = True
            props.udim_baking = True
            props.udim_count = 2
            props.bake_make_roughness = True
            props.bake_output_dir = str(tmp_dir / "bug90_u1")
            assert baker.run_pbr_bake(bpy.context)

            _reset_bake_flags("256")
            props.bake_auto_set = True
            props.udim_baking = True
            props.udim_count = 2
            props.bake_make_metallic = True
            props.bake_output_dir = str(tmp_dir / "bug90_u2")
            assert baker.run_pbr_bake(bpy.context)
            b90_bsdf = get_node_by_type(o88.active_material.node_tree.nodes, "BSDF_PRINCIPLED")
            assert not b90_bsdf.inputs["Base Color"].is_linked, (
                "Bug #90: stale single-tile Color PNG resurrected onto UDIM baked material!"
            )
            print(f"[PASS] Bugs #88, #89 & #90 verified: muted={r88_px:.2f}, Bump Height={h89_px:.2f}, UDIM stale cleared")

            # 23s. Bugs #99, #100, #101, #102 & #109: Shared Action anim, Multi Group Output, GROUP_INPUT reject, H2L Cache & Image dedup
            _reset_bake_flags("256")
            # Bug #99: Two materials sharing one Action
            bpy.ops.mesh.primitive_plane_add(size=2.0, location=(20.0, 240.0, 0.0))
            o99 = bpy.context.active_object
            o99.name = "SharedActObj99"
            bpy.ops.mesh.primitive_plane_add(size=2.0, location=(24.0, 240.0, 0.0))
            o99_b = bpy.context.active_object
            o99_b.name = "SharedActObj99B"
            ma99 = bpy.data.materials.new("Mat99A")
            mb99 = bpy.data.materials.new("Mat99B")
            o99.data.materials.append(ma99)
            o99_b.data.materials.append(mb99)
            ta99 = ensure_material_node_tree(ma99)
            tb99 = ensure_material_node_tree(mb99)
            va99 = ta99.nodes.new("ShaderNodeValue"); va99.name = "Value"
            vb99 = tb99.nodes.new("ShaderNodeValue"); vb99.name = "Value"
            va99.outputs[0].default_value = 0.20; va99.outputs[0].keyframe_insert("default_value", frame=1)
            va99.outputs[0].default_value = 0.80; va99.outputs[0].keyframe_insert("default_value", frame=10)
            ta99.links.new(va99.outputs[0], get_node_by_type(ta99.nodes, "BSDF_PRINCIPLED").inputs["Roughness"])
            tb99.animation_data_create()
            tb99.animation_data.action = ta99.animation_data.action
            if hasattr(ta99.animation_data, "action_slot"):
                tb99.animation_data.action_slot = ta99.animation_data.action_slot
            tb99.links.new(vb99.outputs[0], get_node_by_type(tb99.nodes, "BSDF_PRINCIPLED").inputs["Roughness"])

            bpy.context.scene.frame_set(1)
            _select_only([o99], o99)
            ta99.nodes.active = va99
            assert baker.cache_selected_node(bpy.context)
            bpy.context.scene.frame_set(10)
            bpy.context.view_layer.update()
            assert abs(vb99.outputs[0].default_value - 0.80) < 1e-4, (
                f"Bug #99: MatB stopped animating when MatA cached ({vb99.outputs[0].default_value})!"
            )
            bpy.context.scene.frame_set(1)

            # Bug #100: Multiple Group Outputs (2nd active) in nested Smart Cache
            g100_nt = bpy.data.node_groups.new("TwoOutGrp100", "ShaderNodeTree")
            g100_nt.interface.new_socket("Out", in_out="OUTPUT", socket_type="NodeSocketFloat")
            go100_1 = g100_nt.nodes.new("NodeGroupOutput"); go100_1.is_active_output = False
            go100_2 = g100_nt.nodes.new("NodeGroupOutput"); go100_2.is_active_output = True
            v100 = g100_nt.nodes.new("ShaderNodeValue"); v100.outputs[0].default_value = 0.78
            g100_nt.links.new(v100.outputs[0], go100_2.inputs[0])

            m100 = bpy.data.materials.new("TwoOutMat100")
            t100 = ensure_material_node_tree(m100)
            bsdf100 = get_node_by_type(t100.nodes, "BSDF_PRINCIPLED")
            gn100 = t100.nodes.new("ShaderNodeGroup"); gn100.node_tree = g100_nt
            t100.links.new(gn100.outputs[0], bsdf100.inputs["Roughness"])
            o99.data.materials[0] = m100

            area100 = bpy.context.screen.areas[0]
            prev_t100 = area100.type
            try:
                area100.type = "NODE_EDITOR"
                sp100 = area100.spaces.active
                sp100.tree_type = "ShaderNodeTree"
                sp100.path.start(t100)
                sp100.path.append(g100_nt, node=gn100)
                # Bug #101: NodeGroupInput must be rejected up front
                gin100 = g100_nt.nodes.new("NodeGroupInput")
                g100_nt.nodes.active = gin100
                with bpy.context.temp_override(area=area100, space_data=sp100):
                    assert baker.cache_selected_node(bpy.context) is False
                # Now cache v100 cleanly
                g100_nt.nodes.active = v100
                with bpy.context.temp_override(area=area100, space_data=sp100):
                    assert baker.cache_selected_node(bpy.context)
            finally:
                area100.type = prev_t100
            cwrap100 = gn100.node_tree.nodes.active
            c_tex100 = next(
                n for n in cwrap100.node_tree.nodes["BP_Cache_Source"].node_tree.nodes if n.type == "TEX_IMAGE"
            )
            assert abs(float(_image_pixel_mean(c_tex100.image)[0]) - 0.78) < 0.03, (
                f"Bug #100: multi-GroupOutput cache baked {float(_image_pixel_mean(c_tex100.image)[0])} instead of 0.78!"
            )

            # Bug #102: Smart Cache succeeds even when PBR Baker's High-to-Low flag is ON
            _reset_bake_flags("256")
            m102 = bpy.data.materials.new("H2LCacheMat102")
            t102 = ensure_material_node_tree(m102)
            v102 = t102.nodes.new("ShaderNodeValue"); v102.outputs[0].default_value = 0.65
            t102.links.new(v102.outputs[0], get_node_by_type(t102.nodes, "BSDF_PRINCIPLED").inputs["Roughness"])
            o99.data.materials[0] = m102
            props.bake_make_selected_to_active = True
            _select_only([o99], o99)
            t102.nodes.active = v102
            assert baker.cache_selected_node(bpy.context) is True
            props.bake_make_selected_to_active = False

            # Bug #109: Repeated Auto-Assign bakes do NOT accumulate 0-user duplicate images
            _reset_bake_flags("256")
            m109 = bpy.data.materials.new("DedupImgMat109")
            ensure_material_node_tree(m109)
            o99.data.materials[0] = m109
            props.bake_auto_set = True
            props.bake_make_color = True
            props.bake_output_dir = str(tmp_dir / "bug109")
            for _rep in range(3):
                assert baker.run_pbr_bake(bpy.context)
            zero_user_baked_imgs = [
                im.name
                for im in bpy.data.images
                if im.get("bp_baked_disk_image") and im.users == 0 and "bug109" in (im.filepath_raw or "")
            ]
            assert not zero_user_baked_imgs, (
                f"Bug #109: 0-user duplicate disk images leaked: {zero_user_baked_imgs}"
            )
            print("[PASS] Bugs #99, #100, #101, #102 & #109 verified cleanly!")

            # 23t. Bug #115: Partial re-bake keeps unsaved dirty edits on inherited baked maps
            _reset_bake_flags("256")
            bpy.ops.mesh.primitive_plane_add(size=2.0, location=(0.0, 260.0, 0.0))
            o115 = bpy.context.active_object
            o115.name = "DirtyPartialObj115"
            m115 = bpy.data.materials.new("DirtyPartialMat115")
            o115.data.materials.append(m115)
            bsdf115 = get_node_by_type(ensure_material_node_tree(m115).nodes, "BSDF_PRINCIPLED")
            bsdf115.inputs["Roughness"].default_value = 0.25
            bsdf115.inputs["Metallic"].default_value = 0.90
            _select_only([o115], o115)
            props.bake_auto_set = True
            props.bake_make_roughness = True
            props.bake_output_dir = str(tmp_dir / "bug115")
            assert baker.run_pbr_bake(bpy.context)
            r_tn115 = o115.active_material.node_tree.nodes[
                get_node_by_type(o115.active_material.node_tree.nodes, "BSDF_PRINCIPLED")
                .inputs["Roughness"]
                .links[0]
                .from_node.name
            ]
            r_img115 = r_tn115.image
            rw115, rh115 = r_img115.size[0], r_img115.size[1]
            r_img115.pixels[:] = [0.80, 0.80, 0.80, 1.0] * (rw115 * rh115)
            assert r_img115.is_dirty

            _reset_bake_flags("256")
            props.bake_auto_set = True
            props.bake_make_metallic = True
            props.bake_output_dir = str(tmp_dir / "bug115")
            assert baker.run_pbr_bake(bpy.context)
            assert r_img115.is_dirty is True, "Bug #115: untouched dirty Roughness image was reloaded!"
            assert abs(float(_image_pixel_mean(r_img115)[0]) - 0.80) < 0.02, (
                f"Bug #115: dirty Roughness pixel overwritten by reload ({_image_pixel_mean(r_img115)[0]})!"
            )

            # 23u. Bug #117: 1-tile UDIM slot-swap avoids overwriting earlier material's .1001.png
            _reset_bake_flags("256")
            bpy.ops.mesh.primitive_plane_add(size=2.0, location=(4.0, 260.0, 0.0))
            o117 = bpy.context.active_object
            o117.name = "Udim1SlotObj117"
            m117_a = bpy.data.materials.new("Mat117A")
            m117_b = bpy.data.materials.new("Mat117B")
            get_node_by_type(ensure_material_node_tree(m117_a).nodes, "BSDF_PRINCIPLED").inputs["Roughness"].default_value = 0.19
            get_node_by_type(ensure_material_node_tree(m117_b).nodes, "BSDF_PRINCIPLED").inputs["Roughness"].default_value = 0.81
            o117.data.materials.append(m117_a)
            _select_only([o117], o117)
            props.udim_baking = True
            props.udim_count = 1
            props.bake_make_roughness = True
            props.bake_auto_set = True
            props.bake_output_dir = str(tmp_dir / "bug117")
            assert baker.run_pbr_bake(bpy.context)
            f117_a = Path(str(o117.active_material["bp_baked_file_Roughness"]))
            assert ".1001." in f117_a.name
            assert baker.toggle_baked_material(bpy.context, o117)
            o117.material_slots[0].material = m117_b
            assert baker.run_pbr_bake(bpy.context)
            f117_b = Path(str(o117.active_material["bp_baked_file_Roughness"]))
            assert f117_a != f117_b, "Bug #117: 1-tile UDIM MatB overwrote MatA's .1001.png!"
            assert abs(float(_load_pixel_mean(f117_a, is_data=True)[0]) - 0.19) < 0.02
            assert abs(float(_load_pixel_mean(f117_b, is_data=True)[0]) - 0.81) < 0.02

            # 23v. Bug #118: Sequential single-map bakes with template "{obj}" disambiguate instead of clobbering
            _reset_bake_flags("256")
            bpy.ops.mesh.primitive_plane_add(size=2.0, location=(8.0, 260.0, 0.0))
            o118 = bpy.context.active_object
            o118.name = "SameNameMap118"
            m118 = bpy.data.materials.new("SameNameMat118")
            bsdf118 = get_node_by_type(ensure_material_node_tree(m118).nodes, "BSDF_PRINCIPLED")
            bsdf118.inputs["Base Color"].default_value = (0.9, 0.05, 0.05, 1.0)
            bsdf118.inputs["Roughness"].default_value = 0.40
            o118.data.materials.append(m118)
            _select_only([o118], o118)
            props.bake_name_template = "{obj}"
            props.bake_auto_set = True
            props.bake_make_color = True
            props.bake_output_dir = str(tmp_dir / "bug118")
            assert baker.run_pbr_bake(bpy.context)
            f118_c = Path(str(o118.active_material["bp_baked_file_Color"]))
            c118_before = _load_pixel_mean(f118_c, is_data=False)

            _reset_bake_flags("256")
            props.bake_name_template = "{obj}"
            props.bake_auto_set = True
            props.bake_make_roughness = True
            props.bake_output_dir = str(tmp_dir / "bug118")
            assert baker.run_pbr_bake(bpy.context)
            f118_r = Path(str(o118.active_material["bp_baked_file_Roughness"]))
            assert f118_c != f118_r, "Bug #118: Roughness overwrote Color under '{obj}' template!"
            c118_px = _load_pixel_mean(f118_c, is_data=False)
            assert np.max(np.abs(c118_px - c118_before)) < 1e-4, f"Bug #118: Color PNG modified {c118_before} -> {c118_px}"
            assert c118_px[0] > 0.85 and c118_px[1] < 0.30, f"Bug #118: Color PNG altered -> {c118_px}"
            assert abs(float(_load_pixel_mean(f118_r, is_data=True)[0]) - 0.40) < 0.02

            # 23w. Bug #119: Batch failure from collection.hide_render leaves prior object's PNG untouched
            _reset_bake_flags("256")
            bpy.ops.mesh.primitive_plane_add(size=2.0, location=(12.0, 260.0, 0.0))
            o119_a = bpy.context.active_object
            o119_a.name = "ColBatchA119"
            m119_a = bpy.data.materials.new("Mat119A")
            bsdf119_a = get_node_by_type(ensure_material_node_tree(m119_a).nodes, "BSDF_PRINCIPLED")
            bsdf119_a.inputs["Roughness"].default_value = 0.25
            o119_a.data.materials.append(m119_a)
            dir119 = tmp_dir / "bug119"
            _select_only([o119_a], o119_a)
            props.bake_make_roughness = True
            props.bake_output_dir = str(dir119)
            assert baker.run_pbr_bake(bpy.context)
            p119_a = dir119 / "ColBatchA119_Roughness.png"
            assert abs(float(_load_pixel_mean(p119_a, is_data=True)[0]) - 0.25) < 0.02

            bpy.ops.mesh.primitive_plane_add(size=2.0, location=(16.0, 260.0, 0.0))
            o119_b = bpy.context.active_object
            o119_b.name = "ColBatchB119"
            m119_b = bpy.data.materials.new("Mat119B")
            ensure_material_node_tree(m119_b)
            o119_b.data.materials.append(m119_b)
            hide_col119 = bpy.data.collections.new("RenderHiddenCol119")
            hide_col119.hide_render = True
            bpy.context.scene.collection.children.link(hide_col119)
            for uc in list(o119_b.users_collection):
                uc.objects.unlink(o119_b)
            hide_col119.objects.link(o119_b)
            bsdf119_a.inputs["Roughness"].default_value = 0.75
            _select_only([o119_a, o119_b], o119_a)
            assert baker.run_pbr_bake(bpy.context) is False
            assert abs(float(_load_pixel_mean(p119_a, is_data=True)[0]) - 0.25) < 0.02, (
                "Bug #119: failed collection hide_render batch overwrote A's existing PNG!"
            )

            # 23x. Bug #120: Reuse Image rejects extra UDIM tiles & preserves pre-existing tile 1003 PNG
            _reset_bake_flags("256")
            dir120 = tmp_dir / "bug120"
            dir120.mkdir(parents=True, exist_ok=True)
            extra_fp120 = dir120 / "Reuse120_Roughness.1003.png"
            ex_tmp120 = bpy.data.images.new("__ext120", 64, 64, alpha=False)
            ex_tmp120.save_render(filepath=str(extra_fp120), scene=bpy.context.scene)
            bpy.data.images.remove(ex_tmp120, do_unlink=True)

            reuse120 = bpy.data.images.new("__reuse120", 256, 256, tiled=True)
            with bpy.context.temp_override(edit_image=reuse120):
                for tnum120 in (1002, 1003):
                    bpy.ops.image.tile_add(
                        number=tnum120, count=1, fill=True, color=(0, 0, 0, 1), width=256, height=256
                    )
            bpy.ops.mesh.primitive_plane_add(size=2.0, location=(20.0, 260.0, 0.0))
            o120 = bpy.context.active_object
            o120.name = "Reuse120"
            m120 = bpy.data.materials.new("Mat120")
            ensure_material_node_tree(m120)
            o120.data.materials.append(m120)
            _select_only([o120], o120)
            props.udim_baking = True
            props.udim_count = 2
            props.bake_make_roughness = True
            props.bake_in_image = reuse120
            props.bake_output_dir = str(dir120)
            assert baker.run_pbr_bake(bpy.context) is False
            chk120 = bpy.data.images.load(str(extra_fp120), check_existing=False)
            sz120 = tuple(chk120.size)
            bpy.data.images.remove(chk120, do_unlink=True)
            assert sz120 == (64, 64), f"Bug #120: pre-existing tile 1003 overwritten to {sz120}!"

            # 23y. Bugs #124, #125 & #126: Muted AO pre-cache skip, H2L Diffuse Low accept, Legacy owner migrate
            _reset_bake_flags("256")
            bpy.ops.mesh.primitive_plane_add(size=2.0, location=(24.0, 260.0, 0.0))
            o124 = bpy.context.active_object
            o124.name = "MutedPreCache124"
            m124 = bpy.data.materials.new("Mat124")
            t124 = ensure_material_node_tree(m124)
            bsdf124 = get_node_by_type(t124.nodes, "BSDF_PRINCIPLED")
            bsdf124.inputs["Roughness"].default_value = 0.24
            g124_nt = bpy.data.node_groups.new("AOGrp124", "ShaderNodeTree")
            g124_nt.interface.new_socket("AO", in_out="OUTPUT", socket_type="NodeSocketFloat")
            g124_ao = g124_nt.nodes.new("ShaderNodeAmbientOcclusion")
            g124_go = g124_nt.nodes.new("NodeGroupOutput")
            g124_nt.links.new(g124_ao.outputs["AO"], g124_go.inputs[0])
            g124_n = t124.nodes.new("ShaderNodeGroup"); g124_n.node_tree = g124_nt
            lk124 = t124.links.new(g124_n.outputs["AO"], bsdf124.inputs["Roughness"])
            lk124.is_muted = True
            o124.data.materials.append(m124)
            _select_only([o124], o124)
            props.bake_precache_ao_bevel = True
            props.bake_make_roughness = True
            props.bake_output_dir = str(tmp_dir / "bug124")
            assert baker.run_pbr_bake(bpy.context)
            r124_px = float(_load_pixel_mean(tmp_dir / "bug124" / "MutedPreCache124_Roughness.png", is_data=True)[0])
            assert abs(r124_px - 0.24) < 0.02, f"Bug #124: muted AO link affected output ({r124_px})!"
            assert bsdf124.inputs["Roughness"].links[0].is_muted is True, "Bug #124: AO pre-cache unmuted link!"

            # Bug #125: High-to-Low Poly with Diffuse BSDF on Low target
            _reset_bake_flags("256")
            bpy.ops.mesh.primitive_plane_add(size=2.0, location=(28.0, 260.0, 0.0))
            low125 = bpy.context.active_object
            low125.name = "LowDiff125"
            ml125 = bpy.data.materials.new("LowDiffMat125")
            tl125 = ensure_material_node_tree(ml125)
            for n in list(tl125.nodes):
                if n.type != "OUTPUT_MATERIAL":
                    tl125.nodes.remove(n)
            diff125 = tl125.nodes.new("ShaderNodeBsdfDiffuse")
            tl125.links.new(diff125.outputs["BSDF"], get_node_by_type(tl125.nodes, "OUTPUT_MATERIAL").inputs["Surface"])
            low125.data.materials.append(ml125)

            bpy.ops.mesh.primitive_plane_add(size=2.0, location=(28.0, 260.0, 0.2))
            high125 = bpy.context.active_object
            high125.name = "HighPrinc125"
            mh125 = bpy.data.materials.new("HighMat125")
            get_node_by_type(ensure_material_node_tree(mh125).nodes, "BSDF_PRINCIPLED").inputs["Roughness"].default_value = 0.80
            high125.data.materials.append(mh125)

            _select_only([high125, low125], low125)
            props.bake_make_selected_to_active = True
            props.bake_ray_distance = 1.0
            props.bake_make_roughness = True
            props.bake_output_dir = str(tmp_dir / "bug125")
            assert baker.run_pbr_bake(bpy.context), f"Bug #125 H2L failed: {props.baking_error}"
            r125_px = float(_load_pixel_mean(tmp_dir / "bug125" / "LowDiff125_Roughness.png", is_data=True)[0])
            assert abs(r125_px - 0.80) < 0.03

            # Bug #126: Legacy baked material without bp_owner_obj_ref migrates on rename & resists hijack
            _reset_bake_flags("256")
            bpy.ops.mesh.primitive_plane_add(size=2.0, location=(32.0, 260.0, 0.0))
            o126 = bpy.context.active_object
            o126.name = "LegacyName126"
            m126 = bpy.data.materials.new("Proc126")
            ensure_material_node_tree(m126)
            o126.data.materials.append(m126)
            _select_only([o126], o126)
            props.bake_make_color = True
            props.bake_auto_set = True
            props.bake_output_dir = str(tmp_dir / "bug126")
            assert baker.run_pbr_bake(bpy.context)
            bm126 = o126.active_material
            if "bp_owner_obj_ref" in bm126:
                del bm126["bp_owner_obj_ref"]
            o126.name = "Renamed126"
            assert baker.toggle_baked_material(bpy.context, o126) and o126.active_material == m126
            assert baker.toggle_baked_material(bpy.context, o126) and o126.active_material == bm126
            assert bm126.get("bp_owner_obj_ref") == o126

            bpy.ops.mesh.primitive_plane_add(size=2.0, location=(36.0, 260.0, 0.0))
            imp126 = bpy.context.active_object
            imp126.name = "LegacyName126"
            imp126.data.materials.append(m126)
            assert baker.toggle_baked_material(bpy.context, imp126) is False
            print(f"[PASS] Bugs #115, #117-#120 & #124-#126 verified cleanly (H2L={r125_px:.2f})!")

            # 23z. Bugs #127, #128 & #129: Smart Cache mute preserve, UDIM tile 1002 bake, & _/bp_ custom props/hide
            _reset_bake_flags("256")
            bpy.ops.mesh.primitive_plane_add(size=2.0, location=(0.0, 270.0, 0.0))
            o127 = bpy.context.active_object
            o127.name = "CacheMuteProps127_129"
            m127 = bpy.data.materials.new("Mat127_129")
            t127 = ensure_material_node_tree(m127)
            bsdf127 = get_node_by_type(t127.nodes, "BSDF_PRINCIPLED")
            v127 = t127.nodes.new("ShaderNodeValue"); v127.outputs[0].default_value = 0.42
            math127 = t127.nodes.new("ShaderNodeMath"); math127.operation = "MULTIPLY"; math127.inputs[1].default_value = 1.0
            math127["_custom_shader"] = 0.32
            math127["bp_custom_shader"] = 0.65
            math127.hide = True
            lk127_in = t127.links.new(v127.outputs[0], math127.inputs[0]); lk127_in.is_muted = True
            lk127_out = t127.links.new(math127.outputs["Value"], bsdf127.inputs["Roughness"]); lk127_out.is_muted = True
            o127.data.materials.append(m127)
            _select_only([o127], o127)
            t127.nodes.active = math127
            assert baker.cache_selected_node(bpy.context)
            wrap127 = t127.nodes.active
            assert wrap127.inputs[0].links[0].is_muted is True, "Bug #127: Cache wrapper unmuted input link!"
            assert wrap127.outputs[0].links[0].is_muted is True, "Bug #127: Cache wrapper unmuted output link!"
            assert baker.revert_cached_node(bpy.context)
            rev127 = t127.nodes.active
            assert rev127.inputs[0].links[0].is_muted is True, "Bug #127: Revert unmuted input link!"
            assert rev127.outputs["Value"].links[0].is_muted is True, "Bug #127: Revert unmuted output link!"
            assert abs(float(rev127.get("_custom_shader", 0.0)) - 0.32) < 1e-4, "Bug #129: _custom_shader lost!"
            assert abs(float(rev127.get("bp_custom_shader", 0.0)) - 0.65) < 1e-4, "Bug #129: bp_custom_shader lost!"
            assert rev127.hide is True, "Bug #129: collapsed node hide state lost!"

            # Bug #128: Smart Cache on tile 1002 UVs preserves 0.72 across UDIM PBR bake
            _reset_bake_flags("256")
            bpy.ops.mesh.primitive_plane_add(size=2.0, location=(4.0, 270.0, 0.0))
            o128 = bpy.context.active_object
            o128.name = "UdimCache128"
            for loop128 in o128.data.uv_layers.active.data:
                loop128.uv.x += 1.0
            m128 = bpy.data.materials.new("UdimCacheMat128")
            t128 = ensure_material_node_tree(m128)
            bsdf128 = get_node_by_type(t128.nodes, "BSDF_PRINCIPLED")
            v128 = t128.nodes.new("ShaderNodeValue"); v128.outputs[0].default_value = 0.72
            t128.links.new(v128.outputs[0], bsdf128.inputs["Roughness"])
            o128.data.materials.append(m128)
            _select_only([o128], o128)
            t128.nodes.active = v128
            assert baker.cache_selected_node(bpy.context)
            cwrap128 = t128.nodes.active
            ctex128 = next(n for n in cwrap128.node_tree.nodes["BP_Cache_Source"].node_tree.nodes if n.type == "TEX_IMAGE")
            assert ctex128.image.source == "TILED" and len(ctex128.image.packed_files) >= 2
            cimg128_name = ctex128.image.name

            props.udim_baking = True
            props.udim_count = 2
            props.bake_half_res_grayscale = False
            props.bake_make_roughness = True
            props.bake_output_dir = str(tmp_dir / "bug128")
            assert baker.run_pbr_bake(bpy.context), f"Bug #128 bake failed: {props.baking_error}"
            u128_1002 = float(_load_pixel_mean(tmp_dir / "bug128" / "UdimCache128_Roughness.1002.png", is_data=True)[0])
            assert abs(u128_1002 - 0.72) < 0.03, f"Bug #128: UDIM tile 1002 Smart Cache baked {u128_1002} instead of 0.72!"
            print(f"[PASS] Bugs #127, #128 & #129 verified cleanly (tile1002={u128_1002:.3f})!")

            # 24. Bugs #02, #04 & #41: Smart Cache pixels (including HDR > 1.0 float cache) & toggle survive .blend save/reload
            # (Runs last inside `with tmp:` because `open_mainfile` replaces `bpy.data`)
            _reset_bake_flags("256")
            bpy.ops.mesh.primitive_plane_add(size=2.0, location=(0.0, 80.0, 0.0))
            sc_obj = bpy.context.active_object
            sc_obj.name = "SaveCacheObj"
            sc_mat = bpy.data.materials.new("SaveCacheMat")
            sc_obj.data.materials.append(sc_mat)
            sc_nt = ensure_material_node_tree(sc_mat)
            sc_bsdf = get_node_by_type(sc_nt.nodes, "BSDF_PRINCIPLED")
            sc_math = sc_nt.nodes.new("ShaderNodeMath")
            sc_math.operation = "MULTIPLY"
            sc_math.inputs[0].default_value = 0.6
            sc_math.inputs[1].default_value = 0.7973
            sc_nt.links.new(sc_math.outputs[0], sc_bsdf.inputs["Roughness"])
            _select_only([sc_obj], sc_obj)
            sc_nt.nodes.active = sc_math
            assert baker.cache_selected_node(bpy.context)
            sc_wrapper = sc_nt.nodes.active
            sc_img_name = next(
                n.image.name
                for n in sc_wrapper.node_tree.nodes["BP_Cache_Source"].node_tree.nodes
                if n.type == "TEX_IMAGE"
            )

            bpy.ops.mesh.primitive_plane_add(size=2.0, location=(4.0, 80.0, 0.0))
            hdr_obj = bpy.context.active_object
            hdr_obj.name = "HdrCacheObj"
            hdr_mat = bpy.data.materials.new("HdrCacheMat")
            hdr_obj.data.materials.append(hdr_mat)
            hdr_nt = ensure_material_node_tree(hdr_mat)
            hdr_bsdf = get_node_by_type(hdr_nt.nodes, "BSDF_PRINCIPLED")
            hdr_math = hdr_nt.nodes.new("ShaderNodeMath")
            hdr_math.operation = "ADD"
            hdr_math.inputs[0].default_value = 2.0
            hdr_math.inputs[1].default_value = 2.0
            hdr_nt.links.new(hdr_math.outputs[0], hdr_bsdf.inputs["Emission Strength"])
            _select_only([hdr_obj], hdr_obj)
            hdr_nt.nodes.active = hdr_math
            assert baker.cache_selected_node(bpy.context)
            hdr_wrapper = hdr_nt.nodes.active
            hdr_cache_img = next(
                n.image
                for n in hdr_wrapper.node_tree.nodes["BP_Cache_Source"].node_tree.nodes
                if n.type == "TEX_IMAGE"
            )
            assert hdr_cache_img.is_float is True and abs(_image_pixel_mean(hdr_cache_img)[0] - 4.0) < 0.05
            hdr_img_name = hdr_cache_img.name

            bpy.ops.mesh.primitive_plane_add(size=2.0, location=(0.0, 90.0, 0.0))
            st_obj = bpy.context.active_object
            st_obj.name = "SaveToggleObj"
            single_mat = bpy.data.materials.new("SingleProcMat")
            st_obj.data.materials.append(single_mat)
            st_nt = ensure_material_node_tree(single_mat)
            get_node_by_type(st_nt.nodes, "BSDF_PRINCIPLED").inputs["Roughness"].default_value = 0.64
            _select_only([st_obj], st_obj)
            props.bake_make_roughness = True
            props.bake_auto_set = True
            props.bake_output_dir = str(tmp_dir / "bug02")
            assert baker.run_pbr_bake(bpy.context), f"Bake error: {props.baking_error}"
            assert st_obj.active_material.get("bp_is_baked") is True

            blend_fp = tmp_dir / "roundtrip_bugs_02_04.blend"
            bpy.ops.wm.save_as_mainfile(filepath=str(blend_fp))
            bpy.ops.wm.open_mainfile(filepath=str(blend_fp))

            reloaded_img = bpy.data.images.get(sc_img_name)
            assert reloaded_img is not None
            reloaded_px = _image_pixel_mean(reloaded_img)[0]
            assert abs(reloaded_px - 0.478) < 0.02, f"Bug #04: reloaded cache px={reloaded_px}"
            reloaded_hdr = bpy.data.images.get(hdr_img_name)
            assert reloaded_hdr is not None and reloaded_hdr.is_float is True
            reloaded_hdr_px = _image_pixel_mean(reloaded_hdr)[0]
            assert abs(reloaded_hdr_px - 4.0) < 0.05, f"Bug #41: reloaded HDR cache px={reloaded_hdr_px}"
            reloaded_u128 = bpy.data.images.get(cimg128_name)
            assert reloaded_u128 is not None and reloaded_u128.source == "TILED" and len(reloaded_u128.packed_files) >= 2
            assert "SingleProcMat" in bpy.data.materials, "Bug #02: SingleProcMat purged on save!"
            reloaded_st = bpy.data.objects["SaveToggleObj"]
            assert reloaded_st.active_material.get("bp_is_baked") is True
            assert baker.toggle_baked_material(bpy.context, reloaded_st)
            assert reloaded_st.active_material.name == "SingleProcMat"
            assert baker.toggle_baked_material(bpy.context, reloaded_st)
            assert reloaded_st.active_material.get("bp_is_baked") is True
            print(f"[PASS] Bugs #02, #04 & #41 verified across .blend reload (cache px={reloaded_px:.3f}, HDR={reloaded_hdr_px:.3f})")

            # ------------------------------------------------------------------
            # Regressions #145, #146, #148, #149
            # ------------------------------------------------------------------
            import hashlib
            from blend_painter_3d.core import bake_presets

            props_reg = get_scene_props(bpy.context)

            def _sel_reg(target_objs, active):
                for o in bpy.context.selected_objects:
                    o.select_set(False)
                for o in target_objs:
                    o.select_set(True)
                bpy.context.view_layer.objects.active = active

            def _reset_reg(res: str = "256", out_dir: Path | None = None):
                nonlocal props_reg
                props_reg = get_scene_props(bpy.context)
                props_reg.map_size = res
                props_reg.bake_half_res_grayscale = False
                props_reg.bake_samples_data = 2
                props_reg.bake_samples_ao = 4
                props_reg.bake_denoise_ao = False
                props_reg.bake_image_format = "PNG"
                props_reg.bake_png_compression = 90
                props_reg.bake_normal_16bit = False
                props_reg.bake_make_color = False
                props_reg.bake_make_roughness = False
                props_reg.bake_make_metallic = False
                props_reg.bake_make_normal = False
                props_reg.bake_normal_directx = False
                props_reg.bake_make_ao = False
                props_reg.bake_make_alpha = False
                props_reg.bake_make_height = False
                props_reg.bake_make_emission = False
                props_reg.bake_combine_channels = False
                props_reg.bake_red_channel = "ao"
                props_reg.bake_green_channel = "roughness"
                props_reg.bake_blue_channel = "metallic"
                props_reg.bake_auto_set = False
                props_reg.bake_precache_ao_bevel = True
                props_reg.bake_make_selected_to_active = False
                props_reg.bake_in_image = None
                props_reg.udim_baking = False
                props_reg.udim_count = 1
                props_reg.bake_name_template = "{obj}_{map}"
                if out_dir is not None:
                    out_dir.mkdir(parents=True, exist_ok=True)
                    props_reg.bake_output_dir = str(out_dir)

            # Bug #145: Transactional publish rollback on target overwrite failure
            dir145 = tmp_dir / "reg_145"
            _reset_reg("256", dir145)
            bpy.ops.mesh.primitive_plane_add(size=2.0, location=(0.0, 90.0, 0.0))
            obj145 = bpy.context.active_object
            obj145.name = "Obj145"
            mat145 = bpy.data.materials.new("Mat145")
            obj145.data.materials.append(mat145)
            nt145 = ensure_material_node_tree(mat145)
            bsdf145 = get_node_by_type(nt145.nodes, "BSDF_PRINCIPLED")
            bsdf145.inputs["Base Color"].default_value = (0.2, 0.7, 0.3, 1.0)
            bsdf145.inputs["Roughness"].default_value = 0.35

            _sel_reg([obj145], obj145)
            props_reg.bake_make_color = True
            props_reg.bake_make_roughness = True
            assert baker.run_pbr_bake(bpy.context), f"Bug #145 setup bake error: {props_reg.baking_error}"

            color145_fp = dir145 / "Obj145_Color.png"
            rgh145_fp = dir145 / "Obj145_Roughness.png"
            orig_color145_sha = hashlib.sha256(color145_fp.read_bytes()).hexdigest()
            orig_rgh145_sha = hashlib.sha256(rgh145_fp.read_bytes()).hexdigest()

            bsdf145.inputs["Base Color"].default_value = (0.9, 0.1, 0.1, 1.0)
            bsdf145.inputs["Roughness"].default_value = 0.88
            with open(rgh145_fp, "rb"):
                ok_lock145 = baker.run_pbr_bake(bpy.context)
                assert not ok_lock145, "Expected publish failure while Roughness target is locked"
                assert props_reg.baking_error, "Expected descriptive baking_error on publish rollback"

            assert hashlib.sha256(color145_fp.read_bytes()).hexdigest() == orig_color145_sha, (
                "Bug #145: Color.png changed despite Roughness publish failure rollback!"
            )
            assert hashlib.sha256(rgh145_fp.read_bytes()).hexdigest() == orig_rgh145_sha, (
                "Bug #145: Roughness.png modified despite failure!"
            )
            leftovers145 = [p.name for p in dir145.iterdir() if p.name.startswith((".bp_bake_stage_", ".bp_bake_bak_"))]
            assert not leftovers145, f"Bug #145 leftover temp/backup dirs: {leftovers145}"

            assert baker.run_pbr_bake(bpy.context), f"Bug #145 clean retry error: {props_reg.baking_error}"
            assert abs(_load_pixel_mean(rgh145_fp, is_data=True)[0] - 0.88) < 0.03
            print("[PASS] Bug #145 verified: transactional bake publish rolls back prior files on error")

            # Bug #148: Reuse Image isolation keeps pixels/colorspace/filepath untouched on failed bake
            dir148 = tmp_dir / "reg_148"
            _reset_reg("256", dir148)
            bpy.ops.mesh.primitive_plane_add(size=2.0, location=(0.0, 100.0, 0.0))
            obj148 = bpy.context.active_object
            obj148.name = "Obj148"
            mat148 = bpy.data.materials.new("Mat148")
            obj148.data.materials.append(mat148)
            nt148 = ensure_material_node_tree(mat148)
            bsdf148 = get_node_by_type(nt148.nodes, "BSDF_PRINCIPLED")
            bsdf148.inputs["Base Color"].default_value = (0.15, 0.65, 0.85, 1.0)
            bsdf148.inputs["Roughness"].default_value = 0.55

            _sel_reg([obj148], obj148)
            props_reg.bake_make_roughness = True
            assert baker.run_pbr_bake(bpy.context), f"Bug #148 initial bake error: {props_reg.baking_error}"

            reuse148 = bpy.data.images.new("Reuse148", width=256, height=256, alpha=True)
            reuse148.colorspace_settings.name = "sRGB"
            orig_reuse_fp = str(dir148 / "CustomOrig.png")
            reuse148.filepath_raw = orig_reuse_fp
            sentinel_px = np.tile(np.array([0.25, 0.25, 0.25, 1.0], dtype=np.float32), 256 * 256)
            reuse148.pixels.foreach_set(sentinel_px)
            mean_before148 = _image_pixel_mean(reuse148).copy()

            props_reg.bake_make_color = False
            props_reg.bake_make_roughness = True
            props_reg.bake_in_image = reuse148
            props_reg.bake_auto_set = True
            with open(dir148 / "Obj148_Roughness.png", "rb"):
                ok_reuse_fail = baker.run_pbr_bake(bpy.context)
                assert not ok_reuse_fail, "Expected failure when Roughness target is locked"

            mean_fail148 = _image_pixel_mean(reuse148)
            assert np.max(np.abs(mean_fail148 - mean_before148)) < 1e-6 and mean_fail148[0] > 0.20, (
                f"Bug #148: live Reuse Image pixels mutated before commit: {mean_fail148} vs {mean_before148}"
            )
            assert reuse148.colorspace_settings.name == "sRGB", (
                f"Bug #148: Reuse Image colorspace mutated: {reuse148.colorspace_settings.name}"
            )
            assert reuse148.filepath_raw == orig_reuse_fp, (
                f"Bug #148: Reuse Image filepath_raw mutated: {reuse148.filepath_raw}"
            )
            assert not mat148.get("bp_is_baked") and obj148.active_material == mat148

            assert baker.run_pbr_bake(bpy.context), f"Bug #148 clean reuse bake error: {props_reg.baking_error}"
            assert abs(_image_pixel_mean(reuse148)[0] - 0.55) < 0.02, (
                f"Bug #148: committed Reuse Image Roughness expected ~0.55, got {_image_pixel_mean(reuse148)[0]}"
            )
            assert reuse148.colorspace_settings.name == "Non-Color"
            assert Path(reuse148.filepath_raw).name == "Obj148_Roughness.png"

            # Verify TILED Reuse Image filepath_raw is restored on failed multi-tile publish & updated on clean bake
            reuse_udim148 = bpy.data.images.new("ReuseUDIM148", width=256, height=256, alpha=True, tiled=True)
            reuse_udim148.colorspace_settings.name = "Non-Color"
            reuse_udim148.filepath_raw = ""
            with bpy.context.temp_override(edit_image=reuse_udim148):
                bpy.ops.image.tile_add(
                    number=1002,
                    count=1,
                    label="",
                    fill=True,
                    color=(0.25, 0.25, 0.25, 1.0),
                    generated_type="BLANK",
                    width=256,
                    height=256,
                    float=False,
                    alpha=True,
                )
            _reset_reg("256", dir148)
            props_reg.udim_baking = True
            props_reg.udim_count = 2
            props_reg.bake_make_color = True
            props_reg.bake_in_image = reuse_udim148
            bad_udim_dst = dir148 / "Obj148_Color.1002.png"
            bad_udim_dst.mkdir(exist_ok=True)
            try:
                assert not baker.run_pbr_bake(bpy.context), "Expected failure writing into directory target"
                assert reuse_udim148.filepath_raw == "", (
                    f"Bug #148: TILED Reuse Image filepath_raw leaked: {reuse_udim148.filepath_raw}"
                )
                assert reuse_udim148.colorspace_settings.name == "Non-Color"
            finally:
                if bad_udim_dst.is_dir():
                    bad_udim_dst.rmdir()
            assert baker.run_pbr_bake(bpy.context), f"Bug #148 clean UDIM reuse bake error: {props_reg.baking_error}"
            assert reuse_udim148.filepath_raw.endswith("Obj148_Color.<UDIM>.png"), (
                f"Bug #148: expected TILED UDIM filepath_raw, got {reuse_udim148.filepath_raw}"
            )
            assert reuse_udim148.colorspace_settings.name == "sRGB"
            print("[PASS] Bug #148 verified: Reuse Image stays isolated until disk commit succeeds")

            # Bug #146: Constant Mix Shader factor pruning (Value + NodeGroup + Reroute)
            dir146 = tmp_dir / "reg_146"
            _reset_reg("256", dir146)
            bpy.ops.mesh.primitive_plane_add(size=2.0, location=(0.0, 110.0, 0.0))
            obj146 = bpy.context.active_object
            obj146.name = "Obj146"
            mat146 = bpy.data.materials.new("Mat146")
            obj146.data.materials.append(mat146)
            nt146 = ensure_material_node_tree(mat146)
            nt146.nodes.clear()
            out146 = nt146.nodes.new("ShaderNodeOutputMaterial")
            mix146 = nt146.nodes.new("ShaderNodeMixShader")
            bsdf146 = nt146.nodes.new("ShaderNodeBsdfPrincipled")
            bsdf146.inputs["Base Color"].default_value = (0.2, 0.8, 0.4, 1.0)
            bsdf146.inputs["Roughness"].default_value = 0.42
            glass146 = nt146.nodes.new("ShaderNodeBsdfGlass")
            reroute146 = nt146.nodes.new("NodeReroute")

            fac_tree146 = bpy.data.node_groups.new("ConstFacGroup146", "ShaderNodeTree")
            fac_tree146.interface.new_socket("FacOut", in_out="OUTPUT", socket_type="NodeSocketFloat")
            fg_val = fac_tree146.nodes.new("ShaderNodeValue")
            fg_val.outputs[0].default_value = 0.0
            fg_out = fac_tree146.nodes.new("NodeGroupOutput")
            fac_tree146.links.new(fg_val.outputs[0], fg_out.inputs[0])

            fac_grp_node146 = nt146.nodes.new("ShaderNodeGroup")
            fac_grp_node146.node_tree = fac_tree146
            nt146.links.new(fac_grp_node146.outputs[0], reroute146.inputs[0])
            nt146.links.new(reroute146.outputs[0], mix146.inputs["Fac"])
            nt146.links.new(bsdf146.outputs["BSDF"], mix146.inputs[1])
            nt146.links.new(glass146.outputs["BSDF"], mix146.inputs[2])
            nt146.links.new(mix146.outputs["Shader"], out146.inputs["Surface"])

            bake_presets.invalidate_cache()
            feat146_dead = bake_presets.analyze_shader_export_features([obj146])
            assert not feat146_dead.unsupported_shaders, (
                f"Bug #146: dead Fac=0 Glass branch flagged: {feat146_dead.unsupported_shaders}"
            )
            assert not feat146_dead.has_alpha

            _sel_reg([obj146], obj146)
            props_reg.bake_make_color = True
            props_reg.bake_make_roughness = True
            assert baker.run_pbr_bake(bpy.context), f"Bug #146 pruned Glass failed: {props_reg.baking_error}"
            assert abs(_load_pixel_mean(dir146 / "Obj146_Roughness.png", is_data=True)[0] - 0.42) < 0.03

            # Swap Fac=1.0 -> Glass branch is now live and BOTH preset detector and baker reject it
            fg_val.outputs[0].default_value = 1.0
            feat146_live = bake_presets.analyze_shader_export_features([obj146])
            assert feat146_live.unsupported_shaders, "Bug #146: live Fac=1 Glass branch not flagged by preset analyzer"
            ok146_live = baker.run_pbr_bake(bpy.context)
            assert not ok146_live and props_reg.baking_error, "Bug #146: baker allowed live Glass BSDF"
            print("[PASS] Bug #146 verified: Mix Shader constant-factor pruning unified across detector & baker")

            # Bug #149: Mix Shader emission radiance conservation (no fac^2 double-weighting)
            def _eval_active_material_emit(eval_obj, size=64):
                bpy.context.scene.render.engine = "CYCLES"
                bpy.context.scene.cycles.device = "CPU"
                bpy.context.scene.cycles.samples = 1
                _sel_reg([eval_obj], eval_obj)
                nt_e = eval_obj.active_material.node_tree
                tx_e = nt_e.nodes.new("ShaderNodeTexImage")
                im_e = bpy.data.images.new("_EmitEvalTmp", width=size, height=size, alpha=False, float_buffer=True)
                tx_e.image = im_e
                nt_e.nodes.active = tx_e
                try:
                    bpy.ops.object.bake(type="EMIT", margin=0)
                    return _image_pixel_mean(im_e)[:3].copy()
                finally:
                    nt_e.nodes.remove(tx_e)
                    bpy.data.images.remove(im_e, do_unlink=True)

            # Part A (exact #149 reproducer): MixShader(0.5, Principled(Emit=0), Emission((1,1,1), 1.0))
            dir149 = tmp_dir / "reg_149"
            _reset_reg("256", dir149)
            bpy.ops.mesh.primitive_plane_add(size=2.0, location=(0.0, 120.0, 0.0))
            obj149a = bpy.context.active_object
            obj149a.name = "Obj149a"
            mat149a = bpy.data.materials.new("Mat149a")
            obj149a.data.materials.append(mat149a)
            nt149a = ensure_material_node_tree(mat149a)
            nt149a.nodes.clear()
            out149a = nt149a.nodes.new("ShaderNodeOutputMaterial")
            mix149a = nt149a.nodes.new("ShaderNodeMixShader")
            bsdf149a = nt149a.nodes.new("ShaderNodeBsdfPrincipled")
            bsdf149a.inputs["Emission Color"].default_value = (0.0, 0.0, 0.0, 1.0)
            bsdf149a.inputs["Emission Strength"].default_value = 0.0
            emit149a = nt149a.nodes.new("ShaderNodeEmission")
            emit149a.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
            emit149a.inputs["Strength"].default_value = 1.0
            mix149a.inputs["Fac"].default_value = 0.5
            nt149a.links.new(bsdf149a.outputs["BSDF"], mix149a.inputs[1])
            nt149a.links.new(emit149a.outputs["Emission"], mix149a.inputs[2])
            nt149a.links.new(mix149a.outputs["Shader"], out149a.inputs["Surface"])

            _sel_reg([obj149a], obj149a)
            props_reg.bake_image_format = "OPEN_EXR"
            props_reg.bake_make_emission = True
            props_reg.bake_auto_set = True
            assert baker.run_pbr_bake(bpy.context), f"Bug #149a bake error: {props_reg.baking_error}"

            ecol149a = _load_pixel_mean(dir149 / "Obj149a_EmissionColor.exr", is_data=True)[:3]
            estr149a = _load_pixel_mean(dir149 / "Obj149a_EmissionStrength.exr", is_data=True)[0]
            assert abs(estr149a - 0.5) < 0.03 and np.max(np.abs(ecol149a - 1.0)) < 0.03, (
                f"Bug #149a: expected Color=(1,1,1), Strength=0.5; got Color={ecol149a}, Strength={estr149a}"
            )
            emitted_149a = _eval_active_material_emit(obj149a)
            assert np.max(np.abs(emitted_149a - 0.5)) < 0.03, (
                f"Bug #149a: Cycles EMIT radiance double-weighted! got {emitted_149a}, expected ~0.5"
            )

            # Part B: Colored HDR 2-branch Mix Shader radiance conservation:
            # 0.75 * ((0,0,1)*4.0) + 0.25 * ((1,0,0)*2.0) = (0.5, 0.0, 3.0)
            _reset_reg("256", dir149)
            bpy.ops.mesh.primitive_plane_add(size=2.0, location=(0.0, 130.0, 0.0))
            obj149b = bpy.context.active_object
            obj149b.name = "Obj149b"
            mat149b = bpy.data.materials.new("Mat149b")
            obj149b.data.materials.append(mat149b)
            nt149b = ensure_material_node_tree(mat149b)
            nt149b.nodes.clear()
            out149b = nt149b.nodes.new("ShaderNodeOutputMaterial")
            mix149b = nt149b.nodes.new("ShaderNodeMixShader")
            emit149b = nt149b.nodes.new("ShaderNodeEmission")
            emit149b.inputs["Color"].default_value = (0.0, 0.0, 1.0, 1.0)
            emit149b.inputs["Strength"].default_value = 4.0
            bsdf149b = nt149b.nodes.new("ShaderNodeBsdfPrincipled")
            bsdf149b.inputs["Emission Color"].default_value = (1.0, 0.0, 0.0, 1.0)
            bsdf149b.inputs["Emission Strength"].default_value = 2.0
            mix149b.inputs["Fac"].default_value = 0.25
            nt149b.links.new(emit149b.outputs["Emission"], mix149b.inputs[1])
            nt149b.links.new(bsdf149b.outputs["BSDF"], mix149b.inputs[2])
            nt149b.links.new(mix149b.outputs["Shader"], out149b.inputs["Surface"])

            _sel_reg([obj149b], obj149b)
            props_reg.bake_image_format = "OPEN_EXR"
            props_reg.bake_make_emission = True
            props_reg.bake_auto_set = True
            assert baker.run_pbr_bake(bpy.context), f"Bug #149b bake error: {props_reg.baking_error}"

            ecol149b = _load_pixel_mean(dir149 / "Obj149b_EmissionColor.exr", is_data=True)[:3]
            estr149b = _load_pixel_mean(dir149 / "Obj149b_EmissionStrength.exr", is_data=True)[0]
            assert abs(estr149b - 3.0) < 0.08, f"Bug #149b strength got {estr149b}, expected 3.0"
            assert np.max(np.abs(ecol149b - np.array([1.0 / 6.0, 0.0, 1.0]))) < 0.03, (
                f"Bug #149b color got {ecol149b}, expected ~(0.1667, 0.0, 1.0)"
            )
            emitted_149b = _eval_active_material_emit(obj149b)
            assert np.max(np.abs(emitted_149b - np.array([0.5, 0.0, 3.0]))) < 0.08, (
                f"Bug #149b HDR EMIT radiance got {emitted_149b}, expected ~(0.5, 0.0, 3.0)"
            )

            # Part C: Transparent BSDF + Emission mix unpremultiplies Strength=1.0 while Alpha=0.5 -> EMIT=0.5
            _reset_reg("256", dir149)
            bpy.ops.mesh.primitive_plane_add(size=2.0, location=(0.0, 140.0, 0.0))
            obj149c = bpy.context.active_object
            obj149c.name = "Obj149c"
            mat149c = bpy.data.materials.new("Mat149c")
            obj149c.data.materials.append(mat149c)
            nt149c = ensure_material_node_tree(mat149c)
            nt149c.nodes.clear()
            out149c = nt149c.nodes.new("ShaderNodeOutputMaterial")
            mix149c = nt149c.nodes.new("ShaderNodeMixShader")
            trans149c = nt149c.nodes.new("ShaderNodeBsdfTransparent")
            emit149c = nt149c.nodes.new("ShaderNodeEmission")
            emit149c.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
            emit149c.inputs["Strength"].default_value = 1.0
            mix149c.inputs["Fac"].default_value = 0.5
            nt149c.links.new(trans149c.outputs["BSDF"], mix149c.inputs[1])
            nt149c.links.new(emit149c.outputs["Emission"], mix149c.inputs[2])
            nt149c.links.new(mix149c.outputs["Shader"], out149c.inputs["Surface"])

            _sel_reg([obj149c], obj149c)
            props_reg.bake_image_format = "OPEN_EXR"
            props_reg.bake_make_alpha = True
            props_reg.bake_make_emission = True
            props_reg.bake_auto_set = True
            assert baker.run_pbr_bake(bpy.context), f"Bug #149c bake error: {props_reg.baking_error}"

            alp149c = _load_pixel_mean(dir149 / "Obj149c_Alpha.exr", is_data=True)[0]
            estr149c = _load_pixel_mean(dir149 / "Obj149c_EmissionStrength.exr", is_data=True)[0]
            assert abs(alp149c - 0.5) < 0.03, f"Bug #149c Alpha expected 0.5, got {alp149c}"
            assert abs(estr149c - 1.0) < 0.05, f"Bug #149c unpremultiplied Strength expected 1.0, got {estr149c}"
            emitted_149c = _eval_active_material_emit(obj149c)
            assert np.max(np.abs(emitted_149c - 0.5)) < 0.05, (
                f"Bug #149c Cycles EMIT expected ~0.5, got {emitted_149c}"
            )
            print(f"[PASS] Bug #149 verified: Mix Shader emission radiance conserved (emitted={emitted_149b})")

            # Bug #150: Packed single and UDIM Reuse Image must update packed data across .blend reload
            dir150 = tmp_dir / "reg_150"
            dir150.mkdir(parents=True, exist_ok=True)

            # Part A: Single packed PNG Reuse Image
            orig_s150_fp = dir150 / "orig_single_150.png"
            tmp_init_s = bpy.data.images.new("__init150_s", 256, 256, alpha=False)
            tmp_init_s.colorspace_settings.name = "Non-Color"
            tmp_init_s.pixels[:] = [0.25, 0.25, 0.25, 1.0] * (256 * 256)
            tmp_init_s.filepath_raw = str(orig_s150_fp)
            tmp_init_s.file_format = "PNG"
            tmp_init_s.save()
            bpy.data.images.remove(tmp_init_s, do_unlink=True)

            reuse150_s = bpy.data.images.load(str(orig_s150_fp), check_existing=False)
            reuse150_s.colorspace_settings.name = "Non-Color"
            reuse150_s.pack()
            reuse150_s.use_fake_user = True
            orig_s150_fp.unlink()
            reuse150_s_name = reuse150_s.name

            _reset_reg("256", dir150)
            bpy.ops.mesh.primitive_plane_add(size=2.0, location=(0.0, 150.0, 0.0))
            obj150s = bpy.context.active_object
            obj150s.name = "Obj150S"
            mat150s = bpy.data.materials.new("Mat150S")
            obj150s.data.materials.append(mat150s)
            nt150s = ensure_material_node_tree(mat150s)
            bsdf150s = get_node_by_type(nt150s.nodes, "BSDF_PRINCIPLED")
            bsdf150s.inputs["Roughness"].default_value = 0.80
            tex150s = nt150s.nodes.new("ShaderNodeTexImage")
            tex150s.image = reuse150_s
            nt150s.links.new(tex150s.outputs["Color"], bsdf150s.inputs["Base Color"])

            _sel_reg([obj150s], obj150s)
            props_reg.bake_make_roughness = True
            props_reg.bake_in_image = reuse150_s
            props_reg.bake_auto_set = False
            assert baker.run_pbr_bake(bpy.context), f"Bug #150 single packed bake error: {props_reg.baking_error}"

            out150s_fp = dir150 / "Obj150S_Roughness.png"
            assert reuse150_s.packed_file is not None, "Bug #150: single image lost packed_file!"
            assert abs(_image_pixel_mean(reuse150_s)[0] - 0.80) < 0.03, (
                f"Bug #150: single Reuse Image pixels not updated: {_image_pixel_mean(reuse150_s)[0]}"
            )
            assert bytes(reuse150_s.packed_file.data) == out150s_fp.read_bytes(), (
                "Bug #150: single image packed_file bytes stayed stale after bake!"
            )

            # Part B: 2-tile packed UDIM Reuse Image
            u_src150 = dir150 / "u_src"
            u_src150.mkdir(parents=True, exist_ok=True)
            for tn in (1001, 1002):
                tu = bpy.data.images.new(f"__init150_u_{tn}", 256, 256, alpha=False)
                tu.colorspace_settings.name = "Non-Color"
                tu.pixels[:] = [0.25, 0.25, 0.25, 1.0] * (256 * 256)
                tu.filepath_raw = str(u_src150 / f"u.{tn}.png")
                tu.file_format = "PNG"
                tu.save()
                bpy.data.images.remove(tu, do_unlink=True)

            reuse150_u = bpy.data.images.load(str(u_src150 / "u.1001.png"), check_existing=False)
            reuse150_u.source = "TILED"
            if 1002 not in {t.number for t in reuse150_u.tiles}:
                reuse150_u.tiles.new(tile_number=1002)
            reuse150_u.reload()
            reuse150_u.colorspace_settings.name = "Non-Color"
            reuse150_u.pack()
            reuse150_u.use_fake_user = True
            for tn in (1001, 1002):
                (u_src150 / f"u.{tn}.png").unlink()
            reuse150_u_name = reuse150_u.name

            _reset_reg("256", dir150)
            bpy.ops.mesh.primitive_plane_add(size=2.0, location=(0.0, 160.0, 0.0))
            obj150u = bpy.context.active_object
            obj150u.name = "Obj150U"
            mat150u = bpy.data.materials.new("Mat150U")
            obj150u.data.materials.append(mat150u)
            nt150u = ensure_material_node_tree(mat150u)
            get_node_by_type(nt150u.nodes, "BSDF_PRINCIPLED").inputs["Roughness"].default_value = 0.80

            _sel_reg([obj150u], obj150u)
            props_reg.udim_baking = True
            props_reg.udim_count = 2
            props_reg.bake_make_roughness = True
            props_reg.bake_in_image = reuse150_u
            props_reg.bake_auto_set = False
            assert baker.run_pbr_bake(bpy.context), f"Bug #150 UDIM packed bake error: {props_reg.baking_error}"

            out150u_1001 = dir150 / "Obj150U_Roughness.1001.png"
            out150u_1002 = dir150 / "Obj150U_Roughness.1002.png"
            assert len(reuse150_u.packed_files) == 2, f"Expected 2 packed UDIM tiles, got {len(reuse150_u.packed_files)}"
            assert abs(_image_pixel_mean(reuse150_u)[0] - 0.80) < 0.03, (
                f"Bug #150: UDIM Reuse Image stayed stale at {_image_pixel_mean(reuse150_u)[0]}!"
            )
            assert abs(_load_pixel_mean(out150u_1002, is_data=True)[0] - 0.25) < 0.03
            packed_map150 = {Path(pf.filepath).name: bytes(pf.packed_file.data) for pf in reuse150_u.packed_files}
            assert packed_map150.get("Obj150U_Roughness.1001.png") == out150u_1001.read_bytes()
            assert packed_map150.get("Obj150U_Roughness.1002.png") == out150u_1002.read_bytes()

            # Part C: Save .blend, delete external PNGs, reopen .blend and confirm packed pixels survive
            blend150 = tmp_dir / "roundtrip_bug_150.blend"
            bpy.ops.wm.save_as_mainfile(filepath=str(blend150))
            out150s_fp.unlink()
            out150u_1001.unlink()
            out150u_1002.unlink()

            bpy.ops.wm.open_mainfile(filepath=str(blend150))
            re_s = bpy.data.images[reuse150_s_name]
            re_u = bpy.data.images[reuse150_u_name]
            assert abs(_image_pixel_mean(re_s)[0] - 0.80) < 0.03, (
                f"Bug #150: reopened packed single image reverted to {_image_pixel_mean(re_s)[0]}!"
            )
            chk150_dir = tmp_dir / "reg_150_reopen_chk"
            chk150_dir.mkdir(parents=True, exist_ok=True)
            with bpy.context.temp_override(edit_image=re_u):
                bpy.ops.image.save_as(filepath=str(chk150_dir / "chk.<UDIM>.png"), copy=True, save_as_render=False)
            assert abs(_load_pixel_mean(chk150_dir / "chk.1001.png", is_data=True)[0] - 0.80) < 0.03, (
                "Bug #150: reopened UDIM packed tile 1001 lost baked pixels!"
            )
            assert abs(_load_pixel_mean(chk150_dir / "chk.1002.png", is_data=True)[0] - 0.25) < 0.03, (
                "Bug #150: reopened UDIM packed tile 1002 lost original pixels!"
            )
            print("[PASS] Bug #150 verified: packed single & UDIM Reuse Image updated and persisted in .blend")
            props_reg = get_scene_props(bpy.context)

            # Codex P2/P3 Baker regressions:
            # A. 1,100-node Base Color chain succeeds cleanly with bake_precache_ao_bevel=True
            _reset_reg("256", tmp_dir / "codex_1100")
            bpy.ops.mesh.primitive_plane_add(size=2.0, location=(0.0, 180.0, 0.0))
            o1100 = bpy.context.active_object
            o1100.name = "Obj1100Chain"
            m1100 = bpy.data.materials.new("Mat1100Chain")
            o1100.data.materials.append(m1100)
            nt1100 = ensure_material_node_tree(m1100)
            bsdf1100 = get_node_by_type(nt1100.nodes, "BSDF_PRINCIPLED")
            bsdf1100.inputs["Roughness"].default_value = 0.37
            prev_sock = None
            for idx_m in range(1100):
                mn = nt1100.nodes.new("ShaderNodeMath")
                mn.operation = "ADD"
                mn.inputs[1].default_value = 0.0001
                if prev_sock is not None:
                    nt1100.links.new(prev_sock, mn.inputs[0])
                else:
                    mn.inputs[0].default_value = 0.2
                prev_sock = mn.outputs["Value"]
            nt1100.links.new(prev_sock, bsdf1100.inputs["Base Color"])
            _sel_reg([o1100], o1100)
            props_reg.bake_precache_ao_bevel = True
            props_reg.bake_make_roughness = True
            assert baker.run_pbr_bake(bpy.context), (
                f"Codex #5: 1,100-node Base Color chain failed with precache=True: {props_reg.baking_error}"
            )
            assert abs(_load_pixel_mean(tmp_dir / "codex_1100" / "Obj1100Chain_Roughness.png", is_data=True)[0] - 0.37) < 0.03

            # B. PermissionError on staging TemporaryDirectory cleanly resets is_baking & bake_loading, allowing retry
            _reset_reg("256", tmp_dir / "codex_perm")
            props_reg.bake_make_roughness = True
            orig_tempdir_cls = baker.tempfile.TemporaryDirectory

            def _deny_stage_dir(*args, **kwargs):
                prefix = kwargs.get("prefix") or (args[2] if len(args) > 2 else "")
                if str(prefix).startswith(".bp_bake_stage_"):
                    raise PermissionError("Simulated staging PermissionError")
                return orig_tempdir_cls(*args, **kwargs)

            baker.tempfile.TemporaryDirectory = _deny_stage_dir
            try:
                ok_perm = baker.run_pbr_bake(bpy.context)
            finally:
                baker.tempfile.TemporaryDirectory = orig_tempdir_cls
            assert ok_perm is False
            assert props_reg.is_baking is False and props_reg.bake_loading is False, (
                f"Codex P2: PermissionError left is_baking={props_reg.is_baking}, bake_loading={props_reg.bake_loading}"
            )
            assert "PermissionError" in props_reg.baking_error or "Simulated" in props_reg.baking_error
            assert baker.run_pbr_bake(bpy.context), f"Retry after PermissionError failed: {props_reg.baking_error}"

            # C. 15-level diamond Mix Shader transparent branch check completes in O(depth) calls (< 64)
            import time as _t_codex

            m_tr15 = bpy.data.materials.new("DiamondTrans15")
            nt_tr15 = ensure_material_node_tree(m_tr15)
            nt_tr15.nodes.clear()
            out_tr15 = nt_tr15.nodes.new("ShaderNodeOutputMaterial")
            cur_tr = nt_tr15.nodes.new("ShaderNodeBsdfTransparent").outputs["BSDF"]
            for lvl in range(15):
                mx = nt_tr15.nodes.new("ShaderNodeMixShader")
                mx.inputs["Fac"].default_value = 0.5
                nt_tr15.links.new(cur_tr, mx.inputs[1])
                nt_tr15.links.new(cur_tr, mx.inputs[2])
                cur_tr = mx.outputs["Shader"]
            nt_tr15.links.new(cur_tr, out_tr15.inputs["Surface"])

            orig_trans_fn = baker._is_pure_transparent_branch
            trans_calls = 0

            def _counted_trans(*args, **kwargs):
                nonlocal trans_calls
                trans_calls += 1
                return orig_trans_fn(*args, **kwargs)

            baker._is_pure_transparent_branch = _counted_trans
            try:
                t_start = _t_codex.perf_counter()
                memo_tr15: dict = {}
                res_tr15 = baker._is_pure_transparent_branch(out_tr15.inputs["Surface"], memo=memo_tr15)
                dt_tr15 = _t_codex.perf_counter() - t_start
            finally:
                baker._is_pure_transparent_branch = orig_trans_fn
            assert res_tr15 is True
            assert trans_calls <= 64 and dt_tr15 < 0.05, (
                f"Codex #4: 15-level diamond Mix did {trans_calls} calls in {dt_tr15:.3f}s (expected <= 64 calls)"
            )

            # D. 2-tile flat & bumpy UDIM DirectX normal parity (GL+DX vs DX-only) byte-for-byte & 8-bit buffer check
            bpy.ops.mesh.primitive_grid_add(x_subdivisions=2, y_subdivisions=1, size=2.0, location=(0.0, 200.0, 0.0))
            o_udx = bpy.context.active_object
            o_udx.name = "UDIMDxParityObj"
            uv_udx = o_udx.data.uv_layers.active.data
            for poly in o_udx.data.polygons:
                xs = [o_udx.data.vertices[vi].co.x for vi in poly.vertices]
                off = 1.0 if sum(xs) / len(xs) > 0.0 else 0.0
                for li in poly.loop_indices:
                    v = o_udx.data.vertices[o_udx.data.loops[li].vertex_index].co
                    u_l = (v.x + 1.0) if off == 0.0 else v.x
                    v_l = (v.y + 1.0) * 0.5
                    uv_udx[li].uv = (off + max(0.05, min(0.95, u_l)), max(0.05, min(0.95, v_l)))
            m_udx = bpy.data.materials.new("UDIMDxParityMat")
            nt_udx = ensure_material_node_tree(m_udx)
            bsdf_udx = get_node_by_type(nt_udx.nodes, "BSDF_PRINCIPLED")
            o_udx.data.materials.append(m_udx)
            _sel_reg([o_udx], o_udx)

            orig_create_bimg = baker._create_bake_image
            recorded_norm_floats: list[bool] = []

            def _spy_create_bimg(*args, **kwargs):
                float_buf = bool(kwargs.get("float_buffer", args[3] if len(args) > 3 else False))
                if args and ("_Normal" in str(args[0]) or "_NDirectX" in str(args[0])):
                    recorded_norm_floats.append(float_buf)
                return orig_create_bimg(*args, **kwargs)

            for surf_kind in ("flat", "bumpy"):
                if surf_kind == "bumpy":
                    n_tex_udx = nt_udx.nodes.new("ShaderNodeTexNoise")
                    n_tex_udx.inputs["Scale"].default_value = 9.0
                    bmp_udx = nt_udx.nodes.new("ShaderNodeBump")
                    bmp_udx.inputs["Strength"].default_value = 0.6
                    nt_udx.links.new(n_tex_udx.outputs["Fac"], bmp_udx.inputs["Height"])
                    nt_udx.links.new(bmp_udx.outputs["Normal"], bsdf_udx.inputs["Normal"])

                for fmt_case, bits16, ext_c, tol in (
                    ("PNG", False, "png", 0.0),
                    ("PNG", True, "png", 0.0),
                    ("OPEN_EXR", True, "exr", 0.0),
                ):
                    recorded_norm_floats.clear()
                    _reset_reg("256", tmp_dir / f"udx_solo_{surf_kind}_{fmt_case}_{bits16}")
                    props_reg.bake_margin = 4
                    props_reg.bake_samples_data = 4
                    props_reg.bake_image_format = fmt_case
                    props_reg.bake_normal_16bit = bits16
                    props_reg.udim_baking = True
                    props_reg.udim_count = 2
                    props_reg.bake_normal_directx = True
                    baker._create_bake_image = _spy_create_bimg
                    try:
                        assert baker.run_pbr_bake(bpy.context), props_reg.baking_error
                    finally:
                        baker._create_bake_image = orig_create_bimg
                    expected_flt = bool(fmt_case == "OPEN_EXR" or bits16)
                    assert recorded_norm_floats == [expected_flt], (
                        f"Codex P3 normal buffer float mismatch ({surf_kind} {fmt_case} 16b={bits16}): "
                        f"got {recorded_norm_floats}, expected {[expected_flt]}"
                    )

                    recorded_norm_floats.clear()
                    _reset_reg("256", tmp_dir / f"udx_both_{surf_kind}_{fmt_case}_{bits16}")
                    props_reg.bake_margin = 4
                    props_reg.bake_samples_data = 4
                    props_reg.bake_image_format = fmt_case
                    props_reg.bake_normal_16bit = bits16
                    props_reg.udim_baking = True
                    props_reg.udim_count = 2
                    props_reg.bake_make_normal = True
                    props_reg.bake_normal_directx = True
                    baker._create_bake_image = _spy_create_bimg
                    try:
                        assert baker.run_pbr_bake(bpy.context), props_reg.baking_error
                    finally:
                        baker._create_bake_image = orig_create_bimg
                    assert recorded_norm_floats == [expected_flt, expected_flt], (
                        f"Codex P3 GL+DX buffer float mismatch: {recorded_norm_floats}"
                    )

                    for tnum in (1001, 1002):
                        p_s = (
                            tmp_dir
                            / f"udx_solo_{surf_kind}_{fmt_case}_{bits16}"
                            / f"UDIMDxParityObj_NDirectX.{tnum}.{ext_c}"
                        )
                        p_b = (
                            tmp_dir
                            / f"udx_both_{surf_kind}_{fmt_case}_{bits16}"
                            / f"UDIMDxParityObj_NDirectX.{tnum}.{ext_c}"
                        )
                        assert p_s.read_bytes() == p_b.read_bytes(), (
                            f"Codex P3 UDIM DX bytes differ ({surf_kind} {fmt_case} 16b={bits16} tile={tnum})"
                        )
                        im_s = bpy.data.images.load(str(p_s), check_existing=False)
                        im_b = bpy.data.images.load(str(p_b), check_existing=False)
                        try:
                            im_s.colorspace_settings.name = "Non-Color"
                            im_b.colorspace_settings.name = "Non-Color"
                            arr_s = np.empty(256 * 256 * 4, dtype=np.float32)
                            arr_b = np.empty(256 * 256 * 4, dtype=np.float32)
                            im_s.pixels.foreach_get(arr_s)
                            im_b.pixels.foreach_get(arr_b)
                            max_d = float(np.max(np.abs(arr_s - arr_b)))
                            assert max_d <= tol, (
                                f"Codex #6 UDIM DX mismatch ({surf_kind} {fmt_case} 16bit={bits16} tile={tnum}): "
                                f"max_diff={max_d}"
                            )
                        finally:
                            bpy.data.images.remove(im_s, do_unlink=True)
                            bpy.data.images.remove(im_b, do_unlink=True)

            print("[PASS] Codex P2/P3 baker regressions verified: 1,100-node chain, PermissionError reset, O(depth) transparent Mix, byte-exact bumpy UDIM DX parity & 8-bit buffer")

    finally:
        blend_painter_3d.unregister()

    print("[PASS] Phase 5 all checks succeeded!")


if __name__ == "__main__":
    run_tests()
