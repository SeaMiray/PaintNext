"""Phase 3 Verification Gate: Decal depth & backface culling pixel bake, Pure-NumPy EDT, Outliner."""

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


def _create_three_wall_mesh() -> bpy.types.Object:
    """Create mesh with 3 distinct UV-mapped quads to verify Z-clip & backface culling."""
    mesh = bpy.data.meshes.new("ThreeWallMesh")
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    def add_quad(z_val: float, flip_normal: bool, u0: float, u1: float) -> None:
        coords = [(-0.4, -0.4, z_val), (0.4, -0.4, z_val), (0.4, 0.4, z_val), (-0.4, 0.4, z_val)]
        uvs = [(u0, 0.05), (u1, 0.05), (u1, 0.95), (u0, 0.95)]
        if flip_normal:
            coords = list(reversed(coords))
            uvs = list(reversed(uvs))
        verts = [bm.verts.new(c) for c in coords]
        face = bm.faces.new(verts)
        for loop, uv in zip(face.loops, uvs):
            loop[uv_layer].uv = uv

    # 1. Inner wall at z=0.0 facing +Z -> UV left [0.02..0.30]
    add_quad(0.0, False, 0.02, 0.30)
    # 2. Outer back wall at z=-0.05 facing -Z (inside depth box, opposite normal!) -> UV mid [0.36..0.64]
    add_quad(-0.05, True, 0.36, 0.64)
    # 3. Far front wall at z=+2.0 facing +Z (same normal, outside Depth Front=0.5!) -> UV right [0.70..0.98]
    add_quad(2.0, False, 0.70, 0.98)

    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new("ThreeWallObj", mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def _save_test_rgba_png(path: Path, width: int = 256, height: int = 256) -> None:
    """Save an RGBA PNG with centered opaque red square for decal & EDT gradient testing."""
    img = bpy.data.images.new("__tmp_decal_src", width=width, height=height, alpha=True)
    try:
        arr = np.zeros((height, width, 4), dtype=np.float32)
        arr[height // 4 : 3 * height // 4, width // 4 : 3 * width // 4] = (1.0, 0.1, 0.1, 1.0)
        img.pixels.foreach_set(arr.ravel())
        scene = bpy.context.scene
        iset = scene.render.image_settings
        iset.file_format = "PNG"
        iset.color_mode = "RGBA"
        iset.color_depth = "8"
        img.save_render(filepath=str(path), scene=scene)
    finally:
        bpy.data.images.remove(img, do_unlink=True)


def _bake_socket_to_array(obj: bpy.types.Object, mat: bpy.types.Material, width: int = 96, height: int = 32) -> np.ndarray:
    """Bake active material surface emission onto an image and return (H, W, 4) float32 array."""
    bake_img = bpy.data.images.new("__bp_test_bake", width=width, height=height, alpha=False, float_buffer=True)
    bake_img.colorspace_settings.name = "Non-Color"
    tree = mat.node_tree
    tex_node = tree.nodes.new("ShaderNodeTexImage")
    tex_node.image = bake_img
    tree.nodes.active = tex_node

    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 1
    scene.render.bake.margin = 0
    scene.render.bake.use_clear = True

    for o in bpy.context.selected_objects:
        o.select_set(False)
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.bake(type="EMIT")

    buf = np.empty(width * height * 4, dtype=np.float32)
    bake_img.pixels.foreach_get(buf)
    tree.nodes.remove(tex_node)
    bpy.data.images.remove(bake_img, do_unlink=True)
    return buf.reshape((height, width, 4))


def run_tests() -> None:
    import blend_painter_3d
    from blend_painter_3d.constants import DEFAULT_DECAL_COLLECTION
    from blend_painter_3d.core import decal_engine
    from blend_painter_3d.core.context_utils import ensure_material_node_tree, get_node_by_type

    blend_painter_3d.register()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            src_png = tmp_dir / "logo_test.png"
            _save_test_rgba_png(src_png, 512, 512)

            # 1. Pure-NumPy EDT gradient generation (no OpenCV)
            t0 = time.perf_counter()
            grad_path = decal_engine.generate_worn_edge_gradient(str(src_png), edge_width=64)
            edt_ms = (time.perf_counter() - t0) * 1000.0
            assert grad_path and Path(grad_path).exists()
            gimg = bpy.data.images.load(grad_path, check_existing=False)
            gbuf = np.empty(gimg.size[0] * gimg.size[1] * 4, dtype=np.float32)
            gimg.pixels.foreach_get(gbuf)
            g2d = gbuf.reshape((gimg.size[1], gimg.size[0], 4))[:, :, 0]
            assert g2d[256, 256] > 0.9, f"Center of shape should be 1.0, got {g2d[256, 256]}"
            assert g2d[10, 10] < 0.05, f"Outside shape should be 0.0, got {g2d[10, 10]}"
            assert 0.2 < g2d[160, 256] < 0.8, f"Mid edge transition expected, got {g2d[160, 256]}"
            bpy.data.images.remove(gimg, do_unlink=True)
            print(f"[PASS] Pure-NumPy 2D EDT gradient (512x512) generated in {edt_ms:.1f} ms")

            # 2. Setup 3-wall mesh & BP Decal (Full red solid so UV covers entire quad)
            solid_png = tmp_dir / "solid_red.png"
            simg = bpy.data.images.new("__solid_red", width=64, height=64, alpha=True)
            sarr = np.ones((64, 64, 4), dtype=np.float32)
            sarr[:, :, 1] = 0.0
            sarr[:, :, 2] = 0.0
            simg.pixels.foreach_set(sarr.ravel())
            bpy.context.scene.render.image_settings.file_format = "PNG"
            bpy.context.scene.render.image_settings.color_mode = "RGBA"
            simg.save_render(filepath=str(solid_png), scene=bpy.context.scene)
            bpy.data.images.remove(simg, do_unlink=True)

            obj = _create_three_wall_mesh()
            mat = bpy.data.materials.new("DecalPixelTestMat")
            obj.data.materials.append(mat)
            bpy.context.view_layer.objects.active = obj
            tree = ensure_material_node_tree(mat)

            ok = decal_engine.create_decal_from_operator(bpy.context, mode="BASIC", filepath=str(solid_png))
            assert ok
            decal_node = tree.nodes.active
            assert decal_node is not None and decal_node.node_tree.get("bp_is_decal")
            decal_node_count = len(decal_node.node_tree.nodes)
            assert decal_node_count <= 55, f"Expected ultra-light BP Decal (<=55 nodes), got {decal_node_count}"

            # Check Outliner collection, CUBE display, naming
            col = bpy.data.collections.get(DEFAULT_DECAL_COLLECTION)
            assert col is not None and len(col.objects) == 1
            empty = decal_engine.get_decal_projector(decal_node)
            assert empty is not None and empty.name in col.objects
            assert empty.empty_display_type == "CUBE" and abs(empty.empty_display_size - 0.5) < 1e-4
            assert empty.parent == obj
            print(f"[PASS] BP Decal created ({decal_node_count} nodes vs 114 old) in '{col.name}' as CUBE '{empty.name}'")

            # Wire Decal Mask -> Emission -> Material Output for pixel bake verification
            mat_out = get_node_by_type(tree.nodes, "OUTPUT_MATERIAL")
            emit = tree.nodes.new("ShaderNodeEmission")
            tree.links.new(decal_node.outputs["Mask"], emit.inputs["Color"])
            tree.links.new(emit.outputs["Emission"], mat_out.inputs["Surface"])

            # 3A. Front Only mode (default=0.0): Inner(+Z)=1, Outer(-Z)=0, Far(+Z z=2)=0
            bpy.context.view_layer.update()
            px_front = _bake_socket_to_array(obj, mat)
            inner_val = float(px_front[8:24, 6:24, 0].mean())
            outer_val = float(px_front[8:24, 38:56, 0].mean())
            far_val = float(px_front[8:24, 70:88, 0].mean())
            assert inner_val > 0.90, f"Inner wall should receive decal (>0.9), got {inner_val:.3f}"
            assert outer_val < 0.05, f"Outer opposite wall MUST be culled (<0.05), got {outer_val:.3f}"
            assert far_val < 0.05, f"Far wall outside Depth Front MUST be culled (<0.05), got {far_val:.3f}"
            print(f"[PASS] Front-Only + Z-Bounds Pixel Test: inner={inner_val:.3f}, outer={outer_val:.3f}, far={far_val:.3f}")

            # 3B. Both Sides mode (1.0): Outer(-Z) inside Z box becomes visible (>0.9), Far(+Z z=2) stays culled (<0.05)
            decal_node.inputs["Facing Mode (0:Front 1:Both 2:Back)"].default_value = 1.0
            bpy.context.view_layer.update()
            px_both = _bake_socket_to_array(obj, mat)
            outer_both = float(px_both[8:24, 38:56, 0].mean())
            far_both = float(px_both[8:24, 70:88, 0].mean())
            assert outer_both > 0.90, f"Both Sides should show on outer wall (>0.9), got {outer_both:.3f}"
            assert far_both < 0.05, f"Far wall must still be Z-clipped (<0.05), got {far_both:.3f}"
            print(f"[PASS] Both-Sides Pixel Test: outer={outer_both:.3f}, far={far_both:.3f}")

            # 3C. Back to Front Only + Rotate parent mesh (45 deg X, 30 deg Y) -> Drivers track world rotation!
            decal_node.inputs["Facing Mode (0:Front 1:Both 2:Back)"].default_value = 0.0
            obj.rotation_euler = (math.radians(45.0), math.radians(30.0), 0.0)
            bpy.context.view_layer.update()
            px_rot = _bake_socket_to_array(obj, mat)
            inner_rot = float(px_rot[8:24, 6:24, 0].mean())
            outer_rot = float(px_rot[8:24, 38:56, 0].mean())
            assert inner_rot > 0.90, f"Rotated parented inner wall failed (>0.9), got {inner_rot:.3f}"
            assert outer_rot < 0.05, f"Rotated parented outer wall failed culling (<0.05), got {outer_rot:.3f}"
            print(f"[PASS] Parented Rotated Mesh Driver Test: inner={inner_rot:.3f}, outer={outer_rot:.3f}")

            # 4. Duplicate, Sync & Toggle Module tests
            tree.nodes.active = decal_node
            assert decal_engine.duplicate_active_decal(bpy.context)
            dup_node = tree.nodes.active
            dup_empty = decal_engine.get_decal_projector(dup_node)
            assert dup_node != decal_node and dup_empty is not None and dup_empty != empty
            assert len(col.objects) == 2

            decal_node.select = True
            dup_node.select = True
            tree.nodes.active = decal_node
            assert decal_engine.sync_selected_decals(bpy.context)
            assert decal_engine.get_decal_projector(dup_node) == empty
            assert len(col.objects) == 1, "Orphaned duplicate Empty should be cleaned on sync"

            assert decal_engine.toggle_decal_module(bpy.context, "BUMP")
            assert "Bump Normal" in decal_node.outputs
            assert decal_engine.toggle_decal_module(bpy.context, "ARRAY")
            assert "Array X" in decal_node.inputs
            print("[PASS] Duplicate, Sync & Modular (+Bump/+Array) verified cleanly")

            # 5. Bug #15: select_node_for_projector identifies mat/node BEFORE switching active object to Empty
            for n in tree.nodes:
                n.select = False
            emit.select = True
            tree.nodes.active = emit
            assert decal_engine.select_node_for_projector(bpy.context, empty.name)
            assert bpy.context.view_layer.objects.active == empty
            assert tree.nodes.active == decal_node and decal_node.select is True
            print("[PASS] select_node_for_projector selected BOTH Empty and Decal node")

            # 6. Bug #14: Exact inverse-transpose culling normal under non-uniform parent scale (4,1,1) + child rot
            parent_empty = bpy.data.objects.new("ScaleParent", None)
            bpy.context.scene.collection.objects.link(parent_empty)
            parent_empty.scale = (4.0, 1.0, 1.0)
            empty.parent = parent_empty
            empty.matrix_parent_inverse.identity()
            empty.rotation_euler = (math.radians(40.0), math.radians(20.0), math.radians(35.0))
            deps = bpy.context.evaluated_depsgraph_get()
            deps.update()
            mat_eval = mat.evaluated_get(deps)
            nt_eval = mat_eval.node_tree.nodes[decal_node.name].node_tree
            vx = Vector([nt_eval.nodes["BP_Proj_ColX"].inputs[i].default_value for i in range(3)])
            vy = Vector([nt_eval.nodes["BP_Proj_ColY"].inputs[i].default_value for i in range(3)])
            vz = Vector([nt_eval.nodes["BP_Proj_ColZ"].inputs[i].default_value for i in range(3)])
            c_xy = vx.cross(vy)
            if c_xy.dot(vz) < 0:
                c_xy = -c_xy
            got_n = c_xy.normalized()
            exact_n = (empty.matrix_world.to_3x3().inverted().transposed() @ Vector((0.0, 0.0, 1.0))).normalized()
            ang_err = math.degrees(got_n.angle(exact_n))
            assert ang_err < 0.05, f"Non-uniform parent scale normal error too high: {ang_err:.4f} deg"
            print(f"[PASS] Non-uniform scale (4,1,1) projector normal exact (err={ang_err:.6f} deg)")

            # 7. Bug #11: PBR decal without dedicated Alpha file respects Base Color Alpha
            pbr_col_png = tmp_dir / "crate_BaseColor.png"
            p_im = bpy.data.images.new("__pbr_col_half", width=64, height=64, alpha=True)
            parr = np.zeros((64, 64, 4), dtype=np.float32)
            parr[:, :32] = (1.0, 0.2, 0.2, 1.0)  # Left X=[-0.5..0] opaque
            parr[:, 32:] = (0.2, 0.2, 1.0, 0.0)  # Right X=[0..0.5] transparent
            p_im.pixels.foreach_set(parr.ravel())
            bpy.context.scene.render.image_settings.file_format = "PNG"
            bpy.context.scene.render.image_settings.color_mode = "RGBA"
            p_im.save_render(filepath=str(pbr_col_png), scene=bpy.context.scene)
            bpy.data.images.remove(p_im, do_unlink=True)

            pbr_plane_obj = obj
            pbr_plane_obj.rotation_euler = (0.0, 0.0, 0.0)
            pbr_mat = bpy.data.materials.new("PBRDecalAlphaMat")
            pbr_plane_obj.data.materials[0] = pbr_mat
            bpy.context.view_layer.objects.active = pbr_plane_obj
            pbr_tree = ensure_material_node_tree(pbr_mat)
            assert decal_engine.create_decal_from_operator(bpy.context, mode="PBR", filepath=str(pbr_col_png))
            pbr_node = pbr_tree.nodes.active
            pbr_out = get_node_by_type(pbr_tree.nodes, "OUTPUT_MATERIAL")
            pbr_emit = pbr_tree.nodes.new("ShaderNodeEmission")
            pbr_tree.links.new(pbr_node.outputs["Mask"], pbr_emit.inputs["Color"])
            pbr_tree.links.new(pbr_emit.outputs["Emission"], pbr_out.inputs["Surface"])
            bpy.context.view_layer.update()
            # Inner quad spans X in [-0.4, +0.4], UV in [0.02..0.30] -> left half U in [0.02..0.15], right [0.17..0.30]
            px_pbr = _bake_socket_to_array(pbr_plane_obj, pbr_mat)
            opaque_val = float(px_pbr[8:24, 6:12, 0].mean())
            transp_val = float(px_pbr[8:24, 19:25, 0].mean())
            assert opaque_val > 0.90, f"PBR opaque region should be >0.9, got {opaque_val:.3f}"
            assert transp_val < 0.05, f"PBR transparent region MUST be <0.05 (not 0.285), got {transp_val:.3f}"
            print(f"[PASS] PBR Decal BaseColor Alpha fallback verified (opaque={opaque_val:.3f}, transparent={transp_val:.3f})")

            # 8. Bug #21: Right-to-left PBR map role detection ignores prefix tokens (metal_panel_*)
            from types import SimpleNamespace

            mp_bc = tmp_dir / "metal_panel_basecolor.png"
            mp_rg = tmp_dir / "metal_panel_roughness.png"
            mp_nm = tmp_dir / "metal_panel_normal.png"
            for mp_fp, rgba in ((mp_bc, (0.8, 0.2, 0.2, 1.0)), (mp_rg, (0.3, 0.3, 0.3, 1.0)), (mp_nm, (0.5, 0.5, 1.0, 1.0))):
                im_tmp = bpy.data.images.new(mp_fp.stem, 16, 16)
                im_tmp.pixels.foreach_set([c for _ in range(16 * 16) for c in rgba])
                im_tmp.save_render(filepath=str(mp_fp), scene=bpy.context.scene)
                bpy.data.images.remove(im_tmp, do_unlink=True)

            assert decal_engine.create_decal_from_operator(
                bpy.context,
                mode="PBR",
                filepath=str(mp_bc),
                files=[SimpleNamespace(name=mp_bc.name), SimpleNamespace(name=mp_rg.name), SimpleNamespace(name=mp_nm.name)],
            )
            mp_node = pbr_tree.nodes.active
            assert mp_node.node_tree.nodes["Color_Tex"].image is not None and "basecolor" in mp_node.node_tree.nodes["Color_Tex"].image.name
            assert mp_node.node_tree.nodes["Roughness_Tex"].image is not None and "roughness" in mp_node.node_tree.nodes["Roughness_Tex"].image.name
            assert mp_node.node_tree.nodes["Normal_Tex"].image is not None and "normal" in mp_node.node_tree.nodes["Normal_Tex"].image.name
            assert mp_node.node_tree.nodes["Metallic_Tex"].image is None, "Bug #21: metal_* prefix misclassified as Metallic!"
            print("[PASS] Bug #21 verified: metal_panel_* mapped cleanly to basecolor/roughness/normal")

            # 9. Bug #22: Duplicate nested procedural decal isolates projector child group without mutating source
            nest_src_empty = decal_engine.create_projector_empty(bpy.context, "NestSrcEmpty")
            proj_child_nt = bpy.data.node_groups.new("NestedProjChild", "ShaderNodeTree")
            proj_child_nt.interface.new_socket("Out", in_out="OUTPUT", socket_type="NodeSocketVector")
            pc_tc = proj_child_nt.nodes.new("ShaderNodeTexCoord")
            pc_tc.object = nest_src_empty
            pc_out = proj_child_nt.nodes.new("NodeGroupOutput")
            proj_child_nt.links.new(pc_tc.outputs["Object"], pc_out.inputs["Out"])

            util_child_nt = bpy.data.node_groups.new("NestedUtilChild", "ShaderNodeTree")
            util_child_nt.interface.new_socket("Val", in_out="OUTPUT", socket_type="NodeSocketFloat")
            uc_v = util_child_nt.nodes.new("ShaderNodeValue")
            uc_out = util_child_nt.nodes.new("NodeGroupOutput")
            util_child_nt.links.new(uc_v.outputs[0], uc_out.inputs["Val"])

            parent_dec_nt = bpy.data.node_groups.new("NestedProcDecal", "ShaderNodeTree")
            parent_dec_nt["bp_is_decal"] = True
            parent_dec_nt["bp_projector_name"] = nest_src_empty.name
            g_pc = parent_dec_nt.nodes.new("ShaderNodeGroup")
            g_pc.name = "ChildProj"
            g_pc.node_tree = proj_child_nt
            g_uc = parent_dec_nt.nodes.new("ShaderNodeGroup")
            g_uc.name = "ChildUtil"
            g_uc.node_tree = util_child_nt

            orig_nest_node = pbr_tree.nodes.new("ShaderNodeGroup")
            orig_nest_node.node_tree = parent_dec_nt
            pbr_tree.nodes.active = orig_nest_node
            assert decal_engine.duplicate_active_decal(bpy.context)
            dup_nest_node = pbr_tree.nodes.active
            assert dup_nest_node != orig_nest_node
            dup_proj_nt = dup_nest_node.node_tree.nodes["ChildProj"].node_tree
            assert dup_proj_nt != proj_child_nt, "Bug #22: duplicated decal still shares projector child group!"
            assert proj_child_nt.nodes["Texture Coordinate"].object == nest_src_empty, "Bug #22: original projector mutated!"
            assert dup_proj_nt.nodes["Texture Coordinate"].object != nest_src_empty
            assert dup_nest_node.node_tree.nodes["ChildUtil"].node_tree == util_child_nt
            print("[PASS] Bug #22 verified: nested projector child group cloned safely; utility group shared")

            # 10. Bug #23: NORMAL and PBR decal Normal vectors rotate with projector Z angle (0 deg vs 90 deg)
            n_tilted_png = tmp_dir / "tilt_x_normal.png"
            t_im = bpy.data.images.new("__tilt_x_norm", 32, 32, alpha=False)
            t_im.colorspace_settings.name = "Non-Color"
            nx_rgb = (0.8535534, 0.5, 0.8535534, 1.0)  # tangent-space (+0.7071, 0, +0.7071) -> +X tilt
            t_im.pixels.foreach_set([c for _ in range(32 * 32) for c in nx_rgb])
            prev_vt = bpy.context.scene.view_settings.view_transform
            bpy.context.scene.view_settings.view_transform = "Raw"
            try:
                t_im.save_render(filepath=str(n_tilted_png), scene=bpy.context.scene)
            finally:
                bpy.context.scene.view_settings.view_transform = prev_vt
            bpy.data.images.remove(t_im, do_unlink=True)

            # Build flat ground plane centered at origin so world normal is (0, 0, 1)
            nrm_plane_mesh = bpy.data.meshes.new("NormRotPlaneMesh")
            bm_np = bmesh.new()
            uv_np = bm_np.loops.layers.uv.new("UVMap")
            va = bm_np.verts.new((-0.4, -0.4, 0.0))
            vb = bm_np.verts.new((0.4, -0.4, 0.0))
            vc = bm_np.verts.new((0.4, 0.4, 0.0))
            vd = bm_np.verts.new((-0.4, 0.4, 0.0))
            fn = bm_np.faces.new((va, vb, vc, vd))
            for lp, uvc in zip(fn.loops, [(0.05, 0.05), (0.95, 0.05), (0.95, 0.95), (0.05, 0.95)]):
                lp[uv_np].uv = uvc
            bm_np.normal_update()
            bm_np.to_mesh(nrm_plane_mesh)
            bm_np.free()

            nrm_obj = bpy.data.objects.new("NormRotPlane", nrm_plane_mesh)
            bpy.context.scene.collection.objects.link(nrm_obj)
            nrm_mat = bpy.data.materials.new("NormRotMat")
            nrm_obj.data.materials.append(nrm_mat)
            bpy.context.view_layer.objects.active = nrm_obj
            nrm_tree = ensure_material_node_tree(nrm_mat)
            nrm_out = get_node_by_type(nrm_tree.nodes, "OUTPUT_MATERIAL")
            nrm_emit = nrm_tree.nodes.new("ShaderNodeEmission")
            nrm_tree.links.new(nrm_emit.outputs["Emission"], nrm_out.inputs["Surface"])

            for d_mode, kw_args in (
                ("NORMAL", {"filepath": str(n_tilted_png)}),
                ("PBR", {"filepath": str(n_tilted_png), "files": [SimpleNamespace(name=n_tilted_png.name)]}),
            ):
                assert decal_engine.create_decal_from_operator(bpy.context, mode=d_mode, **kw_args)
                dn = nrm_tree.nodes.active
                dn.inputs["Mask"].default_value = 1.0
                if d_mode == "PBR":
                    # Override alpha_mul for unit check by linking Mask=1 via raw normal mix test:
                    # instead attach a 100% alpha basecolor or temporarily inspect BP_Alpha_Mul -> 1
                    dn.node_tree.nodes["BP_Alpha_Mul"].inputs[0].default_value = 1.0
                    for lk in list(dn.node_tree.nodes["BP_Alpha_Mul"].inputs[0].links):
                        dn.node_tree.links.remove(lk)
                proj = decal_engine.get_decal_projector(dn)
                proj.location = (0.0, 0.0, 0.0)
                nrm_tree.links.new(dn.outputs["Normal"], nrm_emit.inputs["Color"])

                # 0 deg around Z -> world normal ~ (+0.707, 0.0, +0.707)
                proj.rotation_euler = (0.0, 0.0, 0.0)
                bpy.context.view_layer.update()
                arr_0 = _bake_socket_to_array(nrm_obj, nrm_mat, width=16, height=16)
                v0 = arr_0[4:12, 4:12, :3].mean(axis=(0, 1))
                assert abs(v0[0] - 0.707) < 0.05 and abs(v0[1]) < 0.05 and abs(v0[2] - 0.707) < 0.05, (
                    f"Bug #23 ({d_mode} 0 deg): expected (~0.707,0,0.707), got {v0.tolist()}"
                )

                # +90 deg around Z -> projector U points +Y -> world normal ~ (0.0, +0.707, +0.707)
                proj.rotation_euler = (0.0, 0.0, math.radians(90.0))
                bpy.context.view_layer.update()
                arr_90 = _bake_socket_to_array(nrm_obj, nrm_mat, width=16, height=16)
                v90 = arr_90[4:12, 4:12, :3].mean(axis=(0, 1))
                assert abs(v90[0]) < 0.05 and abs(v90[1] - 0.707) < 0.05 and abs(v90[2] - 0.707) < 0.05, (
                    f"Bug #23 ({d_mode} 90 deg): expected (0,~0.707,0.707), got {v90.tolist()}"
                )
            print("[PASS] Bug #23 verified: NORMAL & PBR decal normals track Z=0 deg -> +90 deg rotation")

            # 11. Bug #49: Worn decal must not overwrite pre-existing <stem>_edge_gradient.png in asset folder
            worn_dir = tmp_dir / "worn_collision"
            worn_dir.mkdir(parents=True, exist_ok=True)
            logo_png = worn_dir / "logo.png"
            _save_test_rgba_png(logo_png, 32, 32)
            sentinel_grad = worn_dir / "logo_edge_gradient.png"
            _save_test_rgba_png(sentinel_grad, 16, 16)
            sentinel_bytes = sentinel_grad.read_bytes()

            assert decal_engine.create_decal_from_operator(bpy.context, mode="WORN", filepath=str(logo_png))
            worn_node = nrm_tree.nodes.active
            assert sentinel_grad.read_bytes() == sentinel_bytes, "Bug #49: Worn decal overwrote pre-existing logo_edge_gradient.png!"
            worn_grad_img = worn_node.node_tree.nodes["Edge_Gradient"].image
            assert worn_grad_img is not None and worn_grad_img.size[0] == 32 and worn_grad_img.size[1] == 32
            assert worn_grad_img.packed_file is not None, "Expected packed Worn Edge_Gradient image"
            w_buf = np.empty(32 * 32 * 4, dtype=np.float32)
            worn_grad_img.pixels.foreach_get(w_buf)
            w_2d = w_buf.reshape((32, 32, 4))[:, :, 0]
            assert w_2d[16, 16] > 0.04 and w_2d[1, 1] < 0.01, f"Invalid packed Worn EDT pixels: {w_2d[16,16]}, {w_2d[1,1]}"
            alt_grad_path = decal_engine.generate_worn_edge_gradient(str(logo_png), edge_width=16)
            assert alt_grad_path and Path(alt_grad_path).exists() and Path(alt_grad_path) != sentinel_grad
            assert sentinel_grad.read_bytes() == sentinel_bytes, "Bug #49: direct EDT overwrote pre-existing gradient!"
            print("[PASS] Bug #49 verified: Worn decal preserved pre-existing <stem>_edge_gradient.png")

            # 12. Bug #59: Duplicating decal after moving parent mesh preserves world location
            bpy.ops.mesh.primitive_plane_add(size=1.0, location=(0.0, 0.0, 0.0))
            mv_obj = bpy.context.active_object
            mv_obj.name = "MovedParentMesh"
            mv_mat = bpy.data.materials.new("MovedParentMat")
            mv_obj.data.materials.append(mv_mat)
            mv_tree = ensure_material_node_tree(mv_mat)
            assert decal_engine.create_decal_from_operator(bpy.context, mode="BASIC", filepath=str(solid_png))
            orig_dnode = mv_tree.nodes.active
            orig_proj = decal_engine.get_decal_projector(orig_dnode)
            assert orig_proj is not None and orig_proj.parent == mv_obj

            mv_obj.location = (3.0, 0.0, 0.0)
            bpy.context.view_layer.update()
            assert abs(orig_proj.matrix_world.translation.x - 3.0) < 1e-4

            mv_tree.nodes.active = orig_dnode
            assert decal_engine.duplicate_active_decal(bpy.context)
            dup_dnode = mv_tree.nodes.active
            dup_proj = decal_engine.get_decal_projector(dup_dnode)
            assert dup_proj is not None and dup_proj != orig_proj and dup_proj.parent == mv_obj
            d_pos = dup_proj.matrix_world.translation
            assert abs(d_pos.x - 3.0) < 1e-4 and abs(d_pos.y) < 1e-4 and abs(d_pos.z) < 1e-4, (
                f"Bug #59: duplicated projector drifted to {tuple(d_pos)} instead of (3, 0, 0)!"
            )
            print(f"[PASS] Bug #59 verified: duplicated projector after parent move stayed at {tuple(round(c,3) for c in d_pos)}")

            # 13. Bugs #65 & #107: Sync safely removes unused decal empty & orphaned group without deleting unrelated mesh
            bpy.ops.mesh.primitive_plane_add(size=1.0, location=(0.0, 0.0, 0.0))
            sync_plane = bpy.context.active_object
            sync_mat = bpy.data.materials.new("SyncSafeMat")
            sync_plane.data.materials.append(sync_mat)
            sync_tree = ensure_material_node_tree(sync_mat)
            assert decal_engine.create_decal_from_operator(bpy.context, mode="BASIC", filepath=str(solid_png))
            d_a = sync_tree.nodes.active
            empty_a = decal_engine.get_decal_projector(d_a)
            assert empty_a is not None

            assert decal_engine.create_decal_from_operator(bpy.context, mode="BASIC", filepath=str(solid_png))
            d_b = sync_tree.nodes.active
            empty_b = decal_engine.get_decal_projector(d_b)
            assert empty_b is not None and empty_b != empty_a
            old_b_name = empty_b.name
            renamed_b_name = f"{old_b_name}_Renamed"
            empty_b.name = renamed_b_name

            # Create unrelated mesh reusing B's old Empty name
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=(6.0, 0.0, 0.0))
            unrelated_cube = bpy.context.active_object
            unrelated_cube.name = old_b_name
            bpy.context.view_layer.objects.active = sync_plane
            sync_plane.select_set(True)

            # Test #65 first with A and renamed-B selected (B also still has a second user? No, just sync A<-B)
            # First clone d_b to another node so renamed empty_b stays referenced or verify renamed empty_b removal (#107)
            for n in sync_tree.nodes:
                n.select = False
            d_a.select = True
            d_b.select = True
            sync_tree.nodes.active = d_a
            with bpy.context.temp_override(object=sync_plane, active_object=sync_plane, material=sync_mat):
                res_sync = bpy.ops.bp.sync_decals()
            assert "FINISHED" in res_sync
            assert unrelated_cube.name in bpy.data.objects, "Bug #65: unrelated cube reusing old projector name was deleted!"
            assert decal_engine.get_decal_projector(d_b) == empty_a
            assert renamed_b_name not in bpy.data.objects, (
                f"Bug #107: orphaned old projector Empty '{renamed_b_name}' remained after Sync!"
            )
            orphan_decal_groups = [
                ng.name
                for ng in bpy.data.node_groups
                if ng.get("bp_is_decal") and decal_engine._count_real_node_group_users(ng) == 0
            ]
            assert not orphan_decal_groups, f"Bug #107: orphaned decal node groups remained: {orphan_decal_groups}"
            print("[PASS] Bugs #65 & #107 verified: Sync protects unrelated meshes and cleans up unused Empties/groups")

            # 14. Bug #66: Loading PBR / Normal decals never overwrites unsaved edits or colorspace of existing Images
            rough_png = tmp_dir / "dirty_roughness.png"
            _save_test_rgba_png(rough_png, width=64, height=64)
            existing_im = bpy.data.images.load(str(rough_png), check_existing=False)
            existing_im.colorspace_settings.name = "sRGB"
            px = np.zeros(64 * 64 * 4, dtype=np.float32)
            px[:] = np.tile([0.8, 0.6, 0.4, 1.0], 64 * 64)
            existing_im.pixels.foreach_set(px)
            assert existing_im.is_dirty

            bpy.ops.mesh.primitive_plane_add(size=1.0)
            pbr_decal_obj = bpy.context.active_object
            pbr_decal_mat = bpy.data.materials.new("DecalDirtyProtectMat")
            pbr_decal_obj.data.materials.append(pbr_decal_mat)
            ensure_material_node_tree(pbr_decal_mat)
            assert decal_engine.create_decal_from_operator(bpy.context, mode="PBR", filepath=str(rough_png))
            decal_r_node = pbr_decal_mat.node_tree.nodes.active
            loaded_r_im = decal_r_node.node_tree.nodes["Roughness_Tex"].image
            assert loaded_r_im is not None and loaded_r_im != existing_im
            assert loaded_r_im.colorspace_settings.name == "Non-Color"
            assert existing_im.colorspace_settings.name == "sRGB", "Bug #66: existing dirty image colorspace was mutated!"
            assert existing_im.is_dirty, "Bug #66: existing dirty image unsaved edits were discarded!"
            chk_px = np.empty(64 * 64 * 4, dtype=np.float32)
            existing_im.pixels.foreach_get(chk_px)
            assert abs(float(chk_px[0]) - 0.8) < 1e-3 and abs(float(chk_px[1]) - 0.6) < 1e-3
            print("[PASS] Bug #66 verified: PBR/Normal decal load preserves dirty existing Image datablocks")

            # 15. Bugs #79 & #80: Worn Wear Amount==0 outputs full mask (1.0); Roughness-only PBR mask == 1.0
            bpy.ops.mesh.primitive_plane_add(size=2.0, location=(0.0, 0.0, 0.0))
            flat_obj = bpy.context.active_object
            flat_mat = bpy.data.materials.new("DecalMaskBakeMat")
            flat_obj.data.materials.append(flat_mat)
            ftree = ensure_material_node_tree(flat_mat)
            fout = ftree.nodes.get("Material Output")

            # Test #79 (Worn Wear Amount = 0.0 vs 0.5)
            solid_512 = tmp_dir / "solid_512.png"
            _save_test_rgba_png(solid_512, width=512, height=512)
            assert decal_engine.create_decal_from_operator(bpy.context, mode="WORN", filepath=str(solid_512))
            worn_node = ftree.nodes.active
            worn_proj = decal_engine.get_decal_projector(worn_node)
            worn_proj.location = (0.0, 0.0, 0.0)
            worn_proj.scale = (2.0, 2.0, 2.0)
            bpy.context.view_layer.update()

            femit = ftree.nodes.new("ShaderNodeEmission")
            ftree.links.new(worn_node.outputs["Mask"], femit.inputs["Color"])
            ftree.links.new(femit.outputs["Emission"], fout.inputs["Surface"])

            worn_node.inputs["Wear Amount"].default_value = 0.0
            arr_w0 = _bake_socket_to_array(flat_obj, flat_mat, width=64, height=64)
            val_w0 = float(arr_w0[32, 32, 0])
            assert val_w0 >= 0.99, f"Bug #79: Worn Wear Amount=0.0 produced Mask={val_w0:.3f} instead of ~1.0!"

            worn_node.inputs["Wear Amount"].default_value = 0.5
            arr_w05 = _bake_socket_to_array(flat_obj, flat_mat, width=64, height=64)
            val_w05 = float(arr_w05[32, 32, 0])
            assert val_w05 < 0.95, f"Expected Worn Wear Amount=0.5 to erode center below 0.95, got {val_w05:.3f}"
            print(f"[PASS] Bug #79 verified: Worn Mask Wear=0.0 -> {val_w0:.3f}, Wear=0.5 -> {val_w05:.3f}")

            # Test #80 (Roughness-only PBR decal Mask == 1.0)
            bpy.context.view_layer.objects.active = flat_obj
            flat_obj.select_set(True)
            assert decal_engine.create_decal_from_operator(bpy.context, mode="PBR", filepath=str(rough_png))
            pbr_r_only = ftree.nodes.active
            pbr_r_proj = decal_engine.get_decal_projector(pbr_r_only)
            pbr_r_proj.location = (0.0, 0.0, 0.0)
            pbr_r_proj.scale = (2.0, 2.0, 2.0)
            bpy.context.view_layer.update()
            ftree.links.new(pbr_r_only.outputs["Mask"], femit.inputs["Color"])
            arr_ro = _bake_socket_to_array(flat_obj, flat_mat, width=64, height=64)
            val_ro = float(arr_ro[32, 32, 0])
            assert val_ro >= 0.99, f"Bug #80: Roughness-only PBR decal Mask={val_ro:.3f} instead of 1.0!"
            print(f"[PASS] Bug #80 verified: Roughness-only PBR decal Mask={val_ro:.3f}")

            # 16. Bug #83: select_node_for_projector searches nested ShaderNodeGroups & preserves active object on miss
            nest_grp_nt = bpy.data.node_groups.new("DecalHostGroup", "ShaderNodeTree")
            nest_in = nest_grp_nt.nodes.new("ShaderNodeGroup")
            nest_in.node_tree = worn_node.node_tree
            nest_in["bp_is_decal"] = False
            nest_host = ftree.nodes.new("ShaderNodeGroup")
            nest_host.node_tree = nest_grp_nt
            ftree.nodes.remove(worn_node)
            decal_engine.deselect_nodes(nest_grp_nt.nodes)

            orphan_empty = bpy.data.objects.new("UnlinkedEmpty_83", None)
            bpy.context.scene.collection.objects.link(orphan_empty)
            bpy.context.view_layer.objects.active = flat_obj
            flat_obj.select_set(True)
            assert not decal_engine.select_node_for_projector(bpy.context, orphan_empty.name)
            assert bpy.context.view_layer.objects.active == flat_obj, (
                "Bug #83: failed select_node_for_projector changed active object!"
            )
            assert decal_engine.select_node_for_projector(bpy.context, worn_proj.name)
            assert nest_in.select and nest_grp_nt.nodes.active == nest_in
            assert bpy.context.view_layer.objects.active == worn_proj
            print("[PASS] Bug #83 verified: nested group decals selectable & failure leaves active object intact")

            # 17. Bug #108: PBR decal with 0 recognized maps cancels before creating Empty or group
            unknown_png = tmp_dir / "logo_unknown.png"
            _save_test_rgba_png(unknown_png, width=64, height=64)
            bpy.context.view_layer.objects.active = flat_obj
            flat_obj.select_set(True)
            before_empties = {o.name for o in bpy.data.objects if o.get("bp_decal_projector")}
            before_decals = {g.name for g in bpy.data.node_groups if g.get("bp_is_decal")}
            res_unk = bpy.ops.bp.new_decal(mode="PBR", filepath=str(unknown_png))
            assert "CANCELLED" in res_unk, f"Bug #108: expected CANCELLED, got {res_unk}"
            after_empties = {o.name for o in bpy.data.objects if o.get("bp_decal_projector")}
            after_decals = {g.name for g in bpy.data.node_groups if g.get("bp_is_decal")}
            assert before_empties == after_empties and before_decals == after_decals
            print("[PASS] Bug #108 verified: unrecognized PBR filename cancels without creating Empty or group")

            # 18. Bug #116: Decal Sync preserves Empties still referenced as parents or constraints
            bpy.ops.mesh.primitive_plane_add(size=2.0, location=(10.0, 0.0, 0.0))
            s116_plane = bpy.context.active_object
            s116_mat = bpy.data.materials.new("DecalSync116Mat")
            s116_plane.data.materials.append(s116_mat)
            s116_tree = ensure_material_node_tree(s116_mat)

            assert decal_engine.create_decal_from_operator(bpy.context, mode="BASIC", filepath=str(solid_512))
            d116_a = s116_tree.nodes.active
            emp116_a = decal_engine.get_decal_projector(d116_a)

            bpy.context.view_layer.objects.active = s116_plane
            assert decal_engine.create_decal_from_operator(bpy.context, mode="BASIC", filepath=str(solid_512))
            d116_b = s116_tree.nodes.active
            emp116_b = decal_engine.get_decal_projector(d116_b)
            emp116_b.location = (2.0, 0.0, 0.0)
            bpy.context.view_layer.update()

            bpy.ops.mesh.primitive_cube_add(size=0.5, location=(0.0, 0.0, 0.0))
            child116 = bpy.context.active_object
            child116.name = "ChildFollowEmpty116"
            child116.parent = emp116_b

            bpy.ops.mesh.primitive_cube_add(size=0.5, location=(0.0, 4.0, 0.0))
            other116 = bpy.context.active_object
            other116.name = "ConstraintFollowEmpty116"
            con116 = other116.constraints.new("COPY_LOCATION")
            con116.target = emp116_b
            bpy.context.view_layer.update()
            assert abs(child116.matrix_world.translation.x - 2.0) < 1e-4

            for n in s116_tree.nodes:
                n.select = False
            d116_a.select = True
            d116_b.select = True
            s116_tree.nodes.active = d116_a
            bpy.context.view_layer.objects.active = s116_plane
            with bpy.context.temp_override(object=s116_plane, active_object=s116_plane, material=s116_mat):
                res_sync116 = bpy.ops.bp.sync_decals()
            assert "FINISHED" in res_sync116
            bpy.context.view_layer.update()
            assert emp116_b.name in bpy.data.objects, "Bug #116: Sync deleted Empty still referenced by child & constraint!"
            assert child116.parent == emp116_b, "Bug #116: child lost parent after Sync!"
            assert abs(child116.matrix_world.translation.x - 2.0) < 1e-4, (
                f"Bug #116: child drifted to X={child116.matrix_world.translation.x}!"
            )
            assert con116.target == emp116_b, "Bug #116: constraint target cleared after Sync!"
            assert decal_engine.get_decal_projector(d116_b) == emp116_a
            print("[PASS] Bug #116 verified: Sync kept Empty referenced by child & constraint")

    finally:
        blend_painter_3d.unregister()

    print("[PASS] Phase 3 all checks succeeded!")


if __name__ == "__main__":
    run_tests()
