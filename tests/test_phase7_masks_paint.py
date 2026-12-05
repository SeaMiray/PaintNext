"""Phase 7 Verification Gate: ID Map Color Mask, Wear & Proximity Dirt Mask, & Paint Display Toggle."""

from __future__ import annotations

from contextlib import contextmanager
import json
import statistics
import sys
import tempfile
import time
from types import SimpleNamespace
import warnings
from pathlib import Path

import bmesh
import bpy
from mathutils import Vector
import numpy as np

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = WORKSPACE_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def _reset_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


@contextmanager
def _temp_user_mat_dir(lib_dir: Path):
    from blend_painter_3d.core import user_materials

    orig_get_prefs = user_materials.get_addon_preferences
    user_materials.get_addon_preferences = lambda _ctx=None: SimpleNamespace(user_materials_dir=str(lib_dir))
    user_materials.invalidate_user_material_cache()
    try:
        yield lib_dir
    finally:
        user_materials.get_addon_preferences = orig_get_prefs
        user_materials.invalidate_user_material_cache()


def _bake_socket_to_array(
    obj: bpy.types.Object,
    mat: bpy.types.Material,
    src_node: bpy.types.Node,
    src_socket_name: str,
    size: int = 16,
) -> np.ndarray:
    """Bake any shader/float/color output socket on `obj` via Cycles EMIT into an (H, W, 4) float32 array."""
    nt = mat.node_tree
    out_n = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output), None)
    if out_n is None:
        out_n = nt.nodes.new("ShaderNodeOutputMaterial")
        out_n.is_active_output = True

    surf_in = out_n.inputs["Surface"]
    saved_links = [(lk.from_socket, bool(lk.is_muted)) for lk in surf_in.links]
    saved_active = nt.nodes.active

    em = nt.nodes.new("ShaderNodeEmission")
    em.name = "#test_emit"
    dst_img = bpy.data.images.new(f"#test_bake_{obj.name}", size, size, float_buffer=True, is_data=True)
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.name = "#test_tex"
    tex.image = dst_img

    sc = bpy.context.scene
    prev_engine = sc.render.engine
    prev_dev = sc.cycles.device
    prev_samp = sc.cycles.samples
    prev_sel = list(bpy.context.selected_objects)
    prev_act = bpy.context.active_object

    try:
        for lk in list(surf_in.links):
            nt.links.remove(lk)
        nt.links.new(src_node.outputs[src_socket_name], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], surf_in)
        nt.nodes.active = tex

        sc.render.engine = "CYCLES"
        sc.cycles.device = "CPU"
        sc.cycles.samples = 1
        sc.render.bake.target = "IMAGE_TEXTURES"
        sc.render.bake.use_clear = True
        sc.render.bake.use_selected_to_active = False

        for o in list(bpy.context.selected_objects):
            o.select_set(False)
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj

        bpy.ops.object.bake(type="EMIT")

        buf = np.empty(size * size * 4, dtype=np.float32)
        dst_img.pixels.foreach_get(buf)
        return buf.reshape((size, size, 4))
    finally:
        for lk in list(surf_in.links):
            nt.links.remove(lk)
        for fs, muted in saved_links:
            nlk = nt.links.new(fs, surf_in)
            if muted:
                nlk.is_muted = True
        nt.nodes.active = saved_active
        nt.nodes.remove(em)
        nt.nodes.remove(tex)
        bpy.data.images.remove(dst_img, do_unlink=True)
        sc.render.engine = prev_engine
        sc.cycles.device = prev_dev
        sc.cycles.samples = prev_samp
        for o in list(bpy.context.selected_objects):
            o.select_set(False)
        for o in prev_sel:
            if o.name in bpy.data.objects:
                o.select_set(True)
        if prev_act is not None and prev_act.name in bpy.data.objects:
            bpy.context.view_layer.objects.active = prev_act


def _make_split_png(path: Path, left_srgb: tuple[float, float, float], right_srgb: tuple[float, float, float], w: int = 32, h: int = 16) -> bpy.types.Image:
    """Write a crisp 2-color horizontal split PNG (with 1px AA fringe at center) and load it."""
    tmp = bpy.data.images.new("#tmp_split_w", w, h, alpha=False)
    tmp.colorspace_settings.name = "sRGB"
    arr = np.zeros((h, w, 4), dtype=np.float32)
    arr[:, : w // 2 - 1, :3] = left_srgb
    # Add 1px intermediate anti-aliased fringe at seam
    arr[:, w // 2 - 1, :3] = tuple(0.5 * (left_srgb[i] + right_srgb[i]) for i in range(3))
    arr[:, w // 2 :, :3] = right_srgb
    arr[:, :, 3] = 1.0
    tmp.pixels.foreach_set(arr.ravel())
    tmp.filepath_raw = str(path)
    tmp.file_format = "PNG"
    tmp.save()
    bpy.data.images.remove(tmp, do_unlink=True)
    return bpy.data.images.load(str(path), check_existing=False)


def _test_id_map_masks(tmp_dir: Path) -> None:
    from blend_painter_3d.core import baker, context_utils, id_masks, shader_stats, user_materials
    from blend_painter_3d.core.context_utils import ensure_material_node_tree, get_node_by_type, get_scene_props

    _reset_scene()

    # 1. Palette extraction & sRGB/Non-Color/Float colorspace parity
    png_a = tmp_dir / "id_a.png"
    png_b = tmp_dir / "id_b.png"
    png_c = tmp_dir / "id_c.png"
    img_a = _make_split_png(png_a, (1.0, 0.0, 0.0), (0.0, 0.8, 1.0), w=64, h=32)  # Red / Cyan
    img_b = _make_split_png(png_b, (0.0, 0.0, 1.0), (0.0, 1.0, 0.0), w=64, h=32)  # Blue / Green
    img_c = _make_split_png(png_c, (1.0, 0.0, 0.0), (1.0, 0.0, 0.0), w=32, h=16)  # Solid Red

    pal_a = id_masks.extract_id_palette(img_a, max_colors=8, min_fraction=0.05)
    assert len(pal_a) == 2, f"Expected 2 main clusters dropping 1px AA fringe, got {len(pal_a)}: {pal_a}"
    lin_cyan_g = id_masks.srgb_to_linear_np(np.array([0.8], dtype=np.float32))[0]
    got_cols_a = [c for c, _cov in pal_a]
    assert any(abs(c[0] - 1.0) < 0.02 and c[1] < 0.02 and c[2] < 0.02 for c in got_cols_a), f"Red missing: {got_cols_a}"
    assert any(c[0] < 0.02 and abs(c[1] - lin_cyan_g) < 0.02 and abs(c[2] - 1.0) < 0.02 for c in got_cols_a), (
        f"Linear-converted Cyan missing (expected G={lin_cyan_g:.4f}): {got_cols_a}"
    )

    # Non-Color & Float generated images must NOT double-gamma
    img_nc = bpy.data.images.new("ID_NonColor", 8, 8, alpha=False)
    img_nc.colorspace_settings.name = "Non-Color"
    nc_arr = np.tile(np.array([0.5, 0.25, 0.75, 1.0], dtype=np.float32), 64)
    img_nc.pixels.foreach_set(nc_arr)
    pal_nc = id_masks.extract_id_palette(img_nc)
    assert abs(pal_nc[0][0][0] - 0.5) < 0.02 and abs(pal_nc[0][0][1] - 0.25) < 0.02, f"Non-Color altered: {pal_nc}"

    img_fl = bpy.data.images.new("ID_Float", 8, 8, alpha=False, float_buffer=True)
    img_fl.colorspace_settings.name = "sRGB"
    img_fl.pixels.foreach_set(nc_arr)
    pal_fl = id_masks.extract_id_palette(img_fl)
    assert abs(pal_fl[0][0][0] - 0.5) < 0.01 and abs(pal_fl[0][0][1] - 0.25) < 0.01, f"Float altered: {pal_fl}"

    # 2. Shared material across 3 objects with per-object ID overrides
    bpy.ops.mesh.primitive_plane_add(size=2.0, location=(0.0, 0.0, 0.0))
    obj_a = bpy.context.active_object
    obj_a.name = "IDObjA"
    bpy.ops.mesh.primitive_plane_add(size=2.0, location=(3.0, 0.0, 0.0))
    obj_b = bpy.context.active_object
    obj_b.name = "IDObjB"
    bpy.ops.mesh.primitive_plane_add(size=2.0, location=(6.0, 0.0, 0.0))
    obj_c = bpy.context.active_object
    obj_c.name = "IDObjC"

    shared_mat = bpy.data.materials.new("SharedIDMaskMat")
    nt = ensure_material_node_tree(shared_mat)
    bsdf = get_node_by_type(nt.nodes, "BSDF_PRINCIPLED")
    for o in (obj_a, obj_b, obj_c):
        o.data.materials.append(shared_mat)

    obj_a.bp_obj_props.id_map_image = img_a
    obj_b.bp_obj_props.id_map_image = img_b
    # obj_c keeps id_map_image = None

    bpy.context.view_layer.objects.active = obj_a
    assert bpy.ops.bp.add_id_color_mask(
        colors_json=json.dumps([[1.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]])
    ) == {"FINISHED"}
    id_node = nt.nodes.active
    assert id_masks.is_id_mask_node(id_node)
    assert id_masks.get_id_mask_default_image(id_node) is None

    # Verify per-object routing WITHOUT default image:
    # - ObjA: left half Red -> Mask 1 == 1.0, right half Cyan -> 0.0
    # - ObjB: Blue/Green -> Mask == 0.0 everywhere
    # - ObjC: NO image -> MUST be 0.0 everywhere (even with Black slot [0,0,0] present!)
    arr_a = _bake_socket_to_array(obj_a, shared_mat, id_node, "Mask", size=16)
    arr_b = _bake_socket_to_array(obj_b, shared_mat, id_node, "Mask", size=16)
    arr_c = _bake_socket_to_array(obj_c, shared_mat, id_node, "Mask", size=16)
    assert arr_a[:, :6, 0].mean() > 0.98 and arr_a[:, 10:, 0].mean() < 0.02, f"ObjA ID mask failed: {arr_a[:,:,0].mean()}"
    assert arr_b[:, :, 0].max() < 0.02, f"ObjB leaked ObjA Red mask: {arr_b[:,:,0].max()}"
    assert arr_c[:, :, 0].max() < 0.02, f"Unassigned ObjC false-matched black! max={arr_c[:,:,0].max()}"

    # Now set default image = img_c (Solid Red) -> ObjC lights up 1.0 while ObjA & ObjB keep their overrides!
    assert id_masks.set_id_mask_default_image(id_node, img_c)
    arr_a2 = _bake_socket_to_array(obj_a, shared_mat, id_node, "Mask", size=16)
    arr_b2 = _bake_socket_to_array(obj_b, shared_mat, id_node, "Mask", size=16)
    arr_c2 = _bake_socket_to_array(obj_c, shared_mat, id_node, "Mask", size=16)
    assert arr_a2[:, :6, 0].mean() > 0.98 and arr_a2[:, 10:, 0].mean() < 0.02
    assert arr_b2[:, :, 0].max() < 0.02
    assert arr_c2[:, :, 0].min() > 0.98, f"ObjC did not use default image: min={arr_c2[:,:,0].min()}"

    # 3. Verify 3D UV sampling, operator uv pick, slot add/remove, Softness & Invert
    sampled_cyan = id_masks.sample_id_image_at_uv(img_a, (0.85, 0.5))
    assert sampled_cyan is not None and sampled_cyan[2] > 0.98 and abs(sampled_cyan[1] - lin_cyan_g) < 0.02
    # Pick Blue on ObjB via bp.pick_id_color_3d(uv=(0.15, 0.5))
    bpy.context.view_layer.objects.active = obj_b
    nt.nodes.active = id_node
    assert bpy.ops.bp.pick_id_color_3d(uv=(0.15, 0.5), update_existing=True) == {"FINISHED"}
    # Slot 3 should now match Blue on ObjB!
    arr_b_slot3 = _bake_socket_to_array(obj_b, shared_mat, id_node, "Mask 3", size=16)
    assert arr_b_slot3[:, :6, 0].mean() > 0.98 and arr_b_slot3[:, 10:, 0].mean() < 0.02

    # Remove slot 3 -> back to 2 slots
    assert id_masks.remove_last_id_mask_color(id_node) is True
    assert len(id_masks.list_id_mask_color_slots(id_node)) == 2

    # Test Invert
    id_node.inputs["Invert"].default_value = 1.0
    arr_b_inv = _bake_socket_to_array(obj_b, shared_mat, id_node, "Mask", size=16)
    assert arr_b_inv[:, :, 0].min() > 0.98
    id_node.inputs["Invert"].default_value = 0.0

    # 4. EEVEE budget & PBR bake & User Material round-trip
    nt.links.new(id_node.outputs["Mask"], bsdf.inputs["Metallic"])
    rep = shader_stats.analyze_material(shared_mat)
    assert rep.ao_bevel_nodes == 0 and rep.bump_nodes == 0 and rep.tier == "SAFE", f"Unexpected budget: {rep}"

    props = get_scene_props()
    props.map_size = "256"
    props.bake_samples_data = 1
    props.bake_output_dir = str(tmp_dir / "id_bake")
    props.bake_make_color = False
    props.bake_make_roughness = False
    props.bake_make_normal = False
    props.bake_make_metallic = True
    props.bake_half_res_grayscale = False
    for o in bpy.context.selected_objects:
        o.select_set(False)
    obj_a.select_set(True)
    obj_b.select_set(True)
    bpy.context.view_layer.objects.active = obj_a
    assert baker.run_pbr_bake(bpy.context) is True

    with _temp_user_mat_dir(tmp_dir / "um_id"):
        entry = user_materials.save_user_material(shared_mat, "IDSharedSaved", render_thumbnail=False, context=bpy.context)
        loaded = user_materials.load_user_material(entry.slug, bpy.context, mode="APPEND")
        assert loaded is not None and any(id_masks.is_id_mask_node(n) for n in loaded.node_tree.nodes)
    print("[PASS] Step 1: ID Color Mask palette, per-object routing on shared material, 3D pick, EEVEE SAFE & bake verified")


def _build_creased_test_mesh(name: str, location=(0.0, 0.0, 0.0)) -> bpy.types.Object:
    """Create a 3D stepped L-bracket mesh with sharp convex edges, concave crease, flat outer faces & valid UVs."""
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    # Two joined cubes forming a crisp 90-degree concave inner corner & convex outer edges
    bmesh.ops.create_cube(bm, size=1.0)
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new(name, mesh)
    obj.location = location
    bpy.context.scene.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj

    # Subdivide/extrude one quadrant into an L-shape with flat faces and a tight concave step, then Smart UV project
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.subdivide_edges(bm, edges=list(bm.edges), cuts=1, use_grid_fill=True)
    for v in bm.verts:
        if v.co.x > 0.1 and v.co.z > 0.1:
            v.co.z += 0.65
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()

    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=1.15, island_margin=0.05)
    bpy.ops.object.mode_set(mode="OBJECT")
    return obj


def _test_wear_dirt_masks(tmp_dir: Path) -> None:
    from blend_painter_3d.core import baker, context_utils, curvature, shader_stats, user_materials, wear_dirt
    from blend_painter_3d.core.context_utils import ensure_material_node_tree, get_node_by_type, get_scene_props

    _reset_scene()

    # 1. Test Short AO bake on 0-material mesh + _BakeStateGuard restoration
    zero_obj = _build_creased_test_mesh("ZeroMatCube", location=(-6.0, 0.0, 0.0))
    props = get_scene_props()
    props.bake_make_selected_to_active = True  # must be preserved across Short AO bake!
    props.short_ao_size = "256"
    props.short_ao_samples = 8
    props.short_ao_distance = 0.4
    res_zero = wear_dirt.bake_short_ao(bpy.context, objs=[zero_obj], ensure_curvature=True)
    assert zero_obj in res_zero and len(zero_obj.material_slots) == 0
    assert props.bake_make_selected_to_active is True, "_BakeStateGuard failed to preserve bake_make_selected_to_active!"

    # 2. Contact proximity AO test: flat plane with neighbor cube hovering 0.05 above +X half
    bpy.ops.mesh.primitive_plane_add(size=2.0, location=(0.0, 0.0, 0.0))
    base_plane = bpy.context.active_object
    base_plane.name = "ContactPlane"
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.55, 0.0, 0.55))
    blocker = bpy.context.active_object
    blocker.name = "ContactBlocker"

    # Test only_local=False vs only_local=True
    for o in bpy.context.selected_objects:
        o.select_set(False)
    base_plane.select_set(True)
    bpy.context.view_layer.objects.active = base_plane

    props.short_ao_distance = 0.45
    props.short_ao_only_local = False
    ao_world = wear_dirt.bake_short_ao(bpy.context, objs=[base_plane], resolution=32, samples=16, ensure_curvature=False)[base_plane]
    px_w = np.empty(32 * 32 * 4, dtype=np.float32)
    ao_world.pixels.foreach_get(px_w)
    arr_w = px_w.reshape((32, 32, 4))[:, :, 0]
    assert arr_w[:, :8].mean() > 0.90 and arr_w[:, 20:28].mean() < 0.72, (
        f"Proximity contact AO failed to darken near blocker: left={arr_w[:, :8].mean():.3f}, right={arr_w[:, 20:28].mean():.3f}"
    )

    props.short_ao_only_local = True
    ao_local = wear_dirt.bake_short_ao(bpy.context, objs=[base_plane], resolution=32, samples=16, ensure_curvature=False)[base_plane]
    px_l = np.empty(32 * 32 * 4, dtype=np.float32)
    ao_local.pixels.foreach_get(px_l)
    arr_l = px_l.reshape((32, 32, 4))[:, :, 0]
    assert arr_l[:, 20:28].mean() > 0.95, f"only_local=True should ignore blocker, got {arr_l[:, 20:28].mean():.3f}"

    # Re-bake with only_local=False & verify packed persistence across .blend save/reload
    props.short_ao_only_local = False
    ao_packed = wear_dirt.bake_short_ao(bpy.context, objs=[base_plane], resolution=32, samples=16)[base_plane]
    assert ao_packed.packed_file is not None
    packed_blend = tmp_dir / "short_ao_persist.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(packed_blend))
    bpy.ops.wm.open_mainfile(filepath=str(packed_blend))
    reloaded_plane = bpy.data.objects["ContactPlane"]
    reloaded_ao = reloaded_plane.bp_obj_props.short_ao_image
    assert reloaded_ao is not None and reloaded_ao.packed_file is not None
    px_rel = np.empty(32 * 32 * 4, dtype=np.float32)
    reloaded_ao.pixels.foreach_get(px_rel)
    assert np.allclose(px_rel.reshape((32, 32, 4))[:, 20:28, 0].mean(), arr_w[:, 20:28].mean(), atol=0.05)

    # 3. Shared material routing + No-rebake Wear/Dirt adjustment + EEVEE SAFE check
    _reset_scene()
    props = get_scene_props()
    wd_obj_a = _build_creased_test_mesh("WDObjA", location=(0.0, 0.0, 0.0))
    # Place neighbor near +X/+Z of WDObjA
    bpy.ops.mesh.primitive_cube_add(size=0.8, location=(0.95, 0.0, 0.6))
    bpy.context.active_object.name = "WDNeighbor"
    wd_obj_b = _build_creased_test_mesh("WDObjB", location=(5.0, 0.0, 0.0))

    shared_wd_mat = bpy.data.materials.new("SharedWDMat")
    nt = ensure_material_node_tree(shared_wd_mat)
    bsdf = get_node_by_type(nt.nodes, "BSDF_PRINCIPLED")
    wd_obj_a.data.materials.append(shared_wd_mat)
    wd_obj_b.data.materials.append(shared_wd_mat)

    # Bake Short AO ONLY for WDObjA; WDObjB remains unbaked (short_ao_image=None)
    props.short_ao_distance = 0.5
    props.short_ao_only_local = False
    wear_dirt.bake_short_ao(bpy.context, objs=[wd_obj_a], resolution=64, samples=16, ensure_curvature=True)
    curvature.bake_curvature_attributes(wd_obj_b, contrast=2.0, smooth_iters=1)

    bpy.context.view_layer.objects.active = wd_obj_a
    assert bpy.ops.bp.add_wear_dirt_mask() == {"FINISHED"}
    wd_node = nt.nodes.active
    assert wear_dirt.is_wear_dirt_node(wd_node)
    # Default AO image must stay None so unbaked objects sharing the material remain 1.0 (#155)
    assert wear_dirt.get_wear_dirt_default_ao_image(wd_node) is None

    # Verify per-object Short AO routing
    ao_a = _bake_socket_to_array(wd_obj_a, shared_wd_mat, wd_node, "Short AO", size=32)[:, :, 0]
    ao_b = _bake_socket_to_array(wd_obj_b, shared_wd_mat, wd_node, "Short AO", size=32)[:, :, 0]
    assert ao_a.min() < 0.6, f"WDObjA should use baked Short AO with dark contact, min={ao_a.min():.3f}"
    assert ao_b.min() > 0.99, f"Unbaked WDObjB should default Short AO to 1.0, min={ao_b.min():.3f}"

    # Verify EEVEE SAFE/MODERATE budget (0 AO/Bevel, 0 Bump)
    nt.links.new(wd_node.outputs["Mask"], bsdf.inputs["Roughness"])
    rep = shader_stats.analyze_material(shared_wd_mat)
    assert rep.ao_bevel_nodes == 0 and rep.bump_nodes == 0 and rep.tier in {"SAFE", "MODERATE"}, (
        f"Unexpected Wear & Dirt budget: {rep}"
    )

    # 4. No-rebake live adjustment monotonicity & zero-bleed proof!
    wear_means: list[float] = []
    for ww in (0.0, 0.2, 0.5, 0.85):
        wd_node.inputs["Wear Width"].default_value = ww
        arr = _bake_socket_to_array(wd_obj_a, shared_wd_mat, wd_node, "Wear Mask", size=32)[:, :, 0]
        wear_means.append(float(arr.mean()))
    assert wear_means[0] < 1e-4, f"Wear Width=0 must output 0, got {wear_means[0]}"
    assert wear_means[0] < wear_means[1] < wear_means[2] < wear_means[3], f"Wear Width not monotonic: {wear_means}"

    dirt_means: list[float] = []
    for dw in (0.0, 0.2, 0.5, 0.85):
        wd_node.inputs["Dirt Width"].default_value = dw
        arr = _bake_socket_to_array(wd_obj_a, shared_wd_mat, wd_node, "Dirt Mask", size=32)[:, :, 0]
        dirt_means.append(float(arr.mean()))
    assert dirt_means[0] < 1e-4, f"Dirt Width=0 must output 0, got {dirt_means[0]}"
    assert dirt_means[0] < dirt_means[1] < dirt_means[2] < dirt_means[3], f"Dirt Width not monotonic: {dirt_means}"

    # Flat unoccluded mesh with high grunge & width MUST remain 0.0 (zero stray grunge bleed)
    bpy.ops.mesh.primitive_plane_add(size=2.0, location=(10.0, 0.0, 0.0))
    flat_obj = bpy.context.active_object
    flat_obj.data.materials.append(shared_wd_mat)
    curvature.bake_curvature_attributes(flat_obj, contrast=2.0, smooth_iters=1)
    wd_node.inputs["Wear Width"].default_value = 0.9
    wd_node.inputs["Dirt Width"].default_value = 0.9
    wd_node.inputs["Grunge Strength"].default_value = 1.0
    flat_mask = _bake_socket_to_array(flat_obj, shared_wd_mat, wd_node, "Mask", size=16)[:, :, 0]
    assert flat_mask.max() < 1e-4, f"Flat unoccluded plane bled grunge: max={flat_mask.max()}"

    # 5. PBR bake & User Material round-trip
    props.map_size = "256"
    props.bake_samples_data = 1
    props.bake_output_dir = str(tmp_dir / "wd_bake")
    props.bake_make_color = False
    props.bake_make_roughness = True
    props.bake_make_normal = False
    props.bake_make_metallic = False
    props.bake_half_res_grayscale = False
    for o in bpy.context.selected_objects:
        o.select_set(False)
    wd_obj_a.select_set(True)
    bpy.context.view_layer.objects.active = wd_obj_a
    assert baker.run_pbr_bake(bpy.context) is True

    with _temp_user_mat_dir(tmp_dir / "um_wd"):
        entry = user_materials.save_user_material(shared_wd_mat, "WearDirtSaved", render_thumbnail=False, context=bpy.context)
        loaded = user_materials.load_user_material(entry.slug, bpy.context, mode="APPEND")
        assert loaded is not None and any(wear_dirt.is_wear_dirt_node(n) for n in loaded.node_tree.nodes)
    print(f"[PASS] Step 2: Wear & Proximity Dirt bake, per-object AO routing, monotonic live width {wear_means} / {dirt_means}, & EEVEE SAFE verified")


def _test_paint_display_toggle(tmp_dir: Path) -> None:
    from blend_painter_3d.core import context_utils, paint_masks, user_materials
    from blend_painter_3d.core.context_utils import deselect_nodes, ensure_material_node_tree, get_node_by_type, get_scene_props

    _reset_scene()
    bpy.ops.mesh.primitive_cube_add(size=1.0)
    obj = bpy.context.active_object
    mat = bpy.data.materials.new("PaintToggleMat")
    obj.data.materials.append(mat)
    nt = ensure_material_node_tree(mat)
    out = get_node_by_type(nt.nodes, "OUTPUT_MATERIAL")
    bsdf = get_node_by_type(nt.nodes, "BSDF_PRINCIPLED")

    # Populate 3 unrelated TEX_IMAGE nodes so slot indices can shift/collide
    for i in range(3):
        t_im = bpy.data.images.new(f"BaseNoise_{i}", 16, 16)
        t_n = nt.nodes.new("ShaderNodeTexImage")
        t_n.image = t_im
        if i == 0:
            nt.links.new(t_n.outputs["Color"], bsdf.inputs["Base Color"])

    props = get_scene_props()
    props.udim_paint_size = "256"

    # Create 2 Painted Masks
    deselect_nodes(nt.nodes)
    assert paint_masks.create_painted_mask(bpy.context, mode="Painted Mask")
    pm1 = nt.nodes.active
    img1 = next(n.image for n in pm1.node_tree.nodes if n.type == "TEX_IMAGE")
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.context.view_layer.update()

    deselect_nodes(nt.nodes)
    assert paint_masks.create_painted_mask(bpy.context, mode="Painted Mask")
    pm2 = nt.nodes.active
    img2 = next(n.image for n in pm2.node_tree.nodes if n.type == "TEX_IMAGE")
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.context.view_layer.update()

    # Verify both MATERIAL and IMAGE image_paint modes preserve exact paint target across toggles
    ipaint = bpy.context.scene.tool_settings.image_paint
    for ip_mode in ("MATERIAL", "IMAGE"):
        ipaint.mode = ip_mode
        deselect_nodes(nt.nodes)
        pm1.select = True
        nt.nodes.active = pm1
        assert paint_masks.edit_painted_mask(bpy.context)
        assert obj.mode == "TEXTURE_PAINT"
        assert out.inputs["Surface"].links[0].from_node == pm1

        def _assert_target_locked(expected_img):
            if ipaint.mode == "IMAGE":
                assert ipaint.canvas == expected_img, f"Canvas drifted to {ipaint.canvas}"
            else:
                slots = mat.texture_paint_images
                assert 0 <= mat.paint_active_slot < len(slots)
                assert slots[mat.paint_active_slot] == expected_img, (
                    f"Slot drifted to {slots[mat.paint_active_slot].name}, expected {expected_img.name}"
                )

        _assert_target_locked(img1)

        # Toggle MASK -> MATERIAL
        assert bpy.ops.bp.toggle_paint_display(mode="TOGGLE") == {"FINISHED"}
        assert obj.mode == "TEXTURE_PAINT"
        assert out.inputs["Surface"].links[0].from_node == bsdf
        _assert_target_locked(img1)
        can_tog, cur_mode, cur_img, _cur_node = paint_masks.get_paint_display_state(bpy.context)
        assert can_tog and cur_mode == "MATERIAL" and cur_img == img1

        # Toggle MATERIAL -> MASK
        assert bpy.ops.bp.toggle_paint_display(mode="TOGGLE") == {"FINISHED"}
        assert obj.mode == "TEXTURE_PAINT"
        assert out.inputs["Surface"].links[0].from_node == pm1
        _assert_target_locked(img1)
        can_tog, cur_mode, cur_img, _cur_node = paint_masks.get_paint_display_state(bpy.context)
        assert can_tog and cur_mode == "MASK" and cur_img == img1

        bpy.ops.object.mode_set(mode="OBJECT")
        bpy.context.view_layer.update()
        assert out.inputs["Surface"].links[0].from_node == bsdf

    # Test save_user_material during MATERIAL display mode & live Surface edits surviving exit
    ipaint.mode = "MATERIAL"
    deselect_nodes(nt.nodes)
    pm2.select = True
    nt.nodes.active = pm2
    assert paint_masks.edit_painted_mask(bpy.context)
    assert bpy.ops.bp.toggle_paint_display(mode="MATERIAL") == {"FINISHED"}

    with _temp_user_mat_dir(tmp_dir / "um_paint"):
        saved_m = user_materials.save_user_material(mat, "PaintToggleSaved", render_thumbnail=False, context=bpy.context)
        loaded_m = user_materials.load_user_material(saved_m.slug, bpy.context, mode="APPEND")
        assert loaded_m is not None and not loaded_m.get("bp_paint_prev_active")

    # Live edit to Material Output.Surface during MATERIAL display mode must survive exit AND toggle back
    em_live = nt.nodes.new("ShaderNodeEmission")
    nt.links.new(em_live.outputs["Emission"], out.inputs["Surface"])
    assert bpy.ops.bp.toggle_paint_display(mode="MASK") == {"FINISHED"}
    assert out.inputs["Surface"].links[0].from_node == pm2
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.context.view_layer.update()
    assert out.inputs["Surface"].links[0].from_node == em_live, "Live Surface edit in MATERIAL view lost!"

    # Muted Surface link preservation across MASK <-> MATERIAL <-> Exit
    out.inputs["Surface"].links[0].is_muted = True
    deselect_nodes(nt.nodes)
    pm1.select = True
    nt.nodes.active = pm1
    assert paint_masks.edit_painted_mask(bpy.context)
    assert bpy.ops.bp.toggle_paint_display(mode="MATERIAL") == {"FINISHED"}
    assert out.inputs["Surface"].links[0].is_muted is True
    assert bpy.ops.bp.toggle_paint_display(mode="MASK") == {"FINISHED"}
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.context.view_layer.update()
    assert out.inputs["Surface"].links[0].is_muted is True

    # Manual Texture Paint entry without Edit Paint (using texture slot directly)
    out.inputs["Surface"].links[0].is_muted = False
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    bpy.context.view_layer.update()
    bpy.ops.object.mode_set(mode="TEXTURE_PAINT")
    ipaint.mode = "MATERIAL"
    nt.nodes.active = bsdf
    bpy.context.view_layer.update()
    idx2 = next(i for i, im in enumerate(mat.texture_paint_images) if im == img2)
    mat.paint_active_slot = idx2
    bpy.context.view_layer.update()
    assert bpy.ops.bp.toggle_paint_display(mode="TOGGLE") == {"FINISHED"}
    assert out.inputs["Surface"].links[0].from_node == pm2
    assert mat.texture_paint_images[mat.paint_active_slot] == img2
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.context.view_layer.update()
    assert out.inputs["Surface"].links[0].from_node == bsdf

    print("[PASS] Step 3: Paint display toggle (MATERIAL <-> MASK), target locking, live edit, mute & manual entry verified")


def _eevee_render_plane_socket(
    tmp_dir: Path,
    obj: bpy.types.Object,
    mat: bpy.types.Material,
    src_node: bpy.types.Node,
    src_socket_name: str,
    size: int = 16,
    tag: str = "r",
    engine: str = "BLENDER_EEVEE",
) -> np.ndarray:
    """Render `obj` centered under an orthographic camera and return linear float32 RGBA."""
    sc = bpy.context.scene
    nt = mat.node_tree
    out_n = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output), None)
    if out_n is None:
        out_n = nt.nodes.new("ShaderNodeOutputMaterial")
        out_n.is_active_output = True
    surf_in = out_n.inputs["Surface"]
    saved_links = [(lk.from_socket, bool(lk.is_muted)) for lk in surf_in.links]

    em = nt.nodes.new("ShaderNodeEmission")
    em.name = "#test_eevee_emit"
    cam_data = bpy.data.cameras.new("#test_eevee_cam")
    cam_data.type = "ORTHO"
    cam_data.ortho_scale = 2.0
    cam_obj = bpy.data.objects.new("#test_eevee_cam", cam_data)
    sc.collection.objects.link(cam_obj)
    cam_obj.location = (obj.location.x, obj.location.y, obj.location.z + 3.0)
    cam_obj.rotation_euler = (0.0, 0.0, 0.0)

    prev_cam = sc.camera
    prev_engine = sc.render.engine
    prev_rx = sc.render.resolution_x
    prev_ry = sc.render.resolution_y
    prev_vt = sc.view_settings.view_transform
    prev_look = sc.view_settings.look
    prev_exp = sc.view_settings.exposure
    prev_gam = sc.view_settings.gamma
    prev_fp = sc.render.filepath
    prev_fmt = sc.render.image_settings.file_format
    prev_hide = [(o, bool(o.hide_render)) for o in sc.objects]

    out_exr = tmp_dir / f"eevee_{tag}.exr"
    try:
        for lk in list(surf_in.links):
            nt.links.remove(lk)
        nt.links.new(src_node.outputs[src_socket_name], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], surf_in)
        for o in sc.objects:
            if o.type == "MESH":
                o.hide_render = (o != obj)

        sc.camera = cam_obj
        sc.render.engine = engine
        if engine == "CYCLES":
            sc.cycles.device = "CPU"
            sc.cycles.samples = 1
            sc.cycles.use_denoising = False
        sc.render.resolution_x = size
        sc.render.resolution_y = size
        sc.render.resolution_percentage = 100
        sc.view_settings.view_transform = "Raw"
        sc.view_settings.look = "None"
        sc.view_settings.exposure = 0.0
        sc.view_settings.gamma = 1.0
        sc.render.image_settings.file_format = "OPEN_EXR"
        sc.render.filepath = str(out_exr)

        bpy.ops.render.render(write_still=True)
        rim = bpy.data.images.load(str(out_exr), check_existing=False)
        try:
            buf = np.empty(size * size * 4, dtype=np.float32)
            rim.pixels.foreach_get(buf)
            return buf.reshape((size, size, 4))
        finally:
            bpy.data.images.remove(rim, do_unlink=True)
    finally:
        for lk in list(surf_in.links):
            nt.links.remove(lk)
        for fs, muted in saved_links:
            nlk = nt.links.new(fs, surf_in)
            if muted:
                nlk.is_muted = True
        nt.nodes.remove(em)
        for o, was_hidden in prev_hide:
            if o.name in bpy.data.objects:
                o.hide_render = was_hidden
        sc.camera = prev_cam
        sc.render.engine = prev_engine
        sc.render.resolution_x = prev_rx
        sc.render.resolution_y = prev_ry
        sc.view_settings.view_transform = prev_vt
        sc.view_settings.look = prev_look
        sc.view_settings.exposure = prev_exp
        sc.view_settings.gamma = prev_gam
        sc.render.filepath = prev_fp
        sc.render.image_settings.file_format = prev_fmt
        bpy.data.objects.remove(cam_obj, do_unlink=True)
        bpy.data.cameras.remove(cam_data, do_unlink=True)


def _test_regressions_154_160(tmp_dir: Path) -> None:
    from blend_painter_3d.core import context_utils, id_masks, wear_dirt
    from blend_painter_3d.core.context_utils import ensure_material_node_tree, get_scene_props

    # --- #154: Load ID & Add ID Mask & Shift+Add must NOT leak object ID image into Default ID ---
    _reset_scene()
    props = get_scene_props()
    assert props.id_mask_source_image is None
    png_rg = tmp_dir / "reg154_rg.png"
    _make_split_png(png_rg, (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), w=32, h=16)

    bpy.ops.mesh.primitive_plane_add(size=2.0, location=(0.0, 0.0, 0.0))
    obj_a = bpy.context.active_object
    bpy.ops.mesh.primitive_plane_add(size=2.0, location=(4.0, 0.0, 0.0))
    obj_b = bpy.context.active_object
    mat = bpy.data.materials.new("Reg154Mat")
    ensure_material_node_tree(mat)
    obj_a.data.materials.append(mat)
    obj_b.data.materials.append(mat)

    bpy.context.view_layer.objects.active = obj_a
    assert bpy.ops.bp.load_id_map_image(filepath=str(png_rg), target="OBJECT") == {"FINISHED"}
    assert props.id_mask_source_image is None, "#154: Load ID must NOT pollute Scene Default ID!"
    assert obj_a.bp_obj_props.id_map_image is not None and obj_b.bp_obj_props.id_map_image is None

    assert bpy.ops.bp.add_id_color_mask(colors_json=json.dumps([[1.0, 0.0, 0.0, 1.0]])) == {"FINISHED"}
    id_node = mat.node_tree.nodes.active
    assert id_masks.get_id_mask_default_image(id_node) is None, "#154: Node Default ID must remain empty!"
    mask_a = _bake_socket_to_array(obj_a, mat, id_node, "Mask", size=16)[:, :, 0]
    mask_b = _bake_socket_to_array(obj_b, mat, id_node, "Mask", size=16)[:, :, 0]
    assert mask_a[:, :6].mean() > 0.98 and mask_a[:, 10:].mean() < 0.02
    assert mask_b.max() < 0.02, f"#154: Unassigned B leaked mask! max={mask_b.max()}"

    # Shift+Add (update_existing=True) with direct Object ID Map must keep Default ID empty
    mat.node_tree.nodes.remove(id_node)
    bpy.ops.mesh.primitive_plane_add(size=2.0, location=(8.0, 0.0, 0.0))
    obj_c = bpy.context.active_object
    obj_c.data.materials.append(mat)
    obj_c.bp_obj_props.id_map_image = obj_a.bp_obj_props.id_map_image
    bpy.context.view_layer.objects.active = obj_c
    id_node2 = id_masks.build_or_update_id_mask(bpy.context, [(1.0, 0.0, 0.0, 1.0)], default_image=None)
    mat.node_tree.nodes.active = id_node2
    assert bpy.ops.bp.add_id_color_mask(
        update_existing=True,
        colors_json=json.dumps([[0.0, 1.0, 0.0, 1.0]]),
    ) == {"FINISHED"}
    assert id_masks.get_id_mask_default_image(id_node2) is None, "#154: Shift+Add polluted Default ID!"
    mask_b2 = _bake_socket_to_array(obj_b, mat, id_node2, "Mask", size=16)[:, :, 0]
    assert mask_b2.max() < 0.02, f"#154: Unassigned B leaked after Shift+Add! max={mask_b2.max()}"

    # --- #155: Short AO must not bleed between A and unbaked B across bake + re-bake ---
    _reset_scene()
    props = get_scene_props()
    bpy.ops.mesh.primitive_plane_add(size=2.0, location=(0.0, 0.0, 0.0))
    a155 = bpy.context.active_object
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.4, 0.0, 0.52))
    blocker155 = bpy.context.active_object
    bpy.ops.mesh.primitive_plane_add(size=2.0, location=(8.0, 0.0, 0.0))
    b155 = bpy.context.active_object
    m155 = bpy.data.materials.new("Reg155Mat")
    ensure_material_node_tree(m155)
    a155.data.materials.append(m155)
    b155.data.materials.append(m155)

    for o in bpy.context.selected_objects:
        o.select_set(False)
    a155.select_set(True)
    bpy.context.view_layer.objects.active = a155
    props.short_ao_distance = 0.5
    props.short_ao_size = "256"
    props.short_ao_samples = 8
    props.short_ao_only_local = False
    assert bpy.ops.bp.bake_short_ao() == {"FINISHED"}
    assert bpy.ops.bp.add_wear_dirt_mask() == {"FINISHED"}
    wd155 = m155.node_tree.nodes.active
    assert wear_dirt.get_wear_dirt_default_ao_image(wd155) is None
    assert _bake_socket_to_array(a155, m155, wd155, "Short AO", size=16)[:, :, 0].min() < 0.65
    assert _bake_socket_to_array(b155, m155, wd155, "Short AO", size=16)[:, :, 0].min() > 0.99

    bpy.data.objects.remove(blocker155, do_unlink=True)
    for o in bpy.context.selected_objects:
        o.select_set(False)
    a155.select_set(True)
    bpy.context.view_layer.objects.active = a155
    assert bpy.ops.bp.bake_short_ao() == {"FINISHED"}
    assert _bake_socket_to_array(a155, m155, wd155, "Short AO", size=16)[:, :, 0].min() > 0.95
    assert _bake_socket_to_array(b155, m155, wd155, "Short AO", size=16)[:, :, 0].min() > 0.99

    # --- #156: Out-of-bounds UV (> 10 tiles) aborts BEFORE touching old AO or creating black image ---
    old_ao = a155.bp_obj_props.short_ao_image
    assert old_ao is not None
    w_ao, h_ao = int(old_ao.size[0]), int(old_ao.size[1])
    center_idx = ((h_ao // 2) * w_ao + (w_ao // 2)) * 4
    assert old_ao.pixels[center_idx] > 0.95

    for lp in a155.data.uv_layers.active.data:
        lp.uv.x += 12.0
    before_imgs = {im.name for im in bpy.data.images}
    assert bpy.ops.bp.bake_short_ao() == {"CANCELLED"}
    assert a155.bp_obj_props.short_ao_image == old_ao, "#156: Out-of-bounds UV replaced old AO image!"
    assert old_ao.name in bpy.data.images and old_ao.pixels[center_idx] > 0.95
    assert {im.name for im in bpy.data.images} == before_imgs, "#156: Leaked temporary image on UV failure!"

    # --- #157: Multi-object batch bake must rollback cleanly on pre-flight AND mid-batch errors ---
    for lp in a155.data.uv_layers.active.data:
        lp.uv.x -= 12.0
    for o in bpy.context.selected_objects:
        o.select_set(False)
    a155.select_set(True)
    b155.select_set(True)
    bpy.context.view_layer.objects.active = a155
    assert bpy.ops.bp.bake_short_ao() == {"FINISHED"}
    ao_a0 = a155.bp_obj_props.short_ao_image
    ao_b0 = b155.bp_obj_props.short_ao_image
    assert ao_a0 is not None and ao_b0 is not None

    # Pre-flight catch: B has hide_render=True
    b155.hide_render = True
    snap_imgs = {im.name for im in bpy.data.images}
    assert bpy.ops.bp.bake_short_ao() == {"CANCELLED"}
    assert a155.bp_obj_props.short_ao_image == ao_a0 and b155.bp_obj_props.short_ao_image == ao_b0
    assert {im.name for im in bpy.data.images} == snap_imgs
    # Retry disabled B alone -> no leftover image either
    a155.select_set(False)
    bpy.context.view_layer.objects.active = b155
    assert bpy.ops.bp.bake_short_ao() == {"CANCELLED"}
    assert b155.bp_obj_props.short_ao_image == ao_b0 and {im.name for im in bpy.data.images} == snap_imgs

    # Mid-batch runtime failure on 2nd object after 1st succeeds -> atomic rollback
    b155.hide_render = False
    a155.select_set(True)
    b155.select_set(True)
    bpy.context.view_layer.objects.active = a155
    orig_pack_fn = wear_dirt._pack_short_ao_image
    call_counter = [0]

    def _failing_second_pack(ctx, img):
        call_counter[0] += 1
        if call_counter[0] == 1:
            return orig_pack_fn(ctx, img)
        raise RuntimeError("Simulated mid-batch pack failure")

    try:
        wear_dirt._pack_short_ao_image = _failing_second_pack
        failed_res = wear_dirt.bake_short_ao(bpy.context, objs=[a155, b155], resolution=32, samples=4)
        assert failed_res == {}
    finally:
        wear_dirt._pack_short_ao_image = orig_pack_fn
    assert a155.bp_obj_props.short_ao_image == ao_a0, "#157: A was modified despite batch failure!"
    assert b155.bp_obj_props.short_ao_image == ao_b0, "#157: B lost original AO!"
    assert {im.name for im in bpy.data.images} == snap_imgs, "#157: Leaked temporary AO images on rollback!"

    # --- #158: Pick ID Color 3D using Scene Default ID creates node WITH Default ID populated ---
    _reset_scene()
    props = get_scene_props()
    solid_red = _make_split_png(tmp_dir / "reg158_red.png", (1.0, 0.0, 0.0), (1.0, 0.0, 0.0), w=16, h=16)
    props.id_mask_source_image = solid_red
    bpy.ops.mesh.primitive_plane_add(size=2.0)
    p158 = bpy.context.active_object
    m158 = bpy.data.materials.new("Reg158Mat")
    ensure_material_node_tree(m158)
    p158.data.materials.append(m158)
    assert p158.bp_obj_props.id_map_image is None
    assert bpy.ops.bp.pick_id_color_3d(uv=(0.25, 0.5), update_existing=True) == {"FINISHED"}
    node158 = m158.node_tree.nodes.active
    assert id_masks.is_id_mask_node(node158)
    assert id_masks.get_id_mask_default_image(node158) == solid_red, "#158: Created node missing Default ID!"
    arr158 = _bake_socket_to_array(p158, m158, node158, "Mask", size=16)[:, :, 0]
    assert arr158.min() > 0.98, f"#158: Mask baked {arr158.min()}, expected 1.0"

    # --- #159: Packed UDIM tiles 1002+ sampled accurately after external PNG files are deleted ---
    _reset_scene()
    udir = tmp_dir / "udim159"
    udir.mkdir(parents=True, exist_ok=True)
    for tnum, col in ((1001, (1.0, 0.0, 0.0, 1.0)), (1002, (0.0, 1.0, 0.0, 1.0))):
        ti = bpy.data.images.new(f"tmp_u_{tnum}", 8, 8, alpha=False)
        ti.colorspace_settings.name = "sRGB"
        ti.pixels.foreach_set(np.tile(np.array(col, dtype=np.float32), 64))
        ti.filepath_raw = str(udir / f"id.{tnum}.png")
        ti.file_format = "PNG"
        ti.save()
        bpy.data.images.remove(ti, do_unlink=True)

    u_img = bpy.data.images.load(str(udir / "id.1001.png"), check_existing=False)
    u_img.name = "PackedUDIM_ID"
    u_img.source = "TILED"
    u_img.filepath = str(udir / "id.<UDIM>.png")
    if not any(int(t.number) == 1002 for t in u_img.tiles):
        u_img.tiles.new(tile_number=1002)
    u_img.reload()
    u_img.pack()
    bpy.ops.mesh.primitive_plane_add(size=2.0)
    bpy.context.active_object.bp_obj_props.id_map_image = u_img
    blend159 = tmp_dir / "reg159_packed.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend159))
    (udir / "id.1001.png").unlink()
    (udir / "id.1002.png").unlink()
    bpy.ops.wm.open_mainfile(filepath=str(blend159))
    u_rel = bpy.data.images["PackedUDIM_ID"]
    assert len(u_rel.packed_files) == 2
    s1001 = id_masks.sample_id_image_at_uv(u_rel, (0.5, 0.5))
    s1002 = id_masks.sample_id_image_at_uv(u_rel, (1.5, 0.5))
    s1003 = id_masks.sample_id_image_at_uv(u_rel, (2.5, 0.5))
    assert s1001 is not None and s1001[0] > 0.98 and s1001[1] < 0.02, f"#159 1001 bad: {s1001}"
    assert s1002 is not None and s1002[1] > 0.98 and s1002[0] < 0.02, f"#159 1002 failed: {s1002}"
    assert s1003 is None
    pal_u = id_masks.extract_id_palette(u_rel)
    assert len(pal_u) == 2

    # --- #160: Picker must sample active_render UV even when active Edit UV is different/flipped ---
    _reset_scene()
    img160 = _make_split_png(tmp_dir / "reg160_rg.png", (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), w=32, h=16)
    bpy.ops.mesh.primitive_plane_add(size=2.0, location=(0.0, 0.0, 0.0))
    p160 = bpy.context.active_object
    m160 = bpy.data.materials.new("Reg160Mat")
    ensure_material_node_tree(m160)
    p160.data.materials.append(m160)
    uv_r = p160.data.uv_layers[0]
    uv_r.name = "RenderUV"
    uv_r.active_render = True
    uv_e = p160.data.uv_layers.new(name="EditUV")
    for lp in uv_e.data:
        lp.uv.x = 1.0 - lp.uv.x
    p160.data.uv_layers.active = uv_e
    uv_e.active_render = False
    uv_r.active_render = True
    p160.bp_obj_props.id_map_image = img160

    picked_uv = id_masks.raycast_uv_on_object_ray(
        bpy.context, p160, Vector((-0.5, 0.0, 2.0)), Vector((0.0, 0.0, -1.0))
    )
    assert picked_uv is not None and picked_uv[0] < 0.35, f"#160 picked wrong UV layer: {picked_uv}"
    assert bpy.ops.bp.pick_id_color_3d(uv=picked_uv, update_existing=False) == {"FINISHED"}
    node160 = m160.node_tree.nodes.active
    col1 = node160.inputs["Color 1"].default_value
    assert col1[0] > 0.98 and col1[1] < 0.02, f"#160 picked Green instead of Red: {list(col1)}"
    eevee_m160 = _eevee_render_plane_socket(tmp_dir, p160, m160, node160, "Mask", size=16, tag="160")
    assert eevee_m160[8, :5, 0].mean() > 0.95 and eevee_m160[8, 11:, 0].mean() < 0.05

    print("[PASS] Regressions #154-#160 verified!")


def _test_regressions_161_164(tmp_dir: Path) -> None:
    from blend_painter_3d.core import curvature, id_masks, paint_masks, wear_dirt
    from blend_painter_3d.core.context_utils import deselect_nodes, ensure_material_node_tree, get_node_by_type

    # --- #161: Reusing existing BP ID Mask / BP Wear & Dirt groups in another material auto-updates ---
    _reset_scene()
    img_a = _make_split_png(tmp_dir / "reg161_a.png", (1.0, 0.0, 0.0), (1.0, 0.0, 0.0), w=16, h=16)
    img_b = _make_split_png(tmp_dir / "reg161_b.png", (0.0, 1.0, 0.0), (0.0, 1.0, 0.0), w=16, h=16)
    ao_b = bpy.data.images.new("AO161_B", 8, 8, alpha=False, float_buffer=True, is_data=True)
    ao_b.colorspace_settings.name = "Non-Color"
    ao_b.pixels.foreach_set(np.tile(np.array([0.25, 0.25, 0.25, 1.0], dtype=np.float32), 64))

    bpy.ops.mesh.primitive_plane_add(size=2.0, location=(0.0, 0.0, 0.0))
    obj_a = bpy.context.active_object
    bpy.ops.mesh.primitive_plane_add(size=2.0, location=(4.0, 0.0, 0.0))
    obj_b = bpy.context.active_object
    mat_a = bpy.data.materials.new("MatA161")
    mat_b = bpy.data.materials.new("MatB161")
    ensure_material_node_tree(mat_a)
    ensure_material_node_tree(mat_b)
    obj_a.data.materials.append(mat_a)
    obj_b.data.materials.append(mat_b)
    obj_a.bp_obj_props.id_map_image = img_a
    obj_b.bp_obj_props.id_map_image = img_b
    obj_b.bp_obj_props.short_ao_image = ao_b

    bpy.context.view_layer.objects.active = obj_a
    id_n_a = id_masks.build_or_update_id_mask(bpy.context, [(0.0, 1.0, 0.0, 1.0)], default_image=None)
    wd_n_a = wear_dirt.build_wear_dirt_mask(bpy.context, default_ao_image=None, ensure_curvature=False)
    id_masks.sync_id_map_bindings(force=False)
    wear_dirt.sync_wear_dirt_bindings(force=False)

    # Reuse existing node groups inside MatB WITHOUT touching ObjB or slots
    g_id_b = mat_b.node_tree.nodes.new("ShaderNodeGroup")
    g_id_b.node_tree = id_n_a.node_tree
    g_wd_b = mat_b.node_tree.nodes.new("ShaderNodeGroup")
    g_wd_b.node_tree = wd_n_a.node_tree

    assert id_masks.sync_id_map_bindings(force=False) > 0, "#161 ID sync missed reused node group in MatB!"
    assert wear_dirt.sync_wear_dirt_bindings(force=False) > 0, "#161 AO sync missed reused node group in MatB!"
    assert _bake_socket_to_array(obj_b, mat_b, g_id_b, "Mask", size=8)[:, :, 0].min() > 0.98
    assert np.allclose(_bake_socket_to_array(obj_b, mat_b, g_wd_b, "Short AO", size=8)[:, :, 0].mean(), 0.25, atol=0.03)

    # --- #162: Swapping Painted Mask inner image during MASK view keeps MATERIAL mode + restores forced IMAGE ---
    _reset_scene()
    bpy.ops.mesh.primitive_cube_add(size=1.0)
    c162 = bpy.context.active_object
    m162 = bpy.data.materials.new("Paint162Mat")
    c162.data.materials.append(m162)
    nt162 = ensure_material_node_tree(m162)
    out162 = get_node_by_type(nt162.nodes, "OUTPUT_MATERIAL")
    bsdf162 = get_node_by_type(nt162.nodes, "BSDF_PRINCIPLED")
    assert paint_masks.create_painted_mask(bpy.context, mode="Painted Mask")
    pm162 = nt162.nodes.active
    new_img162 = bpy.data.images.new("SwappedPaint162", 32, 32, is_data=True)
    inner_tex = next(n for n in pm162.node_tree.nodes if n.type == "TEX_IMAGE")
    inner_tex.image = new_img162
    bpy.context.view_layer.update()

    ipaint = bpy.context.scene.tool_settings.image_paint
    ipaint.mode = "MATERIAL"
    assert bpy.ops.bp.toggle_paint_display(mode="MATERIAL") == {"FINISHED"}
    assert ipaint.mode == "MATERIAL", f"#162 switched to {ipaint.mode} instead of staying MATERIAL!"
    assert m162.texture_paint_images[m162.paint_active_slot] == new_img162
    can_tog, cmode, timg, _tnode = paint_masks.get_paint_display_state(bpy.context)
    assert can_tog and cmode == "MATERIAL" and timg == new_img162

    # Forced IMAGE fallback (e.g. target image missing from material paint slots) must restore MATERIAL on exit
    extra_img162 = bpy.data.images.new("FallbackOnly162", 16, 16, is_data=True)
    assert paint_masks._sync_paint_target(bpy.context, m162, None, extra_img162) is True
    assert ipaint.mode == "IMAGE" and ipaint.canvas == extra_img162
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.context.view_layer.update()
    assert ipaint.mode == "MATERIAL", f"#162 exit left image_paint.mode={ipaint.mode}!"

    # --- #164: Switching active_material_index in Texture Paint restores previous material preview ---
    _reset_scene()
    bpy.ops.mesh.primitive_cube_add(size=1.0)
    c164 = bpy.context.active_object
    m1_164 = bpy.data.materials.new("Mat1_164")
    m2_164 = bpy.data.materials.new("Mat2_164")
    nt1_164 = ensure_material_node_tree(m1_164)
    nt2_164 = ensure_material_node_tree(m2_164)
    out1_164 = get_node_by_type(nt1_164.nodes, "OUTPUT_MATERIAL")
    bsdf1_164 = get_node_by_type(nt1_164.nodes, "BSDF_PRINCIPLED")
    c164.data.materials.append(m1_164)
    c164.data.materials.append(m2_164)
    c164.active_material_index = 0
    assert paint_masks.create_painted_mask(bpy.context, mode="Painted Mask")
    assert c164.mode == "TEXTURE_PAINT"
    assert out1_164.inputs["Surface"].links[0].from_node != bsdf1_164

    c164.active_material_index = 1
    paint_masks.cleanup_stale_paint_previews()
    assert c164.mode == "TEXTURE_PAINT"
    assert out1_164.inputs["Surface"].links[0].from_node == bsdf1_164, "#164 Mat1 stayed in B&W preview!"
    assert not m1_164.get("bp_paint_prev_active")

    bpy.ops.object.mode_set(mode="OBJECT")

    # --- #163: 2,000-object incremental sync stays sub-millisecond on empty scene & < 5ms with masks ---
    _reset_scene()
    id_masks._reset_sync_caches()
    wear_dirt._reset_wd_sync_caches()
    shared_me = bpy.data.meshes.new("PerfMesh")
    shared_me.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [], [(0, 1, 2, 3)])
    col = bpy.context.scene.collection
    for idx in range(2000):
        o = bpy.data.objects.new(f"PerfObj_{idx}", shared_me)
        col.objects.link(o)

    empty_times = []
    for _ in range(10):
        t0 = time.perf_counter()
        id_masks.sync_id_map_bindings(force=False)
        wear_dirt.sync_wear_dirt_bindings(force=False)
        empty_times.append((time.perf_counter() - t0) * 1000.0)
    med_empty = statistics.median(empty_times)
    assert med_empty < 2.0, f"#163 empty 2000-obj sync took {med_empty:.2f} ms"

    perf_mat = bpy.data.materials.new("PerfMat")
    ensure_material_node_tree(perf_mat)
    shared_me.materials.append(perf_mat)
    o0 = bpy.data.objects["PerfObj_0"]
    o1 = bpy.data.objects["PerfObj_1"]
    o0.bp_obj_props.id_map_image = _make_split_png(tmp_dir / "perf0.png", (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 8, 8)
    o1.bp_obj_props.id_map_image = _make_split_png(tmp_dir / "perf1.png", (0.0, 0.0, 1.0), (1.0, 1.0, 0.0), 8, 8)
    bpy.context.view_layer.objects.active = o0
    id_masks.build_or_update_id_mask(bpy.context, [(1.0, 0.0, 0.0, 1.0)], default_image=None)
    wear_dirt.build_wear_dirt_mask(bpy.context, default_ao_image=None, ensure_curvature=False)
    id_masks.sync_id_map_bindings(force=False)
    wear_dirt.sync_wear_dirt_bindings(force=False)

    masked_times = []
    for _ in range(10):
        t0 = time.perf_counter()
        id_masks.sync_id_map_bindings(force=False)
        wear_dirt.sync_wear_dirt_bindings(force=False)
        masked_times.append((time.perf_counter() - t0) * 1000.0)
    med_masked = statistics.median(masked_times)
    assert med_masked < 5.0, f"#163 masked 2000-obj sync took {med_masked:.2f} ms"
    o0.location.x = 5.0
    bpy.context.view_layer.update()

    print(f"[PASS] Regressions #161-#164 verified (2k sync empty={med_empty:.3f} ms, masked={med_masked:.3f} ms)!")


def _test_regressions_165_166(tmp_dir: Path) -> None:
    from blend_painter_3d.core import curvature, id_masks, shader_stats, wear_dirt
    from blend_painter_3d.core.context_utils import ensure_material_node_tree, get_node_by_type

    # --- #165: Fixed-size UDIM atlas router keeps constant node count for 16 vs 64 images + EEVEE accurate ---
    _reset_scene()
    shared_mat = bpy.data.materials.new("SharedAtlas165")
    nt = ensure_material_node_tree(shared_mat)
    bsdf = get_node_by_type(nt.nodes, "BSDF_PRINCIPLED")

    # Asymmetric 4-quadrant 8x8 ID map for Slot 1 (tests vertical + horizontal PNG flip accuracy!)
    q_arr = np.zeros((8, 8, 4), dtype=np.float32)
    q_arr[:4, :4, :] = (0.0, 0.0, 1.0, 1.0)  # Bottom-Left = Blue
    q_arr[:4, 4:, :] = (1.0, 1.0, 0.0, 1.0)  # Bottom-Right = Yellow
    q_arr[4:, :4, :] = (1.0, 0.0, 0.0, 1.0)  # Top-Left = Red
    q_arr[4:, 4:, :] = (0.0, 1.0, 0.0, 1.0)  # Top-Right = Green
    img0 = bpy.data.images.new("AtlasID_0", 8, 8, alpha=False)
    img0.colorspace_settings.name = "sRGB"
    img0.pixels.foreach_set(q_arr.ravel())

    objs64: list[bpy.types.Object] = []
    for i in range(64):
        bpy.ops.mesh.primitive_plane_add(size=2.0, location=(i * 3.0, 0.0, 0.0))
        o = bpy.context.active_object
        o.name = f"AtlasObj_{i}"
        o.data.materials.append(shared_mat)
        objs64.append(o)

    objs64[0].bp_obj_props.id_map_image = img0
    for i in range(1, 16):
        im = bpy.data.images.new(f"AtlasID_{i}", 8, 8, alpha=False)
        im.colorspace_settings.name = "sRGB"
        col = (0.0, 1.0, 0.0, 1.0) if i == 15 else (0.0, 0.0, 0.0, 1.0)
        im.pixels.foreach_set(np.tile(np.array(col, dtype=np.float32), 64))
        objs64[i].bp_obj_props.id_map_image = im

    bpy.context.view_layer.objects.active = objs64[0]
    id_node = id_masks.build_or_update_id_mask(
        bpy.context,
        [(1.0, 0.0, 0.0, 1.0), (0.0, 1.0, 0.0, 1.0)],
        default_image=None,
    )
    nt.links.new(id_node.outputs["Mask"], bsdf.inputs["Base Color"])
    nodes_at_16 = len(id_node.node_tree.nodes)
    tex_at_16 = len([n for n in id_node.node_tree.nodes if n.type == "TEX_IMAGE"])

    for i in range(16, 63):
        im = bpy.data.images.new(f"AtlasID_{i}", 8, 8, alpha=False)
        im.colorspace_settings.name = "sRGB"
        col = (0.0, 0.0, 1.0, 1.0)
        if i == 62:
            col = (0.0, 1.0, 0.0, 1.0)
        im.pixels.foreach_set(np.tile(np.array(col, dtype=np.float32), 64))
        objs64[i].bp_obj_props.id_map_image = im
    # Leave objs64[63] unassigned (id_map_image = None) to prove 0.0 fallback!
    id_masks.sync_id_map_bindings(force=False)

    nodes_at_64 = len(id_node.node_tree.nodes)
    tex_at_64 = len([n for n in id_node.node_tree.nodes if n.type == "TEX_IMAGE"])
    assert nodes_at_16 == nodes_at_64 and nodes_at_64 <= 35, (
        f"#165 ID node tree grew with images: n16={nodes_at_16}, n64={nodes_at_64}"
    )
    assert tex_at_16 == 2 and tex_at_64 == 2
    rep_id = shader_stats.analyze_material(shared_mat)
    assert rep_id.tier == "SAFE", f"#165 ID budget not SAFE at 64 objects: {rep_id}"

    # Verify 4-quadrant orientation & accuracy for Slot 1, Slot 16, Slot 63 (green), and unassigned Obj 63!
    c_obj0 = _bake_socket_to_array(objs64[0], shared_mat, id_node, "ID Color", size=16)
    assert c_obj0[10:14, 2:6, 0].mean() > 0.98 and c_obj0[10:14, 2:6, 1].mean() < 0.02  # Top-Left = Red
    assert c_obj0[10:14, 10:14, 1].mean() > 0.98 and c_obj0[10:14, 10:14, 0].mean() < 0.02  # Top-Right = Green
    assert c_obj0[2:6, 2:6, 2].mean() > 0.98 and c_obj0[2:6, 2:6, 0].mean() < 0.02  # Bottom-Left = Blue
    assert c_obj0[2:6, 10:14, 0].mean() > 0.98 and c_obj0[2:6, 10:14, 1].mean() > 0.98 and c_obj0[2:6, 10:14, 2].mean() < 0.02  # BR = Yellow

    assert _bake_socket_to_array(objs64[62], shared_mat, id_node, "Mask 2", size=8)[:, :, 0].min() > 0.98
    assert _bake_socket_to_array(objs64[63], shared_mat, id_node, "Mask", size=8)[:, :, 0].max() < 0.02
    eevee_0 = _eevee_render_plane_socket(tmp_dir, objs64[0], shared_mat, id_node, "Mask 1", size=16, tag="165_0")
    assert eevee_0[11:14, 2:5, 0].mean() > 0.95 and eevee_0[2:5, 2:5, 0].mean() < 0.05
    eevee_62 = _eevee_render_plane_socket(tmp_dir, objs64[62], shared_mat, id_node, "Mask 2", size=8, tag="165_62")
    assert eevee_62[2:6, 2:6, 0].mean() > 0.95

    # Wear & Dirt UDIM AO atlas check + zero orphan atlas datablocks cleanup check
    ao_vals = (0.08, 0.35, 0.62, 0.91)
    for i, v in enumerate(ao_vals):
        ao_im = bpy.data.images.new(f"AtlasAO_{i}", 8, 8, alpha=False, float_buffer=True, is_data=True)
        ao_im.colorspace_settings.name = "Non-Color"
        ao_im.pixels.foreach_set(np.tile(np.array([v, v, v, 1.0], dtype=np.float32), 64))
        objs64[i].bp_obj_props.short_ao_image = ao_im
    wd_node = wear_dirt.build_wear_dirt_mask(bpy.context, default_ao_image=None, ensure_curvature=False)
    wd_nodes_4 = len(wd_node.node_tree.nodes)
    for i in range(4, 12):
        ao_im = bpy.data.images.new(f"AtlasAO_{i}", 8, 8, alpha=False, float_buffer=True, is_data=True)
        ao_im.colorspace_settings.name = "Non-Color"
        ao_im.pixels.foreach_set(np.tile(np.array([0.45, 0.45, 0.45, 1.0], dtype=np.float32), 64))
        objs64[i].bp_obj_props.short_ao_image = ao_im
    wear_dirt.sync_wear_dirt_bindings(force=False)
    assert len(wd_node.node_tree.nodes) == wd_nodes_4
    for i, expect in enumerate(ao_vals):
        got = float(_bake_socket_to_array(objs64[i], shared_mat, wd_node, "Short AO", size=8)[4, 4, 0])
        assert abs(got - expect) < 0.015, f"#165 AO slot {i} expected {expect}, got {got}"

    # Clear overrides & confirm zero orphan atlas datablocks leak
    for o in objs64:
        o.bp_obj_props.id_map_image = None
        o.bp_obj_props.short_ao_image = None
    id_masks.sync_id_map_bindings(force=True)
    wear_dirt.sync_wear_dirt_bindings(force=True)
    assert not any(im.get("bp_is_id_router_atlas") or im.get("bp_is_ao_router_atlas") for im in bpy.data.images), (
        "#165: Leaked unused atlas image datablocks!"
    )

    # --- #166: Stale curvature detection & auto-refresh after mesh geometry deformation ---
    _reset_scene()
    me = bpy.data.meshes.new("Fold166")
    bm = bmesh.new()
    v0 = bm.verts.new((-1.0, -1.0, 0.8))
    v1 = bm.verts.new((0.0, -1.0, 0.0))
    v2 = bm.verts.new((1.0, -1.0, 0.8))
    v3 = bm.verts.new((1.0, 1.0, 0.8))
    v4 = bm.verts.new((0.0, 1.0, 0.0))
    v5 = bm.verts.new((-1.0, 1.0, 0.8))
    bm.faces.new((v0, v1, v4, v5))
    bm.faces.new((v1, v2, v3, v4))
    bm.normal_update()
    bm.to_mesh(me)
    bm.free()
    fold = bpy.data.objects.new("FoldObj166", me)
    bpy.context.scene.collection.objects.link(fold)
    bpy.context.view_layer.objects.active = fold
    fold.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.unwrap()
    bpy.ops.object.mode_set(mode="OBJECT")

    assert bpy.ops.bp.bake_short_ao() == {"FINISHED"}
    edges_attr = me.attributes.get("bp_edges")
    cav_attr = me.attributes.get("bp_cavity")
    assert edges_attr is not None and cav_attr is not None
    cav_vals = [float(d.value) for d in cav_attr.data]
    assert max(cav_vals) > 0.5, f"Expected creased cavity > 0.5, got {cav_vals}"
    assert curvature.is_curvature_stale(fold) is False

    # Flatten fold crease -> curvature MUST detect staleness & refresh cleanly on re-bake!
    for v in me.vertices:
        v.co.z = 0.0
    me.update()
    assert curvature.is_curvature_stale(fold) is True
    assert curvature.needs_curvature_update(fold) is True
    assert bpy.ops.bp.bake_short_ao() == {"FINISHED"}
    assert curvature.is_curvature_stale(fold) is False
    flat_edges = [float(d.value) for d in me.attributes["bp_edges"].data]
    flat_cav = [float(d.value) for d in me.attributes["bp_cavity"].data]
    assert max(flat_edges) < 0.01 and max(flat_cav) < 0.01, (
        f"#166: Stale curvature persisted after flattening & Bake Short AO! edges={flat_edges}, cav={flat_cav}"
    )

    # Also deform again and verify build_wear_dirt_mask refreshes stale curvature
    me.vertices[0].co.z = 0.8
    me.vertices[2].co.z = 0.8
    me.vertices[3].co.z = 0.8
    me.vertices[5].co.z = 0.8
    me.update()
    assert curvature.is_curvature_stale(fold) is True
    mat166 = bpy.data.materials.new("Mat166")
    ensure_material_node_tree(mat166)
    fold.data.materials.append(mat166)
    assert bpy.ops.bp.add_wear_dirt_mask() == {"FINISHED"}
    assert curvature.is_curvature_stale(fold) is False
    assert max(float(d.value) for d in me.attributes["bp_cavity"].data) > 0.5

    print(f"[PASS] Regressions #165-#166 verified (ID nodes 16/64={nodes_at_16}/{nodes_at_64}, SAFE)!")


def _test_regressions_165_170_round2(tmp_dir: Path) -> None:
    from blend_painter_3d.core import curvature, id_masks, shader_stats, udim_atlas, wear_dirt
    from blend_painter_3d.core.context_utils import ensure_material_node_tree, get_node_by_type

    def _set_plane_uv_rect(plane_obj: bpy.types.Object, u0: float, u1: float, v0: float = 0.0, v1: float = 1.0) -> None:
        me_p = plane_obj.data
        uv_l = me_p.uv_layers.active
        for lp in me_p.loops:
            co = me_p.vertices[lp.vertex_index].co
            u_norm = 0.5 * (float(co.x) + 1.0)
            v_norm = 0.5 * (float(co.y) + 1.0)
            uv_l.data[lp.index].uv = (u0 + u_norm * (u1 - u0), v0 + v_norm * (v1 - v0))
        me_p.update()

    def _make_2tile_udim_id(
        folder: Path,
        stem: str,
        c1001: tuple[float, float, float],
        c1002: tuple[float, float, float],
    ) -> bpy.types.Image:
        p1 = folder / f"{stem}.1001.png"
        p2 = folder / f"{stem}.1002.png"
        a1 = np.tile(np.array([c1001[0], c1001[1], c1001[2], 1.0], dtype=np.float32), (8, 8, 1))
        a2 = np.tile(np.array([c1002[0], c1002[1], c1002[2], 1.0], dtype=np.float32), (8, 8, 1))
        udim_atlas.write_png_u8_rgb(p1, a1)
        udim_atlas.write_png_u8_rgb(p2, a2)
        im = bpy.data.images.load(str(p1), check_existing=False)
        im.name = stem
        im.source = "TILED"
        im.filepath = str(folder / f"{stem}.<UDIM>.png")
        if 1002 not in {int(t.number) for t in im.tiles}:
            im.tiles.new(tile_number=1002)
        im.colorspace_settings.name = "sRGB"
        im.reload()
        return im

    def _make_2tile_udim_ao(
        folder: Path,
        stem: str,
        v1001: float,
        v1002: float,
    ) -> bpy.types.Image:
        p1 = folder / f"{stem}.1001.png"
        p2 = folder / f"{stem}.1002.png"
        a1 = np.tile(np.array([v1001, v1001, v1001, 1.0], dtype=np.float32), (8, 8, 1))
        a2 = np.tile(np.array([v1002, v1002, v1002, 1.0], dtype=np.float32), (8, 8, 1))
        udim_atlas.write_png_u16_gray(p1, a1)
        udim_atlas.write_png_u16_gray(p2, a2)
        im = bpy.data.images.load(str(p1), check_existing=False)
        im.name = stem
        im.source = "TILED"
        im.filepath = str(folder / f"{stem}.<UDIM>.png")
        if 1002 not in {int(t.number) for t in im.tiles}:
            im.tiles.new(tile_number=1002)
        im.colorspace_settings.name = "Non-Color"
        im.reload()
        return im

    # --- #165 (Round 2): Existing TILED UDIM images across 16 vs 64 objects keep O(1) constant nodes ---
    _reset_scene()
    udim_dir = tmp_dir / "udim165_r2"
    udim_dir.mkdir(parents=True, exist_ok=True)
    mat_u165 = bpy.data.materials.new("SharedTiledUDIM165")
    nt_u165 = ensure_material_node_tree(mat_u165)
    bsdf_u165 = get_node_by_type(nt_u165.nodes, "BSDF_PRINCIPLED")

    u_objs: list[bpy.types.Object] = []
    for i in range(64):
        bpy.ops.mesh.primitive_plane_add(size=2.0, location=(i * 3.0, 0.0, 0.0))
        o = bpy.context.active_object
        o.name = f"TiledObj_{i}"
        o.data.materials.append(mat_u165)
        u_objs.append(o)

    u_objs[0].bp_obj_props.id_map_image = _make_2tile_udim_id(udim_dir, "TID_0", (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    u_objs[1].bp_obj_props.id_map_image = _make_2tile_udim_id(udim_dir, "TID_1", (1.0, 0.0, 0.0), (1.0, 0.0, 0.0))
    for i in range(2, 16):
        c1 = (0.0, 1.0, 0.0) if i == 15 else (0.0, 0.0, 1.0)
        c2 = (1.0, 0.0, 0.0) if i == 15 else (0.0, 0.0, 1.0)
        u_objs[i].bp_obj_props.id_map_image = _make_2tile_udim_id(udim_dir, f"TID_{i}", c1, c2)

    bpy.context.view_layer.objects.active = u_objs[0]
    u_id_node = id_masks.build_or_update_id_mask(
        bpy.context,
        [(1.0, 0.0, 0.0, 1.0), (0.0, 1.0, 0.0, 1.0)],
        default_image=None,
    )
    nt_u165.links.new(u_id_node.outputs["Mask"], bsdf_u165.inputs["Base Color"])
    u_nodes_16 = len(u_id_node.node_tree.nodes)
    u_tex_16 = len([n for n in u_id_node.node_tree.nodes if n.type == "TEX_IMAGE"])

    for i in range(16, 63):
        c1 = (1.0, 0.0, 0.0) if i == 62 else (0.0, 0.0, 1.0)
        c2 = (0.0, 1.0, 0.0) if i == 62 else (0.0, 0.0, 1.0)
        u_objs[i].bp_obj_props.id_map_image = _make_2tile_udim_id(udim_dir, f"TID_{i}", c1, c2)
    id_masks.sync_id_map_bindings(force=False)

    u_nodes_64 = len(u_id_node.node_tree.nodes)
    u_tex_64 = len([n for n in u_id_node.node_tree.nodes if n.type == "TEX_IMAGE"])
    assert u_nodes_16 == u_nodes_64 and u_nodes_64 <= 45, (
        f"#165 TILED UDIM ID node count grew: n16={u_nodes_16}, n64={u_nodes_64}"
    )
    assert u_tex_16 == 2 and u_tex_64 == 2, f"#165 Expected 2 TEX_IMAGE nodes, got {u_tex_16}/{u_tex_64}"
    assert shader_stats.analyze_material(mat_u165).tier == "SAFE"

    # Tile 1001 on Obj 0 = Red (Mask 1=1, Mask 2=0)
    _set_plane_uv_rect(u_objs[0], 0.0, 1.0)
    assert _eevee_render_plane_socket(tmp_dir, u_objs[0], mat_u165, u_id_node, "Mask 1", 8, "u165_0_t1_c", "CYCLES")[2:6, 2:6, 0].mean() > 0.95
    assert _eevee_render_plane_socket(tmp_dir, u_objs[0], mat_u165, u_id_node, "Mask 2", 8, "u165_0_t1_e", "BLENDER_EEVEE")[2:6, 2:6, 0].mean() < 0.05
    # Tile 1002 on Obj 0 = Green (Mask 1=0, Mask 2=1)
    _set_plane_uv_rect(u_objs[0], 1.0, 2.0)
    assert _eevee_render_plane_socket(tmp_dir, u_objs[0], mat_u165, u_id_node, "Mask 2", 8, "u165_0_t2_c", "CYCLES")[2:6, 2:6, 0].mean() > 0.95
    assert _eevee_render_plane_socket(tmp_dir, u_objs[0], mat_u165, u_id_node, "Mask 2", 8, "u165_0_t2_e", "BLENDER_EEVEE")[2:6, 2:6, 0].mean() > 0.95
    # Out-of-bbox UV [2.0, 3.0] on Obj 0 must NOT bleed into Obj 1's Red tile at dst_u0=2!
    _set_plane_uv_rect(u_objs[0], 2.0, 3.0)
    assert _eevee_render_plane_socket(tmp_dir, u_objs[0], mat_u165, u_id_node, "Mask 1", 8, "u165_0_oob", "CYCLES")[2:6, 2:6, 0].mean() < 0.05
    _set_plane_uv_rect(u_objs[0], 0.0, 1.0)

    # Obj 62 Tile 1002 = Green, Obj 63 unassigned = 0
    _set_plane_uv_rect(u_objs[62], 1.0, 2.0)
    assert _eevee_render_plane_socket(tmp_dir, u_objs[62], mat_u165, u_id_node, "Mask 2", 8, "u165_62_t2", "BLENDER_EEVEE")[2:6, 2:6, 0].mean() > 0.95
    assert _eevee_render_plane_socket(tmp_dir, u_objs[63], mat_u165, u_id_node, "Mask", 8, "u165_63_none", "CYCLES")[2:6, 2:6, 0].mean() < 0.02

    # Wear & Dirt TILED UDIM Short AO 16 vs 64 objects
    u_objs[0].bp_obj_props.short_ao_image = _make_2tile_udim_ao(udim_dir, "TAO_0", 0.15, 0.82)
    for i in range(1, 16):
        u_objs[i].bp_obj_props.short_ao_image = _make_2tile_udim_ao(udim_dir, f"TAO_{i}", 0.40, 0.60)
    u_wd_node = wear_dirt.build_wear_dirt_mask(bpy.context, default_ao_image=None, ensure_curvature=False)
    wd_u_nodes_16 = len(u_wd_node.node_tree.nodes)
    wd_u_tex_16 = len([n for n in u_wd_node.node_tree.nodes if n.type == "TEX_IMAGE"])

    for i in range(16, 63):
        v1, v2 = (0.25, 0.90) if i == 62 else (0.50, 0.50)
        u_objs[i].bp_obj_props.short_ao_image = _make_2tile_udim_ao(udim_dir, f"TAO_{i}", v1, v2)
    wear_dirt.sync_wear_dirt_bindings(force=False)
    wd_u_nodes_64 = len(u_wd_node.node_tree.nodes)
    wd_u_tex_64 = len([n for n in u_wd_node.node_tree.nodes if n.type == "TEX_IMAGE"])
    assert wd_u_nodes_16 == wd_u_nodes_64 and wd_u_nodes_64 <= 72, (
        f"#165 TILED UDIM Wear & Dirt node count grew: n16={wd_u_nodes_16}, n64={wd_u_nodes_64}"
    )
    assert wd_u_tex_16 == 2 and wd_u_tex_64 == 2

    _set_plane_uv_rect(u_objs[0], 0.0, 1.0)
    ao_0_t1 = float(_eevee_render_plane_socket(tmp_dir, u_objs[0], mat_u165, u_wd_node, "Short AO", 8, "uao_0_t1", "CYCLES")[4, 4, 0])
    _set_plane_uv_rect(u_objs[0], 1.0, 2.0)
    ao_0_t2 = float(_eevee_render_plane_socket(tmp_dir, u_objs[0], mat_u165, u_wd_node, "Short AO", 8, "uao_0_t2", "CYCLES")[4, 4, 0])
    ao_62_t2 = float(_eevee_render_plane_socket(tmp_dir, u_objs[62], mat_u165, u_wd_node, "Short AO", 8, "uao_62_t2", "BLENDER_EEVEE")[4, 4, 0])
    assert abs(ao_0_t1 - 0.15) < 0.02 and abs(ao_0_t2 - 0.82) < 0.02 and abs(ao_62_t2 - 0.90) < 0.02, (
        f"#165 TILED AO mismatch: t1={ao_0_t1}, t2={ao_0_t2}, obj62_t2={ao_62_t2}"
    )
    for o in u_objs:
        o.bp_obj_props.id_map_image = None
        o.bp_obj_props.short_ao_image = None
    id_masks.sync_id_map_bindings(force=True)
    wear_dirt.sync_wear_dirt_bindings(force=True)
    assert not any(im.get("bp_is_id_router_atlas") or im.get("bp_is_ao_router_atlas") for im in bpy.data.images)

    # --- #166 (Round 2): Flipping face normals in Edit Mode without moving vertices invalidates curvature ---
    _reset_scene()
    me_flip = bpy.data.meshes.new("FoldFlip166")
    bm = bmesh.new()
    v0 = bm.verts.new((-1.0, -1.0, 0.8))
    v1 = bm.verts.new((0.0, -1.0, 0.0))
    v2 = bm.verts.new((1.0, -1.0, 0.8))
    v3 = bm.verts.new((1.0, 1.0, 0.8))
    v4 = bm.verts.new((0.0, 1.0, 0.0))
    v5 = bm.verts.new((-1.0, 1.0, 0.8))
    bm.faces.new((v0, v1, v4, v5))
    bm.faces.new((v1, v2, v3, v4))
    bm.normal_update()
    bm.to_mesh(me_flip)
    bm.free()
    fold_flip = bpy.data.objects.new("FoldFlipObj166", me_flip)
    bpy.context.scene.collection.objects.link(fold_flip)
    bpy.context.view_layer.objects.active = fold_flip
    fold_flip.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.unwrap()
    bpy.ops.object.mode_set(mode="OBJECT")

    assert bpy.ops.bp.bake_short_ao() == {"FINISHED"}
    edges_pre = [float(d.value) for d in me_flip.attributes["bp_edges"].data]
    cav_pre = [float(d.value) for d in me_flip.attributes["bp_cavity"].data]
    assert max(cav_pre) > 0.5 and max(edges_pre) < 0.05
    assert curvature.is_curvature_stale(fold_flip) is False

    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.flip_normals()
    assert curvature.is_curvature_stale(fold_flip) is True, "#166 Edit Mode flip_normals not detected as stale!"
    bpy.ops.object.mode_set(mode="OBJECT")
    assert curvature.is_curvature_stale(fold_flip) is True, "#166 Object Mode flip_normals not detected as stale!"
    assert curvature.needs_curvature_update(fold_flip) is True

    assert bpy.ops.bp.bake_short_ao() == {"FINISHED"}
    assert curvature.is_curvature_stale(fold_flip) is False
    edges_post = [float(d.value) for d in me_flip.attributes["bp_edges"].data]
    cav_post = [float(d.value) for d in me_flip.attributes["bp_cavity"].data]
    assert max(edges_post) > 0.5 and max(cav_post) < 0.05, (
        f"#166 Curvature did not flip after normal inversion: edges={edges_post}, cav={cav_post}"
    )

    # --- #167: Repeated UV (U shifted +1.0 to [1.0, 2.0]) preserved when shared UDIM atlas activates ---
    _reset_scene()
    bpy.ops.mesh.primitive_plane_add(size=2.0, location=(0.0, 0.0, 0.0))
    p167_a = bpy.context.active_object
    _set_plane_uv_rect(p167_a, 1.0, 2.0, 0.0, 1.0)
    bpy.ops.mesh.primitive_plane_add(size=2.0, location=(4.0, 0.0, 0.0))
    p167_b = bpy.context.active_object

    mat167 = bpy.data.materials.new("Mat167")
    ensure_material_node_tree(mat167)
    p167_a.data.materials.append(mat167)
    p167_b.data.materials.append(mat167)

    img167_a = _make_split_png(tmp_dir / "id167_a.png", (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), w=16, h=16)
    img167_b = _make_split_png(tmp_dir / "id167_b.png", (0.0, 0.0, 1.0), (0.0, 0.0, 1.0), w=16, h=16)
    p167_a.bp_obj_props.id_map_image = img167_a

    bpy.context.view_layer.objects.active = p167_a
    n167 = id_masks.build_or_update_id_mask(bpy.context, [(1.0, 0.0, 0.0, 1.0)], default_image=None)
    pre_167 = _eevee_render_plane_socket(tmp_dir, p167_a, mat167, n167, "Mask 1", 16, "167_pre", "BLENDER_EEVEE")
    assert pre_167[4:12, 2:6, 0].mean() > 0.95 and pre_167[4:12, 10:14, 0].mean() < 0.05

    # Assign second object ID image -> transitions to shared UDIM atlas
    p167_b.bp_obj_props.id_map_image = img167_b
    id_masks.sync_id_map_bindings(force=False)
    for eng in ("CYCLES", "BLENDER_EEVEE"):
        post_167 = _eevee_render_plane_socket(tmp_dir, p167_a, mat167, n167, "Mask 1", 16, f"167_post_{eng}", eng)
        assert post_167[4:12, 2:6, 0].mean() > 0.95 and post_167[4:12, 10:14, 0].mean() < 0.05, (
            f"#167 Repeated UV [1,2] clamped to black in {eng}: left={post_167[4:12, 2:6, 0].mean()}, right={post_167[4:12, 10:14, 0].mean()}"
        )
    # Also verify negative UV [-1.0, 0.0] wrapping
    _set_plane_uv_rect(p167_a, -1.0, 0.0, 0.0, 1.0)
    neg_167 = _eevee_render_plane_socket(tmp_dir, p167_a, mat167, n167, "Mask 1", 16, "167_neg", "BLENDER_EEVEE")
    assert neg_167[4:12, 2:6, 0].mean() > 0.95 and neg_167[4:12, 10:14, 0].mean() < 0.05

    # --- #168: Overwriting disk PNG at same path & resolution + img.reload() invalidates shared atlas ---
    _reset_scene()
    bpy.ops.mesh.primitive_plane_add(size=2.0, location=(0.0, 0.0, 0.0))
    p168_a = bpy.context.active_object
    bpy.ops.mesh.primitive_plane_add(size=2.0, location=(4.0, 0.0, 0.0))
    p168_b = bpy.context.active_object
    mat168 = bpy.data.materials.new("Mat168")
    ensure_material_node_tree(mat168)
    p168_a.data.materials.append(mat168)
    p168_b.data.materials.append(mat168)

    fp168_a = tmp_dir / "reload168_a.png"
    fp168_b = tmp_dir / "reload168_b.png"
    udim_atlas.write_png_u8_rgb(fp168_a, np.tile(np.array([1.0, 0.0, 0.0, 1.0], dtype=np.float32), (8, 8, 1)))
    udim_atlas.write_png_u8_rgb(fp168_b, np.tile(np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float32), (8, 8, 1)))
    im168_a = bpy.data.images.load(str(fp168_a), check_existing=False)
    im168_b = bpy.data.images.load(str(fp168_b), check_existing=False)
    p168_a.bp_obj_props.id_map_image = im168_a
    p168_b.bp_obj_props.id_map_image = im168_b

    bpy.context.view_layer.objects.active = p168_a
    n168 = id_masks.build_or_update_id_mask(
        bpy.context,
        [(1.0, 0.0, 0.0, 1.0), (0.0, 1.0, 0.0, 1.0)],
        default_image=None,
    )
    c168_init = _bake_socket_to_array(p168_a, mat168, n168, "ID Color", size=8)
    assert c168_init[:, :, 0].mean() > 0.98 and c168_init[:, :, 1].mean() < 0.02

    # Overwrite fp168_a with solid Green (same path, same 8x8 resolution) and call reload()
    udim_atlas.write_png_u8_rgb(fp168_a, np.tile(np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float32), (8, 8, 1)))
    im168_a.reload()
    bpy.context.view_layer.update()
    c168_green = _bake_socket_to_array(p168_a, mat168, n168, "ID Color", size=8)
    assert c168_green[:, :, 1].mean() > 0.98 and c168_green[:, :, 0].mean() < 0.02, (
        f"#168 Shared atlas kept stale Red pixels after reload() + view_layer.update(): {c168_green[4, 4]}"
    )

    # Overwrite again with Yellow and test direct sync_id_map_bindings(force=False) without view_layer.update()
    udim_atlas.write_png_u8_rgb(fp168_a, np.tile(np.array([1.0, 1.0, 0.0, 1.0], dtype=np.float32), (8, 8, 1)))
    im168_a.reload()
    assert id_masks.sync_id_map_bindings(force=False) > 0, "#168 sync_id_map_bindings(force=False) missed reloaded image!"
    c168_yellow = _bake_socket_to_array(p168_a, mat168, n168, "ID Color", size=8)
    assert c168_yellow[:, :, 0].mean() > 0.98 and c168_yellow[:, :, 1].mean() > 0.98

    # Also verify reloaded disk Short AO image invalidates the AO atlas automatically
    fp168_ao_a = tmp_dir / "reload168_ao_a.png"
    fp168_ao_b = tmp_dir / "reload168_ao_b.png"
    udim_atlas.write_png_u16_gray(fp168_ao_a, np.tile(np.array([0.20, 0.20, 0.20, 1.0], dtype=np.float32), (8, 8, 1)))
    udim_atlas.write_png_u16_gray(fp168_ao_b, np.tile(np.array([0.50, 0.50, 0.50, 1.0], dtype=np.float32), (8, 8, 1)))
    ao168_a = bpy.data.images.load(str(fp168_ao_a), check_existing=False)
    ao168_a.colorspace_settings.name = "Non-Color"
    ao168_b = bpy.data.images.load(str(fp168_ao_b), check_existing=False)
    ao168_b.colorspace_settings.name = "Non-Color"
    p168_a.bp_obj_props.short_ao_image = ao168_a
    p168_b.bp_obj_props.short_ao_image = ao168_b
    wd168 = wear_dirt.build_wear_dirt_mask(bpy.context, default_ao_image=None, ensure_curvature=False)
    assert abs(float(_bake_socket_to_array(p168_a, mat168, wd168, "Short AO", size=8)[4, 4, 0]) - 0.20) < 0.02
    udim_atlas.write_png_u16_gray(fp168_ao_a, np.tile(np.array([0.75, 0.75, 0.75, 1.0], dtype=np.float32), (8, 8, 1)))
    ao168_a.reload()
    assert wear_dirt.sync_wear_dirt_bindings(force=False) > 0, "#168 sync_wear_dirt_bindings(force=False) missed reloaded AO image!"
    assert abs(float(_bake_socket_to_array(p168_a, mat168, wd168, "Short AO", size=8)[4, 4, 0]) - 0.75) < 0.02

    # --- #169: Mesh with valid material in slot 0 and empty slot 1 on 1 face bakes all faces cleanly ---
    _reset_scene()
    bpy.ops.mesh.primitive_cube_add(size=2.0)
    cube169 = bpy.context.active_object
    mat169 = bpy.data.materials.new("ValidMat169")
    ensure_material_node_tree(mat169)
    cube169.data.materials.append(mat169)
    cube169.data.materials.append(None)  # Slot 1 is empty!
    cube169.data.polygons[5].material_index = 1

    assert bpy.ops.bp.bake_short_ao() == {"FINISHED"}
    assert cube169.material_slots[1].material is None, "#169 Empty slot 1 was not restored to None!"
    assert "#bp_tmp_short_ao_mat" not in bpy.data.materials
    ao169 = cube169.bp_obj_props.short_ao_image
    assert ao169 is not None
    arr169, w169, h169 = udim_atlas.read_single_image_rgba(ao169)
    uv169 = cube169.data.uv_layers.active
    for p_idx, poly in enumerate(cube169.data.polygons):
        u_c = float(np.mean([uv169.data[li].uv.x for li in poly.loop_indices]))
        v_c = float(np.mean([uv169.data[li].uv.y for li in poly.loop_indices]))
        px_val = float(arr169[min(h169 - 1, int(v_c * h169)), min(w169 - 1, int(u_c * w169)), 0])
        assert px_val > 0.90, f"#169 Face {p_idx} (slot {poly.material_index}) baked black ({px_val})!"

    # --- #170: Atlas write failure preserves existing atlas image, shader connections, and object bindings ---
    _reset_scene()
    bpy.ops.mesh.primitive_plane_add(size=2.0, location=(0.0, 0.0, 0.0))
    p170_a = bpy.context.active_object
    bpy.ops.mesh.primitive_plane_add(size=2.0, location=(4.0, 0.0, 0.0))
    p170_b = bpy.context.active_object
    mat170 = bpy.data.materials.new("Mat170")
    ensure_material_node_tree(mat170)
    p170_a.data.materials.append(mat170)
    p170_b.data.materials.append(mat170)

    im170_a = _make_split_png(tmp_dir / "id170_a.png", (1.0, 0.0, 0.0), (1.0, 0.0, 0.0), w=8, h=8)
    im170_b = _make_split_png(tmp_dir / "id170_b.png", (0.0, 1.0, 0.0), (0.0, 1.0, 0.0), w=8, h=8)
    p170_a.bp_obj_props.id_map_image = im170_a
    p170_b.bp_obj_props.id_map_image = im170_b

    bpy.context.view_layer.objects.active = p170_a
    id_n170 = id_masks.build_or_update_id_mask(
        bpy.context,
        [(1.0, 0.0, 0.0, 1.0), (0.0, 1.0, 0.0, 1.0)],
        default_image=None,
    )
    id_ng170 = id_n170.node_tree
    old_id_atlas = id_masks._find_role_node(id_ng170, "ROUTER_ATLAS_TEX").image
    assert old_id_atlas is not None and old_id_atlas.get("bp_is_id_router_atlas")

    orig_write_png = udim_atlas._write_png_bytes

    def _fail_write_png(*_args, **_kwargs):
        raise OSError("Simulated disk full during atlas write (#170)")

    udim_atlas._write_png_bytes = _fail_write_png
    try:
        res_sync = bpy.ops.bp.sync_id_masks()
    finally:
        udim_atlas._write_png_bytes = orig_write_png

    assert res_sync == {"CANCELLED"}, f"#170 Expected CANCELLED on OSError, got {res_sync}"
    assert old_id_atlas.name in bpy.data.images, "#170 Old ID atlas image was deleted on failed rebuild!"
    atlas_tex_node = id_masks._find_role_node(id_ng170, "ROUTER_ATLAS_TEX")
    assert atlas_tex_node is not None and atlas_tex_node.image == old_id_atlas
    assert id_masks._find_role_node(id_ng170, "COLOR_HUB").inputs[0].is_linked
    assert id_masks._find_role_node(id_ng170, "VALID_HUB").inputs[0].is_linked
    assert len([im for im in bpy.data.images if im.get("bp_is_id_router_atlas")]) == 1
    assert _bake_socket_to_array(p170_a, mat170, id_n170, "Mask 1", size=8)[:, :, 0].min() > 0.98
    assert _bake_socket_to_array(p170_b, mat170, id_n170, "Mask 2", size=8)[:, :, 0].min() > 0.98

    # Part B: 2-object Bake Short AO atlas rebuild failure must roll back object AO assignments & preserve old atlas
    for o in bpy.context.selected_objects:
        o.select_set(False)
    p170_a.select_set(True)
    p170_b.select_set(True)
    bpy.context.view_layer.objects.active = p170_a
    assert bpy.ops.bp.bake_short_ao() == {"FINISHED"}
    old_ao_a = p170_a.bp_obj_props.short_ao_image
    old_ao_b = p170_b.bp_obj_props.short_ao_image
    assert old_ao_a is not None and old_ao_b is not None
    old_ao_a.pixels.foreach_set(np.tile(np.array([0.22, 0.22, 0.22, 1.0], dtype=np.float32), len(old_ao_a.pixels) // 4))
    old_ao_a.pack()
    old_ao_b.pixels.foreach_set(np.tile(np.array([0.77, 0.77, 0.77, 1.0], dtype=np.float32), len(old_ao_b.pixels) // 4))
    old_ao_b.pack()

    wd_n170 = wear_dirt.build_wear_dirt_mask(bpy.context, default_ao_image=None, ensure_curvature=False)
    assert bpy.ops.bp.sync_wear_dirt_masks() == {"FINISHED"}
    wd_ng170 = wd_n170.node_tree
    old_ao_atlas = wear_dirt._find_role_node(wd_ng170, "ROUTER_ATLAS_TEX").image
    assert old_ao_atlas is not None and old_ao_atlas.get("bp_is_ao_router_atlas")
    imgs_before_ao_fail = set(bpy.data.images)

    p170_a.select_set(True)
    p170_b.select_set(True)
    bpy.context.view_layer.objects.active = p170_a
    udim_atlas._write_png_bytes = _fail_write_png
    try:
        res_ao_bake = bpy.ops.bp.bake_short_ao()
    finally:
        udim_atlas._write_png_bytes = orig_write_png

    assert res_ao_bake == {"CANCELLED"}, f"#170 Expected CANCELLED on AO atlas OSError, got {res_ao_bake}"
    assert old_ao_atlas.name in bpy.data.images, "#170 Old AO atlas was deleted on failed re-bake!"
    ao_atlas_tex = wear_dirt._find_role_node(wd_ng170, "ROUTER_ATLAS_TEX")
    assert ao_atlas_tex is not None and ao_atlas_tex.image == old_ao_atlas
    assert wear_dirt._find_role_node(wd_ng170, "AO_HUB").inputs[0].is_linked
    assert p170_a.bp_obj_props.short_ao_image == old_ao_a, "#170 Obj A short_ao_image was not rolled back!"
    assert p170_b.bp_obj_props.short_ao_image == old_ao_b, "#170 Obj B short_ao_image was not rolled back!"
    assert set(bpy.data.images) == imgs_before_ao_fail, "#170 Leaked temp AO or staged atlas images on failure!"
    got_ao_a = float(_bake_socket_to_array(p170_a, mat170, wd_n170, "Short AO", size=8)[4, 4, 0])
    got_ao_b = float(_bake_socket_to_array(p170_b, mat170, wd_n170, "Short AO", size=8)[4, 4, 0])
    assert abs(got_ao_a - 0.22) < 0.02 and abs(got_ao_b - 0.77) < 0.02, (
        f"#170 AO values corrupted after failed re-bake: a={got_ao_a}, b={got_ao_b}"
    )

    print("[PASS] Round 2 regressions #165-#170 verified!")


def _test_regressions_170_173_round3(tmp_dir: Path) -> None:
    from blend_painter_3d.core import id_masks, udim_atlas, wear_dirt
    from blend_painter_3d.core.context_utils import ensure_material_node_tree

    # --- #170 (Round 3): Load ID (OBJECT & NODE_DEFAULT) rolls back assignment & returns CANCELLED on atlas OSError ---
    _reset_scene()
    bpy.ops.mesh.primitive_plane_add(size=2.0, location=(0.0, 0.0, 0.0))
    p170_a = bpy.context.active_object
    bpy.ops.mesh.primitive_plane_add(size=2.0, location=(4.0, 0.0, 0.0))
    p170_b = bpy.context.active_object
    bpy.ops.mesh.primitive_plane_add(size=2.0, location=(8.0, 0.0, 0.0))
    p170_c = bpy.context.active_object  # Unassigned object -> uses NODE_DEFAULT

    mat170 = bpy.data.materials.new("Mat170_R3")
    nt170 = ensure_material_node_tree(mat170)
    for o in (p170_a, p170_b, p170_c):
        o.data.materials.append(mat170)

    im_red = _make_split_png(tmp_dir / "r3_170_red.png", (1.0, 0.0, 0.0), (1.0, 0.0, 0.0), w=8, h=8)
    im_blue = _make_split_png(tmp_dir / "r3_170_blue.png", (0.0, 0.0, 1.0), (0.0, 0.0, 1.0), w=8, h=8)
    im_yellow = _make_split_png(tmp_dir / "r3_170_yellow.png", (1.0, 1.0, 0.0), (1.0, 1.0, 0.0), w=8, h=8)
    fp_green = tmp_dir / "r3_170_green.png"
    udim_atlas.write_png_u8_rgb(fp_green, np.tile(np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float32), (8, 8, 1)))

    p170_a.bp_obj_props.id_map_image = im_red
    p170_b.bp_obj_props.id_map_image = im_blue
    bpy.context.view_layer.objects.active = p170_a
    id_n170 = id_masks.build_or_update_id_mask(
        bpy.context,
        [(1.0, 0.0, 0.0, 1.0), (0.0, 1.0, 0.0, 1.0)],
        default_image=im_yellow,
    )
    nt170.nodes.active = id_n170

    orig_write_png = udim_atlas._write_png_bytes

    def _fail_write_png(*_args, **_kwargs):
        raise OSError("Simulated disk full during Load ID (#170)")

    udim_atlas._write_png_bytes = _fail_write_png
    try:
        res_load_obj = bpy.ops.bp.load_id_map_image(filepath=str(fp_green), target="OBJECT")
        res_load_def = bpy.ops.bp.load_id_map_image(filepath=str(fp_green), target="NODE_DEFAULT")
    finally:
        udim_atlas._write_png_bytes = orig_write_png

    assert res_load_obj == {"CANCELLED"}, f"#170 Load ID (OBJECT) returned {res_load_obj} on OSError!"
    assert p170_a.bp_obj_props.id_map_image == im_red, (
        f"#170 Load ID (OBJECT) mutated p170_a.id_map_image to {p170_a.bp_obj_props.id_map_image}!"
    )
    assert res_load_def == {"CANCELLED"}, f"#170 Load ID (NODE_DEFAULT) returned {res_load_def} on OSError!"
    assert id_masks.get_id_mask_default_image(id_n170) == im_yellow, (
        f"#170 Load ID (NODE_DEFAULT) mutated default image to {id_masks.get_id_mask_default_image(id_n170)}!"
    )
    c_a_170 = _bake_socket_to_array(p170_a, mat170, id_n170, "ID Color", size=8)
    c_c_170 = _bake_socket_to_array(p170_c, mat170, id_n170, "ID Color", size=8)
    assert c_a_170[:, :, 0].mean() > 0.98 and c_a_170[:, :, 1].mean() < 0.02, "#170 Obj A output changed!"
    assert c_c_170[:, :, 0].mean() > 0.98 and c_c_170[:, :, 1].mean() > 0.98 and c_c_170[:, :, 2].mean() < 0.02, (
        f"#170 Unassigned Obj C default output changed after failed NODE_DEFAULT load: {c_c_170[4, 4]}"
    )

    # --- #171: Colorspace parity before & after switching to shared UDIM atlas (Display P3 ID & sRGB Gray AO) ---
    _reset_scene()
    bpy.ops.mesh.primitive_plane_add(size=2.0, location=(0.0, 0.0, 0.0))
    p171_a = bpy.context.active_object
    bpy.ops.mesh.primitive_plane_add(size=2.0, location=(4.0, 0.0, 0.0))
    p171_b = bpy.context.active_object
    bpy.ops.mesh.primitive_plane_add(size=2.0, location=(8.0, 0.0, 0.0))
    p171_c = bpy.context.active_object
    mat171 = bpy.data.materials.new("Mat171")
    ensure_material_node_tree(mat171)
    for o in (p171_a, p171_b, p171_c):
        o.data.materials.append(mat171)

    fp_p3 = tmp_dir / "id171_p3.png"
    udim_atlas.write_png_u8_rgb(
        fp_p3,
        np.tile(np.array([191.0 / 255.0, 77.0 / 255.0, 51.0 / 255.0, 1.0], dtype=np.float32), (8, 8, 1)),
    )
    im_p3 = bpy.data.images.load(str(fp_p3), check_existing=False)
    im_p3.colorspace_settings.name = "Display P3"

    fp_ao_srgb = tmp_dir / "ao171_srgb.png"
    udim_atlas.write_png_u8_rgb(
        fp_ao_srgb,
        np.tile(np.array([64.0 / 255.0, 64.0 / 255.0, 64.0 / 255.0, 1.0], dtype=np.float32), (8, 8, 1)),
    )
    im_ao_srgb = bpy.data.images.load(str(fp_ao_srgb), check_existing=False)
    im_ao_srgb.colorspace_settings.name = "sRGB"

    p171_a.bp_obj_props.id_map_image = im_p3
    p171_a.bp_obj_props.short_ao_image = im_ao_srgb
    bpy.context.view_layer.objects.active = p171_a
    p3_col = id_masks.sample_id_image_at_uv(im_p3, (0.5, 0.5))
    assert p3_col is not None
    id_n171 = id_masks.build_or_update_id_mask(bpy.context, [p3_col], default_image=None)
    wd_n171 = wear_dirt.build_wear_dirt_mask(bpy.context, default_ao_image=None, ensure_curvature=False)

    # Bake A before atlas is active (single override -> direct sampling)
    id_pre_171 = _bake_socket_to_array(p171_a, mat171, id_n171, "ID Color", size=8)[4, 4, :3]
    ao_pre_171 = float(_bake_socket_to_array(p171_a, mat171, wd_n171, "Short AO", size=8)[4, 4, 0])
    dirt_pre_171 = _bake_socket_to_array(p171_a, mat171, wd_n171, "Dirt Mask", size=8)
    assert np.allclose(id_pre_171, (0.6216, 0.0555, 0.0203), atol=0.008), f"#171 Pre-atlas P3 mismatch: {id_pre_171}"
    assert abs(ao_pre_171 - 0.0513) < 0.005, f"#171 Pre-atlas sRGB AO mismatch: {ao_pre_171}"

    # Activate shared UDIM atlas by adding images to B
    im_b_id = _make_split_png(tmp_dir / "id171_b.png", (0.0, 0.0, 1.0), (0.0, 0.0, 1.0), w=8, h=8)
    im_b_ao = _make_split_png(tmp_dir / "ao171_b.png", (0.8, 0.8, 0.8), (0.8, 0.8, 0.8), w=8, h=8)
    p171_b.bp_obj_props.id_map_image = im_b_id
    p171_b.bp_obj_props.short_ao_image = im_b_ao
    id_masks.sync_id_map_bindings(force=False)
    wear_dirt.sync_wear_dirt_bindings(force=False)
    assert id_masks._find_role_node(id_n171.node_tree, "ROUTER_ATLAS_TEX") is not None
    assert wear_dirt._find_role_node(wd_n171.node_tree, "ROUTER_ATLAS_TEX") is not None

    id_post_171 = _bake_socket_to_array(p171_a, mat171, id_n171, "ID Color", size=8)[4, 4, :3]
    ao_post_171 = float(_bake_socket_to_array(p171_a, mat171, wd_n171, "Short AO", size=8)[4, 4, 0])
    dirt_post_171 = _bake_socket_to_array(p171_a, mat171, wd_n171, "Dirt Mask", size=8)
    assert np.allclose(id_pre_171, id_post_171, atol=0.005), (
        f"#171 Display P3 ID Color drifted when atlas activated: pre={id_pre_171}, post={id_post_171}"
    )
    assert abs(ao_pre_171 - ao_post_171) < 0.004, (
        f"#171 sRGB Short AO drifted when atlas activated: pre={ao_pre_171}, post={ao_post_171}"
    )
    assert np.allclose(dirt_pre_171, dirt_post_171, atol=0.005), "#171 Dirt Mask strength changed on atlas switch!"

    # Also verify unsupported non-linear OCIO colorspace (e.g. AgX Log) routes to direct sampling without drift
    im_agx = bpy.data.images.load(str(fp_p3), check_existing=False)
    im_agx.colorspace_settings.name = "AgX Log"
    assert udim_atlas.can_convert_image_colorspace(im_agx) is False
    p171_c.bp_obj_props.id_map_image = im_agx
    id_masks.sync_id_map_bindings(force=False)
    agx_with_atlas = _bake_socket_to_array(p171_c, mat171, id_n171, "ID Color", size=8)[4, 4, :3]
    p171_a.bp_obj_props.id_map_image = None
    p171_b.bp_obj_props.id_map_image = None
    id_masks.sync_id_map_bindings(force=False)
    agx_direct_only = _bake_socket_to_array(p171_c, mat171, id_n171, "ID Color", size=8)[4, 4, :3]
    assert np.allclose(agx_with_atlas, agx_direct_only, atol=0.002), (
        f"#171 Unsupported colorspace drifted: {agx_with_atlas} vs {agx_direct_only}"
    )

    # --- #172: <UVTILE> UDIM image (ID.u1_v1.png / ID.u2_v1.png) supports 3D picking on tile 1002 & shared atlas ---
    _reset_scene()
    uvtile_dir = tmp_dir / "uvtile172"
    uvtile_dir.mkdir(parents=True, exist_ok=True)
    fp_u1 = uvtile_dir / "ID.u1_v1.png"
    fp_u2 = uvtile_dir / "ID.u2_v1.png"
    udim_atlas.write_png_u8_rgb(fp_u1, np.tile(np.array([1.0, 0.0, 0.0, 1.0], dtype=np.float32), (8, 8, 1)))
    udim_atlas.write_png_u8_rgb(fp_u2, np.tile(np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float32), (8, 8, 1)))
    im_uvtile = bpy.data.images.load(str(fp_u1), check_existing=False)
    im_uvtile.name = "ID_UVTILE_172"
    im_uvtile.source = "TILED"
    im_uvtile.filepath_raw = str(uvtile_dir / "ID.<UVTILE>.png")
    if 1002 not in {int(t.number) for t in im_uvtile.tiles}:
        im_uvtile.tiles.new(tile_number=1002)
    im_uvtile.colorspace_settings.name = "sRGB"
    im_uvtile.reload()

    bpy.ops.mesh.primitive_plane_add(size=2.0, location=(0.0, 0.0, 0.0))
    p172_a = bpy.context.active_object
    for lp in p172_a.data.loops:
        p172_a.data.uv_layers.active.data[lp.index].uv.x += 1.0  # Shift to tile 1002 [1.0, 2.0]
    bpy.ops.mesh.primitive_plane_add(size=2.0, location=(4.0, 0.0, 0.0))
    p172_b = bpy.context.active_object

    mat172 = bpy.data.materials.new("Mat172")
    ensure_material_node_tree(mat172)
    p172_a.data.materials.append(mat172)
    p172_b.data.materials.append(mat172)
    p172_a.bp_obj_props.id_map_image = im_uvtile

    bpy.context.view_layer.objects.active = p172_a
    n172 = id_masks.build_or_update_id_mask(bpy.context, [(1.0, 0.0, 0.0, 1.0)], default_image=None)
    assert bpy.ops.bp.pick_id_color_3d(uv=(1.5, 0.5), update_existing=True) == {"FINISHED"}, (
        "#172 Pick ID Color (3D) failed on <UVTILE> tile 1002!"
    )
    assert len(id_masks.list_id_mask_color_slots(n172)) == 2

    p172_b.bp_obj_props.id_map_image = _make_split_png(uvtile_dir / "other172.png", (0.0, 0.0, 1.0), (0.0, 0.0, 1.0), 8, 8)
    id_masks.sync_id_map_bindings(force=False)
    assert id_masks._find_role_node(n172.node_tree, "ROUTER_ATLAS_TEX") is not None, (
        "#172 <UVTILE> UDIM image fell back to direct branches instead of building shared atlas!"
    )
    assert len([n for n in n172.node_tree.nodes if n.type == "TEX_IMAGE"]) == 2
    r172_eevee = _eevee_render_plane_socket(tmp_dir, p172_a, mat172, n172, "Mask 2", 8, "172_t2_e", "BLENDER_EEVEE")
    assert r172_eevee[2:6, 2:6, 0].mean() > 0.95, f"#172 <UVTILE> tile 1002 not Green in atlas: {r172_eevee[4, 4]}"

    # --- #173: Unrelated 32x32 image update in depsgraph does not re-read pixels of 8x 1024x1024 ID/AO images ---
    _reset_scene()
    id_masks._reset_sync_caches()
    wear_dirt._reset_wd_sync_caches()
    mat173 = bpy.data.materials.new("SharedMat173")
    ensure_material_node_tree(mat173)
    objs173: list[bpy.types.Object] = []
    fp173_id0 = tmp_dir / "id173_0.png"
    udim_atlas.write_png_u8_rgb(fp173_id0, np.tile(np.array([1.0, 0.0, 0.0, 1.0], dtype=np.float32), (8, 8, 1)))

    for i in range(8):
        bpy.ops.mesh.primitive_plane_add(size=2.0, location=(i * 3.0, 0.0, 0.0))
        o = bpy.context.active_object
        o.data.materials.append(mat173)
        if i == 0:
            id_im = bpy.data.images.load(str(fp173_id0), check_existing=False)
        else:
            id_im = bpy.data.images.new(f"ID1024_173_{i}", 1024, 1024, alpha=False)
            id_im.pack()
        ao_im = bpy.data.images.new(f"AO1024_173_{i}", 1024, 1024, alpha=False, float_buffer=True, is_data=True)
        ao_im.colorspace_settings.name = "Non-Color"
        ao_im.pack()
        o.bp_obj_props.id_map_image = id_im
        o.bp_obj_props.short_ao_image = ao_im
        objs173.append(o)

    bpy.context.view_layer.objects.active = objs173[0]
    n173_id = id_masks.build_or_update_id_mask(
        bpy.context,
        [(1.0, 0.0, 0.0, 1.0), (0.0, 1.0, 0.0, 1.0)],
        default_image=None,
    )
    wear_dirt.build_wear_dirt_mask(bpy.context, default_ao_image=None, ensure_curvature=False)
    bpy.context.view_layer.update()

    # Unrelated material with a 32x32 texture
    mat173_other = bpy.data.materials.new("OtherMat173")
    nt173_other = ensure_material_node_tree(mat173_other)
    tex173_other = nt173_other.nodes.new("ShaderNodeTexImage")
    im173_other = bpy.data.images.new("Other32_173", 32, 32, alpha=False)
    tex173_other.image = im173_other
    bpy.ops.mesh.primitive_plane_add(size=2.0, location=(0.0, 5.0, 0.0))
    o173_other = bpy.context.active_object
    o173_other.data.materials.append(mat173_other)
    bpy.context.view_layer.update()

    orig_read_single = udim_atlas.read_single_image_rgba
    pixel_reads_173: list[str] = []

    def _spy_read_single(img):
        pixel_reads_173.append(img.name)
        return orig_read_single(img)

    udim_atlas.read_single_image_rgba = _spy_read_single
    id_masks._read_single_image_rgba = _spy_read_single
    try:
        times_173 = []
        for _ in range(4):
            im173_other.update_tag()
            t0 = time.perf_counter()
            bpy.context.view_layer.update()
            times_173.append((time.perf_counter() - t0) * 1000.0)
    finally:
        udim_atlas.read_single_image_rgba = orig_read_single
        id_masks._read_single_image_rgba = orig_read_single

    med_173 = statistics.median(times_173)
    assert len(pixel_reads_173) == 0, f"#173 Unrelated image update re-read pixels of: {pixel_reads_173}"
    assert med_173 < 20.0, f"#173 Unrelated image update took {med_173:.2f} ms (expected < 20 ms)"

    # Verify that reloading an actual assigned image on disk STILL updates the atlas automatically
    udim_atlas.write_png_u8_rgb(fp173_id0, np.tile(np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float32), (8, 8, 1)))
    objs173[0].bp_obj_props.id_map_image.reload()
    bpy.context.view_layer.update()
    assert _bake_socket_to_array(objs173[0], mat173, n173_id, "Mask 2", size=8)[:, :, 0].min() > 0.98, (
        "#173 Assigned image reload was not detected after #173 optimization!"
    )

    print(f"[PASS] Round 3 regressions #170-#173 verified (unrelated img update={med_173:.3f} ms, 0 pixel reads)!")


def _test_regressions_173_176_round4(tmp_dir: Path) -> None:
    """Verify Round 4 review regressions #174, #175, #173 (dirty images), and #176."""
    from blend_painter_3d.core import id_masks, udim_atlas, wear_dirt
    from blend_painter_3d.core.context_utils import ensure_material_node_tree

    def _new_plane_mat(p_name: str, m_name: str) -> tuple[bpy.types.Object, bpy.types.Material]:
        bpy.ops.mesh.primitive_plane_add(size=2.0, location=(0.0, 0.0, 0.0))
        ob = bpy.context.active_object
        ob.name = p_name
        mat = bpy.data.materials.new(m_name)
        ensure_material_node_tree(mat)
        ob.data.materials.append(mat)
        return ob, mat

    # --- #174: Corrupted/truncated ID PNG must be rejected and preserve existing valid image & mask ---
    _reset_scene()
    id_masks._reset_sync_caches()
    fp174_valid = _make_split_png(tmp_dir / "valid174.png", (1.0, 0.0, 0.0), (1.0, 0.0, 0.0), 8, 8).filepath_raw
    fp174_def = _make_split_png(tmp_dir / "def174.png", (0.0, 1.0, 0.0), (0.0, 1.0, 0.0), 8, 8).filepath_raw
    im174_valid = bpy.data.images.load(fp174_valid, check_existing=True)
    im174_def = bpy.data.images.load(fp174_def, check_existing=True)

    p174, mat174 = _new_plane_mat("Plane174", "Mat174")
    p174.bp_obj_props.id_map_image = im174_valid
    bpy.context.view_layer.objects.active = p174
    n174 = id_masks.build_or_update_id_mask(bpy.context, [(1.0, 0.0, 0.0, 1.0)], default_image=im174_def)
    assert _bake_socket_to_array(p174, mat174, n174, "Mask", size=8)[:, :, 0].min() > 0.98

    corrupt174_fp = tmp_dir / "corrupt174.png"
    corrupt174_fp.write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00")

    res174_obj = bpy.ops.bp.load_id_map_image(filepath=str(corrupt174_fp), target="OBJECT")
    assert res174_obj == {"CANCELLED"}, f"#174 Corrupted PNG load (OBJECT) should be CANCELLED, got {res174_obj}"
    assert p174.bp_obj_props.id_map_image == im174_valid, "#174 Corrupted PNG overwrote valid object ID image!"
    assert not any(im.filepath_raw == str(corrupt174_fp) for im in bpy.data.images), (
        "#174 Corrupted 0x0 image datablock was not cleaned up from bpy.data.images!"
    )

    mat174.node_tree.nodes.active = n174
    res174_def = bpy.ops.bp.load_id_map_image(filepath=str(corrupt174_fp), target="NODE_DEFAULT")
    assert res174_def == {"CANCELLED"}, f"#174 Corrupted PNG load (NODE_DEFAULT) should be CANCELLED, got {res174_def}"
    assert id_masks.get_id_mask_default_image(n174) == im174_def, (
        "#174 Corrupted PNG overwrote valid node default ID image!"
    )
    assert _bake_socket_to_array(p174, mat174, n174, "Mask", size=8)[:, :, 0].min() > 0.98, (
        "#174 Valid mask output was lost after rejected corrupted PNG load!"
    )

    # --- #175: Display P3 wide-gamut negative linear RGB & AgX Base sRGB OCIO colorspace picking ---
    _reset_scene()
    id_masks._reset_sync_caches()
    fp175_p3 = tmp_dir / "p3_red175.png"
    udim_atlas.write_png_u8_rgb(fp175_p3, np.tile(np.array([1.0, 0.0, 0.0, 1.0], dtype=np.float32), (8, 8, 1)))
    im175_p3 = bpy.data.images.load(str(fp175_p3), check_existing=False)
    im175_p3.colorspace_settings.name = "Display P3"

    p175_a, mat175 = _new_plane_mat("Plane175A", "Mat175P3")
    bpy.ops.mesh.primitive_plane_add(size=2.0, location=(3.0, 0.0, 0.0))
    p175_b = bpy.context.active_object
    p175_b.data.materials.append(mat175)
    p175_a.bp_obj_props.id_map_image = im175_p3
    bpy.context.view_layer.objects.active = p175_a

    assert bpy.ops.bp.pick_id_color_3d(uv=(0.5, 0.5), update_existing=False) == {"FINISHED"}, (
        "#175 Pick ID Color failed on Display P3 image!"
    )
    n175_p3 = mat175.node_tree.nodes.active
    c1_p3 = tuple(float(v) for v in n175_p3.inputs["Color 1"].default_value)
    assert c1_p3[0] > 1.20 and c1_p3[1] < -0.03 and c1_p3[2] < -0.015, (
        f"#175 Display P3 negative linear RGB components were clamped on Color 1 socket: {c1_p3}"
    )
    assert _bake_socket_to_array(p175_a, mat175, n175_p3, "Mask", size=8)[:, :, 0].min() > 0.98, (
        "#175 Display P3 pure red mask evaluated to 0.0 (single object)!"
    )

    # Activate shared UDIM atlas with a second object and verify Display P3 pure red still matches in Cycles & EEVEE
    p175_b.bp_obj_props.id_map_image = _make_split_png(tmp_dir / "other175.png", (0.0, 1.0, 0.0), (0.0, 1.0, 0.0), 8, 8)
    id_masks.sync_id_map_bindings(force=False)
    assert _bake_socket_to_array(p175_a, mat175, n175_p3, "Mask 1", size=8)[:, :, 0].min() > 0.98, (
        "#175 Display P3 pure red mask evaluated to 0.0 in shared EXR atlas (Cycles)!"
    )
    r175_p3_eevee = _eevee_render_plane_socket(tmp_dir, p175_a, mat175, n175_p3, "Mask 1", 8, "175_p3_e", "BLENDER_EEVEE")
    assert r175_p3_eevee[2:6, 2:6, 0].mean() > 0.95, (
        f"#175 Display P3 pure red mask failed in EEVEE shared atlas: {r175_p3_eevee[4, 4]}"
    )

    # Part B: AgX Base sRGB (77/255, 128/255, 153/255)
    fp175_agx = tmp_dir / "agx175.png"
    agx_rgb = np.array([77.0 / 255.0, 128.0 / 255.0, 153.0 / 255.0, 1.0], dtype=np.float32)
    udim_atlas.write_png_u8_rgb(fp175_agx, np.tile(agx_rgb, (8, 8, 1)))
    im175_agx = bpy.data.images.load(str(fp175_agx), check_existing=False)
    im175_agx.colorspace_settings.name = "AgX Base sRGB"

    p175_agx, mat175_agx = _new_plane_mat("Plane175AgX", "Mat175AgX")
    p175_agx.bp_obj_props.id_map_image = im175_agx
    bpy.context.view_layer.objects.active = p175_agx

    assert bpy.ops.bp.pick_id_color_3d(uv=(0.5, 0.5), update_existing=False) == {"FINISHED"}, (
        "#175 Pick ID Color failed on AgX Base sRGB image!"
    )
    n175_agx = mat175_agx.node_tree.nodes.active
    c1_agx = tuple(float(v) for v in n175_agx.inputs["Color 1"].default_value)
    assert abs(c1_agx[0] - 0.070) < 0.01 and abs(c1_agx[1] - 0.211) < 0.01 and abs(c1_agx[2] - 0.338) < 0.01, (
        f"#175 AgX Base sRGB picked color was not converted to scene_linear: got {c1_agx}"
    )
    assert _bake_socket_to_array(p175_agx, mat175_agx, n175_agx, "Mask", size=8)[:, :, 0].min() > 0.98, (
        "#175 AgX Base sRGB mask evaluated to 0.0 in Cycles!"
    )
    r175_agx_eevee = _eevee_render_plane_socket(tmp_dir, p175_agx, mat175_agx, n175_agx, "Mask", 8, "175_agx_e", "BLENDER_EEVEE")
    assert r175_agx_eevee[2:6, 2:6, 0].mean() > 0.95, (
        f"#175 AgX Base sRGB mask evaluated to 0.0 in EEVEE: {r175_agx_eevee[4, 4]}"
    )

    # Part C: Unconvertible input returns CANCELLED cleanly
    orig_ocio = udim_atlas._convert_rgba_via_blender_ocio
    udim_atlas._convert_rgba_via_blender_ocio = lambda rgba, cs: None
    try:
        assert id_masks.extract_id_palette(im175_agx) == []
        assert bpy.ops.bp.pick_id_color_3d(uv=(0.5, 0.5), update_existing=True) == {"CANCELLED"}
    finally:
        udim_atlas._convert_rgba_via_blender_ocio = orig_ocio

    # --- #173 (Dirty images): 16x 1024x1024 unsaved dirty images (is_dirty=True) must not re-read pixels on unrelated 32x32 update ---
    _reset_scene()
    id_masks._reset_sync_caches()
    wear_dirt._reset_wd_sync_caches()
    mat173_d = bpy.data.materials.new("SharedMat173Dirty")
    ensure_material_node_tree(mat173_d)
    objs173_d: list[bpy.types.Object] = []
    dirty_imgs_173: list[bpy.types.Image] = []

    red_row_1024 = np.tile(np.array([1.0, 0.0, 0.0, 1.0], dtype=np.float32), 1024 * 1024)
    ao_row_1024 = np.tile(np.array([0.8, 0.8, 0.8, 1.0], dtype=np.float32), 1024 * 1024)

    for i in range(8):
        bpy.ops.mesh.primitive_plane_add(size=2.0, location=(i * 3.0, 0.0, 0.0))
        o = bpy.context.active_object
        o.data.materials.append(mat173_d)
        id_im = bpy.data.images.new(f"DirtyID1024_{i}", 1024, 1024, alpha=False)
        id_im.pixels.foreach_set(red_row_1024)
        ao_im = bpy.data.images.new(f"DirtyAO1024_{i}", 1024, 1024, alpha=False, float_buffer=True, is_data=True)
        ao_im.colorspace_settings.name = "Non-Color"
        ao_im.pixels.foreach_set(ao_row_1024)
        assert id_im.is_dirty and ao_im.is_dirty, "#173 Test setup expected is_dirty=True on unsaved 1024x1024 images!"
        o.bp_obj_props.id_map_image = id_im
        o.bp_obj_props.short_ao_image = ao_im
        objs173_d.append(o)
        dirty_imgs_173.extend([id_im, ao_im])

    bpy.context.view_layer.objects.active = objs173_d[0]
    n173_d_id = id_masks.build_or_update_id_mask(
        bpy.context,
        [(1.0, 0.0, 0.0, 1.0), (0.0, 1.0, 0.0, 1.0)],
        default_image=None,
    )
    wear_dirt.build_wear_dirt_mask(bpy.context, default_ao_image=None, ensure_curvature=False)
    bpy.context.view_layer.update()
    assert all(im.is_dirty for im in dirty_imgs_173), "#173 Images should remain is_dirty=True!"

    mat173_d_other = bpy.data.materials.new("OtherMat173Dirty")
    nt173_d_other = ensure_material_node_tree(mat173_d_other)
    tex173_d_other = nt173_d_other.nodes.new("ShaderNodeTexImage")
    im173_d_other = bpy.data.images.new("Other32_173Dirty", 32, 32, alpha=False)
    tex173_d_other.image = im173_d_other
    bpy.ops.mesh.primitive_plane_add(size=2.0, location=(0.0, 5.0, 0.0))
    o173_d_other = bpy.context.active_object
    o173_d_other.data.materials.append(mat173_d_other)
    bpy.context.view_layer.update()

    orig_read_single_d = udim_atlas.read_single_image_rgba
    pixel_reads_173_d: list[str] = []

    def _spy_read_single_d(img):
        pixel_reads_173_d.append(img.name)
        return orig_read_single_d(img)

    udim_atlas.read_single_image_rgba = _spy_read_single_d
    id_masks._read_single_image_rgba = _spy_read_single_d
    try:
        times_173_d = []
        for _ in range(4):
            im173_d_other.update_tag()
            t0 = time.perf_counter()
            bpy.context.view_layer.update()
            times_173_d.append((time.perf_counter() - t0) * 1000.0)
    finally:
        udim_atlas.read_single_image_rgba = orig_read_single_d
        id_masks._read_single_image_rgba = orig_read_single_d

    med_173_d = statistics.median(times_173_d)
    assert len(pixel_reads_173_d) == 0, (
        f"#173 Unrelated image update re-read pixels of dirty images: {pixel_reads_173_d}"
    )
    assert med_173_d < 20.0, f"#173 Unrelated image update with dirty images took {med_173_d:.2f} ms (expected < 20 ms)"

    # Verify in-place edit on one of the already-dirty assigned ID images IS detected when that image updates
    green_row_1024 = np.tile(np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float32), 1024 * 1024)
    objs173_d[0].bp_obj_props.id_map_image.pixels.foreach_set(green_row_1024)
    objs173_d[0].bp_obj_props.id_map_image.update_tag()
    bpy.context.view_layer.update()
    assert _bake_socket_to_array(objs173_d[0], mat173_d, n173_d_id, "Mask 2", size=8)[:, :, 0].min() > 0.98, (
        "#173 In-place edit on dirty assigned ID image was not detected!"
    )

    # --- #176: Replacing 1 object's ID image must only regenerate that material's atlas, not other materials ---
    _reset_scene()
    id_masks._reset_sync_caches()
    mats176: list[bpy.types.Material] = []
    objs176: list[bpy.types.Object] = []
    nodes176: list[bpy.types.Node] = []

    for m_idx in range(3):
        mat_m = bpy.data.materials.new(f"Mat176_{m_idx}")
        ensure_material_node_tree(mat_m)
        mats176.append(mat_m)
        for o_idx in range(2):
            bpy.ops.mesh.primitive_plane_add(size=2.0, location=(m_idx * 6.0 + o_idx * 2.5, 0.0, 0.0))
            ob = bpy.context.active_object
            ob.name = f"Obj176_{m_idx}_{o_idx}"
            ob.data.materials.append(mat_m)
            c = (1.0, 0.0, 0.0) if o_idx == 0 else (0.0, 1.0, 0.0)
            ob.bp_obj_props.id_map_image = _make_split_png(
                tmp_dir / f"id176_{m_idx}_{o_idx}.png", c, c, 8, 8
            )
            objs176.append(ob)
        bpy.context.view_layer.objects.active = objs176[-1]
        n_m = id_masks.build_or_update_id_mask(
            bpy.context,
            [(1.0, 0.0, 0.0, 1.0), (0.0, 1.0, 0.0, 1.0)],
            default_image=None,
        )
        nodes176.append(n_m)

    bpy.context.view_layer.update()
    for m_idx, n_m in enumerate(nodes176):
        assert id_masks._find_role_node(n_m.node_tree, "ROUTER_ATLAS_TEX") is not None, (
            f"#176 Material {m_idx} did not build initial atlas!"
        )

    replacement_fp176 = tmp_dir / "id176_0_0_replacement.png"
    udim_atlas.write_png_u8_rgb(replacement_fp176, np.tile(np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float32), (8, 8, 1)))

    orig_build_atlas = udim_atlas.build_packed_udim_atlas
    atlas_builds_176: list[str] = []

    def _spy_build_atlas(*args, **kwargs):
        atlas_builds_176.append(str(kwargs.get("atlas_name", args[1] if len(args) > 1 else "")))
        return orig_build_atlas(*args, **kwargs)

    udim_atlas.build_packed_udim_atlas = _spy_build_atlas
    try:
        bpy.context.view_layer.objects.active = objs176[0]
        mats176[0].node_tree.nodes.active = nodes176[0]
        res176 = bpy.ops.bp.load_id_map_image(filepath=str(replacement_fp176), target="OBJECT")
        assert res176 == {"FINISHED"}
    finally:
        udim_atlas.build_packed_udim_atlas = orig_build_atlas

    assert len(atlas_builds_176) == 1, (
        f"#176 Replacing 1 object's ID image rebuilt {len(atlas_builds_176)} atlases instead of 1: {atlas_builds_176}"
    )
    assert _bake_socket_to_array(objs176[0], mats176[0], nodes176[0], "Mask 2", size=8)[:, :, 0].min() > 0.98

    print(
        f"[PASS] Round 4 regressions #173-#176 verified "
        f"(dirty img unrelated update={med_173_d:.3f} ms, 0 reads; single-mat atlas rebuilds={len(atlas_builds_176)})!"
    )


def _test_regressions_177_179_round5(tmp_dir: Path) -> None:
    """Verify Round 5 review regressions #177, #178, and #179."""
    from blend_painter_3d.core import id_masks, udim_atlas, wear_dirt
    from blend_painter_3d.core.context_utils import ensure_material_node_tree

    # --- #177: Load ID with seq.1001.png & seq.1002.png loads TILED UDIM sequence (tile 1002 is Green in EEVEE) ---
    _reset_scene()
    id_masks._reset_sync_caches()
    udim177_dir = tmp_dir / "udim177"
    udim177_dir.mkdir(parents=True, exist_ok=True)
    fp177_1001 = udim177_dir / "seq.1001.png"
    fp177_1002 = udim177_dir / "seq.1002.png"
    udim_atlas.write_png_u8_rgb(fp177_1001, np.tile(np.array([1.0, 0.0, 0.0, 1.0], dtype=np.float32), (8, 8, 1)))
    udim_atlas.write_png_u8_rgb(fp177_1002, np.tile(np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float32), (8, 8, 1)))

    seq_info = udim_atlas.should_load_as_udim(fp177_1001, use_udim_detecting=True)
    assert seq_info is not None and seq_info[1] == [1001, 1002], f"#177 Failed to detect UDIM tiles: {seq_info}"

    bpy.ops.mesh.primitive_plane_add(size=2.0, location=(0.0, 0.0, 0.0))
    p177 = bpy.context.active_object
    for lp in p177.data.loops:
        p177.data.uv_layers.active.data[lp.index].uv.x += 1.0  # Place mesh UVs on tile 1002
    mat177 = bpy.data.materials.new("Mat177")
    ensure_material_node_tree(mat177)
    p177.data.materials.append(mat177)
    bpy.context.view_layer.objects.active = p177

    assert bpy.ops.bp.load_id_map_image(filepath=str(fp177_1001), target="OBJECT") == {"FINISHED"}
    im177 = p177.bp_obj_props.id_map_image
    assert im177 is not None and im177.source == "TILED", (
        f"#177 Expected TILED UDIM image after Load ID on seq.1001.png, got source={getattr(im177, 'source', None)}"
    )
    assert sorted(int(t.number) for t in im177.tiles) == [1001, 1002], (
        f"#177 Expected tiles [1001, 1002], got {[int(t.number) for t in im177.tiles]}"
    )

    n177 = id_masks.build_or_update_id_mask(
        bpy.context,
        [(1.0, 0.0, 0.0, 1.0), (0.0, 1.0, 0.0, 1.0)],
        default_image=None,
    )
    eevee_id_177 = _eevee_render_plane_socket(tmp_dir, p177, mat177, n177, "ID Color", 8, "177_id_e", "BLENDER_EEVEE")
    assert eevee_id_177[2:6, 2:6, 1].mean() > 0.95 and eevee_id_177[2:6, 2:6, 0].mean() < 0.05, (
        f"#177 Tile 1002 rendered Red instead of Green in EEVEE: {eevee_id_177[4, 4]}"
    )

    # Also verify explicit single-file mode (use_udim_detecting=False) preserves single FILE loading
    assert bpy.ops.bp.load_id_map_image(
        filepath=str(fp177_1001),
        target="OBJECT",
        use_udim_detecting=False,
    ) == {"FINISHED"}
    im177_single = p177.bp_obj_props.id_map_image
    assert im177_single is not None and im177_single.source == "FILE", (
        f"#177 use_udim_detecting=False did not preserve single FILE loading: {getattr(im177_single, 'source', None)}"
    )

    # --- #178: 16x packed 2048x2048 BMP ID & AO images (192 MiB) do not scan PackedFile.data on unrelated update ---
    _reset_scene()
    id_masks._reset_sync_caches()
    wear_dirt._reset_wd_sync_caches()
    mat178 = bpy.data.materials.new("SharedMat178")
    ensure_material_node_tree(mat178)
    objs178: list[bpy.types.Object] = []
    bmp178_fp = tmp_dir / "packed178_2k.bmp"
    tmp_bmp = bpy.data.images.new("TmpBmp2K", 2048, 2048, alpha=False)
    tmp_bmp.filepath_raw = str(bmp178_fp)
    tmp_bmp.file_format = "BMP"
    tmp_bmp.save()
    bpy.data.images.remove(tmp_bmp, do_unlink=True)

    total_packed_bytes = 0
    for i in range(8):
        bpy.ops.mesh.primitive_plane_add(size=2.0, location=(i * 3.0, 0.0, 0.0))
        o = bpy.context.active_object
        o.data.materials.append(mat178)
        id_im = bpy.data.images.load(str(bmp178_fp), check_existing=False)
        id_im.name = f"PackedID2K_{i}"
        id_im.pack()
        ao_im = bpy.data.images.load(str(bmp178_fp), check_existing=False)
        ao_im.name = f"PackedAO2K_{i}"
        ao_im.colorspace_settings.name = "Non-Color"
        ao_im.pack()
        assert id_im.packed_file is not None and ao_im.packed_file is not None
        total_packed_bytes += int(id_im.packed_file.size) + int(ao_im.packed_file.size)
        o.bp_obj_props.id_map_image = id_im
        o.bp_obj_props.short_ao_image = ao_im
        objs178.append(o)

    assert total_packed_bytes >= 180 * 1024 * 1024, f"#178 Expected ~192 MiB packed data, got {total_packed_bytes}"
    bpy.context.view_layer.objects.active = objs178[0]
    id_masks.build_or_update_id_mask(bpy.context, [(1.0, 0.0, 0.0, 1.0)], default_image=None)
    wear_dirt.build_wear_dirt_mask(bpy.context, default_ao_image=None, ensure_curvature=False)
    bpy.context.view_layer.update()

    mat178_other = bpy.data.materials.new("OtherMat178")
    nt178_other = ensure_material_node_tree(mat178_other)
    tex178_other = nt178_other.nodes.new("ShaderNodeTexImage")
    im178_other = bpy.data.images.new("Other32_178", 32, 32, alpha=False)
    tex178_other.image = im178_other
    bpy.ops.mesh.primitive_plane_add(size=2.0, location=(0.0, 5.0, 0.0))
    o178_other = bpy.context.active_object
    o178_other.data.materials.append(mat178_other)
    bpy.context.view_layer.update()

    t0_178 = time.perf_counter()
    for _ in range(4):
        im178_other.update_tag()
        bpy.context.view_layer.update()
    total_ms_178 = (time.perf_counter() - t0_178) * 1000.0
    assert total_ms_178 < 40.0, (
        f"#178 4 unrelated image updates with 192 MiB packed images took {total_ms_178:.2f} ms (expected < 40 ms)"
    )

    # --- #179: ID picker reuses pixel buffer across consecutive samples & updates after reload or edit ---
    _reset_scene()
    id_masks._reset_sync_caches()
    fp179_1k = tmp_dir / "id179_1k.png"
    udim_atlas.write_png_u8_rgb(fp179_1k, np.tile(np.array([1.0, 0.0, 0.0, 1.0], dtype=np.float32), (64, 64, 1)))
    im179_1k = bpy.data.images.load(str(fp179_1k), check_existing=False)
    im179_1k.scale(1024, 1024)
    im179_1k.save()
    im179_1k.reload()

    fp179_4k = tmp_dir / "id179_4k.bmp"
    tmp4k = bpy.data.images.new("Tmp4K179", 4096, 4096, alpha=False, float_buffer=False)
    tmp4k.generated_color = (1.0, 0.0, 0.0, 1.0)
    tmp4k.filepath_raw = str(fp179_4k)
    tmp4k.file_format = "BMP"
    tmp4k.save()
    bpy.data.images.remove(tmp4k, do_unlink=True)
    im179_4k = bpy.data.images.load(str(fp179_4k), check_existing=False)

    times_179_1k: list[float] = []
    for _ in range(5):
        t0 = time.perf_counter()
        c1k = id_masks.sample_id_image_at_uv(im179_1k, (0.5, 0.5))
        times_179_1k.append((time.perf_counter() - t0) * 1000.0)
        assert c1k is not None and c1k[0] > 0.98 and c1k[1] < 0.02

    orig_read_179 = id_masks._read_single_image_rgba
    reads_179_4k = 0

    def _spy_read_179(img):
        nonlocal reads_179_4k
        reads_179_4k += 1
        return orig_read_179(img)

    id_masks._read_single_image_rgba = _spy_read_179
    try:
        times_179_4k: list[float] = []
        for _ in range(5):
            t0 = time.perf_counter()
            c4k = id_masks.sample_id_image_at_uv(im179_4k, (0.5, 0.5))
            times_179_4k.append((time.perf_counter() - t0) * 1000.0)
            assert c4k is not None and c4k[0] > 0.98 and c4k[1] < 0.02
    finally:
        id_masks._read_single_image_rgba = orig_read_179

    med_179_1k = statistics.median(times_179_1k)
    med_179_4k = statistics.median(times_179_4k)
    assert reads_179_4k == 1, f"#179 5 consecutive 4K samples copied full image {reads_179_4k} times instead of 1!"
    assert med_179_1k < 0.5, f"#179 1K sample median took {med_179_1k:.3f} ms (expected < 0.5 ms)"
    assert med_179_4k < 0.5, f"#179 4K sample median took {med_179_4k:.3f} ms (expected < 0.5 ms)"

    # Change the file contents while keeping the dimensions of the cached image.
    reload_path = _write_solid_id_png(tmp_dir / "reload_same_size.png", (1, 0, 0))
    reload_image = bpy.data.images.load(str(reload_path), check_existing=False)
    assert id_masks.sample_id_image_at_uv(reload_image, (0.5, 0.5)) == (1.0, 0.0, 0.0, 1.0)
    dimensions = tuple(reload_image.size)
    _write_solid_id_png(reload_path, (0, 1, 0))
    reload_image.reload()
    c_reloaded = id_masks.sample_id_image_at_uv(reload_image, (0.5, 0.5))
    assert tuple(reload_image.size) == dimensions
    assert c_reloaded is not None and c_reloaded[1] > 0.98 and c_reloaded[0] < 0.02, (
        f"#179 Reloaded image returned stale color: {c_reloaded}"
    )

    # Verify in-memory edit updates sampled color (both first edit and consecutive second edit)
    pixel_count = dimensions[0] * dimensions[1]
    blue_px = np.tile(np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float32), pixel_count)
    reload_image.pixels.foreach_set(blue_px)
    c_edited_1 = id_masks.sample_id_image_at_uv(reload_image, (0.5, 0.5))
    assert c_edited_1 is not None and c_edited_1[2] > 0.98 and c_edited_1[1] < 0.02, (
        f"#179 Edited image (1st edit) returned stale color: {c_edited_1}"
    )

    yellow_px = np.tile(np.array([1.0, 1.0, 0.0, 1.0], dtype=np.float32), pixel_count)
    reload_image.pixels.foreach_set(yellow_px)
    c_edited_2 = id_masks.sample_id_image_at_uv(reload_image, (0.5, 0.5))
    assert c_edited_2 is not None and c_edited_2[0] > 0.98 and c_edited_2[1] > 0.98 and c_edited_2[2] < 0.02, (
        f"#179 Edited image (2nd edit while dirty) returned stale color: {c_edited_2}"
    )

    print(
        f"[PASS] Round 5 regressions #177-#179 verified "
        f"(192MiB packed 4x sync={total_ms_178:.2f} ms; sample median 1K={med_179_1k:.3f} ms, 4K={med_179_4k:.3f} ms)!"
    )


def _write_solid_id_png(path: Path, rgb: tuple[float, float, float]) -> Path:
    from blend_painter_3d.core import udim_atlas

    udim_atlas.write_png_u8_rgb(path, np.tile(np.array((*rgb, 1.0), dtype=np.float32), (16, 16, 1)))
    return path


def _test_udim_id_load(tmp_dir: Path) -> None:
    """Verify packed and unsaved tile preservation, sparse tiles, and single-file detection."""
    from blend_painter_3d.core import id_masks, udim_atlas

    _reset_scene()
    first = _write_solid_id_png(tmp_dir / "preserve.1001.png", (1, 0, 0))
    second = _write_solid_id_png(tmp_dir / "preserve.1002.png", (0, 1, 0))
    third = _write_solid_id_png(tmp_dir / "preserve.1003.png", (0, 0, 1))
    bpy.ops.mesh.primitive_plane_add()
    a = bpy.context.object
    a.name = "UDIM source"
    mat = bpy.data.materials.new("Shared ID material")
    a.data.materials.append(mat)
    assert bpy.ops.bp.load_id_map_image(filepath=str(first)) == {"FINISHED"}
    original = a.bp_obj_props.id_map_image
    original.pack()
    packed = {p.tile_number: bytes(p.packed_file.data) for p in original.packed_files}
    assert sorted(packed) == [1001, 1002, 1003]

    bpy.ops.mesh.primitive_plane_add(location=(3, 0, 0))
    b = bpy.context.object
    b.data.materials.append(mat)
    other = bpy.data.images.new("Second ID source", 16, 16)
    b.bp_obj_props.id_map_image = other
    bpy.context.view_layer.objects.active = a
    assert id_masks.build_or_update_id_mask(bpy.context, [(1.0, 0.0, 0.0, 1.0)]) is not None

    second.unlink()
    write_png = udim_atlas._write_png_bytes
    errors = []

    def fail_atlas_write(*_args, **_kwargs):
        errors.append(True)
        raise OSError("Simulated atlas write failure")

    udim_atlas._write_png_bytes = fail_atlas_write
    try:
        assert bpy.ops.bp.load_id_map_image(filepath=str(first)) == {"CANCELLED"}
    finally:
        udim_atlas._write_png_bytes = write_png
    assert errors and a.bp_obj_props.id_map_image == original
    assert {p.tile_number: bytes(p.packed_file.data) for p in original.packed_files} == packed

    # Without 1001 on disk, Load ID can still reuse the known packed UDIM.
    first.unlink()
    assert bpy.ops.bp.load_id_map_image(filepath=str(third)) == {"FINISHED"}
    assert a.bp_obj_props.id_map_image == original
    blend = tmp_dir / "preserved_udim.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend))
    bpy.ops.wm.open_mainfile(filepath=str(blend))
    original = bpy.data.objects["UDIM source"].bp_obj_props.id_map_image
    assert {p.tile_number: bytes(p.packed_file.data) for p in original.packed_files} == packed
    assert id_masks.sample_id_image_at_uv(original, (1.5, 0.5)) == (0.0, 1.0, 0.0, 1.0)

    _reset_scene()
    bpy.ops.mesh.primitive_plane_add()
    obj = bpy.context.object
    obj.data.materials.append(bpy.data.materials.new("ID material"))
    dirty_path = _write_solid_id_png(tmp_dir / "edited.1001.png", (1, 0, 0))
    _write_solid_id_png(tmp_dir / "edited.1002.png", (0, 0, 1))
    assert bpy.ops.bp.load_id_map_image(filepath=str(dirty_path)) == {"FINISHED"}
    dirty = obj.bp_obj_props.id_map_image
    dirty.pixels.foreach_set(np.tile(np.array((0, 1, 0, 1), dtype=np.float32), 16 * 16))
    assert bpy.ops.bp.load_id_map_image(filepath=str(dirty_path)) == {"FINISHED"}
    assert obj.bp_obj_props.id_map_image == dirty and dirty.is_dirty
    assert id_masks.sample_id_image_at_uv(dirty, (0.5, 0.5)) == (0.0, 1.0, 0.0, 1.0)

    single = _write_solid_id_png(tmp_dir / "door_ID_1024.png", (0, 1, 0))
    assert bpy.ops.bp.load_id_map_image(filepath=str(single)) == {"FINISHED"}
    assert obj.bp_obj_props.id_map_image.source == "FILE"
    assert bpy.ops.bp.load_id_map_image(filepath=str(single), force_udim=True) == {"FINISHED"}
    tiled = obj.bp_obj_props.id_map_image
    assert tiled.source == "TILED" and [tile.number for tile in tiled.tiles] == [1024]
    assert bpy.ops.bp.load_id_map_image(filepath=str(single)) == {"FINISHED"}
    assert obj.bp_obj_props.id_map_image.source == "FILE"

    variant = _write_solid_id_png(tmp_dir / "door_ID_1080.png", (0, 0, 1))
    for path in (single, variant):
        assert bpy.ops.bp.load_id_map_image(filepath=str(path)) == {"FINISHED"}
        assert obj.bp_obj_props.id_map_image.source == "FILE"

    sparse = _write_solid_id_png(tmp_dir / "sparse.1002.png", (0, 1, 0))
    _write_solid_id_png(tmp_dir / "sparse.1003.png", (0, 0, 1))
    assert bpy.ops.bp.load_id_map_image(filepath=str(sparse)) == {"FINISHED"}
    assert obj.bp_obj_props.id_map_image.source == "FILE"
    assert bpy.ops.bp.load_id_map_image(filepath=str(sparse), force_udim=True) == {"FINISHED"}
    tiled = obj.bp_obj_props.id_map_image
    assert udim_atlas.read_all_udim_tiles_rgba(tiled, [1001, 1002]) is None
    assert id_masks.sample_id_image_at_uv(tiled, (0.5, 0.5)) is None
    assert bpy.ops.bp.pick_id_color_3d(uv=(0.5, 0.5)) == {"CANCELLED"}
    assert id_masks.sample_id_image_at_uv(tiled, (1.5, 0.5)) == (0.0, 1.0, 0.0, 1.0)
    print("[PASS] Packed and unsaved UDIMs preserved on Load ID, single-file detection & sparse picking verified")


def _test_id_browser_preview(tmp_dir: Path) -> None:
    from blend_painter_3d.core import udim_atlas
    from blend_painter_3d.operators.mask_ops import BP_OT_LoadIDMapImage

    first = _write_solid_id_png(tmp_dir / "visible.1001.png", (1, 0, 0))
    _write_solid_id_png(tmp_dir / "visible.1002.png", (0, 1, 0))
    single = _write_solid_id_png(tmp_dir / "visible_1024.png", (0, 0, 1))
    _write_solid_id_png(tmp_dir / "visible_1080.png", (1, 1, 0))
    params = SimpleNamespace(directory=bytes(str(tmp_dir), "utf-8"), filename=first.name)
    context = SimpleNamespace(space_data=SimpleNamespace(params=params))
    labels = []
    layout = SimpleNamespace(prop=lambda *_args: None, label=lambda **kwargs: labels.append(kwargs["text"]))
    layout.box = lambda: layout
    operator = SimpleNamespace(
        filepath=str(single), layout=layout, use_udim_detecting=True, force_udim=False,
        _udim_preview_key=None, _udim_preview_info=None,
    )
    operator._resolve_preview_filepath = lambda ctx: BP_OT_LoadIDMapImage._resolve_preview_filepath(operator, ctx)
    discover = udim_atlas.discover_udim_sequence
    scans = []

    def count_scan(path):
        scans.append(path)
        return discover(path)

    udim_atlas.discover_udim_sequence = count_scan
    try:
        for _ in range(3):
            labels.clear()
            BP_OT_LoadIDMapImage.draw(operator, context)
            assert labels == ["UDIM: visible.<UDIM>.png", "Found Tiles (2): 1001, 1002"]
        assert len(scans) == 1

        params.filename = single.name
        labels.clear()
        BP_OT_LoadIDMapImage.draw(operator, context)
        assert labels == ["Single Image: visible_1024.png"]
        assert len(scans) == 2
    finally:
        udim_atlas.discover_udim_sequence = discover
    print("[PASS] ID file browser preview lists tiles and reuses detection across redraws")


def _test_id_picker_cache(tmp_dir: Path) -> None:
    """Verify unsaved image reuse, update invalidation, capacity, and deletion."""
    from blend_painter_3d.core import id_masks
    from blend_painter_3d.operators.mask_ops import BP_OT_PickIDColor3D

    _reset_scene()
    bpy.ops.mesh.primitive_plane_add()
    obj = bpy.context.object
    mat = bpy.data.materials.new("Picker cache material")
    obj.data.materials.append(mat)
    img = bpy.data.images.new("Edited ID image", 16, 16, is_data=True)
    tex = mat.node_tree.nodes.new("ShaderNodeTexImage")
    tex.image = img
    bsdf = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    mat.node_tree.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    bpy.context.view_layer.update()
    red = np.tile(np.array((1, 0, 0, 1), dtype=np.float32), 16 * 16)
    green = np.tile(np.array((0, 1, 0, 1), dtype=np.float32), 16 * 16)
    img.pixels.foreach_set(red)

    orig_read = id_masks._read_single_image_rgba
    reads = []

    def count_read(image):
        reads.append(image.name)
        return orig_read(image)

    id_masks._read_single_image_rgba = count_read
    try:
        id_masks.start_id_color_sampling(img)
        for _ in range(5):
            assert id_masks.sample_id_image_at_uv(img, (0.5, 0.5), reuse_dirty=True) == (1.0, 0.0, 0.0, 1.0)
        assert len(reads) == 1
        img.pixels.foreach_set(green)
        img.update_tag()
        bpy.context.view_layer.update()
        assert id_masks.sample_id_image_at_uv(img, (0.5, 0.5), reuse_dirty=True) == (0.0, 1.0, 0.0, 1.0)
        assert len(reads) == 2
        operator = SimpleNamespace(_sample_image_ptr=img.as_pointer())
        BP_OT_PickIDColor3D.cancel(operator, bpy.context)
        assert (img.as_pointer(), None) not in id_masks._SAMPLE_PIXELS
    finally:
        id_masks._read_single_image_rgba = orig_read

    tiled_path = _write_solid_id_png(tmp_dir / "cache.1001.png", (1, 0, 0))
    _write_solid_id_png(tmp_dir / "cache.1002.png", (0, 1, 0))
    _write_solid_id_png(tmp_dir / "cache.1003.png", (0, 0, 1))
    assert bpy.ops.bp.load_id_map_image(filepath=str(tiled_path)) == {"FINISHED"}
    tiled = obj.bp_obj_props.id_map_image
    ptr = tiled.as_pointer()
    old_budget = id_masks._SAMPLE_CACHE_MAX_BYTES
    id_masks._SAMPLE_CACHE_MAX_BYTES = 2 * red.nbytes
    try:
        for u in (0.5, 1.5, 2.5):
            assert id_masks.sample_id_image_at_uv(tiled, (u, 0.5)) is not None
        assert list(id_masks._SAMPLE_PIXELS) == [(ptr, 1002), (ptr, 1003)]
        bpy.data.images.remove(tiled, do_unlink=True)
        bpy.context.view_layer.update()
        assert not id_masks._SAMPLE_PIXELS, "Deleted image is still holding sampled UDIM pixels"
    finally:
        id_masks._SAMPLE_CACHE_MAX_BYTES = old_budget
    print("[PASS] Dirty image sample reuse & invalidation, UDIM cache capacity & release verified")


def run_tests() -> None:
    import blend_painter_3d

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        blend_painter_3d.register()
        blend_painter_3d.unregister()
        blend_painter_3d.register()

    dep_warnings = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert not dep_warnings, f"DeprecationWarnings on register: {[str(w.message) for w in dep_warnings]}"

    # Verify Alt+M shortcut registered in Image Paint keymap
    kc = bpy.context.window_manager.keyconfigs.addon
    if kc is not None:
        km = kc.keymaps.get("Image Paint")
        assert km is not None and any(
            k.idname == "bp.toggle_paint_display" and k.type == "M" and k.alt
            for k in km.keymap_items
        ), "Alt+M shortcut for bp.toggle_paint_display missing from Image Paint keymap!"

    with tempfile.TemporaryDirectory() as td:
        tmp_dir = Path(td)
        _test_id_map_masks(tmp_dir)
        _test_wear_dirt_masks(tmp_dir)
        _test_paint_display_toggle(tmp_dir)
        _test_regressions_154_160(tmp_dir)
        _test_regressions_161_164(tmp_dir)
        _test_regressions_165_166(tmp_dir)
        _test_regressions_165_170_round2(tmp_dir)
        _test_regressions_170_173_round3(tmp_dir)
        _test_regressions_173_176_round4(tmp_dir)
        _test_regressions_177_179_round5(tmp_dir)
        _test_udim_id_load(tmp_dir)
        _test_id_browser_preview(tmp_dir)
        _test_id_picker_cache(tmp_dir)

    blend_painter_3d.unregister()
    print("[PASS] Phase 7 all checks succeeded!")


if __name__ == "__main__":
    run_tests()
