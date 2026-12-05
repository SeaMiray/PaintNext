"""Next-generation workflows verified by Blender 5.3 and Cycles."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import tempfile
import warnings

import addon_utils
import bpy
import numpy as np
from mathutils import Matrix, Vector

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from blend_painter_3d.core import (
    bake_presets,
    baked_material_tools,
    baker,
    cache_management,
    connections,
    context_utils,
    curvature,
    decal_engine,
    decal_placer,
    layer_presets,
    node_builders,
    node_viewer,
    previews,
    shader_stats,
    user_materials,
)
from test_phase3_decals import _bake_socket_to_array


def _object_with_material(name, *, cube=False):
    if cube:
        bpy.ops.mesh.primitive_cube_add()
    else:
        bpy.ops.mesh.primitive_plane_add(size=0.8)
    obj = bpy.context.object
    obj.name = name
    mat = bpy.data.materials.new(name)
    obj.data.materials.append(mat)
    tree = context_utils.ensure_material_node_tree(mat)
    return obj, mat, tree


def _surface(tree):
    return tree.get_output_node("ALL").inputs["Surface"]


def _activate(tree, node):
    for item in tree.nodes:
        item.select = item == node
    tree.nodes.active = node


def _const_png(path, rgba):
    image = bpy.data.images.new("Decal fixture", width=8, height=8, alpha=True)
    try:
        image.colorspace_settings.name = "Non-Color"
        image.pixels.foreach_set(np.tile(np.asarray(rgba, dtype=np.float32), 64))
        image.file_format = "PNG"
        image.save(filepath=str(path))
    finally:
        bpy.data.images.remove(image)


def _encode_normal(tree, socket):
    encode = tree.nodes.new("ShaderNodeVectorMath")
    encode.operation = "MULTIPLY_ADD"
    encode.inputs[1].default_value = (0.5, 0.5, 0.5)
    encode.inputs[2].default_value = (0.5, 0.5, 0.5)
    tree.links.new(socket, encode.inputs[0])
    return encode.outputs[0]


def _bake_output(obj, mat, socket, width=96, height=32):
    tree = mat.node_tree
    surface = _surface(tree)
    old = surface.links[0].from_socket if surface.is_linked else None
    muted = surface.links[0].is_muted if old is not None else False
    emission = tree.nodes.new("ShaderNodeEmission")
    try:
        for link in list(surface.links):
            tree.links.remove(link)
        tree.links.new(socket, emission.inputs["Color"])
        tree.links.new(emission.outputs[0], surface)
        return _bake_socket_to_array(obj, mat, width, height)
    finally:
        tree.nodes.remove(emission)
        if old is not None:
            tree.links.new(old, surface).is_muted = muted


def _configure_bake(directory, *maps):
    props = bpy.context.scene.bp_props
    props.map_size = "256"
    props.bake_output_dir = str(directory)
    props.bake_use_gpu = False
    props.bake_samples_data = 1
    props.bake_samples_ao = 1
    props.bake_precache_ao_bevel = False
    for name in ("color", "alpha", "roughness", "metallic", "height", "emission", "ao", "normal"):
        setattr(props, f"bake_make_{name}", name in maps)
    props.bake_normal_directx = False
    props.bake_bevel_normal = False
    props.bake_combine_channels = False
    props.bake_auto_set = False
    props.bake_image_format = "PNG"
    props.bake_make_selected_to_active = False
    return props


def test_viewer_and_rnm(directory):
    obj, mat, tree = _object_with_material("Viewer Cube", cube=True)
    surface = _surface(tree)
    original = surface.links[0].from_socket
    surface.links[0].is_muted = True
    value = tree.nodes.new("ShaderNodeValue")
    _activate(tree, value)
    assert bpy.ops.bp.solo_node(clip_check=True) == {"FINISHED"}
    assert surface.links[0].from_node.type == "EMISSION"
    assert bpy.ops.bp.solo_node(clip_check=True) == {"FINISHED"}
    assert surface.links[0].from_socket == original and surface.links[0].is_muted
    surface.links[0].is_muted = False
    layer = node_builders.instantiate_core_node(tree, "BP_LAYER")
    _activate(tree, layer)
    assert bpy.ops.bp.solo_node() == {"FINISHED"}
    assert surface.links[0].from_node.name.startswith("#bp_temp_solo_bsdf")
    for callback in bpy.app.handlers.render_pre:
        if callback is node_viewer.restore_all_solo_previews:
            callback(bpy.context.scene)
    assert surface.links[0].from_socket == original
    for mode, _, _ in node_viewer.CHANNEL_ITEMS[1:]:
        assert bpy.ops.bp.channel_inspector(mode=mode) == {"FINISHED"}
        assert surface.links[0].from_node.type == "EMISSION"
    assert bpy.ops.bp.channel_inspector(mode="MATERIAL") == {"FINISHED"}
    assert bpy.ops.bp.solo_node() == {"FINISHED"}
    user_materials.save_user_material(mat, "Viewer Safe Save", render_thumbnail=False)
    assert surface.links[0].from_socket == original
    assert bpy.ops.bp.solo_node() == {"FINISHED"}
    _configure_bake(directory / "viewer", "roughness")
    assert baker.run_pbr_bake(bpy.context)
    assert surface.links[0].from_socket == original
    assert not any(node.name.startswith("#bp_temp_solo") for node in tree.nodes)

    # Give each of the six faces a separate, equally sized UV cell.
    for i, face in enumerate(obj.data.polygons):
        for loop, (u, v) in zip(face.loop_indices, ((0.05, 0.1), (0.95, 0.1), (0.95, 0.9), (0.05, 0.9))):
            obj.data.uv_layers.active.uv[loop].vector = ((i + u) / 6.0, v)
    obj.data.update()
    mix = node_builders.instantiate_core_node(tree, "BP_MIX_LAYERS")
    assert mix.inputs["Base Normal Preserve"].default_value == 0.0
    geometry = tree.nodes.new("ShaderNodeNewGeometry").outputs["Normal"]
    socket_by_channel = []
    offsets = (Vector((0.11, 0.17, 0.05)), Vector((-0.09, 0.07, 0.14)))
    for idx, offset in enumerate(offsets, 1):
        add = tree.nodes.new("ShaderNodeVectorMath")
        add.operation = "ADD"
        tree.links.new(geometry, add.inputs[0])
        add.inputs[1].default_value = offset
        normalize = tree.nodes.new("ShaderNodeVectorMath")
        normalize.operation = "NORMALIZE"
        tree.links.new(add.outputs[0], normalize.inputs[0])
        socket_by_channel.append(normalize.outputs[0])
        if idx == 1:
            tree.links.new(normalize.outputs[0], mix.inputs["Normal 1"])

    mix.inputs["Mask"].default_value = 1.0
    mix.inputs["Base Normal Preserve"].default_value = 1.0
    mix_encoded = _encode_normal(tree, mix.outputs["Normal"])
    preserve = _bake_output(obj, mat, mix_encoded)
    lower = _bake_output(obj, mat, _encode_normal(tree, socket_by_channel[0]))
    np.testing.assert_allclose(preserve, lower, atol=1e-5, rtol=0)

    tree.links.new(socket_by_channel[1], mix.inputs["Normal 2"])
    combined = _bake_output(obj, mat, mix_encoded)
    for i, polygon in enumerate(obj.data.polygons):
        n_geom = polygon.normal
        n_base = (n_geom + offsets[0]).normalized()
        n_detail = (n_geom + offsets[1]).normalized()
        want = n_geom.rotation_difference(n_base) @ n_detail
        got = combined[16, i * 16 + 8, :3] * 2 - 1
        np.testing.assert_allclose(got, want[:], atol=1e-5, rtol=0)
        assert np.isfinite(got).all() and np.linalg.norm(got) > 0.99

    # Zero preserve must match the original normalized linear mix exactly.
    mix.inputs["Base Normal Preserve"].default_value = 0
    mix.inputs["Mask"].default_value = 0.37
    legacy = tree.nodes.new("ShaderNodeMix")
    legacy.data_type = "VECTOR"
    f, lo, hi, blended = node_builders.mix_sockets(legacy)
    f.default_value = 0.37
    tree.links.new(socket_by_channel[0], lo)
    tree.links.new(socket_by_channel[1], hi)
    normalize = tree.nodes.new("ShaderNodeVectorMath")
    normalize.operation = "NORMALIZE"
    tree.links.new(blended, normalize.inputs[0])
    np.testing.assert_array_equal(
        _bake_output(obj, mat, mix_encoded),
        _bake_output(obj, mat, _encode_normal(tree, normalize.outputs[0])),
    )
    print("[PASS] Solo and channel restores, muted Surface, 6-face RNM accuracy and legacy pixel parity")


def test_nested_solo(directory):
    obj, mat, tree = _object_with_material("Nested Solo")
    inner = bpy.data.node_groups.new("Solo inner", "ShaderNodeTree")
    inner.interface.new_socket("Value", in_out="OUTPUT", socket_type="NodeSocketFloat")
    group_out = inner.nodes.new("NodeGroupOutput")
    value = inner.nodes.new("ShaderNodeValue")
    value.outputs[0].default_value = 0.25
    inner.links.new(value.outputs[0], group_out.inputs[0])
    group = tree.nodes.new("ShaderNodeGroup")
    group.node_tree = inner
    chain = [(tree, group)]
    original = _surface(tree).links[0].from_socket

    assert node_viewer.set_preview(bpy.context, "SOLO", node=value, _mat=mat, _edit_tree=inner, _chain=chain)
    assert node_viewer.preview_mode(mat) == "SOLO"
    assert abs(_bake_socket_to_array(obj, mat, 32, 32)[:, :, 0].mean() - 0.25) < 0.03
    # The solo relays the live group nodes, so edits show up without re-entering Solo.
    value.outputs[0].default_value = 0.75
    assert abs(_bake_socket_to_array(obj, mat, 32, 32)[:, :, 0].mean() - 0.75) < 0.03

    path = directory / "solo_save.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(path), copy=True)
    assert node_viewer.preview_mode(mat) == "SOLO"
    with bpy.data.libraries.load(str(path)) as (source, loaded):
        loaded.node_groups = [name for name in source.node_groups if name.startswith("Solo inner")]
    saved = loaded.node_groups[0]
    try:
        assert not any(node.name.startswith("#bp_temp_solo") for node in saved.nodes)
        assert not any(item.item_type == "SOCKET" and item.name == "#bp_temp_solo_out"
                       for item in saved.interface.items_tree)
    finally:
        bpy.data.node_groups.remove(saved)

    node_viewer.restore_all_solo_previews()
    assert node_viewer.preview_mode(mat) == ""
    assert not any(item.item_type == "SOCKET" and item.name == "#bp_temp_solo_out"
                   for item in inner.interface.items_tree)
    assert not any(node.name.startswith("#bp_temp_solo") for node in inner.nodes)
    assert _surface(tree).links[0].from_socket == original
    print("[PASS] Nested Solo relays live group edits, survives Save and leaves no temporary sockets")


def test_live_curvature():
    obj, mat, tree = _object_with_material("Live beveled cube", cube=True)
    bevel = obj.modifiers.new("Bevel", "BEVEL")
    bevel.width = 0.19
    bevel.segments = 2
    assert bpy.ops.bp.live_curvature_modifier() == {"FINISHED"}
    live = curvature.get_live_curvature(obj)
    assert any(item.item_type == "SOCKET" and item.name == "Flat Threshold"
               for item in live.node_group.interface.items_tree)
    for item in live.node_group.interface.items_tree:
        if item.item_type == "SOCKET" and item.in_out == "INPUT" and item.socket_type != "NodeSocketGeometry":
            assert hasattr(getattr(live.properties.inputs, item.identifier), "value"), item.name

    class _Recorder:
        def __init__(self):
            self.props = []

        def prop(self, owner, name, **_kw):
            self.props.append(name)

        def __getattr__(self, _name):
            return lambda *a, **k: self

    from blend_painter_3d.ui import common as ui_common

    recorder = _Recorder()
    ui_common.draw_live_curvature(recorder, bpy.context)
    assert recorder.props.count("value") == 3, recorder.props
    assert not curvature.is_curvature_stale(obj) and not curvature.needs_curvature_update(obj)
    assert set(curvature.LIVE_CURVATURE_ATTRIBUTES) <= dict(context_utils.list_mesh_mask_attributes(obj)).keys()
    bpy.context.view_layer.update()
    evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    assert len(evaluated.vertices) > len(obj.data.vertices)
    assert max(data.value for data in evaluated.attributes["bp_edges"].data) > 0.25
    attribute = tree.nodes.new("ShaderNodeAttribute")
    attribute.attribute_name = "bp_edges"
    before = _bake_output(obj, mat, attribute.outputs["Fac"])
    assert before[:, :, 0].max() > 0.25
    obj.data.vertices[0].co.x += 0.42
    obj.data.update()
    bpy.context.view_layer.update()
    after = _bake_output(obj, mat, attribute.outputs["Fac"])
    assert np.max(np.abs(before[:, :, 0] - after[:, :, 0])) > 0.03

    props = bpy.context.scene.bp_props
    props.short_ao_size = "256"
    props.short_ao_samples = 1
    props.bake_use_gpu = False
    layer = node_builders.instantiate_core_node(tree, "BP_LAYER")
    connections.connect_to_bsdf(tree, layer, tree.nodes["Principled BSDF"])
    _activate(tree, layer)
    assert bpy.ops.bp.smart_weathering(preset="RUST") == {"FINISHED"}
    assert obj.bp_obj_props.short_ao_image is not None
    mix = tree.nodes.active
    assert mix.inputs["Mask"].links[0].from_node.label == "Wear & Dirt"
    pixels = _bake_output(obj, mat, mix.outputs["Color"])
    assert np.isfinite(pixels).all() and pixels[:, :, :3].max() > 0
    assert bpy.ops.bp.apply_live_curvature() == {"FINISHED"}
    assert curvature.get_live_curvature(obj) is None and "bp_edges" in obj.data.attributes
    assert bevel in obj.modifiers.values()
    print("[PASS] Live evaluated Bevel curvature, shape updates, Smart Weathering with Short AO, and apply")


def test_decals(directory):
    obj, mat, tree = _object_with_material("Decal quad")
    normal_files = [directory / f"detail_{axis}_normal.png" for axis in ("x", "y")]
    _const_png(normal_files[0], (0.66, 0.5, 1, 1))
    _const_png(normal_files[1], (0.5, 0.69, 1, 1))
    ts = bpy.context.scene.tool_settings
    snap = (set(ts.snap_elements), ts.snap_target, ts.use_snap_align_rotation)
    mixer = node_builders.instantiate_core_node(tree, "BP_NORMAL_MIXER")
    decals = []
    for file in normal_files:
        _activate(tree, mixer)
        assert decal_engine.create_decal_from_operator(bpy.context, mode="NORMAL", filepath=str(file))
        decals.append(tree.nodes.active)
    assert (set(ts.snap_elements), ts.snap_target, ts.use_snap_align_rotation) == snap
    assert node_builders.resize_dynamic_mixer(mixer, 2)
    assert all(mixer.inputs[f"Normal {i}"].links[0].from_node == decal for i, decal in enumerate(decals, 1))
    assert not any(node.type == "BUMP" for node in mixer.node_tree.nodes)

    encoded = _encode_normal(tree, mixer.outputs["Normal"])
    both = _bake_output(obj, mat, encoded)[16, 48, :3]
    assert both[0] > 0.57 and both[1] > 0.57 and both[2] > 0.8, both
    mixer.inputs["Strength 2"].default_value = 0
    first = _bake_output(obj, mat, encoded)[16, 48, :3]
    assert first[0] > 0.57 and abs(first[1] - 0.5) < 0.012, first
    mixer.inputs["Strength 1"].default_value = 0
    mixer.inputs["Strength 2"].default_value = 1
    second = _bake_output(obj, mat, encoded)[16, 48, :3]
    assert abs(second[0] - 0.5) < 0.012 and second[1] > 0.57, second

    basic_file = directory / "placard.png"
    _const_png(basic_file, (0.75, 0.4, 0.2, 1.0))
    _activate(tree, None)
    assert decal_engine.create_decal_from_operator(bpy.context, mode="BASIC", filepath=str(basic_file))
    decal = tree.nodes.active
    baseline = _bake_output(obj, mat, decal.outputs["Mask"])
    _activate(tree, decal)
    for _ in range(2):
        for module in ("ARRAY", "CIRCULAR", "SYMMETRY", "BUMP"):
            assert decal_engine.toggle_decal_module(bpy.context, module)
        order = ("BP_Coord_In", "BP_Module_Array", "BP_Module_Symmetry", "BP_Module_Circular", "BP_SepXYZ")
        for src, dst in zip(order, order[1:]):
            assert [link.to_node.name for link in decal.node_tree.nodes[src].outputs[0].links] == [dst]
        for module in ("SYMMETRY", "BUMP", "ARRAY", "CIRCULAR"):
            assert decal_engine.toggle_decal_module(bpy.context, module)
            assert not decal_engine.has_decal_module(decal, module)
        np.testing.assert_array_equal(_bake_output(obj, mat, decal.outputs["Mask"]), baseline)
        _activate(tree, decal)

    projector = decal_engine.get_decal_projector(decal)
    assert bpy.ops.bp.place_decal_modal(empty_name=projector.name, node_name=decal.name) == {"FINISHED"}
    for normal in ((0, 0, -1), (0, 0.01, 1), (0.3, -0.6, 0.5), (-1, 0, 0)):
        position = Vector((0.1, 0.2, 0))
        matrix = decal_placer.projector_matrix(position, normal, math.radians(42), (1, 1.2, 0.24))
        assert (matrix.to_3x3().col[2].normalized() - Vector(normal).normalized()).length < math.radians(0.0001)
    cast = decal_placer.cast_surface(bpy.context, obj, Vector((0, 0, 1)), Vector((0, 0, -1)))
    assert cast is not None and abs(cast[0].z) < 1e-6

    # Reused mesh presets still wire a decal's available PBR maps as an overlay.
    pbr_file = directory / "panel_roughness.png"
    _const_png(pbr_file, (0.6, 0.6, 0.6, 1))
    base_layer = node_builders.instantiate_core_node(tree, "BP_LAYER")
    _activate(tree, base_layer)
    assert decal_engine.create_decal_from_operator(bpy.context, mode="PBR", filepath=str(pbr_file))
    pbr = tree.nodes.active
    mix = pbr.outputs["Mask"].links[0].to_node
    assert mix.inputs["Roughness 2"].links[0].from_node == pbr
    assert mix.inputs["Metallic 2"].links[0].from_node == base_layer
    print("[PASS] Decal snap isolation, raycast frame, two normal details, module pixel parity and PBR wiring")


def test_freeze():
    obj, mat, tree = _object_with_material("Freeze Layer")
    props = bpy.context.scene.bp_props
    props.map_size = "256"
    props.bake_use_gpu = False
    props.bake_samples_data = 1
    layer = node_builders.instantiate_core_node(tree, "BP_LAYER")
    shader = tree.nodes["Principled BSDF"]
    connections.connect_to_bsdf(tree, layer, shader)
    assert bpy.ops.bp.add_node(node_name="BP Grunge") == {"FINISHED"}
    grunge = tree.nodes.active
    varying = grunge.outputs[0]
    tree.links.new(varying, layer.inputs["Color"])
    tree.links.new(varying, layer.inputs["Roughness"])
    bump = tree.nodes.new("ShaderNodeBump")
    tree.links.new(varying, bump.inputs["Height"])
    tree.links.new(bump.outputs["Normal"], layer.inputs["Normal"])
    _activate(tree, layer)
    assert baker.cache_selected_node(bpy.context)
    cache = tree.nodes.active
    inner = cache.node_tree.nodes["BP_Cache_Source"].node_tree
    images = [node.image for node in inner.nodes if node.type == "TEX_IMAGE"]
    assert len(images) == 3 and all(image.packed_file for image in images)
    status = shader_stats.analyze_material(mat)
    assert (status.cache_count, status.stale_cache_count, status.tex_nodes, status.bump_nodes) == (1, 0, 0, 0)
    bump.inputs["Strength"].default_value = 0.35
    assert shader_stats.analyze_material(mat).stale_cache_count == 1
    assert bpy.ops.bp.cache_refresh_all() == {"FINISHED"}
    assert shader_stats.analyze_material(mat).stale_cache_count == 0
    with cache_management.live_cache_evaluation([obj]):
        assert shader_stats.analyze_material(mat).bump_nodes == 1
    assert shader_stats.analyze_material(mat).bump_nodes == 0
    assert bpy.ops.bp.cache_revert_all() == {"FINISHED"}
    assert shader_stats.analyze_material(mat).cache_count == 0
    assert sum(link.from_node == tree.nodes.active for link in tree.links) == 8
    print("[PASS] Freeze only varying channels, stale state, refresh, live bake bypass and eight-link restore")


def test_cache_normal_refresh():
    obj, mat, tree = _object_with_material("Cache normal refresh")
    props = bpy.context.scene.bp_props
    props.map_size = "256"
    props.bake_use_gpu = False
    props.bake_samples_data = 1
    inner = bpy.data.node_groups.new("Custom normal source", "ShaderNodeTree")
    inner.interface.new_socket("ScaleIn", in_out="INPUT", socket_type="NodeSocketFloat")
    inner.interface.new_socket("Result", in_out="OUTPUT", socket_type="NodeSocketVector")
    gin, gout = inner.nodes.new("NodeGroupInput"), inner.nodes.new("NodeGroupOutput")
    noise, bump = inner.nodes.new("ShaderNodeTexNoise"), inner.nodes.new("ShaderNodeBump")
    inner.links.new(gin.outputs["ScaleIn"], noise.inputs["Scale"])
    inner.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    inner.links.new(bump.outputs["Normal"], gout.inputs["Result"])
    scale = tree.nodes.new("ShaderNodeValue")
    scale.outputs[0].default_value = 5.0
    instance = tree.nodes.new("ShaderNodeGroup")
    instance.node_tree = inner
    tree.links.new(scale.outputs[0], instance.inputs["ScaleIn"])
    tree.links.new(instance.outputs["Result"], tree.nodes["Principled BSDF"].inputs["Normal"])
    _activate(tree, instance)
    assert baker.cache_selected_node(bpy.context, _tree=tree, _chain=[])
    wrapper = tree.nodes.active
    assert any(n.type == "NORMAL_MAP" for n in wrapper.node_tree.nodes["BP_Cache_Source"].node_tree.nodes)
    for link in list(wrapper.inputs[0].links):
        tree.links.remove(link)
    wrapper.inputs[0].default_value = 12.0
    assert cache_management.stale_cache(wrapper, cache_management.uv_signature(obj))
    assert bpy.ops.bp.cache_refresh_all() == {"FINISHED"}
    # A vector output not named "Normal" must keep its tangent-space decode after refresh.
    assert any(n.type == "NORMAL_MAP" for n in wrapper.node_tree.nodes["BP_Cache_Source"].node_tree.nodes)
    assert list(wrapper.node_tree["bp_out_bake_kinds"]) == ["NORMAL"]
    parked = cache_management.parked_node(wrapper)
    assert parked.inputs[0].default_value == 12.0
    with cache_management.live_cache_evaluation([obj]):
        output = bake_presets._find_active_group_output(wrapper.node_tree)
        assert output.inputs[0].links[0].from_node == parked
    assert output.inputs[0].links[0].from_node.name == "BP_Cache_Source"
    _activate(tree, wrapper)
    wrapper.inputs[0].default_value = 9.25
    assert baker.revert_cached_node(bpy.context, _tree=tree)
    assert tree.nodes.active.inputs["ScaleIn"].default_value == 9.25
    print("[PASS] Smart Cache refresh keeps non-Normal vector outputs as tangent normals and live unlinked defaults")


def test_slot_regressions():
    def make(name):
        bpy.ops.mesh.primitive_cube_add()
        item = bpy.context.object
        item.name = name
        mats = [bpy.data.materials.new(f"{name} {i}") for i in range(2)]
        for m in mats:
            item.data.materials.append(m)
        item.data.polygons[0].material_index = 1
        return item, mats

    one, mats = make("Ghost check")
    baked = bpy.data.materials.new("Ghost baked")
    sibling = bpy.data.objects.new("Ghost sibling", one.data)
    bpy.context.collection.objects.link(sibling)
    baked_material_tools.consolidate_slots(one, baked)
    assert "bp_saved_poly_mat_indices" not in one
    assert baked_material_tools.restore_slots(one)
    del one["bp_consolidated_material"]
    assert baked.users == 0, baked.users
    assert [s.material for s in one.material_slots] == mats

    a, mats = make("Linked duplicate")
    faces = [poly.material_index for poly in a.data.polygons]
    baked = bpy.data.materials.new("Duplicate baked")
    baked_material_tools.consolidate_slots(a, baked)
    b = a.copy()
    bpy.context.collection.objects.link(b)
    assert baked_material_tools.restore_slots(a)
    assert a.data == b.data
    assert [s.material for s in a.material_slots] == mats
    assert [poly.material_index for poly in a.data.polygons] == faces
    assert all(s.link == "OBJECT" and s.material == baked for s in b.material_slots)
    assert baked_material_tools.restore_slots(b)
    assert [s.material for s in b.material_slots] == mats
    print("[PASS] Slot restore leaves no ghost users and keeps linked duplicates sharing one mesh")


def test_step_bake(directory):
    obj, mat, tree = _object_with_material("Stepped Bake")
    surface = _surface(tree)
    original = surface.links[0].from_socket
    props = _configure_bake(directory / "sync", "roughness", "metallic", "height")
    assert baker.run_pbr_bake(bpy.context)
    sync_files = {path.name: path.read_bytes() for path in (directory / "sync").iterdir()}
    target = directory / "stepped"
    target.mkdir()
    props.bake_output_dir = str(target)
    existing = target / next(iter(sync_files))
    existing.write_bytes(b"original file")
    before_images = set(bpy.data.images)
    before_nodes = set(tree.nodes)
    cancelled = baker._BakeJobRunner(bpy.context)
    assert cancelled.prepare()
    assert cancelled.step_next() and cancelled.step_next()
    assert 0 < props.bake_progress < 1
    cancelled.abort_and_rollback("Test cancellation")
    assert list(target.iterdir()) == [existing] and existing.read_bytes() == b"original file"
    assert set(bpy.data.images) == before_images and set(tree.nodes) == before_nodes
    assert surface.links[0].from_socket == original and not props.is_baking

    runner = baker._BakeJobRunner(bpy.context)
    assert runner.prepare()
    history = [props.bake_progress]
    while runner.step_next():
        history.append(props.bake_progress)
    assert runner.commit_and_finish(), props.baking_error
    history.append(props.bake_progress)
    assert history[0] == 0 and history[-1] == 1
    assert all(a < b for a, b in zip(history, history[1:]))
    assert {path.name: path.read_bytes() for path in target.iterdir()} == sync_files

    cube, base, _ = _object_with_material("Consolidated Cube", cube=True)
    for i in range(2):
        cube.data.materials.append(bpy.data.materials.new(f"Extra slot {i}"))
    for i, face in enumerate(cube.data.polygons):
        face.material_index = i % 3
    cube.active_material_index = 1
    cube.material_slots[2].link = "OBJECT"
    override = bpy.data.materials.new("Object-level override")
    cube.material_slots[2].material = override
    slots = [(slot.material, slot.link) for slot in cube.material_slots]
    faces = [polygon.material_index for polygon in cube.data.polygons]
    props = _configure_bake(directory / "consolidated", "color", "normal")
    props.bake_auto_set = True
    props.bake_consolidate_slots = True
    props.bake_bevel_normal = True
    props.bake_bevel_samples = 4
    props.bake_bevel_radius = 0.25
    props.bake_combine_channels = True
    props.bake_red_channel = "ao"
    props.bake_green_channel = "roughness"
    props.bake_blue_channel = "metallic"
    props.bake_alpha_channel = "none"
    assert baker.run_pbr_bake(bpy.context), props.baking_error
    assert len(cube.material_slots) == 1 and cube.active_material.get("bp_is_baked")
    baked_tree = cube.active_material.node_tree
    gltf = next(node for node in baked_tree.nodes if node.type == "GROUP" and node.node_tree.name == "glTF Settings")
    assert gltf.inputs["Occlusion"].links[0].from_socket.name == "Red"
    normal = baked_tree.nodes.get("Normal Map").inputs["Color"].links[0].from_node.image
    pixels = np.empty(len(normal.pixels), dtype=np.float32)
    normal.pixels.foreach_get(pixels)
    rgb = pixels.reshape((-1, 4))
    tilted = (rgb[:, 2] > 0.80) & (np.max(np.abs(rgb[:, :2] - 0.5), axis=1) > 0.08)
    assert np.count_nonzero(tilted) > 32
    assert baker.toggle_baked_material(bpy.context, cube)
    assert [(slot.material, slot.link) for slot in cube.material_slots] == slots
    assert [polygon.material_index for polygon in cube.data.polygons] == faces
    assert cube.active_material_index == 1

    sibling = cube.copy()
    bpy.context.scene.collection.objects.link(sibling)
    assert baker.toggle_baked_material(bpy.context, cube)
    assert all(slot.link == "OBJECT" and slot.material == cube.active_material for slot in cube.material_slots)
    assert [(slot.material, slot.link) for slot in sibling.material_slots] == slots
    assert [polygon.material_index for polygon in sibling.data.polygons] == faces
    assert baker.toggle_baked_material(bpy.context, cube)
    assert [(slot.material, slot.link) for slot in cube.material_slots] == slots
    assert [polygon.material_index for polygon in cube.data.polygons] == faces

    props.bake_make_normal = False
    props.bake_normal_directx = True
    props.bake_combine_channels = False
    assert baker.run_pbr_bake(bpy.context), props.baking_error
    map_node = cube.active_material.node_tree.nodes.get("Normal Map")
    source = map_node.inputs["Color"].links[0].from_node
    assert source.type == "TEX_IMAGE" and source.image.packed_file
    props.bake_target_texel_density = "4096"
    assert baker.auto_optimize_resolution(bpy.context, cube) == 8192
    print("[PASS] Bake steps and rollback, byte parity, round-edge normals, slot snapshots, glTF and texel density")


def test_udim_normals_and_batch_density(directory):
    obj, _material, _tree = _object_with_material("UDIM exporter")
    tile_paths = [directory / f"UDIM_NDirectX.{number}.png" for number in (1001, 1002)]
    _const_png(tile_paths[0], (0.53, 0.28, 0.95, 1.0))
    _const_png(tile_paths[1], (0.48, 0.76, 0.87, 1.0))
    original_bytes = [path.read_bytes() for path in tile_paths]
    material = baker._assign_baked_material(
        obj, {"NDirectX": tile_paths[0]}, use_udim=True, udim_count=2, exporter_ready=True,
    )
    source = material.node_tree.nodes["Normal Map"].inputs["Color"].links[0].from_node
    assert source.type == "TEX_IMAGE"
    image = source.image
    assert image.source == "TILED" and len(image.packed_files) == 2
    np.testing.assert_allclose(image.pixels[:3], (0.53, 0.72, 0.95), atol=0.005, rtol=0)
    assert [path.read_bytes() for path in tile_paths] == original_bytes

    small, _, _ = _object_with_material("Small object")
    large, _, _ = _object_with_material("Large object")
    small.scale = (0.25, 0.25, 0.25)
    large.scale = (2.5, 2.5, 2.5)
    small.select_set(True)
    bpy.context.view_layer.update()
    folder = directory / "resolutions"
    props = _configure_bake(folder, "roughness")
    props.bake_half_res_grayscale = False
    props.bake_per_object_auto_res = True
    props.bake_target_texel_density = "256"
    assert baker.run_pbr_bake(bpy.context), props.baking_error
    images = [bpy.data.images.load(str(path), check_existing=False) for path in folder.glob("*.png")]
    try:
        assert sorted(tuple(image.size) for image in images) == [(256, 256), (512, 512)]
    finally:
        for baked in images:
            bpy.data.images.remove(baked)
    print("[PASS] DirectX UDIM channels preserve linear values and batch exports use individual resolutions")


def test_assets(directory, preferences):
    root = directory / "assets"
    preferences.user_materials_dir = str(root)
    obj, mat, tree = _object_with_material("Asset Library")
    entry = user_materials.save_user_material(mat, "Metal studio", category="METAL", tags="steel, brushed")
    with bpy.data.libraries.load(str(entry.blend_path), assets_only=True) as (available, loaded):
        assert entry.datablock_name in available.materials
        loaded.materials = [entry.datablock_name]
    asset = loaded.materials[0]
    assert {"METAL", "steel", "brushed"} <= {tag.name for tag in asset.asset_data.tags}
    assert tuple(asset.preview.image_size) == (192, 192) and max(asset.preview.image_pixels_float) > 0
    assert asset.asset_data.catalog_id in (root / "blender_assets.cats.txt").read_text(encoding="utf-8")

    legacy = bpy.data.materials.new("Legacy without asset metadata")
    bpy.data.libraries.write(str(root / "legacy.blend"), {legacy}, fake_user=True)
    (root / "legacy.json").write_text(json.dumps({
        "id": "legacy", "name": "Legacy", "datablock_name": legacy.name, "category": "GENERAL",
    }), encoding="utf-8")
    libraries = bpy.context.preferences.filepaths.asset_libraries
    try:
        assert bpy.ops.bp.register_asset_library() == {"FINISHED"}
        assert bpy.ops.bp.register_asset_library() == {"FINISHED"}
        assert len([library for library in libraries if Path(library.path) == root]) == 1
        with bpy.data.libraries.load(str(root / "legacy.blend"), assets_only=True) as (available, _):
            assert legacy.name in available.materials
    finally:
        for library in list(libraries):
            if Path(library.path) == root:
                libraries.remove(library)

    layer = node_builders.instantiate_core_node(tree, "BP_LAYER")
    noise = tree.nodes.new("ShaderNodeTexNoise")
    tree.links.new(noise.outputs["Fac"], layer.inputs["Roughness"])
    _activate(tree, layer)
    assert bpy.ops.bp.save_layer_preset(preset_name="Rough coating") == {"FINISHED"}
    preset = next(preset for preset in layer_presets.list_layer_presets(bpy.context) if preset.name == "Rough coating")
    assert preset.thumb_path.is_file()
    mix = node_builders.instantiate_core_node(tree, "BP_MIX_LAYERS")
    _activate(tree, mix)
    assert bpy.ops.bp.load_layer_preset(item_id=preset.slug) == {"FINISHED"}
    result = tree.nodes.active
    assert result.node_tree.asset_data is not None and any(node.type == "TEX_NOISE" for node in result.node_tree.nodes)
    assert mix.inputs["Roughness 1"].links[0].from_node == result
    assert {"Color", "Metallic"} <= {socket.name for socket in result.inputs}
    exposed = {it.name: it for it in result.node_tree.interface.items_tree
               if it.item_type == "SOCKET" and it.in_out == "INPUT"}
    assert (exposed["Metallic"].min_value, exposed["Metallic"].max_value) == (0.0, 1.0)
    layer_props = bpy.context.scene.bp_props
    layer_props.user_layer_search = "nonexistent"
    layer_props.user_layer_search = ""
    mix_two = node_builders.instantiate_core_node(tree, "BP_MIX_LAYERS")
    _activate(tree, mix_two)
    assert bpy.ops.bp.load_layer_preset(item_id=preset.slug, unpack=True) == {"FINISHED"}
    unpacked = tree.nodes.active
    assert unpacked.node_tree.get("bp_is_layer") and unpacked.parent is not None and unpacked.parent.type == "FRAME"
    assert any(n.type == "TEX_NOISE" and n.parent == unpacked.parent for n in tree.nodes)
    assert mix_two.inputs["Roughness 1"].links[0].from_node == unpacked
    assert bpy.ops.bp.delete_layer_preset(item_id=preset.slug) == {"FINISHED"}
    assert not preset.blend_path.exists() and not preset.meta_path.exists()

    props = bpy.context.scene.bp_props
    props.library_section = "ALL"
    for query, expected in (("grunge 汚れ", "BP Grunge"), ("metal 金属", "Iron")):
        props.library_search = query
        assert expected in {item[0] for item in previews.get_filtered_library_items(props, bpy.context)}
    props.library_search = ""
    preferences.recent_nodes_csv = ""
    for name in ("BP Grunge", "Edges", "BP Grunge"):
        assert bpy.ops.bp.add_node(node_name=name, from_library=True) == {"FINISHED"}
    props.library_section = "RECENT"
    assert [item[0] for item in previews.get_filtered_library_items(props, bpy.context)] == ["BP Grunge", "Edges"]
    print("[PASS] Native asset previews and tags, legacy sync, modular layer append, bilingual search and MRU")


def test_gpt_review_regressions(directory, preferences):
    """Regression coverage for GPT review bugs #184-#189."""
    preferences.user_materials_dir = str(directory / "gpt_assets")

    # #184: Re-baking with consolidate=False while viewing consolidated slots must not re-consolidate on exit
    cube, m0, _ = _object_with_material("Bug184 Cube", cube=True)
    m1 = bpy.data.materials.new("Bug184 Slot 1")
    context_utils.ensure_material_node_tree(m1)
    cube.data.materials.append(m1)
    for idx, poly in enumerate(cube.data.polygons):
        poly.material_index = idx % 2
    cube.active_material_index = 0
    props = _configure_bake(directory / "bug184", "roughness")
    props.bake_auto_set = True
    props.bake_consolidate_slots = True
    assert baker.run_pbr_bake(bpy.context), props.baking_error
    assert cube.get("bp_consolidated_baked") and len(cube.material_slots) == 1
    props.bake_consolidate_slots = False
    assert baker.run_pbr_bake(bpy.context), props.baking_error
    assert not cube.get("bp_consolidated_baked")
    assert "bp_consolidated_material" not in cube
    assert len(cube.material_slots) == 2
    assert cube.material_slots[0].material.get("bp_is_baked") and cube.material_slots[1].material == m1
    assert baker.toggle_baked_material(bpy.context, cube)
    assert [slot.material for slot in cube.material_slots] == [m0, m1]

    # #185: Revert All must isolate shared group chains before mutating
    shared_nt = bpy.data.node_groups.new("Bug185 Shared Group", "ShaderNodeTree")
    shared_nt.interface.new_socket(name="Out", in_out="OUTPUT", socket_type="NodeSocketFloat")
    s_gout = shared_nt.nodes.new("NodeGroupOutput")
    s_val = shared_nt.nodes.new("ShaderNodeValue")
    s_val.outputs[0].default_value = 0.42
    s_math = shared_nt.nodes.new("ShaderNodeMath")
    s_math.operation = "ADD"
    s_math.inputs[1].default_value = 0.1
    shared_nt.links.new(s_val.outputs[0], s_math.inputs[0])
    shared_nt.links.new(s_math.outputs[0], s_gout.inputs["Out"])

    obj1, mat1, tree1 = _object_with_material("Bug185 Obj1")
    grp1 = tree1.nodes.new("ShaderNodeGroup")
    grp1.node_tree = shared_nt
    tree1.links.new(grp1.outputs["Out"], tree1.nodes["Principled BSDF"].inputs["Roughness"])

    obj2, mat2, tree2 = _object_with_material("Bug185 Obj2")
    grp2 = tree2.nodes.new("ShaderNodeGroup")
    grp2.node_tree = shared_nt
    tree2.links.new(grp2.outputs["Out"], tree2.nodes["Principled BSDF"].inputs["Roughness"])

    bpy.context.view_layer.objects.active = obj1
    _configure_bake(directory / "bug185", "roughness")
    _activate(shared_nt, s_math)
    assert baker.cache_selected_node(bpy.context, _tree=shared_nt, _chain=[(mat1.node_tree, grp1)])
    assert shader_stats.analyze_material(mat1, force=True).cache_count == 1
    assert shader_stats.analyze_material(mat2, force=True).cache_count == 1
    assert bpy.ops.bp.cache_revert_all() == {"FINISHED"}
    assert shader_stats.analyze_material(mat1, force=True).cache_count == 0
    assert shader_stats.analyze_material(mat2, force=True).cache_count == 1
    assert grp1.node_tree != grp2.node_tree

    # #186: Evaluate Live Nodes on Final Bake must descend into nested Smart Caches inside parked groups
    inner_nt = bpy.data.node_groups.new("Bug186 Inner Group", "ShaderNodeTree")
    inner_nt.interface.new_socket(name="Val", in_out="OUTPUT", socket_type="NodeSocketFloat")
    i_gout = inner_nt.nodes.new("NodeGroupOutput")
    i_val = inner_nt.nodes.new("ShaderNodeValue")
    i_val.outputs[0].default_value = 0.75
    i_math = inner_nt.nodes.new("ShaderNodeMath")
    i_math.operation = "ADD"
    i_math.inputs[1].default_value = 0.0
    inner_nt.links.new(i_val.outputs[0], i_math.inputs[0])
    inner_nt.links.new(i_math.outputs[0], i_gout.inputs["Val"])

    nested_obj, nested_mat, nested_tree = _object_with_material("Bug186 Obj")
    inner_grp = nested_tree.nodes.new("ShaderNodeGroup")
    inner_grp.node_tree = inner_nt
    nested_tree.links.new(inner_grp.outputs["Val"], nested_tree.nodes["Principled BSDF"].inputs["Roughness"])
    bpy.context.view_layer.objects.active = nested_obj
    nested_props = _configure_bake(directory / "bug186", "roughness")
    _activate(inner_nt, i_math)
    assert baker.cache_selected_node(bpy.context, _tree=inner_nt, _chain=[(nested_mat.node_tree, inner_grp)])
    _activate(nested_tree, inner_grp)
    assert baker.cache_selected_node(bpy.context)
    outer_wrapper = nested_tree.nodes.active
    inner_wrapper = next(n for n in inner_nt.nodes if baker.is_smart_cache_node(n))
    i_val.outputs[0].default_value = 0.90
    nested_props.bake_eval_live_caches = True
    nested_props.bake_half_res_grayscale = False
    assert baker.run_pbr_bake(bpy.context), nested_props.baking_error
    rough_pngs = list((directory / "bug186").glob("*Roughness*.png"))
    assert len(rough_pngs) == 1
    baked_img = bpy.data.images.load(str(rough_pngs[0]), check_existing=False)
    try:
        baked_img.colorspace_settings.name = "Non-Color"
        px = np.empty(len(baked_img.pixels), dtype=np.float32)
        baked_img.pixels.foreach_get(px)
        mean_r = float(px.reshape((-1, 4))[:, 0].mean())
        assert abs(mean_r - 0.90) < 0.03, f"Expected live inner cache ~0.90, got {mean_r}"
    finally:
        bpy.data.images.remove(baked_img)
    assert outer_wrapper.node_tree.nodes["Group Output"].inputs[0].links[0].from_node.name == "BP_Cache_Source"
    assert inner_wrapper.node_tree.nodes["Group Output"].inputs[0].links[0].from_node.name == "BP_Cache_Source"
    nested_props.bake_eval_live_caches = False

    # #187: Smart Cache reading a parent Group Input must go stale when outer group input changes
    parent_nt = bpy.data.node_groups.new("Bug187 Parent Group", "ShaderNodeTree")
    parent_nt.interface.new_socket(name="Val", in_out="INPUT", socket_type="NodeSocketFloat").default_value = 0.25
    parent_nt.interface.new_socket(name="Out", in_out="OUTPUT", socket_type="NodeSocketFloat")
    p_gin = parent_nt.nodes.new("NodeGroupInput")
    p_gout = parent_nt.nodes.new("NodeGroupOutput")
    p_math = parent_nt.nodes.new("ShaderNodeMath")
    p_math.operation = "ADD"
    p_math.inputs[1].default_value = 0.0
    parent_nt.links.new(p_gin.outputs["Val"], p_math.inputs[0])
    parent_nt.links.new(p_math.outputs[0], p_gout.inputs["Out"])

    p_obj, p_mat, p_tree = _object_with_material("Bug187 Obj")
    p_grp = p_tree.nodes.new("ShaderNodeGroup")
    p_grp.node_tree = parent_nt
    p_grp.inputs["Val"].default_value = 0.25
    p_tree.links.new(p_grp.outputs["Out"], p_tree.nodes["Principled BSDF"].inputs["Roughness"])
    bpy.context.view_layer.objects.active = p_obj
    _activate(parent_nt, p_math)
    assert baker.cache_selected_node(bpy.context, _tree=parent_nt, _chain=[(p_mat.node_tree, p_grp)])
    assert shader_stats.analyze_material(p_mat, force=True).stale_cache_count == 0
    p_grp.inputs["Val"].default_value = 0.75
    assert shader_stats.analyze_material(p_mat, force=True).stale_cache_count == 1
    assert bpy.ops.bp.cache_refresh_all() == {"FINISHED"}
    assert shader_stats.analyze_material(p_mat, force=True).stale_cache_count == 0
    ext_val = p_tree.nodes.new("ShaderNodeValue")
    ext_val.outputs[0].default_value = 0.60
    p_tree.links.new(ext_val.outputs[0], p_grp.inputs["Val"])
    assert shader_stats.analyze_material(p_mat, force=True).stale_cache_count == 1

    # #188: Layer Preset decal projector transform must stay aligned on moved/rotated/scaled meshes
    d_obj, d_mat, d_tree = _object_with_material("Bug188 Transformed Cube", cube=True)
    d_obj.location = (3.0, -1.5, 0.5)
    d_obj.rotation_euler = (0.2, -0.3, 0.6)
    d_obj.scale = (1.5, 0.8, 1.2)
    bpy.context.view_layer.update()
    d_layer = node_builders.instantiate_core_node(d_tree, "BP_LAYER")
    connections.connect_to_bsdf(d_tree, d_layer, d_tree.nodes["Principled BSDF"])
    white_png = directory / "bug188_white.png"
    _const_png(white_png, (1.0, 1.0, 1.0, 1.0))
    _activate(d_tree, None)
    assert decal_engine.create_decal_from_operator(bpy.context, mode="BASIC", filepath=str(white_png))
    decal = d_tree.nodes.active
    decal.inputs["Facing Mode (0:Front 1:Both 2:Back)"].default_value = 1.0
    proj = decal_engine.get_decal_projector(decal)
    proj.parent = d_obj
    proj.matrix_parent_inverse = Matrix.Identity(4)
    proj.location = (0.0, 0.0, 0.5)
    proj.rotation_euler = (0.35, -0.25, 0.45)
    proj.scale = (2.5, 2.5, 2.5)
    bpy.context.view_layer.update()
    # Apply an independent world rotation after non-uniform parent scaling to also exercise the shear fallback.
    proj.matrix_world = (
        Matrix.Translation(d_obj.matrix_world @ Vector((0.0, 0.0, 0.3)))
        @ Matrix.Rotation(0.4, 4, "X")
        @ Matrix.Diagonal((1.8, 1.8, 1.8, 1.0))
    )
    bpy.context.view_layer.update()
    orig_world = np.array(proj.matrix_world)
    d_tree.links.new(decal.outputs["Mask"], d_layer.inputs["Roughness"])
    pre_arr = _bake_output(d_obj, d_mat, d_layer.outputs["Roughness"])[:, :, 0]
    assert pre_arr.max() > 0.95 and pre_arr.mean() > 0.03, (pre_arr.min(), pre_arr.mean(), pre_arr.max())
    bpy.context.view_layer.objects.active = d_obj
    _activate(d_tree, d_layer)
    assert bpy.ops.bp.save_layer_preset(preset_name="Moved Decal Layer") == {"FINISHED"}
    d_preset = next(p for p in layer_presets.list_layer_presets(bpy.context) if p.name == "Moved Decal Layer")
    for n in list(d_tree.nodes):
        if n.type not in {"OUTPUT_MATERIAL", "BSDF_PRINCIPLED"}:
            d_tree.nodes.remove(n)
    bpy.data.objects.remove(proj, do_unlink=True)
    assert bpy.ops.bp.load_layer_preset(item_id=d_preset.slug) == {"FINISHED"}
    loaded_node = d_tree.nodes.active
    connections.connect_to_bsdf(d_tree, loaded_node, d_tree.nodes["Principled BSDF"])
    loaded_decal = next(n for n in loaded_node.node_tree.nodes if decal_engine.is_decal_node(n))
    loaded_proj = decal_engine.get_decal_projector(loaded_decal)
    assert np.allclose(np.array(loaded_proj.matrix_world), orig_world, atol=1e-4)
    post_arr = _bake_output(d_obj, d_mat, loaded_node.outputs["Roughness"])[:, :, 0]
    assert np.allclose(post_arr, pre_arr, atol=0.01), (post_arr.mean(), pre_arr.mean())
    assert bpy.ops.bp.delete_layer_preset(item_id=d_preset.slug) == {"FINISHED"}

    # #189: Unpacking a Layer Preset must honor muted internal and external links
    u_obj, u_mat, u_tree = _object_with_material("Bug189 Obj")
    u_layer = node_builders.instantiate_core_node(u_tree, "BP_LAYER")
    u_layer.inputs["Roughness"].default_value = 0.9
    bpy.context.view_layer.objects.active = u_obj
    _activate(u_tree, u_layer)
    assert bpy.ops.bp.save_layer_preset(preset_name="Mute Parity Layer") == {"FINISHED"}
    u_preset = next(p for p in layer_presets.list_layer_presets(bpy.context) if p.name == "Mute Parity Layer")
    u_tree.nodes.remove(u_layer)

    assert bpy.ops.bp.load_layer_preset(item_id=u_preset.slug, unpack=False) == {"FINISHED"}
    inst1 = u_tree.nodes.active
    inst1.inputs["Roughness"].default_value = 0.2
    in_link1 = next(
        lk for lk in inst1.node_tree.links
        if lk.from_node.type == "GROUP_INPUT" and lk.to_socket.name == "Roughness"
    )
    in_link1.to_node.inputs["Roughness"].default_value = 0.9
    in_link1.is_muted = True
    pre_muted_mean = float(_bake_output(u_obj, u_mat, inst1.outputs["Roughness"])[:, :, 0].mean())
    assert abs(pre_muted_mean - 0.9) < 0.03, pre_muted_mean
    unpacked1 = layer_presets._unpack_group(u_tree, inst1, inst1.node_tree, "Muted Internal")
    assert abs(unpacked1.inputs["Roughness"].default_value - 0.9) < 1e-4
    post_muted_mean = float(_bake_output(u_obj, u_mat, unpacked1.outputs["Roughness"])[:, :, 0].mean())
    assert abs(post_muted_mean - 0.9) < 0.03, post_muted_mean

    assert bpy.ops.bp.load_layer_preset(item_id=u_preset.slug, unpack=False) == {"FINISHED"}
    inst2 = u_tree.nodes.active
    inst2.inputs["Roughness"].default_value = 0.2
    ext_source = u_tree.nodes.new("ShaderNodeValue")
    ext_source.outputs[0].default_value = 0.85
    u_tree.links.new(ext_source.outputs[0], inst2.inputs["Roughness"]).is_muted = True
    in_link2 = next(
        lk for lk in inst2.node_tree.links
        if lk.from_node.type == "GROUP_INPUT" and lk.to_socket.name == "Roughness"
    )
    in_link2.to_node.inputs["Roughness"].default_value = 0.9
    pre_ext_mean = float(_bake_output(u_obj, u_mat, inst2.outputs["Roughness"])[:, :, 0].mean())
    assert abs(pre_ext_mean - 0.2) < 0.03, pre_ext_mean
    unpacked2 = layer_presets._unpack_group(u_tree, inst2, inst2.node_tree, "Muted External")
    assert unpacked2.inputs["Roughness"].links[0].is_muted
    assert abs(unpacked2.inputs["Roughness"].default_value - 0.2) < 1e-4
    post_ext_mean = float(_bake_output(u_obj, u_mat, unpacked2.outputs["Roughness"])[:, :, 0].mean())
    assert abs(post_ext_mean - 0.2) < 0.03, post_ext_mean
    assert bpy.ops.bp.delete_layer_preset(item_id=u_preset.slug) == {"FINISHED"}
    print("[PASS] GPT review regressions #184-#189 verified")


def test_gpt_review_round2_regressions(directory):
    """Regression coverage for GPT review bugs #190-#192."""
    # #190: Batch failure during post-publish assignment must roll back ALL objects' materials & slots
    for o in list(bpy.context.selected_objects):
        o.select_set(False)
    c1, a0, _ = _object_with_material("Bug190 Obj1", cube=True)
    a1 = bpy.data.materials.new("Bug190 A1")
    context_utils.ensure_material_node_tree(a1)
    c1.data.materials.append(a1)
    for idx, poly in enumerate(c1.data.polygons):
        poly.material_index = idx % 2

    c2, b0, _ = _object_with_material("Bug190 Obj2", cube=True)
    b1 = bpy.data.materials.new("Bug190 B1")
    context_utils.ensure_material_node_tree(b1)
    c2.data.materials.append(b1)
    for idx, poly in enumerate(c2.data.polygons):
        poly.material_index = idx % 2

    for o in list(bpy.context.selected_objects):
        o.select_set(False)
    c1.select_set(True)
    c2.select_set(True)
    bpy.context.view_layer.objects.active = c1

    dir1 = directory / "bug190_dir1"
    props = _configure_bake(dir1, "roughness")
    props.bake_auto_set = True
    props.bake_consolidate_slots = True
    assert baker.run_pbr_bake(bpy.context), props.baking_error
    assert c1.get("bp_consolidated_baked") and c2.get("bp_consolidated_baked")
    baked1 = c1.active_material
    baked2 = c2.active_material
    orig_fp1 = baked1["bp_baked_file_Roughness"]

    dir2 = directory / "bug190_dir2"
    dir2.mkdir()
    props.bake_consolidate_slots = False
    props.bake_output_dir = str(dir2)
    orig_assign = baker._assign_baked_material
    assign_calls = [0]

    def _failing_assign(*args, **kwargs):
        assign_calls[0] += 1
        if assign_calls[0] == 2:
            raise RuntimeError("Simulated assign failure on obj 2")
        return orig_assign(*args, **kwargs)

    baker._assign_baked_material = _failing_assign
    try:
        assert not baker.run_pbr_bake(bpy.context)
    finally:
        baker._assign_baked_material = orig_assign

    assert assign_calls[0] == 2
    assert list(dir2.glob("*.png")) == []
    assert c1.get("bp_consolidated_baked") and c2.get("bp_consolidated_baked")
    assert len(c1.material_slots) == 1 and len(c2.material_slots) == 1
    assert c1.active_material == baked1 and c2.active_material == baked2
    assert baked1["bp_baked_file_Roughness"] == orig_fp1
    tex_nodes1 = [n for n in baked1.node_tree.nodes if n.type == "TEX_IMAGE"]
    assert tex_nodes1 and all(
        n.image is not None
        and Path(bpy.path.abspath(n.image.filepath)).parent == dir1
        and Path(bpy.path.abspath(n.image.filepath)).is_file()
        for n in tex_nodes1
    ), [(n.name, n.image, getattr(n.image, "filepath", None), dir1) for n in tex_nodes1]
    assert baker.toggle_baked_material(bpy.context, c1)
    assert baker.toggle_baked_material(bpy.context, c2)
    assert [s.material for s in c1.material_slots] == [a0, a1]
    assert [s.material for s in c2.material_slots] == [b0, b1]

    # #191: Refresh All must topologically order caches across group boundaries (both directions)
    sub1_nt = bpy.data.node_groups.new("Bug191 Sub1", "ShaderNodeTree")
    sub1_nt.interface.new_socket(name="Out", in_out="OUTPUT", socket_type="NodeSocketFloat")
    s1_gout = sub1_nt.nodes.new("NodeGroupOutput")
    s1_val = sub1_nt.nodes.new("ShaderNodeValue")
    s1_val.outputs[0].default_value = 0.25
    s1_math = sub1_nt.nodes.new("ShaderNodeMath")
    s1_math.operation = "ADD"
    s1_math.inputs[1].default_value = 0.0
    sub1_nt.links.new(s1_val.outputs[0], s1_math.inputs[0])
    sub1_nt.links.new(s1_math.outputs[0], s1_gout.inputs["Out"])

    o1, mat1, tree1 = _object_with_material("Bug191 Forward")
    for o in list(bpy.context.selected_objects):
        o.select_set(False)
    o1.select_set(True)
    bpy.context.view_layer.objects.active = o1
    _configure_bake(directory / "bug191_fwd", "roughness")
    sg1 = tree1.nodes.new("ShaderNodeGroup")
    sg1.node_tree = sub1_nt
    outer_m1 = tree1.nodes.new("ShaderNodeMath")
    outer_m1.operation = "ADD"
    outer_m1.inputs[1].default_value = 0.0
    tree1.links.new(sg1.outputs["Out"], outer_m1.inputs[0])
    tree1.links.new(outer_m1.outputs[0], tree1.nodes["Principled BSDF"].inputs["Roughness"])
    _activate(sub1_nt, s1_math)
    assert baker.cache_selected_node(bpy.context, _tree=sub1_nt, _chain=[(mat1.node_tree, sg1)])
    _activate(tree1, outer_m1)
    assert baker.cache_selected_node(bpy.context)
    s1_val.outputs[0].default_value = 0.75
    assert bpy.ops.bp.cache_refresh_all() == {"FINISHED"}
    assert shader_stats.analyze_material(mat1, force=True).stale_cache_count == 0
    fwd_mean = float(_bake_output(o1, mat1, tree1.nodes["Principled BSDF"].inputs["Roughness"].links[0].from_socket)[:, :, 0].mean())
    assert abs(fwd_mean - 0.75) < 0.03, fwd_mean

    sub2_nt = bpy.data.node_groups.new("Bug191 Sub2", "ShaderNodeTree")
    sub2_nt.interface.new_socket(name="In", in_out="INPUT", socket_type="NodeSocketFloat")
    sub2_nt.interface.new_socket(name="Out", in_out="OUTPUT", socket_type="NodeSocketFloat")
    s2_gin = sub2_nt.nodes.new("NodeGroupInput")
    s2_gout = sub2_nt.nodes.new("NodeGroupOutput")
    s2_math = sub2_nt.nodes.new("ShaderNodeMath")
    s2_math.operation = "ADD"
    s2_math.inputs[1].default_value = 0.0
    sub2_nt.links.new(s2_gin.outputs["In"], s2_math.inputs[0])
    sub2_nt.links.new(s2_math.outputs[0], s2_gout.inputs["Out"])

    o2, mat2, tree2 = _object_with_material("Bug191 Reverse")
    for o in list(bpy.context.selected_objects):
        o.select_set(False)
    o2.select_set(True)
    bpy.context.view_layer.objects.active = o2
    _configure_bake(directory / "bug191_rev", "roughness")
    s2_val = tree2.nodes.new("ShaderNodeValue")
    s2_val.outputs[0].default_value = 0.25
    outer_m2 = tree2.nodes.new("ShaderNodeMath")
    outer_m2.operation = "ADD"
    outer_m2.inputs[1].default_value = 0.0
    sg2 = tree2.nodes.new("ShaderNodeGroup")
    sg2.node_tree = sub2_nt
    tree2.links.new(s2_val.outputs[0], outer_m2.inputs[0])
    tree2.links.new(outer_m2.outputs[0], sg2.inputs["In"])
    tree2.links.new(sg2.outputs["Out"], tree2.nodes["Principled BSDF"].inputs["Roughness"])
    _activate(tree2, outer_m2)
    assert baker.cache_selected_node(bpy.context)
    _activate(sub2_nt, s2_math)
    assert baker.cache_selected_node(bpy.context, _tree=sub2_nt, _chain=[(mat2.node_tree, sg2)])
    s2_val.outputs[0].default_value = 0.85
    assert bpy.ops.bp.cache_refresh_all() == {"FINISHED"}
    assert shader_stats.analyze_material(mat2, force=True).stale_cache_count == 0
    rev_mean = float(_bake_output(o2, mat2, tree2.nodes["Principled BSDF"].inputs["Roughness"].links[0].from_socket)[:, :, 0].mean())
    assert abs(rev_mean - 0.85) < 0.03, rev_mean

    # #192: Two instances of the same group in one material must both be checked for Outdated & split cleanly on Refresh All
    shared_nt = bpy.data.node_groups.new("Bug192 Shared", "ShaderNodeTree")
    shared_nt.interface.new_socket(name="Val", in_out="INPUT", socket_type="NodeSocketFloat").default_value = 0.25
    shared_nt.interface.new_socket(name="Out", in_out="OUTPUT", socket_type="NodeSocketFloat")
    sh_gin = shared_nt.nodes.new("NodeGroupInput")
    sh_gout = shared_nt.nodes.new("NodeGroupOutput")
    sh_math = shared_nt.nodes.new("ShaderNodeMath")
    sh_math.operation = "ADD"
    sh_math.inputs[1].default_value = 0.0
    shared_nt.links.new(sh_gin.outputs["Val"], sh_math.inputs[0])
    shared_nt.links.new(sh_math.outputs[0], sh_gout.inputs["Out"])

    o3, mat3, tree3 = _object_with_material("Bug192 Obj")
    for o in list(bpy.context.selected_objects):
        o.select_set(False)
    o3.select_set(True)
    bpy.context.view_layer.objects.active = o3
    _configure_bake(directory / "bug192", "roughness")
    grp_a = tree3.nodes.new("ShaderNodeGroup")
    grp_a.node_tree = shared_nt
    grp_a.inputs["Val"].default_value = 0.25
    grp_b = tree3.nodes.new("ShaderNodeGroup")
    grp_b.node_tree = shared_nt
    grp_b.inputs["Val"].default_value = 0.25
    mix3 = tree3.nodes.new("ShaderNodeMix")
    mix3.data_type = "FLOAT"
    tree3.links.new(grp_a.outputs["Out"], mix3.inputs[2])
    tree3.links.new(grp_b.outputs["Out"], mix3.inputs[3])
    tree3.links.new(mix3.outputs[0], tree3.nodes["Principled BSDF"].inputs["Roughness"])
    _activate(shared_nt, sh_math)
    assert baker.cache_selected_node(bpy.context, _tree=shared_nt, _chain=[(mat3.node_tree, grp_a)])
    assert shader_stats.analyze_material(mat3, force=True).stale_cache_count == 0
    grp_b.inputs["Val"].default_value = 0.75
    assert shader_stats.analyze_material(mat3, force=True).stale_cache_count == 1
    grp_b.inputs["Val"].default_value = 0.25
    grp_a.inputs["Val"].default_value = 0.75
    assert shader_stats.analyze_material(mat3, force=True).stale_cache_count == 1
    grp_a.inputs["Val"].default_value = 0.25
    grp_b.inputs["Val"].default_value = 0.75
    assert bpy.ops.bp.cache_refresh_all() == {"FINISHED"}
    assert shader_stats.analyze_material(mat3, force=True).stale_cache_count == 0
    assert grp_a.node_tree != grp_b.node_tree
    mean_a = float(_bake_output(o3, mat3, grp_a.outputs["Out"])[:, :, 0].mean())
    mean_b = float(_bake_output(o3, mat3, grp_b.outputs["Out"])[:, :, 0].mean())
    assert abs(mean_a - 0.25) < 0.03 and abs(mean_b - 0.75) < 0.03, (mean_a, mean_b)
    print("[PASS] GPT review regressions #190-#192 verified")


def run_tests():
    warnings.filterwarnings("error", category=DeprecationWarning, module=r"blend_painter_3d\b")
    addon = addon_utils.enable("blend_painter_3d", default_set=True)
    assert addon is not None
    prefs = context_utils.get_addon_preferences()
    assert prefs is not None
    try:
        with tempfile.TemporaryDirectory(prefix="bp_phase8_") as temp:
            directory = Path(temp)
            prefs.user_materials_dir = str(directory / "viewer_assets")
            test_viewer_and_rnm(directory)
            test_nested_solo(directory)
            test_live_curvature()
            test_decals(directory)
            test_freeze()
            test_cache_normal_refresh()
            test_step_bake(directory)
            test_slot_regressions()
            test_udim_normals_and_batch_density(directory)
            test_assets(directory, prefs)
            test_gpt_review_regressions(directory, prefs)
            test_gpt_review_round2_regressions(directory)
        print("[PASS] Phase 8 all checks succeeded!")
    finally:
        addon_utils.disable("blend_painter_3d", default_set=True)


if __name__ == "__main__":
    run_tests()
