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


def test_freeze_image_changes(directory):
    from unittest.mock import patch

    obj, mat, tree = _object_with_material("Freeze Painted Image")
    _configure_bake(directory, "color")
    layer = node_builders.instantiate_core_node(tree, "BP_LAYER")
    connections.connect_to_bsdf(tree, layer, tree.nodes["Principled BSDF"])
    nested = bpy.data.node_groups.new("Cache image fixture", "ShaderNodeTree")
    nested.interface.new_socket(name="Color", in_out="OUTPUT", socket_type="NodeSocketColor")
    output = nested.nodes.new("NodeGroupOutput")
    texture = nested.nodes.new("ShaderNodeTexImage")
    nested.links.new(texture.outputs["Color"], output.inputs["Color"])
    group = tree.nodes.new("ShaderNodeGroup")
    group.node_tree = nested
    tree.links.new(group.outputs["Color"], layer.inputs["Color"])
    source_path = directory / "cache-mask.png"
    _const_png(source_path, (0.2, 0.2, 0.2, 1))
    image = bpy.data.images.load(str(source_path))
    image.colorspace_settings.name = "Non-Color"
    texture.image = image
    _activate(tree, layer)
    assert baker.cache_selected_node(bpy.context)
    wrapper = tree.nodes.active

    def ui_count():
        shader_stats._UI_IMAGE_DIGESTS.clear()
        return shader_stats.analyze_material(mat, obj=obj, from_ui=True, _poll_images=True).stale_cache_count

    def baked_mean():
        source = wrapper.node_tree.nodes["BP_Cache_Source"].node_tree
        baked = next(node.image for node in source.nodes if node.type == "TEX_IMAGE")
        data = np.empty(len(baked.pixels), dtype=np.float32)
        baked.pixels.foreach_get(data)
        return data[::4].mean()

    assert ui_count() == 0
    group.name = "Renamed image group"
    texture.name = 'Renamed "image" node'
    assert ui_count() == 0
    disconnected = nested.nodes.new("ShaderNodeTexImage")
    disconnected.image = bpy.data.images.load(str(source_path), check_existing=False)
    disconnected.image.filepath = str(directory / "missing-disconnected-image.png")
    disconnected.image.reload()
    assert ui_count() == 0
    previous = baked_mean()
    for new_value in (0.5, 0.8):
        image.pixels.foreach_set(np.tile(np.array([new_value, new_value, new_value, 1], dtype=np.float32), 64))
        image.update()
        assert ui_count() == 1
        assert shader_stats.analyze_material(mat, obj=obj, from_ui=True).stale_cache_count == 1
        assert bpy.ops.bp.cache_refresh_all() == {"FINISHED"}
        assert ui_count() == 0
        current = baked_mean()
        assert current > previous + 0.1, (previous, current)
        previous = current

    _const_png(source_path, (0.1, 0.1, 0.1, 1))
    image.reload()
    assert ui_count() == 1
    with patch.object(baker, "cache_selected_node", return_value=False):
        assert not cache_management.manage_all_caches(bpy.context, refresh=True)
    assert ui_count() == 1 and baked_mean() == previous

    # Legacy image caches must request one explicit refresh.
    del wrapper.node_tree["bp_cache_sig_version"]
    assert ui_count() == 1
    assert bpy.ops.bp.cache_refresh_all() == {"FINISHED"}
    assert ui_count() == 0 and baked_mean() < previous - 0.1
    previous = baked_mean()
    bake_cache = baker.cache_selected_node

    def bake_then_lose_image(*args, **kwargs):
        result = bake_cache(*args, **kwargs)
        source_path.unlink()
        image.reload()
        return result

    with patch.object(baker, "cache_selected_node", side_effect=bake_then_lose_image):
        assert not cache_management.manage_all_caches(bpy.context, refresh=True)
    assert ui_count() == 1
    assert not cache_management.manage_all_caches(bpy.context, refresh=True)
    assert baked_mean() == previous
    _const_png(source_path, (0.1, 0.1, 0.1, 1))
    image.reload()
    assert ui_count() == 0

    file = directory / "smart-cache-reopen.blend"
    bpy.data.libraries.write(str(file), {obj})
    with bpy.data.libraries.load(str(file)) as (available, loaded):
        loaded.objects = [obj.name]
    loaded_obj = loaded.objects[0]
    assert shader_stats.analyze_material(loaded_obj.active_material, obj=loaded_obj).stale_cache_count == 0
    bpy.data.objects.remove(loaded_obj)

    before = obj.data.uv_layers.active.uv[0].vector.copy()
    obj.data.uv_layers.active.uv[0].vector.x += 0.125
    assert ui_count() == 1
    obj.data.uv_layers.active.uv[0].vector = before
    assert ui_count() == 0
    rgb = nested.nodes.new("ShaderNodeRGB")
    nested.links.new(rgb.outputs[0], output.inputs["Color"])
    assert ui_count() == 1
    print("[PASS] Smart Cache image paint, reload, rename, failed refresh, saved signature, UV and rewire")


def test_cache_live_udim():
    area = bpy.context.screen.areas[0]
    previous_type = area.type
    obj, mat, tree = _object_with_material("Freeze UDIM Image")
    bpy.context.scene.bp_props.map_size = "256"
    image = bpy.data.images.new("Cache UDIM fixture", 4, 4, tiled=True)
    image.tiles.new(1002)
    try:
        area.type = "IMAGE_EDITOR"
        area.spaces.active.image = image
        with bpy.context.temp_override(area=area):
            for index in (0, 1):
                image.tiles.active_index = index
                assert bpy.ops.image.tile_fill(color=(0.2, 0, 0, 1), width=4, height=4) == {"FINISHED"}

        texture = tree.nodes.new("ShaderNodeTexImage")
        texture.image = image
        tree.links.new(texture.outputs["Color"], tree.nodes["Principled BSDF"].inputs["Base Color"])
        _activate(tree, texture)
        assert baker.cache_selected_node(bpy.context)
        wrapper = tree.nodes.active
        state = (image.filepath_raw, image.file_format, image.is_dirty, image.tiles.active_index)
        assert not cache_management.stale_cache(wrapper)
        assert state == (image.filepath_raw, image.file_format, image.is_dirty, image.tiles.active_index)
        area.spaces.active.image = image
        with bpy.context.temp_override(area=area):
            assert image.tiles.active.number == 1002
            assert bpy.ops.image.tile_fill(color=(0.8, 0, 0, 1), width=4, height=4) == {"FINISHED"}
        # Tile Fill generates the new contents without marking the image dirty.
        # Set the paint dirty flag while preserving all pixels in tile 1001.
        image.pixels[0] = image.pixels[0]
        image.update()
        assert image.is_dirty
        assert cache_management.stale_cache(wrapper)
        assert bpy.ops.bp.cache_refresh_all() == {"FINISHED"}
        assert not cache_management.stale_cache(wrapper)
    finally:
        area.type = previous_type
    print("[PASS] Smart Cache detects unsaved changes on UDIM tile 1002")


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


def test_wave1_baker_regressions(directory):
    """Regression coverage for Wave 1 baker corruption, rollback, UDIM, muted shader & preset fixes."""
    # 1. UDIM WebP single-pass lossy parity (zero double-compression vs non-UDIM)
    w_obj, w_mat, w_tree = _object_with_material("Wave1WebP")
    w_bsdf = w_tree.nodes["Principled BSDF"]
    w_noise = w_tree.nodes.new("ShaderNodeTexNoise")
    w_noise.inputs["Scale"].default_value = 14.0
    w_noise.inputs["Detail"].default_value = 6.0
    w_tree.links.new(w_noise.outputs["Color"], w_bsdf.inputs["Base Color"])
    for o in list(bpy.context.selected_objects):
        o.select_set(False)
    w_obj.select_set(True)
    bpy.context.view_layer.objects.active = w_obj

    p_nu = _configure_bake(directory / "w1_webp_nu", "color")
    p_nu.bake_image_format = "WEBP"
    p_nu.bake_webp_quality = 70
    p_nu.udim_baking = False
    p_nu.udim_count = 1
    assert baker.run_pbr_bake(bpy.context), p_nu.baking_error
    p_ud = _configure_bake(directory / "w1_webp_ud", "color")
    p_ud.bake_image_format = "WEBP"
    p_ud.bake_webp_quality = 70
    p_ud.udim_baking = True
    p_ud.udim_count = 1
    assert baker.run_pbr_bake(bpy.context), p_ud.baking_error
    nu_bytes = (directory / "w1_webp_nu" / "Wave1WebP_Color.webp").read_bytes()
    ud_bytes = (directory / "w1_webp_ud" / "Wave1WebP_Color.1001.webp").read_bytes()
    assert nu_bytes == ud_bytes, f"Wave1 WebP UDIM double-compressed: {len(nu_bytes)} vs {len(ud_bytes)}"

    # 2. AO/Bevel Pre-Cache: Bevel Normal vector output NOT clamped, nested GROUP detected, unused BSDF branch skipped
    b_obj, b_mat, b_tree = _object_with_material("Wave1BevelPre", cube=True)
    b_bsdf = b_tree.nodes["Principled BSDF"]
    bev_ng = bpy.data.node_groups.new("Wave1BevelGrp", "ShaderNodeTree")
    bev_ng.interface.new_socket("Normal", in_out="OUTPUT", socket_type="NodeSocketVector")
    bev_n = bev_ng.nodes.new("ShaderNodeBevel")
    bev_n.inputs["Radius"].default_value = 0.05
    bev_out = bev_ng.nodes.new("NodeGroupOutput")
    bev_ng.links.new(bev_n.outputs["Normal"], bev_out.inputs["Normal"])
    bev_gn = b_tree.nodes.new("ShaderNodeGroup")
    bev_gn.node_tree = bev_ng
    b_tree.links.new(bev_gn.outputs["Normal"], b_bsdf.inputs["Normal"])

    # Nested AO group on Base Color only -> must be detected for Color, skipped for Roughness-only
    ao_in = bpy.data.node_groups.new("Wave1InnerAO", "ShaderNodeTree")
    ao_in.interface.new_socket("Val", in_out="OUTPUT", socket_type="NodeSocketFloat")
    ao_node = ao_in.nodes.new("ShaderNodeAmbientOcclusion")
    ao_in_out = ao_in.nodes.new("NodeGroupOutput")
    ao_in.links.new(ao_node.outputs["AO"], ao_in_out.inputs["Val"])
    ao_out_ng = bpy.data.node_groups.new("Wave1OuterAO", "ShaderNodeTree")
    ao_out_ng.interface.new_socket("Val", in_out="OUTPUT", socket_type="NodeSocketFloat")
    ao_sub = ao_out_ng.nodes.new("ShaderNodeGroup")
    ao_sub.node_tree = ao_in
    ao_out_gout = ao_out_ng.nodes.new("NodeGroupOutput")
    ao_out_ng.links.new(ao_sub.outputs["Val"], ao_out_gout.inputs["Val"])
    ao_gn = b_tree.nodes.new("ShaderNodeGroup")
    ao_gn.node_tree = ao_out_ng
    b_tree.links.new(ao_gn.outputs["Val"], b_bsdf.inputs["Base Color"])

    mat_out_b = baker._find_active_output(b_tree)
    ao_targets_all = baker._collect_reachable_ao_group_outputs(b_tree, mat_out_b)
    # Vector Normal output must NEVER be precached; nested scalar AO group MUST be detected
    assert all(sock.type != "VECTOR" for _, sock, _ in ao_targets_all), ao_targets_all
    assert any(gn == ao_gn for gn, _, _ in ao_targets_all), ao_targets_all
    ao_targets_rough = baker._collect_reachable_ao_group_outputs(b_tree, mat_out_b, active_channels={"Roughness"})
    assert ao_targets_rough == [], f"Unused Base Color AO should be skipped for Roughness bake: {ao_targets_rough}"

    # 3. Object name containing '.1001.' must publish BOTH UDIM tiles 1001 & 1002
    u_obj, u_mat, u_tree = _object_with_material("Asset.1001.Low")
    for o in list(bpy.context.selected_objects):
        o.select_set(False)
    u_obj.select_set(True)
    bpy.context.view_layer.objects.active = u_obj
    p_u = _configure_bake(directory / "w1_udim_name", "roughness")
    p_u.udim_baking = True
    p_u.udim_count = 2
    assert baker.run_pbr_bake(bpy.context), p_u.baking_error
    assert (directory / "w1_udim_name" / "Asset.1001.Low_Roughness.1001.png").is_file()
    assert (directory / "w1_udim_name" / "Asset.1001.Low_Roughness.1002.png").is_file()

    # 4. Rollback preserves original baked material on Obj1 when Obj2 fails assignment (non-consolidated!)
    r1, rm1, _ = _object_with_material("Wave1RB1")
    r2, rm2, _ = _object_with_material("Wave1RB2")
    for o in list(bpy.context.selected_objects):
        o.select_set(False)
    r1.select_set(True)
    r2.select_set(True)
    bpy.context.view_layer.objects.active = r1
    p_rb = _configure_bake(directory / "w1_rb_1", "roughness")
    p_rb.udim_baking = False
    p_rb.udim_count = 1
    p_rb.bake_auto_set = True
    p_rb.bake_consolidate_slots = False
    assert baker.run_pbr_bake(bpy.context), p_rb.baking_error
    orig_baked_1 = r1.active_material
    assert orig_baked_1.get("bp_is_baked")

    p_rb.bake_output_dir = str(directory / "w1_rb_2")
    (directory / "w1_rb_2").mkdir()
    orig_assign = baker._assign_baked_material
    calls = [0]

    def _fail_second(*args, **kwargs):
        calls[0] += 1
        if calls[0] == 2:
            raise RuntimeError("Simulated assign failure")
        return orig_assign(*args, **kwargs)

    baker._assign_baked_material = _fail_second
    try:
        assert not baker.run_pbr_bake(bpy.context)
    finally:
        baker._assign_baked_material = orig_assign
    assert calls[0] == 2
    assert r1.active_material == orig_baked_1, f"Rollback lost original baked mat: {r1.active_material}"

    # 5. Reuse Image rolls back pixels, filepath, and colorspace on post-publish assign failure
    ri_obj, ri_mat, ri_tree = _object_with_material("Wave1ReuseRB")
    ri_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.88
    for o in list(bpy.context.selected_objects):
        o.select_set(False)
    ri_obj.select_set(True)
    bpy.context.view_layer.objects.active = ri_obj
    reuse_im = bpy.data.images.new("Wave1ReuseImg", width=256, height=256)
    reuse_im.colorspace_settings.name = "sRGB"
    reuse_im.filepath_raw = str(directory / "orig_reuse.png")
    orig_px = np.tile(np.array([51.0 / 255.0, 102.0 / 255.0, 153.0 / 255.0, 1.0], dtype=np.float32), 256 * 256)
    reuse_im.pixels.foreach_set(orig_px)
    p_ri = _configure_bake(directory / "w1_reuse_rb", "roughness")
    p_ri.udim_baking = False
    p_ri.udim_count = 1
    p_ri.bake_auto_set = True
    p_ri.bake_in_image = reuse_im
    orig_assign2 = baker._assign_baked_material
    ri_assign_calls = [0]

    def _fail_reuse_assign(*args, **kwargs):
        ri_assign_calls[0] += 1
        raise RuntimeError("Fail after reuse commit")

    baker._assign_baked_material = _fail_reuse_assign
    try:
        assert not baker.run_pbr_bake(bpy.context)
    finally:
        baker._assign_baked_material = orig_assign2
        p_ri.bake_in_image = None
    assert ri_assign_calls[0] == 1, "Expected assign failure to run after reuse image commit"
    assert reuse_im.filepath_raw == str(directory / "orig_reuse.png")
    assert reuse_im.colorspace_settings.name == "sRGB"
    after_px = np.empty(256 * 256 * 4, dtype=np.float32)
    reuse_im.pixels.foreach_get(after_px)
    assert np.max(np.abs(after_px - orig_px)) < 1e-3, float(np.max(np.abs(after_px - orig_px)))

    # 6. Muted MIX_SHADER & BSDF, non-MIX blend_type Fac=1, consolidated multi-slot & solo preview detection
    m_obj, m_mat, m_tree = _object_with_material("Wave1Mute")
    m_bsdf = m_tree.nodes["Principled BSDF"]
    m_bsdf.inputs["Roughness"].default_value = 0.22
    m_em = m_tree.nodes.new("ShaderNodeEmission")
    m_em.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    m_em.inputs["Strength"].default_value = 5.0
    m_mix = m_tree.nodes.new("ShaderNodeMixShader")
    m_mix.inputs[0].default_value = 1.0
    m_tree.links.new(m_bsdf.outputs["BSDF"], m_mix.inputs[1])
    m_tree.links.new(m_em.outputs["Emission"], m_mix.inputs[2])
    m_tree.links.new(m_mix.outputs["Shader"], m_tree.nodes["Material Output"].inputs["Surface"])
    m_mix.mute = True
    feats_muted = bake_presets.analyze_material_export_features(m_mat, force=True)
    assert not feats_muted.has_emission, f"Muted MIX_SHADER should bypass to BSDF: {feats_muted}"

    for o in list(bpy.context.selected_objects):
        o.select_set(False)
    m_obj.select_set(True)
    bpy.context.view_layer.objects.active = m_obj
    p_mu = _configure_bake(directory / "w1_mute", "roughness")
    assert baker.run_pbr_bake(bpy.context), p_mu.baking_error
    r_im = bpy.data.images.load(str(directory / "w1_mute" / "Wave1Mute_Roughness.png"), check_existing=False)
    try:
        r_im.colorspace_settings.name = "Non-Color"
        r_px = np.empty(r_im.size[0] * r_im.size[1] * 4, dtype=np.float32)
        r_im.pixels.foreach_get(r_px)
        assert abs(float(r_px[0::4].mean()) - 0.22) < 0.03, float(r_px[0::4].mean())
    finally:
        bpy.data.images.remove(r_im, do_unlink=True)

    # Non-MIX blend mode MULTIPLY(0, 1, Fac=1) must detect Alpha, ADD(1, 0, Fac=1) must detect Emission
    bm_mat = bpy.data.materials.new("Wave1BlendDetect")
    bm_tree = context_utils.ensure_material_node_tree(bm_mat)
    bm_bsdf = bm_tree.nodes["Principled BSDF"]
    mul_mix = bm_tree.nodes.new("ShaderNodeMix")
    mul_mix.data_type = "RGBA"
    mul_mix.blend_type = "MULTIPLY"
    mf, ma, mb, mr = node_builders.mix_sockets(mul_mix)
    mf.default_value = 1.0
    ma.default_value = (0.0, 0.0, 0.0, 1.0)
    mb.default_value = (1.0, 1.0, 1.0, 1.0)
    bm_tree.links.new(mr, bm_bsdf.inputs["Alpha"])
    add_mix = bm_tree.nodes.new("ShaderNodeMix")
    add_mix.data_type = "RGBA"
    add_mix.blend_type = "ADD"
    af, aa, ab, ar = node_builders.mix_sockets(add_mix)
    af.default_value = 1.0
    aa.default_value = (1.0, 1.0, 1.0, 1.0)
    ab.default_value = (0.0, 0.0, 0.0, 1.0)
    bm_bsdf.inputs["Emission Strength"].default_value = 2.0
    bm_tree.links.new(ar, bm_bsdf.inputs["Emission Color"])
    feats_bm = bake_presets.analyze_material_export_features(bm_mat, force=True)
    assert feats_bm.has_alpha and feats_bm.has_emission, feats_bm

    # Active Solo preview must NOT cause false Emission detection
    s_obj, s_mat, s_tree = _object_with_material("Wave1SoloDetect")
    s_val = s_tree.nodes.new("ShaderNodeValue")
    s_val.outputs[0].default_value = 0.5
    assert node_viewer.set_preview(bpy.context, "SOLO", node=s_val, _mat=s_mat, _edit_tree=s_tree)
    try:
        feats_solo = bake_presets.analyze_material_export_features(s_mat, force=True)
        assert not feats_solo.has_emission, f"Solo preview caused false Emission detection: {feats_solo}"
    finally:
        node_viewer.restore_solo_preview(s_mat)

    # 7. ORM pack_res promotion when embed_alpha_in_color=True matches {res} filename
    p_orm = _configure_bake(directory / "w1_orm_res", "color")
    p_orm.bake_per_object_auto_res = False
    p_orm.udim_baking = False
    p_orm.udim_count = 1
    p_orm.map_size = "512"
    p_orm.bake_half_res_grayscale = True
    p_orm.bake_make_alpha = True
    p_orm.bake_pack_alpha_in_color = True
    p_orm.bake_combine_channels = True
    p_orm.bake_red_channel = "roughness"
    p_orm.bake_green_channel = "metallic"
    p_orm.bake_blue_channel = "alpha"
    p_orm.bake_alpha_channel = "none"
    p_orm.bake_name_template = "{obj}_{map}_{res}"
    for o in list(bpy.context.selected_objects):
        o.select_set(False)
    s_obj.select_set(True)
    bpy.context.view_layer.objects.active = s_obj
    try:
        assert baker.run_pbr_bake(bpy.context), p_orm.baking_error
        orm_512 = list((directory / "w1_orm_res").glob("Wave1SoloDetect_*_512.png"))
        assert any("R-roughness" in f.name for f in orm_512), [f.name for f in (directory / "w1_orm_res").glob("*")]
    finally:
        p_orm.bake_name_template = "{obj}_{map}"

    print("[PASS] Wave 1 baker regressions verified!")


def test_wave2_ui_perf_regressions(directory):
    import bmesh
    from blend_painter_3d.core import color_attributes

    # 1. _recommended_resolution caches & invalidates on scale / mesh epoch
    obj, mat, tree = _object_with_material("Wave2ResCache", cube=True)
    baker.invalidate_resolution_cache()
    r1 = baker._recommended_resolution(obj, 1024)
    assert len(baker._RES_CACHE) >= 1
    r2 = baker._recommended_resolution(obj, 1024)
    assert r1 == r2
    obj.scale = (4.0, 4.0, 4.0)
    r3 = baker._recommended_resolution(obj, 1024)
    assert r3 >= r1
    prev_len = len(baker._RES_CACHE)
    shader_stats.bump_mesh_epoch()
    r4 = baker._recommended_resolution(obj, 1024)
    assert r4 == r3 and len(baker._RES_CACHE) > prev_len
    baker.invalidate_resolution_cache()
    assert len(baker._RES_CACHE) == 0

    # 2. shader_stats: stray OUTPUT_MATERIAL inside a NodeGroup still hashes & updates,
    #    from_ui=True caches per epoch, and cached report is not mutated in place
    ng = bpy.data.node_groups.new("Wave2StrayOutGrp", "ShaderNodeTree")
    ng.interface.new_socket("Out", in_out="OUTPUT", socket_type="NodeSocketVector")
    g_out = ng.nodes.new("NodeGroupOutput")
    g_bump = ng.nodes.new("ShaderNodeBump")
    g_bump.inputs["Strength"].default_value = 0.0
    ng.links.new(g_bump.outputs["Normal"], g_out.inputs["Out"])
    # Stray pasted OUTPUT_MATERIAL inside the group!
    ng.nodes.new("ShaderNodeOutputMaterial")

    grp_node = tree.nodes.new("ShaderNodeGroup")
    grp_node.node_tree = ng
    bsdf = tree.nodes["Principled BSDF"]
    tree.links.new(grp_node.outputs["Out"], bsdf.inputs["Normal"])

    rep0 = shader_stats.analyze_material(mat, force=True)
    assert rep0.bump_nodes == 0, f"Bump strength=0 should not count as active bump: {rep0}"
    g_bump.inputs["Strength"].default_value = 0.75
    rep1 = shader_stats.analyze_material(mat)
    assert rep1.bump_nodes == 1, f"Stray OUTPUT_MATERIAL in group broke signature invalidation: {rep1}"

    # from_ui=True caches until tree epoch bumps
    rep_ui_a = shader_stats.analyze_material(mat, obj=obj, from_ui=True)
    g_bump.inputs["Strength"].default_value = 0.0
    rep_ui_cached = shader_stats.analyze_material(mat, obj=obj, from_ui=True)
    assert rep_ui_cached.bump_nodes == rep_ui_a.bump_nodes
    shader_stats.bump_tree_epoch()
    rep_ui_b = shader_stats.analyze_material(mat, obj=obj, from_ui=True)
    assert rep_ui_b.bump_nodes == 0

    # Cached base report must not be mutated in place by stale_cache_count
    cache_src_ng = bpy.data.node_groups.new("Wave2CacheSrc", "ShaderNodeTree")
    cache_src_ng["bp_is_cache_inner"] = True
    cache_wrap_ng = bpy.data.node_groups.new("Wave2CacheWrap", "ShaderNodeTree")
    cache_wrap_ng["bp_is_cache_wrapper"] = True
    cache_wrap_ng["bp_cache_uv_sig"] = "old_uv_sig"
    cache_wrap_ng.interface.new_socket("Color", in_out="OUTPUT", socket_type="NodeSocketColor")
    cw_src = cache_wrap_ng.nodes.new("ShaderNodeGroup")
    cw_src.name = "BP_Cache_Source"
    cw_src.node_tree = cache_src_ng
    cw_out = cache_wrap_ng.nodes.new("NodeGroupOutput")
    cw_img = cache_wrap_ng.nodes.new("ShaderNodeTexImage")
    cache_wrap_ng.links.new(cw_img.outputs["Color"], cw_out.inputs["Color"])
    cache_node = tree.nodes.new("ShaderNodeGroup")
    cache_node.node_tree = cache_wrap_ng
    cache_node["bp_is_cache"] = True
    tree.links.new(cache_node.outputs["Color"], bsdf.inputs["Base Color"])
    shader_stats.bump_tree_epoch()
    rep_with_obj = shader_stats.analyze_material(mat, obj=obj, force=True)
    assert rep_with_obj.cache_count == 1 and rep_with_obj.stale_cache_count == 1, rep_with_obj
    base_cached = shader_stats._STATS_CACHE[tree.as_pointer()][1]
    assert base_cached.cache_count == 0 and base_cached.stale_cache_count == 0, f"Cached report mutated in place: {base_cached}"
    assert rep_with_obj is not base_cached

    # 3. curvature.is_curvature_stale(..., from_ui=True) does not mutate BMVert.index in Edit Mode
    c_obj, _c_mat, _c_tree = _object_with_material("Wave2CurvEdit", cube=True)
    for o in list(bpy.context.selected_objects):
        o.select_set(False)
    c_obj.select_set(True)
    bpy.context.view_layer.objects.active = c_obj
    curvature.bake_curvature_attributes(c_obj)
    assert not curvature.is_curvature_stale(c_obj, from_ui=True)
    bpy.ops.object.mode_set(mode="EDIT")
    try:
        bm = bmesh.from_edit_mesh(c_obj.data)
        bm.verts.ensure_lookup_table()
        bm.verts[0].index = 999
        curvature.invalidate_curvature_cache()
        assert not curvature.is_curvature_stale(c_obj, from_ui=True)
        assert bm.verts[0].index == 999, "is_curvature_stale(from_ui=True) mutated BMVert.index!"
        # Cache hit on repeat UI call
        assert c_obj.data.as_pointer() in curvature._STALE_UI_CACHE
        bm.verts[0].co.x += 1.5
        shader_stats.bump_mesh_epoch()
        assert curvature.is_curvature_stale(c_obj, from_ui=True)
    finally:
        bpy.ops.object.mode_set(mode="OBJECT")

    # 4. cache_management.uv_signature prefers active_render UV layer
    uv_obj, _uv_mat, _uv_tree = _object_with_material("Wave2UVRender", cube=True)
    uv_a = uv_obj.data.uv_layers[0]
    uv_b = uv_obj.data.uv_layers.new(name="RenderUV")
    for lp in uv_b.data:
        lp.uv = (lp.uv[0] * 0.5 + 0.25, lp.uv[1] * 0.5 + 0.25)
    uv_a.active_render = True
    uv_b.active_render = False
    uv_obj.data.uv_layers.active = uv_b
    sig_render_a = cache_management.uv_signature(uv_obj)
    uv_a.active_render = False
    uv_b.active_render = True
    sig_render_b = cache_management.uv_signature(uv_obj)
    assert sig_render_a != sig_render_b, "uv_signature must follow active_render UV layer"

    # 5. color_attributes handler moved to depsgraph_update_post & skips unrelated updates
    assert color_attributes.sync_color_mask_alphas in bpy.app.handlers.depsgraph_update_post
    assert color_attributes.sync_color_mask_alphas not in bpy.app.handlers.depsgraph_update_pre
    color_attributes.sync_color_mask_alphas(bpy.context.scene, None)
    assert color_attributes._TRACKED_TREES_VALID
    class _DummyDepsgraph:
        def id_type_updated(self, id_type):
            return id_type == "MESH"
    color_attributes.sync_color_mask_alphas(bpy.context.scene, _DummyDepsgraph())
    assert color_attributes._TRACKED_TREES_VALID

    # 6. layer_presets.list_layer_presets caching & invalidation
    layer_presets.invalidate_layer_preset_cache()
    gen0 = layer_presets._LAYER_CACHE_GEN
    lp1 = layer_presets.list_layer_presets(bpy.context)
    gen1 = layer_presets._LAYER_CACHE_GEN
    lp2 = layer_presets.list_layer_presets(bpy.context)
    assert lp1 == lp2 and layer_presets._LAYER_CACHE_GEN == gen1 and gen1 >= gen0
    layer_presets.invalidate_layer_preset_cache()
    assert layer_presets._LAYER_CACHE_GEN == gen1 + 1

    # 7. node_viewer: deleted material cleans up shared group temp sockets,
    #    concurrent shared temp NodeGroupOutput stays alive until last preview restores,
    #    and undo handler no-ops when unused.
    shared_ng = bpy.data.node_groups.new("Wave2SharedSoloNG", "ShaderNodeTree")
    v1 = shared_ng.nodes.new("ShaderNodeValue")
    v1.outputs[0].default_value = 0.25
    v2 = shared_ng.nodes.new("ShaderNodeValue")
    v2.outputs[0].default_value = 0.75
    assert not any(n.type == "GROUP_OUTPUT" for n in shared_ng.nodes)

    _oa, mat_a, tree_a = _object_with_material("Wave2SoloA")
    ga = tree_a.nodes.new("ShaderNodeGroup")
    ga.node_tree = shared_ng
    _ob, mat_b, tree_b = _object_with_material("Wave2SoloB")
    gb = tree_b.nodes.new("ShaderNodeGroup")
    gb.node_tree = shared_ng

    assert node_viewer.set_preview(bpy.context, "SOLO", node=v1, _mat=mat_a, _edit_tree=shared_ng, _chain=[(tree_a, ga)])
    assert node_viewer.set_preview(bpy.context, "SOLO", node=v2, _mat=mat_b, _edit_tree=shared_ng, _chain=[(tree_b, gb)])
    assert any(n.type == "GROUP_OUTPUT" for n in shared_ng.nodes)
    # Restore A while B is still active: temp GroupOutput must remain for B
    assert node_viewer.restore_solo_preview(mat_a)
    assert any(n.type == "GROUP_OUTPUT" for n in shared_ng.nodes), "Restoring Mat A broke Mat B's shared GroupOutput!"
    # Now delete Mat B while solo is active, then call restore_all_solo_previews
    bpy.data.materials.remove(mat_b, do_unlink=True)
    node_viewer.restore_all_solo_previews()
    assert not any(n.type == "GROUP_OUTPUT" for n in shared_ng.nodes), "Shared temp GroupOutput leaked after Mat B deletion!"
    assert not any(
        getattr(it, "item_type", "") == "SOCKET" and it.name == node_viewer._TEMP_IFACE_NAME
        for it in shared_ng.interface.items_tree
    ), "Temp interface socket leaked in shared_ng after Mat B deletion!"

    # Undo snapshot fast-path when unused in session
    node_viewer._EVER_USED_IN_SESSION = False
    decoy = tree_a.nodes.new("NodeReroute")
    decoy[node_viewer._TEMP_NODE] = True
    node_viewer._restore_undo_snapshot()
    assert decoy.name in tree_a.nodes, "Undo handler should skip full-scene scan when unused in session"
    tree_a.nodes.remove(decoy)

    print("[PASS] Wave 2 UI & performance regressions verified!")


def test_wave3_presets_and_library_regressions(directory, prefs):
    import struct
    from blend_painter_3d.core import asset_library, library_loader

    # 1. Toggling _AUX_BAKE_PROP_KEYS on a fresh scene preserves non-CUSTOM default preset
    saved_preset = prefs.default_bake_preset
    saved_size = prefs.default_map_size
    sc_aux = bpy.data.scenes.new("Wave3AuxPresetScene")
    try:
        prefs.default_bake_preset = "UNREAL"
        prefs.default_map_size = "4096"
        assert sc_aux.bp_props.bake_engine_preset == "UNREAL"
        assert sc_aux.bp_props.map_size == "4096"
        sc_aux.bp_props.bake_use_gpu = False
        sc_aux.bp_props.udim_baking = True
        assert sc_aux.bp_props.bake_engine_preset == "UNREAL", (
            f"Aux prop toggle clobbered UNREAL preset to {sc_aux.bp_props.bake_engine_preset}"
        )
        assert sc_aux.bp_props.map_size == "4096", f"Aux prop toggle clobbered 4096 to {sc_aux.bp_props.map_size}"
        # Now changing prefs must NOT alter the frozen scene
        prefs.default_bake_preset = "UNITY_URP"
        prefs.default_map_size = "1024"
        assert sc_aux.bp_props.bake_engine_preset == "UNREAL"
        assert sc_aux.bp_props.map_size == "4096"
    finally:
        prefs.default_bake_preset = saved_preset
        prefs.default_map_size = saved_size
        bpy.data.scenes.remove(sc_aux)

    # 2. user_materials: clean datablock name (no .001), nested group/image zero leaks,
    #    thumbnail failure fallback, untrusted JSON id ignored, multi-scene filter isolation
    saved_lib_dir = prefs.user_materials_dir
    w3_dir = directory / "wave3_user_mats"
    w3_dir.mkdir(parents=True, exist_ok=True)
    prefs.user_materials_dir = str(w3_dir)
    user_materials.invalidate_user_material_cache()
    layer_presets.invalidate_layer_preset_cache()
    try:
        obj, mat, tree = _object_with_material("Wave3CleanMat")
        inner_ng = bpy.data.node_groups.new("Wave3InnerNG", "ShaderNodeTree")
        inner_ng.interface.new_socket("Out", in_out="OUTPUT", socket_type="NodeSocketColor")
        ig_out = inner_ng.nodes.new("NodeGroupOutput")
        ig_tex = inner_ng.nodes.new("ShaderNodeTexImage")
        dirty_im = bpy.data.images.new("Wave3DirtyTex", 16, 16)
        dirty_im.pixels.foreach_set(np.full(16 * 16 * 4, 0.5, dtype=np.float32))
        ig_tex.image = dirty_im
        inner_ng.links.new(ig_tex.outputs["Color"], ig_out.inputs["Out"])

        outer_ng = bpy.data.node_groups.new("Wave3OuterNG", "ShaderNodeTree")
        outer_ng.interface.new_socket("Out", in_out="OUTPUT", socket_type="NodeSocketColor")
        og_out = outer_ng.nodes.new("NodeGroupOutput")
        og_in = outer_ng.nodes.new("ShaderNodeGroup")
        og_in.node_tree = inner_ng
        outer_ng.links.new(og_in.outputs["Out"], og_out.inputs["Out"])

        top_g = tree.nodes.new("ShaderNodeGroup")
        top_g.node_tree = outer_ng
        tree.links.new(top_g.outputs["Out"], tree.nodes["Principled BSDF"].inputs["Base Color"])

        ng_before = set(bpy.data.node_groups.keys())
        im_before = set(bpy.data.images.keys())
        entry = user_materials.save_user_material(
            mat, name=mat.name, category="METAL", tags="steel", render_thumbnail=False, context=bpy.context,
        )
        assert entry.datablock_name == "Wave3CleanMat", f"Unexpected .001 datablock suffix: {entry.datablock_name}"
        assert mat.name == "Wave3CleanMat"
        assert set(bpy.data.node_groups.keys()) == ng_before, (
            f"Leaked temp node groups: {set(bpy.data.node_groups.keys()) - ng_before}"
        )
        assert set(bpy.data.images.keys()) == im_before, (
            f"Leaked temp images: {set(bpy.data.images.keys()) - im_before}"
        )

        # Thumbnail render failure must NOT raise FileNotFoundError
        orig_render_thumb = user_materials.render_material_thumbnail
        user_materials.render_material_thumbnail = lambda *a, **k: False
        try:
            entry_nothumb = user_materials.save_user_material(
                mat, name="Wave3NoThumb", category="METAL", render_thumbnail=True, context=bpy.context,
            )
            assert entry_nothumb.blend_path.is_file() and entry_nothumb.meta_path.is_file()
        finally:
            user_materials.render_material_thumbnail = orig_render_thumb

        # Untrusted JSON "id" must NEVER override filename stem
        tampered = json.loads(entry_nothumb.meta_path.read_text(encoding="utf-8"))
        tampered["id"] = "../../evil_id"
        entry_nothumb.meta_path.write_text(json.dumps(tampered), encoding="utf-8")
        user_materials.invalidate_user_material_cache()
        scanned = {e.slug: e for e in user_materials.scan_user_materials(bpy.context, force=True)}
        assert "../../evil_id" not in scanned
        assert entry_nothumb.slug in scanned

        # Multi-scene filter isolation: get_filtered_user_material_items uses _self props
        sc_other = bpy.data.scenes.new("Wave3OtherScene")
        try:
            bpy.context.scene.bp_props.user_mat_search = "Wave3CleanMat"
            sc_other.bp_props.user_mat_search = "Wave3NoThumb"
            items_other = user_materials.get_filtered_user_material_items(sc_other.bp_props, bpy.context)
            assert [it[0] for it in items_other] == [entry_nothumb.slug], items_other
        finally:
            bpy.context.scene.bp_props.user_mat_search = ""
            bpy.data.scenes.remove(sc_other)

        # 3. Layer preset: active search filter during Save, Delete revalidation, _unpack_group edge cases
        bpy.context.view_layer.objects.active = obj
        layer_node = node_builders.instantiate_core_node(tree, "BP_LAYER")
        _activate(tree, layer_node)
        bpy.context.scene.bp_props.user_layer_search = "zzznomatch"
        res_save = bpy.ops.bp.save_layer_preset(preset_name="Wave3LayerPreset")
        assert res_save == {"FINISHED"}
        assert bpy.context.scene.bp_props.user_layer_search == ""
        assert bpy.context.scene.bp_props.user_layer_active_item != "__NONE__"
        assert bpy.ops.bp.delete_layer_preset() == {"FINISHED"}
        assert bpy.context.scene.bp_props.user_layer_active_item == "__NONE__"

        # _unpack_group: multiple GROUP_INPUTs & unlinked GROUP_OUTPUT (root is None)
        u_grp = bpy.data.node_groups.new("Wave3UnpackMultiIn", "ShaderNodeTree")
        u_grp.interface.new_socket("A", in_out="INPUT", socket_type="NodeSocketFloat")
        u_grp.interface.new_socket("B", in_out="INPUT", socket_type="NodeSocketFloat")
        u_grp.interface.new_socket("Out", in_out="OUTPUT", socket_type="NodeSocketFloat")
        gi1 = u_grp.nodes.new("NodeGroupInput")
        gi2 = u_grp.nodes.new("NodeGroupInput")
        u_math = u_grp.nodes.new("ShaderNodeMath")
        u_math.operation = "ADD"
        u_grp.links.new(gi1.outputs["A"], u_math.inputs[0])
        u_grp.links.new(gi2.outputs["B"], u_math.inputs[1])
        u_gout = u_grp.nodes.new("NodeGroupOutput")
        # Intentionally leave u_gout unlinked so root is None!
        u_node = tree.nodes.new("ShaderNodeGroup")
        u_node.node_tree = u_grp
        u_node.inputs["A"].default_value = 0.25
        u_node.inputs["B"].default_value = 0.75
        unpacked = layer_presets._unpack_group(tree, u_node, u_grp, "UnpackedTest")
        assert unpacked is not None and unpacked.type == "MATH", unpacked
        assert abs(unpacked.inputs[0].default_value - 0.25) < 1e-5
        assert abs(unpacked.inputs[1].default_value - 0.75) < 1e-5

        # 4. library_loader & node_ops: reject non-ShaderNodeTree, allow BP_* external group,
        #    fake_user duplicate cleanup, single_user zero orphan, strengthened hash
        ext_dir = directory / "wave3_ext_lib"
        ext_dir.mkdir(parents=True, exist_ok=True)
        ext_blend = ext_dir / "ext_pack.blend"
        gn_bad = bpy.data.node_groups.new("BadGeoTree", "GeometryNodeTree")
        sh_bp = bpy.data.node_groups.new("BP_ExternalCustom", "ShaderNodeTree")
        sh_bp.interface.new_socket("Value", in_out="OUTPUT", socket_type="NodeSocketFloat")
        sh_val = sh_bp.nodes.new("ShaderNodeValue")
        sh_val.outputs[0].default_value = 0.42
        sh_out = sh_bp.nodes.new("NodeGroupOutput")
        sh_bp.links.new(sh_val.outputs[0], sh_out.inputs["Value"])
        bpy.data.libraries.write(str(ext_blend), {gn_bad, sh_bp}, fake_user=True)
        bpy.data.node_groups.remove(gn_bad, do_unlink=True)
        bpy.data.node_groups.remove(sh_bp, do_unlink=True)

        saved_ext_dir = prefs.node_library_dir
        prefs.node_library_dir = str(ext_dir)
        previews.invalidate_library_cache()
        try:
            # Non-ShaderNodeTree rejected without leaking datablocks
            before_ng_ext = set(bpy.data.node_groups.keys())
            rejected = False
            try:
                library_loader.load_node_group_datablock("BadGeoTree")
            except ValueError:
                rejected = True
            assert rejected, "GeometryNodeTree from external library should be rejected"
            assert set(bpy.data.node_groups.keys()) == before_ng_ext

            # BP_* external group works via bp.add_node(node_name=..., from_library=True)
            assert bpy.ops.bp.add_node(node_name="BP_ExternalCustom", from_library=True) == {"FINISHED"}
            assert tree.nodes.active is not None and tree.nodes.active.node_tree.name.startswith("BP_ExternalCustom")

            # single_user first load leaves zero orphaned copies
            ng_su_before = set(bpy.data.node_groups.keys())
            su_tree = library_loader.load_node_group_datablock("BP Grunge", single_user=True)
            new_su = [bpy.data.node_groups[k] for k in (set(bpy.data.node_groups.keys()) - ng_su_before)]
            assert su_tree in new_su
            orphans = [g for g in new_su if g != su_tree and g.get("bp_library_group") == "BP Grunge"]
            assert not orphans, f"single_user first load left orphan: {orphans}"
            bpy.data.node_groups.remove(su_tree, do_unlink=True)

            # _compute_library_group_hash detects uv_map & object changes
            h_ng = bpy.data.node_groups.new("Wave3HashNG", "ShaderNodeTree")
            uv_n = h_ng.nodes.new("ShaderNodeUVMap")
            uv_n.uv_map = "UVMap"
            tc_n = h_ng.nodes.new("ShaderNodeTexCoord")
            h1 = library_loader._compute_library_group_hash(h_ng)
            uv_n.uv_map = "UVMap_B"
            h2 = library_loader._compute_library_group_hash(h_ng)
            assert h1 != h2, "uv_map change must invalidate library group hash"
            tc_n.object = obj
            h3 = library_loader._compute_library_group_hash(h_ng)
            assert h2 != h3, "TexCoord.object change must invalidate library group hash"
            bpy.data.node_groups.remove(h_ng, do_unlink=True)

            # 5. previews: block path traversal in index.json, reject oversized/corrupt BIP2, stable category indices
            ext_thumbs = ext_dir / "thumbnails"
            ext_thumbs.mkdir(exist_ok=True)
            secret_png = directory / "outside_secret.png"
            secret_png.write_bytes(b"not_for_index")
            (ext_thumbs / "index.json").write_text(
                json.dumps({"entries": [{"category": "shaders", "name": "EvilNode", "blob": "../../outside_secret.png"}]}),
                encoding="utf-8",
            )
            previews.invalidate_library_cache()
            idx_entries = previews.scan_thumbnail_index(force=True)
            assert not any(nm == "EvilNode" for _c, nm, _p in idx_entries), "Path traversal in index.json was not blocked!"

            bad_bip = ext_thumbs / "oversized.bip"
            bad_bip.write_bytes(b"BIP2" + struct.pack(">BHHI", 1, 60000, 60000, 4) + b"xxxx")
            assert previews._read_bip2(bad_bip) is None

            from blend_painter_3d.constants import LIBRARY_CATEGORIES

            cats_all = {cid: num for cid, _l, _d, _i, num in previews.get_category_enum_items(None, bpy.context)}
            toggle_attr = f"cat_{LIBRARY_CATEGORIES[0][0]}"
            old_cat_flag = getattr(prefs, toggle_attr)
            try:
                setattr(prefs, toggle_attr, not old_cat_flag)
                cats_sub = {cid: num for cid, _l, _d, _i, num in previews.get_category_enum_items(None, bpy.context)}
                for cid, num in cats_sub.items():
                    if cid in cats_all:
                        assert cats_all[cid] == num, f"Category {cid} shifted enum index {cats_all[cid]} -> {num}"
            finally:
                setattr(prefs, toggle_attr, old_cat_flag)
        finally:
            prefs.node_library_dir = saved_ext_dir
            previews.invalidate_library_cache()

        # 6. asset_library.write_catalogs repairs empty/whitespace-only blender_assets.cats.txt
        cat_dir = directory / "wave3_cats"
        cat_dir.mkdir(exist_ok=True)
        cat_file = cat_dir / "blender_assets.cats.txt"
        cat_file.write_text("   \n\t\n", encoding="utf-8")
        asset_library.write_catalogs(cat_dir)
        cat_text = cat_file.read_text(encoding="utf-8")
        assert cat_text.startswith("VERSION 1\n"), f"Empty cats file missing VERSION 1 header: {cat_text!r}"
    finally:
        prefs.user_materials_dir = saved_lib_dir
        user_materials.invalidate_user_material_cache()
        layer_presets.invalidate_layer_preset_cache()

    print("[PASS] Wave 3 presets, user materials & library regressions verified!")


def test_wave4_cache_decals_masks_regressions(directory):
    from types import SimpleNamespace
    from blend_painter_3d.core import preview_engine, streaks
    from blend_painter_3d.ui import pie_menu

    # 1. _collect_material_udim_tiles: u=10.05 clamps to col 9 (tile 1010) & v=950 rejected
    u_obj, u_mat, u_tree = _object_with_material("Wave4UdimClamp")
    uv = u_obj.data.uv_layers.active
    for lp in uv.data:
        lp.uv = (10.05, 0.5)
    tiles, err = baker._collect_material_udim_tiles(u_obj, u_mat)
    assert err is None and tiles == [1010], (tiles, err)
    for lp in uv.data:
        lp.uv = (0.5, 950.0)
    tiles2, err2 = baker._collect_material_udim_tiles(u_obj, u_mat)
    assert tiles2 is None and err2 is not None, (tiles2, err2)
    for lp in uv.data:
        lp.uv = (0.5, 0.5)

    # 2. cache_selected_node rolls back cloned shared parent groups on bake failure
    shared_parent = bpy.data.node_groups.new("Wave4SharedParent", "ShaderNodeTree")
    shared_parent.interface.new_socket("Out", in_out="OUTPUT", socket_type="NodeSocketColor")
    sp_noise = shared_parent.nodes.new("ShaderNodeTexNoise")
    sp_out = shared_parent.nodes.new("NodeGroupOutput")
    shared_parent.links.new(sp_noise.outputs["Color"], sp_out.inputs["Out"])
    g1 = u_tree.nodes.new("ShaderNodeGroup")
    g1.node_tree = shared_parent
    g2 = u_tree.nodes.new("ShaderNodeGroup")
    g2.node_tree = shared_parent
    u_tree.links.new(g1.outputs["Out"], u_tree.nodes["Principled BSDF"].inputs["Base Color"])
    shared_parent.nodes.active = sp_noise
    sp_noise.select = True
    bpy.context.view_layer.objects.active = u_obj
    ng_before_fail = set(bpy.data.node_groups.keys())
    orig_bake_guard = baker._BakeStateGuard.__enter__

    def _boom_enter(self):
        raise RuntimeError("Simulated Smart Cache failure")

    baker._BakeStateGuard.__enter__ = _boom_enter
    try:
        assert not baker.cache_selected_node(bpy.context, _tree=shared_parent)
    finally:
        baker._BakeStateGuard.__enter__ = orig_bake_guard
    assert g1.node_tree == shared_parent and g2.node_tree == shared_parent, "Shared parent not rolled back!"
    assert set(bpy.data.node_groups.keys()) == ng_before_fail, (
        f"Leaked cloned parent group: {set(bpy.data.node_groups.keys()) - ng_before_fail}"
    )

    # 3. get_baked_toggle_status respects bake_consolidate_slots == False
    t_obj, t_mat, _t_tree = _object_with_material("Wave4ToggleAlign", cube=True)
    t_mat2 = bpy.data.materials.new("Wave4ToggleAlign2")
    t_obj.data.materials.append(t_mat2)
    t_obj.data.polygons[0].material_index = 0
    t_obj.data.polygons[1].material_index = 1
    cons_mat = bpy.data.materials.new("Wave4ConsBaked")
    cons_mat["bp_is_baked"] = True
    cons_mat["bp_owner_obj_ref"] = t_obj
    cons_mat["bp_owner_obj"] = t_obj.name
    baked_material_tools.consolidate_slots(t_obj, cons_mat)
    assert baked_material_tools.restore_slots(t_obj)
    old_cons = bpy.context.scene.bp_props.bake_consolidate_slots
    try:
        bpy.context.scene.bp_props.bake_consolidate_slots = True
        assert baker.get_baked_toggle_status(t_obj, bpy.context) == (True, False)
        bpy.context.scene.bp_props.bake_consolidate_slots = False
        assert baker.get_baked_toggle_status(t_obj, bpy.context) == (False, False)
    finally:
        bpy.context.scene.bp_props.bake_consolidate_slots = old_cons
        bpy.data.materials.remove(cons_mat, do_unlink=True)

    # 4. preview_engine preserves compute_device_type on CPU-only fallback & never sets DLSS on CPU
    orig_ensure_gpu = preview_engine.ensure_cycles_gpu
    preview_engine.ensure_cycles_gpu = lambda ctx: (setattr(ctx.scene.cycles, "device", "CPU") or "CPU")
    try:
        res_cpu = preview_engine.switch_preview_mode(bpy.context, "CYCLES_DLSS")
        assert res_cpu["device"] == "CPU" and res_cpu["denoiser"] != "DLSS", res_cpu
    finally:
        preview_engine.ensure_cycles_gpu = orig_ensure_gpu

    # 5. decal_placer.ensure_stamp_target rewires PBR decal's BSDF links onto created mixer
    p_obj, p_mat, p_tree = _object_with_material("Wave4PBRStamp")
    bpy.context.view_layer.objects.active = p_obj
    albedo_fp = directory / "stamp_albedo.png"
    tmp_im = bpy.data.images.new("stamp_albedo_src", 8, 8)
    tmp_im.filepath_raw = str(albedo_fp)
    tmp_im.file_format = "PNG"
    tmp_im.save()
    bpy.data.images.remove(tmp_im, do_unlink=True)
    assert decal_engine.create_decal_from_operator(bpy.context, mode="PBR", filepath=str(albedo_fp))
    pbr_node = p_tree.nodes.active
    pbr_bsdf = p_tree.nodes["Principled BSDF"]
    connections.connect_to_bsdf(p_tree, pbr_node, pbr_bsdf)
    assert pbr_bsdf.inputs["Base Color"].is_linked and pbr_bsdf.inputs["Base Color"].links[0].from_node == pbr_node
    fake_place = SimpleNamespace(tree=p_tree, node=pbr_node)
    mixer = decal_placer.DecalPlacement.ensure_stamp_target(fake_place)
    assert mixer is not None and mixer.node_tree.get("bp_is_mix_layers")
    assert pbr_bsdf.inputs["Base Color"].is_linked and pbr_bsdf.inputs["Base Color"].links[0].from_node == mixer, (
        "PBR stamp mixer did not inherit BSDF downstream link!"
    )

    # 6. decal_engine: missing image returns False cleanly; unlinked Empty handled cleanly
    before_imgs = set(bpy.data.images.keys())
    assert not decal_engine.create_decal_from_operator(bpy.context, mode="BASIC", filepath=str(directory / "does_not_exist.png"))
    assert not decal_engine.create_decal_from_operator(bpy.context, mode="PBR", filepath=str(directory / "missing_albedo.png"))
    assert set(bpy.data.images.keys()) == before_imgs

    proj = decal_engine.get_decal_projector(pbr_node)
    assert proj is not None
    for col in list(proj.users_collection):
        col.objects.unlink(proj)
    assert decal_engine.select_node_for_projector(bpy.context, proj.name)
    decal_engine.toggle_decal_visibility(bpy.context, proj.name)

    # 7. streaks restores EDIT mode when run from Edit Mode
    s_obj, _s_mat, _s_tree = _object_with_material("Wave4StreaksMode", cube=True)
    for o in list(bpy.context.selected_objects):
        o.select_set(False)
    s_obj.select_set(True)
    bpy.context.view_layer.objects.active = s_obj
    bpy.ops.object.mode_set(mode="EDIT")
    try:
        n_isl, n_v = streaks.generate_streaks_attributes(bpy.context, s_obj)
        assert n_isl >= 1 and n_v == 8
        assert s_obj.mode == "EDIT", f"Expected EDIT mode restored, got {s_obj.mode}"
    finally:
        if s_obj.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")

    # 8. node_builders: GeometryNodeTree named 'BP Layer' does not break ShaderNodeGroup creation
    existing_bp_layer = bpy.data.node_groups.get("BP Layer")
    saved_bl_name = None
    if existing_bp_layer is not None:
        saved_bl_name = existing_bp_layer.name
        existing_bp_layer.name = "__tmp_saved_bp_layer__"
    gn_collide = bpy.data.node_groups.new("BP Layer", "GeometryNodeTree")
    try:
        created_layer = node_builders.instantiate_core_node(p_tree, "BP_LAYER")
        assert created_layer is not None and created_layer.node_tree.bl_idname == "ShaderNodeTree"
    finally:
        bpy.data.node_groups.remove(gn_collide, do_unlink=True)
        if existing_bp_layer is not None and saved_bl_name:
            existing_bp_layer.name = saved_bl_name

    # 9. connections.auto_connect_selected does not wire a Layer into Mix's Mask socket too
    c_obj, _c_mat, c_tree = _object_with_material("Wave4AutoConn")
    lay = node_builders.instantiate_core_node(c_tree, "BP_LAYER")
    lay.node_tree.interface.new_socket("Mask", in_out="OUTPUT", socket_type="NodeSocketFloat")
    mix = node_builders.instantiate_core_node(c_tree, "BP_MIX_LAYERS")
    context_utils.deselect_nodes(c_tree.nodes)
    lay.select = True
    mix.select = True
    c_tree.nodes.active = mix
    try:
        assert connections.smart_auto_connect(c_tree, [lay, mix], mix)
        assert mix.inputs["Color 1"].is_linked and mix.inputs["Color 1"].links[0].from_node == lay
        assert not mix.inputs["Mask"].is_linked, "Layer node was also wired into Mix Mask socket!"
    finally:
        for it in list(lay.node_tree.interface.items_tree):
            if getattr(it, "item_type", "") == "SOCKET" and it.in_out == "OUTPUT" and it.name == "Mask":
                lay.node_tree.interface.remove(it)

    # 10. context_utils & pie_menu: GeometryNodeTree ignored, World users counted, unlinked set_active_object safe, World pie poll False
    gn_tmp = bpy.data.node_groups.new("Wave4GeoEdit", "GeometryNodeTree")
    try:
        fake_ctx = SimpleNamespace(
            space_data=SimpleNamespace(type="NODE_EDITOR", tree_type="GeometryNodeTree", edit_tree=gn_tmp),
            material=p_mat,
            active_object=p_obj,
        )
        assert context_utils.get_edit_node_tree(fake_ctx) == p_mat.node_tree
    finally:
        bpy.data.node_groups.remove(gn_tmp, do_unlink=True)

    w_ng = bpy.data.node_groups.new("Wave4WorldUsedNG", "ShaderNodeTree")
    w_db = bpy.data.worlds.new("Wave4TestWorld")
    try:
        w_grp = w_db.node_tree.nodes.new("ShaderNodeGroup")
        w_grp.node_tree = w_ng
        assert context_utils.count_real_node_group_users(w_ng) == 1
        assert context_utils.build_real_node_group_user_counts().get(w_ng.as_pointer(), 0) == 1
    finally:
        bpy.data.worlds.remove(w_db, do_unlink=True)
        bpy.data.node_groups.remove(w_ng, do_unlink=True)

    orphan_empty = bpy.data.objects.new("Wave4UnlinkedEmpty", None)
    try:
        context_utils.set_active_object(orphan_empty)
    finally:
        bpy.data.objects.remove(orphan_empty, do_unlink=True)

    world_pie_ctx = SimpleNamespace(
        area=SimpleNamespace(ui_type="ShaderNodeTree"),
        space_data=SimpleNamespace(shader_type="WORLD"),
    )
    obj_pie_ctx = SimpleNamespace(
        area=SimpleNamespace(ui_type="ShaderNodeTree"),
        space_data=SimpleNamespace(shader_type="OBJECT"),
    )
    assert not pie_menu.BP_MT_PieMenu.poll(world_pie_ctx)
    assert pie_menu.BP_MT_PieMenu.poll(obj_pie_ctx)

    print("[PASS] Wave 4 smart cache, decals, masks, preview & context regressions verified!")


def test_wave6_ui_lifecycle_and_atlas_regressions(directory, prefs):
    """Verify Wave 6A/6B UI crash guards, perf caches, lifecycle cleanup, bevel math, and UDIM atlas fixes."""
    from types import SimpleNamespace
    import bmesh
    import numpy as np
    from mathutils import Vector

    from blend_painter_3d.core import (
        bake_presets,
        baked_material_tools,
        baker,
        bevel_repair,
        cache_management,
        curvature,
        decal_engine,
        id_masks,
        layer_presets,
        node_builders,
        paint_masks,
        shader_stats,
        udim_atlas,
        user_materials,
    )
    from blend_painter_3d.operators import bake_ops, mask_ops
    from blend_painter_3d.ui import common as ui_common, shader_panels, view3d_panels

    class _DummyOp:
        def __init__(self, ops_log, idname):
            self._ops_log = ops_log
            self._idname = idname
            self.props = {}

        def __setattr__(self, name, value):
            if name in {"_ops_log", "_idname", "props"}:
                object.__setattr__(self, name, value)
            else:
                self.props[name] = value

    class _DummyLayout:
        def __init__(self, ops_log):
            self._ops_log = ops_log
            self.scale_y = 1.0
            self.enabled = True
            self.alert = False

        def box(self):
            return _DummyLayout(self._ops_log)

        def row(self, **_kw):
            return _DummyLayout(self._ops_log)

        def column(self, **_kw):
            return _DummyLayout(self._ops_log)

        def split(self, **_kw):
            return _DummyLayout(self._ops_log)

        def label(self, **_kw):
            return None

        def prop(self, *_a, **_kw):
            return None

        def separator(self, **_kw):
            return None

        def template_icon_view(self, *_a, **_kw):
            return None

        def operator(self, idname, **_kw):
            op = _DummyOp(self._ops_log, idname)
            self._ops_log.append((idname, op))
            return op

        def __getattr__(self, _name):
            return lambda *_a, **_kw: _DummyLayout(self._ops_log)

    def _new_mat(name, obj):
        m = bpy.data.materials.new(name)
        context_utils.ensure_material_node_tree(m)
        if obj.data.materials:
            obj.data.materials[0] = m
        else:
            obj.data.materials.append(m)
        obj.active_material_index = 0
        return m

    # 1. UI panel draw must not crash with hide_get() when decal projector is excluded from View Layer
    cube, mat, _tree = _object_with_material("Wave6DecalCube", cube=True)
    bpy.context.view_layer.objects.active = cube
    tex_path = directory / "wave6_decal.png"
    img = bpy.data.images.new("Wave6DecalImg", 16, 16, alpha=True)
    img.pixels.foreach_set([1.0, 0.2, 0.2, 1.0] * (16 * 16))
    img.filepath_raw = str(tex_path)
    img.file_format = "PNG"
    img.save()
    bpy.data.images.remove(img)
    ok_dec = decal_engine.create_decal_from_operator(bpy.context, mode="BASIC", filepath=str(tex_path))
    assert ok_dec
    decal_col = decal_engine.get_decal_collection(bpy.context.scene)
    assert decal_col is not None and len(decal_col.objects) >= 1
    lc = next((c for c in bpy.context.view_layer.layer_collection.children if c.collection == decal_col), None)
    assert lc is not None
    lc.exclude = True
    try:
        ops_log = []
        v3d_panel = SimpleNamespace(layout=_DummyLayout(ops_log))
        view3d_panels.BP_PT_View3DDecals.draw(v3d_panel, bpy.context)
        sh_panel = SimpleNamespace(layout=_DummyLayout(ops_log))
        shader_panels.BP_PT_ShaderQuickTools.draw(sh_panel, bpy.context)
    finally:
        lc.exclude = False

    # 2. Layer Preset UI active item must stay aligned with filtered items
    prev_dir = prefs.user_materials_dir
    try:
        prefs.user_materials_dir = str(directory / "wave6_layers")
        layer_presets.invalidate_layer_preset_cache()
        assert bpy.ops.bp.add_node(preset_type="BP_LAYER") == {"FINISHED"}
        l_node = mat.node_tree.nodes.active
        assert l_node is not None
        l_node.select = True
        layer_presets.save_layer_preset(bpy.context, name="AlphaLayer", render_thumbnail=False)
        layer_presets.save_layer_preset(bpy.context, name="BetaLayer", render_thumbnail=False)
        props = bpy.context.scene.bp_props
        props.user_asset_mode = "LAYER_PRESETS"
        props.user_layer_search = ""
        all_items = layer_presets.get_layer_preset_items(props, bpy.context)
        alpha_id = next(it[0] for it in all_items if it[1] == "AlphaLayer")
        beta_id = next(it[0] for it in all_items if it[1] == "BetaLayer")
        props.user_layer_active_item = alpha_id
        props.user_layer_search = "Beta"
        ops_log = []
        ui_common.draw_user_materials_ui(_DummyLayout(ops_log), bpy.context)
        load_ops = [op.props.get("item_id") for name, op in ops_log if name == "bp.load_layer_preset"]
        del_ops = [op.props.get("item_id") for name, op in ops_log if name == "bp.delete_layer_preset"]
        assert load_ops and all(iid == beta_id for iid in load_ops), load_ops
        assert del_ops == [beta_id], del_ops
        props.user_layer_search = ""
    finally:
        prefs.user_materials_dir = prev_dir
        layer_presets.invalidate_layer_preset_cache()

    # 3. Bake presets UI O(1) cache avoids re-hashing graph on repeated UI draws
    bake_presets.invalidate_cache()
    info1 = baker.get_bake_preview_info(bpy.context, from_ui=True)
    hits_before = bake_presets._CACHE_HITS
    orig_sig_fn = bake_presets._compute_feature_signature
    try:
        def _forbid_sig(*_a, **_kw):
            raise AssertionError("_compute_feature_signature must not run on O(1) UI cache hit")

        bake_presets._compute_feature_signature = _forbid_sig
        info2 = baker.get_bake_preview_info(bpy.context, from_ui=True)
        assert bake_presets._CACHE_HITS > hits_before
        assert info2.features == info1.features
    finally:
        bake_presets._compute_feature_signature = orig_sig_fn
    shader_stats.bump_tree_epoch()
    info3 = baker.get_bake_preview_info(bpy.context, from_ui=True)
    assert info3.features == info1.features

    # 4. User material enum items memoize per (dir, query, category)
    props = bpy.context.scene.bp_props
    props.user_mat_search = ""
    props.user_mat_category = "ALL"
    u_items_1 = user_materials.get_filtered_user_material_items(props, bpy.context)
    u_items_2 = user_materials.get_filtered_user_material_items(props, bpy.context)
    assert u_items_1 is u_items_2
    props.user_mat_search = "zzz_no_match_wave6"
    u_items_3 = user_materials.get_filtered_user_material_items(props, bpy.context)
    assert u_items_3[0][0] == "__NONE__"
    props.user_mat_search = ""

    # 5. Curvature bincount smoothing parity & linked mesh guard
    bm_sub = bmesh.new()
    bmesh.ops.create_cube(bm_sub, size=2.0)
    bmesh.ops.subdivide_edges(bm_sub, edges=list(bm_sub.edges), cuts=2, use_grid_fill=True)
    bm_sub.to_mesh(cube.data)
    bm_sub.free()
    conv, conc = curvature.bake_curvature_attributes(cube, contrast=2.0, smooth_iters=3)
    assert conv.size == len(cube.data.vertices) and np.all(np.isfinite(conv)) and np.all(np.isfinite(conc))
    assert float(conv.max()) > 0.4 and float(conv.min()) >= 0.0
    fake_linked = SimpleNamespace(data=SimpleNamespace(library=object()), mode="OBJECT", type="MESH")
    l_conv, l_conc = curvature.bake_curvature_attributes(fake_linked)
    assert l_conv.size == 0 and l_conc.size == 0
    assert not mask_ops.BP_OT_BakeCurvatureAttrs.poll(SimpleNamespace(active_object=fake_linked))
    assert not mask_ops.BP_OT_HeightGradient.poll(SimpleNamespace(active_object=fake_linked))

    # 6. Paint Mask unregister & deleted-material image_paint override restoration
    ipaint = bpy.context.scene.tool_settings.image_paint
    ipaint.mode = "MATERIAL"
    ipaint.canvas = None
    bpy.context.view_layer.objects.active = cube
    p_mat = _new_mat("Wave6PaintMat", cube)
    p_bsdf = next(n for n in p_mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    p_out = next(n for n in p_mat.node_tree.nodes if n.type == "OUTPUT_MATERIAL")
    p_img = bpy.data.images.new("Wave6PaintMaskImg", 32, 32, is_data=True)
    p_tex = p_mat.node_tree.nodes.new("ShaderNodeTexImage")
    p_tex.image = p_img
    paint_masks._save_surface_preview_backup(p_mat, cube, p_mat.node_tree, p_out)
    paint_masks._link_preview_to_surface(p_mat.node_tree, p_tex, p_out)
    paint_masks._backup_ipaint_override(p_mat, bpy.context.scene, ipaint)
    ipaint.mode = "IMAGE"
    ipaint.canvas = p_img
    paint_masks.unregister_paint_handlers()
    try:
        assert p_out.inputs["Surface"].is_linked and p_out.inputs["Surface"].links[0].from_node == p_bsdf
        assert ipaint.mode == "MATERIAL"
    finally:
        paint_masks.register_paint_handlers()

    p_mat2 = _new_mat("Wave6PaintMatDel", cube)
    p_out2 = next(n for n in p_mat2.node_tree.nodes if n.type == "OUTPUT_MATERIAL")
    p_tex2 = p_mat2.node_tree.nodes.new("ShaderNodeTexImage")
    paint_masks._save_surface_preview_backup(p_mat2, cube, p_mat2.node_tree, p_out2)
    paint_masks._link_preview_to_surface(p_mat2.node_tree, p_tex2, p_out2)
    paint_masks._backup_ipaint_override(p_mat2, bpy.context.scene, ipaint)
    ipaint.mode = "IMAGE"
    bpy.data.materials.remove(p_mat2, do_unlink=True)
    paint_masks.cleanup_stale_paint_previews()
    assert ipaint.mode == "MATERIAL"

    # 7. ID picker modal tracking & saved-area header cleanup
    cleared_headers = []
    fake_area = SimpleNamespace(header_text_set=lambda text: cleared_headers.append(text))
    fake_picker = SimpleNamespace(
        _sample_image_ptr=0,
        _area=fake_area,
        cancel=lambda ctx: mask_ops.BP_OT_PickIDColor3D.cancel(fake_picker, ctx),
    )
    mask_ops._ACTIVE_ID_PICKERS.append(fake_picker)
    mask_ops.cancel_active_id_pickers()
    assert None in cleared_headers and not mask_ops._ACTIVE_ID_PICKERS

    # 8. Bake Ops guards
    assert not bake_ops.BP_OT_ToggleBakedMaterial.poll(SimpleNamespace(active_object=SimpleNamespace(type="MESH", data=None)))
    assert bake_ops.BP_OT_CancelBake.execute(SimpleNamespace(), bpy.context) == {"CANCELLED"}
    cancel_called = []
    fake_active_bake = SimpleNamespace(
        _in_step=False,
        _cancel_requested=False,
        cancel=lambda ctx: (cancel_called.append(True), bake_ops._ACTIVE_BAKES.pop(ctx.scene.as_pointer(), None)),
    )
    props.is_baking = True
    bake_ops._ACTIVE_BAKES[bpy.context.scene.as_pointer()] = fake_active_bake
    assert bpy.ops.bp.reset_baking() == {"FINISHED"}
    assert cancel_called == [True] and not props.is_baking

    # 9. Preferences category visibility update revalidates library enum
    props.library_section = "ALL"
    props.library_search = ""
    props.library_active_item = "BP Grunge"
    prefs.cat_grunges = False
    try:
        assert props.library_active_item != "BP Grunge"
    finally:
        prefs.cat_grunges = True

    # 10. glTF Settings non-ShaderNodeTree collision
    bad_gltf = bpy.data.node_groups.new("glTF Settings", "GeometryNodeTree")
    try:
        g_mat = _new_mat("Wave6GltfMat", cube)
        v_node = g_mat.node_tree.nodes.new("ShaderNodeValue")
        baked_material_tools.add_gltf_occlusion(g_mat.node_tree, v_node.outputs[0])
        g_nodes = [n for n in g_mat.node_tree.nodes if n.type == "GROUP" and n.label == "glTF Settings"]
        assert len(g_nodes) == 1 and g_nodes[0].node_tree.bl_idname == "ShaderNodeTree"
        first_tree = g_nodes[0].node_tree
        baked_material_tools.add_gltf_occlusion(g_mat.node_tree, v_node.outputs[0])
        g_nodes2 = [n for n in g_mat.node_tree.nodes if n.type == "GROUP" and n.label == "glTF Settings"]
        assert len(g_nodes2) == 2 and all(n.node_tree == first_tree for n in g_nodes2)
    finally:
        if bad_gltf.name in bpy.data.node_groups:
            bpy.data.node_groups.remove(bad_gltf, do_unlink=True)

    # 11. Smart Cache _discard_cache_tree handles fake_user on unused cache tree
    fc_tree = bpy.data.node_groups.new("Wave6FakeCache", "ShaderNodeTree")
    fc_tree.use_fake_user = True
    fc_img = bpy.data.images.new("Wave6FakeCacheImg", 8, 8)
    fc_tn = fc_tree.nodes.new("ShaderNodeTexImage")
    fc_tn.image = fc_img
    fc_name, fc_img_name = fc_tree.name, fc_img.name
    cache_management._discard_cache_tree(fc_tree)
    assert fc_name not in bpy.data.node_groups and fc_img_name not in bpy.data.images

    # 12. Image Extractor preserves is_muted links on Vector and Color
    ie_mat = _new_mat("Wave6ImgExtMat", cube)
    ie_nt = ie_mat.node_tree
    ie_bsdf = next(n for n in ie_nt.nodes if n.type == "BSDF_PRINCIPLED")
    ie_uv = ie_nt.nodes.new("ShaderNodeTexCoord")
    ie_tex = ie_nt.nodes.new("ShaderNodeTexImage")
    ie_tex.image = p_img
    lk_v = ie_nt.links.new(ie_uv.outputs["UV"], ie_tex.inputs["Vector"])
    lk_v.is_muted = True
    lk_c = ie_nt.links.new(ie_tex.outputs["Color"], ie_bsdf.inputs["Base Color"])
    lk_c.is_muted = True
    for n in ie_nt.nodes:
        n.select = False
    ie_tex.select = True
    ie_nt.nodes.active = ie_tex
    assert bpy.ops.bp.image_extractor() == {"FINISHED"}
    ext_node = ie_nt.nodes.active
    assert ext_node.type == "GROUP"
    assert ext_node.inputs["Vector"].links[0].is_muted is True
    assert ext_node.outputs["Color"].links[0].is_muted is True

    # 13. bevel_repair sweep-and-prune max_pad & freed BMesh guards
    pts_long = [Vector((0.0, 0.0, 0.0))]
    for i in range(1, 26):
        pts_long.append(Vector((float(i) * 0.01, 0.0, 0.0)))
    # Late very long segment crossing near x=0.05 with huge bpad
    pts_long.append(Vector((0.0501, 500.0, 0.0)))
    pts_long.append(Vector((0.0501, -500.0, 0.0)))
    pts_long.append(Vector((0.0502, -500.0, 0.0)))
    crossings = bevel_repair.find_2d_crossings(pts_long, closed=False)
    assert any(j == 26 for _i, j in crossings), crossings

    bm_tmp = bmesh.new()
    bmesh.ops.create_cube(bm_tmp, size=1.0)
    fake_sess = bevel_repair.BevelRepairSession(
        bm=bm_tmp, orig_positions={}, spans=[], alt_spans=[],
    )
    bm_tmp.free()
    assert bevel_repair.apply_session(fake_sess) == 0
    bevel_repair.restore_session(fake_sess)
    assert bevel_repair.finalize_merge(fake_sess) == 0

    # 14. udim_atlas non-float PNG copy ignores scene JPEG/BW, path normalization, EXR NaN sanitize
    udim_im = bpy.data.images.new("Wave6UDIM", 16, 16, tiled=True)
    udim_im.tiles.new(tile_number=1002)
    t1_fp = directory / "wave6_udim.1001.png"
    t2_fp = directory / "wave6_udim.1002.png"
    arr1 = np.zeros((16, 16, 4), dtype=np.float32)
    arr1[..., 0], arr1[..., 3] = 1.0, 1.0
    arr2 = np.zeros((16, 16, 4), dtype=np.float32)
    arr2[..., 2], arr2[..., 3] = 1.0, 1.0
    udim_atlas.write_png_u8_rgb(t1_fp, arr1)
    udim_atlas.write_png_u8_rgb(t2_fp, arr2)
    loaded_udim, loaded_tnums = udim_atlas.load_image_or_udim(str(t1_fp))
    assert loaded_tnums == [1001, 1002]
    iset = bpy.context.scene.render.image_settings
    prev_iset = (iset.file_format, iset.color_mode)
    try:
        iset.file_format = "JPEG"
        iset.color_mode = "BW"
        copied = udim_atlas._read_udim_tiles_via_copy(loaded_udim, [1002])
        assert 1002 in copied
        c_arr, _, _ = copied[1002]
        assert float(c_arr[..., 2].mean()) > 0.9 and float(c_arr[..., 0].mean()) < 0.1
        assert iset.file_format == "JPEG" and iset.color_mode == "BW"
    finally:
        iset.file_format, iset.color_mode = prev_iset
    dotdot_fp = str(directory / "sub" / ".." / "wave6_udim.<UDIM>.png")
    assert loaded_udim in list(udim_atlas._images_by_path(dotdot_fp, "TILED"))

    exr_fp = directory / "wave6_nan.exr"
    nan_arr = np.full((8, 8, 4), 0.5, dtype=np.float32)
    nan_arr[0, 0, 0] = np.nan
    nan_arr[0, 1, 1] = np.inf
    udim_atlas._write_exr_tile(exr_fp, nan_arr)
    assert exr_fp.is_file()
    exr_chk = bpy.data.images.load(str(exr_fp), check_existing=False)
    try:
        exr_px, _, _ = udim_atlas.read_single_image_rgba(exr_chk)
        assert np.all(np.isfinite(exr_px))
    finally:
        bpy.data.images.remove(exr_chk, do_unlink=True)

    # 15. id_masks.extract_id_palette sanitizes NaN / Inf float pixels
    nan_id = bpy.data.images.new("Wave6NanID", 16, 16, alpha=True, float_buffer=True)
    try:
        id_buf = np.zeros((16, 16, 4), dtype=np.float32)
        id_buf[..., 0] = 1.0
        id_buf[..., 3] = 1.0
        id_buf[0, 0, :3] = np.nan
        id_buf[0, 1, :3] = np.inf
        nan_id.pixels.foreach_set(id_buf.ravel())
        pal = id_masks.extract_id_palette(nan_id)
        assert pal and all(all(np.isfinite(c) for c in rgba) for rgba, _frac in pal)
    finally:
        bpy.data.images.remove(nan_id, do_unlink=True)

    # 16. Linked library material & object protection (Wave 6C): never silently mutate linked datablocks
    lib_blend = directory / "wave6_linked_lib.blend"
    src_mesh = bpy.data.meshes.new("Wave6LibMesh")
    bm_lib = bmesh.new()
    bmesh.ops.create_cube(bm_lib, size=1.0)
    bm_lib.to_mesh(src_mesh)
    bm_lib.free()
    src_mesh.uv_layers.new(name="UVMap")
    src_mat = bpy.data.materials.new("Wave6LibMat")
    context_utils.ensure_material_node_tree(src_mat)
    src_mesh.materials.append(src_mat)
    src_obj = bpy.data.objects.new("Wave6LibObj", src_mesh)
    bpy.data.libraries.write(str(lib_blend), {src_obj, src_mesh, src_mat}, fake_user=True)
    bpy.data.objects.remove(src_obj, do_unlink=True)
    bpy.data.meshes.remove(src_mesh, do_unlink=True)
    bpy.data.materials.remove(src_mat, do_unlink=True)

    with bpy.data.libraries.load(str(lib_blend), link=True) as (_df, dt):
        dt.objects = ["Wave6LibObj"]
    l_obj = next(o for o in bpy.data.objects if o.name == "Wave6LibObj" and o.library is not None)
    l_mat = l_obj.data.materials[0]
    bpy.context.scene.collection.objects.link(l_obj)
    for o in list(bpy.context.selected_objects):
        o.select_set(False)
    l_obj.select_set(True)
    bpy.context.view_layer.objects.active = l_obj
    try:
        assert not context_utils.is_id_editable(l_obj)
        assert not context_utils.is_id_editable(l_mat)
        assert context_utils.ensure_material_node_tree(l_mat) is None
        assert context_utils.ensure_material_node_tree(l_mat, allow_linked=True) == l_mat.node_tree
        assert context_utils.get_edit_node_tree(bpy.context) is None
        assert context_utils.get_edit_node_tree(bpy.context, allow_linked=True) == l_mat.node_tree

        nodes_before = len(l_mat.node_tree.nodes)
        mods_before = len(l_obj.modifiers)
        assert bpy.ops.bp.add_node(preset_type="BP_LAYER") == {"CANCELLED"}
        assert bpy.ops.bp.upgrade_to_2_layers() == {"CANCELLED"}
        assert curvature.add_live_curvature(l_obj) is None
        assert len(l_mat.node_tree.nodes) == nodes_before
        assert len(l_obj.modifiers) == mods_before

        # Saving a linked material to user library must still succeed and revalidate user_mat_active_item
        prev_dir_6c = prefs.user_materials_dir
        try:
            prefs.user_materials_dir = str(directory / "wave6c_user_mats")
            saved_entry = user_materials.save_user_material(
                l_mat, "Wave6LinkedMatCopy", render_thumbnail=False, context=bpy.context
            )
            assert props.user_mat_active_item == saved_entry.slug
            assert user_materials.delete_user_material(saved_entry.slug, bpy.context)
            assert props.user_mat_active_item == "__NONE__"
        finally:
            prefs.user_materials_dir = prev_dir_6c
    finally:
        bpy.data.objects.remove(l_obj, do_unlink=True)

    print("[PASS] Wave 6 UI, perf, lifecycle, bevel, UDIM atlas & linked-library regressions verified!")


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
            test_freeze_image_changes(directory)
            test_cache_live_udim()
            test_cache_normal_refresh()
            test_step_bake(directory)
            test_slot_regressions()
            test_udim_normals_and_batch_density(directory)
            test_assets(directory, prefs)
            test_gpt_review_regressions(directory, prefs)
            test_gpt_review_round2_regressions(directory)
            test_wave1_baker_regressions(directory)
            test_wave2_ui_perf_regressions(directory)
            test_wave3_presets_and_library_regressions(directory, prefs)
            test_wave4_cache_decals_masks_regressions(directory)
            test_wave6_ui_lifecycle_and_atlas_regressions(directory, prefs)
        print("[PASS] Phase 8 all checks succeeded!")
    finally:
        addon_utils.disable("blend_painter_3d", default_set=True)


if __name__ == "__main__":
    run_tests()
