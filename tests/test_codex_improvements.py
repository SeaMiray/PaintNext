"""Blender 5.3 regression gate for the nodes, viewer, thumbnails and decal controls."""

import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import warnings

import bpy
from mathutils import Vector
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

import blend_painter_3d
from blend_painter_3d.core import (
    builtin_thumbs, context_utils, decal_engine, decal_placer, grunge_presets, library_loader,
    node_builders, node_viewer, pattern_presets, previews, shader_stats, utility_nodes,
)
from test_phase3_decals import _bake_socket_to_array


GRUNGES = (
    "Grunge Dirt", "Grunge Rust", "Grunge Scratches", "Grunge Water Stains", "Grunge Leaks",
    "Grunge Smudges", "Grunge Chipping", "Grunge Dust", "Grunge Splatter",
)
PATTERNS = (
    "Checker", "Hazard Stripes", "Polka Dots", "Brick Tile", "Herringbone", "Camo",
    "Circuit Traces", "Voronoi Mosaic", "Radial Stripes",
)
DEPRECATED_NODES = {
    "ShaderNodeMixRGB", "ShaderNodeTexMusgrave", "ShaderNodeCombineRGB", "ShaderNodeSeparateRGB",
    "NodeUndefined",
}


def _plane(name):
    bpy.ops.mesh.primitive_plane_add(size=1.0)
    obj = bpy.context.object
    obj.name = name
    mat = bpy.data.materials.new(name)
    obj.data.materials.append(mat)
    tree = context_utils.ensure_material_node_tree(mat)
    output = tree.get_output_node("ALL")
    return obj, mat, tree, output


def _activate(tree, selected):
    for node in tree.nodes:
        node.select = node == selected
    tree.nodes.active = selected


def _bake(obj, mat, socket=None, *, encode_normal=False):
    if socket is None:
        return _bake_socket_to_array(obj, mat, 64, 64)[..., :3]
    tree = mat.node_tree
    surface = tree.get_output_node("ALL").inputs["Surface"]
    original = (surface.links[0].from_socket, surface.links[0].is_muted) if surface.is_linked else None
    emission = tree.nodes.new("ShaderNodeEmission")
    encode = None
    try:
        if encode_normal:
            encode = tree.nodes.new("ShaderNodeVectorMath")
            encode.operation = "MULTIPLY_ADD"
            encode.inputs[1].default_value = (0.5, 0.5, 0.5)
            encode.inputs[2].default_value = (0.5, 0.5, 0.5)
            tree.links.new(socket, encode.inputs[0])
            socket = encode.outputs["Vector"]
        tree.links.new(socket, emission.inputs["Color"])
        tree.links.new(emission.outputs[0], surface)
        return _bake_socket_to_array(obj, mat, 64, 64)[..., :3]
    finally:
        tree.nodes.remove(emission)
        if encode is not None:
            tree.nodes.remove(encode)
        if original is not None:
            tree.links.new(original[0], surface).is_muted = original[1]


def _assert_swatch(pixels, name, output):
    assert np.isfinite(pixels).all(), (name, output, "non-finite pixel")
    assert pixels.min() >= -1e-5 and pixels.max() <= 1.00001, (name, output, pixels.min(), pixels.max())
    assert pixels.std() > 0.01 and np.ptp(pixels) > 0.1, (name, output, pixels.std(), np.ptp(pixels))


def _delta(a, b):
    return float(np.abs(a - b).mean())


def _assert_rgb(pixels, color, atol=0.006):
    expected = np.broadcast_to(color, pixels.shape)
    np.testing.assert_allclose(pixels, expected, atol=atol, rtol=0.0)


def _audit_group(group):
    assert not {node.bl_idname for node in group.nodes} & DEPRECATED_NODES
    assert not [
        (link.from_node.name, link.from_socket.name, link.to_node.name, link.to_socket.name)
        for link in group.links
        if not link.is_valid or any(socket.is_unavailable or not socket.enabled
                                    for socket in (link.from_socket, link.to_socket))
    ], group.name


def _budget(mat, tree, bsdf, node, is_grunge):
    for source, target in (
        (("Result", "Base Color"), ("Roughness", "Roughness"), ("Normal", "Normal")) if is_grunge else
        (("Color", "Base Color"), ("Mask", "Metallic"), ("Height", "Roughness"))
    ):
        tree.links.new(node.outputs[source], bsdf.inputs[target])
    report = shader_stats.analyze_material(mat, force=True)
    assert report.tier == "SAFE" and report.ao_bevel_nodes == 0 and report.tex_nodes <= 4, (node.name, report)
    assert report.total_nodes + report.tex_nodes * 3 + report.bump_nodes * 8 < 60, (node.name, report)
    assert report.bump_nodes == int(is_grunge), (node.name, report)
    return report


def test_presets():
    assert tuple(grunge_presets.GRUNGE_PRESETS_SPECS) == GRUNGES
    assert tuple(pattern_presets.PATTERN_PRESETS_SPECS) == PATTERNS
    index = {(category, name) for category, name, _ in previews.scan_thumbnail_index(force=True)}
    props = bpy.context.scene.bp_props
    props.library_auto_add = False
    props.scale_scale = 2.0
    obj, mat, tree, output = _plane("Eighteen Preset Swatches")
    bsdf = output.inputs["Surface"].links[0].from_node
    samples = {}

    for name in (*GRUNGES, *PATTERNS):
        is_grunge = name in GRUNGES
        expected_category = "grunges" if is_grunge else "patterns"
        category, _icon, tags = utility_nodes.BUILTIN_UTILITY_SPECS[name]
        assert category == expected_category and (category, name) in index
        props.library_section = category
        for query in (tags[2], tags[-1]):
            props.library_search = query
            assert name in {item[0] for item in previews.get_filtered_library_items(props, bpy.context)}, (name, query)
        props.library_search = ""

        _activate(tree, None)
        assert bpy.ops.bp.add_node(node_name=name, from_library=True) == {"FINISHED"}, name
        node = tree.nodes.active
        group = node.node_tree
        assert group["bp_is_grunge_preset" if is_grunge else "bp_is_pattern_preset"]
        default_scale = next(item.default_value for item in group.interface.items_tree
                             if item.item_type == "SOCKET" and item.in_out == "INPUT" and item.name == "Scale")
        assert abs(node.inputs["Scale"].default_value - 2.0 * default_scale) < 1e-5, name
        node.inputs["Scale"].default_value = default_scale
        repeated = library_loader.append_node_group(name, tree)
        assert repeated.node_tree == group, name
        tree.nodes.remove(repeated)
        _audit_group(group)
        report = _budget(mat, tree, bsdf, node, is_grunge)

        key = "Result" if is_grunge else "Mask"
        result = _bake(obj, mat, node.outputs[key])
        _assert_swatch(result, name, key)
        if is_grunge:
            roughness = _bake(obj, mat, node.outputs["Roughness"])
            np.testing.assert_allclose(roughness, 0.2 + result * 0.65, atol=0.006, rtol=0.0)
            normal = _bake(obj, mat, node.outputs["Normal"], encode_normal=True)
            assert np.isfinite(normal).all() and min(normal[..., :2].std(axis=(0, 1))) > 0.005, (
                name, normal.std(axis=(0, 1)),
            )
            node.inputs["Normal Strength"].default_value = 0.0
            _assert_rgb(_bake(obj, mat, node.outputs["Normal"], encode_normal=True), (0.5, 0.5, 1.0))
        else:
            height = _bake(obj, mat, node.outputs["Height"])
            _assert_swatch(height, name, "Height")
            a, b = (np.asarray(node.inputs[channel].default_value[:3]) for channel in ("Color A", "Color B"))
            color = _bake(obj, mat, node.outputs["Color"])
            np.testing.assert_allclose(color, a + result * (b - a), atol=0.006, rtol=0.0)
            assert np.any(np.max(np.abs(color - a), axis=-1) < 0.02), name
            assert np.any(np.max(np.abs(color - b), axis=-1) < 0.02), name
            node.inputs["Invert"].default_value = 1.0
            for socket, expected in (("Mask", 1.0 - result), ("Height", 1.0 - height),
                                     ("Color", a + (1.0 - result) * (b - a))):
                np.testing.assert_allclose(_bake(obj, mat, node.outputs[socket]), expected, atol=0.006, rtol=0.0)
            node.inputs["Invert"].default_value = 0.0

        node.inputs["Scale"].default_value = default_scale * 1.7
        scale_delta = _delta(result, _bake(obj, mat, node.outputs[key]))
        assert scale_delta > 0.01, (name, "Scale", scale_delta)
        node.inputs["Scale"].default_value = default_scale
        if "Seed" in node.inputs:
            node.inputs["Seed"].default_value = 3.17
            seed_delta = _delta(result, _bake(obj, mat, node.outputs[key]))
            assert seed_delta > 0.01, (name, "Seed", seed_delta)
        for other, sample in samples.items():
            assert _delta(result, sample) > 0.01, (name, other)
        samples[name] = result
        print(f"[PRESET] {name}|{category}|{len(group.nodes)}|{report.tex_nodes}|"
              f"{report.bump_nodes}|{report.tier}|{result.std():.6f}", flush=True)

        group.nodes.new("ShaderNodeValue").outputs[0].default_value = 0.7125
        rebuilt = library_loader.append_node_group(name, tree)
        pristine = rebuilt.node_tree
        assert pristine != group and not any(node.type == "VALUE" for node in pristine.nodes), name
        tree.nodes.remove(rebuilt)
        tree.nodes.remove(node)

    props.scale_scale = 1.0
    props.library_section = "ALL"
    print("[PASS] 18 independent presets, insertion, hashes, EEVEE budgets and Cycles CPU swatches", flush=True)


def _constant_normal(tree):
    normal = bpy.data.node_groups.new("Negative Normal", "ShaderNodeTree")
    socket = normal.interface.new_socket(name="Normal", in_out="OUTPUT", socket_type="NodeSocketVector")
    output = normal.nodes.new("NodeGroupOutput")
    output.inputs[socket.name].default_value = (-0.6, 0.2, 0.77)
    source = tree.nodes.new("ShaderNodeGroup")
    source.node_tree = normal
    return source


def _assert_no_viewer_data(tree):
    assert not any(node.get("bp_solo_temporary") or node.name.startswith("#bp_temp_solo")
                   for node in tree.nodes)
    assert not any(item.name == "#bp_temp_solo_out" for item in tree.interface.items_tree)


def _test_nested_viewer(directory, obj, mat, tree, original):
    nested = bpy.data.node_groups.new("Viewer Nested Fixture", "ShaderNodeTree")
    nested.interface.new_socket(name="Value", in_out="OUTPUT", socket_type="NodeSocketFloat")
    output = nested.nodes.new("NodeGroupOutput")
    sample = library_loader.append_node_group("Checker", nested)
    nested.links.new(sample.outputs["Mask"], output.inputs["Value"])
    instance = tree.nodes.new("ShaderNodeGroup")
    instance.node_tree = nested
    library = directory / "viewer_linked.blend"
    bpy.data.libraries.write(str(library), {nested})
    with bpy.data.libraries.load(str(library), link=True) as (source, linked):
        linked.node_groups = [nested.name]
    for child in (nested, linked.node_groups[0]):
        instance.node_tree = child
        node = child.nodes[sample.name]
        options = dict(node=node, _mat=mat, _edit_tree=child, _chain=[(tree, instance)])
        assert node_viewer.set_preview(bpy.context, "SOLO", **options)
        assert node_viewer.preview_info(mat)[2] == "Mask"
        assert node_viewer.set_preview(bpy.context, "SOLO", **options)
        assert node_viewer.preview_info(mat)[2] == "Height"
        before = _bake(obj, mat)
        node_viewer._on_save_pre()
        _assert_no_viewer_data(tree)
        _assert_no_viewer_data(child)
        assert original.is_linked
        node_viewer._on_save_post()
        assert node_viewer.preview_info(mat)[2] == "Height"
        np.testing.assert_allclose(_bake(obj, mat), before, atol=0.006, rtol=0.0)
        assert node_viewer.set_preview(bpy.context, "SOLO", **options)
        assert node_viewer.preview_info(mat)[2] == "Color"
        assert node_viewer.set_preview(bpy.context, "SOLO", **options)
        assert node_viewer.preview_info(mat) == ("", "", "")
        _assert_no_viewer_data(tree)
        _assert_no_viewer_data(child)
    assert not any(group.get("bp_solo_temporary") for group in bpy.data.node_groups)


def test_viewer(directory):
    obj, mat, tree, output = _plane("Viewer Bake Fixture")
    surface = output.inputs["Surface"]
    original = surface.links[0].from_socket
    bsdf = original.node
    budget = shader_stats.analyze_material(mat, force=True)
    normal = _constant_normal(tree)
    _activate(tree, normal)
    assert bpy.ops.bp.solo_node(clip_check=True) == {"FINISHED"}
    _assert_rgb(_bake(obj, mat), (0.2, 0.6, 0.885))
    assert bpy.ops.bp.solo_node(exit_preview=True) == {"FINISHED"}

    grunge = library_loader.append_node_group("BP Grunge", tree)
    samples = []
    for name in ("Result", "Roughness", "Normal"):
        _activate(tree, grunge)
        assert bpy.ops.bp.solo_node() == {"FINISHED"}
        assert node_viewer.preview_info(mat) == ("SOLO", grunge.label or grunge.name, name)
        samples.append(_bake(obj, mat))
    assert min(_delta(a, b) for a, b in ((samples[0], samples[1]), (samples[1], samples[2]))) > 0.01
    _activate(tree, grunge)
    assert bpy.ops.bp.solo_node() == {"FINISHED"}
    assert surface.links[0].from_socket == original
    assert shader_stats.analyze_material(mat, force=True) == budget
    value = tree.nodes.new("ShaderNodeValue")
    _activate(tree, value)
    assert bpy.ops.bp.solo_node() == {"FINISHED"} and bpy.ops.bp.solo_node() == {"FINISHED"}
    assert node_viewer.preview_info(mat) == ("", "", "")

    def height(expected, clip=False):
        assert bpy.ops.bp.channel_inspector(mode="HEIGHT", clip_check=clip) == {"FINISHED"}
        assert surface.links[0].from_node.type == "EMISSION"
        _assert_rgb(_bake(obj, mat), expected)
        assert bpy.ops.bp.channel_inspector(mode="MATERIAL") == {"FINISHED"}
        _assert_no_viewer_data(tree)

    height((0.0, 0.0, 0.0))
    tree.links.remove(surface.links[0])
    height((0.0, 0.0, 0.0))
    tree.links.new(original, surface)
    height((0.0, 0.0, 1.0), clip=True)
    bump = tree.nodes.new("ShaderNodeBump")
    tree.links.new(value.outputs[0], bump.inputs["Height"])
    tree.links.new(bump.outputs[0], bsdf.inputs["Normal"])
    value.outputs[0].default_value = 0.37
    height((0.37, 0.37, 0.37))
    value.outputs[0].default_value = 1.0
    height((1.0, 0.0, 0.0), clip=True)
    tree.nodes.remove(bump)
    displacement = tree.nodes.new("ShaderNodeDisplacement")
    displacement.inputs["Height"].default_value = 0.28
    tree.links.new(displacement.outputs[0], output.inputs["Displacement"])
    height((0.28, 0.28, 0.28))
    tree.nodes.remove(displacement)
    height_stack = node_builders.instantiate_core_node(tree, "BP_HEIGHT_STACK")
    height_stack.inputs["Height 1"].default_value = 0.21
    tree.links.new(height_stack.outputs["Normal"], bsdf.inputs["Normal"])
    height((0.21, 0.21, 0.21))
    tree.nodes.remove(height_stack)
    layer = node_builders.instantiate_core_node(tree, "BP_LAYER_FULL")
    layer.inputs["Height"].default_value = 0.41
    tree.links.new(layer.outputs["Color"], bsdf.inputs["Base Color"])
    height((0.41, 0.41, 0.41))
    tree.nodes.remove(layer)
    _test_nested_viewer(directory, obj, mat, tree, original)
    print("[PASS] Solo, signed normals, local/linked save restore, Height and clipping CPU pixels", flush=True)


def _blocks():
    keys = ("scenes", "worlds", "objects", "meshes", "materials", "cameras", "lights", "node_groups", "images")
    return {key: len(getattr(bpy.data, key)) for key in keys}


def _read_pixels(path):
    image = bpy.data.images.load(str(path), check_existing=False)
    try:
        width, height = image.size[:]
        assert width >= 64 and height >= 64, path
        pixels = np.empty(len(image.pixels), dtype=np.float32)
        image.pixels.foreach_get(pixels)
        return pixels.reshape(height, width, 4)
    finally:
        bpy.data.images.remove(image)


def test_thumbnails(directory):
    normal_name = next((name for name, (category, _, _) in utility_nodes.BUILTIN_UTILITY_SPECS.items()
                        if category == "normals"), None)
    if normal_name is not None:
        _test_thumbnails(directory, normal_name)
        return

    # Exercise the normal studio as well on branches without the separate Normals pack.
    name = "Test Normal Preview"
    builder = grunge_presets.GRUNGE_PRESETS_BUILDERS["Grunge Dirt"]
    with (
        patch.dict(utility_nodes.BUILTIN_UTILITY_SPECS, {name: ("normals", "bp_masks", ("normal",))}),
        patch.dict(utility_nodes._BUILDERS, {name: builder}),
    ):
        try:
            _test_thumbnails(directory, name)
        finally:
            previews.invalidate_library_cache()


def _test_thumbnails(directory, normal_name):
    cache = directory / "builtin_thumbs"
    representatives = ("Grunge Rust", "Hazard Stripes", "Gold", normal_name, "Edges")
    before = _blocks()
    assert len(builtin_thumbs.list_renderable_builtin_names()) >= len((*GRUNGES, *PATTERNS))
    assert builtin_thumbs.get_cached_builtin_thumb("Gold", cache_dir=cache) is None and not cache.exists()
    assert builtin_thumbs.generate_builtin_thumbnails(representatives, cache_dir=cache) == {
        "generated": len(representatives), "skipped": 0, "failed": 0,
    }
    assert _blocks() == before, (before, _blocks())
    previous = []
    for name in representatives:
        png = builtin_thumbs.get_cached_builtin_thumb(name, cache_dir=cache)
        assert png is not None
        pixels = _read_pixels(png)
        visible = pixels[..., :3][pixels[..., 3] > 0.99]
        assert np.isfinite(pixels).all() and visible.size and visible.max() > 0.0
        assert visible.std(axis=0).max() > 0.01, (name, visible.std(axis=0))
        assert all(_delta(pixels[..., :3], image) > 0.01 for image in previous), name
        previous.append(pixels[..., :3])

    with patch.object(builtin_thumbs, "_get_cache_dir", return_value=cache):
        previews.invalidate_library_cache()
        index = {name: (category, path) for category, name, path in previews.scan_thumbnail_index(force=True)}
        for name in representatives:
            category, path = index[name]
            assert path == builtin_thumbs.get_cached_builtin_thumb(name)
            preview = previews.get_thumb_preview(name, path, cat_id=category)
            assert tuple(preview.icon_size) == (32, 32) and min(preview.image_size) >= 64, name
        for name in ("Painted Mask", "Image Data Extractor", "Local Mask", "Plane Borders", "BP Grid Array"):
            assert index[name][1].parent == previews.ICONS_DIR, name

        def generate_one(name, **kwargs):
            return builtin_thumbs.generate_builtin_thumbnails([name], **kwargs)

        assert builtin_thumbs.generate_builtin_thumbnails(representatives)["generated"] == 0
        rust_path = builtin_thumbs.get_cached_builtin_thumb("Grunge Rust")
        original_png = rust_path.read_bytes()
        with patch("blend_painter_3d.core.builtin_thumbs._prepare_studio", side_effect=RuntimeError("test failure")):
            assert generate_one("Grunge Rust", force=True)["failed"] == 1
        assert rust_path.read_bytes() == original_png
        manifest_path = cache / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["entries"]["Grunge Rust"]["hash"] = "0" * 24
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        assert generate_one("Grunge Rust")["generated"] == 1
        rust_path.unlink()
        assert generate_one("Grunge Rust")["generated"] == 1
        assert generate_one("Grunge Rust", force=True)["generated"] == 1
        assert _blocks() == before, (before, _blocks())
        assert bpy.ops.bp.generate_builtin_thumbs() == {"FINISHED"}
        cache_count = len(list(cache.glob("*.png")))
        assert cache_count == len(builtin_thumbs.list_renderable_builtin_names()), cache_count
        assert not list(cache.glob(".*.tmp*"))
        assert _blocks() == before, (before, _blocks())
        previews.invalidate_library_cache()

    assert not (ROOT / "src/blend_painter_3d/assets/thumbnails").exists()
    print(f"[PASS] {cache_count} builtin Cycles thumbnails, incremental cache, fallback and zero data leaks", flush=True)


def _event(key, *, alt=False):
    return SimpleNamespace(type=key, value="PRESS", alt=alt, mouse_x=0, mouse_y=0)


def test_decals(directory):
    obj, mat, tree, output = _plane("Decal Reflection Fixture")
    pixels = np.ones((32, 32, 4), dtype=np.float32)
    pixels[:16, :16, :3] = (1.0, 0.03, 0.03)
    pixels[:16, 16:, :3] = (0.03, 1.0, 0.03)
    pixels[16:, :16, :3] = (0.03, 0.03, 1.0)
    pixels[16:, 16:, :3] = (1.0, 0.8, 0.03)
    image = bpy.data.images.new("Four directional quadrants", width=32, height=32, alpha=True)
    filepath = directory / "four_quadrants.png"
    try:
        image.pixels.foreach_set(pixels.ravel())
        image.file_format = "PNG"
        image.save(filepath=str(filepath))
    finally:
        bpy.data.images.remove(image)
    assert bpy.ops.bp.new_decal(filepath=str(filepath), mode="BASIC", place_interactively=False) == {"FINISHED"}
    node = tree.nodes.active
    projector = decal_engine.get_decal_projector(node)
    assert projector is not None
    bsdf = output.inputs["Surface"].links[0].from_node
    tree.links.new(node.outputs["Color"], bsdf.inputs["Base Color"])
    tree.links.new(node.outputs["Mask"], bsdf.inputs["Alpha"])
    matrix = decal_placer.projector_matrix((0, 0, 0), (0, 0, 1), math.radians(23), (1.2, 0.9, 0.43),
                                          flip_y=True)
    front, back = 0.27, 0.66
    vertices, cage, detail = decal_placer.build_projection_box_geometry(matrix, front, back, (1.2, 0.9, 0.43))
    assert len(cage) == 16 and len(detail) == 8
    local = [matrix.inverted() @ vertex for vertex in vertices[:12]]
    np.testing.assert_allclose([point.z for point in local], [0.0] * 4 + [front] * 4 + [-back] * 4, atol=1e-6)
    np.testing.assert_allclose([vertex.z for vertex in vertices[:12]],
                               [0.0] * 4 + [front * 0.43] * 4 + [-back * 0.43] * 4, atol=1e-6)
    hint = decal_placer.format_placement_hud_lines(SimpleNamespace(
        scale=(1.2, 0.9, 0.43), spin=math.radians(-23), depth={"Depth Front": front, "Depth Back": back},
        flip_x=True, flip_y=True, stamps=2,
    ))
    assert hint == ("Size: 1.20 x 0.90", "Spin: -23 deg", "Depth: +0.27 / -0.66", "Flip: XY", "Stamps: 2")

    ctx = bpy.context
    projector.matrix_world = matrix
    decal_placer._preserve_flip_axes(projector, False, True)
    ctx.view_layer.update()
    with patch.object(decal_placer, "_viewport", return_value=(None, None)):
        placement = decal_placer.DecalPlacement(ctx, tree, node, projector, "", False, False)
        try:
            basis, depth, spin = placement.original_basis.copy(), placement.original_depth.copy(), placement.spin
            assert placement.flip_y and not placement.flip_x and abs(spin - math.radians(23)) < 1e-5
            assert placement.handle(ctx, _event("X")) == {"RUNNING_MODAL"}
            assert placement.flip_y and placement.flip_x
            placement.handle(ctx, _event("Y"))
            assert placement.flip_x and not placement.flip_y
            for key, alt in (("ZERO", False), ("NUMPAD_0", False), ("R", True)):
                placement.spin = 0.6
                placement.handle(ctx, _event(key, alt=alt))
                assert placement.spin == 0
            placement.handle(ctx, _event("R"))
            assert placement.drag == "Spin"
            placement.adjust(ctx, "Depth", 2, False)
            assert placement.depth != depth
            assert placement.handle(ctx, _event("ESC")) == {"CANCELLED"}
            assert placement.flip_y and not placement.flip_x and placement.spin == spin and placement.depth == depth
            np.testing.assert_allclose(np.asarray(projector.matrix_basis), np.asarray(basis), atol=1e-6)
        finally:
            placement.close(ctx)

    expected = None
    expected_mask = None
    budgets = []
    for flip_x, flip_y in ((False, False), (True, False), (False, True), (True, True)):
        projector.matrix_world = decal_placer.projector_matrix(
            (0, 0, 0), (0, 0, 1), 0.0, (1, 1, 0.5), flip_x=flip_x, flip_y=flip_y,
        )
        ctx.view_layer.update()
        budgets.append(shader_stats.analyze_material(mat, force=True))
        color = _bake(obj, mat, node.outputs["Color"])[5:-5, 5:-5]
        mask = _bake(obj, mat, node.outputs["Mask"])[5:-5, 5:-5]
        assert np.isfinite(color).all() and mask.min() > 0.95
        if expected is None:
            expected, expected_mask = color, mask
            assert color[8, 8, 0] > 0.7 and color[8, -8, 1] > 0.7 and color[-8, 8, 2] > 0.7
        else:
            x, y = -1 if flip_x else 1, -1 if flip_y else 1
            difference = _delta(color, expected[::y, ::x])
            assert difference < 0.02 and _delta(color, expected) > 0.15, (flip_x, flip_y, difference)
            np.testing.assert_allclose(mask, expected_mask[::y, ::x], atol=0.01, rtol=0)
            print(f"[DECAL] X={flip_x} Y={flip_y} mirror MAE={difference:.6f}; mask min={mask.min():.6f}", flush=True)
    assert all(budget == budgets[0] for budget in budgets)
    print("[PASS] Projection cage, HUD, flip/reset/cancel and Cycles CPU reflection pixels", flush=True)


def run_tests():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        blend_painter_3d.register()
        try:
            scene = bpy.context.scene
            scene.render.threads_mode = "FIXED"
            scene.render.threads = min(8, scene.render.threads)
            with TemporaryDirectory() as tmp:
                directory = Path(tmp)
                test_presets()
                test_viewer(directory)
                test_thumbnails(directory)
                test_decals(directory)
        finally:
            blend_painter_3d.unregister()
        assert not [warning for warning in caught if issubclass(warning.category, DeprecationWarning)], caught
    print("[PASS] Codex improvements verified in Blender", flush=True)


if __name__ == "__main__":
    run_tests()
