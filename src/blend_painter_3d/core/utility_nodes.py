# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 PainterNext

"""Clean-room procedural Blender 5.3+ utility, mask, blend, metal & decal coordinate node builders."""

from __future__ import annotations

import math
from typing import Callable

import bpy

from .node_builders import _add_normal_fallback, _add_socket, mix_sockets

# Ordered registry: group_name -> (category_id, icon_name, bilingual_search_tags)
BUILTIN_UTILITY_SPECS: dict[str, tuple[str, str, tuple[str, ...]]] = {
    # Grunges
    "BP Grunge": (
        "grunges",
        "bp_masks",
        ("grunge", "dirt", "noise", "wear", "roughness", "stain", "グランジ", "汚れ", "ムラ"),
    ),
    # Imperfections & Masks
    "Edges": ("imperfections", "bp_mask_edges", ("edge", "ao", "wear", "damage", "エッジ", "傷")),
    "Cavity": ("imperfections", "bp_mask_cavity", ("cavity", "ao", "dirt", "crevice", "キャビティ", "凹み", "汚れ")),
    "All Edges": ("imperfections", "bp_mask_edges", ("edge", "bevel", "wear", "全エッジ", "ベベル")),
    "Plane Borders": ("imperfections", "bp_masks", ("border", "uv", "frame", "境界")),
    "Normal Edge": ("imperfections", "bp_mask_edges", ("normal", "edge", "法線", "エッジ")),
    "Slope": ("imperfections", "bp_masks", ("slope", "angle", "top", "terrain", "傾斜", "上面")),
    "Altitude": ("imperfections", "bp_masks", ("altitude", "height", "gradient", "高さ", "高度")),
    "Directional Mask": ("imperfections", "bp_masks", ("directional", "vector", "normal", "方向")),
    "Streaks Mask": ("imperfections", "bp_mask_streaks", ("streak", "drip", "rain", "垂れ", "雨だれ")),
    "Local Mask": ("imperfections", "bp_masks", ("local", "projector", "mask", "ローカル")),
    "Painted Mask": ("imperfections", "bp_paint_mask", ("paint", "mask", "brush", "ペイント", "マスク")),
    "BP Weathering": (
        "imperfections",
        "bp_mask_curvature",
        ("weathering", "wear", "dirt", "edge", "cavity", "rust", "ウェザリング", "劣化", "錆"),
    ),
    # Shaders & Math / Mask Blending
    "Screen": ("shaders", "bp_mask_adjust", ("math", "blend", "screen", "mask", "合成", "マスク")),
    "Lighten": ("shaders", "bp_mask_adjust", ("math", "blend", "lighten", "max", "mask", "合成", "マスク")),
    "Overlay": ("shaders", "bp_mask_adjust", ("math", "blend", "overlay", "mask", "合成", "マスク")),
    "Difference": ("shaders", "bp_mask_adjust", ("math", "blend", "difference", "subtract", "mask", "差分", "マスク")),
    "Multiply": ("shaders", "bp_mask_adjust", ("math", "blend", "multiply", "mask", "乗算", "マスク")),
    "Math Mix": ("shaders", "bp_mask_adjust", ("math", "blend", "mix", "mask", "合成", "マスク")),
    "Shift/Sharpen": ("shaders", "bp_mask_adjust", ("math", "shift", "sharpen", "contrast", "コントラスト", "マスク")),
    "Invert": ("shaders", "bp_mask_adjust", ("math", "invert", "mask", "反転", "マスク")),
    "Gradient to Grunge": ("shaders", "bp_mask_adjust", ("grunge", "gradient", "breakup", "mask", "グランジ", "マスク")),
    "Image Data Extractor": ("shaders", "bp_utilities", ("image", "pbr", "extract", "roughness", "normal", "画像")),
    # Metal Reflectance Colors
    "Iron": ("metal", "bp_layer", ("metal", "iron", "pbr", "color", "金属", "鉄")),
    "Aluminium": ("metal", "bp_layer", ("metal", "aluminium", "aluminum", "pbr", "color", "金属", "アルミ")),
    "Gold": ("metal", "bp_layer", ("metal", "gold", "pbr", "color", "金属", "金")),
    "Platinum": ("metal", "bp_layer", ("metal", "platinum", "pbr", "color", "金属", "プラチナ")),
    "Copper": ("metal", "bp_layer", ("metal", "copper", "pbr", "color", "金属", "銅")),
    "CuO": ("metal", "bp_layer", ("metal", "copper", "oxide", "pbr", "color", "金属", "酸化銅")),
    "Brass": ("metal", "bp_layer", ("metal", "brass", "pbr", "color", "金属", "真鍮")),
    "Silver": ("metal", "bp_layer", ("metal", "silver", "pbr", "color", "金属", "銀")),
    # Decal Coordinate Modules
    "BP Grid Array": ("decals", "bp_decal", ("decal", "array", "grid", "coordinates", "デカール", "配列")),
    "BP Symmetry Coords": ("decals", "bp_decal", ("decal", "symmetry", "mirror", "coordinates", "デカール", "対称")),
    "BP Circular Array": ("decals", "bp_decal", ("decal", "circular", "radial", "array", "coordinates", "デカール", "円形")),
}

_METAL_LINEAR_COLORS: dict[str, tuple[float, float, float, float]] = {
    "Iron": (0.560, 0.570, 0.580, 1.0),
    "Aluminium": (0.913, 0.921, 0.925, 1.0),
    "Gold": (1.000, 0.766, 0.336, 1.0),
    "Platinum": (0.672, 0.637, 0.585, 1.0),
    "Copper": (0.955, 0.637, 0.538, 1.0),
    "CuO": (0.145, 0.165, 0.140, 1.0),
    "Brass": (0.910, 0.778, 0.423, 1.0),
    "Silver": (0.972, 0.960, 0.915, 1.0),
}


def has_builtin_utility_group(name: str) -> bool:
    """Return True if group_name is provided by the clean-room built-in builders."""
    return name in BUILTIN_UTILITY_SPECS


def list_builtin_utility_entries() -> list[tuple[str, str, str, tuple[str, ...]]]:
    """Return ordered (category_id, group_name, icon_name, tags) entries for the Library UI."""
    return [
        (cat_id, name, icon_name, tags)
        for name, (cat_id, icon_name, tags) in BUILTIN_UTILITY_SPECS.items()
    ]


# ---------------------------------------------------------------------------
# Internal Node Construction Helpers (pure Blender 5.3+)
# ---------------------------------------------------------------------------


def _new_group(name: str) -> tuple[bpy.types.ShaderNodeTree, bpy.types.Node, bpy.types.Node]:
    nt = bpy.data.node_groups.new(name, "ShaderNodeTree")
    gin = nt.nodes.new("NodeGroupInput")
    gin.name = "Group Input"
    gin.location = (-800.0, 0.0)
    gout = nt.nodes.new("NodeGroupOutput")
    gout.name = "Group Output"
    gout.location = (600.0, 0.0)
    return nt, gin, gout


def _math(
    nt: bpy.types.NodeTree,
    operation: str,
    *values,
    clamp: bool = False,
    loc: tuple[float, float] = (0.0, 0.0),
) -> bpy.types.NodeSocket:
    node = nt.nodes.new("ShaderNodeMath")
    node.operation = operation
    node.use_clamp = clamp
    node.location = loc
    for idx, val in enumerate(values):
        if isinstance(val, bpy.types.NodeSocket):
            nt.links.new(val, node.inputs[idx])
        elif val is not None:
            node.inputs[idx].default_value = val
    return node.outputs["Value"]


def _vmath(
    nt: bpy.types.NodeTree,
    operation: str,
    *values,
    loc: tuple[float, float] = (0.0, 0.0),
) -> bpy.types.NodeSocket:
    node = nt.nodes.new("ShaderNodeVectorMath")
    node.operation = operation
    node.location = loc
    inputs = (node.inputs[0], node.inputs["Scale"]) if operation == "SCALE" else node.inputs
    for idx, val in enumerate(values):
        if isinstance(val, bpy.types.NodeSocket):
            nt.links.new(val, inputs[idx])
        elif val is not None:
            inputs[idx].default_value = val
    out_name = "Value" if operation in {"DOT_PRODUCT", "LENGTH", "DISTANCE"} else "Vector"
    return node.outputs[out_name]


def _mix_float(
    nt: bpy.types.NodeTree,
    factor,
    a,
    b,
    *,
    clamp_factor: bool = True,
    loc: tuple[float, float] = (0.0, 0.0),
) -> bpy.types.NodeSocket:
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "FLOAT"
    mix.clamp_factor = clamp_factor
    mix.location = loc
    f_in, a_in, b_in, r_out = mix_sockets(mix)
    for val, sock in ((factor, f_in), (a, a_in), (b, b_in)):
        if isinstance(val, bpy.types.NodeSocket):
            nt.links.new(val, sock)
        elif val is not None:
            sock.default_value = val
    return r_out


def _map_range(
    nt: bpy.types.NodeTree,
    value,
    from_min=0.0,
    from_max=1.0,
    to_min=0.0,
    to_max=1.0,
    *,
    clamp: bool = True,
    loc: tuple[float, float] = (0.0, 0.0),
) -> bpy.types.NodeSocket:
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.data_type = "FLOAT"
    mr.clamp = clamp
    mr.location = loc
    for val, name in (
        (value, "Value"),
        (from_min, "From Min"),
        (from_max, "From Max"),
        (to_min, "To Min"),
        (to_max, "To Max"),
    ):
        if isinstance(val, bpy.types.NodeSocket):
            nt.links.new(val, mr.inputs[name])
        elif val is not None:
            mr.inputs[name].default_value = val
    return mr.outputs["Result"]


def _noise_4d(
    nt: bpy.types.NodeTree,
    vec_sock: bpy.types.NodeSocket,
    w_val,
    scale_val,
    detail_val=6.0,
    roughness_val=0.55,
    *,
    loc: tuple[float, float] = (-300.0, 0.0),
) -> bpy.types.NodeSocket:
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.noise_dimensions = "4D"
    noise.noise_type = "FBM"
    noise.normalize = True
    noise.location = loc
    nt.links.new(vec_sock, noise.inputs["Vector"])
    for val, sname in (
        (w_val, "W"),
        (scale_val, "Scale"),
        (detail_val, "Detail"),
        (roughness_val, "Roughness"),
    ):
        if isinstance(val, bpy.types.NodeSocket):
            nt.links.new(val, noise.inputs[sname])
        elif val is not None:
            noise.inputs[sname].default_value = val
    return noise.outputs["Fac"]


def _remapped_contrast_pair(
    nt: bpy.types.NodeTree,
    val_sock: bpy.types.NodeSocket,
    center_sock: bpy.types.NodeSocket,
    contrast_sock: bpy.types.NodeSocket,
    *,
    loc_x: float = 0.0,
) -> tuple[bpy.types.NodeSocket, bpy.types.NodeSocket]:
    """Compute crisp Mask and softer Smooth Mask around center_sock with width from contrast_sock."""
    inv_c = _math(nt, "SUBTRACT", 1.0, contrast_sock, clamp=True, loc=(loc_x - 240.0, 80.0))
    half_w = _math(nt, "MULTIPLY", inv_c, 0.45, loc=(loc_x - 100.0, 80.0))
    safe_w = _math(nt, "MAXIMUM", half_w, 0.005, loc=(loc_x + 40.0, 80.0))
    lo = _math(nt, "SUBTRACT", center_sock, safe_w, loc=(loc_x + 180.0, 120.0))
    hi = _math(nt, "ADD", center_sock, safe_w, loc=(loc_x + 180.0, -20.0))
    mask = _map_range(nt, val_sock, lo, hi, 0.0, 1.0, clamp=True, loc=(loc_x + 340.0, 100.0))

    smooth_w = _math(nt, "ADD", safe_w, 0.15, loc=(loc_x + 40.0, -140.0))
    slo = _math(nt, "SUBTRACT", center_sock, smooth_w, loc=(loc_x + 180.0, -140.0))
    shi = _math(nt, "ADD", center_sock, smooth_w, loc=(loc_x + 180.0, -240.0))
    smooth = _map_range(nt, val_sock, slo, shi, 0.0, 1.0, clamp=True, loc=(loc_x + 340.0, -140.0))
    return mask, smooth


# ---------------------------------------------------------------------------
# Individual Clean-Room Group Builders
# ---------------------------------------------------------------------------


def _build_bp_grunge() -> bpy.types.ShaderNodeTree:
    nt, gin, gout = _new_group("BP Grunge")
    _add_socket(nt, "Result", "OUTPUT", "NodeSocketFloat")
    _add_socket(nt, "Roughness", "OUTPUT", "NodeSocketFloat")
    _add_socket(nt, "Normal", "OUTPUT", "NodeSocketVector")

    _add_socket(nt, "Seed", "INPUT", "NodeSocketFloat", default=0.0, min_val=-1000.0, max_val=1000.0)
    _add_socket(nt, "Scale", "INPUT", "NodeSocketFloat", default=3.0, min_val=0.01, max_val=500.0)
    _add_socket(nt, "Details", "INPUT", "NodeSocketFloat", default=8.0, min_val=0.0, max_val=15.0)
    _add_socket(nt, "Contrast", "INPUT", "NodeSocketFloat", default=1.5, min_val=0.0, max_val=10.0)
    _add_socket(nt, "Clamp", "INPUT", "NodeSocketFloat", default=1.0, min_val=0.0, max_val=1.0)
    _add_socket(nt, "Roughness Min", "INPUT", "NodeSocketFloat", default=0.2, min_val=0.0, max_val=1.0)
    _add_socket(nt, "Roughness Max", "INPUT", "NodeSocketFloat", default=0.8, min_val=0.0, max_val=1.0)
    _add_socket(nt, "Normal Strength", "INPUT", "NodeSocketFloat", default=0.2, min_val=0.0, max_val=5.0)

    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-780.0, 140.0)

    n1 = _noise_4d(nt, tc.outputs["Object"], gin.outputs["Seed"], gin.outputs["Scale"], gin.outputs["Details"], 0.6, loc=(-540.0, 200.0))
    fine_scale = _math(nt, "MULTIPLY", gin.outputs["Scale"], 2.35, loc=(-540.0, -40.0))
    fine_seed = _math(nt, "ADD", gin.outputs["Seed"], 17.3, loc=(-540.0, -160.0))
    n2 = _noise_4d(nt, tc.outputs["Object"], fine_seed, fine_scale, gin.outputs["Details"], 0.65, loc=(-360.0, -40.0))

    blended = _mix_float(nt, 0.35, n1, n2, loc=(-160.0, 140.0))
    centered = _math(nt, "SUBTRACT", blended, 0.5, loc=(0.0, 140.0))
    scaled = _math(nt, "MULTIPLY", centered, gin.outputs["Contrast"], loc=(140.0, 140.0))
    raw_res = _math(nt, "ADD", scaled, 0.5, clamp=False, loc=(280.0, 200.0))
    clamped_res = _math(nt, "ADD", scaled, 0.5, clamp=True, loc=(280.0, 60.0))
    result = _mix_float(nt, gin.outputs["Clamp"], raw_res, clamped_res, loc=(440.0, 140.0))
    nt.links.new(result, gout.inputs["Result"])

    rough = _map_range(nt, result, 0.0, 1.0, gin.outputs["Roughness Min"], gin.outputs["Roughness Max"], clamp=True, loc=(440.0, -40.0))
    nt.links.new(rough, gout.inputs["Roughness"])

    # Bump ONLY feeds Normal output so downstream scalar users (Wear & Dirt) keep 0 Bump nodes
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Distance"].default_value = 0.02
    bump.location = (440.0, -240.0)
    nt.links.new(gin.outputs["Normal Strength"], bump.inputs["Strength"])
    nt.links.new(result, bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], gout.inputs["Normal"])
    return nt


def _build_ao_edge_mask(name: str, inside: bool) -> bpy.types.ShaderNodeTree:
    nt, gin, gout = _new_group(name)
    _add_socket(nt, "Mask", "OUTPUT", "NodeSocketFloat")
    _add_socket(nt, "Smooth Mask", "OUTPUT", "NodeSocketFloat")

    _add_socket(nt, "Distance", "INPUT", "NodeSocketFloat", default=0.2, min_val=0.0, max_val=10.0)
    _add_socket(nt, "Threshold", "INPUT", "NodeSocketFloat", default=0.5, min_val=0.0, max_val=1.0)
    _add_socket(nt, "Seed", "INPUT", "NodeSocketFloat", default=0.0, min_val=-1000.0, max_val=1000.0)
    _add_socket(nt, "Scale", "INPUT", "NodeSocketFloat", default=5.0, min_val=0.01, max_val=500.0)
    _add_socket(nt, "Strength", "INPUT", "NodeSocketFloat", default=0.0, min_val=0.0, max_val=1.0)
    _add_socket(nt, "Contrast", "INPUT", "NodeSocketFloat", default=0.2, min_val=0.0, max_val=1.0)

    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 8
    ao.inside = inside
    ao.only_local = True
    ao.location = (-560.0, 140.0)
    nt.links.new(gin.outputs["Distance"], ao.inputs["Distance"])
    inv_ao = _math(nt, "SUBTRACT", 1.0, ao.outputs["AO"], clamp=True, loc=(-360.0, 140.0))

    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-780.0, -180.0)
    noise = _noise_4d(nt, tc.outputs["Object"], gin.outputs["Seed"], gin.outputs["Scale"], 6.0, 0.55, loc=(-560.0, -160.0))
    noise_off = _math(nt, "SUBTRACT", noise, 0.5, loc=(-360.0, -160.0))
    noise_scaled = _math(nt, "MULTIPLY", noise_off, gin.outputs["Strength"], loc=(-200.0, -160.0))
    broken = _math(nt, "ADD", inv_ao, noise_scaled, clamp=True, loc=(-120.0, 80.0))

    mask, smooth = _remapped_contrast_pair(nt, broken, gin.outputs["Threshold"], gin.outputs["Contrast"], loc_x=140.0)
    nt.links.new(mask, gout.inputs["Mask"])
    nt.links.new(smooth, gout.inputs["Smooth Mask"])
    return nt


def _build_all_edges() -> bpy.types.ShaderNodeTree:
    nt, gin, gout = _new_group("All Edges")
    _add_socket(nt, "Mask", "OUTPUT", "NodeSocketFloat")
    _add_socket(nt, "Distance", "INPUT", "NodeSocketFloat", default=0.05, min_val=0.0, max_val=5.0)
    _add_socket(nt, "Mask Strength", "INPUT", "NodeSocketFloat", default=1.0, min_val=0.0, max_val=5.0)
    _add_socket(nt, "Seed", "INPUT", "NodeSocketFloat", default=0.0, min_val=-1000.0, max_val=1000.0)
    _add_socket(nt, "Scale", "INPUT", "NodeSocketFloat", default=5.0, min_val=0.01, max_val=500.0)
    _add_socket(nt, "Strength", "INPUT", "NodeSocketFloat", default=0.0, min_val=0.0, max_val=1.0)

    bevel = nt.nodes.new("ShaderNodeBevel")
    bevel.samples = 8
    bevel.location = (-560.0, 180.0)
    nt.links.new(gin.outputs["Distance"], bevel.inputs["Radius"])

    geom = nt.nodes.new("ShaderNodeNewGeometry")
    geom.location = (-560.0, 0.0)

    dot = _vmath(nt, "DOT_PRODUCT", bevel.outputs["Normal"], geom.outputs["Normal"], loc=(-360.0, 120.0))
    edge = _math(nt, "SUBTRACT", 1.0, dot, clamp=True, loc=(-200.0, 120.0))
    boosted = _math(nt, "MULTIPLY", edge, gin.outputs["Mask Strength"], clamp=True, loc=(-20.0, 120.0))

    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-560.0, -220.0)
    noise = _noise_4d(nt, tc.outputs["Object"], gin.outputs["Seed"], gin.outputs["Scale"], 6.0, 0.55, loc=(-360.0, -220.0))
    modulated = _math(nt, "MULTIPLY", boosted, noise, loc=(-20.0, -140.0))
    out = _mix_float(nt, gin.outputs["Strength"], boosted, modulated, loc=(220.0, 40.0))
    nt.links.new(out, gout.inputs["Mask"])
    return nt


def _build_plane_borders() -> bpy.types.ShaderNodeTree:
    nt, gin, gout = _new_group("Plane Borders")
    _add_socket(nt, "Mask", "OUTPUT", "NodeSocketFloat")
    _add_socket(nt, "Border Width", "INPUT", "NodeSocketFloat", default=0.05, min_val=0.0, max_val=0.5)
    _add_socket(nt, "Softness", "INPUT", "NodeSocketFloat", default=0.02, min_val=0.0, max_val=0.5)

    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-600.0, 0.0)
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep.location = (-420.0, 0.0)
    nt.links.new(tc.outputs["UV"], sep.inputs["Vector"])

    rx = _math(nt, "SUBTRACT", 1.0, sep.outputs["X"], loc=(-220.0, 120.0))
    ry = _math(nt, "SUBTRACT", 1.0, sep.outputs["Y"], loc=(-220.0, -80.0))
    mx = _math(nt, "MINIMUM", sep.outputs["X"], rx, loc=(-40.0, 120.0))
    my = _math(nt, "MINIMUM", sep.outputs["Y"], ry, loc=(-40.0, -80.0))
    dist = _math(nt, "MINIMUM", mx, my, loc=(120.0, 20.0))
    soft = _math(nt, "MAXIMUM", gin.outputs["Softness"], 0.0005, loc=(120.0, -160.0))
    hi = _math(nt, "ADD", gin.outputs["Border Width"], soft, loc=(260.0, -120.0))
    mask = _map_range(nt, dist, gin.outputs["Border Width"], hi, 1.0, 0.0, clamp=True, loc=(420.0, 20.0))
    nt.links.new(mask, gout.inputs["Mask"])
    return nt


def _build_normal_edge() -> bpy.types.ShaderNodeTree:
    nt, gin, gout = _new_group("Normal Edge")
    _add_socket(nt, "Mask", "OUTPUT", "NodeSocketFloat")
    _add_socket(nt, "Normal", "INPUT", "NodeSocketVector", default=(0.0, 0.0, 0.0))
    _add_socket(nt, "Contrast", "INPUT", "NodeSocketFloat", default=2.0, min_val=0.0, max_val=20.0)
    _add_socket(nt, "Texture", "INPUT", "NodeSocketFloat", default=0.0, min_val=-2.0, max_val=2.0)

    geom = nt.nodes.new("ShaderNodeNewGeometry")
    geom.location = (-560.0, -140.0)
    resolved_n = _add_normal_fallback(nt, gin.outputs["Normal"], geom.outputs["Normal"], loc_x=-360.0, loc_y=80.0)
    dot = _vmath(nt, "DOT_PRODUCT", resolved_n, geom.outputs["Normal"], loc=(-60.0, 20.0))
    diff = _math(nt, "SUBTRACT", 1.0, dot, clamp=True, loc=(100.0, 20.0))
    plus_tex = _math(nt, "ADD", diff, gin.outputs["Texture"], loc=(240.0, 20.0))
    mask = _math(nt, "MULTIPLY", plus_tex, gin.outputs["Contrast"], clamp=True, loc=(400.0, 20.0))
    nt.links.new(mask, gout.inputs["Mask"])
    return nt


def _build_slope() -> bpy.types.ShaderNodeTree:
    nt, gin, gout = _new_group("Slope")
    _add_socket(nt, "Mask", "OUTPUT", "NodeSocketFloat")
    _add_socket(nt, "Inverted Mask", "OUTPUT", "NodeSocketFloat")

    _add_socket(nt, "Angle", "INPUT", "NodeSocketFloat", default=0.5, min_val=0.0, max_val=1.0)
    _add_socket(nt, "Contrast", "INPUT", "NodeSocketFloat", default=0.2, min_val=0.0, max_val=1.0)
    _add_socket(nt, "Height", "INPUT", "NodeSocketFloat", default=0.0, min_val=0.0, max_val=1.0)
    _add_socket(nt, "Geometry/Height map", "INPUT", "NodeSocketFloat", default=0.0, min_val=0.0, max_val=1.0)

    geom = nt.nodes.new("ShaderNodeNewGeometry")
    geom.location = (-560.0, 120.0)
    dot = _vmath(nt, "DOT_PRODUCT", geom.outputs["Normal"], (0.0, 0.0, 1.0), loc=(-360.0, 120.0))
    slope01 = _map_range(nt, dot, -1.0, 1.0, 0.0, 1.0, clamp=True, loc=(-180.0, 120.0))
    height_mod = _mix_float(nt, gin.outputs["Geometry/Height map"], slope01, gin.outputs["Height"], loc=(0.0, 120.0))
    mask, _ = _remapped_contrast_pair(nt, height_mod, gin.outputs["Angle"], gin.outputs["Contrast"], loc_x=180.0)
    inv = _math(nt, "SUBTRACT", 1.0, mask, clamp=True, loc=(420.0, -140.0))
    nt.links.new(mask, gout.inputs["Mask"])
    nt.links.new(inv, gout.inputs["Inverted Mask"])
    return nt


def _build_altitude() -> bpy.types.ShaderNodeTree:
    nt, gin, gout = _new_group("Altitude")
    _add_socket(nt, "Mask", "OUTPUT", "NodeSocketFloat")
    _add_socket(nt, "Inverted Mask", "OUTPUT", "NodeSocketFloat")

    _add_socket(nt, "Height", "INPUT", "NodeSocketFloat", default=0.0)
    _add_socket(nt, "Contrast", "INPUT", "NodeSocketFloat", default=0.5, min_val=0.0, max_val=1.0)
    _add_socket(nt, "Distortion Strength", "INPUT", "NodeSocketFloat", default=0.0, min_val=0.0, max_val=10.0)
    _add_socket(nt, "Distortion Scale", "INPUT", "NodeSocketFloat", default=3.0, min_val=0.01, max_val=500.0)
    _add_socket(nt, "Distortion Roughness", "INPUT", "NodeSocketFloat", default=0.5, min_val=0.0, max_val=1.0)

    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-680.0, 60.0)
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep.location = (-480.0, 140.0)
    nt.links.new(tc.outputs["Object"], sep.inputs["Vector"])

    noise = _noise_4d(
        nt, tc.outputs["Object"], 0.0, gin.outputs["Distortion Scale"], 6.0, gin.outputs["Distortion Roughness"],
        loc=(-480.0, -120.0),
    )
    noff = _math(nt, "SUBTRACT", noise, 0.5, loc=(-280.0, -120.0))
    ndelta = _math(nt, "MULTIPLY", noff, gin.outputs["Distortion Strength"], loc=(-120.0, -120.0))
    z_dist = _math(nt, "ADD", sep.outputs["Z"], ndelta, loc=(60.0, 80.0))

    inv_c = _math(nt, "SUBTRACT", 1.0, gin.outputs["Contrast"], clamp=True, loc=(60.0, -120.0))
    half_w = _math(nt, "MAXIMUM", _math(nt, "MULTIPLY", inv_c, 0.5, loc=(180.0, -120.0)), 0.005, loc=(300.0, -120.0))
    lo = _math(nt, "SUBTRACT", gin.outputs["Height"], half_w, loc=(300.0, 80.0))
    hi = _math(nt, "ADD", gin.outputs["Height"], half_w, loc=(300.0, -10.0))
    mask = _map_range(nt, z_dist, lo, hi, 0.0, 1.0, clamp=True, loc=(440.0, 80.0))
    inv = _math(nt, "SUBTRACT", 1.0, mask, clamp=True, loc=(440.0, -120.0))
    nt.links.new(mask, gout.inputs["Mask"])
    nt.links.new(inv, gout.inputs["Inverted Mask"])
    return nt


def _build_directional_mask() -> bpy.types.ShaderNodeTree:
    nt, gin, gout = _new_group("Directional Mask")
    _add_socket(nt, "Mask", "OUTPUT", "NodeSocketFloat")

    _add_socket(nt, "Direction", "INPUT", "NodeSocketVector", default=(0.0, 0.0, 1.0))
    _add_socket(nt, "Contrast", "INPUT", "NodeSocketFloat", default=0.5, min_val=0.0, max_val=1.0)
    _add_socket(nt, "Threshold", "INPUT", "NodeSocketFloat", default=0.5, min_val=0.0, max_val=1.0)
    _add_socket(nt, "Seed", "INPUT", "NodeSocketFloat", default=0.0, min_val=-1000.0, max_val=1000.0)
    _add_socket(nt, "Scale", "INPUT", "NodeSocketFloat", default=5.0, min_val=0.01, max_val=500.0)
    _add_socket(nt, "Strength", "INPUT", "NodeSocketFloat", default=0.0, min_val=0.0, max_val=1.0)

    geom = nt.nodes.new("ShaderNodeNewGeometry")
    geom.location = (-600.0, 160.0)
    ndir = _vmath(nt, "NORMALIZE", gin.outputs["Direction"], loc=(-420.0, 40.0))
    dot = _vmath(nt, "DOT_PRODUCT", geom.outputs["Normal"], ndir, loc=(-240.0, 120.0))
    val01 = _map_range(nt, dot, -1.0, 1.0, 0.0, 1.0, clamp=True, loc=(-80.0, 120.0))

    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-600.0, -160.0)
    noise = _noise_4d(nt, tc.outputs["Object"], gin.outputs["Seed"], gin.outputs["Scale"], 6.0, 0.55, loc=(-420.0, -160.0))
    ndelta = _math(nt, "MULTIPLY", _math(nt, "SUBTRACT", noise, 0.5, loc=(-240.0, -160.0)), gin.outputs["Strength"], loc=(-80.0, -160.0))
    combined = _math(nt, "ADD", val01, ndelta, clamp=True, loc=(80.0, 60.0))

    mask, _ = _remapped_contrast_pair(nt, combined, gin.outputs["Threshold"], gin.outputs["Contrast"], loc_x=240.0)
    nt.links.new(mask, gout.inputs["Mask"])
    return nt


def _build_streaks_mask() -> bpy.types.ShaderNodeTree:
    nt, gin, gout = _new_group("Streaks Mask")
    for out_name in ("Mask 1", "Mask 2", "Mask 3", "Gradient Map", "Cover Map"):
        _add_socket(nt, out_name, "OUTPUT", "NodeSocketFloat")

    _add_socket(nt, "Up/Down", "INPUT", "NodeSocketFloat", default=0.0, min_val=0.0, max_val=1.0)
    _add_socket(nt, "Length", "INPUT", "NodeSocketFloat", default=0.5, min_val=0.01, max_val=1.0)
    _add_socket(nt, "Contrast", "INPUT", "NodeSocketFloat", default=0.5, min_val=0.0, max_val=1.0)
    _add_socket(nt, "Cover Effect", "INPUT", "NodeSocketFloat", default=1.0, min_val=0.0, max_val=1.0)
    _add_socket(nt, "Seed", "INPUT", "NodeSocketFloat", default=0.0, min_val=-1000.0, max_val=1000.0)
    _add_socket(nt, "Scale", "INPUT", "NodeSocketFloat", default=5.0, min_val=0.01, max_val=500.0)
    _add_socket(nt, "Vertical Stretch", "INPUT", "NodeSocketFloat", default=4.0, min_val=0.1, max_val=50.0)

    grad_attr = nt.nodes.new("ShaderNodeAttribute")
    grad_attr.attribute_name = "bp_vertical_gradient"
    grad_attr.location = (-680.0, 200.0)

    cov_attr = nt.nodes.new("ShaderNodeAttribute")
    cov_attr.attribute_name = "bp_no_covered"
    cov_attr.location = (-680.0, -40.0)

    inv_grad = _math(nt, "SUBTRACT", 1.0, grad_attr.outputs["Fac"], clamp=True, loc=(-480.0, 120.0))
    directed_grad = _mix_float(nt, gin.outputs["Up/Down"], grad_attr.outputs["Fac"], inv_grad, loc=(-300.0, 200.0))

    start_pos = _math(nt, "SUBTRACT", 1.0, gin.outputs["Length"], clamp=True, loc=(-300.0, 40.0))
    grad_ramp = _map_range(nt, directed_grad, start_pos, 1.0, 0.0, 1.0, clamp=True, loc=(-120.0, 160.0))
    cover_gate = _mix_float(nt, gin.outputs["Cover Effect"], 1.0, cov_attr.outputs["Fac"], loc=(-120.0, -40.0))

    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-680.0, -240.0)
    z_squash = _math(nt, "DIVIDE", 1.0, _math(nt, "MAXIMUM", gin.outputs["Vertical Stretch"], 0.1, loc=(-520.0, -320.0)), loc=(-380.0, -320.0))
    comb_scale = nt.nodes.new("ShaderNodeCombineXYZ")
    comb_scale.inputs["X"].default_value = 1.0
    comb_scale.inputs["Y"].default_value = 1.0
    comb_scale.location = (-240.0, -320.0)
    nt.links.new(z_squash, comb_scale.inputs["Z"])
    stretched_vec = _vmath(nt, "MULTIPLY", tc.outputs["Object"], comb_scale.outputs["Vector"], loc=(-100.0, -260.0))
    noise = _noise_4d(nt, stretched_vec, gin.outputs["Seed"], gin.outputs["Scale"], 7.0, 0.6, loc=(80.0, -260.0))

    base = _math(nt, "MULTIPLY", grad_ramp, cover_gate, loc=(80.0, 80.0))
    streaked = _math(nt, "MULTIPLY", base, noise, loc=(240.0, 20.0))
    m1, _ = _remapped_contrast_pair(nt, streaked, 0.35, gin.outputs["Contrast"], loc_x=380.0)
    m2 = _map_range(nt, streaked, 0.25, 0.70, 0.0, 1.0, clamp=True, loc=(420.0, -240.0))
    m3 = _map_range(nt, streaked, 0.40, 0.85, 0.0, 1.0, clamp=True, loc=(420.0, -380.0))

    nt.links.new(m1, gout.inputs["Mask 1"])
    nt.links.new(m2, gout.inputs["Mask 2"])
    nt.links.new(m3, gout.inputs["Mask 3"])
    nt.links.new(grad_attr.outputs["Fac"], gout.inputs["Gradient Map"])
    nt.links.new(cov_attr.outputs["Fac"], gout.inputs["Cover Map"])
    return nt


def _build_local_mask() -> bpy.types.ShaderNodeTree:
    nt, gin, gout = _new_group("Local Mask")
    _add_socket(nt, "Mask", "OUTPUT", "NodeSocketFloat")
    _add_socket(nt, "Normal", "OUTPUT", "NodeSocketVector")

    _add_socket(nt, "Amount", "INPUT", "NodeSocketFloat", default=0.5, min_val=0.0, max_val=1.0)
    _add_socket(nt, "Contrast", "INPUT", "NodeSocketFloat", default=0.3, min_val=0.0, max_val=1.0)
    _add_socket(nt, "Scale X", "INPUT", "NodeSocketFloat", default=1.0, min_val=0.01, max_val=50.0)
    _add_socket(nt, "Scale Y", "INPUT", "NodeSocketFloat", default=1.0, min_val=0.01, max_val=50.0)
    _add_socket(nt, "Scale Z", "INPUT", "NodeSocketFloat", default=1.0, min_val=0.01, max_val=50.0)
    _add_socket(nt, "Stack - Normal", "INPUT", "NodeSocketVector", default=(0.0, 0.0, 0.0))

    # Bound to projector Empty by decal_engine.rebind_decal_projector
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-680.0, 140.0)

    comb = nt.nodes.new("ShaderNodeCombineXYZ")
    comb.location = (-500.0, -40.0)
    for ax, sname in (("X", "Scale X"), ("Y", "Scale Y"), ("Z", "Scale Z")):
        nt.links.new(_math(nt, "MAXIMUM", gin.outputs[sname], 0.001, loc=(-620.0, -40.0)), comb.inputs[ax])

    scaled = _vmath(nt, "DIVIDE", tc.outputs["Object"], comb.outputs["Vector"], loc=(-320.0, 100.0))
    dist = _vmath(nt, "LENGTH", scaled, loc=(-140.0, 100.0))
    falloff = _math(nt, "SUBTRACT", 1.0, dist, clamp=True, loc=(20.0, 100.0))
    center = _math(nt, "SUBTRACT", 1.0, gin.outputs["Amount"], clamp=True, loc=(20.0, -40.0))
    mask, _ = _remapped_contrast_pair(nt, falloff, center, gin.outputs["Contrast"], loc_x=200.0)
    nt.links.new(mask, gout.inputs["Mask"])

    resolved_n = _add_normal_fallback(nt, gin.outputs["Stack - Normal"], loc_x=-140.0, loc_y=-240.0)
    nt.links.new(resolved_n, gout.inputs["Normal"])
    return nt


def _build_painted_mask() -> bpy.types.ShaderNodeTree:
    nt, _gin, gout = _new_group("Painted Mask")
    nt["bp_is_painted_mask"] = True
    _add_socket(nt, "Mask", "OUTPUT", "NodeSocketFloat")

    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-480.0, 0.0)
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.location = (-220.0, 0.0)
    bw = nt.nodes.new("ShaderNodeRGBToBW")
    bw.location = (120.0, 0.0)

    nt.links.new(tc.outputs["UV"], tex.inputs["Vector"])
    nt.links.new(tex.outputs["Color"], bw.inputs["Color"])
    nt.links.new(bw.outputs["Val"], gout.inputs["Mask"])
    return nt


def _build_bp_weathering() -> bpy.types.ShaderNodeTree:
    nt, gin, gout = _new_group("BP Weathering")
    _add_socket(nt, "Edges", "OUTPUT", "NodeSocketFloat")
    _add_socket(nt, "Cavity", "OUTPUT", "NodeSocketFloat")
    _add_socket(nt, "All in One", "OUTPUT", "NodeSocketFloat")

    _add_socket(nt, "Edge Distance", "INPUT", "NodeSocketFloat", default=0.2, min_val=0.0, max_val=10.0)
    _add_socket(nt, "Edges Threshold", "INPUT", "NodeSocketFloat", default=0.5, min_val=0.0, max_val=1.0)
    _add_socket(nt, "Cavity Distance", "INPUT", "NodeSocketFloat", default=0.2, min_val=0.0, max_val=10.0)
    _add_socket(nt, "Cavities Threshold", "INPUT", "NodeSocketFloat", default=0.5, min_val=0.0, max_val=1.0)
    _add_socket(nt, "Seed", "INPUT", "NodeSocketFloat", default=0.0, min_val=-1000.0, max_val=1000.0)
    _add_socket(nt, "Scale", "INPUT", "NodeSocketFloat", default=5.0, min_val=0.01, max_val=500.0)
    _add_socket(nt, "Grunge Strength", "INPUT", "NodeSocketFloat", default=0.35, min_val=0.0, max_val=1.0)
    _add_socket(nt, "Contrast", "INPUT", "NodeSocketFloat", default=0.25, min_val=0.0, max_val=1.0)

    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-740.0, -240.0)
    noise = _noise_4d(nt, tc.outputs["Object"], gin.outputs["Seed"], gin.outputs["Scale"], 6.0, 0.55, loc=(-540.0, -240.0))
    ndelta = _math(nt, "MULTIPLY", _math(nt, "SUBTRACT", noise, 0.5, loc=(-360.0, -240.0)), gin.outputs["Grunge Strength"], loc=(-200.0, -240.0))

    ao_edge = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao_edge.samples = 8
    ao_edge.inside = True
    ao_edge.only_local = True
    ao_edge.location = (-540.0, 220.0)
    nt.links.new(gin.outputs["Edge Distance"], ao_edge.inputs["Distance"])
    edge_raw = _math(nt, "ADD", _math(nt, "SUBTRACT", 1.0, ao_edge.outputs["AO"], clamp=True, loc=(-340.0, 220.0)), ndelta, clamp=True, loc=(-120.0, 220.0))
    edge_mask, _ = _remapped_contrast_pair(nt, edge_raw, gin.outputs["Edges Threshold"], gin.outputs["Contrast"], loc_x=120.0)

    ao_cav = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao_cav.samples = 8
    ao_cav.inside = False
    ao_cav.only_local = True
    ao_cav.location = (-540.0, -20.0)
    nt.links.new(gin.outputs["Cavity Distance"], ao_cav.inputs["Distance"])
    cav_raw = _math(nt, "ADD", _math(nt, "SUBTRACT", 1.0, ao_cav.outputs["AO"], clamp=True, loc=(-340.0, -20.0)), ndelta, clamp=True, loc=(-120.0, -20.0))
    cav_mask, _ = _remapped_contrast_pair(nt, cav_raw, gin.outputs["Cavities Threshold"], gin.outputs["Contrast"], loc_x=120.0)

    combined = _math(nt, "MAXIMUM", edge_mask, cav_mask, clamp=True, loc=(480.0, 0.0))
    nt.links.new(edge_mask, gout.inputs["Edges"])
    nt.links.new(cav_mask, gout.inputs["Cavity"])
    nt.links.new(combined, gout.inputs["All in One"])
    return nt


def _build_math_binary(name: str, mode: str) -> bpy.types.ShaderNodeTree:
    nt, gin, gout = _new_group(name)
    _add_socket(nt, "Value", "OUTPUT", "NodeSocketFloat")
    _add_socket(nt, "A", "INPUT", "NodeSocketFloat", default=0.5, min_val=0.0, max_val=1.0)
    _add_socket(nt, "B", "INPUT", "NodeSocketFloat", default=0.5, min_val=0.0, max_val=1.0)
    a = gin.outputs["A"]
    b = gin.outputs["B"]

    if mode == "MULTIPLY":
        out = _math(nt, "MULTIPLY", a, b, clamp=True, loc=(0.0, 0.0))
    elif mode == "LIGHTEN":
        out = _math(nt, "MAXIMUM", a, b, clamp=False, loc=(0.0, 0.0))
    elif mode == "DIFFERENCE":
        # Clamped A - B so Difference Paint subtracts painted mask strokes cleanly from upstream masks
        out = _math(nt, "SUBTRACT", a, b, clamp=True, loc=(0.0, 0.0))
    elif mode == "SCREEN":
        inv_a = _math(nt, "SUBTRACT", 1.0, a, clamp=True, loc=(-240.0, 80.0))
        inv_b = _math(nt, "SUBTRACT", 1.0, b, clamp=True, loc=(-240.0, -80.0))
        prod = _math(nt, "MULTIPLY", inv_a, inv_b, loc=(-60.0, 0.0))
        out = _math(nt, "SUBTRACT", 1.0, prod, clamp=True, loc=(140.0, 0.0))
    else:  # OVERLAY (1 - 2*(1-A)*(1-B) when A >= 0.5 else 2*A*B)
        low = _math(nt, "MULTIPLY", _math(nt, "MULTIPLY", a, b, loc=(-240.0, 120.0)), 2.0, loc=(-60.0, 120.0))
        ia = _math(nt, "SUBTRACT", 1.0, a, loc=(-360.0, -80.0))
        ib = _math(nt, "SUBTRACT", 1.0, b, loc=(-360.0, -200.0))
        high = _math(nt, "SUBTRACT", 1.0, _math(nt, "MULTIPLY", _math(nt, "MULTIPLY", ia, ib, loc=(-200.0, -140.0)), 2.0, loc=(-40.0, -140.0)), loc=(120.0, -140.0))
        gt = _math(nt, "GREATER_THAN", a, 0.5, loc=(-60.0, -320.0))
        out = _mix_float(nt, gt, low, high, loc=(280.0, 0.0))
    nt.links.new(out, gout.inputs["Value"])
    return nt


def _build_math_mix() -> bpy.types.ShaderNodeTree:
    nt, gin, gout = _new_group("Math Mix")
    _add_socket(nt, "Value", "OUTPUT", "NodeSocketFloat")
    _add_socket(nt, "Mix", "INPUT", "NodeSocketFloat", default=0.5, min_val=0.0, max_val=1.0)
    _add_socket(nt, "A", "INPUT", "NodeSocketFloat", default=0.0)
    _add_socket(nt, "B", "INPUT", "NodeSocketFloat", default=1.0)
    out = _mix_float(nt, gin.outputs["Mix"], gin.outputs["A"], gin.outputs["B"], loc=(0.0, 0.0))
    nt.links.new(out, gout.inputs["Value"])
    return nt


def _build_shift_sharpen() -> bpy.types.ShaderNodeTree:
    nt, gin, gout = _new_group("Shift/Sharpen")
    _add_socket(nt, "Value", "OUTPUT", "NodeSocketFloat")
    _add_socket(nt, "Inverted", "OUTPUT", "NodeSocketFloat")
    _add_socket(nt, "Value", "INPUT", "NodeSocketFloat", default=0.5)
    _add_socket(nt, "Falloff", "INPUT", "NodeSocketFloat", default=0.2, min_val=0.0, max_val=1.0)
    _add_socket(nt, "Shift", "INPUT", "NodeSocketFloat", default=0.5, min_val=0.0, max_val=1.0)

    half = _math(nt, "MAXIMUM", _math(nt, "MULTIPLY", gin.outputs["Falloff"], 0.5, loc=(-240.0, -80.0)), 0.001, loc=(-80.0, -80.0))
    lo = _math(nt, "SUBTRACT", gin.outputs["Shift"], half, loc=(80.0, 40.0))
    hi = _math(nt, "ADD", gin.outputs["Shift"], half, loc=(80.0, -80.0))
    val = _map_range(nt, gin.outputs["Value"], lo, hi, 0.0, 1.0, clamp=True, loc=(260.0, 40.0))
    inv = _math(nt, "SUBTRACT", 1.0, val, clamp=True, loc=(420.0, -100.0))
    nt.links.new(val, gout.inputs["Value"])
    nt.links.new(inv, gout.inputs["Inverted"])
    return nt


def _build_invert() -> bpy.types.ShaderNodeTree:
    nt, gin, gout = _new_group("Invert")
    _add_socket(nt, "Value", "OUTPUT", "NodeSocketFloat")
    _add_socket(nt, "Value", "INPUT", "NodeSocketFloat", default=0.0, min_val=0.0, max_val=1.0)
    out = _math(nt, "SUBTRACT", 1.0, gin.outputs["Value"], clamp=True, loc=(0.0, 0.0))
    nt.links.new(out, gout.inputs["Value"])
    return nt


def _build_gradient_to_grunge() -> bpy.types.ShaderNodeTree:
    nt, gin, gout = _new_group("Gradient to Grunge")
    _add_socket(nt, "Mask", "OUTPUT", "NodeSocketFloat")
    _add_socket(nt, "Mask", "INPUT", "NodeSocketFloat", default=0.5, min_val=0.0, max_val=1.0)
    _add_socket(nt, "Border Position", "INPUT", "NodeSocketFloat", default=0.5, min_val=0.0, max_val=1.0)
    _add_socket(nt, "Falloff", "INPUT", "NodeSocketFloat", default=0.3, min_val=0.0, max_val=1.0)
    _add_socket(nt, "Factor", "INPUT", "NodeSocketFloat", default=0.4, min_val=0.0, max_val=1.0)
    _add_socket(nt, "Seed", "INPUT", "NodeSocketFloat", default=0.0, min_val=-1000.0, max_val=1000.0)
    _add_socket(nt, "Scale", "INPUT", "NodeSocketFloat", default=5.0, min_val=0.01, max_val=500.0)
    _add_socket(nt, "Detail", "INPUT", "NodeSocketFloat", default=6.0, min_val=0.0, max_val=15.0)
    _add_socket(nt, "Roughness", "INPUT", "NodeSocketFloat", default=0.6, min_val=0.0, max_val=1.0)

    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-680.0, -140.0)
    noise = _noise_4d(
        nt, tc.outputs["Object"], gin.outputs["Seed"], gin.outputs["Scale"], gin.outputs["Detail"], gin.outputs["Roughness"],
        loc=(-460.0, -140.0),
    )
    ndelta = _math(nt, "MULTIPLY", _math(nt, "SUBTRACT", noise, 0.5, loc=(-260.0, -140.0)), gin.outputs["Factor"], loc=(-100.0, -140.0))
    perturbed = _math(nt, "ADD", gin.outputs["Mask"], ndelta, clamp=True, loc=(60.0, 80.0))
    half = _math(nt, "MAXIMUM", _math(nt, "MULTIPLY", gin.outputs["Falloff"], 0.5, loc=(60.0, -80.0)), 0.002, loc=(200.0, -80.0))
    lo = _math(nt, "SUBTRACT", gin.outputs["Border Position"], half, loc=(320.0, 40.0))
    hi = _math(nt, "ADD", gin.outputs["Border Position"], half, loc=(320.0, -80.0))
    out = _map_range(nt, perturbed, lo, hi, 0.0, 1.0, clamp=True, loc=(460.0, 40.0))
    nt.links.new(out, gout.inputs["Mask"])
    return nt


def _build_metal_color(name: str) -> bpy.types.ShaderNodeTree:
    nt, _gin, gout = _new_group(name)
    _add_socket(nt, "Color", "OUTPUT", "NodeSocketColor")
    rgb = nt.nodes.new("ShaderNodeRGB")
    rgb.location = (0.0, 0.0)
    rgb.outputs["Color"].default_value = _METAL_LINEAR_COLORS[name]
    nt.links.new(rgb.outputs["Color"], gout.inputs["Color"])
    return nt


def _build_image_data_extractor() -> bpy.types.ShaderNodeTree:
    nt, gin, gout = _new_group("Image Data Extractor")
    _add_socket(nt, "Color", "OUTPUT", "NodeSocketColor")
    _add_socket(nt, "Metallic", "OUTPUT", "NodeSocketFloat")
    _add_socket(nt, "Roughness", "OUTPUT", "NodeSocketFloat")
    _add_socket(nt, "Normal", "OUTPUT", "NodeSocketVector")
    _add_socket(nt, "Alpha", "OUTPUT", "NodeSocketFloat")

    _add_socket(nt, "Vector", "INPUT", "NodeSocketVector", default=(0.0, 0.0, 0.0))
    _add_socket(nt, "Roughness Min", "INPUT", "NodeSocketFloat", default=0.1, min_val=0.0, max_val=1.0)
    _add_socket(nt, "Roughness Max", "INPUT", "NodeSocketFloat", default=0.9, min_val=0.0, max_val=1.0)
    _add_socket(nt, "Metallic Min", "INPUT", "NodeSocketFloat", default=0.0, min_val=0.0, max_val=1.0)
    _add_socket(nt, "Metallic Max", "INPUT", "NodeSocketFloat", default=0.0, min_val=0.0, max_val=1.0)
    _add_socket(nt, "Bump Strength", "INPUT", "NodeSocketFloat", default=0.3, min_val=0.0, max_val=5.0)
    _add_socket(nt, "Bump Distance", "INPUT", "NodeSocketFloat", default=0.05, min_val=0.0, max_val=2.0)

    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-740.0, 140.0)
    vec = _add_normal_fallback(nt, gin.outputs["Vector"], fallback_socket=tc.outputs["UV"], loc_x=-460.0, loc_y=140.0)

    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.location = (-180.0, 80.0)
    nt.links.new(vec, tex.inputs["Vector"])

    bw = nt.nodes.new("ShaderNodeRGBToBW")
    bw.location = (100.0, -40.0)
    nt.links.new(tex.outputs["Color"], bw.inputs["Color"])

    rough = _map_range(nt, bw.outputs["Val"], 0.0, 1.0, gin.outputs["Roughness Min"], gin.outputs["Roughness Max"], clamp=True, loc=(300.0, 40.0))
    metal = _map_range(nt, bw.outputs["Val"], 0.0, 1.0, gin.outputs["Metallic Min"], gin.outputs["Metallic Max"], clamp=True, loc=(300.0, -140.0))

    bump = nt.nodes.new("ShaderNodeBump")
    bump.location = (300.0, -340.0)
    nt.links.new(gin.outputs["Bump Strength"], bump.inputs["Strength"])
    nt.links.new(gin.outputs["Bump Distance"], bump.inputs["Distance"])
    nt.links.new(bw.outputs["Val"], bump.inputs["Height"])

    nt.links.new(tex.outputs["Color"], gout.inputs["Color"])
    nt.links.new(metal, gout.inputs["Metallic"])
    nt.links.new(rough, gout.inputs["Roughness"])
    nt.links.new(bump.outputs["Normal"], gout.inputs["Normal"])
    nt.links.new(tex.outputs["Alpha"], gout.inputs["Alpha"])
    return nt


def _build_bp_grid_array() -> bpy.types.ShaderNodeTree:
    nt, gin, gout = _new_group("BP Grid Array")
    _add_socket(nt, "Vector", "OUTPUT", "NodeSocketVector")
    _add_socket(nt, "Mask", "OUTPUT", "NodeSocketFloat")

    _add_socket(nt, "X Count", "INPUT", "NodeSocketFloat", default=1.0, min_val=1.0, max_val=20.0)
    _add_socket(nt, "Y Count", "INPUT", "NodeSocketFloat", default=1.0, min_val=1.0, max_val=20.0)
    _add_socket(nt, "Scale", "INPUT", "NodeSocketFloat", default=1.0, min_val=0.05, max_val=20.0)
    _add_socket(nt, "Coordinates", "INPUT", "NodeSocketVector", default=(0.0, 0.0, 0.0))

    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep.location = (-560.0, 80.0)
    nt.links.new(gin.outputs["Coordinates"], sep.inputs["Vector"])

    safe_s = _math(nt, "MAXIMUM", gin.outputs["Scale"], 0.0001, loc=(-460.0, -240.0))

    def _tile_axis(coord_sock: bpy.types.NodeSocket, count_sock: bpy.types.NodeSocket, y_off: float) -> bpy.types.NodeSocket:
        cnt = _math(nt, "MAXIMUM", count_sock, 1.0, loc=(-400.0, y_off + 60.0))
        u = _math(nt, "MULTIPLY", _math(nt, "ADD", coord_sock, 0.5, loc=(-400.0, y_off - 40.0)), cnt, loc=(-240.0, y_off))
        max_idx = _math(nt, "MAXIMUM", _math(nt, "SUBTRACT", _math(nt, "CEIL", cnt, loc=(-240.0, y_off + 90.0)), 1.0, loc=(-100.0, y_off + 90.0)), 0.0, loc=(40.0, y_off + 90.0))
        tile = _math(nt, "MINIMUM", _math(nt, "MAXIMUM", _math(nt, "FLOOR", u, loc=(-100.0, y_off - 60.0)), 0.0, loc=(40.0, y_off - 60.0)), max_idx, loc=(180.0, y_off))
        centered = _math(nt, "SUBTRACT", _math(nt, "SUBTRACT", u, tile, loc=(320.0, y_off)), 0.5, loc=(440.0, y_off))
        return _math(nt, "DIVIDE", centered, safe_s, loc=(540.0, y_off))

    out_x = _tile_axis(sep.outputs["X"], gin.outputs["X Count"], 180.0)
    out_y = _tile_axis(sep.outputs["Y"], gin.outputs["Y Count"], -60.0)

    comb = nt.nodes.new("ShaderNodeCombineXYZ")
    comb.location = (440.0, 260.0)
    nt.links.new(out_x, comb.inputs["X"])
    nt.links.new(out_y, comb.inputs["Y"])
    nt.links.new(sep.outputs["Z"], comb.inputs["Z"])
    nt.links.new(comb.outputs["Vector"], gout.inputs["Vector"])
    gout.inputs["Mask"].default_value = 1.0
    return nt


def _build_bp_symmetry_coords() -> bpy.types.ShaderNodeTree:
    nt, gin, gout = _new_group("BP Symmetry Coords")
    _add_socket(nt, "Result", "OUTPUT", "NodeSocketVector")

    _add_socket(nt, "Coordinates", "INPUT", "NodeSocketVector", default=(0.0, 0.0, 0.0))
    _add_socket(nt, "Symmetry X", "INPUT", "NodeSocketFloat", default=1.0, min_val=0.0, max_val=1.0)
    _add_socket(nt, "Symmetry Y", "INPUT", "NodeSocketFloat", default=0.0, min_val=0.0, max_val=1.0)
    _add_socket(nt, "Symmetry Switch", "INPUT", "NodeSocketFloat", default=1.0, min_val=0.0, max_val=1.0)

    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep.location = (-500.0, 60.0)
    nt.links.new(gin.outputs["Coordinates"], sep.inputs["Vector"])

    fx = _math(nt, "MULTIPLY", gin.outputs["Symmetry Switch"], gin.outputs["Symmetry X"], clamp=True, loc=(-320.0, 220.0))
    fy = _math(nt, "MULTIPLY", gin.outputs["Symmetry Switch"], gin.outputs["Symmetry Y"], clamp=True, loc=(-320.0, -140.0))
    out_x = _mix_float(nt, fx, sep.outputs["X"], _math(nt, "ABSOLUTE", sep.outputs["X"], loc=(-320.0, 80.0)), loc=(-80.0, 120.0))
    out_y = _mix_float(nt, fy, sep.outputs["Y"], _math(nt, "ABSOLUTE", sep.outputs["Y"], loc=(-320.0, -40.0)), loc=(-80.0, -80.0))

    comb = nt.nodes.new("ShaderNodeCombineXYZ")
    comb.location = (200.0, 20.0)
    nt.links.new(out_x, comb.inputs["X"])
    nt.links.new(out_y, comb.inputs["Y"])
    nt.links.new(sep.outputs["Z"], comb.inputs["Z"])
    nt.links.new(comb.outputs["Vector"], gout.inputs["Result"])
    return nt


def _build_bp_circular_array() -> bpy.types.ShaderNodeTree:
    nt, gin, gout = _new_group("BP Circular Array")
    _add_socket(nt, "Vector", "OUTPUT", "NodeSocketVector")

    _add_socket(nt, "Coordinates", "INPUT", "NodeSocketVector", default=(0.0, 0.0, 0.0))
    _add_socket(nt, "Count", "INPUT", "NodeSocketFloat", default=6.0, min_val=1.0, max_val=64.0)
    _add_socket(nt, "Radius", "INPUT", "NodeSocketFloat", default=0.25, min_val=0.0, max_val=5.0)
    _add_socket(nt, "Scale", "INPUT", "NodeSocketFloat", default=0.5, min_val=0.05, max_val=10.0)

    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep.location = (-600.0, 60.0)
    nt.links.new(gin.outputs["Coordinates"], sep.inputs["Vector"])

    xy_comb = nt.nodes.new("ShaderNodeCombineXYZ")
    xy_comb.inputs["Z"].default_value = 0.0
    xy_comb.location = (-400.0, 220.0)
    nt.links.new(sep.outputs["X"], xy_comb.inputs["X"])
    nt.links.new(sep.outputs["Y"], xy_comb.inputs["Y"])
    r = _vmath(nt, "LENGTH", xy_comb.outputs["Vector"], loc=(-220.0, 220.0))

    theta = _math(nt, "ARCTAN2", sep.outputs["Y"], sep.outputs["X"], loc=(-400.0, -40.0))
    n_cnt = _math(nt, "MAXIMUM", _math(nt, "ROUND", gin.outputs["Count"], loc=(-520.0, -200.0)), 1.0, loc=(-360.0, -200.0))
    sector = _math(nt, "DIVIDE", 2.0 * math.pi, n_cnt, loc=(-200.0, -200.0))
    k_idx = _math(nt, "ROUND", _math(nt, "DIVIDE", theta, sector, loc=(-40.0, -100.0)), loc=(100.0, -100.0))
    fold_ang = _math(nt, "SUBTRACT", theta, _math(nt, "MULTIPLY", k_idx, sector, loc=(220.0, -180.0)), loc=(340.0, -80.0))

    safe_s = _math(nt, "MAXIMUM", gin.outputs["Scale"], 0.0001, loc=(220.0, -320.0))
    px = _math(nt, "MULTIPLY", r, _math(nt, "COSINE", fold_ang, loc=(120.0, 120.0)), loc=(280.0, 160.0))
    py = _math(nt, "MULTIPLY", r, _math(nt, "SINE", fold_ang, loc=(120.0, 20.0)), loc=(280.0, 40.0))
    out_x = _math(nt, "DIVIDE", _math(nt, "SUBTRACT", px, gin.outputs["Radius"], loc=(400.0, 160.0)), safe_s, loc=(500.0, 160.0))
    out_y = _math(nt, "DIVIDE", py, safe_s, loc=(500.0, 20.0))

    comb = nt.nodes.new("ShaderNodeCombineXYZ")
    comb.location = (540.0, -120.0)
    nt.links.new(out_x, comb.inputs["X"])
    nt.links.new(out_y, comb.inputs["Y"])
    nt.links.new(sep.outputs["Z"], comb.inputs["Z"])
    nt.links.new(comb.outputs["Vector"], gout.inputs["Vector"])
    return nt


_BUILDERS: dict[str, Callable[[], bpy.types.ShaderNodeTree]] = {
    "BP Grunge": _build_bp_grunge,
    "Edges": lambda: _build_ao_edge_mask("Edges", inside=True),
    "Cavity": lambda: _build_ao_edge_mask("Cavity", inside=False),
    "All Edges": _build_all_edges,
    "Plane Borders": _build_plane_borders,
    "Normal Edge": _build_normal_edge,
    "Slope": _build_slope,
    "Altitude": _build_altitude,
    "Directional Mask": _build_directional_mask,
    "Streaks Mask": _build_streaks_mask,
    "Local Mask": _build_local_mask,
    "Painted Mask": _build_painted_mask,
    "BP Weathering": _build_bp_weathering,
    "Screen": lambda: _build_math_binary("Screen", "SCREEN"),
    "Lighten": lambda: _build_math_binary("Lighten", "LIGHTEN"),
    "Overlay": lambda: _build_math_binary("Overlay", "OVERLAY"),
    "Difference": lambda: _build_math_binary("Difference", "DIFFERENCE"),
    "Multiply": lambda: _build_math_binary("Multiply", "MULTIPLY"),
    "Math Mix": _build_math_mix,
    "Shift/Sharpen": _build_shift_sharpen,
    "Invert": _build_invert,
    "Gradient to Grunge": _build_gradient_to_grunge,
    "Image Data Extractor": _build_image_data_extractor,
    **{m: (lambda m=m: _build_metal_color(m)) for m in _METAL_LINEAR_COLORS},
    "BP Grid Array": _build_bp_grid_array,
    "BP Symmetry Coords": _build_bp_symmetry_coords,
    "BP Circular Array": _build_bp_circular_array,
}


def build_builtin_utility_group(group_name: str) -> bpy.types.ShaderNodeTree:
    """Create a fresh clean-room Blender 5.3 ShaderNodeTree for a built-in utility group."""
    builder = _BUILDERS.get(group_name)
    if builder is None:
        raise KeyError(f"Unknown built-in utility node group: '{group_name}'")
    return builder()


from .grunge_presets import GRUNGE_PRESETS_BUILDERS, GRUNGE_PRESETS_SPECS
from .pattern_presets import PATTERN_PRESETS_BUILDERS, PATTERN_PRESETS_SPECS

BUILTIN_UTILITY_SPECS.update(GRUNGE_PRESETS_SPECS)
BUILTIN_UTILITY_SPECS.update(PATTERN_PRESETS_SPECS)
_BUILDERS.update(GRUNGE_PRESETS_BUILDERS)
_BUILDERS.update(PATTERN_PRESETS_BUILDERS)
