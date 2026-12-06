"""Programmatic ultra-lightweight Blender 5.3 core shader node group builders."""

from __future__ import annotations

from collections import deque

import bpy

from ..constants import BSDF_SOCKET_MAP, EXTENDED_PBR_CHANNELS

from .context_utils import (
    count_real_node_group_users,
    deselect_nodes,
    ensure_material_node_tree,
    get_active_material,
    get_edit_node_tree,
    get_node_editor_center,
    link_sockets,
)
from .library_loader import apply_custom_node_color

_MIX_SOCKET_IDX = {
    "FLOAT": (0, 2, 3, 0),
    "VECTOR": (0, 4, 5, 1),
    "RGBA": (0, 6, 7, 2),
}


def mix_sockets(mix_node: bpy.types.ShaderNodeMix):
    """Return (factor_in, a_in, b_in, result_out) safely for ShaderNodeMix."""
    f_i, a_i, b_i, r_o = _MIX_SOCKET_IDX[mix_node.data_type]
    return (
        mix_node.inputs[f_i],
        mix_node.inputs[a_i],
        mix_node.inputs[b_i],
        mix_node.outputs[r_o],
    )


def _add_socket(
    nt: bpy.types.NodeTree,
    name: str,
    in_out: str,
    socket_type: str,
    default=None,
    min_val=None,
    max_val=None,
    parent=None,
):
    sock = nt.interface.new_socket(
        name=name,
        in_out=in_out,
        socket_type=socket_type,
        parent=parent,
    )
    if default is not None and hasattr(sock, "default_value"):
        sock.default_value = default
    if min_val is not None and hasattr(sock, "min_value"):
        sock.min_value = min_val
    if max_val is not None and hasattr(sock, "max_value"):
        sock.max_value = max_val
    return sock


def _add_normal_fallback(
    nt: bpy.types.NodeTree,
    normal_out_socket: bpy.types.NodeSocket,
    fallback_socket: bpy.types.NodeSocket | None = None,
    loc_x: float = -200.0,
    loc_y: float = -200.0,
) -> bpy.types.NodeSocket:
    """Resolve unlinked (0,0,0) vector inputs to surface/fallback normal without ShaderNodeBump."""
    if fallback_socket is None:
        geom = nt.nodes.new("ShaderNodeNewGeometry")
        geom.location = (loc_x - 220.0, loc_y - 80.0)
        fallback_socket = geom.outputs["Normal"]

    vlen = nt.nodes.new("ShaderNodeVectorMath")
    vlen.operation = "LENGTH"
    vlen.location = (loc_x - 220.0, loc_y + 40.0)
    nt.links.new(normal_out_socket, vlen.inputs[0])

    gt = nt.nodes.new("ShaderNodeMath")
    gt.operation = "GREATER_THAN"
    gt.inputs[1].default_value = 0.0001
    gt.location = (loc_x - 60.0, loc_y + 40.0)
    nt.links.new(vlen.outputs["Value"], gt.inputs[0])

    mix_v = nt.nodes.new("ShaderNodeMix")
    mix_v.data_type = "VECTOR"
    mix_v.clamp_factor = True
    mix_v.location = (loc_x + 120.0, loc_y)
    f_in, a_in, b_in, r_out = mix_sockets(mix_v)
    nt.links.new(gt.outputs["Value"], f_in)
    nt.links.new(fallback_socket, a_in)
    nt.links.new(normal_out_socket, b_in)
    return r_out


def _mix_vector(nt, factor, lower, upper):
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "VECTOR"
    mix.clamp_factor = True
    f_in, a_in, b_in, result = mix_sockets(mix)
    for source, destination in ((factor, f_in), (lower, a_in), (upper, b_in)):
        nt.links.new(source, destination)
    return result


def _rnm_math(nt, operation, *values, vector=True, location=(0, 0)):
    node = nt.nodes.new("ShaderNodeVectorMath" if vector else "ShaderNodeMath")
    node.operation = operation
    node.location = location
    inputs = (node.inputs[0], node.inputs["Scale"]) if operation == "SCALE" else node.inputs
    for index, value in enumerate(values):
        if isinstance(value, bpy.types.NodeSocket):
            nt.links.new(value, inputs[index])
        else:
            inputs[index].default_value = value
    return node.outputs["Value" if not vector or operation in {"DOT_PRODUCT", "LENGTH"} else "Vector"]


def world_space_rnm(nt, geometry_normal, base, detail):
    """Rotate detail from the surface normal to the base normal by double reflection."""
    def math(operation, *values, vector=True):
        row, column = divmod(len(built), 4)
        result = _rnm_math(nt, operation, *values, vector=vector,
                           location=(-1800 + column * 200, -1100 - row * 230))
        built.append(result)
        return result

    built = []
    ng = geometry_normal
    n1 = math("NORMALIZE", base)
    n2 = math("NORMALIZE", detail)
    bisector = math("ADD", ng, n1)
    # reflect(reflect(n2, ng), normalize(ng + n1)) is the double-reflection
    # form of (dot(t, u) / (1 + dot(ng, n1))) * t - u.
    # When the normals are antiparallel the bisector is undefined. Select a
    # perpendicular axis for the half-turn using the less aligned world axis.
    axis_x = math("CROSS_PRODUCT", ng, (1.0, 0.0, 0.0))
    axis_y = math("CROSS_PRODUCT", ng, (0.0, 1.0, 0.0))
    choose_y = math("LESS_THAN", math("LENGTH", axis_x), 0.1, vector=False)
    half_turn = _mix_vector(nt, choose_y, axis_x, axis_y)
    use_bisector = math("GREATER_THAN", math("LENGTH", bisector), 0.0001, vector=False)
    axis = math("NORMALIZE", _mix_vector(nt, use_bisector, half_turn, bisector))
    return math("REFLECT", math("REFLECT", n2, ng), axis)


def _enable_rnm(nt, gin, geom, blend):
    factor = gin.outputs["Base Normal Preserve"]
    _, lower, upper, _ = mix_sockets(blend)
    base_socket = lower.links[0].from_socket
    detail_socket = upper.links[0].from_socket
    normal = world_space_rnm(nt, geom.outputs["Normal"], base_socket, detail_socket)
    preserve_mix = _mix_vector(nt, factor, detail_socket, normal)
    preserve_mix.node.label = "Reoriented Normal Blend"
    preserve_mix.node.location = (-20, blend.location.y - 230)
    nt.links.new(preserve_mix, upper)


def _upgrade_normal_blending(nt):
    if any(item.name == "Base Normal Preserve" for item in nt.interface.items_tree):
        return
    if not nt.get("bp_is_mix_layers"):
        return
    gin = next((n for n in nt.nodes if n.type == "GROUP_INPUT"), None)
    geom = next((n for n in nt.nodes if n.type == "NEW_GEOMETRY"), None)
    if gin is None or geom is None:
        return
    blends = []
    for node in nt.nodes:
        if node.type == "MIX" and node.data_type == "VECTOR":
            factor, lower, upper, _ = mix_sockets(node)
            if (factor.is_linked and factor.links[0].from_socket == gin.outputs.get("Mask")
                    and lower.is_linked and upper.is_linked):
                blends.append(node)
    if not blends:
        return
    panel = nt.interface.new_panel("Normal Blending", default_closed=True)
    _add_socket(nt, "Base Normal Preserve", "INPUT", "NodeSocketFloat",
                default=0.0, min_val=0.0, max_val=1.0, parent=panel)
    for blend in blends:
        _enable_rnm(nt, gin, geom, blend)


def _find_existing_shader_group(name: str, prop_key: str | None = None, prop_val=None) -> bpy.types.ShaderNodeTree | None:
    existing = bpy.data.node_groups.get(name)
    if existing is not None and existing.bl_idname == "ShaderNodeTree":
        return existing
    if existing is not None and prop_key is not None:
        for ng in bpy.data.node_groups:
            if ng.bl_idname == "ShaderNodeTree" and ng.get(prop_key) == prop_val and (
                ng.name == name or ng.name.startswith(f"{name}.")
            ):
                return ng
    return None


def _build_layer_tree(name: str, full: bool) -> bpy.types.ShaderNodeTree:
    existing = _find_existing_shader_group(name, "bp_is_layer", True)
    if existing is not None and bool(existing.get("bp_is_full")) == bool(full):
        return existing

    nt = bpy.data.node_groups.new(name, "ShaderNodeTree")
    nt["bp_is_layer"] = True
    nt["bp_is_full"] = bool(full)
    nt.use_fake_user = True

    nodes = nt.nodes
    links = nt.links
    gin = nodes.new("NodeGroupInput")
    gin.location = (-600, 0)
    gout = nodes.new("NodeGroupOutput")
    gout.location = (450, 0)

    # Core PBR Outputs
    core_defs = [
        ("Color", "NodeSocketColor", (0.5, 0.5, 0.5, 1.0), None, None),
        ("Metallic", "NodeSocketFloat", 0.0, 0.0, 1.0),
        ("Roughness", "NodeSocketFloat", 0.5, 0.0, 1.0),
        ("IOR", "NodeSocketFloat", 1.45, 1.0, 10.0),
        ("Alpha", "NodeSocketFloat", 1.0, 0.0, 1.0),
        ("Normal", "NodeSocketVector", (0.0, 0.0, 0.0), None, None),
        ("Emission Color", "NodeSocketColor", (0.0, 0.0, 0.0, 1.0), None, None),
        ("Emission Strength", "NodeSocketFloat", 0.0, 0.0, None),
    ]
    for cname, stype, default, mn, mx in core_defs:
        _add_socket(nt, cname, "OUTPUT", stype)
        _add_socket(nt, cname, "INPUT", stype, default=default, min_val=mn, max_val=mx)

    # Color Variation panel (collapsible)
    var_panel = nt.interface.new_panel("Color Variation", default_closed=True)
    _add_socket(nt, "Variation Map", "INPUT", "NodeSocketFloat", default=0.5, min_val=0.0, max_val=1.0, parent=var_panel)
    _add_socket(nt, "Hue", "INPUT", "NodeSocketFloat", default=0.5, min_val=0.0, max_val=1.0, parent=var_panel)
    _add_socket(nt, "Saturation", "INPUT", "NodeSocketFloat", default=1.0, min_val=0.0, max_val=2.0, parent=var_panel)
    _add_socket(nt, "Value", "INPUT", "NodeSocketFloat", default=1.0, min_val=0.0, max_val=2.0, parent=var_panel)
    _add_socket(nt, "Variation Mix", "INPUT", "NodeSocketFloat", default=0.0, min_val=0.0, max_val=1.0, parent=var_panel)

    # Color processing (HSV + Overlay blend controlled by Variation Mix)
    hsv = nodes.new("ShaderNodeHueSaturation")
    hsv.location = (-250, 220)
    links.new(gin.outputs["Hue"], hsv.inputs["Hue"])
    links.new(gin.outputs["Saturation"], hsv.inputs["Saturation"])
    links.new(gin.outputs["Value"], hsv.inputs["Value"])
    links.new(gin.outputs["Color"], hsv.inputs["Color"])

    var_mix = nodes.new("ShaderNodeMix")
    var_mix.data_type = "RGBA"
    var_mix.blend_type = "OVERLAY"
    var_mix.clamp_factor = True
    var_mix.location = (-30, 220)
    vf, va, vb, vr = mix_sockets(var_mix)
    links.new(gin.outputs["Variation Map"], vb)
    links.new(gin.outputs["Variation Mix"], vf)
    links.new(hsv.outputs["Color"], va)
    links.new(vr, gout.inputs["Color"])

    # Direct pass-throughs for scalar core channels
    for cname in ("Metallic", "Roughness", "IOR", "Alpha", "Emission Color", "Emission Strength"):
        links.new(gin.outputs[cname], gout.inputs[cname])

    # Safe Normal fallback (zero Bump nodes)
    resolved_normal = _add_normal_fallback(nt, gin.outputs["Normal"], loc_x=-150.0, loc_y=-150.0)
    links.new(resolved_normal, gout.inputs["Normal"])

    if full:
        ext_panels = [
            (
                "Subsurface",
                [
                    ("SSS Weight", "NodeSocketFloat", 0.0, 0.0, 1.0),
                    ("SSS Scale", "NodeSocketFloat", 0.05, 0.0, 10.0),
                ],
            ),
            (
                "Transmission & Dispersion",
                [
                    ("Transmission", "NodeSocketFloat", 0.0, 0.0, 1.0),
                    ("Thin Wall", "NodeSocketBool", False, None, None),
                    ("Dispersion Scale", "NodeSocketFloat", 0.0, 0.0, 1.0),
                    ("Dispersion Abbe", "NodeSocketFloat", 20.0, 0.0, 200.0),
                ],
            ),
            (
                "Coat",
                [
                    ("Coat Weight", "NodeSocketFloat", 0.0, 0.0, 1.0),
                    ("Coat Roughness", "NodeSocketFloat", 0.03, 0.0, 1.0),
                    ("Coat IOR", "NodeSocketFloat", 1.5, 1.0, 4.0),
                    ("Coat Tint", "NodeSocketColor", (1.0, 1.0, 1.0, 1.0), None, None),
                    ("Coat Normal", "NodeSocketVector", (0.0, 0.0, 0.0), None, None),
                ],
            ),
            (
                "Sheen",
                [
                    ("Sheen Weight", "NodeSocketFloat", 0.0, 0.0, 1.0),
                    ("Sheen Roughness", "NodeSocketFloat", 0.5, 0.0, 1.0),
                    ("Sheen Tint", "NodeSocketColor", (1.0, 1.0, 1.0, 1.0), None, None),
                ],
            ),
            (
                "Thin Film & Height",
                [
                    ("Thin Film Thickness", "NodeSocketFloat", 0.0, 0.0, 5000.0),
                    ("Thin Film IOR", "NodeSocketFloat", 1.33, 1.0, 4.0),
                    ("Height", "NodeSocketFloat", 0.0, None, None),
                ],
            ),
        ]
        for panel_name, specs in ext_panels:
            panel = nt.interface.new_panel(panel_name, default_closed=True)
            for sname, stype, default, mn, mx in specs:
                _add_socket(nt, sname, "OUTPUT", stype)
                _add_socket(nt, sname, "INPUT", stype, default=default, min_val=mn, max_val=mx, parent=panel)
                if sname == "Coat Normal":
                    coat_norm = _add_normal_fallback(
                        nt,
                        gin.outputs["Coat Normal"],
                        fallback_socket=resolved_normal,
                        loc_x=-150.0,
                        loc_y=-380.0,
                    )
                    links.new(coat_norm, gout.inputs["Coat Normal"])
                else:
                    links.new(gin.outputs[sname], gout.inputs[sname])

    return nt


def _build_mix_layers_tree(name: str, full: bool) -> bpy.types.ShaderNodeTree:
    existing = _find_existing_shader_group(name, "bp_is_mix_layers", True)
    if existing is not None and bool(existing.get("bp_is_full")) == bool(full):
        if existing.library is None:
            _upgrade_normal_blending(existing)
        return existing

    nt = bpy.data.node_groups.new(name, "ShaderNodeTree")
    nt["bp_is_mix_layers"] = True
    nt["bp_is_full"] = bool(full)
    nt.use_fake_user = True

    nodes = nt.nodes
    links = nt.links
    gin = nodes.new("NodeGroupInput")
    gin.location = (-700, 0)
    gout = nodes.new("NodeGroupOutput")
    gout.location = (500, 0)

    _add_socket(nt, "Mask", "INPUT", "NodeSocketFloat", default=0.5, min_val=0.0, max_val=1.0)

    channels = [
        ("Color", "NodeSocketColor", "RGBA", (0.5, 0.5, 0.5, 1.0), None, None, None),
        ("Metallic", "NodeSocketFloat", "FLOAT", 0.0, 0.0, 1.0, None),
        ("Roughness", "NodeSocketFloat", "FLOAT", 0.5, 0.0, 1.0, None),
        ("IOR", "NodeSocketFloat", "FLOAT", 1.45, 1.0, 10.0, None),
        ("Alpha", "NodeSocketFloat", "FLOAT", 1.0, 0.0, 1.0, None),
        ("Normal", "NodeSocketVector", "VECTOR", (0.0, 0.0, 0.0), None, None, None),
        ("Emission Color", "NodeSocketColor", "RGBA", (0.0, 0.0, 0.0, 1.0), None, None, None),
        ("Emission Strength", "NodeSocketFloat", "FLOAT", 0.0, 0.0, None, None),
    ]
    if full:
        channels.extend(
            [
                ("SSS Weight", "NodeSocketFloat", "FLOAT", 0.0, 0.0, 1.0, "Subsurface"),
                ("SSS Scale", "NodeSocketFloat", "FLOAT", 0.05, 0.0, 10.0, "Subsurface"),
                ("Transmission", "NodeSocketFloat", "FLOAT", 0.0, 0.0, 1.0, "Transmission & Dispersion"),
                ("Thin Wall", "NodeSocketBool", "BOOL", False, None, None, "Transmission & Dispersion"),
                ("Dispersion Scale", "NodeSocketFloat", "FLOAT", 0.0, 0.0, 1.0, "Transmission & Dispersion"),
                ("Dispersion Abbe", "NodeSocketFloat", "FLOAT", 20.0, 0.0, 200.0, "Transmission & Dispersion"),
                ("Coat Weight", "NodeSocketFloat", "FLOAT", 0.0, 0.0, 1.0, "Coat"),
                ("Coat Roughness", "NodeSocketFloat", "FLOAT", 0.03, 0.0, 1.0, "Coat"),
                ("Coat IOR", "NodeSocketFloat", "FLOAT", 1.5, 1.0, 4.0, "Coat"),
                ("Coat Tint", "NodeSocketColor", "RGBA", (1.0, 1.0, 1.0, 1.0), None, None, "Coat"),
                ("Coat Normal", "NodeSocketVector", "VECTOR", (0.0, 0.0, 0.0), None, None, "Coat"),
                ("Sheen Weight", "NodeSocketFloat", "FLOAT", 0.0, 0.0, 1.0, "Sheen"),
                ("Sheen Roughness", "NodeSocketFloat", "FLOAT", 0.5, 0.0, 1.0, "Sheen"),
                ("Sheen Tint", "NodeSocketColor", "RGBA", (1.0, 1.0, 1.0, 1.0), None, None, "Sheen"),
                ("Thin Film Thickness", "NodeSocketFloat", "FLOAT", 0.0, 0.0, 5000.0, "Thin Film & Height"),
                ("Thin Film IOR", "NodeSocketFloat", "FLOAT", 1.33, 1.0, 4.0, "Thin Film & Height"),
                ("Height", "NodeSocketFloat", "FLOAT", 0.0, None, None, "Thin Film & Height"),
            ]
        )

    panels: dict[str, object] = {}
    geom = nodes.new("ShaderNodeNewGeometry")
    geom.location = (-700, -450)

    y_pos = 350
    for cname, stype, mix_dt, default, mn, mx, panel_name in channels:
        parent = None
        if panel_name:
            if panel_name not in panels:
                panels[panel_name] = nt.interface.new_panel(panel_name, default_closed=True)
            parent = panels[panel_name]

        _add_socket(nt, cname, "OUTPUT", stype)
        _add_socket(nt, f"{cname} 1", "INPUT", stype, default=default, min_val=mn, max_val=mx, parent=parent)
        _add_socket(nt, f"{cname} 2", "INPUT", stype, default=default, min_val=mn, max_val=mx, parent=parent)

        if mix_dt == "BOOL":
            mix = nodes.new("ShaderNodeMix")
            mix.data_type = "FLOAT"
            mix.clamp_factor = True
            mix.location = (0, y_pos)
            f_in, a_in, b_in, r_out = mix_sockets(mix)
            links.new(gin.outputs["Mask"], f_in)
            links.new(gin.outputs[f"{cname} 1"], a_in)
            links.new(gin.outputs[f"{cname} 2"], b_in)

            gt = nodes.new("ShaderNodeMath")
            gt.operation = "GREATER_THAN"
            gt.inputs[1].default_value = 0.5
            gt.location = (220, y_pos)
            links.new(r_out, gt.inputs[0])
            links.new(gt.outputs["Value"], gout.inputs[cname])
            y_pos -= 90
            continue

        mix = nodes.new("ShaderNodeMix")
        mix.data_type = mix_dt
        mix.clamp_factor = True
        mix.location = (0, y_pos)
        f_in, a_in, b_in, r_out = mix_sockets(mix)
        links.new(gin.outputs["Mask"], f_in)

        if mix_dt == "VECTOR":
            s1 = _add_normal_fallback(nt, gin.outputs[f"{cname} 1"], geom.outputs["Normal"], -320, y_pos + 20)
            s2 = _add_normal_fallback(nt, gin.outputs[f"{cname} 2"], geom.outputs["Normal"], -320, y_pos - 120)
            links.new(s1, a_in)
            links.new(s2, b_in)
            # Re-normalize blended normal
            norm_op = nodes.new("ShaderNodeVectorMath")
            norm_op.operation = "NORMALIZE"
            norm_op.location = (220, y_pos)
            links.new(r_out, norm_op.inputs[0])
            links.new(norm_op.outputs["Vector"], gout.inputs[cname])
            y_pos -= 240
        else:
            links.new(gin.outputs[f"{cname} 1"], a_in)
            links.new(gin.outputs[f"{cname} 2"], b_in)
            links.new(r_out, gout.inputs[cname])
            y_pos -= 90

    _upgrade_normal_blending(nt)
    return nt


def build_bp_layer(full: bool = False) -> bpy.types.ShaderNodeTree:
    return _build_layer_tree("BP Layer Full" if full else "BP Layer", full=full)


def build_bp_mix_layers(full: bool = False) -> bpy.types.ShaderNodeTree:
    return _build_mix_layers_tree("BP Mix Layers Full" if full else "BP Mix Layers", full=full)


def build_bp_height_stack(slot_count: int = 4) -> bpy.types.ShaderNodeTree:
    name = "BP Height Stack" if slot_count == 4 else f"BP Height Stack ({slot_count})"
    existing = _find_existing_shader_group(name, "bp_is_height_stack", True)
    if existing is not None:
        return existing

    nt = bpy.data.node_groups.new(name, "ShaderNodeTree")
    nt["bp_is_height_stack"] = True
    nt.use_fake_user = True
    nodes = nt.nodes
    links = nt.links

    gin = nodes.new("NodeGroupInput")
    gin.location = (-700, 0)
    gout = nodes.new("NodeGroupOutput")
    gout.location = (550, 0)

    _add_socket(nt, "Normal", "OUTPUT", "NodeSocketVector")
    _add_socket(nt, "Height", "OUTPUT", "NodeSocketFloat")

    _add_socket(nt, "Strength", "INPUT", "NodeSocketFloat", default=1.0, min_val=0.0, max_val=1.0)
    _add_socket(nt, "Distance", "INPUT", "NodeSocketFloat", default=0.01, min_val=0.0, max_val=10.0)
    _add_socket(nt, "Base Normal", "INPUT", "NodeSocketVector", default=(0.0, 0.0, 0.0))

    prev_sum = None
    for i in range(1, slot_count + 1):
        _add_socket(nt, f"Height {i}", "INPUT", "NodeSocketFloat", default=0.0)
        _add_socket(nt, f"Weight {i}", "INPUT", "NodeSocketFloat", default=1.0, min_val=-5.0, max_val=5.0)

        mul = nodes.new("ShaderNodeMath")
        mul.operation = "MULTIPLY"
        mul.location = (-350, 200 - (i - 1) * 140)
        links.new(gin.outputs[f"Height {i}"], mul.inputs[0])
        links.new(gin.outputs[f"Weight {i}"], mul.inputs[1])

        if prev_sum is None:
            prev_sum = mul.outputs["Value"]
        else:
            add = nodes.new("ShaderNodeMath")
            add.operation = "ADD"
            add.location = (-120, 200 - (i - 1) * 140)
            links.new(prev_sum, add.inputs[0])
            links.new(mul.outputs["Value"], add.inputs[1])
            prev_sum = add.outputs["Value"]

    base_norm = _add_normal_fallback(nt, gin.outputs["Base Normal"], loc_x=-100.0, loc_y=-350.0)

    bump = nodes.new("ShaderNodeBump")
    bump.location = (260, 0)
    links.new(gin.outputs["Strength"], bump.inputs["Strength"])
    links.new(gin.outputs["Distance"], bump.inputs["Distance"])
    if prev_sum is not None:
        links.new(prev_sum, bump.inputs["Height"])
        links.new(prev_sum, gout.inputs["Height"])
    links.new(base_norm, bump.inputs["Normal"])
    links.new(bump.outputs["Normal"], gout.inputs["Normal"])
    return nt


def _populate_dynamic_mixer_tree(nt: bpy.types.ShaderNodeTree, slot_count: int) -> None:
    """Clear and rebuild interface + minimal nodes for BP Dynamic Mixer."""
    # Capture existing default input values before rebuilding interface
    saved_defaults = {}
    for item in nt.interface.items_tree:
        if item.item_type == "SOCKET" and item.in_out == "INPUT" and hasattr(item, "default_value"):
            try:
                saved_defaults[item.name] = (
                    tuple(item.default_value) if item.socket_type == "NodeSocketColor" else item.default_value
                )
            except (TypeError, AttributeError):
                pass

    nt.links.clear()
    nt.nodes.clear()
    nt.interface.clear()

    nt["bp_is_dynamic_mixer"] = True
    nt["bp_slot_count"] = int(slot_count)

    gin = nt.nodes.new("NodeGroupInput")
    gin.location = (-600, 0)
    gout = nt.nodes.new("NodeGroupOutput")
    gout.location = (250 + slot_count * 180, 0)

    _add_socket(nt, "Color", "OUTPUT", "NodeSocketColor")
    _add_socket(nt, "Mask", "OUTPUT", "NodeSocketFloat")

    _add_socket(
        nt,
        "Global Mask",
        "INPUT",
        "NodeSocketFloat",
        default=saved_defaults.get("Global Mask", 1.0),
        min_val=0.0,
        max_val=1.0,
    )
    _add_socket(
        nt,
        "Base Color",
        "INPUT",
        "NodeSocketColor",
        default=saved_defaults.get("Base Color", (0.0, 0.0, 0.0, 1.0)),
    )

    prev_col = gin.outputs["Base Color"]
    prev_mask = None

    for idx in range(1, slot_count + 1):
        cname = f"Color {idx}"
        mname = f"Mask {idx}"
        _add_socket(nt, cname, "INPUT", "NodeSocketColor", default=saved_defaults.get(cname, (1.0, 1.0, 1.0, 1.0)))
        _add_socket(nt, mname, "INPUT", "NodeSocketFloat", default=saved_defaults.get(mname, 0.0), min_val=0.0, max_val=1.0)

        mix = nt.nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.clamp_factor = True
        mix.location = (-200 + idx * 180, 160)
        f_in, a_in, b_in, r_out = mix_sockets(mix)
        nt.links.new(gin.outputs[mname], f_in)
        nt.links.new(prev_col, a_in)
        nt.links.new(gin.outputs[cname], b_in)
        prev_col = r_out

        if prev_mask is None:
            prev_mask = gin.outputs[mname]
        else:
            mx = nt.nodes.new("ShaderNodeMath")
            mx.operation = "MAXIMUM"
            mx.use_clamp = True
            mx.location = (-200 + idx * 180, -140)
            nt.links.new(prev_mask, mx.inputs[0])
            nt.links.new(gin.outputs[mname], mx.inputs[1])
            prev_mask = mx.outputs["Value"]

    g_mul = nt.nodes.new("ShaderNodeMath")
    g_mul.operation = "MULTIPLY"
    g_mul.use_clamp = True
    g_mul.location = (50 + slot_count * 180, -140)
    if prev_mask is not None:
        nt.links.new(prev_mask, g_mul.inputs[0])
    nt.links.new(gin.outputs["Global Mask"], g_mul.inputs[1])

    nt.links.new(prev_col, gout.inputs["Color"])
    nt.links.new(g_mul.outputs["Value"], gout.inputs["Mask"])


def _populate_normal_mixer_tree(nt, slot_count):
    nt.nodes.clear()
    nt.interface.clear()
    nt["bp_is_dynamic_mixer"] = True
    nt["bp_mixer_channel"] = "Normal"
    nt["bp_slot_count"] = slot_count
    _add_socket(nt, "Normal", "OUTPUT", "NodeSocketVector")
    _add_socket(nt, "Mask", "OUTPUT", "NodeSocketFloat")
    _add_socket(nt, "Base Normal", "INPUT", "NodeSocketVector", default=(0, 0, 0))
    gin = nt.nodes.new("NodeGroupInput")
    gin.location = (-600, 0)
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    geom.location = (-600, -250)
    ng = geom.outputs["Normal"]
    normal = _add_normal_fallback(nt, gin.outputs["Base Normal"], ng, -300, 100)
    mask = 0.0
    for slot in range(1, slot_count + 1):
        _add_socket(nt, f"Normal {slot}", "INPUT", "NodeSocketVector", default=(0, 0, 0))
        _add_socket(nt, f"Mask {slot}", "INPUT", "NodeSocketFloat", default=0.0, min_val=0.0, max_val=1.0)
        _add_socket(nt, f"Strength {slot}", "INPUT", "NodeSocketFloat", default=1.0, min_val=0.0, max_val=1.0)
        x = slot * 220
        detail = _add_normal_fallback(nt, gin.outputs[f"Normal {slot}"], ng, x, -300)
        weight = _rnm_math(nt, "MULTIPLY", gin.outputs[f"Mask {slot}"], gin.outputs[f"Strength {slot}"],
                           vector=False, location=(x, 100))
        weight.node.use_clamp = True
        mask = _rnm_math(nt, "MAXIMUM", mask, weight, vector=False, location=(x, 390))
        mixed = _mix_vector(nt, weight, normal, world_space_rnm(nt, ng, normal, detail))
        mixed.node.location = (x, 0)
        normal = _rnm_math(nt, "NORMALIZE", mixed, location=(x, -130))
    gout = nt.nodes.new("NodeGroupOutput")
    gout.location = ((slot_count + 1) * 220, 0)
    nt.links.new(normal, gout.inputs["Normal"])
    nt.links.new(mask, gout.inputs["Mask"])


def build_bp_normal_mixer(slot_count: int = 4):
    nt = bpy.data.node_groups.new("BP Normal Mixer", "ShaderNodeTree")
    _populate_normal_mixer_tree(nt, max(2, min(32, int(slot_count))))
    return nt


def build_bp_dynamic_mixer(slot_count: int = 4) -> bpy.types.ShaderNodeTree:
    """Create a fresh single-user BP Dynamic Mixer node tree with slot_count slots."""
    nt = bpy.data.node_groups.new("BP Dynamic Mixer", "ShaderNodeTree")
    _populate_dynamic_mixer_tree(nt, max(2, int(slot_count)))
    return nt


def resize_dynamic_mixer(group_node: bpy.types.Node, delta: int) -> bool:
    """Safely expand or shrink a BP Dynamic Mixer while preserving all existing links."""
    if group_node is None or group_node.type != "GROUP" or group_node.node_tree is None:
        return False
    nt = group_node.node_tree
    if not nt.get("bp_is_dynamic_mixer"):
        return False

    current_slots = int(nt.get("bp_slot_count", 4))
    new_slots = max(2, min(32, current_slots + int(delta)))
    if new_slots == current_slots:
        return False

    # If multiple ShaderNodeGroup nodes share this tree or it is linked, split to single-user first
    if count_real_node_group_users(nt) > 1 or nt.library is not None:
        nt = nt.copy()
        group_node.node_tree = nt

    saved_iface_defaults: dict[str, object] = {}
    for it in nt.interface.items_tree:
        if getattr(it, "item_type", "") == "SOCKET" and it.in_out == "INPUT" and hasattr(it, "default_value"):
            try:
                val = it.default_value
                saved_iface_defaults[it.name] = tuple(val) if hasattr(val, "__len__") and not isinstance(val, str) else val
            except (TypeError, AttributeError):
                pass

    parent_tree = group_node.id_data
    saved_in_values: dict[str, object] = {}
    for inp in group_node.inputs:
        if hasattr(inp, "default_value"):
            try:
                saved_in_values[inp.name] = (
                    tuple(inp.default_value) if inp.type in {"RGBA", "VECTOR"} else inp.default_value
                )
            except (TypeError, AttributeError):
                pass

    saved_in_links: list[tuple[str, bpy.types.NodeSocket, bool]] = []
    for inp in group_node.inputs:
        for lk in list(inp.links):
            saved_in_links.append((inp.name, lk.from_socket, bool(lk.is_muted)))
            parent_tree.links.remove(lk)

    saved_out_links: list[tuple[str, bpy.types.NodeSocket, bool]] = []
    for outp in group_node.outputs:
        for lk in list(outp.links):
            saved_out_links.append((outp.name, lk.to_socket, bool(lk.is_muted)))
            parent_tree.links.remove(lk)

    if nt.get("bp_mixer_channel") == "Normal":
        _populate_normal_mixer_tree(nt, new_slots)
    else:
        _populate_dynamic_mixer_tree(nt, new_slots)

    for it in nt.interface.items_tree:
        if getattr(it, "item_type", "") == "SOCKET" and it.in_out == "INPUT" and it.name in saved_iface_defaults:
            try:
                it.default_value = saved_iface_defaults[it.name]
            except (TypeError, AttributeError, ValueError):
                pass

    for sname, val in saved_in_values.items():
        if sname in group_node.inputs:
            try:
                group_node.inputs[sname].default_value = val
            except (TypeError, AttributeError, ValueError):
                pass

    for sname, from_sock, was_muted in saved_in_links:
        if sname in group_node.inputs:
            new_lk = parent_tree.links.new(from_sock, group_node.inputs[sname])
            if was_muted and new_lk is not None:
                new_lk.is_muted = True
    for sname, to_sock, was_muted in saved_out_links:
        if sname in group_node.outputs:
            new_lk = parent_tree.links.new(group_node.outputs[sname], to_sock)
            if was_muted and new_lk is not None:
                new_lk.is_muted = True

    return True


def build_bp_mask_adjust() -> bpy.types.ShaderNodeTree:
    name = "BP Mask Adjust"
    existing = _find_existing_shader_group(name, "bp_is_mask_adjust", True)
    if existing is not None:
        return existing

    nt = bpy.data.node_groups.new(name, "ShaderNodeTree")
    nt["bp_is_mask_adjust"] = True
    nt.use_fake_user = True
    nodes = nt.nodes
    links = nt.links

    gin = nodes.new("NodeGroupInput")
    gin.location = (-750, 0)
    gout = nodes.new("NodeGroupOutput")
    gout.location = (620, 0)

    _add_socket(nt, "Mask", "OUTPUT", "NodeSocketFloat")
    _add_socket(nt, "Mask", "INPUT", "NodeSocketFloat", default=0.0, min_val=0.0, max_val=1.0)
    _add_socket(nt, "Invert", "INPUT", "NodeSocketFloat", default=0.0, min_val=0.0, max_val=1.0)
    _add_socket(nt, "From Min", "INPUT", "NodeSocketFloat", default=0.0, min_val=0.0, max_val=1.0)
    _add_socket(nt, "From Max", "INPUT", "NodeSocketFloat", default=1.0, min_val=0.0, max_val=1.0)
    _add_socket(nt, "Gamma", "INPUT", "NodeSocketFloat", default=1.0, min_val=0.01, max_val=10.0)
    _add_socket(nt, "Multiply", "INPUT", "NodeSocketFloat", default=1.0, min_val=0.0, max_val=10.0)
    _add_socket(nt, "Subtract", "INPUT", "NodeSocketFloat", default=0.0, min_val=0.0, max_val=1.0)

    # Optional Invert: Mix(FLOAT, Invert, Mask, 1 - Mask)
    inv_sub = nodes.new("ShaderNodeMath")
    inv_sub.operation = "SUBTRACT"
    inv_sub.inputs[0].default_value = 1.0
    inv_sub.location = (-520, -80)
    links.new(gin.outputs["Mask"], inv_sub.inputs[1])

    inv_mix = nodes.new("ShaderNodeMix")
    inv_mix.data_type = "FLOAT"
    inv_mix.clamp_factor = True
    inv_mix.location = (-320, 80)
    f_in, a_in, b_in, inv_out = mix_sockets(inv_mix)
    links.new(gin.outputs["Invert"], f_in)
    links.new(gin.outputs["Mask"], a_in)
    links.new(inv_sub.outputs["Value"], b_in)

    # Levels: Map Range (clamped)
    mr = nodes.new("ShaderNodeMapRange")
    mr.clamp = True
    mr.location = (-100, 80)
    links.new(inv_out, mr.inputs["Value"])
    links.new(gin.outputs["From Min"], mr.inputs["From Min"])
    links.new(gin.outputs["From Max"], mr.inputs["From Max"])

    # Gamma contrast
    pwr = nodes.new("ShaderNodeMath")
    pwr.operation = "POWER"
    pwr.use_clamp = True
    pwr.location = (110, 80)
    links.new(mr.outputs["Result"], pwr.inputs[0])
    links.new(gin.outputs["Gamma"], pwr.inputs[1])

    # Multiply
    mul = nodes.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    mul.location = (280, 80)
    links.new(pwr.outputs["Value"], mul.inputs[0])
    links.new(gin.outputs["Multiply"], mul.inputs[1])

    # Subtract + Clamp [0..1]
    sub = nodes.new("ShaderNodeMath")
    sub.operation = "SUBTRACT"
    sub.use_clamp = True
    sub.location = (440, 80)
    links.new(mul.outputs["Value"], sub.inputs[0])
    links.new(gin.outputs["Subtract"], sub.inputs[1])

    links.new(sub.outputs["Value"], gout.inputs["Mask"])
    return nt


def build_attribute_mask_tree(attribute_name: str) -> bpy.types.ShaderNodeTree:
    """Create or reuse a compact single-node attribute reader + adjuster."""
    group_name = f"BP Attr: {attribute_name}"
    existing = _find_existing_shader_group(group_name, "bp_attribute_name", attribute_name)
    if existing is not None:
        return existing

    nt = bpy.data.node_groups.new(group_name, "ShaderNodeTree")
    nt["bp_is_attr_mask"] = True
    nt["bp_attribute_name"] = attribute_name
    nt.use_fake_user = True
    nodes = nt.nodes
    links = nt.links

    gin = nodes.new("NodeGroupInput")
    gin.location = (-500, -100)
    gout = nodes.new("NodeGroupOutput")
    gout.location = (380, 0)

    _add_socket(nt, "Mask", "OUTPUT", "NodeSocketFloat")
    _add_socket(nt, "Invert", "INPUT", "NodeSocketFloat", default=0.0, min_val=0.0, max_val=1.0)
    _add_socket(nt, "From Min", "INPUT", "NodeSocketFloat", default=0.0, min_val=0.0, max_val=1.0)
    _add_socket(nt, "From Max", "INPUT", "NodeSocketFloat", default=1.0, min_val=0.0, max_val=1.0)
    _add_socket(nt, "Gamma", "INPUT", "NodeSocketFloat", default=1.0, min_val=0.01, max_val=10.0)

    attr_node = nodes.new("ShaderNodeAttribute")
    attr_node.attribute_name = attribute_name
    attr_node.location = (-500, 140)

    adj_node = nodes.new("ShaderNodeGroup")
    adj_node.node_tree = build_bp_mask_adjust()
    adj_node.location = (0, 60)

    links.new(attr_node.outputs["Fac"], adj_node.inputs["Mask"])
    links.new(gin.outputs["Invert"], adj_node.inputs["Invert"])
    links.new(gin.outputs["From Min"], adj_node.inputs["From Min"])
    links.new(gin.outputs["From Max"], adj_node.inputs["From Max"])
    links.new(gin.outputs["Gamma"], adj_node.inputs["Gamma"])
    links.new(adj_node.outputs["Mask"], gout.inputs["Mask"])
    return nt


def instantiate_core_node(tree: bpy.types.NodeTree, preset_type: str) -> bpy.types.ShaderNodeGroup | None:
    """Create and insert a programmatic core 3D Blend Painter node into tree."""
    builders = {
        "BP_LAYER": lambda: build_bp_layer(full=False),
        "BP_LAYER_FULL": lambda: build_bp_layer(full=True),
        "BP_NORMAL_MIXER": build_bp_normal_mixer,
        "BP_MIX_LAYERS": lambda: build_bp_mix_layers(full=False),
        "BP_MIX_LAYERS_FULL": lambda: build_bp_mix_layers(full=True),
        "BP_HEIGHT_STACK": lambda: build_bp_height_stack(slot_count=4),
        "BP_DYNAMIC_MIXER": lambda: build_bp_dynamic_mixer(slot_count=4),
        "BP_MASK_ADJUST": build_bp_mask_adjust,
    }
    builder = builders.get(preset_type)
    if builder is None:
        return None
    nt = builder()
    gnode = tree.nodes.new("ShaderNodeGroup")
    gnode.node_tree = nt
    gnode.name = nt.name
    gnode.label = nt.name
    apply_custom_node_color(gnode)
    return gnode


def build_smart_layers(
    tree: bpy.types.NodeTree,
    count: int = 2,
    target_node: bpy.types.Node | None = None,
) -> bpy.types.ShaderNodeGroup:
    """Build a 2-layer or 3-layer core BP setup connected to target Principled BSDF."""
    from .connections import connect_layer_to_mix, connect_to_bsdf

    anchor_loc = target_node.location if target_node is not None else (200.0, 0.0)
    mix1 = instantiate_core_node(tree, "BP_MIX_LAYERS")
    layer1 = instantiate_core_node(tree, "BP_LAYER")
    layer2 = instantiate_core_node(tree, "BP_LAYER")

    if count == 3:
        mix2 = instantiate_core_node(tree, "BP_MIX_LAYERS")
        layer3 = instantiate_core_node(tree, "BP_LAYER")
        mix2.location = (anchor_loc[0] - 260, anchor_loc[1])
        mix1.location = (mix2.location[0] - 260, mix2.location[1] + 120)
        layer3.location = (mix2.location[0] - 260, mix2.location[1] - 220)
        layer1.location = (mix1.location[0] - 260, mix1.location[1] + 140)
        layer2.location = (mix1.location[0] - 260, mix1.location[1] - 180)

        connect_layer_to_mix(tree, layer1, mix1, slot=1)
        connect_layer_to_mix(tree, layer2, mix1, slot=2)
        connect_layer_to_mix(tree, mix1, mix2, slot=1)
        connect_layer_to_mix(tree, layer3, mix2, slot=2)
        out_node = mix2
    else:
        mix1.location = (anchor_loc[0] - 260, anchor_loc[1])
        layer1.location = (mix1.location[0] - 260, mix1.location[1] + 140)
        layer2.location = (mix1.location[0] - 260, mix1.location[1] - 180)
        connect_layer_to_mix(tree, layer1, mix1, slot=1)
        connect_layer_to_mix(tree, layer2, mix1, slot=2)
        out_node = mix1

    if target_node is not None and target_node.type == "BSDF_PRINCIPLED":
        connect_to_bsdf(tree, out_node, target_node)
    return out_node


def _node_abs_location(node: bpy.types.Node) -> tuple[float, float]:
    """Return node canvas location resolved across any enclosing parent NodeFrames."""
    abs_loc = getattr(node, "location_absolute", None)
    if abs_loc is not None:
        return (float(abs_loc.x), float(abs_loc.y))
    x = float(node.location.x)
    y = float(node.location.y)
    parent = getattr(node, "parent", None)
    while parent is not None:
        x += float(parent.location.x)
        y += float(parent.location.y)
        parent = getattr(parent, "parent", None)
    return (x, y)


def _is_full_layer_like(node: bpy.types.Node) -> bool:
    """Return True if node exposes Full-layer extended channels."""
    if node.type != "GROUP" or node.node_tree is None:
        return False
    nt = node.node_tree
    return bool(
        nt.get("bp_is_full")
        or "Full" in nt.name
        or any(ch in node.outputs for ch in EXTENDED_PBR_CHANNELS)
    )


def _find_upstream_layer_from_bsdf(bsdf_node: bpy.types.Node) -> bpy.types.Node | None:
    """Find closest upstream Layer / Mix Layers node feeding a Principled BSDF."""
    from .connections import _is_layer_like

    prioritized_inputs = ["Base Color", "Roughness", "Metallic", "Normal"]
    for sock_name in BSDF_SOCKET_MAP.values():
        if sock_name not in prioritized_inputs:
            prioritized_inputs.append(sock_name)

    queue: deque[bpy.types.Node] = deque()
    visited: set[bpy.types.Node] = {bsdf_node}

    for in_name in prioritized_inputs:
        inp = bsdf_node.inputs.get(in_name)
        if inp is None or not inp.is_linked:
            continue
        for lk in inp.links:
            fn = lk.from_node
            if fn is not None and fn not in visited:
                visited.add(fn)
                queue.append(fn)

    while queue:
        cur = queue.popleft()
        if _is_layer_like(cur):
            return cur
        for inp in cur.inputs:
            if not inp.is_linked:
                continue
            for lk in inp.links:
                fn = lk.from_node
                if fn is not None and fn not in visited:
                    visited.add(fn)
                    queue.append(fn)
    return None


def resolve_upgrade_layer_target(
    tree: bpy.types.NodeTree,
    selected: list[bpy.types.Node],
    active: bpy.types.Node | None,
) -> bpy.types.Node | None:
    """Resolve an unambiguous Layer or Mix Layers target for 1-click 2-layer expansion."""
    from .connections import _is_layer_like

    if active is not None and (active in selected or active.select) and _is_layer_like(active):
        return active

    selected_layers = [n for n in selected if _is_layer_like(n)]
    if len(selected_layers) == 1:
        return selected_layers[0]
    if len(selected_layers) > 1:
        return None

    for cand in ([active] if active is not None and active in selected else []) + selected:
        if cand is not None and cand.type == "BSDF_PRINCIPLED":
            found = _find_upstream_layer_from_bsdf(cand)
            if found is not None:
                return found

    out_node = None
    if hasattr(tree, "get_output_node"):
        out_node = tree.get_output_node("ALL") or tree.get_output_node("EEVEE") or tree.get_output_node("CYCLES")
    if out_node is None:
        outs = [n for n in tree.nodes if n.type == "OUTPUT_MATERIAL"]
        out_node = next((n for n in outs if getattr(n, "is_active_output", False)), outs[0] if outs else None)

    if out_node is not None and "Surface" in out_node.inputs and out_node.inputs["Surface"].is_linked:
        surf_src = out_node.inputs["Surface"].links[0].from_node
        if surf_src is not None and surf_src.type == "BSDF_PRINCIPLED":
            found = _find_upstream_layer_from_bsdf(surf_src)
            if found is not None:
                return found

    bsdfs = [n for n in tree.nodes if n.type == "BSDF_PRINCIPLED"]
    if len(bsdfs) == 1:
        found = _find_upstream_layer_from_bsdf(bsdfs[0])
        if found is not None:
            return found

    all_layers = [n for n in tree.nodes if _is_layer_like(n)]
    if len(all_layers) == 1:
        return all_layers[0]
    return None


def upgrade_layer_to_2_layers(
    tree: bpy.types.NodeTree,
    existing_layer: bpy.types.Node,
    *,
    full: bool = False,
) -> tuple[bpy.types.ShaderNodeGroup, bpy.types.ShaderNodeGroup] | None:
    """Wrap an existing BP Layer / Mix non-destructively into a 2-layer Mix setup."""
    from .connections import _is_layer_like, connect_layer_to_mix

    if existing_layer is None or not _is_layer_like(existing_layer):
        return None

    is_full = full or _is_full_layer_like(existing_layer)
    mix_node = instantiate_core_node(tree, "BP_MIX_LAYERS_FULL" if is_full else "BP_MIX_LAYERS")
    layer2 = instantiate_core_node(tree, "BP_LAYER_FULL" if is_full else "BP_LAYER")
    if mix_node is None or layer2 is None:
        if mix_node is not None:
            tree.nodes.remove(mix_node)
        if layer2 is not None:
            tree.nodes.remove(layer2)
        return None

    layer2.label = "BP Layer Full 2" if is_full else "BP Layer 2"
    if "Mask" in mix_node.inputs:
        mix_node.inputs["Mask"].default_value = 0.0

    outgoing: list[tuple[bpy.types.NodeLink, str, bpy.types.NodeSocket, bool]] = []
    for out_sock in existing_layer.outputs:
        if out_sock.name not in mix_node.outputs:
            continue
        for lk in list(out_sock.links):
            if lk.to_socket is None or lk.to_node in {None, existing_layer, mix_node, layer2}:
                continue
            outgoing.append((lk, out_sock.name, lk.to_socket, bool(lk.is_muted)))

    layer_x, layer_y = _node_abs_location(existing_layer)
    x_step = 260.0
    y_step = 420.0 if is_full else 340.0
    layer2.location = (layer_x, layer_y - y_step)
    mix_x, mix_y = (layer_x + x_step, layer_y - 80.0)
    mix_node.location = (mix_x, mix_y)

    direct_targets = {to_sock.node for _, _, to_sock, _ in outgoing if to_sock.node is not None}
    if direct_targets:
        min_down_x = min(_node_abs_location(dn)[0] for dn in direct_targets)
        if min_down_x < mix_x + x_step:
            shift_x = (mix_x + x_step) - min_down_x
            upstream_nodes: set[bpy.types.Node] = {existing_layer}
            up_q: deque[bpy.types.Node] = deque([existing_layer])
            while up_q:
                cur = up_q.popleft()
                for inp in cur.inputs:
                    for lk in inp.links:
                        fn = lk.from_node
                        if fn is not None and fn not in upstream_nodes:
                            upstream_nodes.add(fn)
                            up_q.append(fn)

            downstream_nodes: set[bpy.types.Node] = set()
            down_q: deque[bpy.types.Node] = deque(direct_targets)
            while down_q:
                cur = down_q.popleft()
                if cur in downstream_nodes or cur in upstream_nodes or cur in {mix_node, layer2}:
                    continue
                downstream_nodes.add(cur)
                for outp in cur.outputs:
                    for lk in outp.links:
                        tn = lk.to_node
                        if tn is not None and tn not in downstream_nodes and tn not in upstream_nodes:
                            down_q.append(tn)

            for dn in downstream_nodes:
                if dn.type != "FRAME":
                    dn.location.x += shift_x

    for lk, _out_name, _to_sock, _was_muted in outgoing:
        tree.links.remove(lk)
    for _lk, out_name, to_sock, was_muted in outgoing:
        new_lk = tree.links.new(mix_node.outputs[out_name], to_sock)
        if was_muted:
            new_lk.is_muted = True

    connect_layer_to_mix(tree, existing_layer, mix_node, slot=1)
    connect_layer_to_mix(tree, layer2, mix_node, slot=2)

    deselect_nodes(tree.nodes)
    mix_node.select = True
    tree.nodes.active = mix_node
    return (mix_node, layer2)


def spawn_attribute_mask(context: bpy.types.Context, attribute_name: str) -> bpy.types.ShaderNodeGroup | None:
    """Spawn a pre-configured BP Attribute Mask node for attribute_name in Shader Editor."""
    mat = get_active_material(context)
    if mat is None:
        return None
    tree = get_edit_node_tree(context) or ensure_material_node_tree(mat)
    if tree is None:
        return None

    from .connections import auto_wire_after_add

    nodes = tree.nodes
    previous = nodes.active if (nodes.active and nodes.active.select) else None
    selected = [n for n in nodes if n.select]

    deselect_nodes(nodes)
    nt = build_attribute_mask_tree(attribute_name)
    gnode = nodes.new("ShaderNodeGroup")
    gnode.node_tree = nt
    gnode.name = f"Attr_{attribute_name}"
    gnode.label = f"Attr: {attribute_name}"

    if previous is not None:
        gnode.location = (previous.location.x - 240.0, previous.location.y)
    else:
        gnode.location = get_node_editor_center(context, gnode)

    auto_wire_after_add(tree, gnode, previous, selected)
    deselect_nodes(nodes)
    gnode.select = True
    nodes.active = gnode
    return gnode


def _find_height_output(node: bpy.types.Node) -> bpy.types.NodeSocket | None:
    """Resolve 'Height' or bundled 'Height map' output socket on a procedural/group node."""
    for exact in ("Height", "Height map", "Height Map"):
        if exact in node.outputs:
            return node.outputs[exact]
    for outp in node.outputs:
        if outp.name.strip().lower() in {"height", "height map"}:
            return outp
    return None


def convert_normal_stack_to_height_stack(
    tree: bpy.types.NodeTree,
    selected_nodes: list[bpy.types.Node],
) -> bpy.types.ShaderNodeGroup | None:
    """Convert 2+ procedural nodes with Height outputs into a single-Bump BP Height Stack safely."""
    candidates = [n for n in selected_nodes if _find_height_output(n) is not None]
    if len(candidates) < 2:
        return None

    cand_set = set(candidates)
    stack_input_names = ("Normal - Stack", "Normal Stack", "Stack - Normal", "Normal")

    # Determine topological chain order strictly from actual links (never location.x alone)
    internal_links: list[bpy.types.NodeLink] = []
    incoming_base_links: list[bpy.types.NodeLink] = []
    edges: dict[bpy.types.Node, list[bpy.types.Node]] = {n: [] for n in candidates}
    in_degree: dict[bpy.types.Node, int] = {n: 0 for n in candidates}
    for node in candidates:
        for in_name in stack_input_names:
            inp = node.inputs.get(in_name)
            if inp is None:
                continue
            for lk in inp.links:
                if lk.from_node in cand_set and lk not in internal_links:
                    internal_links.append(lk)
                    edges[lk.from_node].append(node)
                    in_degree[node] += 1
                elif lk.from_node is not None and lk.from_node not in cand_set and lk not in incoming_base_links:
                    incoming_base_links.append(lk)

    ready = sorted([n for n in candidates if in_degree[n] == 0], key=lambda n: n.location.x)
    ordered: list[bpy.types.Node] = []
    while ready:
        cur = ready.pop(0)
        ordered.append(cur)
        for nxt in edges[cur]:
            in_degree[nxt] -= 1
            if in_degree[nxt] == 0:
                ready.append(nxt)
                ready.sort(key=lambda n: n.location.x)

    if len(ordered) != len(candidates):
        return None  # Existing cycle inside selected Normal-Stack chain

    # Locate upstream Base Normal feeding into the head of the stack (if any)
    base_normal_source: bpy.types.NodeSocket | None = None
    for head_cand in ordered:
        for in_name in stack_input_names:
            inp = head_cand.inputs.get(in_name)
            if inp is None:
                continue
            for lk in inp.links:
                if lk.from_node is not None and lk.from_node not in cand_set and lk.from_socket is not None:
                    base_normal_source = lk.from_socket
                    break
            if base_normal_source is not None:
                break
        if base_normal_source is not None:
            break

    # Collect ONLY external Normal targets (ignore internal links between candidates)
    internal_link_set = set(internal_links)
    external_targets: list[bpy.types.NodeSocket] = []
    seen_targets: set[bpy.types.NodeSocket] = set()
    external_normal_links: list[bpy.types.NodeLink] = []
    for node in ordered:
        n_out = node.outputs.get("Normal")
        if n_out is None:
            continue
        for lk in n_out.links:
            if lk in internal_link_set or lk.to_node in cand_set:
                continue
            external_normal_links.append(lk)
            if lk.to_socket not in seen_targets:
                seen_targets.add(lk.to_socket)
                external_targets.append(lk.to_socket)

    # Guard against creating a DAG cycle before mutating any links:
    # if any external target feeds back upstream into one of the candidates, abort.
    upstream_nodes: set[bpy.types.Node] = set()
    walk_q: list[bpy.types.Node] = list(cand_set)
    while walk_q:
        cur = walk_q.pop()
        for inp in cur.inputs:
            for lk in inp.links:
                if lk in internal_link_set:
                    continue
                fn = lk.from_node
                if fn is not None and fn not in upstream_nodes:
                    upstream_nodes.add(fn)
                    walk_q.append(fn)

    for tgt_sock in external_targets:
        if tgt_sock.node in cand_set or tgt_sock.node in upstream_nodes:
            return None

    # Safe to mutate now: disconnect internal stack, external Normal, and head Base Normal links
    for lk in internal_links + external_normal_links + incoming_base_links:
        tree.links.remove(lk)

    max_x = max(n.location.x for n in ordered)
    end_y = ordered[-1].location.y
    slot_count = max(4, len(ordered))
    stack_nt = build_bp_height_stack(slot_count=slot_count)
    stack_node = tree.nodes.new("ShaderNodeGroup")
    stack_node.node_tree = stack_nt
    stack_node.label = "BP Height Stack"
    stack_node.location = (max_x + 260.0, end_y)

    if base_normal_source is not None and "Base Normal" in stack_node.inputs:
        tree.links.new(base_normal_source, stack_node.inputs["Base Normal"])

    for idx, node in enumerate(ordered, start=1):
        h_sock = _find_height_output(node)
        if h_sock is not None:
            tree.links.new(h_sock, stack_node.inputs[f"Height {idx}"])

    for target_sock in external_targets:
        tree.links.new(stack_node.outputs["Normal"], target_sock)

    deselect_nodes(tree.nodes)
    stack_node.select = True
    tree.nodes.active = stack_node
    return stack_node
