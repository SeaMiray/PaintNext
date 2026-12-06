"""Game engine PBR export presets and automatic shader Alpha / Emission inspection."""

from __future__ import annotations

from dataclasses import dataclass

import bpy
from bpy.app.handlers import persistent

from .context_utils import get_scene_props
from .node_builders import mix_sockets

_FEATURE_CACHE: dict[int, tuple[int, tuple[str, ...], "ShaderExportFeatures"]] = {}
_UI_FEATURE_CACHE: dict[int, tuple[int, int, int, "ShaderExportFeatures"]] = {}
_CACHE_HITS: int = 0
_CACHE_HANDLER_NAMES = ("load_pre", "load_post", "undo_post", "redo_post")


def invalidate_cache() -> None:
    """Clear cached shader export feature reports."""
    _FEATURE_CACHE.clear()
    _UI_FEATURE_CACHE.clear()


@persistent
def _on_history_or_load_invalidate(_dummy=None) -> None:
    invalidate_cache()


def register_cache_handlers() -> None:
    for h_name in _CACHE_HANDLER_NAMES:
        h_list = getattr(bpy.app.handlers, h_name, None)
        if h_list is not None and _on_history_or_load_invalidate not in h_list:
            h_list.append(_on_history_or_load_invalidate)


def unregister_cache_handlers() -> None:
    for h_name in _CACHE_HANDLER_NAMES:
        h_list = getattr(bpy.app.handlers, h_name, None)
        if h_list is None:
            continue
        while _on_history_or_load_invalidate in h_list:
            h_list.remove(_on_history_or_load_invalidate)


@dataclass(frozen=True)
class GameEnginePreset:
    """Declarative PBR texture export preset for target game engines."""

    preset_id: str
    label: str
    description: str
    normal_gl: bool
    normal_dx: bool
    combine: bool
    channels: tuple[str, str, str, str]  # (R, G, B, A)
    loose_ao: bool = False
    loose_metal: bool = False
    loose_rough: bool = False
    alpha_in_color: bool = True
    half_res_gray: bool = False
    fmt: str = "PNG"


GAME_ENGINE_PRESETS: dict[str, GameEnginePreset] = {
    "UNREAL": GameEnginePreset(
        preset_id="UNREAL",
        label="Unreal Engine (UE5)",
        description="DirectX Normal (-Y), RGB ORM (R=AO, G=Roughness, B=Metallic), Alpha packed in Color RGBA",
        normal_gl=False,
        normal_dx=True,
        combine=True,
        channels=("ao", "roughness", "metallic", "none"),
        loose_ao=False,
        loose_metal=False,
        loose_rough=False,
        alpha_in_color=True,
        half_res_gray=False,
        fmt="PNG",
    ),
    "UNITY_URP": GameEnginePreset(
        preset_id="UNITY_URP",
        label="Unity URP / Standard",
        description="OpenGL Normal (+Y), MetallicSmoothness (R=Metallic, A=Smoothness), separate AO, Alpha in Color RGBA",
        normal_gl=True,
        normal_dx=False,
        combine=True,
        channels=("metallic", "none", "none", "smoothness"),
        loose_ao=True,
        loose_metal=False,
        loose_rough=False,
        alpha_in_color=True,
        half_res_gray=False,
        fmt="PNG",
    ),
    "UNITY_HDRP": GameEnginePreset(
        preset_id="UNITY_HDRP",
        label="Unity HDRP",
        description="OpenGL Normal (+Y), MaskMap RGBA (R=Metallic, G=AO, A=Smoothness), Alpha packed in Color RGBA",
        normal_gl=True,
        normal_dx=False,
        combine=True,
        channels=("metallic", "ao", "none", "smoothness"),
        loose_ao=False,
        loose_metal=False,
        loose_rough=False,
        alpha_in_color=True,
        half_res_gray=False,
        fmt="PNG",
    ),
    "GLTF": GameEnginePreset(
        preset_id="GLTF",
        label="glTF 2.0 / Web",
        description="OpenGL Normal (+Y), RGB ORM (R=AO, G=Roughness, B=Metallic), Alpha packed in Color RGBA",
        normal_gl=True,
        normal_dx=False,
        combine=True,
        channels=("ao", "roughness", "metallic", "none"),
        loose_ao=False,
        loose_metal=False,
        loose_rough=False,
        alpha_in_color=True,
        half_res_gray=False,
        fmt="PNG",
    ),
    "GODOT": GameEnginePreset(
        preset_id="GODOT",
        label="Godot 4",
        description="OpenGL Normal (+Y), RGB ORM (R=AO, G=Roughness, B=Metallic), Alpha packed in Color RGBA",
        normal_gl=True,
        normal_dx=False,
        combine=True,
        channels=("ao", "roughness", "metallic", "none"),
        loose_ao=False,
        loose_metal=False,
        loose_rough=False,
        alpha_in_color=True,
        half_res_gray=False,
        fmt="PNG",
    ),
    "BLENDER_PBR": GameEnginePreset(
        preset_id="BLENDER_PBR",
        label="Blender / Generic PBR",
        description="OpenGL Normal (+Y), separate Color, Metallic, Roughness, AO, and standalone grayscale Alpha",
        normal_gl=True,
        normal_dx=False,
        combine=False,
        channels=("ao", "roughness", "metallic", "none"),
        loose_ao=True,
        loose_metal=True,
        loose_rough=True,
        alpha_in_color=False,
        half_res_gray=True,
        fmt="PNG",
    ),
}

GAME_ENGINE_PRESET_ITEMS: tuple[tuple[str, str, str], ...] = (
    ("CUSTOM", "Custom (Manual)", "Manual bake configuration"),
    *(
        (p.preset_id, p.label, p.description)
        for p in GAME_ENGINE_PRESETS.values()
    ),
)


@dataclass(frozen=True)
class ShaderExportFeatures:
    """Detected transparency, emission, and bake-compatibility features across material graphs."""

    has_alpha: bool = False
    alpha_reasons: tuple[str, ...] = ()
    has_emission: bool = False
    emission_reasons: tuple[str, ...] = ()
    unsupported_shaders: tuple[str, ...] = ()


def _get_tree_in_links(
    tree: bpy.types.NodeTree,
    link_maps: dict[int, dict[int, bpy.types.NodeLink]] | None,
) -> dict[int, bpy.types.NodeLink] | None:
    if link_maps is None or tree is None:
        return None
    tptr = tree.as_pointer()
    cached = link_maps.get(tptr)
    if cached is not None:
        return cached
    in_map: dict[int, bpy.types.NodeLink] = {}
    for lk in tree.links:
        if not lk.is_muted and getattr(lk, "is_valid", True):
            ts = lk.to_socket
            if ts is not None:
                tp = ts.as_pointer()
                if tp not in in_map:
                    in_map[tp] = lk
    link_maps[tptr] = in_map
    return in_map


def _first_active_link(
    sock: bpy.types.NodeSocket | None,
    link_maps: dict[int, dict[int, bpy.types.NodeLink]] | None = None,
) -> bpy.types.NodeLink | None:
    if sock is None:
        return None
    if link_maps is not None:
        node = getattr(sock, "node", None)
        tree = getattr(node, "id_data", None) if node is not None else None
        if tree is not None:
            return _get_tree_in_links(tree, link_maps).get(sock.as_pointer())
    if not sock.is_linked:
        return None
    for lk in sock.links:
        if not lk.is_muted and getattr(lk, "is_valid", True):
            return lk
    return None


def _follow_reroutes(
    sock: bpy.types.NodeSocket | None,
    link_maps: dict[int, dict[int, bpy.types.NodeLink]] | None = None,
) -> bpy.types.NodeSocket | None:
    lk = _first_active_link(sock, link_maps)
    if lk is None:
        return None
    seen: set[int] = set()
    cur = lk.from_socket
    while cur is not None and cur.node is not None:
        if cur.node.type == "REROUTE":
            ptr = cur.as_pointer()
            if ptr in seen:
                return None
            seen.add(ptr)
            lk = _first_active_link(cur.node.inputs[0], link_maps)
            cur = lk.from_socket if lk is not None else None
            continue
        if cur.node.type in {"GROUP", "MIX_SHADER"} and getattr(cur.node, "mute", False):
            ptr = cur.as_pointer()
            if ptr in seen:
                return None
            seen.add(ptr)
            in_sock = next(
                (ilk.from_socket for ilk in cur.node.internal_links if ilk.to_socket == cur),
                None,
            )
            if in_sock is None and cur.node.type == "MIX_SHADER" and len(cur.node.inputs) > 1:
                in_sock = cur.node.inputs[1]
            if in_sock is None:
                return None
            glk = _first_active_link(in_sock, link_maps)
            cur = glk.from_socket if glk is not None else None
            continue
        break
    return cur


def _find_active_mat_output(nt: bpy.types.NodeTree) -> bpy.types.Node | None:
    if hasattr(nt, "get_output_node"):
        out = nt.get_output_node("CYCLES") or nt.get_output_node("ALL")
        if out is not None:
            return out
    for target in ("CYCLES", "ALL"):
        for n in nt.nodes:
            if (
                n.type == "OUTPUT_MATERIAL"
                and getattr(n, "is_active_output", True)
                and getattr(n, "target", "ALL") == target
            ):
                return n
    return next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"), None)


def _find_active_group_output(nt: bpy.types.NodeTree) -> bpy.types.Node | None:
    for n in nt.nodes:
        if n.type == "GROUP_OUTPUT" and getattr(n, "is_active_output", True):
            return n
    return next((n for n in nt.nodes if n.type == "GROUP_OUTPUT"), None)


def _match_socket(target_sockets, ref_sock: bpy.types.NodeSocket, fallback_idx: int) -> bpy.types.NodeSocket | None:
    ident = getattr(ref_sock, "identifier", "")
    if ident:
        by_id = next((s for s in target_sockets if getattr(s, "identifier", "") == ident), None)
        if by_id is not None:
            return by_id
    if 0 <= fallback_idx < len(target_sockets):
        cand = target_sockets[fallback_idx]
        if cand.name == ref_sock.name:
            return cand
    by_name = target_sockets.get(ref_sock.name) if hasattr(target_sockets, "get") else None
    if by_name is not None:
        return by_name
    if 0 <= fallback_idx < len(target_sockets):
        return target_sockets[fallback_idx]
    return None


def _socket_index(sock_coll, target_sock: bpy.types.NodeSocket) -> int:
    for idx, s in enumerate(sock_coll):
        if s == target_sock:
            return idx
    return 0


def _node_label(node: bpy.types.Node) -> str:
    return (node.label or node.name or node.type).strip()


def _luma(rgba) -> float:
    return 0.2126 * float(rgba[0]) + 0.7152 * float(rgba[1]) + 0.0722 * float(rgba[2])


def _color_nonzero(rgba) -> bool:
    return max(float(rgba[0]), float(rgba[1]), float(rgba[2])) > 1e-5


def _socket_scalar_default(sock: bpy.types.NodeSocket, default: float = 0.0) -> float:
    val = getattr(sock, "default_value", default)
    try:
        if hasattr(val, "__len__") and not isinstance(val, str):
            return _luma(val)
        return float(val)
    except (TypeError, ValueError):
        return default


def resolve_constant_scalar(
    in_sock: bpy.types.NodeSocket | None,
    group_stack: tuple[bpy.types.Node, ...] = (),
    depth: int = 0,
    visited_groups: set[str] | None = None,
    link_maps: dict[int, dict[int, bpy.types.NodeLink]] | None = None,
) -> float | None:
    """Resolve `in_sock` to a constant float across unlinked sockets, VALUE/GROUP nodes, and GROUP_INPUTs."""
    if in_sock is None or depth > 32:
        return None
    from_sock = _follow_reroutes(in_sock, link_maps)
    if from_sock is None:
        return _socket_scalar_default(in_sock, 0.0)
    node = from_sock.node
    if node.type == "VALUE":
        return _socket_scalar_default(from_sock, 0.0)
    if node.type == "GROUP" and node.node_tree is not None:
        if visited_groups is not None:
            visited_groups.add(node.node_tree.name)
        gout = _find_active_group_output(node.node_tree)
        if gout is None:
            return None
        g_in = _match_socket(gout.inputs, from_sock, _socket_index(node.outputs, from_sock))
        return resolve_constant_scalar(g_in, group_stack + (node,), depth + 1, visited_groups, link_maps)
    if node.type == "GROUP_INPUT":
        if not group_stack:
            return _socket_scalar_default(from_sock, 0.0)
        outer_group = group_stack[-1]
        outer_in = _match_socket(outer_group.inputs, from_sock, _socket_index(node.outputs, from_sock))
        return resolve_constant_scalar(outer_in, group_stack[:-1], depth + 1, visited_groups, link_maps)
    return None


_resolve_constant_scalar = resolve_constant_scalar


def _check_alpha_socket(
    in_sock: bpy.types.NodeSocket | None,
    group_stack: tuple[bpy.types.Node, ...],
    depth: int = 0,
    visiting: set[tuple[int, tuple[int, ...]]] | None = None,
    memo: dict[tuple[int, tuple[int, ...]], str | None] | None = None,
    visited_groups: set[str] | None = None,
    link_maps: dict[int, dict[int, bpy.types.NodeLink]] | None = None,
) -> str | None:
    """Return a non-empty reason string if `in_sock` may evaluate below 1.0."""
    if in_sock is None:
        return None
    if depth > 32:
        return "Deep Alpha graph"

    from_sock = _follow_reroutes(in_sock, link_maps)
    if from_sock is None:
        val = _socket_scalar_default(in_sock, 1.0)
        return f"Alpha={val:.2f}" if val < 0.999 else None

    if visiting is None:
        visiting = set()
    if memo is None:
        memo = {}
    state_key = (from_sock.as_pointer(), tuple(g.as_pointer() for g in group_stack))
    if state_key in memo:
        return memo[state_key]
    if state_key in visiting:
        return "Cyclic Alpha graph"
    visiting.add(state_key)

    result: str | None = None
    try:
        node = from_sock.node
        if node.type == "VALUE":
            val = _socket_scalar_default(from_sock, 1.0)
            result = f"Alpha Value={val:.2f}" if val < 0.999 else None
        elif node.type == "GROUP_INPUT":
            if not group_stack:
                val = _socket_scalar_default(from_sock, 1.0)
                result = f"Group Input Alpha={val:.2f}" if val < 0.999 else None
            else:
                outer_group = group_stack[-1]
                outer_in = _match_socket(outer_group.inputs, from_sock, _socket_index(node.outputs, from_sock))
                result = _check_alpha_socket(
                    outer_in, group_stack[:-1], depth + 1, visiting, memo, visited_groups, link_maps
                )
        elif node.type == "GROUP" and node.node_tree is not None:
            if visited_groups is not None:
                visited_groups.add(node.node_tree.name)
            gout = _find_active_group_output(node.node_tree)
            if gout is not None:
                g_in = _match_socket(gout.inputs, from_sock, _socket_index(node.outputs, from_sock))
                result = _check_alpha_socket(
                    g_in, group_stack + (node,), depth + 1, visiting, memo, visited_groups, link_maps
                )
        elif node.type == "MIX" and node.data_type in {"FLOAT", "RGBA"}:
            f_in, a_in, b_in, _ = mix_sockets(node)
            fv = resolve_constant_scalar(f_in, group_stack, visited_groups=visited_groups, link_maps=link_maps)
            is_mix_blend = node.data_type == "FLOAT" or getattr(node, "blend_type", "MIX") == "MIX"
            if fv is not None and fv <= 1e-6:
                result = _check_alpha_socket(a_in, group_stack, depth + 1, visiting, memo, visited_groups, link_maps)
            elif is_mix_blend and fv is not None and fv >= 1.0 - 1e-6:
                result = _check_alpha_socket(b_in, group_stack, depth + 1, visiting, memo, visited_groups, link_maps)
            else:
                result = (
                    _check_alpha_socket(a_in, group_stack, depth + 1, visiting, memo, visited_groups, link_maps)
                    or _check_alpha_socket(b_in, group_stack, depth + 1, visiting, memo, visited_groups, link_maps)
                )
        elif node.type == "MIX_RGB":
            f_in, a_in, b_in = node.inputs[0], node.inputs[1], node.inputs[2]
            fv = resolve_constant_scalar(f_in, group_stack, visited_groups=visited_groups, link_maps=link_maps)
            is_mix_blend = getattr(node, "blend_type", "MIX") == "MIX"
            if fv is not None and fv <= 1e-6:
                result = _check_alpha_socket(a_in, group_stack, depth + 1, visiting, memo, visited_groups, link_maps)
            elif is_mix_blend and fv is not None and fv >= 1.0 - 1e-6:
                result = _check_alpha_socket(b_in, group_stack, depth + 1, visiting, memo, visited_groups, link_maps)
            else:
                result = (
                    _check_alpha_socket(a_in, group_stack, depth + 1, visiting, memo, visited_groups, link_maps)
                    or _check_alpha_socket(b_in, group_stack, depth + 1, visiting, memo, visited_groups, link_maps)
                )
        elif node.type == "VALTORGB":
            fac_in = node.inputs.get("Fac")
            is_alpha_out = from_sock.name == "Alpha"
            fac_const = (
                resolve_constant_scalar(fac_in, group_stack, visited_groups=visited_groups, link_maps=link_maps)
                if fac_in is not None
                else None
            )
            if fac_const is not None:
                ev = node.color_ramp.evaluate(fac_const)
                val = float(ev[3]) if is_alpha_out else _luma(ev)
                result = _node_label(node) if val < 0.999 else None
            elif any((float(el.color[3]) if is_alpha_out else _luma(el.color)) < 0.999 for el in node.color_ramp.elements):
                result = _node_label(node)
        else:
            result = _node_label(node)
    finally:
        visiting.discard(state_key)
    memo[state_key] = result
    return result


def _check_nonzero_socket(
    in_sock: bpy.types.NodeSocket | None,
    group_stack: tuple[bpy.types.Node, ...],
    is_color: bool = False,
    depth: int = 0,
    visiting: set[tuple[int, tuple[int, ...], bool]] | None = None,
    memo: dict[tuple[int, tuple[int, ...], bool], str | None] | None = None,
    visited_groups: set[str] | None = None,
    link_maps: dict[int, dict[int, bpy.types.NodeLink]] | None = None,
) -> str | None:
    """Return a non-empty reason string if `in_sock` may evaluate above 0.0."""
    if in_sock is None:
        return None
    if depth > 32:
        return "Deep Emission graph"

    from_sock = _follow_reroutes(in_sock, link_maps)
    if from_sock is None:
        if is_color:
            val = getattr(in_sock, "default_value", (0.0, 0.0, 0.0, 1.0))
            return "Emission Color" if _color_nonzero(val) else None
        val = _socket_scalar_default(in_sock, 0.0)
        return f"Strength={val:.2f}" if val > 1e-5 else None

    if visiting is None:
        visiting = set()
    if memo is None:
        memo = {}
    state_key = (from_sock.as_pointer(), tuple(g.as_pointer() for g in group_stack), bool(is_color))
    if state_key in memo:
        return memo[state_key]
    if state_key in visiting:
        return "Cyclic Emission graph"
    visiting.add(state_key)

    result: str | None = None
    try:
        node = from_sock.node
        if node.type == "VALUE":
            val = _socket_scalar_default(from_sock, 0.0)
            result = f"Value={val:.2f}" if val > 1e-5 else None
        elif node.type == "RGB":
            col = getattr(from_sock, "default_value", (0.0, 0.0, 0.0, 1.0))
            result = _node_label(node) if _color_nonzero(col) else None
        elif node.type == "GROUP_INPUT":
            if not group_stack:
                if is_color:
                    col = getattr(from_sock, "default_value", (0.0, 0.0, 0.0, 1.0))
                    result = "Group Emission Color" if _color_nonzero(col) else None
                else:
                    val = _socket_scalar_default(from_sock, 0.0)
                    result = f"Group Emission={val:.2f}" if val > 1e-5 else None
            else:
                outer_group = group_stack[-1]
                outer_in = _match_socket(outer_group.inputs, from_sock, _socket_index(node.outputs, from_sock))
                result = _check_nonzero_socket(
                    outer_in, group_stack[:-1], is_color, depth + 1, visiting, memo, visited_groups, link_maps
                )
        elif node.type == "GROUP" and node.node_tree is not None:
            if visited_groups is not None:
                visited_groups.add(node.node_tree.name)
            gout = _find_active_group_output(node.node_tree)
            if gout is not None:
                g_in = _match_socket(gout.inputs, from_sock, _socket_index(node.outputs, from_sock))
                result = _check_nonzero_socket(
                    g_in, group_stack + (node,), is_color, depth + 1, visiting, memo, visited_groups, link_maps
                )
        elif node.type == "MIX" and node.data_type in {"FLOAT", "RGBA"}:
            f_in, a_in, b_in, _ = mix_sockets(node)
            fv = resolve_constant_scalar(f_in, group_stack, visited_groups=visited_groups, link_maps=link_maps)
            is_mix_blend = node.data_type == "FLOAT" or getattr(node, "blend_type", "MIX") == "MIX"
            if fv is not None and fv <= 1e-6:
                result = _check_nonzero_socket(a_in, group_stack, is_color, depth + 1, visiting, memo, visited_groups, link_maps)
            elif is_mix_blend and fv is not None and fv >= 1.0 - 1e-6:
                result = _check_nonzero_socket(b_in, group_stack, is_color, depth + 1, visiting, memo, visited_groups, link_maps)
            else:
                result = (
                    _check_nonzero_socket(a_in, group_stack, is_color, depth + 1, visiting, memo, visited_groups, link_maps)
                    or _check_nonzero_socket(b_in, group_stack, is_color, depth + 1, visiting, memo, visited_groups, link_maps)
                )
        elif node.type == "MIX_RGB":
            f_in, a_in, b_in = node.inputs[0], node.inputs[1], node.inputs[2]
            fv = resolve_constant_scalar(f_in, group_stack, visited_groups=visited_groups, link_maps=link_maps)
            is_mix_blend = getattr(node, "blend_type", "MIX") == "MIX"
            if fv is not None and fv <= 1e-6:
                result = _check_nonzero_socket(a_in, group_stack, is_color, depth + 1, visiting, memo, visited_groups, link_maps)
            elif is_mix_blend and fv is not None and fv >= 1.0 - 1e-6:
                result = _check_nonzero_socket(b_in, group_stack, is_color, depth + 1, visiting, memo, visited_groups, link_maps)
            else:
                result = (
                    _check_nonzero_socket(a_in, group_stack, is_color, depth + 1, visiting, memo, visited_groups, link_maps)
                    or _check_nonzero_socket(b_in, group_stack, is_color, depth + 1, visiting, memo, visited_groups, link_maps)
                )
        elif node.type == "HUE_SAT":
            # BP Layer routes Color through HSV / Overlay internally; only nonzero input matters
            result = _check_nonzero_socket(
                node.inputs.get("Color"), group_stack, is_color, depth + 1, visiting, memo, visited_groups, link_maps
            )
        else:
            result = _node_label(node)
    finally:
        visiting.discard(state_key)
    memo[state_key] = result
    return result


def _default_val_key(sock: bpy.types.NodeSocket):
    if not hasattr(sock, "default_value"):
        return None
    val = sock.default_value
    if isinstance(val, bool):
        return int(val)
    if isinstance(val, (int, float)):
        return round(float(val), 5)
    if hasattr(val, "__len__") and not isinstance(val, str):
        try:
            return tuple(round(float(c), 5) for c in val)
        except (TypeError, ValueError):
            return None
    return None


def _node_feature_socket_sig(
    node: bpy.types.Node,
    in_links: dict[int, bpy.types.NodeLink] | None = None,
    *,
    include_image: bool = True,
) -> tuple:
    ntype = node.type
    parts: list = []
    if ntype == "VALTORGB":
        cr = node.color_ramp
        parts.append(
            (
                str(cr.color_mode),
                str(cr.interpolation),
                str(getattr(cr, "hue_interpolation", "")),
                tuple(
                    (round(float(e.position), 4), tuple(round(float(c), 4) for c in e.color))
                    for e in cr.elements
                ),
            )
        )
    elif ntype in {"VALUE", "RGB", "GROUP_INPUT"}:
        for idx, s in enumerate(node.outputs):
            kv = _default_val_key(s)
            if kv is not None:
                parts.append((idx, kv))

    for attr in (
        "operation",
        "blend_type",
        "data_type",
        "mode",
        "use_clamp",
        "clamp_factor",
        "clamp_result",
        "clamp",
        "clamp_type",
        "interpolation_type",
        "invert_z",
        "attribute_name",
        "attribute_type",
    ):
        if hasattr(node, attr):
            parts.append((attr, getattr(node, attr)))

    img = getattr(node, "image", None)
    if include_image and img is not None:
        parts.append(("image", img.name, img.colorspace_settings.name if hasattr(img, "colorspace_settings") else ""))

    for idx, s in enumerate(node.inputs):
        lk = in_links.get(s.as_pointer()) if in_links is not None else _first_active_link(s)
        is_unlinked = lk is None or (
            lk.from_node is not None
            and (lk.from_node.type == "REROUTE" or (lk.from_node.type in {"GROUP", "MIX_SHADER"} and getattr(lk.from_node, "mute", False)))
            and _follow_reroutes(s) is None
        )
        if is_unlinked:
            kv = _default_val_key(s)
            if kv is not None:
                parts.append((idx, kv))
    return tuple(parts)


def _compute_reachable_tree_sig(
    cur_tree: bpy.types.NodeTree,
    is_root: bool,
    link_maps: dict[int, dict[int, bpy.types.NodeLink]],
    tree_memo: dict[int, int],
    active_stack: set[int],
) -> int:
    """Compute a fast fingerprint over ONLY nodes and links topologically reachable from the active output."""
    tptr = cur_tree.as_pointer()
    if tptr in active_stack:
        return tptr
    if tptr in tree_memo:
        return tree_memo[tptr]

    active_stack.add(tptr)
    try:
        in_links = _get_tree_in_links(cur_tree, link_maps) or {}
        if is_root:
            start_node = _find_active_mat_output(cur_tree)
            if start_node is None:
                sig = hash(("NO_MAT_OUT", cur_tree.name))
                tree_memo[tptr] = sig
                return sig
            start_socks = [s for s in (start_node.inputs.get("Surface"),) if s is not None]
        else:
            start_node = _find_active_group_output(cur_tree)
            if start_node is None:
                sig = hash(("NO_GRP_OUT", cur_tree.name))
                tree_memo[tptr] = sig
                return sig
            start_socks = list(start_node.inputs)

        visited_nodes: set[int] = {start_node.as_pointer()}
        worklist: list[tuple[bpy.types.Node, list[bpy.types.NodeSocket] | None]] = [
            (start_node, start_socks)
        ]
        node_entries: list = []
        link_entries: list = []

        while worklist:
            node, custom_inputs = worklist.pop()
            sub_sig = 0
            is_muted = bool(getattr(node, "mute", False))
            if node.type == "GROUP" and not is_muted and node.node_tree is not None:
                sub_sig = _compute_reachable_tree_sig(
                    node.node_tree, False, link_maps, tree_memo, active_stack
                )
            node_entries.append(
                (
                    node.name,
                    node.label,
                    node.bl_idname,
                    is_muted,
                    getattr(node, "target", "ALL") if node.type == "OUTPUT_MATERIAL" else "",
                    getattr(node, "is_active_output", True)
                    if node.type in {"OUTPUT_MATERIAL", "GROUP_OUTPUT"}
                    else False,
                    getattr(node, "data_type", "") if node.type == "MIX" else "",
                    node.node_tree.as_pointer() if (node.type == "GROUP" and node.node_tree is not None) else 0,
                    sub_sig,
                    _node_feature_socket_sig(node, in_links),
                )
            )

            inputs_to_walk = custom_inputs if custom_inputs is not None else node.inputs
            for inp in inputs_to_walk:
                lk = in_links.get(inp.as_pointer())
                if lk is None or lk.from_node is None:
                    continue
                fn = lk.from_node
                fs = lk.from_socket
                link_entries.append(
                    (
                        fn.name,
                        fs.identifier if fs is not None else "",
                        node.name,
                        inp.identifier,
                    )
                )
                fptr = fn.as_pointer()
                if fptr not in visited_nodes:
                    visited_nodes.add(fptr)
                    worklist.append((fn, None))

        node_entries.sort()
        link_entries.sort()
        sig = hash((cur_tree.name, tuple(node_entries), tuple(link_entries)))
        tree_memo[tptr] = sig
        return sig
    finally:
        active_stack.remove(tptr)


def _compute_feature_signature(
    tree: bpy.types.NodeTree,
    _group_names: tuple[str, ...] = (),
    link_maps: dict[int, dict[int, bpy.types.NodeLink]] | None = None,
) -> int | None:
    """Compute a fast fingerprint over ONLY nodes and links topologically reachable from active output."""
    if link_maps is None:
        link_maps = {}
    return _compute_reachable_tree_sig(tree, True, link_maps, {}, set())


def analyze_material_export_features(
    mat: bpy.types.Material | None,
    force: bool = False,
    *,
    from_ui: bool = False,
) -> ShaderExportFeatures:
    """Inspect a single Material's Surface shader graph for Alpha, Emission, and bake compatibility."""
    global _CACHE_HITS
    if mat is None or mat.node_tree is None:
        return ShaderExportFeatures()

    nt = mat.node_tree
    ptr = nt.as_pointer()
    from . import node_viewer

    solo_preview = node_viewer._ACTIVE_PREVIEWS.get(mat.as_pointer())
    if solo_preview is not None:
        try:
            if solo_preview.mat != mat:
                solo_preview = None
        except ReferenceError:
            solo_preview = None

    ui_epoch = -1
    if from_ui and not force and solo_preview is None:
        from .shader_stats import tree_edit_epoch

        ui_epoch = tree_edit_epoch()
        ui_cached = _UI_FEATURE_CACHE.get(ptr)
        if (
            ui_cached is not None
            and ui_cached[0] == ui_epoch
            and ui_cached[1] == len(nt.nodes)
            and ui_cached[2] == len(nt.links)
        ):
            _CACHE_HITS += 1
            return ui_cached[3]

    link_maps: dict[int, dict[int, bpy.types.NodeLink]] = {}
    if not force and solo_preview is None:
        cached = _FEATURE_CACHE.get(ptr)
        if cached is not None:
            cached_sig, cached_groups, cached_feat = cached
            if _compute_feature_signature(nt, cached_groups, link_maps=link_maps) == cached_sig:
                _CACHE_HITS += 1
                if from_ui:
                    if len(_UI_FEATURE_CACHE) >= 128:
                        _UI_FEATURE_CACHE.clear()
                    _UI_FEATURE_CACHE[ptr] = (ui_epoch, len(nt.nodes), len(nt.links), cached_feat)
                return cached_feat

    visited_groups: set[str] = set()
    mat_out = _find_active_mat_output(nt)
    if mat_out is None:
        result = ShaderExportFeatures()
        sig = _compute_feature_signature(nt, (), link_maps=link_maps)
        if sig is not None and solo_preview is None:
            if len(_FEATURE_CACHE) >= 128:
                _FEATURE_CACHE.pop(next(iter(_FEATURE_CACHE)))
            _FEATURE_CACHE[ptr] = (sig, (), result)
            if from_ui:
                if len(_UI_FEATURE_CACHE) >= 128:
                    _UI_FEATURE_CACHE.clear()
                _UI_FEATURE_CACHE[ptr] = (ui_epoch, len(nt.nodes), len(nt.links), result)
        return result

    surf = mat_out.inputs.get("Surface")
    initial_from_sock = None
    if solo_preview is not None:
        # Analyze the backed-up original shader source instead of temporary solo emission wiring.
        for _b_tree, b_surf, b_src, b_muted in getattr(solo_preview, "backups", ()):
            try:
                if b_surf is not None and b_surf.node == mat_out:
                    if b_src is not None and not b_muted and b_src.node is not None:
                        initial_from_sock = b_src
                    break
            except ReferenceError:
                continue
        if initial_from_sock is None:
            return ShaderExportFeatures()
    else:
        initial_from_sock = _follow_reroutes(surf, link_maps)
        if initial_from_sock is None:
            result = ShaderExportFeatures()
            sig = _compute_feature_signature(nt, (), link_maps=link_maps)
            if sig is not None:
                if len(_FEATURE_CACHE) >= 128:
                    _FEATURE_CACHE.pop(next(iter(_FEATURE_CACHE)))
                _FEATURE_CACHE[ptr] = (sig, (), result)
                if from_ui:
                    if len(_UI_FEATURE_CACHE) >= 128:
                        _UI_FEATURE_CACHE.clear()
                    _UI_FEATURE_CACHE[ptr] = (ui_epoch, len(nt.nodes), len(nt.links), result)
            return result

    alpha_reasons: list[str] = []
    emission_reasons: list[str] = []
    unsupported_shaders: list[str] = []
    visited_shaders: set[tuple[int, tuple[int, ...]]] = set()

    def _add_alpha(reason: str) -> None:
        if reason and reason not in alpha_reasons:
            alpha_reasons.append(reason)

    def _add_emission(reason: str) -> None:
        if reason and reason not in emission_reasons:
            emission_reasons.append(reason)

    def _add_unsupported(reason: str) -> None:
        if reason and reason not in unsupported_shaders:
            unsupported_shaders.append(reason)

    def _walk_shader(
        sh_in: bpy.types.NodeSocket | None,
        group_stack: tuple[bpy.types.Node, ...],
        depth: int = 0,
        *,
        require_linked: bool = False,
        resolved_sock: bpy.types.NodeSocket | None = None,
    ) -> None:
        if depth > 32:
            return
        if resolved_sock is not None:
            from_sock = resolved_sock
        else:
            if sh_in is None:
                if require_linked:
                    _add_unsupported("Unlinked Mix Shader branch")
                return
            from_sock = _follow_reroutes(sh_in, link_maps)
        if from_sock is None or from_sock.node is None:
            if require_linked:
                _add_unsupported("Unlinked Mix Shader branch")
            return
        state_key = (from_sock.as_pointer(), tuple(g.as_pointer() for g in group_stack))
        if state_key in visited_shaders:
            return
        visited_shaders.add(state_key)

        node = from_sock.node
        if node.type in {"BSDF_TRANSPARENT", "EMISSION", "BSDF_PRINCIPLED"} and getattr(node, "mute", False):
            return
        if node.type == "BSDF_TRANSPARENT":
            _add_alpha(f"Transparent BSDF ({_node_label(node)})")
            return

        if node.type == "EMISSION":
            str_reason = _check_nonzero_socket(
                node.inputs.get("Strength"),
                group_stack,
                is_color=False,
                visited_groups=visited_groups,
                link_maps=link_maps,
            )
            col_reason = _check_nonzero_socket(
                node.inputs.get("Color"),
                group_stack,
                is_color=True,
                visited_groups=visited_groups,
                link_maps=link_maps,
            )
            if str_reason and col_reason:
                _add_emission(f"Emission ({str_reason})")
            return

        if node.type == "BSDF_PRINCIPLED":
            a_reason = _check_alpha_socket(
                node.inputs.get("Alpha"),
                group_stack,
                visited_groups=visited_groups,
                link_maps=link_maps,
            )
            if a_reason:
                _add_alpha(a_reason)
            es_reason = _check_nonzero_socket(
                node.inputs.get("Emission Strength"),
                group_stack,
                is_color=False,
                visited_groups=visited_groups,
                link_maps=link_maps,
            )
            if es_reason:
                ec_reason = _check_nonzero_socket(
                    node.inputs.get("Emission Color"),
                    group_stack,
                    is_color=True,
                    visited_groups=visited_groups,
                    link_maps=link_maps,
                )
                if ec_reason:
                    _add_emission(es_reason)
            return

        if node.type == "MIX_SHADER":
            fv = resolve_constant_scalar(
                node.inputs[0], group_stack, visited_groups=visited_groups, link_maps=link_maps
            )
            if fv is not None:
                if fv <= 1e-6:
                    _walk_shader(node.inputs[1], group_stack, depth + 1, require_linked=True)
                    return
                if fv >= 1.0 - 1e-6:
                    _walk_shader(node.inputs[2], group_stack, depth + 1, require_linked=True)
                    return
            _walk_shader(node.inputs[1], group_stack, depth + 1, require_linked=True)
            _walk_shader(node.inputs[2], group_stack, depth + 1, require_linked=True)
            return

        if node.type == "ADD_SHADER":
            _add_unsupported(f"ADD_SHADER ({_node_label(node)})")
            _walk_shader(node.inputs[0], group_stack, depth + 1)
            _walk_shader(node.inputs[1], group_stack, depth + 1)
            return

        if node.type == "GROUP":
            if getattr(node, "mute", False):
                in_sock = next(
                    (ilk.from_socket for ilk in node.internal_links if ilk.to_socket == from_sock),
                    None,
                )
                if in_sock is not None:
                    _walk_shader(in_sock, group_stack, depth + 1)
                else:
                    _add_unsupported(f"Muted Group ({_node_label(node)})")
                return
            if node.node_tree is not None:
                visited_groups.add(node.node_tree.name)
                gout = _find_active_group_output(node.node_tree)
                if gout is not None:
                    g_in = _match_socket(gout.inputs, from_sock, _socket_index(node.outputs, from_sock))
                    _walk_shader(g_in, group_stack + (node,), depth + 1)
                else:
                    _add_unsupported(f"Group ({_node_label(node)})")
            else:
                _add_unsupported(f"Empty Group ({_node_label(node)})")
            return

        if node.type == "GROUP_INPUT" and group_stack:
            outer_group = group_stack[-1]
            outer_in = _match_socket(outer_group.inputs, from_sock, _socket_index(node.outputs, from_sock))
            _walk_shader(outer_in, group_stack[:-1], depth + 1)
            return

        _add_unsupported(f"{node.type} ({_node_label(node)})")

    _walk_shader(surf, (), resolved_sock=initial_from_sock)
    result = ShaderExportFeatures(
        has_alpha=bool(alpha_reasons),
        alpha_reasons=tuple(alpha_reasons),
        has_emission=bool(emission_reasons),
        emission_reasons=tuple(emission_reasons),
        unsupported_shaders=tuple(unsupported_shaders),
    )
    g_names = tuple(sorted(visited_groups))
    if solo_preview is None:
        sig = _compute_feature_signature(nt, g_names, link_maps=link_maps)
        if sig is not None:
            if len(_FEATURE_CACHE) >= 128:
                _FEATURE_CACHE.pop(next(iter(_FEATURE_CACHE)))
            _FEATURE_CACHE[ptr] = (sig, g_names, result)
            if from_ui:
                if len(_UI_FEATURE_CACHE) >= 128:
                    _UI_FEATURE_CACHE.clear()
                _UI_FEATURE_CACHE[ptr] = (ui_epoch, len(nt.nodes), len(nt.links), result)
    return result


def _resolve_source_mat_for_slot(obj: bpy.types.Object, slot_idx: int) -> bpy.types.Material | None:
    if slot_idx < 0 or slot_idx >= len(obj.material_slots):
        return None
    mat = obj.material_slots[slot_idx].material
    if mat is None:
        return None
    if mat.get("bp_is_baked"):
        proc_ref = mat.get("bp_proc_mat_ref")
        if isinstance(proc_ref, bpy.types.Material) and proc_ref.name in bpy.data.materials:
            return proc_ref
        if mat.get("bp_proc_material"):
            cand = bpy.data.materials.get(str(mat["bp_proc_material"]))
            if cand is not None:
                return cand
        slot_proc = obj.get(f"bp_proc_mat_slot_{slot_idx}")
        if isinstance(slot_proc, bpy.types.Material) and slot_proc.name in bpy.data.materials:
            return slot_proc
    return mat


def resolve_target_objects_for_detection(context: bpy.types.Context) -> list[bpy.types.Object]:
    """Return objects whose materials determine Alpha/Emission bake detection."""
    props = get_scene_props(context)
    active_obj = getattr(context, "active_object", None)
    selected = [o for o in getattr(context, "selected_objects", []) if o is not None and o.type == "MESH"]
    if props is not None and getattr(props, "bake_make_selected_to_active", False):
        sources = [o for o in selected if o != active_obj]
        if sources:
            return sources
    if selected:
        return selected
    if active_obj is not None and active_obj.type == "MESH":
        return [active_obj]
    return []


def analyze_shader_export_features(
    objs: list[bpy.types.Object],
    mat_feat_cache: dict[int, ShaderExportFeatures] | None = None,
    *,
    from_ui: bool = False,
) -> ShaderExportFeatures:
    """Aggregate detected Alpha, Emission, and unsupported-shader flags across target slots."""
    alpha_reasons: list[str] = []
    emission_reasons: list[str] = []
    unsupported_shaders: list[str] = []
    seen_mats: set[bpy.types.Material] = set()
    if mat_feat_cache is None:
        mat_feat_cache = {}

    for obj in objs:
        if obj is None or obj.type != "MESH":
            continue
        source_mats: list[bpy.types.Material] = []
        if obj.get("bp_consolidated_baked") and int(obj.get("bp_saved_slot_count", 0)) > 0:
            saved_cnt = int(obj.get("bp_saved_slot_count", 0))
            for idx in range(saved_cnt):
                cand = obj.get(f"bp_saved_proc_slot_{idx}")
                if isinstance(cand, bpy.types.Material) and cand.name in bpy.data.materials:
                    source_mats.append(cand)
        if not source_mats:
            for slot_idx in range(len(obj.material_slots)):
                cand = _resolve_source_mat_for_slot(obj, slot_idx)
                if cand is not None:
                    source_mats.append(cand)
        for mat in source_mats:
            if mat is None or mat in seen_mats:
                continue
            seen_mats.add(mat)
            mptr = mat.as_pointer()
            feat = mat_feat_cache.get(mptr)
            if feat is None:
                feat = analyze_material_export_features(mat, from_ui=from_ui)
                mat_feat_cache[mptr] = feat
            for r in feat.alpha_reasons:
                if r not in alpha_reasons:
                    alpha_reasons.append(r)
            for r in feat.emission_reasons:
                if r not in emission_reasons:
                    emission_reasons.append(r)
            for r in feat.unsupported_shaders:
                if r not in unsupported_shaders:
                    unsupported_shaders.append(r)

    return ShaderExportFeatures(
        has_alpha=bool(alpha_reasons),
        alpha_reasons=tuple(alpha_reasons),
        has_emission=bool(emission_reasons),
        emission_reasons=tuple(emission_reasons),
        unsupported_shaders=tuple(unsupported_shaders),
    )


def apply_game_engine_preset(
    context: bpy.types.Context,
    preset_id: str,
    auto_detect: bool | None = None,
) -> tuple[bool, str, ShaderExportFeatures]:
    """Configure BPSceneProps bake flags for a target engine + optional shader auto-detection."""
    props = get_scene_props(context)
    objs = resolve_target_objects_for_detection(context)
    features = analyze_shader_export_features(objs)
    if props is None or preset_id not in GAME_ENGINE_PRESETS:
        return (False, "No preset applied.", features)

    preset = GAME_ENGINE_PRESETS[preset_id]
    props.bake_make_color = True
    props.bake_make_normal = preset.normal_gl
    props.bake_normal_directx = preset.normal_dx
    props.bake_make_metallic = preset.loose_metal
    props.bake_make_roughness = preset.loose_rough
    props.bake_make_ao = preset.loose_ao
    props.bake_make_height = False
    props.bake_combine_channels = preset.combine
    props.bake_red_channel = preset.channels[0]
    props.bake_green_channel = preset.channels[1]
    props.bake_blue_channel = preset.channels[2]
    props.bake_alpha_channel = preset.channels[3]
    props.bake_image_format = preset.fmt
    props.bake_half_res_grayscale = preset.half_res_gray
    props.bake_normal_16bit = False
    props.bake_custom_colorspace = False

    use_auto = bool(props.bake_auto_detect_alpha) if auto_detect is None else bool(auto_detect)
    if use_auto:
        props.bake_make_alpha = bool(features.has_alpha)
        props.bake_pack_alpha_in_color = bool(features.has_alpha and preset.alpha_in_color)
        props.bake_make_emission = bool(features.has_emission)
    else:
        props.bake_pack_alpha_in_color = bool(props.bake_make_alpha and preset.alpha_in_color)

    notes: list[str] = []
    notes.append("DirectX Normal" if preset.normal_dx else "OpenGL Normal")
    if preset.combine:
        pack_tag = "MaskMap (RGBA)" if preset.channels[3] != "none" else "ORM (RGB)"
        notes.append(pack_tag)
    if use_auto and features.has_alpha:
        notes.append("Alpha -> Color RGBA" if preset.alpha_in_color else "Alpha (Standalone)")
    elif use_auto:
        notes.append("Opaque (No Alpha)")
    if use_auto and features.has_emission:
        notes.append("Emission ON")
    if features.unsupported_shaders:
        notes.append(f"Unsupported for bake: {', '.join(features.unsupported_shaders)}")

    summary = f"Applied {preset.label}: {', '.join(notes)}"
    return (True, summary, features)
