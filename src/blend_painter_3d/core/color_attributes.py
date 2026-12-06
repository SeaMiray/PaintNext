"""Blender 5.3 color_attributes multi-mask builder using NumPy & ShaderNodeMix (no MixRGB)."""

from __future__ import annotations

import json
import math

import bpy
import numpy as np
from bpy.app.handlers import persistent
from mathutils import Vector

from .context_utils import (
    deselect_nodes,
    ensure_material_node_tree,
    get_active_material,
    get_edit_node_tree,
    get_node_editor_center,
    popup_message,
)
from .node_builders import _add_socket, mix_sockets


_SYNC_PROP_KEY = "bp_synced_alphas"
_IFACE_SYNC_PROP_KEY = "bp_iface_synced_alphas"
_VER_PROP_KEY = "bp_color_mask_ver"
_CURRENT_VER = 3
_ALPHA_EPS = 1e-6
_SYNCING_COLOR_MASKS = False
_COLOR_MASK_HANDLER_NAMES = (
    "depsgraph_update_post",
    "frame_change_post",
    "render_pre",
    "save_pre",
    "load_post",
    "undo_post",
    "redo_post",
)
_SYNC_JSON_CACHE: dict[tuple[int, str], tuple[str, dict[str, float]]] = {}
_SYNC_JSON_CACHE_MAX = 4096
_TRACKED_TREES_VALID = False
_TRACKED_TREES: list[bpy.types.NodeTree] = []
_TRACKED_GROUP_PTRS: set[int] = set()


def _quantize_rgba(color) -> tuple[int, int, int, int]:
    return tuple(int(math.floor(float(v) * 10000.0 + 0.5)) for v in color[:4])


def _norm_rgba(color) -> tuple[float, float, float, float]:
    return tuple(round(int(math.floor(float(v) * 10000.0 + 0.5)) / 10000.0, 4) for v in color[:4])


def extract_unique_colors(
    objs: list[bpy.types.Object],
    active_obj: bpy.types.Object | None = None,
) -> tuple[list[tuple[float, float, float, float]], str | None]:
    """Extract unique RGBA tuples strictly from the active object's active color attribute name."""
    ordered_objs: list[bpy.types.Object] = []
    seen_objs: set[int] = set()
    for candidate in ([active_obj] if active_obj is not None else []) + list(objs):
        if candidate is None or candidate.type != "MESH" or candidate.data is None:
            continue
        ptr = candidate.as_pointer()
        if ptr not in seen_objs:
            seen_objs.add(ptr)
            ordered_objs.append(candidate)

    attr_name: str | None = None
    for cand in ordered_objs:
        ca = cand.data.color_attributes.active_color or cand.data.color_attributes.active
        if ca is not None:
            attr_name = ca.name
            break

    if not attr_name:
        return [], None

    all_colors: list[np.ndarray] = []
    for obj in ordered_objs:
        color_attr = obj.data.color_attributes.get(attr_name)
        if color_attr is None:
            continue
        n_items = len(color_attr.data)
        if n_items == 0:
            continue
        buf = np.empty(n_items * 4, dtype=np.float32)
        color_attr.data.foreach_get("color", buf)
        all_colors.append(buf.reshape((n_items, 4)))

    if not all_colors:
        return [], attr_name

    combined = np.floor(np.vstack(all_colors) * 10000.0 + 0.5).astype(np.int64)
    unique_q = np.unique(combined, axis=0)
    return [tuple(round(float(v) / 10000.0, 4) for v in row) for row in unique_q], attr_name


def _quantize_rgb_vector(
    nodes: bpy.types.Nodes,
    links: bpy.types.NodeLinks,
    color_sock: bpy.types.NodeSocket,
    loc_x: float,
    loc_y: float,
) -> tuple[bpy.types.NodeSocket, bpy.types.Node]:
    """Quantize Color socket into integer-valued RGB vector via floor(c * 10000 + 0.5)."""
    v_madd = nodes.new("ShaderNodeVectorMath")
    v_madd.operation = "MULTIPLY_ADD"
    v_madd.inputs[1].default_value = (10000.0, 10000.0, 10000.0)
    v_madd.inputs[2].default_value = (0.5, 0.5, 0.5)
    v_madd.location = Vector((loc_x, loc_y))
    links.new(color_sock, v_madd.inputs[0])

    v_floor = nodes.new("ShaderNodeVectorMath")
    v_floor.operation = "FLOOR"
    v_floor.location = Vector((loc_x + 170.0, loc_y))
    links.new(v_madd.outputs["Vector"], v_floor.inputs[0])
    return v_floor.outputs["Vector"], v_floor


def _quantize_alpha_socket(
    nodes: bpy.types.Nodes,
    links: bpy.types.NodeLinks,
    alpha_sock: bpy.types.NodeSocket,
    loc_x: float,
    loc_y: float,
) -> tuple[bpy.types.NodeSocket, bpy.types.Node]:
    """Quantize scalar Alpha socket via floor(a * 10000 + 0.5)."""
    madd = nodes.new("ShaderNodeMath")
    madd.operation = "MULTIPLY_ADD"
    madd.inputs[1].default_value = 10000.0
    madd.inputs[2].default_value = 0.5
    madd.location = Vector((loc_x, loc_y))
    links.new(alpha_sock, madd.inputs[0])

    a_floor = nodes.new("ShaderNodeMath")
    a_floor.operation = "FLOOR"
    a_floor.location = Vector((loc_x + 160.0, loc_y))
    links.new(madd.outputs["Value"], a_floor.inputs[0])
    return a_floor.outputs["Value"], a_floor


def _append_color_slot(
    nodes: bpy.types.Nodes,
    links: bpy.types.NodeLinks,
    input_node: bpy.types.Node,
    output_node: bpy.types.Node,
    attr_rgb_q: bpy.types.NodeSocket,
    attr_alpha_q: bpy.types.NodeSocket,
    slot_suffix: str,
    node_y: float,
    prev_tail_mix: bpy.types.Node | None,
) -> bpy.types.ShaderNodeMix | None:
    """Append matching/mixing nodes for a single color slot and wire into Values per color chain."""
    color_sock = input_node.outputs.get(f"Color {slot_suffix}")
    alpha_sock = input_node.outputs.get(f"Alpha {slot_suffix}")
    val_sock = input_node.outputs.get(f"Value {slot_suffix}")
    mask_out_sock = output_node.inputs.get(f"Mask {slot_suffix}")
    if color_sock is None or alpha_sock is None or val_sock is None or mask_out_sock is None:
        return None

    eps = 0.25
    in_rgb_q, _ = _quantize_rgb_vector(nodes, links, color_sock, -640.0, node_y)
    in_alpha_q, _ = _quantize_alpha_socket(nodes, links, alpha_sock, -640.0, node_y - 165.0)

    dist = nodes.new("ShaderNodeVectorMath")
    dist.operation = "DISTANCE"
    dist.location = Vector((-160.0, node_y))
    links.new(attr_rgb_q, dist.inputs[0])
    links.new(in_rgb_q, dist.inputs[1])

    rgb_match = nodes.new("ShaderNodeMath")
    rgb_match.operation = "LESS_THAN"
    rgb_match.inputs[1].default_value = eps
    rgb_match.location = Vector((30.0, node_y))
    links.new(dist.outputs["Value"], rgb_match.inputs[0])

    cmp_a = nodes.new("ShaderNodeMath")
    cmp_a.operation = "COMPARE"
    cmp_a.inputs[2].default_value = eps
    cmp_a.location = Vector((30.0, node_y - 150.0))
    links.new(attr_alpha_q, cmp_a.inputs[0])
    links.new(in_alpha_q, cmp_a.inputs[1])

    match_all = nodes.new("ShaderNodeMath")
    match_all.operation = "MINIMUM"
    match_all.location = Vector((230.0, node_y - 75.0))
    links.new(rgb_match.outputs["Value"], match_all.inputs[0])
    links.new(cmp_a.outputs["Value"], match_all.inputs[1])

    mix_float = nodes.new("ShaderNodeMix")
    mix_float.data_type = "FLOAT"
    mix_float.clamp_factor = True
    mix_float.location = Vector((450.0, node_y))
    mf, _ma, mb, mr = mix_sockets(mix_float)

    links.new(match_all.outputs["Value"], mf)
    links.new(val_sock, mb)
    links.new(match_all.outputs["Value"], mask_out_sock)

    if prev_tail_mix is None:
        if "Values per color" in output_node.inputs:
            links.new(mr, output_node.inputs["Values per color"])
    else:
        _, cur_a, _, _ = mix_sockets(prev_tail_mix)
        links.new(mr, cur_a)

    return mix_float


def _populate_color_mask_tree(
    node_group: bpy.types.ShaderNodeTree,
    attr_name: str,
    slot_suffixes: list[str],
) -> None:
    nodes = node_group.nodes
    links = node_group.links

    input_node = nodes.new("NodeGroupInput")
    input_node["bp_cm_role"] = "INPUT"
    input_node.location = Vector((-900, 0))
    output_node = nodes.new("NodeGroupOutput")
    output_node["bp_cm_role"] = "OUTPUT"
    output_node.location = Vector((900, 0))

    attr_node = nodes.new("ShaderNodeAttribute")
    attr_node["bp_cm_role"] = "ATTR"
    attr_node.attribute_name = attr_name
    attr_node.location = Vector((-1200, -300))

    attr_rgb_q, attr_rgb_node = _quantize_rgb_vector(nodes, links, attr_node.outputs["Color"], -960.0, -240.0)
    attr_rgb_node["bp_cm_role"] = "ATTR_RGB_Q"
    attr_alpha_q, attr_alpha_node = _quantize_alpha_socket(nodes, links, attr_node.outputs["Alpha"], -960.0, -440.0)
    attr_alpha_node["bp_cm_role"] = "ATTR_ALPHA_Q"

    tail_mix: bpy.types.ShaderNodeMix | None = None
    node_y = 0.0

    for suffix in slot_suffixes:
        created = _append_color_slot(
            nodes,
            links,
            input_node,
            output_node,
            attr_rgb_q,
            attr_alpha_q,
            suffix,
            node_y,
            tail_mix,
        )
        if created is not None:
            tail_mix = created
            node_y -= 270.0

    if tail_mix is not None:
        node_group["bp_cm_tail_mix"] = tail_mix.name
    elif "bp_cm_tail_mix" in node_group:
        del node_group["bp_cm_tail_mix"]


def _has_active_link(sock: bpy.types.NodeSocket | None) -> bool:
    if sock is None:
        return False
    return any(not lk.is_muted and getattr(lk, "is_valid", True) for lk in sock.links)


def _get_v3_color_mask_anchors(
    ng: bpy.types.NodeTree,
    expected_suffixes: list[str] | None = None,
) -> dict[str, bpy.types.Node | bpy.types.NodeSocket] | None:
    """Return anchor nodes/sockets for an intact v3 Color Mask tree, or None if rebuild is required."""
    if int(ng.get(_VER_PROP_KEY, 0)) != _CURRENT_VER:
        return None

    roles: dict[str, bpy.types.Node] = {}
    for node in ng.nodes:
        role = node.get("bp_cm_role")
        if role:
            roles[str(role)] = node

    input_node = roles.get("INPUT")
    output_node = roles.get("OUTPUT")
    attr_node = roles.get("ATTR")
    attr_rgb_node = roles.get("ATTR_RGB_Q")
    attr_alpha_node = roles.get("ATTR_ALPHA_Q")
    if (
        input_node is None
        or input_node.type != "GROUP_INPUT"
        or output_node is None
        or output_node.type != "GROUP_OUTPUT"
        or attr_node is None
        or attr_node.type != "ATTRIBUTE"
        or attr_rgb_node is None
        or attr_alpha_node is None
    ):
        return None

    attr_rgb_q = attr_rgb_node.outputs.get("Vector")
    attr_alpha_q = attr_alpha_node.outputs.get("Value")
    if attr_rgb_q is None or attr_alpha_q is None:
        return None
    if not _has_active_link(attr_node.outputs.get("Color")) or not _has_active_link(attr_node.outputs.get("Alpha")):
        return None
    if not attr_rgb_node.inputs or not _has_active_link(attr_rgb_node.inputs[0]):
        return None
    if not attr_alpha_node.inputs or not _has_active_link(attr_alpha_node.inputs[0]):
        return None

    tail_name = str(ng.get("bp_cm_tail_mix", ""))
    tail_mix = ng.nodes.get(tail_name) if tail_name else None
    if (
        tail_mix is None
        or tail_mix.type != "MIX"
        or getattr(tail_mix, "data_type", None) != "FLOAT"
    ):
        return None
    _, cur_a, _, _ = mix_sockets(tail_mix)
    if cur_a.is_linked:
        return None

    if expected_suffixes is not None:
        for suffix in expected_suffixes:
            if not _has_active_link(output_node.inputs.get(f"Mask {suffix}")):
                return None
            if (
                not _has_active_link(input_node.outputs.get(f"Color {suffix}"))
                or not _has_active_link(input_node.outputs.get(f"Alpha {suffix}"))
                or not _has_active_link(input_node.outputs.get(f"Value {suffix}"))
            ):
                return None
        if expected_suffixes:
            val_out = output_node.inputs.get("Values per color")
            if not _has_active_link(val_out):
                return None
            cur_sock = next(
                (lk.from_socket for lk in val_out.links if not lk.is_muted and getattr(lk, "is_valid", True)),
                None,
            )
            seen_mix: set[int] = set()
            hops = 0
            last_mix = None
            while cur_sock is not None and cur_sock.node is not None:
                mnode = cur_sock.node
                if mnode.type != "MIX" or getattr(mnode, "data_type", None) != "FLOAT":
                    return None
                mptr = mnode.as_pointer()
                if mptr in seen_mix or hops > len(expected_suffixes):
                    return None
                seen_mix.add(mptr)
                mf, ma, mb, _mr = mix_sockets(mnode)
                if not _has_active_link(mf) or not _has_active_link(mb):
                    return None
                last_mix = mnode
                hops += 1
                next_lk = next(
                    (lk for lk in ma.links if not lk.is_muted and getattr(lk, "is_valid", True)),
                    None,
                )
                cur_sock = next_lk.from_socket if next_lk is not None else None
            if last_mix != tail_mix or hops != len(expected_suffixes):
                return None

    return {
        "input_node": input_node,
        "output_node": output_node,
        "attr_node": attr_node,
        "attr_rgb_q": attr_rgb_q,
        "attr_alpha_q": attr_alpha_q,
        "tail_mix": tail_mix,
    }


def _is_bp_color_mask_node(node: bpy.types.Node | None) -> bool:
    return bool(
        node is not None
        and node.type == "GROUP"
        and node.node_tree is not None
        and node.node_tree.get("bp_is_color_mask") is True
    )


def _get_color_mask_attr_name(ng: bpy.types.NodeTree) -> str:
    stored = ng.get("bp_color_attr_name")
    if stored:
        return str(stored)
    for n in ng.nodes:
        if n.type == "ATTRIBUTE" and n.attribute_name:
            return str(n.attribute_name)
    return ""


def _load_synced_alphas(owner, key: str = _SYNC_PROP_KEY) -> dict[str, float] | None:
    """Load persisted suffix->alpha map from an ID/node custom property, or None if absent/invalid."""
    if key not in owner:
        return None
    raw = owner.get(key)
    if not isinstance(raw, str):
        return None
    cache_key = (int(owner.as_pointer()), key)
    cached = _SYNC_JSON_CACHE.get(cache_key)
    if cached is not None and cached[0] == raw:
        return dict(cached[1])
    try:
        data = json.loads(raw)
    except (TypeError, ValueError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    result: dict[str, float] = {}
    for k, v in data.items():
        try:
            result[str(k)] = float(v)
        except (TypeError, ValueError):
            return None
    if len(_SYNC_JSON_CACHE) >= _SYNC_JSON_CACHE_MAX:
        _SYNC_JSON_CACHE.clear()
    _SYNC_JSON_CACHE[cache_key] = (raw, dict(result))
    return result


def _save_synced_alphas(owner, synced: dict[str, float], key: str = _SYNC_PROP_KEY) -> None:
    """Persist canonical suffix->alpha JSON only when its serialized value actually changed."""
    payload = json.dumps(synced, sort_keys=True, separators=(",", ":"))
    if owner.get(key) != payload:
        owner[key] = payload
    if len(_SYNC_JSON_CACHE) >= _SYNC_JSON_CACHE_MAX:
        _SYNC_JSON_CACHE.clear()
    _SYNC_JSON_CACHE[(int(owner.as_pointer()), key)] = (payload, dict(synced))


def _get_interface_alpha_defaults(ng: bpy.types.NodeTree) -> dict[str, float]:
    """Return mapping of slot suffix -> interface Alpha default_value."""
    return {
        item.name[6:]: float(item.default_value)
        for item in ng.interface.items_tree
        if item.item_type == "SOCKET" and item.in_out == "INPUT" and item.name.startswith("Alpha ")
    }


def _set_color_rgba_alpha(color_owner, alpha: float) -> float:
    """Set the 4th (Alpha) component of a color socket/interface item and return the clamped value."""
    dv = color_owner.default_value
    color_owner.default_value = (float(dv[0]), float(dv[1]), float(dv[2]), float(alpha))
    return float(color_owner.default_value[3])


def _reconcile_alpha_pair(
    suffix: str,
    color_owner,
    alpha_owner,
    synced: dict[str, float],
    *,
    color_linked: bool = False,
    alpha_linked: bool = False,
    is_v2: bool = False,
    iface_alpha: float | None = None,
) -> bool:
    """Synchronize Color {suffix}[3] and Alpha {suffix} default_value; return True if an unlinked input changed."""
    if alpha_linked:
        return False

    ca = float(color_owner.default_value[3])
    aa = float(alpha_owner.default_value)
    changed = False

    if suffix in synced:
        last = synced[suffix]
        c_changed = (not color_linked) and abs(ca - last) > _ALPHA_EPS
        a_changed = abs(aa - last) > _ALPHA_EPS
        if c_changed and not a_changed:
            alpha_owner.default_value = ca
            actual_a = float(alpha_owner.default_value)
            if abs(actual_a - ca) > _ALPHA_EPS:
                _set_color_rgba_alpha(color_owner, actual_a)
            synced[suffix] = actual_a
            return True
        if a_changed:
            if abs(ca - aa) > _ALPHA_EPS:
                actual_ca = _set_color_rgba_alpha(color_owner, aa)
                if abs(actual_ca - aa) > _ALPHA_EPS:
                    alpha_owner.default_value = actual_ca
                    aa = actual_ca
                if not color_linked:
                    changed = True
            synced[suffix] = aa
            return changed
        if not color_linked and abs(ca - aa) > _ALPHA_EPS:
            _set_color_rgba_alpha(color_owner, aa)
            synced[suffix] = aa
            return True
        return False

    if is_v2 and not color_linked and iface_alpha is not None:
        if abs(ca - iface_alpha) > _ALPHA_EPS and abs(aa - iface_alpha) <= _ALPHA_EPS:
            alpha_owner.default_value = ca
            actual_a = float(alpha_owner.default_value)
            if abs(actual_a - ca) > _ALPHA_EPS:
                _set_color_rgba_alpha(color_owner, actual_a)
            synced[suffix] = actual_a
            return True

    if abs(ca - aa) > _ALPHA_EPS:
        actual_ca = _set_color_rgba_alpha(color_owner, aa)
        if abs(actual_ca - aa) > _ALPHA_EPS:
            alpha_owner.default_value = actual_ca
            aa = actual_ca
        if not color_linked:
            changed = True
    synced[suffix] = aa
    return changed


def _sync_color_mask_interface(ng: bpy.types.NodeTree) -> None:
    """Keep Color {i} and Alpha {i} default values synchronized on a Color Mask node group interface."""
    color_items = {}
    alpha_items = {}
    for item in ng.interface.items_tree:
        if item.item_type != "SOCKET" or item.in_out != "INPUT":
            continue
        if item.name.startswith("Color "):
            color_items[item.name[6:]] = item
        elif item.name.startswith("Alpha "):
            alpha_items[item.name[6:]] = item

    saved = _load_synced_alphas(ng, _IFACE_SYNC_PROP_KEY)
    had_saved = saved is not None
    synced = dict(saved) if saved is not None else {}
    active_suffixes: set[str] = set()

    for suffix, c_item in color_items.items():
        a_item = alpha_items.get(suffix)
        if a_item is None or len(getattr(c_item, "default_value", ())) < 4:
            continue
        active_suffixes.add(suffix)
        _reconcile_alpha_pair(suffix, c_item, a_item, synced)

    for stale in list(synced.keys()):
        if stale not in active_suffixes:
            del synced[stale]

    if synced or had_saved:
        _save_synced_alphas(ng, synced, _IFACE_SYNC_PROP_KEY)


def sync_color_mask_node(node: bpy.types.Node) -> bool:
    """Synchronize Color {i}[3] and Alpha {i} sockets on a Color Mask Reader ShaderNodeGroup."""
    if not _is_bp_color_mask_node(node):
        return False

    saved = _load_synced_alphas(node)
    had_saved = saved is not None
    synced = dict(saved) if saved is not None else {}
    ng = node.node_tree
    is_v2 = int(ng.get(_VER_PROP_KEY, 0)) >= 2
    iface_alphas = _get_interface_alpha_defaults(ng)

    socket_changed = False
    active_suffixes: set[str] = set()
    for c_sock in node.inputs:
        if not c_sock.name.startswith("Color ") or len(getattr(c_sock, "default_value", ())) < 4:
            continue
        suffix = c_sock.name[6:]
        a_sock = node.inputs.get(f"Alpha {suffix}")
        if a_sock is None:
            continue
        active_suffixes.add(suffix)
        if _reconcile_alpha_pair(
            suffix,
            c_sock,
            a_sock,
            synced,
            color_linked=bool(c_sock.is_linked),
            alpha_linked=bool(a_sock.is_linked),
            is_v2=is_v2,
            iface_alpha=iface_alphas.get(suffix),
        ):
            socket_changed = True

    for stale in list(synced.keys()):
        if stale not in active_suffixes:
            del synced[stale]

    if synced or had_saved:
        _save_synced_alphas(node, synced)

    return socket_changed


@persistent
def _on_color_mask_state_reset(_dummy=None) -> None:
    """Clear Color Mask JSON parse cache & tracked tree index across file loads and undo/redo transitions."""
    global _TRACKED_TREES_VALID
    _SYNC_JSON_CACHE.clear()
    _TRACKED_TREES.clear()
    _TRACKED_GROUP_PTRS.clear()
    _TRACKED_TREES_VALID = False


def _invalidate_color_mask_tree_index() -> None:
    global _TRACKED_TREES_VALID
    _TRACKED_TREES_VALID = False


def _rebuild_tracked_color_mask_trees(mask_groups: list[bpy.types.NodeTree]) -> list[bpy.types.NodeTree]:
    global _TRACKED_TREES_VALID
    user_map = bpy.data.user_map(subset=mask_groups)
    trees: list[bpy.types.NodeTree] = []
    seen_tree_ptrs: set[int] = set()
    for ng in mask_groups:
        for user in user_map.get(ng, ()):
            candidate_tree = None
            if isinstance(user, bpy.types.Material):
                candidate_tree = user.node_tree
            elif isinstance(user, bpy.types.NodeTree) and user.type == "SHADER":
                candidate_tree = user
            if candidate_tree is not None:
                ptr = candidate_tree.as_pointer()
                if ptr not in seen_tree_ptrs:
                    seen_tree_ptrs.add(ptr)
                    trees.append(candidate_tree)
    _TRACKED_TREES[:] = trees
    _TRACKED_GROUP_PTRS.clear()
    _TRACKED_GROUP_PTRS.update(ng.as_pointer() for ng in mask_groups)
    _TRACKED_TREES_VALID = True
    return trees


@persistent
def sync_color_mask_alphas(_scene=None, depsgraph=None) -> None:
    """Keep Color {i} picker Alpha and Alpha {i} sockets synchronized across shader trees."""
    global _SYNCING_COLOR_MASKS, _TRACKED_TREES_VALID
    if _SYNCING_COLOR_MASKS:
        return
    if depsgraph is not None:
        # Early-exit in O(1) on transform/viewport/mesh updates unrelated to shader trees.
        if not (depsgraph.id_type_updated("MATERIAL") or depsgraph.id_type_updated("NODETREE")):
            return

    mask_groups = [ng for ng in bpy.data.node_groups if ng.get("bp_is_color_mask") is True]
    if not mask_groups:
        _TRACKED_TREES.clear()
        _TRACKED_GROUP_PTRS.clear()
        _TRACKED_TREES_VALID = True
        return

    cur_group_ptrs = {ng.as_pointer() for ng in mask_groups}
    _SYNCING_COLOR_MASKS = True
    try:
        for ng in mask_groups:
            _sync_color_mask_interface(ng)

        trees_to_sync: list[bpy.types.NodeTree] = []
        if depsgraph is not None and _TRACKED_TREES_VALID and cur_group_ptrs == _TRACKED_GROUP_PTRS:
            # Restrict sync strictly to updated Material / ShaderNodeTree IDs (no full-DB user_map scan).
            seen_ptrs: set[int] = set()
            for upd in depsgraph.updates:
                uid = getattr(upd, "id", None)
                orig = getattr(uid, "original", uid)
                cand = None
                if isinstance(orig, bpy.types.Material):
                    cand = orig.node_tree
                elif isinstance(orig, bpy.types.NodeTree) and orig.type == "SHADER":
                    cand = orig
                if cand is not None:
                    cptr = cand.as_pointer()
                    if cptr not in seen_ptrs:
                        seen_ptrs.add(cptr)
                        trees_to_sync.append(cand)
                        if not any(t == cand for t in _TRACKED_TREES if _is_valid_tree(t)):
                            _TRACKED_TREES.append(cand)
        elif _scene is not None and depsgraph is None and _TRACKED_TREES_VALID and cur_group_ptrs == _TRACKED_GROUP_PTRS:
            # frame_change_post: reuse tracked consumer trees without scanning bpy.data.user_map.
            live_trees: list[bpy.types.NodeTree] = []
            for t in _TRACKED_TREES:
                if _is_valid_tree(t):
                    live_trees.append(t)
            _TRACKED_TREES[:] = live_trees
            trees_to_sync = live_trees
        else:
            trees_to_sync = _rebuild_tracked_color_mask_trees(mask_groups)

        for tree in trees_to_sync:
            tree_changed = False
            for node in tree.nodes:
                if _is_bp_color_mask_node(node) and sync_color_mask_node(node):
                    tree_changed = True
            if tree_changed:
                tree.update_tag()
    finally:
        _SYNCING_COLOR_MASKS = False


def _is_valid_tree(tree: bpy.types.NodeTree) -> bool:
    try:
        _ = tree.name
        return True
    except ReferenceError:
        return False


def register_color_mask_handlers() -> None:
    """Register persistent handlers for Color Mask Reader Color/Alpha synchronization."""
    for reset_h_name in ("load_pre", "load_post", "undo_post", "redo_post"):
        h_list = getattr(bpy.app.handlers, reset_h_name, None)
        if h_list is not None and _on_color_mask_state_reset not in h_list:
            h_list.append(_on_color_mask_state_reset)
    for h_name in _COLOR_MASK_HANDLER_NAMES:
        h_list = getattr(bpy.app.handlers, h_name, None)
        if h_list is not None and sync_color_mask_alphas not in h_list:
            h_list.append(sync_color_mask_alphas)


def unregister_color_mask_handlers() -> None:
    """Unregister Color Mask Reader synchronization handlers cleanly."""
    global _TRACKED_TREES_VALID
    _SYNC_JSON_CACHE.clear()
    _TRACKED_TREES.clear()
    _TRACKED_GROUP_PTRS.clear()
    _TRACKED_TREES_VALID = False
    for reset_h_name in ("load_pre", "load_post", "undo_post", "redo_post"):
        h_list = getattr(bpy.app.handlers, reset_h_name, None)
        if h_list is None:
            continue
        while _on_color_mask_state_reset in h_list:
            h_list.remove(_on_color_mask_state_reset)
    for h_name in (*_COLOR_MASK_HANDLER_NAMES, "depsgraph_update_pre"):
        h_list = getattr(bpy.app.handlers, h_name, None)
        if h_list is None:
            continue
        while sync_color_mask_alphas in h_list:
            h_list.remove(sync_color_mask_alphas)


def build_or_update_color_mask(context: bpy.types.Context, update_existing: bool = False) -> bool:
    """Create or update a ShaderNodeGroup outputting per-color masks from active color_attributes."""
    obj = getattr(context, "active_object", None)
    if obj is None or obj.type != "MESH":
        return False

    objs = list(context.selected_objects) or [obj]
    unique_colors, attr_name = extract_unique_colors(objs, active_obj=obj)
    if not unique_colors or not attr_name:
        popup_message(
            ["No Color Attribute found.", "Add a Color Attribute in Vertex Paint or Data properties."],
            title="Color Mask",
            icon="INFO",
        )
        return False

    mat = get_active_material(context)
    if mat is None:
        return False
    tree = get_edit_node_tree(context) or ensure_material_node_tree(mat)
    if tree is None:
        return False

    if update_existing:
        active = tree.nodes.active
        selected = [n for n in tree.nodes if n.select]
        target_node = None

        if _is_bp_color_mask_node(active) and (active.select or not selected):
            target_node = active
        elif active is not None and active.select:
            popup_message(
                [
                    "Active node is not a 3D Blend Painter Color Mask Reader.",
                    "Select the Color Mask Reader node to update.",
                ],
                title="Color Mask",
                icon="ERROR",
            )
            return False
        else:
            selected_readers = [n for n in selected if _is_bp_color_mask_node(n)]
            if len(selected_readers) == 1 and len(selected) == 1:
                target_node = selected_readers[0]
            elif selected:
                popup_message(
                    ["Select a single 3D Blend Painter Color Mask Reader node to update."],
                    title="Color Mask",
                    icon="ERROR",
                )
                return False
            else:
                all_readers = [n for n in tree.nodes if _is_bp_color_mask_node(n)]
                attr_matches = [n for n in all_readers if _get_color_mask_attr_name(n.node_tree) == attr_name]
                if len(attr_matches) == 1:
                    target_node = attr_matches[0]
                elif len(all_readers) == 1:
                    target_node = all_readers[0]
                else:
                    popup_message(
                        [
                            "Cannot determine which Color Mask Reader to update.",
                            "Select the target Color Mask Reader node first.",
                        ],
                        title="Color Mask",
                        icon="ERROR",
                    )
                    return False

        ng = target_node.node_tree
        iface_items = list(ng.interface.items_tree)
        alpha_items = {
            item.name: item
            for item in iface_items
            if item.item_type == "SOCKET" and item.in_out == "INPUT" and item.name.startswith("Alpha ")
        }
        existing_suffixes: list[str] = []
        existing_colors: list[tuple[float, float, float, float]] = []
        missing_alpha_items = False
        for item in iface_items:
            if item.item_type == "SOCKET" and item.in_out == "INPUT" and item.name.startswith("Color "):
                suffix = item.name[6:]
                existing_suffixes.append(suffix)
                a_item = alpha_items.get(f"Alpha {suffix}")
                if a_item is None:
                    missing_alpha_items = True
                    a_val = float(item.default_value[3])
                else:
                    a_val = float(a_item.default_value)
                c_rgba = (item.default_value[0], item.default_value[1], item.default_value[2], a_val)
                existing_colors.append(_norm_rgba(c_rgba))

        existing_keys = {_quantize_rgba(c) for c in existing_colors}
        new_colors: list[tuple[float, float, float, float]] = []
        for c in unique_colors:
            qk = _quantize_rgba(c)
            if qk not in existing_keys:
                existing_keys.add(qk)
                new_colors.append(_norm_rgba(c))

        anchors_pre = _get_v3_color_mask_anchors(ng, expected_suffixes=existing_suffixes)
        if (
            anchors_pre is not None
            and not new_colors
            and not missing_alpha_items
            and _get_color_mask_attr_name(ng) == attr_name
        ):
            sync_color_mask_node(target_node)
            target_node.label = f"Color Mask ({attr_name})"
            register_color_mask_handlers()
            return True

        if ng.users > 1 or ng.library is not None:
            ng = ng.copy()
            target_node.node_tree = ng
            iface_items = list(ng.interface.items_tree)
            alpha_items = {
                item.name: item
                for item in iface_items
                if item.item_type == "SOCKET" and item.in_out == "INPUT" and item.name.startswith("Alpha ")
            }

        sync_color_mask_node(target_node)
        ng["bp_is_color_mask"] = True
        ng["bp_color_attr_name"] = attr_name
        target_node.label = f"Color Mask ({attr_name})"

        existing_colors.clear()
        for item in iface_items:
            if item.item_type == "SOCKET" and item.in_out == "INPUT" and item.name.startswith("Color "):
                suffix = item.name[6:]
                alpha_name = f"Alpha {suffix}"
                a_item = alpha_items.get(alpha_name)
                if a_item is not None:
                    a_val = float(a_item.default_value)
                    if abs(float(item.default_value[3]) - a_val) > _ALPHA_EPS:
                        _set_color_rgba_alpha(item, a_val)
                else:
                    a_val = float(item.default_value[3])
                    a_sock = _add_socket(ng, alpha_name, "INPUT", "NodeSocketFloat", default=a_val, min_val=0.0, max_val=1.0)
                    col_pos = list(ng.interface.items_tree).index(item)
                    ng.interface.move(a_sock, col_pos + 1)
                    inst_c = target_node.inputs.get(item.name)
                    inst_a = target_node.inputs.get(alpha_name)
                    if inst_c is not None and inst_a is not None:
                        inst_a.default_value = float(inst_c.default_value[3])
                c_rgba = (item.default_value[0], item.default_value[1], item.default_value[2], a_val)
                existing_colors.append(_norm_rgba(c_rgba))

        used_suffixes = set(existing_suffixes)
        appended_suffixes: list[str] = []
        appended_slots: list[tuple[str, tuple[float, float, float, float]]] = []
        next_idx = len(existing_colors)
        for nc in new_colors:
            while str(next_idx) in used_suffixes:
                next_idx += 1
            suffix = str(next_idx)
            used_suffixes.add(suffix)
            appended_suffixes.append(suffix)
            appended_slots.append((suffix, nc))
            next_idx += 1
            _add_socket(ng, f"Color {suffix}", "INPUT", "NodeSocketColor", default=(nc[0], nc[1], nc[2], float(nc[3])))
            _add_socket(ng, f"Alpha {suffix}", "INPUT", "NodeSocketFloat", default=float(nc[3]), min_val=0.0, max_val=1.0)
            _add_socket(ng, f"Value {suffix}", "INPUT", "NodeSocketFloat", default=1.0)
            _add_socket(ng, f"Mask {suffix}", "OUTPUT", "NodeSocketFloat")

        if new_colors or missing_alpha_items:
            for item in ng.interface.items_tree:
                if item.item_type == "SOCKET" and item.name == "Values per color":
                    ng.interface.move(item, len(ng.interface.items_tree) - 1)
                    break

        for suffix, nc in appended_slots:
            c_sock = target_node.inputs.get(f"Color {suffix}")
            a_sock = target_node.inputs.get(f"Alpha {suffix}")
            v_sock = target_node.inputs.get(f"Value {suffix}")
            if c_sock is not None:
                c_sock.default_value = (nc[0], nc[1], nc[2], float(nc[3]))
            if a_sock is not None:
                a_sock.default_value = float(nc[3])
            if v_sock is not None:
                v_sock.default_value = 1.0

        anchors = _get_v3_color_mask_anchors(ng, expected_suffixes=existing_suffixes)
        if anchors is not None:
            anchors["attr_node"].attribute_name = attr_name
            if appended_suffixes:
                tail_mix = anchors["tail_mix"]
                node_y = min((float(n.location.y) for n in ng.nodes), default=0.0) - 270.0
                for suffix in appended_suffixes:
                    created = _append_color_slot(
                        ng.nodes,
                        ng.links,
                        anchors["input_node"],
                        anchors["output_node"],
                        anchors["attr_rgb_q"],
                        anchors["attr_alpha_q"],
                        suffix,
                        node_y,
                        tail_mix,
                    )
                    if created is not None:
                        tail_mix = created
                        node_y -= 270.0
                ng["bp_cm_tail_mix"] = tail_mix.name
        else:
            ng[_VER_PROP_KEY] = _CURRENT_VER
            ng.links.clear()
            ng.nodes.clear()
            all_suffixes = existing_suffixes + appended_suffixes
            _populate_color_mask_tree(ng, attr_name, all_suffixes)

        node_synced: dict[str, float] = {}
        for item in ng.interface.items_tree:
            if item.item_type != "SOCKET" or item.in_out != "INPUT" or not item.name.startswith("Color "):
                continue
            suffix = item.name[6:]
            c_sock = target_node.inputs.get(item.name)
            a_sock = target_node.inputs.get(f"Alpha {suffix}")
            if c_sock is not None and a_sock is not None:
                live_a = float(a_sock.default_value)
                _set_color_rgba_alpha(c_sock, live_a)
                node_synced[suffix] = live_a
        _save_synced_alphas(ng, _get_interface_alpha_defaults(ng), _IFACE_SYNC_PROP_KEY)
        _save_synced_alphas(target_node, node_synced)
        _invalidate_color_mask_tree_index()
        register_color_mask_handlers()
        return True

    ng = bpy.data.node_groups.new(name="Value by vertex color", type="ShaderNodeTree")
    ng["bp_is_color_mask"] = True
    ng["bp_color_attr_name"] = attr_name
    ng[_VER_PROP_KEY] = _CURRENT_VER
    init_alphas: dict[str, float] = {}
    init_suffixes: list[str] = []
    for i, c in enumerate(unique_colors):
        a_val = float(c[3])
        _add_socket(ng, f"Color {i}", "INPUT", "NodeSocketColor", default=(c[0], c[1], c[2], a_val))
        _add_socket(ng, f"Alpha {i}", "INPUT", "NodeSocketFloat", default=a_val, min_val=0.0, max_val=1.0)
        _add_socket(ng, f"Value {i}", "INPUT", "NodeSocketFloat", default=1.0)
        _add_socket(ng, f"Mask {i}", "OUTPUT", "NodeSocketFloat")
        init_alphas[str(i)] = a_val
        init_suffixes.append(str(i))
    _add_socket(ng, "Values per color", "OUTPUT", "NodeSocketFloat")
    _save_synced_alphas(ng, init_alphas, _IFACE_SYNC_PROP_KEY)

    _populate_color_mask_tree(ng, attr_name, init_suffixes)

    deselect_nodes(tree.nodes)
    gnode = tree.nodes.new("ShaderNodeGroup")
    gnode.node_tree = ng
    _save_synced_alphas(gnode, init_alphas)
    gnode.label = f"Color Mask ({attr_name})"
    gnode.location = get_node_editor_center(context, gnode)
    gnode.select = True
    tree.nodes.active = gnode
    _invalidate_color_mask_tree_index()
    register_color_mask_handlers()
    return True
