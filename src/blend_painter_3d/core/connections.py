"""Name-based ShaderNode connections & smart auto-wiring for Blender 5.3+."""

from __future__ import annotations

from collections import deque

import bpy

from ..constants import BSDF_SOCKET_MAP
from .context_utils import is_decal_node, link_sockets


def _is_layer_like(node: bpy.types.Node | None) -> bool:
    if node is None or node.type != "GROUP" or node.node_tree is None:
        return False
    nt = node.node_tree
    return bool(nt.get("bp_is_layer") or nt.get("bp_is_mix_layers"))


def _is_mix_node(node: bpy.types.Node | None) -> bool:
    if node is None or node.type != "GROUP" or node.node_tree is None:
        return False
    nt = node.node_tree
    return bool(nt.get("bp_is_mix_layers"))


def _is_dynamic_mixer(node: bpy.types.Node | None) -> bool:
    if node is None or node.type != "GROUP" or node.node_tree is None:
        return False
    nt = node.node_tree
    return bool(nt.get("bp_is_dynamic_mixer") or nt.name.startswith("BP Dynamic Mixer"))


def connect_to_bsdf(
    node_tree: bpy.types.NodeTree,
    source_node: bpy.types.Node,
    bsdf_node: bpy.types.Node,
    *,
    _skip_cycle_check: bool = False,
) -> int:
    """Connect matching PBR outputs from source_node to Principled BSDF strictly by socket name."""
    if source_node == bsdf_node or (not _skip_cycle_check and _is_upstream_of(bsdf_node, source_node)):
        return 0
    count = 0
    for out_name, bsdf_in_name in BSDF_SOCKET_MAP.items():
        if out_name in source_node.outputs and bsdf_in_name in bsdf_node.inputs:
            if link_sockets(node_tree, source_node, out_name, bsdf_node, bsdf_in_name) is not None:
                count += 1
    return count


def find_free_mix_slot(
    mix_node: bpy.types.Node,
    source_node: bpy.types.Node | None = None,
) -> int | None:
    """Return 1 or 2 for the first Mix Layers slot without any conflicting linked channel."""
    source_channels = {out_sock.name for out_sock in source_node.outputs} if source_node is not None else None
    for slot in (1, 2):
        suffix = f" {slot}"
        slot_inputs = [
            inp
            for inp in mix_node.inputs
            if inp.name.endswith(suffix)
            and (source_channels is None or inp.name[: -len(suffix)] in source_channels)
        ]
        if slot_inputs and not any(inp.is_linked for inp in slot_inputs):
            return slot
    return None


def connect_layer_to_mix(
    node_tree: bpy.types.NodeTree,
    source_node: bpy.types.Node,
    mix_node: bpy.types.Node,
    slot: int | None = None,
    overwrite: bool = False,
    *,
    _skip_cycle_check: bool = False,
) -> int:
    """Connect matching Layer/Mix outputs into slot 1 or 2 of a Mix Layers node by name."""
    if source_node == mix_node or (not _skip_cycle_check and _is_upstream_of(mix_node, source_node)):
        return 0
    if slot is None:
        slot = find_free_mix_slot(mix_node, source_node=source_node)
        if slot is None and overwrite:
            slot = 1
    if slot not in {1, 2}:
        return 0

    suffix = f" {slot}"
    count = 0
    for out_sock in source_node.outputs:
        target_name = f"{out_sock.name}{suffix}"
        if target_name in mix_node.inputs:
            if link_sockets(node_tree, source_node, out_sock.name, mix_node, target_name) is not None:
                count += 1
    return count


def _get_mix_target(node: bpy.types.Node) -> tuple[bpy.types.Node | None, int | None]:
    color_out = node.outputs.get("Color")
    if color_out is None or not color_out.is_linked:
        return (None, None)
    for lk in color_out.links:
        if _is_mix_node(lk.to_node):
            slot = 1 if lk.to_socket.name.endswith(" 1") else 2 if lk.to_socket.name.endswith(" 2") else None
            return (lk.to_node, slot)
    return (None, None)


def _build_forward_adj(node_tree: bpy.types.NodeTree) -> dict[int, list[int]]:
    """Build directed from_node -> [to_node, ...] adjacency list in a single O(E) pass."""
    adj: dict[int, list[int]] = {}
    for lk in node_tree.links:
        fn = lk.from_node
        tn = lk.to_node
        if fn is not None and tn is not None:
            adj.setdefault(fn.as_pointer(), []).append(tn.as_pointer())
    return adj


def _reachable_downstream(start_node: bpy.types.Node, fwd_adj: dict[int, list[int]]) -> set[int]:
    """Return set of node pointers reachable forward from `start_node` (including itself)."""
    sptr = start_node.as_pointer()
    visited: set[int] = {sptr}
    q = deque([sptr])
    while q:
        cur = q.popleft()
        for nxt in fwd_adj.get(cur, ()):
            if nxt not in visited:
                visited.add(nxt)
                q.append(nxt)
    return visited


def _is_upstream_of(candidate_upstream: bpy.types.Node, target_node: bpy.types.Node) -> bool:
    """Return True if candidate_upstream feeds directly or transitively into target_node."""
    if candidate_upstream == target_node:
        return True
    visited: set[bpy.types.Node] = set()
    stack = [target_node]
    while stack:
        cur = stack.pop()
        if cur in visited:
            continue
        visited.add(cur)
        for inp in cur.inputs:
            if not inp.is_linked:
                continue
            for lk in inp.links:
                fn = lk.from_node
                if fn is None:
                    continue
                if fn == candidate_upstream:
                    return True
                if fn not in visited:
                    stack.append(fn)
    return False


def _copy_socket_default(sock: bpy.types.NodeSocket):
    if not hasattr(sock, "default_value"):
        return None
    val = sock.default_value
    if hasattr(val, "__len__") and not isinstance(val, str):
        return tuple(val)
    return val


def _apply_socket_default(sock: bpy.types.NodeSocket, val) -> None:
    if val is None or not hasattr(sock, "default_value"):
        return
    try:
        sock.default_value = val
    except (AttributeError, TypeError, ValueError):
        pass


def swap_layers(node_tree: bpy.types.NodeTree, node_a: bpy.types.Node, node_b: bpy.types.Node) -> bool:
    """Swap downstream Mix Layers slots while guarding cycles and preserving links, mute states, & defaults."""
    if node_a == node_b:
        return False
    mix_a, slot_a = _get_mix_target(node_a)
    mix_b, slot_b = _get_mix_target(node_b)
    if mix_a is None or mix_b is None or slot_a is None or slot_b is None:
        return False
    if node_a == mix_b or node_b == mix_a:
        return False

    fwd_adj = _build_forward_adj(node_tree)
    down_a = _reachable_downstream(mix_a, fwd_adj)
    down_b = down_a if mix_a == mix_b else _reachable_downstream(mix_b, fwd_adj)
    if node_a.as_pointer() in down_b or node_b.as_pointer() in down_a:
        return False

    suffix_a = f" {slot_a}"
    suffix_b = f" {slot_b}"
    ch_names: list[str] = []
    seen_ch: set[str] = set()
    for inp in mix_a.inputs:
        if inp.name.endswith(suffix_a):
            ch = inp.name[: -len(suffix_a)]
            if ch not in seen_ch and f"{ch}{suffix_b}" in mix_b.inputs:
                seen_ch.add(ch)
                ch_names.append(ch)

    if not ch_names:
        return False

    snapshots_a: dict[str, tuple[list[tuple[bpy.types.NodeLink, bpy.types.NodeSocket, bool]], object]] = {}
    snapshots_b: dict[str, tuple[list[tuple[bpy.types.NodeLink, bpy.types.NodeSocket, bool]], object]] = {}
    for ch in ch_names:
        inp_a = mix_a.inputs[f"{ch}{suffix_a}"]
        inp_b = mix_b.inputs[f"{ch}{suffix_b}"]
        lks_a = (
            [(lk, lk.from_socket, bool(lk.is_muted)) for lk in inp_a.links if lk.from_socket is not None]
            if inp_a.is_linked
            else []
        )
        lks_b = (
            [(lk, lk.from_socket, bool(lk.is_muted)) for lk in inp_b.links if lk.from_socket is not None]
            if inp_b.is_linked
            else []
        )
        for _lk, from_sock, _m in lks_a:
            if from_sock.node is not None and from_sock.node.as_pointer() in down_b:
                return False
        for _lk, from_sock, _m in lks_b:
            if from_sock.node is not None and from_sock.node.as_pointer() in down_a:
                return False
        snapshots_a[ch] = (lks_a, _copy_socket_default(inp_a))
        snapshots_b[ch] = (lks_b, _copy_socket_default(inp_b))

    to_remove = [
        lk
        for ch in ch_names
        for lk, _fs, _m in (snapshots_a[ch][0] + snapshots_b[ch][0])
    ]
    for lk in set(to_remove):
        node_tree.links.remove(lk)

    for ch in ch_names:
        inp_a = mix_a.inputs[f"{ch}{suffix_a}"]
        inp_b = mix_b.inputs[f"{ch}{suffix_b}"]
        lks_a, def_a = snapshots_a[ch]
        lks_b, def_b = snapshots_b[ch]
        _apply_socket_default(inp_a, def_b)
        _apply_socket_default(inp_b, def_a)
        for _lk, from_sock, was_muted in lks_a:
            new_lk = node_tree.links.new(from_sock, inp_b)
            if was_muted:
                new_lk.is_muted = True
        for _lk, from_sock, was_muted in lks_b:
            new_lk = node_tree.links.new(from_sock, inp_a)
            if was_muted:
                new_lk.is_muted = True
    return True


def _free_decal_slots(node):
    channel = node.node_tree.get("bp_mixer_channel", "Color")
    slot_count = int(node.node_tree.get("bp_slot_count", 4))
    return [
        slot for slot in range(1, slot_count + 1)
        if not node.inputs[f"{channel} {slot}"].is_linked and not node.inputs[f"Mask {slot}"].is_linked
    ]


def connect_decal_to_mixer(
    node_tree: bpy.types.NodeTree,
    decal_node: bpy.types.Node,
    mixer_node: bpy.types.Node,
    *,
    _skip_cycle_check: bool = False,
) -> bool:
    """Wire paired decal channels into the next unoccupied mixer slot."""
    from .node_builders import resize_dynamic_mixer

    if not _is_dynamic_mixer(mixer_node) or decal_node == mixer_node:
        return False
    if not _skip_cycle_check and _is_upstream_of(mixer_node, decal_node):
        return False
    channel = mixer_node.node_tree.get("bp_mixer_channel", "Color")
    source = decal_node.outputs.get(channel)
    if source is None and channel == "Normal":
        source = decal_node.outputs.get("Bump Normal")
    mask = decal_node.outputs.get("Mask")
    if source is None or mask is None:
        return False
    slots = _free_decal_slots(mixer_node)
    if not slots and resize_dynamic_mixer(mixer_node, 2):
        slots = _free_decal_slots(mixer_node)
    if not slots:
        return False
    slot = slots[0]
    node_tree.links.new(source, mixer_node.inputs[f"{channel} {slot}"])
    node_tree.links.new(mask, mixer_node.inputs[f"Mask {slot}"])
    return True


def wire_decal_after_add(tree, decal, target):
    """Insert a decal into the selected mixer or layer and return the receiving node."""
    if _is_dynamic_mixer(target):
        if connect_decal_to_mixer(tree, decal, target):
            slot = next(int(link.to_socket.name.rsplit(" ", 1)[1]) for link in decal.outputs["Mask"].links
                        if link.to_node == target)
            decal.location = (target.location.x - max(decal.width + 80, 280), target.location.y - (slot - 1) * 235)
            return target
        return None
    if not _is_layer_like(target) or decal.node_tree.get("bp_decal_mode") != "PBR":
        return None
    from .node_builders import upgrade_layer_to_2_layers

    channels = {"Color": "Color_Tex", "Metallic": "Metallic_Tex", "Roughness": "Roughness_Tex",
                "Normal": "Normal_Tex", "Height": "Height_Tex"}
    channels = {name for name, tex in channels.items()
                if (image_node := decal.node_tree.nodes.get(tex)) is not None and image_node.image is not None}
    if not channels:
        return None
    mix = target
    decal_slot = None
    if (_is_mix_node(mix) and not mix.inputs["Mask"].is_linked
            and ("Height" not in channels or "Height 2" in mix.inputs)):
        for candidate in (2, 1):
            if not any(pin.is_linked for pin in mix.inputs if pin.name.endswith(f" {candidate}")):
                decal_slot = candidate
                break
    if decal_slot is None:
        result = upgrade_layer_to_2_layers(tree, target, full="Height" in channels)
        if result is None:
            return None
        mix, placeholder = result
        decal_slot = 2
        decal.location = placeholder.location
        tree.nodes.remove(placeholder)
    else:
        decal.location = (mix.location.x - max(decal.width + 80, 280),
                          mix.location.y - (decal_slot - 1) * 240)
    suffix = f" {decal_slot}"
    for socket in mix.inputs:
        if not socket.name.endswith(suffix):
            continue
        name = socket.name[:-len(suffix)]
        if name in channels:
            tree.links.new(decal.outputs[name], socket)
            continue
        base = mix.inputs.get(f"{name} {3 - decal_slot}")
        if base is not None:
            if base.is_linked:
                link = base.links[0]
                tree.links.new(link.from_socket, socket).is_muted = link.is_muted
            elif hasattr(base, "default_value"):
                socket.default_value = base.default_value
    mask = decal.outputs["Mask"]
    if decal_slot == 1:
        invert = tree.nodes.new("ShaderNodeMath")
        invert.operation = "SUBTRACT"
        invert.inputs[0].default_value = 1.0
        invert.label = "Invert Decal Mask"
        invert.location = (mix.location.x - 200, decal.location.y - 180)
        tree.links.new(mask, invert.inputs[1])
        mask = invert.outputs[0]
    tree.links.new(mask, mix.inputs["Mask"])
    return mix


def _rewire_supplied_links_through_mix(
    node_tree: bpy.types.NodeTree,
    previous: bpy.types.Node,
    created: bpy.types.Node,
    targets_filter,
) -> int:
    """Move only the existing downstream links from `previous` matched by `targets_filter` to `created`."""
    moved_links: list[tuple[bpy.types.NodeLink, str, bpy.types.NodeSocket, bool]] = []
    for out_sock in previous.outputs:
        if out_sock.name not in created.outputs:
            continue
        for lk in list(out_sock.links):
            if lk.to_node is not None and targets_filter(lk.to_node, lk.to_socket):
                moved_links.append((lk, out_sock.name, lk.to_socket, bool(lk.is_muted)))

    for lk, _out_name, _to_sock, _was_muted in moved_links:
        node_tree.links.remove(lk)
    for _lk, out_name, to_sock, was_muted in moved_links:
        new_lk = node_tree.links.new(created.outputs[out_name], to_sock)
        if was_muted:
            new_lk.is_muted = True
    return len(moved_links)


def auto_wire_after_add(
    node_tree: bpy.types.NodeTree,
    created: bpy.types.Node,
    previous: bpy.types.Node | None,
    _selected: list[bpy.types.Node],
) -> None:
    """Automatically wire newly inserted nodes into the selected target when unambiguous."""
    if previous is None:
        return

    if _is_mix_node(created):
        if previous.type == "BSDF_PRINCIPLED":
            existing_mix = None
            bc = previous.inputs.get("Base Color")
            if bc and bc.is_linked and _is_mix_node(bc.links[0].from_node) and bc.links[0].from_node != created:
                existing_mix = bc.links[0].from_node
            if existing_mix is not None:
                connect_layer_to_mix(node_tree, existing_mix, created, slot=1)
                moved = _rewire_supplied_links_through_mix(
                    node_tree, existing_mix, created, lambda tn, _ts: tn == previous
                )
                if moved == 0:
                    connect_to_bsdf(node_tree, created, previous)
            else:
                connect_to_bsdf(node_tree, created, previous)
        elif _is_mix_node(previous):
            if find_free_mix_slot(previous, source_node=created) is not None:
                connect_layer_to_mix(node_tree, created, previous)
            else:
                downstream, slot = _get_mix_target(previous)
                if downstream is not None and slot is not None:
                    _rewire_supplied_links_through_mix(
                        node_tree,
                        previous,
                        created,
                        lambda tn, ts: tn == downstream and ts.name.endswith(f" {slot}"),
                    )
                else:
                    _rewire_supplied_links_through_mix(
                        node_tree,
                        previous,
                        created,
                        lambda tn, _ts: tn.type == "BSDF_PRINCIPLED",
                    )
                connect_layer_to_mix(node_tree, previous, created, slot=1)
        elif _is_layer_like(previous):
            downstream, slot = _get_mix_target(previous)
            if downstream is not None and slot is not None:
                _rewire_supplied_links_through_mix(
                    node_tree,
                    previous,
                    created,
                    lambda tn, ts: tn == downstream and ts.name.endswith(f" {slot}"),
                )
            else:
                _rewire_supplied_links_through_mix(
                    node_tree,
                    previous,
                    created,
                    lambda tn, _ts: tn.type == "BSDF_PRINCIPLED",
                )
            connect_layer_to_mix(node_tree, previous, created, slot=1)
        return

    if _is_layer_like(created):
        if _is_mix_node(previous):
            connect_layer_to_mix(node_tree, created, previous)
        elif previous.type == "BSDF_PRINCIPLED":
            connect_to_bsdf(node_tree, created, previous)
        return

    if created.type == "GROUP" and created.node_tree and created.node_tree.get("bp_is_height_stack"):
        if ("BP Layer" in (previous.node_tree.name if previous.type == "GROUP" and previous.node_tree else "")) or previous.type == "BSDF_PRINCIPLED":
            link_sockets(node_tree, created, "Normal", previous, "Normal")
        return

    # Mask -> Mask input
    mask_out = created.outputs.get("Mask") or created.outputs.get("Result") or created.outputs.get("Fac")
    if mask_out is not None and "Mask" in previous.inputs and not previous.inputs["Mask"].is_linked:
        node_tree.links.new(mask_out, previous.inputs["Mask"])


def smart_auto_connect(
    node_tree: bpy.types.NodeTree,
    selected: list[bpy.types.Node],
    active: bpy.types.Node | None,
) -> bool:
    """Connect selected source node(s) to target Mix Layers / Dynamic Mixer / BSDF safely."""
    if len(selected) < 2:
        return False

    target = active if active in selected else selected[-1]
    sources = [n for n in selected if n != target]
    sources.sort(key=lambda n: n.location.y, reverse=True)

    fwd_adj = _build_forward_adj(node_tree)
    down_target = _reachable_downstream(target, fwd_adj)
    valid_sources = [src for src in sources if src.as_pointer() not in down_target]
    if not valid_sources:
        return False

    is_dyn = _is_dynamic_mixer(target)
    if is_dyn:
        decal_count = sum(1 for src in valid_sources if is_decal_node(src))
        if decal_count > 0:
            deficit = decal_count - len(_free_decal_slots(target))
            if deficit > 0:
                from .node_builders import resize_dynamic_mixer

                resize_dynamic_mixer(target, ((deficit + 1) // 2) * 2)

    is_mix = _is_mix_node(target)
    is_bsdf = target.type == "BSDF_PRINCIPLED"
    connected_any = False
    for src in valid_sources:
        if is_dyn and is_decal_node(src):
            if connect_decal_to_mixer(node_tree, src, target, _skip_cycle_check=True):
                connected_any = True
        elif is_mix and _is_layer_like(src):
            if connect_layer_to_mix(node_tree, src, target, _skip_cycle_check=True) > 0:
                connected_any = True
        elif is_bsdf and _is_layer_like(src):
            if connect_to_bsdf(node_tree, src, target, _skip_cycle_check=True) > 0:
                connected_any = True
        else:
            mask_out = src.outputs.get("Mask") or src.outputs.get("Result") or src.outputs.get("Fac")
            if "Mask" in target.inputs and not target.inputs["Mask"].is_linked and mask_out is not None:
                node_tree.links.new(mask_out, target.inputs["Mask"])
                connected_any = True
            elif "Normal" in target.inputs and "Normal" in src.outputs and not target.inputs["Normal"].is_linked:
                link_sockets(node_tree, src, "Normal", target, "Normal")
                connected_any = True
    return connected_any
