"""Temporary material views with a shared restore path for rendering and saving."""

from dataclasses import dataclass, field

import bpy
from bpy.app.handlers import persistent

from .connections import connect_to_bsdf
from .context_utils import get_active_material, get_edit_node_tree

CHANNEL_ITEMS = (
    ("MATERIAL", "Material", "Restore regular shading"),
    ("BASE_COLOR", "Base Color", "View base color"),
    ("ROUGHNESS", "Roughness", "View roughness"),
    ("METALLIC", "Metallic", "View metallic"),
    ("NORMAL_WORLD", "World Normal", "View world-space XYZ mapped into RGB"),
    ("EMISSION", "Emission", "View emitted radiance"),
    ("ALPHA", "Alpha", "View opacity"),
    ("HEIGHT", "Height", "View height / bump map"),
)
_CHANNELS = {
    "BASE_COLOR": "Color",
    "ROUGHNESS": "Roughness",
    "METALLIC": "Metallic",
    "EMISSION": "EmissionRadiance",
    "ALPHA": "Alpha",
    "HEIGHT": "Height",
}
_CLIP_CHANNELS = {"ROUGHNESS", "METALLIC", "ALPHA", "HEIGHT"}


@dataclass
class _Preview:
    mat: bpy.types.Material
    mode: str
    node: bpy.types.Node | None = None
    clip_check: bool = False
    output_index: int = 0
    output_name: str = ""
    backups: list = field(default_factory=list)
    temp_nodes: list = field(default_factory=list)
    temp_node_groups: list = field(default_factory=list)
    edit_tree: object = None
    chain_spec: tuple = ()
    temp_iface_sockets: list = field(default_factory=list)
    missing_height_warning: bool = False
    height_output: bpy.types.Node | None = None
    height_source_found: bool = False

    def add_node(self, tree, node_type, suffix):
        node = tree.nodes.new(node_type)
        node.name = f"#bp_temp_solo_{suffix}"
        node.select = False
        self.temp_nodes.append((tree, node))
        return node


_ACTIVE_PREVIEWS = {}
_RESTORE_ANCHOR = "bp_solo_restore_anchor"
_TEMP_NODE = "bp_solo_temporary"
_TEMP_IFACE_PROP = "bp_solo_temp_iface_ids"
_TEMP_IFACE_NAME = "#bp_temp_solo_out"
_SAVED_PREVIEW_SPECS = []
_EVER_USED_IN_SESSION = False


def _remove_iface_socket(tree, identifier):
    item = next((it for it in tree.interface.items_tree
                 if getattr(it, "item_type", "") == "SOCKET" and it.identifier == identifier), None)
    if item is not None:
        tree.interface.remove(item)
    ids = [i for i in tree.get(_TEMP_IFACE_PROP, ()) if i != identifier]
    if ids:
        tree[_TEMP_IFACE_PROP] = ids
    elif _TEMP_IFACE_PROP in tree:
        del tree[_TEMP_IFACE_PROP]


def _get_live_preview(mat):
    if mat is None:
        return None
    ptr = mat.as_pointer()
    preview = _ACTIVE_PREVIEWS.get(ptr)
    if preview is None:
        return None
    try:
        if preview.mat == mat:
            return preview
    except ReferenceError:
        pass
    _ACTIVE_PREVIEWS.pop(ptr, None)
    _cleanup_preview(preview)
    return None


def preview_mode(mat):
    preview = _get_live_preview(mat)
    return preview.mode if preview else ""


def preview_info(mat) -> tuple[str, str, str]:
    """Return the active preview mode, selected node label and output name."""
    preview = _get_live_preview(mat)
    if preview is None:
        return "", "", ""
    try:
        label = (preview.node.label or preview.node.name) if preview.node else ""
    except ReferenceError:
        label = ""
    return preview.mode, label, preview.output_name


def _cleanup_preview(preview):
    for tree, surface, source, muted in preview.backups:
        try:
            for link in list(surface.links):
                tree.links.remove(link)
            if source is not None:
                tree.links.new(source, surface).is_muted = muted
            if _RESTORE_ANCHOR in surface.node:
                del surface.node[_RESTORE_ANCHOR]
        except (ReferenceError, RuntimeError):
            pass
    for tree, ident in reversed(preview.temp_iface_sockets):
        try:
            _remove_iface_socket(tree, ident)
        except (ReferenceError, RuntimeError):
            pass
    # Keep any temporary NodeGroupOutput that another active solo preview still links into.
    shared_temp_gouts = set()
    for other in _ACTIVE_PREVIEWS.values():
        if other is preview:
            continue
        for o_tree, o_node in other.temp_nodes:
            try:
                if o_node.type == "GROUP_OUTPUT":
                    shared_temp_gouts.add((o_tree.as_pointer(), o_node.as_pointer()))
            except ReferenceError:
                pass
    for tree, node in reversed(preview.temp_nodes):
        try:
            if node.type == "GROUP_OUTPUT" and (tree.as_pointer(), node.as_pointer()) in shared_temp_gouts:
                continue
            if node.type == "GROUP_OUTPUT" and any(inp.is_linked for inp in node.inputs):
                continue
            if node.id_data == tree:
                tree.nodes.remove(node)
        except (ReferenceError, RuntimeError):
            pass
    for group in reversed(preview.temp_node_groups):
        try:
            if group.users == 0:
                bpy.data.node_groups.remove(group)
        except (ReferenceError, RuntimeError):
            pass


def restore_solo_preview(mat):
    ptr = mat.as_pointer()
    preview = _ACTIVE_PREVIEWS.pop(ptr, None)
    if preview is None:
        return False
    _cleanup_preview(preview)
    return True


@persistent
def restore_all_solo_previews(*_args):
    if _args and isinstance(_args[0], bpy.types.Scene) and _args[0].get("bp_builtin_thumb_scene"):
        return
    for pointer in tuple(_ACTIVE_PREVIEWS.keys()):
        preview = _ACTIVE_PREVIEWS.pop(pointer, None)
        if preview is not None:
            _cleanup_preview(preview)


@persistent
def _restore_undo_snapshot(*_args):
    # Blender can restore an earlier edit whose snapshot still contains a viewer.
    if not _ACTIVE_PREVIEWS and not _EVER_USED_IN_SESSION:
        return
    _ACTIVE_PREVIEWS.clear()
    _SAVED_PREVIEW_SPECS.clear()
    for mat in bpy.data.materials:
        tree = mat.node_tree
        if tree is None or mat.library is not None:
            continue
        for output in tree.nodes:
            if output.type != "OUTPUT_MATERIAL":
                continue
            anchor_name = output.get(_RESTORE_ANCHOR)
            if anchor_name is None:
                continue
            anchor = tree.nodes.get(anchor_name)
            surface = output.inputs["Surface"]
            for link in list(surface.links):
                tree.links.remove(link)
            if anchor is not None and anchor.inputs[0].is_linked:
                original = anchor.inputs[0].links[0]
                tree.links.new(original.from_socket, surface).is_muted = bool(anchor.get("bp_solo_muted"))
            del output[_RESTORE_ANCHOR]
        for node in list(tree.nodes):
            if node.get(_TEMP_NODE):
                tree.nodes.remove(node)
    for ng in bpy.data.node_groups:
        if ng.library is not None or ng.get(_TEMP_NODE):
            continue
        for node in list(ng.nodes):
            if node.get(_TEMP_NODE):
                ng.nodes.remove(node)
        stale = set(ng.get(_TEMP_IFACE_PROP, ()))
        for item in list(ng.interface.items_tree):
            if getattr(item, "item_type", "") == "SOCKET" and (
                    item.name == _TEMP_IFACE_NAME or item.identifier in stale):
                ng.interface.remove(item)
        if _TEMP_IFACE_PROP in ng:
            del ng[_TEMP_IFACE_PROP]
    groups = [group for group in bpy.data.node_groups if group.get(_TEMP_NODE)]
    if groups:
        bpy.data.batch_remove(ids=groups)


@persistent
def _on_load_pre(*_args):
    global _EVER_USED_IN_SESSION
    _SAVED_PREVIEW_SPECS.clear()
    restore_all_solo_previews()
    _EVER_USED_IN_SESSION = False


@persistent
def _on_load_post(*_args):
    global _EVER_USED_IN_SESSION
    # Detect if a loaded .blend somehow saved leftover solo anchors/temp nodes.
    _EVER_USED_IN_SESSION = any(
        any(n.get(_RESTORE_ANCHOR) is not None or n.get(_TEMP_NODE) for n in m.node_tree.nodes)
        for m in bpy.data.materials
        if m.node_tree is not None
    ) or any(
        ng.get(_TEMP_NODE) or _TEMP_IFACE_PROP in ng for ng in bpy.data.node_groups
    )


@persistent
def _on_save_pre(*_args):
    _SAVED_PREVIEW_SPECS.clear()
    for preview in _ACTIVE_PREVIEWS.values():
        try:
            _SAVED_PREVIEW_SPECS.append({
                "mat": preview.mat, "mode": preview.mode, "clip_check": preview.clip_check,
                "edit_tree": preview.edit_tree, "node_name": preview.node.name if preview.node else "",
                "chain_spec": preview.chain_spec, "output_index": preview.output_index,
            })
        except ReferenceError:
            pass
    restore_all_solo_previews()


@persistent
def _on_save_post(*_args):
    specs = list(_SAVED_PREVIEW_SPECS)
    _SAVED_PREVIEW_SPECS.clear()
    for spec in specs:
        try:
            mat = spec["mat"]
            edit_tree = spec["edit_tree"]
            chain = [(tree, tree.nodes.get(name)) for tree, name in spec["chain_spec"]]
            if any(group is None for _tree, group in chain):
                continue
            node = edit_tree.nodes.get(spec["node_name"]) if (edit_tree and spec["node_name"]) else None
            set_preview(bpy.context, spec["mode"], clip_check=spec["clip_check"], node=node,
                        _mat=mat, _edit_tree=edit_tree, _chain=chain, _output_index=spec["output_index"])
        except (ReferenceError, RuntimeError, KeyError):
            pass


def _handlers():
    return (
        bpy.app.handlers.render_init,
        bpy.app.handlers.render_pre,
        bpy.app.handlers.undo_pre,
        bpy.app.handlers.redo_pre,
    )


def register_viewer_handlers():
    for handlers in _handlers():
        if restore_all_solo_previews not in handlers:
            handlers.append(restore_all_solo_previews)
    for handlers in (bpy.app.handlers.undo_post, bpy.app.handlers.redo_post):
        if _restore_undo_snapshot not in handlers:
            handlers.append(_restore_undo_snapshot)
    if _on_load_pre not in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.append(_on_load_pre)
    if _on_load_post not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(_on_load_post)
    if _on_save_pre not in bpy.app.handlers.save_pre:
        bpy.app.handlers.save_pre.append(_on_save_pre)
    if _on_save_post not in bpy.app.handlers.save_post:
        bpy.app.handlers.save_post.append(_on_save_post)


def unregister_viewer_handlers():
    global _EVER_USED_IN_SESSION
    restore_all_solo_previews()
    _EVER_USED_IN_SESSION = False
    for handlers in _handlers():
        if restore_all_solo_previews in handlers:
            handlers.remove(restore_all_solo_previews)
    for handlers in (bpy.app.handlers.undo_post, bpy.app.handlers.redo_post):
        if _restore_undo_snapshot in handlers:
            handlers.remove(_restore_undo_snapshot)
    _SAVED_PREVIEW_SPECS.clear()
    if _on_load_pre in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.remove(_on_load_pre)
    if _on_load_post in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(_on_load_post)
    if _on_save_pre in bpy.app.handlers.save_pre:
        bpy.app.handlers.save_pre.remove(_on_save_pre)
    if _on_save_post in bpy.app.handlers.save_post:
        bpy.app.handlers.save_post.remove(_on_save_post)


def _outputs(tree):
    return [n for n in tree.nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output]


def _show_surface(preview, tree, surface, source):
    previous = surface.links[0] if surface.is_linked else None
    preview.backups.append((tree, surface, previous.from_socket if previous else None,
                            previous.is_muted if previous else False))
    anchor = preview.add_node(tree, "NodeReroute", "surface_backup")
    anchor.hide = True
    surface.node[_RESTORE_ANCHOR] = anchor.name
    if previous is not None:
        anchor["bp_solo_muted"] = previous.is_muted
        tree.links.new(previous.from_socket, anchor.inputs[0])
        tree.links.remove(previous)
    tree.links.new(source, surface)


def _emission(preview, tree, source):
    node = preview.add_node(tree, "ShaderNodeEmission", "emission")
    tree.links.new(source, node.inputs["Color"])
    return node.outputs[0]


def _clip_mask(preview, tree, source):
    from .node_builders import mix_sockets

    color = source
    for operation, threshold, tint in (
        ("LESS_THAN", 0.0010000002, (0.0, 0.0, 1.0, 1.0)),
        ("GREATER_THAN", 0.99899999, (1.0, 0.0, 0.0, 1.0)),
    ):
        check = preview.add_node(tree, "ShaderNodeMath", "clip")
        check.operation = operation
        check.inputs[1].default_value = threshold
        tree.links.new(source, check.inputs[0])
        mix = preview.add_node(tree, "ShaderNodeMix", "highlight")
        mix.data_type = "RGBA"
        fac, base, highlight, result = mix_sockets(mix)
        tree.links.new(check.outputs[0], fac)
        tree.links.new(color, base)
        highlight.default_value = tint
        color = result
    return color


def _uses_bsdf_preview(node):
    nt = node.node_tree if node.type == "GROUP" else None
    return nt is not None and (nt.get("bp_is_layer") or nt.get("bp_is_mix_layers")
                               or nt.get("bp_decal_mode") == "PBR")


def _visible_outputs(node):
    visible = [socket for socket in node.outputs
               if socket.enabled and not socket.hide and not socket.is_unavailable and socket.type != "CUSTOM"]
    if node.type == "GROUP" and node.node_tree and node.node_tree.get("bp_is_pattern_preset"):
        return visible
    preferred = [node.outputs.get(name) for name in ("Mask", "Color", "Fac", "Value")]
    first = [socket for socket in preferred if socket in visible]
    return first + [socket for socket in visible if socket not in first]


def _encode_normal(preview, tree, source):
    encode = preview.add_node(tree, "ShaderNodeVectorMath", "normal")
    encode.operation = "MULTIPLY_ADD"
    tree.links.new(source, encode.inputs[0])
    encode.inputs[1].default_value = (0.5, 0.5, 0.5)
    encode.inputs[2].default_value = (0.5, 0.5, 0.5)
    return encode.outputs[0]


def _solo_source(preview, tree, node):
    if _uses_bsdf_preview(node):
        shader = preview.add_node(tree, "ShaderNodeBsdfPrincipled", "bsdf")
        connect_to_bsdf(tree, node, shader)
        preview.output_name = shader.outputs[0].name
        return shader.outputs[0]
    visible = _visible_outputs(node)
    if preview.output_index >= len(visible):
        return None
    source = visible[preview.output_index]
    preview.output_name = source.name
    if source.type == "SHADER":
        return source
    if source.type == "VECTOR" and ("normal" in source.name.casefold() or source.name.casefold() == "tangent"):
        source = _encode_normal(preview, tree, source)
    elif preview.clip_check:
        source = _clip_mask(preview, tree, source)
    return _emission(preview, tree, source)


def _nested_solo_source(preview, root, edit_tree, node, context, chain=None):
    from .baker import _find_active_group_output, _resolve_nested_group_chain

    chain = list(chain) if chain is not None else _resolve_nested_group_chain(context, root, edit_tree)
    if not chain:
        return None
    preview.chain_spec = tuple((parent, group.name) for parent, group in chain)
    if any(group.node_tree is None for _parent, group in chain):
        return None
    if any(group.node_tree.library is not None for _parent, group in chain):
        return _linked_nested_solo_source(preview, root, chain, node)

    source = _solo_source(preview, edit_tree, node)
    if source is None:
        return None
    for _parent, group in reversed(chain):
        sub_nt = group.node_tree
        output = _find_active_group_output(sub_nt)
        if output is None:
            output = preview.add_node(sub_nt, "NodeGroupOutput", "gout")
            output[_TEMP_NODE] = True
        elif output.get(_TEMP_NODE):
            preview.temp_nodes.append((sub_nt, output))
        kind = "NodeSocketShader" if source.type == "SHADER" else "NodeSocketColor"
        item = sub_nt.interface.new_socket(name=_TEMP_IFACE_NAME, in_out="OUTPUT", socket_type=kind)
        preview.temp_iface_sockets.append((sub_nt, item.identifier))
        sub_nt[_TEMP_IFACE_PROP] = [*sub_nt.get(_TEMP_IFACE_PROP, ()), item.identifier]
        pin = next(i for i in output.inputs if i.identifier == item.identifier)
        sub_nt.links.new(source, pin)
        source = next(o for o in group.outputs if o.identifier == item.identifier)
    return source


def _linked_nested_solo_source(preview, root, chain, node):
    from .baker import _clone_group_for_bake

    working = root
    copies = []
    for original_tree, group in chain:
        instance = group if working == original_tree else working.nodes.get(group.name)
        if instance is None:
            return None
        working, proxy, output = _clone_group_for_bake(working, instance, preview)
        copies.append((working, proxy, output))

    selected = working.nodes.get(node.name)
    if selected is None:
        return None
    source = _solo_source(preview, working, selected)
    if source is None:
        return None
    for clone, proxy, output in reversed(copies):
        socket = clone.interface.new_socket(
            name="Solo Preview", in_out="OUTPUT", socket_type="NodeSocketShader",
        )
        pin = next(item for item in output.inputs if item.identifier == socket.identifier)
        clone.links.new(source, pin)
        source = next(item for item in proxy.outputs if item.identifier == socket.identifier)
    return source


def _channel_source(preview, tree, surface):
    from .baker import (
        _extract_channel_socket, _extract_normal_socket, _follow_reroutes,
        _resolve_displacement_height_socket,
    )

    if preview.mode == "HEIGHT":
        preview.height_output = surface.node
        preview.height_source_found = False
        source = None
        if _follow_reroutes(surface) is not None:
            source = _extract_channel_socket(tree, surface, "Height", preview)
        if not preview.height_source_found:
            source = _resolve_displacement_height_socket(tree, surface.node, preview) or source
        if source is None:
            source = preview.add_node(tree, "ShaderNodeValue", "height_default").outputs[0]
            source.default_value = 0.0
        if preview.clip_check:
            source = _clip_mask(preview, tree, source)
        return _emission(preview, tree, source)
    if not surface.is_linked:
        return None
    if preview.mode != "NORMAL_WORLD":
        source = _extract_channel_socket(tree, surface, _CHANNELS[preview.mode], preview)
        if preview.clip_check and preview.mode in _CLIP_CHANNELS:
            source = _clip_mask(preview, tree, source)
        return _emission(preview, tree, source)
    source = _extract_normal_socket(tree, surface, preview)
    if source is None:
        geometry = preview.add_node(tree, "ShaderNodeNewGeometry", "geometry")
        source = geometry.outputs["Normal"]
    return _emission(preview, tree, _encode_normal(preview, tree, source))


def refresh_clip_check(context, clip_check):
    mat = get_active_material(context)
    preview = _get_live_preview(mat)
    if preview is not None and preview.clip_check != clip_check:
        chain = [(tree, tree.nodes.get(name)) for tree, name in preview.chain_spec]
        if all(group is not None for _tree, group in chain):
            set_preview(context, preview.mode, clip_check=clip_check, node=preview.node, _mat=mat,
                        _edit_tree=preview.edit_tree, _chain=chain, _output_index=preview.output_index)


def set_preview(context, mode, *, clip_check=False, node=None, _mat=None, _edit_tree=None,
                _chain=None, _output_index=None):
    from .paint_masks import restore_paint_preview

    mat = _mat or get_active_material(context)
    if mat is None or mat.node_tree is None or mat.library is not None:
        return False
    tree = mat.node_tree
    current = _get_live_preview(mat)
    edit_tree = None
    output_index = 0 if _output_index is None else _output_index
    finish_solo = False
    if mode == "SOLO":
        edit_tree = _edit_tree or get_edit_node_tree(context, allow_linked=True)
        selected = node or (edit_tree.nodes.active if edit_tree is not None else None)
        if _edit_tree is not None:
            node = selected if selected and selected.id_data == edit_tree else None
        else:
            node = selected if selected and selected.select and selected.id_data == edit_tree else None
        same_node = node is not None and current and current.mode == "SOLO" and current.node == node
        if same_node and edit_tree != tree and _output_index is None:
            from .baker import _resolve_nested_group_chain

            if _chain is None:
                _chain = _resolve_nested_group_chain(context, tree, edit_tree)
            same_node = bool(_chain) and current.chain_spec == tuple(
                (parent, group.name) for parent, group in _chain
            )
        if same_node and _output_index is None:
            output_index = current.output_index + 1
            finish_solo = _uses_bsdf_preview(node) or output_index >= len(_visible_outputs(node))
    restored = restore_solo_preview(mat)
    if mode == "MATERIAL":
        return True
    if mode == "SOLO" and (node is None or finish_solo):
        return restored
    if not _outputs(tree):
        return False
    if mat.get("bp_paint_prev_active"):
        restore_paint_preview(mat)
    preview = _Preview(mat, mode, node, clip_check, output_index=output_index, edit_tree=edit_tree)
    active = tree.nodes.active
    global _EVER_USED_IN_SESSION
    _EVER_USED_IN_SESSION = True
    _ACTIVE_PREVIEWS[mat.as_pointer()] = preview
    try:
        source = None
        if mode == "SOLO":
            source = (_solo_source(preview, tree, node) if edit_tree == tree
                      else _nested_solo_source(preview, tree, edit_tree, node, context, _chain))
        for output in _outputs(tree):
            surface = output.inputs["Surface"]
            socket = source if mode == "SOLO" else _channel_source(preview, tree, surface)
            if socket is not None:
                _show_surface(preview, tree, surface, socket)
        if preview.backups:
            for _tree, temp_node in preview.temp_nodes:
                temp_node[_TEMP_NODE] = True
                temp_node.select = False
            for group in preview.temp_node_groups:
                group[_TEMP_NODE] = True
            return True
    except Exception:
        restore_solo_preview(mat)
        raise
    finally:
        tree.nodes.active = active
    restore_solo_preview(mat)
    return False
