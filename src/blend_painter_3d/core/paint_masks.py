"""Safe painted image mask creation, editing, and Material/Mask display switching."""

from __future__ import annotations

import bpy
from bpy.app.handlers import persistent

from .context_utils import (
    deselect_nodes,
    ensure_material_node_tree,
    find_area,
    get_active_material,
    get_edit_node_tree,
    get_node_by_type,
    get_node_editor_center,
    get_scene_props,
    link_sockets,
    popup_message,
)
from .library_loader import append_node_group, make_single_user_group

# Tracks active paint preview restores keyed by material.as_pointer() to survive material/node renames
_ACTIVE_PAINT_PREVIEWS: dict[int, dict] = {}
_SCAN_PERSISTED_PREVIEWS: bool = True
_MSGBUS_OWNER = object()

_PAINT_PREV_KEYS = (
    "bp_paint_prev_active",
    "bp_paint_prev_out_name",
    "bp_paint_prev_node",
    "bp_paint_prev_sock_id",
    "bp_paint_prev_sock_idx",
    "bp_paint_prev_sock",
    "bp_paint_prev_muted",
    "bp_paint_prev_obj",
    "bp_paint_prev_obj_ref",
    "bp_paint_display_mode",
    "bp_paint_prev_mask_node",
    "bp_paint_prev_img",
    "bp_paint_prev_img_ref",
    "bp_paint_prev_ipaint_overridden",
    "bp_paint_prev_ipaint_mode",
    "bp_paint_prev_ipaint_canvas",
    "bp_paint_prev_ipaint_canvas_ref",
    "bp_paint_prev_scene_ref",
)

_MASK_DATA_TYPES = frozenset({"VALUE", "INT", "BOOLEAN", "RGBA", "VECTOR"})


def _select_mask_source_output(node: bpy.types.Node) -> bpy.types.NodeSocket | None:
    """Return an enabled compatible mask/value/color output socket, rejecting Shader outputs."""
    data_outs = [o for o in node.outputs if getattr(o, "enabled", True) and o.type in _MASK_DATA_TYPES]
    if not data_outs:
        return None
    for o in data_outs:
        if any(not lk.is_muted and getattr(lk, "is_valid", True) for lk in o.links):
            return o
    for o in data_outs:
        if o.is_linked:
            return o
    for pref in ("Mask", "Result", "Fac", "Value", "Color"):
        for o in data_outs:
            if o.name == pref:
                return o
    return data_outs[0]


def _is_painted_mask_group(node: bpy.types.Node | None) -> bool:
    if node is None or node.type != "GROUP" or node.node_tree is None:
        return False
    return bool(node.node_tree.get("bp_is_painted_mask") or ("Painted Mask" in node.node_tree.name))


def _node_in_tree(tree: bpy.types.NodeTree, node: bpy.types.Node | None) -> bool:
    if node is None:
        return False
    try:
        return any(n == node for n in tree.nodes)
    except ReferenceError:
        return False


def _find_active_output(tree: bpy.types.NodeTree) -> bpy.types.Node | None:
    """Return the active Material Output node in tree."""
    for n in tree.nodes:
        if n.type == "OUTPUT_MATERIAL" and getattr(n, "is_active_output", True):
            return n
    return get_node_by_type(tree.nodes, "OUTPUT_MATERIAL")


def _extract_node_image(node: bpy.types.Node | None) -> bpy.types.Image | None:
    if node is None:
        return None
    if node.type == "TEX_IMAGE":
        return node.image
    if node.type == "GROUP" and node.node_tree is not None:
        tex = next((n for n in node.node_tree.nodes if n.type == "TEX_IMAGE" and n.image is not None), None)
        if tex is not None:
            return tex.image
    return None


def _select_preview_output(node: bpy.types.Node) -> bpy.types.NodeSocket | None:
    for pref in ("Mask", "Color", "Result", "Fac", "Value"):
        out = node.outputs.get(pref)
        if out is not None and getattr(out, "enabled", True):
            return out
    return next((o for o in node.outputs if getattr(o, "enabled", True)), None)


def _link_preview_to_surface(
    tree: bpy.types.NodeTree,
    preview_node: bpy.types.Node,
    mat_out: bpy.types.Node,
) -> bool:
    out_sock = _select_preview_output(preview_node)
    surf = mat_out.inputs.get("Surface")
    if out_sock is None or surf is None:
        return False
    for lk in list(surf.links):
        tree.links.remove(lk)
    return tree.links.new(out_sock, surf) is not None


def _clear_backup_state(mat: bpy.types.Material, tree: bpy.types.NodeTree | None) -> None:
    _ACTIVE_PAINT_PREVIEWS.pop(mat.as_pointer(), None)
    for key in _PAINT_PREV_KEYS:
        if key in mat:
            del mat[key]
    if tree is not None:
        for n in tree.nodes:
            for attr in ("bp_paint_orig_out", "bp_paint_orig_src", "bp_paint_target_node"):
                if attr in n:
                    del n[attr]


def _save_surface_preview_backup(
    mat: bpy.types.Material,
    obj: bpy.types.Object | None,
    tree: bpy.types.NodeTree,
    mat_out: bpy.types.Node,
) -> None:
    """Snapshot original Material Output Surface link before temporary Painted Mask preview."""
    ptr = mat.as_pointer()
    if ptr in _ACTIVE_PAINT_PREVIEWS or bool(mat.get("bp_paint_prev_active")):
        return

    for n in tree.nodes:
        for attr in ("bp_paint_orig_out", "bp_paint_orig_src"):
            if attr in n:
                del n[attr]

    orig_from_node: bpy.types.Node | None = None
    orig_node_name = ""
    orig_sock_id = ""
    orig_sock_idx = -1
    orig_sock_name = ""
    orig_is_muted = False
    surf = mat_out.inputs.get("Surface")
    if surf is not None and surf.is_linked:
        lk = surf.links[0]
        from_n = lk.from_node
        if _is_painted_mask_group(from_n):
            return
        orig_is_muted = bool(lk.is_muted)
        if from_n is not None and lk.from_socket is not None:
            orig_from_node = from_n
            orig_node_name = from_n.name
            orig_sock_id = getattr(lk.from_socket, "identifier", "")
            orig_sock_name = lk.from_socket.name
            for i, o in enumerate(from_n.outputs):
                if o == lk.from_socket:
                    orig_sock_idx = i
                    break

    mat_out["bp_paint_orig_out"] = True
    if orig_from_node is not None:
        orig_from_node["bp_paint_orig_src"] = True

    _ACTIVE_PAINT_PREVIEWS[ptr] = {
        "mat": mat,
        "obj": obj,
        "mat_out": mat_out,
        "orig_from_node": orig_from_node,
        "orig_node_name": orig_node_name,
        "orig_sock_id": orig_sock_id,
        "orig_sock_idx": orig_sock_idx,
        "orig_sock_name": orig_sock_name,
        "orig_is_muted": orig_is_muted,
        "out_name": mat_out.name,
        "display_mode": "MASK",
        "mask_node": None,
        "mask_node_name": "",
        "mask_img": None,
    }
    mat["bp_paint_prev_active"] = True
    mat["bp_paint_prev_out_name"] = mat_out.name
    mat["bp_paint_prev_node"] = orig_node_name
    mat["bp_paint_prev_sock_id"] = orig_sock_id
    mat["bp_paint_prev_sock_idx"] = orig_sock_idx
    mat["bp_paint_prev_sock"] = orig_sock_name
    mat["bp_paint_prev_muted"] = orig_is_muted
    mat["bp_paint_prev_obj"] = obj.name if obj is not None else ""
    mat["bp_paint_prev_obj_ref"] = obj
    mat["bp_paint_display_mode"] = "MASK"


def _record_paint_target(
    mat: bpy.types.Material,
    tree: bpy.types.NodeTree,
    preview_node: bpy.types.Node | None,
    mask_img: bpy.types.Image | None,
    display_mode: str,
) -> None:
    for n in tree.nodes:
        if "bp_paint_target_node" in n:
            del n["bp_paint_target_node"]
    if preview_node is not None:
        preview_node["bp_paint_target_node"] = True

    mat["bp_paint_display_mode"] = display_mode
    mat["bp_paint_prev_mask_node"] = preview_node.name if preview_node is not None else ""
    mat["bp_paint_prev_img"] = mask_img.name if mask_img is not None else ""
    mat["bp_paint_prev_img_ref"] = mask_img

    entry = _ACTIVE_PAINT_PREVIEWS.get(mat.as_pointer())
    if entry is not None:
        entry["display_mode"] = display_mode
        entry["mask_node"] = preview_node
        entry["mask_node_name"] = preview_node.name if preview_node is not None else ""
        entry["mask_img"] = mask_img


def _get_backed_up_output(mat: bpy.types.Material, tree: bpy.types.NodeTree) -> bpy.types.Node | None:
    """Resolve the Material Output node currently under temporary Paint preview backup."""
    entry = _ACTIVE_PAINT_PREVIEWS.get(mat.as_pointer())
    if entry is not None and _node_in_tree(tree, entry.get("mat_out")):
        return entry["mat_out"]
    tagged = next((n for n in tree.nodes if n.type == "OUTPUT_MATERIAL" and n.get("bp_paint_orig_out")), None)
    if tagged is not None:
        return tagged
    out_name = str(mat.get("bp_paint_prev_out_name", ""))
    if out_name:
        cand = tree.nodes.get(out_name)
        if cand is not None and cand.type == "OUTPUT_MATERIAL":
            return cand
    return None


def _restore_surface_link_only(mat: bpy.types.Material, tree: bpy.types.NodeTree) -> bool:
    """Restore Material Output Surface link from backup while keeping session metadata alive."""
    entry = _ACTIVE_PAINT_PREVIEWS.get(mat.as_pointer())
    saved_out_name = str(mat.get("bp_paint_prev_out_name", ""))
    orig_node_name = str(mat.get("bp_paint_prev_node", ""))
    orig_sock_id = str(mat.get("bp_paint_prev_sock_id", ""))
    orig_sock_idx = int(mat.get("bp_paint_prev_sock_idx", -1))
    orig_sock_name = str(mat.get("bp_paint_prev_sock", ""))
    orig_is_muted = bool(mat.get("bp_paint_prev_muted", False))

    if entry is not None:
        saved_out_name = entry.get("out_name", saved_out_name)
        orig_node_name = entry.get("orig_node_name", orig_node_name)
        orig_sock_id = entry.get("orig_sock_id", orig_sock_id)
        orig_sock_idx = entry.get("orig_sock_idx", orig_sock_idx)
        orig_sock_name = entry.get("orig_sock_name", orig_sock_name)
        orig_is_muted = bool(entry.get("orig_is_muted", orig_is_muted))

    mat_out = entry.get("mat_out") if (entry and _node_in_tree(tree, entry.get("mat_out"))) else None
    if mat_out is None:
        mat_out = next(
            (n for n in tree.nodes if n.type == "OUTPUT_MATERIAL" and n.get("bp_paint_orig_out")),
            None,
        )
    if mat_out is None and saved_out_name:
        cand_out = tree.nodes.get(saved_out_name)
        if cand_out is not None and cand_out.type == "OUTPUT_MATERIAL":
            mat_out = cand_out
    if mat_out is None:
        mat_out = _find_active_output(tree)

    src_node = entry.get("orig_from_node") if (entry and _node_in_tree(tree, entry.get("orig_from_node"))) else None
    if src_node is None:
        src_node = next((n for n in tree.nodes if n.get("bp_paint_orig_src")), None)
    if src_node is None and orig_node_name:
        src_node = tree.nodes.get(orig_node_name)

    if mat_out is None:
        return False
    surf = mat_out.inputs.get("Surface")
    if surf is None:
        return False
    for lk in list(surf.links):
        tree.links.remove(lk)

    if src_node is not None:
        src_sock = None
        if orig_sock_id:
            src_sock = next((o for o in src_node.outputs if o.identifier == orig_sock_id), None)
        if src_sock is None and 0 <= orig_sock_idx < len(src_node.outputs):
            src_sock = src_node.outputs[orig_sock_idx]
        if src_sock is None and orig_sock_name:
            src_sock = src_node.outputs.get(orig_sock_name)
        if src_sock is not None:
            new_lk = tree.links.new(src_sock, surf)
            if orig_is_muted:
                new_lk.is_muted = True
    return True


def _clear_ipaint_override_keys(mat: bpy.types.Material | None, entry: dict | None = None) -> None:
    if mat is not None:
        try:
            for key in (
                "bp_paint_prev_ipaint_overridden",
                "bp_paint_prev_ipaint_mode",
                "bp_paint_prev_ipaint_canvas",
                "bp_paint_prev_ipaint_canvas_ref",
                "bp_paint_prev_scene_ref",
            ):
                if key in mat:
                    del mat[key]
        except ReferenceError:
            pass
    if entry is not None:
        entry.pop("ipaint_overridden", None)
        entry.pop("ipaint_mode", None)
        entry.pop("ipaint_canvas", None)
        entry.pop("scene", None)


def _backup_ipaint_override(
    mat: bpy.types.Material,
    scene: bpy.types.Scene | None,
    ipaint,
) -> None:
    """Save current scene `image_paint` mode & canvas before temporarily overriding it."""
    if ipaint is None or bool(mat.get("bp_paint_prev_ipaint_overridden")):
        return
    prev_mode = str(getattr(ipaint, "mode", "MATERIAL"))
    prev_canvas = getattr(ipaint, "canvas", None)
    mat["bp_paint_prev_ipaint_overridden"] = True
    mat["bp_paint_prev_ipaint_mode"] = prev_mode
    mat["bp_paint_prev_ipaint_canvas"] = prev_canvas.name if prev_canvas is not None else ""
    mat["bp_paint_prev_ipaint_canvas_ref"] = prev_canvas
    mat["bp_paint_prev_scene_ref"] = scene
    entry = _ACTIVE_PAINT_PREVIEWS.get(mat.as_pointer())
    if entry is not None:
        entry["ipaint_overridden"] = True
        entry["ipaint_mode"] = prev_mode
        entry["ipaint_canvas"] = prev_canvas
        entry["scene"] = scene


def _restore_ipaint_override(mat: bpy.types.Material | None, entry: dict | None = None) -> None:
    """Restore temporary scene `image_paint` mode/canvas override back to user settings."""
    mat_ok = mat is not None
    if mat_ok:
        try:
            _ = mat.name
        except ReferenceError:
            mat = None
            mat_ok = False
    overridden = (bool(mat.get("bp_paint_prev_ipaint_overridden")) if mat_ok else False) or bool(
        (entry or {}).get("ipaint_overridden")
    )
    if not overridden:
        return
    saved_mode = str(
        mat.get("bp_paint_prev_ipaint_mode", (entry or {}).get("ipaint_mode", "MATERIAL"))
        if mat_ok
        else (entry or {}).get("ipaint_mode", "MATERIAL")
    )
    saved_canvas = (entry or {}).get("ipaint_canvas")
    if saved_canvas is None and mat_ok:
        ref = mat.get("bp_paint_prev_ipaint_canvas_ref")
        try:
            if isinstance(ref, bpy.types.Image) and ref.name in bpy.data.images:
                saved_canvas = ref
        except ReferenceError:
            saved_canvas = None
        if saved_canvas is None:
            cname = str(mat.get("bp_paint_prev_ipaint_canvas", ""))
            if cname:
                saved_canvas = bpy.data.images.get(cname)

    scene = (entry or {}).get("scene")
    if scene is not None:
        try:
            if scene.name not in bpy.data.scenes:
                scene = None
        except ReferenceError:
            scene = None
    if scene is None and mat_ok:
        sref = mat.get("bp_paint_prev_scene_ref")
        try:
            if isinstance(sref, bpy.types.Scene) and sref.name in bpy.data.scenes:
                scene = sref
        except ReferenceError:
            scene = None
    if scene is None:
        scene = getattr(bpy.context, "scene", None)

    ipaint = getattr(getattr(scene, "tool_settings", None), "image_paint", None) if scene is not None else None
    if ipaint is not None:
        if saved_mode in {"MATERIAL", "IMAGE"}:
            ipaint.mode = saved_mode
        if saved_canvas is None:
            ipaint.canvas = None
        else:
            try:
                if saved_canvas.name in bpy.data.images:
                    ipaint.canvas = saved_canvas
            except ReferenceError:
                pass
    _clear_ipaint_override_keys(mat, entry)


def restore_paint_preview(
    mat_or_name: bpy.types.Material | str,
    restore_tool_settings: bool = True,
) -> bool:
    """Restore original Surface link saved before entering Texture Paint mask preview."""
    mat: bpy.types.Material | None = None
    if isinstance(mat_or_name, bpy.types.Material):
        try:
            _ = mat_or_name.name
            mat = mat_or_name
        except ReferenceError:
            return False
    else:
        cand = bpy.data.materials.get(str(mat_or_name))
        if cand is not None and (cand.as_pointer() in _ACTIVE_PAINT_PREVIEWS or bool(cand.get("bp_paint_prev_active"))):
            mat = cand

    if mat is None:
        return False
    ptr = mat.as_pointer()
    entry = _ACTIVE_PAINT_PREVIEWS.get(ptr)
    was_active = bool(mat.get("bp_paint_prev_active")) or entry is not None
    display_mode = str(mat.get("bp_paint_display_mode", (entry or {}).get("display_mode", "MASK")))

    if not was_active or mat.node_tree is None:
        if restore_tool_settings:
            _restore_ipaint_override(mat, entry)
        _clear_backup_state(mat, mat.node_tree if mat else None)
        return False

    tree = mat.node_tree
    ok = True
    # Only restore Surface when currently showing MASK; MATERIAL view already holds the live shader
    if display_mode != "MATERIAL":
        ok = _restore_surface_link_only(mat, tree)

    if restore_tool_settings:
        _restore_ipaint_override(mat, entry)
    _clear_backup_state(mat, tree)
    return ok


def _should_keep_paint_preview(mat: bpy.types.Material, obj: bpy.types.Object | None) -> bool:
    """Return True only while `obj` remains in Texture Paint with `mat` as active material."""
    if obj is None:
        return False
    try:
        if obj.name not in bpy.data.objects:
            return False
        if obj.mode != "TEXTURE_PAINT":
            return False
        return getattr(obj, "active_material", None) == mat
    except ReferenceError:
        return False


def cleanup_stale_paint_previews() -> None:
    """Restore any paint preview whose owner left Texture Paint or switched active material slot."""
    _on_depsgraph_paint_mode_check(None)


def _on_msgbus_material_slot_changed(*_args) -> None:
    cleanup_stale_paint_previews()


def _register_paint_msgbus() -> None:
    bpy.msgbus.clear_by_owner(_MSGBUS_OWNER)
    bpy.msgbus.subscribe_rna(
        key=(bpy.types.Object, "active_material_index"),
        owner=_MSGBUS_OWNER,
        args=(),
        notify=_on_msgbus_material_slot_changed,
    )
    bpy.msgbus.subscribe_rna(
        key=(bpy.types.MaterialSlot, "material"),
        owner=_MSGBUS_OWNER,
        args=(),
        notify=_on_msgbus_material_slot_changed,
    )


@persistent
def _on_load_clear_paint_previews(_dummy=None) -> None:
    """Discard in-memory paint preview tracking across .blend loads and undo/redo."""
    global _SCAN_PERSISTED_PREVIEWS
    _ACTIVE_PAINT_PREVIEWS.clear()
    _SCAN_PERSISTED_PREVIEWS = True


@persistent
def _on_load_post_paint_previews(_dummy=None) -> None:
    _on_load_clear_paint_previews()
    _register_paint_msgbus()


@persistent
def _on_depsgraph_paint_mode_check(_scene, _depsgraph=None) -> None:
    """Automatically restore shader output links when exiting Texture Paint or changing active material."""
    global _SCAN_PERSISTED_PREVIEWS
    if not _ACTIVE_PAINT_PREVIEWS and not _SCAN_PERSISTED_PREVIEWS:
        return

    pending: list[bpy.types.Material] = []
    seen_ptrs: set[int] = set()

    for ptr, entry in list(_ACTIVE_PAINT_PREVIEWS.items()):
        mat = entry.get("mat")
        try:
            if mat is None or mat.as_pointer() != ptr:
                _restore_ipaint_override(None, entry)
                _ACTIVE_PAINT_PREVIEWS.pop(ptr, None)
                continue
        except ReferenceError:
            _restore_ipaint_override(None, entry)
            _ACTIVE_PAINT_PREVIEWS.pop(ptr, None)
            continue
        seen_ptrs.add(ptr)
        obj = entry.get("obj")
        if not _should_keep_paint_preview(mat, obj):
            pending.append(mat)

    if _SCAN_PERSISTED_PREVIEWS:
        has_persisted_preview = False
        for mat in list(bpy.data.materials):
            ptr = mat.as_pointer()
            if ptr in seen_ptrs or not mat.get("bp_paint_prev_active"):
                continue
            has_persisted_preview = True
            obj_ref = mat.get("bp_paint_prev_obj_ref")
            if not isinstance(obj_ref, bpy.types.Object):
                obj_name = str(mat.get("bp_paint_prev_obj", ""))
                obj_ref = bpy.data.objects.get(obj_name) if obj_name else None
            if not _should_keep_paint_preview(mat, obj_ref):
                pending.append(mat)
        if not has_persisted_preview and not pending:
            _SCAN_PERSISTED_PREVIEWS = False

    for mat in pending:
        restore_paint_preview(mat)


def register_paint_handlers() -> None:
    global _SCAN_PERSISTED_PREVIEWS
    _SCAN_PERSISTED_PREVIEWS = True
    if _on_depsgraph_paint_mode_check not in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.append(_on_depsgraph_paint_mode_check)
    for h_name in ("load_pre", "undo_post", "redo_post"):
        h_list = getattr(bpy.app.handlers, h_name, None)
        if h_list is not None and _on_load_clear_paint_previews not in h_list:
            h_list.append(_on_load_clear_paint_previews)
    if _on_load_post_paint_previews not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(_on_load_post_paint_previews)
    _register_paint_msgbus()


def unregister_paint_handlers() -> None:
    global _SCAN_PERSISTED_PREVIEWS
    for ptr, entry in list(_ACTIVE_PAINT_PREVIEWS.items()):
        mat = entry.get("mat")
        try:
            if mat is not None and mat.as_pointer() == ptr:
                restore_paint_preview(mat)
            else:
                _restore_ipaint_override(None, entry)
        except ReferenceError:
            _restore_ipaint_override(None, entry)
        _ACTIVE_PAINT_PREVIEWS.pop(ptr, None)
    for mat in list(bpy.data.materials):
        try:
            if mat.get("bp_paint_prev_active"):
                restore_paint_preview(mat)
        except ReferenceError:
            continue
    _ACTIVE_PAINT_PREVIEWS.clear()
    _SCAN_PERSISTED_PREVIEWS = True
    bpy.msgbus.clear_by_owner(_MSGBUS_OWNER)
    if _on_depsgraph_paint_mode_check in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.remove(_on_depsgraph_paint_mode_check)
    for h_name in ("load_pre", "load_post", "undo_post", "redo_post"):
        h_list = getattr(bpy.app.handlers, h_name, None)
        if h_list is None:
            continue
        for fn in (_on_load_clear_paint_previews, _on_load_post_paint_previews):
            while fn in h_list:
                h_list.remove(fn)


def _create_paint_image(obj: bpy.types.Object, size: int, use_udim: bool, udim_count: int) -> bpy.types.Image:
    name = f"{obj.name}_{size}px_painted"
    img = bpy.data.images.new(
        name=name,
        width=size,
        height=size,
        tiled=use_udim,
        is_data=True,
        float_buffer=False,
    )
    img.file_format = "PNG"
    if use_udim and udim_count > 1:
        for i in range(1, udim_count):
            with bpy.context.temp_override(edit_image=img):
                bpy.ops.image.tile_add(
                    number=1001 + i,
                    count=1,
                    label="",
                    fill=True,
                    color=(0.0, 0.0, 0.0, 1.0),
                    generated_type="BLANK",
                    width=size,
                    height=size,
                    float=False,
                    alpha=False,
                )
    return img


def _sync_paint_target(
    context: bpy.types.Context,
    mat: bpy.types.Material,
    preview_node: bpy.types.Node | None,
    mask_img: bpy.types.Image | None,
) -> bool:
    """Lock Blender's active paint slot / canvas onto `mask_img` across Surface relinks."""
    if preview_node is not None and mat.node_tree is not None and getattr(preview_node, "id_data", None) == mat.node_tree:
        mat.node_tree.nodes.active = preview_node
    if preview_node is not None and preview_node.type == "GROUP" and preview_node.node_tree is not None:
        for inner in preview_node.node_tree.nodes:
            if inner.type == "TEX_IMAGE" and (mask_img is None or inner.image == mask_img):
                inner.select = True
                preview_node.node_tree.nodes.active = inner
                break

    if getattr(context, "view_layer", None) is not None:
        context.view_layer.update()

    if mask_img is None:
        return False

    scene = getattr(context, "scene", None)
    ipaint = getattr(getattr(scene, "tool_settings", None), "image_paint", None) if scene is not None else None
    found_idx = None
    for idx, img in enumerate(getattr(mat, "texture_paint_images", ())):
        if img == mask_img:
            found_idx = idx
            break

    entry = _ACTIVE_PAINT_PREVIEWS.get(mat.as_pointer())
    if found_idx is not None:
        if bool(mat.get("bp_paint_prev_ipaint_overridden")) and str(mat.get("bp_paint_prev_ipaint_mode", "")) == "MATERIAL":
            _restore_ipaint_override(mat, entry)
        mat.paint_active_slot = found_idx

    if ipaint is not None:
        if getattr(ipaint, "mode", "MATERIAL") == "IMAGE":
            ipaint.canvas = mask_img
        elif found_idx is None:
            # Backup user's MATERIAL mode before falling back to Single Image paint mode
            _backup_ipaint_override(mat, scene, ipaint)
            ipaint.mode = "IMAGE"
            ipaint.canvas = mask_img
    return True


def _find_mask_preview_source(
    tree: bpy.types.NodeTree,
    target_img: bpy.types.Image,
) -> bpy.types.Node | None:
    """Find the Painted Mask group node (or direct TEX_IMAGE node) owning `target_img`."""
    for n in tree.nodes:
        if _is_painted_mask_group(n) and _extract_node_image(n) == target_img:
            return n
    for n in tree.nodes:
        if n.type == "GROUP" and _extract_node_image(n) == target_img:
            return n
    for n in tree.nodes:
        if n.type == "TEX_IMAGE" and n.image == target_img:
            return n
    return None


def _get_live_paint_image(
    context: bpy.types.Context,
    mat: bpy.types.Material,
) -> bpy.types.Image | None:
    ipaint = getattr(getattr(context.scene, "tool_settings", None), "image_paint", None)
    if ipaint is not None and getattr(ipaint, "mode", "MATERIAL") == "IMAGE":
        return getattr(ipaint, "canvas", None)
    slots = getattr(mat, "texture_paint_images", ())
    s_idx = int(getattr(mat, "paint_active_slot", -1))
    if 0 <= s_idx < len(slots):
        return slots[s_idx]
    return None


def _resolve_session_target(
    mat: bpy.types.Material,
    tree: bpy.types.NodeTree,
) -> tuple[bpy.types.Node | None, bpy.types.Image | None]:
    entry = _ACTIVE_PAINT_PREVIEWS.get(mat.as_pointer())
    p_node = None
    p_img = None

    if entry is not None:
        cand_node = entry.get("mask_node")
        if _node_in_tree(tree, cand_node):
            p_node = cand_node
        elif entry.get("mask_node_name"):
            p_node = tree.nodes.get(entry["mask_node_name"])
        cand_img = entry.get("mask_img")
        try:
            if cand_img is not None and cand_img.name in bpy.data.images:
                p_img = cand_img
        except ReferenceError:
            p_img = None

    if p_node is None:
        p_node = next((n for n in tree.nodes if n.get("bp_paint_target_node")), None)
    if p_node is None:
        nname = str(mat.get("bp_paint_prev_mask_node", ""))
        if nname:
            p_node = tree.nodes.get(nname)

    # Always prefer the live image currently inside `p_node` over stale recorded session image
    live_node_img = _extract_node_image(p_node) if p_node is not None else None
    if live_node_img is not None:
        p_img = live_node_img

    if p_img is None:
        ref = mat.get("bp_paint_prev_img_ref")
        if isinstance(ref, bpy.types.Image) and ref.name in bpy.data.images:
            p_img = ref
        else:
            iname = str(mat.get("bp_paint_prev_img", ""))
            if iname:
                p_img = bpy.data.images.get(iname)
    if p_node is None and p_img is not None:
        p_node = _find_mask_preview_source(tree, p_img)
    return (p_node, p_img)


def _resolve_active_paint_target(
    context: bpy.types.Context,
    mat: bpy.types.Material,
    tree: bpy.types.NodeTree,
) -> tuple[bpy.types.Node | None, bpy.types.Image | None]:
    """Resolve the active paint mask node & image, honoring live node/slot changes across modes."""
    sess_node, sess_img = _resolve_session_target(mat, tree)
    if sess_node is not None:
        live_node_img = _extract_node_image(sess_node)
        if live_node_img is not None:
            sess_img = live_node_img

    live_img = _get_live_paint_image(context, mat)
    if live_img is not None:
        matched_node = _find_mask_preview_source(tree, live_img)
        if matched_node is not None:
            return (matched_node, live_img)

    if sess_node is not None and sess_img is not None:
        return (sess_node, sess_img)

    # Manual Texture Paint fallback: active or single Painted Mask node in tree
    act = tree.nodes.active
    if _is_painted_mask_group(act):
        img = _extract_node_image(act)
        if img is not None:
            return (act, img)
    all_pm = [n for n in tree.nodes if _is_painted_mask_group(n) and _extract_node_image(n) is not None]
    if len(all_pm) == 1:
        return (all_pm[0], _extract_node_image(all_pm[0]))

    if live_img is not None:
        return (None, live_img)
    return (None, None)


def get_paint_display_state(
    context: bpy.types.Context | None = None,
) -> tuple[bool, str, bpy.types.Image | None, bpy.types.Node | None]:
    """Return (can_toggle, current_mode ['MATERIAL'|'MASK'], target_img, preview_node)."""
    ctx = context or bpy.context
    obj = getattr(ctx, "active_object", None)
    if obj is None or obj.type != "MESH" or obj.mode != "TEXTURE_PAINT":
        return (False, "MATERIAL", None, None)

    mat = get_active_material(ctx)
    if mat is None or mat.node_tree is None:
        return (False, "MATERIAL", None, None)
    tree = mat.node_tree

    if mat.get("bp_paint_prev_active"):
        cur_mode = str(mat.get("bp_paint_display_mode", "MASK"))
        if cur_mode not in {"MATERIAL", "MASK"}:
            cur_mode = "MASK"
    else:
        mat_out = _find_active_output(tree)
        surf = mat_out.inputs.get("Surface") if mat_out is not None else None
        from_n = surf.links[0].from_node if (surf is not None and surf.is_linked) else None
        cur_mode = "MASK" if _is_painted_mask_group(from_n) else "MATERIAL"

    preview_node, target_img = _resolve_active_paint_target(ctx, mat, tree)
    can_toggle = bool((preview_node is not None and target_img is not None) or (cur_mode == "MASK" and mat.get("bp_paint_prev_active")))
    return (can_toggle, cur_mode, target_img, preview_node)


def set_paint_display_mode(context: bpy.types.Context, mode: str) -> bool:
    """Switch active Texture Paint display between 'MATERIAL' and 'MASK' while preserving target."""
    if mode not in {"MATERIAL", "MASK"}:
        return False
    cleanup_stale_paint_previews()
    obj = getattr(context, "active_object", None)
    if obj is None or obj.type != "MESH" or obj.mode != "TEXTURE_PAINT":
        return False

    mat = get_active_material(context)
    tree = ensure_material_node_tree(mat)
    if mat is None or tree is None:
        return False

    mat_out = _find_active_output(tree)
    if mat_out is None:
        return False

    preview_node, mask_img = _resolve_active_paint_target(context, mat, tree)
    cur_mode = str(mat.get("bp_paint_display_mode", "MASK")) if mat.get("bp_paint_prev_active") else "MATERIAL"

    if mode == "MATERIAL":
        if mat.get("bp_paint_prev_active"):
            if cur_mode != "MATERIAL":
                _restore_surface_link_only(mat, tree)
        else:
            _save_surface_preview_backup(mat, obj, tree, mat_out)
        _record_paint_target(mat, tree, preview_node, mask_img, "MATERIAL")
        _sync_paint_target(context, mat, preview_node, mask_img)
        global _SCAN_PERSISTED_PREVIEWS
        _SCAN_PERSISTED_PREVIEWS = True
        return True

    # mode == "MASK"
    if preview_node is None:
        return False
    if mat.get("bp_paint_prev_active"):
        if cur_mode == "MATERIAL":
            # Re-snapshot live Surface so edits made during MATERIAL display are preserved
            _restore_ipaint_override(mat, _ACTIVE_PAINT_PREVIEWS.get(mat.as_pointer()))
            _clear_backup_state(mat, tree)
            _save_surface_preview_backup(mat, obj, tree, mat_out)
        else:
            prev_out = _get_backed_up_output(mat, tree)
            if prev_out != mat_out:
                restore_paint_preview(mat)
                _save_surface_preview_backup(mat, obj, tree, mat_out)
    else:
        _save_surface_preview_backup(mat, obj, tree, mat_out)

    _link_preview_to_surface(tree, preview_node, mat_out)
    _record_paint_target(mat, tree, preview_node, mask_img, "MASK")
    _sync_paint_target(context, mat, preview_node, mask_img)
    _SCAN_PERSISTED_PREVIEWS = True
    return True


def toggle_paint_display(context: bpy.types.Context) -> str | None:
    """Toggle between Final Material and B&W Mask preview during Texture Paint."""
    can_toggle, cur_mode, _img, _node = get_paint_display_state(context)
    if not can_toggle:
        return None
    next_mode = "MATERIAL" if cur_mode == "MASK" else "MASK"
    if set_paint_display_mode(context, next_mode):
        return next_mode
    return None


def _enter_texture_paint_and_preview(
    context: bpy.types.Context,
    mat: bpy.types.Material,
    obj: bpy.types.Object,
    tree: bpy.types.NodeTree,
    preview_node: bpy.types.Node,
    mask_img: bpy.types.Image | None,
) -> None:
    """Switch Viewport to Material Shading + Texture Paint and preview mask on Surface safely."""
    from .node_viewer import restore_solo_preview

    restore_solo_preview(mat)
    cleanup_stale_paint_previews()
    area = find_area(context, "VIEW_3D")
    if area is not None:
        for sp in area.spaces:
            if sp.type == "VIEW_3D":
                sp.shading.type = "MATERIAL"
                break
        if obj.mode != "TEXTURE_PAINT":
            try:
                with context.temp_override(area=area):
                    bpy.ops.object.mode_set(mode="TEXTURE_PAINT")
            except RuntimeError:
                pass
    elif obj.mode != "TEXTURE_PAINT":
        try:
            bpy.ops.object.mode_set(mode="TEXTURE_PAINT")
        except RuntimeError:
            pass

    # Backup original Surface connection & preview painted mask only once Texture Paint is active
    mat_out = _find_active_output(tree)
    if obj.mode == "TEXTURE_PAINT" and mat_out is not None:
        if mat.as_pointer() in _ACTIVE_PAINT_PREVIEWS or bool(mat.get("bp_paint_prev_active")):
            if str(mat.get("bp_paint_display_mode", "MASK")) == "MATERIAL":
                _restore_ipaint_override(mat, _ACTIVE_PAINT_PREVIEWS.get(mat.as_pointer()))
                _clear_backup_state(mat, tree)
            else:
                prev_out = _get_backed_up_output(mat, tree)
                if prev_out != mat_out:
                    restore_paint_preview(mat)
        _save_surface_preview_backup(mat, obj, tree, mat_out)
        _link_preview_to_surface(tree, preview_node, mat_out)
        _record_paint_target(mat, tree, preview_node, mask_img, "MASK")
        global _SCAN_PERSISTED_PREVIEWS
        _SCAN_PERSISTED_PREVIEWS = True

    _sync_paint_target(context, mat, preview_node, mask_img)


def create_painted_mask(context: bpy.types.Context, mode: str = "Painted Mask") -> bool:
    """Create a new painted image mask node and switch into Texture Paint safely."""
    from .node_viewer import restore_all_solo_previews

    restore_all_solo_previews()
    obj = getattr(context, "active_object", None)
    mat = get_active_material(context)
    if obj is None or obj.type != "MESH" or mat is None:
        return False

    if not obj.data.uv_layers:
        popup_message(
            ["No UV map detected.", "Unwrap the model before creating a painted mask."],
            title="UV Required",
            icon="INFO",
        )
        return False

    tree = get_edit_node_tree(context) or ensure_material_node_tree(mat)
    if tree is None:
        return False

    previous = tree.nodes.active if (tree.nodes.active and tree.nodes.active.select) else None
    src_out: bpy.types.NodeSocket | None = None
    if mode in {"MULTIPLY", "DIFFERENCE"}:
        if previous is None:
            popup_message(["Select a mask node before using Multiply or Difference Paint."], icon="INFO")
            return False
        src_out = _select_mask_source_output(previous)
        if src_out is None:
            popup_message(
                ["Selected node has no compatible mask/value output (Shader outputs cannot be multiplied)."],
                title="Painted Mask",
                icon="ERROR",
            )
            return False

    props = get_scene_props(context)
    size = int(props.udim_paint_size) if props else 2048
    use_udim = bool(props.udim_paint_baking) if props else False
    udim_count = int(props.udim_paint_count) if props else 1

    mask_img = _create_paint_image(obj, size, use_udim, udim_count)

    deselect_nodes(tree.nodes)
    paint_node = append_node_group("Painted Mask", tree)
    single_tree = make_single_user_group(paint_node)
    if single_tree is not None:
        single_tree["bp_is_painted_mask"] = True
    if previous is not None:
        paint_node.location = (previous.location.x, previous.location.y - 240.0)
    else:
        paint_node.location = get_node_editor_center(context, paint_node)

    img_node = None
    if single_tree is not None:
        for inner in single_tree.nodes:
            if inner.type == "TEX_IMAGE":
                img_node = inner
                inner.image = mask_img
                break

    def _cleanup_failed_paint(op_node_ref=None) -> None:
        if op_node_ref is not None and op_node_ref.id_data == tree:
            try:
                tree.nodes.remove(op_node_ref)
            except (ReferenceError, RuntimeError):
                pass
        if paint_node is not None and paint_node.id_data == tree:
            try:
                tree.nodes.remove(paint_node)
            except (ReferenceError, RuntimeError):
                pass
        if single_tree is not None and single_tree.name in bpy.data.node_groups and single_tree.users == 0:
            try:
                single_tree.use_fake_user = False
                bpy.data.node_groups.remove(single_tree, do_unlink=True)
            except (ReferenceError, RuntimeError):
                pass
        if mask_img is not None and mask_img.name in bpy.data.images and mask_img.users == 0:
            try:
                mask_img.use_fake_user = False
                bpy.data.images.remove(mask_img, do_unlink=True)
            except (ReferenceError, RuntimeError):
                pass

    if previous is not None and mode in {"MULTIPLY", "DIFFERENCE"} and src_out is not None:
        op_group_name = "Multiply" if mode == "MULTIPLY" else "Difference"
        op_node = append_node_group(op_group_name, tree)
        if op_node is None or len(op_node.inputs) < 2 or len(op_node.outputs) < 1:
            _cleanup_failed_paint(op_node)
            popup_message([f"Failed to append valid '{op_group_name}' node group."], icon="ERROR")
            return False
        op_node.location = (previous.location.x + 260.0, previous.location.y)

        # Rewire previous data output into op_node -> previous downstream sockets (preserving muted flags)
        old_targets = [(lk.to_socket, bool(lk.is_muted)) for lk in src_out.links]
        for lk in list(src_out.links):
            tree.links.remove(lk)
        in_lk = tree.links.new(src_out, op_node.inputs[0])
        if in_lk is not None and not getattr(in_lk, "is_valid", True):
            tree.links.remove(in_lk)
            for tgt, was_muted in old_targets:
                rest_lk = tree.links.new(src_out, tgt)
                if was_muted:
                    rest_lk.is_muted = True
            _cleanup_failed_paint(op_node)
            return False
        link_sockets(tree, paint_node, "Mask", op_node, 1)
        for tgt, was_muted in old_targets:
            out_lk = tree.links.new(op_node.outputs[0], tgt)
            if was_muted:
                out_lk.is_muted = True

    if img_node is not None and single_tree is not None:
        deselect_nodes(single_tree.nodes)
        img_node.select = True
        single_tree.nodes.active = img_node

    deselect_nodes(tree.nodes)
    paint_node.select = True
    tree.nodes.active = paint_node
    _enter_texture_paint_and_preview(context, mat, obj, tree, paint_node, mask_img)
    return True


def edit_painted_mask(context: bpy.types.Context) -> bool:
    """Activate Texture Paint slot for the currently selected Painted Mask node."""
    obj = getattr(context, "active_object", None)
    mat = get_active_material(context)
    tree = get_edit_node_tree(context)
    if mat is None or tree is None:
        return False

    node = tree.nodes.active
    if node is None or not node.select or node.type != "GROUP" or node.node_tree is None:
        popup_message(["Select a Painted Mask node first."], icon="INFO")
        return False
    if not _is_painted_mask_group(node):
        popup_message(["Selected node is not a Painted Mask."], icon="INFO")
        return False

    img_node = next((n for n in node.node_tree.nodes if n.type == "TEX_IMAGE"), None)
    if img_node is None or img_node.image is None:
        return False
    if obj is None or obj.type != "MESH":
        return False

    _enter_texture_paint_and_preview(context, mat, obj, tree, node, img_node.image)
    return True
