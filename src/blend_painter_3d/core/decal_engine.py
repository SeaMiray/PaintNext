"""Next-gen decal system: bounded Z-depth, native driver backface culling, pure-NumPy EDT & BP_Decals outliner."""

from __future__ import annotations

import os
from pathlib import Path
import re

import bpy
import numpy as np
from mathutils import Vector

from ..constants import DEFAULT_DECAL_COLLECTION
from .context_utils import (
    build_real_node_group_user_counts,
    count_real_node_group_users,
    deselect_nodes,
    ensure_material_node_tree,
    find_area,
    get_active_material,
    get_edit_node_tree,
    get_node_editor_center,
    get_scene_props,
    get_selected_nodes,
    is_decal_node,
    popup_message,
)
from .library_loader import load_node_group_datablock
from .node_builders import _add_normal_fallback, _add_socket, mix_sockets


def _is_collection_used_in_other_scenes(col: bpy.types.Collection, scn: bpy.types.Scene) -> bool:
    return any(col in other.collection.children_recursive for other in bpy.data.scenes if other != scn)


def get_decal_collection(
    scene: bpy.types.Scene | None = None,
    *,
    require_private: bool = False,
) -> bpy.types.Collection | None:
    """Return a decal collection in `scene`, preferring one not shared with other scenes."""
    scn = scene or getattr(bpy.context, "scene", None)
    if scn is None:
        return None
    name_prefix = f"{DEFAULT_DECAL_COLLECTION}."
    candidates: list[bpy.types.Collection] = []
    for c in scn.collection.children:
        if bool(c.get("bp_is_decal_collection")):
            candidates.append(c)
    for c in scn.collection.children:
        if c.name == DEFAULT_DECAL_COLLECTION or c.name.startswith(name_prefix):
            candidates.append(c)
    for c in scn.collection.children_recursive:
        if bool(c.get("bp_is_decal_collection")):
            candidates.append(c)
    for c in scn.collection.children_recursive:
        if c.name == DEFAULT_DECAL_COLLECTION or c.name.startswith(name_prefix):
            candidates.append(c)

    for c in candidates:
        if not _is_collection_used_in_other_scenes(c, scn):
            return c
    if not require_private and candidates:
        return candidates[0]
    return None


def ensure_decal_collection(scene: bpy.types.Scene | None = None) -> bpy.types.Collection:
    """Get or create a per-scene BP_Decals collection without leaking new projectors across scenes."""
    scn = scene or bpy.context.scene
    col = get_decal_collection(scn, require_private=True)
    if col is not None:
        col["bp_is_decal_collection"] = True
        return col

    existing = bpy.data.collections.get(DEFAULT_DECAL_COLLECTION)
    if existing is not None:
        used_in_this = existing in scn.collection.children_recursive
        if not used_in_this and not _is_collection_used_in_other_scenes(existing, scn):
            existing["bp_is_decal_collection"] = True
            scn.collection.children.link(existing)
            return existing

    col = bpy.data.collections.new(DEFAULT_DECAL_COLLECTION)
    col["bp_is_decal_collection"] = True
    scn.collection.children.link(col)
    return col


def _sanitize_name(raw: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in raw)
    return cleaned.strip("_") or "Decal"


def _compute_worn_edge_gradient_rgba(image_path: str, edge_width: int = 128) -> tuple[np.ndarray, int, int] | None:
    """Compute a smooth interior edge-distance RGBA buffer using streaming pure-NumPy 2D EDT."""
    src_path = Path(image_path)
    if not src_path.exists():
        return None

    img = bpy.data.images.load(str(src_path), check_existing=False)
    try:
        w, h = img.size[0], img.size[1]
        if w <= 0 or h <= 0:
            return None
        buf = np.empty(w * h * 4, dtype=np.float32)
        img.pixels.foreach_get(buf)
        alpha = buf.reshape((h, w, 4))[:, :, 3]
        fg = alpha > 0.1

        # Pad 1px False border so image edges also produce inward falloff
        padded = np.pad(fg, pad_width=1, mode="constant", constant_values=False)
        ph, pw = padded.shape
        radius = max(1, min(int(edge_width), max(ph, pw)))

        # Step 1: exact zero-loop 1D X distance using cumulative max background index
        x_idx = np.arange(pw, dtype=np.int32)
        last_bg_l = np.maximum.accumulate(np.where(padded, np.int32(-1), x_idx), axis=1)
        d_l = x_idx - last_bg_l
        last_bg_r_rev = np.maximum.accumulate(np.where(padded[:, ::-1], np.int32(-1), x_idx), axis=1)
        d_r = (x_idx - last_bg_r_rev)[:, ::-1]
        cap = min(radius, 65535)
        dx_u16 = np.minimum(np.minimum(d_l, d_r), np.int32(cap)).astype(np.uint16)

        # Step 2: streaming 64-row 2D squared EDT within radius along Y, writing directly into `buf`
        max_dy = min(radius, ph - 1)
        sq_dtype = np.int64 if radius > 46340 else np.int32
        rgba = buf.reshape((h, w, 4))
        inv_radius = np.float32(1.0 / float(radius))
        chunk_rows = 64

        for iy0 in range(0, h, chunk_rows):
            iy1 = min(h, iy0 + chunk_rows)
            py0 = iy0 + 1
            py1 = iy1 + 1
            wy0 = max(0, py0 - max_dy)
            wy1 = min(ph, py1 + max_dy)

            g_strip = dx_u16[wy0:wy1, 1:-1].astype(sq_dtype)
            g_strip *= g_strip
            chunk_min = g_strip[py0 - wy0 : py1 - wy0].copy()

            for dy in range(1, max_dy + 1):
                dy2 = sq_dtype(dy * dy)
                valid_up_start = max(py0, dy)
                if valid_up_start < py1:
                    o_off = valid_up_start - py0
                    cnt = py1 - valid_up_start
                    s_start = (valid_up_start - dy) - wy0
                    np.minimum(chunk_min[o_off : o_off + cnt], g_strip[s_start : s_start + cnt] + dy2, out=chunk_min[o_off : o_off + cnt])
                valid_dn_end = min(py1, ph - dy)
                if valid_dn_end > py0:
                    cnt = valid_dn_end - py0
                    s_start = (py0 + dy) - wy0
                    np.minimum(chunk_min[:cnt], g_strip[s_start : s_start + cnt] + dy2, out=chunk_min[:cnt])

            grad_chunk = np.clip(np.sqrt(chunk_min.astype(np.float32)) * inv_radius, 0.0, 1.0)
            rgba[iy0:iy1, :, 0] = grad_chunk
            rgba[iy0:iy1, :, 1] = grad_chunk
            rgba[iy0:iy1, :, 2] = grad_chunk
            rgba[iy0:iy1, :, 3] = 1.0

        return rgba, w, h
    finally:
        bpy.data.images.remove(img, do_unlink=True)


def create_packed_worn_edge_gradient(image_path: str, edge_width: int = 128) -> bpy.types.Image | None:
    """Create a packed in-memory Non-Color edge gradient Image without writing files to disk."""
    res = _compute_worn_edge_gradient_rgba(image_path, edge_width=edge_width)
    if res is None:
        return None
    rgba, w, h = res
    stem = Path(image_path).stem
    out_img = bpy.data.images.new(
        f"{stem}_bp_edge_gradient",
        width=w,
        height=h,
        alpha=False,
        float_buffer=False,
    )
    out_img.colorspace_settings.name = "Non-Color"
    out_img.pixels.foreach_set(rgba.ravel())
    out_img.pack()
    return out_img


def generate_worn_edge_gradient(image_path: str, edge_width: int = 128) -> str | None:
    """Generate a smooth interior edge-distance PNG mask without overwriting existing files."""
    src_path = Path(image_path)
    res = _compute_worn_edge_gradient_rgba(image_path, edge_width=edge_width)
    if res is None:
        return None
    rgba, w, h = res

    out_path = src_path.with_name(f"{src_path.stem}_edge_gradient.png")
    if out_path.exists():
        idx = 1
        while True:
            cand = src_path.with_name(f"{src_path.stem}_bp_edge_gradient_{idx:03d}.png")
            if not cand.exists():
                out_path = cand
                break
            idx += 1

    out_img = bpy.data.images.new(
        f"__bp_tmp_grad_{src_path.stem}",
        width=w,
        height=h,
        alpha=False,
        float_buffer=False,
    )
    try:
        out_img.pixels.foreach_set(rgba.ravel())

        scene = bpy.context.scene
        iset = scene.render.image_settings
        prev_fmt = iset.file_format
        prev_cm = iset.color_mode
        prev_cd = iset.color_depth
        prev_comp = iset.compression
        prev_vt = scene.view_settings.view_transform
        prev_look = scene.view_settings.look
        prev_exp = scene.view_settings.exposure
        prev_gam = scene.view_settings.gamma
        try:
            iset.file_format = "PNG"
            iset.color_mode = "BW"
            iset.color_depth = "8"
            iset.compression = 90
            scene.view_settings.view_transform = "Raw"
            scene.view_settings.look = "None"
            scene.view_settings.exposure = 0.0
            scene.view_settings.gamma = 1.0
            out_img.save_render(filepath=str(out_path), scene=scene)
        finally:
            iset.file_format = prev_fmt
            iset.color_mode = prev_cm
            iset.color_depth = prev_cd
            iset.compression = prev_comp
            scene.view_settings.view_transform = prev_vt
            scene.view_settings.look = prev_look
            scene.view_settings.exposure = prev_exp
            scene.view_settings.gamma = prev_gam
    finally:
        bpy.data.images.remove(out_img, do_unlink=True)

    return str(out_path)


def wire_projector_drivers(node_tree: bpy.types.NodeTree, empty: bpy.types.Object) -> None:
    """Attach native C++ matrix_world[col][row] drivers for exact inverse-transpose decal culling."""
    col_nodes = [
        node_tree.nodes.get("BP_Proj_ColX"),
        node_tree.nodes.get("BP_Proj_ColY"),
        node_tree.nodes.get("BP_Proj_ColZ"),
    ]
    if all(n is not None for n in col_nodes):
        mat_world = empty.matrix_world
        for col_idx, col_node in enumerate(col_nodes):
            for row_idx in range(3):
                inp = col_node.inputs[row_idx]
                try:
                    inp.driver_remove("default_value")
                except (TypeError, RuntimeError):
                    pass
                inp.default_value = float(mat_world[row_idx][col_idx])
                fcurve = inp.driver_add("default_value")
                drv = fcurve.driver
                drv.type = "AVERAGE"
                var = drv.variables.new()
                var.name = "m"
                var.type = "SINGLE_PROP"
                tgt = var.targets[0]
                tgt.id = empty
                tgt.data_path = f"matrix_world[{col_idx}][{row_idx}]"
        return

    # Legacy fallback for older saved decals using BP_Projector_Rotate
    vrot = None
    for node in node_tree.nodes:
        if node.type == "VECTOR_ROTATE" and node.name == "BP_Projector_Rotate":
            vrot = node
            break
    if vrot is None:
        return

    rot_input = vrot.inputs["Rotation"]
    for idx, chan in enumerate(("ROT_X", "ROT_Y", "ROT_Z")):
        try:
            rot_input.driver_remove("default_value", idx)
        except (TypeError, RuntimeError):
            pass
        fcurve = rot_input.driver_add("default_value", idx)
        drv = fcurve.driver
        drv.type = "AVERAGE"
        var = drv.variables.new()
        var.name = "rot"
        var.type = "TRANSFORMS"
        tgt = var.targets[0]
        tgt.id = empty
        tgt.transform_type = chan
        tgt.transform_space = "WORLD_SPACE"
        tgt.rotation_mode = "XYZ"


def _group_uses_projector(nt: bpy.types.NodeTree, memo: dict[int, bool] | None = None) -> bool:
    """Return True if node tree or any non-grunge child group references projector objects/drivers."""
    if memo is None:
        memo = {}
    ptr = nt.as_pointer()
    if ptr in memo:
        return memo[ptr]
    memo[ptr] = False
    uses = False
    for inner in nt.nodes:
        if inner.type == "TEX_COORD":
            uses = True
            break
        if inner.name in {"BP_Proj_ColX", "BP_Proj_ColY", "BP_Proj_ColZ", "BP_Projector_Rotate"}:
            uses = True
            break
        if inner.type == "GROUP" and inner.node_tree is not None:
            if _group_uses_projector(inner.node_tree, memo):
                uses = True
                break
    memo[ptr] = uses
    return uses


def _clone_projector_subtrees(
    cur_nt: bpy.types.NodeTree,
    cloned_map: dict[int, bpy.types.NodeTree] | None = None,
    uses_memo: dict[int, bool] | None = None,
) -> None:
    """Copy child groups that hold projector state so duplicating never mutates the original decal."""
    if cloned_map is None:
        cloned_map = {}
    if uses_memo is None:
        uses_memo = {}
    for inner in cur_nt.nodes:
        if inner.type != "GROUP" or inner.node_tree is None:
            continue
        sub = inner.node_tree
        if not _group_uses_projector(sub, uses_memo):
            continue
        ptr = sub.as_pointer()
        if ptr not in cloned_map:
            new_sub = sub.copy()
            cloned_map[ptr] = new_sub
            _clone_projector_subtrees(new_sub, cloned_map, uses_memo)
        inner.node_tree = cloned_map[ptr]


def rebind_decal_projector(node: bpy.types.Node, empty: bpy.types.Object) -> None:
    """Update Texture Coordinate objects and native rotation drivers on a decal node."""
    if node is None or node.type != "GROUP" or node.node_tree is None:
        return
    nt = node.node_tree
    nt["bp_projector_name"] = empty.name

    visited: set[bpy.types.NodeTree] = set()
    stack = [nt]
    while stack:
        cur = stack.pop()
        if cur in visited:
            continue
        visited.add(cur)
        for inner in cur.nodes:
            if inner.type == "TEX_COORD":
                inner.object = empty
            elif inner.type == "GROUP" and inner.node_tree is not None:
                stack.append(inner.node_tree)
        wire_projector_drivers(cur, empty)


def _count_real_node_group_users(ng: bpy.types.NodeTree | None) -> int:
    return count_real_node_group_users(ng)


def _tree_uses_projector_obj(
    root_nt: bpy.types.NodeTree,
    target_obj: bpy.types.Object,
    visited: set[int],
) -> bool:
    """Recursively check if a node tree or its nested groups point TEX_COORD.object at target_obj."""
    stack = [root_nt]
    while stack:
        cur = stack.pop()
        ptr = cur.as_pointer()
        if ptr in visited:
            continue
        visited.add(ptr)
        for inner in cur.nodes:
            if inner.type == "TEX_COORD" and inner.object == target_obj:
                return True
            if inner.type == "GROUP" and inner.node_tree is not None:
                stack.append(inner.node_tree)
    return False


def _scene_explicitly_uses_obj(scene: bpy.types.Scene, target_obj: bpy.types.Object) -> bool:
    """Return True if Scene references target_obj via camera, cage, or drivers (not mere selection)."""
    if getattr(scene, "camera", None) == target_obj:
        return True
    render = getattr(scene, "render", None)
    bake = getattr(render, "bake", None) if render is not None else None
    if bake is not None and getattr(bake, "cage_object", None) == target_obj:
        return True
    ad = getattr(scene, "animation_data", None)
    if ad is not None:
        for fc in getattr(ad, "drivers", ()):
            drv = getattr(fc, "driver", None)
            if drv is None:
                continue
            for var in getattr(drv, "variables", ()):
                for tgt in getattr(var, "targets", ()):
                    if getattr(tgt, "id", None) == target_obj:
                        return True
    return False


def _is_projector_still_used(
    target_obj: bpy.types.Object,
    real_counts: dict[int, int] | None = None,
) -> bool:
    """Return True if any live shader tree, parent, constraint, modifier, driver, or scene prop uses target_obj."""
    users = bpy.data.user_map(subset=[target_obj]).get(target_obj, ())
    for user in users:
        if user is None or isinstance(user, bpy.types.Collection):
            continue
        if isinstance(user, bpy.types.NodeTree):
            cnt = (
                real_counts.get(user.as_pointer(), 0)
                if real_counts is not None
                else count_real_node_group_users(user)
            )
            if cnt > 0:
                return True
            continue
        if isinstance(user, bpy.types.Scene):
            if _scene_explicitly_uses_obj(user, target_obj):
                return True
            continue
        return True
    return False


def _load_decal_image(filepath: str, target_cspace: str) -> bpy.types.Image:
    """Load a decal image without mutating dirty or differently configured existing Image datablocks."""
    norm_fp = os.path.normcase(os.path.abspath(bpy.path.abspath(filepath)))
    for im in bpy.data.images:
        if not im.filepath:
            continue
        try:
            im_fp = os.path.normcase(os.path.abspath(bpy.path.abspath(im.filepath, library=getattr(im, "library", None))))
        except (OSError, ValueError, TypeError):
            continue
        if im_fp == norm_fp and not im.is_dirty and im.colorspace_settings.name == target_cspace:
            return im
    new_im = bpy.data.images.load(filepath, check_existing=False)
    try:
        new_im.colorspace_settings.name = target_cspace
    except (AttributeError, TypeError):
        pass
    return new_im


def get_decal_projector(node: bpy.types.Node | None) -> bpy.types.Object | None:
    """Find the projector Empty referenced by a decal node."""
    if node is None or node.type != "GROUP" or node.node_tree is None:
        return None
    nt = node.node_tree

    # Prefer live TEX_COORD.object references over cached name metadata
    visited: set[int] = set()
    stack = [nt]
    while stack:
        cur = stack.pop()
        ptr = cur.as_pointer()
        if ptr in visited:
            continue
        visited.add(ptr)
        for inner in cur.nodes:
            if inner.type == "TEX_COORD" and inner.object is not None:
                nt["bp_projector_name"] = inner.object.name
                return inner.object
            elif inner.type == "GROUP" and inner.node_tree is not None:
                stack.append(inner.node_tree)

    proj_name = nt.get("bp_projector_name")
    if proj_name:
        obj = bpy.data.objects.get(proj_name)
        if obj is not None and obj.type == "EMPTY" and bool(obj.get("bp_decal_projector")):
            return obj
    return None


def create_projector_empty(
    context: bpy.types.Context,
    name: str,
    parent_obj: bpy.types.Object | None = None,
    aspect_ratio: float = 1.0,
    *,
    smart_size: bool = True,
) -> bpy.types.Object:
    """Create a wireframe CUBE decal projector inside BP_Decals collection."""
    col = ensure_decal_collection(context.scene)
    empty = bpy.data.objects.new(name, None)
    empty.empty_display_type = "CUBE"
    empty.empty_display_size = 0.5
    if hasattr(empty, "show_axis"):
        empty.show_axis = True
    empty["bp_decal_projector"] = True

    col.objects.link(empty)

    if parent_obj is not None:
        empty.parent = parent_obj
        empty.matrix_parent_inverse = parent_obj.matrix_world.inverted_safe()
        empty.location = parent_obj.matrix_world.translation

    aspect = max(0.05, float(aspect_ratio))
    props = get_scene_props(context)
    if smart_size and parent_obj is not None:
        longest = max(*parent_obj.dimensions, 0.2)
        size = min(2.0, max(0.05, 0.18 * longest))
        depth = props.decal_default_depth if props else 0.5
        empty.scale = (size * aspect, size, min(depth, size))
    else:
        empty.scale = (aspect, 1.0, 1.0)

    return empty


def _build_projector_normal_map(
    nt: bpy.types.NodeTree,
    color_sock: bpy.types.NodeSocket,
    strength_sock: bpy.types.NodeSocket,
    base_norm_sock: bpy.types.NodeSocket,
    col_x_sock: bpy.types.NodeSocket,
    col_y_sock: bpy.types.NodeSocket,
    loc_x: float,
    loc_y: float,
) -> bpy.types.NodeSocket:
    """Decode tangent-space normal map pixels using the decal projector's rotated U/V tangent frame."""
    nodes = nt.nodes
    links = nt.links

    # Project ColX (+U) onto tangent plane orthogonal to surface normal N
    dot_xn = nodes.new("ShaderNodeVectorMath")
    dot_xn.operation = "DOT_PRODUCT"
    dot_xn.location = (loc_x - 360, loc_y - 120)
    links.new(col_x_sock, dot_xn.inputs[0])
    links.new(base_norm_sock, dot_xn.inputs[1])

    proj_xn = nodes.new("ShaderNodeVectorMath")
    proj_xn.operation = "SCALE"
    proj_xn.location = (loc_x - 200, loc_y - 120)
    links.new(base_norm_sock, proj_xn.inputs[0])
    links.new(dot_xn.outputs["Value"], proj_xn.inputs["Scale"])

    sub_t = nodes.new("ShaderNodeVectorMath")
    sub_t.operation = "SUBTRACT"
    sub_t.location = (loc_x - 40, loc_y - 120)
    links.new(col_x_sock, sub_t.inputs[0])
    links.new(proj_xn.outputs["Vector"], sub_t.inputs[1])

    norm_t = nodes.new("ShaderNodeVectorMath")
    norm_t.operation = "NORMALIZE"
    norm_t.location = (loc_x + 120, loc_y - 120)
    links.new(sub_t.outputs["Vector"], norm_t.inputs[0])

    # Orthonormal bitangent B = cross(N, T), sign-aligned with projector ColY (+V)
    cross_nt = nodes.new("ShaderNodeVectorMath")
    cross_nt.operation = "CROSS_PRODUCT"
    cross_nt.location = (loc_x - 40, loc_y - 280)
    links.new(base_norm_sock, cross_nt.inputs[0])
    links.new(norm_t.outputs["Vector"], cross_nt.inputs[1])

    dot_by = nodes.new("ShaderNodeVectorMath")
    dot_by.operation = "DOT_PRODUCT"
    dot_by.location = (loc_x + 120, loc_y - 280)
    links.new(cross_nt.outputs["Vector"], dot_by.inputs[0])
    links.new(col_y_sock, dot_by.inputs[1])

    lt_b = nodes.new("ShaderNodeMath")
    lt_b.operation = "LESS_THAN"
    lt_b.inputs[1].default_value = 0.0
    lt_b.location = (loc_x + 280, loc_y - 280)
    links.new(dot_by.outputs["Value"], lt_b.inputs[0])

    bsign = nodes.new("ShaderNodeMix")
    bsign.data_type = "FLOAT"
    bsign.clamp_factor = True
    bsign.location = (loc_x + 420, loc_y - 280)
    bsf, bsa, bsb, bsign_out = mix_sockets(bsign)
    bsa.default_value = 1.0
    bsb.default_value = -1.0
    links.new(lt_b.outputs["Value"], bsf)

    bitangent = nodes.new("ShaderNodeVectorMath")
    bitangent.operation = "SCALE"
    bitangent.location = (loc_x + 560, loc_y - 280)
    links.new(cross_nt.outputs["Vector"], bitangent.inputs[0])
    links.new(bsign_out, bitangent.inputs["Scale"])

    # Decode tangent-space RGB -> (2r-1, 2g-1, 2b-1) and scale X, Y by Normal Strength
    vec_mul2 = nodes.new("ShaderNodeVectorMath")
    vec_mul2.operation = "SCALE"
    vec_mul2.inputs["Scale"].default_value = 2.0
    vec_mul2.location = (loc_x - 200, loc_y + 40)
    links.new(color_sock, vec_mul2.inputs[0])

    vec_sub1 = nodes.new("ShaderNodeVectorMath")
    vec_sub1.operation = "SUBTRACT"
    vec_sub1.inputs[1].default_value = (1.0, 1.0, 1.0)
    vec_sub1.location = (loc_x - 40, loc_y + 40)
    links.new(vec_mul2.outputs["Vector"], vec_sub1.inputs[0])

    sep_ts = nodes.new("ShaderNodeSeparateXYZ")
    sep_ts.location = (loc_x + 120, loc_y + 40)
    links.new(vec_sub1.outputs["Vector"], sep_ts.inputs["Vector"])

    sx = nodes.new("ShaderNodeMath")
    sx.operation = "MULTIPLY"
    sx.location = (loc_x + 280, loc_y + 80)
    links.new(sep_ts.outputs["X"], sx.inputs[0])
    links.new(strength_sock, sx.inputs[1])

    sy = nodes.new("ShaderNodeMath")
    sy.operation = "MULTIPLY"
    sy.location = (loc_x + 280, loc_y - 40)
    links.new(sep_ts.outputs["Y"], sy.inputs[0])
    links.new(strength_sock, sy.inputs[1])

    tz_safe = nodes.new("ShaderNodeMath")
    tz_safe.operation = "MAXIMUM"
    tz_safe.inputs[1].default_value = 0.001
    tz_safe.location = (loc_x + 280, loc_y - 160)
    links.new(sep_ts.outputs["Z"], tz_safe.inputs[0])

    wt = nodes.new("ShaderNodeVectorMath")
    wt.operation = "SCALE"
    wt.location = (loc_x + 440, loc_y + 80)
    links.new(norm_t.outputs["Vector"], wt.inputs[0])
    links.new(sx.outputs["Value"], wt.inputs["Scale"])

    wb = nodes.new("ShaderNodeVectorMath")
    wb.operation = "SCALE"
    wb.location = (loc_x + 440, loc_y - 40)
    links.new(bitangent.outputs["Vector"], wb.inputs[0])
    links.new(sy.outputs["Value"], wb.inputs["Scale"])

    wn = nodes.new("ShaderNodeVectorMath")
    wn.operation = "SCALE"
    wn.location = (loc_x + 440, loc_y - 160)
    links.new(base_norm_sock, wn.inputs[0])
    links.new(tz_safe.outputs["Value"], wn.inputs["Scale"])

    add_tb = nodes.new("ShaderNodeVectorMath")
    add_tb.operation = "ADD"
    add_tb.location = (loc_x + 620, loc_y + 40)
    links.new(wt.outputs["Vector"], add_tb.inputs[0])
    links.new(wb.outputs["Vector"], add_tb.inputs[1])

    add_tbn = nodes.new("ShaderNodeVectorMath")
    add_tbn.operation = "ADD"
    add_tbn.location = (loc_x + 780, loc_y)
    links.new(add_tb.outputs["Vector"], add_tbn.inputs[0])
    links.new(wn.outputs["Vector"], add_tbn.inputs[1])

    world_n = nodes.new("ShaderNodeVectorMath")
    world_n.operation = "NORMALIZE"
    world_n.location = (loc_x + 940, loc_y)
    links.new(add_tbn.outputs["Vector"], world_n.inputs[0])
    return world_n.outputs["Vector"]


def _build_decal_core_tree(
    name: str,
    mode: str,
    empty: bpy.types.Object,
    props,
) -> bpy.types.ShaderNodeTree:
    """Build an ultra-lightweight BP Decal ShaderNodeTree with bounded Z & normal-angle culling."""
    nt = bpy.data.node_groups.new(name, "ShaderNodeTree")
    nt["bp_is_decal"] = True
    nt["bp_decal_mode"] = mode
    nt["bp_projector_name"] = empty.name

    nodes = nt.nodes
    links = nt.links

    gin = nodes.new("NodeGroupInput")
    gin.name = "Group Input"
    gin.location = (-1200, 0)
    gout = nodes.new("NodeGroupOutput")
    gout.name = "Group Output"
    gout.location = (800, 0)

    default_depth = props.decal_default_depth if props else 0.5
    default_angle_deg = float(np.degrees(props.decal_default_angle_limit)) if props else 80.0
    facing_map = {"FRONT": 0.0, "BOTH": 1.0, "BACK": 2.0}
    default_facing = facing_map.get(props.decal_default_facing if props else "FRONT", 0.0)

    # Outputs
    if mode == "NORMAL":
        _add_socket(nt, "Normal", "OUTPUT", "NodeSocketVector")
        _add_socket(nt, "Color", "OUTPUT", "NodeSocketColor")
        _add_socket(nt, "Mask", "OUTPUT", "NodeSocketFloat")
    elif mode == "PBR":
        _add_socket(nt, "Color", "OUTPUT", "NodeSocketColor")
        _add_socket(nt, "Metallic", "OUTPUT", "NodeSocketFloat")
        _add_socket(nt, "Roughness", "OUTPUT", "NodeSocketFloat")
        _add_socket(nt, "Normal", "OUTPUT", "NodeSocketVector")
        _add_socket(nt, "Height", "OUTPUT", "NodeSocketFloat")
        _add_socket(nt, "Mask", "OUTPUT", "NodeSocketFloat")
    elif mode == "WORN":
        _add_socket(nt, "Color", "OUTPUT", "NodeSocketColor")
        _add_socket(nt, "Mask", "OUTPUT", "NodeSocketFloat")
        _add_socket(nt, "Worn Edges", "OUTPUT", "NodeSocketFloat")
    else:  # BASIC
        _add_socket(nt, "Color", "OUTPUT", "NodeSocketColor")
        _add_socket(nt, "Mask", "OUTPUT", "NodeSocketFloat")

    # Core Inputs
    _add_socket(nt, "Mask", "INPUT", "NodeSocketFloat", default=1.0, min_val=0.0, max_val=1.0)
    _add_socket(nt, "Depth Front", "INPUT", "NodeSocketFloat", default=default_depth, min_val=0.0, max_val=10.0)
    _add_socket(nt, "Depth Back", "INPUT", "NodeSocketFloat", default=default_depth, min_val=0.0, max_val=10.0)
    _add_socket(nt, "Depth Fade", "INPUT", "NodeSocketFloat", default=0.02, min_val=0.0, max_val=2.0)

    cull_panel = nt.interface.new_panel("Backface & Angle Culling", default_closed=False)
    _add_socket(
        nt,
        "Facing Mode (0:Front 1:Both 2:Back)",
        "INPUT",
        "NodeSocketFloat",
        default=default_facing,
        min_val=0.0,
        max_val=2.0,
        parent=cull_panel,
    )
    _add_socket(nt, "Angle Limit", "INPUT", "NodeSocketFloat", default=default_angle_deg, min_val=0.0, max_val=90.0, parent=cull_panel)
    _add_socket(nt, "Angle Feather", "INPUT", "NodeSocketFloat", default=10.0, min_val=0.0, max_val=45.0, parent=cull_panel)

    if mode in {"NORMAL", "PBR"}:
        _add_socket(nt, "Normal Stack", "INPUT", "NodeSocketVector", default=(0.0, 0.0, 0.0))
        _add_socket(nt, "Normal Strength", "INPUT", "NodeSocketFloat", default=1.0, min_val=0.0, max_val=5.0)
    if mode == "WORN":
        worn_panel = nt.interface.new_panel("Worn Edges", default_closed=False)
        _add_socket(nt, "Wear Amount", "INPUT", "NodeSocketFloat", default=0.5, min_val=0.0, max_val=1.0, parent=worn_panel)
        _add_socket(nt, "Wear Scale", "INPUT", "NodeSocketFloat", default=12.0, min_val=0.1, max_val=200.0, parent=worn_panel)
        _add_socket(nt, "Wear Seed", "INPUT", "NodeSocketFloat", default=0.0, min_val=-100.0, max_val=100.0, parent=worn_panel)

    # 1. Object Texture Coordinates -> U=X+0.5, V=Y+0.5 (UV chain), raw Object Z (depth clip)
    tex_coord = nodes.new("ShaderNodeTexCoord")
    tex_coord.name = "BP_TexCoord"
    tex_coord.object = empty
    tex_coord.location = (-1050, 320)

    sep_raw = nodes.new("ShaderNodeSeparateXYZ")
    sep_raw.name = "BP_SepZ_Raw"
    sep_raw.location = (-800, -240)
    links.new(tex_coord.outputs["Object"], sep_raw.inputs["Vector"])

    # UV coordinate chain passes through BP_Coord_In so Array/Symmetry/Circular never corrupt Z depth
    coord_reroute = nodes.new("NodeReroute")
    coord_reroute.name = "BP_Coord_In"
    coord_reroute.location = (-900, 320)
    links.new(tex_coord.outputs["Object"], coord_reroute.inputs[0])

    sep = nodes.new("ShaderNodeSeparateXYZ")
    sep.name = "BP_SepXYZ"
    sep.location = (-750, 320)
    links.new(coord_reroute.outputs[0], sep.inputs["Vector"])

    add_u = nodes.new("ShaderNodeMath")
    add_u.operation = "ADD"
    add_u.inputs[1].default_value = 0.5
    add_u.location = (-580, 420)
    links.new(sep.outputs["X"], add_u.inputs[0])

    add_v = nodes.new("ShaderNodeMath")
    add_v.operation = "ADD"
    add_v.inputs[1].default_value = 0.5
    add_v.location = (-580, 260)
    links.new(sep.outputs["Y"], add_v.inputs[0])

    comb_uv = nodes.new("ShaderNodeCombineXYZ")
    comb_uv.name = "BP_UV_Out"
    comb_uv.location = (-380, 340)
    links.new(add_u.outputs["Value"], comb_uv.inputs["X"])
    links.new(add_v.outputs["Value"], comb_uv.inputs["Y"])

    # XY Bounds [0..1] check (|X| < 0.5 and |Y| < 0.5)
    abs_x = nodes.new("ShaderNodeMath")
    abs_x.operation = "ABSOLUTE"
    abs_x.location = (-580, 80)
    links.new(sep.outputs["X"], abs_x.inputs[0])

    lt_x = nodes.new("ShaderNodeMath")
    lt_x.operation = "LESS_THAN"
    lt_x.inputs[1].default_value = 0.5
    lt_x.location = (-400, 80)
    links.new(abs_x.outputs["Value"], lt_x.inputs[0])

    abs_y = nodes.new("ShaderNodeMath")
    abs_y.operation = "ABSOLUTE"
    abs_y.location = (-580, -60)
    links.new(sep.outputs["Y"], abs_y.inputs[0])

    lt_y = nodes.new("ShaderNodeMath")
    lt_y.operation = "LESS_THAN"
    lt_y.inputs[1].default_value = 0.5
    lt_y.location = (-400, -60)
    links.new(abs_y.outputs["Value"], lt_y.inputs[0])

    xy_box = nodes.new("ShaderNodeMath")
    xy_box.operation = "MULTIPLY"
    xy_box.location = (-220, 20)
    links.new(lt_x.outputs["Value"], xy_box.inputs[0])
    links.new(lt_y.outputs["Value"], xy_box.inputs[1])

    # 2. Two-Sided Bounded Z Clip (-Depth Back <= Z <= +Depth Front)
    safe_fade = nodes.new("ShaderNodeMath")
    safe_fade.operation = "MAXIMUM"
    safe_fade.inputs[1].default_value = 0.0001
    safe_fade.location = (-580, -240)
    links.new(gin.outputs["Depth Fade"], safe_fade.inputs[0])

    front_min = nodes.new("ShaderNodeMath")
    front_min.operation = "SUBTRACT"
    front_min.location = (-400, -200)
    links.new(gin.outputs["Depth Front"], front_min.inputs[0])
    links.new(safe_fade.outputs["Value"], front_min.inputs[1])

    front_mr = nodes.new("ShaderNodeMapRange")
    front_mr.clamp = True
    front_mr.inputs["To Min"].default_value = 1.0
    front_mr.inputs["To Max"].default_value = 0.0
    front_mr.location = (-220, -200)
    links.new(sep_raw.outputs["Z"], front_mr.inputs["Value"])
    links.new(front_min.outputs["Value"], front_mr.inputs["From Min"])
    links.new(gin.outputs["Depth Front"], front_mr.inputs["From Max"])

    back_neg = nodes.new("ShaderNodeMath")
    back_neg.operation = "MULTIPLY"
    back_neg.inputs[1].default_value = -1.0
    back_neg.location = (-580, -400)
    links.new(gin.outputs["Depth Back"], back_neg.inputs[0])

    back_max = nodes.new("ShaderNodeMath")
    back_max.operation = "ADD"
    back_max.location = (-400, -400)
    links.new(back_neg.outputs["Value"], back_max.inputs[0])
    links.new(safe_fade.outputs["Value"], back_max.inputs[1])

    back_mr = nodes.new("ShaderNodeMapRange")
    back_mr.clamp = True
    back_mr.inputs["To Min"].default_value = 0.0
    back_mr.inputs["To Max"].default_value = 1.0
    back_mr.location = (-220, -400)
    links.new(sep_raw.outputs["Z"], back_mr.inputs["Value"])
    links.new(back_neg.outputs["Value"], back_mr.inputs["From Min"])
    links.new(back_max.outputs["Value"], back_mr.inputs["From Max"])

    z_box = nodes.new("ShaderNodeMath")
    z_box.operation = "MULTIPLY"
    z_box.location = (-20, -300)
    links.new(front_mr.outputs["Result"], z_box.inputs[0])
    links.new(back_mr.outputs["Result"], z_box.inputs[1])

    box_mask = nodes.new("ShaderNodeMath")
    box_mask.operation = "MULTIPLY"
    box_mask.location = (160, -140)
    links.new(xy_box.outputs["Value"], box_mask.inputs[0])
    links.new(z_box.outputs["Value"], box_mask.inputs[1])

    # 3. Normal Angle / Backface Culling via Exact Inverse-Transpose Projector Normal
    # Compute normalized (ColX x ColY) signed by det sign dot((ColX x ColY), ColZ)
    # so parent non-uniform scales & mirrors track the deformed projection plane normal exactly.
    col_x = nodes.new("ShaderNodeCombineXYZ")
    col_x.name = "BP_Proj_ColX"
    col_x.inputs[0].default_value = 1.0
    col_x.location = (-1050, -600)

    col_y = nodes.new("ShaderNodeCombineXYZ")
    col_y.name = "BP_Proj_ColY"
    col_y.inputs[1].default_value = 1.0
    col_y.location = (-1050, -760)

    col_z = nodes.new("ShaderNodeCombineXYZ")
    col_z.name = "BP_Proj_ColZ"
    col_z.inputs[2].default_value = 1.0
    col_z.location = (-1050, -920)
    wire_projector_drivers(nt, empty)

    cross_xy = nodes.new("ShaderNodeVectorMath")
    cross_xy.operation = "CROSS_PRODUCT"
    cross_xy.location = (-860, -640)
    links.new(col_x.outputs["Vector"], cross_xy.inputs[0])
    links.new(col_y.outputs["Vector"], cross_xy.inputs[1])

    det_dot = nodes.new("ShaderNodeVectorMath")
    det_dot.operation = "DOT_PRODUCT"
    det_dot.location = (-860, -820)
    links.new(cross_xy.outputs["Vector"], det_dot.inputs[0])
    links.new(col_z.outputs["Vector"], det_dot.inputs[1])

    is_neg_det = nodes.new("ShaderNodeMath")
    is_neg_det.operation = "LESS_THAN"
    is_neg_det.inputs[1].default_value = 0.0
    is_neg_det.location = (-700, -820)
    links.new(det_dot.outputs["Value"], is_neg_det.inputs[0])

    sign_mix = nodes.new("ShaderNodeMix")
    sign_mix.data_type = "FLOAT"
    sign_mix.clamp_factor = True
    sign_mix.location = (-700, -660)
    sf, sa, sb, s_sign = mix_sockets(sign_mix)
    sa.default_value = 1.0
    sb.default_value = -1.0
    links.new(is_neg_det.outputs["Value"], sf)

    flip_vec = nodes.new("ShaderNodeVectorMath")
    flip_vec.operation = "SCALE"
    flip_vec.location = (-540, -640)
    links.new(cross_xy.outputs["Vector"], flip_vec.inputs[0])
    links.new(s_sign, flip_vec.inputs["Scale"])

    norm_proj = nodes.new("ShaderNodeVectorMath")
    norm_proj.name = "BP_Projector_Normal"
    norm_proj.operation = "NORMALIZE"
    norm_proj.location = (-540, -780)
    links.new(flip_vec.outputs["Vector"], norm_proj.inputs[0])

    geom = nodes.new("ShaderNodeNewGeometry")
    geom.location = (-540, -940)

    dot = nodes.new("ShaderNodeVectorMath")
    dot.operation = "DOT_PRODUCT"
    dot.location = (-360, -720)
    links.new(geom.outputs["Normal"], dot.inputs[0])
    links.new(norm_proj.outputs["Vector"], dot.inputs[1])

    neg_dot = nodes.new("ShaderNodeMath")
    neg_dot.operation = "MULTIPLY"
    neg_dot.inputs[1].default_value = -1.0
    neg_dot.location = (-220, -760)
    links.new(dot.outputs["Value"], neg_dot.inputs[0])

    facing_sock = gin.outputs["Facing Mode (0:Front 1:Both 2:Back)"]
    is_back = nodes.new("ShaderNodeMath")
    is_back.operation = "GREATER_THAN"
    is_back.inputs[1].default_value = 1.5
    is_back.location = (-220, -600)
    links.new(facing_sock, is_back.inputs[0])

    sel_dot = nodes.new("ShaderNodeMix")
    sel_dot.data_type = "FLOAT"
    sel_dot.clamp_factor = True
    sel_dot.location = (-20, -680)
    sf, sa, sb, s_out = mix_sockets(sel_dot)
    links.new(is_back.outputs["Value"], sf)
    links.new(dot.outputs["Value"], sa)
    links.new(neg_dot.outputs["Value"], sb)

    # Convert Angle Limit & Angle Feather (deg) to cosine bounds
    rad_limit = nodes.new("ShaderNodeMath")
    rad_limit.operation = "RADIANS"
    rad_limit.location = (-400, -940)
    links.new(gin.outputs["Angle Limit"], rad_limit.inputs[0])

    cos_limit = nodes.new("ShaderNodeMath")
    cos_limit.operation = "COSINE"
    cos_limit.location = (-220, -940)
    links.new(rad_limit.outputs["Value"], cos_limit.inputs[0])

    ang_sub = nodes.new("ShaderNodeMath")
    ang_sub.operation = "SUBTRACT"
    ang_sub.location = (-580, -1080)
    links.new(gin.outputs["Angle Limit"], ang_sub.inputs[0])
    links.new(gin.outputs["Angle Feather"], ang_sub.inputs[1])

    ang_clamp = nodes.new("ShaderNodeMath")
    ang_clamp.operation = "MAXIMUM"
    ang_clamp.inputs[1].default_value = 0.0
    ang_clamp.location = (-400, -1080)
    links.new(ang_sub.outputs["Value"], ang_clamp.inputs[0])

    rad_inner = nodes.new("ShaderNodeMath")
    rad_inner.operation = "RADIANS"
    rad_inner.location = (-220, -1080)
    links.new(ang_clamp.outputs["Value"], rad_inner.inputs[0])

    cos_inner = nodes.new("ShaderNodeMath")
    cos_inner.operation = "COSINE"
    cos_inner.location = (-40, -1080)
    links.new(rad_inner.outputs["Value"], cos_inner.inputs[0])

    cos_min_eps = nodes.new("ShaderNodeMath")
    cos_min_eps.operation = "ADD"
    cos_min_eps.inputs[1].default_value = 0.0001
    cos_min_eps.location = (-40, -940)
    links.new(cos_limit.outputs["Value"], cos_min_eps.inputs[0])

    cos_inner_safe = nodes.new("ShaderNodeMath")
    cos_inner_safe.operation = "MAXIMUM"
    cos_inner_safe.location = (120, -1020)
    links.new(cos_inner.outputs["Value"], cos_inner_safe.inputs[0])
    links.new(cos_min_eps.outputs["Value"], cos_inner_safe.inputs[1])

    angle_mr = nodes.new("ShaderNodeMapRange")
    angle_mr.clamp = True
    angle_mr.inputs["To Min"].default_value = 0.0
    angle_mr.inputs["To Max"].default_value = 1.0
    angle_mr.location = (280, -760)
    links.new(s_out, angle_mr.inputs["Value"])
    links.new(cos_limit.outputs["Value"], angle_mr.inputs["From Min"])
    links.new(cos_inner_safe.outputs["Value"], angle_mr.inputs["From Max"])

    is_both = nodes.new("ShaderNodeMath")
    is_both.operation = "COMPARE"
    is_both.inputs[1].default_value = 1.0
    is_both.inputs[2].default_value = 0.4
    is_both.location = (280, -560)
    links.new(facing_sock, is_both.inputs[0])

    facing_mix = nodes.new("ShaderNodeMix")
    facing_mix.data_type = "FLOAT"
    facing_mix.clamp_factor = True
    facing_mix.location = (460, -640)
    ff, fa, fb, facing_out = mix_sockets(facing_mix)
    fb.default_value = 1.0
    links.new(is_both.outputs["Value"], ff)
    links.new(angle_mr.outputs["Result"], fa)

    # Combine Box Mask * Facing Mask * Input Mask
    box_x_face = nodes.new("ShaderNodeMath")
    box_x_face.operation = "MULTIPLY"
    box_x_face.location = (460, -240)
    links.new(box_mask.outputs["Value"], box_x_face.inputs[0])
    links.new(facing_out, box_x_face.inputs[1])

    region_mask = nodes.new("ShaderNodeMath")
    region_mask.operation = "MULTIPLY"
    region_mask.use_clamp = True
    region_mask.location = (620, -240)
    links.new(box_x_face.outputs["Value"], region_mask.inputs[0])
    links.new(gin.outputs["Mask"], region_mask.inputs[1])

    # 4. Mode-specific Image Texture nodes
    if mode == "PBR":
        tex_defs = [
            ("Color_Tex", "Color", 420),
            ("Metallic_Tex", "Metallic", 220),
            ("Roughness_Tex", "Roughness", 20),
            ("Normal_Tex", "Normal", -180),
            ("Height_Tex", "Height", -380),
            ("Alpha_Tex", "Alpha", -580),
        ]
        tex_nodes: dict[str, bpy.types.ShaderNodeTexImage] = {}
        for tname, lbl, ty in tex_defs:
            tn = nodes.new("ShaderNodeTexImage")
            tn.name = tname
            tn.label = lbl
            tn.extension = "CLIP"
            tn.location = (-120, ty)
            links.new(comb_uv.outputs["Vector"], tn.inputs["Vector"])
            tex_nodes[tname] = tn

        links.new(tex_nodes["Color_Tex"].outputs["Color"], gout.inputs["Color"])
        links.new(tex_nodes["Metallic_Tex"].outputs["Color"], gout.inputs["Metallic"])
        links.new(tex_nodes["Roughness_Tex"].outputs["Color"], gout.inputs["Roughness"])
        links.new(tex_nodes["Height_Tex"].outputs["Color"], gout.inputs["Height"])

        alpha_mul = nodes.new("ShaderNodeMath")
        alpha_mul.name = "BP_Alpha_Mul"
        alpha_mul.operation = "MULTIPLY"
        alpha_mul.use_clamp = True
        alpha_mul.location = (660, -100)
        links.new(tex_nodes["Alpha_Tex"].outputs["Color"], alpha_mul.inputs[0])
        links.new(region_mask.outputs["Value"], alpha_mul.inputs[1])
        links.new(alpha_mul.outputs["Value"], gout.inputs["Mask"])

        base_norm = _add_normal_fallback(nt, gin.outputs["Normal Stack"], loc_x=160.0, loc_y=-420.0)
        proj_norm_out = _build_projector_normal_map(
            nt,
            tex_nodes["Normal_Tex"].outputs["Color"],
            gin.outputs["Normal Strength"],
            base_norm,
            col_x.outputs["Vector"],
            col_y.outputs["Vector"],
            loc_x=220.0,
            loc_y=-180.0,
        )

        norm_mix = nodes.new("ShaderNodeMix")
        norm_mix.name = "BP_Normal_Mix"
        norm_mix.data_type = "VECTOR"
        norm_mix.clamp_factor = True
        norm_mix.location = (1280, -180)
        nf, na, nb, nr = mix_sockets(norm_mix)
        links.new(alpha_mul.outputs["Value"], nf)
        links.new(base_norm, na)
        links.new(proj_norm_out, nb)
        links.new(nr, gout.inputs["Normal"])

    else:
        img_tex = nodes.new("ShaderNodeTexImage")
        img_tex.name = "Image Texture"
        img_tex.extension = "CLIP"
        img_tex.location = (-120, 320)
        links.new(comb_uv.outputs["Vector"], img_tex.inputs["Vector"])

        alpha_mul = nodes.new("ShaderNodeMath")
        alpha_mul.name = "BP_Alpha_Mul"
        alpha_mul.operation = "MULTIPLY"
        alpha_mul.use_clamp = True
        alpha_mul.location = (460, 80)
        links.new(img_tex.outputs["Alpha"], alpha_mul.inputs[0])
        links.new(region_mask.outputs["Value"], alpha_mul.inputs[1])

        if mode == "WORN":
            grad_tex = nodes.new("ShaderNodeTexImage")
            grad_tex.name = "Edge_Gradient"
            grad_tex.extension = "CLIP"
            grad_tex.location = (-120, 40)
            links.new(comb_uv.outputs["Vector"], grad_tex.inputs["Vector"])

            noise = nodes.new("ShaderNodeTexNoise")
            noise.noise_dimensions = "4D"
            noise.location = (-120, -160)
            links.new(comb_uv.outputs["Vector"], noise.inputs["Vector"])
            links.new(gin.outputs["Wear Scale"], noise.inputs["Scale"])
            links.new(gin.outputs["Wear Seed"], noise.inputs["W"])

            # Wear subtracts noisy gradient near borders where Edge_Gradient < Wear Amount
            sub_wear = nodes.new("ShaderNodeMath")
            sub_wear.operation = "SUBTRACT"
            sub_wear.location = (160, 40)
            links.new(grad_tex.outputs["Color"], sub_wear.inputs[0])
            links.new(noise.outputs["Fac"], sub_wear.inputs[1])

            wear_clamp = nodes.new("ShaderNodeMath")
            wear_clamp.operation = "MAXIMUM"
            wear_clamp.location = (160, -100)
            links.new(gin.outputs["Wear Amount"], wear_clamp.inputs[0])
            wear_clamp.inputs[1].default_value = 1e-4

            wear_th = nodes.new("ShaderNodeMapRange")
            wear_th.clamp = True
            wear_th.location = (320, 40)
            links.new(sub_wear.outputs["Value"], wear_th.inputs["Value"])
            links.new(wear_clamp.outputs["Value"], wear_th.inputs["From Max"])

            wear_enable = nodes.new("ShaderNodeMapRange")
            wear_enable.clamp = True
            wear_enable.inputs["From Min"].default_value = 0.0
            wear_enable.inputs["From Max"].default_value = 0.02
            wear_enable.inputs["To Min"].default_value = 0.0
            wear_enable.inputs["To Max"].default_value = 1.0
            wear_enable.location = (320, -140)
            links.new(gin.outputs["Wear Amount"], wear_enable.inputs["Value"])

            wear_factor = nodes.new("ShaderNodeMix")
            wear_factor.data_type = "FLOAT"
            wear_factor.clamp_factor = True
            wear_factor.location = (470, 40)
            wf_f, wf_a, wf_b, wf_r = mix_sockets(wear_factor)
            links.new(wear_enable.outputs["Result"], wf_f)
            wf_a.default_value = 1.0
            links.new(wear_th.outputs["Result"], wf_b)

            worn_mask = nodes.new("ShaderNodeMath")
            worn_mask.operation = "MULTIPLY"
            worn_mask.use_clamp = True
            worn_mask.location = (620, 80)
            links.new(alpha_mul.outputs["Value"], worn_mask.inputs[0])
            links.new(wf_r, worn_mask.inputs[1])

            links.new(img_tex.outputs["Color"], gout.inputs["Color"])
            links.new(worn_mask.outputs["Value"], gout.inputs["Mask"])
            links.new(wf_r, gout.inputs["Worn Edges"])

        elif mode == "NORMAL":
            base_norm = _add_normal_fallback(nt, gin.outputs["Normal Stack"], loc_x=160.0, loc_y=-100.0)
            proj_norm_out = _build_projector_normal_map(
                nt,
                img_tex.outputs["Color"],
                gin.outputs["Normal Strength"],
                base_norm,
                col_x.outputs["Vector"],
                col_y.outputs["Vector"],
                loc_x=180.0,
                loc_y=280.0,
            )

            norm_mix = nodes.new("ShaderNodeMix")
            norm_mix.name = "BP_Normal_Mix"
            norm_mix.data_type = "VECTOR"
            norm_mix.clamp_factor = True
            norm_mix.location = (1260, 220)
            nf, na, nb, nr = mix_sockets(norm_mix)
            links.new(alpha_mul.outputs["Value"], nf)
            links.new(base_norm, na)
            links.new(proj_norm_out, nb)

            links.new(nr, gout.inputs["Normal"])
            links.new(img_tex.outputs["Color"], gout.inputs["Color"])
            links.new(alpha_mul.outputs["Value"], gout.inputs["Mask"])
        else:  # BASIC
            links.new(img_tex.outputs["Color"], gout.inputs["Color"])
            links.new(alpha_mul.outputs["Value"], gout.inputs["Mask"])

    return nt


_PBR_META_TOKENS = {
    "1k", "2k", "4k", "8k", "16k",
    "8bit", "16bit", "32bit",
    "udim", "srgb", "linear", "raw",
    "gl", "dx", "opengl", "directx",
    "map", "tex", "texture",
}

_PBR_EXACT_ROLE_TOKENS: tuple[tuple[str, set[str]], ...] = (
    ("normal", {"normal", "nor", "nrm", "nrml", "norm"}),
    ("roughness", {"roughness", "rough", "rgh"}),
    ("metallic", {"metallic", "metalness", "metal", "mtl"}),
    ("base_color", {"basecolor", "albedo", "diffuse", "diff", "col", "color"}),
    ("height", {"displacement", "displace", "disp", "dsp", "height", "heightmap", "bump"}),
    ("alpha", {"alpha", "opacity", "mask"}),
)


def _tokenize_map_stem(filename: str) -> list[str]:
    stem = Path(filename).stem
    # Split camelCase / PascalCase boundaries before punctuation tokenization
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", stem)
    return [tok for tok in re.split(r"[^a-z0-9]+", spaced.lower()) if tok]


def _detect_pbr_map_role(filename: str) -> str | None:
    raw_tokens = _tokenize_map_stem(filename)
    tokens = [
        tok for tok in raw_tokens
        if tok not in _PBR_META_TOKENS and not tok.isdigit()
    ] or raw_tokens

    # Inspect right-to-left so trailing role suffixes win over leading material prefixes (e.g. metal_panel_roughness)
    for idx in range(len(tokens) - 1, -1, -1):
        tok = tokens[idx]
        if idx > 0 and tokens[idx - 1] == "base" and tok in {"color", "col"}:
            return "base_color"
        for role, kws in _PBR_EXACT_ROLE_TOKENS:
            if tok in kws:
                return role

    for tok in reversed(tokens):
        for role, kws in _PBR_EXACT_ROLE_TOKENS:
            if any(len(kw) >= 4 and (tok.endswith(kw) or tok == kw) for kw in kws):
                return role
    return None


def create_decal_from_operator(
    context: bpy.types.Context,
    mode: str = "BASIC",
    filepath: str = "",
    files=None,
    reuse_active_empty: bool = False,
    operator=None,
    *,
    smart_size: bool = False,
    auto_wire: bool = True,
) -> bool:
    """Create a next-gen BP Decal node + BP_Decals projector Empty cleanly."""
    mat = get_active_material(context)
    if mat is None:
        popup_message(["Select an object with an active material before adding a decal."], icon="INFO")
        return False

    tree = get_edit_node_tree(context) or ensure_material_node_tree(mat)
    if tree is None:
        return False

    parent_obj = getattr(context, "active_object", None)
    if parent_obj is not None and parent_obj.type != "MESH":
        parent_obj = None

    previous = tree.nodes.active if tree.nodes.active and tree.nodes.active.select else None
    props = get_scene_props(context)

    if mode == "PROCEDURAL":
        selected = get_selected_nodes(tree)
        if not selected or selected[0].type != "GROUP" or selected[0].node_tree is None:
            popup_message(["Select a procedural decal node first."], icon="INFO")
            return False
        dnode = selected[0]
        dnode.node_tree = dnode.node_tree.copy()
        _clone_projector_subtrees(dnode.node_tree)
        empty = create_projector_empty(
            context,
            _sanitize_name(f"Decal_{mat.name}_{dnode.name}"),
            parent_obj=parent_obj, smart_size=smart_size,
        )
        rebind_decal_projector(dnode, empty)
        return True

    if not filepath:
        return False

    aspect = 1.0
    loaded_img = None
    pbr_images: dict[str, bpy.types.Image] = {}
    pbr_role_warnings: list[str] = []

    if mode == "PBR":
        dir_path = Path(filepath).parent
        file_list = [dir_path / f.name for f in files] if files and len(files) > 0 else [Path(filepath)]
        before_im_ptrs = {im.as_pointer() for im in bpy.data.images}
        try:
            for fp in file_list:
                role = _detect_pbr_map_role(fp.name)
                if role is None:
                    pbr_role_warnings.append(f"Unrecognized PBR role skipped: {fp.name}")
                    continue
                if role in pbr_images:
                    pbr_role_warnings.append(
                        f"Duplicate PBR role '{role}': kept '{pbr_images[role].name}', ignored '{fp.name}'"
                    )
                    continue
                im = _load_decal_image(str(fp), "sRGB" if role == "base_color" else "Non-Color")
                pbr_images[role] = im
        except (RuntimeError, OSError) as exc:
            for im in list(pbr_images.values()):
                if im.as_pointer() not in before_im_ptrs and im.name in bpy.data.images and im.users == 0:
                    bpy.data.images.remove(im, do_unlink=True)
            if operator is not None:
                operator.report({"ERROR"}, f"Could not load decal image: {exc}")
            return False
        if pbr_role_warnings:
            msg = "; ".join(pbr_role_warnings)
            if operator is not None:
                operator.report({"WARNING"}, msg)
        if not pbr_images:
            if not pbr_role_warnings and operator is not None:
                operator.report({"WARNING"}, "No recognized PBR map roles found.")
            return False
        ref_img = pbr_images.get("base_color") or next(iter(pbr_images.values()), None)
        if ref_img is not None and ref_img.size[0] > 0 and ref_img.size[1] > 0:
            aspect = ref_img.size[0] / ref_img.size[1]
        stem_label = Path(filepath).stem
    else:
        try:
            loaded_img = _load_decal_image(filepath, "Non-Color" if mode == "NORMAL" else "sRGB")
        except (RuntimeError, OSError) as exc:
            if operator is not None:
                operator.report({"ERROR"}, f"Could not load decal image: {exc}")
            return False
        if loaded_img.size[0] > 0 and loaded_img.size[1] > 0:
            aspect = loaded_img.size[0] / loaded_img.size[1]
        stem_label = Path(filepath).stem

    # Determine projector Empty
    empty = None
    if reuse_active_empty:
        sel_nodes = get_selected_nodes(tree)
        if sel_nodes:
            empty = get_decal_projector(sel_nodes[0])
    if empty is None:
        empty_name = _sanitize_name(f"Decal_{mat.name}_{stem_label}")
        empty = create_projector_empty(context, empty_name, parent_obj=parent_obj, aspect_ratio=aspect, smart_size=smart_size)

    nt = _build_decal_core_tree(f"BP Decal {stem_label}", mode, empty, props)

    if mode == "PBR":
        role_node_map = {
            "base_color": "Color_Tex",
            "metallic": "Metallic_Tex",
            "roughness": "Roughness_Tex",
            "normal": "Normal_Tex",
            "height": "Height_Tex",
            "alpha": "Alpha_Tex",
        }
        for role, node_name in role_node_map.items():
            if role in pbr_images and node_name in nt.nodes:
                nt.nodes[node_name].image = pbr_images[role]
        # When no dedicated Normal map is provided, pass base normal cleanly instead of empty Normal_Tex
        if "normal" not in pbr_images and "BP_Normal_Mix" in nt.nodes:
            nmix = nt.nodes["BP_Normal_Mix"]
            _f, na, _b, _r = mix_sockets(nmix)
            if na.is_linked and "Normal" in nt.nodes["Group Output"].inputs:
                base_n_sock = na.links[0].from_socket
                gout_norm_in = nt.nodes["Group Output"].inputs["Normal"]
                for lk in list(gout_norm_in.links):
                    nt.links.remove(lk)
                nt.links.new(base_n_sock, gout_norm_in)
        # Fall back to Base Color's Alpha or full opacity (1.0) when no Alpha map is provided
        if "alpha" not in pbr_images and "BP_Alpha_Mul" in nt.nodes:
            alpha_mul = nt.nodes["BP_Alpha_Mul"]
            for lk in list(alpha_mul.inputs[0].links):
                nt.links.remove(lk)
            if "base_color" in pbr_images and "Color_Tex" in nt.nodes:
                nt.links.new(nt.nodes["Color_Tex"].outputs["Alpha"], alpha_mul.inputs[0])
            else:
                alpha_mul.inputs[0].default_value = 1.0
    else:
        if "Image Texture" in nt.nodes and loaded_img is not None:
            nt.nodes["Image Texture"].image = loaded_img
        if mode == "WORN" and "Edge_Gradient" in nt.nodes:
            grad_img = create_packed_worn_edge_gradient(filepath)
            if grad_img is not None:
                grad_img.colorspace_settings.name = "Non-Color"
                nt.nodes["Edge_Gradient"].image = grad_img

    deselect_nodes(tree.nodes)
    gnode = tree.nodes.new("ShaderNodeGroup")
    gnode.node_tree = nt
    gnode.name = _sanitize_name(f"Decal_{stem_label}")
    gnode.label = f"Decal: {stem_label}"
    gnode.location = get_node_editor_center(context, gnode)
    if auto_wire and previous is not None:
        from .connections import wire_decal_after_add

        wire_decal_after_add(tree, gnode, previous)
        deselect_nodes(tree.nodes)
    gnode.select = True
    tree.nodes.active = gnode
    return True


def select_projector_for_node(context: bpy.types.Context, node_name: str = "") -> bool:
    """Select the projector Empty corresponding to the named or active Decal node."""
    tree = get_edit_node_tree(context, allow_linked=True)
    if tree is None:
        return False
    node = tree.nodes.get(node_name) if node_name else tree.nodes.active
    empty = get_decal_projector(node)
    if empty is None:
        return False

    scn = getattr(context, "scene", None)
    if scn is not None and empty.name not in scn.objects:
        col = ensure_decal_collection(scn)
        if empty.name not in col.objects:
            col.objects.link(empty)
    decal_col = get_decal_collection(scn)
    if decal_col is not None and decal_col.hide_viewport:
        decal_col.hide_viewport = False

    if context.view_layer is None or empty.name not in context.view_layer.objects:
        return False
    for obj in context.selected_objects:
        obj.select_set(False)
    empty.hide_set(False)
    empty.select_set(True)
    context.view_layer.objects.active = empty
    return True


def _find_decal_node_for_projector(
    root_tree: bpy.types.NodeTree,
    empty_obj: bpy.types.Object,
    visited: set[int] | None = None,
) -> list[tuple[bpy.types.NodeTree, bpy.types.Node]] | None:
    """Recursively locate a Decal node matching empty_obj inside root_tree or child groups."""
    if visited is None:
        visited = set()
    ptr = root_tree.as_pointer()
    if ptr in visited:
        return None
    visited.add(ptr)

    for n in root_tree.nodes:
        if n.type == "GROUP" and n.node_tree is not None:
            if n.node_tree.get("bp_is_decal") and get_decal_projector(n) == empty_obj:
                return [(root_tree, n)]
            sub_chain = _find_decal_node_for_projector(n.node_tree, empty_obj, visited)
            if sub_chain is not None:
                return [(root_tree, n)] + sub_chain
            if is_decal_node(n) and get_decal_projector(n) == empty_obj:
                return [(root_tree, n)]
    return None


def select_node_for_projector(context: bpy.types.Context, empty_name: str = "") -> bool:
    """Identify the matching Decal node first (including nested groups), highlight it, and focus Empty."""
    empty = bpy.data.objects.get(empty_name) if empty_name else getattr(context, "active_object", None)
    if empty is None:
        return False

    # Search materials BEFORE changing active_object (an Empty has no active_material)
    candidate_mats: list[bpy.types.Material] = []
    cur_mat = get_active_material(context)
    if cur_mat is not None:
        candidate_mats.append(cur_mat)
    if empty.parent is not None and empty.parent.type == "MESH":
        for slot in empty.parent.material_slots:
            if slot.material is not None and slot.material not in candidate_mats:
                candidate_mats.append(slot.material)
    for m in bpy.data.materials:
        if m not in candidate_mats:
            candidate_mats.append(m)

    found_mat: bpy.types.Material | None = None
    found_chain: list[tuple[bpy.types.NodeTree, bpy.types.Node]] | None = None
    for mat in candidate_mats:
        if mat is None or mat.node_tree is None:
            continue
        chain = _find_decal_node_for_projector(mat.node_tree, empty)
        if chain is not None:
            found_mat = mat
            found_chain = chain
            break

    if found_mat is None or not found_chain:
        return False

    found_tree, found_node = found_chain[-1]
    deselect_nodes(found_tree.nodes)
    found_node.select = True
    found_tree.nodes.active = found_node

    # Update open Shader Editor path if the decal resides inside nested groups
    if len(found_chain) > 1:
        node_area = find_area(context, "NODE_EDITOR")
        if node_area is not None and node_area.spaces.active is not None:
            sp = node_area.spaces.active
            if getattr(sp, "tree_type", "") == "ShaderNodeTree" and hasattr(sp, "path"):
                try:
                    sp.path.start(found_mat.node_tree)
                    for _parent_t, gnode in found_chain[:-1]:
                        if gnode.node_tree is not None:
                            sp.path.append(gnode.node_tree, node=gnode)
                except (AttributeError, RuntimeError):
                    pass

    in_view_layer = empty.name in context.view_layer.objects
    if in_view_layer:
        for obj in context.selected_objects:
            obj.select_set(False)
        empty.hide_set(False)
        empty.select_set(True)
        context.view_layer.objects.active = empty

    return bool(
        found_node.select
        and found_tree.nodes.active == found_node
        and (
            not in_view_layer
            or (empty.select_get() and context.view_layer.objects.active == empty)
        )
    )


def toggle_decal_visibility(context: bpy.types.Context, empty_name: str = "") -> None:
    """Toggle viewport visibility of one projector Empty or the BP_Decals collection."""
    if empty_name:
        obj = bpy.data.objects.get(empty_name)
        if obj is not None:
            if obj.name in context.view_layer.objects:
                obj.hide_set(not obj.hide_get())
            else:
                obj.hide_viewport = not obj.hide_viewport
        return
    col = get_decal_collection(getattr(context, "scene", None))
    if col is not None:
        col.hide_viewport = not col.hide_viewport


def duplicate_active_decal(context: bpy.types.Context, *, tree=None, source=None, auto_wire=True) -> bool:
    """Duplicate active Decal node along with a cloned projector Empty and updated drivers."""
    tree = tree or get_edit_node_tree(context)
    if tree is None:
        return False
    src_node = source or tree.nodes.active
    if not is_decal_node(src_node):
        return False

    src_empty = get_decal_projector(src_node)
    mat = get_active_material(context)
    mat_name = mat.name if mat else "Mat"
    new_empty = create_projector_empty(
        context,
        _sanitize_name(f"Decal_{mat_name}_{src_node.name}_Copy"),
        parent_obj=src_empty.parent if src_empty else None,
    )
    if src_empty is not None:
        if src_empty.parent is not None:
            new_empty.parent_type = src_empty.parent_type
            if src_empty.parent_bone:
                new_empty.parent_bone = src_empty.parent_bone
            new_empty.matrix_parent_inverse = src_empty.matrix_parent_inverse.copy()
        new_empty.location = src_empty.location.copy()
        new_empty.rotation_mode = src_empty.rotation_mode
        if src_empty.rotation_mode == "QUATERNION":
            new_empty.rotation_quaternion = src_empty.rotation_quaternion.copy()
        elif src_empty.rotation_mode == "AXIS_ANGLE":
            new_empty.rotation_axis_angle = tuple(src_empty.rotation_axis_angle)
        else:
            new_empty.rotation_euler = src_empty.rotation_euler.copy()
        new_empty.scale = src_empty.scale.copy()
        context.view_layer.update()

    new_node = tree.nodes.new("ShaderNodeGroup")
    new_node.node_tree = src_node.node_tree.copy()
    new_node.label = f"{src_node.label or src_node.name} Copy"
    new_node.location = (src_node.location.x + 40.0, src_node.location.y - 40.0)
    for idx, inp in enumerate(src_node.inputs):
        if idx < len(new_node.inputs) and hasattr(inp, "default_value"):
            try:
                new_node.inputs[idx].default_value = inp.default_value
            except (TypeError, AttributeError):
                pass

    _clone_projector_subtrees(new_node.node_tree)
    rebind_decal_projector(new_node, new_empty)
    if auto_wire and "Mask" in src_node.outputs:
        from .connections import wire_decal_after_add

        targets = [link.to_node for output in src_node.outputs for link in output.links]
        targets.extend(other for other in get_selected_nodes(tree) if other not in {src_node, new_node})
        for target in dict.fromkeys(targets):
            if wire_decal_after_add(tree, new_node, target) is not None:
                break
    deselect_nodes(tree.nodes)
    new_node.select = True
    tree.nodes.active = new_node
    return True


def sync_selected_decals(context: bpy.types.Context) -> bool:
    """Point all selected Decal nodes' projectors & drivers to the active Decal node's Empty."""
    tree = get_edit_node_tree(context)
    if tree is None:
        return False
    active_node = tree.nodes.active
    selected = get_selected_nodes(tree)
    if active_node is None or len(selected) < 2:
        return False

    target_empty = get_decal_projector(active_node)
    if target_empty is None:
        return False

    user_counts = build_real_node_group_user_counts()
    candidate_old_trees: set[bpy.types.NodeTree] = set()
    candidate_old_empties: set[bpy.types.Object] = set()

    for node in selected:
        if node == active_node or not is_decal_node(node):
            continue
        prev_nt = node.node_tree
        old_empty = get_decal_projector(node)
        if prev_nt is not None and user_counts.get(prev_nt.as_pointer(), 0) > 1:
            node.node_tree = prev_nt.copy()
            user_counts[prev_nt.as_pointer()] = user_counts.get(prev_nt.as_pointer(), 1) - 1
            if prev_nt.get("bp_is_decal"):
                candidate_old_trees.add(prev_nt)
        _clone_projector_subtrees(node.node_tree)
        rebind_decal_projector(node, target_empty)
        if prev_nt is not None and node.node_tree != prev_nt and prev_nt.get("bp_is_decal"):
            candidate_old_trees.add(prev_nt)
        if (
            old_empty is not None
            and old_empty != target_empty
            and old_empty.type == "EMPTY"
            and bool(old_empty.get("bp_decal_projector"))
        ):
            candidate_old_empties.add(old_empty)

    if candidate_old_trees or candidate_old_empties:
        post_counts = build_real_node_group_user_counts()
        for old_nt in candidate_old_trees:
            try:
                if (
                    old_nt.name in bpy.data.node_groups
                    and old_nt.get("bp_is_decal")
                    and post_counts.get(old_nt.as_pointer(), 0) == 0
                ):
                    old_nt.use_fake_user = False
                    bpy.data.node_groups.remove(old_nt)
            except (ReferenceError, RuntimeError):
                pass
        if candidate_old_empties:
            post_counts = build_real_node_group_user_counts()
            for old_empty in candidate_old_empties:
                try:
                    if not _is_projector_still_used(old_empty, real_counts=post_counts):
                        bpy.data.objects.remove(old_empty, do_unlink=True)
                except (ReferenceError, RuntimeError):
                    pass
    return True


_COORD_MODULES = {
    "ARRAY": ("BP_Module_Array", "Grid Array", "BP Grid Array", (
        ("Array X", "X Count", 1.0, 1.0, 20.0),
        ("Array Y", "Y Count", 1.0, 1.0, 20.0),
        ("Array Scale", "Scale", 1.0, 0.1, 10.0),
    )),
    "SYMMETRY": ("BP_Module_Symmetry", "Symmetry", "BP Symmetry Coords", (
        ("Symmetry Switch", "Symmetry Switch", 1.0, 0.0, 1.0),
        ("Symmetry X", "Symmetry X", 1.0, 0.0, 1.0),
        ("Symmetry Y", "Symmetry Y", 0.0, 0.0, 1.0),
    )),
    "CIRCULAR": ("BP_Module_Circular", "Circular Array", "BP Circular Array", (
        ("Circular Count", "Count", 6.0, 1.0, 64.0),
        ("Circular Radius", "Radius", 0.25, 0.0, 5.0),
        ("Circular Scale", "Scale", 0.5, 0.05, 5.0),
    )),
}


def has_decal_module(node, module: str) -> bool:
    if not is_decal_node(node):
        return False
    name = "BP_Decal_Bump" if module == "BUMP" else _COORD_MODULES[module][0]
    return name in node.node_tree.nodes


def _rebuild_decal_coord_chain(nt):
    coord = nt.nodes.get("BP_Coord_In")
    separator = nt.nodes.get("BP_SepXYZ")
    if coord is None or separator is None:
        return
    previous = coord.outputs[0]
    destinations = []
    for name, _, _, _ in _COORD_MODULES.values():
        module = nt.nodes.get(name)
        if module is not None:
            destinations.append((previous, module.inputs["Coordinates"]))
            previous = module.outputs[0]
    destinations.append((previous, separator.inputs["Vector"]))
    for source, destination in destinations:
        for link in list(destination.links):
            nt.links.remove(link)
        nt.links.new(source, destination)


def _remove_bump_module(nt, bump):
    # The fallback math belongs to this module. Remove only nodes feeding its
    # Normal socket and stop at the interface or at any shared branch.
    pending = [link.from_node for link in bump.inputs["Normal"].links]
    nt.nodes.remove(bump)
    while pending:
        node = pending.pop()
        if not node.get("bp_decal_bump_helper") or any(socket.is_linked for socket in node.outputs):
            continue
        upstream = {link.from_node for socket in node.inputs for link in socket.links}
        nt.nodes.remove(node)
        pending = [candidate for candidate in pending if candidate != node]
        pending.extend(candidate for candidate in upstream if candidate not in pending)
    names = {"Bump Normal", "Bump Strength", "Stack Normal"}
    for item in list(nt.interface.items_tree):
        if item.item_type == "SOCKET" and item.name in names:
            nt.interface.remove(item)


def toggle_decal_module(context: bpy.types.Context, module: str) -> bool:
    """Toggle an independent Bump or an ordered coordinate-transform module."""
    tree = get_edit_node_tree(context)
    node = tree.nodes.active if tree is not None else None
    if not is_decal_node(node) or module not in {"BUMP", *_COORD_MODULES}:
        return False

    nt = node.node_tree
    if _count_real_node_group_users(nt) > 1 or nt.library is not None:
        nt = nt.copy()
        node.node_tree = nt
    nodes = nt.nodes
    gin, gout = nodes.get("Group Input"), nodes.get("Group Output")
    if gin is None or gout is None:
        return False

    if module == "BUMP":
        bump = nodes.get("BP_Decal_Bump")
        if bump is not None:
            _remove_bump_module(nt, bump)
            return True
        image = nodes.get("Image Texture") or nodes.get("Height_Tex")
        if image is None:
            return False
        _add_socket(nt, "Bump Normal", "OUTPUT", "NodeSocketVector")
        _add_socket(nt, "Bump Strength", "INPUT", "NodeSocketFloat", default=0.5, min_val=0.0, max_val=5.0)
        _add_socket(nt, "Stack Normal", "INPUT", "NodeSocketVector", default=(0.0, 0.0, 0.0))
        bump = nodes.new("ShaderNodeBump")
        bump.name, bump.location = "BP_Decal_Bump", (550, 320)
        existing = set(nodes)
        base = _add_normal_fallback(nt, gin.outputs["Stack Normal"], loc_x=260, loc_y=450)
        for helper in set(nodes) - existing:
            helper["bp_decal_bump_helper"] = True
        nt.links.new(gin.outputs["Bump Strength"], bump.inputs["Strength"])
        nt.links.new(image.outputs["Color"], bump.inputs["Height"])
        nt.links.new(base, bump.inputs["Normal"])
        nt.links.new(bump.outputs["Normal"], gout.inputs["Bump Normal"])
        return True

    if nodes.get("BP_Coord_In") is None or nodes.get("BP_SepXYZ") is None:
        return False
    name, panel_name, library_name, sockets = _COORD_MODULES[module]
    transform = nodes.get(name)
    if transform is not None:
        nodes.remove(transform)
        panel = next((item for item in nt.interface.items_tree
                      if item.item_type == "PANEL" and item.name == panel_name), None)
        if panel is not None:
            nt.interface.remove(panel, move_content_to_parent=False)
    else:
        sub_tree = load_node_group_datablock(library_name, single_user=False)
        if sub_tree is None:
            return False
        panel = nt.interface.new_panel(panel_name, default_closed=False)
        transform = nodes.new("ShaderNodeGroup")
        transform.node_tree = sub_tree
        transform.name = name
        transform.location = (-960, 520 + 220 * tuple(_COORD_MODULES).index(module))
        for label, socket, default, lo, hi in sockets:
            _add_socket(nt, label, "INPUT", "NodeSocketFloat", default=default, min_val=lo, max_val=hi, parent=panel)
            nt.links.new(gin.outputs[label], transform.inputs[socket])
    _rebuild_decal_coord_chain(nt)
    return True


def create_local_mask(context: bpy.types.Context) -> bool:
    """Spawn a Local Mask node bound to a CUBE projector Empty inside BP_Decals."""
    mat = get_active_material(context)
    if mat is None:
        return False
    tree = get_edit_node_tree(context) or ensure_material_node_tree(mat)
    if tree is None:
        return False

    parent_obj = getattr(context, "active_object", None)
    if parent_obj is not None and parent_obj.type != "MESH":
        parent_obj = None

    nt = load_node_group_datablock("Local Mask", single_user=True)
    empty = create_projector_empty(
        context,
        _sanitize_name(f"LocalMask_{mat.name}"),
        parent_obj=parent_obj,
        smart_size=False,
    )
    nt["bp_projector_name"] = empty.name

    deselect_nodes(tree.nodes)
    gnode = tree.nodes.new("ShaderNodeGroup")
    gnode.node_tree = nt
    gnode.label = "Local Mask"
    gnode.location = get_node_editor_center(context, gnode)
    rebind_decal_projector(gnode, empty)
    gnode.select = True
    tree.nodes.active = gnode
    return True
