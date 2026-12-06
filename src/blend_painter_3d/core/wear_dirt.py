"""Curvature + baked short-distance AO + grunge Wear & Proximity Dirt mask system."""

from __future__ import annotations

from pathlib import Path
import tempfile

import bpy
from bpy.app.handlers import persistent
import numpy as np

from . import udim_atlas
from .context_utils import (
    count_real_node_group_users,
    deselect_nodes,
    ensure_material_node_tree,
    get_active_material,
    get_edit_node_tree,
    get_node_editor_center,
    get_object_props,
    get_scene_props,
    link_sockets,
    popup_message,
)
from .library_loader import load_node_group_datablock, make_single_user_group
from .node_builders import _add_socket, mix_sockets

_WD_MASK_FLAG = "bp_is_wear_dirt_mask"
_WD_ATLAS_FLAG = "bp_is_ao_router_atlas"
_WD_SLOT_ATTR = "bp_short_ao_slot"
_WD_ATLAS_OFF_ATTR = "bp_ao_atlas_off"
_WD_ATLAS_BBOX_ATTR = "bp_ao_atlas_bbox"
_AO_IMG_SLOT_PROP = "bp_short_ao_slot_id"
_WD_ROUTER_SIG_PROP = "bp_wd_router_sig"
_WD_ROUTER_ROLES = frozenset(
    {
        "ROUTER_ATTR",
        "ROUTER_TEX",
        "ROUTER_CMP",
        "ROUTER_MIX",
        "ROUTER_DEFAULT_VAL",
        "ROUTER_ATLAS_TEX",
        "ROUTER_ATLAS_MATH",
    }
)
_MAX_ATLAS_SLOTS = 1000

_SYNCING_WD_MASKS = False
_LAST_WD_SYNC_SIG: tuple | None = None
_TRACKED_WD_OBJS: dict[int, str] = {}
_LAST_COMMITTED_WD_OBJ_IMG: dict[int, str] = {}
_LAST_WD_IMG_PLACEMENTS: dict[int, udim_atlas.AtlasPlacement] = {}
_TRACKED_WD_INITIALIZED = False
_LAST_WD_OBJ_COUNT = -1
_LAST_WD_ATLAS_PTR_SIG: dict[int, tuple] = {}
_HANDLER_NAMES = ("depsgraph_update_post", "load_pre", "load_post", "undo_post", "redo_post")


def is_wear_dirt_node(node: bpy.types.Node | None) -> bool:
    return bool(
        node is not None
        and node.type == "GROUP"
        and node.node_tree is not None
        and node.node_tree.get(_WD_MASK_FLAG) is True
    )


def _resolve_node_tree(node_or_tree) -> bpy.types.NodeTree | None:
    if node_or_tree is None:
        return None
    if isinstance(node_or_tree, bpy.types.NodeTree):
        return node_or_tree
    return getattr(node_or_tree, "node_tree", None)


def _find_role_node(ng: bpy.types.NodeTree, role: str) -> bpy.types.Node | None:
    for n in ng.nodes:
        if n.get("bp_wd_role") == role:
            return n
    return None


def get_wear_dirt_default_ao_image(node_or_tree) -> bpy.types.Image | None:
    ng = _resolve_node_tree(node_or_tree)
    if ng is None:
        return None
    tex = _find_role_node(ng, "DEFAULT_AO_TEX")
    if tex is not None and tex.type == "TEX_IMAGE":
        return tex.image
    return None


def set_wear_dirt_default_ao_image(
    node: bpy.types.Node | None,
    img: bpy.types.Image | None,
    *,
    raise_on_error: bool = False,
) -> bool:
    if not is_wear_dirt_node(node):
        return False
    orig_ng = node.node_tree
    duplicated_ng: bpy.types.NodeTree | None = None
    ng = orig_ng
    if count_real_node_group_users(orig_ng) > 1 or orig_ng.library is not None:
        ng = make_single_user_group(node)
        if ng != orig_ng:
            duplicated_ng = ng
    if ng is None:
        return False
    tex = _find_role_node(ng, "DEFAULT_AO_TEX")
    if tex is None or tex.type != "TEX_IMAGE":
        if duplicated_ng is not None:
            node.node_tree = orig_ng
            if duplicated_ng.name in bpy.data.node_groups and duplicated_ng.users == 0:
                bpy.data.node_groups.remove(duplicated_ng, do_unlink=True)
        return False
    prev_img = tex.image
    tex.image = img
    try:
        sync_wear_dirt_bindings(
            force=True,
            force_atlas=False,
            force_atlas_groups={ng.as_pointer()},
            raise_on_error=True,
        )
    except (OSError, RuntimeError, ValueError):
        tex.image = prev_img
        if duplicated_ng is not None:
            node.node_tree = orig_ng
            if duplicated_ng.name in bpy.data.node_groups and duplicated_ng.users == 0:
                bpy.data.node_groups.remove(duplicated_ng, do_unlink=True)
        if raise_on_error:
            raise
        return False
    return True


def _reset_wd_sync_caches() -> None:
    global _LAST_WD_SYNC_SIG, _TRACKED_WD_INITIALIZED, _LAST_WD_OBJ_COUNT
    _LAST_WD_SYNC_SIG = None
    _TRACKED_WD_OBJS.clear()
    _LAST_COMMITTED_WD_OBJ_IMG.clear()
    _LAST_WD_IMG_PLACEMENTS.clear()
    _TRACKED_WD_INITIALIZED = False
    _LAST_WD_OBJ_COUNT = -1
    _LAST_WD_ATLAS_PTR_SIG.clear()
    udim_atlas.reset_content_cache()


def _is_atlas_eligible(img: bpy.types.Image | None) -> bool:
    return udim_atlas.inspect_image_atlas_footprint(img) is not None


def _pick_ao_slot_id(
    img: bpy.types.Image,
    used_ids: set[int],
    *,
    eligible: bool | None = None,
    pending_writes: dict[int, tuple[bpy.types.Image, int]] | None = None,
) -> int:
    if eligible is None:
        eligible = _is_atlas_eligible(img)
    raw = img.get(_AO_IMG_SLOT_PROP)
    if isinstance(raw, int) and raw >= 1 and raw not in used_ids:
        if (eligible and raw <= _MAX_ATLAS_SLOTS) or ((not eligible) and raw > _MAX_ATLAS_SLOTS):
            used_ids.add(raw)
            return raw

    chosen: int | None = None
    if eligible:
        for cand in range(1, _MAX_ATLAS_SLOTS + 1):
            if cand not in used_ids:
                chosen = cand
                break
    if chosen is None:
        nxt = _MAX_ATLAS_SLOTS + 1
        while nxt in used_ids:
            nxt += 1
        chosen = nxt

    used_ids.add(chosen)
    if pending_writes is not None:
        pending_writes[img.as_pointer()] = (img, chosen)
    else:
        img[_AO_IMG_SLOT_PROP] = chosen
    return chosen


def _build_ao_atlas_image(
    ng: bpy.types.NodeTree,
    atlas_entries: list[tuple[int, bpy.types.Image, udim_atlas.AtlasPlacement]],
) -> bpy.types.Image | None:
    tile_arrays: list[tuple[int, np.ndarray]] = []
    hdr_needed = False
    for _sid, im, placement in atlas_entries:
        if placement.is_tiled:
            src_tiles = [src_t for src_t, _dst_t in placement.tile_map]
            loaded_map = udim_atlas.read_all_udim_tiles_rgba(im, src_tiles)
            if loaded_map is None:
                return None
            raw_list = [(dst_t, loaded_map[src_t][0]) for src_t, dst_t in placement.tile_map]
        else:
            loaded = udim_atlas.read_single_image_rgba(im)
            if loaded is None:
                return None
            raw_list = [(placement.tile_map[0][1], loaded[0])]

        for dst_t, raw_arr in raw_list:
            lin = udim_atlas.image_rgba_to_shader_linear(raw_arr, im)
            r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
            if np.allclose(r, g, atol=1e-6) and np.allclose(r, b, atol=1e-6):
                lum = r.copy()
            else:
                lum = 0.2126729 * r + 0.7151521 * g + 0.0721750 * b
            if float(np.nanmin(lum)) < -1e-5 or float(np.nanmax(lum)) > 1.0 + 1e-5:
                hdr_needed = True
            lin[..., 0] = lum
            lin[..., 1] = lum
            lin[..., 2] = lum
            tile_arrays.append((dst_t, lin))

    mode = "RGBA_EXR" if hdr_needed else "GRAY_U16"
    return udim_atlas.build_packed_udim_atlas(
        f"#bp_ao_atlas_{ng.name}",
        tile_arrays,
        mode=mode,
        colorspace="Non-Color",
        flag_prop=_WD_ATLAS_FLAG,
    )


def _plan_ao_router(
    ng: bpy.types.NodeTree,
    default_ao: bpy.types.Image | None,
    all_overrides: list[tuple[int, bpy.types.Image]],
    placements: dict[int, udim_atlas.AtlasPlacement],
    img_tokens: dict[int, str],
    force_atlas: bool = False,
) -> dict | None:
    """Compute whether `ng`'s Short AO router needs rebuilding and return its immutable plan."""
    default_tex = _find_role_node(ng, "DEFAULT_AO_TEX")
    ao_hub = _find_role_node(ng, "AO_HUB")
    out_node = _find_role_node(ng, "OUTPUT")
    if default_tex is None or ao_hub is None or out_node is None:
        return None

    distinct_atlas = [
        (sid, im)
        for sid, im in all_overrides
        if im != default_ao and im.as_pointer() in placements
    ]
    use_atlas = len(distinct_atlas) >= 2
    if use_atlas:
        atlas_entries = [
            (sid, im, placements[im.as_pointer()])
            for sid, im in all_overrides
            if im.as_pointer() in placements
        ]
        direct_overrides = [
            (sid, im)
            for sid, im in all_overrides
            if im != default_ao and im.as_pointer() not in placements
        ]
    else:
        atlas_entries = []
        direct_overrides = [(sid, im) for sid, im in all_overrides if im != default_ao]

    has_tiled = any(p.is_tiled for _sid, _im, p in atlas_entries)

    sig = str(
        (
            "ATLAS" if use_atlas else "DIRECT",
            default_ao.name if default_ao is not None else "",
            has_tiled,
            tuple(
                (
                    sid,
                    im.name,
                    tuple(im.size),
                    bool(getattr(im, "is_float", False)),
                    getattr(getattr(im, "colorspace_settings", None), "name", ""),
                    img_tokens.get(im.as_pointer(), ""),
                    p.tile_map,
                )
                for sid, im, p in atlas_entries
            ),
            tuple((sid, im.name) for sid, im in direct_overrides),
        )
    )
    ptr_sig = (
        default_ao.as_pointer() if default_ao is not None else 0,
        has_tiled,
        tuple(
            (
                sid,
                im.as_pointer(),
                im.name,
                tuple(im.size),
                bool(getattr(im, "is_float", False)),
                getattr(getattr(im, "colorspace_settings", None), "name", ""),
                img_tokens.get(im.as_pointer(), ""),
                p.tile_map,
            )
            for sid, im, p in atlas_entries
        ),
        tuple((sid, im.as_pointer(), im.name) for sid, im in direct_overrides),
    )

    existing_atlas_tex = _find_role_node(ng, "ROUTER_ATLAS_TEX")
    if use_atlas:
        expected_tiles = {dst_t for _s, _im, p in atlas_entries for _src, dst_t in p.tile_map}
        atlas_im = getattr(existing_atlas_tex, "image", None) if existing_atlas_tex is not None else None
        atlas_ok = bool(
            atlas_im is not None
            and atlas_im.source == "TILED"
            and {int(t.number) for t in atlas_im.tiles} == expected_tiles
        )
        if atlas_ok and ng.as_pointer() in _LAST_WD_ATLAS_PTR_SIG:
            atlas_ok = _LAST_WD_ATLAS_PTR_SIG[ng.as_pointer()] == ptr_sig
    else:
        atlas_ok = existing_atlas_tex is None

    if not force_atlas and ng.get(_WD_ROUTER_SIG_PROP) == sig and atlas_ok and ao_hub.inputs[0].is_linked:
        _LAST_WD_ATLAS_PTR_SIG[ng.as_pointer()] = ptr_sig
        return None

    return {
        "default_ao": default_ao,
        "atlas_entries": atlas_entries,
        "direct_overrides": direct_overrides,
        "has_tiled": has_tiled,
        "sig": sig,
        "ptr_sig": ptr_sig,
    }


def _commit_ao_router(
    ng: bpy.types.NodeTree,
    plan: dict,
    prebuilt_atlas: bpy.types.Image | None,
) -> bool:
    """Apply a planned Short AO router update atomically using an already-built `prebuilt_atlas`."""
    default_tex = _find_role_node(ng, "DEFAULT_AO_TEX")
    ao_hub = _find_role_node(ng, "AO_HUB")
    out_node = _find_role_node(ng, "OUTPUT")
    if default_tex is None or ao_hub is None or out_node is None:
        return False

    default_ao: bpy.types.Image | None = plan["default_ao"]
    atlas_entries: list[tuple[int, bpy.types.Image, udim_atlas.AtlasPlacement]] = plan["atlas_entries"]
    direct_overrides: list[tuple[int, bpy.types.Image]] = list(plan["direct_overrides"])
    has_tiled: bool = plan["has_tiled"]

    if atlas_entries and prebuilt_atlas is None:
        direct_overrides = [(sid, im) for sid, im, _p in atlas_entries if im != default_ao] + direct_overrides

    nodes = ng.nodes
    links = ng.links

    old_atlases = [
        n.image
        for n in nodes
        if n.get("bp_wd_role") == "ROUTER_ATLAS_TEX"
        and getattr(n, "image", None) is not None
        and n.image.get(_WD_ATLAS_FLAG)
    ]

    for lk in list(ao_hub.inputs[0].links):
        links.remove(lk)
    for n in [node for node in nodes if node.get("bp_wd_role") in _WD_ROUTER_ROLES]:
        nodes.remove(n)

    default_tex.image = default_ao
    default_tex.interpolation = "Linear"

    if default_ao is not None:
        cur_ao: bpy.types.NodeSocket = default_tex.outputs["Color"]
    else:
        # Unbaked default must be 1.0 (unoccluded) so ao_inv = 1 - 1 = 0.0
        def_val = nodes.new("ShaderNodeValue")
        def_val["bp_wd_role"] = "ROUTER_DEFAULT_VAL"
        def_val.name = "BP_WD_DefaultAO"
        def_val.outputs[0].default_value = 1.0
        def_val.location = (-1380.0, -340.0)
        cur_ao = def_val.outputs["Value"]

    if prebuilt_atlas is not None:
        final_uv, use_atlas_sock = udim_atlas.build_udim_atlas_uv_nodes(
            ng,
            _WD_ATLAS_OFF_ATTR,
            _WD_ATLAS_BBOX_ATTR,
            "bp_wd_role",
            "ROUTER_ATLAS_MATH",
            -540.0,
            has_tiled=has_tiled,
        )
        atlas_tex = nodes.new("ShaderNodeTexImage")
        atlas_tex["bp_wd_role"] = "ROUTER_ATLAS_TEX"
        atlas_tex.name = "BP_WD_AtlasTex"
        atlas_tex.image = prebuilt_atlas
        atlas_tex.interpolation = "Linear"
        atlas_tex.location = (-1180.0, -540.0)
        links.new(final_uv, atlas_tex.inputs["Vector"])

        mix_ao = nodes.new("ShaderNodeMix")
        mix_ao["bp_wd_role"] = "ROUTER_MIX"
        mix_ao.data_type = "FLOAT"
        mix_ao.clamp_factor = True
        mix_ao.location = (-900.0, -540.0)
        mf, ma, mb, mr = mix_sockets(mix_ao)
        links.new(use_atlas_sock, mf)
        links.new(cur_ao, ma)
        links.new(atlas_tex.outputs["Color"], mb)
        cur_ao = mr

    if direct_overrides:
        slot_attr = nodes.new("ShaderNodeAttribute")
        slot_attr["bp_wd_role"] = "ROUTER_ATTR"
        slot_attr.name = "BP_WD_SlotAttr"
        slot_attr.attribute_type = "OBJECT"
        slot_attr.attribute_name = _WD_SLOT_ATTR
        slot_attr.location = (-2360.0, -820.0 if prebuilt_atlas is not None else -520.0)

        y_start = -820.0 if prebuilt_atlas is not None else -520.0
        for idx, (slot_id, ov_img) in enumerate(direct_overrides):
            y_off = y_start - idx * 220.0
            ov_tex = nodes.new("ShaderNodeTexImage")
            ov_tex["bp_wd_role"] = "ROUTER_TEX"
            ov_tex.name = f"BP_WD_AO_Slot_{slot_id}"
            ov_tex.image = ov_img
            ov_tex.interpolation = "Linear"
            ov_tex.location = (-1380.0, y_off)

            cmp_n = nodes.new("ShaderNodeMath")
            cmp_n["bp_wd_role"] = "ROUTER_CMP"
            cmp_n.operation = "COMPARE"
            cmp_n.inputs[1].default_value = float(slot_id)
            cmp_n.inputs[2].default_value = 0.25
            cmp_n.location = (-1120.0, y_off + 60.0)
            links.new(slot_attr.outputs["Fac"], cmp_n.inputs[0])

            mix_ao = nodes.new("ShaderNodeMix")
            mix_ao["bp_wd_role"] = "ROUTER_MIX"
            mix_ao.data_type = "FLOAT"
            mix_ao.clamp_factor = True
            mix_ao.location = (-900.0 + (idx + 1) * 140.0, y_off)
            mf, ma, mb, mr = mix_sockets(mix_ao)
            links.new(cmp_n.outputs["Value"], mf)
            links.new(cur_ao, ma)
            links.new(ov_tex.outputs["Color"], mb)
            cur_ao = mr

    links.new(cur_ao, ao_hub.inputs[0])
    if "Short AO" in out_node.inputs and not out_node.inputs["Short AO"].is_linked:
        links.new(ao_hub.outputs[0], out_node.inputs["Short AO"])

    ng[_WD_ROUTER_SIG_PROP] = plan["sig"]
    _LAST_WD_ATLAS_PTR_SIG[ng.as_pointer()] = plan["ptr_sig"]
    ng.update_tag()

    # Remove old AO atlas images ONLY after all links are reconnected to `prebuilt_atlas`
    for old_im in old_atlases:
        if old_im == prebuilt_atlas:
            continue
        try:
            if old_im.name in bpy.data.images and old_im.users == 0:
                bpy.data.images.remove(old_im, do_unlink=True)
        except (ReferenceError, RuntimeError):
            pass

    if prebuilt_atlas is not None:
        clean_name = f"#bp_ao_atlas_{ng.name}"
        if prebuilt_atlas.name != clean_name and clean_name not in bpy.data.images:
            try:
                prebuilt_atlas.name = clean_name
            except (ReferenceError, RuntimeError):
                pass
    return True


def _rebuild_ao_router(
    ng: bpy.types.NodeTree,
    default_ao: bpy.types.Image | None,
    all_overrides: list[tuple[int, bpy.types.Image]],
    force_atlas: bool = False,
) -> bool:
    """Update the per-object Short AO router inside `ng` atomically."""
    img_tokens: dict[int, str] = {}
    ordered_imgs: list[bpy.types.Image] = []
    for _sid, im in all_overrides:
        if im is not None:
            iptr = im.as_pointer()
            if iptr not in img_tokens:
                img_tokens[iptr] = udim_atlas.get_image_content_token(im)
                ordered_imgs.append(im)
    placements = udim_atlas.pack_images_into_udim_grid(ordered_imgs)
    plan = _plan_ao_router(ng, default_ao, all_overrides, placements, img_tokens, force_atlas=force_atlas)
    if plan is None:
        return False
    atlas_img = _build_ao_atlas_image(ng, plan["atlas_entries"]) if plan["atlas_entries"] else None
    return _commit_ao_router(ng, plan, atlas_img)


def _obj_mat_pointers(obj: bpy.types.Object) -> tuple[tuple[int, ...], tuple[int, ...]]:
    slot_mats = tuple(s.material.as_pointer() if s.material is not None else 0 for s in obj.material_slots)
    data_mats = (
        tuple(m.as_pointer() if m is not None else 0 for m in obj.data.materials)
        if obj.data is not None
        else ()
    )
    return (slot_mats, data_mats)


def _prop_tuple(obj: bpy.types.Object, key: str) -> tuple[float, ...]:
    raw = obj.get(key)
    if raw is None:
        return ()
    try:
        return tuple(round(float(v), 5) for v in raw)
    except TypeError:
        return ()


def _obj_state_entry(obj: bpy.types.Object, ao_img: bpy.types.Image | None, img_tokens: dict[int, str]) -> tuple:
    slot_mats, data_mats = _obj_mat_pointers(obj)
    raw_slot = obj.get(_WD_SLOT_ATTR)
    iptr = ao_img.as_pointer() if ao_img is not None else 0
    return (
        obj.as_pointer(),
        iptr,
        img_tokens.get(iptr, ""),
        int(raw_slot) if isinstance(raw_slot, int) else -1,
        _prop_tuple(obj, _WD_ATLAS_OFF_ATTR),
        _prop_tuple(obj, _WD_ATLAS_BBOX_ATTR),
        slot_mats,
        data_mats,
    )


def _is_pure_transform_depsgraph(depsgraph) -> bool:
    if depsgraph.id_type_updated("MATERIAL") or depsgraph.id_type_updated("NODETREE"):
        return False
    if depsgraph.id_type_updated("MESH") or depsgraph.id_type_updated("COLLECTION") or depsgraph.id_type_updated("IMAGE"):
        return False
    updates = depsgraph.updates
    if len(updates) > 32:
        return False
    return all(u.is_updated_transform and not u.is_updated_shading and not u.is_updated_geometry for u in updates)


def sync_wear_dirt_bindings(
    force: bool = False,
    depsgraph=None,
    changed_objs=None,
    force_atlas: bool = False,
    raise_on_error: bool = False,
    *,
    force_atlas_groups: set[int] | None = None,
) -> int:
    """Sync per-object Short AO slots/atlas UVs and rebuild shared BP Wear & Dirt routers atomically."""
    global _SYNCING_WD_MASKS, _LAST_WD_SYNC_SIG, _TRACKED_WD_INITIALIZED, _LAST_WD_OBJ_COUNT
    if _SYNCING_WD_MASKS:
        return 0

    wd_groups = [g for g in bpy.data.node_groups if g.get(_WD_MASK_FLAG)]
    cur_obj_count = len(bpy.data.objects)
    any_forced_atlas = bool(force_atlas or force_atlas_groups)

    if not force and not wd_groups:
        if changed_objs:
            _SYNCING_WD_MASKS = True
            updated = 0
            try:
                used_ids: set[int] = set()
                for _ptr, name in list(_TRACKED_WD_OBJS.items()):
                    tobj = bpy.data.objects.get(name)
                    if tobj is not None:
                        oprops = get_object_props(tobj)
                        oimg = getattr(oprops, "short_ao_image", None) if oprops else None
                        if oimg is not None and isinstance(oimg.get(_AO_IMG_SLOT_PROP), int):
                            used_ids.add(oimg[_AO_IMG_SLOT_PROP])
                for obj in changed_objs:
                    if obj is None or getattr(obj, "type", None) != "MESH":
                        continue
                    oprops = get_object_props(obj)
                    ao_img = getattr(oprops, "short_ao_image", None) if oprops is not None else None
                    if ao_img is None:
                        if obj.get(_WD_SLOT_ATTR, 0) != 0:
                            obj[_WD_SLOT_ATTR] = 0
                            updated += 1
                        for k in (_WD_ATLAS_OFF_ATTR, _WD_ATLAS_BBOX_ATTR):
                            if k in obj:
                                del obj[k]
                                updated += 1
                        _TRACKED_WD_OBJS.pop(obj.as_pointer(), None)
                    else:
                        sid = _pick_ao_slot_id(ao_img, used_ids)
                        if obj.get(_WD_SLOT_ATTR) != sid:
                            obj[_WD_SLOT_ATTR] = sid
                            updated += 1
                        _TRACKED_WD_OBJS[obj.as_pointer()] = obj.name
                _LAST_WD_SYNC_SIG = None
            finally:
                _SYNCING_WD_MASKS = False
            return updated
        if _TRACKED_WD_OBJS and not _TRACKED_WD_INITIALIZED:
            _LAST_WD_SYNC_SIG = None
        return 0

    if (
        not force
        and not any_forced_atlas
        and not changed_objs
        and depsgraph is not None
        and _TRACKED_WD_INITIALIZED
        and cur_obj_count == _LAST_WD_OBJ_COUNT
        and _is_pure_transform_depsgraph(depsgraph)
    ):
        return 0

    need_full_scan = bool(
        force
        or not _TRACKED_WD_INITIALIZED
        or cur_obj_count != _LAST_WD_OBJ_COUNT
    )
    candidates: list[bpy.types.Object] = []
    if not need_full_scan:
        seen_ptrs: set[int] = set()
        for ptr, name in list(_TRACKED_WD_OBJS.items()):
            obj = bpy.data.objects.get(name)
            if obj is None or obj.as_pointer() != ptr or obj.type != "MESH":
                need_full_scan = True
                break
            seen_ptrs.add(ptr)
            candidates.append(obj)
        if not need_full_scan and changed_objs:
            for obj in changed_objs:
                if obj is not None and getattr(obj, "type", None) == "MESH":
                    p = obj.as_pointer()
                    if p not in seen_ptrs:
                        seen_ptrs.add(p)
                        candidates.append(obj)
        if not need_full_scan and depsgraph is not None and len(depsgraph.updates) <= 64:
            for upd in depsgraph.updates:
                orig = getattr(upd.id, "original", upd.id)
                if isinstance(orig, bpy.types.Object) and orig.type == "MESH":
                    p = orig.as_pointer()
                    if p not in seen_ptrs:
                        oprops = get_object_props(orig)
                        if (
                            (oprops is not None and getattr(oprops, "short_ao_image", None) is not None)
                            or (_WD_SLOT_ATTR in orig)
                            or (_WD_ATLAS_OFF_ATTR in orig)
                            or (_WD_ATLAS_BBOX_ATTR in orig)
                        ):
                            seen_ptrs.add(p)
                            candidates.append(orig)

    if need_full_scan:
        candidates = [o for o in bpy.data.objects if o.type == "MESH"]

    obj_records: list[tuple[bpy.types.Object, bpy.types.Image | None]] = []
    unique_imgs: dict[int, bpy.types.Image] = {}
    for obj in candidates:
        oprops = get_object_props(obj)
        ao_img = getattr(oprops, "short_ao_image", None) if oprops is not None else None
        raw_slot = obj.get(_WD_SLOT_ATTR)
        has_nonzero_slot = isinstance(raw_slot, int) and raw_slot != 0
        has_atlas_prop = (_WD_ATLAS_OFF_ATTR in obj) or (_WD_ATLAS_BBOX_ATTR in obj)
        if need_full_scan and ao_img is None and not has_nonzero_slot and not has_atlas_prop:
            continue
        obj_records.append((obj, ao_img))
        if ao_img is not None:
            unique_imgs[ao_img.as_pointer()] = ao_img

    if depsgraph is not None:
        if depsgraph.id_type_updated("IMAGE"):
            updated_img_ptrs = udim_atlas.collect_updated_image_ptrs(depsgraph)
            unidentified_img_update = len(updated_img_ptrs) == 0
        else:
            updated_img_ptrs = set()
            unidentified_img_update = False
    else:
        updated_img_ptrs = set()
        unidentified_img_update = True

    img_tokens: dict[int, str] = {
        iptr: udim_atlas.get_image_content_token(
            im,
            force_check=(
                (iptr in updated_img_ptrs)
                or (unidentified_img_update and bool(getattr(im, "is_dirty", False)))
            ),
        )
        for iptr, im in unique_imgs.items()
    }

    state_objs = [_obj_state_entry(obj, ao_img, img_tokens) for obj, ao_img in obj_records]
    group_to_mats = udim_atlas.map_groups_to_materials(wd_groups)
    state_groups = tuple(
        (
            g.as_pointer(),
            getattr(get_wear_dirt_default_ao_image(g), "as_pointer", lambda: 0)(),
            g.get(_WD_ROUTER_SIG_PROP, ""),
            tuple(sorted(m.as_pointer() for m in group_to_mats.get(g.as_pointer(), ()))),
        )
        for g in wd_groups
    )
    full_sig = (tuple(state_objs), state_groups)
    if not force and not any_forced_atlas and not need_full_scan and _LAST_WD_SYNC_SIG == full_sig:
        return 0

    _SYNCING_WD_MASKS = True
    updated = 0
    try:
        # Phase 0 (Read-only planning): compute slot IDs, 2D UDIM grid packing, and router plans
        used_ids: set[int] = set()
        img_to_slot: dict[int, int] = {}
        eligible_by_ptr: dict[int, bool] = {}
        pending_img_slots: dict[int, tuple[bpy.types.Image, int]] = {}
        for iptr, ao_img in unique_imgs.items():
            eligible = _is_atlas_eligible(ao_img)
            eligible_by_ptr[iptr] = eligible
            raw_id = ao_img.get(_AO_IMG_SLOT_PROP)
            if isinstance(raw_id, int) and raw_id >= 1 and raw_id not in used_ids:
                if (eligible and raw_id <= _MAX_ATLAS_SLOTS) or ((not eligible) and raw_id > _MAX_ATLAS_SLOTS):
                    used_ids.add(raw_id)
                    img_to_slot[iptr] = raw_id

        for iptr, ao_img in unique_imgs.items():
            if iptr not in img_to_slot:
                img_to_slot[iptr] = _pick_ao_slot_id(
                    ao_img,
                    used_ids,
                    eligible=eligible_by_ptr[iptr],
                    pending_writes=pending_img_slots,
                )

        ordered_imgs = [
            unique_imgs[iptr]
            for iptr, _sid in sorted(img_to_slot.items(), key=lambda pair: pair[1])
        ]
        placements = udim_atlas.pack_images_into_udim_grid(ordered_imgs, prev_placements=_LAST_WD_IMG_PLACEMENTS)

        mat_to_objs: dict[int, list[tuple[bpy.types.Object, bpy.types.Image | None]]] = {}
        for obj, ao_img in obj_records:
            if ao_img is None:
                continue
            seen_m: set[int] = set()
            for slot in obj.material_slots:
                if slot.material is not None:
                    mp = slot.material.as_pointer()
                    if mp not in seen_m:
                        seen_m.add(mp)
                        mat_to_objs.setdefault(mp, []).append((obj, ao_img))
            if obj.data is not None:
                for m in obj.data.materials:
                    if m is not None:
                        mp = m.as_pointer()
                        if mp not in seen_m:
                            seen_m.add(mp)
                            mat_to_objs.setdefault(mp, []).append((obj, ao_img))

        plans: list[tuple[bpy.types.NodeTree, dict]] = []
        for ng in wd_groups:
            default_ao = get_wear_dirt_default_ao_image(ng)
            using_mats = group_to_mats.get(ng.as_pointer(), ())
            all_by_sid: dict[int, bpy.types.Image] = {}
            for mat in using_mats:
                for _obj, ao_img in mat_to_objs.get(mat.as_pointer(), ()):
                    if ao_img is None:
                        continue
                    sid = img_to_slot.get(ao_img.as_pointer())
                    if sid is not None:
                        all_by_sid[sid] = ao_img
            all_overrides = sorted(all_by_sid.items(), key=lambda pair: pair[0])
            ng_force = bool(
                force_atlas
                or (force_atlas_groups is not None and ng.as_pointer() in force_atlas_groups)
            )
            plan = _plan_ao_router(ng, default_ao, all_overrides, placements, img_tokens, force_atlas=ng_force)
            if plan is not None:
                plans.append((ng, plan))

        # Phase 1: build all needed UDIM atlases BEFORE mutating any object, link, or old atlas
        staged_atlases: dict[int, bpy.types.Image | None] = {}
        created_atlases: list[bpy.types.Image] = []
        try:
            for ng, plan in plans:
                if plan["atlas_entries"]:
                    atlas_im = _build_ao_atlas_image(ng, plan["atlas_entries"])
                    if atlas_im is not None:
                        created_atlases.append(atlas_im)
                    staged_atlases[ng.as_pointer()] = atlas_im
                else:
                    staged_atlases[ng.as_pointer()] = None
        except (OSError, RuntimeError, ValueError):
            for st_im in created_atlases:
                try:
                    if st_im.name in bpy.data.images:
                        bpy.data.images.remove(st_im, do_unlink=True)
                except (ReferenceError, RuntimeError):
                    pass
            for obj, _ao_img in obj_records:
                optr = obj.as_pointer()
                if optr in _LAST_COMMITTED_WD_OBJ_IMG:
                    oprops = get_object_props(obj)
                    if oprops is not None:
                        prev_name = _LAST_COMMITTED_WD_OBJ_IMG[optr]
                        prev_im = bpy.data.images.get(prev_name) if prev_name else None
                        if getattr(oprops, "short_ao_image", None) != prev_im:
                            oprops.short_ao_image = prev_im
            if raise_on_error:
                raise
            return 0

        # Phase 2 (Commit): write image/object properties, commit routers, clean old atlases
        for im, sid in pending_img_slots.values():
            im[_AO_IMG_SLOT_PROP] = sid

        _LAST_WD_IMG_PLACEMENTS.clear()
        _LAST_WD_IMG_PLACEMENTS.update(placements)
        _TRACKED_WD_OBJS.clear()
        _LAST_COMMITTED_WD_OBJ_IMG.clear()
        for obj, ao_img in obj_records:
            if ao_img is None:
                if obj.get(_WD_SLOT_ATTR, 0) != 0:
                    obj[_WD_SLOT_ATTR] = 0
                    updated += 1
                for k in (_WD_ATLAS_OFF_ATTR, _WD_ATLAS_BBOX_ATTR):
                    if k in obj:
                        del obj[k]
                        updated += 1
                continue

            iptr = ao_img.as_pointer()
            sid = img_to_slot[iptr]
            if obj.get(_WD_SLOT_ATTR) != sid:
                obj[_WD_SLOT_ATTR] = sid
                updated += 1

            placement = placements.get(iptr)
            if placement is not None:
                target_off = placement.offset_vec()
                if _prop_tuple(obj, _WD_ATLAS_OFF_ATTR) != tuple(round(v, 5) for v in target_off):
                    obj[_WD_ATLAS_OFF_ATTR] = target_off
                    updated += 1
                if placement.is_tiled:
                    target_bbox = placement.bbox_rgba()
                    if _prop_tuple(obj, _WD_ATLAS_BBOX_ATTR) != tuple(round(v, 5) for v in target_bbox):
                        obj[_WD_ATLAS_BBOX_ATTR] = target_bbox
                        updated += 1
                elif _WD_ATLAS_BBOX_ATTR in obj:
                    del obj[_WD_ATLAS_BBOX_ATTR]
                    updated += 1
            else:
                for k in (_WD_ATLAS_OFF_ATTR, _WD_ATLAS_BBOX_ATTR):
                    if k in obj:
                        del obj[k]
                        updated += 1

            _TRACKED_WD_OBJS[obj.as_pointer()] = obj.name
            _LAST_COMMITTED_WD_OBJ_IMG[obj.as_pointer()] = ao_img.name
        _TRACKED_WD_INITIALIZED = True
        _LAST_WD_OBJ_COUNT = cur_obj_count

        for ng, plan in plans:
            if _commit_ao_router(ng, plan, staged_atlases.get(ng.as_pointer())):
                updated += 1

        new_objs_sig = [
            _obj_state_entry(obj, ao_img, img_tokens)
            for obj, ao_img in obj_records
            if ao_img is not None
        ]
        new_groups_sig = tuple(
            (
                g.as_pointer(),
                getattr(get_wear_dirt_default_ao_image(g), "as_pointer", lambda: 0)(),
                g.get(_WD_ROUTER_SIG_PROP, ""),
                tuple(sorted(m.as_pointer() for m in group_to_mats.get(g.as_pointer(), ()))),
            )
            for g in wd_groups
        )
        _LAST_WD_SYNC_SIG = (tuple(new_objs_sig), new_groups_sig)
    finally:
        _SYNCING_WD_MASKS = False
    return updated


@persistent
def _on_depsgraph_sync_wear_dirt(_scene=None, depsgraph=None) -> None:
    sync_wear_dirt_bindings(force=False, depsgraph=depsgraph)


@persistent
def _on_load_pre_wear_dirt(_dummy=None) -> None:
    _reset_wd_sync_caches()


@persistent
def _on_reset_wear_dirt(_dummy=None) -> None:
    _reset_wd_sync_caches()
    if any(g.get(_WD_MASK_FLAG) for g in bpy.data.node_groups):
        sync_wear_dirt_bindings(force=True)


def register_wear_dirt_handlers() -> None:
    for h_name in _HANDLER_NAMES:
        h_list = getattr(bpy.app.handlers, h_name, None)
        if h_list is None:
            continue
        if h_name == "depsgraph_update_post":
            fn = _on_depsgraph_sync_wear_dirt
        elif h_name == "load_pre":
            fn = _on_load_pre_wear_dirt
        else:
            fn = _on_reset_wear_dirt
        if fn not in h_list:
            h_list.append(fn)


def unregister_wear_dirt_handlers() -> None:
    _reset_wd_sync_caches()
    for h_name in _HANDLER_NAMES:
        h_list = getattr(bpy.app.handlers, h_name, None)
        if h_list is None:
            continue
        for fn in (_on_depsgraph_sync_wear_dirt, _on_load_pre_wear_dirt, _on_reset_wear_dirt):
            while fn in h_list:
                h_list.remove(fn)


def _create_short_ao_image(obj: bpy.types.Object, res: int, tiles: list[int]) -> bpy.types.Image:
    """Create a fresh Non-Color float Short AO image (single-tile or TILED UDIM)."""
    use_udim = len(tiles) > 1 or (len(tiles) == 1 and tiles[0] != 1001)
    base_name = f"{obj.name}_ShortAO"
    img = bpy.data.images.new(
        name=base_name,
        width=res,
        height=res,
        alpha=False,
        float_buffer=True,
        tiled=use_udim,
        is_data=True,
    )
    img.colorspace_settings.name = "Non-Color"
    img["bp_is_short_ao"] = True

    if use_udim:
        existing_tiles = {int(t.number) for t in img.tiles}
        for tnum in tiles:
            if tnum in existing_tiles:
                continue
            with bpy.context.temp_override(edit_image=img):
                bpy.ops.image.tile_add(
                    number=int(tnum),
                    count=1,
                    label="",
                    fill=True,
                    color=(1.0, 1.0, 1.0, 1.0),
                    generated_type="BLANK",
                    width=res,
                    height=res,
                    float=True,
                    alpha=False,
                )
    return img


def _pack_short_ao_image(context: bpy.types.Context, img: bpy.types.Image) -> None:
    """Persistently pack single-tile or UDIM Short AO pixels into the .blend file."""
    if img.source == "TILED" or len(getattr(img, "tiles", ())) > 1:
        iset = context.scene.render.image_settings
        prev_iset = (iset.file_format, iset.color_mode, iset.color_depth)
        prev_fp = img.filepath_raw
        try:
            iset.file_format = "OPEN_EXR"
            iset.color_mode = "RGB"
            iset.color_depth = "32"
            with tempfile.TemporaryDirectory(prefix="bp_short_ao_udim_") as u_td:
                img.filepath_raw = str(Path(u_td) / "short_ao.<UDIM>.exr")
                img.file_format = "OPEN_EXR"
                img.save()
                img.pack()
        finally:
            iset.file_format, iset.color_mode, iset.color_depth = prev_iset
            img.filepath_raw = prev_fp
    else:
        img.pack()


def _report_ao_error(operator: bpy.types.Operator | None, lines: list[str]) -> None:
    if operator is not None:
        try:
            operator.report({"WARNING"}, " ".join(lines))
        except (ReferenceError, RuntimeError):
            pass
    popup_message(lines, title="Short AO Bake", icon="ERROR")


def bake_short_ao(
    context: bpy.types.Context,
    objs: list[bpy.types.Object] | None = None,
    distance: float | None = None,
    resolution: int | None = None,
    samples: int | None = None,
    only_local: bool | None = None,
    margin: int | None = None,
    ensure_curvature: bool = True,
    operator: bpy.types.Operator | None = None,
) -> dict[bpy.types.Object, bpy.types.Image]:
    """Bake short-distance proximity AO onto each mesh object transactionally and pack the result."""
    global _SYNCING_WD_MASKS
    from . import baker, curvature

    props = get_scene_props(context)
    if objs is None:
        selected = [o for o in getattr(context, "selected_objects", ()) if o is not None and o.type == "MESH"]
        act = getattr(context, "active_object", None)
        if selected:
            candidates = selected
        elif act is not None and act.type == "MESH":
            candidates = [act]
        else:
            candidates = []
    else:
        candidates = [o for o in objs if o is not None and o.type == "MESH"]

    if not candidates:
        _report_ao_error(operator, ["Select at least one mesh object to bake Short AO."])
        return {}

    errors: list[str] = []
    obj_tiles: dict[bpy.types.Object, list[int]] = {}
    target_objs: list[bpy.types.Object] = []
    renderable_cols = baker._collect_renderable_collection_ptrs(context.scene)

    for obj in candidates:
        if obj.data is None or len(obj.data.polygons) == 0:
            errors.append(f"'{obj.name}' has no mesh faces to bake.")
            continue
        if not obj.data.uv_layers:
            errors.append(f"'{obj.name}' has no UV map.")
            continue
        if not baker._is_object_enabled_for_render(context.scene, obj, renderable_cols):
            errors.append(f"'{obj.name}' is disabled in render.")
            continue
        if obj.mode == "EDIT":
            try:
                obj.update_from_editmode()
            except RuntimeError:
                pass
        tiles, err = baker._collect_material_udim_tiles(obj, None)
        if err or not tiles:
            msg = (err or "Invalid UV coordinates for UDIM tiles.").replace("Smart Cache", "Short AO Bake")
            errors.append(f"'{obj.name}': {msg}")
            continue
        if any(t < 1001 or t > 2000 for t in tiles):
            errors.append(f"'{obj.name}': UDIM tile out of supported range.")
            continue
        obj_tiles[obj] = tiles
        target_objs.append(obj)

    if errors or not target_objs:
        _report_ao_error(operator, errors or ["No valid mesh objects to bake Short AO."])
        return {}

    dist_val = float(distance if distance is not None else (props.short_ao_distance if props else 0.25))
    dist_val = max(0.001, dist_val)
    res_val = int(resolution if resolution is not None else (props.short_ao_size if props else "1024"))
    samp_val = max(1, int(samples if samples is not None else (props.short_ao_samples if props else 16)))
    local_flag = bool(only_local if only_local is not None else (props.short_ao_only_local if props else False))
    margin_val = int(margin if margin is not None else max(2, res_val // 128))

    # Track any temporary fallback materials assigned to meshes with empty or nodeless slots
    temp_mat: bpy.types.Material | None = None
    temp_slot_restores: list[tuple[bpy.types.Object, int, bool, bpy.types.Material | None]] = []
    for obj in target_objs:
        if len(obj.material_slots) == 0:
            if temp_mat is None:
                temp_mat = bpy.data.materials.new("#bp_tmp_short_ao_mat")
                ensure_material_node_tree(temp_mat)
            obj.data.materials.append(temp_mat)
            temp_slot_restores.append((obj, len(obj.material_slots) - 1, True, None))
        else:
            for slot_idx, slot in enumerate(obj.material_slots):
                prev_m = slot.material
                if prev_m is None or getattr(prev_m, "node_tree", None) is None:
                    if temp_mat is None:
                        temp_mat = bpy.data.materials.new("#bp_tmp_short_ao_mat")
                        ensure_material_node_tree(temp_mat)
                    slot.material = temp_mat
                    temp_slot_restores.append((obj, slot_idx, False, prev_m))

    staged_images: dict[bpy.types.Object, bpy.types.Image] = {}
    created_temp_images: list[bpy.types.Image] = []
    superseded_imgs: list[bpy.types.Image] = []
    committed = False

    try:
        try:
            with baker._BakeStateGuard(context, target_objs, props, force_single_bake=True) as guard:
                context.scene.cycles.samples = samp_val
                context.scene.render.bake.margin = margin_val

                for obj in target_objs:
                    tiles = obj_tiles[obj]
                    ao_img = _create_short_ao_image(obj, res_val, tiles)
                    created_temp_images.append(ao_img)

                    mats: list[bpy.types.Material] = []
                    seen_m: set[int] = set()
                    for slot in obj.material_slots:
                        m = slot.material
                        if m is not None and m.node_tree is not None and m.as_pointer() not in seen_m:
                            seen_m.add(m.as_pointer())
                            mats.append(m)

                    per_mat_temp: list[tuple[bpy.types.NodeTree, list[bpy.types.Node]]] = []
                    try:
                        for mat in mats:
                            nt = mat.node_tree
                            mat_out = baker._find_active_output(nt)
                            if mat_out is None:
                                mat_out = nt.nodes.new("ShaderNodeOutputMaterial")
                                mat_out.is_active_output = True
                                guard.temp_nodes.append((nt, mat_out))
                            surf_in = mat_out.inputs.get("Surface")
                            if surf_in is None:
                                continue

                            ao_n = nt.nodes.new("ShaderNodeAmbientOcclusion")
                            ao_n.name = "#bp_tmp_short_ao_n"
                            ao_n.samples = samp_val
                            ao_n.only_local = local_flag
                            ao_n.inputs["Distance"].default_value = dist_val

                            em_n = nt.nodes.new("ShaderNodeEmission")
                            em_n.name = "#bp_tmp_short_ao_em"

                            tex_n = nt.nodes.new("ShaderNodeTexImage")
                            tex_n.name = "#bp_tmp_short_ao_tex"
                            tex_n.image = ao_img

                            for lk in list(surf_in.links):
                                nt.links.remove(lk)
                            nt.links.new(ao_n.outputs["AO"], em_n.inputs["Color"])
                            nt.links.new(em_n.outputs["Emission"], surf_in)
                            nt.nodes.active = tex_n

                            guard.dirty_surface_mats.add(mat.as_pointer())
                            per_mat_temp.append((nt, [ao_n, em_n, tex_n]))

                        vl_objs = context.view_layer.objects
                        for o in list(context.selected_objects):
                            o.select_set(False)
                        obj.select_set(True)
                        vl_objs.active = obj

                        bpy.ops.object.bake(type="EMIT")
                        _pack_short_ao_image(context, ao_img)
                        staged_images[obj] = ao_img
                    finally:
                        guard.restore_material_surfaces(only_dirty=True)
                        for nt, created_nodes in per_mat_temp:
                            for tn in created_nodes:
                                try:
                                    nt.nodes.remove(tn)
                                except (ReferenceError, RuntimeError):
                                    pass
        except (RuntimeError, OSError, ValueError) as exc:
            _report_ao_error(operator, [f"Short AO bake failed: {exc}"])
            return {}

        # Stage newly baked images and verify atlas sync BEFORE committing
        prev_ao_assignments: list[tuple[bpy.types.Object, bpy.types.Image | None]] = []
        _SYNCING_WD_MASKS = True
        try:
            for obj, ao_img in staged_images.items():
                oprops = get_object_props(obj)
                if oprops is not None:
                    prev_img = getattr(oprops, "short_ao_image", None)
                    prev_ao_assignments.append((obj, prev_img))
                    if prev_img is not None and prev_img != ao_img and prev_img.get("bp_is_short_ao"):
                        superseded_imgs.append(prev_img)
                    oprops.short_ao_image = ao_img
        finally:
            _SYNCING_WD_MASKS = False

        try:
            sync_wear_dirt_bindings(force=True, force_atlas=True, raise_on_error=True)
        except (RuntimeError, OSError, ValueError) as exc:
            _SYNCING_WD_MASKS = True
            try:
                for obj, prev_img in prev_ao_assignments:
                    oprops = get_object_props(obj)
                    if oprops is not None:
                        oprops.short_ao_image = prev_img
            finally:
                _SYNCING_WD_MASKS = False
            _report_ao_error(operator, [f"Short AO atlas update failed: {exc}"])
            return {}

        committed = True

        if ensure_curvature:
            contrast = props.curvature_contrast if props else 2.0
            smooth = props.curvature_smooth_iters if props else 1
            for obj in staged_images:
                if curvature.needs_curvature_update(obj):
                    curvature.bake_curvature_attributes(obj, contrast=contrast, smooth_iters=smooth)

        # Clean superseded short-AO images that now have 0 real users
        for old_im in superseded_imgs:
            try:
                if old_im.name in bpy.data.images and old_im.users == 0:
                    bpy.data.images.remove(old_im, do_unlink=True)
            except (ReferenceError, RuntimeError):
                pass
    finally:
        if not committed:
            for im in created_temp_images:
                try:
                    if im.name in bpy.data.images:
                        bpy.data.images.remove(im, do_unlink=True)
                except (ReferenceError, RuntimeError):
                    pass
        for obj, slot_idx, appended, prev_m in reversed(temp_slot_restores):
            try:
                if appended and obj.data is not None:
                    obj.data.materials.clear()
                elif slot_idx < len(obj.material_slots):
                    obj.material_slots[slot_idx].material = prev_m
            except (ReferenceError, RuntimeError):
                pass
        if temp_mat is not None and temp_mat.name in bpy.data.materials:
            try:
                bpy.data.materials.remove(temp_mat, do_unlink=True)
            except (ReferenceError, RuntimeError):
                pass

    return staged_images


def _build_width_branch(
    ng: bpy.types.NodeTree,
    source_sock: bpy.types.NodeSocket,
    width_sock: bpy.types.NodeSocket,
    softness_sock: bpy.types.NodeSocket,
    strength_sock: bpy.types.NodeSocket,
    grunge_delta_sock: bpy.types.NodeSocket,
    branch_grunge_sock: bpy.types.NodeSocket,
    y_base: float,
) -> bpy.types.NodeSocket:
    """Build a re-bake-free width/softness/strength/grunge branch keeping source==0 strictly 0."""
    nodes = ng.nodes
    links = ng.links

    # f_mod = clamp(source * (1 + g_delta * branch_grunge), 0, 1)
    madd_bg = nodes.new("ShaderNodeMath")
    madd_bg.operation = "MULTIPLY_ADD"
    madd_bg.inputs[2].default_value = 1.0
    madd_bg.location = (-240.0, y_base - 80.0)
    links.new(grunge_delta_sock, madd_bg.inputs[0])
    links.new(branch_grunge_sock, madd_bg.inputs[1])

    f_mod = nodes.new("ShaderNodeMath")
    f_mod.operation = "MULTIPLY"
    f_mod.use_clamp = True
    f_mod.location = (0.0, y_base)
    links.new(source_sock, f_mod.inputs[0])
    links.new(madd_bg.outputs["Value"], f_mod.inputs[1])

    # from_min = clamp(1 - width, 0.0005, 0.999)
    inv_w = nodes.new("ShaderNodeMath")
    inv_w.operation = "SUBTRACT"
    inv_w.inputs[0].default_value = 1.0
    inv_w.location = (-360.0, y_base - 220.0)
    links.new(width_sock, inv_w.inputs[1])

    from_min = nodes.new("ShaderNodeClamp")
    from_min.inputs["Min"].default_value = 0.0005
    from_min.inputs["Max"].default_value = 0.999
    from_min.location = (-180.0, y_base - 220.0)
    links.new(inv_w.outputs["Value"], from_min.inputs["Value"])

    # from_max = clamp(from_min + max(softness, 0.001), 0.0015, 1.0)
    soft_min = nodes.new("ShaderNodeMath")
    soft_min.operation = "MAXIMUM"
    soft_min.inputs[1].default_value = 0.001
    soft_min.location = (-360.0, y_base - 360.0)
    links.new(softness_sock, soft_min.inputs[0])

    raw_max = nodes.new("ShaderNodeMath")
    raw_max.operation = "ADD"
    raw_max.location = (-180.0, y_base - 360.0)
    links.new(from_min.outputs["Result"], raw_max.inputs[0])
    links.new(soft_min.outputs["Value"], raw_max.inputs[1])

    from_max = nodes.new("ShaderNodeClamp")
    from_max.inputs["Min"].default_value = 0.0015
    from_max.inputs["Max"].default_value = 1.0
    from_max.location = (0.0, y_base - 300.0)
    links.new(raw_max.outputs["Value"], from_max.inputs["Value"])

    # Map Range [from_min, from_max] -> [0, 1]
    mr = nodes.new("ShaderNodeMapRange")
    mr.clamp = True
    mr.inputs["To Min"].default_value = 0.0
    mr.inputs["To Max"].default_value = 1.0
    mr.location = (200.0, y_base - 40.0)
    links.new(f_mod.outputs["Value"], mr.inputs["Value"])
    links.new(from_min.outputs["Result"], mr.inputs["From Min"])
    links.new(from_max.outputs["Result"], mr.inputs["From Max"])

    # Gate strictly to 0 when Width == 0
    w_gate = nodes.new("ShaderNodeMath")
    w_gate.operation = "MULTIPLY"
    w_gate.use_clamp = True
    w_gate.inputs[1].default_value = 100.0
    w_gate.location = (200.0, y_base - 240.0)
    links.new(width_sock, w_gate.inputs[0])

    gated = nodes.new("ShaderNodeMath")
    gated.operation = "MULTIPLY"
    gated.use_clamp = True
    gated.location = (400.0, y_base - 80.0)
    links.new(mr.outputs["Result"], gated.inputs[0])
    links.new(w_gate.outputs["Value"], gated.inputs[1])

    # Apply Strength
    out_mul = nodes.new("ShaderNodeMath")
    out_mul.operation = "MULTIPLY"
    out_mul.use_clamp = True
    out_mul.location = (580.0, y_base - 80.0)
    links.new(gated.outputs["Value"], out_mul.inputs[0])
    links.new(strength_sock, out_mul.inputs[1])
    return out_mul.outputs["Value"]


def _create_wear_dirt_tree(default_ao_image: bpy.types.Image | None = None) -> bpy.types.ShaderNodeTree:
    ng = bpy.data.node_groups.new("BP Wear & Dirt", "ShaderNodeTree")
    ng[_WD_MASK_FLAG] = True

    nodes = ng.nodes
    links = ng.links

    gin = nodes.new("NodeGroupInput")
    gin["bp_wd_role"] = "INPUT"
    gin.location = (-1350.0, 120.0)

    gout = nodes.new("NodeGroupOutput")
    gout["bp_wd_role"] = "OUTPUT"
    gout.location = (1280.0, 0.0)

    # Outputs
    _add_socket(ng, "Mask", "OUTPUT", "NodeSocketFloat")
    _add_socket(ng, "Wear Mask", "OUTPUT", "NodeSocketFloat")
    _add_socket(ng, "Dirt Mask", "OUTPUT", "NodeSocketFloat")
    _add_socket(ng, "Short AO", "OUTPUT", "NodeSocketFloat")

    # Top-level inputs
    _add_socket(ng, "Global Strength", "INPUT", "NodeSocketFloat", default=1.0, min_val=0.0, max_val=2.0)
    _add_socket(ng, "Wear Strength", "INPUT", "NodeSocketFloat", default=1.0, min_val=0.0, max_val=2.0)
    _add_socket(ng, "Wear Width", "INPUT", "NodeSocketFloat", default=0.45, min_val=0.0, max_val=1.0)
    _add_socket(ng, "Dirt Strength", "INPUT", "NodeSocketFloat", default=1.0, min_val=0.0, max_val=2.0)
    _add_socket(ng, "Dirt Width", "INPUT", "NodeSocketFloat", default=0.45, min_val=0.0, max_val=1.0)
    _add_socket(ng, "Grunge Strength", "INPUT", "NodeSocketFloat", default=0.45, min_val=0.0, max_val=1.0)
    _add_socket(ng, "Grunge Scale", "INPUT", "NodeSocketFloat", default=3.0, min_val=0.01, max_val=100.0)
    _add_socket(ng, "Invert", "INPUT", "NodeSocketFloat", default=0.0, min_val=0.0, max_val=1.0)

    # Collapsible detail panels
    wear_panel = ng.interface.new_panel("Edge Wear", default_closed=True)
    _add_socket(ng, "Wear Softness", "INPUT", "NodeSocketFloat", default=0.25, min_val=0.0, max_val=1.0, parent=wear_panel)
    _add_socket(ng, "Wear Grunge", "INPUT", "NodeSocketFloat", default=1.0, min_val=0.0, max_val=2.0, parent=wear_panel)

    dirt_panel = ng.interface.new_panel("Proximity Dirt", default_closed=True)
    _add_socket(ng, "Dirt Softness", "INPUT", "NodeSocketFloat", default=0.30, min_val=0.0, max_val=1.0, parent=dirt_panel)
    _add_socket(ng, "AO Weight", "INPUT", "NodeSocketFloat", default=1.0, min_val=0.0, max_val=2.0, parent=dirt_panel)
    _add_socket(ng, "Cavity Weight", "INPUT", "NodeSocketFloat", default=0.5, min_val=0.0, max_val=2.0, parent=dirt_panel)
    _add_socket(ng, "Dirt Grunge", "INPUT", "NodeSocketFloat", default=1.0, min_val=0.0, max_val=2.0, parent=dirt_panel)

    grunge_panel = ng.interface.new_panel("Grunge Settings", default_closed=True)
    _add_socket(ng, "Grunge Seed", "INPUT", "NodeSocketFloat", default=16.0, parent=grunge_panel)
    _add_socket(ng, "Grunge Details", "INPUT", "NodeSocketFloat", default=8.0, min_val=0.0, max_val=16.0, parent=grunge_panel)
    _add_socket(ng, "Grunge Contrast", "INPUT", "NodeSocketFloat", default=2.5, min_val=0.0, max_val=20.0, parent=grunge_panel)
    _add_socket(ng, "Custom Grunge", "INPUT", "NodeSocketFloat", default=0.5, min_val=0.0, max_val=1.0, parent=grunge_panel)
    _add_socket(ng, "Custom Grunge Mix", "INPUT", "NodeSocketFloat", default=0.0, min_val=0.0, max_val=1.0, parent=grunge_panel)

    # Geometry curvature attributes
    edges_attr = nodes.new("ShaderNodeAttribute")
    edges_attr.attribute_type = "GEOMETRY"
    edges_attr.attribute_name = "bp_edges"
    edges_attr.location = (-1080.0, 380.0)

    cavity_attr = nodes.new("ShaderNodeAttribute")
    cavity_attr.attribute_type = "GEOMETRY"
    cavity_attr.attribute_name = "bp_cavity"
    cavity_attr.location = (-1080.0, -140.0)

    # Per-object Short AO router placeholders & AO hub
    default_ao_tex = nodes.new("ShaderNodeTexImage")
    default_ao_tex["bp_wd_role"] = "DEFAULT_AO_TEX"
    default_ao_tex.name = "BP_WD_Tex_DefaultAO"
    default_ao_tex.image = default_ao_image
    default_ao_tex.interpolation = "Linear"
    default_ao_tex.location = (-1380.0, -180.0)

    ao_hub = nodes.new("NodeReroute")
    ao_hub["bp_wd_role"] = "AO_HUB"
    ao_hub.name = "BP_WD_AOHub"
    ao_hub.location = (-680.0, -340.0)

    _rebuild_ao_router(ng, default_ao_image, [])

    # ao_inv = clamp(1 - Short AO, 0, 1)
    ao_inv = nodes.new("ShaderNodeMath")
    ao_inv.operation = "SUBTRACT"
    ao_inv.use_clamp = True
    ao_inv.inputs[0].default_value = 1.0
    ao_inv.location = (-860.0, -340.0)
    links.new(ao_hub.outputs[0], ao_inv.inputs[1])

    # dirt_source = clamp(max(ao_inv * AO Weight, bp_cavity * Cavity Weight), 0, 1)
    ao_w_mul = nodes.new("ShaderNodeMath")
    ao_w_mul.operation = "MULTIPLY"
    ao_w_mul.location = (-660.0, -300.0)
    links.new(ao_inv.outputs["Value"], ao_w_mul.inputs[0])
    links.new(gin.outputs["AO Weight"], ao_w_mul.inputs[1])

    cav_w_mul = nodes.new("ShaderNodeMath")
    cav_w_mul.operation = "MULTIPLY"
    cav_w_mul.location = (-660.0, -140.0)
    links.new(cavity_attr.outputs["Fac"], cav_w_mul.inputs[0])
    links.new(gin.outputs["Cavity Weight"], cav_w_mul.inputs[1])

    dirt_src = nodes.new("ShaderNodeMath")
    dirt_src.operation = "MAXIMUM"
    dirt_src.use_clamp = True
    dirt_src.location = (-460.0, -220.0)
    links.new(ao_w_mul.outputs["Value"], dirt_src.inputs[0])
    links.new(cav_w_mul.outputs["Value"], dirt_src.inputs[1])

    # Built-in BP Grunge (Result output ONLY -> zero Bump nodes!)
    grunge_nt = load_node_group_datablock("BP Grunge", single_user=False)
    grunge_grp = nodes.new("ShaderNodeGroup")
    grunge_grp.node_tree = grunge_nt
    grunge_grp.name = "BP_WD_Grunge"
    grunge_grp.location = (-1040.0, 120.0)
    if "Seed" in grunge_grp.inputs:
        links.new(gin.outputs["Grunge Seed"], grunge_grp.inputs["Seed"])
    if "Scale" in grunge_grp.inputs:
        links.new(gin.outputs["Grunge Scale"], grunge_grp.inputs["Scale"])
    if "Details" in grunge_grp.inputs:
        links.new(gin.outputs["Grunge Details"], grunge_grp.inputs["Details"])
    if "Contrast" in grunge_grp.inputs:
        links.new(gin.outputs["Grunge Contrast"], grunge_grp.inputs["Contrast"])

    grunge_mix = nodes.new("ShaderNodeMix")
    grunge_mix.data_type = "FLOAT"
    grunge_mix.clamp_factor = True
    grunge_mix.location = (-800.0, 120.0)
    gf, ga, gb, g_res = mix_sockets(grunge_mix)
    links.new(gin.outputs["Custom Grunge Mix"], gf)
    links.new(grunge_grp.outputs["Result"], ga)
    links.new(gin.outputs["Custom Grunge"], gb)

    # g_delta = ((grunge * 1.6) - 0.8) * Grunge Strength == (grunge - 0.5) * 1.6 * Grunge Strength
    g_madd = nodes.new("ShaderNodeMath")
    g_madd.operation = "MULTIPLY_ADD"
    g_madd.inputs[1].default_value = 1.6
    g_madd.inputs[2].default_value = -0.8
    g_madd.location = (-560.0, 120.0)
    links.new(g_res, g_madd.inputs[0])

    g_str = nodes.new("ShaderNodeMath")
    g_str.operation = "MULTIPLY"
    g_str.location = (-340.0, 120.0)
    links.new(g_madd.outputs["Value"], g_str.inputs[0])
    links.new(gin.outputs["Grunge Strength"], g_str.inputs[1])

    wear_out = _build_width_branch(
        ng,
        edges_attr.outputs["Fac"],
        gin.outputs["Wear Width"],
        gin.outputs["Wear Softness"],
        gin.outputs["Wear Strength"],
        g_str.outputs["Value"],
        gin.outputs["Wear Grunge"],
        y_base=420.0,
    )
    dirt_out = _build_width_branch(
        ng,
        dirt_src.outputs["Value"],
        gin.outputs["Dirt Width"],
        gin.outputs["Dirt Softness"],
        gin.outputs["Dirt Strength"],
        g_str.outputs["Value"],
        gin.outputs["Dirt Grunge"],
        y_base=-220.0,
    )

    links.new(wear_out, gout.inputs["Wear Mask"])
    links.new(dirt_out, gout.inputs["Dirt Mask"])
    links.new(ao_hub.outputs[0], gout.inputs["Short AO"])

    # Combined = clamp(max(Wear Mask, Dirt Mask) * Global Strength, 0, 1)
    comb_max = nodes.new("ShaderNodeMath")
    comb_max.operation = "MAXIMUM"
    comb_max.use_clamp = True
    comb_max.location = (760.0, 120.0)
    links.new(wear_out, comb_max.inputs[0])
    links.new(dirt_out, comb_max.inputs[1])

    comb_mul = nodes.new("ShaderNodeMath")
    comb_mul.operation = "MULTIPLY"
    comb_mul.use_clamp = True
    comb_mul.location = (920.0, 120.0)
    links.new(comb_max.outputs["Value"], comb_mul.inputs[0])
    links.new(gin.outputs["Global Strength"], comb_mul.inputs[1])

    inv_sub = nodes.new("ShaderNodeMath")
    inv_sub.operation = "SUBTRACT"
    inv_sub.inputs[0].default_value = 1.0
    inv_sub.location = (920.0, -40.0)
    links.new(comb_mul.outputs["Value"], inv_sub.inputs[1])

    inv_mix = nodes.new("ShaderNodeMix")
    inv_mix.data_type = "FLOAT"
    inv_mix.clamp_factor = True
    inv_mix.location = (1100.0, 120.0)
    ifac, ia, ib, ires = mix_sockets(inv_mix)
    links.new(gin.outputs["Invert"], ifac)
    links.new(comb_mul.outputs["Value"], ia)
    links.new(inv_sub.outputs["Value"], ib)
    links.new(ires, gout.inputs["Mask"])
    return ng


def build_wear_dirt_mask(
    context: bpy.types.Context,
    default_ao_image: bpy.types.Image | None = None,
    ensure_curvature: bool = True,
    auto_wire: bool = True,
) -> bpy.types.ShaderNodeGroup | None:
    """Insert a BP Wear & Dirt mask node into the active shader and wire it automatically."""
    from . import connections, curvature

    mat = get_active_material(context)
    if mat is None:
        popup_message(["Select an object with an active material first."], icon="INFO")
        return None
    tree = get_edit_node_tree(context) or ensure_material_node_tree(mat)
    if tree is None:
        return None

    obj = getattr(context, "active_object", None)
    props = get_scene_props(context)

    if ensure_curvature and curvature.needs_curvature_update(obj):
        contrast = props.curvature_contrast if props else 2.0
        smooth = props.curvature_smooth_iters if props else 1
        curvature.bake_curvature_attributes(obj, contrast=contrast, smooth_iters=smooth)

    previous = tree.nodes.active if (tree.nodes.active and tree.nodes.active.select) else None
    selected = [n for n in tree.nodes if n.select]

    ng = _create_wear_dirt_tree(default_ao_image=default_ao_image)
    deselect_nodes(tree.nodes)
    gnode = tree.nodes.new("ShaderNodeGroup")
    gnode.node_tree = ng
    gnode.name = "BP Wear & Dirt"
    gnode.label = "Wear & Dirt"
    if previous is not None:
        ui_scale = context.preferences.system.ui_scale or 1.0
        offset_x = (previous.dimensions.x / ui_scale) + 60.0
        gnode.location = (previous.location.x - max(offset_x, 240.0), previous.location.y)
    else:
        gnode.location = get_node_editor_center(context, gnode)

    if auto_wire:
        connections.auto_wire_after_add(tree, gnode, previous, selected)
    gnode.select = True
    tree.nodes.active = gnode
    sync_wear_dirt_bindings(force=True)
    register_wear_dirt_handlers()
    return gnode
