"""ID Map color extraction, 3D UV color picking, and per-object ID image slot routing."""

from __future__ import annotations

from collections import OrderedDict
import math

import bpy
from bpy.app.handlers import persistent
from mathutils import Vector

try:
    from bpy_extras.view3d_utils import region_2d_to_origin_3d, region_2d_to_vector_3d
except ImportError:  # pragma: no cover - fallback if view3d_utils unavailable
    region_2d_to_origin_3d = None
    region_2d_to_vector_3d = None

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
from .library_loader import make_single_user_group
from .node_builders import _add_socket, mix_sockets

_ID_MASK_FLAG = "bp_is_id_mask"
_ATLAS_FLAG = "bp_is_id_router_atlas"
_ID_SLOT_ATTR = "bp_id_map_slot"
_ID_ATLAS_OFF_ATTR = "bp_id_atlas_off"
_ID_ATLAS_BBOX_ATTR = "bp_id_atlas_bbox"
_IMG_SLOT_PROP = "bp_id_slot_id"
_ROUTER_SIG_PROP = "bp_id_router_sig"
_ROUTER_ROLES = frozenset(
    {
        "ROUTER_ATTR",
        "ROUTER_TEX",
        "ROUTER_CMP",
        "ROUTER_MIX",
        "ROUTER_VALID",
        "ROUTER_DEFAULT_VALID",
        "ROUTER_ATLAS_TEX",
        "ROUTER_ATLAS_MATH",
    }
)
_COMB_ROLE = "COMB_CHAIN"
_SRGB_CSPACES = frozenset({"sRGB", "sRGB - Display"})
_MAX_ATLAS_SLOTS = 1000

_SYNCING_ID_MASKS = False
_LAST_SYNC_SIG: tuple | None = None
_TRACKED_OBJS: dict[int, str] = {}
_LAST_COMMITTED_OBJ_IMG: dict[int, str] = {}
_LAST_IMG_PLACEMENTS: dict[int, udim_atlas.AtlasPlacement] = {}
_TRACKED_INITIALIZED = False
_LAST_OBJ_COUNT = -1
_LAST_ATLAS_PTR_SIG: dict[int, tuple] = {}
# Keep a shared limit across single images and UDIM tiles. One 4K float RGBA buffer fits exactly.
_SAMPLE_CACHE_MAX_BYTES = 256 * 1024 * 1024
_SAMPLE_PIXELS: OrderedDict[
    tuple[int, int | None], tuple[bpy.types.Image, tuple, tuple[np.ndarray, int, int]]
] = OrderedDict()
_HANDLER_NAMES = ("depsgraph_update_post", "load_pre", "load_post", "undo_post", "redo_post")

srgb_to_linear_np = udim_atlas.srgb_to_linear_np
image_rgba_to_shader_linear = udim_atlas.image_rgba_to_shader_linear
try_image_rgba_to_shader_linear = udim_atlas.try_image_rgba_to_shader_linear
_read_single_image_rgba = udim_atlas.read_single_image_rgba
_find_packed_udim_file = udim_atlas.find_packed_udim_file
_read_udim_tile_rgba = udim_atlas.read_udim_tile_rgba


def _read_image_rgba_array(img: bpy.types.Image) -> tuple[np.ndarray, int, int] | None:
    """Read image pixels (supporting packed & multi-tile TILED UDIM images) as (H, W, 4) float32."""
    if getattr(img, "source", "") != "TILED":
        return _read_single_image_rgba(img)

    tiles = sorted(int(t.number) for t in getattr(img, "tiles", ())) or [1001]
    tile_arrays: list[np.ndarray] = []
    per_tile_budget = max(1024, (512 * 512) // max(1, len(tiles)))
    for tnum in tiles:
        loaded = _read_udim_tile_rgba(img, tnum)
        if loaded is None:
            continue
        arr, tw, th = loaded
        npx = tw * th
        if npx > per_tile_budget:
            stride = max(1, int(math.isqrt(npx // per_tile_budget)))
            arr = arr[::stride, ::stride]
        tile_arrays.append(arr.reshape((-1, 4)))

    if tile_arrays:
        merged = np.concatenate(tile_arrays, axis=0)
        n_rows = merged.shape[0]
        return merged.reshape((n_rows, 1, 4)), 1, n_rows
    return _read_single_image_rgba(img)


def extract_id_palette(
    img: bpy.types.Image | None,
    max_colors: int = 16,
    min_fraction: float = 0.002,
) -> list[tuple[tuple[float, float, float, float], float]]:
    """Extract dominant flat ID colors (converted to shader Linear RGBA) and coverage fractions."""
    if img is None:
        return []
    loaded = _read_image_rgba_array(img)
    if loaded is None:
        return []
    arr, w, h = loaded

    total_px = w * h
    max_sample = 512 * 512
    if total_px > max_sample:
        stride = max(1, int(math.isqrt(total_px // max_sample)))
        arr = arr[::stride, ::stride]

    flat = arr.reshape((-1, 4))
    if flat.shape[0] == 0:
        return []

    flat = flat[np.all(np.isfinite(flat), axis=1)]
    if flat.shape[0] == 0:
        return []

    opaque = flat[flat[:, 3] >= 0.05]
    if opaque.shape[0] > 0:
        flat = opaque

    n_samples = flat.shape[0]
    rgb = np.clip(flat[:, :3], 0.0, 1.0)
    quant_scale = 1000.0 if bool(getattr(img, "is_float", False)) else 255.0
    q_rgb = np.round(rgb * quant_scale).astype(np.int32)

    uniq_q, first_idx, counts = np.unique(q_rgb, axis=0, return_index=True, return_counts=True)
    order = np.argsort(-counts)

    merge_thresh_sq = 0.04 * 0.04
    clusters: list[tuple[np.ndarray, float, int]] = []  # (raw_rgba, raw_rgb_unit, total_count)

    for oi in order:
        idx = int(first_idx[oi])
        cnt = int(counts[oi])
        cand_rgb = uniq_q[oi].astype(np.float32) / quant_scale
        cand_rgba = flat[idx]

        merged = False
        for c_idx, (c_rgba, c_rgb, c_cnt) in enumerate(clusters):
            diff = cand_rgb - c_rgb
            if float(np.dot(diff, diff)) <= merge_thresh_sq:
                clusters[c_idx] = (c_rgba, c_rgb, c_cnt + cnt)
                merged = True
                break
        if not merged:
            clusters.append((cand_rgba, cand_rgb, cnt))

    clusters.sort(key=lambda item: -item[2])

    kept: list[tuple[np.ndarray, float]] = []
    for raw_rgba, _raw_rgb, c_cnt in clusters:
        frac = float(c_cnt) / float(n_samples)
        if kept and frac < min_fraction:
            break
        kept.append((raw_rgba, frac))
        if len(kept) >= max(1, int(max_colors)):
            break

    if not kept:
        return []

    batch_raw = np.stack([item[0] for item in kept], axis=0)
    batch_lin = try_image_rgba_to_shader_linear(batch_raw, img)
    if batch_lin is None:
        return []

    results: list[tuple[tuple[float, float, float, float], float]] = []
    for idx, (_raw_rgba, frac) in enumerate(kept):
        lin = batch_lin[idx]
        results.append(
            (
                (float(lin[0]), float(lin[1]), float(lin[2]), 1.0),
                frac,
            )
        )
    return results


def _prune_sample_pixels(updated_images: set[int], *, unidentified_update: bool = False) -> None:
    for key, (image, _meta, _pixels) in list(_SAMPLE_PIXELS.items()):
        try:
            stale = image.as_pointer() in updated_images or (unidentified_update and image.is_dirty)
        except ReferenceError:
            stale = True
        if stale:
            del _SAMPLE_PIXELS[key]


def start_id_color_sampling(img: bpy.types.Image) -> None:
    """Start a fresh sampling session for an image that may have unsaved edits."""
    if img.is_dirty:
        release_id_color_samples(img.as_pointer())


def release_id_color_samples(image_ptr: int) -> None:
    """Release the samples retained for an image by the viewport picker."""
    _prune_sample_pixels({image_ptr})


def _get_sample_pixels(
    img: bpy.types.Image, tile_num: int | None, reuse_dirty: bool,
) -> tuple[np.ndarray, int, int] | None:
    key = (img.as_pointer(), tile_num)
    # Direct callers may edit Image.pixels without sending a Blender update notification.
    can_cache = reuse_dirty or not img.is_dirty
    has_data = img.has_data
    if can_cache and has_data and key in _SAMPLE_PIXELS:
        cached_img, meta, pixels = _SAMPLE_PIXELS[key]
        if cached_img == img and meta == udim_atlas._collect_image_meta_key(img):
            _SAMPLE_PIXELS.move_to_end(key)
            return pixels

    _SAMPLE_PIXELS.pop(key, None)
    pixels = _read_single_image_rgba(img) if tile_num is None else _read_udim_tile_rgba(img, tile_num)
    if pixels is not None and can_cache:
        new_bytes = pixels[0].nbytes
        if new_bytes <= _SAMPLE_CACHE_MAX_BYTES:
            total_bytes = new_bytes + sum(entry[2][0].nbytes for entry in _SAMPLE_PIXELS.values())
            while total_bytes > _SAMPLE_CACHE_MAX_BYTES or len(_SAMPLE_PIXELS) >= 16:
                _, (_, _, evicted) = _SAMPLE_PIXELS.popitem(last=False)
                total_bytes -= evicted[0].nbytes
            _SAMPLE_PIXELS[key] = (img, udim_atlas._collect_image_meta_key(img), pixels)
    return pixels


def sample_id_image_at_uv(
    img: bpy.types.Image | None,
    uv: tuple[float, float],
    *,
    reuse_dirty: bool = False,
) -> tuple[float, float, float, float] | None:
    """Sample exact pixel color (shader Linear RGBA) from `img` at normalized or UDIM UV."""
    if img is None:
        return None
    u_raw, v_raw = float(uv[0]), float(uv[1])

    if getattr(img, "source", "") == "TILED":
        tu = math.floor(u_raw)
        tv = math.floor(v_raw)
        if tu < 0 or tu > 9 or tv < 0:
            return None
        tile_num = 1001 + tu + 10 * tv
        lu = u_raw - tu
        lv = v_raw - tv
        loaded = _get_sample_pixels(img, tile_num, reuse_dirty)
        if loaded is None:
            return None
        arr, tw, th = loaded
        x = min(tw - 1, max(0, int(math.floor(lu * tw))))
        y = min(th - 1, max(0, int(math.floor(lv * th))))
        px = arr[y, x]
        lin = try_image_rgba_to_shader_linear(px, img)
        if lin is None:
            return None
        return (float(lin[0]), float(lin[1]), float(lin[2]), 1.0)

    loaded = _get_sample_pixels(img, None, reuse_dirty)
    if loaded is None:
        return None
    arr, w, h = loaded
    u = u_raw % 1.0
    v = v_raw % 1.0
    x = min(w - 1, max(0, int(math.floor(u * w))))
    y = min(h - 1, max(0, int(math.floor(v * h))))
    px = arr[y, x]
    lin = try_image_rgba_to_shader_linear(px, img)
    if lin is None:
        return None
    return (float(lin[0]), float(lin[1]), float(lin[2]), 1.0)


def _barycentric_coords_3d(p: Vector, a: Vector, b: Vector, c: Vector) -> tuple[float, float, float]:
    """Compute barycentric weights (wa, wb, wc) of point `p` relative to triangle (a, b, c)."""
    v0 = b - a
    v1 = c - a
    v2 = p - a
    d00 = v0.dot(v0)
    d01 = v0.dot(v1)
    d11 = v1.dot(v1)
    d20 = v2.dot(v0)
    d21 = v2.dot(v1)
    denom = d00 * d11 - d01 * d01
    if abs(denom) <= 1e-12:
        return (1.0, 0.0, 0.0)
    wb = (d11 * d20 - d01 * d21) / denom
    wc = (d00 * d21 - d01 * d20) / denom
    wa = 1.0 - wb - wc
    return (wa, wb, wc)


def raycast_uv_on_object_ray(
    context: bpy.types.Context,
    obj: bpy.types.Object | None,
    world_origin: Vector,
    world_dir: Vector,
) -> tuple[float, float] | None:
    """Raycast world ray onto `obj` and interpolate active render UV (matching shader evaluation)."""
    if obj is None or obj.type != "MESH":
        return None
    depsgraph = context.evaluated_depsgraph_get()
    eval_obj = obj.evaluated_get(depsgraph)
    try:
        inv_mw = eval_obj.matrix_world.inverted()
    except ValueError:
        return None

    local_origin = inv_mw @ world_origin
    local_dir = inv_mw.to_3x3() @ world_dir
    if local_dir.length <= 1e-12:
        return None
    local_dir.normalize()

    hit, loc, _norm, poly_idx = eval_obj.ray_cast(local_origin, local_dir)
    if not hit or poly_idx < 0:
        return None

    me = eval_obj.to_mesh()
    try:
        uv_layer = next((uv for uv in me.uv_layers if uv.active_render), me.uv_layers.active)
        if uv_layer is None or len(uv_layer.data) == 0:
            return None
        me.calc_loop_triangles()
        best_weights: tuple[float, float, float] | None = None
        best_tri = None
        best_err = float("inf")
        for lt in me.loop_triangles:
            if lt.polygon_index != poly_idx:
                continue
            va = me.vertices[lt.vertices[0]].co
            vb = me.vertices[lt.vertices[1]].co
            vc = me.vertices[lt.vertices[2]].co
            wa, wb, wc = _barycentric_coords_3d(loc, va, vb, vc)
            err = max(0.0, -wa) + max(0.0, -wb) + max(0.0, -wc)
            if err < best_err:
                best_err = err
                best_weights = (wa, wb, wc)
                best_tri = lt
                if err <= 1e-5:
                    break
        if best_tri is None or best_weights is None:
            return None
        wa, wb, wc = best_weights
        uv0 = uv_layer.data[best_tri.loops[0]].uv
        uv1 = uv_layer.data[best_tri.loops[1]].uv
        uv2 = uv_layer.data[best_tri.loops[2]].uv
        u = wa * float(uv0.x) + wb * float(uv1.x) + wc * float(uv2.x)
        v = wa * float(uv0.y) + wb * float(uv1.y) + wc * float(uv2.y)
        return (u, v)
    finally:
        eval_obj.to_mesh_clear()


def raycast_uv_on_object(
    context: bpy.types.Context,
    obj: bpy.types.Object | None,
    region,
    rv3d,
    coord_2d: tuple[float, float],
) -> tuple[float, float] | None:
    """Raycast from 3D Viewport 2D cursor coordinates onto `obj` and interpolate active render UV."""
    if obj is None or obj.type != "MESH" or region is None or rv3d is None:
        return None
    if region_2d_to_origin_3d is None or region_2d_to_vector_3d is None:
        return None

    world_origin = region_2d_to_origin_3d(region, rv3d, coord_2d)
    world_dir = region_2d_to_vector_3d(region, rv3d, coord_2d)
    return raycast_uv_on_object_ray(context, obj, world_origin, world_dir)


def is_id_mask_node(node: bpy.types.Node | None) -> bool:
    return bool(
        node is not None
        and node.type == "GROUP"
        and node.node_tree is not None
        and node.node_tree.get(_ID_MASK_FLAG) is True
    )


def _resolve_node_tree(node_or_tree) -> bpy.types.NodeTree | None:
    if node_or_tree is None:
        return None
    if isinstance(node_or_tree, bpy.types.NodeTree):
        return node_or_tree
    return getattr(node_or_tree, "node_tree", None)


def _find_role_node(ng: bpy.types.NodeTree, role: str) -> bpy.types.Node | None:
    for n in ng.nodes:
        if n.get("bp_id_role") == role:
            return n
    return None


def get_id_mask_default_image(node_or_tree) -> bpy.types.Image | None:
    ng = _resolve_node_tree(node_or_tree)
    if ng is None:
        return None
    tex = _find_role_node(ng, "DEFAULT_TEX")
    if tex is not None and tex.type == "TEX_IMAGE":
        return tex.image
    for n in ng.nodes:
        if n.type == "TEX_IMAGE" and n.get("bp_id_role") not in _ROUTER_ROLES:
            return n.image
    return None


def set_id_mask_default_image(
    node: bpy.types.Node | None,
    img: bpy.types.Image | None,
    *,
    raise_on_error: bool = False,
) -> bool:
    if not is_id_mask_node(node):
        return False
    if img is not None and not udim_atlas.is_image_decodable(img):
        if raise_on_error:
            raise ValueError(f"Could not decode image pixels from '{img.filepath or img.name}'.")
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
    tex = _find_role_node(ng, "DEFAULT_TEX")
    if tex is None or tex.type != "TEX_IMAGE":
        if duplicated_ng is not None:
            node.node_tree = orig_ng
            if duplicated_ng.name in bpy.data.node_groups and duplicated_ng.users == 0:
                bpy.data.node_groups.remove(duplicated_ng, do_unlink=True)
        return False
    prev_img = tex.image
    tex.image = img
    try:
        sync_id_map_bindings(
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


def assign_object_id_map_image(
    obj: bpy.types.Object | None,
    img: bpy.types.Image | None,
    *,
    raise_on_error: bool = True,
) -> bool:
    """Assign `img` to `obj.bp_obj_props.id_map_image` and commit atlas sync atomically."""
    global _SYNCING_ID_MASKS
    if obj is None or getattr(obj, "type", None) != "MESH":
        return False
    oprops = get_object_props(obj)
    if oprops is None:
        return False
    if img is not None and not udim_atlas.is_image_decodable(img):
        if raise_on_error:
            raise ValueError(f"Could not decode image pixels from '{img.filepath or img.name}'.")
        return False
    prev_img = getattr(oprops, "id_map_image", None)
    _SYNCING_ID_MASKS = True
    try:
        oprops.id_map_image = img
    finally:
        _SYNCING_ID_MASKS = False
    try:
        sync_id_map_bindings(
            force=False,
            changed_objs=(obj,),
            force_atlas=False,
            force_atlas_for_changed=True,
            raise_on_error=True,
        )
    except (OSError, RuntimeError, ValueError):
        _SYNCING_ID_MASKS = True
        try:
            oprops.id_map_image = prev_img
        finally:
            _SYNCING_ID_MASKS = False
        if raise_on_error:
            raise
        return False
    return True


def resolve_id_image_source(
    obj: bpy.types.Object | None,
    node: bpy.types.Node | None = None,
    context: bpy.types.Context | None = None,
) -> tuple[bpy.types.Image | None, str]:
    """Return `(image, source_kind)` where kind is 'OBJECT', 'NODE_DEFAULT', 'SCENE_DEFAULT', or 'NONE'."""
    oprops = get_object_props(obj)
    ov = getattr(oprops, "id_map_image", None) if oprops is not None else None
    if ov is not None:
        return (ov, "OBJECT")
    if is_id_mask_node(node):
        d_img = get_id_mask_default_image(node)
        if d_img is not None:
            return (d_img, "NODE_DEFAULT")
    props = get_scene_props(context)
    if props is not None and getattr(props, "id_mask_source_image", None) is not None:
        return (props.id_mask_source_image, "SCENE_DEFAULT")
    return (None, "NONE")


def get_effective_id_image(
    obj: bpy.types.Object | None,
    node: bpy.types.Node | None = None,
    context: bpy.types.Context | None = None,
) -> tuple[bpy.types.Image | None, bool]:
    """Return (image, is_per_object_override) for `obj` and optional `BP ID Mask` node."""
    img, kind = resolve_id_image_source(obj, node=node, context=context)
    return (img, kind == "OBJECT")


def _reset_sync_caches() -> None:
    global _LAST_SYNC_SIG, _TRACKED_INITIALIZED, _LAST_OBJ_COUNT
    _LAST_SYNC_SIG = None
    _TRACKED_OBJS.clear()
    _LAST_COMMITTED_OBJ_IMG.clear()
    _LAST_IMG_PLACEMENTS.clear()
    _TRACKED_INITIALIZED = False
    _LAST_OBJ_COUNT = -1
    _LAST_ATLAS_PTR_SIG.clear()
    _SAMPLE_PIXELS.clear()
    udim_atlas.reset_content_cache()


def _is_atlas_eligible(img: bpy.types.Image | None) -> bool:
    return udim_atlas.inspect_image_atlas_footprint(img) is not None


def _pick_image_slot_id(
    img: bpy.types.Image,
    used_ids: set[int],
    *,
    eligible: bool | None = None,
    pending_writes: dict[int, tuple[bpy.types.Image, int]] | None = None,
) -> int:
    if eligible is None:
        eligible = _is_atlas_eligible(img)
    raw = img.get(_IMG_SLOT_PROP)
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
        img[_IMG_SLOT_PROP] = chosen
    return chosen


def _build_id_atlas_image(
    ng: bpy.types.NodeTree,
    atlas_entries: list[tuple[int, bpy.types.Image, udim_atlas.AtlasPlacement]],
) -> bpy.types.Image | None:
    loaded_tiles: list[tuple[int, bpy.types.Image, np.ndarray]] = []
    all_srgb = True
    for _sid, im, placement in atlas_entries:
        is_float = bool(getattr(im, "is_float", False))
        cs = getattr(getattr(im, "colorspace_settings", None), "name", "sRGB")
        if is_float or cs not in _SRGB_CSPACES:
            all_srgb = False

        if placement.is_tiled:
            src_tiles = [src_t for src_t, _dst_t in placement.tile_map]
            loaded_map = udim_atlas.read_all_udim_tiles_rgba(im, src_tiles)
            if loaded_map is None:
                return None
            for src_t, dst_t in placement.tile_map:
                loaded_tiles.append((dst_t, im, loaded_map[src_t][0]))
        else:
            loaded = udim_atlas.read_single_image_rgba(im)
            if loaded is None:
                return None
            loaded_tiles.append((placement.tile_map[0][1], im, loaded[0]))

    if all_srgb:
        tile_arrays = [(dst_t, arr) for dst_t, _im, arr in loaded_tiles]
        mode = "RGB_U8"
        colorspace = "sRGB"
    else:
        lin_tiles: list[tuple[int, np.ndarray]] = []
        hdr_needed = False
        for dst_t, im, arr in loaded_tiles:
            lin = image_rgba_to_shader_linear(arr, im)
            rgb = lin[..., :3]
            if float(np.nanmin(rgb)) < -1e-5 or float(np.nanmax(rgb)) > 1.0 + 1e-5:
                hdr_needed = True
            lin_tiles.append((dst_t, lin))
        tile_arrays = lin_tiles
        mode = "RGBA_EXR" if hdr_needed else "RGB_U16"
        colorspace = "Non-Color"

    return udim_atlas.build_packed_udim_atlas(
        f"#bp_id_atlas_{ng.name}",
        tile_arrays,
        mode=mode,
        colorspace=colorspace,
        flag_prop=_ATLAS_FLAG,
    )


def _plan_id_router(
    ng: bpy.types.NodeTree,
    default_img: bpy.types.Image | None,
    all_overrides: list[tuple[int, bpy.types.Image]],
    placements: dict[int, udim_atlas.AtlasPlacement],
    img_tokens: dict[int, str],
    force_atlas: bool = False,
) -> dict | None:
    """Compute whether `ng`'s router needs rebuilding and return its immutable rebuild plan."""
    default_tex = _find_role_node(ng, "DEFAULT_TEX")
    color_hub = _find_role_node(ng, "COLOR_HUB")
    valid_hub = _find_role_node(ng, "VALID_HUB")
    out_node = _find_role_node(ng, "OUTPUT")
    if default_tex is None or color_hub is None or valid_hub is None or out_node is None:
        return None

    distinct_atlas = [
        (sid, im)
        for sid, im in all_overrides
        if im != default_img and im.as_pointer() in placements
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
            if im != default_img and im.as_pointer() not in placements
        ]
    else:
        atlas_entries = []
        direct_overrides = [(sid, im) for sid, im in all_overrides if im != default_img]

    has_tiled = any(p.is_tiled for _sid, _im, p in atlas_entries)

    sig = str(
        (
            "ATLAS" if use_atlas else "DIRECT",
            default_img.name if default_img is not None else "",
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
        default_img.as_pointer() if default_img is not None else 0,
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
        if atlas_ok and ng.as_pointer() in _LAST_ATLAS_PTR_SIG:
            atlas_ok = _LAST_ATLAS_PTR_SIG[ng.as_pointer()] == ptr_sig
    else:
        atlas_ok = existing_atlas_tex is None

    if (
        not force_atlas
        and ng.get(_ROUTER_SIG_PROP) == sig
        and atlas_ok
        and color_hub.inputs[0].is_linked
        and valid_hub.inputs[0].is_linked
    ):
        _LAST_ATLAS_PTR_SIG[ng.as_pointer()] = ptr_sig
        return None

    return {
        "default_img": default_img,
        "atlas_entries": atlas_entries,
        "direct_overrides": direct_overrides,
        "has_tiled": has_tiled,
        "sig": sig,
        "ptr_sig": ptr_sig,
    }


def _commit_id_router(
    ng: bpy.types.NodeTree,
    plan: dict,
    prebuilt_atlas: bpy.types.Image | None,
) -> bool:
    """Apply a planned router update atomically using an already-built `prebuilt_atlas`."""
    default_tex = _find_role_node(ng, "DEFAULT_TEX")
    color_hub = _find_role_node(ng, "COLOR_HUB")
    valid_hub = _find_role_node(ng, "VALID_HUB")
    out_node = _find_role_node(ng, "OUTPUT")
    if default_tex is None or color_hub is None or valid_hub is None or out_node is None:
        return False

    default_img: bpy.types.Image | None = plan["default_img"]
    atlas_entries: list[tuple[int, bpy.types.Image, udim_atlas.AtlasPlacement]] = plan["atlas_entries"]
    direct_overrides: list[tuple[int, bpy.types.Image]] = list(plan["direct_overrides"])
    has_tiled: bool = plan["has_tiled"]

    if atlas_entries and prebuilt_atlas is None:
        direct_overrides = [(sid, im) for sid, im, _p in atlas_entries if im != default_img] + direct_overrides

    nodes = ng.nodes
    links = ng.links

    old_atlases = [
        n.image
        for n in nodes
        if n.get("bp_id_role") == "ROUTER_ATLAS_TEX"
        and getattr(n, "image", None) is not None
        and n.image.get(_ATLAS_FLAG)
    ]

    for hub in (color_hub, valid_hub):
        for lk in list(hub.inputs[0].links):
            links.remove(lk)

    for n in [node for node in nodes if node.get("bp_id_role") in _ROUTER_ROLES]:
        nodes.remove(n)

    default_tex.image = default_img
    default_tex.interpolation = "Closest"

    def_valid = nodes.new("ShaderNodeValue")
    def_valid["bp_id_role"] = "ROUTER_DEFAULT_VALID"
    def_valid.name = "BP_ID_DefaultValid"
    def_valid.location = (-1380.0, -260.0)
    def_valid.outputs[0].default_value = 1.0 if default_img is not None else 0.0

    cur_col: bpy.types.NodeSocket = default_tex.outputs["Color"]
    cur_valid: bpy.types.NodeSocket = def_valid.outputs["Value"]

    if prebuilt_atlas is not None:
        final_uv, use_atlas_sock = udim_atlas.build_udim_atlas_uv_nodes(
            ng,
            _ID_ATLAS_OFF_ATTR,
            _ID_ATLAS_BBOX_ATTR,
            "bp_id_role",
            "ROUTER_ATLAS_MATH",
            260.0,
            has_tiled=has_tiled,
        )
        atlas_tex = nodes.new("ShaderNodeTexImage")
        atlas_tex["bp_id_role"] = "ROUTER_ATLAS_TEX"
        atlas_tex.name = "BP_ID_AtlasTex"
        atlas_tex.image = prebuilt_atlas
        atlas_tex.interpolation = "Closest"
        atlas_tex.location = (-1180.0, 260.0)
        links.new(final_uv, atlas_tex.inputs["Vector"])

        mix_c = nodes.new("ShaderNodeMix")
        mix_c["bp_id_role"] = "ROUTER_MIX"
        mix_c.data_type = "RGBA"
        mix_c.clamp_factor = True
        mix_c.location = (-900.0, 260.0)
        cf, ca, cb, cr = mix_sockets(mix_c)
        links.new(use_atlas_sock, cf)
        links.new(cur_col, ca)
        links.new(atlas_tex.outputs["Color"], cb)
        cur_col = cr

        mix_v = nodes.new("ShaderNodeMix")
        mix_v["bp_id_role"] = "ROUTER_VALID"
        mix_v.data_type = "FLOAT"
        mix_v.clamp_factor = True
        mix_v.location = (-900.0, 80.0)
        vf, va, vb, vr = mix_sockets(mix_v)
        links.new(use_atlas_sock, vf)
        links.new(cur_valid, va)
        vb.default_value = 1.0
        cur_valid = vr

    if direct_overrides:
        slot_attr = nodes.new("ShaderNodeAttribute")
        slot_attr["bp_id_role"] = "ROUTER_ATTR"
        slot_attr.name = "BP_ID_SlotAttr"
        slot_attr.attribute_type = "OBJECT"
        slot_attr.attribute_name = _ID_SLOT_ATTR
        slot_attr.location = (-2360.0, 520.0 if prebuilt_atlas is not None else 120.0)

        y_start = 520.0 if prebuilt_atlas is not None else 240.0
        for idx, (slot_id, ov_img) in enumerate(direct_overrides):
            y_off = y_start + idx * 240.0
            ov_tex = nodes.new("ShaderNodeTexImage")
            ov_tex["bp_id_role"] = "ROUTER_TEX"
            ov_tex.name = f"BP_ID_Tex_Slot_{slot_id}"
            ov_tex.image = ov_img
            ov_tex.interpolation = "Closest"
            ov_tex.location = (-1380.0, y_off)

            cmp_n = nodes.new("ShaderNodeMath")
            cmp_n["bp_id_role"] = "ROUTER_CMP"
            cmp_n.operation = "COMPARE"
            cmp_n.inputs[1].default_value = float(slot_id)
            cmp_n.inputs[2].default_value = 0.25
            cmp_n.location = (-1120.0, y_off + 80.0)
            links.new(slot_attr.outputs["Fac"], cmp_n.inputs[0])

            mix_c = nodes.new("ShaderNodeMix")
            mix_c["bp_id_role"] = "ROUTER_MIX"
            mix_c.data_type = "RGBA"
            mix_c.clamp_factor = True
            mix_c.location = (-900.0 + (idx + 1) * 140.0, y_off)
            cf, ca, cb, cr = mix_sockets(mix_c)
            links.new(cmp_n.outputs["Value"], cf)
            links.new(cur_col, ca)
            links.new(ov_tex.outputs["Color"], cb)
            cur_col = cr

            mix_v = nodes.new("ShaderNodeMix")
            mix_v["bp_id_role"] = "ROUTER_VALID"
            mix_v.data_type = "FLOAT"
            mix_v.clamp_factor = True
            mix_v.location = (-900.0 + (idx + 1) * 140.0, y_off - 170.0)
            vf, va, vb, vr = mix_sockets(mix_v)
            links.new(cmp_n.outputs["Value"], vf)
            links.new(cur_valid, va)
            vb.default_value = 1.0
            cur_valid = vr

    links.new(cur_col, color_hub.inputs[0])
    links.new(cur_valid, valid_hub.inputs[0])
    if "ID Color" in out_node.inputs and not out_node.inputs["ID Color"].is_linked:
        links.new(color_hub.outputs[0], out_node.inputs["ID Color"])

    ng[_ROUTER_SIG_PROP] = plan["sig"]
    _LAST_ATLAS_PTR_SIG[ng.as_pointer()] = plan["ptr_sig"]
    ng.update_tag()

    # Remove old atlas images ONLY after all hubs & links are reconnected to `prebuilt_atlas`
    for old_im in old_atlases:
        if old_im == prebuilt_atlas:
            continue
        try:
            if old_im.name in bpy.data.images and old_im.users == 0:
                bpy.data.images.remove(old_im, do_unlink=True)
        except (ReferenceError, RuntimeError):
            pass

    if prebuilt_atlas is not None:
        clean_name = f"#bp_id_atlas_{ng.name}"
        if prebuilt_atlas.name != clean_name and clean_name not in bpy.data.images:
            try:
                prebuilt_atlas.name = clean_name
            except (ReferenceError, RuntimeError):
                pass
    return True


def _rebuild_id_router(
    ng: bpy.types.NodeTree,
    default_img: bpy.types.Image | None,
    all_overrides: list[tuple[int, bpy.types.Image]],
    force_atlas: bool = False,
) -> bool:
    """Update the per-object ID image router inside `ng` atomically."""
    img_tokens: dict[int, str] = {}
    ordered_imgs: list[bpy.types.Image] = []
    for _sid, im in all_overrides:
        if im is not None:
            iptr = im.as_pointer()
            if iptr not in img_tokens:
                img_tokens[iptr] = udim_atlas.get_image_content_token(im)
                ordered_imgs.append(im)
    placements = udim_atlas.pack_images_into_udim_grid(ordered_imgs)
    plan = _plan_id_router(ng, default_img, all_overrides, placements, img_tokens, force_atlas=force_atlas)
    if plan is None:
        return False
    atlas_img = _build_id_atlas_image(ng, plan["atlas_entries"]) if plan["atlas_entries"] else None
    return _commit_id_router(ng, plan, atlas_img)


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


def _obj_state_entry(obj: bpy.types.Object, ov_img: bpy.types.Image | None, img_tokens: dict[int, str]) -> tuple:
    slot_mats, data_mats = _obj_mat_pointers(obj)
    raw_slot = obj.get(_ID_SLOT_ATTR)
    iptr = ov_img.as_pointer() if ov_img is not None else 0
    return (
        obj.as_pointer(),
        iptr,
        img_tokens.get(iptr, ""),
        int(raw_slot) if isinstance(raw_slot, int) else -1,
        _prop_tuple(obj, _ID_ATLAS_OFF_ATTR),
        _prop_tuple(obj, _ID_ATLAS_BBOX_ATTR),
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


def sync_id_map_bindings(
    force: bool = False,
    depsgraph=None,
    changed_objs=None,
    force_atlas: bool = False,
    raise_on_error: bool = False,
    *,
    force_atlas_groups: set[int] | None = None,
    force_atlas_for_changed: bool = False,
) -> int:
    """Sync per-object ID image slots/atlas UVs and rebuild shared BP ID Mask routers atomically."""
    global _SYNCING_ID_MASKS, _LAST_SYNC_SIG, _TRACKED_INITIALIZED, _LAST_OBJ_COUNT
    if _SYNCING_ID_MASKS:
        return 0

    id_groups = [g for g in bpy.data.node_groups if g.get(_ID_MASK_FLAG)]
    cur_obj_count = len(bpy.data.objects)
    any_forced_atlas = bool(force_atlas or force_atlas_groups or force_atlas_for_changed)

    if not force and not id_groups:
        if changed_objs:
            _SYNCING_ID_MASKS = True
            updated = 0
            try:
                used_ids: set[int] = set()
                for _ptr, name in list(_TRACKED_OBJS.items()):
                    tobj = bpy.data.objects.get(name)
                    if tobj is not None:
                        oprops = get_object_props(tobj)
                        oimg = getattr(oprops, "id_map_image", None) if oprops else None
                        if oimg is not None and isinstance(oimg.get(_IMG_SLOT_PROP), int):
                            used_ids.add(oimg[_IMG_SLOT_PROP])
                for obj in changed_objs:
                    if obj is None or getattr(obj, "type", None) != "MESH":
                        continue
                    oprops = get_object_props(obj)
                    ov_img = getattr(oprops, "id_map_image", None) if oprops is not None else None
                    if ov_img is None:
                        if obj.get(_ID_SLOT_ATTR, 0) != 0:
                            obj[_ID_SLOT_ATTR] = 0
                            updated += 1
                        for k in (_ID_ATLAS_OFF_ATTR, _ID_ATLAS_BBOX_ATTR):
                            if k in obj:
                                del obj[k]
                                updated += 1
                        _TRACKED_OBJS.pop(obj.as_pointer(), None)
                    else:
                        sid = _pick_image_slot_id(ov_img, used_ids)
                        if obj.get(_ID_SLOT_ATTR) != sid:
                            obj[_ID_SLOT_ATTR] = sid
                            updated += 1
                        _TRACKED_OBJS[obj.as_pointer()] = obj.name
                _LAST_SYNC_SIG = None
            finally:
                _SYNCING_ID_MASKS = False
            return updated
        if _TRACKED_OBJS and not _TRACKED_INITIALIZED:
            _LAST_SYNC_SIG = None
        return 0

    if (
        not force
        and not any_forced_atlas
        and not changed_objs
        and depsgraph is not None
        and _TRACKED_INITIALIZED
        and cur_obj_count == _LAST_OBJ_COUNT
        and _is_pure_transform_depsgraph(depsgraph)
    ):
        return 0

    need_full_scan = bool(
        force
        or not _TRACKED_INITIALIZED
        or cur_obj_count != _LAST_OBJ_COUNT
    )
    candidates: list[bpy.types.Object] = []
    if not need_full_scan:
        seen_ptrs: set[int] = set()
        for ptr, name in list(_TRACKED_OBJS.items()):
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
                            (oprops is not None and getattr(oprops, "id_map_image", None) is not None)
                            or (_ID_SLOT_ATTR in orig)
                            or (_ID_ATLAS_OFF_ATTR in orig)
                            or (_ID_ATLAS_BBOX_ATTR in orig)
                        ):
                            seen_ptrs.add(p)
                            candidates.append(orig)

    if need_full_scan:
        candidates = [o for o in bpy.data.objects if o.type == "MESH"]

    obj_records: list[tuple[bpy.types.Object, bpy.types.Image | None]] = []
    unique_imgs: dict[int, bpy.types.Image] = {}
    for obj in candidates:
        oprops = get_object_props(obj)
        ov_img = getattr(oprops, "id_map_image", None) if oprops is not None else None
        raw_slot = obj.get(_ID_SLOT_ATTR)
        has_nonzero_slot = isinstance(raw_slot, int) and raw_slot != 0
        has_atlas_prop = (_ID_ATLAS_OFF_ATTR in obj) or (_ID_ATLAS_BBOX_ATTR in obj)
        if need_full_scan and ov_img is None and not has_nonzero_slot and not has_atlas_prop:
            continue
        obj_records.append((obj, ov_img))
        if ov_img is not None:
            unique_imgs[ov_img.as_pointer()] = ov_img

    # Compute content tokens BEFORE anything calls len(img.pixels), preserving has_data reset on reload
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

    state_objs = [_obj_state_entry(obj, ov_img, img_tokens) for obj, ov_img in obj_records]
    group_to_mats = udim_atlas.map_groups_to_materials(id_groups)
    state_groups = tuple(
        (
            g.as_pointer(),
            getattr(get_id_mask_default_image(g), "as_pointer", lambda: 0)(),
            g.get(_ROUTER_SIG_PROP, ""),
            tuple(sorted(m.as_pointer() for m in group_to_mats.get(g.as_pointer(), ()))),
        )
        for g in id_groups
    )
    full_sig = (tuple(state_objs), state_groups)
    if not force and not any_forced_atlas and not need_full_scan and _LAST_SYNC_SIG == full_sig:
        return 0

    _SYNCING_ID_MASKS = True
    updated = 0
    try:
        # Phase 0 (Read-only planning): compute slot IDs, 2D UDIM grid packing, and router plans
        used_ids: set[int] = set()
        img_to_slot: dict[int, int] = {}
        eligible_by_ptr: dict[int, bool] = {}
        pending_img_slots: dict[int, tuple[bpy.types.Image, int]] = {}
        for iptr, ov_img in unique_imgs.items():
            eligible = _is_atlas_eligible(ov_img)
            eligible_by_ptr[iptr] = eligible
            raw_id = ov_img.get(_IMG_SLOT_PROP)
            if isinstance(raw_id, int) and raw_id >= 1 and raw_id not in used_ids:
                if (eligible and raw_id <= _MAX_ATLAS_SLOTS) or ((not eligible) and raw_id > _MAX_ATLAS_SLOTS):
                    used_ids.add(raw_id)
                    img_to_slot[iptr] = raw_id

        for iptr, ov_img in unique_imgs.items():
            if iptr not in img_to_slot:
                img_to_slot[iptr] = _pick_image_slot_id(
                    ov_img,
                    used_ids,
                    eligible=eligible_by_ptr[iptr],
                    pending_writes=pending_img_slots,
                )

        ordered_imgs = [
            unique_imgs[iptr]
            for iptr, _sid in sorted(img_to_slot.items(), key=lambda pair: pair[1])
        ]
        placements = udim_atlas.pack_images_into_udim_grid(ordered_imgs, prev_placements=_LAST_IMG_PLACEMENTS)

        mat_to_objs: dict[int, list[tuple[bpy.types.Object, bpy.types.Image | None]]] = {}
        for obj, ov_img in obj_records:
            if ov_img is None:
                continue
            seen_m: set[int] = set()
            for slot in obj.material_slots:
                if slot.material is not None:
                    mp = slot.material.as_pointer()
                    if mp not in seen_m:
                        seen_m.add(mp)
                        mat_to_objs.setdefault(mp, []).append((obj, ov_img))
            if obj.data is not None:
                for m in obj.data.materials:
                    if m is not None:
                        mp = m.as_pointer()
                        if mp not in seen_m:
                            seen_m.add(mp)
                            mat_to_objs.setdefault(mp, []).append((obj, ov_img))

        changed_mat_ptrs: set[int] = set()
        if force_atlas_for_changed and changed_objs:
            for c_obj in changed_objs:
                if c_obj is None or getattr(c_obj, "type", None) != "MESH":
                    continue
                for slot in c_obj.material_slots:
                    if slot.material is not None:
                        changed_mat_ptrs.add(slot.material.as_pointer())
                if c_obj.data is not None:
                    for m in c_obj.data.materials:
                        if m is not None:
                            changed_mat_ptrs.add(m.as_pointer())

        plans: list[tuple[bpy.types.NodeTree, dict]] = []
        for ng in id_groups:
            default_img = get_id_mask_default_image(ng)
            using_mats = group_to_mats.get(ng.as_pointer(), ())
            all_by_sid: dict[int, bpy.types.Image] = {}
            touches_changed_mat = False
            for mat in using_mats:
                mp = mat.as_pointer()
                if mp in changed_mat_ptrs:
                    touches_changed_mat = True
                for _obj, ov_img in mat_to_objs.get(mp, ()):
                    if ov_img is None:
                        continue
                    sid = img_to_slot.get(ov_img.as_pointer())
                    if sid is not None:
                        all_by_sid[sid] = ov_img
            all_overrides = sorted(all_by_sid.items(), key=lambda pair: pair[0])
            ng_force = bool(
                force_atlas
                or (force_atlas_groups is not None and ng.as_pointer() in force_atlas_groups)
                or (force_atlas_for_changed and touches_changed_mat)
            )
            plan = _plan_id_router(ng, default_img, all_overrides, placements, img_tokens, force_atlas=ng_force)
            if plan is not None:
                plans.append((ng, plan))

        # Phase 1: build all needed UDIM atlases BEFORE mutating any object, link, or old atlas
        staged_atlases: dict[int, bpy.types.Image | None] = {}
        created_atlases: list[bpy.types.Image] = []
        try:
            for ng, plan in plans:
                if plan["atlas_entries"]:
                    atlas_im = _build_id_atlas_image(ng, plan["atlas_entries"])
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
            for obj, _ov_img in obj_records:
                optr = obj.as_pointer()
                if optr in _LAST_COMMITTED_OBJ_IMG:
                    oprops = get_object_props(obj)
                    if oprops is not None:
                        prev_name = _LAST_COMMITTED_OBJ_IMG[optr]
                        prev_im = bpy.data.images.get(prev_name) if prev_name else None
                        if getattr(oprops, "id_map_image", None) != prev_im:
                            oprops.id_map_image = prev_im
            if raise_on_error:
                raise
            return 0

        # Phase 2 (Commit): write image/object properties, commit routers, clean old atlases
        for im, sid in pending_img_slots.values():
            im[_IMG_SLOT_PROP] = sid

        _LAST_IMG_PLACEMENTS.clear()
        _LAST_IMG_PLACEMENTS.update(placements)
        _TRACKED_OBJS.clear()
        _LAST_COMMITTED_OBJ_IMG.clear()
        for obj, ov_img in obj_records:
            if ov_img is None:
                if obj.get(_ID_SLOT_ATTR, 0) != 0:
                    obj[_ID_SLOT_ATTR] = 0
                    updated += 1
                for k in (_ID_ATLAS_OFF_ATTR, _ID_ATLAS_BBOX_ATTR):
                    if k in obj:
                        del obj[k]
                        updated += 1
                continue

            iptr = ov_img.as_pointer()
            sid = img_to_slot[iptr]
            if obj.get(_ID_SLOT_ATTR) != sid:
                obj[_ID_SLOT_ATTR] = sid
                updated += 1

            placement = placements.get(iptr)
            if placement is not None:
                target_off = placement.offset_vec()
                if _prop_tuple(obj, _ID_ATLAS_OFF_ATTR) != tuple(round(v, 5) for v in target_off):
                    obj[_ID_ATLAS_OFF_ATTR] = target_off
                    updated += 1
                if placement.is_tiled:
                    target_bbox = placement.bbox_rgba()
                    if _prop_tuple(obj, _ID_ATLAS_BBOX_ATTR) != tuple(round(v, 5) for v in target_bbox):
                        obj[_ID_ATLAS_BBOX_ATTR] = target_bbox
                        updated += 1
                elif _ID_ATLAS_BBOX_ATTR in obj:
                    del obj[_ID_ATLAS_BBOX_ATTR]
                    updated += 1
            else:
                for k in (_ID_ATLAS_OFF_ATTR, _ID_ATLAS_BBOX_ATTR):
                    if k in obj:
                        del obj[k]
                        updated += 1

            _TRACKED_OBJS[obj.as_pointer()] = obj.name
            _LAST_COMMITTED_OBJ_IMG[obj.as_pointer()] = ov_img.name
        _TRACKED_INITIALIZED = True
        _LAST_OBJ_COUNT = cur_obj_count

        for ng, plan in plans:
            if _commit_id_router(ng, plan, staged_atlases.get(ng.as_pointer())):
                updated += 1

        new_objs_sig = [
            _obj_state_entry(obj, ov_img, img_tokens)
            for obj, ov_img in obj_records
            if ov_img is not None
        ]
        new_groups_sig = tuple(
            (
                g.as_pointer(),
                getattr(get_id_mask_default_image(g), "as_pointer", lambda: 0)(),
                g.get(_ROUTER_SIG_PROP, ""),
                tuple(sorted(m.as_pointer() for m in group_to_mats.get(g.as_pointer(), ()))),
            )
            for g in id_groups
        )
        _LAST_SYNC_SIG = (tuple(new_objs_sig), new_groups_sig)
    finally:
        _SYNCING_ID_MASKS = False
    return updated


@persistent
def _on_depsgraph_sync_id_masks(_scene=None, depsgraph=None) -> None:
    if _SAMPLE_PIXELS:
        updates = udim_atlas.collect_updated_image_ptrs(depsgraph)
        unidentified = bool(depsgraph is not None and depsgraph.id_type_updated("IMAGE") and not updates)
        _prune_sample_pixels(updates, unidentified_update=unidentified)
    sync_id_map_bindings(force=False, depsgraph=depsgraph)


@persistent
def _on_load_pre_id_masks(_dummy=None) -> None:
    _reset_sync_caches()


@persistent
def _on_reset_id_masks(_dummy=None) -> None:
    _reset_sync_caches()
    if any(g.get(_ID_MASK_FLAG) for g in bpy.data.node_groups):
        sync_id_map_bindings(force=True)


def register_id_mask_handlers() -> None:
    for h_name in _HANDLER_NAMES:
        h_list = getattr(bpy.app.handlers, h_name, None)
        if h_list is None:
            continue
        if h_name == "depsgraph_update_post":
            fn = _on_depsgraph_sync_id_masks
        elif h_name == "load_pre":
            fn = _on_load_pre_id_masks
        else:
            fn = _on_reset_id_masks
        if fn not in h_list:
            h_list.append(fn)


def unregister_id_mask_handlers() -> None:
    _reset_sync_caches()
    for h_name in _HANDLER_NAMES:
        h_list = getattr(bpy.app.handlers, h_name, None)
        if h_list is None:
            continue
        for fn in (_on_depsgraph_sync_id_masks, _on_load_pre_id_masks, _on_reset_id_masks):
            while fn in h_list:
                h_list.remove(fn)


def list_id_mask_color_slots(node_or_tree) -> list[tuple[int, str, str]]:
    """Return sorted [(slot_idx, color_socket_name, mask_socket_name), ...] for a BP ID Mask."""
    ng = _resolve_node_tree(node_or_tree)
    if ng is None:
        return []
    slots: list[tuple[int, str, str]] = []
    for it in ng.interface.items_tree:
        if it.item_type == "SOCKET" and it.in_out == "INPUT" and it.name.startswith("Color "):
            tail = it.name[6:].strip()
            if tail.isdigit():
                idx = int(tail)
                slots.append((idx, it.name, f"Mask {idx}"))
    slots.sort(key=lambda item: item[0])
    return slots


def _build_color_slot_nodes(
    ng: bpy.types.NodeTree,
    slot_idx: int,
    input_node: bpy.types.Node,
    output_node: bpy.types.Node,
    color_hub: bpy.types.Node,
    valid_hub: bpy.types.Node,
    edge_hi_sock: bpy.types.NodeSocket,
    tol_sock: bpy.types.NodeSocket,
) -> bpy.types.NodeSocket | None:
    color_sock = input_node.outputs.get(f"Color {slot_idx}")
    mask_out_sock = output_node.inputs.get(f"Mask {slot_idx}")
    if color_sock is None or mask_out_sock is None:
        return None

    nodes = ng.nodes
    links = ng.links
    y = -(slot_idx - 1) * 190.0

    dist = nodes.new("ShaderNodeVectorMath")
    dist["bp_id_slot_idx"] = slot_idx
    dist.operation = "DISTANCE"
    dist.location = (-280.0, y)
    links.new(color_hub.outputs[0], dist.inputs[0])
    links.new(color_sock, dist.inputs[1])

    mr = nodes.new("ShaderNodeMapRange")
    mr["bp_id_slot_idx"] = slot_idx
    mr.clamp = True
    mr.inputs["To Min"].default_value = 1.0
    mr.inputs["To Max"].default_value = 0.0
    mr.location = (-60.0, y)
    links.new(dist.outputs["Value"], mr.inputs["Value"])
    links.new(tol_sock, mr.inputs["From Min"])
    links.new(edge_hi_sock, mr.inputs["From Max"])

    mul_v = nodes.new("ShaderNodeMath")
    mul_v["bp_id_slot_idx"] = slot_idx
    mul_v.operation = "MULTIPLY"
    mul_v.use_clamp = True
    mul_v.location = (170.0, y)
    links.new(mr.outputs["Result"], mul_v.inputs[0])
    links.new(valid_hub.outputs[0], mul_v.inputs[1])
    links.new(mul_v.outputs["Value"], mask_out_sock)
    return mul_v.outputs["Value"]


def _rebuild_combined_mask_chain(ng: bpy.types.NodeTree) -> None:
    """Rebuild only the combined Mask union + Invert chain without disturbing slot sockets/links."""
    input_node = _find_role_node(ng, "INPUT")
    output_node = _find_role_node(ng, "OUTPUT")
    if input_node is None or output_node is None:
        return

    mask_out_in = output_node.inputs.get("Mask")
    if mask_out_in is None:
        return

    nodes = ng.nodes
    links = ng.links
    for lk in list(mask_out_in.links):
        links.remove(lk)
    for n in [node for node in nodes if node.get("bp_id_role") == _COMB_ROLE]:
        nodes.remove(n)

    slots = list_id_mask_color_slots(ng)
    slot_masks: list[bpy.types.NodeSocket] = []
    for idx, _cn, mn in slots:
        out_in = output_node.inputs.get(mn)
        if out_in is not None and out_in.is_linked:
            slot_masks.append(out_in.links[0].from_socket)

    if not slot_masks:
        zero_val = nodes.new("ShaderNodeValue")
        zero_val["bp_id_role"] = _COMB_ROLE
        zero_val.outputs[0].default_value = 0.0
        zero_val.location = (400.0, 260.0)
        comb_sock = zero_val.outputs["Value"]
    else:
        comb_sock = slot_masks[0]
        for i, next_sock in enumerate(slot_masks[1:], start=1):
            mx = nodes.new("ShaderNodeMath")
            mx["bp_id_role"] = _COMB_ROLE
            mx.operation = "MAXIMUM"
            mx.use_clamp = True
            mx.location = (380.0, 220.0 - i * 90.0)
            links.new(comb_sock, mx.inputs[0])
            links.new(next_sock, mx.inputs[1])
            comb_sock = mx.outputs["Value"]

    inv_sub = nodes.new("ShaderNodeMath")
    inv_sub["bp_id_role"] = _COMB_ROLE
    inv_sub.operation = "SUBTRACT"
    inv_sub.inputs[0].default_value = 1.0
    inv_sub.location = (560.0, 120.0)
    links.new(comb_sock, inv_sub.inputs[1])

    inv_mix = nodes.new("ShaderNodeMix")
    inv_mix["bp_id_role"] = _COMB_ROLE
    inv_mix.data_type = "FLOAT"
    inv_mix.clamp_factor = True
    inv_mix.location = (740.0, 220.0)
    f_in, a_in, b_in, r_out = mix_sockets(inv_mix)
    links.new(input_node.outputs["Invert"], f_in)
    links.new(comb_sock, a_in)
    links.new(inv_sub.outputs["Value"], b_in)
    links.new(r_out, mask_out_in)


def _create_id_mask_tree(
    colors: list[tuple[float, float, float, float]],
    default_image: bpy.types.Image | None,
    tolerance: float,
    softness: float,
) -> bpy.types.ShaderNodeTree:
    ng = bpy.data.node_groups.new("BP ID Mask", "ShaderNodeTree")
    ng[_ID_MASK_FLAG] = True

    nodes = ng.nodes
    links = ng.links

    gin = nodes.new("NodeGroupInput")
    gin["bp_id_role"] = "INPUT"
    gin.location = (-780.0, 0.0)

    gout = nodes.new("NodeGroupOutput")
    gout["bp_id_role"] = "OUTPUT"
    gout.location = (980.0, 0.0)

    _add_socket(ng, "Mask", "OUTPUT", "NodeSocketFloat")
    _add_socket(ng, "ID Color", "OUTPUT", "NodeSocketColor")

    _add_socket(ng, "Tolerance", "INPUT", "NodeSocketFloat", default=float(tolerance), min_val=0.0, max_val=1.0)
    _add_socket(ng, "Softness", "INPUT", "NodeSocketFloat", default=float(softness), min_val=0.0, max_val=0.5)
    _add_socket(ng, "Invert", "INPUT", "NodeSocketFloat", default=0.0, min_val=0.0, max_val=1.0)

    for idx, col in enumerate(colors, start=1):
        c3 = (float(col[0]), float(col[1]), float(col[2]))
        _add_socket(ng, f"Color {idx}", "INPUT", "NodeSocketVector", default=c3)
        _add_socket(ng, f"Mask {idx}", "OUTPUT", "NodeSocketFloat")

    # Keep ID Color at the bottom of outputs
    for it in ng.interface.items_tree:
        if it.item_type == "SOCKET" and it.in_out == "OUTPUT" and it.name == "ID Color":
            ng.interface.move(it, len(ng.interface.items_tree) - 1)
            break

    default_tex = nodes.new("ShaderNodeTexImage")
    default_tex["bp_id_role"] = "DEFAULT_TEX"
    default_tex.name = "BP_ID_Tex_Default"
    default_tex.image = default_image
    default_tex.interpolation = "Closest"
    default_tex.location = (-1380.0, -40.0)

    color_hub = nodes.new("NodeReroute")
    color_hub["bp_id_role"] = "COLOR_HUB"
    color_hub.name = "BP_ID_ColorHub"
    color_hub.location = (-520.0, 60.0)

    valid_hub = nodes.new("NodeReroute")
    valid_hub["bp_id_role"] = "VALID_HUB"
    valid_hub.name = "BP_ID_ValidHub"
    valid_hub.location = (-520.0, -140.0)

    # Shared edge_hi = Tolerance + max(Softness, 1e-4) prevents MapRange zero division
    soft_max = nodes.new("ShaderNodeMath")
    soft_max["bp_id_role"] = "EDGE_SOFT_MAX"
    soft_max.operation = "MAXIMUM"
    soft_max.inputs[1].default_value = 0.0001
    soft_max.location = (-560.0, -320.0)
    links.new(gin.outputs["Softness"], soft_max.inputs[0])

    edge_hi = nodes.new("ShaderNodeMath")
    edge_hi["bp_id_role"] = "EDGE_HI"
    edge_hi.operation = "ADD"
    edge_hi.location = (-380.0, -320.0)
    links.new(gin.outputs["Tolerance"], edge_hi.inputs[0])
    links.new(soft_max.outputs["Value"], edge_hi.inputs[1])

    _rebuild_id_router(ng, default_image, [])

    for idx in range(1, len(colors) + 1):
        _build_color_slot_nodes(
            ng,
            idx,
            gin,
            gout,
            color_hub,
            valid_hub,
            edge_hi.outputs["Value"],
            gin.outputs["Tolerance"],
        )

    _rebuild_combined_mask_chain(ng)
    return ng


def _find_edge_hi_socket(ng: bpy.types.NodeTree) -> bpy.types.NodeSocket | None:
    edge_hi = _find_role_node(ng, "EDGE_HI")
    if edge_hi is not None and "Value" in edge_hi.outputs:
        return edge_hi.outputs["Value"]
    return None


def add_id_mask_color(
    node: bpy.types.Node | None,
    color_rgba: tuple[float, ...],
) -> str | None:
    """Append a new color slot to an existing BP ID Mask node (deduplicated)."""
    if not is_id_mask_node(node):
        return None
    ng = node.node_tree
    if count_real_node_group_users(ng) > 1 or ng.library is not None:
        ng = make_single_user_group(node)
    if ng is None:
        return None

    c3 = (float(color_rgba[0]), float(color_rgba[1]), float(color_rgba[2]))
    slots = list_id_mask_color_slots(ng)

    # Avoid exact duplicates on the node
    for _idx, cname, _mname in slots:
        inp = node.inputs.get(cname)
        if inp is not None:
            cur = inp.default_value
            d2 = (cur[0] - c3[0]) ** 2 + (cur[1] - c3[1]) ** 2 + (cur[2] - c3[2]) ** 2
            if d2 <= 1e-6:
                return cname

    next_idx = (slots[-1][0] + 1) if slots else 1
    cname = f"Color {next_idx}"
    mname = f"Mask {next_idx}"

    _add_socket(ng, cname, "INPUT", "NodeSocketVector", default=c3)
    _add_socket(ng, mname, "OUTPUT", "NodeSocketFloat")

    # Keep ID Color as the last output socket
    for it in ng.interface.items_tree:
        if it.item_type == "SOCKET" and it.in_out == "OUTPUT" and it.name == "ID Color":
            ng.interface.move(it, len(ng.interface.items_tree) - 1)
            break

    if cname in node.inputs:
        node.inputs[cname].default_value = c3

    gin = _find_role_node(ng, "INPUT")
    gout = _find_role_node(ng, "OUTPUT")
    color_hub = _find_role_node(ng, "COLOR_HUB")
    valid_hub = _find_role_node(ng, "VALID_HUB")
    edge_hi_sock = _find_edge_hi_socket(ng)
    if (
        gin is not None
        and gout is not None
        and color_hub is not None
        and valid_hub is not None
        and edge_hi_sock is not None
    ):
        _build_color_slot_nodes(
            ng,
            next_idx,
            gin,
            gout,
            color_hub,
            valid_hub,
            edge_hi_sock,
            gin.outputs["Tolerance"],
        )
        _rebuild_combined_mask_chain(ng)
        ng.update_tag()
        return cname
    return None


def remove_last_id_mask_color(node: bpy.types.Node | None) -> bool:
    """Remove the last color slot from an existing BP ID Mask node (keeps >= 1 slot)."""
    if not is_id_mask_node(node):
        return False
    ng = node.node_tree
    slots = list_id_mask_color_slots(ng)
    if len(slots) <= 1:
        return False
    if count_real_node_group_users(ng) > 1 or ng.library is not None:
        ng = make_single_user_group(node)
    if ng is None:
        return False

    last_idx, cname, mname = slots[-1]
    for n in [node_i for node_i in ng.nodes if node_i.get("bp_id_slot_idx") == last_idx]:
        ng.nodes.remove(n)

    for sname in (cname, mname):
        for it in list(ng.interface.items_tree):
            if it.item_type == "SOCKET" and it.name == sname:
                ng.interface.remove(it)

    _rebuild_combined_mask_chain(ng)
    ng.update_tag()
    return True


def build_or_update_id_mask(
    context: bpy.types.Context,
    colors: list[tuple[float, float, float, float]],
    default_image: bpy.types.Image | None = None,
    update_existing: bool = False,
    tolerance: float = 0.02,
    softness: float = 0.0,
) -> bpy.types.ShaderNodeGroup | None:
    """Create a new BP ID Mask node or append colors to an existing one."""
    mat = get_active_material(context)
    if mat is None:
        popup_message(["Select an object with an active material first."], icon="INFO")
        return None
    tree = get_edit_node_tree(context) or ensure_material_node_tree(mat)
    if tree is None:
        return None

    clean_colors = [(float(c[0]), float(c[1]), float(c[2]), 1.0) for c in colors]

    if update_existing:
        active = tree.nodes.active
        target_node = active if is_id_mask_node(active) else None
        if target_node is None:
            selected_ids = [n for n in tree.nodes if n.select and is_id_mask_node(n)]
            if len(selected_ids) == 1:
                target_node = selected_ids[0]
        if target_node is None:
            all_ids = [n for n in tree.nodes if is_id_mask_node(n)]
            if len(all_ids) == 1:
                target_node = all_ids[0]
        if target_node is not None:
            if default_image is not None and get_id_mask_default_image(target_node) is None:
                set_id_mask_default_image(target_node, default_image)
            for col in clean_colors:
                add_id_mask_color(target_node, col)
            sync_id_map_bindings(force=True)
            register_id_mask_handlers()
            return target_node

    if not clean_colors:
        clean_colors = [(1.0, 0.0, 0.0, 1.0)]

    previous = tree.nodes.active if (tree.nodes.active and tree.nodes.active.select) else None
    selected = [n for n in tree.nodes if n.select]

    ng = _create_id_mask_tree(clean_colors, default_image, tolerance=tolerance, softness=softness)
    deselect_nodes(tree.nodes)
    gnode = tree.nodes.new("ShaderNodeGroup")
    gnode.node_tree = ng
    gnode.name = "BP ID Mask"
    gnode.label = "ID Color Mask"
    if previous is not None:
        ui_scale = context.preferences.system.ui_scale or 1.0
        offset_x = (previous.dimensions.x / ui_scale) + 60.0
        gnode.location = (previous.location.x - max(offset_x, 240.0), previous.location.y)
    else:
        gnode.location = get_node_editor_center(context, gnode)

    from . import connections

    connections.auto_wire_after_add(tree, gnode, previous, selected)
    gnode.select = True
    tree.nodes.active = gnode
    sync_id_map_bindings(force=True)
    register_id_mask_handlers()
    return gnode
