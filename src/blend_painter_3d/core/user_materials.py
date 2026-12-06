"""Persistent user material library with isolated studio thumbnail rendering and texture packing."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile

import bmesh
import bpy
import bpy.utils.previews
from mathutils import Vector
import numpy as np

from .bake_presets import analyze_material_export_features
from .context_utils import (
    ADDON_PACKAGE,
    count_real_node_group_users,
    get_addon_preferences,
    get_scene_props,
)

USER_MATERIAL_CATEGORIES: tuple[tuple[str, str], ...] = (
    ("GENERAL", "General"),
    ("METAL", "Metal"),
    ("PAINTED", "Painted"),
    ("PLASTIC", "Plastic"),
    ("WOOD", "Wood"),
    ("FABRIC", "Fabric"),
    ("STONE", "Stone / Concrete"),
    ("GLASS_ALPHA", "Glass / Alpha"),
    ("OTHER", "Other"),
)
USER_MATERIAL_CATEGORY_ITEMS: tuple[tuple[str, str, str], ...] = tuple(
    (cid, label, f"{label} saved materials") for cid, label in USER_MATERIAL_CATEGORIES
)

_STRIP_MAT_KEYS: tuple[str, ...] = (
    "bp_is_baked",
    "bp_owner_obj",
    "bp_owner_obj_ref",
    "bp_owner_slot",
    "bp_proc_material",
    "bp_proc_mat_ref",
    "bp_orm_channels",
    "bp_color_has_alpha",
    "bp_baked_udim",
    "bp_baked_udim_count",
)

_user_mat_previews: bpy.utils.previews.ImagePreviewCollection | None = None
_entry_cache: list[UserMaterialEntry] = []
_cached_entries_by_slug: dict[str, UserMaterialEntry] = {}
_cached_file_stats: dict[str, tuple[int, int, int, int]] = {}
_cached_thumb_stats: dict[str, tuple[int, int] | None] = {}
_missing_thumb_slugs: set[str] = set()
_cache_dir_str: str = ""
_cache_valid: bool = False
_USER_MAT_ENUM_CACHE: dict[str, list] = {}
_USER_MAT_STABLE_IDS: dict[str, int] = {}


@dataclass(frozen=True)
class UserMaterialEntry:
    """Metadata and file pointers for one saved user material."""

    slug: str
    name: str
    category: str
    tags: tuple[str, ...]
    datablock_name: str
    blend_path: Path
    meta_path: Path
    thumb_path: Path
    has_alpha: bool
    node_count: int
    created_at: str


def get_user_materials_dir(context: bpy.types.Context | None = None, create: bool = True) -> Path:
    """Resolve user materials library directory safely across Preferences, Extensions, and fallback."""
    prefs = get_addon_preferences(context)
    custom_raw = getattr(prefs, "user_materials_dir", "").strip() if prefs is not None else ""
    if custom_raw:
        if custom_raw.startswith("//") and not bpy.data.filepath:
            custom_raw = ""
        else:
            path = Path(bpy.path.abspath(custom_raw))
            if create:
                path.mkdir(parents=True, exist_ok=True)
            return path

    ext_path_fn = getattr(bpy.utils, "extension_path_user", None)
    if callable(ext_path_fn):
        try:
            return Path(ext_path_fn(ADDON_PACKAGE, path="user_materials", create=create))
        except (ValueError, RuntimeError, OSError):
            pass

    fallback = Path(bpy.utils.user_resource("DATAFILES", path="blend_painter_3d/user_materials", create=create))
    if create:
        fallback.mkdir(parents=True, exist_ok=True)
    return fallback


def invalidate_user_material_cache(slug: str | None = None) -> None:
    """Force re-scan of saved material metadata and optionally drop cached thumbnail."""
    global _cache_valid, _user_mat_previews
    _cache_valid = False
    _USER_MAT_ENUM_CACHE.clear()
    if slug:
        _cached_entries_by_slug.pop(slug, None)
        _cached_file_stats.pop(slug, None)
        _cached_thumb_stats.pop(slug, None)
        _missing_thumb_slugs.discard(slug)
        _entry_cache[:] = [e for e in _entry_cache if e.slug != slug]
        if _user_mat_previews is not None and slug in _user_mat_previews:
            try:
                del _user_mat_previews[slug]
            except KeyError:
                pass
    else:
        if _user_mat_previews is not None:
            bpy.utils.previews.remove(_user_mat_previews)
            _user_mat_previews = None
        _entry_cache.clear()
        _cached_entries_by_slug.clear()
        _cached_file_stats.clear()
        _cached_thumb_stats.clear()
        _missing_thumb_slugs.clear()


def _drop_cached_preview(slug: str) -> None:
    _missing_thumb_slugs.discard(slug)
    if _user_mat_previews is not None and slug in _user_mat_previews:
        try:
            del _user_mat_previews[slug]
        except KeyError:
            pass


def _upsert_cached_user_material(entry: UserMaterialEntry, lib_dir: Path) -> None:
    """Update cached entry and invalidate only its own preview state after atomic save."""
    global _cache_valid
    _drop_cached_preview(entry.slug)
    _USER_MAT_ENUM_CACHE.clear()
    _stable_id_for_slug(entry.slug)
    if str(lib_dir) != _cache_dir_str:
        invalidate_user_material_cache()
        return

    try:
        mst = entry.meta_path.stat()
        bst = entry.blend_path.stat()
        _cached_file_stats[entry.slug] = (mst.st_mtime_ns, mst.st_size, bst.st_mtime_ns, bst.st_size)
    except OSError:
        invalidate_user_material_cache(slug=entry.slug)
        return
    try:
        tst = entry.thumb_path.stat()
        _cached_thumb_stats[entry.slug] = (tst.st_mtime_ns, tst.st_size)
    except OSError:
        _cached_thumb_stats[entry.slug] = None
        _missing_thumb_slugs.add(entry.slug)

    _cached_entries_by_slug[entry.slug] = entry
    if _cache_valid:
        updated = [e for e in _entry_cache if e.slug != entry.slug]
        updated.append(entry)
        updated.sort(key=lambda e: e.name.lower())
        _entry_cache[:] = updated


def _remove_cached_user_material(slug: str, lib_dir: Path) -> None:
    """Remove deleted entry cleanly from cache without forcing a full folder rescan."""
    global _cache_valid
    _drop_cached_preview(slug)
    _USER_MAT_ENUM_CACHE.clear()
    _cached_entries_by_slug.pop(slug, None)
    _cached_file_stats.pop(slug, None)
    _cached_thumb_stats.pop(slug, None)
    if str(lib_dir) == _cache_dir_str and _cache_valid:
        _entry_cache[:] = [e for e in _entry_cache if e.slug != slug]
    else:
        _cache_valid = False


def clear_user_material_previews() -> None:
    """Release user material preview collection and caches on addon unregister."""
    global _user_mat_previews
    if _user_mat_previews is not None:
        bpy.utils.previews.remove(_user_mat_previews)
        _user_mat_previews = None
    invalidate_user_material_cache()
    _USER_MAT_STABLE_IDS.clear()


def _stable_id_for_slug(slug: str) -> int:
    uid = _USER_MAT_STABLE_IDS.get(slug)
    if uid is None:
        uid = len(_USER_MAT_STABLE_IDS) + 1
        _USER_MAT_STABLE_IDS[slug] = uid
    return uid


def _get_user_mat_icon_id(entry: UserMaterialEntry) -> int:
    global _user_mat_previews
    if _user_mat_previews is not None:
        prev = _user_mat_previews.get(entry.slug)
        if prev is not None:
            return int(prev.icon_id)
    if entry.slug in _missing_thumb_slugs:
        return 0
    if not entry.thumb_path.is_file():
        _missing_thumb_slugs.add(entry.slug)
        return 0
    if _user_mat_previews is None:
        _user_mat_previews = bpy.utils.previews.new()
    try:
        prev = _user_mat_previews.load(entry.slug, str(entry.thumb_path), "IMAGE")
    except (RuntimeError, OSError):
        _missing_thumb_slugs.add(entry.slug)
        return 0
    return int(prev.icon_id) if prev is not None else 0


def scan_user_materials(
    context: bpy.types.Context | None = None,
    force: bool = False,
) -> list[UserMaterialEntry]:
    """Scan saved `<slug>.json` + `<slug>.blend` entries using incremental os.scandir diffing."""
    global _cache_valid, _cache_dir_str, _user_mat_previews
    lib_dir = get_user_materials_dir(context, create=False)
    dir_str = str(lib_dir)
    dir_changed = dir_str != _cache_dir_str
    if dir_changed:
        if _user_mat_previews is not None:
            bpy.utils.previews.remove(_user_mat_previews)
            _user_mat_previews = None
        _entry_cache.clear()
        _cached_entries_by_slug.clear()
        _cached_file_stats.clear()
        _cached_thumb_stats.clear()
        _missing_thumb_slugs.clear()
        _USER_MAT_ENUM_CACHE.clear()
        _cache_dir_str = dir_str
        _cache_valid = False

    if _cache_valid and not force:
        return list(_entry_cache)

    entries: list[UserMaterialEntry] = []
    seen_slugs: set[str] = set()
    if lib_dir.exists() and lib_dir.is_dir():
        json_stats: dict[str, tuple[int, int]] = {}
        blend_stats: dict[str, tuple[int, int]] = {}
        png_stats: dict[str, tuple[int, int]] = {}
        try:
            with os.scandir(lib_dir) as it:
                for de in it:
                    name = de.name
                    lower = name.lower()
                    if not (lower.endswith(".json") or lower.endswith(".blend") or lower.endswith(".png")):
                        continue
                    try:
                        if not de.is_file():
                            continue
                        st = de.stat()
                    except OSError:
                        continue
                    stat_pair = (st.st_mtime_ns, st.st_size)
                    if lower.endswith(".json"):
                        json_stats[name[:-5]] = stat_pair
                    elif lower.endswith(".blend"):
                        blend_stats[name[:-6]] = stat_pair
                    elif lower.endswith(".png"):
                        png_stats[name[:-4]] = stat_pair
        except OSError:
            json_stats = {}

        for slug in sorted(json_stats, key=str.lower):
            b_stat = blend_stats.get(slug)
            if b_stat is None:
                continue
            m_stat = json_stats[slug]
            sig = (m_stat[0], m_stat[1], b_stat[0], b_stat[1])
            p_stat = png_stats.get(slug)

            if _cached_thumb_stats.get(slug) != p_stat:
                _drop_cached_preview(slug)
                _cached_thumb_stats[slug] = p_stat
                if p_stat is None:
                    _missing_thumb_slugs.add(slug)

            cached_entry = _cached_entries_by_slug.get(slug)
            if cached_entry is not None and _cached_file_stats.get(slug) == sig and not dir_changed:
                entries.append(cached_entry)
                seen_slugs.add(slug)
                continue

            meta_fp = lib_dir / f"{slug}.json"
            blend_fp = lib_dir / f"{slug}.blend"
            try:
                data = json.loads(meta_fp.read_text(encoding="utf-8"))
            except (OSError, ValueError, TypeError):
                continue
            if not isinstance(data, dict):
                continue

            raw_tags = data.get("tags", [])
            if isinstance(raw_tags, str):
                tags = tuple(t.strip() for t in raw_tags.split(",") if t.strip())
            elif isinstance(raw_tags, list):
                tags = tuple(str(t).strip() for t in raw_tags if str(t).strip())
            else:
                tags = ()

            entry = UserMaterialEntry(
                slug=slug,
                name=str(data.get("name") or slug),
                category=str(data.get("category") or "GENERAL"),
                tags=tags,
                datablock_name=str(data.get("datablock_name") or data.get("name") or slug),
                blend_path=blend_fp,
                meta_path=meta_fp,
                thumb_path=lib_dir / f"{slug}.png",
                has_alpha=bool(data.get("has_alpha", False)),
                node_count=int(data.get("node_count", 0)),
                created_at=str(data.get("created_at", "")),
            )
            entries.append(entry)
            _cached_entries_by_slug[slug] = entry
            _cached_file_stats[slug] = sig
            if p_stat is None:
                _missing_thumb_slugs.add(slug)
            seen_slugs.add(slug)
            _stable_id_for_slug(entry.slug)

    for stale_slug in set(_cached_entries_by_slug.keys()) - seen_slugs:
        _cached_entries_by_slug.pop(stale_slug, None)
        _cached_file_stats.pop(stale_slug, None)
        _cached_thumb_stats.pop(stale_slug, None)
        _drop_cached_preview(stale_slug)

    entries.sort(key=lambda e: e.name.lower())
    _entry_cache.clear()
    _entry_cache.extend(entries)
    _cache_dir_str = dir_str
    _cache_valid = True
    _USER_MAT_ENUM_CACHE.clear()
    return list(_entry_cache)


def get_user_material_entry(
    slug: str,
    context: bpy.types.Context | None = None,
) -> UserMaterialEntry | None:
    if not slug or slug == "__NONE__":
        return None
    for entry in scan_user_materials(context):
        if entry.slug == slug:
            return entry
    return None


def _count_tree_nodes(nt: bpy.types.NodeTree | None, seen: set[bpy.types.NodeTree] | None = None) -> int:
    if nt is None:
        return 0
    if seen is None:
        seen = set()
    if nt in seen:
        return 0
    seen.add(nt)
    total = len(nt.nodes)
    for n in nt.nodes:
        if n.type == "GROUP" and n.node_tree is not None:
            total += _count_tree_nodes(n.node_tree, seen)
    return total


def _make_safe_slug(name: str, lib_dir: Path, existing_entries: list[UserMaterialEntry], overwrite: bool) -> str:
    clean_name = name.strip()
    if overwrite:
        for entry in existing_entries:
            if entry.name.strip().lower() == clean_name.lower():
                return entry.slug

    ascii_stem = re.sub(r"[^a-z0-9]+", "_", clean_name.lower()).strip("_")[:36] or "mat"
    digest = hashlib.sha1(clean_name.encode("utf-8")).hexdigest()[:6]
    base_slug = f"{ascii_stem}_{digest}"
    if overwrite or not (lib_dir / f"{base_slug}.blend").exists():
        return base_slug

    idx = 2
    while (lib_dir / f"{base_slug}_{idx}.blend").exists():
        idx += 1
    return f"{base_slug}_{idx}"


def _contains_id_ref(value) -> bool:
    """Return True if a custom-property value holds or nests any bpy.types.ID pointer."""
    if isinstance(value, bpy.types.ID):
        return True
    if hasattr(value, "to_dict"):
        try:
            value = value.to_dict()
        except Exception:
            return False
    if isinstance(value, dict):
        return any(_contains_id_ref(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return any(_contains_id_ref(v) for v in value)
    return False


def _strip_id_custom_props(owner) -> None:
    """Remove custom properties referencing bpy.types.ID datablocks while leaving scalar metadata."""
    try:
        keys = list(owner.keys())
    except Exception:
        return
    for key in keys:
        if key == "_RNA_UI":
            continue
        try:
            val = owner[key]
        except Exception:
            continue
        if _contains_id_ref(val):
            try:
                del owner[key]
            except Exception:
                pass


def _image_needs_export_pack(img: bpy.types.Image) -> bool:
    """Return True when `img` requires a standalone packed snapshot for material export."""
    if img.source not in {"FILE", "GENERATED", "TILED"}:
        return False
    if bool(getattr(img, "is_dirty", False)):
        return True
    if img.source == "TILED":
        tiles = getattr(img, "tiles", ())
        packed_files = getattr(img, "packed_files", ())
        return len(packed_files) < max(1, len(tiles))
    return img.packed_file is None


def _tree_has_object_refs(tree: bpy.types.NodeTree) -> bool:
    """Return True if `tree` references external objects via nodes, drivers, or ID properties."""
    for node in tree.nodes:
        if getattr(node, "object", None) is not None:
            return True
        for key in node.keys():
            if key != "_RNA_UI":
                try:
                    if _contains_id_ref(node[key]):
                        return True
                except Exception:
                    pass
    anim = getattr(tree, "animation_data", None)
    if anim is not None:
        for fc in getattr(anim, "drivers", ()):
            drv = getattr(fc, "driver", None)
            if drv is None:
                continue
            for var in drv.variables:
                for tgt in var.targets:
                    if tgt.id is not None:
                        return True
    for key in tree.keys():
        if key != "_RNA_UI":
            try:
                if _contains_id_ref(tree[key]):
                    return True
            except Exception:
                pass
    return False


def _clone_standalone_empty(
    src_obj: bpy.types.Object,
    cloned_empties: dict[int, bpy.types.Object],
    temp_objects: list[bpy.types.Object],
) -> bpy.types.Object:
    """Create a parentless, constraint-free proxy Empty baking `src_obj`'s world transform."""
    ptr = src_obj.as_pointer()
    if ptr in cloned_empties:
        return cloned_empties[ptr]
    base = src_obj.name or "BP_Projector"
    proxy = bpy.data.objects.new(f"{base}_Proxy", None)
    proxy.empty_display_type = src_obj.empty_display_type
    proxy.empty_display_size = src_obj.empty_display_size
    mw = src_obj.matrix_world.copy()
    loc, rot, scale = mw.decompose()
    proxy.rotation_mode = "XYZ"
    proxy.location = loc
    proxy.rotation_euler = rot.to_euler("XYZ")
    proxy.scale = scale
    proxy.matrix_world = mw
    for key in src_obj.keys():
        if key == "_RNA_UI":
            continue
        try:
            val = src_obj[key]
        except Exception:
            continue
        if isinstance(val, (bool, int, float, str)):
            proxy[key] = val
    proxy.use_fake_user = False
    cloned_empties[ptr] = proxy
    temp_objects.append(proxy)
    return proxy


def _sanitize_anim_drivers(
    anim: bpy.types.AnimData | None,
    owner,
    owner_mat: bpy.types.Material | None,
    cloned_empties: dict[int, bpy.types.Object],
    temp_objects: list[bpy.types.Object],
) -> None:
    """Redirect Empty driver targets to standalone proxies and freeze other external ID drivers."""
    if anim is None:
        return
    for fc in list(getattr(anim, "drivers", ())):
        drv = getattr(fc, "driver", None)
        if drv is None:
            continue
        drop_driver = False
        for var in drv.variables:
            for tgt in var.targets:
                tid = tgt.id
                if tid is None:
                    continue
                if isinstance(tid, bpy.types.Object):
                    if tid.type == "EMPTY":
                        tgt.id = _clone_standalone_empty(tid, cloned_empties, temp_objects)
                    else:
                        drop_driver = True
                elif tid != owner and (owner_mat is None or tid != owner_mat):
                    drop_driver = True
        if drop_driver:
            # Snapshot current evaluated scalar onto the driven property before deleting driver.
            val = None
            data_path = getattr(fc, "data_path", "")
            idx = int(getattr(fc, "array_index", 0))
            try:
                resolved = owner.path_resolve(data_path)
                if hasattr(resolved, "__len__") and not isinstance(resolved, (str, bytes)):
                    val = resolved[idx]
                else:
                    val = resolved
            except Exception:
                val = None
            try:
                anim.drivers.remove(fc)
            except Exception:
                for var in drv.variables:
                    for tgt in var.targets:
                        if tgt.id is not None and not (
                            isinstance(tgt.id, bpy.types.Object) and tgt.id.type == "EMPTY"
                        ):
                            tgt.id = None
                continue
            if val is not None and data_path:
                try:
                    resolved = owner.path_resolve(data_path, False)
                    if hasattr(resolved, "__setitem__"):
                        resolved[idx] = val
                    elif "." in data_path:
                        parent_path, attr = data_path.rsplit(".", 1)
                        parent_obj = owner.path_resolve(parent_path)
                        cur_attr = getattr(parent_obj, attr)
                        if hasattr(cur_attr, "__setitem__") and not isinstance(cur_attr, (str, bytes)):
                            cur_attr[idx] = val
                        else:
                            setattr(parent_obj, attr, val)
                    else:
                        cur_attr = getattr(owner, data_path)
                        if hasattr(cur_attr, "__setitem__") and not isinstance(cur_attr, (str, bytes)):
                            cur_attr[idx] = val
                        else:
                            setattr(owner, data_path, val)
                except Exception:
                    pass


def _tree_needs_isolation(
    tree: bpy.types.NodeTree,
    pack_textures: bool,
    memo: dict[int, bool],
    visiting: set[int],
) -> bool:
    ptr = tree.as_pointer()
    if ptr in memo:
        return memo[ptr]
    if ptr in visiting:
        return False
    visiting.add(ptr)
    needs = _tree_has_object_refs(tree)
    if not needs:
        for node in tree.nodes:
            if pack_textures and node.type == "TEX_IMAGE" and node.image is not None:
                if _image_needs_export_pack(node.image):
                    needs = True
                    break
            if node.type == "GROUP" and node.node_tree is not None:
                if _tree_needs_isolation(node.node_tree, pack_textures, memo, visiting):
                    needs = True
                    break
    visiting.discard(ptr)
    memo[ptr] = needs
    return needs


def _create_packed_image_copy(
    img: bpy.types.Image,
    tmp_dir: Path,
    temp_images: list[bpy.types.Image],
) -> bpy.types.Image | None:
    """Create a standalone packed copy of `img` without mutating the scene's image datablock."""
    cspace = img.colorspace_settings.name if hasattr(img, "colorspace_settings") else "sRGB"
    amode = getattr(img, "alpha_mode", "STRAIGHT")
    is_dirty = bool(getattr(img, "is_dirty", False))
    safe_stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", img.name).strip("._") or "texture"

    if img.source == "TILED":
        is_float = bool(getattr(img, "is_float", False))
        ext = "exr" if is_float else "png"
        target_fmt = "OPEN_EXR" if is_float else "PNG"
        udim_dir = tmp_dir / f"udim_{len(temp_images)}"
        udim_dir.mkdir(parents=True, exist_ok=True)
        out_pattern = udim_dir / f"{safe_stem}.<UDIM>.{ext}"
        expected_tiles = {int(t.number) for t in getattr(img, "tiles", ())} or {1001}
        try:
            if is_dirty:
                prev_fp = img.filepath_raw
                prev_fmt = img.file_format
                try:
                    img.file_format = target_fmt
                    with bpy.context.temp_override(edit_image=img):
                        bpy.ops.image.save_as(
                            save_as_render=False,
                            copy=True,
                            filepath=str(out_pattern),
                        )
                finally:
                    img.file_format = prev_fmt
                    img.filepath_raw = prev_fp
            else:
                snap_src = img.copy()
                try:
                    img_lib = getattr(img, "library", None)
                    if img_lib is not None:
                        raw_u = img.filepath_raw or img.filepath
                        if raw_u:
                            snap_src.filepath_raw = bpy.path.abspath(raw_u, library=img_lib)
                    snap_src.file_format = target_fmt
                    with bpy.context.temp_override(edit_image=snap_src):
                        bpy.ops.image.save_as(
                            save_as_render=False,
                            copy=True,
                            filepath=str(out_pattern),
                        )
                finally:
                    if snap_src.name in bpy.data.images:
                        bpy.data.images.remove(snap_src, do_unlink=True)
        except (RuntimeError, OSError) as exc:
            raise RuntimeError(f"Failed to export UDIM texture '{img.name}' for packing: {exc}") from exc

        saved_tiles = [
            fp
            for fp in sorted(udim_dir.glob(f"{safe_stem}.*.{ext}"))
            if fp.is_file() and fp.stat().st_size > 0
        ]
        saved_tile_nums: set[int] = set()
        for fp in saved_tiles:
            m = re.search(r"\.(\d{4})\.[^.]+$", fp.name)
            if m:
                saved_tile_nums.add(int(m.group(1)))
        if not saved_tile_nums and expected_tiles == {1001} and len(saved_tiles) == 1:
            saved_tile_nums.add(1001)

        missing_tiles = sorted(expected_tiles - saved_tile_nums)
        if missing_tiles:
            raise RuntimeError(
                f"Failed to pack UDIM texture '{img.name}': missing tile(s) {', '.join(map(str, missing_tiles))}."
            )

        try:
            p_im = bpy.data.images.load(str(saved_tiles[0]), check_existing=False)
        except (RuntimeError, OSError) as exc:
            raise RuntimeError(f"Failed to reload exported UDIM texture '{img.name}': {exc}") from exc

        p_im.source = "TILED"
        existing_nums = {int(t.number) for t in p_im.tiles}
        for num in sorted(expected_tiles):
            if num not in existing_nums:
                p_im.tiles.new(tile_number=num)
                existing_nums.add(num)
        try:
            p_im.reload()
        except RuntimeError:
            pass
        p_im.colorspace_settings.name = cspace
        if hasattr(p_im, "alpha_mode"):
            p_im.alpha_mode = amode
        try:
            p_im.pack()
        except RuntimeError as exc:
            bpy.data.images.remove(p_im, do_unlink=True)
            raise RuntimeError(f"Failed to pack UDIM texture '{img.name}': {exc}") from exc
        if len(getattr(p_im, "packed_files", ())) < len(expected_tiles):
            packed_cnt = len(getattr(p_im, "packed_files", ()))
            bpy.data.images.remove(p_im, do_unlink=True)
            raise RuntimeError(
                f"Failed to pack UDIM texture '{img.name}': packed {packed_cnt}/{len(expected_tiles)} tile(s)."
            )
        p_im.use_fake_user = False
        temp_images.append(p_im)
        return p_im

    if img.source == "FILE" and not is_dirty:
        raw_fp = img.filepath_raw or img.filepath
        if raw_fp:
            abs_fp = Path(bpy.path.abspath(raw_fp, library=getattr(img, "library", None)))
            if abs_fp.exists() and abs_fp.is_file():
                try:
                    p_im = bpy.data.images.load(str(abs_fp), check_existing=False)
                except (RuntimeError, OSError):
                    p_im = None
                if p_im is not None:
                    p_im.colorspace_settings.name = cspace
                    if hasattr(p_im, "alpha_mode"):
                        p_im.alpha_mode = amode
                    try:
                        p_im.pack()
                    except RuntimeError:
                        bpy.data.images.remove(p_im, do_unlink=True)
                        p_im = None
                    if p_im is not None and p_im.packed_file is not None and p_im.size[0] > 0 and p_im.size[1] > 0:
                        p_im.use_fake_user = False
                        temp_images.append(p_im)
                        return p_im
                    if p_im is not None:
                        bpy.data.images.remove(p_im, do_unlink=True)

    w, h = int(img.size[0]), int(img.size[1])
    if w <= 0 or h <= 0:
        return None
    expected_len = w * h * 4
    if len(img.pixels) != expected_len:
        return None

    is_float = bool(getattr(img, "is_float", False))
    snap = bpy.data.images.new(
        "#bp_mat_pack_snap",
        width=w,
        height=h,
        alpha=True,
        float_buffer=is_float,
    )
    try:
        snap.colorspace_settings.name = cspace
        if hasattr(snap, "alpha_mode"):
            snap.alpha_mode = "STRAIGHT"
        buf = np.empty(expected_len, dtype=np.float32)
        img.pixels.foreach_get(buf)
        snap.pixels.foreach_set(buf)

        ext = "exr" if is_float else "png"
        tmp_fp = tmp_dir / f"{safe_stem}_{len(temp_images)}.{ext}"
        snap.filepath_raw = str(tmp_fp)
        snap.file_format = "OPEN_EXR" if is_float else "PNG"
        snap.save()
    finally:
        snap.use_fake_user = False
        bpy.data.images.remove(snap, do_unlink=True)

    p_im = bpy.data.images.load(str(tmp_fp), check_existing=False)
    p_im.colorspace_settings.name = cspace
    if hasattr(p_im, "alpha_mode"):
        p_im.alpha_mode = amode
    try:
        p_im.pack()
    except RuntimeError as exc:
        bpy.data.images.remove(p_im, do_unlink=True)
        raise RuntimeError(f"Failed to pack snapshot for texture '{img.name}': {exc}") from exc
    if p_im.packed_file is None or p_im.size[0] <= 0 or p_im.size[1] <= 0:
        bpy.data.images.remove(p_im, do_unlink=True)
        return None
    p_im.use_fake_user = False
    temp_images.append(p_im)
    return p_im


def _prepare_tree_for_export(
    tree: bpy.types.NodeTree,
    pack_textures: bool,
    tmp_dir: Path,
    needs_memo: dict[int, bool],
    cloned_groups: dict[int, bpy.types.NodeTree],
    cloned_empties: dict[int, bpy.types.Object],
    packed_images: dict[int, bpy.types.Image],
    temp_groups: list[bpy.types.NodeTree],
    temp_objects: list[bpy.types.Object],
    temp_images: list[bpy.types.Image],
    visited_trees: set[int],
    owner_mat: bpy.types.Material | None = None,
) -> None:
    """Isolate scene object refs, drivers, ID props, and unpacked/dirty textures in cloned export trees."""
    t_ptr = tree.as_pointer()
    if t_ptr in visited_trees:
        return
    visited_trees.add(t_ptr)

    _strip_id_custom_props(tree)
    _sanitize_anim_drivers(
        getattr(tree, "animation_data", None),
        tree,
        owner_mat,
        cloned_empties,
        temp_objects,
    )

    for node in tree.nodes:
        _strip_id_custom_props(node)
        obj_ref = getattr(node, "object", None)
        if obj_ref is not None:
            if obj_ref.type == "EMPTY":
                orig_pn = obj_ref.name
                proxy = _clone_standalone_empty(obj_ref, cloned_empties, temp_objects)
                node.object = proxy
                if isinstance(tree.get("bp_projector_name"), str) and tree["bp_projector_name"] == orig_pn:
                    tree["bp_projector_name"] = proxy.name
            else:
                node.object = None
        if pack_textures and node.type == "TEX_IMAGE" and node.image is not None:
            img = node.image
            if _image_needs_export_pack(img):
                im_ptr = img.as_pointer()
                if im_ptr not in packed_images:
                    p_copy = _create_packed_image_copy(img, tmp_dir, temp_images)
                    if p_copy is None or (p_copy.source != "TILED" and p_copy.packed_file is None):
                        raise RuntimeError(
                            f"Failed to pack texture '{img.name}': source file is missing or unreadable."
                        )
                    packed_images[im_ptr] = p_copy
                node.image = packed_images[im_ptr]
        elif node.type == "GROUP" and node.node_tree is not None:
            sub_nt = node.node_tree
            if _tree_needs_isolation(sub_nt, pack_textures, needs_memo, set()):
                sub_ptr = sub_nt.as_pointer()
                if sub_ptr not in cloned_groups:
                    c_sub = sub_nt.copy()
                    c_sub.use_fake_user = False
                    cloned_groups[sub_ptr] = c_sub
                    temp_groups.append(c_sub)
                node.node_tree = cloned_groups[sub_ptr]
                _prepare_tree_for_export(
                    node.node_tree,
                    pack_textures,
                    tmp_dir,
                    needs_memo,
                    cloned_groups,
                    cloned_empties,
                    packed_images,
                    temp_groups,
                    temp_objects,
                    temp_images,
                    visited_trees,
                    owner_mat=owner_mat,
                )


def render_material_thumbnail(
    mat: bpy.types.Material,
    out_png: Path,
    has_alpha: bool = False,
    size: int = 192,
) -> bool:
    """Render an isolated Cycles sphere preview PNG without mutating the active scene."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    tmp_png = out_png.with_name(f".{out_png.stem}.tmp{out_png.suffix}")
    if tmp_png.exists():
        try:
            tmp_png.unlink()
        except OSError:
            pass

    thumb_scene: bpy.types.Scene | None = None
    temp_objs: list[bpy.types.Object] = []
    temp_meshes: list[bpy.types.Mesh] = []
    temp_cams: list[bpy.types.Camera] = []
    temp_lights: list[bpy.types.Light] = []
    temp_mats: list[bpy.types.Material] = []
    temp_worlds: list[bpy.types.World] = []

    try:
        thumb_scene = bpy.data.scenes.new("#bp_mat_thumb_scene")
        world = bpy.data.worlds.new("#bp_mat_thumb_world")
        temp_worlds.append(world)
        if world.node_tree is None and hasattr(world, "use_nodes"):
            world.use_nodes = True
        if world.node_tree is not None:
            bg = next((n for n in world.node_tree.nodes if n.type == "BACKGROUND"), None)
            if bg is not None:
                bg.inputs["Color"].default_value = (0.06, 0.065, 0.075, 1.0)
                bg.inputs["Strength"].default_value = 0.85
        thumb_scene.world = world

        sph_mesh = bpy.data.meshes.new("#bp_mat_thumb_sph")
        temp_meshes.append(sph_mesh)
        bm = bmesh.new()
        try:
            bmesh.ops.create_uvsphere(bm, u_segments=32, v_segments=16, radius=1.0, calc_uvs=True)
            for face in bm.faces:
                face.smooth = True
            bm.to_mesh(sph_mesh)
        finally:
            bm.free()
        sph_mesh.materials.append(mat)
        sph_obj = bpy.data.objects.new("#bp_mat_thumb_sph", sph_mesh)
        temp_objs.append(sph_obj)
        thumb_scene.collection.objects.link(sph_obj)

        if has_alpha:
            bg_mesh = bpy.data.meshes.new("#bp_mat_thumb_checker")
            temp_meshes.append(bg_mesh)
            bm_bg = bmesh.new()
            try:
                bmesh.ops.create_grid(bm_bg, x_segments=1, y_segments=1, size=3.5)
                bm_bg.to_mesh(bg_mesh)
            finally:
                bm_bg.free()
            bg_mat = bpy.data.materials.new("#bp_mat_thumb_checker_mat")
            temp_mats.append(bg_mat)
            if bg_mat.node_tree is not None:
                bnt = bg_mat.node_tree
                bsdf = next((n for n in bnt.nodes if n.type == "BSDF_PRINCIPLED"), None)
                chk = bnt.nodes.new("ShaderNodeTexChecker")
                chk.inputs["Color1"].default_value = (0.14, 0.14, 0.16, 1.0)
                chk.inputs["Color2"].default_value = (0.34, 0.34, 0.38, 1.0)
                chk.inputs["Scale"].default_value = 10.0
                if bsdf is not None:
                    bnt.links.new(chk.outputs["Color"], bsdf.inputs["Base Color"])
                    bsdf.inputs["Roughness"].default_value = 0.85
            bg_mesh.materials.append(bg_mat)
            bg_obj = bpy.data.objects.new("#bp_mat_thumb_checker", bg_mesh)
            bg_obj.location = (0.0, 2.0, 0.0)
            bg_obj.rotation_euler = (1.5707963, 0.0, 0.0)
            temp_objs.append(bg_obj)
            thumb_scene.collection.objects.link(bg_obj)

        cam_data = bpy.data.cameras.new("#bp_mat_thumb_cam")
        cam_data.lens = 50.0
        temp_cams.append(cam_data)
        cam_obj = bpy.data.objects.new("#bp_mat_thumb_cam", cam_data)
        cam_pos = Vector((0.0, -3.1, 0.25))
        cam_obj.location = cam_pos
        cam_obj.rotation_euler = (Vector((0.0, 0.0, 0.0)) - cam_pos).to_track_quat("-Z", "Y").to_euler()
        temp_objs.append(cam_obj)
        thumb_scene.collection.objects.link(cam_obj)
        thumb_scene.camera = cam_obj

        light_specs = (
            ("key", (2.6, -2.2, 2.4), 220.0, 2.4, (1.0, 0.97, 0.94)),
            ("fill", (-2.8, -1.8, 0.8), 95.0, 3.2, (0.82, 0.90, 1.0)),
            ("rim", (0.4, 2.8, 2.2), 185.0, 2.0, (0.96, 0.98, 1.0)),
        )
        for lname, lpos, lenergy, lsize, lcol in light_specs:
            ld = bpy.data.lights.new(f"#bp_mat_thumb_{lname}", type="AREA")
            ld.energy = lenergy
            ld.size = lsize
            ld.color = lcol
            temp_lights.append(ld)
            lo = bpy.data.objects.new(f"#bp_mat_thumb_{lname}", ld)
            p_vec = Vector(lpos)
            lo.location = p_vec
            lo.rotation_euler = (Vector((0.0, 0.0, 0.0)) - p_vec).to_track_quat("-Z", "Y").to_euler()
            temp_objs.append(lo)
            thumb_scene.collection.objects.link(lo)

        try:
            thumb_scene.render.engine = "CYCLES"
            thumb_scene.cycles.device = "CPU"
            thumb_scene.cycles.samples = 12
            thumb_scene.cycles.use_denoising = False
            thumb_scene.cycles.max_bounces = 4
            thumb_scene.cycles.diffuse_bounces = 2
            thumb_scene.cycles.glossy_bounces = 2
            thumb_scene.cycles.transparent_max_bounces = 8
            thumb_scene.render.resolution_x = size
            thumb_scene.render.resolution_y = size
            thumb_scene.render.resolution_percentage = 100
            thumb_scene.render.film_transparent = not has_alpha
            thumb_scene.render.image_settings.file_format = "PNG"
            thumb_scene.render.image_settings.color_mode = "RGBA"
            thumb_scene.render.filepath = str(tmp_png)

            try:
                thumb_scene.view_settings.view_transform = "Standard"
            except (TypeError, ValueError):
                pass
            thumb_scene.view_settings.look = "None"
            thumb_scene.view_settings.exposure = 0.0
            thumb_scene.view_settings.gamma = 1.0

            with bpy.context.temp_override(scene=thumb_scene):
                bpy.ops.render.render(write_still=True)
        except (TypeError, RuntimeError, OSError):
            return False

        if tmp_png.exists():
            os.replace(str(tmp_png), str(out_png))
            return True
        return False
    finally:
        if tmp_png.exists():
            try:
                tmp_png.unlink()
            except OSError:
                pass
        if thumb_scene is not None and thumb_scene.name in bpy.data.scenes:
            bpy.data.scenes.remove(thumb_scene, do_unlink=True)
        for obj in temp_objs:
            if obj.name in bpy.data.objects:
                bpy.data.objects.remove(obj, do_unlink=True)
        for msh in temp_meshes:
            if msh.name in bpy.data.meshes:
                bpy.data.meshes.remove(msh, do_unlink=True)
        for cam in temp_cams:
            if cam.name in bpy.data.cameras:
                bpy.data.cameras.remove(cam, do_unlink=True)
        for lgt in temp_lights:
            if lgt.name in bpy.data.lights:
                bpy.data.lights.remove(lgt, do_unlink=True)
        for bmat in temp_mats:
            if bmat.name in bpy.data.materials:
                bpy.data.materials.remove(bmat, do_unlink=True)
        for wrd in temp_worlds:
            if wrd.name in bpy.data.worlds:
                bpy.data.worlds.remove(wrd, do_unlink=True)


def save_user_material(
    mat: bpy.types.Material,
    name: str,
    category: str = "GENERAL",
    tags: str = "",
    pack_textures: bool = True,
    overwrite: bool = True,
    render_thumbnail: bool = True,
    context: bpy.types.Context | None = None,
) -> UserMaterialEntry:
    """Export a cleaned copy of `mat` into the user material library (.blend + .json + .png)."""
    from .node_viewer import restore_all_solo_previews

    restore_all_solo_previews()
    if mat is None:
        raise ValueError("No active material selected to save.")
    clean_name = name.strip() or mat.name.strip() or "Custom Material"
    lib_dir = get_user_materials_dir(context, create=True)
    existing = scan_user_materials(context, force=not _cache_valid)
    slug = _make_safe_slug(clean_name, lib_dir, existing, overwrite=overwrite)

    blend_fp = lib_dir / f"{slug}.blend"
    meta_fp = lib_dir / f"{slug}.json"
    thumb_fp = lib_dir / f"{slug}.png"

    mat_copy: bpy.types.Material | None = None
    conflicting_mat: bpy.types.Material | None = None
    conflicting_mat_name: str = ""
    temp_groups: list[bpy.types.NodeTree] = []
    temp_objects: list[bpy.types.Object] = []
    temp_images: list[bpy.types.Image] = []
    pack_dir: tempfile.TemporaryDirectory | None = None
    stage_dir: Path | None = None
    keep_stage_dir = False

    try:
        pack_dir = tempfile.TemporaryDirectory(prefix="bp_mat_pack_")
        stage_dir = Path(tempfile.mkdtemp(prefix=f".bp_save_{slug}_", dir=str(lib_dir)))
        mat_copy = mat.copy()
        mat_copy.use_fake_user = False
        mat_copy.name = clean_name
        if bool(mat_copy.get("bp_paint_prev_active")):
            from .paint_masks import restore_paint_preview

            restore_paint_preview(mat_copy, restore_tool_settings=False)
        for k in _STRIP_MAT_KEYS:
            if k in mat_copy:
                del mat_copy[k]
        for k in [k for k in mat_copy.keys() if isinstance(k, str) and k.startswith("bp_baked_file_")]:
            del mat_copy[k]
        _strip_id_custom_props(mat_copy)

        cloned_empties: dict[int, bpy.types.Object] = {}
        _sanitize_anim_drivers(
            getattr(mat_copy, "animation_data", None),
            mat_copy,
            mat_copy,
            cloned_empties,
            temp_objects,
        )
        if mat_copy.node_tree is not None:
            _prepare_tree_for_export(
                mat_copy.node_tree,
                pack_textures=bool(pack_textures),
                tmp_dir=Path(pack_dir.name),
                needs_memo={},
                cloned_groups={},
                cloned_empties=cloned_empties,
                packed_images={},
                temp_groups=temp_groups,
                temp_objects=temp_objects,
                temp_images=temp_images,
                visited_trees=set(),
                owner_mat=mat_copy,
            )

        features = analyze_material_export_features(mat_copy)
        node_count = _count_tree_nodes(mat_copy.node_tree)

        stage_blend = stage_dir / f"{slug}.blend"
        stage_thumb = stage_dir / f"{slug}.png"
        stage_meta = stage_dir / f"{slug}.json"

        from .asset_library import mark_asset, write_catalogs

        thumb_ok = False
        if render_thumbnail:
            thumb_ok = bool(
                render_material_thumbnail(mat_copy, stage_thumb, has_alpha=features.has_alpha, size=192)
            ) and stage_thumb.is_file()

        if mat_copy.name != clean_name:
            cand_conflict = bpy.data.materials.get(clean_name)
            if cand_conflict is not None and cand_conflict != mat_copy and cand_conflict.library is None:
                conflicting_mat = cand_conflict
                conflicting_mat_name = cand_conflict.name
                conflicting_mat.name = "#bp_save_mat_conflict_tmp"
                mat_copy.name = clean_name

        tag_list = [t.strip() for t in (tags or "").split(",") if t.strip()]
        asset_category = category if category in dict(USER_MATERIAL_CATEGORIES) else "GENERAL"
        write_catalogs(lib_dir)
        mark_asset(mat_copy, asset_category, tag_list, stage_thumb if thumb_ok else thumb_fp)
        bpy.data.libraries.write(str(stage_blend), {mat_copy}, fake_user=True, compress=True)
        created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        payload = {
            "id": slug,
            "name": clean_name,
            "category": category or "GENERAL",
            "tags": tag_list,
            "datablock_name": mat_copy.name,
            "has_alpha": bool(features.has_alpha),
            "node_count": int(node_count),
            "created_at": created_at,
        }
        stage_meta.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

        # Transactional commit: back up any overwritten targets inside stage_dir, swap atomically,
        # and roll back all swapped targets if any rename fails.
        commit_pairs: list[tuple[Path, Path]] = [
            (stage_blend, blend_fp),
            (stage_meta, meta_fp),
        ]
        if thumb_ok:
            commit_pairs.append((stage_thumb, thumb_fp))

        for _, final_fp in commit_pairs:
            if final_fp.exists() and final_fp.is_dir():
                raise IsADirectoryError(f"Cannot overwrite directory '{final_fp}' with saved material file.")

        backup_dir = stage_dir / "backup"
        backup_dir.mkdir(exist_ok=True)
        backups: list[tuple[Path, Path]] = []
        moved: list[Path] = []
        try:
            for _, final_fp in commit_pairs:
                if final_fp.exists():
                    bak_fp = backup_dir / final_fp.name
                    os.replace(str(final_fp), str(bak_fp))
                    backups.append((bak_fp, final_fp))
            for src_fp, final_fp in commit_pairs:
                os.replace(str(src_fp), str(final_fp))
                moved.append(final_fp)
        except Exception as commit_exc:
            for m_fp in moved:
                if m_fp.exists():
                    try:
                        m_fp.unlink()
                    except OSError:
                        pass
            unrestored: list[tuple[Path, Path, OSError]] = []
            for bak_fp, orig_fp in reversed(backups):
                if bak_fp.exists():
                    try:
                        os.replace(str(bak_fp), str(orig_fp))
                    except OSError as rest_err:
                        unrestored.append((bak_fp, orig_fp, rest_err))
            if unrestored:
                recovery_loc = str(backup_dir)
                rec_dir: Path | None = None
                try:
                    rec_dir = Path(tempfile.mkdtemp(prefix=f".bp_recovery_{slug}_", dir=str(lib_dir)))
                    all_saved = True
                    for bak_fp, orig_fp, _ in unrestored:
                        dst_bak = rec_dir / orig_fp.name
                        try:
                            os.replace(str(bak_fp), str(dst_bak))
                        except OSError:
                            try:
                                shutil.copy2(str(bak_fp), str(dst_bak))
                            except OSError:
                                all_saved = False
                    if all_saved:
                        recovery_loc = str(rec_dir)
                    else:
                        keep_stage_dir = True
                        if any(rec_dir.iterdir()):
                            recovery_loc = f"{rec_dir}, {backup_dir}"
                        else:
                            shutil.rmtree(rec_dir, ignore_errors=True)
                except OSError:
                    keep_stage_dir = True
                    if rec_dir is not None and not any(rec_dir.iterdir()):
                        shutil.rmtree(rec_dir, ignore_errors=True)
                failed_names = [orig_fp.name for _, orig_fp, _ in unrestored]
                raise RuntimeError(
                    f"Failed to save material '{clean_name}' ({commit_exc}); rollback also failed for "
                    f"{failed_names}. Preserved backup(s) at: {recovery_loc}"
                ) from commit_exc
            raise

        saved_db_name = mat_copy.name
    finally:
        if stage_dir is not None and not keep_stage_dir:
            shutil.rmtree(stage_dir, ignore_errors=True)
        if mat_copy is not None and mat_copy.name in bpy.data.materials:
            bpy.data.materials.remove(mat_copy, do_unlink=True)
        if conflicting_mat is not None:
            try:
                conflicting_mat.name = conflicting_mat_name
            except (ReferenceError, RuntimeError):
                pass
        pending_groups = list(temp_groups)
        while pending_groups:
            removed_any = False
            remaining: list[bpy.types.NodeTree] = []
            for g in pending_groups:
                try:
                    if g.name not in bpy.data.node_groups:
                        continue
                    if count_real_node_group_users(g) == 0:
                        g.use_fake_user = False
                        bpy.data.node_groups.remove(g, do_unlink=True)
                        removed_any = True
                    else:
                        remaining.append(g)
                except (ReferenceError, RuntimeError):
                    pass
            if not removed_any:
                break
            pending_groups = remaining
        for obj in temp_objects:
            try:
                if obj.name in bpy.data.objects:
                    obj.use_fake_user = False
                    bpy.data.objects.remove(obj, do_unlink=True)
            except (ReferenceError, RuntimeError):
                pass
        for im in temp_images:
            try:
                if im.name in bpy.data.images:
                    real_users = im.users - (1 if im.use_fake_user else 0)
                    if real_users <= 0:
                        im.use_fake_user = False
                        bpy.data.images.remove(im, do_unlink=True)
            except (ReferenceError, RuntimeError):
                pass
        if pack_dir is not None:
            try:
                pack_dir.cleanup()
            except OSError:
                pass

    entry = UserMaterialEntry(
        slug=slug,
        name=clean_name,
        category=category or "GENERAL",
        tags=tuple(tag_list),
        datablock_name=saved_db_name,
        blend_path=blend_fp,
        meta_path=meta_fp,
        thumb_path=thumb_fp,
        has_alpha=bool(features.has_alpha),
        node_count=int(node_count),
        created_at=created_at,
    )
    _upsert_cached_user_material(entry, lib_dir)
    from ..properties import revalidate_user_asset_enums

    ctx = context or getattr(bpy, "context", None)
    for scn in bpy.data.scenes:
        revalidate_user_asset_enums(getattr(scn, "bp_props", None), ctx)
    return entry


def load_user_material(
    slug: str,
    context: bpy.types.Context | None = None,
    mode: str = "ASSIGN",
) -> bpy.types.Material | None:
    """Append a saved user material into the current file and optionally assign to selected meshes."""
    entry = get_user_material_entry(slug, context)
    if entry is None or not entry.blend_path.exists():
        return None

    before_ptrs = {m.as_pointer() for m in bpy.data.materials}
    before_obj_ptrs = {o.as_pointer() for o in bpy.data.objects}
    with bpy.data.libraries.load(str(entry.blend_path), link=False) as (data_from, data_to):
        avail = list(data_from.materials)
        if not avail:
            return None
        target_name = entry.datablock_name if entry.datablock_name in avail else avail[0]
        data_to.materials = [target_name]

    loaded_mat = next((m for m in data_to.materials if isinstance(m, bpy.types.Material)), None)
    if loaded_mat is None:
        loaded_mat = next((m for m in bpy.data.materials if m.as_pointer() not in before_ptrs), None)
    if loaded_mat is None:
        return None

    loaded_mat.name = entry.name
    loaded_mat["bp_user_material_id"] = entry.slug

    ctx = context or bpy.context
    new_empties = [
        o for o in bpy.data.objects if o.type == "EMPTY" and o.as_pointer() not in before_obj_ptrs
    ]
    if new_empties and getattr(ctx, "scene", None) is not None:
        from .decal_engine import ensure_decal_collection

        decal_col = ensure_decal_collection(ctx.scene)
        for emp in new_empties:
            emp.use_fake_user = False
            if emp.name not in decal_col.objects:
                decal_col.objects.link(emp)

    if mode == "APPEND":
        loaded_mat.use_fake_user = True
        return loaded_mat

    active_obj = getattr(ctx, "active_object", None)
    selected_meshes = [o for o in getattr(ctx, "selected_objects", []) if o is not None and o.type == "MESH"]
    targets: list[bpy.types.Object] = []
    if active_obj is not None and active_obj.type == "MESH":
        targets.append(active_obj)
    for o in selected_meshes:
        if o not in targets:
            targets.append(o)

    if not targets:
        loaded_mat.use_fake_user = True
        return loaded_mat

    target_ptrs = {o.as_pointer() for o in targets}
    shared_data_ptrs = {
        sc_obj.data.as_pointer()
        for sc_obj in bpy.data.objects
        if sc_obj.type == "MESH" and sc_obj.data is not None and sc_obj.as_pointer() not in target_ptrs
    }

    for obj in targets:
        data_is_shared = obj.data is not None and obj.data.as_pointer() in shared_data_ptrs
        if not obj.material_slots:
            if data_is_shared:
                # Avoid leaking material assignment into unselected objects sharing this Mesh datablock.
                obj.data.materials.append(None)
                obj.active_material_index = 0
                slot = obj.material_slots[0]
                slot.link = "OBJECT"
                slot.material = loaded_mat
            else:
                obj.data.materials.append(loaded_mat)
                obj.active_material_index = 0
        else:
            s_idx = max(0, min(len(obj.material_slots) - 1, obj.active_material_index))
            slot = obj.material_slots[s_idx]
            if data_is_shared and slot.link != "OBJECT":
                slot.link = "OBJECT"
            slot.material = loaded_mat
    return loaded_mat


def delete_user_material(slug: str, context: bpy.types.Context | None = None) -> bool:
    """Remove a saved user material entry (.blend, .json, .png) from disk."""
    entry = get_user_material_entry(slug, context)
    if entry is None:
        return False
    removed = False
    for fp in (entry.blend_path, entry.meta_path, entry.thumb_path):
        if fp.exists():
            try:
                fp.unlink()
                removed = True
            except OSError:
                pass
    if entry.blend_path.exists() or entry.meta_path.exists():
        return False
    _remove_cached_user_material(slug, entry.blend_path.parent)
    from ..properties import revalidate_user_asset_enums

    ctx = context or getattr(bpy, "context", None)
    for scn in bpy.data.scenes:
        revalidate_user_asset_enums(getattr(scn, "bp_props", None), ctx)
    return removed


def get_user_material_category_items(_self, context) -> list[tuple[str, str, str, str, int]]:
    items: list[tuple[str, str, str, str, int]] = [
        ("ALL", "All Categories", "Show all saved user materials", "ALIGN_JUSTIFY", 0)
    ]
    for idx, (cid, label) in enumerate(USER_MATERIAL_CATEGORIES, start=1):
        items.append((cid, label, f"{label} saved materials", "NODE_MATERIAL", idx))
    _USER_MAT_ENUM_CACHE["categories"] = items
    return items


def filter_user_materials(
    context: bpy.types.Context | None = None,
    *,
    props=None,
) -> list[UserMaterialEntry]:
    if props is None:
        props = get_scene_props(context)
    query = (props.user_mat_search if props else "").strip().lower()
    cat = (props.user_mat_category if props else "ALL") or "ALL"

    results: list[UserMaterialEntry] = []
    for entry in scan_user_materials(context):
        if cat != "ALL" and entry.category != cat:
            continue
        if query:
            haystack = " ".join((entry.name, entry.category, *entry.tags)).lower()
            if query not in haystack:
                continue
        results.append(entry)
    return results


def get_filtered_user_material_items(_self, context) -> list[tuple[str, str, str, int, int]]:
    owner_props = _self if isinstance(_self, bpy.types.PropertyGroup) else None
    props = owner_props if owner_props is not None else get_scene_props(context)
    query = (props.user_mat_search if props else "").strip().lower()
    cat = (props.user_mat_category if props else "ALL") or "ALL"
    scan_user_materials(context)
    cache_key = (_cache_dir_str, query, cat)
    if _USER_MAT_ENUM_CACHE.get("items_key") == cache_key and "items" in _USER_MAT_ENUM_CACHE:
        return _USER_MAT_ENUM_CACHE["items"]

    filtered = filter_user_materials(context, props=props)
    items: list[tuple[str, str, str, int, int]] = []
    for entry in filtered:
        icon_id = _get_user_mat_icon_id(entry)
        alpha_badge = " [Alpha]" if entry.has_alpha else ""
        desc = f"{entry.name} ({entry.category}{alpha_badge})"
        items.append((entry.slug, entry.name, desc, icon_id, _stable_id_for_slug(entry.slug)))

    if not items:
        items.append(("__NONE__", "No Saved Materials", "Save active material to build your library", 0, 0))

    _USER_MAT_ENUM_CACHE["items_key"] = cache_key
    _USER_MAT_ENUM_CACHE["items"] = items
    return items
