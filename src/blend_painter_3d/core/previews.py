"""Pure-Python BIP2 and PNG preview loader with search & favorites filtering."""

from __future__ import annotations

import io
import json
import struct
import zlib
from pathlib import Path

import bpy
import bpy.utils.previews
import numpy as np

from ..constants import LIBRARY_CATEGORIES
from .context_utils import ASSETS_DIR, get_addon_preferences, get_enabled_categories, get_scene_props

ICONS_DIR: Path = ASSETS_DIR / "icons"

_ui_icons_collection: bpy.utils.previews.ImagePreviewCollection | None = None
_thumb_preview_collection: bpy.utils.previews.ImagePreviewCollection | None = None
_thumbnail_index: list[tuple[str, str, Path]] = []  # (category_id, node_name, preview_path)
_thumbnail_index_scanned: bool = False
_THUMB_TAGS: dict[tuple[str, str], tuple[str, ...]] = {}
_THUMB_BY_NAME: dict[str, tuple[str, Path]] = {}
_FULL_PREVIEW_LOADED: set[str] = set()
_ENUM_CACHE: dict[str, list[tuple[str, str, str, int, int]]] = {}
_STABLE_NODE_IDS: dict[str, int] = {}
_FILTERED_ENUM_KEY: tuple | None = None


_CATEGORY_ID_INDEX: dict[str, int] = {
    cat_id: idx for idx, (cat_id, _lbl, _ico, _def) in enumerate(LIBRARY_CATEGORIES, start=1)
}
_BIP2_MAX_DIM = 4096
_BIP2_MAX_PIXELS = _BIP2_MAX_DIM * _BIP2_MAX_DIM


def invalidate_library_cache() -> None:
    """Clear cached library index, thumbnail previews, & external .blend discovery state."""
    global _FILTERED_ENUM_KEY, _thumbnail_index_scanned, _thumb_preview_collection
    if _thumb_preview_collection is not None:
        bpy.utils.previews.remove(_thumb_preview_collection)
        _thumb_preview_collection = None
    _FULL_PREVIEW_LOADED.clear()
    _thumbnail_index.clear()
    _THUMB_TAGS.clear()
    _THUMB_BY_NAME.clear()
    _ENUM_CACHE.pop("library_items", None)
    _FILTERED_ENUM_KEY = None
    _thumbnail_index_scanned = False
    from .library_loader import invalidate_external_library_cache

    invalidate_external_library_cache()


def _read_bip2(filepath: Path, load_image: bool = True) -> dict | None:
    """Decode BIP2 header and zlib-compressed icon (and optional full preview) RGBA arrays using NumPy."""
    try:
        with open(filepath, "rb") as fh:
            magic = fh.read(4)
            if magic != b"BIP2":
                return None
            cnt_raw = fh.read(1)
            if len(cnt_raw) != 1:
                return None
            count = struct.unpack(">B", cnt_raw)[0]
            if count <= 0:
                return None

            entries: list[tuple[int, int, int]] = []
            for _ in range(count):
                hdr = fh.read(8)
                if len(hdr) != 8:
                    return None
                w, h, length = struct.unpack(">HHI", hdr)
                if w <= 0 or h <= 0 or w > _BIP2_MAX_DIM or h > _BIP2_MAX_DIM or w * h > _BIP2_MAX_PIXELS:
                    return None
                entries.append((w, h, length))

            icon_w, icon_h, icon_len = entries[0]
            icon_comp = fh.read(icon_len)
            if len(icon_comp) != icon_len:
                return None
            icon_bytes = zlib.decompress(icon_comp)
            if len(icon_bytes) != icon_w * icon_h * 4:
                return None
            icon_pixels = np.ascontiguousarray(np.frombuffer(icon_bytes, dtype="<i4"), dtype=np.int32)

            if not load_image:
                return {
                    "icon_size": (icon_w, icon_h),
                    "icon_pixels": icon_pixels,
                    "image_size": None,
                    "image_pixels": None,
                }

            if count == 1:
                img_w, img_h, img_bytes = icon_w, icon_h, icon_bytes
            else:
                # Skip intermediate mip entries if any and read last (largest) entry
                for _mid_w, _mid_h, mid_len in entries[1:-1]:
                    fh.seek(mid_len, io.SEEK_CUR)
                img_w, img_h, img_len = entries[-1]
                img_comp = fh.read(img_len)
                if len(img_comp) != img_len:
                    return None
                img_bytes = zlib.decompress(img_comp)
    except (OSError, struct.error, zlib.error, ValueError):
        return None

    if len(img_bytes) != img_w * img_h * 4:
        return None
    image_pixels = np.ascontiguousarray(np.frombuffer(img_bytes, dtype="<i4"), dtype=np.int32)
    return {
        "icon_size": (icon_w, icon_h),
        "icon_pixels": icon_pixels,
        "image_size": (img_w, img_h),
        "image_pixels": image_pixels,
    }


def _load_preview_into_collection(
    collection: bpy.utils.previews.ImagePreviewCollection,
    key: str,
    filepath: Path,
    load_full: bool = True,
) -> bpy.types.ImagePreview:
    """Load a .bip (icon-only or full NumPy decode + foreach_set) or fallback .png/.jpg preview."""
    existing = collection.get(key)
    if existing is not None:
        if load_full and key not in _FULL_PREVIEW_LOADED and filepath.suffix.lower() in {".bip", ".bip2"}:
            data = _read_bip2(filepath, load_image=True)
            if data is not None and data["image_size"] is not None:
                existing.image_size = data["image_size"]
                existing.image_pixels.foreach_set(data["image_pixels"])
                _FULL_PREVIEW_LOADED.add(key)
        return existing

    if filepath.suffix.lower() in {".bip", ".bip2"}:
        data = _read_bip2(filepath, load_image=load_full)
        if data is not None:
            prev = collection.new(key)
            prev.icon_size = data["icon_size"]
            prev.icon_pixels.foreach_set(data["icon_pixels"])
            if load_full and data["image_size"] is not None:
                prev.image_size = data["image_size"]
                prev.image_pixels.foreach_set(data["image_pixels"])
                _FULL_PREVIEW_LOADED.add(key)
            else:
                prev.image_size = data["icon_size"]
                prev.image_pixels.foreach_set(data["icon_pixels"])
            return prev

    try:
        prev = collection.load(key, str(filepath), "IMAGE")
    except (RuntimeError, OSError, ValueError):
        prev = collection.new(key)
    _FULL_PREVIEW_LOADED.add(key)
    return prev


def load_ui_icons() -> bpy.utils.previews.ImagePreviewCollection:
    """Load small UI icons from assets/icons cleanly without Pillow."""
    global _ui_icons_collection
    if _ui_icons_collection is None:
        _ui_icons_collection = bpy.utils.previews.new()
        if ICONS_DIR.exists():
            for path in sorted(ICONS_DIR.iterdir()):
                if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bip"}:
                    _load_preview_into_collection(_ui_icons_collection, path.stem, path)
    return _ui_icons_collection


def get_ui_icon_id(name: str) -> int:
    """Return icon_id for a bundled UI icon, or 0 if not found."""
    icons = load_ui_icons()
    prev = icons.get(name)
    return prev.icon_id if prev is not None else 0


def icon_kw(name: str, fallback: str = "NONE") -> dict[str, int | str]:
    """Return UILayout keyword arguments preferring a loaded custom PNG icon."""
    icon_id = get_ui_icon_id(name)
    if icon_id:
        return {"icon_value": icon_id}
    if fallback and fallback != "NONE":
        return {"icon": fallback}
    return {}


def scan_thumbnail_index(force: bool = False) -> list[tuple[str, str, Path]]:
    """Index built-in clean-room utilities plus any user-configured external .blend/BIP2 library."""
    global _thumbnail_index, _FILTERED_ENUM_KEY, _thumbnail_index_scanned
    if _thumbnail_index_scanned and not force:
        return _thumbnail_index
    if force:
        _FILTERED_ENUM_KEY = None

    from .builtin_thumbs import get_cached_builtin_thumb
    from .library_loader import discover_external_blend_groups, resolve_external_library_path
    from .utility_nodes import list_builtin_utility_entries

    _THUMB_TAGS.clear()
    entries: list[tuple[str, str, Path]] = []
    fallback_icon = ICONS_DIR / "bp_library.png"

    # 1. Built-in clean-room utility nodes
    for cat_id, node_name, icon_name, tags in list_builtin_utility_entries():
        icon_path = ICONS_DIR / f"{icon_name}.png"
        if not icon_path.is_file():
            icon_path = fallback_icon
        entries.append((cat_id, node_name, get_cached_builtin_thumb(node_name) or icon_path))
        _THUMB_TAGS[cat_id, node_name] = tuple(t.casefold() for t in tags)
        if node_name not in _STABLE_NODE_IDS:
            _STABLE_NODE_IDS[node_name] = len(_STABLE_NODE_IDS) + 1

    # 2. Optional external library directory / .blend packs
    prefs = get_addon_preferences()
    ext_root = resolve_external_library_path(prefs)
    if ext_root is not None:
        ext_base = ext_root.parent if ext_root.is_file() else ext_root
        ext_thumbs = ext_base / "thumbnails"
        seen_ext: set[tuple[str, str]] = set()
        index_json = ext_thumbs / "index.json"
        if index_json.is_file():
            try:
                ext_thumbs_resolved = ext_thumbs.resolve()
                payload = json.loads(index_json.read_text(encoding="utf-8"))
                raw_entries = payload.get("entries", []) if isinstance(payload, dict) else []
                for item in raw_entries:
                    if not isinstance(item, dict):
                        continue
                    cat_id = str(item.get("category", ""))
                    node_name = str(item.get("name", ""))
                    blob_rel = str(item.get("blob", ""))
                    if not cat_id or not node_name or not blob_rel:
                        continue
                    try:
                        blob_path = (ext_thumbs / blob_rel).resolve()
                        if not blob_path.is_relative_to(ext_thumbs_resolved):
                            continue
                    except (OSError, ValueError):
                        continue
                    if blob_path.is_file():
                        entries.append((cat_id, node_name, blob_path))
                        seen_ext.add((cat_id, node_name))
                        raw_tags = item.get("tags", [])
                        if isinstance(raw_tags, list):
                            _THUMB_TAGS[cat_id, node_name] = tuple(
                                t.casefold() for t in raw_tags if isinstance(t, str)
                            )
                        if node_name not in _STABLE_NODE_IDS:
                            _STABLE_NODE_IDS[node_name] = len(_STABLE_NODE_IDS) + 1
            except (OSError, ValueError, TypeError):
                pass

        known_cats = {c[0] for c in LIBRARY_CATEGORIES}
        seen_names = {nm for _c, nm in seen_ext}
        for gname, fp in discover_external_blend_groups(prefs).items():
            if gname in seen_names:
                continue
            parent_cat = fp.parent.name.lower()
            cat_id = parent_cat if parent_cat in known_cats else "shaders"
            thumb_path = fallback_icon
            for cand_dir in (fp.parent, ext_thumbs / cat_id):
                if not cand_dir.is_dir():
                    continue
                for ext in (".bip", ".bip2", ".png", ".jpg", ".jpeg"):
                    cand = cand_dir / f"{gname}{ext}"
                    if cand.is_file():
                        thumb_path = cand
                        break
                if thumb_path != fallback_icon:
                    break
            entries.append((cat_id, gname, thumb_path))
            _THUMB_TAGS[cat_id, gname] = (cat_id, fp.stem.casefold())
            if gname not in _STABLE_NODE_IDS:
                _STABLE_NODE_IDS[gname] = len(_STABLE_NODE_IDS) + 1

    _thumbnail_index = entries
    _THUMB_BY_NAME.clear()
    for cat_id, node_name, preview_path in entries:
        _THUMB_BY_NAME.setdefault(node_name, (cat_id, preview_path))
    _thumbnail_index_scanned = True
    return _thumbnail_index


def _stable_id_for_node(node_name: str) -> int:
    uid = _STABLE_NODE_IDS.get(node_name)
    if uid is None:
        uid = len(_STABLE_NODE_IDS) + 1
        _STABLE_NODE_IDS[node_name] = uid
    return uid


def get_thumb_preview(
    node_name: str,
    filepath: Path,
    cat_id: str = "",
    load_full: bool = True,
) -> bpy.types.ImagePreview:
    """Get or lazily decode the preview icon (and optional full image) under canonical category/name key."""
    global _thumb_preview_collection
    if _thumb_preview_collection is None:
        _thumb_preview_collection = bpy.utils.previews.new()
    key = f"{cat_id}/{node_name}" if cat_id else f"{filepath.parent.name}/{node_name}"
    return _load_preview_into_collection(_thumb_preview_collection, key, filepath, load_full=load_full)


def ensure_thumb_full_preview(node_name: str) -> None:
    """Hydrate full-resolution preview pixels on demand for the currently selected node."""
    if not node_name or node_name == "__NONE__":
        return
    if not _THUMB_BY_NAME:
        scan_thumbnail_index()
    hit = _THUMB_BY_NAME.get(node_name)
    if hit is None:
        return
    cat_id, bip_path = hit
    get_thumb_preview(node_name, bip_path, cat_id=cat_id, load_full=True)


def get_favorites_set(prefs=None) -> set[str]:
    """Parse favorite node names from AddonPreferences."""
    if prefs is None:
        prefs = get_addon_preferences()
    if prefs is None:
        return set()
    raw = getattr(prefs, "favorites_csv", "")
    return {item.strip() for item in raw.split(";") if item.strip()}


def set_favorites_set(favorites: set[str], prefs=None) -> None:
    """Persist favorite node names to AddonPreferences."""
    global _FILTERED_ENUM_KEY
    if prefs is None:
        prefs = get_addon_preferences()
    if prefs is None:
        return
    prefs.favorites_csv = ";".join(sorted(favorites))
    _FILTERED_ENUM_KEY = None


def is_favorite_node(node_name: str, prefs=None) -> bool:
    """Return True if node_name is pinned as a favorite."""
    return bool(node_name) and node_name in get_favorites_set(prefs)


def toggle_favorite_node(node_name: str, prefs=None) -> bool:
    """Toggle favorite status for node_name; returns new favorite state."""
    if not node_name:
        return False
    favs = get_favorites_set(prefs)
    if node_name in favs:
        favs.remove(node_name)
        state = False
    else:
        favs.add(node_name)
        state = True
    set_favorites_set(favs, prefs)
    return state


def record_recent_node(node_name, context):
    prefs = get_addon_preferences(context)
    scan_thumbnail_index()
    if prefs is None or node_name not in _THUMB_BY_NAME:
        return
    recent = [name for name in prefs.recent_nodes_csv.split(";") if name and name != node_name]
    prefs.recent_nodes_csv = ";".join([node_name, *recent[:11]])


def get_category_enum_items(_self, context) -> list[tuple[str, str, str, str, int]]:
    """Dynamic EnumProperty callback listing ALL_ENABLED + enabled categories with stable enum indices."""
    prefs = get_addon_preferences(context)
    enabled = get_enabled_categories(prefs)
    items: list[tuple[str, str, str, str, int]] = [
        ("ALL", "All Enabled", "Show nodes from all enabled categories", "ALIGN_JUSTIFY", 0),
        ("RECENT", "Recent", "Recently inserted library nodes", "TIME", 100),
    ]
    for fallback_idx, (cat_id, label, icon) in enumerate(enabled, start=1):
        stable_idx = _CATEGORY_ID_INDEX.get(cat_id, 1000 + fallback_idx)
        items.append((cat_id, label, f"{label} library nodes", icon, stable_idx))
    _ENUM_CACHE["categories"] = items
    return items


def get_filtered_library_items(_self, context) -> list[tuple[str, str, str, int, int]]:
    """Dynamic EnumProperty callback for searchable, favorite-able icon view."""
    global _FILTERED_ENUM_KEY
    props = _self if isinstance(_self, bpy.types.PropertyGroup) else get_scene_props(context)
    prefs = get_addon_preferences(context)

    search_query = (props.library_search if props else "").casefold().split()
    fav_only = bool(props.library_favorites_only) if props else False
    selected_cat = (props.library_section if props else "ALL") or "ALL"

    enabled_ids = {cat_id for cat_id, _lbl, _ico in get_enabled_categories(prefs)}
    fav_raw = getattr(prefs, "favorites_csv", "") if prefs is not None else ""
    index = scan_thumbnail_index()
    recent_raw = getattr(prefs, "recent_nodes_csv", "") if prefs is not None and selected_cat == "RECENT" else ""
    cache_sig = (tuple(search_query), fav_only, selected_cat, fav_raw, recent_raw, frozenset(enabled_ids), len(index))
    cached = _ENUM_CACHE.get("library_items")
    if cached is not None and _FILTERED_ENUM_KEY == cache_sig:
        return cached

    favorites = {item.strip() for item in fav_raw.split(";") if item.strip()}

    items: list[tuple[str, str, str, int, int]] = []
    seen_names: set[str] = set()

    if selected_cat == "RECENT":
        index = [(entry[0], name, entry[1]) for name in recent_raw.split(";")
                 if (entry := _THUMB_BY_NAME.get(name)) is not None]

    for cat_id, node_name, filepath in index:
        if selected_cat == "ALL":
            if cat_id not in enabled_ids and not search_query and not fav_only:
                continue
        elif selected_cat != "RECENT" and cat_id != selected_cat:
            continue

        if fav_only and node_name not in favorites:
            continue

        tags = _THUMB_TAGS.get((cat_id, node_name), ())
        haystack = " ".join((node_name.casefold(), cat_id.casefold(), *tags))
        if not all(token in haystack for token in search_query):
            continue

        # Deduplicate across categories (e.g. 'Become a pattern' in patterns & wood)
        if node_name in seen_names:
            continue
        seen_names.add(node_name)

        prev = get_thumb_preview(node_name, filepath, cat_id=cat_id, load_full=False)
        star_prefix = "★ " if node_name in favorites else ""
        desc = f"{star_prefix}{node_name} ({cat_id})"
        items.append((node_name, node_name, desc, prev.icon_id, _stable_id_for_node(node_name)))

    if not items:
        items.append(("__NONE__", "No Matches", "No nodes match current filter", 0, 0))

    # Retain reference at module scope to prevent Blender EnumProperty string GC corruption
    _ENUM_CACHE["library_items"] = items
    _FILTERED_ENUM_KEY = cache_sig
    return items


def clear_all_previews() -> None:
    """Release all preview collections cleanly on addon unregister."""
    global _ui_icons_collection, _thumb_preview_collection, _FILTERED_ENUM_KEY
    if _ui_icons_collection is not None:
        bpy.utils.previews.remove(_ui_icons_collection)
        _ui_icons_collection = None
    if _thumb_preview_collection is not None:
        bpy.utils.previews.remove(_thumb_preview_collection)
        _thumb_preview_collection = None
    _thumbnail_index.clear()
    _THUMB_TAGS.clear()
    _THUMB_BY_NAME.clear()
    _FULL_PREVIEW_LOADED.clear()
    _ENUM_CACHE.clear()
    _STABLE_NODE_IDS.clear()
    _FILTERED_ENUM_KEY = None
    invalidate_library_cache()

    from .user_materials import clear_user_material_previews

    clear_user_material_previews()
