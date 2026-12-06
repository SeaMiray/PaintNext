"""Scene-level property group for 3D Blend Painter."""

import math

import bpy
from bpy.app.handlers import persistent
from bpy.props import (
    BoolProperty,
    EnumProperty,
    FloatProperty,
    FloatVectorProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)

from .constants import RESOLUTION_ITEMS
from .core.bake_presets import GAME_ENGINE_PRESETS, GAME_ENGINE_PRESET_ITEMS, apply_game_engine_preset
from .core.context_utils import get_addon_preferences
from .core.previews import get_category_enum_items, get_filtered_library_items
from .core.user_materials import (
    get_filtered_user_material_items,
    get_user_material_category_items,
)

DLSS_QUALITY_ITEMS = (
    ("NONE", "Native (No Upscale)", "Full resolution DLSS denoising"),
    ("QUALITY", "Quality", "High quality DLSS upscaling"),
    ("BALANCED", "Balanced", "Balanced speed and sharpness"),
    ("PERFORMANCE", "Performance", "Fast interactive performance"),
    ("ULTRA_PERFORMANCE", "Ultra Performance", "Maximum viewport FPS"),
)
_DLSS_QUALITY_INDEX = {item[0]: idx for idx, item in enumerate(DLSS_QUALITY_ITEMS)}

BAKE_FORMAT_ITEMS = (
    ("PNG", "PNG", "Lossless PNG (RGB/BW optimized)"),
    ("WEBP", "WebP", "High-efficiency WebP (50-80% smaller than PNG)"),
    ("OPEN_EXR", "OpenEXR", "16-bit half-float OpenEXR"),
    ("JPEG", "JPEG", "Lossy JPEG (Normal maps automatically use PNG)"),
)
_BAKE_FORMAT_INDEX = {item[0]: idx for idx, item in enumerate(BAKE_FORMAT_ITEMS)}


def _get_pref_str(self, key: str, legacy_key: str, pref_attr: str, fallback: str) -> str:
    if key in self:
        return str(self[key])
    if legacy_key in self:
        return str(self[legacy_key])
    prefs = get_addon_preferences()
    if prefs is not None and hasattr(prefs, pref_attr):
        return str(getattr(prefs, pref_attr))
    return fallback


def _parse_enum_idprop(raw, index_map: dict[str, int], fallback: str) -> int:
    if isinstance(raw, str):
        return index_map.get(raw, index_map[fallback])
    try:
        idx = int(raw)
    except (TypeError, ValueError):
        return index_map[fallback]
    return idx if 0 <= idx < len(index_map) else index_map[fallback]


def _get_pref_enum(self, key: str, legacy_key: str, pref_attr: str, index_map: dict[str, int], fallback: str) -> int:
    if key in self:
        return _parse_enum_idprop(self[key], index_map, fallback)
    if legacy_key in self:
        return _parse_enum_idprop(self[legacy_key], index_map, fallback)
    prefs = get_addon_preferences()
    if prefs is not None and hasattr(prefs, pref_attr):
        val = str(getattr(prefs, pref_attr))
        if val in index_map:
            return index_map[val]
    return index_map[fallback]


def _get_pref_int(self, key: str, legacy_key: str, pref_attr: str, fallback: int) -> int:
    if key in self:
        return int(self[key])
    if legacy_key in self:
        return int(self[legacy_key])
    prefs = get_addon_preferences()
    if prefs is not None and hasattr(prefs, pref_attr):
        return int(getattr(prefs, pref_attr))
    return fallback

_RESOLUTION_INDEX = {item[0]: idx for idx, item in enumerate(RESOLUTION_ITEMS)}
_PRESET_INDEX = {item[0]: idx for idx, item in enumerate(GAME_ENGINE_PRESET_ITEMS)}

CHANNEL_PACK_ITEMS = (
    ("metallic", "Metallic", "Metallic channel"),
    ("roughness", "Roughness", "Roughness channel"),
    ("smoothness", "Smoothness (1-Rough)", "Inverted Roughness (1 - Roughness) for Unity URP/HDRP"),
    ("ao", "AO", "Ambient Occlusion channel"),
    ("emission", "Emission", "Emission Strength channel"),
    ("alpha", "Alpha", "Alpha channel"),
    ("height", "Height", "Height channel"),
    ("none", "None", "Leave channel untouched"),
)
_CHANNEL_PACK_INDEX = {item[0]: idx for idx, item in enumerate(CHANNEL_PACK_ITEMS)}
_MARGIN_BY_RES = {"256": 2, "512": 4, "1024": 8, "2048": 16, "4096": 32, "8192": 64}

_LEGACY_ONLY_BAKE_KEYS: frozenset[str] = frozenset(
    {
        "bake_make_color",
        "bake_make_metallic",
        "bake_make_roughness",
        "bake_make_normal",
        "bake_normal_directx",
        "bake_make_emission",
        "bake_make_ao",
        "bake_make_alpha",
        "bake_make_height",
        "bake_pack_alpha_in_color",
        "bake_combine_channels",
        "bake_red_channel",
        "bake_green_channel",
        "bake_blue_channel",
        "bake_alpha_channel",
        "bake_half_res_grayscale",
        "bake_image_format",
        "bake_margin",
        "map_size",
        "bake_output_dir",
        "show_bake_output",
        "show_bake_maps",
        "show_bake_pack",
        "show_bake_speed",
        "show_bake_highlow",
        "show_bake_udim",
    }
)
_AUX_BAKE_PROP_KEYS: frozenset[str] = frozenset(
    {
        "bake_samples_data",
        "bake_samples_ao",
        "bake_denoise_ao",
        "bake_png_compression",
        "bake_webp_quality",
        "bake_exr_codec",
        "bake_normal_16bit",
        "bake_name_template",
        "bake_custom_colorspace",
        "bake_use_gpu",
        "bake_normal_isolate",
        "bake_precache_ao_bevel",
        "bake_zero_bounces",
        "bake_auto_set",
        "bake_in_image",
        "bake_make_selected_to_active",
        "bake_make_selected_to_active_extrusion",
        "bake_ray_distance",
        "bake_use_cage",
        "bake_cage_object",
        "bake_auto_detect_alpha",
        "udim_baking",
        "udim_count",
    }
)
_ALL_LEGACY_BAKE_KEYS: frozenset[str] = _LEGACY_ONLY_BAKE_KEYS | _AUX_BAKE_PROP_KEYS | {"bake_engine_preset"}
_INMEM_LEGACY_BAKE_KEYS: frozenset[str] = _LEGACY_ONLY_BAKE_KEYS


def _has_legacy_bake_settings(self) -> bool:
    if "_bp_set_bake_engine_preset" in self:
        return False
    return any(k in self for k in _INMEM_LEGACY_BAKE_KEYS)


def _get_bake_engine_preset_idx(self) -> int:
    if "_bp_set_bake_engine_preset" in self:
        return _parse_enum_idprop(self["_bp_set_bake_engine_preset"], _PRESET_INDEX, "CUSTOM")
    if "bake_engine_preset" in self:
        return _parse_enum_idprop(self["bake_engine_preset"], _PRESET_INDEX, "CUSTOM")
    if _has_legacy_bake_settings(self):
        return _PRESET_INDEX["CUSTOM"]
    return _get_pref_enum(
        self, "_bp_set_bake_engine_preset", "bake_engine_preset", "default_bake_preset", _PRESET_INDEX, "CUSTOM"
    )


def _get_map_size_idx(self) -> int:
    if "_bp_set_map_size" in self:
        return _parse_enum_idprop(self["_bp_set_map_size"], _RESOLUTION_INDEX, "2048")
    if "map_size" in self:
        return _parse_enum_idprop(self["map_size"], _RESOLUTION_INDEX, "2048")
    if _has_legacy_bake_settings(self):
        return _RESOLUTION_INDEX["2048"]
    return _get_pref_enum(self, "_bp_set_map_size", "map_size", "default_map_size", _RESOLUTION_INDEX, "2048")


def _freeze_scene_bake_preset(self) -> None:
    if "_bp_set_bake_engine_preset" not in self:
        self["_bp_set_bake_engine_preset"] = _get_bake_engine_preset_idx(self)


def _freeze_scene_map_size(self) -> None:
    if "_bp_set_map_size" not in self:
        self["_bp_set_map_size"] = _get_map_size_idx(self)


def _freeze_scene_bake_settings(self) -> None:
    _freeze_scene_bake_preset(self)
    _freeze_scene_map_size(self)
    if "_bp_set_bake_image_format" not in self:
        self["_bp_set_bake_image_format"] = _get_bake_format(self)


def _on_aux_bake_prop_changed(self, _context) -> None:
    _freeze_scene_bake_settings(self)


def _effective_engine_preset(self):
    idx = _get_bake_engine_preset_idx(self)
    if 0 <= idx < len(GAME_ENGINE_PRESET_ITEMS):
        return GAME_ENGINE_PRESETS.get(GAME_ENGINE_PRESET_ITEMS[idx][0])
    return None


def _get_preset_bool(self, key: str, legacy_key: str, preset_attr: str | None, fallback: bool) -> bool:
    if key in self:
        return bool(self[key])
    if legacy_key in self:
        return bool(self[legacy_key])
    if preset_attr is not None:
        preset = _effective_engine_preset(self)
        if preset is not None and hasattr(preset, preset_attr):
            return bool(getattr(preset, preset_attr))
    return fallback


def _set_bake_bool(self, key: str, val: bool) -> None:
    _freeze_scene_bake_settings(self)
    self[key] = bool(val)


def _get_preset_channel(self, key: str, legacy_key: str, ch_idx: int, fallback: str) -> int:
    if key in self:
        return _parse_enum_idprop(self[key], _CHANNEL_PACK_INDEX, fallback)
    if legacy_key in self:
        return _parse_enum_idprop(self[legacy_key], _CHANNEL_PACK_INDEX, fallback)
    preset = _effective_engine_preset(self)
    if preset is not None and 0 <= ch_idx < len(preset.channels):
        return _CHANNEL_PACK_INDEX.get(preset.channels[ch_idx], _CHANNEL_PACK_INDEX[fallback])
    return _CHANNEL_PACK_INDEX[fallback]


def _set_bake_enum(self, key: str, val: int) -> None:
    _freeze_scene_bake_settings(self)
    self[key] = int(val)


def _get_bake_format(self) -> int:
    if "_bp_set_bake_image_format" in self:
        return _parse_enum_idprop(self["_bp_set_bake_image_format"], _BAKE_FORMAT_INDEX, "PNG")
    if "bake_image_format" in self:
        return _parse_enum_idprop(self["bake_image_format"], _BAKE_FORMAT_INDEX, "PNG")
    preset = _effective_engine_preset(self)
    if preset is not None and preset.fmt in _BAKE_FORMAT_INDEX:
        return _BAKE_FORMAT_INDEX[preset.fmt]
    if _has_legacy_bake_settings(self):
        return _BAKE_FORMAT_INDEX["PNG"]
    return _get_pref_enum(
        self, "_bp_set_bake_image_format", "bake_image_format", "default_bake_format", _BAKE_FORMAT_INDEX, "PNG"
    )


def _get_bake_margin(self) -> int:
    if "_bp_set_bake_margin" in self:
        return int(self["_bp_set_bake_margin"])
    if "bake_margin" in self:
        return int(self["bake_margin"])
    res_idx = _get_map_size_idx(self)
    res_str = RESOLUTION_ITEMS[res_idx][0] if 0 <= res_idx < len(RESOLUTION_ITEMS) else "2048"
    return _MARGIN_BY_RES.get(res_str, 16)


def _set_bake_margin(self, val: int) -> None:
    _freeze_scene_bake_settings(self)
    self["_bp_set_bake_margin"] = max(0, min(256, int(val)))


def _set_map_size(self, val: int) -> None:
    _freeze_scene_bake_preset(self)
    self["_bp_set_map_size"] = int(val)


@persistent
def _on_load_freeze_legacy_bake_scenes(_dummy=None) -> None:
    """Freeze legacy scene IDProps at their original defaults so new Preferences don't alter them."""
    for sc in bpy.data.scenes:
        raw = sc.get("bp_props")
        if raw is None or "_bp_set_bake_engine_preset" in raw:
            continue
        if not any(k in raw for k in _ALL_LEGACY_BAKE_KEYS):
            continue
        raw["_bp_set_bake_engine_preset"] = (
            _parse_enum_idprop(raw["bake_engine_preset"], _PRESET_INDEX, "CUSTOM")
            if "bake_engine_preset" in raw
            else _PRESET_INDEX["CUSTOM"]
        )
        if "_bp_set_map_size" not in raw:
            raw["_bp_set_map_size"] = (
                _parse_enum_idprop(raw["map_size"], _RESOLUTION_INDEX, "2048")
                if "map_size" in raw
                else _RESOLUTION_INDEX["2048"]
            )
        if "_bp_set_bake_image_format" not in raw:
            raw["_bp_set_bake_image_format"] = (
                _parse_enum_idprop(raw["bake_image_format"], _BAKE_FORMAT_INDEX, "PNG")
                if "bake_image_format" in raw
                else _BAKE_FORMAT_INDEX["PNG"]
            )


def register_legacy_bake_handlers() -> None:
    h_list = getattr(bpy.app.handlers, "load_post", None)
    if h_list is not None and _on_load_freeze_legacy_bake_scenes not in h_list:
        h_list.append(_on_load_freeze_legacy_bake_scenes)


def unregister_legacy_bake_handlers() -> None:
    h_list = getattr(bpy.app.handlers, "load_post", None)
    if h_list is None:
        return
    while _on_load_freeze_legacy_bake_scenes in h_list:
        h_list.remove(_on_load_freeze_legacy_bake_scenes)


def _auto_margin(self, _context) -> None:
    margin_map = {
        "256": 2,
        "512": 4,
        "1024": 8,
        "2048": 16,
        "4096": 32,
        "8192": 64,
    }
    self.bake_margin = margin_map.get(self.map_size, 16)


def _on_dlss_setting_changed(self, context) -> None:
    id_data = getattr(self, "id_data", None)
    scene = id_data if isinstance(id_data, bpy.types.Scene) else getattr(context, "scene", None)
    if scene is None or scene.render.engine != "CYCLES":
        return
    cycles = scene.cycles
    if hasattr(cycles, "preview_denoising_upscale_quality"):
        try:
            cycles.preview_denoising_upscale_quality = self.dlss_upscale_quality
        except (TypeError, ValueError):
            pass
    if hasattr(cycles, "preview_denoising_start_sample"):
        cycles.preview_denoising_start_sample = self.dlss_start_sample
    if hasattr(cycles, "preview_samples"):
        cycles.preview_samples = self.dlss_preview_samples


_SUPPRESS_LIBRARY_AUTO_ADD = False


def _on_library_item_selected(self, context) -> None:
    if _SUPPRESS_LIBRARY_AUTO_ADD or not self.library_auto_add:
        return
    choice = self.library_active_item
    if not choice or choice == "__NONE__":
        return
    area = getattr(context, "area", None)
    space = getattr(context, "space_data", None)
    if area is None or area.type != "NODE_EDITOR" or space is None:
        return
    if getattr(space, "tree_type", "") != "ShaderNodeTree":
        return
    if getattr(context, "material", None) is None:
        return
    if hasattr(bpy.ops, "bp") and hasattr(bpy.ops.bp, "add_node"):
        bpy.ops.bp.add_node("INVOKE_DEFAULT", node_name=choice, from_library=True)


def revalidate_library_enums(props, context) -> None:
    """Revalidate dynamic library section & item enums without triggering auto-add."""
    if props is None:
        return
    cat_items = get_category_enum_items(props, context)
    if cat_items:
        valid_cats = {it[4] for it in cat_items}
        raw_cat = props.get("library_section")
        if raw_cat is not None and (not isinstance(raw_cat, int) or raw_cat not in valid_cats):
            try:
                props.library_section = cat_items[0][0]
            except (TypeError, ValueError, RuntimeError):
                pass
    _on_library_filter_changed(props, context)


def _on_library_filter_changed(self, context) -> None:
    global _SUPPRESS_LIBRARY_AUTO_ADD
    items = get_filtered_library_items(self, context)
    if not items:
        return
    valid_nums = {it[4] for it in items}
    raw_idx = self.get("library_active_item")
    if isinstance(raw_idx, int) and raw_idx in valid_nums:
        return
    _SUPPRESS_LIBRARY_AUTO_ADD = True
    try:
        self.library_active_item = items[0][0]
    except (TypeError, ValueError, RuntimeError):
        pass
    finally:
        _SUPPRESS_LIBRARY_AUTO_ADD = False


_SUPPRESS_PRESET_UPDATE = False


def _on_bake_engine_preset_changed(self, context) -> None:
    if _SUPPRESS_PRESET_UPDATE:
        return
    preset_id = getattr(self, "bake_engine_preset", "CUSTOM")
    if preset_id == "CUSTOM":
        return
    id_data = getattr(self, "id_data", None)
    if isinstance(id_data, bpy.types.Scene) and getattr(context, "scene", None) != id_data:
        with bpy.context.temp_override(scene=id_data):
            apply_game_engine_preset(bpy.context, preset_id)
    else:
        apply_game_engine_preset(context or bpy.context, preset_id)


def _on_user_mat_filter_changed(self, context) -> None:
    items = get_filtered_user_material_items(self, context)
    if not items:
        return
    valid_nums = {it[4] for it in items}
    raw_idx = self.get("user_mat_active_item")
    if isinstance(raw_idx, int) and raw_idx in valid_nums:
        return
    try:
        self.user_mat_active_item = items[0][0]
    except (TypeError, ValueError, RuntimeError):
        pass


def revalidate_user_asset_enums(props, context) -> None:
    """Keep user material & layer preset active enum indices valid after saves, deletes, or folder changes."""
    if props is None:
        return
    _on_user_mat_filter_changed(props, context)
    _on_user_layer_filter_changed(props, context)


_SYNCING_OBJ_ID_PROP = False
_SYNCING_OBJ_AO_PROP = False


def _on_object_id_map_changed(self, _context) -> None:
    global _SYNCING_OBJ_ID_PROP
    if _SYNCING_OBJ_ID_PROP:
        return
    _SYNCING_OBJ_ID_PROP = True
    try:
        from .core import id_masks

        obj = getattr(self, "id_data", None)
        changed = (obj,) if isinstance(obj, bpy.types.Object) else None
        id_masks.sync_id_map_bindings(force=False, changed_objs=changed)
    except Exception:
        pass
    finally:
        _SYNCING_OBJ_ID_PROP = False


def _on_object_short_ao_changed(self, _context) -> None:
    global _SYNCING_OBJ_AO_PROP
    if _SYNCING_OBJ_AO_PROP:
        return
    _SYNCING_OBJ_AO_PROP = True
    try:
        from .core import wear_dirt

        obj = getattr(self, "id_data", None)
        changed = (obj,) if isinstance(obj, bpy.types.Object) else None
        wear_dirt.sync_wear_dirt_bindings(force=False, changed_objs=changed)
    except Exception:
        pass
    finally:
        _SYNCING_OBJ_AO_PROP = False


class BPIDColorItem(bpy.types.PropertyGroup):
    """Selectable color swatch extracted from an ID Map image."""

    color: FloatVectorProperty(
        name="Color",
        subtype="COLOR",
        size=4,
        soft_min=0.0,
        soft_max=1.0,
        default=(1.0, 0.0, 0.0, 1.0),
    )
    selected: BoolProperty(name="Select", default=False)
    coverage: FloatProperty(name="Coverage", default=0.0, min=0.0, max=1.0)


class BPObjectProps(bpy.types.PropertyGroup):
    """Per-object overrides for shared materials (ID Map image & baked Short AO)."""

    id_map_image: PointerProperty(
        name="Object ID Map",
        type=bpy.types.Image,
        description="Per-object ID image override when sharing a material",
        update=_on_object_id_map_changed,
    )
    short_ao_image: PointerProperty(
        name="Short AO Map",
        type=bpy.types.Image,
        description="Per-object baked short-distance AO image for Wear & Proximity Dirt masks",
        update=_on_object_short_ao_changed,
    )


def _layer_preset_items(self, context):
    from .core.layer_presets import get_layer_preset_items

    return get_layer_preset_items(self, context)


def _on_user_layer_filter_changed(self, context):
    items = _layer_preset_items(self, context)
    if not items:
        return
    valid_nums = {item[4] for item in items}
    raw_idx = self.get("user_layer_active_item")
    if isinstance(raw_idx, int) and raw_idx in valid_nums:
        return
    try:
        self.user_layer_active_item = items[0][0]
    except (TypeError, ValueError, RuntimeError):
        pass


def _on_viewer_clip_check(self, context):
    from .core.node_viewer import refresh_clip_check

    refresh_clip_check(context, self.viewer_clip_check)


class BPSceneProps(bpy.types.PropertyGroup):
    viewer_clip_check: BoolProperty(
        name="Clip Check",
        description="Highlight clipped values in the active viewer",
        default=False,
        update=_on_viewer_clip_check,
    )
    user_asset_mode: EnumProperty(
        name="Saved Assets",
        items=(("MATERIALS", "Materials", "Browse saved materials"),
               ("LAYER_PRESETS", "Layer Presets", "Browse saved layer assets")),
        default="MATERIALS",
    )
    user_layer_search: StringProperty(
        name="Search", description="Filter saved layer presets by name", default="", options={"TEXTEDIT_UPDATE"},
        update=_on_user_layer_filter_changed,
    )
    user_layer_active_item: EnumProperty(name="Layer Preset", items=_layer_preset_items)

    bake_consolidate_slots: BoolProperty(
        name="Consolidate Material Slots", default=True,
        description="Switch all used slots to a single baked material with a reversible snapshot",
    )
    bake_gltf_export_ready: BoolProperty(
        name="Exporter-Clean Node Graph", default=True,
        description="Use texture connections recognized by Blender's glTF and FBX exporters",
    )
    bake_bevel_normal: BoolProperty(name="Bake Round Edges (Bevel)", default=False)
    bake_bevel_radius: FloatProperty(name="Bevel Radius", default=0.015, min=0.0005, soft_max=0.5, subtype="DISTANCE")
    bake_bevel_samples: IntProperty(name="Bevel Samples", default=8, min=2, max=32)
    bake_per_object_auto_res: BoolProperty(name="Per-Object Auto Size by Texel Density", default=False)
    bake_target_texel_density: EnumProperty(
        name="Target Texel Density",
        items=tuple((size, f"{size} px/m", "") for size in ("256", "512", "1024", "2048", "4096")),
        default="1024",
    )

    bake_eval_live_caches: BoolProperty(
        name="Evaluate Live Nodes on Final Bake",
        default=True,
        description="Evaluate original procedural inputs during Fast PBR Bake",
    )

    # --- Preview & DLSS ---
    dlss_upscale_quality: EnumProperty(
        name="DLSS Upscale",
        description="Cycles 5.3 viewport DLSS super-resolution quality",
        items=DLSS_QUALITY_ITEMS,
        get=lambda self: _get_pref_enum(
            self, "_bp_set_dlss_upscale_quality", "dlss_upscale_quality", "dlss_default_quality", _DLSS_QUALITY_INDEX, "BALANCED"
        ),
        set=lambda self, v: self.__setitem__("_bp_set_dlss_upscale_quality", int(v)),
        update=_on_dlss_setting_changed,
    )
    dlss_start_sample: IntProperty(
        name="Start Sample",
        description="Sample index at which Cycles preview denoising engages",
        default=1,
        min=0,
        max=16,
        update=_on_dlss_setting_changed,
    )
    dlss_preview_samples: IntProperty(
        name="Preview Samples",
        description="Target viewport samples when switching to Cycles DLSS preview",
        min=1,
        max=512,
        get=lambda self: _get_pref_int(self, "_bp_set_dlss_preview_samples", "dlss_preview_samples", "dlss_preview_samples", 32),
        set=lambda self, v: self.__setitem__("_bp_set_dlss_preview_samples", max(1, min(512, int(v)))),
        update=_on_dlss_setting_changed,
    )

    # --- Searchable Library ---
    library_search: StringProperty(
        name="Search",
        description="Filter node library by keyword",
        default="",
        options={"TEXTEDIT_UPDATE"},
        update=_on_library_filter_changed,
    )
    library_favorites_only: BoolProperty(
        name="Favorites Only",
        description="Show only starred favorite library nodes",
        default=False,
        update=_on_library_filter_changed,
    )
    library_section: EnumProperty(
        name="Category",
        items=get_category_enum_items,
        update=_on_library_filter_changed,
    )
    library_active_item: EnumProperty(
        name="Library Node",
        items=get_filtered_library_items,
        update=_on_library_item_selected,
    )
    library_auto_add: BoolProperty(
        name="Add on Click",
        description="Insert node automatically when picking a thumbnail",
        default=True,
    )
    scale_scale: FloatProperty(
        name="Scale",
        description="Multiply default Scale input on newly inserted procedural nodes",
        default=1.0,
        min=0.01,
        soft_max=10.0,
        step=5,
        precision=2,
    )

    # --- Geometry Masks (Curvature & Streaks) ---
    curvature_contrast: FloatProperty(
        name="Contrast",
        description="Sensitivity multiplier for baked EEVEE edge/cavity curvature",
        default=2.0,
        min=0.1,
        max=20.0,
    )
    curvature_smooth_iters: IntProperty(
        name="Smooth Passes",
        description="Neighbor averaging iterations for softer edge/cavity transitions",
        default=1,
        min=0,
        max=8,
    )
    auto_mid: BoolProperty(
        name="Auto Mid",
        description="Normalize island vertical gradient from top half of each island",
        default=False,
    )
    max_ray_distance: FloatProperty(
        name="Max Ray Distance",
        description="Occlusion raycast distance above each vertex for Streaks",
        default=2.0,
        min=0.01,
        soft_max=50.0,
    )
    angle_threshold: FloatProperty(
        name="Angle",
        description="Face angle threshold for grouping Streaks islands",
        default=math.radians(40.0),
        min=0.0,
        max=math.radians(180.0),
        step=100,
        precision=2,
        subtype="ANGLE",
    )
    nb_samples: IntProperty(
        name="Samples",
        description="Sample count applied to Ambient Occlusion / Bevel nodes",
        min=1,
        max=128,
        get=lambda self: _get_pref_int(self, "_bp_set_nb_samples", "nb_samples", "nb_samples", 8),
        set=lambda self, v: self.__setitem__("_bp_set_nb_samples", max(1, min(128, int(v)))),
    )

    # --- Decal Defaults ---
    decal_default_facing: EnumProperty(
        name="Facing Mode",
        description="Default surface facing filter for newly created decals",
        items=(
            ("FRONT", "Front Only", "Project only onto faces pointing toward the projector (+Z)"),
            ("BOTH", "Both Sides", "Project onto both front and back faces within depth bounds"),
            ("BACK", "Back Only", "Project only onto faces pointing away from the projector"),
        ),
        default="FRONT",
    )
    decal_default_angle_limit: FloatProperty(
        name="Angle Limit",
        description="Maximum surface angle relative to projector direction before culling",
        default=math.radians(80.0),
        min=0.0,
        max=math.radians(90.0),
        subtype="ANGLE",
    )
    decal_default_depth: FloatProperty(
        name="Projection Depth",
        description="Half-depth of the bounded decal projection box along local Z",
        default=0.5,
        min=0.001,
        soft_max=5.0,
    )
    decal_auto_snap: BoolProperty(
        name="Face Snap Setup",
        description="Automatically configure 3D Viewport face snapping when placing a decal",
        default=True,
    )

    # --- Paint Masks ---
    udim_paint_baking: BoolProperty(name="Use UDIM", default=False)
    udim_paint_size: EnumProperty(name="Resolution", items=RESOLUTION_ITEMS, default="2048")
    udim_paint_count: IntProperty(name="Tiles Count", default=1, min=1, max=32)

    # --- Fast PBR Baker ---
    map_size: EnumProperty(
        name="Base Size",
        items=RESOLUTION_ITEMS,
        get=_get_map_size_idx,
        set=_set_map_size,
        update=_auto_margin,
    )
    bake_margin: IntProperty(
        name="Margin",
        min=0,
        max=256,
        get=_get_bake_margin,
        set=_set_bake_margin,
    )
    bake_half_res_grayscale: BoolProperty(
        name="Half-Res Grayscale",
        description="Bake Roughness/Metallic/AO/Alpha/Height at half resolution of Color/Normal to save time & disk space",
        get=lambda self: _get_preset_bool(
            self, "_bp_set_bake_half_res_grayscale", "bake_half_res_grayscale", "half_res_gray", True
        ),
        set=lambda self, v: _set_bake_bool(self, "_bp_set_bake_half_res_grayscale", v),
    )
    bake_samples_data: IntProperty(
        name="Data/Normal Samples",
        description="Cycles bake samples for Color, Normal, Roughness, Metallic, Alpha (1-4 is crisp & fast)",
        default=2,
        min=1,
        max=64,
        update=_on_aux_bake_prop_changed,
    )
    bake_samples_ao: IntProperty(
        name="AO Samples",
        description="Cycles bake samples for Ambient Occlusion map",
        default=16,
        min=1,
        max=256,
        update=_on_aux_bake_prop_changed,
    )
    bake_denoise_ao: BoolProperty(
        name="Denoise AO",
        description="Denoise baked AO map",
        default=True,
        update=_on_aux_bake_prop_changed,
    )

    bake_image_format: EnumProperty(
        name="Format",
        items=BAKE_FORMAT_ITEMS,
        get=_get_bake_format,
        set=lambda self, v: _set_bake_enum(self, "_bp_set_bake_image_format", v),
    )
    bake_png_compression: IntProperty(
        name="PNG Compression",
        description="PNG zlib compression level (90 reduces file size significantly)",
        default=90,
        min=0,
        max=100,
        subtype="PERCENTAGE",
        update=_on_aux_bake_prop_changed,
    )
    bake_webp_quality: IntProperty(
        name="Quality",
        description="WebP/JPEG compression quality (100 = lossless for WebP)",
        default=95,
        min=10,
        max=100,
        subtype="PERCENTAGE",
        update=_on_aux_bake_prop_changed,
    )
    bake_exr_codec: EnumProperty(
        name="EXR Codec",
        items=(
            ("DWAA", "DWAA", "Lossy high-compression DWAA"),
            ("PIZ", "PIZ", "Lossless wavelet compression"),
            ("ZIP", "ZIP", "Lossless deflate compression"),
        ),
        default="DWAA",
        update=_on_aux_bake_prop_changed,
    )
    bake_normal_16bit: BoolProperty(
        name="16-bit Normal/Height",
        description="Save 16-bit PNG/EXR for Normal & Height maps (prevents banding, larger file size)",
        default=False,
        update=_on_aux_bake_prop_changed,
    )
    bake_output_dir: StringProperty(
        name="Output Folder",
        description="Destination folder for baked maps (// resolves relative to .blend file)",
        subtype="DIR_PATH",
        get=lambda self: _get_pref_str(self, "_bp_set_bake_output_dir", "bake_output_dir", "default_bake_output_dir", "//Textures"),
        set=lambda self, v: self.__setitem__("_bp_set_bake_output_dir", str(v)),
    )
    bake_name_template: StringProperty(
        name="Filename Pattern",
        description="Output naming tokens: {obj}, {mat}, {map}, {res}",
        default="{obj}_{map}",
        update=_on_aux_bake_prop_changed,
    )
    bake_custom_colorspace: BoolProperty(
        name="Keep Scene View Transform",
        description="Use active scene color management for Color maps instead of forcing Standard",
        default=False,
        update=_on_aux_bake_prop_changed,
    )

    bake_make_color: BoolProperty(
        name="Color",
        get=lambda self: _get_preset_bool(self, "_bp_set_bake_make_color", "bake_make_color", None, True),
        set=lambda self, v: _set_bake_bool(self, "_bp_set_bake_make_color", v),
    )
    bake_make_metallic: BoolProperty(
        name="Metallic",
        get=lambda self: _get_preset_bool(self, "_bp_set_bake_make_metallic", "bake_make_metallic", "loose_metal", True),
        set=lambda self, v: _set_bake_bool(self, "_bp_set_bake_make_metallic", v),
    )
    bake_make_roughness: BoolProperty(
        name="Roughness",
        get=lambda self: _get_preset_bool(self, "_bp_set_bake_make_roughness", "bake_make_roughness", "loose_rough", True),
        set=lambda self, v: _set_bake_bool(self, "_bp_set_bake_make_roughness", v),
    )
    bake_make_normal: BoolProperty(
        name="Normal (OpenGL)",
        get=lambda self: _get_preset_bool(self, "_bp_set_bake_make_normal", "bake_make_normal", "normal_gl", True),
        set=lambda self, v: _set_bake_bool(self, "_bp_set_bake_make_normal", v),
    )
    bake_normal_directx: BoolProperty(
        name="DirectX (-Y)",
        get=lambda self: _get_preset_bool(self, "_bp_set_bake_normal_directx", "bake_normal_directx", "normal_dx", False),
        set=lambda self, v: _set_bake_bool(self, "_bp_set_bake_normal_directx", v),
    )
    bake_make_emission: BoolProperty(
        name="Emission",
        get=lambda self: _get_preset_bool(self, "_bp_set_bake_make_emission", "bake_make_emission", None, False),
        set=lambda self, v: _set_bake_bool(self, "_bp_set_bake_make_emission", v),
    )
    bake_make_ao: BoolProperty(
        name="AO",
        get=lambda self: _get_preset_bool(self, "_bp_set_bake_make_ao", "bake_make_ao", "loose_ao", False),
        set=lambda self, v: _set_bake_bool(self, "_bp_set_bake_make_ao", v),
    )
    bake_make_alpha: BoolProperty(
        name="Alpha",
        get=lambda self: _get_preset_bool(self, "_bp_set_bake_make_alpha", "bake_make_alpha", None, False),
        set=lambda self, v: _set_bake_bool(self, "_bp_set_bake_make_alpha", v),
    )
    bake_make_height: BoolProperty(
        name="Height",
        get=lambda self: _get_preset_bool(self, "_bp_set_bake_make_height", "bake_make_height", None, False),
        set=lambda self, v: _set_bake_bool(self, "_bp_set_bake_make_height", v),
    )

    bake_use_gpu: BoolProperty(
        name="Auto GPU (OptiX/CUDA)",
        description="Automatically bake on enabled Cycles GPU devices",
        default=True,
        update=_on_aux_bake_prop_changed,
    )
    bake_normal_isolate: BoolProperty(
        name="Isolate Normal Shader",
        description="Evaluate only the Normal chain when baking Normal maps for dramatic speedup",
        default=True,
        update=_on_aux_bake_prop_changed,
    )
    bake_precache_ao_bevel: BoolProperty(
        name="1-Pass AO/Bevel Pre-Cache",
        description="Bake shared AO/Bevel procedural masks once instead of re-evaluating per map",
        default=True,
        update=_on_aux_bake_prop_changed,
    )
    bake_zero_bounces: BoolProperty(
        name="Zero Light Bounces",
        description="Disable indirect light bounces and enable persistent BVH data during EMIT/NORMAL bakes",
        default=True,
        update=_on_aux_bake_prop_changed,
    )

    bake_auto_set: BoolProperty(
        name="Auto-Assign Baked Material",
        description="Create a baked PBR material and switch active slot after baking",
        default=False,
        update=_on_aux_bake_prop_changed,
    )
    bake_in_image: PointerProperty(
        type=bpy.types.Image,
        name="Reuse Image",
        description="Optional existing image prefix to bake into",
        update=_on_aux_bake_prop_changed,
    )

    bake_make_selected_to_active: BoolProperty(
        name="High Poly to Low Poly",
        description="Bake selected high-poly objects onto the active low-poly object",
        default=False,
        update=_on_aux_bake_prop_changed,
    )
    bake_make_selected_to_active_extrusion: FloatProperty(
        name="Extrusion",
        default=0.01,
        min=0.0,
        soft_max=1.0,
        update=_on_aux_bake_prop_changed,
    )
    bake_ray_distance: FloatProperty(
        name="Max Ray Distance",
        default=0.0,
        min=0.0,
        soft_max=10.0,
        update=_on_aux_bake_prop_changed,
    )
    bake_use_cage: BoolProperty(name="Use Cage", default=False, update=_on_aux_bake_prop_changed)
    bake_cage_object: PointerProperty(type=bpy.types.Object, name="Cage Object", update=_on_aux_bake_prop_changed)

    bake_combine_channels: BoolProperty(
        name="Pack RGBA (ORM / MaskMap)",
        description="Combine baked grayscale maps into RGBA channels instantaneously via NumPy",
        get=lambda self: _get_preset_bool(self, "_bp_set_bake_combine_channels", "bake_combine_channels", "combine", False),
        set=lambda self, v: _set_bake_bool(self, "_bp_set_bake_combine_channels", v),
    )
    bake_red_channel: EnumProperty(
        name="R",
        items=CHANNEL_PACK_ITEMS,
        get=lambda self: _get_preset_channel(self, "_bp_set_bake_red_channel", "bake_red_channel", 0, "ao"),
        set=lambda self, v: _set_bake_enum(self, "_bp_set_bake_red_channel", v),
    )
    bake_green_channel: EnumProperty(
        name="G",
        items=CHANNEL_PACK_ITEMS,
        get=lambda self: _get_preset_channel(self, "_bp_set_bake_green_channel", "bake_green_channel", 1, "roughness"),
        set=lambda self, v: _set_bake_enum(self, "_bp_set_bake_green_channel", v),
    )
    bake_blue_channel: EnumProperty(
        name="B",
        items=CHANNEL_PACK_ITEMS,
        get=lambda self: _get_preset_channel(self, "_bp_set_bake_blue_channel", "bake_blue_channel", 2, "metallic"),
        set=lambda self, v: _set_bake_enum(self, "_bp_set_bake_blue_channel", v),
    )
    bake_alpha_channel: EnumProperty(
        name="A",
        items=CHANNEL_PACK_ITEMS,
        get=lambda self: _get_preset_channel(self, "_bp_set_bake_alpha_channel", "bake_alpha_channel", 3, "none"),
        set=lambda self, v: _set_bake_enum(self, "_bp_set_bake_alpha_channel", v),
    )

    bake_engine_preset: EnumProperty(
        name="Engine Preset",
        description="Target game engine or workflow preset for automatic PBR texture setup",
        items=GAME_ENGINE_PRESET_ITEMS,
        get=_get_bake_engine_preset_idx,
        set=lambda self, v: _set_bake_enum(self, "_bp_set_bake_engine_preset", v),
        update=_on_bake_engine_preset_changed,
    )
    bake_auto_detect_alpha: BoolProperty(
        name="Auto-Detect Alpha / Emission",
        description="Automatically inspect shader nodes for Alpha and Emission when applying presets or baking",
        default=True,
        update=_on_aux_bake_prop_changed,
    )
    bake_pack_alpha_in_color: BoolProperty(
        name="Embed Alpha in Color (RGBA)",
        description="Pack baked Alpha directly into Color's 4th RGBA channel instead of a separate Alpha image",
        get=lambda self: _get_preset_bool(
            self, "_bp_set_bake_pack_alpha_in_color", "bake_pack_alpha_in_color", None, False
        ),
        set=lambda self, v: _set_bake_bool(self, "_bp_set_bake_pack_alpha_in_color", v),
    )

    # --- User Saved Material Library ---
    user_mat_search: StringProperty(
        name="Search",
        description="Filter saved user materials by name, category, or tags",
        default="",
        options={"TEXTEDIT_UPDATE"},
        update=_on_user_mat_filter_changed,
    )
    user_mat_category: EnumProperty(
        name="Category",
        items=get_user_material_category_items,
        update=_on_user_mat_filter_changed,
    )
    user_mat_active_item: EnumProperty(
        name="Saved Material",
        items=get_filtered_user_material_items,
    )

    udim_baking: BoolProperty(name="Use UDIM", default=False, update=_on_aux_bake_prop_changed)
    udim_count: IntProperty(name="Tiles Count", default=1, min=1, max=32, update=_on_aux_bake_prop_changed)

    # --- ID Map Color Mask ---
    id_mask_source_image: PointerProperty(
        name="Default ID Image",
        type=bpy.types.Image,
        description="Default ID image used when creating a new BP ID Mask",
    )

    # --- Wear & Proximity Dirt (Short-Distance AO) ---
    short_ao_distance: FloatProperty(
        name="AO Distance",
        description="Short-range ray distance for proximity dirt AO baking",
        default=0.25,
        min=0.005,
        soft_max=5.0,
        subtype="DISTANCE",
    )
    short_ao_size: EnumProperty(
        name="AO Size",
        items=RESOLUTION_ITEMS,
        default="1024",
    )
    short_ao_samples: IntProperty(
        name="AO Samples",
        description="Cycles bake sample count for short-distance proximity AO",
        default=16,
        min=1,
        max=128,
    )
    short_ao_only_local: BoolProperty(
        name="Self Only",
        description="Disable to capture contact dirt from nearby objects",
        default=False,
    )

    # Progress & status state
    is_baking: BoolProperty(default=False)
    baking_error: StringProperty(default="")
    bake_progress: FloatProperty(default=0.0, min=0.0, max=1.0, subtype="FACTOR")
    bake_message: StringProperty(default="")
    bake_loading: BoolProperty(default=False)
