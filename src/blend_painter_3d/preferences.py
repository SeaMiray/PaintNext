"""AddonPreferences and keymap registry for 3D Blend Painter."""

from __future__ import annotations

import bpy
import rna_keymap_ui
from bpy.props import BoolProperty, EnumProperty, FloatVectorProperty, IntProperty, StringProperty

from .constants import LIBRARY_CATEGORIES, MASKS_LIST, RESOLUTION_ITEMS
from .core.bake_presets import GAME_ENGINE_PRESET_ITEMS
from .core.context_utils import ADDON_PACKAGE
from .core.previews import icon_kw
from .core.user_materials import invalidate_user_material_cache


def _revalidate_all_scene_library_enums(context) -> None:
    from .properties import revalidate_library_enums

    for scn in bpy.data.scenes:
        props = getattr(scn, "bp_props", None)
        if props is not None:
            revalidate_library_enums(props, context)


def _on_user_mat_dir_changed(_self, context) -> None:
    from .core.layer_presets import invalidate_layer_preset_cache
    from .properties import revalidate_user_asset_enums

    invalidate_user_material_cache()
    invalidate_layer_preset_cache()
    _revalidate_all_scene_library_enums(context)
    for scn in bpy.data.scenes:
        revalidate_user_asset_enums(getattr(scn, "bp_props", None), context)


def _on_node_library_dir_changed(_self, context) -> None:
    from .core.previews import invalidate_library_cache

    invalidate_library_cache()
    _revalidate_all_scene_library_enums(context)


def _on_category_visibility_changed(_self, context) -> None:
    _revalidate_all_scene_library_enums(context)


class AddonKeymaps:
    """Manages keymaps registered by 3D Blend Painter cleanly."""

    _registered: list[tuple[bpy.types.KeyMap, bpy.types.KeyMapItem]] = []
    _definitions: dict[str, tuple] = {}

    @classmethod
    def define(
        cls,
        label: str,
        idname: str,
        prop_name: str | None = None,
        km_name: str = "Node Generic",
        space_type: str = "NODE_EDITOR",
        region_type: str = "WINDOW",
        event_type: str = "F",
        event_value: str = "PRESS",
        ctrl: bool = False,
        shift: bool = False,
        alt: bool = False,
    ) -> None:
        cls._definitions[label] = (
            idname,
            prop_name,
            km_name,
            space_type,
            region_type,
            event_type,
            event_value,
            ctrl,
            shift,
            alt,
        )

    @classmethod
    def register_keymaps(cls) -> None:
        cls.unregister_keymaps()
        wm = bpy.context.window_manager
        kc = wm.keyconfigs.addon
        if kc is None:
            return

        for _label, spec in cls._definitions.items():
            idname, prop_name, km_name, space_type, region_type, ev_type, ev_val, ctrl, shift, alt = spec
            km = kc.keymaps.get(km_name)
            if km is None:
                km = kc.keymaps.new(name=km_name, space_type=space_type, region_type=region_type)
            kmi = km.keymap_items.new(
                idname,
                type=ev_type,
                value=ev_val,
                ctrl=ctrl,
                shift=shift,
                alt=alt,
            )
            if prop_name and hasattr(kmi.properties, "name"):
                kmi.properties.name = prop_name
            kmi.active = True
            cls._registered.append((km, kmi))

    @classmethod
    def unregister_keymaps(cls, *, clear_definitions: bool = False) -> None:
        for km, kmi in cls._registered:
            try:
                km.keymap_items.remove(kmi)
            except (ReferenceError, RuntimeError, ValueError):
                pass
        cls._registered.clear()
        if clear_definitions:
            cls._definitions.clear()

    @classmethod
    def draw_keymap_items(cls, context: bpy.types.Context, layout: bpy.types.UILayout) -> None:
        wm = context.window_manager
        kc = wm.keyconfigs.user
        if kc is None:
            return
        box = layout.box()
        box.label(text="Shortcuts", icon="KEYINGSET")
        for label, spec in cls._definitions.items():
            idname, prop_name, km_name = spec[:3]
            km = kc.keymaps.get(km_name)
            if km is None:
                box.label(text=f"{label}: Keymap '{km_name}' not active in headless mode")
                continue
            found = None
            for item in km.keymap_items:
                if item.idname != idname:
                    continue
                if prop_name:
                    if getattr(item.properties, "name", None) == prop_name:
                        found = item
                        break
                else:
                    found = item
                    break
            col = box.column()
            if found is not None:
                col.context_pointer_set("keymap", km)
                rna_keymap_ui.draw_kmi([], kc, km, found, col, 0)
            else:
                row = col.row()
                row.label(text=f"Missing shortcut: {label}")


class BPAddonPreferences(bpy.types.AddonPreferences):
    bl_idname = ADDON_PACKAGE

    prefs_tab: EnumProperty(
        name="Section",
        items=(
            ("GENERAL", "General & Keymaps", "Node appearance, favorite masks, and shortcuts", "PREFERENCES", 0),
            ("CATEGORIES", "Library Categories", "Choose which asset categories appear in the library", "ASSET_MANAGER", 1),
            ("PREVIEW", "Preview & DLSS", "Defaults for EEVEE / Cycles DLSS preview switching", "SHADING_RENDERED", 2),
            ("BAKE", "Bake Defaults", "Default format and resolution settings", "RENDER_STILL", 3),
        ),
        default="GENERAL",
    )

    # --- Node styling & masks ---
    use_custom_node_color: BoolProperty(
        name="Custom Layer Node Colors",
        description="Apply custom accent colors to BP Layer and Mix Layers nodes",
        default=True,
    )
    color_layer: FloatVectorProperty(
        name="Layer Node Color",
        subtype="COLOR",
        min=0.0,
        max=1.0,
        default=(0.08, 0.30, 0.42),
    )
    color_mixlayers: FloatVectorProperty(
        name="Mix / Mixer Node Color",
        subtype="COLOR",
        min=0.0,
        max=1.0,
        default=(0.10, 0.22, 0.42),
    )
    nb_samples: IntProperty(
        name="Default AO/Bevel Samples",
        description="Default sample count for newly updated AO/Bevel procedural nodes",
        default=8,
        min=1,
        max=128,
    )
    use_favorites: BoolProperty(
        name="Show Favorite Masks in Pie Menu",
        description="Display quick-access favorite mask buttons inside the Pie Menu",
        default=True,
    )
    favorite_one: EnumProperty(
        name="Slot 1",
        description="First quick-access mask slot in the Pie Menu",
        items=MASKS_LIST,
        default="CURVATURE",
    )
    favorite_two: EnumProperty(
        name="Slot 2",
        description="Second quick-access mask slot in the Pie Menu",
        items=MASKS_LIST,
        default="EDGES",
    )
    favorite_three: EnumProperty(
        name="Slot 3",
        description="Third quick-access mask slot in the Pie Menu",
        items=MASKS_LIST,
        default="CAVITY",
    )
    favorite_four: EnumProperty(
        name="Slot 4",
        description="Fourth quick-access mask slot in the Pie Menu",
        items=MASKS_LIST,
        default="STREAKS",
    )

    # Persistent starred library nodes (semicolon-separated)
    favorites_csv: StringProperty(
        name="Pinned Library Nodes",
        default="",
    )

    recent_nodes_csv: StringProperty(default="", options={"HIDDEN"})

    user_materials_dir: StringProperty(
        name="User Materials Folder",
        description="Custom folder for saved user materials (leave blank for Blender extension user folder)",
        default="",
        subtype="DIR_PATH",
        update=_on_user_mat_dir_changed,
    )
    node_library_dir: StringProperty(
        name="External Node Library Folder",
        description="Optional folder or .blend file containing external shader node-group libraries",
        default="",
        subtype="DIR_PATH",
        update=_on_node_library_dir_changed,
    )

    # --- Category visibility toggles (Space/Environment/City/Screen hidden by default) ---
    cat_grunges: BoolProperty(name="Grunges", default=True, update=_on_category_visibility_changed)
    cat_imperfections: BoolProperty(name="Imperfections", default=True, update=_on_category_visibility_changed)
    cat_normals: BoolProperty(name="Normals", default=True, update=_on_category_visibility_changed)
    cat_metal: BoolProperty(name="Metal", default=True, update=_on_category_visibility_changed)
    cat_fabric: BoolProperty(name="Fabric", default=True, update=_on_category_visibility_changed)
    cat_wood: BoolProperty(name="Wood", default=True, update=_on_category_visibility_changed)
    cat_patterns: BoolProperty(name="Patterns", default=True, update=_on_category_visibility_changed)
    cat_manmade: BoolProperty(name="Man Made", default=True, update=_on_category_visibility_changed)
    cat_liquid: BoolProperty(name="Liquid", default=True, update=_on_category_visibility_changed)
    cat_decals: BoolProperty(name="Decals", default=True, update=_on_category_visibility_changed)
    cat_shaders: BoolProperty(name="Shaders", default=True, update=_on_category_visibility_changed)
    cat_environment: BoolProperty(name="Environment", default=False, update=_on_category_visibility_changed)
    cat_space: BoolProperty(name="Space", default=False, update=_on_category_visibility_changed)
    cat_city: BoolProperty(name="City", default=False, update=_on_category_visibility_changed)
    cat_screen: BoolProperty(name="Screen", default=False, update=_on_category_visibility_changed)

    # --- Preview & DLSS defaults ---
    dlss_default_quality: EnumProperty(
        name="Default DLSS Quality",
        description="Default Cycles viewport DLSS upscaling quality preset for new scenes",
        items=(
            ("NONE", "Native", "No upscaling"),
            ("QUALITY", "Quality", "High quality"),
            ("BALANCED", "Balanced", "Balanced"),
            ("PERFORMANCE", "Performance", "Fast"),
            ("ULTRA_PERFORMANCE", "Ultra Performance", "Fastest"),
        ),
        default="BALANCED",
    )
    dlss_preview_samples: IntProperty(
        name="Default Cycles Preview Samples",
        description="Default interactive viewport preview sample budget when switching to Cycles DLSS",
        default=32,
        min=1,
        max=512,
    )

    # --- Bake defaults ---
    default_bake_preset: EnumProperty(
        name="Default Engine Preset",
        description="Default game engine export preset applied to newly created scenes",
        items=GAME_ENGINE_PRESET_ITEMS,
        default="CUSTOM",
    )
    default_map_size: EnumProperty(
        name="Default Resolution",
        description="Default texture resolution for Fast PBR baking in newly created scenes",
        items=RESOLUTION_ITEMS,
        default="2048",
    )
    default_bake_output_dir: StringProperty(
        name="Default Texture Folder",
        description="Default output directory for baked PBR texture maps",
        default="//Textures",
        subtype="DIR_PATH",
    )
    default_bake_format: EnumProperty(
        name="Default Bake Format",
        description="Default image file format for baked PBR texture maps",
        items=(
            ("PNG", "PNG", "Lossless PNG"),
            ("WEBP", "WebP", "Compact WebP"),
            ("OPEN_EXR", "OpenEXR", "16-bit OpenEXR"),
            ("JPEG", "JPEG", "JPEG"),
        ),
        default="PNG",
    )

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        header = layout.row(align=True)
        header.label(text="3D Blend Painter", **icon_kw("bp_logo", "SHADING_TEXTURE"))

        row = layout.row(align=True)
        row.prop(self, "prefs_tab", expand=True)

        if self.prefs_tab == "GENERAL":
            AddonKeymaps.draw_keymap_items(context, layout)

            box = layout.box()
            box.label(text="Node Appearance", icon="NODE")
            box.prop(self, "use_custom_node_color")
            if self.use_custom_node_color:
                col_row = box.row(align=True)
                col_row.prop(self, "color_layer")
                col_row.prop(self, "color_mixlayers")
            box.prop(self, "nb_samples")

            mbox = layout.box()
            mbox.label(text="Pie Menu Favorite Masks", icon="SOLO_ON")
            mbox.prop(self, "use_favorites")
            if self.use_favorites:
                grid = mbox.grid_flow(columns=2, even_columns=True, align=True)
                grid.prop(self, "favorite_one")
                grid.prop(self, "favorite_two")
                grid.prop(self, "favorite_three")
                grid.prop(self, "favorite_four")

            ubox = layout.box()
            ubox.label(text="Saved User Materials", icon="ASSET_MANAGER")
            urow = ubox.row(align=True)
            urow.prop(self, "user_materials_dir", text="Folder")
            urow.operator("bp.open_user_materials_folder", text="", icon="FILE_FOLDER")
            ubox.operator("bp.register_asset_library", text="Sync to Asset Browser", icon="ASSET_MANAGER")

        elif self.prefs_tab == "CATEGORIES":
            ext_box = layout.box()
            ext_box.label(text="External Node Library (Optional)", icon="FILE_FOLDER")
            erow = ext_box.row(align=True)
            erow.prop(self, "node_library_dir", text="Folder")
            erow.operator("bp.refresh_node_library", text="", icon="FILE_REFRESH")

            box = layout.box()
            box.label(text="Visible Library Categories", icon="FILTER")
            box.label(text="Hidden categories stay installed and can still be found via search.", icon="INFO")
            grid = box.grid_flow(columns=3, even_columns=True, align=True)
            for cat_id, label, icon_name, _default in LIBRARY_CATEGORIES:
                grid.prop(self, f"cat_{cat_id}", text=label, icon=icon_name, toggle=True)

        elif self.prefs_tab == "PREVIEW":
            box = layout.box()
            box.label(text="Cycles Viewport DLSS (Blender 5.3+)", icon="SHADING_RENDERED")
            box.prop(self, "dlss_default_quality")
            box.prop(self, "dlss_preview_samples")

        elif self.prefs_tab == "BAKE":
            box = layout.box()
            box.label(text="Default Bake Preferences", icon="RENDER_STILL")
            box.prop(self, "default_bake_preset")
            box.prop(self, "default_map_size")
            box.prop(self, "default_bake_output_dir")
            box.prop(self, "default_bake_format")
