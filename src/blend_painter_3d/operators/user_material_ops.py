"""User material library save, apply/append, delete, and folder operators."""

from __future__ import annotations

import os
import bpy
from bpy.props import BoolProperty, EnumProperty, StringProperty
from bpy.types import Operator

from ..core.bake_presets import analyze_material_export_features
from ..core.context_utils import get_active_material, get_scene_props
from ..core.user_materials import (
    USER_MATERIAL_CATEGORY_ITEMS,
    delete_user_material,
    get_filtered_user_material_items,
    get_user_material_entry,
    get_user_materials_dir,
    invalidate_user_material_cache,
    load_user_material,
    save_user_material,
    scan_user_materials,
)


class BP_OT_SaveUserMaterial(Operator):
    """Save the active material (with textures and preview thumbnail) to your personal library"""

    bl_idname = "bp.save_user_material"
    bl_label = "Save Active Material"
    bl_options = {"REGISTER"}

    mat_name: StringProperty(
        name="Name",
        description="Display name in your saved material library",
        default="",
        options={"SKIP_SAVE"},
    )
    category: EnumProperty(
        name="Category",
        items=USER_MATERIAL_CATEGORY_ITEMS,
        default="GENERAL",
        options={"SKIP_SAVE"},
    )
    tags: StringProperty(
        name="Tags",
        description="Optional comma-separated search tags",
        default="",
        options={"SKIP_SAVE"},
    )
    pack_textures: BoolProperty(
        name="Pack Textures",
        description="Embed external/generated textures inside the saved material file",
        default=True,
        options={"SKIP_SAVE"},
    )
    overwrite: BoolProperty(
        name="Overwrite Same Name",
        description="Replace an existing saved material with the same name",
        default=True,
        options={"SKIP_SAVE"},
    )

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return get_active_material(context) is not None

    def invoke(self, context: bpy.types.Context, _event: bpy.types.Event) -> set[str]:
        mat = get_active_material(context)
        if mat is None:
            return {"CANCELLED"}
        if not self.mat_name:
            self.mat_name = mat.name

        existing = None
        existing_id = str(mat.get("bp_user_material_id", "")).strip()
        if existing_id:
            existing = get_user_material_entry(existing_id, context)
        if existing is None:
            target_low = (self.mat_name.strip() or mat.name).lower()
            existing = next(
                (e for e in scan_user_materials(context) if e.name.lower() == target_low),
                None,
            )

        if existing is not None:
            if not self.properties.is_property_set("category"):
                try:
                    self.category = existing.category
                except TypeError:
                    pass
            if not self.properties.is_property_set("tags") and existing.tags:
                self.tags = ", ".join(existing.tags)
        elif not self.properties.is_property_set("category") and analyze_material_export_features(mat).has_alpha:
            self.category = "GLASS_ALPHA"

        wm = getattr(context, "window_manager", None)
        if bpy.app.background or wm is None:
            return self.execute(context)
        return wm.invoke_props_dialog(self, width=340)

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        layout.prop(self, "mat_name")
        layout.prop(self, "category")
        layout.prop(self, "tags")
        row = layout.row(align=True)
        row.prop(self, "pack_textures")
        row.prop(self, "overwrite")

        mat = get_active_material(context)
        target_low = (self.mat_name.strip() or (mat.name if mat is not None else "")).lower()
        if target_low and any(e.name.lower() == target_low for e in scan_user_materials(context)):
            info = (
                "Will overwrite existing saved material"
                if self.overwrite
                else "Name exists: will save as a new copy"
            )
            layout.label(text=info, icon="INFO")

    def execute(self, context: bpy.types.Context) -> set[str]:
        mat = get_active_material(context)
        if mat is None:
            self.report({"WARNING"}, "No active material to save")
            return {"CANCELLED"}
        target_name = self.mat_name.strip() or mat.name
        try:
            entry = save_user_material(
                mat,
                name=target_name,
                category=self.category,
                tags=self.tags,
                pack_textures=self.pack_textures,
                overwrite=self.overwrite,
                render_thumbnail=True,
                context=context,
            )
        except (OSError, ValueError, RuntimeError, TypeError) as exc:
            self.report({"ERROR"}, f"Failed to save material: {exc}")
            return {"CANCELLED"}

        props = get_scene_props(context)
        if props is not None:
            if props.user_mat_search:
                props.user_mat_search = ""
            if props.user_mat_category not in {"ALL", entry.category}:
                props.user_mat_category = "ALL"
            try:
                props.user_mat_active_item = entry.slug
            except (TypeError, ValueError, RuntimeError):
                pass

        self.report({"INFO"}, f"Saved '{entry.name}' to User Material Library")
        return {"FINISHED"}


class BP_OT_LoadUserMaterial(Operator):
    """Apply or append a saved material from your personal library"""

    bl_idname = "bp.load_user_material"
    bl_label = "Load Saved Material"
    bl_options = {"REGISTER", "UNDO"}

    item_id: StringProperty(default="", options={"SKIP_SAVE"})
    mode: EnumProperty(
        name="Mode",
        items=(
            ("ASSIGN", "Apply to Object", "Append material and assign to active/selected object slots"),
            ("APPEND", "Append Only", "Append material datablock into this .blend file without assigning"),
        ),
        default="ASSIGN",
        options={"SKIP_SAVE"},
    )

    def execute(self, context: bpy.types.Context) -> set[str]:
        props = get_scene_props(context)
        slug = self.item_id or (props.user_mat_active_item if props is not None else "")
        if not slug or slug == "__NONE__":
            self.report({"WARNING"}, "No saved material selected")
            return {"CANCELLED"}

        try:
            loaded = load_user_material(slug, context=context, mode=self.mode)
        except (OSError, ValueError, RuntimeError) as exc:
            self.report({"ERROR"}, f"Could not load saved material file: {exc}")
            return {"CANCELLED"}
        if loaded is None:
            self.report({"ERROR"}, "Could not load saved material file")
            return {"CANCELLED"}

        verb = "Appended" if self.mode == "APPEND" else "Applied"
        self.report({"INFO"}, f"{verb} material '{loaded.name}'")
        return {"FINISHED"}


def _build_delete_confirm_kwargs(slug: str, context: bpy.types.Context) -> dict[str, str]:
    """Build confirmation dialog arguments naming the target saved material."""
    entry = get_user_material_entry(slug, context) if slug else None
    label = entry.name if entry is not None else (slug or "selected material")
    return {
        "title": "Delete Saved Material",
        "message": f"Permanently delete '{label}' from disk?",
        "confirm_text": "Delete",
        "icon": "ERROR",
    }


class BP_OT_DeleteUserMaterial(Operator):
    """Delete the selected saved material from disk"""

    bl_idname = "bp.delete_user_material"
    bl_label = "Delete Saved Material"
    bl_options = {"INTERNAL"}

    item_id: StringProperty(default="", options={"SKIP_SAVE"})

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        wm = getattr(context, "window_manager", None)
        if bpy.app.background or wm is None:
            return self.execute(context)
        props = get_scene_props(context)
        slug = self.item_id or (props.user_mat_active_item if props is not None else "")
        confirm_kw = _build_delete_confirm_kwargs(slug, context)
        try:
            return wm.invoke_confirm(self, event, **confirm_kw)
        except TypeError:
            return wm.invoke_confirm(self, event)

    def execute(self, context: bpy.types.Context) -> set[str]:
        props = get_scene_props(context)
        slug = self.item_id or (props.user_mat_active_item if props is not None else "")
        if not slug or slug == "__NONE__":
            return {"CANCELLED"}

        entry = get_user_material_entry(slug, context)
        label = entry.name if entry is not None else slug
        ok = delete_user_material(slug, context=context)
        if not ok:
            self.report({"WARNING"}, "Saved material not found on disk")
            return {"CANCELLED"}

        if props is not None:
            items = get_filtered_user_material_items(props, context)
            if items:
                try:
                    props.user_mat_active_item = items[0][0]
                except (TypeError, ValueError, RuntimeError):
                    pass

        self.report({"INFO"}, f"Deleted '{label}' from library")
        return {"FINISHED"}


class BP_OT_RefreshUserMaterials(Operator):
    """Rescan the user materials folder on disk"""

    bl_idname = "bp.refresh_user_materials"
    bl_label = "Refresh Saved Materials"
    bl_options = {"INTERNAL"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        invalidate_user_material_cache()
        from ..core.layer_presets import invalidate_layer_preset_cache, list_layer_presets

        invalidate_layer_preset_cache()
        entries = scan_user_materials(context, force=True)
        layers = list_layer_presets(context, force=True)
        from ..properties import revalidate_user_asset_enums

        for scn in bpy.data.scenes:
            revalidate_user_asset_enums(getattr(scn, "bp_props", None), context)
        self.report({"INFO"}, f"Found {len(entries)} saved user material(s), {len(layers)} layer preset(s)")
        return {"FINISHED"}


class BP_OT_OpenUserMaterialsFolder(Operator):
    """Open the user materials folder in your file manager"""

    bl_idname = "bp.open_user_materials_folder"
    bl_label = "Open User Materials Folder"
    bl_options = {"INTERNAL"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        try:
            folder = get_user_materials_dir(context, create=True)
        except OSError as exc:
            self.report({"ERROR"}, f"Could not open user materials folder: {exc}")
            return {"CANCELLED"}
        if bpy.app.background:
            self.report({"INFO"}, str(folder))
            return {"FINISHED"}
        try:
            bpy.ops.wm.path_open(filepath=str(folder))
        except RuntimeError:
            if hasattr(os, "startfile"):
                try:
                    os.startfile(str(folder))
                except OSError as exc:
                    self.report({"ERROR"}, f"Could not open folder: {exc}")
                    return {"CANCELLED"}
        return {"FINISHED"}


class BP_OT_ClearUserMaterialSearch(Operator):
    """Clear the user material library search filter"""

    bl_idname = "bp.clear_user_material_search"
    bl_label = "Clear Material Search"
    bl_options = {"INTERNAL"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        props = get_scene_props(context)
        if props is not None:
            if props.user_asset_mode == "LAYER_PRESETS":
                props.user_layer_search = ""
            else:
                props.user_mat_search = ""
        return {"FINISHED"}


class BP_OT_RegisterAssetLibrary(Operator):
    """Register saved materials and layer presets in the native Asset Browser"""

    bl_idname = "bp.register_asset_library"
    bl_label = "Register Asset Library"
    bl_options = {"REGISTER"}

    sync_existing: BoolProperty(name="Sync Existing Materials", default=True, options={"SKIP_SAVE"})

    def execute(self, context):
        from ..core.asset_library import register_asset_library, sync_saved_material_assets

        try:
            directory = get_user_materials_dir(context)
            library = register_asset_library(context, directory)
            count = sync_saved_material_assets(scan_user_materials(context, force=True)) if self.sync_existing else 0
        except (RuntimeError, OSError, ValueError) as exc:
            self.report({"ERROR"}, f"Asset Browser sync failed: {exc}")
            return {"CANCELLED"}
        self.report({"INFO"}, f"{library.name} registered · {count} existing materials upgraded")
        return {"FINISHED"}


class BP_OT_SaveLayerPreset(Operator):
    """Store the selected BP Layer and its upstream graph in the layer library"""

    bl_idname = "bp.save_layer_preset"
    bl_label = "Save Layer Preset"
    bl_options = {"REGISTER"}

    preset_name: StringProperty(name="Name", default="", options={"SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        from ..core.context_utils import get_edit_node_tree
        from ..core.layer_presets import is_preset_source

        tree = get_edit_node_tree(context, allow_linked=True)
        return tree is not None and is_preset_source(tree.nodes.active)

    def invoke(self, context, _event):
        from ..core.context_utils import get_edit_node_tree

        if not self.preset_name:
            node = get_edit_node_tree(context, allow_linked=True).nodes.active
            self.preset_name = node.label or node.name
        if bpy.app.background:
            return self.execute(context)
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        from ..core.layer_presets import save_layer_preset

        try:
            entry = save_layer_preset(context, self.preset_name)
        except (RuntimeError, OSError, ValueError, TypeError) as exc:
            self.report({"ERROR"}, f"Could not save layer preset: {exc}")
            return {"CANCELLED"}
        props = get_scene_props(context)
        if props is not None:
            if props.user_layer_search:
                props.user_layer_search = ""
            try:
                props.user_layer_active_item = entry.slug
            except (TypeError, ValueError, RuntimeError):
                pass
        self.report({"INFO"}, f"Saved layer preset '{entry.name}'")
        return {"FINISHED"}


class BP_OT_LoadLayerPreset(Operator):
    """Append a layer preset and connect it to the active layer or mixer"""

    bl_idname = "bp.load_layer_preset"
    bl_label = "Insert Layer Preset"
    bl_options = {"REGISTER", "UNDO"}

    item_id: StringProperty(default="", options={"SKIP_SAVE"})
    unpack: BoolProperty(name="Unpack into Frame", default=False, options={"SKIP_SAVE"})

    def invoke(self, context, event):
        if not self.properties.is_property_set("unpack"):
            self.unpack = bool(event.alt)
        return self.execute(context)

    def execute(self, context):
        from ..core.layer_presets import load_layer_preset

        props = get_scene_props(context)
        item_id = self.item_id or (props.user_layer_active_item if props is not None else "")
        if not item_id or item_id == "__NONE__":
            self.report({"WARNING"}, "No layer preset selected")
            return {"CANCELLED"}
        try:
            node = load_layer_preset(context, item_id, unpack=self.unpack)
        except (RuntimeError, OSError, ValueError) as exc:
            self.report({"ERROR"}, f"Could not load layer preset: {exc}")
            return {"CANCELLED"}
        if node is None:
            self.report({"WARNING"}, "Select a material node tree to insert a layer preset")
            return {"CANCELLED"}
        return {"FINISHED"}


class BP_OT_DeleteLayerPreset(Operator):
    """Delete a saved layer preset from the library folder"""

    bl_idname = "bp.delete_layer_preset"
    bl_label = "Delete Layer Preset"
    bl_options = {"REGISTER"}

    item_id: StringProperty(default="", options={"SKIP_SAVE"})

    def invoke(self, context, event):
        wm = getattr(context, "window_manager", None)
        if bpy.app.background or wm is None:
            return self.execute(context)
        from ..core.layer_presets import list_layer_presets

        props = get_scene_props(context)
        item_id = self.item_id or (props.user_layer_active_item if props is not None else "")
        entry = next((p for p in list_layer_presets(context) if p.slug == item_id), None)
        label = entry.name if entry is not None else (item_id or "selected layer preset")
        confirm_kw = {
            "title": "Delete Layer Preset",
            "message": f"Permanently delete layer preset '{label}' from disk?",
            "confirm_text": "Delete",
            "icon": "ERROR",
        }
        try:
            return wm.invoke_confirm(self, event, **confirm_kw)
        except TypeError:
            return wm.invoke_confirm(self, event)

    def execute(self, context):
        from ..core.layer_presets import delete_layer_preset, get_layer_preset_items

        props = get_scene_props(context)
        item_id = self.item_id or (props.user_layer_active_item if props is not None else "")
        if not item_id or item_id == "__NONE__" or not delete_layer_preset(context, item_id):
            return {"CANCELLED"}
        if props is not None:
            items = get_layer_preset_items(props, context)
            if items:
                try:
                    props.user_layer_active_item = items[0][0]
                except (TypeError, ValueError, RuntimeError):
                    pass
        self.report({"INFO"}, "Deleted layer preset")
        return {"FINISHED"}
