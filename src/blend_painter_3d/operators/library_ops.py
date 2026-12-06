"""Library search, filter, and favorites operators."""

from __future__ import annotations

import bpy
from bpy.props import StringProperty
from bpy.types import Operator

from ..constants import LIBRARY_CATEGORIES
from ..core.context_utils import get_addon_preferences, get_scene_props
from ..core.previews import invalidate_library_cache, scan_thumbnail_index, toggle_favorite_node


class BP_OT_ClearLibrarySearch(Operator):
    """Clear the node library search query"""

    bl_idname = "bp.clear_library_search"
    bl_label = "Clear Search"
    bl_options = {"INTERNAL"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        props = get_scene_props(context)
        if props is not None:
            props.library_search = ""
        return {"FINISHED"}


class BP_OT_ToggleFavorite(Operator):
    """Pin or unpin the selected library node as a favorite"""

    bl_idname = "bp.toggle_favorite"
    bl_label = "Toggle Favorite"
    bl_options = {"INTERNAL"}

    node_name: StringProperty(default="", options={"SKIP_SAVE"})

    def execute(self, context: bpy.types.Context) -> set[str]:
        props = get_scene_props(context)
        target = self.node_name or (props.library_active_item if props else "")
        if not target or target == "__NONE__":
            return {"CANCELLED"}
        prefs = get_addon_preferences(context)
        if prefs is None:
            self.report({"WARNING"}, "Enable addon preferences to persist favorites")
            return {"CANCELLED"}
        state = toggle_favorite_node(target, prefs)
        if props is not None:
            from ..properties import revalidate_library_enums

            revalidate_library_enums(props, context)
        msg = f"Pinned '{target}' to favorites" if state else f"Removed '{target}' from favorites"
        self.report({"INFO"}, msg)
        return {"FINISHED"}


class BP_OT_EnableAllCategories(Operator):
    """Enable or restore default visibility for library categories"""

    bl_idname = "bp.enable_all_categories"
    bl_label = "Category Visibility Preset"
    bl_options = {"INTERNAL"}

    preset: StringProperty(default="DEFAULT", options={"SKIP_SAVE"})

    def execute(self, context: bpy.types.Context) -> set[str]:
        prefs = get_addon_preferences(context)
        if prefs is None:
            return {"CANCELLED"}
        for cat_id, _lbl, _ico, default_enabled in LIBRARY_CATEGORIES:
            attr = f"cat_{cat_id}"
            if hasattr(prefs, attr):
                if self.preset == "ALL":
                    setattr(prefs, attr, True)
                elif self.preset == "DEFAULT":
                    setattr(prefs, attr, default_enabled)
        props = get_scene_props(context)
        if props is not None:
            from ..properties import revalidate_library_enums

            revalidate_library_enums(props, context)
        return {"FINISHED"}


class BP_OT_RefreshNodeLibrary(Operator):
    """Rescan built-in and optional external .blend node library entries"""

    bl_idname = "bp.refresh_node_library"
    bl_label = "Refresh Node Library"
    bl_options = {"INTERNAL"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        invalidate_library_cache()
        entries = scan_thumbnail_index(force=True)
        props = get_scene_props(context)
        if props is not None:
            from ..properties import revalidate_library_enums

            revalidate_library_enums(props, context)
        self.report({"INFO"}, f"Indexed {len(entries)} library nodes")
        return {"FINISHED"}
