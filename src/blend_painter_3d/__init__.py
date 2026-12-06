# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 PainterNext

"""3D Blend Painter — Blender 5.3+ Procedural Material, Decal & PBR Baking Suite."""

from __future__ import annotations

import bpy
from bpy.props import PointerProperty

from .core.bake_presets import (
    invalidate_cache as invalidate_bake_preset_cache,
    register_cache_handlers as register_bake_preset_handlers,
    unregister_cache_handlers as unregister_bake_preset_handlers,
)
from .core.color_attributes import register_color_mask_handlers, unregister_color_mask_handlers
from .core.id_masks import register_id_mask_handlers, unregister_id_mask_handlers
from .core.node_viewer import register_viewer_handlers, unregister_viewer_handlers
from .core.paint_masks import register_paint_handlers, unregister_paint_handlers
from .core.previews import clear_all_previews, load_ui_icons
from .core.shader_stats import (
    invalidate_cache as invalidate_shader_stats_cache,
    register_stats_handlers,
    unregister_stats_handlers,
)
from .core.wear_dirt import register_wear_dirt_handlers, unregister_wear_dirt_handlers
from .operators import OPERATOR_CLASSES
from .operators.bake_ops import cancel_active_bakes, set_bake_handlers
from .preferences import AddonKeymaps, BPAddonPreferences
from .properties import (
    BPIDColorItem,
    BPObjectProps,
    BPSceneProps,
    register_legacy_bake_handlers,
    unregister_legacy_bake_handlers,
)
from .ui import UI_CLASSES
from .ui.view3d_panels import draw_paint_display_tool_header

ADDON_PACKAGE: str = __package__

CLASSES: tuple[type, ...] = (
    BPIDColorItem,
    BPObjectProps,
    BPSceneProps,
    BPAddonPreferences,
    *OPERATOR_CLASSES,
    *UI_CLASSES,
)


def register() -> None:
    load_ui_icons()
    for cls in CLASSES:
        bpy.utils.register_class(cls)

    bpy.types.Scene.bp_props = PointerProperty(type=BPSceneProps)
    bpy.types.Object.bp_obj_props = PointerProperty(type=BPObjectProps)

    AddonKeymaps.define(
        label="3D Blend Painter Pie Menu",
        idname="wm.call_menu_pie",
        prop_name="BP_MT_PieMenu",
        km_name="Node Generic",
        space_type="NODE_EDITOR",
        region_type="WINDOW",
        event_type="F",
        event_value="PRESS",
    )
    AddonKeymaps.define(
        label="Toggle EEVEE / Cycles DLSS Preview",
        idname="bp.toggle_preview",
        prop_name=None,
        km_name="3D View Generic",
        space_type="VIEW_3D",
        region_type="WINDOW",
        event_type="F",
        event_value="PRESS",
        ctrl=True,
        shift=True,
    )
    AddonKeymaps.define(
        label="Repair Bevel (Edit Mode)",
        idname="bp.repair_bevel",
        prop_name=None,
        km_name="Mesh",
        space_type="EMPTY",
        region_type="WINDOW",
        event_type="Y",
        event_value="PRESS",
    )
    AddonKeymaps.define(
        label="Toggle Paint Material / Mask Display",
        idname="bp.toggle_paint_display",
        prop_name=None,
        km_name="Image Paint",
        space_type="EMPTY",
        region_type="WINDOW",
        event_type="M",
        event_value="PRESS",
        alt=True,
    )
    AddonKeymaps.define(
        label="Solo Shader Node",
        idname="bp.solo_node",
        event_type="LEFTMOUSE",
        ctrl=True,
        alt=True,
    )
    AddonKeymaps.register_keymaps()
    if hasattr(bpy.types, "VIEW3D_HT_tool_header"):
        bpy.types.VIEW3D_HT_tool_header.append(draw_paint_display_tool_header)

    set_bake_handlers(True)
    register_viewer_handlers()
    register_paint_handlers()
    register_color_mask_handlers()
    register_id_mask_handlers()
    register_wear_dirt_handlers()
    register_bake_preset_handlers()
    register_stats_handlers()
    register_legacy_bake_handlers()


def unregister() -> None:
    from .core.decal_placer import cancel_active_placements
    from .operators.bevel_ops import cancel_active_bevel_repairs
    from .operators.library_ops import cancel_builtin_thumb_generation
    from .operators.mask_ops import cancel_active_id_pickers

    cancel_active_bakes()
    set_bake_handlers(False)
    cancel_active_placements()
    cancel_active_bevel_repairs()
    cancel_builtin_thumb_generation()
    cancel_active_id_pickers()
    unregister_legacy_bake_handlers()
    unregister_stats_handlers()
    unregister_bake_preset_handlers()
    unregister_wear_dirt_handlers()
    unregister_id_mask_handlers()
    unregister_color_mask_handlers()
    unregister_viewer_handlers()
    unregister_paint_handlers()

    if hasattr(bpy.types, "VIEW3D_HT_tool_header"):
        try:
            bpy.types.VIEW3D_HT_tool_header.remove(draw_paint_display_tool_header)
        except ValueError:
            pass

    AddonKeymaps.unregister_keymaps(clear_definitions=True)

    if hasattr(bpy.types.Object, "bp_obj_props"):
        del bpy.types.Object.bp_obj_props
    if hasattr(bpy.types.Scene, "bp_props"):
        del bpy.types.Scene.bp_props

    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)

    clear_all_previews()
    invalidate_shader_stats_cache()
    invalidate_bake_preset_cache()
    from .core.baker import invalidate_resolution_cache
    from .core.curvature import invalidate_curvature_cache
    from .core.layer_presets import invalidate_layer_preset_cache
    from .core.udim_atlas import reset_content_cache

    invalidate_resolution_cache()
    invalidate_curvature_cache()
    invalidate_layer_preset_cache()
    reset_content_cache()


if __name__ == "__main__":
    register()
