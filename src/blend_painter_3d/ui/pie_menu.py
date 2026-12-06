"""Redesigned Pie Menu & dynamic submenus for 3D Blend Painter."""

from __future__ import annotations

import bpy
from bpy.types import Menu

from ..core.context_utils import (
    get_addon_preferences,
    get_scene_props,
    list_mesh_mask_attributes,
)
from ..core.previews import get_ui_icon_id, icon_kw
from .common import draw_mask_favorite_button


class BP_MT_AttributePickerMenu(Menu):
    bl_label = "Mesh Attributes"
    bl_idname = "BP_MT_AttributePickerMenu"

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        obj = getattr(context, "active_object", None)
        attrs = list_mesh_mask_attributes(obj)

        if attrs:
            for attr_name, kind in attrs:
                op = layout.operator("bp.add_attribute_mask", text=f"{attr_name} ({kind})")
                op.attribute_name = attr_name
            layout.separator()
        else:
            layout.label(text="No custom attributes on active mesh", icon="INFO")

        layout.operator("bp.bake_curvature_attrs", text="Bake EEVEE Curvature Attrs", **icon_kw("bp_mask_curvature", "MOD_SMOOTH"))
        layout.operator("bp.attribute_reader", text="Color Mask Reader (Multi-Color)", **icon_kw("bp_mask_attribute", "COLOR"))


class BP_MT_AutoFrameMenu(Menu):
    bl_label = "Auto-Frame Lane"
    bl_idname = "BP_MT_AutoFrameMenu"

    def draw(self, _context: bpy.types.Context) -> None:
        layout = self.layout
        for preset, label in (
            ("COLOR", "Color"),
            ("DECAL", "Decals"),
            ("ROUGHNESS", "Roughness"),
            ("NORMAL", "Normal"),
            ("MASK", "Masks"),
        ):
            layout.operator("bp.auto_frame", text=label).frame_preset = preset


class BP_MT_MathMenu(Menu):
    bl_label = "Math & Mask Blend"
    bl_idname = "BP_MT_MathMenu"

    def draw(self, _context: bpy.types.Context) -> None:
        layout = self.layout
        layout.operator("bp.add_node", text="BP Mask Adjust (1-Node)", **icon_kw("bp_mask_adjust", "SHADERFX")).preset_type = "BP_MASK_ADJUST"
        layout.separator()
        for label, group_name in (
            ("Screen", "Screen"),
            ("Lighten", "Lighten"),
            ("Overlay", "Overlay"),
            ("Difference", "Difference"),
            ("Multiply", "Multiply"),
            ("Math Mix", "Math Mix"),
            ("Shift/Sharpen", "Shift/Sharpen"),
            ("Invert", "Invert"),
            ("Gradient to Grunge", "Gradient to Grunge"),
        ):
            layout.operator("bp.add_node", text=label).node_name = group_name


class BP_MT_MetalColorsMenu(Menu):
    bl_label = "Metal Colors"
    bl_idname = "BP_MT_MetalColorsMenu"

    def draw(self, _context: bpy.types.Context) -> None:
        layout = self.layout
        for metal in ("Iron", "Aluminium", "Gold", "Platinum", "Copper", "CuO", "Brass", "Silver"):
            layout.operator("bp.add_node", text=metal).node_name = metal


class BP_MT_MasksMenu(Menu):
    bl_label = "All Masks"
    bl_idname = "BP_MT_MasksMenu"

    def draw(self, _context: bpy.types.Context) -> None:
        layout = self.layout
        layout.operator("bp.bake_curvature_attrs", text="Curvature (EEVEE Fast)", **icon_kw("bp_mask_curvature", "MOD_SMOOTH"))
        layout.operator("bp.add_wear_dirt_mask", text="Wear & Dirt (EEVEE)", **icon_kw("bp_mask_curvature", "MOD_SMOOTH"))
        layout.separator()
        layout.operator("bp.add_node", text="Edges (AO)", **icon_kw("bp_mask_edges", "EDGESEL")).node_name = "Edges"
        layout.operator("bp.add_node", text="Cavity (AO)", **icon_kw("bp_mask_cavity", "SNAP_PERPENDICULAR")).node_name = "Cavity"
        layout.operator("bp.add_node", text="All Edges (Bevel)").node_name = "All Edges"
        layout.operator("bp.add_node", text="Plane Borders").node_name = "Plane Borders"
        layout.operator("bp.add_node", text="Normal Edge").node_name = "Normal Edge"
        layout.separator()
        layout.operator("bp.add_node", text="Slope").node_name = "Slope"
        layout.operator("bp.add_node", text="Altitude").node_name = "Altitude"
        layout.operator("bp.height_gradient", text="Streaks", **icon_kw("bp_mask_streaks", "SEQ_HISTOGRAM")).refresh = False
        layout.operator("bp.add_node", text="Directional").node_name = "Directional Mask"
        layout.operator("bp.local_mask", text="Local")
        layout.separator()
        layout.operator("bp.add_id_color_mask", text="ID Color Mask", icon="IMAGE_RGB")
        layout.operator("bp.attribute_reader", text="Color Mask Reader", **icon_kw("bp_mask_attribute", "COLOR"))
        layout.operator("bp.new_painted_mask", text="Paint Mask", **icon_kw("bp_paint_mask", "BRUSH_DATA")).option = "Painted Mask"
        mul_id = get_ui_icon_id("bp_paint_multiply")
        dif_id = get_ui_icon_id("bp_paint_difference")
        if mul_id:
            layout.operator("bp.new_painted_mask", text="Multiply Paint", icon_value=mul_id).option = "MULTIPLY"
        else:
            layout.operator("bp.new_painted_mask", text="Multiply Paint").option = "MULTIPLY"
        if dif_id:
            layout.operator("bp.new_painted_mask", text="Difference Paint", icon_value=dif_id).option = "DIFFERENCE"
        else:
            layout.operator("bp.new_painted_mask", text="Difference Paint").option = "DIFFERENCE"
        layout.operator("bp.edit_painted_mask", text="Edit Paint", **icon_kw("bp_paint_edit", "GP_MULTIFRAME_EDITING"))
        layout.operator("bp.toggle_paint_display", text="Toggle Paint View (Alt+M)", icon="SHADING_RENDERED").mode = "TOGGLE"


class BP_MT_PieMenu(Menu):
    bl_label = "3D Blend Painter"
    bl_idname = "BP_MT_PieMenu"

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        area = getattr(context, "area", None)
        if area is None or area.ui_type != "ShaderNodeTree":
            return False
        space = getattr(context, "space_data", None)
        return space is None or getattr(space, "shader_type", "OBJECT") == "OBJECT"

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        pie = layout.menu_pie()
        prefs = get_addon_preferences(context)
        card_width = 13.0

        # Strictly 4 cardinal slots only (LEFT, RIGHT, BOTTOM, TOP); diagonal slots
        # remain empty so multi-row cards never collide in Blender's Pie Menu renderer.

        # 1. LEFT: Layers & Mixers
        left = pie.box()
        left.ui_units_x = card_width
        left.label(text="Layers", **icon_kw("bp_layer", "NODE_MATERIAL"))

        hero = left.column(align=True)
        hero.scale_y = 1.45
        hrow = hero.split(factor=0.72, align=True)
        hrow.operator("bp.add_node", text="BP Layer", **icon_kw("bp_layer", "NODE_MATERIAL")).preset_type = "BP_LAYER"
        hrow.operator("bp.add_node", text="Full").preset_type = "BP_LAYER_FULL"
        hero.operator("bp.add_node", text="Decal Mixer", **icon_kw("bp_decal_mixer", "SELECT_EXTEND")).preset_type = "BP_DYNAMIC_MIXER"

        left.separator(factor=0.35)
        col = left.column(align=True)
        col.scale_y = 1.15
        col.operator("bp.upgrade_to_2_layers", text="Expand to 2 Layers", **icon_kw("bp_expand_layers", "ADD"))
        row = col.row(align=True)
        row.operator("bp.add_node", text="BP Mix", **icon_kw("bp_mix_layers", "NONE")).preset_type = "BP_MIX_LAYERS"
        row.operator("bp.swap_layers", text="", icon="FILE_REFRESH")
        row.operator("bp.auto_connect", text="", **icon_kw("bp_auto_connect", "LINKED"))
        row = col.row(align=True)
        row.operator("bp.add_node", text="2 Layers").preset_type = "SMART_2_LAYERS"
        row.operator("bp.add_node", text="3 Layers").preset_type = "SMART_3_LAYERS"
        col.operator("bp.add_node", text="Height Stack", **icon_kw("bp_height_stack", "ORIENTATION_NORMAL")).preset_type = "BP_HEIGHT_STACK"
        col.separator(factor=0.45)
        from ..core.baker import is_smart_cache_node
        from ..core.cache_management import cache_is_layer

        active_node = getattr(context, "active_node", None)
        if is_smart_cache_node(active_node):
            col.operator("bp.cache_revert", text="Unfreeze Layer" if cache_is_layer(active_node) else "Revert Cache", **icon_kw("bp_revert_cache", "LOOP_BACK"))
        else:
            col.operator("bp.cache_node", text="Freeze Layer" if cache_is_layer(active_node) else "Smart Cache", **icon_kw("bp_smart_cache", "RENDER_STILL"))

        # 2. RIGHT: Masks & Favorites
        right = pie.box()
        right.ui_units_x = card_width
        right.label(text="Masks", **icon_kw("bp_masks", "FILTER"))
        rcol = right.column(align=True)
        rcol.scale_y = 1.15
        rcol.menu("BP_MT_AttributePickerMenu", text="Attribute Mask", **icon_kw("bp_mask_attribute", "COLOR"))
        row = rcol.row(align=True)
        row.operator("bp.add_node", text="Mask Adjust", **icon_kw("bp_mask_adjust", "SHADERFX")).preset_type = "BP_MASK_ADJUST"
        row.operator("bp.add_node", text="Weathering").node_name = "BP Weathering"
        rcol.menu("BP_MT_MasksMenu", text="All Masks", icon="TRIA_RIGHT")

        if prefs is None or prefs.use_favorites:
            raw_slots = (
                prefs.favorite_one if prefs else "CURVATURE",
                prefs.favorite_two if prefs else "EDGES",
                prefs.favorite_three if prefs else "CAVITY",
                prefs.favorite_four if prefs else "STREAKS",
            )
            fav_slots = [slot for slot in raw_slots if slot != "NONE"]
            if fav_slots:
                rcol.separator(factor=0.5)
                for idx in range(0, len(fav_slots), 2):
                    frow = rcol.row(align=True)
                    draw_mask_favorite_button(frow, fav_slots[idx], compact=True)
                    if idx + 1 < len(fav_slots):
                        draw_mask_favorite_button(frow, fav_slots[idx + 1], compact=True)

        # 3. BOTTOM: Utilities & Viewport Preview
        bottom = pie.box()
        bottom.ui_units_x = card_width
        bottom.label(text="Utilities")
        bcol = bottom.column(align=True)
        bcol.scale_y = 1.15
        bcol.menu("BP_MT_MathMenu", text="Math & Blend", icon="TRIA_RIGHT")
        bcol.menu("BP_MT_MetalColorsMenu", text="Metal Colors", icon="TRIA_RIGHT")
        bcol.menu("BP_MT_AutoFrameMenu", text="Auto-Frame", icon="TRIA_RIGHT")
        bcol.operator("bp.add_node", text="Color Ramp").preset_type = "COLOR_RAMP"
        props = get_scene_props(context)
        bcol.operator("bp.solo_node", text="Solo", icon="HIDE_OFF").clip_check = bool(
            props and props.viewer_clip_check
        )
        bcol.separator(factor=0.5)
        if context.scene.render.engine == "CYCLES":
            bcol.operator("bp.toggle_preview", text="Preview: EEVEE Fast", **icon_kw("bp_preview_eevee", "SHADING_TEXTURE"))
        else:
            bcol.operator("bp.toggle_preview", text="Preview: Cycles DLSS", **icon_kw("bp_preview_dlss", "SHADING_RENDERED"))

        # 4. TOP: Decals
        top = pie.box()
        top.ui_units_x = card_width
        top.label(text="Decals", **icon_kw("bp_decal", "IMAGE_DATA"))
        tcol = top.column(align=True)
        tcol.scale_y = 1.15
        row = tcol.row(align=True)
        row.operator("bp.new_decal", text="Basic", **icon_kw("bp_decal", "IMAGE_DATA")).mode = "BASIC"
        row.operator("bp.new_decal", text="Worn", **icon_kw("bp_decal_worn", "LIBRARY_DATA_BROKEN")).mode = "WORN"
        row = tcol.row(align=True)
        row.operator("bp.new_decal", text="Normal", **icon_kw("bp_decal_normal", "ORIENTATION_NORMAL")).mode = "NORMAL"
        row.operator("bp.new_decal", text="PBR", **icon_kw("bp_decal_pbr", "SHADING_TEXTURE")).mode = "PBR"
        tcol.operator("bp.add_node", text="Normal Mixer").preset_type = "BP_NORMAL_MIXER"
        row = tcol.row(align=True)
        row.operator("bp.select_decal_empty", text="Empty")
        row.operator("bp.duplicate_decal", text="Duplicate")
        row.operator("bp.sync_decals", text="Sync")
        tcol.operator("bp.place_decal_modal", text="Re-Place on Surface", icon="ORIENTATION_NORMAL")
