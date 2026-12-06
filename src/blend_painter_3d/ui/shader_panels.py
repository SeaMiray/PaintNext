"""Refreshed Shader Editor N-Panels for 3D Blend Painter."""

from __future__ import annotations

import bpy
from bpy.types import Panel

from ..constants import LIBRARY_CATEGORIES
from ..core import curvature, decal_engine, id_masks, shader_stats, wear_dirt
from ..core.context_utils import (
    get_active_material,
    get_addon_preferences,
    get_edit_node_tree,
    get_object_props,
    get_scene_props,
    is_decal_node,
    list_mesh_mask_attributes,
)
from ..core.previews import ensure_thumb_full_preview, get_filtered_library_items, icon_kw, is_favorite_node
from .common import (
    draw_channel_viewer,
    draw_live_curvature,
    draw_paint_display_switcher,
    draw_preview_switcher,
    draw_user_materials_ui,
    draw_wrapped_label,
)


def _is_object_shader_editor(context: bpy.types.Context) -> bool:
    space = getattr(context, "space_data", None)
    if space is None:
        return False
    return getattr(space, "tree_type", "") == "ShaderNodeTree" and getattr(space, "shader_type", "") == "OBJECT"


class BP_PT_CategoryPopover(Panel):
    bl_idname = "BP_PT_CategoryPopover"
    bl_label = "Visible Categories"
    bl_space_type = "NODE_EDITOR"
    bl_region_type = "HEADER"
    bl_ui_units_x = 14

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        prefs = get_addon_preferences(context)
        if prefs is None:
            draw_wrapped_label(layout, "Enable addon in Preferences to save categories", context, icon="INFO", max_chars=26)
            return

        row = layout.row(align=True)
        row.operator("bp.enable_all_categories", text="Default", icon="RECOVER_LAST").preset = "DEFAULT"
        row.operator("bp.enable_all_categories", text="Show All", icon="HIDE_OFF").preset = "ALL"

        layout.separator()
        grid = layout.grid_flow(columns=2, even_columns=True, align=True)
        for cat_id, label, icon_name, _default in LIBRARY_CATEGORIES:
            grid.prop(prefs, f"cat_{cat_id}", text=label, icon=icon_name, toggle=True)


class BP_PT_ShaderPreview(Panel):
    bl_idname = "BP_PT_ShaderPreview"
    bl_label = "Viewport & EEVEE Budget"
    bl_space_type = "NODE_EDITOR"
    bl_region_type = "UI"
    bl_category = "Blend Painter"
    bl_order = 0

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return _is_object_shader_editor(context)

    def draw_header(self, _context: bpy.types.Context) -> None:
        self.layout.label(text="", **icon_kw("bp_logo", "SHADING_TEXTURE"))

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        draw_preview_switcher(layout, context)
        draw_channel_viewer(layout, context)

        mat = get_active_material(context)
        if mat is None:
            return

        obj = getattr(context, "active_object", None)
        report = shader_stats.analyze_material(mat, obj=obj, from_ui=True)
        if report.has_cached_images:
            shader_stats.watch_cached_images(context, mat, obj)
        box = layout.box()
        hdr = box.row(align=True)
        hdr.label(text=f"EEVEE Budget: {report.tier}", icon=report.icon)
        hdr.operator("bp.refresh_shader_budget", text="", icon="FILE_REFRESH")

        grid = box.grid_flow(columns=2, even_columns=True, align=True)
        grid.label(text=f"Nodes: {report.total_nodes}")
        grid.label(text=f"Proc Tex: {report.tex_nodes}")
        grid.label(text=f"Bumps: {report.bump_nodes}")
        grid.label(text=f"AO/Bevel: {report.ao_bevel_nodes}")

        if report.cache_count:
            status = f"Cached Nodes: {report.cache_count}"
            if report.stale_cache_count:
                status += f" ({report.stale_cache_count} Outdated)"
            draw_wrapped_label(box, status, context, icon="INFO")
            column = box.column(align=True)
            column.operator("bp.cache_refresh_all", text="Refresh All", icon="FILE_REFRESH")
            column.operator("bp.cache_revert_all", text="Revert All", icon="LOOP_BACK")

        if report.hint:
            draw_wrapped_label(box, report.hint, context, icon="INFO")

        if report.bump_nodes >= 2 or report.tier in {"HEAVY", "RISK"}:
            actions = box.row(align=True)
            if report.bump_nodes >= 2:
                actions.operator("bp.convert_normal_stack", text="Height Stack", **icon_kw("bp_height_stack", "ORIENTATION_NORMAL"))
            actions.operator("bp.cache_node", text="Smart Cache", **icon_kw("bp_smart_cache", "RENDER_STILL"))


class BP_PT_ShaderLibrary(Panel):
    bl_idname = "BP_PT_ShaderLibrary"
    bl_label = "Node Library"
    bl_space_type = "NODE_EDITOR"
    bl_region_type = "UI"
    bl_category = "Blend Painter"
    bl_order = 1

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return _is_object_shader_editor(context)

    def draw_header(self, _context: bpy.types.Context) -> None:
        self.layout.label(text="", **icon_kw("bp_library", "ASSET_MANAGER"))

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        props = get_scene_props(context)
        prefs = get_addon_preferences(context)
        mat = get_active_material(context)
        if props is None:
            return

        if mat is None:
            draw_wrapped_label(layout, "Select an object with a material", context, icon="INFO")
            return

        # Search + Filter row
        srow = layout.row(align=True)
        srow.prop(props, "library_search", text="", icon="VIEWZOOM", placeholder="Search nodes...")
        srow.prop(props, "library_favorites_only", text="", icon="SOLO_ON", toggle=True)
        if props.library_search:
            srow.operator("bp.clear_library_search", text="", icon="X")
        srow.popover(panel="BP_PT_CategoryPopover", text="", icon="FILTER")

        # Category selector
        crow = layout.row(align=True)
        crow.prop(props, "library_section", text="")
        crow.prop(props, "library_auto_add", text="", icon="AUTO", toggle=True)
        crow.operator("bp.refresh_node_library", text="", icon="FILE_REFRESH")
        crow.operator("bp.generate_builtin_thumbs", text="", icon="RENDER_RESULT")

        # Resolve active item and hydrate only its full-resolution preview on demand
        active_item = props.library_active_item
        if not active_item or active_item == "__NONE__":
            filtered = get_filtered_library_items(props, context)
            if filtered:
                active_item = filtered[0][0]
        ensure_thumb_full_preview(active_item)

        # Thumbnail icon grid
        layout.template_icon_view(
            props,
            "library_active_item",
            show_labels=True,
            scale=5.5,
            scale_popup=4.5,
        )

        # Add + Star + Scale controls
        is_fav = is_favorite_node(active_item, prefs)
        arow = layout.row(align=True)
        arow.scale_y = 1.2
        op = arow.operator("bp.add_node", text="Add Node", icon="ADD")
        op.node_name = active_item
        op.from_library = True
        fav_op = arow.operator(
            "bp.toggle_favorite",
            text="",
            icon="SOLO_ON" if is_fav else "SOLO_OFF",
            depress=is_fav,
        )
        fav_op.node_name = active_item
        layout.prop(props, "scale_scale", text="Insert Scale")
        if prefs is None or not str(getattr(prefs, "node_library_dir", "") or "").strip():
            draw_wrapped_label(
                layout,
                "Using built-in nodes. Set External Library in Preferences for custom .blend packs.",
                context,
                icon="INFO",
            )


class BP_PT_ShaderUserMaterials(Panel):
    bl_idname = "BP_PT_ShaderUserMaterials"
    bl_label = "Saved Materials"
    bl_space_type = "NODE_EDITOR"
    bl_region_type = "UI"
    bl_category = "Blend Painter"
    bl_options = {"DEFAULT_CLOSED"}
    bl_order = 2

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return _is_object_shader_editor(context)

    def draw_header(self, _context: bpy.types.Context) -> None:
        self.layout.label(text="", **icon_kw("bp_saved_materials", "MATERIAL"))

    def draw(self, context: bpy.types.Context) -> None:
        draw_user_materials_ui(self.layout, context)


class BP_PT_ShaderQuickTools(Panel):
    bl_idname = "BP_PT_ShaderQuickTools"
    bl_label = "Quick Tools"
    bl_space_type = "NODE_EDITOR"
    bl_region_type = "UI"
    bl_category = "Blend Painter"
    bl_order = 3

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return _is_object_shader_editor(context) and get_active_material(context) is not None

    def draw_header(self, _context: bpy.types.Context) -> None:
        self.layout.label(text="", **icon_kw("bp_utilities", "NODETREE"))

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        obj = getattr(context, "active_object", None)
        tree = get_edit_node_tree(context, allow_linked=True)
        active_node = tree.nodes.active if tree is not None else None

        from ..core.baker import is_smart_cache_node
        from ..core.cache_management import cache_is_layer

        if cache_is_layer(active_node):
            if is_smart_cache_node(active_node):
                layout.operator("bp.cache_revert", text="Unfreeze Layer", icon="LOOP_BACK")
            else:
                layout.operator("bp.cache_node", text="Freeze Layer", icon="RENDER_STILL")

        # 1. Contextual Active Node Controls (Dynamic Mixer or Decal)
        if active_node is not None and active_node.type == "GROUP" and active_node.node_tree is not None:
            nt_name = active_node.node_tree.name
            if nt_name.startswith("BP Dynamic Mixer") or active_node.node_tree.get("bp_is_dynamic_mixer"):
                cbox = layout.box()
                cbox.label(text="Dynamic Mixer Slots", **icon_kw("bp_decal_mixer", "SELECT_EXTEND"))
                crow = cbox.row(align=True)
                crow.operator("bp.dynamic_mixer_slots", text="+2 Slots", icon="ADD").delta = 2
                crow.operator("bp.dynamic_mixer_slots", text="-2 Slots", icon="REMOVE").delta = -2
            elif is_decal_node(active_node):
                dbox = layout.box()
                dbox.label(text="Active Decal Modules", **icon_kw("bp_decal", "IMAGE_DATA"))
                drow = dbox.row(align=True)
                drow.operator("bp.select_decal_empty", text="Select Empty", icon="OUTLINER_OB_EMPTY")
                drow.operator("bp.duplicate_decal", text="Duplicate", icon="DUPLICATE")
                dbox.operator("bp.place_decal_modal", text="Re-Place on Surface", icon="ORIENTATION_NORMAL")
                mgrid = dbox.grid_flow(columns=2, even_columns=True, align=True)
                for mode, label in (("BUMP", "Bump"), ("ARRAY", "Array"),
                                    ("SYMMETRY", "Symmetry"), ("CIRCULAR", "Circular")):
                    op = mgrid.operator("bp.decal_toggle_module", text=label,
                                        depress=decal_engine.has_decal_module(active_node, mode))
                    op.module = mode
            elif id_masks.is_id_mask_node(active_node):
                ibox = layout.box()
                ibox.label(text="ID Color Mask", icon="IMAGE_RGB")
                def_img = id_masks.get_id_mask_default_image(active_node)
                draw_wrapped_label(
                    ibox,
                    f"Default: {def_img.name}" if def_img else "Default: None (per-object only)",
                    context,
                    icon="IMAGE_DATA",
                )
                oprops = get_object_props(obj) if (obj is not None and obj.type == "MESH") else None
                if oprops is not None:
                    ibox.prop(oprops, "id_map_image", text="Obj ID Map")
                r1 = ibox.row(align=True)
                op_pick = r1.operator("bp.add_id_color_mask", text="Pick Colors...", icon="IMAGE_RGB")
                op_pick.update_existing = True
                r1.operator("bp.pick_id_color_3d", text="Pick 3D", icon="EYEDROPPER").update_existing = True
                r2 = ibox.row(align=True)
                r2.operator("bp.id_mask_color_slot", text="+ Color", icon="ADD").action = "ADD"
                r2.operator("bp.id_mask_color_slot", text="- Color", icon="REMOVE").action = "REMOVE"
                r2.operator("bp.load_id_map_image", text="", icon="FILE_FOLDER").target = "NODE_DEFAULT"
                r2.operator("bp.sync_id_masks", text="", icon="FILE_REFRESH")
            elif wear_dirt.is_wear_dirt_node(active_node):
                wbox = layout.box()
                wbox.label(text="Wear & Proximity Dirt", **icon_kw("bp_mask_curvature", "MOD_SMOOTH"))
                if obj is not None and obj.type == "MESH" and obj.data is not None:
                    attrs = obj.data.attributes
                    has_curv = attrs.get("bp_edges") is not None and attrs.get("bp_cavity") is not None
                    is_stale = has_curv and curvature.is_curvature_stale(obj, max_verts=50000, from_ui=True)
                    if curvature.get_live_curvature(obj, enabled=True) is not None:
                        curv_msg = "Curvature: Live (Modifier)"
                        curv_icon = "NODETREE"
                    elif is_stale:
                        curv_msg = "Curvature: Outdated (Re-bake)"
                        curv_icon = "ERROR"
                    elif has_curv:
                        curv_msg = "Curvature: Ready"
                        curv_icon = "CHECKMARK"
                    else:
                        curv_msg = "Curvature: Not baked yet"
                        curv_icon = "INFO"
                    draw_wrapped_label(wbox, curv_msg, context, icon=curv_icon)
                oprops = get_object_props(obj) if (obj is not None and obj.type == "MESH") else None
                if oprops is not None:
                    wbox.prop(oprops, "short_ao_image", text="Obj Short AO")
                wrow = wbox.row(align=True)
                wrow.operator("bp.bake_short_ao", text="Bake Short AO", icon="RENDER_STILL")
                wrow.operator("bp.bake_curvature_attrs", text="Curvature", **icon_kw("bp_mask_curvature", "MOD_SMOOTH"))
                wrow.operator("bp.sync_wear_dirt_masks", text="", icon="FILE_REFRESH")

        # 2. Mesh Attributes Card (1-click attribute mask insertion!)
        abox = layout.box()
        ahdr = abox.row(align=True)
        ahdr.label(text="Mesh Attributes", **icon_kw("bp_mask_attribute", "COLOR"))
        ahdr.operator("bp.bake_curvature_attrs", text="Curvature", **icon_kw("bp_mask_curvature", "MOD_SMOOTH"))

        attrs = list_mesh_mask_attributes(obj)
        if attrs:
            grid = abox.grid_flow(columns=2, even_columns=True, align=True)
            for attr_name, _kind in attrs[:8]:
                op = grid.operator("bp.add_attribute_mask", text=attr_name)
                op.attribute_name = attr_name
            if len(attrs) > 8:
                abox.menu("BP_MT_AttributePickerMenu", text=f"All {len(attrs)} Attributes...", icon="TRIA_RIGHT")
        else:
            draw_wrapped_label(abox, "No mask attributes yet (use Curvature or Vertex Paint)", context, icon="INFO")

        # 3. Decal Manager Card
        if tree is not None:
            decal_nodes = [n for n in tree.nodes if is_decal_node(n)]
            if decal_nodes:
                dbox = layout.box()
                dhdr = dbox.row(align=True)
                dhdr.label(text=f"Material Decals ({len(decal_nodes)})", **icon_kw("bp_decal", "IMAGE_DATA"))
                decal_col = decal_engine.get_decal_collection(getattr(context, "scene", None))
                col_hidden = bool(decal_col is not None and decal_col.hide_viewport)
                dhdr.operator(
                    "bp.toggle_decal_visibility",
                    text="",
                    icon="HIDE_ON" if col_hidden else "HIDE_OFF",
                ).empty_name = ""
                vl_objs = getattr(getattr(context, "view_layer", None), "objects", None)
                for dnode in decal_nodes[:6]:
                    proj_obj = decal_engine.get_decal_projector(dnode)
                    proj_name = proj_obj.name if proj_obj is not None else dnode.node_tree.get("bp_projector_name", "")
                    row = dbox.row(align=True)
                    row.label(text=dnode.label or dnode.name)
                    op_emp = row.operator("bp.select_decal_empty", text="", icon="OUTLINER_OB_EMPTY")
                    op_emp.node_name = dnode.name
                    if proj_name:
                        proj_obj = proj_obj or bpy.data.objects.get(proj_name)
                        if proj_obj is not None:
                            is_hidden = (
                                proj_obj.hide_get()
                                if (vl_objs is not None and proj_obj.name in vl_objs)
                                else proj_obj.hide_viewport
                            )
                        else:
                            is_hidden = False
                        vis_op = row.operator(
                            "bp.toggle_decal_visibility",
                            text="",
                            icon="HIDE_ON" if is_hidden else "HIDE_OFF",
                        )
                        vis_op.empty_name = proj_name
                if len(decal_nodes) > 6:
                    dbox.label(text=f"... and {len(decal_nodes) - 6} more decals", icon="THREE_DOTS")

        # 4. Node Organizer & Utilities Card
        obox = layout.box()
        obox.label(text="Node Organizer")
        frow1 = obox.row(align=True)
        for preset, label in (("COLOR", "Color"), ("ROUGHNESS", "Roughness"), ("NORMAL", "Normal")):
            frow1.operator("bp.auto_frame", text=label).frame_preset = preset
        frow2 = obox.row(align=True)
        for preset, label in (("DECAL", "Decals"), ("MASK", "Masks")):
            frow2.operator("bp.auto_frame", text=label).frame_preset = preset

        urow = obox.row(align=True)
        urow.operator("bp.auto_connect", text="Auto-Connect", **icon_kw("bp_auto_connect", "LINKED"))
        urow.operator("bp.convert_normal_stack", text="Height Stack", **icon_kw("bp_height_stack", "ORIENTATION_NORMAL"))

        props = get_scene_props(context)
        if props is not None:
            sbox = obox.row(align=True)
            sbox.prop(props, "nb_samples", text="AO Samples")
            sbox.operator("bp.sample_editor", text="Apply", icon="FILE_REFRESH")
        obox.operator("bp.image_extractor", text="Image Extractor")


class BP_PT_ShaderGeoMasks(Panel):
    bl_idname = "BP_PT_ShaderGeoMasks"
    bl_label = "Curvature, Streaks & Paint"
    bl_space_type = "NODE_EDITOR"
    bl_region_type = "UI"
    bl_category = "Blend Painter"
    bl_options = {"DEFAULT_CLOSED"}
    bl_order = 4

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return _is_object_shader_editor(context) and getattr(context, "active_object", None) is not None

    def draw_header(self, _context: bpy.types.Context) -> None:
        self.layout.label(text="", **icon_kw("bp_masks", "FILTER"))

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        props = get_scene_props(context)
        if props is None:
            return

        pbox = layout.box()
        pbox.label(text="Paint Mask Settings")
        pbox.prop(props, "udim_paint_size", text="Resolution")
        pbox.prop(props, "udim_paint_baking", text="Use UDIM")
        if props.udim_paint_baking:
            pbox.prop(props, "udim_paint_count", text="Tile Count")
        prow = pbox.row(align=True)
        prow.operator("bp.new_painted_mask", text="New Paint Mask", **icon_kw("bp_paint_mask", "BRUSH_DATA")).option = "Painted Mask"
        prow.operator("bp.edit_painted_mask", text="Edit Paint", **icon_kw("bp_paint_edit", "GP_MULTIFRAME_EDITING"))
        draw_paint_display_switcher(pbox, context)

        obj = getattr(context, "active_object", None)
        oprops = get_object_props(obj) if (obj is not None and obj.type == "MESH") else None

        idbox = layout.box()
        idbox.label(text="ID Color Mask", icon="IMAGE_RGB")
        if oprops is not None:
            idbox.prop(oprops, "id_map_image", text="Obj ID Map")
        idbox.prop(props, "id_mask_source_image", text="Default ID")
        idrow = idbox.row(align=True)
        idrow.operator("bp.load_id_map_image", text="Load ID", icon="FILE_FOLDER").target = "OBJECT"
        idrow.operator("bp.add_id_color_mask", text="ID Mask", icon="IMAGE_RGB")
        idrow.operator("bp.pick_id_color_3d", text="Pick 3D", icon="EYEDROPPER")

        wdbox = layout.box()
        wdbox.label(text="Wear & Proximity Dirt", **icon_kw("bp_mask_curvature", "MOD_SMOOTH"))
        wdbox.prop(props, "short_ao_distance")
        wds = wdbox.row(align=True)
        wds.prop(props, "short_ao_size", text="Size")
        wds.prop(props, "short_ao_samples", text="Samples")
        wdbox.prop(props, "short_ao_only_local")
        if oprops is not None:
            wdbox.prop(oprops, "short_ao_image", text="Obj Short AO")
        wda = wdbox.row(align=True)
        wda.operator("bp.bake_short_ao", text="Bake Short AO", icon="RENDER_STILL")
        wda.operator("bp.add_wear_dirt_mask", text="Wear & Dirt", **icon_kw("bp_mask_curvature", "MOD_SMOOTH"))

        cbox = layout.box()
        cbox.label(text="EEVEE Curvature / Cavity")
        draw_live_curvature(cbox, context)
        cbox.prop(props, "curvature_contrast")
        cbox.prop(props, "curvature_smooth_iters")
        cbox.operator("bp.bake_curvature_attrs", text="Bake Curvature Attributes", **icon_kw("bp_mask_curvature", "MOD_SMOOTH"))

        sbox = layout.box()
        sbox.label(text="Streaks Mask")
        sbox.prop(props, "auto_mid")
        sbox.prop(props, "max_ray_distance")
        sbox.prop(props, "angle_threshold")
        sbox.operator("bp.height_gradient", text="Update Streaks", **icon_kw("bp_mask_streaks", "FILE_REFRESH")).refresh = True
