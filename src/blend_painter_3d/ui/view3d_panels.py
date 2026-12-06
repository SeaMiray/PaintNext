"""Refreshed 3D Viewport N-Panels (Preview, Fast PBR Baker, Decal Projectors)."""

from __future__ import annotations

import bpy
from bpy.types import Panel

from ..core.baker import get_bake_preview_info, get_baked_toggle_status
from ..core.context_utils import get_object_props, get_scene_props
from ..core.decal_engine import get_decal_collection
from ..core.previews import icon_kw
from .common import (
    draw_channel_viewer,
    draw_live_curvature,
    draw_export_summary_header,
    draw_paint_display_switcher,
    draw_preview_switcher,
    draw_user_materials_ui,
    draw_wrapped_label,
    estimate_bake_mb,
)


class BP_PT_View3DPreview(Panel):
    bl_idname = "BP_PT_View3DPreview"
    bl_label = "Viewport & DLSS Preview"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Blend Painter"
    bl_order = 0

    def draw_header(self, _context: bpy.types.Context) -> None:
        self.layout.label(text="", **icon_kw("bp_logo", "SHADING_TEXTURE"))

    def draw(self, context: bpy.types.Context) -> None:
        props = get_scene_props(context)
        if props is not None and props.is_baking:
            self.layout.enabled = False
        draw_preview_switcher(self.layout, context)
        draw_channel_viewer(self.layout, context)


class BP_PT_View3DBaker(Panel):
    bl_idname = "BP_PT_View3DBaker"
    bl_label = "Fast PBR Baker"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Blend Painter"
    bl_order = 1

    def draw_header(self, _context: bpy.types.Context) -> None:
        self.layout.label(text="", **icon_kw("bp_baker", "RENDER_STILL"))

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        props = get_scene_props(context)
        if props is None:
            return

        if props.is_baking:
            box = layout.box()
            box.label(text="Bake in progress...", **icon_kw("bp_baker", "RENDER_STILL"))
            if props.bake_loading:
                box.progress(factor=props.bake_progress, type="BAR", text="")
                draw_wrapped_label(box, props.bake_message, context)
            if bpy.ops.bp.cancel_bake.poll():
                box.operator("bp.cancel_bake", text="Cancel Bake", icon="CANCEL")
            else:
                box.operator("bp.reset_baking", text="Reset Bake State", icon="CANCEL")
            return

        if props.baking_error:
            box = layout.box()
            box.alert = True
            box.label(text="Bake Error", icon="ERROR")
            draw_wrapped_label(box, props.baking_error, context, icon="NONE")
            box.operator("bp.reset_baking", text="Clear Error", icon="X")

        info = get_bake_preview_info(context, from_ui=True)

        # 0. Game Engine Export Preset & Auto Shader Detection
        ebox = layout.box()
        ebox.label(text="Game Engine Export Preset")
        erow = ebox.row(align=True)
        erow.prop(props, "bake_engine_preset", text="")
        op_preset = erow.operator("bp.apply_bake_preset", text="Auto-Setup", icon="AUTO")
        op_preset.use_scene_preset = True
        ebox.prop(props, "bake_auto_detect_alpha")

        if info.has_detection_targets:
            feats = info.features
            status_parts: list[str] = []
            if feats.has_alpha:
                first_a = feats.alpha_reasons[0] if feats.alpha_reasons else "Alpha"
                status_parts.append(f"Alpha ({first_a})")
            if feats.has_emission:
                status_parts.append("Emission")
            status_txt = f"Detected: {' + '.join(status_parts)}" if status_parts else "Detected: Opaque PBR"
            draw_wrapped_label(ebox, status_txt, context, icon="INFO" if status_parts else "CHECKMARK")
            if feats.unsupported_shaders:
                draw_wrapped_label(
                    ebox,
                    f"Unsupported for bake: {', '.join(feats.unsupported_shaders)}",
                    context,
                    icon="ERROR",
                )

        # 1. Output & Format Native Panel (zero Undo history pollution)
        hdr, body = layout.panel("bp_bake_output", default_closed=False)
        hdr.label(text="Output & Size Optimization")
        if body is not None:
            col = body.column(align=True)
            rrow = col.row(align=True)
            rrow.prop(props, "map_size")
            body.prop(props, "bake_target_texel_density")
            body.prop(props, "bake_per_object_auto_res")
            rrow.operator("bp.auto_optimize_resolution", text="", icon="AUTO")
            col.prop(props, "bake_half_res_grayscale")
            col.prop(props, "bake_margin")
            col.separator()
            col.prop(props, "bake_image_format")
            if props.bake_image_format == "PNG":
                col.prop(props, "bake_png_compression")
            elif props.bake_image_format in {"WEBP", "JPEG"}:
                col.prop(props, "bake_webp_quality")
            elif props.bake_image_format == "OPEN_EXR":
                col.prop(props, "bake_exr_codec")
            col.prop(props, "bake_normal_16bit")
            col.prop(props, "bake_custom_colorspace")
            col.separator()
            drow = col.row(align=True)
            drow.prop(props, "bake_output_dir")
            drow.operator("bp.open_bake_output_folder", text="", icon="FILE_FOLDER")
            col.prop(props, "bake_name_template")

            est_opt, est_naive = estimate_bake_mb(
                props,
                effective_alpha=info.effective_alpha,
                effective_alpha_in_color=info.effective_alpha_in_color,
                effective_emission=info.effective_emission,
                resolutions=info.planned_resolutions or None,
            )
            if est_naive > 0.0:
                draw_wrapped_label(body, f"Est. Disk: ~{est_opt:.1f} MB (vs ~{est_naive:.0f} MB RGBA)", context, icon="NONE")

        # 2. Maps & Samples Native Panel
        hdr, body = layout.panel("bp_bake_maps", default_closed=False)
        hdr.label(text="Maps & Samples")
        if body is not None:
            grid = body.grid_flow(columns=2, even_columns=True, align=True)
            grid.prop(props, "bake_make_color", toggle=True)
            grid.prop(props, "bake_make_metallic", toggle=True)
            grid.prop(props, "bake_make_roughness", toggle=True)
            grid.prop(props, "bake_make_normal", toggle=True)
            grid.prop(props, "bake_normal_directx", toggle=True)
            grid.prop(props, "bake_make_ao", toggle=True)
            grid.prop(props, "bake_make_height", toggle=True)
            if (props.bake_make_normal or props.bake_normal_directx) and not props.bake_make_selected_to_active:
                body.prop(props, "bake_bevel_normal")
                if props.bake_bevel_normal:
                    body.prop(props, "bake_bevel_radius")
                    body.prop(props, "bake_bevel_samples")

            if not info.auto_managed:
                grid.prop(props, "bake_make_emission", toggle=True)
                grid.prop(props, "bake_make_alpha", toggle=True)
                if props.bake_make_alpha and props.bake_make_color:
                    body.prop(props, "bake_pack_alpha_in_color")
            else:
                abox = body.box()
                abox.active = False
                abox.label(text="Auto-Managed by Preset", icon="LOCKED")
                arow = abox.grid_flow(columns=2, even_columns=True, align=True)
                a_txt = (
                    "Alpha: ON (RGBA)"
                    if info.effective_alpha_in_color
                    else ("Alpha: ON (Loose)" if info.effective_alpha else "Alpha: OFF")
                )
                e_txt = "Emission: ON" if info.effective_emission else "Emission: OFF"
                arow.label(text=a_txt)
                arow.label(text=e_txt)

            ao_in_pack = bool(
                props.bake_combine_channels
                and "ao"
                in (
                    props.bake_red_channel,
                    props.bake_green_channel,
                    props.bake_blue_channel,
                    props.bake_alpha_channel,
                )
            )
            need_ao_samples = bool(props.bake_make_ao or ao_in_pack)
            srow = body.row(align=True)
            srow.prop(props, "bake_samples_data", text="Data Samples")
            if need_ao_samples:
                srow.prop(props, "bake_samples_ao", text="AO")
                body.prop(props, "bake_denoise_ao")

            body.prop(props, "bake_in_image")
            body.prop(props, "bake_auto_set")
            body.prop(props, "bake_consolidate_slots")
            body.prop(props, "bake_gltf_export_ready")

        # 3. Channel Packing (ORM / MaskMap) Native Panel
        hdr, body = layout.panel("bp_bake_pack", default_closed=True)
        pack_title = "Channel Packing (Active)" if props.bake_combine_channels else "Channel Packing (ORM / MaskMap)"
        hdr.label(text=pack_title)
        if body is not None:
            col = body.column(align=True)
            col.prop(props, "bake_combine_channels")
            if props.bake_combine_channels:
                col.prop(props, "bake_red_channel")
                col.prop(props, "bake_green_channel")
                col.prop(props, "bake_blue_channel")
                col.prop(props, "bake_alpha_channel")

        # 4. Speed Optimizations Native Panel
        hdr, body = layout.panel("bp_bake_speed", default_closed=True)
        hdr.label(text="Speed Optimizations")
        if body is not None:
            col = body.column(align=True)
            col.prop(props, "bake_use_gpu")
            col.prop(props, "bake_normal_isolate")
            col.prop(props, "bake_precache_ao_bevel")
            col.prop(props, "bake_eval_live_caches")
            col.prop(props, "bake_zero_bounces")

        # 5. High-to-Low Poly Native Panel
        hdr, body = layout.panel("bp_bake_highlow", default_closed=True)
        hl_title = "High-to-Low Poly (ON)" if props.bake_make_selected_to_active else "High-to-Low Poly"
        hdr.label(text=hl_title)
        if body is not None:
            col = body.column(align=True)
            col.prop(props, "bake_make_selected_to_active")
            if props.bake_make_selected_to_active:
                col.prop(props, "bake_use_cage")
                if props.bake_use_cage:
                    col.prop(props, "bake_cage_object")
                col.prop(props, "bake_make_selected_to_active_extrusion")
                col.prop(props, "bake_ray_distance")

        # 6. Bake UDIM Native Panel (Paint Mask UDIM lives cleanly in BP_PT_View3DPaintMasks)
        hdr, body = layout.panel("bp_bake_udim", default_closed=True)
        udim_title = f"UDIM ({props.udim_count} tiles)" if props.udim_baking else "UDIM"
        hdr.label(text=udim_title)
        if body is not None:
            col = body.column(align=True)
            col.prop(props, "udim_baking")
            if props.udim_baking:
                col.prop(props, "udim_count")

        # 7. Output Preview Card
        if info.output_labels:
            pbox = layout.box()
            summary_size = props.map_size
            if props.bake_per_object_auto_res and info.planned_resolutions:
                low, high = min(info.planned_resolutions), max(info.planned_resolutions)
                summary_size = str(low) if low == high else f"{low}-{high}"
            draw_export_summary_header(
                pbox,
                context,
                summary_size,
                props.bake_image_format,
                props.udim_baking,
                props.udim_count,
            )
            pcol = pbox.column(align=True)
            for lbl in info.output_labels:
                draw_wrapped_label(pcol, f"- {lbl}", context, icon="NONE")

        # 8. Pre-flight Readiness Alert & Action Bar
        if not info.ready and info.blocking_issues:
            wbox = layout.box()
            wbox.alert = True
            for msg in info.blocking_issues:
                draw_wrapped_label(wbox, msg, context, icon="ERROR")

        bake_col = layout.column(align=True)
        bake_col.scale_y = 1.4
        bake_col.enabled = info.ready
        bake_col.operator_context = "INVOKE_DEFAULT"
        bake_col.operator("bp.bake_pbr", text="Bake PBR Maps", **icon_kw("bp_baker", "RENDER_STILL"))

        can_toggle, is_baked_active = get_baked_toggle_status(getattr(context, "active_object", None), context)
        sw_col = layout.column(align=True)
        sw_col.scale_y = 1.1
        sw_col.enabled = can_toggle
        if is_baked_active:
            sw_txt = "Baked (Switch to Procedural)"
        elif can_toggle:
            sw_txt = "Procedural (Switch to Baked)"
        else:
            sw_txt = "Switch: Procedural / Baked"
        sw_col.operator(
            "bp.toggle_baked_material",
            text=sw_txt,
            **icon_kw("bp_bake_toggle", "MATERIAL"),
            depress=is_baked_active,
        )


class BP_PT_View3DDecals(Panel):
    bl_idname = "BP_PT_View3DDecals"
    bl_label = "Decal Projectors"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Blend Painter"
    bl_options = {"DEFAULT_CLOSED"}
    bl_order = 2

    def draw_header(self, _context: bpy.types.Context) -> None:
        self.layout.label(text="", **icon_kw("bp_decal", "IMAGE_DATA"))

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        props = get_scene_props(context)
        if props is not None and props.is_baking:
            layout.enabled = False

        if props is not None:
            dbox = layout.box()
            dbox.label(text="New Decal Defaults")
            dbox.prop(props, "decal_default_facing")
            dbox.prop(props, "decal_default_angle_limit")
            dbox.prop(props, "decal_default_depth")

        qbox = layout.box()
        qbox.label(text="Quick Decal Actions")
        qgrid = qbox.grid_flow(columns=2, even_columns=True, align=True)
        for mode_id, lbl, c_ico, f_ico in (
            ("BASIC", "Basic", "bp_decal", "IMAGE_DATA"),
            ("WORN", "Worn", "bp_decal_worn", "LIBRARY_DATA_BROKEN"),
            ("NORMAL", "Normal", "bp_decal_normal", "ORIENTATION_NORMAL"),
            ("PBR", "PBR", "bp_decal_pbr", "SHADING_TEXTURE"),
        ):
            qgrid.operator("bp.new_decal", text=lbl, **icon_kw(c_ico, f_ico)).mode = mode_id
        qbox.operator("bp.sync_decals", text="Sync Projectors", icon="UV_SYNC_SELECT")
        qbox.operator("bp.place_decal_modal", text="Re-Place on Surface", icon="ORIENTATION_NORMAL")

        col = get_decal_collection(getattr(context, "scene", None))
        if col is None or len(col.objects) == 0:
            draw_wrapped_label(layout, "No decal projectors in BP_Decals", context, icon="INFO")
            return

        box = layout.box()
        hdr = box.row(align=True)
        hdr.label(text=f"BP_Decals ({len(col.objects)})", icon="OUTLINER_COLLECTION")
        vis_all = hdr.operator(
            "bp.toggle_decal_visibility",
            text="",
            icon="HIDE_ON" if col.hide_viewport else "HIDE_OFF",
        )
        vis_all.empty_name = ""

        objs_list = list(col.objects)
        vl_objs = getattr(getattr(context, "view_layer", None), "objects", None)
        for obj in objs_list[:20]:
            row = box.row(align=True)
            op_sel = row.operator("bp.select_decal_node", text=obj.name, icon="OUTLINER_OB_EMPTY")
            op_sel.empty_name = obj.name
            row.operator("bp.place_decal_modal", text="", icon="ORIENTATION_NORMAL").empty_name = obj.name
            is_obj_hidden = (
                obj.hide_get()
                if (vl_objs is not None and obj.name in vl_objs)
                else obj.hide_viewport
            )
            vis_op = row.operator(
                "bp.toggle_decal_visibility",
                text="",
                icon="HIDE_ON" if is_obj_hidden else "HIDE_OFF",
            )
            vis_op.empty_name = obj.name
        if len(objs_list) > 20:
            box.label(text=f"... and {len(objs_list) - 20} more projectors", icon="THREE_DOTS")


class BP_PT_View3DPaintMasks(Panel):
    bl_idname = "BP_PT_View3DPaintMasks"
    bl_label = "Paint Masks"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Blend Painter"
    bl_options = {"DEFAULT_CLOSED"}
    bl_order = 3

    def draw_header(self, _context: bpy.types.Context) -> None:
        self.layout.label(text="", **icon_kw("bp_paint_mask", "BRUSH_DATA"))

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        props = get_scene_props(context)
        if props is None:
            return
        if props.is_baking:
            layout.enabled = False

        box = layout.box()
        box.label(text="Paint Mask Settings")
        box.prop(props, "udim_paint_size", text="Paint Res")
        box.prop(props, "udim_paint_baking", text="Paint UDIM")
        if props.udim_paint_baking:
            box.prop(props, "udim_paint_count", text="Paint Tiles")

        row = layout.row(align=True)
        row.scale_y = 1.2
        row.operator("bp.new_painted_mask", text="New Paint Mask", **icon_kw("bp_paint_mask", "BRUSH_DATA")).option = "Painted Mask"
        row.operator("bp.edit_painted_mask", text="Edit Paint", **icon_kw("bp_paint_edit", "GP_MULTIFRAME_EDITING"))
        draw_paint_display_switcher(layout, context)


class BP_PT_View3DMasks(Panel):
    bl_idname = "BP_PT_View3DMasks"
    bl_label = "ID & Wear Masks"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Blend Painter"
    bl_options = {"DEFAULT_CLOSED"}
    bl_order = 4

    def draw_header(self, _context: bpy.types.Context) -> None:
        self.layout.label(text="", **icon_kw("bp_masks", "FILTER"))

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        props = get_scene_props(context)
        if props is None:
            return
        if props.is_baking:
            layout.enabled = False
        obj = getattr(context, "active_object", None)
        oprops = get_object_props(obj) if (obj is not None and obj.type == "MESH") else None

        ibox = layout.box()
        ibox.label(text="ID Color Mask", icon="IMAGE_RGB")
        if oprops is not None:
            ibox.prop(oprops, "id_map_image", text="Obj ID Map")
        ibox.prop(props, "id_mask_source_image", text="Default ID")
        irow = ibox.row(align=True)
        irow.operator("bp.load_id_map_image", text="Load ID", icon="FILE_FOLDER").target = "OBJECT"
        irow.operator("bp.add_id_color_mask", text="ID Mask", icon="IMAGE_RGB")
        irow2 = ibox.row(align=True)
        irow2.operator("bp.pick_id_color_3d", text="Pick 3D", icon="EYEDROPPER")
        irow2.operator("bp.sync_id_masks", text="Sync", icon="FILE_REFRESH")

        wbox = layout.box()
        wbox.label(text="Wear & Proximity Dirt", **icon_kw("bp_mask_curvature", "MOD_SMOOTH"))
        wbox.prop(props, "short_ao_distance")
        wrow = wbox.row(align=True)
        wrow.prop(props, "short_ao_size", text="Size")
        wrow.prop(props, "short_ao_samples", text="Samples")
        wbox.prop(props, "short_ao_only_local")
        if oprops is not None:
            wbox.prop(oprops, "short_ao_image", text="Obj Short AO")
        wact = wbox.row(align=True)
        wact.operator("bp.bake_short_ao", text="Bake Short AO", icon="RENDER_STILL")
        wact.operator("bp.bake_curvature_attrs", text="Curvature", **icon_kw("bp_mask_curvature", "MOD_SMOOTH"))
        wbox.operator("bp.add_wear_dirt_mask", text="Add Wear & Dirt", **icon_kw("bp_mask_curvature", "MOD_SMOOTH"))
        draw_live_curvature(wbox, context)


class BP_PT_View3DModeling(Panel):
    bl_idname = "BP_PT_View3DModeling"
    bl_label = "Bevel Tools"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Blend Painter"
    bl_order = 5

    def draw_header(self, _context: bpy.types.Context) -> None:
        self.layout.label(text="", **icon_kw("bp_repair_bevel", "MOD_BEVEL"))

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        props = get_scene_props(context)
        if props is not None and props.is_baking:
            layout.enabled = False
        box = layout.box()
        box.label(text="Edit Mode Bevel Repair")
        col = box.column(align=True)
        col.scale_y = 1.3
        col.operator("bp.repair_bevel", text="Repair Bevel (Y)", **icon_kw("bp_repair_bevel", "MOD_BEVEL"))

        obj = getattr(context, "active_object", None)
        if obj is None or obj.type != "MESH" or obj.mode != "EDIT":
            draw_wrapped_label(box, "Switch to Mesh Edit Mode and select bevel/inset", context, icon="INFO")
        else:
            draw_wrapped_label(box, "Drag: Width | Wheel: Roundness | C: Clamp | M: Merge", context, icon="INFO")


class BP_PT_View3DUserMaterials(Panel):
    bl_idname = "BP_PT_View3DUserMaterials"
    bl_label = "Saved Materials"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Blend Painter"
    bl_options = {"DEFAULT_CLOSED"}
    bl_order = 6

    def draw_header(self, _context: bpy.types.Context) -> None:
        self.layout.label(text="", **icon_kw("bp_saved_materials", "MATERIAL"))

    def draw(self, context: bpy.types.Context) -> None:
        props = get_scene_props(context)
        if props is not None and props.is_baking:
            self.layout.enabled = False
        draw_user_materials_ui(self.layout, context)


def draw_paint_display_tool_header(self, context: bpy.types.Context) -> None:
    """Compact Final Material / Mask display toggle shown in 3D View Tool Header during Texture Paint."""
    if getattr(context, "mode", "") != "PAINT_TEXTURE":
        return
    from ..core import paint_masks

    can_toggle, cur_mode, _img, _node = paint_masks.get_paint_display_state(context)
    if not can_toggle:
        return
    row = self.layout.row(align=True)
    op_mat = row.operator(
        "bp.toggle_paint_display",
        text="Material",
        icon="MATERIAL",
        depress=(cur_mode == "MATERIAL"),
    )
    op_mat.mode = "MATERIAL"
    op_msk = row.operator(
        "bp.toggle_paint_display",
        text="Mask",
        icon="SHADING_TEXTURE",
        depress=(cur_mode == "MASK"),
    )
    op_msk.mode = "MASK"
