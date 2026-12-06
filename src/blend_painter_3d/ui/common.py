"""Shared UI drawing helpers for 3D Blend Painter."""

from __future__ import annotations

import re
import textwrap

import blf
import bpy

from ..core.context_utils import get_scene_props
from ..core.previews import get_ui_icon_id, icon_kw
from ..core.user_materials import (
    USER_MATERIAL_CATEGORIES,
    filter_user_materials,
    get_user_material_entry,
    scan_user_materials,
)


def draw_live_curvature(layout, context):
    from ..core.curvature import get_live_curvature

    obj = getattr(context, "active_object", None)
    modifier = get_live_curvature(obj)
    if modifier is not None and modifier.show_viewport and modifier.show_render:
        draw_wrapped_label(layout, "Curvature: Live (Modifier)", context, icon="NODETREE")
        inputs = getattr(getattr(modifier, "properties", None), "inputs", None)
        mcol = layout.column(align=True)
        if inputs is not None:
            for item in modifier.node_group.interface.items_tree:
                if (getattr(item, "item_type", "") == "SOCKET" and item.in_out == "INPUT"
                        and item.socket_type != "NodeSocketGeometry"):
                    socket_prop = getattr(inputs, item.identifier, None)
                    if socket_prop is not None and hasattr(socket_prop, "value"):
                        mcol.prop(socket_prop, "value", text=item.name)
        layout.operator("bp.apply_live_curvature", text="Apply Live Curvature", icon="CHECKMARK")
    else:
        layout.operator("bp.live_curvature_modifier", text="Add Live Curvature", icon="NODETREE")
    layout.operator("bp.smart_weathering", text="Smart Weathering", icon="MOD_SMOOTH")


class BP_MT_ChannelViewer(bpy.types.Menu):
    bl_idname = "BP_MT_ChannelViewer"
    bl_label = "View Channel"

    def draw(self, context):
        from ..core.node_viewer import CHANNEL_ITEMS

        props = get_scene_props(context)
        for mode, label, _description in CHANNEL_ITEMS:
            op = self.layout.operator("bp.channel_inspector", text=label)
            op.mode = mode
            op.clip_check = bool(props and props.viewer_clip_check)


def draw_channel_viewer(layout, context):
    from ..core.context_utils import get_active_material
    from ..core.node_viewer import preview_info

    mat = get_active_material(context)
    if mat is None:
        return
    mode, node, output = preview_info(mat)
    props = get_scene_props(context)
    row = layout.row(align=True)
    row.menu("BP_MT_ChannelViewer", icon="HIDE_OFF")
    if props is not None:
        row.prop(props, "viewer_clip_check", toggle=True)
    clip_check = bool(props and props.viewer_clip_check)
    if mode == "SOLO":
        op = layout.operator("bp.solo_node", text=f"Solo: {node}.{output} · Exit", icon="X")
        op.exit_preview = True
        op.clip_check = clip_check
    elif mode:
        op = layout.operator("bp.channel_inspector", text="Exit Channel View", icon="X")
        op.mode = "MATERIAL"
        op.clip_check = clip_check


def draw_preview_switcher(layout: bpy.types.UILayout, context: bpy.types.Context) -> None:
    """Draw segmented EEVEE Fast / Cycles DLSS preview switcher and DLSS controls."""
    scene = context.scene
    props = get_scene_props(context)
    is_cycles = scene.render.engine == "CYCLES"

    box = layout.box()
    row = box.row(align=True)
    row.scale_y = 1.25
    op_eevee = row.operator(
        "bp.switch_preview",
        text="EEVEE Fast",
        **icon_kw("bp_preview_eevee", "SHADING_TEXTURE"),
        depress=not is_cycles,
    )
    op_eevee.mode = "EEVEE"

    op_dlss = row.operator(
        "bp.switch_preview",
        text="Cycles DLSS",
        **icon_kw("bp_preview_dlss", "SHADING_RENDERED"),
        depress=is_cycles,
    )
    op_dlss.mode = "CYCLES_DLSS"

    if is_cycles and props is not None:
        sub = box.column(align=True)
        sub.prop(props, "dlss_upscale_quality", text="DLSS")
        row2 = sub.row(align=True)
        row2.prop(props, "dlss_start_sample", text="Start")
        row2.prop(props, "dlss_preview_samples", text="Samples")

        cycles = scene.cycles
        denoiser = getattr(cycles, "preview_denoiser", "AUTO")
        dev = getattr(cycles, "device", "CPU")
        info_row = sub.row()
        info_row.label(text=f"Active: {dev} / {denoiser}", icon="CHECKMARK")


def draw_mask_favorite_button(
    layout: bpy.types.UILayout,
    mask_id: str,
    icons=None,
    compact: bool = False,
) -> None:
    """Draw an operator button for a configured favorite mask."""
    _ = icons  # Legacy parameter kept for external callers
    if mask_id == "NONE":
        return

    # (op_id, full_label, compact_label, custom_icon, fallback_icon, kwargs)
    mapping = {
        "CURVATURE": ("bp.bake_curvature_attrs", "Curvature (EEVEE)", "Curvature", "bp_mask_curvature", "MOD_SMOOTH", {}),
        "EDGES": ("bp.add_node", "Edges (AO)", "Edges", "bp_mask_edges", "EDGESEL", {"node_name": "Edges"}),
        "CAVITY": ("bp.add_node", "Cavity (AO)", "Cavity", "bp_mask_cavity", "SNAP_PERPENDICULAR", {"node_name": "Cavity"}),
        "ALL_EDGES": ("bp.add_node", "All Edges", "All Edges", "", "MOD_BEVEL", {"node_name": "All Edges"}),
        "PLANE_BORDERS": ("bp.add_node", "Plane Borders", "Borders", "", "PROP_CON", {"node_name": "Plane Borders"}),
        "N_EDGE": ("bp.add_node", "Normal Edge", "Normal Edge", "", "NORMALS_FACE", {"node_name": "Normal Edge"}),
        "SLOPE": ("bp.add_node", "Slope", "Slope", "", "IPO_EASE_IN_OUT", {"node_name": "Slope"}),
        "ALTITUDE": ("bp.add_node", "Altitude", "Altitude", "", "TRIA_UP_BAR", {"node_name": "Altitude"}),
        "STREAKS": ("bp.height_gradient", "Streaks", "Streaks", "bp_mask_streaks", "SEQ_HISTOGRAM", {"refresh": False}),
        "DIRECTIONAL": ("bp.add_node", "Directional", "Direction", "", "EMPTY_SINGLE_ARROW", {"node_name": "Directional Mask"}),
        "LOCAL": ("bp.local_mask", "Local", "Local", "", "PIVOT_CURSOR", {}),
        "COLOR": ("bp.attribute_reader", "Color Mask", "Color Mask", "bp_mask_attribute", "COLOR", {}),
        "ID_MAP": ("bp.add_id_color_mask", "ID Color Mask", "ID Mask", "bp_mask_attribute", "IMAGE_RGB", {}),
        "WEAR_DIRT": ("bp.add_wear_dirt_mask", "Wear & Dirt", "Wear & Dirt", "bp_mask_curvature", "MOD_SMOOTH", {}),
    }

    if mask_id == "PAINT":
        if compact:
            layout.operator("bp.new_painted_mask", text="Paint", **icon_kw("bp_paint_mask", "BRUSH_DATA")).option = "Painted Mask"
            return
        row = layout.row(align=True)
        row.operator("bp.new_painted_mask", text="Paint", **icon_kw("bp_paint_mask", "BRUSH_DATA")).option = "Painted Mask"
        mul_id = get_ui_icon_id("bp_paint_multiply")
        dif_id = get_ui_icon_id("bp_paint_difference")
        if mul_id:
            row.operator("bp.new_painted_mask", text="", icon_value=mul_id).option = "MULTIPLY"
        else:
            row.operator("bp.new_painted_mask", text="×").option = "MULTIPLY"
        if dif_id:
            row.operator("bp.new_painted_mask", text="", icon_value=dif_id).option = "DIFFERENCE"
        else:
            row.operator("bp.new_painted_mask", text="−").option = "DIFFERENCE"
        row.operator("bp.edit_painted_mask", text="", **icon_kw("bp_paint_edit", "GP_MULTIFRAME_EDITING"))
        return

    spec = mapping.get(mask_id)
    if spec is None:
        return
    op_id, full_text, compact_text, custom_icon, fallback_icon, kwargs = spec
    if custom_icon:
        kw = icon_kw(custom_icon, fallback_icon)
    elif compact:
        kw = {}
    else:
        kw = {"icon": fallback_icon} if fallback_icon != "NONE" else {}
    op = layout.operator(op_id, text=compact_text if compact else full_text, **kw)
    for k, v in kwargs.items():
        setattr(op, k, v)


_DELIM_RE = re.compile(r"([_/\-:])")
_EXPORT_FORMAT_LABELS = {"PNG": "PNG", "WEBP": "WebP", "OPEN_EXR": "EXR", "JPEG": "JPEG"}


def _get_wrap_metrics(context: bpy.types.Context | None, has_icon: bool) -> tuple[float, int] | None:
    if context is None:
        return None
    region = getattr(context, "region", None)
    region_w = int(getattr(region, "width", 0) or 0)
    if region_w <= 0:
        return None
    prefs_sys = getattr(getattr(context, "preferences", None), "system", None)
    ui_scale = max(0.5, float(getattr(prefs_sys, "ui_scale", 1.0) or 1.0))
    pad_logical = 34.0 + (20.0 if has_icon else 0.0)
    avail_px = max(24.0, float(region_w) - pad_logical * ui_scale)
    font_px = max(8, int(round(11.0 * ui_scale)))
    return avail_px, font_px


def _split_delim_segments(word: str) -> list[str]:
    raw_parts = _DELIM_RE.split(word)
    segments: list[str] = []
    idx = 0
    while idx < len(raw_parts):
        part = raw_parts[idx]
        if idx + 1 < len(raw_parts) and len(raw_parts[idx + 1]) == 1 and raw_parts[idx + 1] in "_/-:":
            part += raw_parts[idx + 1]
            idx += 2
        else:
            idx += 1
        if part:
            segments.append(part)
    return segments or [word]


def _wrap_by_pixel_width(text: str, avail_px: float, font_px: int) -> list[str]:
    """Wrap text strictly below `avail_px` using blf.dimensions, preferring delimiter breaks."""
    blf.size(0, max(8, font_px))
    if blf.dimensions(0, "M")[0] <= 0.0:
        return []

    def _split_long_word(word: str) -> list[str]:
        parts: list[str] = []
        cur = ""
        for seg in _split_delim_segments(word):
            if cur and blf.dimensions(0, cur + seg)[0] <= avail_px:
                cur += seg
                continue
            if cur:
                parts.append(cur)
                cur = ""
            if blf.dimensions(0, seg)[0] <= avail_px:
                cur = seg
                continue
            for ch in seg:
                cand = cur + ch
                if cur and blf.dimensions(0, cand)[0] > avail_px:
                    parts.append(cur)
                    cur = ch
                else:
                    cur = cand
        if cur:
            parts.append(cur)
        return parts or [word]

    lines: list[str] = []
    cur_line = ""
    for word in text.split():
        cand = word if not cur_line else f"{cur_line} {word}"
        if blf.dimensions(0, cand)[0] <= avail_px:
            cur_line = cand
            continue
        if cur_line:
            lines.append(cur_line)
            cur_line = ""
        if blf.dimensions(0, word)[0] <= avail_px:
            cur_line = word
        else:
            chunks = _split_long_word(word)
            lines.extend(chunks[:-1])
            cur_line = chunks[-1]
    if cur_line:
        lines.append(cur_line)
    return lines


def draw_wrapped_label(
    layout: bpy.types.UILayout,
    text: str,
    context: bpy.types.Context | None = None,
    icon: str = "NONE",
    max_chars: int = 0,
    icon_value: int = 0,
) -> None:
    """Render narrow-panel & HiDPI friendly wrapped lines without clipping."""
    raw = str(text or "").strip()
    if not raw:
        return
    has_icon = bool(icon_value or (icon and icon != "NONE"))
    lines: list[str] = []
    width = int(max_chars)
    if width <= 0:
        metrics = _get_wrap_metrics(context, has_icon)
        if metrics is not None:
            avail_px, font_px = metrics
            try:
                lines = _wrap_by_pixel_width(raw, avail_px, font_px)
            except Exception:
                lines = []
            if not lines:
                prefs_sys = getattr(getattr(context, "preferences", None), "system", None)
                ui_scale = max(0.5, float(getattr(prefs_sys, "ui_scale", 1.0) or 1.0))
                width = max(6, min(68, int((avail_px / ui_scale) // 7.5)))
        else:
            width = 36

    if not lines:
        lines = textwrap.wrap(raw, width=max(6, width), break_long_words=True, break_on_hyphens=False) or [raw]

    col = layout.column(align=True)
    for idx, line in enumerate(lines):
        if idx == 0:
            if icon_value:
                col.label(text=line, icon_value=icon_value)
            else:
                col.label(text=line, icon=icon)
        else:
            col.label(text=line, icon=("BLANK1" if has_icon else "NONE"))


def draw_export_summary_header(
    layout: bpy.types.UILayout,
    context: bpy.types.Context | None,
    map_size: str,
    image_format: str,
    udim_baking: bool,
    udim_count: int,
) -> None:
    """Render the bake export summary cleanly on narrow/HiDPI panels without mid-token splits."""
    fmt_lbl = _EXPORT_FORMAT_LABELS.get(str(image_format), str(image_format))
    udim_tag = f" x{int(udim_count)} UDIM" if udim_baking else ""
    compact = f"Will Export ({map_size}px {fmt_lbl}{udim_tag}):"
    metrics = _get_wrap_metrics(context, has_icon=False)
    if metrics is None:
        layout.label(text=compact)
        return

    avail_px, font_px = metrics
    blf.size(0, max(8, font_px))
    if blf.dimensions(0, "M")[0] <= 0.0 or blf.dimensions(0, compact)[0] <= avail_px:
        layout.label(text=compact)
        return

    draw_wrapped_label(layout, "Will Export:", context, icon="NONE")
    rows: list[tuple[str, ...]] = [
        (f"Size: {map_size}px", f"{map_size}px"),
        (f"Format: {fmt_lbl}", fmt_lbl),
    ]
    if udim_baking:
        cnt = int(udim_count)
        rows.append((f"UDIM: {cnt} tiles", f"UDIM: {cnt}", f"{cnt} UDIM"))

    mcol = layout.column(align=True)
    for variants in rows:
        chosen = next((v for v in variants if blf.dimensions(0, v)[0] <= avail_px), None)
        if chosen is not None:
            mcol.label(text=chosen)
        else:
            draw_wrapped_label(mcol, variants[-1], context, icon="NONE")


def estimate_bake_mb(
    props,
    effective_alpha: bool | None = None,
    effective_alpha_in_color: bool | None = None,
    effective_emission: bool | None = None,
    resolutions: tuple[int, ...] | None = None,
) -> tuple[float, float]:
    """Estimate optimized disk footprint (MB) vs unoptimized RGBA PNG baseline."""
    if resolutions:
        full_px = sum(int(r) * int(r) for r in resolutions)
        gray_px = sum(
            (max(256, int(r) // 2) ** 2) if props.bake_half_res_grayscale else int(r) * int(r) for r in resolutions
        )
    else:
        res = int(props.map_size)
        full_px = res * res
        gray_px = (res // 2) * (res // 2) if props.bake_half_res_grayscale else full_px

    use_alpha = bool(props.bake_make_alpha) if effective_alpha is None else bool(effective_alpha)
    use_em = bool(props.bake_make_emission) if effective_emission is None else bool(effective_emission)
    use_color_alpha = (
        bool(getattr(props, "bake_pack_alpha_in_color", False))
        if effective_alpha_in_color is None
        else bool(effective_alpha_in_color)
    )
    has_color_alpha = bool(props.bake_make_color and use_alpha and use_color_alpha)
    standalone_alpha = bool(use_alpha and not has_color_alpha)
    has_pack = bool(props.bake_combine_channels)
    has_pack_alpha = bool(has_pack and getattr(props, "bake_alpha_channel", "none") != "none")

    rgb_maps = (
        int(props.bake_make_color)
        + int(props.bake_make_normal)
        + int(props.bake_normal_directx)
        + int(use_em)
        + int(has_pack)
    )
    gray_maps = (
        int(props.bake_make_roughness)
        + int(props.bake_make_metallic)
        + int(props.bake_make_ao)
        + int(standalone_alpha)
        + int(props.bake_make_height)
        + int(use_em)  # EmissionStrength
    )

    total_maps = rgb_maps + gray_maps
    if total_maps == 0:
        return (0.0, 0.0)

    tile_mult = max(1, int(props.udim_count)) if getattr(props, "udim_baking", False) else 1

    # Naive RGBA 8-bit PNG baseline at compression=15 (~2.8 bytes/px on noisy procedural normals/color)
    naive_mb = (total_maps * full_px * 2.8 * tile_mult) / (1024.0 * 1024.0)

    fmt = props.bake_image_format
    if fmt == "WEBP":
        rgb_bpp = 0.55 if props.bake_webp_quality < 100 else 1.25
        gray_bpp = 0.25 if props.bake_webp_quality < 100 else 0.55
    elif fmt == "OPEN_EXR":
        rgb_bpp = 2.6 if props.bake_exr_codec == "DWAA" else 4.2
        gray_bpp = 1.0 if props.bake_exr_codec == "DWAA" else 1.8
    elif fmt == "JPEG":
        rgb_bpp = 0.45
        gray_bpp = 0.25
    else:  # PNG
        comp_factor = 1.0 - 0.35 * (props.bake_png_compression / 100.0)
        rgb_bpp = 2.1 * comp_factor
        gray_bpp = 0.72 * comp_factor

    normal_mult = 1.8 if (props.bake_normal_16bit and fmt in {"PNG", "OPEN_EXR"}) else 1.0
    normal_cnt = int(props.bake_make_normal) + int(props.bake_normal_directx)
    extra_rgba = (0.3 if has_color_alpha else 0.0) + (0.3 if has_pack_alpha else 0.0)
    other_rgb_units = max(0.0, float(rgb_maps - normal_cnt) + extra_rgba)

    opt_bytes = (
        (other_rgb_units * full_px * rgb_bpp)
        + (normal_cnt * full_px * rgb_bpp * normal_mult)
        + (gray_maps * gray_px * gray_bpp)
    ) * tile_mult
    return (opt_bytes / (1024.0 * 1024.0), naive_mb)


def draw_user_materials_ui(layout: bpy.types.UILayout, context: bpy.types.Context) -> None:
    """Shared browser/save/apply UI for Saved User Materials in 3D View and Shader Editor."""
    props = get_scene_props(context)
    if props is None:
        return

    layout.prop(props, "user_asset_mode", text="", expand=True)
    layout.operator("bp.register_asset_library", text="Sync to Asset Browser", icon="ASSET_MANAGER")
    if props.user_asset_mode == "LAYER_PRESETS":
        from ..core.layer_presets import get_layer_preset_items

        top = layout.row(align=True)
        top.scale_y = 1.25
        top.operator("bp.save_layer_preset", text="Save Selected Layer", **icon_kw("bp_save_material", "FILE_TICK"))
        top.operator("bp.refresh_user_materials", text="", icon="FILE_REFRESH")
        top.operator("bp.open_user_materials_folder", text="", icon="FILE_FOLDER")
        srow = layout.row(align=True)
        srow.prop(props, "user_layer_search", text="", icon="VIEWZOOM", placeholder="Search saved layers...")
        if props.user_layer_search:
            srow.operator("bp.clear_user_material_search", text="", icon="X")
        items = get_layer_preset_items(props, context)
        if items[0][0] == "__NONE__":
            msg = "No saved layers match filter" if props.user_layer_search else "No saved layers yet"
            draw_wrapped_label(layout, msg, context, icon="INFO")
            return
        layout.template_icon_view(props, "user_layer_active_item", show_labels=True, scale=5.0, scale_popup=4.5)
        valid_ids = {it[0] for it in items}
        active = props.user_layer_active_item if props.user_layer_active_item in valid_ids else items[0][0]
        arow = layout.row(align=True)
        arow.scale_y = 1.2
        arow.operator("bp.load_layer_preset", text="Insert", icon="APPEND_BLEND").item_id = active
        unpack_op = arow.operator("bp.load_layer_preset", text="Unpack", icon="NODE")
        unpack_op.item_id = active
        unpack_op.unpack = True
        arow.operator("bp.delete_layer_preset", text="", icon="TRASH").item_id = active
        return

    top = layout.row(align=True)
    top.scale_y = 1.25
    top.operator("bp.save_user_material", text="Save Active Material", **icon_kw("bp_save_material", "FILE_TICK"))
    top.operator("bp.refresh_user_materials", text="", icon="FILE_REFRESH")
    top.operator("bp.open_user_materials_folder", text="", icon="FILE_FOLDER")

    srow = layout.row(align=True)
    srow.prop(props, "user_mat_search", text="", icon="VIEWZOOM", placeholder="Search saved materials...")
    if props.user_mat_search:
        srow.operator("bp.clear_user_material_search", text="", icon="X")
    layout.prop(props, "user_mat_category", text="")

    all_entries = scan_user_materials(context)
    if not all_entries:
        empty = layout.box()
        empty.label(text="No saved materials yet", icon="INFO")
        draw_wrapped_label(empty, "Click 'Save Active Material' to keep shaders & textures.", context, icon="NONE")
        return

    filtered = filter_user_materials(context)
    if not filtered:
        empty = layout.box()
        empty.label(text="No saved materials match filter", icon="VIEWZOOM")
        return

    layout.template_icon_view(
        props,
        "user_mat_active_item",
        show_labels=True,
        scale=5.0,
        scale_popup=4.5,
    )

    slug = props.user_mat_active_item
    entry = next((e for e in filtered if e.slug == slug), filtered[0])

    cat_map = dict(USER_MATERIAL_CATEGORIES)
    cat_lbl = cat_map.get(entry.category, entry.category)
    alpha_tag = " | Alpha" if entry.has_alpha else ""
    ibox = layout.box()
    ibox.label(text=f"{cat_lbl} | {entry.node_count} nodes{alpha_tag}")
    if entry.tags:
        draw_wrapped_label(ibox, f"Tags: {', '.join(entry.tags)}", context, icon="BOOKMARKS")

    arow = layout.row(align=True)
    arow.scale_y = 1.2
    op_apply = arow.operator("bp.load_user_material", text="Apply", **icon_kw("bp_apply_material", "MATERIAL"))
    op_apply.item_id = entry.slug
    op_apply.mode = "ASSIGN"
    op_append = arow.operator("bp.load_user_material", text="Append", **icon_kw("bp_append_material", "APPEND_BLEND"))
    op_append.item_id = entry.slug
    op_append.mode = "APPEND"
    op_del = arow.operator("bp.delete_user_material", text="", icon="TRASH")
    op_del.item_id = entry.slug


def draw_paint_display_switcher(layout: bpy.types.UILayout, context: bpy.types.Context) -> None:
    """Shared Texture Paint display switcher (Final Material <-> B&W Mask) preserving target."""
    from ..core import paint_masks

    can_toggle, cur_mode, target_img, _pnode = paint_masks.get_paint_display_state(context)
    obj = getattr(context, "active_object", None)
    in_paint = bool(obj is not None and obj.type == "MESH" and obj.mode == "TEXTURE_PAINT")

    box = layout.box()
    box.label(text="Paint Display (Alt+M)", icon="SHADING_RENDERED")
    row = box.row(align=True)
    row.scale_y = 1.2
    row.enabled = can_toggle

    op_mat = row.operator(
        "bp.toggle_paint_display",
        text="Final Material",
        icon="MATERIAL",
        depress=bool(can_toggle and cur_mode == "MATERIAL"),
    )
    op_mat.mode = "MATERIAL"

    op_msk = row.operator(
        "bp.toggle_paint_display",
        text="Mask (B&W)",
        icon="SHADING_TEXTURE",
        depress=bool(can_toggle and cur_mode == "MASK"),
    )
    op_msk.mode = "MASK"

    if target_img is not None:
        draw_wrapped_label(box, f"Target: {target_img.name}", context, icon="IMAGE_DATA")
    elif in_paint:
        draw_wrapped_label(box, "Select a Painted Mask or texture slot to toggle", context, icon="INFO")
    else:
        draw_wrapped_label(box, "Switch view while in Texture Paint (Alt+M)", context, icon="INFO")
