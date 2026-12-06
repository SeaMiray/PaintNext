"""Mask, mesh attribute, curvature, streaks, ID map, wear/dirt, and paint mask operators."""

from __future__ import annotations

import json
import math

import bpy
from bpy.props import (
    BoolProperty,
    CollectionProperty,
    EnumProperty,
    FloatVectorProperty,
    StringProperty,
)
from bpy.types import Operator

from ..properties import BPIDColorItem

_ACTIVE_ID_PICKERS: list["BP_OT_PickIDColor3D"] = []


def cancel_active_id_pickers() -> None:
    """Release cached samples and clear header text for any active 3D ID Color Picker modal."""
    ctx = getattr(bpy, "context", None)
    for op in list(_ACTIVE_ID_PICKERS):
        try:
            op.cancel(ctx)
        except (ReferenceError, RuntimeError):
            pass
    _ACTIVE_ID_PICKERS.clear()


class BP_OT_AddAttributeMask(Operator):
    """Add a compact BP Attribute Mask node pre-configured for the chosen attribute"""

    bl_idname = "bp.add_attribute_mask"
    bl_label = "Add Attribute Mask"
    bl_options = {"REGISTER", "UNDO"}

    attribute_name: StringProperty(default="", options={"SKIP_SAVE"})

    def execute(self, context: bpy.types.Context) -> set[str]:
        from ..core import node_builders

        node = node_builders.spawn_attribute_mask(context, self.attribute_name)
        return {"FINISHED"} if node is not None else {"CANCELLED"}


class BP_OT_BakeCurvatureAttrs(Operator):
    """Bake fast EEVEE-compatible convex edge & concave cavity attributes onto mesh"""

    bl_idname = "bp.bake_curvature_attrs"
    bl_label = "Bake EEVEE Curvature"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        obj = getattr(context, "active_object", None)
        return obj is not None and obj.type == "MESH" and obj.data is not None and obj.data.library is None

    def execute(self, context: bpy.types.Context) -> set[str]:
        from ..core import curvature

        obj = context.active_object
        curvature.bake_curvature_for_context(context, obj)
        return {"FINISHED"}


class BP_OT_HeightGradient(Operator):
    """Generate/update geometry-based Streaks attributes (non-destructive to UV seams)"""

    bl_idname = "bp.height_gradient"
    bl_label = "Streaks Mask"
    bl_options = {"REGISTER", "UNDO"}

    refresh: BoolProperty(default=False, options={"SKIP_SAVE"})

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        obj = getattr(context, "active_object", None)
        return (
            obj is not None
            and obj.type == "MESH"
            and obj.data is not None
            and obj.data.library is None
            and obj.mode == "OBJECT"
        )

    def execute(self, context: bpy.types.Context) -> set[str]:
        from ..core import streaks

        streaks.generate_streaks(context, context.active_object, insert_node=not self.refresh)
        return {"FINISHED"}


class BP_OT_AttributeReader(Operator):
    """Generate multi-mask node from unique vertex/color attribute values"""

    bl_idname = "bp.attribute_reader"
    bl_label = "Color Mask Reader"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        obj = getattr(context, "active_object", None)
        return obj is not None and obj.type == "MESH" and obj.mode == "OBJECT"

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        from ..core import color_attributes

        ok = color_attributes.build_or_update_color_mask(context, update_existing=event.shift)
        return {"FINISHED"} if ok else {"CANCELLED"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        from ..core import color_attributes

        ok = color_attributes.build_or_update_color_mask(context, update_existing=False)
        return {"FINISHED"} if ok else {"CANCELLED"}


class BP_OT_LocalMask(Operator):
    """Add a 3D spherical/box local mask driven by a projector Empty"""

    bl_idname = "bp.local_mask"
    bl_label = "Local Mask"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        from ..core import decal_engine

        ok = decal_engine.create_local_mask(context)
        return {"FINISHED"} if ok else {"CANCELLED"}


class BP_OT_NewPaintedMask(Operator):
    """Create a painted image mask and enter Texture Paint mode"""

    bl_idname = "bp.new_painted_mask"
    bl_label = "Paint Mask"
    bl_options = {"REGISTER", "UNDO"}

    option: StringProperty(default="Painted Mask", options={"SKIP_SAVE"})

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        obj = getattr(context, "active_object", None)
        return obj is not None and obj.type == "MESH"

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        return context.window_manager.invoke_props_dialog(self, width=300)

    def draw(self, context: bpy.types.Context) -> None:
        from ..core.context_utils import get_scene_props

        props = get_scene_props(context)
        if props is None:
            return
        col = self.layout.column(align=True)
        col.prop(props, "udim_paint_size", text="Resolution")
        col.prop(props, "udim_paint_baking", text="Use UDIM Tiles")
        if props.udim_paint_baking:
            col.prop(props, "udim_paint_count", text="Tile Count")

    def execute(self, context: bpy.types.Context) -> set[str]:
        from ..core import paint_masks

        ok = paint_masks.create_painted_mask(context, mode=self.option)
        return {"FINISHED"} if ok else {"CANCELLED"}


class BP_OT_EditPaintedMask(Operator):
    """Switch Texture Paint slot to the selected Painted Mask node"""

    bl_idname = "bp.edit_painted_mask"
    bl_label = "Edit Paint Mask"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        obj = getattr(context, "active_object", None)
        return obj is not None and obj.type == "MESH"

    def execute(self, context: bpy.types.Context) -> set[str]:
        from ..core import paint_masks

        ok = paint_masks.edit_painted_mask(context)
        return {"FINISHED"} if ok else {"CANCELLED"}


class BP_OT_TogglePaintDisplay(Operator):
    """Toggle Texture Paint display between Final Material and B&W Mask while preserving paint target"""

    bl_idname = "bp.toggle_paint_display"
    bl_label = "Toggle Paint Display"
    bl_options = {"REGISTER", "UNDO"}

    mode: EnumProperty(
        name="Display Mode",
        items=(
            ("TOGGLE", "Toggle", "Switch between Final Material and Mask preview"),
            ("MATERIAL", "Final Material", "Preview the full shaded material while painting"),
            ("MASK", "Mask (B&W)", "Preview the painted mask image directly"),
        ),
        default="TOGGLE",
        options={"SKIP_SAVE"},
    )

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        from ..core.context_utils import get_active_material

        obj = getattr(context, "active_object", None)
        return bool(
            obj is not None
            and obj.type == "MESH"
            and obj.mode == "TEXTURE_PAINT"
            and get_active_material(context) is not None
        )

    def execute(self, context: bpy.types.Context) -> set[str]:
        from ..core import paint_masks

        if self.mode == "TOGGLE":
            next_mode = paint_masks.toggle_paint_display(context)
            ok = next_mode is not None
        else:
            ok = paint_masks.set_paint_display_mode(context, self.mode)
        if not ok:
            self.report({"INFO"}, "No active Painted Mask target to display")
            return {"CANCELLED"}

        screen = getattr(context, "screen", None)
        if screen is not None:
            for area in screen.areas:
                if area.type in {"VIEW_3D", "NODE_EDITOR"}:
                    area.tag_redraw()
        return {"FINISHED"}


class BP_OT_AddIDColorMask(Operator):
    """Create or update a BP ID Mask by choosing colors from an ID Map image"""

    bl_idname = "bp.add_id_color_mask"
    bl_label = "ID Color Mask"
    bl_options = {"REGISTER", "UNDO"}

    palette_items: CollectionProperty(type=BPIDColorItem)
    image_name: StringProperty(default="", options={"SKIP_SAVE"})
    update_existing: BoolProperty(default=False, options={"SKIP_SAVE"})
    extract_all: BoolProperty(default=False, options={"SKIP_SAVE"})
    colors_json: StringProperty(default="", options={"SKIP_SAVE"})

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        from ..core.context_utils import get_active_material

        return get_active_material(context) is not None

    def _resolve_source_image(self, context: bpy.types.Context) -> tuple[bpy.types.Image | None, str]:
        from ..core import id_masks
        from ..core.context_utils import get_active_material, get_edit_node_tree

        if self.image_name:
            im = bpy.data.images.get(self.image_name)
            if im is not None:
                return (im, "EXPLICIT")

        obj = getattr(context, "active_object", None)
        mat = get_active_material(context)
        tree = get_edit_node_tree(context, allow_linked=True) or (mat.node_tree if mat else None)
        active_node = tree.nodes.active if (tree is not None and id_masks.is_id_mask_node(tree.nodes.active)) else None
        return id_masks.resolve_id_image_source(obj, node=active_node, context=context)

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        from ..core import id_masks

        if event.shift:
            self.update_existing = True

        self.palette_items.clear()
        img, _src_kind = self._resolve_source_image(context)
        if img is not None:
            palette = id_masks.extract_id_palette(img)
            for idx, (col, cov) in enumerate(palette):
                item = self.palette_items.add()
                item.color = col
                item.coverage = float(cov)
                item.selected = idx == 0 and not self.update_existing
        return context.window_manager.invoke_props_dialog(self, width=320)

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        img, _src_kind = self._resolve_source_image(context)
        if img is not None:
            layout.label(text=f"Source: {img.name}", icon="IMAGE_DATA")
        else:
            layout.label(text="No ID image assigned (creates starter node)", icon="INFO")

        if self.palette_items:
            box = layout.box()
            box.label(text="Pick ID Colors to Mask:")
            for item in self.palette_items:
                row = box.row(align=True)
                row.prop(item, "selected", text="")
                row.prop(item, "color", text="")
                row.label(text=f"{item.coverage * 100.0:.1f}%")
            layout.prop(self, "extract_all", text="Include All Extracted Colors")
        elif img is not None:
            layout.label(text="Could not read colors from image.", icon="ERROR")

    def execute(self, context: bpy.types.Context) -> set[str]:
        from ..core import id_masks
        from ..core.context_utils import get_object_props, get_scene_props

        img, src_kind = self._resolve_source_image(context)
        chosen: list[tuple[float, float, float, float]] = []

        if self.colors_json:
            try:
                parsed = json.loads(self.colors_json)
                for c in parsed:
                    if isinstance(c, (list, tuple)) and len(c) >= 3:
                        chosen.append((float(c[0]), float(c[1]), float(c[2]), 1.0))
            except (ValueError, TypeError):
                pass

        if not chosen and self.palette_items:
            if self.extract_all:
                chosen = [tuple(float(v) for v in it.color[:4]) for it in self.palette_items]
            else:
                chosen = [tuple(float(v) for v in it.color[:4]) for it in self.palette_items if it.selected]
                if not chosen:
                    chosen = [tuple(float(v) for v in self.palette_items[0].color[:4])]

        if not chosen and img is not None:
            palette = id_masks.extract_id_palette(img)
            if palette:
                if self.extract_all:
                    chosen = [col for col, _cov in palette]
                else:
                    chosen = [palette[0][0]]
            else:
                cs = getattr(getattr(img, "colorspace_settings", None), "name", "")
                msg = f"Could not extract or convert colors from '{img.name}' (colorspace: '{cs}')."
                self.report({"WARNING"}, msg)
                return {"CANCELLED"}

        if not chosen:
            chosen = [(1.0, 0.0, 0.0, 1.0)]

        # Keep color extraction source separate from explicit Default ID image
        props = get_scene_props(context)
        scene_default = getattr(props, "id_mask_source_image", None) if props else None
        if self.update_existing:
            default_img = img if src_kind == "SCENE_DEFAULT" else None
        elif src_kind in {"SCENE_DEFAULT", "NODE_DEFAULT"}:
            default_img = img
        elif src_kind == "OBJECT":
            default_img = scene_default
        elif src_kind == "EXPLICIT":
            obj = getattr(context, "active_object", None)
            oprops = get_object_props(obj)
            ov = getattr(oprops, "id_map_image", None) if oprops is not None else None
            default_img = scene_default if (ov is not None and img == ov) else img
        else:
            default_img = None

        node = id_masks.build_or_update_id_mask(
            context,
            chosen,
            default_image=default_img,
            update_existing=self.update_existing,
        )
        return {"FINISHED"} if node is not None else {"CANCELLED"}


class BP_OT_LoadIDMapImage(Operator):
    """Load an ID Map image and assign it to the active object or BP ID Mask node"""

    bl_idname = "bp.load_id_map_image"
    bl_label = "Load ID Map Image"
    bl_options = {"REGISTER", "UNDO"}

    filepath: StringProperty(subtype="FILE_PATH", options={"SKIP_SAVE"})
    filter_image: BoolProperty(default=True, options={"HIDDEN", "SKIP_SAVE"})
    target: EnumProperty(
        name="Target",
        items=(
            ("OBJECT", "Active Object Override", "Assign loaded ID image to active object"),
            ("NODE_DEFAULT", "Active Node Default", "Assign loaded ID image as BP ID Mask default"),
        ),
        default="OBJECT",
        options={"SKIP_SAVE"},
    )
    use_udim_detecting: BoolProperty(
        name="Detect UDIMs",
        description="Detect UDIM tile sequences in the same folder and load as a Tiled UDIM image",
        default=True,
        options={"SKIP_SAVE"},
    )
    force_udim: BoolProperty(
        name="Force UDIM",
        description="Load the numbered file or sequence as UDIM even if automatic detection does not match",
        default=False,
        options={"SKIP_SAVE"},
    )
    _udim_preview_key: tuple | None = None
    _udim_preview_info: tuple | None = None

    def _resolve_preview_filepath(self, context: bpy.types.Context) -> str:
        space = getattr(context, "space_data", None)
        params = getattr(space, "params", None)
        if params is not None:
            raw_dir = getattr(params, "directory", "")
            if isinstance(raw_dir, bytes):
                raw_dir = raw_dir.decode("utf-8", errors="replace")
            raw_file = getattr(params, "filename", "")
            if isinstance(raw_file, bytes):
                raw_file = raw_file.decode("utf-8", errors="replace")
            if raw_dir and raw_file:
                from pathlib import Path

                return str(Path(str(raw_dir)) / str(raw_file))
        return self.filepath

    def draw(self, context: bpy.types.Context) -> None:
        from pathlib import Path
        from ..core import udim_atlas

        layout = self.layout
        layout.prop(self, "target")
        layout.prop(self, "use_udim_detecting")
        if self.use_udim_detecting:
            layout.prop(self, "force_udim")

        preview_fp = self._resolve_preview_filepath(context)
        if not preview_fp:
            return

        udim_info = None
        if self.use_udim_detecting:
            absolute_path = Path(bpy.path.abspath(preview_fp))
            try:
                folder_mtime = absolute_path.parent.stat().st_mtime_ns
            except OSError:
                folder_mtime = None
            preview_key = (absolute_path, folder_mtime, self.force_udim)
            if self._udim_preview_key != preview_key:
                self._udim_preview_info = udim_atlas.should_load_as_udim(
                    absolute_path, force_udim=self.force_udim,
                )
                self._udim_preview_key = preview_key
            udim_info = self._udim_preview_info
        box = layout.box()
        if udim_info is not None:
            template_fp, tile_nums, _tile_files = udim_info
            shown = ", ".join(str(t) for t in tile_nums[:8])
            if len(tile_nums) > 8:
                shown += f", ... (+{len(tile_nums) - 8})"
            box.label(text=f"UDIM: {Path(template_fp).name}", icon="UV")
            box.label(text=f"Found Tiles ({len(tile_nums)}): {shown}", icon="IMAGE_DATA")
        else:
            box.label(text=f"Single Image: {Path(preview_fp).name}", icon="IMAGE_DATA")

    def invoke(self, context: bpy.types.Context, _event: bpy.types.Event) -> set[str]:
        self._udim_preview_key = None
        self._udim_preview_info = None
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        from ..core import id_masks, udim_atlas
        from ..core.context_utils import get_edit_node_tree, get_object_props, popup_message

        if not self.filepath:
            return {"CANCELLED"}

        if self.target == "NODE_DEFAULT":
            tree = get_edit_node_tree(context)
            act = tree.nodes.active if tree is not None else None
            if not id_masks.is_id_mask_node(act):
                self.report({"WARNING"}, "Select a BP ID Mask node first.")
                return {"CANCELLED"}
            obj = None
        else:
            obj = getattr(context, "active_object", None)
            oprops = get_object_props(obj) if (obj is not None and obj.type == "MESH") else None
            if oprops is None:
                self.report({"WARNING"}, "Select a mesh object first.")
                return {"CANCELLED"}
            act = None

        pre_imgs = set(bpy.data.images)
        try:
            img, loaded_tiles = udim_atlas.load_image_or_udim(
                self.filepath,
                use_udim_detecting=self.use_udim_detecting,
                force_udim=self.force_udim,
                check_existing=True,
            )
        except (RuntimeError, OSError) as exc:
            self.report({"ERROR"}, f"Could not load image '{self.filepath}': {exc}")
            return {"CANCELLED"}

        if not udim_atlas.is_image_decodable(img):
            if img not in pre_imgs and img.users == 0 and img.name in bpy.data.images:
                try:
                    bpy.data.images.remove(img, do_unlink=True)
                except (ReferenceError, RuntimeError):
                    pass
            msg = f"Could not decode image pixels from '{self.filepath}'."
            self.report({"WARNING"}, msg)
            popup_message([msg], title="3D Blend Painter - ID Load Failed", icon="ERROR")
            return {"CANCELLED"}

        try:
            if self.target == "NODE_DEFAULT":
                ok = id_masks.set_id_mask_default_image(act, img, raise_on_error=True)
            else:
                ok = id_masks.assign_object_id_map_image(obj, img, raise_on_error=True)
        except (OSError, RuntimeError, ValueError) as exc:
            if img not in pre_imgs and img.name in bpy.data.images and img.users == 0:
                try:
                    bpy.data.images.remove(img, do_unlink=True)
                except (ReferenceError, RuntimeError):
                    pass
            msg = f"ID Map load failed ({self.filepath}): {exc}"
            self.report({"WARNING"}, msg)
            popup_message([msg], title="3D Blend Painter - ID Load Failed", icon="ERROR")
            return {"CANCELLED"}

        if not ok:
            if img not in pre_imgs and img.name in bpy.data.images and img.users == 0:
                try:
                    bpy.data.images.remove(img, do_unlink=True)
                except (ReferenceError, RuntimeError):
                    pass
            return {"CANCELLED"}

        if loaded_tiles:
            tile_str = ", ".join(str(t) for t in loaded_tiles[:8])
            if len(loaded_tiles) > 8:
                tile_str += f", ... (+{len(loaded_tiles) - 8})"
            self.report({"INFO"}, f"Loaded UDIM ID Map '{img.name}' ({len(loaded_tiles)} tiles: {tile_str})")
        id_masks.register_id_mask_handlers()
        return {"FINISHED"}


class BP_OT_PickIDColor3D(Operator):
    """Pick an ID color directly from the 3D Viewport surface onto a BP ID Mask"""

    bl_idname = "bp.pick_id_color_3d"
    bl_label = "Pick ID Color (3D)"
    bl_options = {"REGISTER", "UNDO"}

    uv: FloatVectorProperty(size=2, default=(-9999.0, -9999.0), options={"SKIP_SAVE"})
    update_existing: BoolProperty(default=True, options={"SKIP_SAVE"})

    _target_node_name: str = ""
    _mat_name: str = ""
    _obj_name: str = ""
    _sample_image_ptr: int = 0

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        from ..core.context_utils import get_active_material

        obj = getattr(context, "active_object", None)
        return bool(obj is not None and obj.type == "MESH" and get_active_material(context) is not None)

    def _find_target_node(self, context: bpy.types.Context, tree: bpy.types.NodeTree | None) -> bpy.types.Node | None:
        from ..core import id_masks

        if tree is None:
            return None
        if self._target_node_name:
            cand = tree.nodes.get(self._target_node_name)
            if id_masks.is_id_mask_node(cand):
                return cand
        act = tree.nodes.active
        if id_masks.is_id_mask_node(act):
            return act
        all_ids = [n for n in tree.nodes if id_masks.is_id_mask_node(n)]
        if len(all_ids) == 1:
            return all_ids[0]
        return None

    def _apply_picked_color(
        self,
        context: bpy.types.Context,
        obj: bpy.types.Object,
        img: bpy.types.Image,
        uv: tuple[float, float],
        source_kind: str = "NONE",
        *,
        reuse_dirty: bool = False,
    ) -> bool:
        from ..core import id_masks
        from ..core.context_utils import (
            ensure_material_node_tree,
            get_active_material,
            get_edit_node_tree,
            get_scene_props,
        )

        if reuse_dirty and img.as_pointer() != self._sample_image_ptr:
            if self._sample_image_ptr:
                id_masks.release_id_color_samples(self._sample_image_ptr)
            id_masks.start_id_color_sampling(img)
            self._sample_image_ptr = img.as_pointer()
        sampled = id_masks.sample_id_image_at_uv(img, uv, reuse_dirty=reuse_dirty)
        if sampled is None:
            from ..core import udim_atlas

            cs = getattr(getattr(img, "colorspace_settings", None), "name", "")
            if getattr(img, "source", "") == "TILED":
                tile_num = 1001 + math.floor(uv[0]) + 10 * math.floor(uv[1])
                if udim_atlas.read_udim_tile_rgba(img, tile_num) is not None:
                    self.report({"WARNING"}, f"Could not convert colorspace '{cs}' for '{img.name}'.")
                else:
                    self.report(
                        {"WARNING"},
                        f"Could not sample ID color from '{img.name}' (UDIM tile {tile_num} unavailable).",
                    )
            elif udim_atlas.read_single_image_rgba(img) is not None:
                self.report({"WARNING"}, f"Could not convert colorspace '{cs}' for '{img.name}'.")
            else:
                self.report({"WARNING"}, f"Could not sample ID color from '{img.name}'.")
            return False

        mat = bpy.data.materials.get(self._mat_name) if self._mat_name else get_active_material(context)
        tree = get_edit_node_tree(context) or ensure_material_node_tree(mat)
        target_node = self._find_target_node(context, tree) if self.update_existing else None

        if target_node is not None:
            if source_kind == "SCENE_DEFAULT" and id_masks.get_id_mask_default_image(target_node) is None:
                id_masks.set_id_mask_default_image(target_node, img)
            slot_name = id_masks.add_id_mask_color(target_node, sampled)
            self._target_node_name = target_node.name
            self.report({"INFO"}, f"Picked ID color into {target_node.label or target_node.name}: {slot_name}")
            return True

        props = get_scene_props(context)
        scene_default = getattr(props, "id_mask_source_image", None) if props else None
        default_for_new = img if source_kind in {"SCENE_DEFAULT", "NODE_DEFAULT"} else scene_default
        created = id_masks.build_or_update_id_mask(
            context,
            [sampled],
            default_image=default_for_new,
            update_existing=False,
        )
        if created is not None:
            self._target_node_name = created.name
            self.report({"INFO"}, f"Created {created.label} with picked ID color")
            return True
        return False

    def execute(self, context: bpy.types.Context) -> set[str]:
        from ..core import id_masks
        from ..core.context_utils import ensure_material_node_tree, get_active_material, get_edit_node_tree

        obj = getattr(context, "active_object", None)
        if obj is None or obj.type != "MESH":
            return {"CANCELLED"}
        mat = get_active_material(context)
        tree = get_edit_node_tree(context) or ensure_material_node_tree(mat)
        target_node = self._find_target_node(context, tree)
        eff_img, src_kind = id_masks.resolve_id_image_source(obj, node=target_node, context=context)
        if eff_img is None:
            self.report({"WARNING"}, "Assign an ID Map image to the object or BP ID Mask first.")
            return {"CANCELLED"}
        if self.uv[0] > -999.0 and self.uv[1] > -999.0:
            ok = self._apply_picked_color(context, obj, eff_img, (float(self.uv[0]), float(self.uv[1])), src_kind)
            return {"FINISHED"} if ok else {"CANCELLED"}
        return {"CANCELLED"}

    def invoke(self, context: bpy.types.Context, _event: bpy.types.Event) -> set[str]:
        from ..core import id_masks
        from ..core.context_utils import ensure_material_node_tree, get_active_material, get_edit_node_tree

        obj = getattr(context, "active_object", None)
        mat = get_active_material(context)
        if obj is None or obj.type != "MESH" or mat is None:
            return {"CANCELLED"}
        tree = get_edit_node_tree(context) or ensure_material_node_tree(mat)
        target_node = self._find_target_node(context, tree)
        eff_img, _src_kind = id_masks.resolve_id_image_source(obj, node=target_node, context=context)
        if eff_img is None:
            self.report({"WARNING"}, "Assign an ID Map image to the object or BP ID Mask first.")
            return {"CANCELLED"}

        self._obj_name = obj.name
        self._mat_name = mat.name
        self._target_node_name = target_node.name if target_node is not None else ""
        self._sample_image_ptr = 0
        self._area = getattr(context, "area", None)
        if self._area is not None:
            self._area.header_text_set("ID Color Picker: Left-Click mesh to add color | Right-Click / Esc to finish")
        if self not in _ACTIVE_ID_PICKERS:
            _ACTIVE_ID_PICKERS.append(self)
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def cancel(self, context: bpy.types.Context) -> None:
        from ..core import id_masks

        if self in _ACTIVE_ID_PICKERS:
            _ACTIVE_ID_PICKERS.remove(self)
        if getattr(self, "_sample_image_ptr", 0):
            id_masks.release_id_color_samples(self._sample_image_ptr)
            self._sample_image_ptr = 0
        saved_area = getattr(self, "_area", None)
        self._area = None
        for area in (saved_area, getattr(context, "area", None) if context is not None else None):
            if area is not None:
                try:
                    area.header_text_set(None)
                except (ReferenceError, RuntimeError):
                    pass

    def modal(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        from ..core import id_masks
        from ..core.context_utils import ensure_material_node_tree

        if event.type in {"RIGHTMOUSE", "ESC", "RET"} and event.value == "PRESS":
            self.cancel(context)
            return {"FINISHED"}

        if event.type in {"MIDDLEMOUSE", "WHEELUPMOUSE", "WHEELDOWNMOUSE"}:
            return {"PASS_THROUGH"}

        if event.type == "LEFTMOUSE" and event.value == "PRESS":
            obj = bpy.data.objects.get(self._obj_name) or getattr(context, "active_object", None)
            if obj is None or obj.type != "MESH":
                self.cancel(context)
                return {"CANCELLED"}

            region = None
            rv3d = None
            screen = getattr(context, "screen", None)
            if screen is not None:
                for area in screen.areas:
                    if area.type != "VIEW_3D":
                        continue
                    for reg in area.regions:
                        if reg.type == "WINDOW":
                            if reg.x <= event.mouse_x <= reg.x + reg.width and reg.y <= event.mouse_y <= reg.y + reg.height:
                                region = reg
                                rv3d = area.spaces.active.region_3d if area.spaces.active else None
                                break
                    if region is not None:
                        break
            if region is None:
                region = getattr(context, "region", None)
                rv3d = getattr(context, "region_data", None)

            if region is None or rv3d is None:
                return {"RUNNING_MODAL"}

            local_coord = (float(event.mouse_x - region.x), float(event.mouse_y - region.y))
            uv = id_masks.raycast_uv_on_object(context, obj, region, rv3d, local_coord)
            if uv is None:
                self.report({"INFO"}, "No mesh UV hit under cursor")
                return {"RUNNING_MODAL"}

            mat = bpy.data.materials.get(self._mat_name)
            tree = ensure_material_node_tree(mat)
            target_node = self._find_target_node(context, tree)
            eff_img, src_kind = id_masks.resolve_id_image_source(obj, node=target_node, context=context)
            if eff_img is not None:
                self._apply_picked_color(context, obj, eff_img, uv, src_kind, reuse_dirty=True)
            return {"RUNNING_MODAL"}

        return {"RUNNING_MODAL"}


class BP_OT_IDMaskColorSlot(Operator):
    """Add or remove a color slot on the active BP ID Mask node"""

    bl_idname = "bp.id_mask_color_slot"
    bl_label = "Adjust ID Mask Color Slots"
    bl_options = {"REGISTER", "UNDO"}

    action: EnumProperty(
        name="Action",
        items=(
            ("ADD", "Add Color", "Append a new color slot to BP ID Mask"),
            ("REMOVE", "Remove Color", "Remove the last color slot from BP ID Mask"),
        ),
        default="ADD",
        options={"SKIP_SAVE"},
    )
    color: FloatVectorProperty(
        size=4,
        default=(1.0, 1.0, 1.0, 1.0),
        soft_min=0.0,
        soft_max=1.0,
        subtype="COLOR",
        options={"SKIP_SAVE"},
    )

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        from ..core import id_masks
        from ..core.context_utils import get_edit_node_tree

        tree = get_edit_node_tree(context)
        return bool(tree is not None and id_masks.is_id_mask_node(tree.nodes.active))

    def execute(self, context: bpy.types.Context) -> set[str]:
        from ..core import id_masks
        from ..core.context_utils import get_edit_node_tree

        tree = get_edit_node_tree(context)
        node = tree.nodes.active if tree is not None else None
        if not id_masks.is_id_mask_node(node):
            return {"CANCELLED"}
        if self.action == "REMOVE":
            ok = id_masks.remove_last_id_mask_color(node)
        else:
            ok = id_masks.add_id_mask_color(node, tuple(self.color)) is not None
        return {"FINISHED"} if ok else {"CANCELLED"}


class BP_OT_SyncIDMasks(Operator):
    """Synchronize per-object ID image bindings across shared materials"""

    bl_idname = "bp.sync_id_masks"
    bl_label = "Sync ID Map Bindings"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, _context: bpy.types.Context) -> set[str]:
        from ..core import id_masks
        from ..core.context_utils import popup_message

        try:
            changed = id_masks.sync_id_map_bindings(force=True, force_atlas=True, raise_on_error=True)
        except (OSError, RuntimeError, ValueError) as exc:
            msg = f"ID Map sync failed: {exc}"
            self.report({"WARNING"}, msg)
            popup_message([msg], title="3D Blend Painter - ID Sync Failed", icon="ERROR")
            return {"CANCELLED"}
        self.report({"INFO"}, f"ID Map bindings synced ({changed} update(s))")
        return {"FINISHED"}


class BP_OT_BakeShortAO(Operator):
    """Bake fast short-distance proximity AO per object for Wear & Proximity Dirt masks"""

    bl_idname = "bp.bake_short_ao"
    bl_label = "Bake Short AO"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        act = getattr(context, "active_object", None)
        if act is not None and act.type == "MESH":
            return True
        return any(o.type == "MESH" for o in getattr(context, "selected_objects", ()))

    def execute(self, context: bpy.types.Context) -> set[str]:
        from ..core import wear_dirt

        results = wear_dirt.bake_short_ao(context, operator=self)
        if not results:
            return {"CANCELLED"}
        self.report({"INFO"}, f"Baked Short AO for {len(results)} object(s)")
        return {"FINISHED"}


class BP_OT_AddWearDirtMask(Operator):
    """Insert a BP Wear & Dirt mask combining curvature attributes, baked Short AO, and grunge"""

    bl_idname = "bp.add_wear_dirt_mask"
    bl_label = "Wear & Dirt Mask"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        from ..core.context_utils import get_active_material

        return get_active_material(context) is not None

    def execute(self, context: bpy.types.Context) -> set[str]:
        from ..core import wear_dirt

        node = wear_dirt.build_wear_dirt_mask(context)
        return {"FINISHED"} if node is not None else {"CANCELLED"}


class BP_OT_SyncWearDirtMasks(Operator):
    """Synchronize per-object Short AO bindings across shared Wear & Dirt masks"""

    bl_idname = "bp.sync_wear_dirt_masks"
    bl_label = "Sync Short AO Bindings"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, _context: bpy.types.Context) -> set[str]:
        from ..core import wear_dirt
        from ..core.context_utils import popup_message

        try:
            changed = wear_dirt.sync_wear_dirt_bindings(force=True, force_atlas=True, raise_on_error=True)
        except (OSError, RuntimeError, ValueError) as exc:
            msg = f"Short AO sync failed: {exc}"
            self.report({"WARNING"}, msg)
            popup_message([msg], title="3D Blend Painter - Short AO Sync Failed", icon="ERROR")
            return {"CANCELLED"}
        self.report({"INFO"}, f"Short AO bindings synced ({changed} update(s))")
        return {"FINISHED"}


class BP_OT_LiveCurvatureModifier(Operator):
    """Add a Geometry Nodes modifier that computes curvature after existing modifiers"""

    bl_idname = "bp.live_curvature_modifier"
    bl_label = "Add Live Curvature"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        obj = getattr(context, "active_object", None)
        return obj is not None and obj.type == "MESH" and obj.is_editable

    def execute(self, context):
        from ..core.curvature import add_live_curvature

        return {"FINISHED"} if add_live_curvature(context.active_object) is not None else {"CANCELLED"}


class BP_OT_ApplyLiveCurvature(Operator):
    """Apply the modifier and keep its three curvature attributes on the mesh"""

    bl_idname = "bp.apply_live_curvature"
    bl_label = "Apply Live Curvature to Mesh"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        from ..core.curvature import get_live_curvature

        obj = getattr(context, "active_object", None)
        return get_live_curvature(obj) is not None and obj.mode == "OBJECT" and obj.is_editable

    def execute(self, context):
        from ..core.curvature import apply_live_curvature

        if apply_live_curvature(context, context.active_object):
            return {"FINISHED"}
        self.report({"WARNING"}, "Could not apply Live Curvature")
        return {"CANCELLED"}


class BP_OT_SmartWeathering(Operator):
    """Build curvature, proximity AO, and a weathering layer in one operation"""

    bl_idname = "bp.smart_weathering"
    bl_label = "Smart Weathering Setup"
    bl_options = {"REGISTER", "UNDO"}

    static_curvature: BoolProperty(name="Bake Static Curvature", default=False, options={"SKIP_SAVE"})
    preset: EnumProperty(
        name="Weathering",
        items=(
            ("RUST", "Rust", "Warm iron oxidation"),
            ("PAINT", "Chipped Paint", "Exposed metal beneath paint"),
            ("DUST", "Dust", "Matte warm dust"),
        ),
        default="RUST",
        options={"SKIP_SAVE"},
    )

    @classmethod
    def poll(cls, context):
        from ..core.context_utils import get_active_material

        obj = getattr(context, "active_object", None)
        return (obj is not None and obj.type == "MESH" and obj.mode == "OBJECT"
                and obj.is_editable and get_active_material(context) is not None)

    def execute(self, context):
        from ..core import curvature, node_viewer, wear_dirt
        from ..core.connections import _is_layer_like
        from ..core.context_utils import get_edit_node_tree, get_object_props, get_scene_props
        from ..core.node_builders import upgrade_layer_to_2_layers

        node_viewer.restore_all_solo_previews()
        obj = context.active_object
        props = get_scene_props(context)
        object_props = get_object_props(obj)
        tree = get_edit_node_tree(context)
        if object_props is None or tree is None:
            return {"CANCELLED"}
        previous = tree.nodes.active
        target = previous if _is_layer_like(previous) and previous.select else None
        if object_props.short_ao_image is None:
            if not wear_dirt.bake_short_ao(context, objs=[obj], ensure_curvature=False, operator=self):
                return {"CANCELLED"}
        if curvature.get_live_curvature(obj, enabled=True) is None:
            if self.static_curvature:
                curvature.bake_curvature_attributes(obj, props.curvature_contrast, props.curvature_smooth_iters)
            elif not all(obj.data.attributes.get(name) for name in ("bp_edges", "bp_cavity")):
                curvature.add_live_curvature(obj)
        mask = wear_dirt.build_wear_dirt_mask(context, ensure_curvature=False, auto_wire=target is None)
        if mask is None:
            return {"CANCELLED"}
        if target is not None:
            result = upgrade_layer_to_2_layers(tree, target)
            if result is not None:
                mixer, layer = result
                color, metallic, roughness = {
                    "RUST": ((0.23, 0.057, 0.014, 1.0), 0.0, 0.84),
                    "PAINT": ((0.38, 0.35, 0.29, 1.0), 0.8, 0.62),
                    "DUST": ((0.41, 0.32, 0.22, 1.0), 0.0, 0.93),
                }[self.preset]
                layer.label = {"RUST": "Rust", "PAINT": "Exposed Metal", "DUST": "Dust"}[self.preset]
                layer.inputs["Color"].default_value = color
                layer.inputs["Metallic"].default_value = metallic
                layer.inputs["Roughness"].default_value = roughness
                tree.links.new(mask.outputs["Mask"], mixer.inputs["Mask"])
        return {"FINISHED"}
