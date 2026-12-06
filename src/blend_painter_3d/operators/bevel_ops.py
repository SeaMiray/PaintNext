"""Edit Mode Repair Bevel modal & non-modal operator."""

from __future__ import annotations

import bmesh
import blf
import bpy
import gpu
from bpy.props import BoolProperty, FloatProperty
from bpy.types import Operator
from gpu_extras.batch import batch_for_shader

from ..core.bevel_repair import (
    BevelRepairSession,
    analyze_selection,
    apply_session,
    finalize_merge,
    restore_session,
)


_ACTIVE_BEVEL_OPS: set[BP_OT_RepairBevel] = set()


def cancel_active_bevel_repairs() -> None:
    """Abort any active interactive Repair Bevel modal sessions cleanly (e.g. on addon unregister)."""
    for op in tuple(_ACTIVE_BEVEL_OPS):
        try:
            op.cancel(bpy.context)
        except (ReferenceError, RuntimeError):
            _ACTIVE_BEVEL_OPS.discard(op)


def _draw_hud_callback(op_self: BP_OT_RepairBevel, context: bpy.types.Context) -> None:
    """Render a compact viewport HUD during interactive Repair Bevel modal adjustments."""
    if getattr(context, "area", None) != getattr(op_self, "_area", None):
        return
    region = getattr(context, "region", None)
    if region is None or region.width < 120 or region.height < 80:
        return

    try:
        ui_scale = float(getattr(getattr(context.preferences, "system", None), "ui_scale", 1.0) or 1.0)
        box_x = 24.0 * ui_scale
        box_y = 28.0 * ui_scale
        font_id = 0
        title_size = max(11, int(round(14 * ui_scale)))
        body_size = max(10, int(round(13 * ui_scale)))

        sess = getattr(op_self, "_session", None)
        span_cnt = len(sess.spans) if sess is not None else 0
        has_alt = bool(sess is not None and sess.alt_spans)

        line_title = f"Repair Bevel  [{span_cnt} spans]  Drag: {op_self._drag_mode}"
        line_vals = f"Width: {op_self.width:.2f}  |  Roundness: {op_self.tension:.2f}  |  Slide: {op_self.slide:+.2f}"
        axis_hint = f"   [X] Axis: {'ALT' if op_self.flip_axis else 'MAIN'}" if has_alt else ""
        line_toggles = (
            f"[C] Clamp: {'ON' if op_self.clamp_overlap else 'OFF'}   "
            f"[M] Merge: {'ON' if op_self.merge_corner else 'OFF'}"
            f"{axis_hint}"
        )
        line_keys = "Mouse: Width | Wheel/Q/E: Roundness | S: Slide | T: Tension | Shift: Fine | R: Reset | LMB: OK"

        blf.size(font_id, title_size)
        max_w = blf.dimensions(font_id, line_title)[0]
        blf.size(font_id, body_size)
        for ln in (line_vals, line_toggles, line_keys):
            max_w = max(max_w, blf.dimensions(font_id, ln)[0])

        pad_x = 12.0 * ui_scale
        box_w = min(max(360.0 * ui_scale, max_w + 2.0 * pad_x), max(120.0, region.width - 2.0 * box_x))
        box_h = 126.0 * ui_scale
        coords = (
            (box_x, box_y),
            (box_x + box_w, box_y),
            (box_x + box_w, box_y + box_h),
            (box_x, box_y),
            (box_x + box_w, box_y + box_h),
            (box_x, box_y + box_h),
        )
        shader = gpu.shader.from_builtin("UNIFORM_COLOR")
        batch = batch_for_shader(shader, "TRIS", {"pos": coords})
        gpu.state.blend_set("ALPHA")
        shader.bind()
        shader.uniform_float("color", (0.08, 0.10, 0.13, 0.82))
        batch.draw(shader)
        gpu.state.blend_set("NONE")

        blf.size(font_id, title_size)
        blf.color(font_id, 0.94, 0.96, 1.0, 1.0)
        blf.position(font_id, box_x + pad_x, box_y + box_h - 24.0 * ui_scale, 0.0)
        blf.draw(font_id, line_title)

        blf.size(font_id, body_size)
        blf.color(font_id, 0.78, 0.88, 1.0, 1.0)
        blf.position(font_id, box_x + pad_x, box_y + box_h - 48.0 * ui_scale, 0.0)
        blf.draw(font_id, line_vals)

        blf.color(font_id, 0.72, 0.92, 0.78, 1.0)
        blf.position(font_id, box_x + pad_x, box_y + box_h - 70.0 * ui_scale, 0.0)
        blf.draw(font_id, line_toggles)

        blf.color(font_id, 0.68, 0.72, 0.78, 1.0)
        blf.position(font_id, box_x + pad_x, box_y + 18.0 * ui_scale, 0.0)
        blf.draw(font_id, line_keys)
    except Exception:
        pass


class BP_OT_RepairBevel(Operator):
    """Untangle crossed/overlapping Edit Mode bevel or inset corners and refine width, roundness, and slide"""

    bl_idname = "bp.repair_bevel"
    bl_label = "Repair Bevel"
    bl_description = "Untangle crossed bevel/inset corners without self-overlap and interactively tune width, roundness, and slide"
    bl_options = {"REGISTER", "UNDO"}

    width: FloatProperty(
        name="Width",
        description="Scale factor for bevel corner width",
        default=1.0,
        min=0.0,
        max=10.0,
        step=5,
        precision=3,
        options={"SKIP_SAVE"},
    )
    tension: FloatProperty(
        name="Roundness",
        description="Curve roundness (0.0 = straight chamfer, 1.0 = circular arc)",
        default=1.0,
        min=0.0,
        max=2.0,
        step=5,
        precision=3,
        options={"SKIP_SAVE"},
    )
    slide: FloatProperty(
        name="Slide",
        description="Bias vertices toward the start or end of each bevel corner",
        default=0.0,
        min=-0.95,
        max=0.95,
        step=5,
        precision=3,
        options={"SKIP_SAVE"},
    )
    clamp_overlap: BoolProperty(
        name="Clamp Overlap",
        description="Prevent adjacent bevel corners from crossing each other",
        default=True,
        options={"SKIP_SAVE"},
    )
    merge_corner: BoolProperty(
        name="Merge Corner",
        description="Collapse each beveled corner cleanly to a single sharp intersection vertex",
        default=False,
        options={"SKIP_SAVE"},
    )
    flip_axis: BoolProperty(
        name="Flip Axis",
        description="Switch curve orientation axis on quad grids with two valid directions",
        default=False,
        options={"SKIP_SAVE"},
    )

    _session: BevelRepairSession | None = None
    _draw_handler = None
    _drag_mode: str = "WIDTH"
    _last_mouse_x: int = 0
    _obj_name: str = ""
    _area = None

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        obj = getattr(context, "active_object", None)
        return obj is not None and obj.type == "MESH" and obj.mode == "EDIT"

    def _cleanup_modal(self, context: bpy.types.Context) -> None:
        _ACTIVE_BEVEL_OPS.discard(self)
        if self._draw_handler is not None:
            try:
                bpy.types.SpaceView3D.draw_handler_remove(self._draw_handler, "WINDOW")
            except (ReferenceError, RuntimeError, ValueError):
                pass
            self._draw_handler = None
        area = self._area or getattr(context, "area", None)
        if area is not None:
            try:
                area.header_text_set(None)
                area.tag_redraw()
            except (ReferenceError, RuntimeError):
                pass
        self._area = None
        self._session = None

    def _update_header(self, context: bpy.types.Context) -> None:
        area = self._area or getattr(context, "area", None)
        if area is None:
            return
        axis_seg = (
            f" | Axis: {'ALT' if self.flip_axis else 'MAIN'} (X)"
            if (self._session is not None and self._session.alt_spans)
            else ""
        )
        area.header_text_set(
            f"Repair Bevel | Mode: {self._drag_mode} | Width: {self.width:.2f} | "
            f"Roundness: {self.tension:.2f} (Wheel/Q/E) | Slide: {self.slide:+.2f} (S) | "
            f"Clamp: {'ON' if self.clamp_overlap else 'OFF'} (C) | "
            f"Merge: {'ON' if self.merge_corner else 'OFF'} (M){axis_seg} | "
            f"Shift: Fine | R: Reset | LMB/Enter: Confirm | RMB/Esc: Cancel"
        )
        area.tag_redraw()

    def _apply_current(self, obj: bpy.types.Object) -> int:
        if self._session is None:
            return 0
        updated = apply_session(
            self._session,
            width=self.width,
            tension=self.tension,
            slide=self.slide,
            clamp_overlap=self.clamp_overlap,
            merge_corner=self.merge_corner,
            use_alt_axis=self.flip_axis,
        )
        bmesh.update_edit_mesh(obj.data, loop_triangles=True, destructive=False)
        return updated

    def _get_edit_obj(self, context: bpy.types.Context) -> bpy.types.Object | None:
        obj = bpy.data.objects.get(self._obj_name) if self._obj_name else getattr(context, "active_object", None)
        if obj is None or obj.type != "MESH" or obj.mode != "EDIT":
            return None
        return obj

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        obj = getattr(context, "active_object", None)
        if obj is None or obj.type != "MESH" or obj.mode != "EDIT":
            return {"CANCELLED"}

        bm = bmesh.from_edit_mesh(obj.data)
        session = analyze_selection(bm)
        if session is None or not session.spans:
            self.report({"WARNING"}, "Select crossed/beveled edge chains, quad bevel strips, or inset face(s) in Edit Mode")
            return {"CANCELLED"}

        self._session = session
        self._obj_name = obj.name
        self._drag_mode = "WIDTH"
        self._last_mouse_x = int(getattr(event, "mouse_x", 0))
        self._area = getattr(context, "area", None)

        self._apply_current(obj)

        if bpy.app.background or self._area is None or self._area.type != "VIEW_3D":
            if self.merge_corner:
                finalize_merge(self._session, use_alt_axis=self.flip_axis)
                bmesh.update_edit_mesh(obj.data, loop_triangles=True, destructive=True)
            self._cleanup_modal(context)
            return {"FINISHED"}

        self._draw_handler = bpy.types.SpaceView3D.draw_handler_add(
            _draw_hud_callback, (self, context), "WINDOW", "POST_PIXEL"
        )
        _ACTIVE_BEVEL_OPS.add(self)
        self._update_header(context)
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        obj = self._get_edit_obj(context)
        if obj is None or self._session is None:
            self._cleanup_modal(context)
            return {"CANCELLED"}

        if event.type in {"MIDDLEMOUSE", "NUMPAD_PERIOD", "NUMPAD_1", "NUMPAD_3", "NUMPAD_7"} or (
            event.ctrl and event.type in {"WHEELUPMOUSE", "WHEELDOWNMOUSE"}
        ):
            return {"PASS_THROUGH"}

        if event.type in {"LEFTMOUSE", "RET", "NUMPAD_ENTER", "SPACE"} and event.value in {"PRESS", "CLICK"}:
            self._apply_current(obj)
            if self.merge_corner:
                finalize_merge(self._session, use_alt_axis=self.flip_axis)
                bmesh.update_edit_mesh(obj.data, loop_triangles=True, destructive=True)
            self._cleanup_modal(context)
            return {"FINISHED"}

        if event.type in {"RIGHTMOUSE", "ESC"} and event.value == "PRESS":
            restore_session(self._session)
            bmesh.update_edit_mesh(obj.data, loop_triangles=True, destructive=False)
            self._cleanup_modal(context)
            return {"CANCELLED"}

        changed = False
        fine = 0.15 if event.shift else 1.0

        if event.type == "MOUSEMOVE":
            dx = int(event.mouse_x) - self._last_mouse_x
            self._last_mouse_x = int(event.mouse_x)
            if dx != 0:
                if self._drag_mode == "WIDTH":
                    self.width = max(0.0, min(10.0, self.width + dx * 0.005 * fine))
                elif self._drag_mode == "TENSION":
                    self.tension = max(0.0, min(2.0, self.tension + dx * 0.004 * fine))
                elif self._drag_mode == "SLIDE":
                    self.slide = max(-0.95, min(0.95, self.slide + dx * 0.003 * fine))
                changed = True
        elif event.type in {"WHEELUPMOUSE", "E"} and event.value == "PRESS" and not event.ctrl:
            step = 0.02 if event.shift else 0.08
            self.tension = min(2.0, self.tension + step)
            changed = True
        elif event.type in {"WHEELDOWNMOUSE", "Q"} and event.value == "PRESS" and not event.ctrl:
            step = 0.02 if event.shift else 0.08
            self.tension = max(0.0, self.tension - step)
            changed = True
        elif event.type == "S" and event.value == "PRESS":
            self._drag_mode = "WIDTH" if self._drag_mode == "SLIDE" else "SLIDE"
            self._update_header(context)
        elif event.type == "T" and event.value == "PRESS":
            self._drag_mode = "WIDTH" if self._drag_mode == "TENSION" else "TENSION"
            self._update_header(context)
        elif event.type == "C" and event.value == "PRESS":
            self.clamp_overlap = not self.clamp_overlap
            changed = True
        elif event.type == "M" and event.value == "PRESS":
            self.merge_corner = not self.merge_corner
            changed = True
        elif event.type == "X" and event.value == "PRESS":
            if self._session.alt_spans:
                self.flip_axis = not self.flip_axis
                changed = True
        elif event.type == "R" and event.value == "PRESS":
            self.width = 1.0
            self.tension = 1.0
            self.slide = 0.0
            self.clamp_overlap = True
            self.merge_corner = False
            self.flip_axis = False
            self._drag_mode = "WIDTH"
            changed = True

        if changed:
            self._apply_current(obj)
            self._update_header(context)

        return {"RUNNING_MODAL"}

    def cancel(self, context: bpy.types.Context) -> None:
        obj = self._get_edit_obj(context)
        if obj is not None and self._session is not None:
            restore_session(self._session)
            bmesh.update_edit_mesh(obj.data, loop_triangles=True, destructive=False)
        self._cleanup_modal(context)

    def execute(self, context: bpy.types.Context) -> set[str]:
        obj = getattr(context, "active_object", None)
        if obj is None or obj.type != "MESH" or obj.mode != "EDIT":
            return {"CANCELLED"}

        bm = bmesh.from_edit_mesh(obj.data)
        session = analyze_selection(bm)
        if session is None or not session.spans:
            self.report({"WARNING"}, "Select crossed/beveled edge chains, quad bevel strips, or inset face(s) in Edit Mode")
            return {"CANCELLED"}

        apply_session(
            session,
            width=self.width,
            tension=self.tension,
            slide=self.slide,
            clamp_overlap=self.clamp_overlap,
            merge_corner=self.merge_corner,
            use_alt_axis=self.flip_axis,
        )
        if self.merge_corner:
            finalize_merge(session, use_alt_axis=self.flip_axis)
        bmesh.update_edit_mesh(obj.data, loop_triangles=True, destructive=bool(self.merge_corner))
        return {"FINISHED"}
