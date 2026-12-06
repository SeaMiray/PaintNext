"""Fast PBR baking, auto-resolution, material toggle & smart node cache operators."""

from __future__ import annotations

import os
import time

import bpy
from bpy.app.handlers import persistent
from bpy.props import BoolProperty, EnumProperty
from bpy.types import Operator

from ..core.bake_presets import (
    GAME_ENGINE_PRESET_ITEMS,
    analyze_shader_export_features,
    apply_game_engine_preset,
    resolve_target_objects_for_detection,
)


class BP_OT_ApplyBakePreset(Operator):
    """Apply a game engine export preset and auto-detect shader Alpha & Emission requirements"""

    bl_idname = "bp.apply_bake_preset"
    bl_label = "Apply Bake Preset"
    bl_options = {"REGISTER", "UNDO"}

    preset: EnumProperty(
        name="Engine Preset",
        items=GAME_ENGINE_PRESET_ITEMS,
        default="CUSTOM",
        options={"SKIP_SAVE"},
    )
    use_scene_preset: BoolProperty(
        name="Use Scene Preset",
        default=True,
        options={"SKIP_SAVE"},
    )

    def execute(self, context: bpy.types.Context) -> set[str]:
        from .. import properties as bp_properties
        from ..core.context_utils import get_scene_props

        props = get_scene_props(context)
        if props is None:
            return {"CANCELLED"}

        target_preset = self.preset
        if target_preset == "CUSTOM" and self.use_scene_preset:
            target_preset = props.bake_engine_preset

        if target_preset != "CUSTOM":
            if props.bake_engine_preset != target_preset:
                bp_properties._SUPPRESS_PRESET_UPDATE = True
                try:
                    props.bake_engine_preset = target_preset
                finally:
                    bp_properties._SUPPRESS_PRESET_UPDATE = False
            ok, summary, features = apply_game_engine_preset(context, target_preset)
            if ok:
                self.report({"WARNING"} if features.unsupported_shaders else {"INFO"}, summary)
                return {"FINISHED"}
            self.report({"WARNING"}, summary)
            return {"CANCELLED"}

        features = analyze_shader_export_features(resolve_target_objects_for_detection(context))
        props.bake_make_alpha = bool(features.has_alpha)
        props.bake_make_emission = bool(features.has_emission)
        msg = (
            f"Custom detection: Alpha={'ON' if features.has_alpha else 'OFF'}, "
            f"Emission={'ON' if features.has_emission else 'OFF'}"
        )
        if features.unsupported_shaders:
            msg += f"; Unsupported for bake: {', '.join(features.unsupported_shaders)}"
            self.report({"WARNING"}, msg)
        else:
            self.report({"INFO"}, msg)
        return {"FINISHED"}


_ACTIVE_BAKES = {}


@persistent
def cancel_active_bakes(*_args):
    for operator in tuple(_ACTIVE_BAKES.values()):
        operator.cancel(bpy.context)


def set_bake_handlers(enabled):
    for handlers in (bpy.app.handlers.save_pre, bpy.app.handlers.render_init,
                     bpy.app.handlers.load_pre, bpy.app.handlers.undo_pre):
        if enabled and cancel_active_bakes not in handlers:
            handlers.append(cancel_active_bakes)
        elif not enabled and cancel_active_bakes in handlers:
            handlers.remove(cancel_active_bakes)


class BP_OT_BakePBR(Operator):
    """Bake selected PBR maps using GPU/OptiX, isolated normal shaders, and compact RGB/BW packing"""

    bl_idname = "bp.bake_pbr"
    bl_label = "Bake PBR Maps"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        from ..core import baker

        ok = baker.run_pbr_bake(context, self)
        return {"FINISHED"} if ok else {"CANCELLED"}

    def invoke(self, context, _event):
        from ..core.baker import _BakeJobRunner

        if bpy.app.background or context.window is None:
            return self.execute(context)
        if _ACTIVE_BAKES:
            self.report({"WARNING"}, "A PBR bake is already running")
            return {"CANCELLED"}
        runner = _BakeJobRunner(context, self)
        if not runner.prepare():
            return {"CANCELLED"}

        self._runner = runner
        self._window_manager = context.window_manager
        self._scene_key = context.scene.as_pointer()
        self._cancel_requested = False
        self._in_step = False
        self._timer = None
        self._awaiting_redraw = True
        self._next_step_after = 0.0
        try:
            self._timer = self._window_manager.event_timer_add(0.02, window=context.window)
            self._window_manager.modal_handler_add(self)
        except RuntimeError:
            self.cancel(context)
            raise
        _ACTIVE_BAKES[self._scene_key] = self
        self._redraw(context)
        return {"RUNNING_MODAL"}

    def _redraw(self, context):
        if context.screen is not None:
            for area in context.screen.areas:
                if area.type in {"VIEW_3D", "NODE_EDITOR"}:
                    area.tag_redraw()

    def _close(self, context):
        _ACTIVE_BAKES.pop(self._scene_key, None)
        if self._timer is not None:
            self._window_manager.event_timer_remove(self._timer)
            self._timer = None
        self._redraw(context)

    def cancel(self, context):
        if getattr(self, "_in_step", False):
            # Avoid closing the generator while bpy.ops.object.bake is executing (e.g. auto-save save_pre).
            self._cancel_requested = True
            return
        try:
            self._runner.abort_and_rollback()
        finally:
            self._close(context)

    def modal(self, context, event):
        if self._timer is None:
            return {"CANCELLED"}
        if self._cancel_requested or (event.type == "ESC" and event.value == "PRESS"):
            self.cancel(context)
            return {"CANCELLED"}
        if event.type == "TIMER":
            # Alternate a draw-only tick with a bake tick so progress repaints between blocking bakes.
            if self._awaiting_redraw or time.perf_counter() < self._next_step_after:
                self._awaiting_redraw = False
                self._redraw(context)
                return {"RUNNING_MODAL"}
            self._in_step = True
            try:
                has_more = self._runner.step_next()
                if self._cancel_requested:
                    self._in_step = False
                    self.cancel(context)
                    return {"CANCELLED"}
                if has_more:
                    self._awaiting_redraw = True
                    self._next_step_after = time.perf_counter() + 0.015
                    self._redraw(context)
                    return {"RUNNING_MODAL"}
                success = self._runner.commit_and_finish()
            except Exception:
                self._in_step = False
                self.cancel(context)
                raise
            finally:
                self._in_step = False
            self._close(context)
            return {"FINISHED"} if success else {"CANCELLED"}
        # Allow clicks over any 3D View UI sidebar (where non-cancel panels are disabled) to hit Cancel Bake.
        if event.type == "LEFTMOUSE" and context.screen is not None:
            for area in context.screen.areas:
                if area.type != "VIEW_3D":
                    continue
                if any(
                    region.type == "UI"
                    and region.x <= event.mouse_x < region.x + region.width
                    and region.y <= event.mouse_y < region.y + region.height
                    for region in area.regions
                ):
                    return {"PASS_THROUGH"}
        return {"RUNNING_MODAL"}


class BP_OT_CancelBake(Operator):
    """Stop after the current pass and discard unpublished bake outputs"""

    bl_idname = "bp.cancel_bake"
    bl_label = "Cancel Bake"
    bl_options = {"INTERNAL"}

    @classmethod
    def poll(cls, context):
        return context.scene is not None and context.scene.as_pointer() in _ACTIVE_BAKES

    def execute(self, context):
        active = _ACTIVE_BAKES.get(context.scene.as_pointer()) if context.scene is not None else None
        if active is None:
            return {"CANCELLED"}
        active._cancel_requested = True
        return {"FINISHED"}


class BP_OT_AutoOptimizeResolution(Operator):
    """Analyze object surface area & UV usage to pick an optimal bake resolution"""

    bl_idname = "bp.auto_optimize_resolution"
    bl_label = "Auto-Optimize Resolution"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        obj = getattr(context, "active_object", None)
        return obj is not None and obj.type == "MESH"

    def execute(self, context: bpy.types.Context) -> set[str]:
        from ..core import baker

        rec = baker.auto_optimize_resolution(context, context.active_object)
        self.report({"INFO"}, f"Recommended base resolution: {rec}px")
        return {"FINISHED"}


class BP_OT_ToggleBakedMaterial(Operator):
    """Switch active object slot between procedural material and baked PBR material"""

    bl_idname = "bp.toggle_baked_material"
    bl_label = "Toggle Procedural / Baked"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        obj = getattr(context, "active_object", None)
        return obj is not None and obj.type == "MESH" and obj.data is not None and bool(obj.data.materials)

    def execute(self, context: bpy.types.Context) -> set[str]:
        from ..core import baker

        ok = baker.toggle_baked_material(context, context.active_object, self)
        return {"FINISHED"} if ok else {"CANCELLED"}


class BP_OT_ResetBaking(Operator):
    """Clear stuck baking flags or error message"""

    bl_idname = "bp.reset_baking"
    bl_label = "Reset Bake State"
    bl_options = {"INTERNAL"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        scene = getattr(context, "scene", None)
        if scene is not None:
            active = _ACTIVE_BAKES.get(scene.as_pointer())
            if active is not None:
                active.cancel(context)
                if getattr(active, "_in_step", False):
                    return {"FINISHED"}
        props = getattr(scene, "bp_props", None) if scene is not None else None
        if props is not None:
            props.is_baking = False
            props.bake_loading = False
            props.baking_error = ""
            props.bake_progress = 0.0
            props.bake_message = ""
        return {"FINISHED"}


class BP_OT_CacheNode(Operator):
    """Temporarily bake selected heavy procedural node into a lightweight cached texture group"""

    bl_idname = "bp.cache_node"
    bl_label = "Smart Cache Node"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        node = getattr(context, "active_node", None)
        if node is None:
            return False
        if any(out.type == "SHADER" for out in node.outputs):
            return False
        return True

    def execute(self, context: bpy.types.Context) -> set[str]:
        from ..core import baker

        ok = baker.cache_selected_node(context, self)
        return {"FINISHED"} if ok else {"CANCELLED"}


class BP_OT_CacheRevert(Operator):
    """Restore cached node back to its live procedural node (preserving settings)"""

    bl_idname = "bp.cache_revert"
    bl_label = "Revert to Procedural"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        from ..core.baker import is_smart_cache_node

        node = getattr(context, "active_node", None)
        return is_smart_cache_node(node)

    def execute(self, context: bpy.types.Context) -> set[str]:
        from ..core import baker

        ok = baker.revert_cached_node(context, self)
        return {"FINISHED"} if ok else {"CANCELLED"}


class BP_OT_OpenBakeOutputFolder(Operator):
    """Open the resolved PBR bake output folder in the system file manager"""

    bl_idname = "bp.open_bake_output_folder"
    bl_label = "Open Bake Output Folder"
    bl_options = {"INTERNAL"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        from ..core.baker import _resolve_output_dir
        from ..core.context_utils import get_scene_props

        props = get_scene_props(context)
        raw_dir = props.bake_output_dir if props is not None else "//Textures"
        folder = _resolve_output_dir(context, raw_dir)
        if folder is None:
            self.report({"WARNING"}, "Save your .blend file first or set an absolute Output Folder")
            return {"CANCELLED"}
        try:
            folder.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            self.report({"ERROR"}, f"Cannot access bake folder '{folder}': {exc}")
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
                    self.report({"ERROR"}, f"Cannot open bake folder '{folder}': {exc}")
                    return {"CANCELLED"}
        return {"FINISHED"}


class BP_OT_CacheRefreshAll(Operator):
    """Rebake this material's Smart Caches from their original upstream nodes"""

    bl_idname = "bp.cache_refresh_all"
    bl_label = "Refresh All Caches"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        from ..core.cache_management import manage_all_caches

        return {"FINISHED"} if manage_all_caches(context, refresh=True, operator=self) else {"CANCELLED"}


class BP_OT_CacheRevertAll(Operator):
    """Restore the original procedural nodes for this material's Smart Caches"""

    bl_idname = "bp.cache_revert_all"
    bl_label = "Revert All Caches"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        from ..core.cache_management import manage_all_caches

        return {"FINISHED"} if manage_all_caches(context, refresh=False, operator=self) else {"CANCELLED"}
