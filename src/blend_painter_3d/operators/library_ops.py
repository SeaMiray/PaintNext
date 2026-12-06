"""Library search, filter, and favorites operators."""

from __future__ import annotations

import bpy
from bpy.props import BoolProperty, StringProperty
from bpy.types import Operator

from ..constants import LIBRARY_CATEGORIES
from ..core.context_utils import get_addon_preferences, get_scene_props
from ..core.previews import invalidate_library_cache, scan_thumbnail_index, toggle_favorite_node


_active_thumb_operator = None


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


def _refresh_builtin_thumb_previews(context):
    from ..properties import revalidate_library_enums

    invalidate_library_cache()
    scan_thumbnail_index(force=True)
    props = get_scene_props(context)
    if props is not None:
        revalidate_library_enums(props, context)
    if context.screen is not None:
        for area in context.screen.areas:
            if area.type == "NODE_EDITOR":
                area.tag_redraw()


class BP_OT_GenerateBuiltinThumbs(Operator):
    """Render built-in previews with Cycles CPU. Hold Shift to rebuild cached previews"""

    bl_idname = "bp.generate_builtin_thumbs"
    bl_label = "Generate Built-in Thumbnails"
    bl_options = {"INTERNAL"}

    force: BoolProperty(name="Force Rebuild", default=False, options={"SKIP_SAVE"})

    def _runner_for(self, **kwargs):
        from ..core.builtin_thumbs import _BuiltinThumbRunner

        return _BuiltinThumbRunner(force=self.force, **kwargs)

    def _report_result(self, runner):
        generated, skipped, failed = (runner.stats[key] for key in ("generated", "skipped", "failed"))
        message = f"Built-in thumbnails: {generated} generated, {skipped} skipped, {failed} failed"
        if runner.cancel_requested:
            message = "Stopped. " + message
        if runner.errors:
            message += f". {runner.errors[0]}"
        self.report({"WARNING"} if failed else {"INFO"}, message)

    def invoke(self, context, event):
        global _active_thumb_operator

        if bpy.app.background or context.window is None:
            return self.execute(context)
        if _active_thumb_operator is not None or bpy.app.is_job_running("RENDER"):
            self.report({"WARNING"}, "Wait for the active render to finish")
            return {"CANCELLED"}
        if event.shift:
            self.force = True
        self._manager = context.window_manager
        try:
            self._runner = self._runner_for(progress_cb=self._progress)
        except (OSError, RuntimeError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        self._area = context.area
        self._timer = None
        self._manager.progress_begin(0, max(1, len(self._runner.names)))
        try:
            self._timer = self._manager.event_timer_add(0.02, window=context.window)
            self._manager.modal_handler_add(self)
        except RuntimeError as exc:
            self.cancel(context)
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        _active_thumb_operator = self
        return {"RUNNING_MODAL"}

    def _progress(self, completed, _total, _name):
        self._manager.progress_update(completed)
        try:
            if self._area is not None:
                self._area.tag_redraw()
        except ReferenceError:
            pass

    def execute(self, context):
        if _active_thumb_operator is not None or bpy.app.is_job_running("RENDER"):
            self.report({"WARNING"}, "Wait for the active render to finish")
            return {"CANCELLED"}
        try:
            runner = self._runner_for()
            try:
                while not runner.step(sync=True):
                    pass
            finally:
                runner._close_job()
        except (OSError, RuntimeError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        _refresh_builtin_thumb_previews(context)
        self._report_result(runner)
        return {"FINISHED"}

    def modal(self, context, event):
        if getattr(self, "_timer", None) is None:
            return {"CANCELLED"}
        if event.type == "ESC" and event.value == "PRESS":
            self._runner.cancel_requested = True
            if self._runner.job is not None:
                # Let Blender's own render modal handle Esc for the in-flight frame.
                return {"PASS_THROUGH"}
        elif event.type != "TIMER":
            return {"PASS_THROUGH"}
        try:
            done = self._runner.step()
        except (OSError, RuntimeError) as exc:
            self.cancel(context)
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        if not done:
            return {"RUNNING_MODAL"}
        self._end_modal()
        _refresh_builtin_thumb_previews(context)
        self._report_result(self._runner)
        return {"CANCELLED"} if self._runner.cancel_requested else {"FINISHED"}

    def _end_modal(self):
        global _active_thumb_operator

        if self._timer is not None:
            self._manager.event_timer_remove(self._timer)
            self._timer = None
        self._manager.progress_end()
        if _active_thumb_operator is self:
            _active_thumb_operator = None

    def cancel(self, context):
        runner = self._runner
        runner.cancel_requested = True
        self._end_modal()
        if runner.job is not None and bpy.app.is_job_running("RENDER"):
            def cleanup():
                if bpy.app.is_job_running("RENDER"):
                    return 0.05
                runner._close_job()
                return None

            bpy.app.timers.register(cleanup, first_interval=0.05)
        else:
            runner._close_job()


def cancel_builtin_thumb_generation():
    if _active_thumb_operator is not None:
        _active_thumb_operator.cancel(bpy.context)
