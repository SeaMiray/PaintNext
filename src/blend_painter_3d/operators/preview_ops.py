"""Viewport preview (EEVEE / Cycles DLSS) and EEVEE shader budget operators."""

from __future__ import annotations

import bpy
from bpy.props import BoolProperty, EnumProperty
from bpy.types import Operator

from ..core.context_utils import get_scene_props
from ..core.node_viewer import CHANNEL_ITEMS


def _viewer_clip_check(operator, context):
    if operator.properties.is_property_set("clip_check"):
        return operator.clip_check
    props = get_scene_props(context)
    return bool(props and props.viewer_clip_check)


class BP_OT_SwitchPreview(Operator):
    """Switch active preview engine between EEVEE Fast and Cycles DLSS"""

    bl_idname = "bp.switch_preview"
    bl_label = "Switch Preview Mode"
    bl_options = {"REGISTER", "UNDO"}

    mode: EnumProperty(
        name="Mode",
        items=(
            ("EEVEE", "EEVEE Fast", "Switch to EEVEE Material/Rendered preview"),
            ("CYCLES_DLSS", "Cycles DLSS", "Switch to Cycles GPU with Blender 5.3 DLSS denoiser"),
        ),
        default="EEVEE",
        options={"SKIP_SAVE"},
    )

    def execute(self, context: bpy.types.Context) -> set[str]:
        from ..core import preview_engine

        preview_engine.switch_preview_mode(context, self.mode)
        return {"FINISHED"}


class BP_OT_TogglePreview(Operator):
    """Toggle between EEVEE Fast and Cycles DLSS viewport preview"""

    bl_idname = "bp.toggle_preview"
    bl_label = "Toggle EEVEE / DLSS"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        from ..core import preview_engine

        target = "EEVEE" if context.scene.render.engine == "CYCLES" else "CYCLES_DLSS"
        preview_engine.switch_preview_mode(context, target)
        return {"FINISHED"}


class BP_OT_RefreshShaderBudget(Operator):
    """Re-analyze active material's EEVEE shader node & texture budget"""

    bl_idname = "bp.refresh_shader_budget"
    bl_label = "Analyze Shader Budget"
    bl_options = {"INTERNAL"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        from ..core import bake_presets, shader_stats
        from ..core.context_utils import get_active_material

        shader_stats.invalidate_cache()
        bake_presets.invalidate_cache()
        mat = get_active_material(context)
        if mat is not None:
            shader_stats.analyze_material(mat, force=True)
        self.report({"INFO"}, "Refreshed EEVEE shader budget & bake detection cache")
        return {"FINISHED"}

class BP_OT_SoloNode(Operator):
    """Preview the selected shader node and cycle through its outputs"""

    bl_idname = "bp.solo_node"
    bl_label = "Solo Node"

    clip_check: BoolProperty(name="Highlight Clipped Values", default=False, options={"SKIP_SAVE"})
    exit_preview: BoolProperty(default=False, options={"SKIP_SAVE"})

    def execute(self, context):
        return self._show(context)

    def invoke(self, context, event):
        node = None
        if event.type in {"LEFTMOUSE", "RIGHTMOUSE", "MIDDLEMOUSE"}:
            area = context.area
            space = getattr(context, "space_data", None)
            if (
                area is None
                or area.type != "NODE_EDITOR"
                or area.ui_type != "ShaderNodeTree"
                or (space is not None and getattr(space, "shader_type", "OBJECT") != "OBJECT")
            ):
                return {"PASS_THROUGH"}
            if not bpy.ops.node.select.poll():
                return {"PASS_THROUGH"}
            if "FINISHED" not in bpy.ops.node.select("INVOKE_DEFAULT", extend=False, deselect_all=True):
                return {"PASS_THROUGH"}
            node = context.active_node
            if node is None or not node.select:
                return {"PASS_THROUGH"}
        return self._show(context, node=node)

    def _show(self, context, node=None):
        from ..core.node_viewer import set_preview

        mode = "MATERIAL" if self.exit_preview else "SOLO"
        try:
            applied = set_preview(context, mode, node=node, clip_check=_viewer_clip_check(self, context))
            return {"FINISHED"} if applied else {"CANCELLED"}
        except RuntimeError as exc:
            self.report({"WARNING"}, str(exc))
            return {"CANCELLED"}


class BP_OT_ChannelInspector(Operator):
    """View a PBR channel with flat emission shading"""

    bl_idname = "bp.channel_inspector"
    bl_label = "Channel Inspector"

    mode: EnumProperty(name="Channel", items=CHANNEL_ITEMS, default="MATERIAL", options={"SKIP_SAVE"})
    clip_check: BoolProperty(name="Clip Check", default=False, options={"SKIP_SAVE"})

    def execute(self, context):
        from ..core.node_viewer import set_preview

        try:
            applied = set_preview(context, self.mode, clip_check=_viewer_clip_check(self, context))
            return {"FINISHED"} if applied else {"CANCELLED"}
        except RuntimeError as exc:
            self.report({"WARNING"}, str(exc))
            return {"CANCELLED"}
