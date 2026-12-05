"""Next-gen decal placement, backface culling, projector sync & outliner operators."""

from __future__ import annotations

import bpy
from bpy.props import BoolProperty, EnumProperty, StringProperty
from bpy.types import Operator
from bpy_extras.io_utils import ImportHelper


def _defer_placement(kwargs, tree, node_name, previous_name):
    """Start the modal placement from the main window once the File Browser has closed."""

    def launch():
        from ..core.connections import wire_decal_after_add
        from ..core.decal_placer import find_placement_view_override

        try:
            context = bpy.context
            override = find_placement_view_override(context)
            result = set()
            if override is not None:
                with context.temp_override(**override):
                    result = bpy.ops.bp.place_decal_modal("INVOKE_DEFAULT", **kwargs)
            if "RUNNING_MODAL" not in result:
                node = tree.nodes.get(node_name)
                if node is not None:
                    wire_decal_after_add(tree, node, tree.nodes.get(previous_name) if previous_name else None)
        except (ReferenceError, RuntimeError):
            pass
        return None

    bpy.app.timers.register(launch, first_interval=0.02)


class BP_OT_NewDecal(Operator, ImportHelper):
    """Import an image and place a backface-culled, bounded-depth BP Decal projector"""

    bl_idname = "bp.new_decal"
    bl_label = "New Decal"
    bl_options = {"REGISTER", "UNDO"}

    filter_glob: StringProperty(default="*.png;*.jpg;*.jpeg;*.exr;*.tiff;*.webp", options={"HIDDEN"})
    files: bpy.props.CollectionProperty(name="Filepaths", type=bpy.types.OperatorFileListElement)
    mode: EnumProperty(
        name="Decal Mode",
        items=(
            ("BASIC", "Basic Decal", "Lightweight backface-culled decal (Color + Mask)"),
            ("WORN", "Worn Edges Decal", "Decal with pure-NumPy SDF worn edges"),
            ("NORMAL", "Normal Decal", "Normal map decal with backface culling"),
            ("PBR", "PBR Decal", "Multi-map PBR decal"),
            ("PROCEDURAL", "Procedural Decal", "Wire selected procedural decal node to a projector"),
        ),
        default="BASIC",
        options={"SKIP_SAVE"},
    )
    use_selected_empty: BoolProperty(default=False, options={"SKIP_SAVE"})
    place_interactively: BoolProperty(name="Place on Surface", default=True, options={"SKIP_SAVE"})

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        self._invoked = True
        self.use_selected_empty = bool(event.shift)
        if self.mode == "PROCEDURAL":
            return self.execute(context)
        if self.properties.is_property_set("filepath") and self.filepath:
            return self.execute(context)
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        from ..core import decal_engine
        from ..core.context_utils import get_edit_node_tree
        from ..core.decal_placer import find_placement_view_override, has_placement_view

        from_file_browser = bool(context.area is not None and context.area.type == "FILE_BROWSER")
        interactive = (self.place_interactively and self.mode != "PROCEDURAL"
                       and not bpy.app.background and (has_placement_view(context) or from_file_browser)
                       and getattr(self, "_invoked", False))
        tree = get_edit_node_tree(context)
        previous = tree.nodes.active if tree and tree.nodes.active and tree.nodes.active.select else None
        old_projector = decal_engine.get_decal_projector(previous) if self.use_selected_empty else None
        ok = decal_engine.create_decal_from_operator(
            context,
            mode=self.mode,
            filepath=self.filepath,
            files=self.files,
            reuse_active_empty=self.use_selected_empty,
            operator=self,
            smart_size=interactive,
            auto_wire=not interactive,
        )
        if ok and interactive and tree is not None:
            from ..core.connections import wire_decal_after_add

            node = tree.nodes.active
            projector = decal_engine.get_decal_projector(node)
            if projector is not None:
                kwargs = dict(
                    empty_name=projector.name, node_name=node.name,
                    target_name=previous.name if previous else "", new_decal=True,
                    new_projector=projector != old_projector,
                )
                if context.area is not None and context.area.type == "FILE_BROWSER":
                    _defer_placement(kwargs, tree, node.name, previous.name if previous else "")
                    return {"FINISHED"}
                override = find_placement_view_override(context)
                if override is not None:
                    with context.temp_override(**override):
                        result = bpy.ops.bp.place_decal_modal("INVOKE_DEFAULT", **kwargs)
                else:
                    result = bpy.ops.bp.place_decal_modal("INVOKE_DEFAULT", **kwargs)
                if "RUNNING_MODAL" in result:
                    return {"FINISHED"}
            wire_decal_after_add(tree, node, previous)
        return {"FINISHED"} if ok else {"CANCELLED"}


class BP_OT_SelectDecalEmpty(Operator):
    """Select and focus the projector Empty linked to a Decal node"""

    bl_idname = "bp.select_decal_empty"
    bl_label = "Select Decal Empty"
    bl_options = {"REGISTER", "UNDO"}

    node_name: StringProperty(default="", options={"SKIP_SAVE"})

    def execute(self, context: bpy.types.Context) -> set[str]:
        from ..core import decal_engine

        ok = decal_engine.select_projector_for_node(context, self.node_name)
        return {"FINISHED"} if ok else {"CANCELLED"}


class BP_OT_SelectDecalNode(Operator):
    """Select the Decal shader node linked to an Empty projector"""

    bl_idname = "bp.select_decal_node"
    bl_label = "Select Decal Node"
    bl_options = {"REGISTER", "UNDO"}

    empty_name: StringProperty(default="", options={"SKIP_SAVE"})

    def execute(self, context: bpy.types.Context) -> set[str]:
        from ..core import decal_engine

        ok = decal_engine.select_node_for_projector(context, self.empty_name)
        return {"FINISHED"} if ok else {"CANCELLED"}


class BP_OT_ToggleDecalCollection(Operator):
    """Show/hide a specific projector Empty or the entire BP_Decals collection"""

    bl_idname = "bp.toggle_decal_visibility"
    bl_label = "Toggle Decal Visibility"
    bl_options = {"REGISTER", "UNDO"}

    empty_name: StringProperty(default="", options={"SKIP_SAVE"})

    def execute(self, context: bpy.types.Context) -> set[str]:
        from ..core import decal_engine

        decal_engine.toggle_decal_visibility(context, self.empty_name)
        return {"FINISHED"}


class BP_OT_DuplicateDecal(Operator):
    """Duplicate the active Decal node along with an independent projector Empty"""

    bl_idname = "bp.duplicate_decal"
    bl_label = "Duplicate Decal"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        from ..core import decal_engine

        ok = decal_engine.duplicate_active_decal(context)
        return {"FINISHED"} if ok else {"CANCELLED"}


class BP_OT_SyncDecals(Operator):
    """Synchronize selected Decal nodes to use the active Decal node's projector Empty"""

    bl_idname = "bp.sync_decals"
    bl_label = "Sync Decal Projectors"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        from ..core import decal_engine

        ok = decal_engine.sync_selected_decals(context)
        return {"FINISHED"} if ok else {"CANCELLED"}


class BP_OT_DecalToggleModule(Operator):
    """Enable or toggle an optional feature module on the active BP Decal node"""

    bl_idname = "bp.decal_toggle_module"
    bl_label = "Toggle Decal Module"
    bl_options = {"REGISTER", "UNDO"}

    module: EnumProperty(
        name="Module",
        items=(
            ("BUMP", "Bump Output", "Add height-to-normal bump output module"),
            ("ARRAY", "Grid Array", "Add XY grid tiling module"),
            ("SYMMETRY", "Symmetry", "Add X/Y mirror symmetry module"),
            ("CIRCULAR", "Circular Array", "Add radial circular array module"),
        ),
        default="BUMP",
        options={"SKIP_SAVE"},
    )

    def execute(self, context: bpy.types.Context) -> set[str]:
        from ..core import decal_engine

        ok = decal_engine.toggle_decal_module(context, self.module)
        return {"FINISHED"} if ok else {"CANCELLED"}


class BP_OT_PlaceDecalModal(Operator):
    """Move or stamp a decal projector across a mesh surface"""

    bl_idname = "bp.place_decal_modal"
    bl_label = "Place Decal on Surface"
    bl_options = {"UNDO"}

    empty_name: StringProperty(default="", options={"SKIP_SAVE"})
    node_name: StringProperty(default="", options={"SKIP_SAVE"})
    target_name: StringProperty(default="", options={"SKIP_SAVE"})
    new_decal: BoolProperty(default=False, options={"SKIP_SAVE"})
    new_projector: BoolProperty(default=False, options={"SKIP_SAVE"})

    def execute(self, context):
        from ..core.decal_placer import find_decal

        return {"FINISHED"} if find_decal(context, self.empty_name, self.node_name) else {"CANCELLED"}

    def invoke(self, context, event):
        from ..core.decal_placer import DecalPlacement, find_decal, has_placement_view

        if bpy.app.background or not has_placement_view(context):
            return self.execute(context)
        match = find_decal(context, self.empty_name, self.node_name)
        if match is None:
            self.report({"WARNING"}, "Select a decal or its projector")
            return {"CANCELLED"}
        self._placement = DecalPlacement(context, *match, self.target_name, self.new_decal, self.new_projector)
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        try:
            return self._placement.handle(context, event)
        except (ReferenceError, RuntimeError, ValueError) as exc:
            self.cancel(context)
            self.report({"WARNING"}, str(exc))
            return {"CANCELLED"}

    def cancel(self, context):
        if hasattr(self, "_placement"):
            self._placement.cancel(context)
