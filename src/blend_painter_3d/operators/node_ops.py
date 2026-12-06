"""Shader node creation, organization, connection, and utility operators."""

from __future__ import annotations

import bpy
from bpy.props import BoolProperty, EnumProperty, IntProperty, StringProperty
from bpy.types import Operator

from ..constants import FRAME_PRESETS
from ..core.context_utils import (
    deselect_nodes,
    ensure_material_node_tree,
    get_active_material,
    get_edit_node_tree,
    get_node_by_type,
    get_node_editor_center,
    get_scene_props,
    get_selected_nodes,
    popup_message,
)
from ..core.library_loader import append_node_group


class BP_OT_AddNode(Operator):
    """Insert a core 3D Blend Painter node or library node into the active shader"""

    bl_idname = "bp.add_node"
    bl_label = "Add Node"
    bl_options = {"REGISTER", "UNDO"}

    node_name: StringProperty(default="", options={"SKIP_SAVE"})
    from_library: BoolProperty(default=False, options={"SKIP_SAVE"})
    preset_type: StringProperty(default="", options={"SKIP_SAVE"})

    def execute(self, context: bpy.types.Context) -> set[str]:
        mat = get_active_material(context)
        if mat is None:
            popup_message(["Select an object with an active material first."], icon="INFO")
            return {"CANCELLED"}

        tree = get_edit_node_tree(context) or ensure_material_node_tree(mat)
        if tree is None:
            return {"CANCELLED"}

        nodes = tree.nodes
        previous_node = nodes.active if (nodes.active and nodes.active.select) else None
        selected = get_selected_nodes(tree)
        choice = self.preset_type or self.node_name
        if not choice or choice == "__NONE__":
            return {"CANCELLED"}

        from ..core import connections, node_builders

        if choice == "BP_MIX_LAYERS":
            ref_nodes = list(selected) + ([previous_node] if previous_node is not None else [])
            if any(
                n.type == "GROUP" and n.node_tree is not None and bool(n.node_tree.get("bp_is_full"))
                for n in ref_nodes
            ):
                choice = "BP_MIX_LAYERS_FULL"

        deselect_nodes(nodes)
        created: bpy.types.Node | None = None

        if choice == "COLOR_RAMP":
            created = nodes.new("ShaderNodeValToRGB")
            created.label = "Mask Ramp"
        elif choice == "SMART_2_LAYERS":
            created = node_builders.build_smart_layers(tree, count=2, target_node=previous_node)
        elif choice == "SMART_3_LAYERS":
            created = node_builders.build_smart_layers(tree, count=3, target_node=previous_node)
        elif self.preset_type and choice.startswith("BP_"):
            created = node_builders.instantiate_core_node(tree, choice)
        else:
            try:
                created = append_node_group(choice, tree)
            except (FileNotFoundError, KeyError, RuntimeError, ValueError) as exc:
                self.report({"WARNING"}, str(exc))
                return {"CANCELLED"}

        if created is None:
            self.report({"WARNING"}, f"Could not add node '{choice}'")
            return {"CANCELLED"}

        if previous_node is not None and choice not in {"SMART_2_LAYERS", "SMART_3_LAYERS"}:
            ui_scale = context.preferences.system.ui_scale or 1.0
            offset_x = (previous_node.dimensions.x / ui_scale) + 60.0
            created.location = (previous_node.location.x - max(offset_x, 220.0), previous_node.location.y)
        elif choice not in {"SMART_2_LAYERS", "SMART_3_LAYERS"}:
            created.location = get_node_editor_center(context, created)

        props = get_scene_props(context)
        if props is not None and props.scale_scale != 1.0:
            for scale_key in ("Scale", "Global scale", "Global Scale"):
                if scale_key in created.inputs:
                    try:
                        if created.inputs[scale_key].default_value > 0.0:
                            created.inputs[scale_key].default_value *= props.scale_scale
                    except (TypeError, AttributeError):
                        pass
                    break

        if choice not in {"SMART_2_LAYERS", "SMART_3_LAYERS"}:
            connections.auto_wire_after_add(tree, created, previous_node, selected)

        deselect_nodes(nodes)
        created.select = True
        nodes.active = created
        if not self.preset_type:
            from ..core.previews import record_recent_node

            record_recent_node(choice, context)
        return {"FINISHED"}


class BP_OT_SwapLayers(Operator):
    """Swap connections between two selected Layer / Mix Layers nodes"""

    bl_idname = "bp.swap_layers"
    bl_label = "Swap Layers"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        from ..core import connections

        tree = get_edit_node_tree(context)
        selected = get_selected_nodes(tree)
        if len(selected) != 2:
            popup_message(["Select exactly two Layer or Mix Layers nodes to swap."], icon="INFO")
            return {"CANCELLED"}
        ok = connections.swap_layers(tree, selected[0], selected[1])
        return {"FINISHED"} if ok else {"CANCELLED"}


class BP_OT_AutoConnect(Operator):
    """Smart-connect selected nodes to active Mix Layers, Dynamic Mixer, or Principled BSDF"""

    bl_idname = "bp.auto_connect"
    bl_label = "Smart Auto-Connect"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        from ..core import connections

        tree = get_edit_node_tree(context)
        if tree is None:
            return {"CANCELLED"}
        selected = get_selected_nodes(tree)
        active = tree.nodes.active
        ok = connections.smart_auto_connect(tree, selected, active)
        if not ok:
            self.report({"INFO"}, "Select 2+ nodes (or 1 node + active target) to auto-connect")
            return {"CANCELLED"}
        return {"FINISHED"}


class BP_OT_AutoFrame(Operator):
    """Organize selected nodes inside a color-coded lane Frame"""

    bl_idname = "bp.auto_frame"
    bl_label = "Auto-Frame Selection"
    bl_options = {"REGISTER", "UNDO"}

    frame_preset: EnumProperty(
        name="Lane",
        items=(
            ("COLOR", "Color", "Frame selected nodes as Color lane"),
            ("DECAL", "Decals", "Frame selected nodes as Decals lane"),
            ("ROUGHNESS", "Roughness", "Frame selected nodes as Roughness lane"),
            ("NORMAL", "Normal", "Frame selected nodes as Normal lane"),
            ("MASK", "Masks", "Frame selected nodes as Masks lane"),
        ),
        default="COLOR",
        options={"SKIP_SAVE"},
    )

    def execute(self, context: bpy.types.Context) -> set[str]:
        tree = get_edit_node_tree(context)
        if tree is None:
            return {"CANCELLED"}
        selected = [n for n in get_selected_nodes(tree) if n.type != "FRAME"]
        if not selected:
            self.report({"WARNING"}, "Select at least one node to frame")
            return {"CANCELLED"}

        label, color = FRAME_PRESETS[self.frame_preset]
        frame = tree.nodes.new("NodeFrame")
        frame.label = label
        frame.name = f"BP_Frame_{label}"
        frame.use_custom_color = True
        frame.color = color
        frame.label_size = 20

        for node in selected:
            node.parent = frame

        return {"FINISHED"}


class BP_OT_ConvertNormalStack(Operator):
    """Convert chained Bump Normal-Stack nodes into a single fast BP Height Stack"""

    bl_idname = "bp.convert_normal_stack"
    bl_label = "Convert Normal Stack -> Height Stack"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        from ..core import node_builders

        tree = get_edit_node_tree(context)
        if tree is None:
            return {"CANCELLED"}
        selected = get_selected_nodes(tree)
        stack = node_builders.convert_normal_stack_to_height_stack(tree, selected)
        if stack is None:
            self.report({"WARNING"}, "Select 2+ chained Height/Normal procedural nodes to convert")
            return {"CANCELLED"}
        self.report({"INFO"}, "Converted Normal stack into single-bump BP Height Stack")
        return {"FINISHED"}


class BP_OT_DynamicMixerSlots(Operator):
    """Add or remove input slots on the active BP Dynamic Mixer node"""

    bl_idname = "bp.dynamic_mixer_slots"
    bl_label = "Adjust Mixer Slots"
    bl_options = {"REGISTER", "UNDO"}

    delta: IntProperty(default=2, min=-16, max=16, options={"SKIP_SAVE"})

    def execute(self, context: bpy.types.Context) -> set[str]:
        from ..core import node_builders

        tree = get_edit_node_tree(context)
        if tree is None or tree.nodes.active is None:
            return {"CANCELLED"}
        ok = node_builders.resize_dynamic_mixer(tree.nodes.active, self.delta)
        if not ok:
            self.report({"INFO"}, "Select a BP Dynamic Mixer node (2-32 slots)")
            return {"CANCELLED"}
        return {"FINISHED"}


class BP_OT_ImageExtractor(Operator):
    """Convert selected Image Texture into an Image Data Extractor group"""

    bl_idname = "bp.image_extractor"
    bl_label = "Image Extractor"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        tree = get_edit_node_tree(context)
        if tree is None:
            return False
        return any(isinstance(n, bpy.types.ShaderNodeTexImage) and n.select for n in tree.nodes)

    def execute(self, context: bpy.types.Context) -> set[str]:
        from ..core import connections

        tree = get_edit_node_tree(context)
        if tree is None:
            return {"CANCELLED"}
        selected = get_selected_nodes(tree)
        img_node = next((n for n in selected if isinstance(n, bpy.types.ShaderNodeTexImage)), None)
        if img_node is None:
            return {"CANCELLED"}
        target_node = next(
            (n for n in selected if n != img_node and (n.type == "BSDF_PRINCIPLED" or (n.type == "GROUP" and n.node_tree and "Layer" in n.node_tree.name))),
            None,
        )

        img = img_node.image
        loc = tuple(img_node.location)
        vec_in = img_node.inputs.get("Vector")
        vec_link = vec_in.links[0] if (vec_in is not None and vec_in.is_linked) else None
        vec_from = vec_link.from_socket if vec_link is not None else None
        vec_muted = bool(vec_link.is_muted) if vec_link is not None else False
        col_out = img_node.outputs.get("Color")
        alpha_out = img_node.outputs.get("Alpha")
        color_targets = [(lk.to_socket, bool(lk.is_muted)) for lk in col_out.links] if col_out is not None else []
        alpha_targets = [(lk.to_socket, bool(lk.is_muted)) for lk in alpha_out.links] if alpha_out is not None else []

        try:
            group_node = append_node_group("Image Data Extractor", tree, single_user=True, location=loc)
        except (FileNotFoundError, KeyError, RuntimeError) as exc:
            self.report({"WARNING"}, str(exc))
            return {"CANCELLED"}
        nt = group_node.node_tree
        inner_tex = next((n for n in nt.nodes if n.type == "TEX_IMAGE"), None) if nt is not None else None
        inner_gin = next((n for n in nt.nodes if n.type == "GROUP_INPUT"), None) if nt is not None else None
        inner_gout = next((n for n in nt.nodes if n.type == "GROUP_OUTPUT"), None) if nt is not None else None

        if inner_tex is None or nt is None:
            tree.nodes.remove(group_node)
            if nt is not None and nt.users == 0:
                bpy.data.node_groups.remove(nt)
            self.report({"WARNING"}, "Image Data Extractor group is invalid; original Image Texture kept")
            return {"CANCELLED"}

        inner_tex.image = img
        inner_tex.extension = img_node.extension
        inner_tex.interpolation = img_node.interpolation
        inner_tex.projection = img_node.projection
        inner_tex.projection_blend = img_node.projection_blend
        if getattr(img_node, "image_user", None) is not None and getattr(inner_tex, "image_user", None) is not None:
            for attr in ("frame_duration", "frame_start", "frame_offset", "use_cyclic", "use_auto_refresh", "tile"):
                if hasattr(img_node.image_user, attr) and hasattr(inner_tex.image_user, attr):
                    try:
                        setattr(inner_tex.image_user, attr, getattr(img_node.image_user, attr))
                    except (AttributeError, TypeError, ValueError):
                        pass

        if vec_from is not None and inner_gin is not None:
            if not any(
                it.item_type == "SOCKET" and it.in_out == "INPUT" and it.name == "Vector"
                for it in nt.interface.items_tree
            ):
                nt.interface.new_socket("Vector", in_out="INPUT", socket_type="NodeSocketVector")
            if "Vector" in inner_tex.inputs and "Vector" in inner_gin.outputs:
                for lk in list(inner_tex.inputs["Vector"].links):
                    nt.links.remove(lk)
                nt.links.new(inner_gin.outputs["Vector"], inner_tex.inputs["Vector"])

        if inner_gout is not None:
            if not any(
                it.item_type == "SOCKET" and it.in_out == "OUTPUT" and it.name == "Alpha"
                for it in nt.interface.items_tree
            ):
                nt.interface.new_socket("Alpha", in_out="OUTPUT", socket_type="NodeSocketFloat")
            if "Alpha" in inner_tex.outputs and "Alpha" in inner_gout.inputs:
                nt.links.new(inner_tex.outputs["Alpha"], inner_gout.inputs["Alpha"])

        missing_req = (
            (color_targets and "Color" not in group_node.outputs)
            or (alpha_targets and "Alpha" not in group_node.outputs)
            or (vec_from is not None and "Vector" not in group_node.inputs)
        )
        if missing_req:
            tree.nodes.remove(group_node)
            if nt.users == 0:
                bpy.data.node_groups.remove(nt)
            self.report({"WARNING"}, "Image Data Extractor missing required sockets; original Image Texture kept")
            return {"CANCELLED"}

        if vec_from is not None and "Vector" in group_node.inputs:
            tree.links.new(vec_from, group_node.inputs["Vector"]).is_muted = vec_muted

        for tgt, was_muted in color_targets:
            if "Color" in group_node.outputs:
                tree.links.new(group_node.outputs["Color"], tgt).is_muted = was_muted
        for tgt, was_muted in alpha_targets:
            if "Alpha" in group_node.outputs:
                tree.links.new(group_node.outputs["Alpha"], tgt).is_muted = was_muted

        if target_node is not None:
            if target_node.type == "BSDF_PRINCIPLED":
                connections.connect_to_bsdf(tree, group_node, target_node)
            else:
                for ch in ("Color", "Metallic", "Roughness", "Normal"):
                    if ch in group_node.outputs and ch in target_node.inputs:
                        tree.links.new(group_node.outputs[ch], target_node.inputs[ch])

        # Remove original node only after replacement sockets are prepared & wired
        tree.nodes.remove(img_node)
        group_node.select = True
        tree.nodes.active = group_node
        return {"FINISHED"}


class BP_OT_SampleEditor(Operator):
    """Update sample count on all Ambient Occlusion and Bevel nodes in the active material"""

    bl_idname = "bp.sample_editor"
    bl_label = "Update AO/Bevel Samples"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        mat = get_active_material(context)
        props = get_scene_props(context)
        if mat is None or mat.library is not None or mat.node_tree is None or props is None:
            return {"CANCELLED"}

        target_samples = props.nb_samples
        visited: set[bpy.types.NodeTree] = set()
        updated = 0

        def _walk(nt: bpy.types.NodeTree) -> None:
            nonlocal updated
            if nt in visited or nt.library is not None:
                return
            visited.add(nt)
            for node in nt.nodes:
                if node.type in {"BEVEL", "AMBIENT_OCCLUSION"}:
                    node.samples = target_samples
                    updated += 1
                elif node.type == "GROUP" and node.node_tree is not None:
                    _walk(node.node_tree)

        _walk(mat.node_tree)
        self.report({"INFO"}, f"Updated {updated} AO/Bevel nodes to {target_samples} samples")
        return {"FINISHED"}


class BP_OT_UpgradeTo2Layers(Operator):
    """Wrap an existing BP Layer (or BP Mix) into a 2-Layer mix without breaking existing links or values"""

    bl_idname = "bp.upgrade_to_2_layers"
    bl_label = "Expand to 2 Layers"
    bl_description = "Wrap an existing BP Layer (or BP Mix) into a 2-Layer mix without breaking existing links or values"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        from ..core import node_builders

        mat = get_active_material(context)
        if mat is None:
            popup_message(["Select an object with an active material first."], icon="INFO")
            return {"CANCELLED"}

        tree = get_edit_node_tree(context) or ensure_material_node_tree(mat)
        if tree is None:
            return {"CANCELLED"}

        selected = get_selected_nodes(tree)
        active = tree.nodes.active
        target = node_builders.resolve_upgrade_layer_target(tree, selected, active)
        if target is None:
            popup_message(["Select a BP Layer (or BP Mix) node to expand to 2 layers."], icon="INFO")
            return {"CANCELLED"}

        res = node_builders.upgrade_layer_to_2_layers(tree, target)
        if res is None:
            return {"CANCELLED"}
        self.report({"INFO"}, "Expanded existing layer into 2-Layer BP Mix cleanly")
        return {"FINISHED"}
