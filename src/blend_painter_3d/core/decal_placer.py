"""Surface-oriented decal transforms and interaction in the 3D View."""

import math

import blf
import bpy
import gpu
from bpy_extras.view3d_utils import region_2d_to_origin_3d, region_2d_to_vector_3d
from gpu_extras.batch import batch_for_shader
from mathutils import Matrix, Quaternion, Vector

from . import decal_engine
from .connections import _is_dynamic_mixer, _is_layer_like, wire_decal_after_add
from .context_utils import get_active_material, get_edit_node_tree


_ACTIVE_PLACEMENTS = set()


def projector_matrix(location, normal, spin, scale):
    """Build a right-handed frame with local Z aligned to the hit normal."""
    z_axis = Vector(normal).normalized()
    if not z_axis.length_squared:
        raise ValueError("Cannot place a decal on a zero-length surface normal")
    reference = Vector((0, 1, 0)) if abs(z_axis.z) > 0.99 else Vector((0, 0, 1))
    x_axis = reference.cross(z_axis).normalized()
    y_axis = z_axis.cross(x_axis).normalized()
    frame = Matrix((x_axis, y_axis, z_axis)).transposed()
    rotate = Quaternion(z_axis, spin).to_matrix()
    matrix = (rotate @ frame @ Matrix.Diagonal(Vector(scale))).to_4x4()
    matrix.translation = location
    return matrix


def find_decal(context, empty_name="", node_name=""):
    edit_tree = get_edit_node_tree(context)
    node = (edit_tree.nodes.get(node_name) if node_name else edit_tree.nodes.active) if edit_tree else None
    empty = bpy.data.objects.get(empty_name) if empty_name else None
    bound = decal_engine.get_decal_projector(node)
    if bound is not None and (empty is None or empty == bound):
        return edit_tree, node, bound
    empty = empty or getattr(context, "active_object", None)
    if empty is None or empty.type != "EMPTY" or empty.name not in context.scene.objects:
        return None
    mat = get_active_material(context)
    candidates = [mat] if mat else []
    if empty.parent is not None:
        candidates.extend(slot.material for slot in empty.parent.material_slots if slot.material)
    candidates.extend(bpy.data.materials)
    for material in dict.fromkeys(candidates):
        if material.node_tree is not None:
            chain = decal_engine._find_decal_node_for_projector(material.node_tree, empty)
            if chain:
                return (*chain[-1], empty)
    return None


def _scan_view(window, screen):
    for area in screen.areas:
        if area.type == "VIEW_3D":
            region = next((item for item in area.regions if item.type == "WINDOW"), None)
            if region is not None:
                return {"window": window, "screen": screen, "area": area, "region": region}
    return None


def find_placement_view_override(context):
    """Locate a 3D View, looking past temporary File Browser windows."""
    screen = getattr(context, "screen", None)
    area = getattr(context, "area", None)
    if screen is not None and (area is None or area.type != "FILE_BROWSER"):
        found = _scan_view(getattr(context, "window", None), screen)
        if found is not None:
            return found
    manager = getattr(context, "window_manager", None) or bpy.context.window_manager
    for window in getattr(manager, "windows", ()):
        found = _scan_view(window, window.screen)
        if found is not None:
            return found
    return None


def has_placement_view(context):
    return find_placement_view_override(context) is not None


def _viewport(context, event):
    screen = getattr(context, "screen", None)
    if screen is not None:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                for region in area.regions:
                    if (region.type == "WINDOW"
                            and region.x <= event.mouse_x < region.x + region.width
                            and region.y <= event.mouse_y < region.y + region.height):
                        return region, area.spaces.active.region_3d
    return None, None


def cast_surface_hit(context, parent, origin, direction, allowed_materials=None):
    """Ray cast against the evaluated scene; returns (location, normal, original_object)."""
    depsgraph = context.evaluated_depsgraph_get()
    hit, loc, normal, _face, obj, _matrix = context.scene.ray_cast(depsgraph, origin, direction)
    if hit and obj is not None and obj.type == "MESH":
        base = getattr(obj, "original", obj)
        if (allowed_materials is None or base == parent
                or any(slot.material in allowed_materials for slot in base.material_slots)):
            return loc, normal.normalized(), base
    if parent is not None and parent.type == "MESH":
        evaluated = parent.evaluated_get(depsgraph)
        inv = evaluated.matrix_world.inverted_safe()
        hit, loc, normal, _face = evaluated.ray_cast(inv @ origin, inv.to_3x3() @ direction)
        if hit:
            return evaluated.matrix_world @ loc, (inv.to_3x3().transposed() @ normal).normalized(), parent
    return None


def cast_surface(context, parent, origin, direction):
    allowed = None
    if parent is not None and parent.type == "MESH":
        allowed = {slot.material for slot in parent.material_slots if slot.material} or None
    hit = cast_surface_hit(context, parent, origin, direction, allowed)
    return None if hit is None else (hit[0], hit[1])


def _redraw(context):
    screen = getattr(context, "screen", None)
    if screen:
        for area in screen.areas:
            if area.type in {"VIEW_3D", "NODE_EDITOR"}:
                area.tag_redraw()


def _draw_outline(placement):
    try:
        matrix = placement.empty.matrix_world
    except ReferenceError:
        return
    corners = [matrix @ Vector((x, y, 0.0)) for x, y in
               ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5))]
    origin = matrix.translation
    normal = matrix.to_3x3().col[2].normalized()
    scale = max(0.05, max(placement.scale[:2]) * 0.36)
    tip = origin + normal * scale
    side = matrix.to_3x3().col[0].normalized() * scale * 0.15
    arrow_base = origin + normal * scale * 0.72
    vertices = [*corners, origin, tip, arrow_base + side, arrow_base - side]
    shader = gpu.shader.from_builtin("UNIFORM_COLOR")
    geometry = batch_for_shader(shader, "LINES", {"pos": vertices},
                                indices=((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (5, 7)))
    shader.bind()
    shader.uniform_float("color", (0.18, 0.9, 1.0, 1.0))
    geometry.draw(shader)


def _draw_hud(placement):
    region = bpy.context.region
    if region is None:
        return
    zoom = bpy.context.preferences.system.ui_scale or 1.0
    lines = (
        "Place Decal" + (f" · {placement.drag}" if placement.drag else ""),
        "Wheel / S   Size",
        "Ctrl + Wheel / R   Spin",
        "Alt + Wheel / D   Depth",
        "Shift   Fine   ·   Ctrl + Click   Stamp",
        "Click / Enter   Place   ·   Esc   Cancel",
    )
    font = 0
    blf.size(font, round(13 * zoom))
    x, y, pad, line_height = 18 * zoom, 24 * zoom, 10 * zoom, 20 * zoom
    width = min(region.width - 2 * x, max(blf.dimensions(font, line)[0] for line in lines) + 2 * pad)
    if width <= pad:
        return
    height = line_height * len(lines) + pad
    shader = gpu.shader.from_builtin("UNIFORM_COLOR")
    quad = batch_for_shader(shader, "TRI_FAN", {"pos": ((x, y), (x + width, y),
                                                        (x + width, y + height), (x, y + height))})
    gpu.state.blend_set("ALPHA")
    try:
        shader.bind()
        shader.uniform_float("color", (0.08, 0.10, 0.13, 0.82))
        quad.draw(shader)
    finally:
        gpu.state.blend_set("NONE")
    blf.enable(font, blf.CLIPPING)
    blf.clipping(font, x, y, x + width, y + height)
    try:
        for idx, line in enumerate(lines):
            color = (0.30, 0.91, 1.0, 1.0) if idx == 0 else (0.94, 0.96, 1.0, 1.0)
            blf.color(font, *color)
            blf.position(font, x + pad, y + height - (idx + 1) * line_height + pad * 0.45, 0)
            blf.draw(font, line)
    finally:
        blf.disable(font, blf.CLIPPING)


class DecalPlacement:
    def __init__(self, context, tree, node, empty, target_name, new_decal, new_projector):
        self.tree = tree
        self.target = tree.nodes.get(target_name) if target_name else None
        self.drag = ""
        self.last_mouse_x = None
        self.handles = []
        self.stamps = 0
        self.hit = False
        self.owner_materials = {
            material for material in bpy.data.materials
            if material.node_tree is not None and (
                material.node_tree == tree or decal_engine._find_decal_node_for_projector(material.node_tree, empty))
        }
        self.reset(context, node, empty, new_decal, new_projector)
        try:
            for draw, stage in ((_draw_outline, "POST_VIEW"), (_draw_hud, "POST_PIXEL")):
                self.handles.append(bpy.types.SpaceView3D.draw_handler_add(draw, (self,), "WINDOW", stage))
        except Exception:
            self.close(context)
            raise
        _ACTIVE_PLACEMENTS.add(self)
        _redraw(context)

    def reset(self, context, node, empty, new_decal, new_projector):
        self.node, self.empty = node, empty
        self.new_decal, self.new_projector = new_decal, new_projector
        self.original_basis = empty.matrix_basis.copy()
        self.original_parent = empty.parent
        self.original_parent_inv = empty.matrix_parent_inverse.copy()
        self.depth = {name: node.inputs[name].default_value for name in ("Depth Front", "Depth Back")
                      if name in node.inputs and not node.inputs[name].is_linked}
        self.original_depth = self.depth.copy()
        context.view_layer.update()
        self.position, rotation, scale = empty.matrix_world.decompose()
        self.normal = rotation @ Vector((0, 0, 1))
        frame = projector_matrix(self.position, self.normal, 0.0, (1, 1, 1))
        self.spin = math.atan2(frame.to_3x3().col[1].dot(rotation @ Vector((1, 0, 0))),
                               frame.to_3x3().col[0].dot(rotation @ Vector((1, 0, 0))))
        self.scale = [max(1e-4, abs(value)) for value in scale]

    def close(self, context):
        _ACTIVE_PLACEMENTS.discard(self)
        for handle in self.handles:
            try:
                bpy.types.SpaceView3D.draw_handler_remove(handle, "WINDOW")
            except ValueError:
                pass
        self.handles.clear()
        _redraw(context)

    def cancel(self, context):
        if self not in _ACTIVE_PLACEMENTS:
            return
        try:
            self.empty.parent = self.original_parent
            self.empty.matrix_parent_inverse = self.original_parent_inv
            self.empty.matrix_basis = self.original_basis
            if self.new_decal:
                group = self.node.node_tree
                self.tree.nodes.remove(self.node)
                if group.users == 0:
                    bpy.data.node_groups.remove(group)
                if self.new_projector and not decal_engine._is_projector_still_used(self.empty):
                    bpy.data.objects.remove(self.empty, do_unlink=True)
                if self.target is not None:
                    self.target.select = True
                    self.tree.nodes.active = self.target
            else:
                for name, value in self.original_depth.items():
                    self.node.inputs[name].default_value = value
        finally:
            self.close(context)

    def update(self, context):
        matrix = projector_matrix(self.position, self.normal, self.spin, self.scale)
        self.empty.matrix_world = matrix
        for name, value in self.depth.items():
            self.node.inputs[name].default_value = value
        _redraw(context)

    def move(self, context, event, region, region_data):
        mouse = (event.mouse_x - region.x, event.mouse_y - region.y)
        direction = region_2d_to_vector_3d(region, region_data, mouse)
        origin = region_2d_to_origin_3d(region, region_data, mouse, clamp=10000.0)
        allowed = self.owner_materials or None
        hit = cast_surface_hit(context, self.empty.parent, origin, direction, allowed)
        if hit is None:
            return
        position, normal, surface = hit
        if event.shift and self.hit:
            position = self.position.lerp(position, 0.2)
            # Cast again through the fine adjustment so the projector stays on the surface.
            backoff = max(1e-4, min(0.1, max(self.scale[:2]) * 0.25))
            fine = cast_surface_hit(context, self.empty.parent, position - direction * backoff, direction, allowed)
            if fine:
                position, normal, surface = fine
        if surface is not None and surface != self.empty.parent:
            self.empty.parent = surface
            self.empty.matrix_parent_inverse = surface.matrix_world.inverted_safe()
        self.position, self.normal = position, normal
        self.hit = True
        self.update(context)

    def adjust(self, context, channel, increment, fine):
        if channel == "Spin":
            self.spin += increment * math.radians(1 if fine else 15)
        else:
            factor = (1.02 if fine else 1.10) ** increment
            if channel == "Depth":
                self.scale[2] = min(1000.0, max(1e-4, self.scale[2] * factor))
                for name, value in self.depth.items():
                    self.depth[name] = min(10.0, max(0.001, value * factor))
            else:
                # Clamp the common factor so the image aspect ratio stays fixed.
                factor = min(1000.0 / max(self.scale[:2]), max(1e-4 / min(self.scale[:2]), factor))
                self.scale[0] *= factor
                self.scale[1] *= factor
        self.update(context)

    def confirm(self):
        if self.target is not None and self.new_decal:
            receiver = wire_decal_after_add(self.tree, self.node, self.target)
            if receiver is not None:
                self.target = receiver
            self.node.select = True
            self.tree.nodes.active = self.node
        self.new_decal = self.new_projector = False

    def ensure_stamp_target(self):
        from .node_builders import instantiate_core_node

        outputs = self.node.outputs
        pbr = self.node.node_tree.get("bp_decal_mode") == "PBR"
        targets = {link.to_node for output in outputs for link in output.links}
        for target in targets:
            if _is_dynamic_mixer(target) or (pbr and _is_layer_like(target)):
                return target
        if pbr:
            saved_out_links = [
                (out.name, lk.to_socket, bool(lk.is_muted))
                for out in outputs
                for lk in list(out.links)
            ]
            layer = instantiate_core_node(self.tree, "BP_LAYER_FULL")
            layer.location = (self.node.location.x, self.node.location.y + 240)
            mixer = wire_decal_after_add(self.tree, self.node, layer)
            if mixer is None:
                self.tree.nodes.remove(layer)
                return None
            for out_name, dest_sock, was_muted in saved_out_links:
                if out_name in mixer.outputs:
                    for old_lk in list(dest_sock.links):
                        if old_lk.from_node == self.node:
                            self.tree.links.remove(old_lk)
                    new_lk = self.tree.links.new(mixer.outputs[out_name], dest_sock)
                    if new_lk is not None and was_muted:
                        new_lk.is_muted = True
            return mixer
        channel = "Normal" if "Normal" in outputs else "Color"
        if channel not in outputs or "Mask" not in outputs:
            return None
        preset = "BP_NORMAL_MIXER" if channel == "Normal" else "BP_DYNAMIC_MIXER"
        mixer = instantiate_core_node(self.tree, preset)
        mixer.location = (self.node.location.x + 300, self.node.location.y)
        for name in (channel, "Mask"):
            for link in list(outputs[name].links):
                destination, muted = link.to_socket, link.is_muted
                self.tree.links.remove(link)
                self.tree.links.new(mixer.outputs[name], destination).is_muted = muted
        wire_decal_after_add(self.tree, self.node, mixer)
        return mixer

    def handle(self, context, event):
        if self not in _ACTIVE_PLACEMENTS:
            return {"CANCELLED"}
        region, region_data = _viewport(context, event)
        if event.type == "MOUSEMOVE":
            if self.drag and self.last_mouse_x is not None:
                self.adjust(context, self.drag, (event.mouse_x - self.last_mouse_x) / 16.0, event.shift)
            elif region_data is not None:
                self.move(context, event, region, region_data)
            self.last_mouse_x = event.mouse_x
        if event.value != "PRESS":
            return {"RUNNING_MODAL"}
        if event.type in {"RIGHTMOUSE", "ESC"}:
            self.cancel(context)
            return {"FINISHED"} if self.stamps else {"CANCELLED"}
        if event.type in {"S", "R", "D"}:
            channel = {"S": "Size", "R": "Spin", "D": "Depth"}[event.type]
            self.drag = channel if self.drag != channel else ""
            self.last_mouse_x = event.mouse_x
            _redraw(context)
        if event.type in {"WHEELUPMOUSE", "WHEELDOWNMOUSE"} and region is not None:
            channel = "Spin" if event.ctrl else "Depth" if event.alt else "Size"
            self.adjust(context, channel, 1 if event.type == "WHEELUPMOUSE" else -1, event.shift)
        if event.type in {"LEFTMOUSE", "RET", "NUMPAD_ENTER", "SPACE"}:
            if event.type == "LEFTMOUSE" and region is None:
                return {"RUNNING_MODAL"}
            self.confirm()
            if event.type == "LEFTMOUSE" and event.ctrl:
                if self.target is None or not (_is_dynamic_mixer(self.target) or _is_layer_like(self.target)):
                    self.target = self.ensure_stamp_target()
                if self.target is not None and decal_engine.duplicate_active_decal(
                    context, tree=self.tree, source=self.node, auto_wire=False,
                ):
                    node = self.tree.nodes.active
                    self.reset(context, node, decal_engine.get_decal_projector(node), True, True)
                    self.stamps += 1
                    return {"RUNNING_MODAL"}
            self.close(context)
            return {"FINISHED"}
        return {"RUNNING_MODAL"}


def cancel_active_placements():
    for placement in tuple(_ACTIVE_PLACEMENTS):
        try:
            placement.cancel(bpy.context)
        except ReferenceError:
            placement.close(bpy.context)
