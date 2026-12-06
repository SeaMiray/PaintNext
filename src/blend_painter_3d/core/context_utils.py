"""Safe Blender 5.3 context, material, preference, and UI utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import bpy

from ..constants import LIBRARY_CATEGORIES

ADDON_PACKAGE: str = __package__.rsplit(".", 1)[0]
ADDON_ROOT: Path = Path(__file__).resolve().parent.parent
ASSETS_DIR: Path = ADDON_ROOT / "assets"


def get_addon_preferences(context: bpy.types.Context | None = None):
    """Return AddonPreferences safely regardless of extension namespace."""
    ctx = context or bpy.context
    addon = ctx.preferences.addons.get(ADDON_PACKAGE)
    if addon is not None:
        return addon.preferences
    # Fallback search if registered under a differently prefixed extension key
    for key, entry in ctx.preferences.addons.items():
        if key == "blend_painter_3d" or key.endswith(".blend_painter_3d"):
            return entry.preferences
    return None


def get_scene_props(context: bpy.types.Context | None = None):
    """Return Scene.bp_props if registered on the active scene."""
    ctx = context or bpy.context
    scene = getattr(ctx, "scene", None)
    if scene is None:
        return None
    return getattr(scene, "bp_props", None)


def get_object_props(obj: bpy.types.Object | None):
    """Return Object.bp_obj_props if registered on obj."""
    if obj is None:
        return None
    return getattr(obj, "bp_obj_props", None)


def get_active_material(context: bpy.types.Context | None = None) -> bpy.types.Material | None:
    """Return the active material in Shader Editor or active object."""
    ctx = context or bpy.context
    mat = getattr(ctx, "material", None)
    if mat is not None:
        return mat
    obj = getattr(ctx, "active_object", None)
    if obj is not None:
        return obj.active_material
    return None


def is_id_editable(datablock) -> bool:
    """Return True if `datablock` is local or an editable library override (not read-only linked)."""
    if datablock is None:
        return False
    is_ed = getattr(datablock, "is_editable", None)
    if is_ed is not None:
        return bool(is_ed)
    return getattr(datablock, "library", None) is None


def ensure_material_node_tree(
    mat: bpy.types.Material | None,
    *,
    allow_linked: bool = False,
) -> bpy.types.ShaderNodeTree | None:
    """Return material's ShaderNodeTree without triggering Blender 5.x use_nodes deprecation."""
    if mat is None:
        return None
    if not allow_linked and not is_id_editable(mat):
        return None
    return mat.node_tree


def get_edit_node_tree(
    context: bpy.types.Context | None = None,
    *,
    allow_linked: bool = False,
) -> bpy.types.ShaderNodeTree | None:
    """Return active edited ShaderNodeTree in Node Editor, falling back to active material."""
    ctx = context or bpy.context
    space = getattr(ctx, "space_data", None)
    if (
        space is not None
        and getattr(space, "type", "") == "NODE_EDITOR"
        and getattr(space, "tree_type", "") == "ShaderNodeTree"
    ):
        edit_tree = getattr(space, "edit_tree", None)
        if edit_tree is not None and getattr(edit_tree, "bl_idname", "") == "ShaderNodeTree":
            if not allow_linked:
                if not is_id_editable(edit_tree):
                    return None
                space_id = getattr(space, "id", None)
                if space_id is not None and not is_id_editable(space_id):
                    return None
            return edit_tree
    mat = get_active_material(ctx)
    return ensure_material_node_tree(mat, allow_linked=allow_linked)


def get_node_by_type(nodes: bpy.types.Nodes, node_type: str) -> bpy.types.Node | None:
    """Find first node matching node.type (e.g. 'BSDF_PRINCIPLED', 'OUTPUT_MATERIAL', 'GROUP_OUTPUT')."""
    for node in nodes:
        if node.type == node_type:
            return node
    return None


def deselect_nodes(nodes: Iterable[bpy.types.Node]) -> None:
    """Deselect all nodes in the given collection."""
    for node in nodes:
        node.select = False


def get_selected_nodes(node_tree: bpy.types.NodeTree | None) -> list[bpy.types.Node]:
    """Return currently selected nodes in node_tree."""
    if node_tree is None:
        return []
    return [n for n in node_tree.nodes if n.select]


def find_area(context: bpy.types.Context | None, area_type: str) -> bpy.types.Area | None:
    """Find the largest area matching area_type in the current screen or any window."""
    ctx = context or bpy.context
    best_area = None
    best_size = -1
    screens = []
    if getattr(ctx, "screen", None) is not None:
        screens.append(ctx.screen)
    wm = getattr(ctx, "window_manager", None)
    if wm is not None:
        for win in wm.windows:
            if win.screen not in screens:
                screens.append(win.screen)
    for scr in screens:
        for area in scr.areas:
            if area.type == area_type:
                area_size = area.width * area.height
                if area_size > best_size:
                    best_size = area_size
                    best_area = area
    return best_area


def get_node_editor_center(context: bpy.types.Context | None, node: bpy.types.Node | None = None) -> tuple[float, float]:
    """Compute view center coordinates in the Shader Editor for placing a new node."""
    ctx = context or bpy.context
    area = find_area(ctx, "NODE_EDITOR")
    if area is None:
        return (0.0, 0.0)
    ui_scale = ctx.preferences.system.ui_scale or 1.0
    for region in area.regions:
        if region.type == "WINDOW":
            vx, vy = region.view2d.region_to_view(region.width * 0.5, region.height * 0.5)
            dim_x = node.dimensions.x if node is not None else 180.0
            dim_y = node.dimensions.y if node is not None else 100.0
            return (vx / ui_scale - dim_x / (2.0 * ui_scale), vy / ui_scale + dim_y / (2.0 * ui_scale))
    return (0.0, 0.0)


def popup_message(messages: Iterable[str], title: str = "3D Blend Painter", icon: str = "INFO") -> None:
    """Show a clean multi-line popup menu in Blender when GUI windows are active."""
    lines = list(messages)
    wm = getattr(bpy.context, "window_manager", None)
    if bpy.app.background or wm is None or not wm.windows:
        return

    def _draw(self, _context):
        for line in lines:
            self.layout.label(text=line)

    wm.popup_menu(_draw, title=title, icon=icon)


def link_sockets(
    node_tree: bpy.types.NodeTree,
    from_node: bpy.types.Node,
    from_socket: str | int,
    to_node: bpy.types.Node,
    to_socket: str | int,
) -> bpy.types.NodeLink | None:
    """Safely link sockets by name or index; returns created link or None."""
    try:
        out_sock = from_node.outputs[from_socket]
        in_sock = to_node.inputs[to_socket]
    except (KeyError, IndexError):
        return None
    return node_tree.links.new(out_sock, in_sock)


def set_active_object(obj: bpy.types.Object | None, solo: bool = False) -> bpy.types.Object | None:
    """Safely select and activate an object in the active view layer."""
    if solo:
        for o in list(bpy.context.selected_objects):
            o.select_set(False)
    if obj is not None and obj.name in bpy.context.view_layer.objects:
        obj.hide_set(False)
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
    return obj


def is_category_enabled(prefs, category_id: str) -> bool:
    """Check whether a library category is enabled in preferences."""
    if prefs is not None:
        attr = f"cat_{category_id}"
        if hasattr(prefs, attr):
            return bool(getattr(prefs, attr))
    for cat_id, _label, _icon, default_enabled in LIBRARY_CATEGORIES:
        if cat_id == category_id:
            return default_enabled
    return True


def get_enabled_categories(prefs=None) -> list[tuple[str, str, str]]:
    """Return list of (id, label, icon) for currently enabled categories."""
    if prefs is None:
        prefs = get_addon_preferences()
    return [
        (cat_id, label, icon)
        for cat_id, label, icon, _default in LIBRARY_CATEGORIES
        if is_category_enabled(prefs, cat_id)
    ]


def list_mesh_mask_attributes(obj: bpy.types.Object | None) -> list[tuple[str, str]]:
    """Return user/BP mask-compatible mesh attributes as (name, kind) tuples."""
    if obj is None or obj.type != "MESH" or obj.data is None:
        return []
    mesh = obj.data
    uv_names = {uv.name for uv in getattr(mesh, "uv_layers", ())}
    skip_exact = {"position", "sharp_face", "material_index", "normal"}
    results: list[tuple[str, str]] = []
    seen: set[str] = set()

    for attr in getattr(mesh, "color_attributes", ()):
        if attr.name.startswith(".") or attr.name in seen:
            continue
        seen.add(attr.name)
        results.append((attr.name, "COLOR"))

    for attr in getattr(mesh, "attributes", ()):
        name = attr.name
        if name.startswith(".") or name in seen or name in uv_names or name in skip_exact:
            continue
        if attr.data_type in {"FLOAT", "INT", "BOOLEAN", "FLOAT_COLOR", "BYTE_COLOR"}:
            seen.add(name)
            results.append((name, attr.data_type))
    from .curvature import LIVE_CURVATURE_ATTRIBUTES, get_live_curvature

    if get_live_curvature(obj, enabled=True) is not None:
        results.extend((name, "FLOAT") for name in LIVE_CURVATURE_ATTRIBUTES if name not in seen)
    return results


def build_real_node_group_user_counts() -> dict[int, int]:
    """Count real ShaderNodeGroup references per NodeTree pointer across materials, worlds, lights, and node groups."""
    counts: dict[int, int] = {}
    for collection in (bpy.data.materials, bpy.data.worlds, bpy.data.lights):
        for datablock in collection:
            tree = getattr(datablock, "node_tree", None) if datablock is not None else None
            if tree is None:
                continue
            for n in tree.nodes:
                if n.type == "GROUP" and n.node_tree is not None:
                    ptr = n.node_tree.as_pointer()
                    counts[ptr] = counts.get(ptr, 0) + 1
    for grp in bpy.data.node_groups:
        if grp is None:
            continue
        self_ptr = grp.as_pointer()
        for n in grp.nodes:
            if n.type == "GROUP" and n.node_tree is not None:
                ptr = n.node_tree.as_pointer()
                if ptr != self_ptr:
                    counts[ptr] = counts.get(ptr, 0) + 1
    return counts


def count_real_node_group_users(ng: bpy.types.NodeTree | None) -> int:
    """Count actual ShaderNodeGroup references across materials, worlds, lights, and node groups (ignoring fake users)."""
    if ng is None:
        return 0
    umap = bpy.data.user_map(subset=[ng]).get(ng)
    if not umap:
        return 0
    count = 0
    seen_trees: set[int] = {ng.as_pointer()}
    for user in umap:
        tree: bpy.types.NodeTree | None = None
        if isinstance(user, (bpy.types.Material, bpy.types.World, bpy.types.Light)):
            tree = user.node_tree
        elif isinstance(user, bpy.types.NodeTree):
            tree = user
        if tree is None:
            continue
        tptr = tree.as_pointer()
        if tptr in seen_trees:
            continue
        seen_trees.add(tptr)
        for n in tree.nodes:
            if n.type == "GROUP" and n.node_tree == ng:
                count += 1
    return count


def is_decal_node(node: bpy.types.Node | None) -> bool:
    """Return True if node is a 3D Blend Painter Decal or Local Mask ShaderNodeGroup."""
    if node is None or node.type != "GROUP" or node.node_tree is None:
        return False
    nt = node.node_tree
    if nt.get("bp_is_decal") or nt.get("bp_projector_name"):
        return True
    name = nt.name
    return name.startswith(("BP Decal", "Decal", "Local Mask")) and "Mixer" not in name

