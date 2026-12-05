"""Save a Layer and its upstream shader graph as an appendable asset."""

from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile

import bpy
from mathutils import Matrix

from . import connections, user_materials
from .asset_library import mark_asset, write_catalogs
from .context_utils import deselect_nodes, ensure_material_node_tree, get_edit_node_tree, get_node_editor_center
from .node_builders import upgrade_layer_to_2_layers

_LAYER_ITEMS = []

_IFACE_SOCKET_TYPES = {
    "VALUE": "NodeSocketFloat",
    "RGBA": "NodeSocketColor",
    "VECTOR": "NodeSocketVector",
    "INT": "NodeSocketInt",
    "BOOLEAN": "NodeSocketBool",
    "SHADER": "NodeSocketShader",
}
_ROOT_EXPOSED = ("Color", "Metallic", "Roughness", "IOR", "Alpha", "Emission Color", "Emission Strength",
                 "Coat Weight", "Coat Roughness", "Sheen Weight", "Transmission", "SSS Weight")
_TUNING_EXPOSED = ("Scale", "Global scale", "Global Scale", "Contrast", "Distortion", "Seed")


def _iface_type(socket):
    return _IFACE_SOCKET_TYPES.get(socket.type, "NodeSocketColor")


def _copy_default(interface, socket):
    if not hasattr(interface, "default_value") or not hasattr(socket, "default_value"):
        return
    source_item = None
    if socket.node.type == "GROUP" and socket.node.node_tree is not None:
        source_item = next(
            (it for it in socket.node.node_tree.interface.items_tree
             if getattr(it, "item_type", "") == "SOCKET" and it.in_out == "INPUT"
             and (it.identifier == socket.identifier or it.name == socket.name)),
            None,
        )
    if source_item is not None:
        for attr in ("subtype", "min_value", "max_value"):
            if hasattr(source_item, attr) and hasattr(interface, attr):
                try:
                    setattr(interface, attr, getattr(source_item, attr))
                except (AttributeError, TypeError, ValueError):
                    pass
    elif socket.bl_idname == "NodeSocketFloatFactor":
        try:
            interface.subtype = "FACTOR"
            interface.min_value, interface.max_value = 0.0, 1.0
        except (AttributeError, TypeError):
            pass
    try:
        value = socket.default_value
        interface.default_value = tuple(value) if socket.type in {"RGBA", "VECTOR"} else value
    except (TypeError, ValueError, AttributeError):
        pass


def _directory(context, create=False):
    path = user_materials.get_user_materials_dir(context, create=create) / "layer_presets"
    if create:
        path.mkdir(exist_ok=True)
    return path


def list_layer_presets(context):
    directory = _directory(context)
    result = []
    for path in sorted(directory.glob("*.json")):
        blend = path.with_suffix(".blend")
        if not blend.is_file():
            continue
        try:
            metadata = json.loads(path.read_text(encoding="utf-8"))
            result.append(user_materials.UserMaterialEntry(
                slug=path.stem, name=metadata["name"], category="LAYER_PRESETS",
                tags=tuple(metadata.get("tags", ())), datablock_name=metadata["datablock_name"],
                blend_path=blend, meta_path=path, thumb_path=path.with_suffix(".png"),
                has_alpha=bool(metadata.get("has_alpha")), node_count=int(metadata.get("node_count", 0)),
                created_at=metadata.get("created_at", ""),
            ))
        except (OSError, ValueError, TypeError, KeyError):
            continue
    return sorted(result, key=lambda entry: entry.name.casefold())


def get_layer_preset_items(_self, context):
    from dataclasses import replace

    query = str(getattr(_self, "user_layer_search", "") or "").casefold().split()
    _LAYER_ITEMS[:] = [
        (entry.slug, entry.name, entry.name,
         user_materials._get_user_mat_icon_id(replace(entry, slug=f"layer_presets/{entry.slug}")),
         user_materials._stable_id_for_slug(f"layer_presets/{entry.slug}"))
        for entry in list_layer_presets(context)
        if all(token in " ".join((entry.name, entry.slug, *entry.tags)).casefold() for token in query)
    ]
    if not _LAYER_ITEMS:
        _LAYER_ITEMS.append(("__NONE__", "No Saved Layers", "Select a BP Layer and save it", 0, 0))
    return _LAYER_ITEMS


def is_preset_source(node):
    return bool(node and node.type == "GROUP" and node.node_tree and node.node_tree.get("bp_is_layer"))


def _encapsulate(source, name):
    from .baker import _copy_node_settings

    source_tree = source.id_data
    incoming = {}
    for link in source_tree.links:
        incoming.setdefault(link.to_node, []).append(link)
    upstream = set()
    pending = [source]
    while pending:
        node = pending.pop()
        if node in upstream:
            continue
        upstream.add(node)
        pending.extend(link.from_node for link in incoming.get(node, ())
                       if not connections._is_mix_node(link.from_node) and link.from_node.type != "GROUP_INPUT")

    tree = bpy.data.node_groups.new(name, "ShaderNodeTree")
    tree["bp_is_layer"] = True
    tree["bp_is_full"] = bool(source.node_tree.get("bp_is_full"))
    tree["bp_is_layer_preset"] = True
    try:
        copies = {}
        for node in source_tree.nodes:
            if node not in upstream:
                continue
            copy = tree.nodes.new(node.bl_idname)
            _copy_node_settings(node, copy)
            copy.name = node.name
            copy.location = _relative_location(node, source)
            copies[node] = copy
        gin = None
        exposed = {}

        def group_input():
            nonlocal gin
            if gin is None:
                gin = tree.nodes.new("NodeGroupInput")
                gin.location = (min(item.location.x for item in copies.values()) - 220, 0)
            return gin

        def expose(name, destination):
            node_in = group_input()
            interface = tree.interface.new_socket(name=name, in_out="INPUT", socket_type=_iface_type(destination))
            _copy_default(interface, destination)
            output = next(socket for socket in node_in.outputs if socket.identifier == interface.identifier)
            tree.links.new(output, destination)
            return interface

        for node, copy in copies.items():
            for link in incoming.get(node, ()):
                input_index = list(node.inputs).index(link.to_socket)
                destination = copy.inputs[input_index]
                origin = link.from_node
                if origin in copies:
                    output_index = list(origin.outputs).index(link.from_socket)
                    output = copies[origin].outputs[output_index]
                else:
                    key = (link.from_socket, _iface_type(destination))
                    if key not in exposed:
                        interface = tree.interface.new_socket(
                            name=f"{origin.label or origin.name} · {link.from_socket.name}", in_out="INPUT",
                            socket_type=_iface_type(destination),
                        )
                        _copy_default(interface, destination)
                        exposed[key] = interface.identifier
                    output = next(socket for socket in group_input().outputs if socket.identifier == exposed[key])
                tree.links.new(output, destination).is_muted = link.is_muted

        root = copies[source]
        for name in _ROOT_EXPOSED:
            socket = root.inputs.get(name)
            if socket is not None and socket.enabled and not socket.is_linked and hasattr(socket, "default_value"):
                expose(name, socket)
        tuned = 0
        for node, copy in copies.items():
            if node == source or tuned >= 4:
                continue
            for name in _TUNING_EXPOSED:
                socket = copy.inputs.get(name)
                if (socket is not None and socket.enabled and not socket.is_linked
                        and hasattr(socket, "default_value") and socket.type in {"VALUE", "INT"} and tuned < 4):
                    expose(f"{node.label or node.name} · {name}", socket)
                    tuned += 1

        gout = tree.nodes.new("NodeGroupOutput")
        gout.location = (280, 0)
        for socket in copies[source].outputs:
            interface = tree.interface.new_socket(name=socket.name, in_out="OUTPUT", socket_type=_iface_type(socket))
            destination = next(pin for pin in gout.inputs if pin.identifier == interface.identifier)
            tree.links.new(socket, destination)
        return tree
    except Exception:
        bpy.data.node_groups.remove(tree)
        raise


def _relative_location(node, source):
    from .node_builders import _node_abs_location

    left, top = _node_abs_location(node)
    x, y = _node_abs_location(source)
    return (left - x, top - y)


def save_layer_preset(context, name="", *, render_thumbnail=True):
    from .baker import _commit_staged_files_atomically
    from .bake_presets import analyze_material_export_features
    from .node_viewer import restore_all_solo_previews

    restore_all_solo_previews()
    parent = get_edit_node_tree(context)
    source = parent.nodes.active if parent else None
    if not is_preset_source(source):
        raise ValueError("Select a BP Layer or BP Layer Full to save")
    name = name.strip() or source.label or source.name
    directory = _directory(context, create=True)
    slug = user_materials._make_safe_slug(name, directory, list_layer_presets(context), overwrite=True)
    stash = _encapsulate(source, name)
    context.view_layer.update()
    active_obj = getattr(context, "active_object", None)
    empty_by_ptr = {o.as_pointer(): o for o in bpy.data.objects if o.type == "EMPTY"}
    cloned_empties = {}
    groups, objects, images = [], [], []
    preview_mat = None
    try:
        with tempfile.TemporaryDirectory(prefix=".bp_layer_", dir=directory) as temp:
            stage = Path(temp)
            blend = stage / f"{slug}.blend"
            meta = stage / f"{slug}.json"
            thumb = stage / f"{slug}.png"
            final_thumb = directory / thumb.name
            preview_mat = bpy.data.materials.new("#bp_temp_layer_preview")
            preview_tree = ensure_material_node_tree(preview_mat)
            instance = preview_tree.nodes.new("ShaderNodeGroup")
            instance.node_tree = stash
            shader = next(node for node in preview_tree.nodes if node.type == "BSDF_PRINCIPLED")
            connections.connect_to_bsdf(preview_tree, instance, shader)
            user_materials._prepare_tree_for_export(
                stash, True, stage, {}, {}, cloned_empties, {}, groups, objects, images, set(), owner_mat=preview_mat,
            )
            for src_ptr, proxy in cloned_empties.items():
                src_obj = empty_by_ptr.get(src_ptr)
                if src_obj is None:
                    continue
                if src_obj.parent is not None and src_obj.parent.type == "MESH":
                    ref = src_obj.parent
                elif active_obj is not None and active_obj.type == "MESH":
                    ref = active_obj
                else:
                    continue
                rel = ref.matrix_world.inverted_safe() @ src_obj.matrix_world
                loc, rot, scale = rel.decompose()
                proxy.rotation_mode = "XYZ"
                proxy.location = loc
                proxy.rotation_euler = rot.to_euler("XYZ")
                proxy.scale = scale
                proxy["bp_preset_rel_matrix"] = [float(v) for row in rel for v in row]
            features = analyze_material_export_features(preview_mat)
            if render_thumbnail:
                user_materials.render_material_thumbnail(preview_mat, thumb, has_alpha=features.has_alpha, size=192)
            write_catalogs(directory.parent)
            mark_asset(stash, "LAYER_PRESETS", ("BP Layer",), thumb if thumb.is_file() else final_thumb)
            bpy.data.libraries.write(str(blend), {stash}, fake_user=True, compress=True)
            meta.write_text(json.dumps({
                "name": name,
                "datablock_name": stash.name,
                "has_alpha": features.has_alpha,
                "node_count": len(stash.nodes),
                "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }, ensure_ascii=False, indent=2), encoding="utf-8")
            files = (blend, meta, thumb) if render_thumbnail else (blend, meta)
            _commit_staged_files_atomically([(file, directory / file.name) for file in files])
        user_materials._drop_cached_preview(f"layer_presets/{slug}")
        return next(entry for entry in list_layer_presets(context) if entry.slug == slug)
    finally:
        if preview_mat is not None:
            bpy.data.materials.remove(preview_mat)
        bpy.data.node_groups.remove(stash, do_unlink=True)
        for group in groups:
            if group.users == 0:
                bpy.data.node_groups.remove(group, do_unlink=True)
        for obj in objects:
            if obj.users == 0:
                bpy.data.objects.remove(obj, do_unlink=True)
        for image in images:
            if image.users == 0:
                bpy.data.images.remove(image, do_unlink=True)


def delete_layer_preset(context, item_id):
    entry = next((preset for preset in list_layer_presets(context) if preset.slug == item_id), None)
    if entry is None:
        return False
    for path in (entry.blend_path, entry.meta_path, entry.thumb_path):
        try:
            if path.is_file():
                path.unlink()
        except OSError:
            return False
    user_materials._drop_cached_preview(f"layer_presets/{entry.slug}")
    return True


def _unpack_group(tree, node, group, label):
    """Inline `group` next to `node` inside a Frame and rewire every external link; removes `node`."""
    from .baker import _copy_node_settings
    from .node_builders import _node_abs_location

    gin = next((n for n in group.nodes if n.type == "GROUP_INPUT"), None)
    gout = next((n for n in group.nodes if n.type == "GROUP_OUTPUT"), None)
    if gout is None:
        return None
    frame = tree.nodes.new("NodeFrame")
    frame.label = label
    if node.parent is not None:
        frame.parent = node.parent
    base_x, base_y = _node_abs_location(node)
    copies = {}
    for inner in group.nodes:
        if inner.type in {"GROUP_INPUT", "GROUP_OUTPUT", "FRAME"}:
            continue
        copy = tree.nodes.new(inner.bl_idname)
        _copy_node_settings(inner, copy)
        inner_x, inner_y = _node_abs_location(inner)
        copy.location = (base_x + inner_x, base_y + inner_y)
        copy.parent = frame
        copies[inner] = copy
    root = None
    for link in group.links:
        origin, target = link.from_node, link.to_node
        if target == gout and origin in copies:
            if root is None:
                root = copies[origin]
            external = next((s for s in node.outputs if s.identifier == link.to_socket.identifier), None)
            if external is None:
                continue
            source_socket = copies[origin].outputs[list(origin.outputs).index(link.from_socket)]
            for ext_link in list(external.links):
                tree.links.new(source_socket, ext_link.to_socket).is_muted = bool(link.is_muted or ext_link.is_muted)
        elif target in copies and origin in copies:
            tree.links.new(copies[origin].outputs[list(origin.outputs).index(link.from_socket)],
                           copies[target].inputs[list(target.inputs).index(link.to_socket)]).is_muted = link.is_muted
        elif target in copies and gin is not None and origin == gin:
            destination = copies[target].inputs[list(target.inputs).index(link.to_socket)]
            external = next((s for s in node.inputs if s.identifier == link.from_socket.identifier), None)
            if external is None:
                continue
            if link.is_muted:
                if external.is_linked:
                    tree.links.new(external.links[0].from_socket, destination).is_muted = True
                continue
            if external.is_linked:
                ext_link = external.links[0]
                if ext_link.is_muted and hasattr(external, "default_value") and hasattr(destination, "default_value"):
                    try:
                        destination.default_value = external.default_value
                    except (TypeError, ValueError):
                        pass
                tree.links.new(ext_link.from_socket, destination).is_muted = bool(ext_link.is_muted)
            elif hasattr(external, "default_value") and hasattr(destination, "default_value"):
                try:
                    destination.default_value = external.default_value
                except (TypeError, ValueError):
                    pass
    tree.nodes.remove(node)
    if group.users == 0:
        bpy.data.node_groups.remove(group)
    return root


def load_layer_preset(context, item_id, *, unpack=False):
    from .decal_engine import ensure_decal_collection

    entry = next((preset for preset in list_layer_presets(context) if preset.slug == item_id), None)
    tree = get_edit_node_tree(context)
    if entry is None or tree is None:
        return None
    previous = tree.nodes.active
    target = previous if previous is not None and previous.select else None
    before_objects = set(bpy.data.objects)
    with bpy.data.libraries.load(str(entry.blend_path), assets_only=True) as (data_from, data_to):
        if entry.datablock_name not in data_from.node_groups:
            return None
        data_to.node_groups = [entry.datablock_name]
    group = data_to.node_groups[0]
    if group is None:
        return None
    active_object = getattr(context, "active_object", None)
    context.view_layer.update()
    for obj in set(bpy.data.objects) - before_objects:
        if obj.type == "EMPTY":
            ensure_decal_collection(context.scene).objects.link(obj)
            if active_object is not None and active_object.type == "MESH":
                raw = obj.get("bp_preset_rel_matrix")
                if raw is not None and len(raw) == 16:
                    values = [float(v) for v in raw]
                    rel = Matrix((values[0:4], values[4:8], values[8:12], values[12:16]))
                    loc, rot, scale = rel.decompose()
                    basis = Matrix.LocRotScale(loc, rot, scale)
                    obj.parent = active_object
                    obj.rotation_mode = "XYZ"
                    if all(abs(a - b) < 1e-5 for ra, rb in zip(basis, rel) for a, b in zip(ra, rb)):
                        obj.location = loc
                        obj.rotation_euler = rot.to_euler("XYZ")
                        obj.scale = scale
                        obj.matrix_parent_inverse = Matrix.Identity(4)
                    else:
                        obj.location = (0.0, 0.0, 0.0)
                        obj.rotation_euler = (0.0, 0.0, 0.0)
                        obj.scale = (1.0, 1.0, 1.0)
                        obj.matrix_parent_inverse = rel
                else:
                    saved_world = obj.matrix_basis.copy()
                    obj.parent = active_object
                    obj.matrix_parent_inverse = active_object.matrix_world.inverted_safe()
                    obj.matrix_basis = saved_world
    context.view_layer.update()
    node = tree.nodes.new("ShaderNodeGroup")
    node.node_tree = group
    node.label = entry.name
    node.location = get_node_editor_center(context, node)
    if connections._is_layer_like(target):
        full = bool(group.get("bp_is_full"))
        mix = target if connections._is_mix_node(target) else None
        slot = connections.find_free_mix_slot(mix, source_node=node) if mix is not None else None
        if slot is not None and (not full or mix.node_tree.get("bp_is_full")):
            node.location = (mix.location.x - 270, mix.location.y - (slot - 1) * 230)
            connections.connect_layer_to_mix(tree, node, mix, slot=slot)
        else:
            wrapped = upgrade_layer_to_2_layers(tree, target, full=full)
            if wrapped is not None:
                mix, placeholder = wrapped
                node.location = placeholder.location
                tree.nodes.remove(placeholder)
                connections.connect_layer_to_mix(tree, node, mix, slot=2)
                mix.inputs["Mask"].default_value = 0.5
    deselect_nodes(tree.nodes)
    if unpack:
        unpacked = _unpack_group(tree, node, group, entry.name)
        if unpacked is not None:
            node = unpacked
    node.select = True
    tree.nodes.active = node
    return node
