"""Reversible assignment of consolidated baked materials and exporter-compatible maps."""

from contextlib import contextmanager
from pathlib import Path
import tempfile

import bpy
import numpy as np


def _poly_indices(obj):
    indices = np.empty(len(obj.data.polygons), dtype=np.int32)
    obj.data.polygons.foreach_get("material_index", indices)
    return indices


def _slot_value(obj, key, value):
    if value is None:
        if key in obj:
            del obj[key]
    else:
        obj[key] = value


def can_consolidate(obj):
    if len(obj.material_slots) < 2:
        return False
    slots = set(_poly_indices(obj).tolist())
    return sum(0 <= idx < len(obj.material_slots) and obj.material_slots[idx].material is not None for idx in slots) >= 2


def consolidate_slots(obj, baked):
    if obj.get("bp_consolidated_baked"):
        return
    count = len(obj.material_slots)
    mesh = obj.data
    shared = mesh.users > 1
    obj["bp_saved_slot_count"] = count
    obj["bp_saved_slot_index"] = obj.active_material_index
    if shared:
        if "bp_saved_poly_mat_indices" in obj:
            del obj["bp_saved_poly_mat_indices"]
    else:
        obj["bp_saved_poly_mat_indices"] = _poly_indices(obj).tolist()
    obj["bp_saved_slots_shared"] = shared
    obj["bp_consolidated_material"] = baked
    for idx, slot in enumerate(obj.material_slots):
        _slot_value(obj, f"bp_saved_proc_slot_{idx}", slot.material)
        _slot_value(obj, f"bp_saved_data_slot_{idx}", mesh.materials[idx] if idx < len(mesh.materials) else None)
        obj[f"bp_saved_link_slot_{idx}"] = slot.link

    if shared:
        for slot in obj.material_slots:
            slot.link = "OBJECT"
            slot.material = baked
    else:
        mesh.materials.clear()
        mesh.materials.append(baked)
        obj.active_material_index = 0
    obj["bp_consolidated_baked"] = True


def _linked_consolidated_siblings(obj, mesh, count):
    """Return other objects sharing `mesh` when every one of them is a consolidated sibling, else None."""
    others = [o for o in bpy.data.objects if o != obj and o.type == "MESH" and o.data == mesh]
    baked = obj.get("bp_consolidated_material")
    if others and all(o.get("bp_consolidated_baked") and o.get("bp_consolidated_material") == baked
                      and int(o.get("bp_saved_slot_count", 0)) == count for o in others):
        return others
    return None


def restore_slots(obj):
    if not obj.get("bp_consolidated_baked"):
        return False
    count = int(obj.get("bp_saved_slot_count", 0))
    if not count:
        return False
    mesh = obj.data
    siblings = None
    owns_polygons = mesh.users == 1
    if not obj.get("bp_saved_slots_shared") or len(obj.material_slots) != count:
        if mesh.users > 1:
            siblings = _linked_consolidated_siblings(obj, mesh, count)
            if siblings is None:
                obj.data = mesh = mesh.copy()
            owns_polygons = True
        mesh.materials.clear()
        for idx in range(count):
            mesh.materials.append(obj.get(f"bp_saved_data_slot_{idx}"))
    for idx, slot in enumerate(obj.material_slots):
        target_link = str(obj.get(f"bp_saved_link_slot_{idx}", "DATA"))
        if target_link == "DATA":
            if slot.link == "OBJECT":
                slot.material = None
            slot.link = "DATA"
        else:
            slot.link = "OBJECT"
            slot.material = obj.get(f"bp_saved_proc_slot_{idx}")
    if "bp_saved_poly_mat_indices" in obj:
        indices = np.array(obj["bp_saved_poly_mat_indices"], dtype=np.int32)
        if owns_polygons and len(indices) == len(mesh.polygons):
            mesh.polygons.foreach_set("material_index", indices)
            mesh.update()
    for sibling in siblings or ():
        sibling["bp_saved_slots_shared"] = True
        if "bp_saved_poly_mat_indices" in sibling:
            del sibling["bp_saved_poly_mat_indices"]
        baked = sibling.get("bp_consolidated_material")
        for slot in sibling.material_slots:
            slot.link = "OBJECT"
            slot.material = baked
    obj.active_material_index = min(int(obj.get("bp_saved_slot_index", 0)), count - 1)
    obj["bp_consolidated_baked"] = False
    return True


def matching_consolidated_material(obj):
    baked = obj.get("bp_consolidated_material")
    if not isinstance(baked, bpy.types.Material) or baked.get("bp_owner_obj_ref") != obj:
        return None
    if len(obj.material_slots) != int(obj.get("bp_saved_slot_count", 0)):
        return None
    for idx, slot in enumerate(obj.material_slots):
        if slot.material != obj.get(f"bp_saved_proc_slot_{idx}"):
            return None
    return baked


@contextmanager
def procedural_slot_views(objects):
    """Reopen consolidated sources while baking; re-consolidate only objects not reassigned on success."""
    restored = []
    reassigned = set()
    try:
        for obj in objects:
            if obj.get("bp_consolidated_baked"):
                baked = obj.get("bp_consolidated_material")
                if baked is not None and restore_slots(obj):
                    restored.append((obj, baked))
        yield reassigned
    finally:
        for obj, baked in restored:
            if obj.as_pointer() not in reassigned and not obj.get("bp_consolidated_baked"):
                consolidate_slots(obj, baked)


def add_gltf_occlusion(tree, source):
    def _is_valid_gltf_settings(group) -> bool:
        return (
            group is not None
            and getattr(group, "bl_idname", "") == "ShaderNodeTree"
            and any(
                item.item_type == "SOCKET" and item.name == "Occlusion" and item.in_out == "INPUT"
                for item in group.interface.items_tree
            )
        )

    settings = bpy.data.node_groups.get("glTF Settings")
    if not _is_valid_gltf_settings(settings):
        settings = next(
            (ng for ng in bpy.data.node_groups if ng.name.startswith("glTF Settings") and _is_valid_gltf_settings(ng)),
            None,
        )
    if settings is None:
        settings = bpy.data.node_groups.new("glTF Settings", "ShaderNodeTree")
        settings.interface.new_socket(name="Occlusion", in_out="INPUT", socket_type="NodeSocketFloat")
    node = tree.nodes.new("ShaderNodeGroup")
    node.node_tree = settings
    node.label = "glTF Settings"
    node.location = (100, -500)
    tree.links.new(source, node.inputs["Occlusion"])


def _flip_green(source, dest):
    pixels = np.empty(len(source.pixels), dtype=np.float32)
    source.pixels.foreach_get(pixels)
    pixels[1::4] = 1.0 - pixels[1::4]
    dest.pixels.foreach_set(pixels)
    dest.update()


def exporter_normal_image(source, filepath, *, udim_count=1):
    """Convert DirectX to a packed OpenGL image ready for a direct Normal Map link."""
    result = None
    try:
        if source.source != "TILED":
            result = bpy.data.images.new(
                f"{source.name} OpenGL", *source.size, alpha=False, float_buffer=source.is_float,
            )
            result.colorspace_settings.name = "Non-Color"
            _flip_green(source, result)
            result.pack()
        else:
            filename = Path(filepath).name
            with tempfile.TemporaryDirectory(prefix="bp_gl_normal_") as temp_dir:
                base = Path(temp_dir)
                converted_tiles = []
                for tile in source.tiles:
                    number = tile.number
                    if not 1001 <= number < 1001 + udim_count:
                        continue
                    from .baker import _replace_udim_tile_number

                    tile_name = _replace_udim_tile_number(filename, number)
                    tile_path = Path(filepath).with_name(tile_name)
                    if not tile_path.is_file():
                        continue
                    image = bpy.data.images.load(str(tile_path), check_existing=False)
                    converted = None
                    try:
                        image.colorspace_settings.name = "Non-Color"
                        # Convert through a float Non-Color buffer so EXR writing
                        # cannot linearize byte-valued normal components.
                        converted = bpy.data.images.new(
                            "#bp_temp_gl_tile", *image.size, alpha=False, float_buffer=True,
                        )
                        converted.colorspace_settings.name = "Non-Color"
                        _flip_green(image, converted)
                        converted.file_format = "OPEN_EXR"
                        converted.save(filepath=str(base / f"Normal.{number}.exr"))
                        converted_tiles.append(number)
                    finally:
                        if converted is not None:
                            bpy.data.images.remove(converted)
                        bpy.data.images.remove(image)
                if not converted_tiles:
                    return None
                result = bpy.data.images.load(str(base / f"Normal.{converted_tiles[0]}.exr"), check_existing=False)
                result.source = "TILED"
                result.filepath_raw = str(base / "Normal.<UDIM>.exr")
                for number in converted_tiles:
                    if number not in {tile.number for tile in result.tiles}:
                        result.tiles.new(number)
                for tile in list(result.tiles):
                    if tile.number not in converted_tiles:
                        result.tiles.remove(tile)
                result.colorspace_settings.name = "Non-Color"
                result.pack()
                if len(result.packed_files) != len(converted_tiles):
                    raise RuntimeError("Failed to pack every converted OpenGL normal tile")
                result.name = f"{source.name} OpenGL"
                result.filepath_raw = f"//{source.name} OpenGL.<UDIM>.exr"
        result["bp_baked_disk_image"] = True
        return result
    except (RuntimeError, OSError, ValueError):
        if result is not None:
            bpy.data.images.remove(result)
        return None
