"""Native Blender asset metadata and catalog integration for saved Blend Painter files."""

import os
from pathlib import Path
import tempfile
from uuid import NAMESPACE_URL, uuid5

import bpy
import numpy as np


def catalog_id(category):
    return str(uuid5(NAMESPACE_URL, f"blend-painter-3d/catalog/{category}"))


def write_catalogs(directory):
    from .user_materials import USER_MATERIAL_CATEGORIES

    catalogs = {
        category: f"Materials/{label.replace(' / ', ' & ')}"
        for category, label in USER_MATERIAL_CATEGORIES
    }
    catalogs["LAYER_PRESETS"] = "Layer Presets"
    path = directory / "blender_assets.cats.txt"
    old = path.read_text(encoding="utf-8-sig") if path.exists() else ""
    if not old.strip():
        old = "VERSION 1\n"
    known = {line.partition(":")[0].strip() for line in old.splitlines() if ":" in line}
    additions = []
    for category, name in catalogs.items():
        uid = catalog_id(category)
        if uid not in known:
            additions.append(f"{uid}:{name}:{name.rsplit('/', 1)[-1]}")
    if not additions:
        return
    with tempfile.TemporaryDirectory(prefix=".bp_catalog_", dir=directory) as staged:
        updated = Path(staged) / path.name
        updated.write_text(old.rstrip() + "\n" + "\n".join(additions) + "\n", encoding="utf-8")
        os.replace(updated, path)


def mark_asset(datablock, category, tags, thumbnail):
    datablock.asset_mark()
    metadata = datablock.asset_data
    label = "Layer Preset" if category == "LAYER_PRESETS" else f"Saved Material ({category})"
    metadata.description = f"3D Blend Painter {label}"
    metadata.catalog_id = catalog_id(category)
    metadata.use_preferred_import_method = True
    metadata.preferred_import_method = "APPEND"
    for tag in (category, *tags):
        if tag:
            metadata.tags.new(tag, skip_if_exists=True)
    if thumbnail.is_file():
        image = bpy.data.images.load(str(thumbnail), check_existing=False)
        try:
            width, height = image.size
            if width and height:
                pixels = np.empty(width * height * 4, dtype=np.float32)
                image.pixels.foreach_get(pixels)
                preview = datablock.preview_ensure()
                preview.image_size = (width, height)
                preview.image_pixels_float.foreach_set(pixels)
        finally:
            bpy.data.images.remove(image)


def register_asset_library(context, directory):
    write_catalogs(directory)
    libraries = context.preferences.filepaths.asset_libraries
    resolved = directory.resolve()
    library = None
    for entry in libraries:
        if not entry.path:
            continue
        try:
            if Path(bpy.path.abspath(entry.path)).resolve() == resolved:
                library = entry
                break
        except (OSError, ValueError):
            continue
    if library is None:
        library = libraries.new(name="3D Blend Painter Materials", directory=str(resolved))
    try:
        library.import_method = "APPEND_REUSE"
    except TypeError:
        # Blender's dynamic enum can omit reuse for a preferences-defined library.
        library.import_method = "APPEND"
    return library


def sync_saved_material_assets(entries):
    """Asset-mark saved files from older releases without touching their JSON or PNG."""
    upgraded = 0
    for entry in entries:
        path = entry.blend_path
        try:
            with bpy.data.libraries.load(str(path), assets_only=True) as (data_from, _data_to):
                if entry.datablock_name in data_from.materials:
                    continue
        except (OSError, RuntimeError, ValueError):
            continue
        before = set(bpy.data.user_map())
        conflicting_material = None
        try:
            with bpy.data.libraries.load(str(path)) as (data_from, data_to):
                name = entry.datablock_name
                if name not in data_from.materials:
                    if len(data_from.materials) != 1:
                        continue
                    name = data_from.materials[0]
                data_to.materials = [name]
            mat = data_to.materials[0]
            if mat is None:
                continue
            if mat.asset_data is not None:
                continue
            if mat.name != name:
                cand_conflict = bpy.data.materials.get(name)
                if cand_conflict is not None and cand_conflict.library is None:
                    conflicting_material = cand_conflict
                    conflicting_material.name = "#bp_asset_sync_local"
                    mat.name = name
            mark_asset(mat, entry.category, entry.tags, entry.thumb_path)
            with tempfile.TemporaryDirectory(prefix=".bp_asset_sync_", dir=path.parent) as staged:
                output = Path(staged) / path.name
                bpy.data.libraries.write(str(output), {mat}, fake_user=True, compress=True)
                os.replace(output, path)
            upgraded += 1
        except (OSError, RuntimeError, ValueError):
            continue
        finally:
            appended = set(bpy.data.user_map()) - before
            if appended:
                bpy.data.batch_remove(ids=appended)
            if conflicting_material is not None:
                conflicting_material.name = name
    return upgraded
