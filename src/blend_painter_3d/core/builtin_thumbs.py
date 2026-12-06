"""Render and cache Cycles CPU thumbnails for supported built-in shader nodes."""

from dataclasses import dataclass, field
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import struct
from uuid import uuid4

import bmesh
import bpy
from mathutils import Vector

from .context_utils import ADDON_PACKAGE, ensure_material_node_tree
from .library_loader import _compute_library_group_hash


THUMB_SCHEMA_VERSION = 1
_THUMB_SIZE = 128
_IMPERFECTIONS = {
    "Edges": "Mask",
    "Cavity": "Mask",
    "All Edges": "Mask",
    "Normal Edge": "Mask",
    "Slope": "Mask",
    "Altitude": "Mask",
    "Directional Mask": "Mask",
    "BP Weathering": "All in One",
}
_STUDIO_CATEGORIES = {"grunges", "patterns", "metal", "normals"}


def _get_cache_dir(*, create=False):
    extension_path = getattr(bpy.utils, "extension_path_user", None)
    if extension_path is not None:
        try:
            path = extension_path(ADDON_PACKAGE, path="builtin_thumbs", create=create)
            if path:
                return Path(path)
        except (ValueError, RuntimeError, OSError):
            pass
    return Path(bpy.utils.user_resource("DATAFILES", path="blend_painter_3d/builtin_thumbs", create=create))


def _renderable_entries():
    from .utility_nodes import list_builtin_utility_entries

    return {
        name: category for category, name, _icon, _tags in list_builtin_utility_entries()
        if category in _STUDIO_CATEGORIES or name in _IMPERFECTIONS
    }


def list_renderable_builtin_names() -> list[str]:
    return list(_renderable_entries())


@lru_cache(maxsize=16)
def _load_manifest(path, _mtime, _size, _inode):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("schema_version") == THUMB_SCHEMA_VERSION:
            entries = data.get("entries")
            if isinstance(entries, dict):
                return entries
    except (OSError, ValueError):
        pass
    return {}


def _manifest_entries(cache_dir):
    path = cache_dir / "manifest.json"
    try:
        stamp = path.stat()
    except OSError:
        return {}
    return _load_manifest(path, stamp.st_mtime_ns, stamp.st_size, stamp.st_ino)


def _valid_png(path):
    try:
        with path.open("rb") as image:
            header = image.read(24)
            if len(header) != 24 or header[:8] != b"\x89PNG\r\n\x1a\n" or header[12:16] != b"IHDR":
                return False
            width, height = struct.unpack(">II", header[16:])
            image.seek(-12, os.SEEK_END)
            return min(width, height) >= 64 and image.read(8) == b"\x00\x00\x00\x00IEND"
    except OSError:
        return False


def _png_name(name, digest):
    slug = hashlib.sha256(name.encode("utf-8")).hexdigest()[:20]
    return f"{slug}-{digest}.png"


def _cached_path(cache_dir, name, entry):
    if not isinstance(entry, dict):
        return None
    digest = entry.get("hash")
    if not isinstance(digest, str) or len(digest) != 24 or any(c not in "0123456789abcdef" for c in digest):
        return None
    path = cache_dir / _png_name(name, digest)
    return path if _valid_png(path) else None


def get_cached_builtin_thumb(node_name: str, *, cache_dir: Path | None = None) -> Path | None:
    """Read the last valid thumbnail without building any shader graphs."""
    directory = Path(cache_dir) if cache_dir is not None else _get_cache_dir()
    return _cached_path(directory, node_name, _manifest_entries(directory).get(node_name))


def _write_manifest(cache_dir, name, digest):
    # Lock only publication so independent Blender sessions can keep each other's entries.
    with (cache_dir / "manifest.lock").open("a+b") as lock:
        lock.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX)
        entries = dict(_manifest_entries(cache_dir))
        entries[name] = {"hash": digest}
        manifest = {"schema_version": THUMB_SCHEMA_VERSION, "entries": entries}
        temp = cache_dir / f".manifest-{uuid4().hex}.tmp"
        try:
            temp.write_text(json.dumps(manifest, ensure_ascii=False, sort_keys=True), encoding="utf-8")
            os.replace(temp, cache_dir / "manifest.json")
        finally:
            temp.unlink(missing_ok=True)


@dataclass
class _ThumbJob:
    name: str
    category: str
    temp_png: Path
    owned: list = field(default_factory=list)
    digest: str = ""
    scene: bpy.types.Scene | None = None
    had_render_result: bool = True

    def new(self, collection, *args, **kwargs):
        block = collection.new(*args, **kwargs)
        self.owned.append((collection, block))
        return block

    def build_group(self):
        from .utility_nodes import build_builtin_utility_group

        collections = (bpy.data.images, bpy.data.node_groups)
        previous = [{block.as_pointer() for block in collection} for collection in collections]
        try:
            return build_builtin_utility_group(self.name)
        finally:
            for collection, existing in zip(collections, previous):
                self.owned.extend((collection, block) for block in collection if block.as_pointer() not in existing)

    def cleanup(self):
        try:
            self.temp_png.unlink(missing_ok=True)
        finally:
            try:
                if not self.had_render_result:
                    image = bpy.data.images.get("Render Result")
                    if image is not None and image.type == "RENDER_RESULT":
                        bpy.data.images.remove(image)
            finally:
                # Remove group users before the groups, including nested groups registered
                # by a builder in an order unrelated to their dependency direction.
                groups = []
                for collection, block in reversed(self.owned):
                    if isinstance(block, bpy.types.NodeTree):
                        groups.append(block)
                    else:
                        collection.remove(block, do_unlink=True)
                if groups:
                    bpy.data.batch_remove(ids=groups)
                self.owned.clear()


def _aim(object_, position, target=(0.0, 0.0, 0.0)):
    object_.location = position
    object_.rotation_euler = (Vector(target) - object_.location).to_track_quat("-Z", "Y").to_euler()


def _studio_mesh(job, material):
    mesh = job.new(bpy.data.meshes, "#bp_builtin_thumb_mesh")
    if job.category == "patterns":
        mesh.from_pydata([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)], [], [(0, 1, 2, 3)])
        uv = mesh.uv_layers.new(name="UVMap")
        for index, coord in enumerate(((0, 0), (1, 0), (1, 1), (0, 1))):
            uv.uv[index].vector = coord
    elif job.category == "imperfections":
        profile = [
            (-1, -0.25), (1, -0.25), (1, 0), (0.62, 0), (0.62, 0.37),
            (0.13, 0.37), (0.13, 0.02), (-0.08, 0.02), (-0.08, 0.25), (-1, 0.25),
        ]
        count = len(profile)
        vertices = [(x, y, z) for y in (-0.85, 0.85) for x, z in profile]
        sides = [(i, i + count, (i + 1) % count + count, (i + 1) % count) for i in range(count)]
        mesh.from_pydata(vertices, [], [tuple(range(count)), tuple(reversed(range(count, count * 2))), *sides])
    else:
        mesh_data = bmesh.new()
        try:
            bmesh.ops.create_uvsphere(mesh_data, u_segments=40, v_segments=24, radius=1.0, calc_uvs=True)
            for face in mesh_data.faces:
                face.smooth = True
            mesh_data.to_mesh(mesh)
        finally:
            mesh_data.free()
    mesh.update()
    mesh.materials.append(material)
    obj = job.new(bpy.data.objects, "#bp_builtin_thumb_object", mesh)
    job.scene.collection.objects.link(obj)
    if job.category == "imperfections":
        bevel = obj.modifiers.new("Rounded sample edges", "BEVEL")
        bevel.width = 0.045
        bevel.segments = 3


def _studio_material(job, group):
    material = job.new(bpy.data.materials, "#bp_builtin_thumb_material")
    tree = ensure_material_node_tree(material)
    surface = tree.get_output_node("ALL").inputs["Surface"]
    bsdf = surface.links[0].from_node
    preset = tree.nodes.new("ShaderNodeGroup")
    preset.node_tree = group
    if job.category == "patterns":
        emission = tree.nodes.new("ShaderNodeEmission")
        tree.links.new(preset.outputs["Color"], emission.inputs["Color"])
        tree.links.new(emission.outputs[0], surface)
    elif job.category == "metal":
        tree.links.new(preset.outputs["Color"], bsdf.inputs["Base Color"])
        bsdf.inputs["Metallic"].default_value = 1.0
        bsdf.inputs["Roughness"].default_value = 0.22
    elif job.category == "normals":
        tree.links.new(preset.outputs["Normal"], bsdf.inputs["Normal"])
        bsdf.inputs["Base Color"].default_value = (0.45, 0.45, 0.45, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.28
        bsdf.inputs["Metallic"].default_value = 0.15
    else:
        source = "Result" if job.category == "grunges" else _IMPERFECTIONS[job.name]
        if "Normal" in preset.outputs and job.category == "grunges":
            tree.links.new(preset.outputs["Normal"], bsdf.inputs["Normal"])
            preset.inputs["Normal Strength"].default_value = 0.10
        contrast = tree.nodes.new("ShaderNodeMapRange")
        contrast.clamp = True
        contrast.inputs["To Min"].default_value = 0.025
        contrast.inputs["To Max"].default_value = 0.8
        tree.links.new(preset.outputs[source], contrast.inputs["Value"])
        tree.links.new(contrast.outputs["Result"], bsdf.inputs["Base Color"])
        tree.links.new(contrast.outputs["Result"], bsdf.inputs["Emission Color"])
        bsdf.inputs["Emission Strength"].default_value = 0.35
        bsdf.inputs["Roughness"].default_value = 0.66
    return material


def _prepare_studio(job, group):
    scene = job.new(bpy.data.scenes, "#bp_builtin_thumb_scene")
    job.scene = scene
    scene["bp_builtin_thumb_scene"] = True
    world = job.new(bpy.data.worlds, "#bp_builtin_thumb_world")
    scene.world = world
    world.color = (0.10, 0.10, 0.10)
    _studio_mesh(job, _studio_material(job, group))
    camera = job.new(bpy.data.cameras, "#bp_builtin_thumb_camera")
    camera.type = "ORTHO"
    camera.ortho_scale = 2.12 if job.category == "patterns" else 2.65
    camera_obj = job.new(bpy.data.objects, camera.name, camera)
    scene.collection.objects.link(camera_obj)
    scene.camera = camera_obj
    position = {
        "patterns": (0.0, 0.0, 3.0),
        "imperfections": (2.9, -4.0, 3.4),
    }.get(job.category, (0.0, -4.2, 0.9))
    _aim(camera_obj, position)
    for label, position, energy, size in (
        ("key", (2.6, -2.2, 2.4), 325.0, 2.0),
        ("fill", (-2.8, -1.8, 0.8), 140.0, 2.8),
        ("rim", (0.4, 2.8, 2.2), 230.0, 1.7),
    ):
        light = job.new(bpy.data.lights, f"#bp_builtin_thumb_{label}", type="AREA")
        light.energy = energy
        light.size = size
        light_obj = job.new(bpy.data.objects, light.name, light)
        scene.collection.objects.link(light_obj)
        _aim(light_obj, position)
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 12
    scene.cycles.use_denoising = False
    scene.cycles.max_bounces = 4
    scene.render.resolution_x = _THUMB_SIZE
    scene.render.resolution_y = _THUMB_SIZE
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.filepath = str(job.temp_png)
    scene.view_settings.view_transform = "Standard"


class _BuiltinThumbRunner:
    """Drive one isolated render at a time in a synchronous loop or a modal timer."""

    def __init__(self, target_names=None, *, force=False, cache_dir=None, progress_cb=None):
        self.cache_dir = Path(cache_dir) if cache_dir is not None else _get_cache_dir(create=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.categories = _renderable_entries()
        if isinstance(target_names, str):
            target_names = (target_names,)
        self.names = tuple(dict.fromkeys(self.categories if target_names is None else target_names))
        self.force = force
        self.progress_cb = progress_cb
        self.stats = {"generated": 0, "skipped": 0, "failed": 0}
        self.errors = []
        self.job = None
        self.completed = 0
        self.cancel_requested = False

    def _render_cancel(self, _scene):
        if self.job is not None:
            self.cancel_requested = True

    def _record(self, status, name):
        self.stats[status] += 1
        self.completed += 1
        if self.progress_cb is not None:
            self.progress_cb(self.completed, len(self.names), name)

    def _close_job(self):
        handlers = bpy.app.handlers.render_cancel
        if self._render_cancel in handlers:
            handlers.remove(self._render_cancel)
        if self.job is not None:
            job, self.job = self.job, None
            job.cleanup()

    def _publish(self, job):
        if not _valid_png(job.temp_png):
            raise RuntimeError("Cycles did not produce a valid thumbnail PNG")
        target = self.cache_dir / _png_name(job.name, job.digest)
        os.replace(job.temp_png, target)
        _write_manifest(self.cache_dir, job.name, job.digest)

    def _start_render(self, job, sync):
        if sync:
            return bpy.ops.render.render("EXEC_DEFAULT", write_still=True, scene=job.scene.name)
        bpy.app.handlers.render_cancel.append(self._render_cancel)
        view = bpy.context.preferences.view
        display_type = view.render_display_type
        try:
            view.render_display_type = "NONE"
            return bpy.ops.render.render("INVOKE_DEFAULT", write_still=True, scene=job.scene.name)
        finally:
            view.render_display_type = display_type

    def step(self, *, sync=False) -> bool:
        """Process or poll the current item. Return True when the run is finished."""
        if self.job is not None:
            if bpy.app.is_job_running("RENDER"):
                return False
            job = self.job
            status = None
            try:
                # Blender's native render modal can consume Esc without calling this
                # runner's modal or render handler. A cancelled still writes no file.
                if not self.cancel_requested and not job.temp_png.is_file():
                    self.cancel_requested = True
                if not self.cancel_requested:
                    self._publish(job)
                    status = "generated"
            except (OSError, RuntimeError) as exc:
                self.errors.append(f"{job.name}: {exc}")
                status = "failed"
            finally:
                self._close_job()
            if status is not None:
                self._record(status, job.name)
            return self.cancel_requested or self.completed >= len(self.names)

        if self.cancel_requested or self.completed >= len(self.names):
            return True
        if not sync and bpy.app.is_job_running("RENDER"):
            return False
        name = self.names[self.completed]
        category = self.categories.get(name)
        if category is None:
            self._record("skipped", name)
            return self.completed >= len(self.names)
        self.job = job = _ThumbJob(name, category, self.cache_dir / f".{uuid4().hex}.tmp.png")
        status = None
        waiting = False
        try:
            group = job.build_group()
            job.digest = _compute_library_group_hash(group)
            entry = _manifest_entries(self.cache_dir).get(name)
            if (not self.force and isinstance(entry, dict) and entry.get("hash") == job.digest
                    and _cached_path(self.cache_dir, name, entry) is not None):
                status = "skipped"
            else:
                _prepare_studio(job, group)
                job.had_render_result = bpy.data.images.get("Render Result") is not None
                result = self._start_render(job, sync)
                if "RUNNING_MODAL" in result:
                    waiting = True
                    return False
                if "FINISHED" not in result:
                    raise RuntimeError("Cycles thumbnail render was cancelled")
                self._publish(job)
                status = "generated"
        except (OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
            self.errors.append(f"{name}: {exc}")
            status = "failed"
        finally:
            if not waiting:
                self._close_job()
        if status is not None:
            self._record(status, name)
        return self.completed >= len(self.names)


def generate_builtin_thumbnails(target_names=None, *, force=False, cache_dir=None,
                                progress_cb=None) -> dict[str, int]:
    runner = _BuiltinThumbRunner(target_names, force=force, cache_dir=cache_dir, progress_cb=progress_cb)
    try:
        while not runner.step(sync=True):
            pass
    finally:
        runner._close_job()
    return runner.stats
