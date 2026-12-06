"""Shared UDIM atlas packing, content fingerprinting, O(1) UV routing, and fast shader group mapping."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import re
import struct
import tempfile
import zlib

import bpy
import numpy as np

from .node_builders import mix_sockets

_UDIM_RE = re.compile(r"<UDIM>", re.IGNORECASE)
_UVTILE_RE = re.compile(r"<UVTILE>", re.IGNORECASE)
_UDIM_NUM_RE = re.compile(r"(?<!\d)(1\d{3}|2000)(?!\d)")
_UVTILE_NUM_RE = re.compile(r"(?<![A-Za-z0-9])(u(?:[1-9]|10)_v(?:[1-9]\d*|100))(?!\d)", re.IGNORECASE)
_IMG_CONTENT_CACHE: dict[int, tuple[tuple, bool, str]] = {}

_DATA_LINEAR_CSPACES = frozenset(
    {
        "Non-Color",
        "Raw",
        "Generic Data",
        "Linear Rec.709",
        "Linear",
        "scene_linear",
    }
)
_SRGB_CSPACES = frozenset({"sRGB", "sRGB - Display"})
_DISPLAY_P3_CSPACES = frozenset({"Display P3", "sRGB Encoded P3-D65"})
_LINEAR_P3_CSPACES = frozenset({"Linear DCI-P3 D65"})
_GAMMA_REC709_CSPACES: dict[str, float] = {
    "Gamma 1.8 Encoded Rec.709": 1.8,
    "Gamma 2.2 Encoded Rec.709": 2.2,
    "Gamma 2.4 Encoded Rec.709": 2.4,
    "Rec.1886": 2.4,
}
_LINEAR_REC2020_CSPACES = frozenset({"Linear Rec.2020"})
_ACESCG_CSPACES = frozenset({"ACEScg"})
_SUPPORTED_BYTE_CSPACES = (
    _DATA_LINEAR_CSPACES
    | _SRGB_CSPACES
    | _DISPLAY_P3_CSPACES
    | _LINEAR_P3_CSPACES
    | frozenset(_GAMMA_REC709_CSPACES.keys())
    | _LINEAR_REC2020_CSPACES
    | _ACESCG_CSPACES
)

# Exact OCIO / CIE D65 primaries conversion matrices to Linear Rec.709 (scene_linear)
_M_P3_D65_TO_REC709 = np.array(
    [
        [1.22494018, -0.22494018, 0.0],
        [-0.04205695, 1.04205695, 0.0],
        [-0.01963755, -0.07863605, 1.09827360],
    ],
    dtype=np.float32,
)
_M_REC2020_TO_REC709 = np.array(
    [
        [1.66049100, -0.58764114, -0.07284986],
        [-0.12455047, 1.13289990, -0.00834942],
        [-0.01815076, -0.10057890, 1.11872966],
    ],
    dtype=np.float32,
)
_M_ACESCG_TO_REC709 = np.array(
    [
        [1.70505099, -0.62179212, -0.08325887],
        [-0.13025642, 1.14080479, -0.01054837],
        [-0.02400336, -0.12896898, 1.15297234],
    ],
    dtype=np.float32,
)


def srgb_to_linear_np(rgb: np.ndarray) -> np.ndarray:
    """Convert IEC 61966-2-1 sRGB values to linear RGB."""
    arr = np.asarray(rgb, dtype=np.float32)
    return np.where(
        arr <= 0.04045,
        arr / 12.92,
        np.power(np.maximum(arr + 0.055, 0.0) / 1.055, 2.4),
    ).astype(np.float32)


def can_convert_image_colorspace(img: bpy.types.Image | None) -> bool:
    """Return True if `img`'s colorspace can be converted to exact scene_linear in Python."""
    if img is None:
        return False
    if bool(getattr(img, "is_float", False)):
        return True
    cs = getattr(getattr(img, "colorspace_settings", None), "name", "sRGB") or "sRGB"
    return cs in _SUPPORTED_BYTE_CSPACES


def _convert_rgba_via_blender_ocio(rgba: np.ndarray, cs_name: str) -> np.ndarray | None:
    """Convert an RGBA float32 array in `cs_name` to scene_linear via Blender's OpenColorIO OPEN_EXR export."""
    sc = getattr(bpy.context, "scene", None)
    if sc is None:
        return None
    orig_shape = rgba.shape
    flat = np.ascontiguousarray(rgba, dtype=np.float32).reshape((-1, 4))
    n_px = int(flat.shape[0])
    if n_px <= 0:
        return np.array(rgba, dtype=np.float32, copy=True)

    if len(orig_shape) == 3 and orig_shape[0] > 0 and orig_shape[1] > 0 and orig_shape[0] * orig_shape[1] == n_px:
        h, w = int(orig_shape[0]), int(orig_shape[1])
    else:
        w = min(n_px, 4096)
        h = (n_px + w - 1) // w

    total_px = w * h
    if total_px != n_px:
        padded = np.zeros((total_px, 4), dtype=np.float32)
        padded[:n_px] = flat
        buf_in = padded
    else:
        buf_in = flat

    iset = sc.render.image_settings
    vs = sc.view_settings
    prev_iset = (iset.file_format, iset.color_mode, iset.color_depth, iset.exr_codec)
    prev_vs = (vs.view_transform, vs.look, float(vs.exposure), float(vs.gamma))
    tmp_src = None
    tmp_exr = None
    try:
        tmp_src = bpy.data.images.new("#bp_tmp_ocio_src", w, h, alpha=True, float_buffer=False)
        tmp_src.colorspace_settings.name = cs_name
        if getattr(tmp_src.colorspace_settings, "name", "") != cs_name:
            return None
        tmp_src.pixels.foreach_set(buf_in.ravel())

        iset.file_format = "OPEN_EXR"
        iset.color_mode = "RGBA"
        iset.color_depth = "32"
        iset.exr_codec = "ZIP"
        vs.view_transform = "Raw"
        vs.look = "None"
        vs.exposure = 0.0
        vs.gamma = 1.0

        with tempfile.TemporaryDirectory(prefix="bp_ocio_lin_") as td:
            exr_fp = Path(td) / "linear.exr"
            tmp_src.save_render(str(exr_fp), scene=sc)
            if not exr_fp.exists():
                return None
            tmp_exr = bpy.data.images.load(str(exr_fp), check_existing=False)
            loaded = read_single_image_rgba(tmp_exr)
            if loaded is None:
                return None
            out_arr = loaded[0].reshape((total_px, 4))[:n_px].copy()
            out_arr[:, 3] = flat[:, 3]
            return out_arr.reshape(orig_shape)
    except (RuntimeError, OSError, TypeError, ValueError):
        return None
    finally:
        iset.file_format, iset.color_mode, iset.color_depth, iset.exr_codec = prev_iset
        vs.view_transform, vs.look, vs.exposure, vs.gamma = prev_vs
        if tmp_exr is not None and tmp_exr.name in bpy.data.images:
            bpy.data.images.remove(tmp_exr, do_unlink=True)
        if tmp_src is not None and tmp_src.name in bpy.data.images:
            bpy.data.images.remove(tmp_src, do_unlink=True)


def try_image_rgba_to_shader_linear(rgba: np.ndarray, img: bpy.types.Image) -> np.ndarray | None:
    """Convert image pixel RGBA array into exact scene_linear RGBA, or return None if conversion fails."""
    arr = np.array(rgba, dtype=np.float32, copy=True)
    if bool(getattr(img, "is_float", False)):
        return arr
    cs = getattr(getattr(img, "colorspace_settings", None), "name", "sRGB") or "sRGB"
    if cs in _DATA_LINEAR_CSPACES:
        return arr
    if cs in _SRGB_CSPACES:
        arr[..., :3] = srgb_to_linear_np(np.clip(arr[..., :3], 0.0, 1.0))
        return arr
    if cs in _DISPLAY_P3_CSPACES:
        lin_p3 = srgb_to_linear_np(np.clip(arr[..., :3], 0.0, 1.0))
        arr[..., :3] = np.matmul(lin_p3, _M_P3_D65_TO_REC709.T)
        return arr
    if cs in _LINEAR_P3_CSPACES:
        arr[..., :3] = np.matmul(arr[..., :3], _M_P3_D65_TO_REC709.T)
        return arr
    if cs in _GAMMA_REC709_CSPACES:
        gamma = float(_GAMMA_REC709_CSPACES[cs])
        arr[..., :3] = np.power(np.clip(arr[..., :3], 0.0, 1.0), gamma).astype(np.float32)
        return arr
    if cs in _LINEAR_REC2020_CSPACES:
        arr[..., :3] = np.matmul(arr[..., :3], _M_REC2020_TO_REC709.T)
        return arr
    if cs in _ACESCG_CSPACES:
        arr[..., :3] = np.matmul(arr[..., :3], _M_ACESCG_TO_REC709.T)
        return arr
    return _convert_rgba_via_blender_ocio(arr, cs)


def image_rgba_to_shader_linear(rgba: np.ndarray, img: bpy.types.Image) -> np.ndarray:
    """Convert image pixel RGBA array into exact scene_linear RGBA matching ShaderNodeTexImage output."""
    res = try_image_rgba_to_shader_linear(rgba, img)
    if res is None:
        cs = getattr(getattr(img, "colorspace_settings", None), "name", "")
        raise ValueError(f"Unsupported colorspace '{cs}' cannot be converted to scene linear.")
    return res


def reset_content_cache() -> None:
    """Clear cached image content fingerprints."""
    _IMG_CONTENT_CACHE.clear()


@dataclass(slots=True)
class AtlasPlacement:
    """Destination rectangle & source tile mapping inside the 1001..2000 UDIM atlas."""

    dst_u0: int
    dst_v0: int
    tu_min: int
    tv_min: int
    tu_max: int
    tv_max: int
    is_tiled: bool
    tile_map: tuple[tuple[int, int], ...]

    def offset_vec(self) -> tuple[float, float, float]:
        """Return `(du, dv, mode)` where mode is `1.0` for single-tile REPEAT and `2.0` for TILED."""
        if self.is_tiled:
            return (float(self.dst_u0 - self.tu_min), float(self.dst_v0 - self.tv_min), 2.0)
        return (float(self.dst_u0), float(self.dst_v0), 1.0)

    def bbox_rgba(self) -> tuple[float, float, float, float]:
        """Return `(tu_min, tv_min, tu_max + 1, tv_max + 1)` source UV bounds."""
        return (float(self.tu_min), float(self.tv_min), float(self.tu_max + 1), float(self.tv_max + 1))


def map_groups_to_materials(target_groups: list[bpy.types.NodeTree]) -> dict[int, set[bpy.types.Material]]:
    """Map each ShaderNodeTree pointer in `target_groups` to Materials referencing it (direct or nested).

    Walks only `bpy.data.node_groups` and `bpy.data.materials` instead of `bpy.data.user_map`,
    avoiding O(N_objects) scans in large scenes.
    """
    result: dict[int, set[bpy.types.Material]] = {g.as_pointer(): set() for g in target_groups}
    if not target_groups:
        return result

    child_to_parents: dict[int, set[int]] = {}
    for nt in bpy.data.node_groups:
        if nt.type != "SHADER":
            continue
        pptr = nt.as_pointer()
        for n in nt.nodes:
            if n.type == "GROUP" and n.node_tree is not None:
                cptr = n.node_tree.as_pointer()
                child_to_parents.setdefault(cptr, set()).add(pptr)

    tree_to_mats: dict[int, set[bpy.types.Material]] = {}
    for mat in bpy.data.materials:
        nt = getattr(mat, "node_tree", None)
        if nt is None:
            continue
        for n in nt.nodes:
            if n.type == "GROUP" and n.node_tree is not None:
                cptr = n.node_tree.as_pointer()
                tree_to_mats.setdefault(cptr, set()).add(mat)

    for g in target_groups:
        root_ptr = g.as_pointer()
        mats = result[root_ptr]
        visited: set[int] = {root_ptr}
        stack: list[int] = [root_ptr]
        while stack:
            cur = stack.pop()
            if cur in tree_to_mats:
                mats.update(tree_to_mats[cur])
            for parent_ptr in child_to_parents.get(cur, ()):
                if parent_ptr not in visited:
                    visited.add(parent_ptr)
                    stack.append(parent_ptr)
    return result


def tile_number_to_uvtile(tile_num: int) -> str:
    """Convert a 4-digit UDIM tile number (e.g. 1002) to `<UVTILE>` token (`u2_v1`)."""
    t = max(0, int(tile_num) - 1001)
    u = (t % 10) + 1
    v = (t // 10) + 1
    return f"u{u}_v{v}"


def resolve_udim_tile_filepath(raw_fp: str, tile_num: int) -> str:
    """Substitute `<UDIM>`, `<UVTILE>`, `u<U>_v<V>`, or 4-digit tile number in a UDIM image path."""
    if not raw_fp:
        return ""
    t_num = int(tile_num)
    if _UDIM_RE.search(raw_fp):
        return _UDIM_RE.sub(str(t_num), raw_fp)
    uvtile_tok = tile_number_to_uvtile(t_num)
    if _UVTILE_RE.search(raw_fp):
        return _UVTILE_RE.sub(uvtile_tok, raw_fp)
    p = Path(raw_fp)
    uv_matches = list(_UVTILE_NUM_RE.finditer(p.name))
    if uv_matches:
        last_uv = uv_matches[-1]
        new_name = p.name[: last_uv.start()] + uvtile_tok + p.name[last_uv.end() :]
        return str(p.with_name(new_name))
    matches = list(_UDIM_NUM_RE.finditer(p.name))
    if matches:
        last = matches[-1]
        new_name = p.name[: last.start()] + str(t_num) + p.name[last.end() :]
        return str(p.with_name(new_name))
    return raw_fp


def discover_udim_sequence(filepath: str | Path) -> tuple[str, list[int], dict[int, Path], bool] | None:
    """Detect UDIM/UVTILE sequence on disk for `filepath`, returning `(template_path, tile_nums, tile_files, is_explicit)`."""
    raw_str = str(filepath or "").strip()
    if not raw_str:
        return None
    try:
        abs_fp = Path(bpy.path.abspath(raw_str))
    except Exception:
        abs_fp = Path(raw_str)
    parent = abs_fp.parent
    name = abs_fp.name
    if not name or not parent.exists() or not parent.is_dir():
        return None

    is_explicit = False
    use_uvtile = False
    prefix = ""
    suffix = ""

    m_udim = _UDIM_RE.search(name)
    m_uvtile = _UVTILE_RE.search(name)
    if m_udim is not None:
        is_explicit = True
        prefix = name[: m_udim.start()]
        suffix = name[m_udim.end() :]
    elif m_uvtile is not None:
        is_explicit = True
        use_uvtile = True
        prefix = name[: m_uvtile.start()]
        suffix = name[m_uvtile.end() :]
    else:
        uv_matches = list(_UVTILE_NUM_RE.finditer(name))
        if uv_matches:
            last_uv = uv_matches[-1]
            use_uvtile = True
            prefix = name[: last_uv.start()]
            suffix = name[last_uv.end() :]
        else:
            num_matches = list(_UDIM_NUM_RE.finditer(name))
            if not num_matches:
                return None
            last_num = num_matches[-1]
            t_val = int(last_num.group(1))
            if t_val < 1001 or t_val > 2000:
                return None
            prefix = name[: last_num.start()]
            suffix = name[last_num.end() :]

    if use_uvtile:
        template_name = f"{prefix}<UVTILE>{suffix}"
        pat = re.compile(rf"^{re.escape(prefix)}[uU]([1-9]|10)_[vV](\d+){re.escape(suffix)}$")
    else:
        template_name = f"{prefix}<UDIM>{suffix}"
        pat = re.compile(rf"^{re.escape(prefix)}(1\d{{3}}|2000){re.escape(suffix)}$")

    tile_files: dict[int, Path] = {}
    try:
        for entry in parent.iterdir():
            m = pat.match(entry.name)
            if m is None or not entry.is_file():
                continue
            if use_uvtile:
                u_idx = int(m.group(1))
                v_idx = int(m.group(2))
                if u_idx < 1 or u_idx > 10 or v_idx < 1 or v_idx > 100:
                    continue
                tnum = 1001 + (u_idx - 1) + (v_idx - 1) * 10
            else:
                tnum = int(m.group(1))
            if 1001 <= tnum <= 2000:
                tile_files[tnum] = entry
    except OSError:
        return None

    if not tile_files:
        return None
    tile_nums = sorted(tile_files.keys())
    return (str(parent / template_name), tile_nums, tile_files, is_explicit)


def should_load_as_udim(
    filepath: str | Path,
    *,
    use_udim_detecting: bool = True,
    force_udim: bool = False,
    check_existing: bool = True,
) -> tuple[str, list[int], dict[int, Path]] | None:
    """Return `(template_path, tile_nums, tile_files)` when `filepath` should be imported as a `TILED` UDIM image."""
    if not use_udim_detecting:
        return None
    seq = discover_udim_sequence(filepath)
    if seq is None:
        return None
    template_fp, tile_nums, tile_files, is_explicit = seq
    if is_explicit or force_udim:
        return (template_fp, tile_nums, tile_files)
    if ".<UDIM>." not in Path(template_fp).name:
        return None
    if len(tile_nums) > 1 and 1001 in tile_files:
        return (template_fp, tile_nums, tile_files)
    # A known sequence can retain its first tile in the project after its disk file has gone.
    if check_existing and any(
        len(img.tiles) > 1 and any(tile.number == 1001 for tile in img.tiles)
        for img in _images_by_path(template_fp, "TILED")
    ):
        return (template_fp, tile_nums, tile_files)
    return None


def _images_by_path(filepath: str, source: str) -> Iterator[bpy.types.Image]:
    """Find images by their original paths, accounting for linked libraries."""
    target = os.path.normcase(os.path.normpath(bpy.path.abspath(filepath)))
    for image in bpy.data.images:
        if image.source != source:
            continue
        raw_path = image.filepath_raw or image.filepath
        if raw_path and os.path.normcase(os.path.normpath(bpy.path.abspath(raw_path, library=image.library))) == target:
            yield image


def load_image_or_udim(
    filepath: str | Path,
    *,
    use_udim_detecting: bool = True,
    force_udim: bool = False,
    check_existing: bool = True,
) -> tuple[bpy.types.Image, list[int]]:
    """Load `filepath` either as a `TILED` UDIM sequence (returning `(img, tile_nums)`) or single `FILE` (`(img, [])`)."""
    udim_info = should_load_as_udim(
        filepath, use_udim_detecting=use_udim_detecting, force_udim=force_udim, check_existing=check_existing,
    )
    if udim_info is not None:
        template_fp, tile_nums, tile_files = udim_info
        if check_existing:
            matches = list(_images_by_path(template_fp, "TILED"))
            # Prefer the project copy when it holds edits or packed source tiles.
            matches.sort(key=lambda image: not (image.is_dirty or image.packed_files))
            for existing in matches:
                existing_tnums = {tile.number for tile in existing.tiles}
                if existing_tnums.issuperset(tile_nums):
                    return existing, sorted(existing_tnums)
            if matches and (matches[0].is_dirty or matches[0].packed_files):
                raise RuntimeError(
                    f"'{matches[0].name}' has packed tiles or unsaved edits. "
                    "Add the new tiles to that image in Blender's Image Editor."
                )

        # Build a new candidate before assignment. Existing images can have other users.
        img = bpy.data.images.load(str(tile_files[tile_nums[0]]), check_existing=False)
        try:
            img.name = Path(template_fp).name
            img.source = "TILED"
            img.filepath_raw = template_fp
            new_tnums = {tile.number for tile in img.tiles}
            for tnum in tile_nums:
                if tnum not in new_tnums:
                    img.tiles.new(tile_number=tnum)
            for tile in list(img.tiles):
                if tile.number not in tile_files:
                    img.tiles.remove(tile)
            img.reload()
        except (OSError, RuntimeError, ValueError):
            bpy.data.images.remove(img, do_unlink=True)
            raise
        return img, tile_nums

    existing = next(_images_by_path(str(filepath), "FILE"), None) if check_existing else None
    img = existing if existing is not None else bpy.data.images.load(str(filepath), check_existing=False)
    return (img, [])


def read_single_image_rgba(img: bpy.types.Image) -> tuple[np.ndarray, int, int] | None:
    """Read RGBA pixels of a single-tile (or tile 1001) image into a `(H, W, 4)` float32 array."""
    # Trigger lazy pixel decode before querying size on freshly loaded/reloaded images
    px_len = len(img.pixels)
    w, h = int(img.size[0]), int(img.size[1])
    expected_len = w * h * 4
    if w > 0 and h > 0 and px_len == expected_len:
        buf = np.empty(expected_len, dtype=np.float32)
        img.pixels.foreach_get(buf)
        return buf.reshape((h, w, 4)), w, h
    return None


def find_packed_udim_file(img: bpy.types.Image, tile_num: int):
    """Locate matching ImagePackedFile entry for `tile_num` on a packed TILED image."""
    packed_files = getattr(img, "packed_files", ())
    for ipf in packed_files:
        if getattr(ipf, "packed_file", None) is None:
            continue
        if int(getattr(ipf, "tile_number", 0)) == tile_num:
            return ipf
    uvtile_tok = tile_number_to_uvtile(tile_num)
    pat_num = re.compile(rf"(?<!\d){int(tile_num)}(?!\d)")
    pat_uv = re.compile(rf"(?<![A-Za-z0-9]){re.escape(uvtile_tok)}(?!\d)", re.IGNORECASE)
    for ipf in packed_files:
        if getattr(ipf, "packed_file", None) is None:
            continue
        fp_str = str(getattr(ipf, "filepath", "") or "")
        if pat_num.search(fp_str) or pat_uv.search(fp_str):
            return ipf
    return None


def _match_temp_image_colorspace(tmp_im: bpy.types.Image, src_img: bpy.types.Image) -> None:
    """Copy `src_img`'s colorspace onto `tmp_im` before pixel decode so 16-bit PNG tiles match tile 1001."""
    src_cs = getattr(getattr(src_img, "colorspace_settings", None), "name", "")
    if src_cs:
        try:
            tmp_im.colorspace_settings.name = src_cs
        except (TypeError, ValueError, RuntimeError):
            pass


def _read_udim_tiles_via_copy(
    img: bpy.types.Image, tile_nums: list[int], *, live=False,
) -> dict[int, tuple[np.ndarray, int, int]]:
    """Export a copy of a TILED image to a temporary folder to extract the requested tiles."""
    existing = {int(t.number) for t in getattr(img, "tiles", ())}
    wanted = [int(t) for t in tile_nums if int(t) in existing]
    if not wanted:
        return {}

    copy_im = None
    tmp_ims: list[bpy.types.Image] = []
    out: dict[int, tuple[np.ndarray, int, int]] = {}
    is_float = bool(getattr(img, "is_float", False))
    fmt = "OPEN_EXR" if is_float else "PNG"
    ext = "exr" if is_float else "png"
    sc = getattr(bpy.context, "scene", None) or (bpy.data.scenes[0] if bpy.data.scenes else None)
    iset = sc.render.image_settings if sc is not None and not live else None
    prev_iset = (
        (iset.file_format, iset.color_mode, iset.color_depth, iset.exr_codec)
        if iset is not None
        else None
    )
    try:
        with tempfile.TemporaryDirectory(prefix="bp_udim_sample_") as td:
            tmp_dir = Path(td)
            target = str(tmp_dir / f"udim_tile.<UDIM>.{ext}")
            if live:
                # Copying a Blender image datablock does not reliably copy unsaved tiles.
                # Saving the live buffers as a copy keeps the original paths and dirty state.
                original_format = img.file_format
                try:
                    if original_format != fmt:
                        img.file_format = fmt
                    img.save(filepath=target, save_copy=True)
                finally:
                    if img.file_format != original_format:
                        img.file_format = original_format
            else:
                copy_im = img.copy()
                if not (copy_im.is_dirty or copy_im.has_data or copy_im.packed_files):
                    try:
                        copy_im.pack()
                    except RuntimeError:
                        pass
                if iset is not None:
                    iset.file_format = fmt
                    iset.color_mode = "RGBA"
                    iset.color_depth = "32" if is_float else "16"
                    if is_float:
                        iset.exr_codec = "ZIP"
                copy_im.filepath_raw = target
                copy_im.file_format = fmt
                copy_im.save()
            for tnum in wanted:
                tile_fp = tmp_dir / f"udim_tile.{tnum}.{ext}"
                if tile_fp.exists() and tile_fp.is_file():
                    tmp_im = bpy.data.images.load(str(tile_fp), check_existing=False)
                    tmp_ims.append(tmp_im)
                    _match_temp_image_colorspace(tmp_im, img)
                    res = read_single_image_rgba(tmp_im)
                    if res is not None:
                        out[tnum] = res
    except (RuntimeError, OSError):
        return out
    finally:
        if prev_iset is not None and iset is not None:
            iset.file_format, iset.color_mode, iset.color_depth, iset.exr_codec = prev_iset
        for tmp_im in tmp_ims:
            if tmp_im.name in bpy.data.images:
                bpy.data.images.remove(tmp_im, do_unlink=True)
        if copy_im is not None and copy_im.name in bpy.data.images:
            bpy.data.images.remove(copy_im, do_unlink=True)
    return out


def read_udim_tile_rgba(img: bpy.types.Image, tile_num: int) -> tuple[np.ndarray, int, int] | None:
    """Read RGBA pixels for `tile_num` from in-memory pixels, packed_files, disk, or image copy."""
    if not any(tile.number == tile_num for tile in img.tiles):
        return None
    if img.tiles[0].number == tile_num:
        res = read_single_image_rgba(img)
        if res is not None:
            return res

    if bool(getattr(img, "is_dirty", False)):
        got = _read_udim_tiles_via_copy(img, [tile_num])
        if tile_num in got:
            return got[tile_num]

    ipf = find_packed_udim_file(img, tile_num)
    if ipf is not None:
        raw_bytes = bytes(getattr(ipf.packed_file, "data", b"") or b"")
        if raw_bytes:
            suffix = Path(str(getattr(ipf, "filepath", "") or "")).suffix or ".png"
            tmp_im = None
            try:
                with tempfile.TemporaryDirectory(prefix="bp_packed_udim_") as td:
                    tile_fp = Path(td) / f"packed_{tile_num}{suffix}"
                    tile_fp.write_bytes(raw_bytes)
                    tmp_im = bpy.data.images.load(str(tile_fp), check_existing=False)
                    _match_temp_image_colorspace(tmp_im, img)
                    res = read_single_image_rgba(tmp_im)
                    if res is not None:
                        return res
            except (RuntimeError, OSError):
                pass
            finally:
                if tmp_im is not None and tmp_im.name in bpy.data.images:
                    bpy.data.images.remove(tmp_im, do_unlink=True)

    raw_fp = img.filepath_raw or img.filepath
    if raw_fp:
        tile_raw = resolve_udim_tile_filepath(raw_fp, tile_num)
        abs_fp = Path(bpy.path.abspath(tile_raw, library=getattr(img, "library", None)))
        try:
            disk_ok = abs_fp.exists() and abs_fp.is_file()
        except OSError:
            disk_ok = False
        if disk_ok:
            tmp_im = None
            try:
                tmp_im = bpy.data.images.load(str(abs_fp), check_existing=False)
                _match_temp_image_colorspace(tmp_im, img)
                res = read_single_image_rgba(tmp_im)
                if res is not None:
                    return res
            except (RuntimeError, OSError):
                pass
            finally:
                if tmp_im is not None and tmp_im.name in bpy.data.images:
                    bpy.data.images.remove(tmp_im, do_unlink=True)

    if not bool(getattr(img, "is_dirty", False)):
        return _read_udim_tiles_via_copy(img, [tile_num]).get(tile_num)
    return None


def read_all_udim_tiles_rgba(
    img: bpy.types.Image, tile_nums: list[int], *, live=False,
) -> dict[int, tuple[np.ndarray, int, int]] | None:
    """Read RGBA pixels for every tile in `tile_nums`, returning `None` if any requested tile fails."""
    if not tile_nums:
        return {}

    wanted = sorted({int(t) for t in tile_nums})
    if not {tile.number for tile in img.tiles}.issuperset(wanted):
        return None
    if live:
        tiles = _read_udim_tiles_via_copy(img, wanted, live=True)
        return tiles if len(tiles) == len(wanted) else None
    results: dict[int, tuple[np.ndarray, int, int]] = {}
    is_dirty = bool(getattr(img, "is_dirty", False))

    if is_dirty:
        results.update(_read_udim_tiles_via_copy(img, wanted))
        if len(results) == len(wanted):
            return results

    first_tile = img.tiles[0].number
    if first_tile in wanted and first_tile not in results:
        first = read_single_image_rgba(img)
        if first is not None:
            results[first_tile] = first

    remaining = [t for t in wanted if t not in results]
    if remaining:
        raw_fp = img.filepath_raw or img.filepath
        lib = getattr(img, "library", None)
        packed_candidates: list[tuple[int, bytes, str]] = []
        disk_candidates: list[tuple[int, Path]] = []

        for tnum in remaining:
            ipf = find_packed_udim_file(img, tnum)
            if ipf is not None:
                raw_bytes = bytes(getattr(ipf.packed_file, "data", b"") or b"")
                if raw_bytes:
                    suffix = Path(str(getattr(ipf, "filepath", "") or "")).suffix or ".png"
                    packed_candidates.append((tnum, raw_bytes, suffix))
                    continue
            if raw_fp:
                tile_raw = resolve_udim_tile_filepath(raw_fp, tnum)
                abs_fp = Path(bpy.path.abspath(tile_raw, library=lib))
                try:
                    if abs_fp.exists() and abs_fp.is_file():
                        disk_candidates.append((tnum, abs_fp))
                except OSError:
                    pass

        tmp_ims: list[bpy.types.Image] = []
        try:
            if packed_candidates:
                with tempfile.TemporaryDirectory(prefix="bp_packed_udims_") as td:
                    td_path = Path(td)
                    for tnum, raw_bytes, suffix in packed_candidates:
                        tile_fp = td_path / f"packed_{tnum}{suffix}"
                        tile_fp.write_bytes(raw_bytes)
                        tmp_im = bpy.data.images.load(str(tile_fp), check_existing=False)
                        tmp_ims.append(tmp_im)
                        _match_temp_image_colorspace(tmp_im, img)
                        res = read_single_image_rgba(tmp_im)
                        if res is not None:
                            results[tnum] = res
            for tnum, abs_fp in disk_candidates:
                tmp_im = bpy.data.images.load(str(abs_fp), check_existing=False)
                tmp_ims.append(tmp_im)
                _match_temp_image_colorspace(tmp_im, img)
                res = read_single_image_rgba(tmp_im)
                if res is not None:
                    results[tnum] = res
        except (RuntimeError, OSError):
            pass
        finally:
            for tmp_im in tmp_ims:
                if tmp_im.name in bpy.data.images:
                    bpy.data.images.remove(tmp_im, do_unlink=True)

    still_missing = [t for t in wanted if t not in results]
    if still_missing and not is_dirty:
        results.update(_read_udim_tiles_via_copy(img, still_missing))

    if len(results) != len(wanted):
        return None
    return results


def is_image_decodable(img: bpy.types.Image | None) -> bool:
    """Return True if `img` has valid dimensions and its pixel data can be decoded."""
    if img is None:
        return False
    if getattr(img, "source", "") == "TILED":
        tnums = sorted({int(t.number) for t in getattr(img, "tiles", ())})
        if not tnums:
            return False
        loaded_map = read_all_udim_tiles_rgba(img, tnums)
        return bool(loaded_map)
    return read_single_image_rgba(img) is not None


def collect_updated_image_ptrs(depsgraph) -> set[int]:
    """Return pointers of specific `bpy.types.Image` datablocks listed in `depsgraph.updates`."""
    if depsgraph is None or not depsgraph.id_type_updated("IMAGE"):
        return set()
    ptrs: set[int] = set()
    for upd in depsgraph.updates:
        uid = getattr(upd, "id", None)
        if isinstance(uid, bpy.types.Image):
            orig = getattr(uid, "original", uid)
            ptrs.add(orig.as_pointer())
            by_name = bpy.data.images.get(orig.name)
            if by_name is not None:
                ptrs.add(by_name.as_pointer())
    return ptrs


def _collect_image_meta_key(img: bpy.types.Image) -> tuple:
    """Gather lightweight metadata BEFORE accessing `img.pixels` so `has_data` reset after reload is preserved."""
    is_tiled = getattr(img, "source", "") == "TILED"
    is_dirty = bool(getattr(img, "is_dirty", False))
    sz = (int(img.size[0]), int(img.size[1]))
    is_float = bool(getattr(img, "is_float", False))
    cs = getattr(getattr(img, "colorspace_settings", None), "name", "")
    raw_fp = img.filepath_raw or img.filepath or ""
    lib = getattr(img, "library", None)

    if is_tiled:
        tiles = tuple(sorted(int(t.number) for t in getattr(img, "tiles", ())))
        tile_meta: list[tuple] = []
        for t in tiles:
            ipf = find_packed_udim_file(img, t)
            if ipf is not None and getattr(ipf, "packed_file", None) is not None:
                pf_t = ipf.packed_file
                tile_meta.append((t, "P", pf_t.as_pointer(), int(getattr(pf_t, "size", 0))))
                continue
            if raw_fp:
                abs_fp = Path(bpy.path.abspath(resolve_udim_tile_filepath(raw_fp, t), library=lib))
                try:
                    st = abs_fp.stat()
                    tile_meta.append((t, "D", int(st.st_mtime_ns), int(st.st_size)))
                    continue
                except OSError:
                    pass
            tile_meta.append((t, "M"))
        return ("TILED", is_dirty, sz, is_float, cs, raw_fp, tiles, tuple(tile_meta))

    pf = getattr(img, "packed_file", None)
    if pf is not None:
        return ("SINGLE", is_dirty, sz, is_float, cs, raw_fp, "P", pf.as_pointer(), int(getattr(pf, "size", 0)))
    if raw_fp:
        abs_fp = Path(bpy.path.abspath(raw_fp, library=lib))
        try:
            st = abs_fp.stat()
            return ("SINGLE", is_dirty, sz, is_float, cs, raw_fp, "D", int(st.st_mtime_ns), int(st.st_size))
        except OSError:
            pass
    return ("SINGLE", is_dirty, sz, is_float, cs, raw_fp, "M")


def get_image_content_token(img: bpy.types.Image | None, *, force_check: bool = False) -> str:
    """Return a stable digest reflecting actual image pixel/colorspace content without missing reloads."""
    if img is None:
        return ""

    iptr = img.as_pointer()
    is_tiled = getattr(img, "source", "") == "TILED"
    has_data = bool(getattr(img, "has_data", False))
    sz = (int(img.size[0]), int(img.size[1]))
    meta_key = _collect_image_meta_key(img)

    cached = _IMG_CONTENT_CACHE.get(iptr)
    if (
        cached is not None
        and not force_check
        and not (cached[1] and not has_data)
        and cached[0] == meta_key
        and sz[0] > 0
        and sz[1] > 0
    ):
        return cached[2]

    h = hashlib.blake2b(digest_size=12)
    h.update(repr(meta_key).encode("utf-8", errors="replace"))
    if is_tiled:
        tiles = sorted(int(t.number) for t in getattr(img, "tiles", ()))
        loaded_map = read_all_udim_tiles_rgba(img, tiles)
        if loaded_map is None:
            h.update(b":UNREADABLE:")
        else:
            for tnum in tiles:
                arr, tw, th = loaded_map[tnum]
                h.update(struct.pack("<III", tnum, tw, th))
                h.update(arr.tobytes())
    else:
        loaded = read_single_image_rgba(img)
        if loaded is None:
            h.update(b":EMPTY:")
        else:
            arr, tw, th = loaded
            h.update(struct.pack("<II", tw, th))
            h.update(arr.tobytes())

    digest = h.hexdigest()
    meta_after = _collect_image_meta_key(img) if sz == (0, 0) else meta_key
    if len(_IMG_CONTENT_CACHE) >= 256 and iptr not in _IMG_CONTENT_CACHE:
        _IMG_CONTENT_CACHE.pop(next(iter(_IMG_CONTENT_CACHE)))
    _IMG_CONTENT_CACHE[iptr] = (meta_after, bool(getattr(img, "has_data", False)), digest)
    return digest


def inspect_image_atlas_footprint(img: bpy.types.Image | None) -> tuple[bool, list[int], int, int, int, int] | None:
    """Inspect whether `img` can be placed in the shared UDIM atlas and return its tile bounding box."""
    if img is None or not can_convert_image_colorspace(img):
        return None
    if getattr(img, "source", "") == "TILED":
        tnums = sorted({int(t.number) for t in getattr(img, "tiles", ())})
        if not tnums or any(t < 1001 or t > 2000 for t in tnums):
            return None
        us = [(t - 1001) % 10 for t in tnums]
        vs = [(t - 1001) // 10 for t in tnums]
        return (True, tnums, min(us), min(vs), max(us), max(vs))

    px_len = len(img.pixels)
    w, h = int(img.size[0]), int(img.size[1])
    if w > 0 and h > 0 and px_len == w * h * 4:
        return (False, [1001], 0, 0, 0, 0)
    return None


def pack_images_into_udim_grid(
    images: list[bpy.types.Image],
    prev_placements: dict[int, AtlasPlacement] | None = None,
) -> dict[int, AtlasPlacement]:
    """Pack unique single-tile & TILED images onto the 10x100 (1001..2000) UDIM grid.

    When `prev_placements` is provided, images whose tile footprint is unchanged retain
    their existing destination coordinates so unrelated material atlases are not disturbed.
    """
    occ = np.zeros((100, 10), dtype=bool)
    placements: dict[int, AtlasPlacement] = {}
    seen_ptrs: set[int] = set()
    footprints: list[tuple[int, bool, list[int], int, int, int, int]] = []

    for img in images:
        if img is None:
            continue
        iptr = img.as_pointer()
        if iptr in seen_ptrs:
            continue
        seen_ptrs.add(iptr)

        fp = inspect_image_atlas_footprint(img)
        if fp is None:
            continue
        is_tiled, tnums, tu_min, tv_min, tu_max, tv_max = fp
        w = tu_max - tu_min + 1
        h = tv_max - tv_min + 1
        if w > 10 or h > 100:
            continue
        footprints.append((iptr, is_tiled, tnums, tu_min, tv_min, tu_max, tv_max))

    if prev_placements:
        for iptr, is_tiled, tnums, tu_min, tv_min, tu_max, tv_max in footprints:
            prev = prev_placements.get(iptr)
            if prev is None:
                continue
            if (
                prev.is_tiled == is_tiled
                and prev.tu_min == tu_min
                and prev.tv_min == tv_min
                and prev.tu_max == tu_max
                and prev.tv_max == tv_max
                and tuple(src_t for src_t, _dst_t in prev.tile_map) == tuple(tnums)
            ):
                w = tu_max - tu_min + 1
                h = tv_max - tv_min + 1
                u0, v0 = prev.dst_u0, prev.dst_v0
                if 0 <= u0 <= 10 - w and 0 <= v0 <= 100 - h and not occ[v0 : v0 + h, u0 : u0 + w].any():
                    occ[v0 : v0 + h, u0 : u0 + w] = True
                    placements[iptr] = prev

    for iptr, is_tiled, tnums, tu_min, tv_min, tu_max, tv_max in footprints:
        if iptr in placements:
            continue
        w = tu_max - tu_min + 1
        h = tv_max - tv_min + 1

        placed: tuple[int, int] | None = None
        for v0 in range(0, 101 - h):
            for u0 in range(0, 11 - w):
                if not occ[v0 : v0 + h, u0 : u0 + w].any():
                    occ[v0 : v0 + h, u0 : u0 + w] = True
                    placed = (u0, v0)
                    break
            if placed is not None:
                break

        if placed is None:
            continue

        u0, v0 = placed
        tmap = tuple(
            (
                t,
                1001 + (v0 + (((t - 1001) // 10) - tv_min)) * 10 + (u0 + (((t - 1001) % 10) - tu_min)),
            )
            for t in tnums
        )
        placements[iptr] = AtlasPlacement(
            dst_u0=u0,
            dst_v0=v0,
            tu_min=tu_min,
            tv_min=tv_min,
            tu_max=tu_max,
            tv_max=tv_max,
            is_tiled=is_tiled,
            tile_map=tmap,
        )
    return placements


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", zlib.crc32(chunk_type + data) & 0xFFFFFFFF)


def _write_png_bytes(path: Path, width: int, height: int, bit_depth: int, color_type: int, scanlines_u8: np.ndarray) -> None:
    raw = np.empty((height, 1 + scanlines_u8.shape[1]), dtype=np.uint8)
    raw[:, 0] = 0
    raw[:, 1:] = scanlines_u8
    ihdr = struct.pack(">IIBBBBB", width, height, bit_depth, color_type, 0, 0, 0)
    idat = zlib.compress(raw.tobytes(), level=1)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr) + _png_chunk(b"IDAT", idat) + _png_chunk(b"IEND", b""))


def write_png_u8_rgb(path: Path, arr_rgba: np.ndarray) -> None:
    """Encode bottom-up float32 (H, W, 4) RGBA buffer into an 8-bit RGB PNG."""
    top_down = np.nan_to_num(arr_rgba[::-1, :, :3], nan=0.0, posinf=1.0, neginf=0.0)
    h, w = top_down.shape[0], top_down.shape[1]
    pix = np.rint(np.clip(top_down, 0.0, 1.0) * 255.0).astype(np.uint8).reshape((h, w * 3))
    _write_png_bytes(path, w, h, 8, 2, pix)


def write_png_u16_rgb(path: Path, arr_rgba: np.ndarray) -> None:
    """Encode bottom-up float32 (H, W, 4) RGBA buffer into a 16-bit RGB PNG."""
    top_down = np.nan_to_num(arr_rgba[::-1, :, :3], nan=0.0, posinf=1.0, neginf=0.0)
    h, w = top_down.shape[0], top_down.shape[1]
    pix = np.rint(np.clip(top_down, 0.0, 1.0) * 65535.0).astype(">u2").view(np.uint8).reshape((h, w * 6))
    _write_png_bytes(path, w, h, 16, 2, pix)


def write_png_u16_gray(path: Path, arr_rgba: np.ndarray) -> None:
    """Encode bottom-up float32 (H, W, 4) linear buffer into a 16-bit grayscale PNG matching Color->Float luminance."""
    top_down = np.nan_to_num(arr_rgba[::-1, :, :3], nan=0.0, posinf=1.0, neginf=0.0)
    r, g, b = top_down[..., 0], top_down[..., 1], top_down[..., 2]
    if np.allclose(r, g, atol=1e-6) and np.allclose(r, b, atol=1e-6):
        lum = r
    else:
        lum = 0.2126729 * r + 0.7151521 * g + 0.0721750 * b
    h, w = lum.shape[0], lum.shape[1]
    pix = np.rint(np.clip(lum, 0.0, 1.0) * 65535.0).astype(">u2").view(np.uint8).reshape((h, w * 2))
    _write_png_bytes(path, w, h, 16, 0, pix)


def _write_exr_tile(path: Path, arr_rgba: np.ndarray) -> None:
    """Write a float32 RGBA tile via a temporary OpenEXR image for HDR values outside [0, 1]."""
    h, w = arr_rgba.shape[0], arr_rgba.shape[1]
    sc = getattr(bpy.context, "scene", None) or (bpy.data.scenes[0] if bpy.data.scenes else None)
    iset = sc.render.image_settings if sc is not None else None
    prev_iset = (iset.file_format, iset.color_mode, iset.color_depth, iset.exr_codec) if iset is not None else None
    tmp = bpy.data.images.new("#bp_tmp_exr_tile", w, h, alpha=True, float_buffer=True, is_data=True)
    try:
        tmp.colorspace_settings.name = "Non-Color"
        clean_rgba = np.nan_to_num(arr_rgba, nan=0.0, posinf=65504.0, neginf=-65504.0)
        tmp.pixels.foreach_set(np.ascontiguousarray(clean_rgba, dtype=np.float32).ravel())
        if iset is not None:
            iset.file_format = "OPEN_EXR"
            iset.color_mode = "RGBA"
            iset.color_depth = "32"
            iset.exr_codec = "ZIP"
        tmp.filepath_raw = str(path)
        tmp.file_format = "OPEN_EXR"
        tmp.save()
    finally:
        if prev_iset is not None and iset is not None:
            iset.file_format, iset.color_mode, iset.color_depth, iset.exr_codec = prev_iset
        if tmp.name in bpy.data.images:
            bpy.data.images.remove(tmp, do_unlink=True)


def build_packed_udim_atlas(
    atlas_name: str,
    tile_arrays: list[tuple[int, np.ndarray]],
    *,
    mode: str,
    colorspace: str,
    flag_prop: str,
) -> bpy.types.Image | None:
    """Assemble and pack a multi-tile TILED UDIM image from memory arrays without bpy.ops.

    `mode` must be one of 'RGB_U8', 'RGB_U16', 'GRAY_U16', or 'RGBA_EXR'.
    """
    if not tile_arrays:
        return None
    sorted_tiles = sorted(tile_arrays, key=lambda item: int(item[0]))
    ext = "exr" if mode == "RGBA_EXR" else "png"

    atlas: bpy.types.Image | None = None
    with tempfile.TemporaryDirectory(prefix="bp_udim_atlas_") as td:
        tmp_dir = Path(td)
        for tnum, arr in sorted_tiles:
            tile_fp = tmp_dir / f"atlas.{int(tnum)}.{ext}"
            if mode == "RGB_U8":
                write_png_u8_rgb(tile_fp, arr)
            elif mode == "RGB_U16":
                write_png_u16_rgb(tile_fp, arr)
            elif mode == "GRAY_U16":
                write_png_u16_gray(tile_fp, arr)
            elif mode == "RGBA_EXR":
                _write_exr_tile(tile_fp, arr)
            else:
                raise ValueError(f"Unsupported UDIM atlas mode: {mode}")

        first_num = int(sorted_tiles[0][0])
        first_fp = tmp_dir / f"atlas.{first_num}.{ext}"
        try:
            atlas = bpy.data.images.load(str(first_fp), check_existing=False)
            atlas.name = atlas_name
            atlas.source = "TILED"
            atlas.filepath = str(tmp_dir / f"atlas.<UDIM>.{ext}")

            target_nums = {int(tnum) for tnum, _arr in sorted_tiles}
            # Add all missing target tiles BEFORE removing extra tiles so sparse atlases keep >= 1 tile
            existing_nums = {int(t.number) for t in atlas.tiles}
            for tnum, _arr in sorted_tiles:
                t_i = int(tnum)
                if t_i not in existing_nums:
                    atlas.tiles.new(tile_number=t_i)
                    existing_nums.add(t_i)
            for tile in list(atlas.tiles):
                if int(tile.number) not in target_nums:
                    atlas.tiles.remove(tile)

            atlas.colorspace_settings.name = colorspace
            atlas.reload()
            atlas.pack()
            actual_nums = {int(t.number) for t in atlas.tiles}
            if actual_nums != target_nums:
                raise RuntimeError(
                    f"UDIM atlas tiles missing after reload/pack: expected {sorted(target_nums)}, got {sorted(actual_nums)}"
                )
            atlas[flag_prop] = True
        except Exception:
            if atlas is not None and atlas.name in bpy.data.images:
                try:
                    bpy.data.images.remove(atlas, do_unlink=True)
                except (ReferenceError, RuntimeError):
                    pass
            raise
    return atlas


def build_udim_atlas_uv_nodes(
    ng: bpy.types.NodeTree,
    off_attr_name: str,
    bbox_attr_name: str,
    role_prop: str,
    role_val: str,
    base_y: float,
    *,
    has_tiled: bool = False,
) -> tuple[bpy.types.NodeSocket, bpy.types.NodeSocket]:
    """Build O(1) per-object UDIM atlas UV transform & validity nodes.

    Supports single-tile REPEAT images (via FRACTION wrapping) and multi-tile TILED UDIMs
    (with source bounding-box gating to prevent out-of-range UVs from bleeding across tiles).
    """
    nodes = ng.nodes
    links = ng.links

    def _new(bl_idname: str, name: str, x: float, y: float) -> bpy.types.Node:
        n = nodes.new(bl_idname)
        n[role_prop] = role_val
        n.name = name
        n.location = (x, y)
        return n

    off_attr = _new("ShaderNodeAttribute", "BP_Atlas_OffAttr", -2360.0, base_y - 40.0)
    off_attr.attribute_type = "OBJECT"
    off_attr.attribute_name = off_attr_name

    sep_off = _new("ShaderNodeSeparateXYZ", "BP_Atlas_SepOff", -2160.0, base_y - 40.0)
    links.new(off_attr.outputs["Vector"], sep_off.inputs["Vector"])

    tile_off = _new("ShaderNodeCombineXYZ", "BP_Atlas_TileOff", -1960.0, base_y - 20.0)
    tile_off.inputs["Z"].default_value = 0.0
    links.new(sep_off.outputs["X"], tile_off.inputs["X"])
    links.new(sep_off.outputs["Y"], tile_off.inputs["Y"])

    uv_node = _new("ShaderNodeUVMap", "BP_Atlas_UV", -2160.0, base_y + 140.0)
    uv_node.uv_map = ""

    uv_frac = _new("ShaderNodeVectorMath", "BP_Atlas_UVFrac", -1960.0, base_y + 140.0)
    uv_frac.operation = "FRACTION"
    links.new(uv_node.outputs["UV"], uv_frac.inputs[0])

    uv_max = _new("ShaderNodeVectorMath", "BP_Atlas_UVClampMax", -1780.0, base_y + 140.0)
    uv_max.operation = "MINIMUM"
    uv_max.inputs[1].default_value = (0.99999, 0.99999, 0.0)
    links.new(uv_frac.outputs["Vector"], uv_max.inputs[0])

    use_atlas = _new("ShaderNodeMath", "BP_Atlas_UseGate", -1960.0, base_y - 180.0)
    use_atlas.operation = "GREATER_THAN"
    use_atlas.inputs[1].default_value = 0.5
    links.new(sep_off.outputs["Z"], use_atlas.inputs[0])

    if not has_tiled:
        final_uv = _new("ShaderNodeVectorMath", "BP_Atlas_FinalUV", -1400.0, base_y + 40.0)
        final_uv.operation = "ADD"
        links.new(uv_max.outputs["Vector"], final_uv.inputs[0])
        links.new(tile_off.outputs["Vector"], final_uv.inputs[1])
        return (final_uv.outputs["Vector"], use_atlas.outputs["Value"])

    is_tiled = _new("ShaderNodeMath", "BP_Atlas_IsTiled", -1960.0, base_y - 320.0)
    is_tiled.operation = "GREATER_THAN"
    is_tiled.inputs[1].default_value = 1.5
    links.new(sep_off.outputs["Z"], is_tiled.inputs[0])

    base_uv = _new("ShaderNodeMix", "BP_Atlas_BaseUV", -1600.0, base_y + 120.0)
    base_uv.data_type = "VECTOR"
    base_uv.factor_mode = "UNIFORM"
    base_uv.clamp_factor = True
    bf, ba, bb, br = mix_sockets(base_uv)
    links.new(is_tiled.outputs["Value"], bf)
    links.new(uv_max.outputs["Vector"], ba)
    links.new(uv_node.outputs["UV"], bb)

    shifted_uv = _new("ShaderNodeVectorMath", "BP_Atlas_ShiftedUV", -1420.0, base_y + 80.0)
    shifted_uv.operation = "ADD"
    links.new(br, shifted_uv.inputs[0])
    links.new(tile_off.outputs["Vector"], shifted_uv.inputs[1])

    bbox_attr = _new("ShaderNodeAttribute", "BP_Atlas_BBoxAttr", -2360.0, base_y - 420.0)
    bbox_attr.attribute_type = "OBJECT"
    bbox_attr.attribute_name = bbox_attr_name

    sep_uv = _new("ShaderNodeSeparateXYZ", "BP_Atlas_SepUV", -2160.0, base_y - 320.0)
    links.new(uv_node.outputs["UV"], sep_uv.inputs["Vector"])

    sep_bbox = _new("ShaderNodeSeparateColor", "BP_Atlas_SepBBox", -2160.0, base_y - 460.0)
    links.new(bbox_attr.outputs["Color"], sep_bbox.inputs["Color"])

    bad_ulo = _new("ShaderNodeMath", "BP_Atlas_BadULo", -1960.0, base_y - 460.0)
    bad_ulo.operation = "LESS_THAN"
    links.new(sep_uv.outputs["X"], bad_ulo.inputs[0])
    links.new(sep_bbox.outputs["Red"], bad_ulo.inputs[1])

    bad_vlo = _new("ShaderNodeMath", "BP_Atlas_BadVLo", -1960.0, base_y - 580.0)
    bad_vlo.operation = "LESS_THAN"
    links.new(sep_uv.outputs["Y"], bad_vlo.inputs[0])
    links.new(sep_bbox.outputs["Green"], bad_vlo.inputs[1])

    ok_uhi = _new("ShaderNodeMath", "BP_Atlas_OkUHi", -1960.0, base_y - 700.0)
    ok_uhi.operation = "LESS_THAN"
    links.new(sep_uv.outputs["X"], ok_uhi.inputs[0])
    links.new(sep_bbox.outputs["Blue"], ok_uhi.inputs[1])

    ok_vhi = _new("ShaderNodeMath", "BP_Atlas_OkVHi", -1960.0, base_y - 820.0)
    ok_vhi.operation = "LESS_THAN"
    links.new(sep_uv.outputs["Y"], ok_vhi.inputs[0])
    links.new(bbox_attr.outputs["Alpha"], ok_vhi.inputs[1])

    ok_hi = _new("ShaderNodeMath", "BP_Atlas_OkHi", -1780.0, base_y - 740.0)
    ok_hi.operation = "MULTIPLY"
    links.new(ok_uhi.outputs["Value"], ok_hi.inputs[0])
    links.new(ok_vhi.outputs["Value"], ok_hi.inputs[1])

    bad_lo = _new("ShaderNodeMath", "BP_Atlas_BadLo", -1780.0, base_y - 520.0)
    bad_lo.operation = "MAXIMUM"
    links.new(bad_ulo.outputs["Value"], bad_lo.inputs[0])
    links.new(bad_vlo.outputs["Value"], bad_lo.inputs[1])

    in_bbox = _new("ShaderNodeMath", "BP_Atlas_InBBox", -1600.0, base_y - 620.0)
    in_bbox.operation = "SUBTRACT"
    in_bbox.use_clamp = True
    links.new(ok_hi.outputs["Value"], in_bbox.inputs[0])
    links.new(bad_lo.outputs["Value"], in_bbox.inputs[1])

    oob_tiled = _new("ShaderNodeMath", "BP_Atlas_OOBTiled", -1420.0, base_y - 480.0)
    oob_tiled.operation = "SUBTRACT"
    oob_tiled.use_clamp = True
    links.new(is_tiled.outputs["Value"], oob_tiled.inputs[0])
    links.new(in_bbox.outputs["Value"], oob_tiled.inputs[1])

    final_uv = _new("ShaderNodeMix", "BP_Atlas_FinalUV", -1240.0, base_y + 40.0)
    final_uv.data_type = "VECTOR"
    final_uv.factor_mode = "UNIFORM"
    final_uv.clamp_factor = True
    ff, fa, fb, fr = mix_sockets(final_uv)
    fb.default_value = (-1.0, -1.0, 0.0)
    links.new(oob_tiled.outputs["Value"], ff)
    links.new(shifted_uv.outputs["Vector"], fa)

    return (fr, use_atlas.outputs["Value"])
