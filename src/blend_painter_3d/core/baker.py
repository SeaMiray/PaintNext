"""Fast GPU-accelerated PBR baker, NumPy channel packer, size optimizer & smart node cache."""

from __future__ import annotations

from collections import deque
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
import math
import os
from pathlib import Path
from time import perf_counter
import shutil
import tempfile

import bmesh
import bpy
import numpy as np

from .bake_presets import (
    GAME_ENGINE_PRESETS,
    ShaderExportFeatures,
    analyze_shader_export_features,
    resolve_constant_scalar,
)

from .context_utils import (
    count_real_node_group_users,
    ensure_material_node_tree,
    get_edit_node_tree,
    get_node_by_type,
    get_scene_props,
    link_sockets,
    popup_message,
)
from .node_builders import mix_sockets
from .preview_engine import ensure_cycles_gpu


def _resolve_output_dir(context: bpy.types.Context, raw_dir: str) -> Path | None:
    raw = (raw_dir or "//Textures").strip()
    if raw.startswith("//"):
        if not bpy.data.filepath:
            return None
        base = Path(bpy.data.filepath).parent
        rel = raw[2:].lstrip("/\\")
        return base / rel if rel else base
    return Path(bpy.path.abspath(raw))


def _format_map_filename(
    template: str,
    obj_name: str,
    mat_name: str,
    map_name: str,
    res: int,
    ext: str,
) -> str:
    safe_tpl = template or "{obj}_{map}"
    try:
        stem = safe_tpl.format(obj=obj_name, mat=mat_name, map=map_name, res=res)
    except (KeyError, IndexError, ValueError):
        stem = f"{obj_name}_{map_name}"
    stem = "".join(c if c.isalnum() or c in ("_", "-", ".") else "_" for c in stem)
    return f"{stem}.{ext}"


def _replace_udim_tile_number(name: str, tile_num: int | str) -> str:
    """Replace only the trailing UDIM token (.<UDIM>. or .1001.) right before the file extension."""
    target = str(tile_num)
    if "<UDIM>" in name:
        head, tail = name.rsplit("<UDIM>", 1)
        return f"{head}{target}{tail}"
    dot_ext = name.rfind(".")
    if dot_ext > 5 and name[dot_ext - 5 : dot_ext] == ".1001":
        return f"{name[:dot_ext - 5]}.{target}{name[dot_ext:]}"
    return name


def _format_extension(fmt: str, is_normal: bool, has_alpha: bool = False) -> tuple[str, str]:
    """Return (resolved_blender_format, file_extension)."""
    if fmt == "JPEG" and (is_normal or has_alpha):
        return ("PNG", "png")
    ext_map = {
        "PNG": "png",
        "WEBP": "webp",
        "OPEN_EXR": "exr",
        "JPEG": "jpg",
    }
    return (fmt, ext_map.get(fmt, "png"))


def save_image_configured(
    image: bpy.types.Image,
    filepath: Path,
    fmt: str,
    is_data: bool,
    is_grayscale: bool,
    is_normal_or_height: bool,
    props,
    allowed_tiles: set[int] | None = None,
    has_alpha: bool = False,
) -> Path:
    """Save image (including multi-tile UDIM) with optimal RGB/RGBA/BW channels and color management."""
    scene = bpy.context.scene
    iset = scene.render.image_settings
    vs = scene.view_settings

    # Backup scene color & image settings
    prev_iset = (
        iset.file_format,
        iset.color_mode,
        iset.color_depth,
        iset.compression,
        iset.quality,
        iset.exr_codec,
    )
    prev_vs = (vs.view_transform, vs.look, vs.exposure, vs.gamma)
    prev_alpha_mode = getattr(image, "alpha_mode", None)
    saved_path = filepath

    try:
        resolved_fmt, _ = _format_extension(fmt, is_normal_or_height, has_alpha=has_alpha)
        iset.file_format = resolved_fmt

        if resolved_fmt == "WEBP":
            # OpenImageIO WebP only supports RGB/RGBA (1-channel BW fails)
            iset.color_mode = "RGBA" if has_alpha else "RGB"
            iset.quality = props.bake_webp_quality if props else 95
        elif resolved_fmt == "OPEN_EXR":
            iset.color_mode = "RGBA" if has_alpha else ("BW" if is_grayscale else "RGB")
            iset.color_depth = "16"
            iset.exr_codec = props.bake_exr_codec if props else "DWAA"
        elif resolved_fmt == "JPEG":
            iset.color_mode = "BW" if is_grayscale else "RGB"
            iset.quality = props.bake_webp_quality if props else 95
        else:  # PNG
            iset.color_mode = "RGBA" if has_alpha else ("BW" if is_grayscale else "RGB")
            use_16 = bool(is_normal_or_height and props and props.bake_normal_16bit)
            iset.color_depth = "16" if use_16 else "8"
            iset.compression = props.bake_png_compression if props else 90

        if has_alpha and hasattr(image, "alpha_mode"):
            image.alpha_mode = "STRAIGHT"

        if is_data:
            vs.view_transform = "Raw"
            vs.look = "None"
            vs.exposure = 0.0
            vs.gamma = 1.0
        elif not (props and props.bake_custom_colorspace):
            vs.view_transform = "Standard"
            vs.look = "None"
            vs.exposure = 0.0
            vs.gamma = 1.0

        filepath.parent.mkdir(parents=True, exist_ok=True)
        is_tiled = image.source == "TILED" or len(getattr(image, "tiles", ())) > 1
        if is_tiled:
            if "<UDIM>" not in filepath.name:
                udim_path = filepath.with_name(f"{filepath.stem}.<UDIM>{filepath.suffix}")
            else:
                udim_path = filepath
            tile_nums = sorted(t.number for t in getattr(image, "tiles", ())) or [1001]
            cspace_name = image.colorspace_settings.name
            if resolved_fmt in {"WEBP", "JPEG"}:
                # Extract tiles once in a lossless intermediate format so lossy codecs encode only once.
                raw_fmt = "OPEN_EXR" if bool(getattr(image, "is_float", False)) else "PNG"
                raw_ext = "exr" if raw_fmt == "OPEN_EXR" else "png"
                with tempfile.TemporaryDirectory(prefix="bp_udim_lossless_") as tmp_dir:
                    raw_udim = Path(tmp_dir) / f"tile.<UDIM>.{raw_ext}"
                    saved_iset = (iset.file_format, iset.color_mode, iset.color_depth, iset.compression, iset.exr_codec)
                    try:
                        iset.file_format = raw_fmt
                        if raw_fmt == "OPEN_EXR":
                            iset.color_mode = "RGBA" if has_alpha else "RGB"
                            iset.color_depth = "32"
                            iset.exr_codec = "ZIP"
                        else:
                            iset.color_mode = "RGBA" if has_alpha else "RGB"
                            iset.color_depth = "8"
                            iset.compression = 0
                        image.filepath_raw = str(raw_udim)
                        image.file_format = raw_fmt
                        image.save()
                    finally:
                        (
                            iset.file_format,
                            iset.color_mode,
                            iset.color_depth,
                            iset.compression,
                            iset.exr_codec,
                        ) = saved_iset
                    for tnum in tile_nums:
                        if allowed_tiles is not None and tnum not in allowed_tiles:
                            continue
                        raw_tile = Path(tmp_dir) / f"tile.{tnum}.{raw_ext}"
                        if not raw_tile.exists():
                            continue
                        out_tile = udim_path.with_name(_replace_udim_tile_number(udim_path.name, tnum))
                        tile_im = bpy.data.images.load(str(raw_tile), check_existing=False)
                        try:
                            tile_im.colorspace_settings.name = cspace_name
                            if has_alpha and hasattr(tile_im, "alpha_mode"):
                                tile_im.alpha_mode = "STRAIGHT"
                            tile_im.save_render(filepath=str(out_tile), scene=scene)
                        finally:
                            bpy.data.images.remove(tile_im, do_unlink=True)
                image.filepath_raw = str(udim_path)
                image.file_format = resolved_fmt
            else:
                image.filepath_raw = str(udim_path)
                image.file_format = resolved_fmt
                image.save()
                # Re-save each planned UDIM tile through save_render so BW / RGBA / compression / bit-depth / EXR settings apply
                for tnum in tile_nums:
                    tile_fp = udim_path.with_name(_replace_udim_tile_number(udim_path.name, tnum))
                    if not tile_fp.exists():
                        continue
                    if allowed_tiles is not None and tnum not in allowed_tiles:
                        try:
                            tile_fp.unlink()
                        except OSError:
                            pass
                        continue
                    tile_im = bpy.data.images.load(str(tile_fp), check_existing=False)
                    try:
                        tile_im.colorspace_settings.name = cspace_name
                        if has_alpha and hasattr(tile_im, "alpha_mode"):
                            tile_im.alpha_mode = "STRAIGHT"
                        tile_im.save_render(filepath=str(tile_fp), scene=scene)
                    finally:
                        bpy.data.images.remove(tile_im, do_unlink=True)
            saved_path = udim_path.with_name(_replace_udim_tile_number(udim_path.name, 1001))
        else:
            image.filepath_raw = str(filepath)
            image.file_format = resolved_fmt
            image.save_render(filepath=str(filepath), scene=scene)
            saved_path = filepath
    finally:
        if prev_alpha_mode is not None:
            try:
                image.alpha_mode = prev_alpha_mode
            except (ReferenceError, AttributeError, TypeError, ValueError):
                pass
        (
            iset.file_format,
            iset.color_mode,
            iset.color_depth,
            iset.compression,
            iset.quality,
            iset.exr_codec,
        ) = prev_iset
        vs.view_transform, vs.look, vs.exposure, vs.gamma = prev_vs

    return saved_path


def _save_udim_raw_internal(
    image: bpy.types.Image,
    filepath: Path,
    allowed_tiles: set[int] | None = None,
) -> Path:
    """Save UDIM tiles once in lossless raw format (OPEN_EXR/PNG) without save_render re-encoding."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    raw_fmt = "OPEN_EXR" if bool(getattr(image, "is_float", False)) else "PNG"
    raw_ext = "exr" if raw_fmt == "OPEN_EXR" else "png"
    stem = filepath.stem[:-len(".<UDIM>")] if filepath.stem.endswith(".<UDIM>") else filepath.stem
    udim_path = filepath.with_name(f"{stem}.<UDIM>.{raw_ext}")
    prev_fp = image.filepath_raw
    prev_fmt = image.file_format
    iset = bpy.context.scene.render.image_settings
    prev_exr = (iset.file_format, iset.color_depth, iset.exr_codec) if raw_fmt == "OPEN_EXR" else None
    try:
        if raw_fmt == "OPEN_EXR":
            iset.file_format = "OPEN_EXR"
            iset.color_depth = "32"
            iset.exr_codec = "ZIP"
        image.filepath_raw = str(udim_path)
        image.file_format = raw_fmt
        image.save()
    finally:
        if prev_exr is not None:
            iset.file_format, iset.color_depth, iset.exr_codec = prev_exr
        image.filepath_raw = prev_fp
        image.file_format = prev_fmt
    tile_nums = sorted(t.number for t in getattr(image, "tiles", ())) or [1001]
    if allowed_tiles is not None:
        for tnum in tile_nums:
            if tnum not in allowed_tiles:
                tile_fp = udim_path.with_name(udim_path.name.replace("<UDIM>", str(tnum)))
                if tile_fp.exists():
                    try:
                        tile_fp.unlink()
                    except OSError:
                        pass
    return udim_path.with_name(udim_path.name.replace("<UDIM>", "1001"))


def _resample_channel(arr_2d: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """Fast bilinear-like / nearest resize for channel packing when half-res grayscale is enabled."""
    src_h, src_w = arr_2d.shape
    if src_h == target_h and src_w == target_w:
        return arr_2d
    yi = np.clip(np.rint(np.linspace(0, src_h - 1, target_h)).astype(np.int32), 0, src_h - 1)
    xi = np.clip(np.rint(np.linspace(0, src_w - 1, target_w)).astype(np.int32), 0, src_w - 1)
    return arr_2d[np.ix_(yi, xi)]


def _group_output_uses_ao_or_bevel(
    ng: bpy.types.NodeTree,
    out_sock: bpy.types.NodeSocket,
    memo: dict[tuple[int, str], bool] | None = None,
    visiting: set[tuple[int, str]] | None = None,
) -> bool:
    """Return True if an active, unmuted path from `out_sock` reaches AMBIENT_OCCLUSION or BEVEL."""
    if ng is None:
        return False
    gout = _find_active_group_output(ng)
    if gout is None:
        return False
    g_in = _match_group_socket(gout.inputs, out_sock, _socket_index(out_sock.node.outputs, out_sock))
    if g_in is None:
        return False
    if memo is None:
        memo = {}
    if visiting is None:
        visiting = set()
    key = (ng.as_pointer(), getattr(g_in, "identifier", g_in.name))
    if key in memo:
        return memo[key]
    if key in visiting:
        return False
    visiting.add(key)

    res = False
    start_lk = _active_link(g_in)
    if start_lk is not None and start_lk.from_node is not None:
        start_node = start_lk.from_node
        if (
            start_node.type == "GROUP"
            and start_node.node_tree is not None
            and not getattr(start_node, "mute", False)
            and start_lk.from_socket is not None
            and _group_output_uses_ao_or_bevel(start_node.node_tree, start_lk.from_socket, memo, visiting)
        ):
            res = True
        stack: list[bpy.types.Node] = [] if res else [start_node]
        seen_nodes: set[int] = set()
        while stack:
            n = stack.pop()
            n_ptr = n.as_pointer()
            if n_ptr in seen_nodes:
                continue
            seen_nodes.add(n_ptr)
            if n.type in {"AMBIENT_OCCLUSION", "BEVEL"} and not getattr(n, "mute", False):
                res = True
                break
            for inp in n.inputs:
                lk = _active_link(inp)
                if lk is None or lk.from_node is None or lk.from_socket is None:
                    continue
                fn = lk.from_node
                if fn.type == "GROUP" and fn.node_tree is not None and not getattr(fn, "mute", False):
                    if _group_output_uses_ao_or_bevel(fn.node_tree, lk.from_socket, memo, visiting):
                        res = True
                        break
                if fn.as_pointer() not in seen_nodes:
                    stack.append(fn)
            if res:
                break

    visiting.discard(key)
    memo[key] = res
    return res


def _plan_active_bake_channels(plan: _ObjectBakePlan) -> set[str]:
    """Return the set of shader channel keys actually evaluated by `plan`."""
    channels = {entry[0] for entry in plan.emit_passes}
    channels.update(plan.orm_needed_keys)
    if plan.embed_alpha_in_color:
        channels.update({"Color", "Alpha"})
    if plan.need_emission:
        channels.update({"EmissionColor", "EmissionStrength"})
    return channels


def _active_inputs_for_node(
    node: bpy.types.Node,
    active_channels: set[str] | None,
) -> list[bpy.types.NodeSocket]:
    """Return the subset of `node.inputs` relevant to `active_channels` during AO pre-cache discovery."""
    if getattr(node, "mute", False):
        if node.type in {"BSDF_PRINCIPLED", "EMISSION", "BSDF_TRANSPARENT"}:
            return []
        if node.type == "MIX_SHADER":
            return [ilk.from_socket for ilk in node.internal_links if ilk.from_socket is not None] or list(node.inputs[1:2])
    if active_channels is None:
        return list(node.inputs)
    if node.type == "BSDF_PRINCIPLED":
        wanted: set[str] = set()
        if "Color" in active_channels:
            wanted.add("Base Color")
        if "Roughness" in active_channels:
            wanted.add("Roughness")
        if "Metallic" in active_channels:
            wanted.add("Metallic")
        if "Alpha" in active_channels:
            wanted.add("Alpha")
        if "EmissionColor" in active_channels or "EmissionStrength" in active_channels:
            wanted.update({"Emission Color", "Emission Strength"})
        if "Normal" in active_channels or "NDirectX" in active_channels or "Height" in active_channels:
            wanted.add("Normal")
        if "Height" in active_channels:
            wanted.add("Base Color")
        return [inp for inp in node.inputs if inp.name in wanted]
    if node.type == "EMISSION":
        wanted_em: set[str] = set()
        if "Color" in active_channels or "EmissionColor" in active_channels or "EmissionStrength" in active_channels:
            wanted_em.add("Color")
        if "EmissionStrength" in active_channels or "EmissionColor" in active_channels:
            wanted_em.add("Strength")
        return [inp for inp in node.inputs if inp.name in wanted_em]
    if node.type == "BSDF_TRANSPARENT":
        return [inp for inp in node.inputs if inp.name == "Color"] if "Color" in active_channels else []
    return list(node.inputs)


def _collect_reachable_ao_group_outputs(
    nt: bpy.types.NodeTree,
    mat_out: bpy.types.Node,
    ao_memo: dict[tuple[int, str], bool] | None = None,
    active_channels: set[str] | None = None,
) -> list[tuple[bpy.types.Node, bpy.types.NodeSocket, list[bpy.types.NodeSocket]]]:
    """Collect active Surface-reachable top-level Group scalar/color outputs using AO/Bevel in bottom-up order."""
    surf = mat_out.inputs.get("Surface")
    surf_lk = _active_link(surf)
    if surf_lk is None or surf_lk.from_node is None:
        return []
    if ao_memo is None:
        ao_memo = {}

    visited_nodes: set[int] = set()
    active_stack: set[int] = set()
    post_order_groups: list[bpy.types.Node] = []
    # Map (group_ptr, out_sock_identifier) -> list of reachable downstream inputs to swap
    used_outputs: dict[tuple[int, str], tuple[bpy.types.Node, bpy.types.NodeSocket, list[bpy.types.NodeSocket]]] = {}

    # Iterative explicit post-order traversal avoids Python recursion limit on 1000+ node chains.
    stack: list[tuple[bpy.types.Node, bool]] = [(surf_lk.from_node, False)]
    if active_channels is None or "Height" in active_channels:
        disp_lk = _active_link(mat_out.inputs.get("Displacement"))
        if disp_lk is not None and disp_lk.from_node is not None:
            stack.append((disp_lk.from_node, False))
    while stack:
        node, exiting = stack.pop()
        n_ptr = node.as_pointer()
        if exiting:
            active_stack.discard(n_ptr)
            if n_ptr not in visited_nodes:
                visited_nodes.add(n_ptr)
                if node.type == "GROUP" and node.node_tree is not None and not getattr(node, "mute", False):
                    post_order_groups.append(node)
            continue

        if n_ptr in visited_nodes or n_ptr in active_stack:
            continue
        active_stack.add(n_ptr)
        stack.append((node, True))

        children: list[bpy.types.Node] = []
        for inp in _active_inputs_for_node(node, active_channels):
            lk = _active_link(inp)
            if lk is None or lk.from_node is None or lk.from_socket is None:
                continue
            fn = lk.from_node
            fsock = lk.from_socket
            # Never EMIT-precache VECTOR/Normal outputs: Cycles EMIT clamps negative vector components to 0.
            if (
                fn.type == "GROUP"
                and fn.node_tree is not None
                and not getattr(fn, "mute", False)
                and fsock.type not in {"SHADER", "VECTOR"}
                and inp.type != "VECTOR"
                and _group_output_uses_ao_or_bevel(fn.node_tree, fsock, ao_memo)
            ):
                ok = (fn.as_pointer(), getattr(fsock, "identifier", fsock.name))
                entry = used_outputs.get(ok)
                if entry is None:
                    used_outputs[ok] = (fn, fsock, [inp])
                    if fn not in post_order_groups:
                        post_order_groups.append(fn)
                elif inp not in entry[2]:
                    entry[2].append(inp)
                # Precaching `fsock` replaces downstream consumers with a texture node, so inputs
                # solely feeding this group output do not need separate traversal.
                continue
            fn_ptr = fn.as_pointer()
            if fn_ptr not in visited_nodes and fn_ptr not in active_stack:
                children.append(fn)
        for ch in reversed(children):
            stack.append((ch, False))

    ordered: list[tuple[bpy.types.Node, bpy.types.NodeSocket, list[bpy.types.NodeSocket]]] = []
    seen_ok: set[tuple[int, str]] = set()
    for grp_node in post_order_groups:
        g_ptr = grp_node.as_pointer()
        for out_sock in grp_node.outputs:
            ok = (g_ptr, getattr(out_sock, "identifier", out_sock.name))
            if ok in used_outputs and ok not in seen_ok:
                seen_ok.add(ok)
                ordered.append(used_outputs[ok])
    return ordered


def _find_active_output(nt: bpy.types.NodeTree) -> bpy.types.Node | None:
    """Return the active Cycles Material Output node evaluated during baking."""
    if hasattr(nt, "get_output_node"):
        cy_out = nt.get_output_node("CYCLES")
        if cy_out is not None:
            return cy_out
    for target in ("CYCLES", "ALL"):
        for n in nt.nodes:
            if (
                n.type == "OUTPUT_MATERIAL"
                and getattr(n, "is_active_output", True)
                and getattr(n, "target", "ALL") == target
            ):
                return n
    return get_node_by_type(nt.nodes, "OUTPUT_MATERIAL")


def _sanitize_token(raw: str) -> str:
    return "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in (raw or "")).strip("_") or "Mat"


def _active_link(sock: bpy.types.NodeSocket | None) -> bpy.types.NodeLink | None:
    """Return the first unmuted, valid incoming link on a socket."""
    if sock is None or not sock.is_linked:
        return None
    for lk in sock.links:
        if not lk.is_muted and getattr(lk, "is_valid", True):
            return lk
    return None


def _baked_owner_matches(
    baked_mat: bpy.types.Material,
    obj: bpy.types.Object,
    slot_idx: int,
    allow_migrate: bool = True,
) -> bool:
    """Verify baked_mat ownership strictly by Object datablock reference, migrating legacy histories safely."""
    if baked_mat.get("bp_owner_slot", slot_idx) != slot_idx:
        return False
    if "bp_owner_obj_ref" in baked_mat:
        return baked_mat.get("bp_owner_obj_ref") == obj

    if obj.get(f"bp_baked_mat_slot_{slot_idx}") == baked_mat:
        if allow_migrate:
            baked_mat["bp_owner_obj_ref"] = obj
            baked_mat["bp_owner_obj"] = obj.name
        return True

    for other in bpy.data.objects:
        if other == obj:
            continue
        if other.get(f"bp_baked_mat_slot_{slot_idx}") == baked_mat:
            return False
        if slot_idx < len(other.material_slots) and other.material_slots[slot_idx].material == baked_mat:
            return False

    if slot_idx < len(obj.material_slots) and obj.material_slots[slot_idx].material == baked_mat:
        if allow_migrate:
            baked_mat["bp_owner_obj_ref"] = obj
            baked_mat["bp_owner_obj"] = obj.name
        return True

    return baked_mat.get("bp_owner_obj", obj.name) == obj.name


def _get_source_material(obj: bpy.types.Object, slot_idx: int | None = None) -> bpy.types.Material | None:
    """Resolve the underlying procedural material for obj's target material slot."""
    if not obj.material_slots:
        return obj.active_material
    s_idx = obj.active_material_index if slot_idx is None else slot_idx
    if s_idx < 0 or s_idx >= len(obj.material_slots):
        return obj.active_material
    mat = obj.material_slots[s_idx].material
    if mat is None:
        return None
    if mat.get("bp_is_baked"):
        proc_ref = mat.get("bp_proc_mat_ref")
        if isinstance(proc_ref, bpy.types.Material) and proc_ref.name in bpy.data.materials:
            return proc_ref
        if mat.get("bp_proc_material"):
            cand = bpy.data.materials.get(str(mat["bp_proc_material"]))
            if cand is not None:
                return cand
        slot_proc = obj.get(f"bp_proc_mat_slot_{s_idx}")
        if isinstance(slot_proc, bpy.types.Material) and slot_proc.name in bpy.data.materials:
            return slot_proc
    return mat


def _find_active_group_output(nt: bpy.types.NodeTree) -> bpy.types.Node | None:
    """Return the active GROUP_OUTPUT node inside a shader group tree."""
    for n in nt.nodes:
        if n.type == "GROUP_OUTPUT" and getattr(n, "is_active_output", True):
            return n
    return get_node_by_type(nt.nodes, "GROUP_OUTPUT")


def _find_connected_bsdf(
    nt: bpy.types.NodeTree,
    mat_out: bpy.types.Node | None = None,
) -> bpy.types.Node | None:
    """Walk upstream from the active Material Output Surface socket to locate its Principled BSDF."""
    out_node = mat_out or _find_active_output(nt)
    if out_node is not None:
        surf = out_node.inputs.get("Surface")
        surf_lk = _active_link(surf)
        if surf_lk is not None and surf_lk.from_node is not None:
            queue: deque[bpy.types.Node] = deque([surf_lk.from_node])
            visited: set[str] = set()
            while queue:
                node = queue.popleft()
                if node.name in visited:
                    continue
                visited.add(node.name)
                if node.type == "BSDF_PRINCIPLED":
                    return node
                for inp in node.inputs:
                    lk = _active_link(inp)
                    if lk is not None and lk.from_node is not None and lk.from_node.name not in visited:
                        queue.append(lk.from_node)
    return get_node_by_type(nt.nodes, "BSDF_PRINCIPLED")


class _BakeStateGuard:
    """Context manager guaranteeing complete restoration of scene, render, material, and workspace state."""

    def __init__(
        self,
        context: bpy.types.Context,
        objects: list[bpy.types.Object],
        props,
        restore_workspace_on_exit: bool = True,
        force_single_bake: bool = False,
    ) -> None:
        self.context = context
        self.objects = objects
        self.props = props
        self.restore_workspace_on_exit = restore_workspace_on_exit
        self.force_single_bake = force_single_bake
        self._workspace_restored = False
        self.saved_scene: dict = {}
        self.saved_active_obj_name: str = ""
        self.saved_selected_obj_names: list[str] = []
        self.saved_mode: str = "OBJECT"
        self.saved_active_nodes: list[tuple[bpy.types.NodeTree, str]] = []
        self._seen_active_node_trees: set[bpy.types.NodeTree] = set()
        self.saved_mat_links: list[tuple[bpy.types.Material, str, str, int, str, bool]] = []
        self.dirty_surface_mats: set[int] = set()
        self.temp_slot_swaps: list[tuple[bpy.types.Object, int, bpy.types.Material]] = []
        self.temp_nodes: list[tuple[bpy.types.NodeTree, bpy.types.Node]] = []
        self.temp_node_groups: list[bpy.types.NodeTree] = []
        self.temp_images: list[bpy.types.Image] = []
        self.temp_dirs: list[tempfile.TemporaryDirectory] = []
        self.udim_fp_restores: list[tuple[bpy.types.Image, str, str]] = []
        self.swapped_links: list[tuple[bpy.types.NodeTree, bpy.types.NodeSocket, bpy.types.NodeSocket, bool]] = []
        self.precache_temp_nodes: list[tuple[bpy.types.NodeTree, bpy.types.Node]] = []
        self.precache_temp_images: list[bpy.types.Image] = []
        self.missing_height_warning: bool = False

    def _record_active_node_tree(self, nt: bpy.types.NodeTree | None) -> None:
        if nt is None or nt in self._seen_active_node_trees:
            return
        self._seen_active_node_trees.add(nt)
        act_n = nt.nodes.active
        self.saved_active_nodes.append((nt, act_n.name if act_n is not None else ""))

    def __enter__(self) -> "_BakeStateGuard":
        scene = self.context.scene
        cycles = scene.cycles
        bake = scene.render.bake
        vs = scene.view_settings

        # Bug #64: Snapshot workspace selection, active object, mode, and per-material active nodes BEFORE edits
        cur_act = getattr(self.context, "active_object", None)
        self.saved_active_obj_name = cur_act.name if cur_act is not None else ""
        self.saved_selected_obj_names = [
            o.name for o in getattr(self.context, "selected_objects", []) if o is not None
        ]
        self.saved_mode = cur_act.mode if cur_act is not None else "OBJECT"
        if cur_act is not None and cur_act.mode != "OBJECT":
            try:
                bpy.ops.object.mode_set(mode="OBJECT")
            except RuntimeError:
                pass

        for obj in self.objects:
            for slot in obj.material_slots:
                if slot.material is not None:
                    self._record_active_node_tree(slot.material.node_tree)

        self.saved_scene = {
            "engine": scene.render.engine,
            "use_persistent_data": scene.render.use_persistent_data,
            "device": cycles.device,
            "samples": cycles.samples,
            "preview_samples": cycles.preview_samples,
            "use_adaptive_sampling": cycles.use_adaptive_sampling,
            "use_denoising": cycles.use_denoising,
            "max_bounces": cycles.max_bounces,
            "diffuse_bounces": cycles.diffuse_bounces,
            "glossy_bounces": cycles.glossy_bounces,
            "transmission_bounces": cycles.transmission_bounces,
            "volume_bounces": cycles.volume_bounces,
            "transparent_max_bounces": cycles.transparent_max_bounces,
            "target": bake.target,
            "margin": bake.margin,
            "use_clear": bake.use_clear,
            "use_selected_to_active": bake.use_selected_to_active,
            "use_cage": bake.use_cage,
            "cage_object": bake.cage_object,
            "cage_extrusion": bake.cage_extrusion,
            "max_ray_distance": bake.max_ray_distance,
            "normal_space": bake.normal_space,
            "normal_r": bake.normal_r,
            "normal_g": bake.normal_g,
            "normal_b": bake.normal_b,
            "view_transform": vs.view_transform,
            "look": vs.look,
            "exposure": vs.exposure,
            "gamma": vs.gamma,
        }

        # Bug #36 & #55: Temporarily swap BP-generated baked materials back to their bound source procedural material
        for obj in self.objects:
            for slot_idx, slot in enumerate(obj.material_slots):
                mat = slot.material
                if mat is None or not mat.get("bp_is_baked"):
                    continue
                proc_mat = None
                if _baked_owner_matches(mat, obj, slot_idx):
                    cand = mat.get("bp_proc_mat_ref")
                    if isinstance(cand, bpy.types.Material) and cand.name in bpy.data.materials:
                        proc_mat = cand
                    elif mat.get("bp_proc_material"):
                        proc_mat = bpy.data.materials.get(str(mat["bp_proc_material"]))
                if not (isinstance(proc_mat, bpy.types.Material) and proc_mat.name in bpy.data.materials):
                    proc_mat = obj.get(f"bp_proc_mat_slot_{slot_idx}")
                if (
                    isinstance(proc_mat, bpy.types.Material)
                    and proc_mat.name in bpy.data.materials
                    and not proc_mat.get("bp_is_baked")
                ):
                    self._record_active_node_tree(proc_mat.node_tree)
                    self.temp_slot_swaps.append((obj, slot_idx, mat))
                    slot.material = proc_mat

        # Snapshot original active Surface links for all involved materials (preserving identifier + index)
        seen_mats: set[bpy.types.Material] = set()
        for obj in self.objects:
            for slot in obj.material_slots:
                mat = slot.material
                if mat is None or mat.node_tree is None or mat in seen_mats:
                    continue
                seen_mats.add(mat)
                self._record_active_node_tree(mat.node_tree)
                mat_out = _find_active_output(mat.node_tree)
                orig_node_name = ""
                orig_sock_id = ""
                orig_sock_idx = -1
                orig_sock_name = ""
                orig_is_muted = False
                if mat_out is not None and mat_out.inputs["Surface"].is_linked:
                    lk = mat_out.inputs["Surface"].links[0]
                    orig_is_muted = bool(lk.is_muted)
                    if lk.from_node is not None and lk.from_socket is not None:
                        orig_node_name = lk.from_node.name
                        orig_sock_id = getattr(lk.from_socket, "identifier", "")
                        orig_sock_name = lk.from_socket.name
                        for idx, o in enumerate(lk.from_node.outputs):
                            if o == lk.from_socket:
                                orig_sock_idx = idx
                                break
                self.saved_mat_links.append(
                    (mat, orig_node_name, orig_sock_id, orig_sock_idx, orig_sock_name, orig_is_muted)
                )

        # Apply fast Cycles bake setup
        scene.render.engine = "CYCLES"
        if self.props and self.props.bake_use_gpu:
            ensure_cycles_gpu(self.context)
        else:
            cycles.device = "CPU"

        if self.props and self.props.bake_zero_bounces:
            scene.render.use_persistent_data = True
            cycles.max_bounces = 0
            cycles.diffuse_bounces = 0
            cycles.glossy_bounces = 0
            cycles.transmission_bounces = 0
            cycles.volume_bounces = 0
            cycles.transparent_max_bounces = 0
        cycles.use_adaptive_sampling = False
        cycles.use_denoising = False

        # Bug #46: Always bake to IMAGE_TEXTURES regardless of prior scene bake.target (e.g. VERTEX_COLORS)
        bake.target = "IMAGE_TEXTURES"
        bake.margin = self.props.bake_margin if self.props else 16
        if self.force_single_bake:
            bake.use_clear = True
            bake.use_selected_to_active = False
        else:
            bake.use_clear = False if (self.props and self.props.bake_in_image) else True
            bake.use_selected_to_active = bool(self.props and self.props.bake_make_selected_to_active)
            if bake.use_selected_to_active and self.props:
                bake.use_cage = self.props.bake_use_cage
                bake.cage_object = self.props.bake_cage_object
                bake.cage_extrusion = self.props.bake_make_selected_to_active_extrusion
                bake.max_ray_distance = self.props.bake_ray_distance
        return self

    def restore_active_nodes(self) -> None:
        """Restore each touched material node tree's originally active node."""
        for nt, active_name in self.saved_active_nodes:
            try:
                if nt is None:
                    continue
                nt.nodes.active = nt.nodes.get(active_name) if active_name else None
            except (ReferenceError, RuntimeError):
                pass

    def restore_workspace_state(self) -> None:
        """Restore original object selection, active object, interaction mode, and active nodes."""
        if self._workspace_restored:
            return
        self._workspace_restored = True
        self.restore_active_nodes()

        vl = getattr(self.context, "view_layer", None)
        vl_objs = vl.objects if vl is not None else None
        if vl_objs is None:
            return

        act_now = getattr(self.context, "active_object", None)
        if act_now is not None and act_now.mode != "OBJECT":
            try:
                bpy.ops.object.mode_set(mode="OBJECT")
            except RuntimeError:
                pass

        for o in list(getattr(self.context, "selected_objects", [])):
            try:
                o.select_set(False)
            except (ReferenceError, RuntimeError):
                pass

        for oname in self.saved_selected_obj_names:
            o = bpy.data.objects.get(oname)
            if o is not None and o.name in vl_objs:
                try:
                    o.select_set(True)
                except (ReferenceError, RuntimeError):
                    pass

        if self.saved_active_obj_name:
            ao = bpy.data.objects.get(self.saved_active_obj_name)
            if ao is not None and ao.name in vl_objs:
                vl_objs.active = ao

        if self.saved_mode and self.saved_mode != "OBJECT":
            cur_ao = vl_objs.active
            if cur_ao is not None and cur_ao.mode != self.saved_mode:
                try:
                    bpy.ops.object.mode_set(mode=self.saved_mode)
                except RuntimeError:
                    pass

    def restore_swapped_links(self) -> None:
        """Restore AO/Bevel pre-cache swapped links & discard per-object cache temp data."""
        cleared_socks: set[bpy.types.NodeSocket] = set()
        for nt, orig_from, to_sock, was_muted in self.swapped_links:
            try:
                if to_sock not in cleared_socks:
                    cleared_socks.add(to_sock)
                    for lk in list(to_sock.links):
                        nt.links.remove(lk)
                new_lk = nt.links.new(orig_from, to_sock)
                if was_muted:
                    new_lk.is_muted = True
            except (ReferenceError, RuntimeError):
                pass
        self.swapped_links.clear()

        for nt, node in self.precache_temp_nodes:
            try:
                nt.nodes.remove(node)
            except (ReferenceError, RuntimeError):
                pass
        self.precache_temp_nodes.clear()

        for img in self.precache_temp_images:
            try:
                if img.get("bp_temp_bake_image"):
                    bpy.data.images.remove(img, do_unlink=True)
            except (ReferenceError, RuntimeError):
                pass
        self.precache_temp_images.clear()

    def release_temp_image(self, img: bpy.types.Image | None) -> None:
        """Immediately remove an owned temporary bake image once it is no longer needed."""
        if img is None:
            return
        kept: list[bpy.types.Image] = []
        for im in self.temp_images:
            try:
                if im != img:
                    kept.append(im)
            except ReferenceError:
                pass
        self.temp_images = kept
        try:
            if img.get("bp_temp_bake_image"):
                bpy.data.images.remove(img, do_unlink=True)
        except (ReferenceError, RuntimeError):
            pass

    def restore_material_surfaces(self, only_dirty: bool = False) -> None:
        dirty = self.dirty_surface_mats if only_dirty else None
        for mat, orig_node_name, orig_sock_id, orig_sock_idx, orig_sock_name, orig_is_muted in self.saved_mat_links:
            if mat is None or mat.node_tree is None:
                continue
            if dirty is not None and mat.as_pointer() not in dirty:
                continue
            mat_out = _find_active_output(mat.node_tree)
            if mat_out is None:
                continue
            for lk in list(mat_out.inputs["Surface"].links):
                mat.node_tree.links.remove(lk)
            if orig_node_name:
                src_node = mat.node_tree.nodes.get(orig_node_name)
                src_sock = None
                if src_node is not None:
                    if orig_sock_id:
                        src_sock = next((o for o in src_node.outputs if o.identifier == orig_sock_id), None)
                    if src_sock is None and 0 <= orig_sock_idx < len(src_node.outputs):
                        src_sock = src_node.outputs[orig_sock_idx]
                    if src_sock is None:
                        src_sock = src_node.outputs.get(orig_sock_name)
                if src_sock is not None:
                    new_lk = mat.node_tree.links.new(src_sock, mat_out.inputs["Surface"])
                    if orig_is_muted:
                        new_lk.is_muted = True
        self.dirty_surface_mats.clear()

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        # 1. Restore swapped AO/Bevel pre-cache links
        self.restore_swapped_links()

        # 2. Restore original Material Output links
        self.restore_material_surfaces()

        # 3. Clean temporary nodes, cloned group trees & owned temporary images only
        for nt, node in self.temp_nodes:
            try:
                nt.nodes.remove(node)
            except (ReferenceError, RuntimeError):
                pass
        for ng in reversed(self.temp_node_groups):
            try:
                if ng.name in bpy.data.node_groups and count_real_node_group_users(ng) == 0:
                    ng.use_fake_user = False
                    bpy.data.node_groups.remove(ng, do_unlink=True)
            except (ReferenceError, RuntimeError):
                pass
        for img in self.temp_images:
            try:
                if img.get("bp_temp_bake_image"):
                    bpy.data.images.remove(img, do_unlink=True)
            except (ReferenceError, RuntimeError):
                pass
        for im, prev_fp, snap_fp in self.udim_fp_restores:
            try:
                if im.filepath_raw == snap_fp:
                    im.filepath_raw = prev_fp
            except (ReferenceError, RuntimeError):
                pass
        for td in self.temp_dirs:
            try:
                td.cleanup()
            except OSError:
                pass

        # 4. Restore any temporarily un-swapped baked material slots & per-tree active nodes
        for obj, slot_idx, prev_baked_mat in self.temp_slot_swaps:
            try:
                if slot_idx < len(obj.material_slots):
                    obj.material_slots[slot_idx].material = prev_baked_mat
            except (ReferenceError, RuntimeError):
                pass
        self.restore_active_nodes()

        # 5. Restore scene render & color settings
        scene = self.context.scene
        cycles = scene.cycles
        bake = scene.render.bake
        vs = scene.view_settings
        s = self.saved_scene
        scene.render.engine = s["engine"]
        scene.render.use_persistent_data = s["use_persistent_data"]
        cycles.device = s["device"]
        cycles.samples = s["samples"]
        cycles.preview_samples = s["preview_samples"]
        cycles.use_adaptive_sampling = s["use_adaptive_sampling"]
        cycles.use_denoising = s["use_denoising"]
        cycles.max_bounces = s["max_bounces"]
        cycles.diffuse_bounces = s["diffuse_bounces"]
        cycles.glossy_bounces = s["glossy_bounces"]
        cycles.transmission_bounces = s["transmission_bounces"]
        cycles.volume_bounces = s["volume_bounces"]
        cycles.transparent_max_bounces = s["transparent_max_bounces"]
        bake.target = s["target"]
        bake.margin = s["margin"]
        bake.use_clear = s["use_clear"]
        bake.use_selected_to_active = s["use_selected_to_active"]
        bake.use_cage = s["use_cage"]
        bake.cage_object = s["cage_object"]
        bake.cage_extrusion = s["cage_extrusion"]
        bake.max_ray_distance = s["max_ray_distance"]
        bake.normal_space = s["normal_space"]
        bake.normal_r = s["normal_r"]
        bake.normal_g = s["normal_g"]
        bake.normal_b = s["normal_b"]
        vs.view_transform = s["view_transform"]
        vs.look = s["look"]
        vs.exposure = s["exposure"]
        vs.gamma = s["gamma"]

        if self.restore_workspace_on_exit or exc_type is not None:
            self.restore_workspace_state()

        if self.props is not None:
            self.props.is_baking = False
            self.props.bake_loading = False


_BSDF_CHANNEL_MAP = {
    "Color": ("Base Color", "RGBA", (0.8, 0.8, 0.8, 1.0)),
    "Roughness": ("Roughness", "VALUE", 0.5),
    "Metallic": ("Metallic", "VALUE", 0.0),
    "Alpha": ("Alpha", "VALUE", 1.0),
    "EmissionColor": ("Emission Color", "RGBA", (0.0, 0.0, 0.0, 1.0)),
    "EmissionStrength": ("Emission Strength", "VALUE", 0.0),
    "EmissionRadiance": ("Emission Color", "VECTOR", (0.0, 0.0, 0.0)),
    "Height": ("Height", "VALUE", 0.0),
}


@dataclass(frozen=True)
class _GroupFrame:
    """Stack frame tracking a cloned temporary NodeGroup while flattening nested shader groups."""

    outer_nt: bpy.types.NodeTree
    orig_group: bpy.types.Node
    proxy_group: bpy.types.Node
    sub_nt: bpy.types.NodeTree


def _match_group_socket(
    target_sockets,
    ref_sock: bpy.types.NodeSocket,
    fallback_idx: int,
) -> bpy.types.NodeSocket | None:
    ident = getattr(ref_sock, "identifier", "")
    if ident:
        by_id = next((s for s in target_sockets if getattr(s, "identifier", "") == ident), None)
        if by_id is not None:
            return by_id
    if 0 <= fallback_idx < len(target_sockets):
        cand = target_sockets[fallback_idx]
        if cand.name == ref_sock.name:
            return cand
    by_name = target_sockets.get(ref_sock.name) if hasattr(target_sockets, "get") else None
    if by_name is not None:
        return by_name
    if 0 <= fallback_idx < len(target_sockets):
        return target_sockets[fallback_idx]
    return None


def _socket_index(sock_coll, target_sock: bpy.types.NodeSocket) -> int:
    for idx, s in enumerate(sock_coll):
        if s == target_sock:
            return idx
    return 0


def _socket_by_identifier(
    sock_coll,
    ident: str,
    fallback_name: str = "",
) -> bpy.types.NodeSocket | None:
    if ident:
        found = next((s for s in sock_coll if getattr(s, "identifier", "") == ident), None)
        if found is not None:
            return found
    if fallback_name and hasattr(sock_coll, "get"):
        return sock_coll.get(fallback_name)
    return None


def _follow_reroutes(sock: bpy.types.NodeSocket | None) -> bpy.types.NodeSocket | None:
    lk = _active_link(sock)
    if lk is None:
        return None
    visited: set[int] = set()
    cur = lk.from_socket
    while cur is not None and cur.node is not None:
        if cur.node.type == "REROUTE":
            ptr = cur.as_pointer()
            if ptr in visited:
                raise RuntimeError("Cyclic Reroute detected in shader tree.")
            visited.add(ptr)
            rin = cur.node.inputs[0]
            rlk = _active_link(rin)
            cur = rlk.from_socket if rlk is not None else None
            continue
        if cur.node.type in {"GROUP", "MIX_SHADER"} and getattr(cur.node, "mute", False):
            ptr = cur.as_pointer()
            if ptr in visited:
                raise RuntimeError(f"Cyclic muted {cur.node.type} detected in shader tree.")
            visited.add(ptr)
            in_sock = next(
                (ilk.from_socket for ilk in cur.node.internal_links if ilk.to_socket == cur),
                None,
            )
            if in_sock is None and cur.node.type == "MIX_SHADER" and len(cur.node.inputs) > 1:
                in_sock = cur.node.inputs[1]
            if in_sock is None:
                return None
            glk = _active_link(in_sock)
            cur = glk.from_socket if glk is not None else None
            continue
        break
    return cur


def _is_pure_transparent_branch(
    shader_in_sock: bpy.types.NodeSocket | None,
    depth: int = 0,
    group_stack: tuple[bpy.types.Node, ...] = (),
    memo: dict[tuple[int, tuple[int, ...]], bool] | None = None,
    visiting: set[tuple[int, tuple[int, ...]]] | None = None,
) -> bool:
    """Return True when a shader branch evaluates strictly to Transparent BSDF (DAG memoized)."""
    if shader_in_sock is None or depth > 64:
        return False
    from_sock = _follow_reroutes(shader_in_sock)
    if from_sock is None or from_sock.node is None:
        return False
    if memo is None:
        memo = {}
    if visiting is None:
        visiting = set()
    state_key = (from_sock.as_pointer(), tuple(g.as_pointer() for g in group_stack))
    if state_key in memo:
        return memo[state_key]
    if state_key in visiting:
        return False

    visiting.add(state_key)
    res = False
    node = from_sock.node
    if getattr(node, "mute", False) and node.type in {"BSDF_PRINCIPLED", "EMISSION", "BSDF_TRANSPARENT"}:
        res = False
    elif node.type == "BSDF_TRANSPARENT":
        res = True
    elif node.type == "MIX_SHADER":
        fac_in = node.inputs[0]
        fv = resolve_constant_scalar(fac_in, group_stack)
        if fv is not None:
            if fv <= 1e-6:
                res = _is_pure_transparent_branch(node.inputs[1], depth + 1, group_stack, memo, visiting)
            elif fv >= 1.0 - 1e-6:
                res = _is_pure_transparent_branch(node.inputs[2], depth + 1, group_stack, memo, visiting)
            else:
                res = (
                    _is_pure_transparent_branch(node.inputs[1], depth + 1, group_stack, memo, visiting)
                    and _is_pure_transparent_branch(node.inputs[2], depth + 1, group_stack, memo, visiting)
                )
        else:
            res = (
                _is_pure_transparent_branch(node.inputs[1], depth + 1, group_stack, memo, visiting)
                and _is_pure_transparent_branch(node.inputs[2], depth + 1, group_stack, memo, visiting)
            )
    elif node.type == "GROUP" and node.node_tree is not None:
        gout = _find_active_group_output(node.node_tree)
        if gout is not None:
            g_in = _match_group_socket(gout.inputs, from_sock, _socket_index(node.outputs, from_sock))
            res = _is_pure_transparent_branch(g_in, depth + 1, group_stack + (node,), memo, visiting)
    elif node.type == "GROUP_INPUT" and group_stack:
        outer_group = group_stack[-1]
        outer_in = _match_group_socket(outer_group.inputs, from_sock, _socket_index(node.outputs, from_sock))
        res = _is_pure_transparent_branch(outer_in, depth + 1, group_stack[:-1], memo, visiting)

    visiting.discard(state_key)
    memo[state_key] = res
    return res


def _validate_shader_for_bake(nt: bpy.types.NodeTree) -> None:
    """Validate that active CYCLES Material Output feeds a supported shader graph before writing maps."""
    mat_out = _find_active_output(nt)
    if mat_out is None:
        return
    surf = mat_out.inputs.get("Surface")
    if _follow_reroutes(surf) is None:
        return

    visiting: set[tuple[int, tuple[int, ...]]] = set()
    validated: set[tuple[int, tuple[int, ...]]] = set()

    def _check(
        sh_in: bpy.types.NodeSocket | None,
        group_stack: tuple[bpy.types.Node, ...] = (),
        depth: int = 0,
    ) -> None:
        if depth > 64:
            raise RuntimeError("Shader Group/Mix recursion depth exceeded.")
        if sh_in is None:
            raise RuntimeError("Unlinked shader branch encountered in Mix Shader.")
        from_sock = _follow_reroutes(sh_in)
        if from_sock is None:
            raise RuntimeError("Unlinked shader branch encountered in Mix Shader.")
        node = from_sock.node
        g_ptrs = tuple(g.as_pointer() for g in group_stack)
        state_key = (from_sock.as_pointer(), g_ptrs)
        if state_key in visiting:
            raise RuntimeError("Cycle detected across Mix Shader / Group nodes.")
        if state_key in validated:
            return

        if node.type in {"BSDF_PRINCIPLED", "EMISSION", "BSDF_TRANSPARENT"}:
            return
        if node.type == "MIX_SHADER":
            visiting.add(state_key)
            try:
                fac_in = node.inputs[0]
                fv = resolve_constant_scalar(fac_in, group_stack)
                if fv is not None:
                    if fv <= 1e-6:
                        _check(node.inputs[1], group_stack, depth + 1)
                        validated.add(state_key)
                        return
                    if fv >= 1.0 - 1e-6:
                        _check(node.inputs[2], group_stack, depth + 1)
                        validated.add(state_key)
                        return
                _check(node.inputs[1], group_stack, depth + 1)
                _check(node.inputs[2], group_stack, depth + 1)
            finally:
                visiting.discard(state_key)
            validated.add(state_key)
            return
        if node.type == "GROUP":
            if node.node_tree is None:
                raise RuntimeError(f"Empty Shader Group '{node.name}' cannot be baked.")
            gout = _find_active_group_output(node.node_tree)
            if gout is None:
                raise RuntimeError(f"Shader Group '{node.name}' has no Group Output node.")
            g_in = _match_group_socket(gout.inputs, from_sock, _socket_index(node.outputs, from_sock))
            if g_in is None:
                raise RuntimeError(f"Unmatched output socket on Shader Group '{node.name}'.")
            visiting.add(state_key)
            try:
                _check(g_in, group_stack + (node,), depth + 1)
            finally:
                visiting.discard(state_key)
            validated.add(state_key)
            return
        if node.type == "GROUP_INPUT" and group_stack:
            outer_group = group_stack[-1]
            outer_in = _match_group_socket(outer_group.inputs, from_sock, _socket_index(node.outputs, from_sock))
            if outer_in is None:
                raise RuntimeError(f"Unmatched Group Input socket '{from_sock.name}' in '{outer_group.name}'.")
            visiting.add(state_key)
            try:
                _check(outer_in, group_stack[:-1], depth + 1)
            finally:
                visiting.discard(state_key)
            validated.add(state_key)
            return
        raise RuntimeError(f"Unsupported shader node '{node.name}' ({node.type}) for PBR channel baking.")

    _check(surf)


def _make_temp_const(nt: bpy.types.NodeTree, guard: _BakeStateGuard, kind: str, value) -> bpy.types.NodeSocket:
    if kind == "VECTOR":
        node = nt.nodes.new("ShaderNodeCombineXYZ")
        node.name = "#bp_temp_vec"
        node.inputs[0].default_value = float(value[0])
        node.inputs[1].default_value = float(value[1])
        node.inputs[2].default_value = float(value[2])
        guard.temp_nodes.append((nt, node))
        return node.outputs["Vector"]
    node = nt.nodes.new("ShaderNodeValue" if kind == "VALUE" else "ShaderNodeRGB")
    node.name = "#bp_temp_val"
    node.outputs[0].default_value = float(value) if kind == "VALUE" else value
    guard.temp_nodes.append((nt, node))
    return node.outputs[0]


def _resolve_height_socket(
    nt: bpy.types.NodeTree,
    bsdf_node: bpy.types.Node,
    guard: _BakeStateGuard,
) -> bpy.types.NodeSocket:
    """Trace Height signal from Base Color node, Normal Bump/Height Stack, or Displacement output."""
    source = _find_height_socket(nt, bsdf_node, guard)
    if source is not None:
        if getattr(guard, "height_output", None) is not None:
            guard.height_source_found = True
        return source
    guard.missing_height_warning = True
    return _make_temp_const(nt, guard, "VALUE", 0.0)


def _find_height_socket(nt, bsdf_node, guard):
    bc_src = _follow_reroutes(bsdf_node.inputs.get("Base Color"))
    if bc_src is not None:
        for hname in ("Height", "Height map", "Height Map"):
            if hname in bc_src.node.outputs:
                return bc_src.node.outputs[hname]

    # Walk BSDF.Normal upstream across Bump / Height Stack / Group nodes
    cur_sock = _follow_reroutes(bsdf_node.inputs.get("Normal"))
    seen_norm: set[str] = set()
    while cur_sock is not None:
        cnode = cur_sock.node
        if cnode.name in seen_norm:
            break
        seen_norm.add(cnode.name)
        if cnode.type == "BUMP":
            h_in = cnode.inputs.get("Height")
            h_src = _follow_reroutes(h_in)
            if h_src is not None:
                return h_src
            cur_sock = _follow_reroutes(cnode.inputs.get("Normal"))
            continue
        if cnode.type == "GROUP":
            for hname in ("Height", "Height map", "Height Map"):
                if hname in cnode.outputs:
                    return cnode.outputs[hname]
            if cnode.node_tree is not None and cnode.node_tree.get("bp_is_height_stack"):
                acc_sock: bpy.types.NodeSocket | None = None
                idx = 1
                while f"Height {idx}" in cnode.inputs:
                    hs = _follow_reroutes(cnode.inputs[f"Height {idx}"])
                    if hs is not None:
                        if acc_sock is None:
                            acc_sock = hs
                        else:
                            add_n = nt.nodes.new("ShaderNodeMath")
                            add_n.name = "#bp_temp_hsum"
                            add_n.operation = "ADD"
                            guard.temp_nodes.append((nt, add_n))
                            nt.links.new(acc_sock, add_n.inputs[0])
                            nt.links.new(hs, add_n.inputs[1])
                            acc_sock = add_n.outputs["Value"]
                    idx += 1
                if acc_sock is not None:
                    return acc_sock
        break

    # The viewer may be resolving a different engine-specific output than the baker.
    mat_out = getattr(guard, "height_output", None)
    if mat_out is None or mat_out.id_data != nt:
        mat_out = _find_active_output(nt)
    return _resolve_displacement_height_socket(nt, mat_out, guard)


def _resolve_displacement_height_socket(nt, material_output, guard):
    source = _follow_reroutes(material_output.inputs.get("Displacement")) if material_output else None
    if source is None or source.node.type != "DISPLACEMENT":
        return source
    height = source.node.inputs.get("Height")
    linked_height = _follow_reroutes(height)
    if linked_height is not None:
        return linked_height
    return _make_temp_const(nt, guard, "VALUE", height.default_value) if height is not None else None


def _clone_group_for_bake(
    nt: bpy.types.NodeTree,
    orig_node: bpy.types.Node,
    guard: _BakeStateGuard,
) -> tuple[bpy.types.NodeTree, bpy.types.Node, bpy.types.Node]:
    """Create a disposable NodeGroup copy + proxy node inheriting all non-shader/shader outer inputs."""
    sub_nt = orig_node.node_tree.copy()
    sub_nt.use_fake_user = False
    guard.temp_node_groups.append(sub_nt)

    gout = _find_active_group_output(sub_nt)
    if gout is None:
        raise RuntimeError(f"Shader Group '{orig_node.name}' has no Group Output node.")

    proxy_grp = nt.nodes.new("ShaderNodeGroup")
    proxy_grp.name = "#bp_temp_grp"
    proxy_grp.node_tree = sub_nt
    proxy_grp.location = (orig_node.location.x, orig_node.location.y - 250)
    guard.temp_nodes.append((nt, proxy_grp))

    for idx, orig_in in enumerate(orig_node.inputs):
        if idx >= len(proxy_grp.inputs):
            break
        p_in = proxy_grp.inputs[idx]
        lk = _active_link(orig_in)
        if lk is not None:
            nt.links.new(lk.from_socket, p_in)
        elif hasattr(orig_in, "default_value") and hasattr(p_in, "default_value"):
            try:
                p_in.default_value = orig_in.default_value
            except (TypeError, ValueError):
                pass
    return sub_nt, proxy_grp, gout


def _extract_channel_socket(
    nt: bpy.types.NodeTree,
    shader_in_sock: bpy.types.NodeSocket,
    channel_key: str,
    guard: _BakeStateGuard,
    depth: int = 0,
    group_stack: tuple[_GroupFrame, ...] = (),
    memo: dict[tuple, bpy.types.NodeSocket] | None = None,
    group_clones: dict[tuple, tuple[bpy.types.NodeTree, bpy.types.Node, bpy.types.Node]] | None = None,
    trans_memo: dict[tuple[int, tuple[int, ...]], bool] | None = None,
) -> bpy.types.NodeSocket:
    if depth > 64:
        raise RuntimeError("Shader Mix / Group recursion depth exceeded.")
    if memo is None:
        memo = {}
    if group_clones is None:
        group_clones = {}
    if trans_memo is None:
        trans_memo = {}

    # Bug #149: Linearly mix emitted radiance (Color * Strength) before decomposing back into
    # normalized EmissionColor and peak-channel EmissionStrength so Mix Shaders don't square Fac.
    if depth == 0 and not group_stack and channel_key in {"EmissionColor", "EmissionStrength"}:
        rad_sock = _extract_channel_socket(
            nt,
            shader_in_sock,
            "EmissionRadiance",
            guard,
            depth=0,
            group_stack=(),
            memo=memo,
            group_clones=group_clones,
            trans_memo=trans_memo,
        )
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        sep.name = "#bp_temp_rad_sep"
        guard.temp_nodes.append((nt, sep))
        nt.links.new(rad_sock, sep.inputs["Vector"])

        max_rg = nt.nodes.new("ShaderNodeMath")
        max_rg.name = "#bp_temp_rad_mrg"
        max_rg.operation = "MAXIMUM"
        guard.temp_nodes.append((nt, max_rg))
        nt.links.new(sep.outputs["X"], max_rg.inputs[0])
        nt.links.new(sep.outputs["Y"], max_rg.inputs[1])

        max_z0 = nt.nodes.new("ShaderNodeMath")
        max_z0.name = "#bp_temp_rad_mz0"
        max_z0.operation = "MAXIMUM"
        max_z0.inputs[1].default_value = 0.0
        guard.temp_nodes.append((nt, max_z0))
        nt.links.new(sep.outputs["Z"], max_z0.inputs[0])

        max_all = nt.nodes.new("ShaderNodeMath")
        max_all.name = "#bp_temp_rad_s"
        max_all.operation = "MAXIMUM"
        guard.temp_nodes.append((nt, max_all))
        nt.links.new(max_rg.outputs["Value"], max_all.inputs[0])
        nt.links.new(max_z0.outputs["Value"], max_all.inputs[1])
        s_sock = max_all.outputs["Value"]

        if channel_key == "EmissionStrength":
            return s_sock

        gt = nt.nodes.new("ShaderNodeMath")
        gt.name = "#bp_temp_rad_gt"
        gt.operation = "GREATER_THAN"
        gt.inputs[1].default_value = 1e-7
        guard.temp_nodes.append((nt, gt))
        nt.links.new(s_sock, gt.inputs[0])

        denom = nt.nodes.new("ShaderNodeMath")
        denom.name = "#bp_temp_rad_den"
        denom.operation = "MAXIMUM"
        denom.inputs[1].default_value = 1e-8
        guard.temp_nodes.append((nt, denom))
        nt.links.new(s_sock, denom.inputs[0])

        inv_s = nt.nodes.new("ShaderNodeMath")
        inv_s.name = "#bp_temp_rad_inv"
        inv_s.operation = "DIVIDE"
        guard.temp_nodes.append((nt, inv_s))
        nt.links.new(gt.outputs["Value"], inv_s.inputs[0])
        nt.links.new(denom.outputs["Value"], inv_s.inputs[1])

        scaled = nt.nodes.new("ShaderNodeVectorMath")
        scaled.name = "#bp_temp_rad_col"
        scaled.operation = "SCALE"
        guard.temp_nodes.append((nt, scaled))
        nt.links.new(rad_sock, scaled.inputs[0])
        nt.links.new(inv_s.outputs["Value"], scaled.inputs["Scale"])

        col_sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        col_sep.name = "#bp_temp_rad_csep"
        guard.temp_nodes.append((nt, col_sep))
        nt.links.new(scaled.outputs["Vector"], col_sep.inputs["Vector"])

        col_comb = nt.nodes.new("ShaderNodeCombineColor")
        col_comb.name = "#bp_temp_rad_ccomb"
        col_comb.mode = "RGB"
        guard.temp_nodes.append((nt, col_comb))
        nt.links.new(col_sep.outputs["X"], col_comb.inputs["Red"])
        nt.links.new(col_sep.outputs["Y"], col_comb.inputs["Green"])
        nt.links.new(col_sep.outputs["Z"], col_comb.inputs["Blue"])
        return col_comb.outputs["Color"]

    sock_name, kind, fallback_val = _BSDF_CHANNEL_MAP[channel_key]
    from_sock = _follow_reroutes(shader_in_sock)
    if from_sock is None:
        if channel_key == "Height" and getattr(guard, "height_output", None) is not None:
            return _make_temp_const(nt, guard, kind, fallback_val)
        raise RuntimeError("Unlinked shader input in active Surface graph.")
    node = from_sock.node
    stack_key = tuple(f.orig_group.as_pointer() for f in group_stack)
    memo_key = (nt.as_pointer(), node.name, getattr(from_sock, "identifier", from_sock.name), channel_key, stack_key)
    cached_sock = memo.get(memo_key)
    if cached_sock is not None:
        return cached_sock

    def _finish(result_sock: bpy.types.NodeSocket) -> bpy.types.NodeSocket:
        memo[memo_key] = result_sock
        return result_sock

    if node.type in {"BSDF_PRINCIPLED", "BSDF_TRANSPARENT", "EMISSION"} and getattr(node, "mute", False):
        if channel_key == "Color":
            return _finish(_make_temp_const(nt, guard, "RGBA", (0.0, 0.0, 0.0, 1.0)))
        return _finish(_make_temp_const(nt, guard, kind, fallback_val))

    if node.type == "BSDF_PRINCIPLED":
        if channel_key == "Height":
            return _finish(_resolve_height_socket(nt, node, guard))
        if channel_key == "EmissionRadiance":
            col_in = node.inputs.get("Emission Color")
            str_in = node.inputs.get("Emission Strength")
            col_lk = _active_link(col_in)
            str_lk = _active_link(str_in)
            if str_in is None or (str_lk is None and abs(float(str_in.default_value)) <= 1e-7):
                return _finish(_make_temp_const(nt, guard, "VECTOR", (0.0, 0.0, 0.0)))
            if col_in is None or (col_lk is None and max(float(c) for c in col_in.default_value[:3]) <= 1e-7):
                return _finish(_make_temp_const(nt, guard, "VECTOR", (0.0, 0.0, 0.0)))
            col_sock = col_lk.from_socket if col_lk is not None else _make_temp_const(nt, guard, "RGBA", col_in.default_value)
            str_sock = str_lk.from_socket if str_lk is not None else _make_temp_const(nt, guard, "VALUE", str_in.default_value)
            vm = nt.nodes.new("ShaderNodeVectorMath")
            vm.name = "#bp_temp_emit_rad"
            vm.operation = "SCALE"
            guard.temp_nodes.append((nt, vm))
            nt.links.new(col_sock, vm.inputs[0])
            nt.links.new(str_sock, vm.inputs["Scale"])
            return _finish(vm.outputs["Vector"])
        if sock_name in node.inputs:
            inp = node.inputs[sock_name]
            lk = _active_link(inp)
            if lk is not None:
                return _finish(lk.from_socket)
            return _finish(_make_temp_const(nt, guard, kind, inp.default_value))
        return _finish(_make_temp_const(nt, guard, kind, fallback_val))

    if node.type == "BSDF_TRANSPARENT":
        if channel_key == "Alpha":
            return _finish(_make_temp_const(nt, guard, "VALUE", 0.0))
        if channel_key == "Color" and "Color" in node.inputs:
            inp = node.inputs["Color"]
            lk = _active_link(inp)
            return _finish(lk.from_socket if lk is not None else _make_temp_const(nt, guard, "RGBA", inp.default_value))
        return _finish(_make_temp_const(nt, guard, kind, fallback_val))

    if node.type == "EMISSION":
        if channel_key == "EmissionRadiance":
            col_in = node.inputs.get("Color")
            str_in = node.inputs.get("Strength")
            col_lk = _active_link(col_in)
            str_lk = _active_link(str_in)
            if str_in is None or (str_lk is None and abs(float(str_in.default_value)) <= 1e-7):
                return _finish(_make_temp_const(nt, guard, "VECTOR", (0.0, 0.0, 0.0)))
            if col_in is None or (col_lk is None and max(float(c) for c in col_in.default_value[:3]) <= 1e-7):
                return _finish(_make_temp_const(nt, guard, "VECTOR", (0.0, 0.0, 0.0)))
            col_sock = col_lk.from_socket if col_lk is not None else _make_temp_const(nt, guard, "RGBA", col_in.default_value)
            str_sock = str_lk.from_socket if str_lk is not None else _make_temp_const(nt, guard, "VALUE", str_in.default_value)
            vm = nt.nodes.new("ShaderNodeVectorMath")
            vm.name = "#bp_temp_emit_rad"
            vm.operation = "SCALE"
            guard.temp_nodes.append((nt, vm))
            nt.links.new(col_sock, vm.inputs[0])
            nt.links.new(str_sock, vm.inputs["Scale"])
            return _finish(vm.outputs["Vector"])
        if channel_key in {"Color", "EmissionColor"} and "Color" in node.inputs:
            inp = node.inputs["Color"]
            lk = _active_link(inp)
            return _finish(lk.from_socket if lk is not None else _make_temp_const(nt, guard, "RGBA", inp.default_value))
        if channel_key == "EmissionStrength" and "Strength" in node.inputs:
            inp = node.inputs["Strength"]
            lk = _active_link(inp)
            return _finish(lk.from_socket if lk is not None else _make_temp_const(nt, guard, "VALUE", inp.default_value))
        return _finish(_make_temp_const(nt, guard, kind, fallback_val))

    if node.type == "MIX_SHADER":
        fac_in, sh1_in, sh2_in = node.inputs[0], node.inputs[1], node.inputs[2]
        raw_stack = tuple(f.orig_group for f in group_stack)
        fv = resolve_constant_scalar(fac_in, raw_stack)
        if fv is not None:
            if fv <= 1e-6:
                return _finish(_extract_channel_socket(nt, sh1_in, channel_key, guard, depth + 1, group_stack, memo, group_clones, trans_memo))
            if fv >= 1.0 - 1e-6:
                return _finish(_extract_channel_socket(nt, sh2_in, channel_key, guard, depth + 1, group_stack, memo, group_clones, trans_memo))
        fac_lk = _active_link(fac_in)
        if channel_key != "Alpha":
            t1 = _is_pure_transparent_branch(sh1_in, group_stack=raw_stack, memo=trans_memo)
            t2 = _is_pure_transparent_branch(sh2_in, group_stack=raw_stack, memo=trans_memo)
            if t1 and not t2:
                return _finish(_extract_channel_socket(nt, sh2_in, channel_key, guard, depth + 1, group_stack, memo, group_clones, trans_memo))
            if t2 and not t1:
                return _finish(_extract_channel_socket(nt, sh1_in, channel_key, guard, depth + 1, group_stack, memo, group_clones, trans_memo))
        s1 = _extract_channel_socket(nt, sh1_in, channel_key, guard, depth + 1, group_stack, memo, group_clones, trans_memo)
        s2 = _extract_channel_socket(nt, sh2_in, channel_key, guard, depth + 1, group_stack, memo, group_clones, trans_memo)
        if s1 == s2:
            return _finish(s1)
        mix = nt.nodes.new("ShaderNodeMix")
        mix.name = "#bp_temp_mix"
        mix.data_type = "RGBA" if kind == "RGBA" else ("VECTOR" if kind == "VECTOR" else "FLOAT")
        mix.clamp_factor = True
        mix.clamp_result = False
        guard.temp_nodes.append((nt, mix))
        mf, ma, mb, mr = mix_sockets(mix)
        if fac_lk is not None:
            nt.links.new(fac_lk.from_socket, mf)
        else:
            mf.default_value = float(fac_in.default_value)
        nt.links.new(s1, ma)
        nt.links.new(s2, mb)
        return _finish(mr)

    if node.type == "GROUP" and node.node_tree is not None:
        clone_key = (nt.as_pointer(), node.name, stack_key)
        cloned = group_clones.get(clone_key)
        if cloned is None:
            cloned = _clone_group_for_bake(nt, node, guard)
            group_clones[clone_key] = cloned
        sub_nt, proxy_grp, gout = cloned
        g_in = _match_group_socket(gout.inputs, from_sock, _socket_index(node.outputs, from_sock))
        if g_in is None:
            raise RuntimeError(f"Unmatched output socket on Shader Group '{node.name}'.")
        frame = _GroupFrame(outer_nt=nt, orig_group=node, proxy_group=proxy_grp, sub_nt=sub_nt)
        inner_sock = _extract_channel_socket(
            sub_nt, g_in, channel_key, guard, depth + 1, group_stack + (frame,), memo, group_clones, trans_memo
        )
        sock_type = (
            "NodeSocketColor"
            if kind == "RGBA"
            else ("NodeSocketVector" if kind == "VECTOR" else "NodeSocketFloat")
        )
        ext_name = f"#bp_ext_out_{len(sub_nt.interface.items_tree)}"
        sdef = sub_nt.interface.new_socket(name=ext_name, in_out="OUTPUT", socket_type=sock_type)
        gout_in = _socket_by_identifier(gout.inputs, sdef.identifier, ext_name)
        proxy_out = _socket_by_identifier(proxy_grp.outputs, sdef.identifier, ext_name)
        if gout_in is None or proxy_out is None:
            raise RuntimeError(f"Failed to expose extracted output '{ext_name}' from Group '{node.name}'.")
        sub_nt.links.new(inner_sock, gout_in)
        return _finish(proxy_out)

    if node.type == "GROUP_INPUT" and group_stack:
        frame = group_stack[-1]
        outer_in = _match_group_socket(frame.orig_group.inputs, from_sock, _socket_index(node.outputs, from_sock))
        if outer_in is None:
            raise RuntimeError(f"Unmatched Group Input socket '{from_sock.name}' in '{frame.orig_group.name}'.")
        outer_ext = _extract_channel_socket(
            frame.outer_nt,
            outer_in,
            channel_key,
            guard,
            depth + 1,
            group_stack[:-1],
            memo,
            group_clones,
            trans_memo,
        )
        sock_type = (
            "NodeSocketColor"
            if kind == "RGBA"
            else ("NodeSocketVector" if kind == "VECTOR" else "NodeSocketFloat")
        )
        ext_name = f"#bp_ext_in_{len(frame.sub_nt.interface.items_tree)}"
        sdef = frame.sub_nt.interface.new_socket(name=ext_name, in_out="INPUT", socket_type=sock_type)
        proxy_in = _socket_by_identifier(frame.proxy_group.inputs, sdef.identifier, ext_name)
        gin_out = _socket_by_identifier(node.outputs, sdef.identifier, ext_name)
        if proxy_in is None or gin_out is None:
            raise RuntimeError(f"Failed to pass extracted input '{ext_name}' into Group '{frame.orig_group.name}'.")
        frame.outer_nt.links.new(outer_ext, proxy_in)
        return _finish(gin_out)

    if channel_key == "Height" and getattr(guard, "height_output", None) is not None:
        return _finish(_make_temp_const(nt, guard, kind, fallback_val))
    raise RuntimeError(f"Unsupported shader node '{node.name}' ({node.type}) for PBR channel baking.")


def _extract_normal_socket(
    nt: bpy.types.NodeTree,
    shader_in_sock: bpy.types.NodeSocket,
    guard: _BakeStateGuard,
    depth: int = 0,
    group_stack: tuple[_GroupFrame, ...] = (),
    memo: dict[tuple, bpy.types.NodeSocket | None] | None = None,
    group_clones: dict[tuple, tuple[bpy.types.NodeTree, bpy.types.Node, bpy.types.Node]] | None = None,
    trans_memo: dict[tuple[int, tuple[int, ...]], bool] | None = None,
) -> bpy.types.NodeSocket | None:
    if depth > 64:
        raise RuntimeError("Shader Mix / Group recursion depth exceeded.")
    if memo is None:
        memo = {}
    if group_clones is None:
        group_clones = {}
    if trans_memo is None:
        trans_memo = {}
    from_sock = _follow_reroutes(shader_in_sock)
    if from_sock is None:
        raise RuntimeError("Unlinked shader input in active Surface graph.")
    node = from_sock.node
    stack_key = tuple(f.orig_group.as_pointer() for f in group_stack)
    memo_key = (nt.as_pointer(), node.name, getattr(from_sock, "identifier", from_sock.name), stack_key)
    if memo_key in memo:
        return memo[memo_key]

    def _finish_n(res: bpy.types.NodeSocket | None) -> bpy.types.NodeSocket | None:
        memo[memo_key] = res
        return res

    if node.type in {"BSDF_PRINCIPLED", "EMISSION", "BSDF_TRANSPARENT"} and getattr(node, "mute", False):
        return _finish_n(None)

    if node.type == "BSDF_PRINCIPLED":
        norm_in = node.inputs.get("Normal")
        nlk = _active_link(norm_in)
        return _finish_n(nlk.from_socket if nlk is not None else None)

    if node.type in {"EMISSION", "BSDF_TRANSPARENT"}:
        return _finish_n(None)

    if node.type == "MIX_SHADER":
        fac_in, sh1_in, sh2_in = node.inputs[0], node.inputs[1], node.inputs[2]
        raw_stack = tuple(f.orig_group for f in group_stack)
        fv = resolve_constant_scalar(fac_in, raw_stack)
        if fv is not None:
            if fv <= 1e-6:
                return _finish_n(_extract_normal_socket(nt, sh1_in, guard, depth + 1, group_stack, memo, group_clones, trans_memo))
            if fv >= 1.0 - 1e-6:
                return _finish_n(_extract_normal_socket(nt, sh2_in, guard, depth + 1, group_stack, memo, group_clones, trans_memo))
        fac_lk = _active_link(fac_in)
        t1 = _is_pure_transparent_branch(sh1_in, group_stack=raw_stack, memo=trans_memo)
        t2 = _is_pure_transparent_branch(sh2_in, group_stack=raw_stack, memo=trans_memo)
        if t1 and not t2:
            return _finish_n(_extract_normal_socket(nt, sh2_in, guard, depth + 1, group_stack, memo, group_clones, trans_memo))
        if t2 and not t1:
            return _finish_n(_extract_normal_socket(nt, sh1_in, guard, depth + 1, group_stack, memo, group_clones, trans_memo))
        n1 = _extract_normal_socket(nt, sh1_in, guard, depth + 1, group_stack, memo, group_clones, trans_memo)
        n2 = _extract_normal_socket(nt, sh2_in, guard, depth + 1, group_stack, memo, group_clones, trans_memo)
        if n1 is None and n2 is None:
            return _finish_n(None)
        if n1 == n2:
            return _finish_n(n1)
        if n1 is None or n2 is None:
            geom = nt.nodes.new("ShaderNodeNewGeometry")
            geom.name = "#bp_temp_geom"
            guard.temp_nodes.append((nt, geom))
            n1 = n1 or geom.outputs["Normal"]
            n2 = n2 or geom.outputs["Normal"]
        mix = nt.nodes.new("ShaderNodeMix")
        mix.name = "#bp_temp_norm_mix"
        mix.data_type = "VECTOR"
        mix.clamp_factor = True
        guard.temp_nodes.append((nt, mix))
        mf, ma, mb, mr = mix_sockets(mix)
        if fac_lk is not None:
            nt.links.new(fac_lk.from_socket, mf)
        else:
            mf.default_value = float(fac_in.default_value)
        nt.links.new(n1, ma)
        nt.links.new(n2, mb)
        nrm = nt.nodes.new("ShaderNodeVectorMath")
        nrm.name = "#bp_temp_norm_unit"
        nrm.operation = "NORMALIZE"
        guard.temp_nodes.append((nt, nrm))
        nt.links.new(mr, nrm.inputs[0])
        return _finish_n(nrm.outputs["Vector"])

    if node.type == "GROUP" and node.node_tree is not None:
        clone_key = (nt.as_pointer(), node.name, stack_key)
        cloned = group_clones.get(clone_key)
        if cloned is None:
            cloned = _clone_group_for_bake(nt, node, guard)
            group_clones[clone_key] = cloned
        sub_nt, proxy_grp, gout = cloned
        g_in = _match_group_socket(gout.inputs, from_sock, _socket_index(node.outputs, from_sock))
        if g_in is None:
            raise RuntimeError(f"Unmatched output socket on Shader Group '{node.name}'.")
        frame = _GroupFrame(outer_nt=nt, orig_group=node, proxy_group=proxy_grp, sub_nt=sub_nt)
        inner_norm = _extract_normal_socket(
            sub_nt, g_in, guard, depth + 1, group_stack + (frame,), memo, group_clones, trans_memo
        )
        if inner_norm is None:
            return _finish_n(None)
        ext_name = f"#bp_ext_norm_{len(sub_nt.interface.items_tree)}"
        sdef = sub_nt.interface.new_socket(name=ext_name, in_out="OUTPUT", socket_type="NodeSocketVector")
        gout_in = _socket_by_identifier(gout.inputs, sdef.identifier, ext_name)
        proxy_out = _socket_by_identifier(proxy_grp.outputs, sdef.identifier, ext_name)
        if gout_in is None or proxy_out is None:
            raise RuntimeError(f"Failed to expose extracted normal '{ext_name}' from Group '{node.name}'.")
        sub_nt.links.new(inner_norm, gout_in)
        return _finish_n(proxy_out)

    if node.type == "GROUP_INPUT" and group_stack:
        frame = group_stack[-1]
        outer_in = _match_group_socket(frame.orig_group.inputs, from_sock, _socket_index(node.outputs, from_sock))
        if outer_in is None:
            raise RuntimeError(f"Unmatched Group Input socket '{from_sock.name}' in '{frame.orig_group.name}'.")
        outer_norm = _extract_normal_socket(
            frame.outer_nt, outer_in, guard, depth + 1, group_stack[:-1], memo, group_clones, trans_memo
        )
        if outer_norm is None:
            return _finish_n(None)
        ext_name = f"#bp_ext_norm_in_{len(frame.sub_nt.interface.items_tree)}"
        sdef = frame.sub_nt.interface.new_socket(name=ext_name, in_out="INPUT", socket_type="NodeSocketVector")
        proxy_in = _socket_by_identifier(frame.proxy_group.inputs, sdef.identifier, ext_name)
        gin_out = _socket_by_identifier(node.outputs, sdef.identifier, ext_name)
        if proxy_in is None or gin_out is None:
            raise RuntimeError(f"Failed to pass extracted normal '{ext_name}' into Group '{frame.orig_group.name}'.")
        frame.outer_nt.links.new(outer_norm, proxy_in)
        return _finish_n(gin_out)

    raise RuntimeError(f"Unsupported shader node '{node.name}' ({node.type}) for PBR normal baking.")


def _route_channel_for_emit(
    guard: _BakeStateGuard,
    objs: list[bpy.types.Object],
    channel_key: str,
) -> None:
    """Connect the requested BSDF/Mix Shader channel directly to active CYCLES Material Output for EMIT baking."""
    seen_mats: set[bpy.types.Material] = set()
    for obj in objs:
        for slot in obj.material_slots:
            mat = slot.material
            if mat is None or mat.node_tree is None or mat in seen_mats:
                continue
            seen_mats.add(mat)
            nt = mat.node_tree
            mat_out = _find_active_output(nt)
            if mat_out is None:
                continue
            surf = mat_out.inputs.get("Surface")
            if _follow_reroutes(surf) is None:
                continue

            src_sock = _extract_channel_socket(nt, surf, channel_key, guard)
            for lk in list(surf.links):
                nt.links.remove(lk)
            nt.links.new(src_sock, surf)
            guard.dirty_surface_mats.add(mat.as_pointer())


def _isolate_normal_shader(guard: _BakeStateGuard, objs: list[bpy.types.Object], *, bevel=False) -> None:
    """Replace full BSDF / Mix Shader chain with minimal Diffuse BSDF wired ONLY to resolved Normal."""
    seen_mats: set[bpy.types.Material] = set()
    for obj in objs:
        for slot in obj.material_slots:
            mat = slot.material
            if mat is None or mat.node_tree is None or mat in seen_mats:
                continue
            seen_mats.add(mat)
            nt = mat.node_tree
            mat_out = _find_active_output(nt)
            if mat_out is None:
                continue
            surf = mat_out.inputs.get("Surface")
            if _follow_reroutes(surf) is None:
                continue

            norm_sock = _extract_normal_socket(nt, surf, guard)
            if bevel:
                edge = nt.nodes.new("ShaderNodeBevel")
                edge.name = "#bp_temp_round_edges"
                edge.samples = guard.props.bake_bevel_samples
                edge.inputs["Radius"].default_value = guard.props.bake_bevel_radius
                if norm_sock is not None:
                    nt.links.new(norm_sock, edge.inputs["Normal"])
                norm_sock = edge.outputs["Normal"]
                guard.temp_nodes.append((nt, edge))
            diff = nt.nodes.new("ShaderNodeBsdfDiffuse")
            diff.name = "#bp_temp_norm_diff"
            guard.temp_nodes.append((nt, diff))
            if norm_sock is not None:
                nt.links.new(norm_sock, diff.inputs["Normal"])

            for lk in list(surf.links):
                nt.links.remove(lk)
            nt.links.new(diff.outputs["BSDF"], surf)
            guard.dirty_surface_mats.add(mat.as_pointer())


def _precache_ao_bevel_masks(*args, **kwargs):
    for _ in _iter_precache_ao_bevel_masks(*args, **kwargs):
        pass


def _iter_precache_ao_bevel_masks(
    guard: _BakeStateGuard,
    obj: bpy.types.Object,
    img_nodes: list[tuple[bpy.types.NodeTree, bpy.types.ShaderNodeTexImage]],
    cache_res: int,
    samples_ao: int,
    use_udim: bool = False,
    udim_count: int = 1,
    active_channels: set[str] | None = None,
):
    """Pre-bake reachable AO/Bevel procedural group outputs once so PBR passes don't re-raytrace them."""
    scene = bpy.context.scene
    scene.cycles.samples = samples_ao
    ao_memo: dict[tuple[int, str], bool] = {}

    seen_mats: set[bpy.types.Material] = set()
    for slot in obj.material_slots:
        mat = slot.material
        if mat is None or mat.node_tree is None or mat in seen_mats:
            continue
        seen_mats.add(mat)
        nt = mat.node_tree
        mat_out = _find_active_output(nt)
        if mat_out is None:
            continue

        targets = _collect_reachable_ao_group_outputs(
            nt, mat_out, ao_memo=ao_memo, active_channels=active_channels
        )
        for node, out_sock, downstream in targets:
            if not downstream:
                continue
            cache_img = _create_bake_image(
                f"#bp_temp_aocache_{obj.name}_{node.name}_{out_sock.name}",
                cache_res,
                is_data=True,
                float_buffer=True,
                use_udim=use_udim,
                udim_count=udim_count,
            )
            guard.precache_temp_images.append(cache_img)

            for t_nt, t_img_node in img_nodes:
                t_img_node.image = cache_img
                t_nt.nodes.active = t_img_node

            for lk in list(mat_out.inputs["Surface"].links):
                nt.links.remove(lk)
            nt.links.new(out_sock, mat_out.inputs["Surface"])
            guard.dirty_surface_mats.add(mat.as_pointer())

            bpy.ops.object.bake(type="EMIT")
            guard.restore_material_surfaces(only_dirty=True)

            tex_cache = nt.nodes.new("ShaderNodeTexImage")
            tex_cache.name = f"#bp_temp_cache_tex_{node.name}"
            tex_cache.image = cache_img
            guard.precache_temp_nodes.append((nt, tex_cache))

            for to_sock in downstream:
                for lk in list(to_sock.links):
                    guard.swapped_links.append((nt, lk.from_socket, to_sock, bool(lk.is_muted)))
                    nt.links.remove(lk)
                nt.links.new(tex_cache.outputs["Color"], to_sock)
            yield f"Pre-cache {node.label or node.name}: {out_sock.name}"


def _create_bake_image(
    name: str,
    res: int,
    is_data: bool,
    float_buffer: bool,
    use_udim: bool,
    udim_count: int,
    reuse_existing: bool = False,
    tile_numbers: list[int] | None = None,
    alpha: bool = False,
) -> bpy.types.Image:
    is_tiled = bool(use_udim)
    tiles_to_create = sorted({1001, *(tile_numbers or ())}) if (is_tiled and tile_numbers) else (
        [1001 + i for i in range(max(1, int(udim_count)))] if is_tiled else [1001]
    )
    if reuse_existing:
        existing = bpy.data.images.get(name)
        if existing is not None:
            same_tiled = (existing.source == "TILED" or len(existing.tiles) > 1) == is_tiled
            if (
                existing.size[0] == res
                and existing.size[1] == res
                and bool(existing.is_float) == bool(float_buffer)
                and same_tiled
                and (not is_tiled or all(any(t.number == n for t in existing.tiles) for n in tiles_to_create))
            ):
                existing.colorspace_settings.name = "Non-Color" if is_data else "sRGB"
                if alpha and hasattr(existing, "alpha_mode"):
                    existing.alpha_mode = "STRAIGHT"
                return existing
            if existing.users == 0 and existing.get("bp_temp_bake_image"):
                bpy.data.images.remove(existing, do_unlink=True)

    img = bpy.data.images.new(
        name=name,
        width=res,
        height=res,
        alpha=bool(alpha),
        float_buffer=float_buffer,
        tiled=is_tiled,
    )
    img["bp_temp_bake_image"] = True
    img.colorspace_settings.name = "Non-Color" if is_data else "sRGB"
    if alpha and hasattr(img, "alpha_mode"):
        img.alpha_mode = "STRAIGHT"
    if is_tiled:
        with bpy.context.temp_override(edit_image=img):
            for tnum in tiles_to_create:
                if tnum == 1001 or any(t.number == tnum for t in img.tiles):
                    continue
                bpy.ops.image.tile_add(
                    number=tnum,
                    count=1,
                    label="",
                    fill=True,
                    color=(0.0, 0.0, 0.0, 1.0),
                    generated_type="BLANK",
                    width=res,
                    height=res,
                    float=bool(float_buffer),
                    alpha=bool(alpha),
                )
    return img


def _validate_reuse_image_layout(
    img: bpy.types.Image,
    use_udim: bool,
    udim_count: int,
    expected_res: int | None = None,
) -> tuple[int, int]:
    """Validate source, resolution, and exact UDIM tile layout for a Reuse Image."""
    if img.source not in {"GENERATED", "FILE", "TILED"}:
        raise ValueError(f"Reuse Image '{img.name}' has unsupported source '{img.source}'.")
    w, h = int(img.size[0]), int(img.size[1])
    if w <= 0 or h <= 0:
        raise ValueError(f"Reuse Image '{img.name}' has zero dimensions.")
    if use_udim:
        if img.source != "TILED":
            raise ValueError(f"Reuse Image '{img.name}' must be UDIM TILED when UDIM baking is enabled.")
        expected_tiles = set(range(1001, 1001 + max(1, int(udim_count))))
        tile_sizes = {t.number: (int(t.size[0]), int(t.size[1])) for t in img.tiles}
        missing_tiles = sorted(expected_tiles - set(tile_sizes))
        extra_tiles = sorted(set(tile_sizes) - expected_tiles)
        if missing_tiles:
            raise ValueError(f"Reuse Image '{img.name}' is missing required UDIM tiles: {missing_tiles}.")
        if extra_tiles:
            raise ValueError(
                f"Reuse Image '{img.name}' has extra UDIM tiles outside planned range: {extra_tiles}."
            )
        if expected_res is not None:
            bad_tiles = [
                f"{tnum}({tile_sizes[tnum][0]}x{tile_sizes[tnum][1]})"
                for tnum in sorted(expected_tiles)
                if tile_sizes[tnum] != (expected_res, expected_res)
            ]
            if bad_tiles:
                raise ValueError(
                    f"Reuse Image '{img.name}' UDIM tiles {bad_tiles} do not match expected {expected_res}x{expected_res}."
                )
    else:
        if img.source == "TILED":
            raise ValueError(f"Reuse Image '{img.name}' is UDIM TILED, but UDIM baking is disabled.")
        if expected_res is not None and (w != expected_res or h != expected_res):
            raise ValueError(
                f"Reuse Image '{img.name}' resolution ({w}x{h}) does not match expected ({expected_res}x{expected_res})."
            )
    return (w, h)


def _create_reuse_work_copy(
    reuse_img: bpy.types.Image,
    is_data: bool,
    use_float: bool,
    use_udim: bool,
    udim_count: int,
    expected_res: int | None,
    guard: _BakeStateGuard,
) -> tuple[bpy.types.Image, str]:
    """Create a disposable copy of `reuse_img` so failed bakes never overwrite live image pixels/settings."""
    w, h = _validate_reuse_image_layout(reuse_img, use_udim, udim_count, expected_res=expected_res)
    target_cspace = "Non-Color" if is_data else "sRGB"

    if use_udim:
        snap_dir = tempfile.TemporaryDirectory(prefix="bp_udim_work_")
        guard.temp_dirs.append(snap_dir)
        snap_ext = ".exr" if getattr(reuse_img, "is_float", False) else ".png"
        snap_fp = str(Path(snap_dir.name) / f"bp_work.<UDIM>{snap_ext}")
        if getattr(reuse_img, "is_dirty", False):
            prev_fp = reuse_img.filepath_raw
            try:
                with bpy.context.temp_override(edit_image=reuse_img):
                    bpy.ops.image.save_as(filepath=snap_fp, copy=True, save_as_render=False)
            finally:
                reuse_img.filepath_raw = prev_fp
        else:
            snap_src = reuse_img.copy()
            try:
                with bpy.context.temp_override(edit_image=snap_src):
                    bpy.ops.image.save_as(filepath=snap_fp, copy=True, save_as_render=False)
            finally:
                if snap_src.name in bpy.data.images:
                    bpy.data.images.remove(snap_src, do_unlink=True)

        tile_1001_fp = Path(snap_dir.name) / f"bp_work.1001{snap_ext}"
        work_img = bpy.data.images.load(str(tile_1001_fp), check_existing=False)
        work_img.name = "#bp_reuse_work_udim.<UDIM>"
        work_img.source = "TILED"
        existing_nums = {int(t.number) for t in work_img.tiles}
        for tnum in range(1001, 1001 + max(1, int(udim_count))):
            if tnum not in existing_nums:
                work_img.tiles.new(tile_number=tnum)
                existing_nums.add(tnum)
        work_img.colorspace_settings.name = target_cspace
        work_img.reload()
        work_img["bp_temp_bake_image"] = True
        guard.temp_images.append(work_img)
        return (work_img, target_cspace)

    has_alpha = bool(getattr(reuse_img, "alpha_mode", "STRAIGHT") != "NONE")
    work_img = bpy.data.images.new(
        "#bp_reuse_work",
        width=w,
        height=h,
        alpha=has_alpha,
        float_buffer=bool(getattr(reuse_img, "is_float", False) or use_float),
        is_data=is_data,
    )
    work_img.colorspace_settings.name = target_cspace
    expected_len = w * h * 4
    if len(reuse_img.pixels) == expected_len:
        buf = np.empty(expected_len, dtype=np.float32)
        reuse_img.pixels.foreach_get(buf)
        work_img.pixels.foreach_set(buf)
    work_img["bp_temp_bake_image"] = True
    guard.temp_images.append(work_img)
    return (work_img, target_cspace)


def _commit_staged_files_atomically(staged_commits: list[tuple[Path, Path]]) -> None:
    with _published_bake_files(staged_commits):
        pass


@contextmanager
def _published_bake_files(staged_commits: list[tuple[Path, Path]]):
    """Retain backups until the file publication and its caller both succeed."""
    for _, dst_fp in staged_commits:
        if dst_fp.exists() and dst_fp.is_dir():
            raise IsADirectoryError(f"Output path '{dst_fp}' is a directory.")

    bak_dirs: dict[Path, Path] = {}
    backups: list[tuple[Path, Path]] = []
    published: list[Path] = []
    try:
        for idx, (_, dst_fp) in enumerate(staged_commits):
            parent = dst_fp.parent
            parent.mkdir(parents=True, exist_ok=True)
            if dst_fp.exists():
                bdir = bak_dirs.get(parent)
                if bdir is None:
                    bdir = Path(tempfile.mkdtemp(prefix=".bp_bake_bak_", dir=str(parent)))
                    bak_dirs[parent] = bdir
                bak_fp = bdir / f"{idx:03d}_{dst_fp.name}"
                os.replace(str(dst_fp), str(bak_fp))
                backups.append((bak_fp, dst_fp))

        for src_fp, dst_fp in staged_commits:
            os.replace(str(src_fp), str(dst_fp))
            published.append(dst_fp)
        yield
    except BaseException as commit_exc:
        for pub_fp in published:
            if pub_fp.exists():
                try:
                    pub_fp.unlink()
                except OSError:
                    pass
        unrestored: list[tuple[Path, Path, OSError]] = []
        for bak_fp, orig_fp in reversed(backups):
            if bak_fp.exists():
                try:
                    os.replace(str(bak_fp), str(orig_fp))
                except OSError as rest_err:
                    unrestored.append((bak_fp, orig_fp, rest_err))
        if unrestored:
            kept_dirs = sorted({str(bak_fp.parent) for bak_fp, _, _ in unrestored})
            for bdir in bak_dirs.values():
                if str(bdir) not in kept_dirs:
                    shutil.rmtree(bdir, ignore_errors=True)
            failed_names = [orig_fp.name for _, orig_fp, _ in unrestored]
            raise RuntimeError(
                f"Bake publish failed ({commit_exc}); could not restore {failed_names}. "
                f"Original backups preserved at: {', '.join(kept_dirs)}"
            ) from commit_exc
        for bdir in bak_dirs.values():
            shutil.rmtree(bdir, ignore_errors=True)
        raise

    for bdir in bak_dirs.values():
        shutil.rmtree(bdir, ignore_errors=True)


def _prepare_reuse_image(
    img: bpy.types.Image,
    is_data: bool,
    use_udim: bool,
    udim_count: int,
    expected_res: int | None = None,
    guard: _BakeStateGuard | None = None,
) -> None:
    """Validate resolution/tiles and switch colorspace while preserving dirty FILE/GENERATED/TILED pixels."""
    w, h = _validate_reuse_image_layout(img, use_udim, udim_count, expected_res=expected_res)

    target_cspace = "Non-Color" if is_data else "sRGB"
    if img.colorspace_settings.name != target_cspace:
        if img.source == "TILED" and getattr(img, "is_dirty", False):
            # Preserve dirty in-memory pixels on ALL tiles across colorspace change using temp UDIM snapshot
            snap_dir = tempfile.TemporaryDirectory(prefix="bp_udim_snap_")
            if guard is not None:
                guard.temp_dirs.append(snap_dir)
            snap_ext = ".exr" if getattr(img, "is_float", False) else ".png"
            snap_fp = str(Path(snap_dir.name) / f"bp_snap.<UDIM>{snap_ext}")
            prev_fp = img.filepath_raw
            if guard is not None:
                guard.udim_fp_restores.append((img, prev_fp, snap_fp))
            with bpy.context.temp_override(edit_image=img):
                bpy.ops.image.save_as(filepath=snap_fp, copy=True, save_as_render=False)
            img.filepath_raw = snap_fp
            img.colorspace_settings.name = target_cspace
            img.reload()
            if guard is None:
                snap_dir.cleanup()
        else:
            should_preserve = (
                (img.source == "GENERATED" or (img.source == "FILE" and getattr(img, "is_dirty", False)))
                and len(img.pixels) == w * h * 4
            )
            if should_preserve:
                buf = np.empty(w * h * 4, dtype=np.float32)
                img.pixels.foreach_get(buf)
                img.colorspace_settings.name = target_cspace
                img.pixels.foreach_set(buf)
            else:
                img.colorspace_settings.name = target_cspace


def _normalize_baked_path(fp_str: str) -> str:
    try:
        abs_fp = bpy.path.abspath(fp_str)
    except (OSError, ValueError, TypeError):
        abs_fp = fp_str
    return os.path.normcase(os.path.abspath(abs_fp))


def _expand_baked_path_variants(fp_str: str, tiles: set[int] | None = None) -> set[str]:
    if not fp_str:
        return set()
    try:
        abs_fp = bpy.path.abspath(fp_str)
    except (OSError, ValueError, TypeError):
        abs_fp = fp_str
    out: set[str] = set()
    if "<UDIM>" in abs_fp:
        for tnum in (tiles or {1001}):
            out.add(os.path.normcase(os.path.abspath(abs_fp.replace("<UDIM>", str(tnum)))))
        out.add(os.path.normcase(os.path.abspath(abs_fp)))
    else:
        out.add(os.path.normcase(os.path.abspath(abs_fp)))
        if tiles and ".1001." in abs_fp:
            for tnum in tiles:
                out.add(os.path.normcase(os.path.abspath(_replace_udim_tile_number(abs_fp, tnum))))
    return out


class _BakedPathIndex:
    """Pre-indexed normalized baked output paths across scene materials for O(1)-per-map preflight lookups."""

    def __init__(self) -> None:
        self.entries: list[tuple[bpy.types.Material, dict[str, set[str]], set[str]]] = []
        for m in bpy.data.materials:
            if m is None or not m.get("bp_is_baked"):
                continue
            m_tiles: set[int] | None = None
            if m.get("bp_baked_udim"):
                m_count = max(1, int(m.get("bp_baked_udim_count", 1)))
                m_tiles = set(range(1001, 1001 + m_count))
            by_key: dict[str, set[str]] = {}
            for k in m.keys():
                if isinstance(k, str) and k.startswith("bp_baked_file_") and m[k]:
                    by_key.setdefault(k, set()).update(_expand_baked_path_variants(str(m[k]), tiles=m_tiles))
            tex_paths: set[str] = set()
            if m.node_tree is not None:
                for n in m.node_tree.nodes:
                    if n.type == "TEX_IMAGE" and n.image is not None:
                        raw_fp = n.image.filepath_raw or n.image.filepath
                        im_tiles = {t.number for t in n.image.tiles} if n.image.source == "TILED" else None
                        tex_paths.update(_expand_baked_path_variants(raw_fp, tiles=im_tiles))
            self.entries.append((m, by_key, tex_paths))

    def collect_protected(
        self,
        obj: bpy.types.Object,
        slot_idx: int,
        proc_mat: bpy.types.Material | None,
        current_map_key: str | None = None,
    ) -> set[str]:
        protected: set[str] = set()
        skip_key = f"bp_baked_file_{current_map_key}" if current_map_key is not None else None
        for m, by_key, tex_paths in self.entries:
            is_same_hist = _baked_mat_matches_proc(m, obj, slot_idx, proc_mat)
            for k, paths in by_key.items():
                if is_same_hist and skip_key is not None and k == skip_key:
                    continue
                protected.update(paths)
            if not is_same_hist:
                protected.update(tex_paths)
        return protected


def _collect_other_baked_paths(
    obj: bpy.types.Object,
    slot_idx: int,
    proc_mat: bpy.types.Material | None,
    current_map_key: str | None = None,
) -> set[str]:
    """Collect normalized disk paths owned by other materials/maps to prevent accidental overwrites."""
    return _BakedPathIndex().collect_protected(obj, slot_idx, proc_mat, current_map_key=current_map_key)


def _resolve_non_colliding_filepath(
    out_dir: Path,
    template: str,
    obj_name: str,
    mat_name: str,
    map_key: str,
    res: int,
    ext: str,
    use_udim: bool,
    udim_count: int,
    protected_paths: set[str],
    slot_idx: int,
) -> Path:
    """Resolve output Path, disambiguating with map/material/slot suffix if another owner uses the path."""
    is_tiled = bool(use_udim)
    tile_count = max(1, int(udim_count)) if is_tiled else 1
    base_name = _format_map_filename(template, obj_name, mat_name, map_key, res, ext)
    cand = out_dir / base_name

    def _conflicts(fp: Path) -> bool:
        if is_tiled:
            for i in range(tile_count):
                t_fp = fp.with_name(f"{fp.stem}.{1001 + i}{fp.suffix}")
                if os.path.normcase(os.path.abspath(str(t_fp))) in protected_paths:
                    return True
            return False
        return os.path.normcase(os.path.abspath(str(fp))) in protected_paths

    if not _conflicts(cand):
        return cand

    map_tok = _sanitize_token(map_key)
    mat_tok = _sanitize_token(mat_name)
    candidates: list[str] = []
    if map_tok and map_tok not in cand.stem:
        candidates.append(map_tok)
    candidates.extend([mat_tok, f"{mat_tok}_{map_tok}", f"{mat_tok}_s{slot_idx}"])
    for extra in candidates:
        disambig = cand.with_name(f"{cand.stem}_{extra}{cand.suffix}")
        if not _conflicts(disambig):
            return disambig
    for i in range(2, 10000):
        disambig = cand.with_name(f"{cand.stem}_{mat_tok}_s{slot_idx}_{i}{cand.suffix}")
        if not _conflicts(disambig):
            return disambig
    raise ValueError(f"Could not find a non-colliding output filepath for '{cand.name}'.")


def _get_source_material_name(obj: bpy.types.Object) -> str:
    """Resolve the underlying procedural material name even when a baked material is active."""
    s_mat = _get_source_material(obj)
    return s_mat.name if s_mat is not None else "Mat"


_ORM_KEY_LOOKUP: dict[str, str] = {
    "metallic": "Metallic",
    "roughness": "Roughness",
    "smoothness": "Roughness",
    "ao": "AO",
    "emission": "EmissionStrength",
    "alpha": "Alpha",
    "height": "Height",
}


@dataclass(frozen=True)
class _ObjectBakePlan:
    emit_passes: list[tuple[str, int, bool, bool, bool, bool]]
    base_res: int
    gray_res: int
    need_color: bool
    need_alpha: bool
    need_emission: bool
    embed_alpha_in_color: bool
    save_standalone_alpha: bool
    pack_channels: tuple[str, str, str, str]
    pack_key: str
    pack_has_alpha: bool
    pack_res: int
    orm_needed_keys: set[str]
    resolved_paths: dict[str, Path] = field(default_factory=dict)


def _resolve_object_bake_plan(
    obj: bpy.types.Object | None,
    source_objs: list[bpy.types.Object] | None,
    props,
    base_res: int,
    gray_res: int,
    mat_feat_cache: dict[int, ShaderExportFeatures] | None = None,
) -> _ObjectBakePlan:
    """Resolve effective bake passes and channel packing for one target object."""
    if obj is not None and props.bake_per_object_auto_res:
        base_res = _recommended_resolution(obj, int(props.bake_target_texel_density))
        gray_res = max(256, base_res // 2) if props.bake_half_res_grayscale else base_res
    need_color = bool(props.bake_make_color)
    need_alpha = bool(props.bake_make_alpha)
    pack_alpha_in_color = bool(getattr(props, "bake_pack_alpha_in_color", False))
    need_emission = bool(props.bake_make_emission)

    preset_id = str(getattr(props, "bake_engine_preset", "CUSTOM"))
    auto_detect = bool(getattr(props, "bake_auto_detect_alpha", True))
    if preset_id != "CUSTOM" and auto_detect:
        inspect_objs = list(source_objs) if source_objs else ([obj] if obj is not None else [])
        features = analyze_shader_export_features(inspect_objs, mat_feat_cache=mat_feat_cache)
        preset = GAME_ENGINE_PRESETS.get(preset_id)
        need_alpha = bool(features.has_alpha)
        pack_alpha_in_color = bool(features.has_alpha and (preset.alpha_in_color if preset is not None else False))
        need_emission = bool(features.has_emission)

    embed_alpha_in_color = bool(need_color and need_alpha and pack_alpha_in_color)
    save_standalone_alpha = bool(need_alpha and not embed_alpha_in_color)

    pack_channels = (
        str(props.bake_red_channel),
        str(props.bake_green_channel),
        str(props.bake_blue_channel),
        str(getattr(props, "bake_alpha_channel", "none")),
    )
    active_parts = [
        f"{lbl}-{ch}"
        for lbl, ch in zip(("R", "G", "B", "A"), pack_channels)
        if ch != "none"
    ]
    pack_key = "-".join(active_parts) if (props.bake_combine_channels and active_parts) else ""
    pack_has_alpha = bool(props.bake_combine_channels and pack_channels[3] != "none")
    orm_needed_keys = {_ORM_KEY_LOOKUP[ch] for ch in pack_channels if ch in _ORM_KEY_LOOKUP} if pack_key else set()
    pack_res = (
        base_res
        if any(
            _ORM_KEY_LOOKUP.get(ch) == "Height"
            or (embed_alpha_in_color and _ORM_KEY_LOOKUP.get(ch) == "Alpha")
            for ch in pack_channels
        )
        else gray_res
    )

    emit_passes: list[tuple[str, int, bool, bool, bool, bool]] = []
    if need_color:
        emit_passes.append(("Color", base_res, False, False, False, embed_alpha_in_color))
    if props.bake_make_roughness:
        emit_passes.append(("Roughness", gray_res, True, True, False, False))
    if props.bake_make_metallic:
        emit_passes.append(("Metallic", gray_res, True, True, False, False))
    if save_standalone_alpha:
        emit_passes.append(("Alpha", gray_res, True, True, False, False))
    if props.bake_make_height:
        emit_passes.append(("Height", base_res, True, True, True, False))
    if need_emission:
        emit_passes.append(("EmissionColor", base_res, False, False, False, False))
        emit_passes.append(("EmissionStrength", gray_res, True, True, False, False))
    if props.bake_make_ao:
        emit_passes.append(("AO", gray_res, True, True, False, False))
    if props.bake_make_normal or props.bake_normal_directx:
        only_dx = props.bake_normal_directx and not props.bake_make_normal
        emit_passes.append(("NDirectX" if only_dx else "Normal", base_res, True, False, True, False))
        if props.bake_make_normal and props.bake_normal_directx:
            emit_passes.append(("NDirectX", base_res, True, False, True, False))

    return _ObjectBakePlan(
        emit_passes=emit_passes,
        base_res=base_res,
        gray_res=gray_res,
        need_color=need_color,
        need_alpha=need_alpha,
        need_emission=need_emission,
        embed_alpha_in_color=embed_alpha_in_color,
        save_standalone_alpha=save_standalone_alpha,
        pack_channels=pack_channels,
        pack_key=pack_key,
        pack_has_alpha=pack_has_alpha,
        pack_res=pack_res,
        orm_needed_keys=orm_needed_keys,
    )


def _preflight_validate_bake(
    target_objs: list[bpy.types.Object],
    props,
    out_dir: Path,
    base_res: int,
    gray_res: int,
    fmt: str,
    use_udim: bool,
    udim_count: int,
    source_objs: list[bpy.types.Object] | None = None,
) -> dict[str, _ObjectBakePlan]:
    """Check enabled maps, reuse-image constraints, and output file collisions before baking starts."""
    mat_feat_cache: dict[int, ShaderExportFeatures] = {}
    plans: dict[str, _ObjectBakePlan] = {}
    has_any_output = False
    for obj in target_objs:
        plan = _resolve_object_bake_plan(obj, source_objs, props, base_res, gray_res, mat_feat_cache=mat_feat_cache)
        plans[obj.name] = plan
        if plan.emit_passes or plan.pack_key:
            has_any_output = True

    # Bug #57: Abort cleanly before modifying any material if zero outputs are enabled
    if not has_any_output:
        raise ValueError("No bake maps enabled. Enable at least one PBR map or ORM channel pack before baking.")

    if props.bake_in_image is not None:
        only_plan = plans[target_objs[0].name] if target_objs else None
        pass_count = len(only_plan.emit_passes) if only_plan is not None else 0
        if only_plan is not None and only_plan.embed_alpha_in_color:
            pass_count += 1
        if len(target_objs) != 1 or only_plan is None or pass_count != 1 or only_plan.pack_key:
            raise ValueError(
                f"Reuse Image requires 1 object, 1 active map pass, RGBA Color Alpha off, and ORM disabled "
                f"(got {len(target_objs)} objects, {pass_count} passes)."
            )
        _pass_key, pass_res, _is_data, _is_gray, _pass_norm, _has_a = only_plan.emit_passes[0]
        _validate_reuse_image_layout(props.bake_in_image, use_udim, udim_count, expected_res=pass_res)

    planned: dict[str, str] = {}

    def _register_file(fp: Path, owner: str) -> None:
        norm = os.path.normcase(os.path.abspath(str(fp)))
        if norm in planned:
            raise ValueError(f"Output path collision at '{fp.name}': {planned[norm]} overlaps {owner}")
        planned[norm] = owner

    is_tiled = bool(use_udim)
    tile_count = max(1, int(udim_count)) if is_tiled else 1
    path_index = _BakedPathIndex()
    for obj in target_objs:
        plan = plans[obj.name]
        slot_idx = obj.active_material_index if obj.material_slots else 0
        proc_mat = _get_source_material(obj, slot_idx)
        mat_name = proc_mat.name if proc_mat is not None else "Mat"
        for map_key, res, _is_data, _is_gray, is_norm_or_h, pass_alpha in plan.emit_passes:
            _, ext = _format_extension(fmt, is_norm_or_h, has_alpha=pass_alpha)
            protected = path_index.collect_protected(obj, slot_idx, proc_mat, current_map_key=map_key)
            base_fp = _resolve_non_colliding_filepath(
                out_dir,
                props.bake_name_template,
                obj.name,
                mat_name,
                map_key,
                res,
                ext,
                use_udim,
                tile_count,
                protected,
                slot_idx,
            )
            plan.resolved_paths[map_key] = base_fp
            if is_tiled:
                for i in range(tile_count):
                    tnum = 1001 + i
                    _register_file(base_fp.with_name(f"{base_fp.stem}.{tnum}{base_fp.suffix}"), f"{obj.name}:{map_key}:{tnum}")
            else:
                _register_file(base_fp, f"{obj.name}:{map_key}")

        if plan.pack_key:
            _, p_ext = _format_extension(fmt, False, has_alpha=plan.pack_has_alpha)
            protected_orm = path_index.collect_protected(obj, slot_idx, proc_mat, current_map_key="ORM")
            p_fp = _resolve_non_colliding_filepath(
                out_dir,
                props.bake_name_template,
                obj.name,
                mat_name,
                plan.pack_key,
                plan.pack_res,
                p_ext,
                use_udim,
                tile_count,
                protected_orm,
                slot_idx,
            )
            plan.resolved_paths["ORM"] = p_fp
            if is_tiled:
                for i in range(tile_count):
                    tnum = 1001 + i
                    _register_file(p_fp.with_name(f"{p_fp.stem}.{tnum}{p_fp.suffix}"), f"{obj.name}:ORM:{tnum}")
            else:
                _register_file(p_fp, f"{obj.name}:ORM")

    return plans


@dataclass(frozen=True)
class BakePreviewInfo:
    """Read-only snapshot of Baker pre-flight readiness, auto-managed overrides, and planned outputs."""

    ready: bool
    blocking_issues: tuple[str, ...]
    target_count: int
    auto_managed: bool
    effective_alpha: bool
    effective_alpha_in_color: bool
    effective_emission: bool
    features: ShaderExportFeatures
    output_labels: tuple[str, ...]
    has_detection_targets: bool = False
    planned_resolutions: tuple[int, ...] = ()


_PREVIEW_CH_ABBR: dict[str, str] = {
    "ao": "AO",
    "roughness": "Rough",
    "metallic": "Metal",
    "smoothness": "Smooth",
    "alpha": "Alpha",
    "height": "Height",
    "emission": "Emit",
}


def get_bake_preview_info(context: bpy.types.Context, *, from_ui: bool = False) -> BakePreviewInfo:
    """Inspect active selection, shader features, and props without mutating Blender state."""
    props = get_scene_props(context)
    if props is None:
        return BakePreviewInfo(
            ready=False,
            blocking_issues=("Scene bake properties unavailable",),
            target_count=0,
            auto_managed=False,
            effective_alpha=False,
            effective_alpha_in_color=False,
            effective_emission=False,
            features=ShaderExportFeatures(),
            output_labels=(),
        )

    issues: list[str] = []

    def _add_issue(msg: str) -> None:
        if msg and msg not in issues:
            issues.append(msg)

    active_obj = getattr(context, "active_object", None)
    selected_objs = [o for o in getattr(context, "selected_objects", ()) if o is not None]
    high_to_low = bool(props.bake_make_selected_to_active)
    if active_obj is None:
        target_objs: list[bpy.types.Object] = []
    elif high_to_low:
        target_objs = [active_obj]
    else:
        mesh_sel = [o for o in selected_objs if o.type == "MESH"]
        target_objs = mesh_sel if mesh_sel else [active_obj]

    source_objs = (
        [o for o in selected_objs if o != active_obj and o.type == "MESH"]
        if high_to_low
        else None
    )

    if not target_objs:
        _add_issue("Select a mesh object to bake")

    if high_to_low and len([o for o in selected_objs if o.type == "MESH"]) < 2:
        _add_issue("High-to-Low requires 2+ selected mesh objects")
    if high_to_low and bool(getattr(props, "bake_use_cage", False)) and getattr(props, "bake_cage_object", None) is None:
        _add_issue("Cage enabled but no Cage Object selected")

    valid_targets: list[bpy.types.Object] = []
    scene = getattr(context, "scene", None)
    renderable_cols = _collect_renderable_collection_ptrs(scene) if scene is not None else None
    for obj in target_objs:
        if obj.type != "MESH":
            _add_issue(f"'{obj.name}' is not a mesh")
        elif not any(s.material is not None for s in obj.material_slots):
            _add_issue(f"'{obj.name}' has no material assigned")
        elif not obj.data.uv_layers:
            _add_issue(f"'{obj.name}' has no UV map")
        elif scene is not None and not _is_object_enabled_for_render(scene, obj, renderable_cols):
            _add_issue(f"'{obj.name}' is disabled in render")
        else:
            valid_targets.append(obj)

    if _resolve_output_dir(context, props.bake_output_dir) is None:
        _add_issue("Save .blend first or set an absolute Output Folder")

    inspect_objs = [
        o for o in (source_objs if high_to_low and source_objs else target_objs) if o is not None and o.type == "MESH"
    ]
    mat_feat_cache: dict[int, ShaderExportFeatures] = {}
    features = analyze_shader_export_features(inspect_objs, mat_feat_cache=mat_feat_cache, from_ui=from_ui)
    if features.unsupported_shaders:
        _add_issue(f"Unsupported shader for bake: {', '.join(features.unsupported_shaders)}")

    preset_id = str(getattr(props, "bake_engine_preset", "CUSTOM"))
    auto_managed = bool(preset_id != "CUSTOM" and getattr(props, "bake_auto_detect_alpha", True))
    base_res = int(props.map_size)
    gray_res = max(256, base_res // 2) if props.bake_half_res_grayscale else base_res

    plans: list[_ObjectBakePlan] = []
    for obj in valid_targets:
        plans.append(_resolve_object_bake_plan(obj, source_objs, props, base_res, gray_res, mat_feat_cache=mat_feat_cache))
    if not plans:
        plans.append(_resolve_object_bake_plan(None, source_objs or [], props, base_res, gray_res, mat_feat_cache=mat_feat_cache))

    effective_alpha = any(p.need_alpha for p in plans)
    effective_alpha_in_color = any(p.embed_alpha_in_color for p in plans)
    effective_emission = any(p.need_emission for p in plans)

    if not any(p.emit_passes or p.pack_key for p in plans):
        _add_issue("Enable at least one map or Channel Pack")

    reuse_img = getattr(props, "bake_in_image", None)
    if reuse_img is not None and valid_targets:
        only_plan = plans[0]
        pass_count = len(only_plan.emit_passes) + (1 if only_plan.embed_alpha_in_color else 0)
        if len(valid_targets) != 1 or pass_count != 1 or bool(only_plan.pack_key):
            _add_issue("Reuse Image requires 1 object, 1 map, Color Alpha off, and ORM off")
        elif only_plan.emit_passes:
            pass_res = only_plan.emit_passes[0][1]
            try:
                _validate_reuse_image_layout(
                    reuse_img,
                    bool(props.udim_baking),
                    int(props.udim_count),
                    expected_res=pass_res,
                )
            except ValueError as exc:
                _add_issue(str(exc))

    emitted_keys = {k for p in plans for (k, *_rest) in p.emit_passes}
    has_col_rgba = any(p.embed_alpha_in_color for p in plans if p.need_color)
    has_col_rgb = any((not p.embed_alpha_in_color) for p in plans if p.need_color)

    out_labels: list[str] = []
    if has_col_rgba and has_col_rgb:
        out_labels.append("Color (RGB/RGBA)")
    elif has_col_rgba:
        out_labels.append("Color (RGBA)")
    elif has_col_rgb:
        out_labels.append("Color (RGB)")

    if "Normal" in emitted_keys:
        out_labels.append("Normal (GL)")
    if "NDirectX" in emitted_keys:
        out_labels.append("Normal (DX)")

    first_pack = next((p for p in plans if p.pack_key), None)
    if first_pack is not None:
        ch_desc = " ".join(
            f"{lbl}:{_PREVIEW_CH_ABBR.get(ch, ch.title())}"
            for lbl, ch in zip(("R", "G", "B", "A"), first_pack.pack_channels)
            if ch != "none"
        )
        prefix = "MaskMap" if first_pack.pack_has_alpha else "ORM"
        out_labels.append(f"{prefix} [{ch_desc}]")

    for k, lbl in (
        ("Roughness", "Roughness"),
        ("Metallic", "Metallic"),
        ("AO", "AO"),
        ("Alpha", "Alpha"),
        ("Height", "Height"),
    ):
        if k in emitted_keys:
            out_labels.append(lbl)
    if "EmissionColor" in emitted_keys:
        out_labels.append("Emission (RGB + Str)")

    return BakePreviewInfo(
        ready=(not issues and bool(valid_targets)),
        blocking_issues=tuple(issues),
        target_count=len(valid_targets),
        auto_managed=auto_managed,
        effective_alpha=effective_alpha,
        effective_alpha_in_color=effective_alpha_in_color,
        effective_emission=effective_emission,
        features=features,
        output_labels=tuple(out_labels),
        has_detection_targets=bool(inspect_objs),
        planned_resolutions=tuple(int(plan.base_res) for plan in plans),
    )


def _collect_renderable_collection_ptrs(scene: bpy.types.Scene | None) -> set[int] | None:
    """Collect as_pointer() IDs of all collections reachable from scene.collection with hide_render=False."""
    if scene is None:
        return None
    root = getattr(scene, "collection", None)
    if root is None:
        return None
    renderable: set[int] = set()
    stack = [root]
    while stack:
        col = stack.pop()
        if col.hide_render:
            continue
        cptr = col.as_pointer()
        if cptr in renderable:
            continue
        renderable.add(cptr)
        stack.extend(col.children)
    return renderable


def _is_object_enabled_for_render(
    scene: bpy.types.Scene,
    obj: bpy.types.Object,
    _renderable_cols: set[int] | None = None,
) -> bool:
    """Return True only if object itself AND at least one owning collection hierarchy can render."""
    if obj.hide_render:
        return False
    renderable = _renderable_cols if _renderable_cols is not None else _collect_renderable_collection_ptrs(scene)
    if renderable is None:
        return True
    return any(col.as_pointer() in renderable for col in obj.users_collection)


@dataclass(frozen=True)
class _BakeStep:
    object_name: str
    map_label: str


_BAKE_READY = object()


class _BakeJobRunner:
    """Drive the same staged bake transaction synchronously or one pass per timer tick."""

    def __init__(self, context, operator=None):
        self.props = get_scene_props(context)
        self._work = _iter_pbr_bake(context, operator)
        self._start_time = 0.0
        self.planned = 0
        self.completed = 0
        self.prepared = False
        self.ready = False
        self.finished = False
        self.succeeded = False

    def _advance(self):
        try:
            return next(self._work)
        except StopIteration as stop:
            self.finished = True
            self.succeeded = bool(stop.value)
            return None

    def prepare(self):
        if self.finished:
            return False
        if self.prepared:
            return True
        total = self._advance()
        if self.finished:
            return False
        self.planned = total
        self._start_time = perf_counter()
        self.props.bake_message = "Preparing bake"
        self.prepared = True
        return True

    def step_next(self):
        if not self.prepared or self.finished or self.ready:
            return False
        step = self._advance()
        if self.finished:
            return False
        if step is _BAKE_READY:
            self.ready = True
            self.props.bake_progress = 1.0
            self.props.bake_message = "Publishing maps"
            return False
        self.completed += 1
        total = max(self.planned, self.completed + 1)
        p = min(0.99, self.completed / total)
        self.props.bake_progress = max(self.props.bake_progress, p)
        eta = (perf_counter() - self._start_time) / self.completed * (total - self.completed)
        self.props.bake_message = f"[{self.completed}/{total}] {step.object_name}: {step.map_label} (ETA ~{eta:.0f}s)"
        return True

    def commit_and_finish(self):
        if self.finished:
            return self.succeeded
        if not self.ready:
            return False
        self._advance()
        return self.succeeded

    def abort_and_rollback(self, reason="Bake cancelled"):
        if self.finished:
            return
        try:
            self._work.close()
        finally:
            self.finished = True
            if self.prepared:
                self.props.bake_message = reason
                self.props.bake_progress = 0.0


def run_pbr_bake(context: bpy.types.Context, operator: bpy.types.Operator | None = None) -> bool:
    """Run the staged bake to completion for scripting and background Blender."""
    runner = _BakeJobRunner(context, operator)
    try:
        if not runner.prepare():
            return False
        while runner.step_next():
            pass
        return runner.commit_and_finish()
    except BaseException:
        runner.abort_and_rollback()
        raise


def _snapshot_bp_id_props(id_block) -> dict[str, object]:
    """Capture all `bp_*` IDProperties on `id_block` for atomic rollback."""
    snap: dict[str, object] = {}
    for key in list(id_block.keys()):
        if not isinstance(key, str) or not key.startswith("bp_"):
            continue
        try:
            val = id_block[key]
        except Exception:
            continue
        if hasattr(val, "to_list"):
            snap[key] = val.to_list()
        elif isinstance(val, (list, tuple)):
            snap[key] = list(val)
        else:
            snap[key] = val
    return snap


def _restore_bp_id_props(id_block, snap: dict[str, object]) -> None:
    """Restore `bp_*` IDProperties on `id_block` to `snap`."""
    for key in list(id_block.keys()):
        if isinstance(key, str) and key.startswith("bp_") and key not in snap:
            try:
                del id_block[key]
            except Exception:
                pass
    for key, val in snap.items():
        try:
            id_block[key] = list(val) if isinstance(val, list) else val
        except Exception:
            pass


def _restore_material_in_place(target_mat: bpy.types.Material, backup_mat: bpy.types.Material) -> None:
    """Revert `target_mat` nodes, links, and `bp_*` properties from `backup_mat`."""
    _restore_bp_id_props(target_mat, _snapshot_bp_id_props(backup_mat))
    if hasattr(backup_mat, "surface_render_method") and hasattr(target_mat, "surface_render_method"):
        try:
            target_mat.surface_render_method = backup_mat.surface_render_method
        except (AttributeError, TypeError, ValueError):
            pass
    src_nt = backup_mat.node_tree
    dst_nt = target_mat.node_tree
    if src_nt is None or dst_nt is None:
        return
    dst_nt.nodes.clear()
    copies: dict[int, bpy.types.Node] = {}
    for src_node in src_nt.nodes:
        dst_node = dst_nt.nodes.new(src_node.bl_idname)
        _copy_node_settings(src_node, dst_node)
        dst_node.name = src_node.name
        dst_node.location = tuple(src_node.location)
        copies[src_node.as_pointer()] = dst_node
    for src_node in src_nt.nodes:
        if src_node.parent is not None:
            parent_copy = copies.get(src_node.parent.as_pointer())
            if parent_copy is not None:
                copies[src_node.as_pointer()].parent = parent_copy
    for link in src_nt.links:
        src_copy = copies.get(link.from_node.as_pointer())
        dst_copy = copies.get(link.to_node.as_pointer())
        if src_copy is None or dst_copy is None:
            continue
        from_idx = _socket_index(link.from_node.outputs, link.from_socket)
        to_idx = _socket_index(link.to_node.inputs, link.to_socket)
        if 0 <= from_idx < len(src_copy.outputs) and 0 <= to_idx < len(dst_copy.inputs):
            dst_nt.links.new(src_copy.outputs[from_idx], dst_copy.inputs[to_idx]).is_muted = bool(link.is_muted)
    if src_nt.nodes.active is not None:
        dst_nt.nodes.active = copies.get(src_nt.nodes.active.as_pointer())


@contextmanager
def _rollback_baked_assignments(auto_assign_queue, *, temp_slot_swaps=()):
    """Snapshot object slots and existing baked materials; restore all state if batch assignment fails."""
    from .baked_material_tools import _poly_indices

    swapped_map: dict[tuple[int, int], bpy.types.Material] = {
        (o.as_pointer(), int(sidx)): orig_mat for o, sidx, orig_mat in (temp_slot_swaps or ())
    }
    seen_objs: set[int] = set()
    obj_snapshots = []
    candidate_mats: dict[int, bpy.types.Material] = {}
    for a_obj, *_rest in auto_assign_queue:
        optr = a_obj.as_pointer()
        if optr in seen_objs:
            continue
        seen_objs.add(optr)
        mesh = a_obj.data
        snap_slots = [
            (swapped_map.get((optr, idx), slot.material), slot.link)
            for idx, slot in enumerate(a_obj.material_slots)
        ]
        snap_mesh_mats = list(mesh.materials) if mesh is not None else []
        for idx, (smat, slink) in enumerate(snap_slots):
            if slink == "DATA" and idx < len(snap_mesh_mats) and (optr, idx) in swapped_map:
                snap_mesh_mats[idx] = smat
        obj_snapshots.append((
            a_obj,
            mesh,
            snap_mesh_mats,
            snap_slots,
            _poly_indices(a_obj) if mesh is not None and mesh.users == 1 else None,
            int(a_obj.active_material_index),
            _snapshot_bp_id_props(a_obj),
        ))
        for m in bpy.data.materials:
            if m.get("bp_is_baked") and (m.get("bp_owner_obj_ref") == a_obj or m.get("bp_owner_obj") == a_obj.name):
                candidate_mats[m.as_pointer()] = m
        cons = a_obj.get("bp_consolidated_material")
        if isinstance(cons, bpy.types.Material):
            candidate_mats[cons.as_pointer()] = cons
        for key in list(a_obj.keys()):
            if isinstance(key, str) and key.startswith("bp_baked_mat_slot_"):
                val = a_obj.get(key)
                if isinstance(val, bpy.types.Material):
                    candidate_mats[val.as_pointer()] = val
        for smat, _slink in snap_slots:
            if smat is not None and smat.get("bp_is_baked"):
                candidate_mats[smat.as_pointer()] = smat

    mat_backups: list[tuple[bpy.types.Material, bpy.types.Material]] = []
    old_disk_imgs: set[bpy.types.Image] = set()
    for mat in candidate_mats.values():
        backup = mat.copy()
        backup.use_fake_user = False
        mat_backups.append((mat, backup))
        if backup.node_tree is not None:
            for node in backup.node_tree.nodes:
                im = getattr(node, "image", None)
                if im is not None and im.get("bp_baked_disk_image"):
                    old_disk_imgs.add(im)

    before_mats = set(bpy.data.materials)
    before_imgs = set(bpy.data.images)
    try:
        yield
    except BaseException:
        for a_obj, mesh, mesh_mats, slots, poly_indices, active_idx, obj_props in obj_snapshots:
            if mesh is not None and a_obj.data == mesh and mesh.users == 1 and list(mesh.materials) != mesh_mats:
                mesh.materials.clear()
                for m in mesh_mats:
                    mesh.materials.append(m)
            for slot, (old_mat, old_link) in zip(a_obj.material_slots, slots):
                if old_link == "DATA":
                    if slot.link == "OBJECT":
                        slot.material = None
                    slot.link = "DATA"
                else:
                    slot.link = "OBJECT"
                    slot.material = old_mat
            if poly_indices is not None and mesh is not None and a_obj.data == mesh and mesh.users == 1:
                if len(poly_indices) == len(mesh.polygons):
                    mesh.polygons.foreach_set("material_index", poly_indices)
                    mesh.update()
            if a_obj.material_slots:
                a_obj.active_material_index = min(max(0, active_idx), len(a_obj.material_slots) - 1)
            _restore_bp_id_props(a_obj, obj_props)

        for mat, backup in mat_backups:
            try:
                _restore_material_in_place(mat, backup)
            finally:
                bpy.data.materials.remove(backup, do_unlink=True)

        for m in set(bpy.data.materials) - before_mats:
            if m.get("bp_is_baked") and m.users == 0:
                try:
                    bpy.data.materials.remove(m, do_unlink=True)
                except RuntimeError:
                    pass
        for im in set(bpy.data.images) - before_imgs:
            if im.get("bp_baked_disk_image") and im.users == 0:
                try:
                    bpy.data.images.remove(im, do_unlink=True)
                except RuntimeError:
                    pass

        for mat, _ in mat_backups:
            nt = mat.node_tree
            if nt is None:
                continue
            for node in nt.nodes:
                im = getattr(node, "image", None)
                if (im is not None and im.get("bp_baked_disk_image")
                        and im.packed_file is None and len(getattr(im, "packed_files", ())) == 0):
                    raw_fp = im.filepath_raw or im.filepath
                    if raw_fp:
                        try:
                            abs_fp = Path(bpy.path.abspath(raw_fp, library=getattr(im, "library", None)))
                        except (OSError, ValueError, TypeError):
                            abs_fp = None
                        can_reload = False
                        if abs_fp is not None:
                            if im.source == "TILED" or "<UDIM>" in abs_fp.name:
                                tile_nums = [int(t.number) for t in getattr(im, "tiles", ())] or [1001]
                                can_reload = any(
                                    abs_fp.with_name(_replace_udim_tile_number(abs_fp.name, tnum)).is_file()
                                    for tnum in tile_nums
                                )
                            else:
                                can_reload = abs_fp.is_file()
                        if can_reload:
                            try:
                                im.reload()
                            except RuntimeError:
                                pass
        raise
    else:
        for _mat, backup in mat_backups:
            if backup.name in bpy.data.materials:
                bpy.data.materials.remove(backup, do_unlink=True)
        for im in old_disk_imgs:
            if im.name in bpy.data.images and im.users == 0:
                try:
                    bpy.data.images.remove(im, do_unlink=True)
                except RuntimeError:
                    pass


@contextmanager
def _rollback_reuse_images(reuse_commit_updates):
    """Snapshot Reuse Images before commit so post-publish failures restore metadata, pack state, and pixels."""
    snaps = []
    seen_ptrs: set[int] = set()
    for r_im, _w_im, _t_cs, _r_fp, is_tiled in reuse_commit_updates:
        ptr = r_im.as_pointer()
        if ptr in seen_ptrs:
            continue
        seen_ptrs.add(ptr)
        was_packed = bool(r_im.packed_file is not None or len(getattr(r_im, "packed_files", ())) > 0)
        packed_single: bytes | None = None
        packed_tiles: dict[int, bytes] = {}
        raw_pixels: np.ndarray | None = None
        if was_packed:
            if is_tiled:
                for t in getattr(r_im, "tiles", ()):
                    pf = next(
                        (
                            p
                            for p in getattr(r_im, "packed_files", ())
                            if f".{t.number}." in (getattr(p, "filepath", "") or "")
                        ),
                        None,
                    )
                    if pf is not None and getattr(pf, "packed_file", None) is not None:
                        packed_tiles[int(t.number)] = bytes(pf.packed_file.data)
            elif r_im.packed_file is not None:
                packed_single = bytes(r_im.packed_file.data)
        elif not is_tiled and len(r_im.pixels) > 0:
            raw_pixels = np.empty(len(r_im.pixels), dtype=np.float32)
            r_im.pixels.foreach_get(raw_pixels)
        snaps.append((
            r_im,
            str(r_im.filepath_raw),
            str(r_im.colorspace_settings.name),
            str(getattr(r_im, "source", "FILE")),
            was_packed,
            is_tiled,
            packed_single,
            packed_tiles,
            raw_pixels,
        ))
    try:
        yield
    except BaseException:
        for r_im, prev_fp, prev_cs, prev_src, was_packed, is_tiled, packed_single, packed_tiles, raw_pixels in snaps:
            try:
                if r_im.packed_file is not None or len(getattr(r_im, "packed_files", ())) > 0:
                    try:
                        r_im.unpack(method="REMOVE")
                    except RuntimeError:
                        pass
                if getattr(r_im, "source", "FILE") != prev_src:
                    try:
                        r_im.source = prev_src
                    except (AttributeError, TypeError, ValueError):
                        pass
                r_im.filepath_raw = prev_fp
                r_im.colorspace_settings.name = prev_cs
                if was_packed and is_tiled and packed_tiles:
                    with tempfile.TemporaryDirectory(prefix="bp_reuse_rb_") as rb_td:
                        base_name = Path(prev_fp).name if prev_fp else "reuse.<UDIM>.png"
                        if "<UDIM>" not in base_name:
                            stem, ext = os.path.splitext(base_name)
                            base_name = f"{stem}.<UDIM>{ext or '.png'}"
                        for tnum, blob in packed_tiles.items():
                            (Path(rb_td) / _replace_udim_tile_number(base_name, tnum)).write_bytes(blob)
                        r_im.filepath_raw = str(Path(rb_td) / base_name)
                        r_im.reload()
                        r_im.pack()
                        r_im.filepath_raw = prev_fp
                elif was_packed and packed_single is not None:
                    with tempfile.TemporaryDirectory(prefix="bp_reuse_rb_") as rb_td:
                        ext = Path(prev_fp).suffix or ".png"
                        tmp_fp = Path(rb_td) / f"reuse{ext}"
                        tmp_fp.write_bytes(packed_single)
                        r_im.filepath_raw = str(tmp_fp)
                        r_im.reload()
                        r_im.pack()
                        r_im.filepath_raw = prev_fp
                elif raw_pixels is not None and len(r_im.pixels) == len(raw_pixels):
                    r_im.pixels.foreach_set(raw_pixels)
                elif prev_fp:
                    abs_prev = Path(bpy.path.abspath(prev_fp, library=getattr(r_im, "library", None)))
                    if is_tiled:
                        tile_nums = [int(t.number) for t in getattr(r_im, "tiles", ())] or [1001]
                        if any(abs_prev.with_name(_replace_udim_tile_number(abs_prev.name, t)).is_file() for t in tile_nums):
                            r_im.reload()
                            if was_packed:
                                r_im.pack()
                    elif abs_prev.is_file():
                        r_im.reload()
                        if was_packed:
                            r_im.pack()
            except (ReferenceError, RuntimeError, OSError, ValueError):
                pass
        raise


def _iter_pbr_bake(context, operator=None):
    from .baked_material_tools import procedural_slot_views

    props = get_scene_props(context)
    if props is None or props.is_baking:
        return False

    # Run non-mutating early validation BEFORE procedural_slot_views can touch/split shared meshes.
    active_obj = getattr(context, "active_object", None)
    selected_objs = list(getattr(context, "selected_objects", []))
    if active_obj is None:
        popup_message(["Select at least one mesh object to bake."], icon="INFO")
        return False
    high_to_low = bool(props.bake_make_selected_to_active)
    early_targets = [active_obj] if high_to_low else ([o for o in selected_objs if o.type == "MESH"] or [active_obj])
    renderable_cols = _collect_renderable_collection_ptrs(context.scene)
    for obj in early_targets:
        if obj.type != "MESH":
            popup_message([f"'{obj.name}' is not a mesh."], icon="ERROR")
            return False
        if not any(s.material is not None for s in obj.material_slots):
            popup_message([f"'{obj.name}' has no material assigned."], icon="ERROR")
            return False
        if not obj.data.uv_layers:
            popup_message([f"'{obj.name}' has no UV map. Unwrap before baking."], icon="ERROR")
            return False
        if not _is_object_enabled_for_render(context.scene, obj, renderable_cols):
            popup_message([f"'{obj.name}' is disabled in render."], icon="ERROR")
            return False
    if high_to_low and len([o for o in selected_objs if o.type == "MESH"]) < 2:
        popup_message(["High-to-Low Poly requires at least 2 selected mesh objects."], icon="ERROR")
        return False
    if _resolve_output_dir(context, props.bake_output_dir) is None:
        popup_message(
            ["Save your .blend file first, or set Output Folder to an absolute path."],
            title="Output Folder",
            icon="ERROR",
        )
        return False

    objects = [obj for obj in selected_objs if obj.type == "MESH"]
    if active_obj.type == "MESH":
        objects = list(dict.fromkeys([*objects, active_obj]))
    with procedural_slot_views(objects) as reassigned_objs:
        return (yield from _iter_pbr_bake_transaction(context, operator, reassigned_objs=reassigned_objs))


def _iter_pbr_bake_transaction(context, operator=None, *, reassigned_objs=None):
    """Stage all selected PBR maps and publish only after every pass succeeds."""
    from .cache_management import live_cache_evaluation
    from .node_viewer import restore_all_solo_previews

    restore_all_solo_previews()
    props = get_scene_props(context)
    if props is None or props.is_baking:
        return False

    active_obj = getattr(context, "active_object", None)
    selected_objs = list(getattr(context, "selected_objects", []))
    if active_obj is None:
        popup_message(["Select at least one mesh object to bake."], icon="INFO")
        return False

    high_to_low = bool(props.bake_make_selected_to_active)
    target_objs = [active_obj] if high_to_low else ([o for o in selected_objs if o.type == "MESH"] or [active_obj])

    renderable_cols = _collect_renderable_collection_ptrs(context.scene)
    for obj in target_objs:
        if obj.type != "MESH":
            popup_message([f"'{obj.name}' is not a mesh."], icon="ERROR")
            return False
        if not any(s.material is not None for s in obj.material_slots):
            popup_message([f"'{obj.name}' has no material assigned."], icon="ERROR")
            return False
        if not obj.data.uv_layers:
            popup_message([f"'{obj.name}' has no UV map. Unwrap before baking."], icon="ERROR")
            return False
        if not _is_object_enabled_for_render(context.scene, obj, renderable_cols):
            popup_message([f"'{obj.name}' is disabled in render."], icon="ERROR")
            return False

    if high_to_low and len([o for o in selected_objs if o.type == "MESH"]) < 2:
        popup_message(["High-to-Low Poly requires at least 2 selected mesh objects."], icon="ERROR")
        return False

    out_dir = _resolve_output_dir(context, props.bake_output_dir)
    if out_dir is None:
        popup_message(
            ["Save your .blend file first, or set Output Folder to an absolute path."],
            title="Output Folder",
            icon="ERROR",
        )
        return False

    all_involved = list({*target_objs, *(selected_objs if high_to_low else [])})
    source_objs = [o for o in selected_objs if o != active_obj and o.type == "MESH"] if high_to_low else None
    base_res = int(props.map_size)
    gray_res = max(256, base_res // 2) if props.bake_half_res_grayscale else base_res
    fmt = props.bake_image_format
    use_udim = bool(props.udim_baking)
    udim_count = int(props.udim_count)
    reuse_img = props.bake_in_image

    props.baking_error = ""
    try:
        object_plans = _preflight_validate_bake(
            target_objs,
            props,
            out_dir,
            base_res,
            gray_res,
            fmt,
            use_udim,
            udim_count,
            source_objs=source_objs,
        )
    except ValueError as exc:
        props.baking_error = str(exc)
        if operator is not None:
            operator.report({"ERROR"}, str(exc))
        popup_message([str(exc)], title="Bake Validation", icon="ERROR")
        return False

    tile_count = max(1, udim_count) if use_udim else 1
    planned_tiles = set(range(1001, 1001 + tile_count)) if use_udim else None
    staged_commits: list[tuple[Path, Path]] = []
    reuse_work_links: dict[int, tuple[bpy.types.Image, bpy.types.Image, str]] = {}
    reuse_commit_updates: list[tuple[bpy.types.Image, bpy.types.Image, str, str, bool]] = []

    auto_assign_queue: list[
        tuple[bpy.types.Object, dict[str, Path], tuple[str, str, str, str] | None, bool]
    ] = []
    stage_dir: tempfile.TemporaryDirectory | None = None
    guard: _BakeStateGuard | None = None

    props.is_baking = True
    props.bake_loading = True
    props.bake_progress = 0.0
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        stage_dir = tempfile.TemporaryDirectory(prefix=".bp_bake_stage_", dir=str(out_dir))
        with ExitStack() as publication:
            with (
                _BakeStateGuard(context, all_involved, props, restore_workspace_on_exit=False) as g,
                live_cache_evaluation(all_involved, props.bake_eval_live_caches),
            ):
                guard = g

                # Validate shader graphs on source objects (High-to-Low) or target objects before baking
                val_objs = list(source_objs or ()) if high_to_low else list(target_objs)
                seen_val_mats: set[bpy.types.Material] = set()
                for v_obj in val_objs:
                    for slot in v_obj.material_slots:
                        s_mat = slot.material
                        if s_mat is not None and s_mat.node_tree is not None and s_mat not in seen_val_mats:
                            seen_val_mats.add(s_mat)
                            _validate_shader_for_bake(s_mat.node_tree)

                step_count = 0
                for plan in object_plans.values():
                    enabled = {entry[0] for entry in plan.emit_passes}
                    if plan.embed_alpha_in_color:
                        enabled.add("Alpha")
                        step_count += tile_count if use_udim else 1
                    step_count += len(enabled | plan.orm_needed_keys)
                    if plan.pack_key:
                        step_count += tile_count if use_udim else 1
                if props.bake_precache_ao_bevel and not high_to_low:
                    memo = {}
                    for obj in target_objs:
                        active_ch = _plan_active_bake_channels(object_plans[obj.name])
                        materials = {slot.material for slot in obj.material_slots if slot.material}
                        for mat in materials:
                            output = _find_active_output(mat.node_tree)
                            if output is not None:
                                step_count += sum(
                                    bool(downstream) for _, _, downstream in
                                    _collect_reachable_ao_group_outputs(
                                        mat.node_tree, output, ao_memo=memo, active_channels=active_ch
                                    )
                                )
                yield step_count

                for obj_idx, obj in enumerate(target_objs):
                    plan = object_plans[obj.name]
                    base_res, gray_res = plan.base_res, plan.gray_res
                    orm_channels: tuple[str, str, str, str] | None = plan.pack_channels if plan.pack_key else None
                    orm_needed_keys = plan.orm_needed_keys
                    slot_idx = obj.active_material_index if obj.material_slots else 0
                    proc_mat = _get_source_material(obj, slot_idx)
                    mat_name = proc_mat.name if proc_mat is not None else "Mat"
                    route_objs = source_objs if high_to_low else [obj]
                    obj_stage_dir = Path(stage_dir.name) / f"obj_{obj_idx}"
                    obj_stage_dir.mkdir(parents=True, exist_ok=True)

                    def _resolve_out_fp(mkey: str, res_val: int, ext_s: str, owner_key: str | None = None) -> Path:
                        cached_fp = plan.resolved_paths.get(owner_key or mkey)
                        if cached_fp is not None:
                            return cached_fp
                        protected_paths = _collect_other_baked_paths(
                            obj, slot_idx, proc_mat, current_map_key=(owner_key or mkey)
                        )
                        return _resolve_non_colliding_filepath(
                            out_dir,
                            props.bake_name_template,
                            obj.name,
                            mat_name,
                            mkey,
                            res_val,
                            ext_s,
                            use_udim,
                            tile_count,
                            protected_paths,
                            slot_idx,
                        )

                    def _stage_and_queue(
                        img: bpy.types.Image,
                        final_fp: Path,
                        fmt_val: str,
                        is_data_val: bool,
                        is_gray_val: bool,
                        is_norm_val: bool,
                        has_alpha: bool = False,
                    ) -> tuple[Path, Path]:
                        staged_target = obj_stage_dir / final_fp.name
                        img_is_tiled = bool(use_udim and (img.source == "TILED" or len(getattr(img, "tiles", ())) > 1))
                        staged_saved = save_image_configured(
                            img,
                            staged_target,
                            fmt_val,
                            is_data_val,
                            is_gray_val,
                            is_norm_val,
                            props,
                            allowed_tiles=(planned_tiles if img_is_tiled else None),
                            has_alpha=has_alpha,
                        )
                        if img_is_tiled:
                            final_udim = (
                                final_fp
                                if "<UDIM>" in final_fp.name
                                else final_fp.with_name(f"{final_fp.stem}.<UDIM>{final_fp.suffix}")
                            )
                            for tnum in sorted(planned_tiles or {1001}):
                                s_tile = staged_saved.with_name(_replace_udim_tile_number(staged_saved.name, tnum))
                                d_tile = final_udim.with_name(_replace_udim_tile_number(final_udim.name, tnum))
                                if s_tile.exists():
                                    staged_commits.append((s_tile, d_tile))
                            final_saved = final_udim.with_name(_replace_udim_tile_number(final_udim.name, 1001))
                        else:
                            final_saved = final_fp
                            if staged_saved.exists():
                                staged_commits.append((staged_saved, final_saved))
                        if img.as_pointer() in reuse_work_links:
                            r_orig, r_work, r_cs = reuse_work_links[img.as_pointer()]
                            target_fp = str(final_udim) if img_is_tiled else str(final_saved)
                            reuse_commit_updates.append((r_orig, r_work, r_cs, target_fp, img_is_tiled))
                        return final_saved, staged_saved

                    img_nodes: list[tuple[bpy.types.NodeTree, bpy.types.ShaderNodeTexImage]] = []
                    seen_slot_mats: set[bpy.types.Material] = set()
                    for slot in obj.material_slots:
                        mat = slot.material
                        if mat is None or mat.node_tree is None or mat in seen_slot_mats:
                            continue
                        seen_slot_mats.add(mat)
                        nt = mat.node_tree
                        tn = nt.nodes.new("ShaderNodeTexImage")
                        tn.name = "#bp_temp_bake_target"
                        guard.temp_nodes.append((nt, tn))
                        img_nodes.append((nt, tn))

                    if not img_nodes:
                        continue

                    if not high_to_low:
                        for o in context.selected_objects:
                            o.select_set(False)
                        obj.select_set(True)
                        context.view_layer.objects.active = obj

                    tmp_orm_ctx: tempfile.TemporaryDirectory | None = None
                    baked_maps: dict[str, bpy.types.Image] = {}
                    baked_map_sizes: dict[str, int] = {}
                    baked_files: dict[str, Path] = {}
                    staged_files: dict[str, Path] = {}
                    orm_internal_files: dict[str, Path] = {}

                    def _release_if_safe(im: bpy.types.Image | None) -> None:
                        if im is None:
                            return
                        try:
                            if im.as_pointer() in reuse_work_links:
                                return
                        except ReferenceError:
                            return
                        guard.release_temp_image(im)

                    try:
                        # Optional 1-pass pre-cache of AO/Bevel procedural masks (isolated per object; skipped in High-to-Low)
                        if props.bake_precache_ao_bevel and not high_to_low:
                            for label in _iter_precache_ao_bevel_masks(
                                guard,
                                obj,
                                img_nodes,
                                gray_res,
                                props.bake_samples_ao,
                                use_udim=use_udim,
                                udim_count=tile_count,
                                active_channels=_plan_active_bake_channels(plan),
                            ):
                                yield _BakeStep(obj.name, label)

                        def _acquire_target_image(
                            img_name: str,
                            res: int,
                            is_data: bool,
                            use_float: bool,
                            alpha: bool = False,
                        ) -> bpy.types.Image:
                            if reuse_img is not None:
                                work_img, target_cspace = _create_reuse_work_copy(
                                    reuse_img,
                                    is_data=is_data,
                                    use_float=use_float,
                                    use_udim=use_udim,
                                    udim_count=tile_count,
                                    expected_res=res,
                                    guard=guard,
                                )
                                reuse_work_links[work_img.as_pointer()] = (reuse_img, work_img, target_cspace)
                                return work_img
                            im = _create_bake_image(
                                img_name,
                                res,
                                is_data=is_data,
                                float_buffer=use_float,
                                use_udim=use_udim,
                                udim_count=tile_count,
                                reuse_existing=False,
                                alpha=alpha,
                            )
                            guard.temp_images.append(im)
                            return im

                        def _ensure_tmp_orm_dir() -> Path:
                            nonlocal tmp_orm_ctx
                            if tmp_orm_ctx is None:
                                tmp_orm_ctx = tempfile.TemporaryDirectory()
                            return Path(tmp_orm_ctx.name)

                        def _run_emit_map(
                            map_key: str,
                            res: int,
                            is_data: bool,
                            is_gray: bool,
                            is_height: bool = False,
                            save_to_disk: bool = True,
                            has_alpha: bool = False,
                        ):
                            context.scene.cycles.samples = props.bake_samples_data
                            img_name = f"{obj.name}_{res}px_{map_key}"
                            if use_udim:
                                img_name = f"{img_name}.<UDIM>"
                            use_float = bool(
                                fmt == "OPEN_EXR"
                                or map_key in {"EmissionColor", "EmissionStrength"}
                                or (is_height and props.bake_normal_16bit)
                            )
                            img = _acquire_target_image(
                                img_name, res, is_data=is_data, use_float=use_float, alpha=has_alpha
                            )
                            _route_channel_for_emit(guard, route_objs, map_key)
                            for nt, tn in img_nodes:
                                tn.image = img
                                nt.nodes.active = tn
                            bpy.ops.object.bake(type="EMIT")
                            guard.restore_material_surfaces(only_dirty=True)
                            yield _BakeStep(obj.name, map_key)

                            baked_map_sizes[map_key] = int(res)
                            if save_to_disk:
                                _, ext = _format_extension(fmt, is_height, has_alpha=has_alpha)
                                out_fp = _resolve_out_fp(map_key, res, ext)
                                final_fp, staged_fp = _stage_and_queue(
                                    img, out_fp, fmt, is_data, is_gray, is_height, has_alpha=has_alpha
                                )
                                baked_files[map_key] = final_fp
                                staged_files[map_key] = staged_fp
                                if use_udim or (map_key not in orm_needed_keys):
                                    _release_if_safe(img)
                                    return None
                                baked_maps[map_key] = img
                                return img
                            elif use_udim:
                                orm_internal_files[map_key] = _save_udim_raw_internal(
                                    img,
                                    _ensure_tmp_orm_dir() / f"__bp_orm_internal_{map_key}",
                                    allowed_tiles=planned_tiles,
                                )
                                _release_if_safe(img)
                                return None
                            baked_maps[map_key] = img
                            return img

                        if plan.embed_alpha_in_color:
                            props.bake_message = f"{obj.name}: Color + Alpha (RGBA)"
                            col_im = yield from _run_emit_map("Color", base_res, is_data=False, is_gray=False, save_to_disk=False)
                            alp_im = yield from _run_emit_map("Alpha", base_res, is_data=True, is_gray=True, save_to_disk=False)
                            _, c_ext = _format_extension(fmt, False, has_alpha=True)
                            col_out_fp = _resolve_out_fp("Color", base_res, c_ext)
                            linear_cs = _resolve_linear_colorspace()

                            if use_udim:
                                c_udim_base = (
                                    col_out_fp
                                    if "<UDIM>" in col_out_fp.name
                                    else col_out_fp.with_name(f"{col_out_fp.stem}.<UDIM>{col_out_fp.suffix}")
                                )
                                col_1001_fp: Path | None = None
                                col_src_1001 = orm_internal_files.get("Color")
                                alp_src_1001 = orm_internal_files.get("Alpha")
                                for t_idx in range(tile_count):
                                    tnum = 1001 + t_idx
                                    comp_arr = np.zeros((base_res, base_res, 4), dtype=np.float32)
                                    comp_arr[:, :, 3] = 1.0
                                    if col_src_1001 is not None:
                                        c_tfp = col_src_1001.with_name(_replace_udim_tile_number(col_src_1001.name, tnum))
                                        if c_tfp.exists():
                                            c_tim = bpy.data.images.load(str(c_tfp), check_existing=False)
                                            try:
                                                c_tim.colorspace_settings.name = (
                                                    linear_cs if c_tfp.suffix.lower() == ".exr" else "sRGB"
                                                )
                                                cw, ch_h = c_tim.size[0], c_tim.size[1]
                                                if cw == base_res and ch_h == base_res:
                                                    cbuf = np.empty(cw * ch_h * 4, dtype=np.float32)
                                                    c_tim.pixels.foreach_get(cbuf)
                                                    comp_arr[:, :, :3] = cbuf.reshape((ch_h, cw, 4))[:, :, :3]
                                                    del cbuf
                                            finally:
                                                bpy.data.images.remove(c_tim, do_unlink=True)
                                    if alp_src_1001 is not None:
                                        a_tfp = alp_src_1001.with_name(_replace_udim_tile_number(alp_src_1001.name, tnum))
                                        if a_tfp.exists():
                                            a_tim = bpy.data.images.load(str(a_tfp), check_existing=False)
                                            try:
                                                a_tim.colorspace_settings.name = "Non-Color"
                                                aw, ah = a_tim.size[0], a_tim.size[1]
                                                if aw > 0 and ah > 0:
                                                    abuf = np.empty(aw * ah * 4, dtype=np.float32)
                                                    a_tim.pixels.foreach_get(abuf)
                                                    alpha_2d = abuf.reshape((ah, aw, 4))[:, :, 0]
                                                    comp_arr[:, :, 3] = np.clip(
                                                        _resample_channel(alpha_2d, base_res, base_res), 0.0, 1.0
                                                    )
                                                    del alpha_2d, abuf
                                            finally:
                                                bpy.data.images.remove(a_tim, do_unlink=True)

                                    rgba_tile = _create_bake_image(
                                        f"{obj.name}_{base_res}px_ColorRGBA.{tnum}",
                                        base_res,
                                        is_data=False,
                                        float_buffer=(fmt == "OPEN_EXR"),
                                        use_udim=False,
                                        udim_count=1,
                                        reuse_existing=False,
                                        alpha=True,
                                    )
                                    guard.temp_images.append(rgba_tile)
                                    rgba_tile.pixels.foreach_set(comp_arr.ravel())
                                    del comp_arr
                                    tile_out = c_udim_base.with_name(_replace_udim_tile_number(c_udim_base.name, tnum))
                                    saved_tile, _ = _stage_and_queue(
                                        rgba_tile, tile_out, fmt, False, False, False, has_alpha=True
                                    )
                                    _release_if_safe(rgba_tile)
                                    if tnum == 1001:
                                        col_1001_fp = saved_tile
                                    yield _BakeStep(obj.name, f"Pack Color + Alpha {tnum}")
                                if col_1001_fp is not None:
                                    baked_files["Color"] = col_1001_fp
                                baked_map_sizes["Color"] = base_res
                            else:
                                cbuf = np.empty(base_res * base_res * 4, dtype=np.float32)
                                col_im.pixels.foreach_get(cbuf)
                                comp_arr = cbuf.reshape((base_res, base_res, 4))
                                abuf = np.empty(base_res * base_res * 4, dtype=np.float32)
                                alp_im.pixels.foreach_get(abuf)
                                alpha_2d = abuf.reshape((base_res, base_res, 4))[:, :, 0]
                                comp_arr[:, :, 3] = np.clip(alpha_2d, 0.0, 1.0)
                                del alpha_2d, abuf
                                _release_if_safe(col_im)
                                baked_maps.pop("Color", None)
                                if "Alpha" not in orm_needed_keys:
                                    _release_if_safe(alp_im)
                                    baked_maps.pop("Alpha", None)

                                rgba_col_im = _create_bake_image(
                                    f"{obj.name}_{base_res}px_ColorRGBA",
                                    base_res,
                                    is_data=False,
                                    float_buffer=(fmt == "OPEN_EXR"),
                                    use_udim=False,
                                    udim_count=1,
                                    reuse_existing=False,
                                    alpha=True,
                                )
                                guard.temp_images.append(rgba_col_im)
                                rgba_col_im.pixels.foreach_set(cbuf)
                                del comp_arr, cbuf
                                final_fp, staged_fp = _stage_and_queue(
                                    rgba_col_im, col_out_fp, fmt, False, False, False, has_alpha=True
                                )
                                _release_if_safe(rgba_col_im)
                                baked_map_sizes["Color"] = base_res
                                baked_files["Color"] = final_fp
                                staged_files["Color"] = staged_fp
                                yield _BakeStep(obj.name, "Pack Color + Alpha")
                        else:
                            if plan.need_color:
                                props.bake_message = f"{obj.name}: Color"
                                yield from _run_emit_map("Color", base_res, is_data=False, is_gray=False)

                            if plan.save_standalone_alpha or "Alpha" in orm_needed_keys:
                                props.bake_message = f"{obj.name}: Alpha"
                                yield from _run_emit_map(
                                    "Alpha",
                                    gray_res,
                                    is_data=True,
                                    is_gray=True,
                                    save_to_disk=bool(plan.save_standalone_alpha),
                                )

                        if props.bake_make_roughness or "Roughness" in orm_needed_keys:
                            props.bake_message = f"{obj.name}: Roughness"
                            yield from _run_emit_map(
                                "Roughness", gray_res, is_data=True, is_gray=True, save_to_disk=bool(props.bake_make_roughness)
                            )

                        if props.bake_make_metallic or "Metallic" in orm_needed_keys:
                            props.bake_message = f"{obj.name}: Metallic"
                            yield from _run_emit_map(
                                "Metallic", gray_res, is_data=True, is_gray=True, save_to_disk=bool(props.bake_make_metallic)
                            )

                        if props.bake_make_height or "Height" in orm_needed_keys:
                            props.bake_message = f"{obj.name}: Height"
                            yield from _run_emit_map(
                                "Height",
                                base_res,
                                is_data=True,
                                is_gray=True,
                                is_height=True,
                                save_to_disk=bool(props.bake_make_height),
                            )

                        if plan.need_emission:
                            props.bake_message = f"{obj.name}: Emission"
                            yield from _run_emit_map("EmissionColor", base_res, is_data=False, is_gray=False)
                            yield from _run_emit_map("EmissionStrength", gray_res, is_data=True, is_gray=True)
                        elif "EmissionStrength" in orm_needed_keys:
                            props.bake_message = f"{obj.name}: Emission Strength (ORM)"
                            yield from _run_emit_map("EmissionStrength", gray_res, is_data=True, is_gray=True, save_to_disk=False)

                        if props.bake_make_ao or "AO" in orm_needed_keys:
                            props.bake_message = f"{obj.name}: AO"
                            context.scene.cycles.samples = props.bake_samples_ao
                            if props.bake_denoise_ao:
                                context.scene.cycles.use_denoising = True
                            ao_name = f"{obj.name}_{gray_res}px_AO"
                            ao_img = _acquire_target_image(
                                ao_name,
                                gray_res,
                                is_data=True,
                                use_float=(fmt == "OPEN_EXR"),
                            )
                            for nt, tn in img_nodes:
                                tn.image = ao_img
                                nt.nodes.active = tn
                            bpy.ops.object.bake(type="AO")
                            context.scene.cycles.use_denoising = False
                            yield _BakeStep(obj.name, "AO")
                            baked_map_sizes["AO"] = gray_res
                            _, ext = _format_extension(fmt, False)
                            if props.bake_make_ao:
                                ao_fp = _resolve_out_fp("AO", gray_res, ext)
                                final_ao_fp, staged_ao_fp = _stage_and_queue(
                                    ao_img, ao_fp, fmt, True, True, False
                                )
                                baked_files["AO"] = final_ao_fp
                                staged_files["AO"] = staged_ao_fp
                                if use_udim or ("AO" not in orm_needed_keys):
                                    _release_if_safe(ao_img)
                                else:
                                    baked_maps["AO"] = ao_img
                            elif use_udim:
                                orm_internal_files["AO"] = _save_udim_raw_internal(
                                    ao_img,
                                    _ensure_tmp_orm_dir() / "__bp_orm_internal_AO",
                                    allowed_tiles=planned_tiles,
                                )
                                _release_if_safe(ao_img)
                            else:
                                baked_maps["AO"] = ao_img

                        # Normal OpenGL & DirectX (always tangent space matching ShaderNodeNormalMap)
                        if props.bake_make_normal or props.bake_normal_directx:
                            props.bake_message = f"{obj.name}: Normal"
                            context.scene.cycles.samples = props.bake_samples_data
                            only_dx = props.bake_normal_directx and not props.bake_make_normal
                            context.scene.render.bake.normal_space = "TANGENT"
                            context.scene.render.bake.normal_r = "POS_X"
                            context.scene.render.bake.normal_g = "NEG_Y" if only_dx else "POS_Y"
                            context.scene.render.bake.normal_b = "POS_Z"

                            primary_key = "NDirectX" if only_dx else "Normal"
                            n_name = f"{obj.name}_{base_res}px_{primary_key}"
                            need_dx_after = bool(props.bake_make_normal and props.bake_normal_directx)
                            use_float_norm = bool(fmt == "OPEN_EXR" or props.bake_normal_16bit)
                            n_img = _acquire_target_image(
                                n_name,
                                base_res,
                                is_data=True,
                                use_float=use_float_norm,
                            )
                            bevel = props.bake_bevel_normal and not high_to_low
                            if bevel:
                                context.scene.cycles.samples = max(props.bake_samples_data, props.bake_bevel_samples)
                            if props.bake_normal_isolate or bevel:
                                _isolate_normal_shader(guard, route_objs, bevel=bevel)

                            try:
                                for nt, tn in img_nodes:
                                    tn.image = n_img
                                    nt.nodes.active = tn
                                bpy.ops.object.bake(type="NORMAL")
                                guard.restore_material_surfaces(only_dirty=True)
                                yield _BakeStep(obj.name, primary_key)

                                _, n_ext = _format_extension(fmt, True)
                                n_out_fp = _resolve_out_fp(primary_key, base_res, n_ext)
                                n_fp, n_staged_fp = _stage_and_queue(n_img, n_out_fp, fmt, True, False, True)
                                _release_if_safe(n_img)
                                baked_map_sizes[primary_key] = base_res
                                baked_files[primary_key] = n_fp
                                staged_files[primary_key] = n_staged_fp

                                if need_dx_after:
                                    if props.bake_normal_isolate or bevel:
                                        _isolate_normal_shader(guard, route_objs, bevel=bevel)
                                    context.scene.render.bake.normal_g = "NEG_Y"
                                    dx_out_fp = _resolve_out_fp("NDirectX", base_res, n_ext)
                                    dx_img = _create_bake_image(
                                        f"{obj.name}_{base_res}px_NDirectX",
                                        base_res,
                                        is_data=True,
                                        float_buffer=use_float_norm,
                                        use_udim=use_udim,
                                        udim_count=tile_count,
                                        reuse_existing=False,
                                    )
                                    guard.temp_images.append(dx_img)
                                    for nt, tn in img_nodes:
                                        tn.image = dx_img
                                        nt.nodes.active = tn
                                    bpy.ops.object.bake(type="NORMAL")
                                    guard.restore_material_surfaces(only_dirty=True)
                                    yield _BakeStep(obj.name, "NDirectX")
                                    dx_fp, dx_staged_fp = _stage_and_queue(dx_img, dx_out_fp, fmt, True, False, True)
                                    _release_if_safe(dx_img)
                                    baked_map_sizes["NDirectX"] = base_res
                                    baked_files["NDirectX"] = dx_fp
                                    staged_files["NDirectX"] = dx_staged_fp
                            finally:
                                guard.restore_material_surfaces(only_dirty=True)

                        # Instant NumPy ORM / MaskMap Channel Packing (4-channel RGBA + UDIM aware)
                        if plan.pack_key:
                            ch_specs = list(zip(("R", "G", "B", "A"), plan.pack_channels))
                            pack_key = plan.pack_key
                            pack_has_alpha = plan.pack_has_alpha
                            pack_res = plan.pack_res
                            for _lbl, ch in ch_specs:
                                mkey = _ORM_KEY_LOOKUP.get(ch)
                                if mkey and baked_map_sizes.get(mkey) == base_res:
                                    pack_res = base_res
                                    break
                            _, p_ext = _format_extension(fmt, False, has_alpha=pack_has_alpha)
                            p_base = _resolve_out_fp(pack_key, pack_res, p_ext, owner_key="ORM")

                            if use_udim:
                                orm_1001_fp: Path | None = None
                                for t_idx in range(tile_count):
                                    tnum = 1001 + t_idx
                                    orm_arr = np.zeros((pack_res, pack_res, 4), dtype=np.float32)
                                    orm_arr[:, :, 3] = 1.0
                                    tile_gray_cache: dict[Path, np.ndarray] = {}
                                    for idx, (_lbl, ch) in enumerate(ch_specs):
                                        mkey = _ORM_KEY_LOOKUP.get(ch)
                                        src_1001 = (staged_files.get(mkey) or orm_internal_files.get(mkey)) if mkey else None
                                        if src_1001 is None:
                                            continue
                                        tile_src_fp = src_1001.with_name(_replace_udim_tile_number(src_1001.name, tnum))
                                        if not tile_src_fp.exists():
                                            continue
                                        vals = tile_gray_cache.get(tile_src_fp)
                                        if vals is None:
                                            ch_im = bpy.data.images.load(str(tile_src_fp), check_existing=False)
                                            try:
                                                ch_im.colorspace_settings.name = "Non-Color"
                                                sw, sh = ch_im.size[0], ch_im.size[1]
                                                if sw > 0 and sh > 0:
                                                    sbuf = np.empty(sw * sh * 4, dtype=np.float32)
                                                    ch_im.pixels.foreach_get(sbuf)
                                                    gray_2d = sbuf.reshape((sh, sw, 4))[:, :, 0]
                                                    vals = _resample_channel(gray_2d, pack_res, pack_res).copy()
                                                    del gray_2d, sbuf
                                                    tile_gray_cache[tile_src_fp] = vals
                                            finally:
                                                bpy.data.images.remove(ch_im, do_unlink=True)
                                        if vals is None:
                                            continue
                                        if ch == "smoothness":
                                            orm_arr[:, :, idx] = np.clip(1.0 - vals, 0.0, 1.0)
                                        else:
                                            orm_arr[:, :, idx] = vals
                                    tile_gray_cache.clear()
                                    vals = None

                                    orm_tile_img = _create_bake_image(
                                        f"{obj.name}_{pack_res}px_{pack_key}.{tnum}",
                                        pack_res,
                                        is_data=True,
                                        float_buffer=(fmt == "OPEN_EXR"),
                                        use_udim=False,
                                        udim_count=1,
                                        reuse_existing=False,
                                        alpha=pack_has_alpha,
                                    )
                                    guard.temp_images.append(orm_tile_img)
                                    orm_tile_img.pixels.foreach_set(orm_arr.ravel())
                                    del orm_arr
                                    tile_out = p_base.with_name(f"{p_base.stem}.{tnum}{p_base.suffix}")
                                    saved_tile, _ = _stage_and_queue(
                                        orm_tile_img, tile_out, fmt, True, False, False, has_alpha=pack_has_alpha
                                    )
                                    _release_if_safe(orm_tile_img)
                                    if tnum == 1001:
                                        orm_1001_fp = saved_tile
                                    yield _BakeStep(obj.name, f"Pack {pack_key} {tnum}")
                                if orm_1001_fp is not None:
                                    baked_files["ORM"] = orm_1001_fp
                            else:
                                orm_arr = np.zeros((pack_res, pack_res, 4), dtype=np.float32)
                                orm_arr[:, :, 3] = 1.0
                                for idx, (_lbl, ch) in enumerate(ch_specs):
                                    mkey = _ORM_KEY_LOOKUP.get(ch)
                                    src_im = baked_maps.get(mkey) if mkey else None
                                    if src_im is None:
                                        continue
                                    sw, sh = src_im.size[0], src_im.size[1]
                                    sbuf = np.empty(sw * sh * 4, dtype=np.float32)
                                    src_im.pixels.foreach_get(sbuf)
                                    gray_2d = sbuf.reshape((sh, sw, 4))[:, :, 0]
                                    vals = _resample_channel(gray_2d, pack_res, pack_res)
                                    if ch == "smoothness":
                                        orm_arr[:, :, idx] = np.clip(1.0 - vals, 0.0, 1.0)
                                    else:
                                        orm_arr[:, :, idx] = vals
                                    del vals, gray_2d, sbuf

                                for _rem_im in list(baked_maps.values()):
                                    _release_if_safe(_rem_im)
                                baked_maps.clear()

                                orm_name = f"{obj.name}_{pack_res}px_{pack_key}"
                                orm_img = _create_bake_image(
                                    orm_name,
                                    pack_res,
                                    is_data=True,
                                    float_buffer=(fmt == "OPEN_EXR"),
                                    use_udim=False,
                                    udim_count=1,
                                    reuse_existing=False,
                                    alpha=pack_has_alpha,
                                )
                                guard.temp_images.append(orm_img)
                                orm_img.pixels.foreach_set(orm_arr.ravel())
                                del orm_arr
                                orm_fp, _ = _stage_and_queue(
                                    orm_img, p_base, fmt, True, False, False, has_alpha=pack_has_alpha
                                )
                                _release_if_safe(orm_img)
                                baked_files["ORM"] = orm_fp
                                yield _BakeStep(obj.name, f"Pack {pack_key}")

                        if props.bake_auto_set and baked_files:
                            auto_assign_queue.append((obj, baked_files, orm_channels, plan.embed_alpha_in_color))
                    finally:
                        for _rem_im in list(baked_maps.values()):
                            _release_if_safe(_rem_im)
                        baked_maps.clear()
                        guard.restore_swapped_links()
                        if tmp_orm_ctx is not None:
                            tmp_orm_ctx.cleanup()

                # Atomic commit: publish all staged outputs ONLY after every object succeeded, and copy
                # Reuse Image work buffers back BEFORE _BakeStateGuard.__exit__ frees temp_images.
                yield _BAKE_READY
                publication.enter_context(
                    _rollback_baked_assignments(auto_assign_queue, temp_slot_swaps=guard.temp_slot_swaps)
                )
                publication.enter_context(_rollback_reuse_images(reuse_commit_updates))
                publication.enter_context(_published_bake_files(staged_commits))
                for r_im, w_im, t_cs, r_fp, is_tiled in reuse_commit_updates:
                    was_packed = bool(
                        r_im.packed_file is not None
                        or len(getattr(r_im, "packed_files", ())) > 0
                    )
                    if is_tiled:
                        if was_packed:
                            r_im.unpack(method="REMOVE")
                        r_im.filepath_raw = r_fp
                        r_im.colorspace_settings.name = t_cs
                        r_im.reload()
                        if was_packed:
                            r_im.pack()
                    elif was_packed:
                        r_im.unpack(method="REMOVE")
                        if getattr(r_im, "source", "FILE") == "GENERATED":
                            r_im.source = "FILE"
                        r_im.filepath_raw = r_fp
                        r_im.colorspace_settings.name = t_cs
                        r_im.reload()
                        r_im.pack()
                    else:
                        rw, rh = int(w_im.size[0]), int(w_im.size[1])
                        expected_len = rw * rh * 4
                        buf = None
                        if len(w_im.pixels) == expected_len:
                            buf = np.empty(expected_len, dtype=np.float32)
                            w_im.pixels.foreach_get(buf)
                        r_im.colorspace_settings.name = t_cs
                        if buf is not None and len(r_im.pixels) == expected_len:
                            r_im.pixels.foreach_set(buf)
                        r_im.filepath_raw = r_fp

            for a_obj, a_files, a_orm_ch, a_col_alpha in auto_assign_queue:
                _assign_baked_material(
                    a_obj,
                    a_files,
                    use_udim=use_udim,
                    udim_count=tile_count,
                    orm_channels=a_orm_ch,
                    color_has_alpha=a_col_alpha,
                    consolidate=props.bake_consolidate_slots,
                    exporter_ready=props.bake_gltf_export_ready,
                )
            if reassigned_objs is not None:
                reassigned_objs.update(a_obj.as_pointer() for a_obj, *_ in auto_assign_queue)

    except Exception as exc:
        props.baking_error = str(exc)
        if operator is not None:
            operator.report({"ERROR"}, f"Bake failed: {exc}")
        return False
    finally:
        if stage_dir is not None:
            try:
                stage_dir.cleanup()
            except OSError:
                pass
        if guard is not None:
            guard.restore_workspace_state()
        props.is_baking = False
        props.bake_loading = False

    if guard is not None and guard.missing_height_warning:
        warn_msg = "No Height source found (Height output, Bump.Height, or Displacement.Height); baked 0.0."
        props.bake_message = warn_msg
        if operator is not None:
            operator.report({"WARNING"}, warn_msg)

    if operator is not None:
        operator.report({"INFO"}, f"Baked PBR maps saved to {out_dir}")
    return True


def _load_baked_image_from_disk(
    fp: Path,
    cspace: str,
    use_udim: bool = False,
    udim_count: int = 1,
    force_reload: bool = True,
    alpha_mode: str | None = None,
) -> bpy.types.Image | None:
    """Load or selectively reload an addon-owned baked image without clobbering untouched dirty edits."""
    if not fp.exists():
        return None
    norm_fp = os.path.normcase(os.path.abspath(str(fp)))
    want_tiled = bool(use_udim)
    tile_count = max(1, int(udim_count)) if want_tiled else 1
    accepted_fps = {norm_fp}
    if want_tiled:
        accepted_fps.add(os.path.normcase(os.path.abspath(str(fp.with_name(_replace_udim_tile_number(fp.name, "<UDIM>"))))))
    expected_tiles = {1001 + i for i in range(tile_count)} if want_tiled else set()
    for existing in bpy.data.images:
        if not existing.get("bp_baked_disk_image"):
            continue
        raw_fp = existing.filepath_raw or existing.filepath
        if not raw_fp:
            continue
        try:
            ex_fp = os.path.normcase(os.path.abspath(bpy.path.abspath(raw_fp, library=getattr(existing, "library", None))))
        except (OSError, ValueError, TypeError):
            continue
        if ex_fp not in accepted_fps:
            continue
        if (existing.source == "TILED") != want_tiled:
            continue
        if existing.colorspace_settings.name != cspace:
            continue
        if want_tiled and {t.number for t in existing.tiles} != expected_tiles:
            continue
        if not force_reload:
            if alpha_mode is not None and hasattr(existing, "alpha_mode"):
                existing.alpha_mode = alpha_mode
            return existing
        if getattr(existing, "is_dirty", False) and existing.users > 0:
            continue
        existing.reload()
        if alpha_mode is not None and hasattr(existing, "alpha_mode"):
            existing.alpha_mode = alpha_mode
        return existing

    img = bpy.data.images.load(str(fp), check_existing=False)
    if want_tiled:
        img.source = "TILED"
        for i in range(1, tile_count):
            tnum = 1001 + i
            if not any(t.number == tnum for t in img.tiles):
                img.tiles.new(tile_number=tnum)
        img.reload()
    img.colorspace_settings.name = cspace
    if alpha_mode is not None and hasattr(img, "alpha_mode"):
        img.alpha_mode = alpha_mode
    img["bp_baked_disk_image"] = True
    return img


def _resolve_linear_colorspace() -> str:
    """Return the linear color space name available in the active OCIO configuration."""
    enum_items = bpy.types.ColorManagedInputColorspaceSettings.bl_rna.properties["name"].enum_items
    for candidate in ("Linear Rec.709", "Linear", "scene_linear", "Non-Color"):
        if candidate in enum_items:
            return candidate
    return "Non-Color"


def _baked_mat_matches_proc(
    baked_mat,
    obj: bpy.types.Object,
    slot_idx: int,
    proc_mat: bpy.types.Material | None,
    allow_migrate: bool = True,
) -> bool:
    """Verify baked_mat belongs to (obj, slot_idx) AND matches the slot's current source procedural material."""
    if not (
        isinstance(baked_mat, bpy.types.Material)
        and baked_mat.name in bpy.data.materials
        and baked_mat.get("bp_is_baked")
        and _baked_owner_matches(baked_mat, obj, slot_idx, allow_migrate=allow_migrate)
    ):
        return False
    if proc_mat is None:
        return True
    ref = baked_mat.get("bp_proc_mat_ref")
    if isinstance(ref, bpy.types.Material):
        return ref == proc_mat
    ref_name = baked_mat.get("bp_proc_material")
    if ref_name:
        return str(ref_name) == proc_mat.name
    return False


def _find_baked_mat_for_slot_proc(
    obj: bpy.types.Object,
    slot_idx: int,
    proc_mat: bpy.types.Material | None,
    allow_migrate: bool = True,
) -> bpy.types.Material | None:
    """Locate the existing BP baked material bound specifically to (obj, slot_idx, proc_mat)."""
    cand = obj.get(f"bp_baked_mat_slot_{slot_idx}")
    if _baked_mat_matches_proc(cand, obj, slot_idx, proc_mat, allow_migrate=allow_migrate):
        return cand
    for m in bpy.data.materials:
        if _baked_mat_matches_proc(m, obj, slot_idx, proc_mat, allow_migrate=allow_migrate):
            return m
    return None


def _assign_baked_material(
    obj: bpy.types.Object,
    baked_files: dict[str, Path],
    use_udim: bool = False,
    udim_count: int = 1,
    orm_channels: tuple[str, ...] | None = None,
    color_has_alpha: bool = False,
    consolidate: bool = False,
    exporter_ready: bool = True,
) -> bpy.types.Material:
    """Create or update an object/slot/material-isolated PBR baked material from saved disk textures."""
    if not obj.material_slots:
        obj.data.materials.append(None)
    from .baked_material_tools import add_gltf_occlusion, can_consolidate, consolidate_slots, exporter_normal_image

    consolidate = consolidate and can_consolidate(obj)
    slot_idx = obj.active_material_index if obj.material_slots else 0
    slot = obj.material_slots[slot_idx]
    orig_mat = slot.material

    if f"bp_orig_link_slot_{slot_idx}" not in obj:
        obj[f"bp_orig_link_slot_{slot_idx}"] = slot.link

    proc_mat: bpy.types.Material | None = None
    if orig_mat is not None:
        if orig_mat.get("bp_is_baked"):
            cand_proc = orig_mat.get("bp_proc_mat_ref")
            if isinstance(cand_proc, bpy.types.Material) and cand_proc.name in bpy.data.materials:
                proc_mat = cand_proc
            elif orig_mat.get("bp_proc_material"):
                proc_mat = bpy.data.materials.get(str(orig_mat["bp_proc_material"]))
            if proc_mat is None:
                cand_slot = obj.get(f"bp_proc_mat_slot_{slot_idx}")
                if isinstance(cand_slot, bpy.types.Material) and cand_slot.name in bpy.data.materials:
                    proc_mat = cand_slot
        else:
            proc_mat = orig_mat

    # Bug #55: Never reuse a baked material generated from a DIFFERENT source material in this slot
    baked_mat = _find_baked_mat_for_slot_proc(obj, slot_idx, proc_mat)

    if baked_mat is None:
        base_name = proc_mat.name if proc_mat is not None else (orig_mat.name if orig_mat is not None else obj.name)
        baked_mat = bpy.data.materials.new(name=f"{base_name}_{obj.name}_Baked")

    baked_mat["bp_is_baked"] = True
    baked_mat["bp_owner_obj"] = obj.name
    baked_mat["bp_owner_obj_ref"] = obj
    baked_mat["bp_owner_slot"] = slot_idx
    if proc_mat is not None:
        baked_mat["bp_proc_mat_ref"] = proc_mat
        baked_mat["bp_proc_material"] = proc_mat.name
        obj[f"bp_proc_mat_slot_{slot_idx}"] = proc_mat
        if hasattr(proc_mat, "surface_render_method") and hasattr(baked_mat, "surface_render_method"):
            try:
                baked_mat.surface_render_method = proc_mat.surface_render_method
            except (AttributeError, TypeError, ValueError):
                pass
    obj[f"bp_baked_mat_slot_{slot_idx}"] = baked_mat
    if orm_channels is not None and "ORM" in baked_files:
        baked_mat["bp_orm_channels"] = ",".join(orm_channels)

    # Bug #36: Merge previously baked maps on the same baked material so sequential partial bakes accumulate cleanly
    if "Normal" in baked_files and "NDirectX" not in baked_files and "bp_baked_file_NDirectX" in baked_mat:
        del baked_mat["bp_baked_file_NDirectX"]
    elif "NDirectX" in baked_files and "Normal" not in baked_files and "bp_baked_file_Normal" in baked_mat:
        del baked_mat["bp_baked_file_Normal"]

    # Bug #143: Clear superseded prior-format channel maps when switching between loose, Color.Alpha, and ORM packing.
    if "Color" in baked_files and color_has_alpha and "Alpha" not in baked_files:
        if "bp_baked_file_Alpha" in baked_mat:
            del baked_mat["bp_baked_file_Alpha"]
        if "bp_orm_channels" in baked_mat and "ORM" not in baked_files:
            orm_parts = [c for c in str(baked_mat["bp_orm_channels"]).split(",") if c]
            if "alpha" in orm_parts:
                baked_mat["bp_orm_channels"] = ",".join("none" if c == "alpha" else c for c in orm_parts)
    if "ORM" in baked_files and orm_channels is not None:
        orm_packed_keys = {
            "metallic": "Metallic",
            "roughness": "Roughness",
            "smoothness": "Roughness",
            "alpha": "Alpha",
            "emission": "EmissionStrength",
        }
        for ch in orm_channels:
            sup_key = orm_packed_keys.get(ch)
            if sup_key and sup_key not in baked_files and f"bp_baked_file_{sup_key}" in baked_mat:
                del baked_mat[f"bp_baked_file_{sup_key}"]
        if "alpha" in orm_channels and "Color" not in baked_files and baked_mat.get("bp_color_has_alpha"):
            baked_mat["bp_color_has_alpha"] = False
    if "Alpha" in baked_files and "Color" not in baked_files and baked_mat.get("bp_color_has_alpha"):
        baked_mat["bp_color_has_alpha"] = False

    same_udim = (
        bool(baked_mat.get("bp_baked_udim", use_udim)) == bool(use_udim)
        and int(baked_mat.get("bp_baked_udim_count", udim_count)) == int(udim_count)
    )
    baked_mat["bp_baked_udim"] = bool(use_udim)
    baked_mat["bp_baked_udim_count"] = int(udim_count)
    if "Color" in baked_files:
        baked_mat["bp_color_has_alpha"] = bool(color_has_alpha)
    effective_color_has_alpha = bool(color_has_alpha if "Color" in baked_files else baked_mat.get("bp_color_has_alpha", False))

    all_keys = (
        "Color",
        "Metallic",
        "Roughness",
        "Alpha",
        "Height",
        "EmissionColor",
        "EmissionStrength",
        "Normal",
        "NDirectX",
        "ORM",
    )
    merged_files: dict[str, Path] = {}
    for mkey in all_keys:
        if mkey in baked_files:
            fp = baked_files[mkey]
            merged_files[mkey] = fp
            baked_mat[f"bp_baked_file_{mkey}"] = str(fp)
        elif f"bp_baked_file_{mkey}" in baked_mat:
            if same_udim:
                prev_fp = Path(str(baked_mat[f"bp_baked_file_{mkey}"]))
                if prev_fp.exists():
                    merged_files[mkey] = prev_fp
            else:
                del baked_mat[f"bp_baked_file_{mkey}"]
    if not same_udim and "ORM" not in baked_files and "bp_orm_channels" in baked_mat:
        del baked_mat["bp_orm_channels"]

    nt = ensure_material_node_tree(baked_mat)
    prev_baked_disk_imgs = [
        n.image
        for n in nt.nodes
        if n.type == "TEX_IMAGE" and n.image is not None and n.image.get("bp_baked_disk_image")
    ]
    nt.nodes.clear()
    out_node = nt.nodes.new("ShaderNodeOutputMaterial")
    out_node.location = (400, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (100, 0)
    nt.links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])

    linear_cs = _resolve_linear_colorspace()
    map_specs = [
        ("Color", "Base Color", True, -400, 350),
        ("Metallic", "Metallic", False, -400, 120),
        ("Roughness", "Roughness", False, -400, -110),
        ("Alpha", "Alpha", False, -400, -340),
        ("EmissionColor", "Emission Color", True, -400, -570),
        ("EmissionStrength", "Emission Strength", False, -400, -800),
    ]
    for mkey, bsdf_in, is_color, lx, ly in map_specs:
        fp = merged_files.get(mkey)
        if fp is None:
            continue
        if is_color:
            cspace = linear_cs if fp.suffix.lower() == ".exr" else "sRGB"
        else:
            cspace = "Non-Color"
        amode = "STRAIGHT" if (mkey == "Color" and effective_color_has_alpha) else None
        img = _load_baked_image_from_disk(
            fp,
            cspace,
            use_udim=use_udim,
            udim_count=udim_count,
            force_reload=(mkey in baked_files),
            alpha_mode=amode,
        )
        if img is None:
            continue
        tn = nt.nodes.new("ShaderNodeTexImage")
        tn.image = img
        tn.location = (lx, ly)
        nt.links.new(tn.outputs["Color"], bsdf.inputs[bsdf_in])
        if mkey == "Color" and effective_color_has_alpha and "Alpha" not in merged_files and "Alpha" in bsdf.inputs:
            nt.links.new(tn.outputs["Alpha"], bsdf.inputs["Alpha"])

    # Connect packed ORM / MaskMap channels to BSDF inputs when standalone maps were not exported
    orm_fp = merged_files.get("ORM")
    stored_orm_ch = str(baked_mat.get("bp_orm_channels", "")).split(",") if "bp_orm_channels" in baked_mat else []
    eff_orm_ch = list(orm_channels) if orm_channels is not None else stored_orm_ch
    orm_to_bsdf = {
        "metallic": ("Metallic", "Metallic", False),
        "roughness": ("Roughness", "Roughness", False),
        "smoothness": ("Roughness", "Roughness", True),
        "alpha": ("Alpha", "Alpha", False),
        "emission": ("EmissionStrength", "Emission Strength", False),
    }
    if orm_fp is not None and len(eff_orm_ch) in {3, 4}:
        needed_orm_slots = [
            (idx, orm_to_bsdf[ch][1], orm_to_bsdf[ch][2])
            for idx, ch in enumerate(eff_orm_ch)
            if ch in orm_to_bsdf
            and orm_to_bsdf[ch][0] not in merged_files
            and orm_to_bsdf[ch][1] in bsdf.inputs
            and not bsdf.inputs[orm_to_bsdf[ch][1]].is_linked
        ]
        occlusion_index = eff_orm_ch.index("ao") if exporter_ready and "ao" in eff_orm_ch else None
        if needed_orm_slots or occlusion_index is not None:
            has_pack_alpha = len(eff_orm_ch) == 4 and eff_orm_ch[3] != "none"
            orm_img = _load_baked_image_from_disk(
                orm_fp,
                "Non-Color",
                use_udim=use_udim,
                udim_count=udim_count,
                force_reload=("ORM" in baked_files),
                alpha_mode=("STRAIGHT" if has_pack_alpha else None),
            )
            if orm_img is not None:
                orm_tn = nt.nodes.new("ShaderNodeTexImage")
                orm_tn.image = orm_img
                orm_tn.location = (-850, -450)
                orm_sep = None
                if (occlusion_index is not None and occlusion_index < 3
                        or any(idx < 3 for idx, _, _ in needed_orm_slots)):
                    orm_sep = nt.nodes.new("ShaderNodeSeparateColor")
                    orm_sep.mode = "RGB"
                    orm_sep.location = (-550, -450)
                    nt.links.new(orm_tn.outputs["Color"], orm_sep.inputs["Color"])
                rgb_out_names = ("Red", "Green", "Blue")
                if occlusion_index is not None:
                    ao_output = (orm_sep.outputs[rgb_out_names[occlusion_index]] if occlusion_index < 3
                                 else orm_tn.outputs["Alpha"])
                    add_gltf_occlusion(nt, ao_output)
                for idx, bsdf_in, invert_val in needed_orm_slots:
                    src_sock = orm_sep.outputs[rgb_out_names[idx]] if (idx < 3 and orm_sep is not None) else orm_tn.outputs["Alpha"]
                    if invert_val:
                        inv_n = nt.nodes.new("ShaderNodeMath")
                        inv_n.operation = "SUBTRACT"
                        inv_n.use_clamp = True
                        inv_n.inputs[0].default_value = 1.0
                        inv_n.location = (-320, -200)
                        nt.links.new(src_sock, inv_n.inputs[1])
                        nt.links.new(inv_n.outputs["Value"], bsdf.inputs[bsdf_in])
                    else:
                        nt.links.new(src_sock, bsdf.inputs[bsdf_in])

    has_gl_norm = "Normal" in merged_files and merged_files["Normal"].exists()
    norm_key = "Normal" if has_gl_norm else ("NDirectX" if "NDirectX" in merged_files else "")
    norm_fp = merged_files.get(norm_key) if norm_key else None
    if norm_fp is not None:
        norm_img = _load_baked_image_from_disk(
            norm_fp, "Non-Color", use_udim=use_udim, udim_count=udim_count, force_reload=(norm_key in baked_files)
        )
        if norm_img is not None:
            converted = None
            if norm_key == "NDirectX" and exporter_ready:
                converted = exporter_normal_image(norm_img, norm_fp, udim_count=udim_count)
                if converted is not None:
                    if norm_img.users == 0:
                        bpy.data.images.remove(norm_img)
                    norm_img = converted
            tn = nt.nodes.new("ShaderNodeTexImage")
            tn.image = norm_img
            tn.location = (-850, -1000)
            nmap = nt.nodes.new("ShaderNodeNormalMap")
            nmap.space = "TANGENT"
            nmap.location = (-250, -1000)
            if norm_key == "NDirectX" and converted is None:
                # Bug #40: Flip DirectX (-Y) back to Blender OpenGL (+Y) in shader only, leaving disk EXR/PNG untouched
                sep = nt.nodes.new("ShaderNodeSeparateColor")
                sep.mode = "RGB"
                sep.location = (-600, -960)
                inv_g = nt.nodes.new("ShaderNodeMath")
                inv_g.operation = "SUBTRACT"
                inv_g.inputs[0].default_value = 1.0
                inv_g.location = (-440, -1000)
                comb = nt.nodes.new("ShaderNodeCombineColor")
                comb.mode = "RGB"
                comb.location = (-360, -960)
                nt.links.new(tn.outputs["Color"], sep.inputs["Color"])
                nt.links.new(sep.outputs["Red"], comb.inputs["Red"])
                nt.links.new(sep.outputs["Green"], inv_g.inputs[1])
                nt.links.new(inv_g.outputs["Value"], comb.inputs["Green"])
                nt.links.new(sep.outputs["Blue"], comb.inputs["Blue"])
                nt.links.new(comb.outputs["Color"], nmap.inputs["Color"])
            else:
                nt.links.new(tn.outputs["Color"], nmap.inputs["Color"])
            nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    nt.nodes.active = bsdf

    # Bug #18: Assign through the actual slot (isolate to OBJECT link if mesh is shared across objects)
    if consolidate:
        consolidate_slots(obj, baked_mat)
    else:
        if "bp_consolidated_material" in obj:
            del obj["bp_consolidated_material"]
        if slot.link == "DATA" and getattr(obj.data, "users", 1) > 1:
            slot.link = "OBJECT"
        slot.material = baked_mat

    for old_im in prev_baked_disk_imgs:
        if old_im.name in bpy.data.images and old_im.users == 0:
            try:
                bpy.data.images.remove(old_im, do_unlink=True)
            except RuntimeError:
                pass
    return baked_mat


def get_baked_toggle_status(
    obj: bpy.types.Object | None,
    context: bpy.types.Context | None = None,
) -> tuple[bool, bool]:
    """Return `(can_toggle, is_currently_baked)` for `obj`'s active material slot without mutating state."""
    if obj is None or getattr(obj, "type", None) != "MESH" or not obj.material_slots:
        return (False, False)
    from .baked_material_tools import matching_consolidated_material

    if obj.get("bp_consolidated_baked"):
        return (True, True)
    props = get_scene_props(context) if context is not None else get_scene_props()
    if (props is None or props.bake_consolidate_slots) and matching_consolidated_material(obj) is not None:
        return (True, False)
    slot_idx = obj.active_material_index
    if slot_idx < 0 or slot_idx >= len(obj.material_slots):
        return (False, False)
    cur_mat = obj.material_slots[slot_idx].material
    if cur_mat is None:
        return (False, False)

    if cur_mat.get("bp_is_baked"):
        proc_mat = None
        if _baked_owner_matches(cur_mat, obj, slot_idx, allow_migrate=False):
            cand_ref = cur_mat.get("bp_proc_mat_ref")
            if isinstance(cand_ref, bpy.types.Material) and cand_ref.name in bpy.data.materials:
                proc_mat = cand_ref
            elif cur_mat.get("bp_proc_material"):
                proc_mat = bpy.data.materials.get(str(cur_mat["bp_proc_material"]))
        if not (isinstance(proc_mat, bpy.types.Material) and proc_mat.name in bpy.data.materials):
            cand_slot = obj.get(f"bp_proc_mat_slot_{slot_idx}")
            if isinstance(cand_slot, bpy.types.Material) and cand_slot.name in bpy.data.materials:
                proc_mat = cand_slot
        return (isinstance(proc_mat, bpy.types.Material) and proc_mat.name in bpy.data.materials, True)

    baked_mat = _find_baked_mat_for_slot_proc(obj, slot_idx, cur_mat, allow_migrate=False)
    return (baked_mat is not None, False)


def toggle_baked_material(context: bpy.types.Context, obj: bpy.types.Object, operator=None) -> bool:
    """Switch between the procedural slots and the current baked material."""
    from .baked_material_tools import consolidate_slots, matching_consolidated_material, restore_slots

    if obj is None or not obj.material_slots:
        return False
    if obj.get("bp_consolidated_baked"):
        return restore_slots(obj)
    props = get_scene_props(context)
    consolidated = matching_consolidated_material(obj)
    if consolidated is not None and props is not None and props.bake_consolidate_slots:
        consolidate_slots(obj, consolidated)
        if obj.data.users > 1 and operator:
            operator.report({"INFO"}, "Shared mesh uses object-linked baked slots")
        return True

    slot_idx = obj.active_material_index
    if slot_idx < 0 or slot_idx >= len(obj.material_slots):
        return False
    slot = obj.material_slots[slot_idx]
    cur_mat = slot.material
    if cur_mat is None:
        return False

    if cur_mat.get("bp_is_baked"):
        proc_mat = None
        if _baked_owner_matches(cur_mat, obj, slot_idx):
            cur_mat["bp_owner_obj_ref"] = obj
            cur_mat["bp_owner_obj"] = obj.name
            cand_ref = cur_mat.get("bp_proc_mat_ref")
            if isinstance(cand_ref, bpy.types.Material) and cand_ref.name in bpy.data.materials:
                proc_mat = cand_ref
            elif cur_mat.get("bp_proc_material"):
                proc_mat = bpy.data.materials.get(str(cur_mat["bp_proc_material"]))
        if not (isinstance(proc_mat, bpy.types.Material) and proc_mat.name in bpy.data.materials):
            cand_slot = obj.get(f"bp_proc_mat_slot_{slot_idx}")
            if isinstance(cand_slot, bpy.types.Material) and cand_slot.name in bpy.data.materials:
                proc_mat = cand_slot
        if not (isinstance(proc_mat, bpy.types.Material) and proc_mat.name in bpy.data.materials):
            if operator:
                operator.report({"WARNING"}, "Original procedural material not found for active slot")
            return False

        obj[f"bp_baked_mat_slot_{slot_idx}"] = cur_mat
        obj[f"bp_proc_mat_slot_{slot_idx}"] = proc_mat
        cur_mat["bp_proc_mat_ref"] = proc_mat

        orig_link = str(obj.get(f"bp_orig_link_slot_{slot_idx}", slot.link))
        if orig_link == "DATA" and slot.link == "OBJECT":
            if slot_idx < len(obj.data.materials) and obj.data.materials[slot_idx] == proc_mat:
                slot.material = None
                slot.link = "DATA"
            elif getattr(obj.data, "users", 1) <= 1:
                slot.link = "DATA"
                slot.material = proc_mat
            else:
                slot.material = proc_mat
        else:
            slot.material = proc_mat

        if operator:
            operator.report({"INFO"}, f"Switched to procedural '{proc_mat.name}'")
        return True

    # Bug #19 & #55: Lookup strictly per object, slot, AND current procedural material
    baked_mat = _find_baked_mat_for_slot_proc(obj, slot_idx, cur_mat)
    if baked_mat is None:
        if operator:
            operator.report({"WARNING"}, "No baked material found for this material in this slot.")
        return False

    if f"bp_orig_link_slot_{slot_idx}" not in obj:
        obj[f"bp_orig_link_slot_{slot_idx}"] = slot.link
    obj[f"bp_proc_mat_slot_{slot_idx}"] = cur_mat
    obj[f"bp_baked_mat_slot_{slot_idx}"] = baked_mat
    baked_mat["bp_owner_obj"] = obj.name
    baked_mat["bp_owner_obj_ref"] = obj
    baked_mat["bp_proc_material"] = cur_mat.name
    baked_mat["bp_proc_mat_ref"] = cur_mat

    if slot.link == "DATA" and getattr(obj.data, "users", 1) > 1:
        slot.link = "OBJECT"
    slot.material = baked_mat
    if operator:
        operator.report({"INFO"}, f"Switched to baked '{baked_mat.name}'")
    return True


_RES_CACHE: dict[tuple, int] = {}


def invalidate_resolution_cache() -> None:
    _RES_CACHE.clear()


def _recommended_resolution(obj: bpy.types.Object, texel_density: int) -> int:
    """Choose a power-of-two resolution from world surface area and UV utilization (cached across UI redraws)."""
    from .shader_stats import mesh_geom_epoch

    mesh = obj.data
    uv_active = mesh.uv_layers.active
    scale = obj.matrix_world.to_scale()
    cache_key = (
        mesh.as_pointer(),
        len(mesh.vertices),
        len(mesh.edges),
        len(mesh.polygons),
        len(mesh.loops),
        uv_active.name if uv_active is not None else "",
        (round(float(scale.x), 4), round(float(scale.y), 4), round(float(scale.z), 4)),
        int(texel_density),
        mesh_geom_epoch(),
    )
    cached = _RES_CACHE.get(cache_key)
    if cached is not None:
        return cached

    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        bm.transform(obj.matrix_world)
        total_area = sum(f.calc_area() for f in bm.faces)
        uv_layer = bm.loops.layers.uv.active
        uv_area = 0.0
        if uv_layer is not None:
            for face in bm.faces:
                loops = face.loops
                if len(loops) >= 3:
                    uv0 = loops[0][uv_layer].uv
                    for i in range(1, len(loops) - 1):
                        uv1 = loops[i][uv_layer].uv
                        uv2 = loops[i + 1][uv_layer].uv
                        uv_area += 0.5 * abs(
                            (uv1.x - uv0.x) * (uv2.y - uv0.y) - (uv2.x - uv0.x) * (uv1.y - uv0.y)
                        )
    finally:
        bm.free()

    uv_eff = min(1.0, uv_area) if uv_area > 1e-6 else 1.0
    target_px = np.sqrt(total_area / uv_eff) * texel_density
    choices = (256, 512, 1024, 2048, 4096, 8192)
    result = min(choices, key=lambda size: abs(size - target_px))
    if len(_RES_CACHE) >= 128:
        _RES_CACHE.clear()
    _RES_CACHE[cache_key] = result
    return result


def auto_optimize_resolution(context: bpy.types.Context, obj: bpy.types.Object) -> int:
    props = get_scene_props(context)
    rec = _recommended_resolution(obj, int(props.bake_target_texel_density) if props else 1024)
    if props is not None:
        props.map_size = str(rec)
    return rec


_BP_INTERNAL_NODE_KEYS = frozenset({"_RNA_UI", "bp_is_cache", "bp_paint_orig_out", "bp_paint_orig_src"})


def _copy_node_settings(src_node: bpy.types.Node, dst_node: bpy.types.Node) -> None:
    """Copy structural properties, custom widgets (ColorRamp/Curves), and input values between nodes."""
    priority_props = (
        "node_tree",
        "data_type",
        "operation",
        "blend_type",
        "mode",
        "distribution",
        "interpolation_type",
        "noise_dimensions",
        "noise_type",
        "feature",
        "distance",
        "vector_type",
        "space",
        "domain",
        "falloff",
        "gradient_type",
        "wave_type",
        "bands_direction",
        "rings_direction",
        "wave_profile",
        "clamp_type",
        "component",
        "subsurface_method",
        "extension",
        "interpolation",
        "projection",
        "source",
        "image",
    )
    copied_props: set[str] = set()
    for prop_name in priority_props:
        if hasattr(src_node, prop_name) and hasattr(dst_node, prop_name):
            try:
                setattr(dst_node, prop_name, getattr(src_node, prop_name))
                copied_props.add(prop_name)
            except (AttributeError, TypeError, ValueError):
                pass

    skip_props = {
        "rna_type",
        "name",
        "label",
        "location",
        "width",
        "height",
        "select",
        "parent",
        "color",
        "use_custom_color",
        "mute",
        "hide",
        "show_options",
        "show_preview",
        "show_texture",
        "type",
        "dimensions",
        "internal_links",
        "inputs",
        "outputs",
        "interface",
        "color_ramp",
        "mapping",
    } | copied_props

    for prop in src_node.bl_rna.properties:
        ident = prop.identifier
        if ident in skip_props or ident.startswith("bl_") or prop.is_readonly:
            continue
        if prop.type == "COLLECTION":
            continue
        if prop.type == "POINTER" and ident not in {"image", "node_tree", "object"}:
            continue
        try:
            setattr(dst_node, ident, getattr(src_node, ident))
        except (AttributeError, TypeError, ValueError):
            pass

    if hasattr(src_node, "color_ramp") and hasattr(dst_node, "color_ramp"):
        sr = src_node.color_ramp
        dr = dst_node.color_ramp
        for attr in ("color_mode", "interpolation", "hue_interpolation"):
            if hasattr(sr, attr):
                try:
                    setattr(dr, attr, getattr(sr, attr))
                except (AttributeError, TypeError, ValueError):
                    pass
        while len(dr.elements) > len(sr.elements) and len(dr.elements) > 1:
            dr.elements.remove(dr.elements[-1])
        while len(dr.elements) < len(sr.elements):
            dr.elements.new(0.5)
        for se, de in zip(sr.elements, dr.elements):
            de.position = se.position
            de.color = tuple(se.color)

    if hasattr(src_node, "mapping") and hasattr(dst_node, "mapping"):
        sm = src_node.mapping
        dm = dst_node.mapping
        for m_attr in (
            "tone",
            "use_clip",
            "clip_min_x",
            "clip_min_y",
            "clip_max_x",
            "clip_max_y",
            "extend",
            "black_level",
            "white_level",
        ):
            if hasattr(sm, m_attr) and hasattr(dm, m_attr):
                try:
                    val = getattr(sm, m_attr)
                    setattr(dm, m_attr, tuple(val) if hasattr(val, "__len__") and not isinstance(val, str) else val)
                except (AttributeError, TypeError, ValueError):
                    pass
        if hasattr(sm, "curves") and hasattr(dm, "curves"):
            for sc, dc in zip(sm.curves, dm.curves):
                while len(dc.points) > len(sc.points) and len(dc.points) > 2:
                    dc.points.remove(dc.points[-1])
                while len(dc.points) < len(sc.points):
                    dc.points.new(0.5, 0.5)
                for sp, dp in zip(sc.points, dc.points):
                    dp.location = tuple(sp.location)
                    dp.handle_type = sp.handle_type
            dm.update()

    if getattr(src_node, "image_user", None) is not None and getattr(dst_node, "image_user", None) is not None:
        su = src_node.image_user
        du = dst_node.image_user
        for iu_attr in ("frame_duration", "frame_start", "frame_offset", "use_cyclic", "use_auto_refresh", "tile"):
            if hasattr(su, iu_attr) and hasattr(du, iu_attr):
                try:
                    setattr(du, iu_attr, getattr(su, iu_attr))
                except (AttributeError, TypeError, ValueError):
                    pass

    for k in list(src_node.keys()):
        if not isinstance(k, str) or k in _BP_INTERNAL_NODE_KEYS:
            continue
        try:
            val = src_node[k]
            if hasattr(val, "to_dict"):
                dst_node[k] = val.to_dict()
            elif hasattr(val, "to_list"):
                dst_node[k] = val.to_list()
            else:
                dst_node[k] = val
        except (TypeError, ValueError, RuntimeError):
            pass

    dst_node.label = src_node.label
    dst_node.width = src_node.width
    dst_node.mute = src_node.mute
    dst_node.hide = src_node.hide
    dst_node.show_options = src_node.show_options
    dst_node.show_preview = src_node.show_preview
    dst_node.show_texture = src_node.show_texture
    dst_node.use_custom_color = src_node.use_custom_color
    dst_node.color = tuple(src_node.color)

    dst_by_ident = {inp.identifier: inp for inp in dst_node.inputs}
    for i, inp in enumerate(src_node.inputs):
        target_inp = dst_by_ident.get(inp.identifier)
        if target_inp is None and i < len(dst_node.inputs):
            target_inp = dst_node.inputs[i]
        if target_inp is not None and hasattr(inp, "default_value") and hasattr(target_inp, "default_value"):
            try:
                target_inp.default_value = inp.default_value
            except (TypeError, AttributeError, ValueError):
                pass

    # Bug #35: Copy editable output socket values (e.g. ShaderNodeValue / ShaderNodeRGB)
    dst_out_by_ident = {outp.identifier: outp for outp in dst_node.outputs}
    for i, outp in enumerate(src_node.outputs):
        target_outp = dst_out_by_ident.get(outp.identifier)
        if target_outp is None and i < len(dst_node.outputs):
            target_outp = dst_node.outputs[i]
        if target_outp is not None and hasattr(outp, "default_value") and hasattr(target_outp, "default_value"):
            try:
                target_outp.default_value = outp.default_value
            except (TypeError, AttributeError, ValueError):
                pass


def _is_normal_vector_output(out_sock: bpy.types.NodeSocket, downstream: list[bpy.types.NodeSocket]) -> bool:
    """Return True only when a VECTOR socket represents a world/tangent Normal rather than general vectors."""
    if out_sock.type != "VECTOR":
        return False
    normal_names = {"normal", "coat normal", "clearcoat normal"}
    if out_sock.name.strip().lower() in normal_names:
        return True
    if downstream and all(
        to_sock.name.strip().lower() in normal_names
        and (to_sock.node.type.startswith("BSDF_") or to_sock.node.type == "GROUP")
        for to_sock in downstream
    ):
        return True
    return False


def _resolve_nested_group_chain(
    context: bpy.types.Context,
    root_tree: bpy.types.NodeTree,
    edit_tree: bpy.types.NodeTree,
) -> list[tuple[bpy.types.NodeTree, bpy.types.Node]] | None:
    """Resolve exact parent group node chain [(parent_tree, group_node), ...] from root_tree to edit_tree."""
    if edit_tree == root_tree:
        return []

    space = getattr(context, "space_data", None)
    path = getattr(space, "path", None) if (space is not None and getattr(space, "type", "") == "NODE_EDITOR") else None
    if path is not None and len(path) >= 2 and path[0].node_tree == root_tree and path[-1].node_tree == edit_tree:
        steps = [(path[i].node_tree, path[i + 1].node_tree) for i in range(len(path) - 1)]
        path_str = getattr(path, "to_string", "") or ""
        remaining = path_str.lstrip("/")
        resolved: list[tuple[bpy.types.NodeTree, bpy.types.Node]] = []
        ok = True
        for idx, (p_tree, c_tree) in enumerate(steps):
            cands = [n for n in p_tree.nodes if n.type == "GROUP" and n.node_tree == c_tree]
            chosen = None
            if remaining:
                is_last = idx == len(steps) - 1
                matched = []
                for n in cands:
                    if is_last:
                        if remaining == n.name:
                            matched.append(n)
                    elif remaining.startswith(n.name + "/"):
                        matched.append(n)
                if matched:
                    matched.sort(key=lambda n: len(n.name), reverse=True)
                    chosen = matched[0]
                    remaining = "" if is_last else remaining[len(chosen.name) + 1 :]
            if chosen is None:
                if p_tree.nodes.active in cands:
                    chosen = p_tree.nodes.active
                elif len(cands) == 1:
                    chosen = cands[0]
            if chosen is None:
                ok = False
                break
            resolved.append((p_tree, chosen))
        if ok and len(resolved) == len(steps):
            return resolved
        return None

    # Fallback DFS when no active Shader Editor path exists (only succeeds when unambiguous)
    all_chains: list[list[tuple[bpy.types.NodeTree, bpy.types.Node]]] = []
    visited_trees: set[bpy.types.NodeTree] = {root_tree}

    def _dfs(cur_tree: bpy.types.NodeTree, acc: list[tuple[bpy.types.NodeTree, bpy.types.Node]]) -> None:
        for node in cur_tree.nodes:
            if node.type != "GROUP" or node.node_tree is None:
                continue
            sub_nt = node.node_tree
            if sub_nt == edit_tree:
                all_chains.append(acc + [(cur_tree, node)])
            elif sub_nt not in visited_trees:
                visited_trees.add(sub_nt)
                try:
                    _dfs(sub_nt, acc + [(cur_tree, node)])
                finally:
                    visited_trees.discard(sub_nt)

    _dfs(root_tree, [])
    if len(all_chains) == 1:
        return all_chains[0]
    if len(all_chains) > 1:
        act_chains = [ch for ch in all_chains if all(pt.nodes.active == gn for pt, gn in ch)]
        if len(act_chains) == 1:
            return act_chains[0]
    return None


def _iter_tree_anim_curves(tree: bpy.types.NodeTree):
    """Yield F-Curves and Drivers belonging to a node tree's animation_data."""
    ad = getattr(tree, "animation_data", None)
    if ad is None:
        return
    action = getattr(ad, "action", None)
    if action is not None:
        if getattr(action, "layers", None):
            active_slot = getattr(ad, "action_slot", None)
            for layer in action.layers:
                for strip in getattr(layer, "strips", ()):
                    for cb in getattr(strip, "channelbags", ()):
                        if active_slot is not None and getattr(cb, "slot", None) not in (None, active_slot):
                            continue
                        for fc in getattr(cb, "fcurves", ()):
                            yield fc
        elif getattr(action, "fcurves", None):
            for fc in action.fcurves:
                yield fc
    for drv in getattr(ad, "drivers", ()):
        yield drv


def _tag_tree_anim_updated(tree: bpy.types.NodeTree) -> None:
    """Propagate animation data_path changes across NodeTree, Action, and owning Materials."""
    ad = getattr(tree, "animation_data", None)
    action = getattr(ad, "action", None) if ad is not None else None
    if action is not None:
        action.update_tag()
    tree.update_tag()
    for m in bpy.data.materials:
        if m.node_tree == tree:
            m.update_tag()


def _node_data_path_prefixes(node_name: str) -> list[tuple[str, str]]:
    """Build exact data_path prefix pairs (quote_char, prefix) matching nodes[<node_name>]."""
    prefixes: list[tuple[str, str]] = []
    for q in ('"', "'"):
        p_raw = f"nodes[{q}{node_name}{q}]"
        prefixes.append((q, p_raw))
        esc = node_name.replace("\\", "\\\\").replace(q, "\\" + q)
        p_esc = f"nodes[{q}{esc}{q}]"
        if p_esc != p_raw:
            prefixes.append((q, p_esc))
    return prefixes


def _park_node_animation_paths(tree: bpy.types.NodeTree, node_name: str, park_prefix: str) -> int:
    """Protect a node's F-Curves/Drivers from deletion during tree.nodes.remove() by parking their data_path."""
    if not node_name or not park_prefix:
        return 0
    prefixes = _node_data_path_prefixes(node_name)
    ad = getattr(tree, "animation_data", None)
    has_action_match = False
    if ad is not None and getattr(ad, "action", None) is not None and ad.action.users > 1:
        for fc in _iter_tree_anim_curves(tree):
            dp = fc.data_path
            if any(dp.startswith(pfx) for _q, pfx in prefixes):
                has_action_match = True
                break
        if has_action_match:
            # Isolate shared Action before mutating F-Curves so other materials remain animated (Bug #99)
            old_slot_id = getattr(getattr(ad, "action_slot", None), "identifier", None)
            new_act = ad.action.copy()
            ad.action = new_act
            if old_slot_id and hasattr(new_act, "slots"):
                matched_slot = next((s for s in new_act.slots if s.identifier == old_slot_id), None)
                if matched_slot is not None:
                    ad.action_slot = matched_slot

    count = 0
    for fc in _iter_tree_anim_curves(tree):
        dp = fc.data_path
        if any(dp.startswith(pfx) for _q, pfx in prefixes):
            fc.data_path = park_prefix + dp
            count += 1
    if count > 0:
        _tag_tree_anim_updated(tree)
    return count


def _restore_node_animation_paths(
    tree: bpy.types.NodeTree,
    orig_name: str,
    restored_name: str,
    park_prefix: str,
) -> None:
    """Unpark saved F-Curves/Drivers and retarget them if restored_name collided with an existing node."""
    if not orig_name:
        return
    old_prefixes = _node_data_path_prefixes(orig_name)
    updated = 0

    def _rewrite_node_prefix(dp: str) -> str:
        if orig_name == restored_name:
            return dp
        for q, pfx in old_prefixes:
            if dp.startswith(pfx):
                esc_new = restored_name if pfx == f"nodes[{q}{orig_name}{q}]" else restored_name.replace("\\", "\\\\").replace(q, "\\" + q)
                return f"nodes[{q}{esc_new}{q}]" + dp[len(pfx) :]
        return dp

    if park_prefix:
        for fc in _iter_tree_anim_curves(tree):
            dp = fc.data_path
            if dp.startswith(park_prefix):
                unparked = dp[len(park_prefix) :]
                ndp = _rewrite_node_prefix(unparked)
                if ndp != dp:
                    fc.data_path = ndp
                    updated += 1
    elif restored_name != orig_name:
        for fc in _iter_tree_anim_curves(tree):
            ndp = _rewrite_node_prefix(fc.data_path)
            if ndp != fc.data_path:
                fc.data_path = ndp
                updated += 1

    if updated > 0:
        _tag_tree_anim_updated(tree)


def _collect_material_udim_tiles(
    obj: bpy.types.Object,
    mat: bpy.types.Material,
) -> tuple[list[int] | None, str | None]:
    """Inspect active UV layout for polygons using `mat` and return required UDIM tiles."""
    mesh = obj.data
    uv_layer = next((uv for uv in mesh.uv_layers if uv.active_render), mesh.uv_layers.active)
    if uv_layer is None:
        return ([1001], None)

    n_polys = len(mesh.polygons)
    n_loops = len(uv_layer.data)
    if n_polys == 0 or n_loops == 0:
        return ([1001], None)

    uvs = np.empty(n_loops * 2, dtype=np.float32)
    uv_layer.data.foreach_get("uv", uvs)
    uvs = uvs.reshape((n_loops, 2))
    u_arr = uvs[:, 0].astype(np.float64, copy=False)
    v_arr = uvs[:, 1].astype(np.float64, copy=False)

    loop_starts = np.empty(n_polys, dtype=np.int32)
    loop_totals = np.empty(n_polys, dtype=np.int32)
    mesh.polygons.foreach_get("loop_start", loop_starts)
    mesh.polygons.foreach_get("loop_total", loop_totals)

    slot_indices = [i for i, s in enumerate(obj.material_slots) if s.material == mat]
    if slot_indices:
        mat_idx = np.empty(n_polys, dtype=np.int32)
        mesh.polygons.foreach_get("material_index", mat_idx)
        poly_mask = np.isin(mat_idx, slot_indices)
        if not np.any(poly_mask):
            poly_mask = np.ones(n_polys, dtype=bool)
    else:
        poly_mask = np.ones(n_polys, dtype=bool)

    poly_mask &= loop_totals > 0
    if not np.any(poly_mask):
        return ([1001], None)

    is_contiguous_all = bool(
        np.all(poly_mask)
        and loop_starts[0] == 0
        and int(loop_starts[-1] + loop_totals[-1]) == n_loops
        and (n_polys == 1 or np.all(loop_starts[1:] == loop_starts[:-1] + loop_totals[:-1]))
    )
    if is_contiguous_all:
        u_min = np.minimum.reduceat(u_arr, loop_starts)
        u_max = np.maximum.reduceat(u_arr, loop_starts)
        v_min = np.minimum.reduceat(v_arr, loop_starts)
        v_max = np.maximum.reduceat(v_arr, loop_starts)
    else:
        sel_starts = loop_starts[poly_mask]
        sel_totals = loop_totals[poly_mask]
        offsets = np.cumsum(sel_totals) - sel_totals
        total_sel_loops = int(offsets[-1] + sel_totals[-1])
        gather = np.repeat(sel_starts - offsets, sel_totals) + np.arange(total_sel_loops, dtype=np.int32)
        u_sub = u_arr[gather]
        v_sub = v_arr[gather]
        u_min = np.minimum.reduceat(u_sub, offsets)
        u_max = np.maximum.reduceat(u_sub, offsets)
        v_min = np.minimum.reduceat(v_sub, offsets)
        v_max = np.maximum.reduceat(v_sub, offsets)

    if (
        float(u_min.min()) < -0.1
        or float(v_min.min()) < -0.1
        or float(u_max.max()) > 10.1
        or float(v_max.max()) > 899.9
    ):
        return (None, "Smart Cache does not support UV coordinates outside valid UDIM bounds.")

    tu_min = np.minimum(9, np.maximum(0, np.floor(u_min + 1e-5).astype(np.int32)))
    tu_max = np.maximum(tu_min, np.minimum(9, np.floor(u_max - 1e-5).astype(np.int32)))
    tv_min = np.maximum(0, np.floor(v_min + 1e-5).astype(np.int32))
    tv_max = np.maximum(tv_min, np.floor(v_max - 1e-5).astype(np.int32))

    single = (tu_min == tu_max) & (tv_min == tv_max)
    tiles: set[int] = set((1001 + tv_min[single] * 10 + tu_min[single]).tolist())
    if len(tiles) > 32:
        return (None, f"Smart Cache UV spans too many UDIM tiles ({len(tiles)} > 32).")

    for k in np.flatnonzero(~single):
        x0, x1 = int(tu_min[k]), int(tu_max[k])
        y0, y1 = int(tv_min[k]), int(tv_max[k])
        for tv in range(y0, y1 + 1):
            for tu in range(x0, x1 + 1):
                tiles.add(1001 + tv * 10 + tu)
        if len(tiles) > 32:
            return (None, f"Smart Cache UV spans too many UDIM tiles ({len(tiles)} > 32).")

    if not tiles:
        tiles = {1001}
    if len(tiles) > 32:
        return (None, f"Smart Cache UV spans too many UDIM tiles ({len(tiles)} > 32).")
    return (sorted(tiles), None)


def cache_selected_node(
    context: bpy.types.Context, operator=None, *, _tree=None, _chain=None, _force_normal_indices=None,
) -> bool:
    """Bake selected procedural node outputs into a packed, reversible texture cache group."""
    from .cache_management import constant_output, resolve_constant_vector_or_color, upstream_signature, uv_signature
    from .context_utils import is_id_editable
    from .node_viewer import restore_all_solo_previews

    restore_all_solo_previews()
    obj = getattr(context, "active_object", None)
    mat = obj.active_material if obj else None
    tree = _tree or get_edit_node_tree(context, allow_linked=True)
    props = get_scene_props(context)
    if (
        obj is None
        or obj.type != "MESH"
        or mat is None
        or not is_id_editable(mat)
        or mat.node_tree is None
        or tree is None
        or not obj.data.uv_layers
    ):
        popup_message(["Select a UV-unwrapped mesh with a material and an active node."], icon="INFO")
        return False

    target_node = tree.nodes.active
    if target_node is None:
        return False
    if target_node.type in {"GROUP_INPUT", "GROUP_OUTPUT", "FRAME", "REROUTE"}:
        popup_message([f"Cannot Smart Cache '{target_node.type}' interface/layout nodes."], icon="INFO")
        return False
    if any(out.type == "SHADER" for out in target_node.outputs):
        popup_message(["Cannot cache Shader (green) output nodes."], icon="INFO")
        return False

    linked_outs: list[tuple[int, bpy.types.NodeSocket]] = [
        (out_idx, out) for out_idx, out in enumerate(target_node.outputs) if out.is_linked
    ]
    if not linked_outs:
        popup_message(["Selected node has no connected outputs to cache."], icon="INFO")
        return False

    mat_out = _find_active_output(mat.node_tree)
    if mat_out is None:
        return False

    # Bug #62: Validate nested group path BEFORE creating any Cache node groups or images
    chain = _resolve_nested_group_chain(context, mat.node_tree, tree) if _chain is None else list(_chain)
    if chain is None:
        msg = "Cannot resolve active group instance path to material output."
        if operator is not None:
            operator.report({"ERROR"}, msg)
        popup_message([msg], title="Smart Cache", icon="ERROR")
        return False

    if obj.mode == "EDIT":
        try:
            obj.update_from_editmode()
        except RuntimeError:
            pass
    cache_tiles, tile_err = _collect_material_udim_tiles(obj, mat)
    if tile_err:
        if operator is not None:
            operator.report({"ERROR"}, tile_err)
        popup_message([tile_err], title="Smart Cache", icon="ERROR")
        return False
    use_udim_cache = any(t != 1001 for t in (cache_tiles or ()))

    orig_target_name = target_node.name
    cloned_group_rollbacks: list[tuple[bpy.types.Node, bpy.types.NodeTree, bpy.types.NodeTree]] = []
    orig_chain_snapshot = list(chain) if chain else []

    def _rollback_cloned_groups() -> None:
        if not cloned_group_rollbacks:
            return
        for g_node, orig_nt, cloned_nt in reversed(cloned_group_rollbacks):
            try:
                g_node.node_tree = orig_nt
            except (ReferenceError, RuntimeError):
                pass
        for _g_node, _orig_nt, cloned_nt in reversed(cloned_group_rollbacks):
            try:
                if cloned_nt.name in bpy.data.node_groups and count_real_node_group_users(cloned_nt) == 0:
                    cloned_nt.use_fake_user = False
                    bpy.data.node_groups.remove(cloned_nt, do_unlink=True)
            except (ReferenceError, RuntimeError):
                pass
        space = getattr(context, "space_data", None)
        if (
            space is not None
            and getattr(space, "type", "") == "NODE_EDITOR"
            and len(getattr(space, "path", ())) >= 2
            and space.path[0].node_tree == mat.node_tree
        ):
            try:
                space.path.start(mat.node_tree)
                for _pt, gn in orig_chain_snapshot:
                    space.path.append(gn.node_tree, node=gn)
            except (ReferenceError, RuntimeError):
                pass
        cloned_group_rollbacks.clear()

    if chain and _chain is None:
        cloned_any = False
        for idx in range(len(chain)):
            _pt, g_node = chain[idx]
            cur_sub_nt = g_node.node_tree
            if cur_sub_nt is not None and (cur_sub_nt.users > 1 or cur_sub_nt.library is not None):
                cloned_nt = cur_sub_nt.copy()
                g_node.node_tree = cloned_nt
                cloned_group_rollbacks.append((g_node, cur_sub_nt, cloned_nt))
                cloned_any = True
                if idx + 1 < len(chain):
                    _old_pt, next_gn = chain[idx + 1]
                    rebound = cloned_nt.nodes.get(next_gn.name)
                    if rebound is None:
                        rebound = next(
                            (n for n in cloned_nt.nodes if n.type == "GROUP" and n.node_tree == next_gn.node_tree),
                            None,
                        )
                    if rebound is None:
                        _rollback_cloned_groups()
                        return False
                    chain[idx + 1] = (cloned_nt, rebound)
        tree = chain[-1][1].node_tree
        target_node = tree.nodes.get(orig_target_name)
        if target_node is None:
            _rollback_cloned_groups()
            return False
        linked_outs = [(out_idx, out) for out_idx, out in enumerate(target_node.outputs) if out.is_linked]
        if cloned_any:
            space = getattr(context, "space_data", None)
            if (
                space is not None
                and getattr(space, "type", "") == "NODE_EDITOR"
                and len(getattr(space, "path", ())) >= 2
                and space.path[0].node_tree == mat.node_tree
            ):
                space.path.start(mat.node_tree)
                for _pt, gn in chain:
                    space.path.append(gn.node_tree, node=gn)

    constants = {}
    if target_node.type == "GROUP" and len(target_node.outputs) > 1:
        frames = tuple(group_node for _, group_node in chain)
        for index, output in linked_outs:
            if output.type in {"RGBA", "VECTOR", "VALUE", "BOOLEAN"}:
                value = resolve_constant_vector_or_color(output, frames)
                if value is not None:
                    constants[index] = value

    res = int(props.map_size) if props else 2048
    if props and props.bake_half_res_grayscale and all(out.type == "VALUE" for _i, out in linked_outs):
        res = max(256, res // 2)

    type_map = {
        "RGBA": "NodeSocketColor",
        "VALUE": "NodeSocketFloat",
        "VECTOR": "NodeSocketVector",
        "BOOLEAN": "NodeSocketBool",
        "INT": "NodeSocketInt",
    }

    cache_nt: bpy.types.ShaderNodeTree | None = None
    created_cache_imgs: list[bpy.types.Image] = []
    try:
        with _BakeStateGuard(context, [obj], props, force_single_bake=True) as guard:
            context.scene.cycles.samples = props.bake_samples_data if props else 2

            # Ensure obj is active/selected for bake
            for o in context.selected_objects:
                o.select_set(False)
            obj.select_set(True)
            context.view_layer.objects.active = obj

            cache_nt = bpy.data.node_groups.new(f"Cache {orig_target_name}", "ShaderNodeTree")
            cache_nt["bp_is_cache_inner"] = True
            gout = cache_nt.nodes.new("NodeGroupOutput")
            gout.location = (400, 0)

            bake_records: list[tuple[int, str, str, list[tuple[bpy.types.NodeSocket, bool]], bpy.types.Image | None, str, bool]] = []
            temp_img_node = mat.node_tree.nodes.new("ShaderNodeTexImage")
            temp_img_node.name = "#bp_temp_cache_bake"
            guard.temp_nodes.append((mat.node_tree, temp_img_node))

            # Bug #47: Redirect other material slots on obj to a tiny temp image so Cycles never clears their images
            other_mats: list[bpy.types.Material] = []
            seen_other: set[bpy.types.Material] = {mat}
            for slot in obj.material_slots:
                om = slot.material
                if om is not None and om.node_tree is not None and om not in seen_other:
                    seen_other.add(om)
                    other_mats.append(om)
            if other_mats:
                dummy_other_img = _create_bake_image(
                    "#bp_temp_other_slot_dummy",
                    4,
                    is_data=True,
                    float_buffer=False,
                    use_udim=False,
                    udim_count=1,
                    reuse_existing=False,
                )
                guard.temp_images.append(dummy_other_img)
                for om in other_mats:
                    dummy_tn = om.node_tree.nodes.new("ShaderNodeTexImage")
                    dummy_tn.name = "#bp_temp_cache_other"
                    dummy_tn.image = dummy_other_img
                    om.node_tree.nodes.active = dummy_tn
                    guard.temp_nodes.append((om.node_tree, dummy_tn))

            for rec_idx, (src_out_idx, out) in enumerate(linked_outs):
                downstream = [(lk.to_socket, bool(lk.is_muted)) for lk in out.links]
                if src_out_idx in constants:
                    socket = cache_nt.interface.new_socket(
                        out.name, in_out="OUTPUT", socket_type=type_map.get(out.type, "NodeSocketColor")
                    )
                    destination = next(i for i in gout.inputs if i.identifier == socket.identifier)
                    cache_nt.links.new(constant_output(cache_nt, constants[src_out_idx], out.type), destination)
                    bake_records.append((src_out_idx, out.name, out.identifier, downstream, None, out.type, False))
                    continue
                is_normal_vec = (
                    True
                    if (_force_normal_indices is not None and src_out_idx in _force_normal_indices)
                    else _is_normal_vector_output(out, [s for s, _m in downstream])
                )
                use_float_cache = True if not is_normal_vec else bool(props and props.bake_normal_16bit)
                img_name = f"{obj.name}_{orig_target_name}_{out.name}_{rec_idx}_cache"
                if use_udim_cache:
                    img_name = f"{img_name}.<UDIM>"
                img = _create_bake_image(
                    img_name,
                    res,
                    is_data=(out.type != "RGBA"),
                    float_buffer=use_float_cache,
                    use_udim=use_udim_cache,
                    udim_count=len(cache_tiles or [1001]),
                    reuse_existing=False,
                    tile_numbers=cache_tiles if use_udim_cache else None,
                )
                img["bp_temp_bake_image"] = False  # Owned permanently by Smart Cache, never auto-purged by BakeStateGuard
                created_cache_imgs.append(img)
                bake_records.append((src_out_idx, out.name, out.identifier, downstream, img, out.type, is_normal_vec))

                temp_img_node.image = img
                mat.node_tree.nodes.active = temp_img_node

                diff_node = None
                temp_iface_socks: list[tuple[bpy.types.NodeTree, object]] = []
                temp_gout_nodes: list[tuple[bpy.types.NodeTree, bpy.types.Node]] = []
                try:
                    if is_normal_vec:
                        context.scene.render.bake.normal_space = "TANGENT"
                        context.scene.render.bake.normal_r = "POS_X"
                        context.scene.render.bake.normal_g = "POS_Y"
                        context.scene.render.bake.normal_b = "POS_Z"
                        diff_node = tree.nodes.new("ShaderNodeBsdfDiffuse")
                        tree.links.new(out, diff_node.inputs["Normal"])
                        src_for_mat = diff_node.outputs["BSDF"]
                    else:
                        src_for_mat = out

                    if chain:
                        cur_src = src_for_mat
                        for lvl_idx in range(len(chain) - 1, -1, -1):
                            _pt, grp_node = chain[lvl_idx]
                            sub_nt = grp_node.node_tree
                            lvl_stype = (
                                "NodeSocketShader"
                                if cur_src.type == "SHADER"
                                else type_map.get(cur_src.type, "NodeSocketColor")
                            )
                            t_sock = sub_nt.interface.new_socket(
                                "__bp_temp_cache__", in_out="OUTPUT", socket_type=lvl_stype
                            )
                            temp_iface_socks.append((sub_nt, t_sock))
                            sub_out = _find_active_group_output(sub_nt)
                            if sub_out is None:
                                sub_out = sub_nt.nodes.new("NodeGroupOutput")
                                sub_out.name = "#bp_temp_cache_gout"
                                temp_gout_nodes.append((sub_nt, sub_out))
                            g_in = next(
                                (i for i in sub_out.inputs if i.identifier == t_sock.identifier),
                                sub_out.inputs[-1] if sub_out.inputs else None,
                            )
                            if g_in is not None:
                                sub_nt.links.new(cur_src, g_in)
                            grp_out = next(
                                (o for o in grp_node.outputs if o.identifier == t_sock.identifier),
                                None,
                            )
                            if grp_out is None:
                                raise RuntimeError(f"Failed to expose temporary bake output on '{grp_node.name}'.")
                            cur_src = grp_out
                        mat.node_tree.links.new(cur_src, mat_out.inputs["Surface"])
                    else:
                        mat.node_tree.links.new(src_for_mat, mat_out.inputs["Surface"])

                    bpy.ops.object.bake(type="NORMAL" if is_normal_vec else "EMIT")
                    if use_udim_cache:
                        iset = context.scene.render.image_settings
                        prev_iset = (iset.file_format, iset.color_mode, iset.color_depth)
                        try:
                            if use_float_cache:
                                iset.file_format = "OPEN_EXR"
                                iset.color_mode = "RGB"
                                iset.color_depth = "32"
                                u_fmt, u_ext = "OPEN_EXR", "exr"
                            else:
                                iset.file_format = "PNG"
                                iset.color_mode = "RGB"
                                iset.color_depth = "8"
                                u_fmt, u_ext = "PNG", "png"
                            with tempfile.TemporaryDirectory(prefix="bp_cache_udim_") as u_td:
                                img.filepath_raw = str(Path(u_td) / f"cache.<UDIM>.{u_ext}")
                                img.file_format = u_fmt
                                img.save()
                                img.pack()
                        finally:
                            iset.file_format, iset.color_mode, iset.color_depth = prev_iset
                    else:
                        img.pack()
                finally:
                    guard.restore_material_surfaces()
                    for sub_nt, t_sock in temp_iface_socks:
                        try:
                            sub_nt.interface.remove(t_sock)
                        except (ReferenceError, RuntimeError):
                            pass
                    for sub_nt, tmp_gout in temp_gout_nodes:
                        try:
                            sub_nt.nodes.remove(tmp_gout)
                        except (ReferenceError, RuntimeError):
                            pass
                    if diff_node is not None:
                        tree.nodes.remove(diff_node)

                # Build inner node inside cache_nt using exact socket identifier (Bug #63)
                tex_n = cache_nt.nodes.new("ShaderNodeTexImage")
                tex_n.image = img
                tex_n.location = (0, -rec_idx * 220)
                c_sock = cache_nt.interface.new_socket(
                    out.name, in_out="OUTPUT", socket_type=type_map.get(out.type, "NodeSocketColor")
                )
                c_gout_in = next(
                    (i for i in gout.inputs if i.identifier == c_sock.identifier),
                    gout.inputs[-1] if gout.inputs else None,
                )
                if is_normal_vec:
                    nmap = cache_nt.nodes.new("ShaderNodeNormalMap")
                    nmap.space = "TANGENT"
                    nmap.location = (200, -rec_idx * 220)
                    cache_nt.links.new(tex_n.outputs["Color"], nmap.inputs["Color"])
                    cache_nt.links.new(nmap.outputs["Normal"], c_gout_in)
                else:
                    cache_nt.links.new(tex_n.outputs["Color"], c_gout_in)
    except Exception as exc:
        if cache_nt is not None and cache_nt.name in bpy.data.node_groups:
            bpy.data.node_groups.remove(cache_nt, do_unlink=True)
        for im in created_cache_imgs:
            if im.name in bpy.data.images:
                try:
                    bpy.data.images.remove(im, do_unlink=True)
                except RuntimeError:
                    pass
        _rollback_cloned_groups()
        if operator is not None:
            operator.report({"ERROR"}, f"Smart Cache bake failed: {exc}")
        return False

    # Create reversible wrapper group containing both original node (parked with full settings) & cache_nt
    wrapper_nt = bpy.data.node_groups.new(f"CacheWrapper_{orig_target_name}", "ShaderNodeTree")
    wrapper_nt["bp_is_cache_wrapper"] = True
    wrapper_nt["bp_parked_orig_name"] = orig_target_name
    wrapper_nt["bp_out_src_indices"] = [rec[0] for rec in bake_records]
    wrapper_nt["bp_out_src_idents"] = [rec[2] for rec in bake_records]
    wrapper_nt["bp_out_bake_kinds"] = [
        "CONST" if rec[4] is None else ("NORMAL" if rec[6] else "EMIT") for rec in bake_records
    ]
    wrapper_nt["bp_in_dst_indices"] = [idx for idx, inp in enumerate(target_node.inputs) if inp.is_linked]
    w_gout = wrapper_nt.nodes.new("NodeGroupOutput")
    w_gout.location = (400, 0)

    parked = wrapper_nt.nodes.new(target_node.bl_idname)
    parked.name = orig_target_name
    _copy_node_settings(target_node, parked)
    wrapper_nt["bp_parked_node_name"] = parked.name
    parked.location = (-200, -200)

    # Preserve any upstream links into target_node via Group Input sockets keyed by socket index
    upstream_in_links: list[tuple[int, bpy.types.NodeSocket, bool]] = []
    if any(inp.is_linked for inp in target_node.inputs):
        w_gin = wrapper_nt.nodes.new("NodeGroupInput")
        w_gin.name = "Group Input"
        w_gin.location = (-500, -200)
        for in_idx, inp in enumerate(target_node.inputs):
            if inp.is_linked:
                in_stype = type_map.get(inp.type, "NodeSocketColor")
                wrapper_nt.interface.new_socket(inp.name, in_out="INPUT", socket_type=in_stype)
                w_idx = len(upstream_in_links)
                wrapper_nt.links.new(w_gin.outputs[w_idx], parked.inputs[in_idx])
                upstream_in_links.append((w_idx, inp.links[0].from_socket, bool(inp.links[0].is_muted)))

    w_cache = wrapper_nt.nodes.new("ShaderNodeGroup")
    w_cache.node_tree = cache_nt
    w_cache.name = "BP_Cache_Source"
    w_cache.location = (0, 120)

    for rec_idx, (_src_idx, out_name, _src_ident, _downstream, _img, otype, _is_n) in enumerate(bake_records):
        w_sock = wrapper_nt.interface.new_socket(
            out_name, in_out="OUTPUT", socket_type=type_map.get(otype, "NodeSocketColor")
        )
        w_gout_in = next(
            (i for i in w_gout.inputs if i.identifier == w_sock.identifier),
            w_gout.inputs[rec_idx] if rec_idx < len(w_gout.inputs) else None,
        )
        if w_gout_in is not None:
            wrapper_nt.links.new(w_cache.outputs[rec_idx], w_gout_in)

    wrapper_node = tree.nodes.new("ShaderNodeGroup")
    wrapper_node.node_tree = wrapper_nt
    wrapper_node.label = f"Cache: {target_node.label or orig_target_name}"
    wrapper_node["bp_is_cache"] = True
    wrapper_node.use_custom_color = True
    wrapper_node.color = (0.75, 0.42, 0.08)
    if target_node.parent is not None:
        wrapper_node.parent = target_node.parent
    wrapper_node.location = tuple(target_node.location)

    for w_idx, from_sock, was_muted in upstream_in_links:
        if w_idx < len(wrapper_node.inputs):
            lk_in = tree.links.new(from_sock, wrapper_node.inputs[w_idx])
            if was_muted:
                lk_in.is_muted = True

    for rec_idx, (_src_idx, _out_name, _src_ident, downstream, _img, _otype, _is_n) in enumerate(bake_records):
        for to_sock, was_muted in downstream:
            lk_out = tree.links.new(wrapper_node.outputs[rec_idx], to_sock)
            if was_muted:
                lk_out.is_muted = True

    park_prefix = f"__bp_cache_anim_{wrapper_nt.name}__:"
    if _park_node_animation_paths(tree, orig_target_name, park_prefix) > 0:
        wrapper_nt["bp_anim_park_prefix"] = park_prefix

    tree.nodes.remove(target_node)
    wrapper_nt["bp_cache_upstream_sig"] = upstream_signature(wrapper_node, chain=chain)
    wrapper_nt["bp_cache_uv_sig"] = uv_signature(obj)
    wrapper_node.select = True
    tree.nodes.active = wrapper_node

    if operator:
        operator.report({"INFO"}, f"Cached '{wrapper_node.label}' ({res}px)")
    return True


def is_smart_cache_node(node: bpy.types.Node | None) -> bool:
    """Return True strictly for valid 3D Blend Painter Smart Cache wrapper nodes."""
    if node is None or node.type != "GROUP" or node.node_tree is None:
        return False
    nt = node.node_tree
    if not (node.get("bp_is_cache") or nt.get("bp_is_cache_wrapper")):
        return False
    cache_inner = nt.nodes.get("BP_Cache_Source")
    return bool(
        cache_inner is not None
        and cache_inner.type == "GROUP"
        and cache_inner.node_tree is not None
        and (cache_inner.node_tree.get("bp_is_cache_inner") or cache_inner.node_tree.name.startswith("Cache "))
    )


def revert_cached_node(context: bpy.types.Context, operator=None, *, _tree=None) -> bool:
    """Restore a Smart Cache wrapper back to its live procedural node without breaking other instances."""
    tree = _tree or get_edit_node_tree(context)
    if tree is None or tree.nodes.active is None:
        return False
    wrapper_node = tree.nodes.active
    if not is_smart_cache_node(wrapper_node):
        return False
    wrapper_nt = wrapper_node.node_tree
    cache_inner = wrapper_nt.nodes.get("BP_Cache_Source")

    parked_name = str(wrapper_nt.get("bp_parked_node_name") or "")
    parked = wrapper_nt.nodes.get(parked_name) if parked_name else None
    if parked is None:
        parked = next(
            (n for n in wrapper_nt.nodes if n != cache_inner and n.type not in {"GROUP_INPUT", "GROUP_OUTPUT"}),
            None,
        )
    if parked is None:
        return False

    desired_name = str(wrapper_nt.get("bp_parked_orig_name") or parked.name)
    restored = tree.nodes.new(parked.bl_idname)
    _copy_node_settings(parked, restored)
    if wrapper_node.parent is not None:
        restored.parent = wrapper_node.parent
    restored.location = tuple(wrapper_node.location)

    # Reconnect upstream links via exact parked socket index mapping when available
    w_gin = next((n for n in wrapper_nt.nodes if n.type == "GROUP_INPUT"), None)
    for w_idx, inp in enumerate(wrapper_node.inputs):
        restored_sock = None
        if w_gin is not None and w_idx < len(w_gin.outputs) and w_gin.outputs[w_idx].is_linked:
            for lk in w_gin.outputs[w_idx].links:
                if lk.to_node == parked:
                    for p_idx, p_in in enumerate(parked.inputs):
                        if p_in == lk.to_socket and p_idx < len(restored.inputs):
                            restored_sock = restored.inputs[p_idx]
                            break
                    if restored_sock is not None:
                        break
        if restored_sock is None and inp.name in restored.inputs:
            restored_sock = restored.inputs[inp.name]
        if restored_sock is None:
            continue
        if inp.is_linked:
            in_lk = inp.links[0]
            new_lk = tree.links.new(in_lk.from_socket, restored_sock)
            if in_lk.is_muted:
                new_lk.is_muted = True
        elif hasattr(inp, "default_value") and hasattr(restored_sock, "default_value"):
            try:
                restored_sock.default_value = inp.default_value
            except (TypeError, ValueError):
                pass

    # Bug #63: Reconnect outputs by saved socket identifier -> saved index -> display name fallback
    saved_indices = list(wrapper_nt.get("bp_out_src_indices", ()))
    saved_idents = list(wrapper_nt.get("bp_out_src_idents", ()))
    restored_out_by_ident = {o.identifier: o for o in restored.outputs}
    for w_out_idx, outp in enumerate(wrapper_node.outputs):
        if not outp.is_linked:
            continue
        target_out = None
        if w_out_idx < len(saved_idents):
            target_out = restored_out_by_ident.get(str(saved_idents[w_out_idx]))
        if target_out is None and w_out_idx < len(saved_indices):
            s_idx = int(saved_indices[w_out_idx])
            if 0 <= s_idx < len(restored.outputs):
                target_out = restored.outputs[s_idx]
        if target_out is None:
            target_out = restored.outputs.get(outp.name)
        if target_out is not None:
            for lk in list(outp.links):
                was_muted = bool(lk.is_muted)
                new_lk = tree.links.new(target_out, lk.to_socket)
                if was_muted:
                    new_lk.is_muted = True

    cache_nt = cache_inner.node_tree if cache_inner is not None else None
    cache_images: list[bpy.types.Image] = []
    if cache_nt is not None:
        for n in cache_nt.nodes:
            if n.type == "TEX_IMAGE" and n.image is not None:
                cache_images.append(n.image)

    park_prefix = str(wrapper_nt.get("bp_anim_park_prefix", ""))

    # Detach wrapper BEFORE restoring original node name, animations & pruning shared datablocks (Bug #51)
    tree.nodes.remove(wrapper_node)
    restored.name = desired_name
    _restore_node_animation_paths(tree, desired_name, restored.name, park_prefix)

    if wrapper_nt.users == 0:
        bpy.data.node_groups.remove(wrapper_nt, do_unlink=True)
    if cache_nt is not None and cache_nt.name in bpy.data.node_groups and cache_nt.users == 0:
        bpy.data.node_groups.remove(cache_nt, do_unlink=True)
    for im in cache_images:
        if im.name in bpy.data.images and im.users == 0:
            try:
                bpy.data.images.remove(im, do_unlink=True)
            except RuntimeError:
                pass

    restored.select = True
    tree.nodes.active = restored
    if operator:
        operator.report({"INFO"}, f"Restored procedural node '{restored.label or restored.name}'")
    return True
