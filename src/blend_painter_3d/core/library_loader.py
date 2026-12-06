"""Clean-room utility node builder + external .blend library loader and Blender 5.3 GN APIs."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import bpy

from .context_utils import count_real_node_group_users, get_addon_preferences

_HASH_PROP = "bp_library_hash"
_SINGLE_USER_PROP = "bp_library_single_user"

_EXT_LIB_CACHE_KEY: tuple[str, tuple[tuple[str, int, int], ...]] | None = None
_EXT_LIB_GROUPS: dict[str, Path] = {}


def invalidate_external_library_cache() -> None:
    """Clear cached external .blend node-group index."""
    global _EXT_LIB_CACHE_KEY, _EXT_LIB_GROUPS
    _EXT_LIB_CACHE_KEY = None
    _EXT_LIB_GROUPS = {}


def resolve_external_library_path(prefs=None) -> Path | None:
    """Resolve user-configured external node library folder or .blend file if present."""
    if prefs is None:
        prefs = get_addon_preferences()
    raw = str(getattr(prefs, "node_library_dir", "") or "").strip() if prefs is not None else ""
    if not raw:
        return None
    if raw.startswith("//") and not bpy.data.filepath:
        return None
    try:
        resolved = Path(bpy.path.abspath(raw)).expanduser()
        return resolved if resolved.exists() else None
    except (OSError, ValueError):
        return None


def _iter_external_blend_files(root: Path) -> list[Path]:
    try:
        if root.is_file() and root.suffix.lower() == ".blend":
            return [root]
        if not root.is_dir():
            return []
        entries = sorted(root.iterdir())
    except OSError:
        return []
    files = [p for p in entries if p.is_file() and p.suffix.lower() == ".blend"]
    for sub in entries:
        if not sub.is_dir():
            continue
        try:
            sub_entries = sorted(sub.iterdir())
        except OSError:
            continue
        files.extend(p for p in sub_entries if p.is_file() and p.suffix.lower() == ".blend")
    return files


def discover_external_blend_groups(prefs=None) -> dict[str, Path]:
    """Map node group names discovered in user-configured external .blend libraries to their files."""
    global _EXT_LIB_CACHE_KEY, _EXT_LIB_GROUPS
    root = resolve_external_library_path(prefs)
    if root is None:
        invalidate_external_library_cache()
        return {}
    blend_files = _iter_external_blend_files(root)
    sig_items: list[tuple[str, int, int]] = []
    for fp in blend_files:
        try:
            st = fp.stat()
            sig_items.append((str(fp), int(st.st_mtime_ns), int(st.st_size)))
        except OSError:
            continue
    cache_key = (str(root), tuple(sig_items))
    if _EXT_LIB_CACHE_KEY == cache_key:
        return dict(_EXT_LIB_GROUPS)

    mapping: dict[str, Path] = {}
    for fp in blend_files:
        try:
            with bpy.data.libraries.load(str(fp), link=False) as (data_from, _data_to):
                for gname in data_from.node_groups:
                    if not gname.startswith("."):
                        mapping.setdefault(gname, fp)
        except (OSError, RuntimeError):
            continue
    _EXT_LIB_CACHE_KEY = cache_key
    _EXT_LIB_GROUPS = mapping
    return dict(mapping)

_STRUCT_NODE_ATTRS = (
    "operation",
    "data_type",
    "blend_type",
    "clamp",
    "use_clamp",
    "clamp_factor",
    "clamp_result",
    "noise_dimensions",
    "noise_type",
    "normalize",
    "interpolation_type",
    "clamp_type",
    "attribute_name",
    "attribute_type",
    "space",
    "invert",
    "invert_z",
    "component",
    "feature",
    "distance",
    "extension",
    "interpolation",
    "projection",
    "projection_blend",
    "gradient_type",
    "wave_type",
    "bands_direction",
    "rings_direction",
    "wave_profile",
    "voronoi_dimensions",
    "distribution",
    "subsurface_method",
    "samples",
    "only_local",
    "inside",
    "vector_type",
    "convert_from",
    "convert_to",
    "color_space",
    "mode",
    "from_max",
    "is_active_output",
    "uv_map",
    "layer_name",
    "factor_mode",
    "rotation_type",
    "from_instancer",
)


_IMG_NUMERIC_SUFFIX_RE = re.compile(r"\.\d{3}$")


def _nodes_reaching_group_output(tree):
    outputs = [node for node in tree.nodes if node.type == "GROUP_OUTPUT"]
    if not outputs:
        return set()
    output = next((node for node in outputs if node.is_active_output), outputs[0])
    upstream = {}
    for link in tree.links:
        if link.is_valid and not link.is_muted:
            upstream.setdefault(link.to_node, []).append(link.from_node)
    seen = set()
    pending = [output]
    while pending:
        node = pending.pop()
        if node not in seen:
            seen.add(node)
            pending.extend(upstream.get(node, ()))
    return seen


def _hashable_val(val):
    if val is None or isinstance(val, (bool, int, str)):
        return val
    if isinstance(val, float):
        return round(val, 6)
    if hasattr(val, "__len__"):
        try:
            return [_hashable_val(x) for x in list(val)]
        except Exception:
            return str(val)
    return str(val)


def _compute_library_group_hash(
    ng: bpy.types.NodeTree,
    memo: dict[int, str] | None = None,
    visiting: set[int] | None = None,
    *,
    image_key=None,
) -> str:
    """Hash a library group, or its reachable shader graph when given a cache image key."""
    ptr = ng.as_pointer()
    if memo is None:
        memo = {}
    if ptr in memo:
        return memo[ptr]
    if visiting is None:
        visiting = set()
    if ptr in visiting:
        return f"CYCLE:{ng.name}"
    visiting.add(ptr)

    iface_sig = [
        (
            it.item_type,
            getattr(it, "in_out", ""),
            getattr(it, "socket_type", ""),
            it.name,
            getattr(it, "identifier", ""),
            _hashable_val(getattr(it, "default_value", None)),
            _hashable_val(getattr(it, "min_value", None)),
            _hashable_val(getattr(it, "max_value", None)),
        )
        for it in ng.interface.items_tree
    ]

    if image_key is None:
        nodes = sorted(ng.nodes, key=lambda node: (node.name, node.bl_idname))
    else:
        reachable = _nodes_reaching_group_output(ng)
        nodes = [node for node in ng.nodes if node in reachable]
    node_keys = {node: node.name if image_key is None else str(index) for index, node in enumerate(nodes)}
    path_keys = {node.path_from_id(): node_keys[node] for node in nodes} if image_key is not None else {}

    def driver_path(path):
        if not path.startswith('nodes["') or not path_keys:
            return path
        match = re.match(r'nodes\["(?:[^"\\]|\\.)*"\]', path)
        if match and match[0] in path_keys:
            return f"nodes[{path_keys[match[0]]}]{path[match.end():]}"
        return path

    node_sigs = []
    for n in nodes:
        child_h = ""
        if n.type == "GROUP":
            nt = getattr(n, "node_tree", None)
            child_h = _compute_library_group_hash(nt, memo, visiting, image_key=image_key) if nt is not None else "NONE"
        img_sig = ""
        if image_key is not None:
            im = getattr(n, "image", None)
            if im is not None:
                img_sig = image_key(im)
        elif n.type == "TEX_IMAGE":
            im = getattr(n, "image", None)
            if im is not None:
                cspace = getattr(getattr(im, "colorspace_settings", None), "name", "")
                norm_im_name = _IMG_NUMERIC_SUFFIX_RE.sub("", im.name)
                is_dirty = bool(getattr(im, "is_dirty", False))
                img_sig = f"{norm_im_name}:{tuple(im.size)}:{cspace}:{int(is_dirty)}"
            else:
                img_sig = "NONE"
        obj_ref = getattr(n, "object", None)
        obj_sig = obj_ref.name if obj_ref is not None else ""
        attrs_sig = [getattr(n, attr, None) for attr in _STRUCT_NODE_ATTRS]
        ins_sig = [
            (idx, getattr(inp, "identifier", inp.name), _hashable_val(getattr(inp, "default_value", None)))
            for idx, inp in enumerate(n.inputs)
        ]
        outs_sig = [
            (idx, getattr(out, "identifier", out.name), _hashable_val(getattr(out, "default_value", None)))
            for idx, out in enumerate(n.outputs)
            if hasattr(out, "default_value")
        ]
        cr = getattr(n, "color_ramp", None)
        cr_sig = (
            (
                cr.color_mode,
                cr.interpolation,
                cr.hue_interpolation,
                [(round(float(el.position), 6), _hashable_val(el.color)) for el in cr.elements],
            )
            if cr is not None
            else None
        )
        mp = getattr(n, "mapping", None)
        mp_sig = (
            (
                bool(getattr(mp, "use_clip", False)),
                round(float(getattr(mp, "clip_min_x", 0.0)), 6),
                round(float(getattr(mp, "clip_min_y", 0.0)), 6),
                round(float(getattr(mp, "clip_max_x", 1.0)), 6),
                round(float(getattr(mp, "clip_max_y", 1.0)), 6),
                [
                    [
                        (round(float(pt.location.x), 6), round(float(pt.location.y), 6), str(pt.handle_type))
                        for pt in cv.points
                    ]
                    for cv in mp.curves
                ],
            )
            if mp is not None and hasattr(mp, "curves")
            else None
        )
        node_sigs.append(
            (
                node_keys[n],
                n.bl_idname,
                bool(n.mute),
                bool(n.hide) if image_key is None else False,
                child_h,
                img_sig,
                obj_sig,
                _hashable_val(attrs_sig),
                ins_sig,
                outs_sig,
                cr_sig,
                mp_sig,
            )
        )

    link_sigs = sorted(
        (
            node_keys.get(lk.from_node, ""),
            getattr(lk.from_socket, "identifier", "") if lk.from_socket else "",
            node_keys.get(lk.to_node, ""),
            getattr(lk.to_socket, "identifier", "") if lk.to_socket else "",
            bool(lk.is_muted),
            bool(getattr(lk, "is_valid", True)),
        )
        for lk in ng.links
        if image_key is None or (lk.from_node in node_keys and lk.to_node in node_keys)
    )

    anim = getattr(ng, "animation_data", None)
    driver_sigs = []
    if anim is not None and getattr(anim, "drivers", None):
        for fc in anim.drivers:
            drv = getattr(fc, "driver", None)
            if drv is None:
                continue
            vars_sig = [
                (
                    v.name,
                    v.type,
                    [
                        (
                            t.id.name if getattr(t, "id", None) is not None else "",
                            driver_path(t.data_path) if t.id == ng else getattr(t, "data_path", ""),
                            getattr(t, "transform_type", ""),
                            getattr(t, "transform_space", ""),
                        )
                        for t in v.targets
                    ],
                )
                for v in drv.variables
            ]
            driver_sigs.append((driver_path(fc.data_path), int(fc.array_index), drv.type, drv.expression, vars_sig))
        driver_sigs.sort()

    payload = json.dumps(
        {"type": ng.type, "iface": iface_sig, "nodes": node_sigs, "links": link_sigs, "drivers": driver_sigs},
        sort_keys=True,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]
    visiting.discard(ptr)
    memo[ptr] = digest
    return digest


def _resolve_origin_name(group_name: str, lib_names: set[str]) -> str:
    if group_name in lib_names:
        return group_name
    if "." in group_name:
        base, tail = group_name.rsplit(".", 1)
        if tail.isdigit() and base in lib_names:
            return base
    return group_name


def load_node_group_datablock(group_name: str, single_user: bool = False) -> bpy.types.NodeTree:
    """Return pristine NodeTree from built-in clean-room utilities or external .blend libraries."""
    from .utility_nodes import build_builtin_utility_group, has_builtin_utility_group

    existing = None
    was_newly_loaded = False
    memo: dict[int, str] = {}
    pristine_by_key: dict[tuple[str, str], bpy.types.NodeTree] = {}
    for g in bpy.data.node_groups:
        origin = g.get("bp_library_group")
        if not origin or g.get(_SINGLE_USER_PROP):
            continue
        expected_h = g.get(_HASH_PROP)
        if not expected_h:
            continue
        actual_h = _compute_library_group_hash(g, memo=memo)
        if actual_h != expected_h:
            continue
        pristine_by_key.setdefault((str(origin), str(actual_h)), g)
        if origin == group_name and existing is None:
            existing = g

    if existing is None:
        was_newly_loaded = True
        if has_builtin_utility_group(group_name):
            before_ptrs = {g.as_pointer() for g in bpy.data.node_groups}
            loaded = build_builtin_utility_group(group_name)
            new_groups = [g for g in bpy.data.node_groups if g.as_pointer() not in before_ptrs]
            tag_memo: dict[int, str] = {}
            for g in new_groups:
                g["bp_library_group"] = group_name if g == loaded else g.name
                if _SINGLE_USER_PROP in g:
                    del g[_SINGLE_USER_PROP]
                g[_HASH_PROP] = _compute_library_group_hash(g, memo=tag_memo)
            if _HASH_PROP not in loaded:
                loaded["bp_library_group"] = group_name
                loaded[_HASH_PROP] = _compute_library_group_hash(loaded, memo=tag_memo)
            existing = loaded
        else:
            ext_path = discover_external_blend_groups().get(group_name)
            if ext_path is None or not ext_path.is_file():
                raise KeyError(
                    f"Node group '{group_name}' not found in built-in utilities or external node library"
                )
            before_ptrs = {g.as_pointer() for g in bpy.data.node_groups}
            lib_names: set[str] = set()
            with bpy.data.libraries.load(str(ext_path), link=False) as (data_from, data_to):
                lib_names = set(data_from.node_groups)
                if group_name not in lib_names:
                    raise KeyError(f"Node group '{group_name}' not found in {ext_path.name}")
                data_to.node_groups = [group_name]
            loaded = next(
                (g for g in data_to.node_groups if isinstance(g, bpy.types.NodeTree)),
                None,
            )
            if loaded is None:
                loaded = next(
                    (
                        g
                        for g in bpy.data.node_groups
                        if g.as_pointer() not in before_ptrs
                        and (g.name == group_name or g.name.startswith(f"{group_name}."))
                    ),
                    None,
                )
            if loaded is None:
                raise RuntimeError(f"Failed to load node group '{group_name}' from {ext_path.name}")

            new_groups = [g for g in bpy.data.node_groups if g.as_pointer() not in before_ptrs]
            if loaded.bl_idname != "ShaderNodeTree":
                loaded_idname = loaded.bl_idname
                pending_cleanup = list(new_groups)
                while pending_cleanup:
                    removed_any = False
                    rem = []
                    for g in pending_cleanup:
                        try:
                            if g.name not in bpy.data.node_groups:
                                continue
                            if count_real_node_group_users(g) == 0:
                                g.use_fake_user = False
                                bpy.data.node_groups.remove(g, do_unlink=True)
                                removed_any = True
                            else:
                                rem.append(g)
                        except (ReferenceError, RuntimeError):
                            pass
                    if not removed_any:
                        break
                    pending_cleanup = rem
                raise ValueError(
                    f"Node group '{group_name}' in {ext_path.name} is not a ShaderNodeTree ({loaded_idname})"
                )

            origin_by_ptr: dict[int, str] = {}
            tag_memo = {}
            for g in new_groups:
                g_ptr = g.as_pointer()
                origin = group_name if g == loaded else _resolve_origin_name(g.name, lib_names)
                origin_by_ptr[g_ptr] = origin
                _compute_library_group_hash(g, memo=tag_memo)

            canonical_by_key = dict(pristine_by_key)
            rebind_map: dict[int, bpy.types.NodeTree] = {}
            for g in new_groups:
                g_ptr = g.as_pointer()
                key = (origin_by_ptr[g_ptr], tag_memo[g_ptr])
                canon = canonical_by_key.get(key)
                if canon is not None and canon != g:
                    if g == loaded:
                        rebind_map[canon.as_pointer()] = g
                        canonical_by_key[key] = g
                    else:
                        rebind_map[g_ptr] = canon
                else:
                    canonical_by_key[key] = g

            for g in new_groups:
                g_ptr = g.as_pointer()
                if g_ptr in rebind_map:
                    continue
                for n in g.nodes:
                    if n.type == "GROUP" and n.node_tree is not None:
                        repl = rebind_map.get(n.node_tree.as_pointer())
                        if repl is not None:
                            n.node_tree = repl
                g["bp_library_group"] = origin_by_ptr[g_ptr]
                if _SINGLE_USER_PROP in g:
                    del g[_SINGLE_USER_PROP]
                g[_HASH_PROP] = tag_memo[g_ptr]

            if _HASH_PROP not in loaded:
                loaded["bp_library_group"] = group_name
                loaded[_HASH_PROP] = _compute_library_group_hash(loaded, memo={})

            pending_dups = [
                g for g in new_groups if g.as_pointer() in rebind_map and g != loaded
            ]
            while pending_dups:
                removed_any = False
                rem_dups = []
                for g in pending_dups:
                    try:
                        if g.name not in bpy.data.node_groups:
                            continue
                        if count_real_node_group_users(g) == 0:
                            g.use_fake_user = False
                            bpy.data.node_groups.remove(g, do_unlink=True)
                            removed_any = True
                        else:
                            rem_dups.append(g)
                    except (ReferenceError, RuntimeError):
                        pass
                if not removed_any:
                    break
                pending_dups = rem_dups

            existing = loaded

    if single_user:
        if was_newly_loaded and count_real_node_group_users(existing) == 0:
            existing.use_fake_user = False
            existing["bp_library_group"] = group_name
            existing[_SINGLE_USER_PROP] = True
            return existing
        copied = existing.copy()
        copied.use_fake_user = False
        copied["bp_library_group"] = group_name
        copied[_SINGLE_USER_PROP] = True
        return copied
    return existing


def append_node_group(
    group_name: str,
    target_tree: bpy.types.NodeTree,
    single_user: bool = False,
    location: tuple[float, float] | None = None,
) -> bpy.types.ShaderNodeGroup:
    """Instantiate a library node group inside target_tree via fast library load."""
    node_tree = load_node_group_datablock(group_name, single_user=single_user)
    group_node = target_tree.nodes.new(type="ShaderNodeGroup")
    group_node.node_tree = node_tree
    group_node.name = group_name
    group_node.label = group_name
    if location is not None:
        group_node.location = location
    apply_custom_node_color(group_node)
    return group_node


def make_single_user_group(group_node: bpy.types.ShaderNodeGroup) -> bpy.types.NodeTree | None:
    """Make a ShaderNodeGroup's node_tree single-user and mark it non-reusable for library loads."""
    if group_node.node_tree is None:
        return None
    copied = group_node.node_tree.copy()
    copied[_SINGLE_USER_PROP] = True
    group_node.node_tree = copied
    return copied


def apply_custom_node_color(node: bpy.types.Node) -> None:
    """Apply optional preference custom colors to Layer / Mix Layers nodes."""
    prefs = get_addon_preferences()
    if prefs is None or not getattr(prefs, "use_custom_node_color", False):
        return
    tree = getattr(node, "node_tree", None)
    if tree is None:
        return
    name = tree.name
    if name.startswith("BP Layer"):
        node.use_custom_color = True
        node.color = prefs.color_layer
    elif name.startswith("BP Mix Layers") or name.startswith("BP Dynamic Mixer"):
        node.use_custom_color = True
        node.color = prefs.color_mixlayers


def copy_gn_mod_inputs(source_mod: bpy.types.NodesModifier, target_mod: bpy.types.NodesModifier) -> None:
    """Copy Geometry Nodes modifier inputs using Blender 5.2+ properties.inputs API."""
    if source_mod.node_group is None or target_mod.node_group is None:
        return

    src_props = getattr(source_mod, "properties", None)
    dst_props = getattr(target_mod, "properties", None)
    if src_props is not None and dst_props is not None and hasattr(src_props, "inputs") and hasattr(dst_props, "inputs"):
        src_inputs = src_props.inputs
        dst_inputs = dst_props.inputs
        for item in target_mod.node_group.interface.items_tree:
            if item.item_type != "SOCKET" or item.in_out != "INPUT":
                continue
            ident = item.identifier
            if hasattr(src_inputs, ident) and hasattr(dst_inputs, ident):
                src_in = getattr(src_inputs, ident)
                dst_in = getattr(dst_inputs, ident)
                try:
                    if hasattr(src_in, "type") and hasattr(dst_in, "type"):
                        dst_in.type = src_in.type
                    if hasattr(src_in, "attribute_name") and hasattr(dst_in, "attribute_name"):
                        dst_in.attribute_name = src_in.attribute_name
                    if hasattr(src_in, "value") and hasattr(dst_in, "value"):
                        dst_in.value = src_in.value
                except (AttributeError, TypeError, ValueError):
                    pass
        return

    # Fallback for older modifier dict-style properties if encountered
    for item in target_mod.node_group.interface.items_tree:
        if item.item_type != "SOCKET" or item.in_out != "INPUT":
            continue
        ident = item.identifier
        if ident in source_mod:
            try:
                target_mod[ident] = source_mod[ident]
            except (KeyError, TypeError, ValueError):
                pass
