"""Reachable shader graph analyzer for EEVEE compile budget & bottleneck detection."""

from __future__ import annotations

from dataclasses import dataclass, replace

import bpy
from bpy.app.handlers import persistent

_STATS_CACHE: dict[int, tuple[int, "ShaderBudgetReport"]] = {}
_UI_REPORT_CACHE: dict[tuple[int, int], tuple[int, int, "ShaderBudgetReport"]] = {}
_TREE_EPOCH: int = 0
_MESH_EPOCH: int = 0
_CACHE_HANDLER_NAMES = ("load_pre", "load_post", "undo_post", "redo_post")
_IMAGE_CHECK_INTERVAL = 2.0
_UI_IMAGE_DIGESTS: dict[int, str | None] = {}
_IMAGE_WATCHES = {}


def mesh_geom_epoch() -> int:
    """Monotonic counter incremented whenever a Mesh datablock updates or scene history reloads."""
    return _MESH_EPOCH


def tree_edit_epoch() -> int:
    """Monotonic counter incremented whenever a Material or NodeTree updates or scene history reloads."""
    return _TREE_EPOCH


def bump_mesh_epoch() -> None:
    global _MESH_EPOCH
    _MESH_EPOCH += 1


def bump_tree_epoch() -> None:
    global _TREE_EPOCH
    _TREE_EPOCH += 1


@dataclass(slots=True)
class ShaderBudgetReport:
    total_nodes: int = 0
    tex_nodes: int = 0
    bump_nodes: int = 0
    ao_bevel_nodes: int = 0
    ao_bevel_samples: int = 0
    image_nodes: int = 0
    cache_count: int = 0
    stale_cache_count: int = 0
    tier: str = "SAFE"  # SAFE | MODERATE | HEAVY | RISK
    icon: str = "CHECKMARK"
    hint: str = "Light & fast for EEVEE"
    has_cached_images: bool = False


def watch_cached_images(context, material, obj):
    area = context.area
    if area is None or bpy.app.background:
        return
    _IMAGE_WATCHES[area.as_pointer()] = (material, obj)
    if not bpy.app.timers.is_registered(_poll_cached_images):
        bpy.app.timers.register(_poll_cached_images, first_interval=_IMAGE_CHECK_INTERVAL)


def _poll_cached_images():
    watched = _IMAGE_WATCHES.copy()
    _IMAGE_WATCHES.clear()
    _UI_IMAGE_DIGESTS.clear()
    if not watched:
        return None

    inspected = set()
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            watch = watched.pop(area.as_pointer(), None)
            if watch is None or area.type != "NODE_EDITOR" or not area.spaces.active.show_region_ui:
                continue
            material, obj = watch
            try:
                key = (material.session_uid, obj.session_uid if obj is not None else 0)
                if key not in inspected:
                    with bpy.context.temp_override(window=window, area=area):
                        analyze_material(material, obj=obj, from_ui=True, _poll_images=True)
                    inspected.add(key)
            except ReferenceError:
                continue
            # A visible panel renews its watch on redraw. Closed panels stop polling.
            area.tag_redraw()
    return _IMAGE_CHECK_INTERVAL if inspected else None


def _stop_image_polling():
    _IMAGE_WATCHES.clear()
    _UI_IMAGE_DIGESTS.clear()
    if bpy.app.timers.is_registered(_poll_cached_images):
        bpy.app.timers.unregister(_poll_cached_images)


@persistent
def _on_history_or_load_clear_stats(_dummy=None) -> None:
    global _TREE_EPOCH, _MESH_EPOCH
    _STATS_CACHE.clear()
    _UI_REPORT_CACHE.clear()
    _stop_image_polling()
    _TREE_EPOCH += 1
    _MESH_EPOCH += 1


@persistent
def _on_depsgraph_bump_epochs(_scene, depsgraph=None) -> None:
    global _TREE_EPOCH, _MESH_EPOCH
    if depsgraph is None:
        _TREE_EPOCH += 1
        _MESH_EPOCH += 1
        return
    if depsgraph.id_type_updated("MATERIAL") or depsgraph.id_type_updated("NODETREE"):
        _TREE_EPOCH += 1
    if depsgraph.id_type_updated("MESH"):
        _MESH_EPOCH += 1


def register_stats_handlers() -> None:
    for h_name in _CACHE_HANDLER_NAMES:
        h_list = getattr(bpy.app.handlers, h_name, None)
        if h_list is not None and _on_history_or_load_clear_stats not in h_list:
            h_list.append(_on_history_or_load_clear_stats)
    if _on_depsgraph_bump_epochs not in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.append(_on_depsgraph_bump_epochs)


def unregister_stats_handlers() -> None:
    _stop_image_polling()
    for h_name in _CACHE_HANDLER_NAMES:
        h_list = getattr(bpy.app.handlers, h_name, None)
        if h_list is None:
            continue
        while _on_history_or_load_clear_stats in h_list:
            h_list.remove(_on_history_or_load_clear_stats)
    while _on_depsgraph_bump_epochs in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.remove(_on_depsgraph_bump_epochs)


def _get_tree_in_links(
    tree: bpy.types.NodeTree,
    link_maps: dict[int, dict[int, list[bpy.types.NodeLink]]],
) -> dict[int, list[bpy.types.NodeLink]]:
    ptr = tree.as_pointer()
    cached = link_maps.get(ptr)
    if cached is not None:
        return cached
    in_map: dict[int, list[bpy.types.NodeLink]] = {}
    for lk in tree.links:
        if not lk.is_muted and getattr(lk, "is_valid", True):
            ts = lk.to_socket
            if ts is not None:
                in_map.setdefault(ts.as_pointer(), []).append(lk)
    link_maps[ptr] = in_map
    return in_map


def _active_output_node(tree: bpy.types.NodeTree, node_type: str = "OUTPUT_MATERIAL") -> bpy.types.Node | None:
    if node_type == "OUTPUT_MATERIAL":
        if hasattr(tree, "get_output_node"):
            return tree.get_output_node("EEVEE") or tree.get_output_node("ALL")
        for target in ("EEVEE", "ALL"):
            for n in tree.nodes:
                if (
                    n.type == node_type
                    and getattr(n, "is_active_output", True)
                    and getattr(n, "target", "ALL") == target
                ):
                    return n
        for target in ("EEVEE", "ALL"):
            for n in tree.nodes:
                if n.type == node_type and getattr(n, "target", "ALL") == target:
                    return n
        return None
    for n in tree.nodes:
        if n.type == node_type and getattr(n, "is_active_output", True):
            return n
    for n in tree.nodes:
        if n.type == node_type:
            return n
    return None


def _compute_tree_signature(
    tree: bpy.types.NodeTree,
    active_stack: set[int] | None = None,
    memo: dict[tuple[int, frozenset[str] | None], int] | None = None,
    link_maps: dict[int, dict[int, list[bpy.types.NodeLink]]] | None = None,
    *,
    is_root: bool = True,
    target_output_ids: frozenset[str] | None = None,
) -> int:
    """Compute topology & property fingerprint over topologically reachable upstream nodes (DAG-memoized)."""
    if active_stack is None:
        active_stack = set()
    if memo is None:
        memo = {}
    if link_maps is None:
        link_maps = {}
    ptr = tree.as_pointer()
    if ptr in active_stack:
        return ptr
    mkey = (ptr, target_output_ids if not is_root else None)
    if mkey in memo:
        return memo[mkey]
    active_stack.add(ptr)

    try:
        in_links = _get_tree_in_links(tree, link_maps)
        treat_as_root = bool(is_root and hasattr(tree, "get_output_node") and any(n.type == "OUTPUT_MATERIAL" for n in tree.nodes))

        start_nodes: list[bpy.types.Node] = []
        visited: set[int] = set()
        custom_root_inputs: dict[int, list[bpy.types.NodeSocket]] = {}
        if treat_as_root:
            out_node = _active_output_node(tree, "OUTPUT_MATERIAL")
            if out_node is None:
                # Material has only non-EEVEE (e.g. CYCLES) outputs -> EEVEE budget is zero unless an EEVEE/ALL output is added
                sig = hash((
                    "CYCLES_ONLY",
                    tuple(
                        sorted(
                            (n.name, getattr(n, "target", "ALL"), bool(getattr(n, "is_active_output", True)))
                            for n in tree.nodes
                            if n.type == "OUTPUT_MATERIAL"
                        )
                    ),
                ))
                memo[mkey] = sig
                return sig
            start_nodes.append(out_node)
            visited.add(out_node.as_pointer())
        else:
            gout = _active_output_node(tree, "GROUP_OUTPUT")
            if gout is not None:
                start_nodes.append(gout)
                visited.add(gout.as_pointer())
                if target_output_ids is not None:
                    custom_root_inputs[gout.as_pointer()] = [
                        inp for inp in gout.inputs
                        if inp.identifier in target_output_ids or inp.name in target_output_ids
                    ]
            else:
                for n in tree.nodes:
                    if n.type not in {"OUTPUT_MATERIAL", "GROUP_INPUT", "GROUP_OUTPUT", "REROUTE", "FRAME"}:
                        np = n.as_pointer()
                        if np not in visited:
                            visited.add(np)
                            start_nodes.append(n)

        worklist = list(start_nodes)
        node_entries = []
        link_entries = []
        group_req_outs: dict[int, tuple[bpy.types.Node, set[str]]] = {}

        while worklist:
            n = worklist.pop()
            is_muted = bool(getattr(n, "mute", False))
            bump_str = 0.0
            if n.type == "BUMP":
                s_in = n.inputs.get("Strength")
                if s_in is not None and (s_in.as_pointer() not in in_links):
                    bump_str = round(float(s_in.default_value), 4)
            node_entries.append(
                (
                    n.name,
                    n.bl_idname,
                    is_muted,
                    getattr(n, "target", "ALL") if n.type == "OUTPUT_MATERIAL" else "",
                    getattr(n, "is_active_output", True) if n.type in {"OUTPUT_MATERIAL", "GROUP_OUTPUT"} else False,
                    int(getattr(n, "samples", 0)) if n.type in {"AMBIENT_OCCLUSION", "BEVEL"} else 0,
                    bump_str,
                    n.node_tree.as_pointer() if (n.type == "GROUP" and not is_muted and n.node_tree is not None) else 0,
                )
            )
            inputs_to_walk = custom_root_inputs.get(n.as_pointer(), n.inputs)
            for inp in inputs_to_walk:
                for lk in in_links.get(inp.as_pointer(), ()):
                    fn = lk.from_node
                    fs = lk.from_socket
                    if fn is None:
                        continue
                    link_entries.append(
                        (
                            fn.name,
                            fs.identifier if fs is not None else "",
                            n.name,
                            inp.identifier,
                        )
                    )
                    fp = fn.as_pointer()
                    if fn.type == "GROUP" and not getattr(fn, "mute", False) and fn.node_tree is not None:
                        out_id = (fs.identifier or fs.name) if fs is not None else ""
                        if out_id:
                            group_req_outs.setdefault(fp, (fn, set()))[1].add(out_id)
                        else:
                            group_req_outs.setdefault(fp, (fn, set()))[1].add("__ALL__")
                    if fp not in visited:
                        visited.add(fp)
                        worklist.append(fn)

        sub_sigs = []
        for gnode, req_outs in group_req_outs.values():
            req_arg = None if "__ALL__" in req_outs else frozenset(req_outs)
            sub_sigs.append(
                (
                    gnode.name,
                    _compute_tree_signature(
                        gnode.node_tree,
                        active_stack,
                        memo,
                        link_maps,
                        is_root=False,
                        target_output_ids=req_arg,
                    ),
                )
            )

        node_entries.sort()
        link_entries.sort()
        sub_sigs.sort()
        sig = hash((treat_as_root, tuple(node_entries), tuple(link_entries), tuple(sub_sigs)))
        memo[mkey] = sig
        return sig
    finally:
        active_stack.remove(ptr)


_ZERO_COUNTS = (0, 0, 0, 0, 0, 0)  # total, tex, bump, ao_bevel, ao_bevel_samples, image


def _analyze_subtree(
    tree: bpy.types.NodeTree,
    target_output_ids: frozenset[str] | None,
    active_stack: frozenset[int],
    memo: dict[tuple[int, frozenset[str] | None], tuple[tuple[int, int, int, int, int, int], frozenset[str]]],
    link_maps: dict[int, dict[int, list[bpy.types.NodeLink]]],
) -> tuple[tuple[int, int, int, int, int, int], frozenset[str]]:
    """Memoized reachable shader walk returning (counts_6tuple, used_group_input_identifiers)."""
    ptr = tree.as_pointer()
    if ptr in active_stack:
        return (_ZERO_COUNTS, frozenset())

    memo_key = (ptr, target_output_ids)
    cached = memo.get(memo_key)
    if cached is not None:
        return cached

    in_links = _get_tree_in_links(tree, link_maps)
    next_stack = active_stack | {ptr}
    total_nodes = 0
    tex_nodes = 0
    bump_nodes = 0
    ao_bevel_nodes = 0
    ao_bevel_samples = 0
    image_nodes = 0

    used_group_inputs: set[str] = set()
    counted_local: set[bpy.types.Node] = set()
    visited_local: set[bpy.types.Node] = set()
    visited_muted_outs: set[tuple[bpy.types.Node, str]] = set()
    group_req_outs: dict[bpy.types.Node, set[str]] = {}
    group_queued_ins: dict[bpy.types.Node, set[str]] = {}
    worklist: list[bpy.types.Node] = []
    pending_sockets: list[bpy.types.NodeSocket] = []

    if target_output_ids is None:
        out_node = _active_output_node(tree, "OUTPUT_MATERIAL")
        if out_node is None:
            if any(n.type == "OUTPUT_MATERIAL" for n in tree.nodes):
                res = (_ZERO_COUNTS, frozenset())
                memo[memo_key] = res
                return res
            for n in tree.nodes:
                if getattr(n, "mute", False):
                    continue
                if n.type not in {"OUTPUT_MATERIAL", "GROUP_INPUT", "GROUP_OUTPUT", "REROUTE", "FRAME"}:
                    if n.type == "GROUP" and n.node_tree is not None:
                        for outp in n.outputs:
                            group_req_outs.setdefault(n, set()).add(outp.identifier or outp.name)
                    elif n not in visited_local:
                        visited_local.add(n)
                        worklist.append(n)
        else:
            visited_local.add(out_node)
            worklist.append(out_node)
    else:
        gout = _active_output_node(tree, "GROUP_OUTPUT")
        if gout is None:
            res = (_ZERO_COUNTS, frozenset())
            memo[memo_key] = res
            return res
        visited_local.add(gout)
        for inp in gout.inputs:
            if inp.identifier in target_output_ids or inp.name in target_output_ids:
                pending_sockets.append(inp)

    while worklist or pending_sockets:
        while pending_sockets:
            inp_sock = pending_sockets.pop()
            for lk in in_links.get(inp_sock.as_pointer(), ()):
                fn = lk.from_node
                fs = lk.from_socket
                if fn is None:
                    continue
                if fn.type == "GROUP_INPUT":
                    if fs is not None:
                        used_group_inputs.add(fs.identifier or fs.name)
                    continue
                if getattr(fn, "mute", False):
                    out_id = (fs.identifier or fs.name) if fs is not None else ""
                    m_key = (fn, out_id)
                    if m_key not in visited_muted_outs:
                        visited_muted_outs.add(m_key)
                        for il in getattr(fn, "internal_links", ()):
                            if (fs is None or il.to_socket == fs) and il.from_socket is not None:
                                pending_sockets.append(il.from_socket)
                    continue
                if fn.type == "GROUP" and fn.node_tree is not None:
                    out_key = (fs.identifier or fs.name) if fs is not None else "__ALL__"
                    reqs = group_req_outs.setdefault(fn, set())
                    queued_ins = group_queued_ins.setdefault(fn, set())
                    if out_key not in reqs:
                        reqs.add(out_key)
                        if fn.node_tree.as_pointer() not in next_stack:
                            out_filter = None if out_key == "__ALL__" else frozenset({out_key})
                            _, sub_used = _analyze_subtree(fn.node_tree, out_filter, next_stack, memo, link_maps)
                            for g_inp in fn.inputs:
                                inp_key = g_inp.identifier or g_inp.name
                                if inp_key in sub_used and inp_key not in queued_ins:
                                    queued_ins.add(inp_key)
                                    pending_sockets.append(g_inp)
                    continue
                if fn not in visited_local:
                    visited_local.add(fn)
                    worklist.append(fn)

        if worklist:
            node = worklist.pop()
            if (
                not getattr(node, "mute", False)
                and node.type not in {"OUTPUT_MATERIAL", "GROUP_INPUT", "GROUP_OUTPUT", "REROUTE", "FRAME", "GROUP"}
            ):
                if node not in counted_local:
                    counted_local.add(node)
                    total_nodes += 1
                    if node.bl_idname == "ShaderNodeTexImage":
                        image_nodes += 1
                    elif node.bl_idname.startswith("ShaderNodeTex"):
                        tex_nodes += 1
                    if node.type == "BUMP":
                        strength_inp = node.inputs.get("Strength")
                        if (
                            strength_inp is None
                            or (strength_inp.as_pointer() in in_links)
                            or strength_inp.default_value > 1e-5
                        ):
                            bump_nodes += 1
                    if node.type in {"AMBIENT_OCCLUSION", "BEVEL"}:
                        ao_bevel_nodes += 1
                        ao_bevel_samples += int(getattr(node, "samples", 8))

            for inp in node.inputs:
                pending_sockets.append(inp)

    # Accumulate child group counts once per group instance using all requested outputs combined
    for gnode, req_outs in group_req_outs.items():
        if gnode.node_tree is None or gnode.node_tree.as_pointer() in next_stack:
            continue
        req_arg = None if "__ALL__" in req_outs else frozenset(req_outs)
        sub_counts, _ = _analyze_subtree(gnode.node_tree, req_arg, next_stack, memo, link_maps)
        total_nodes += sub_counts[0]
        tex_nodes += sub_counts[1]
        bump_nodes += sub_counts[2]
        ao_bevel_nodes += sub_counts[3]
        ao_bevel_samples += sub_counts[4]
        image_nodes += sub_counts[5]

    counts = (total_nodes, tex_nodes, bump_nodes, ao_bevel_nodes, ao_bevel_samples, image_nodes)
    result = (counts, frozenset(used_group_inputs))
    memo[memo_key] = result
    return result


def _walk_reachable(
    tree: bpy.types.NodeTree,
    link_maps: dict[int, dict[int, list[bpy.types.NodeLink]]] | None = None,
) -> ShaderBudgetReport:
    if link_maps is None:
        link_maps = {}
    counts, _ = _analyze_subtree(tree, None, frozenset(), {}, link_maps)
    report = ShaderBudgetReport(
        total_nodes=counts[0],
        tex_nodes=counts[1],
        bump_nodes=counts[2],
        ao_bevel_nodes=counts[3],
        ao_bevel_samples=counts[4],
        image_nodes=counts[5],
    )

    score = report.total_nodes + report.tex_nodes * 3 + report.bump_nodes * 8 + report.ao_bevel_nodes * 18
    if report.ao_bevel_nodes >= 2 or report.bump_nodes >= 5 or report.tex_nodes >= 35 or score >= 280:
        report.tier = "RISK"
        report.icon = "CANCEL"
        if report.bump_nodes >= 3:
            report.hint = "High Bump count -> Convert Normal Stack or Cache"
        elif report.ao_bevel_nodes >= 1:
            report.hint = "Heavy AO/Bevel -> Use EEVEE Curvature or Cache"
        else:
            report.hint = "Near EEVEE shader limit -> Cache heavy branches"
    elif report.bump_nodes >= 3 or report.ao_bevel_nodes >= 1 or report.tex_nodes >= 18 or score >= 150:
        report.tier = "HEAVY"
        report.icon = "ERROR"
        if report.bump_nodes >= 3:
            report.hint = "Multiple Bumps -> Consider BP Height Stack"
        elif report.ao_bevel_nodes >= 1:
            report.hint = "AO/Bevel active -> EEVEE Curvature is faster"
        else:
            report.hint = "Moderate-heavy graph -> DLSS preview or Cache recommended"
    elif score >= 60:
        report.tier = "MODERATE"
        report.icon = "CHECKMARK"
        report.hint = "Good EEVEE compile speed"
    else:
        report.tier = "SAFE"
        report.icon = "CHECKMARK"
        report.hint = "Fast & light for EEVEE"

    return report


def analyze_material(
    material: bpy.types.Material | None,
    force: bool = False,
    *,
    obj=None,
    from_ui: bool = False,
    _poll_images: bool = False,
) -> ShaderBudgetReport:
    """Analyze material's reachable shader nodes with lightweight caching."""
    if material is None or material.node_tree is None:
        return ShaderBudgetReport()
    nt = material.node_tree
    ptr = nt.as_pointer()
    resolved_obj = obj
    if resolved_obj is None:
        active = bpy.context.active_object
        resolved_obj = active if active is not None and active.active_material == material else None
    obj_ptr = resolved_obj.as_pointer() if resolved_obj is not None else 0

    if from_ui and not force and not _poll_images:
        ui_hit = _UI_REPORT_CACHE.get((ptr, obj_ptr))
        if ui_hit is not None and ui_hit[0] == _TREE_EPOCH and ui_hit[1] == _MESH_EPOCH:
            return ui_hit[2]

    link_maps: dict[int, dict[int, list[bpy.types.NodeLink]]] = {}
    sig = _compute_tree_signature(nt, link_maps=link_maps, is_root=True)
    cached = _STATS_CACHE.get(ptr)
    if not force and cached is not None and cached[0] == sig:
        base_report = cached[1]
    else:
        base_report = _walk_reachable(nt, link_maps=link_maps)
        if len(_STATS_CACHE) >= 128:
            _STATS_CACHE.pop(next(iter(_STATS_CACHE)))
        _STATS_CACHE[ptr] = (sig, base_report)

    from .cache_management import iter_cache_nodes, stale_cache, uv_signature

    caches = list(iter_cache_nodes(((nt, ()),), per_instance=True))
    uv = uv_signature(resolved_obj) if caches else ""
    digests = _UI_IMAGE_DIGESTS if from_ui else {}
    dependencies = set()
    stale_cnt = sum(
        stale_cache(node, uv, chain=chain, digests=digests,
                    read_images=_poll_images or not from_ui, dependencies=dependencies)
        for _tree, chain, node in caches
    )
    report = replace(base_report, cache_count=len(caches), stale_cache_count=stale_cnt,
                     has_cached_images=bool(dependencies))
    if from_ui:
        if len(_UI_REPORT_CACHE) >= 128:
            _UI_REPORT_CACHE.pop(next(iter(_UI_REPORT_CACHE)))
        _UI_REPORT_CACHE[(ptr, obj_ptr)] = (_TREE_EPOCH, _MESH_EPOCH, report)
    return report


def invalidate_cache() -> None:
    """Clear cached shader budget reports."""
    global _TREE_EPOCH, _MESH_EPOCH
    _STATS_CACHE.clear()
    _UI_REPORT_CACHE.clear()
    _UI_IMAGE_DIGESTS.clear()
    _TREE_EPOCH += 1
    _MESH_EPOCH += 1
