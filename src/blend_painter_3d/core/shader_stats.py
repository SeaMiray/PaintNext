"""Reachable shader graph analyzer for EEVEE compile budget & bottleneck detection."""

from __future__ import annotations

from dataclasses import dataclass

import bpy
from bpy.app.handlers import persistent

_STATS_CACHE: dict[int, tuple[int, "ShaderBudgetReport"]] = {}
_CACHE_HANDLER_NAMES = ("load_pre", "load_post", "undo_post", "redo_post")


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


@persistent
def _on_history_or_load_clear_stats(_dummy=None) -> None:
    _STATS_CACHE.clear()


def register_stats_handlers() -> None:
    for h_name in _CACHE_HANDLER_NAMES:
        h_list = getattr(bpy.app.handlers, h_name, None)
        if h_list is not None and _on_history_or_load_clear_stats not in h_list:
            h_list.append(_on_history_or_load_clear_stats)


def unregister_stats_handlers() -> None:
    for h_name in _CACHE_HANDLER_NAMES:
        h_list = getattr(bpy.app.handlers, h_name, None)
        if h_list is None:
            continue
        while _on_history_or_load_clear_stats in h_list:
            h_list.remove(_on_history_or_load_clear_stats)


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
    memo: dict[int, int] | None = None,
    link_maps: dict[int, dict[int, list[bpy.types.NodeLink]]] | None = None,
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
    if ptr in memo:
        return memo[ptr]
    active_stack.add(ptr)

    try:
        in_links = _get_tree_in_links(tree, link_maps)
        is_root = hasattr(tree, "get_output_node") and any(n.type == "OUTPUT_MATERIAL" for n in tree.nodes)

        start_nodes: list[bpy.types.Node] = []
        visited: set[int] = set()
        if is_root:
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
                memo[ptr] = sig
                return sig
            start_nodes.append(out_node)
            visited.add(out_node.as_pointer())
        else:
            gout = _active_output_node(tree, "GROUP_OUTPUT")
            if gout is not None:
                start_nodes.append(gout)
                visited.add(gout.as_pointer())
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

        while worklist:
            n = worklist.pop()
            sub_sig = 0
            is_muted = bool(getattr(n, "mute", False))
            if n.type == "GROUP" and not is_muted and n.node_tree is not None:
                sub_sig = _compute_tree_signature(n.node_tree, active_stack, memo, link_maps)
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
                    sub_sig,
                )
            )
            for inp in n.inputs:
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
                    if fp not in visited:
                        visited.add(fp)
                        worklist.append(fn)

        node_entries.sort()
        link_entries.sort()
        sig = hash((is_root, tuple(node_entries), tuple(link_entries)))
        memo[ptr] = sig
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


def analyze_material(material: bpy.types.Material | None, force: bool = False, *, obj=None) -> ShaderBudgetReport:
    """Analyze material's reachable shader nodes with lightweight caching."""
    if material is None or material.node_tree is None:
        return ShaderBudgetReport()
    nt = material.node_tree
    ptr = nt.as_pointer()
    link_maps: dict[int, dict[int, list[bpy.types.NodeLink]]] = {}
    sig = _compute_tree_signature(nt, link_maps=link_maps)
    cached = _STATS_CACHE.get(ptr)
    if not force and cached is not None and cached[0] == sig:
        report = cached[1]
    else:
        report = _walk_reachable(nt, link_maps=link_maps)
        if len(_STATS_CACHE) >= 128:
            _STATS_CACHE.pop(next(iter(_STATS_CACHE)))
        _STATS_CACHE[ptr] = (sig, report)

    from .cache_management import iter_cache_nodes, stale_cache, uv_signature

    caches = list(iter_cache_nodes(((nt, ()),), per_instance=True))
    if caches and obj is None:
        active = bpy.context.active_object
        obj = active if active is not None and active.active_material == material else None
    uv = uv_signature(obj) if caches else ""
    report.cache_count = len(caches)
    report.stale_cache_count = sum(stale_cache(node, uv, chain=chain) for _tree, chain, node in caches)
    return report


def invalidate_cache() -> None:
    """Clear cached shader budget reports."""
    _STATS_CACHE.clear()
