"""Smart Cache signatures, channel selection, and reversible live evaluation."""

from contextlib import contextmanager
from hashlib import blake2b
import math

import bpy
import numpy as np

from . import bake_presets
from .library_loader import _compute_library_group_hash
from .node_builders import mix_sockets

SURFACE_NORMAL = object()
_SIGNATURE_VERSION = 2


def _socket_default(socket):
    value = getattr(socket, "default_value", None)
    if isinstance(value, (float, bool, int)):
        return value
    if socket.type in {"VECTOR", "RGBA"} and value is not None:
        return tuple(value)
    return None


def _adapt_constant(output, socket, value):
    if (value is None or output.type == socket.type
            or {output.type, socket.type} <= {"VALUE", "INT", "BOOLEAN"}):
        return value
    if socket.type == "RGBA" and output.type == "VALUE":
        return (value, value, value, 1.0)
    return None


def resolve_constant_vector_or_color(output, group_stack=()):
    """Resolve a provably uniform output or the unperturbed surface normal."""
    memo = {}
    link_maps = {}

    def input_value(socket, stack):
        if socket is None:
            return None
        source = bake_presets._follow_reroutes(socket, link_maps)
        if source is None:
            return _socket_default(socket)
        return _adapt_constant(source, socket, evaluate(source, stack))

    def evaluate(socket, stack):
        if len(stack) > 64:
            return None
        key = (socket, stack)
        if key not in memo:
            memo[key] = None
            memo[key] = compute(socket, stack)
        return memo[key]

    def compute(socket, stack):
        node = socket.node

        def value(name):
            return input_value(node.inputs[name], stack)

        if node.mute:
            for link in node.internal_links:
                if link.to_socket == socket:
                    return input_value(link.from_socket, stack)
            return None
        if node.type in {"VALUE", "RGB"}:
            return _socket_default(socket)
        if node.type == "NEW_GEOMETRY" and socket.name == "Normal":
            return SURFACE_NORMAL
        if node.type == "GROUP" and node.node_tree is not None:
            end = bake_presets._find_active_group_output(node.node_tree)
            if end is not None:
                group_input = bake_presets._match_socket(end.inputs, socket, bake_presets._socket_index(node.outputs, socket))
                return input_value(group_input, (*stack, node))
        if node.type == "GROUP_INPUT" and stack:
            group = stack[-1]
            group_input = bake_presets._match_socket(group.inputs, socket, bake_presets._socket_index(node.outputs, socket))
            return input_value(group_input, stack[:-1])
        if node.type == "HUE_SAT" and (value("Hue"), value("Saturation"), value("Value")) == (0.5, 1.0, 1.0):
            return value("Color")
        if node.type == "MIX" and node.data_type in {"FLOAT", "VECTOR", "RGBA"}:
            if node.data_type == "VECTOR" and node.factor_mode != "UNIFORM":
                return None
            fac_sock, a_sock, b_sock, chosen_output = mix_sockets(node)
            factor = input_value(fac_sock, stack)
            if socket != chosen_output or not isinstance(factor, (bool, float, int)):
                return None
            if node.clamp_factor:
                factor = min(max(factor, 0.0), 1.0)
            a = input_value(a_sock, stack)
            if factor == 0:
                return a
            if node.data_type == "RGBA" and node.blend_type != "MIX":
                return None
            b = input_value(b_sock, stack)
            if factor == 1:
                return b
            if a is None or b is None:
                return None
            if a is SURFACE_NORMAL or b is SURFACE_NORMAL:
                return SURFACE_NORMAL if a is b else None
            if isinstance(a, tuple) and isinstance(b, tuple):
                return tuple(x + factor * (y - x) for x, y in zip(a, b))
            if isinstance(a, (float, int)) and isinstance(b, (float, int)):
                return a + factor * (b - a)
        if node.type == "VECT_MATH" and node.operation in {"NORMALIZE", "LENGTH"}:
            vector = value(0)
            if vector is SURFACE_NORMAL:
                return 1.0 if node.operation == "LENGTH" else vector
            if isinstance(vector, tuple):
                length = math.sqrt(sum(axis * axis for axis in vector))
                if node.operation == "LENGTH":
                    return length
                return tuple(axis / length for axis in vector) if length else vector
        if node.type == "MATH" and node.operation == "GREATER_THAN":
            a, b = value(0), value(1)
            if isinstance(a, (float, int)) and isinstance(b, (float, int)):
                result = float(a > b)
                return result
        return None

    try:
        return evaluate(output, group_stack)
    except RecursionError:
        return None


def constant_output(tree, value, socket_type):
    if value is SURFACE_NORMAL:
        node = tree.nodes.new("ShaderNodeNewGeometry")
        return node.outputs["Normal"]
    if socket_type == "RGBA" and isinstance(value, tuple):
        node = tree.nodes.new("ShaderNodeRGB")
        node.outputs[0].default_value = value
        return node.outputs[0]
    if socket_type == "VECTOR" and isinstance(value, tuple):
        node = tree.nodes.new("ShaderNodeCombineXYZ")
        for socket, component in zip(node.inputs, value):
            socket.default_value = component
        return node.outputs[0]
    node = tree.nodes.new("ShaderNodeValue")
    node.outputs[0].default_value = float(value)
    return node.outputs[0]


def _resolve_parked_output(nt, parked, rec_idx, fallback_name=""):
    """Find the parked node output behind cache record `rec_idx` (identifier, then index, then name)."""
    idents = list(nt.get("bp_out_src_idents", ()))
    if rec_idx < len(idents):
        for output in parked.outputs:
            if output.identifier == str(idents[rec_idx]):
                return output
    indices = list(nt.get("bp_out_src_indices", ()))
    if rec_idx < len(indices) and 0 <= int(indices[rec_idx]) < len(parked.outputs):
        return parked.outputs[int(indices[rec_idx])]
    return parked.outputs.get(fallback_name) if fallback_name else None


def parked_node(wrapper):
    nt = wrapper.node_tree
    return nt.nodes.get(str(nt.get("bp_parked_node_name", "")))


def cache_is_layer(node):
    if node is None or node.type != "GROUP" or node.node_tree is None:
        return False
    if node.node_tree.get("bp_is_cache_wrapper"):
        node = parked_node(node)
    return bool(node and node.type == "GROUP" and node.node_tree
                and (node.node_tree.get("bp_is_layer") or node.node_tree.get("bp_is_mix_layers")))


def _upstream_graph_signature(wrapper, chain, image_key=None):
    """Follow Group Inputs out through the baked instance path."""
    stack0 = tuple(item[1] if isinstance(item, tuple) else item for item in (chain or ()))
    pending = [(wrapper, stack0)]
    seen = set()
    entries = []
    group_memo, link_maps, node_keys = {}, {}, {}

    def node_key(node):
        if image_key is None:
            return node.name
        return str(node_keys.setdefault(node, len(node_keys)))

    while pending:
        node, stack = pending.pop()
        key = (node.as_pointer(), tuple(group.as_pointer() for group in stack))
        if key in seen:
            continue
        seen.add(key)
        tree = node.id_data
        links = bake_presets._get_tree_in_links(tree, link_maps)
        active = [links[s.as_pointer()] for s in node.inputs if s.as_pointer() in links]
        source = parked_node(node) if node.type == "GROUP" and node.node_tree and node.node_tree.get("bp_is_cache_wrapper") else node
        if source is None:
            source = node
        subgroup = getattr(source, "node_tree", None)
        graph_hash = _compute_library_group_hash(subgroup, group_memo, image_key=image_key) if subgroup is not None else ""
        key = node_key(node)
        source_image = getattr(source, "image", None)
        if source_image is not None and image_key is not None:
            entries.append((key, "IMAGE", image_key(source_image)))
        entries.append((
            key, source.bl_idname, bool(node.mute), bool(source.mute),
            bake_presets._node_feature_socket_sig(node, links, include_image=image_key is None),
            bake_presets._node_feature_socket_sig(source, include_image=image_key is None) if source != node else (),
            graph_hash,
            sorted((node_key(lk.from_node), lk.from_socket.identifier, lk.to_socket.identifier) for lk in active),
        ))
        for link in active:
            current, current_stack = link, stack
            while current is not None and current.from_node.type == "GROUP_INPUT" and current_stack:
                outer = current_stack[-1]
                outer_stack = current_stack[:-1]
                outer_in = bake_presets._match_socket(
                    outer.inputs, current.from_socket,
                    bake_presets._socket_index(current.from_node.outputs, current.from_socket),
                )
                if outer_in is None:
                    current = None
                    break
                outer_links = bake_presets._get_tree_in_links(outer.id_data, link_maps)
                external = outer_links.get(outer_in.as_pointer())
                label = f"__outer_{len(current_stack)}:{outer_in.identifier}"
                if external is None:
                    entries.append((label, "VAL", bool(outer.mute), _socket_default(outer_in)))
                    current = None
                    break
                entries.append((label, "LINK", bool(outer.mute), node_key(external.from_node),
                                external.from_socket.identifier, bool(external.is_muted)))
                current, current_stack = external, outer_stack
            if current is not None:
                pending.append((current.from_node, current_stack))
    entries.sort(key=lambda entry: (str(entry[0]), repr(entry)))
    return blake2b(repr(entries).encode("utf-8"), digest_size=16).hexdigest()


def _graph_and_images(wrapper, chain):
    # Record image bindings in graph order. Datablock identity deduplicates reads within
    # an inspection and is never written to the blend file.
    images = {}

    def image_key(image):
        return images.setdefault(image, len(images))

    return _upstream_graph_signature(wrapper, chain, image_key), tuple(images)


def _image_digest(image):
    from .udim_atlas import read_all_udim_tiles_rgba, read_single_image_rgba

    try:
        if image.source == "TILED":
            tiles = read_all_udim_tiles_rgba(image, [tile.number for tile in image.tiles], live=True)
        else:
            pixels = read_single_image_rgba(image)
            tiles = {0: pixels} if pixels is not None else None
        if not tiles:
            return None
        digest = blake2b(digest_size=16)
        digest.update(repr((image.source, image.colorspace_settings.name, image.alpha_mode)).encode("utf-8"))
        for tile, (pixels, width, height) in sorted(tiles.items()):
            digest.update(repr((tile, width, height)).encode("utf-8"))
            digest.update(np.ascontiguousarray(pixels, dtype="<f4"))
        return digest.hexdigest()
    except (OSError, RuntimeError, ValueError):
        return None


def _image_signatures(images, digests, *, read_images):
    result = []
    for image in images:
        key = image.session_uid
        if read_images and key not in digests:
            digests[key] = _image_digest(image)
        result.append(digests.get(key))
    return result


def record_cache_signature(wrapper, chain, obj, *, digests=None):
    graph, images = _graph_and_images(wrapper, chain)
    signatures = _image_signatures(images, {} if digests is None else digests, read_images=True)
    nt = wrapper.node_tree
    nt["bp_cache_sig_version"] = _SIGNATURE_VERSION
    nt["bp_cache_upstream_sig"] = graph
    nt["bp_cache_image_sigs"] = ",".join(signature or "?" for signature in signatures)
    nt["bp_cache_uv_sig"] = uv_signature(obj)


def uv_signature(obj):
    if obj is None or obj.type != "MESH":
        return ""
    uv_layers = obj.data.uv_layers
    uv = next((layer for layer in uv_layers if layer.active_render), uv_layers.active)
    if uv is None:
        return "NO_ACTIVE_UV"
    coords = np.empty(len(uv.uv) * 2, dtype=np.float32)
    uv.uv.foreach_get("vector", coords)
    digest = blake2b(digest_size=16)
    digest.update(uv.name.encode("utf-8"))
    digest.update(coords.tobytes())
    vertices = np.empty(len(obj.data.loops), dtype=np.int32)
    obj.data.loops.foreach_get("vertex_index", vertices)
    digest.update(vertices.tobytes())
    return digest.hexdigest()


def _subtree_has_cache(root_tree, *, memo=None, visiting=None):
    """Return True if `root_tree` or any nested group contains a Smart Cache node."""
    from .baker import is_smart_cache_node

    if root_tree is None:
        return False
    if memo is None:
        memo = {}
    ptr = root_tree.as_pointer()
    if ptr in memo:
        return memo[ptr]
    if visiting is None:
        visiting = set()
    if ptr in visiting:
        return False
    visiting.add(ptr)
    found = False
    for node in root_tree.nodes:
        if is_smart_cache_node(node) or (node.type == "GROUP" and node.node_tree is not None
                                        and _subtree_has_cache(node.node_tree, memo=memo, visiting=visiting)):
            found = True
            break
    visiting.discard(ptr)
    memo[ptr] = found
    return found


def iter_cache_nodes(roots, *, descend_parked=False, per_instance=False, max_instances=1024):
    from .baker import is_smart_cache_node

    has_cache_memo = {}
    seen = set()
    yielded = 0
    pending = [(tree, chain) for tree, chain in roots if _subtree_has_cache(tree, memo=has_cache_memo)]
    while pending:
        tree, chain = pending.pop()
        tree_ptr = tree.as_pointer()
        if per_instance:
            key = (tree_ptr, tuple(group.as_pointer() for _parent, group in chain))
            chain_trees = {parent.as_pointer() for parent, _group in chain} | {tree_ptr}
        else:
            key = tree_ptr
            chain_trees = set()
        if key in seen:
            continue
        seen.add(key)
        for node in tree.nodes:
            if is_smart_cache_node(node):
                yield tree, chain, node
                yielded += 1
                if per_instance and yielded >= max_instances:
                    return
                if descend_parked:
                    parked = parked_node(node)
                    if (parked is not None and parked.type == "GROUP" and parked.node_tree is not None
                            and (not per_instance or parked.node_tree.as_pointer() not in chain_trees)
                            and _subtree_has_cache(parked.node_tree, memo=has_cache_memo)):
                        pending.append((parked.node_tree, (*chain, (tree, node), (node.node_tree, parked))))
            elif (node.type == "GROUP" and node.node_tree is not None
                  and (not per_instance or node.node_tree.as_pointer() not in chain_trees)
                  and _subtree_has_cache(node.node_tree, memo=has_cache_memo)):
                pending.append((node.node_tree, (*chain, (tree, node))))


def stale_cache(node, uv_sig="", chain=(), *, digests=None, read_images=True, dependencies=None):
    nt = node.node_tree
    upstream = nt.get("bp_cache_upstream_sig")
    uv = nt.get("bp_cache_uv_sig")
    graph, images = _graph_and_images(node, chain)
    if dependencies is not None:
        dependencies.update(image.session_uid for image in images)
    if uv and uv_sig and uv != uv_sig:
        return True
    if nt.get("bp_cache_sig_version") != _SIGNATURE_VERSION:
        if images:
            return True
        return bool(upstream and upstream != _upstream_graph_signature(node, chain))
    if upstream != graph:
        return True
    saved = str(nt.get("bp_cache_image_sigs", "")).split(",") if images else []
    if len(saved) != len(images) or "?" in saved:
        return True
    if digests is None:
        digests = {}
    current = _image_signatures(images, digests, read_images=read_images)
    return any(
        image.session_uid in digests and actual != expected
        for image, actual, expected in zip(images, current, saved)
    )


@contextmanager
def live_cache_evaluation(objects, enabled=True):
    """Bypass cache image links only for the duration of a bake."""
    from .baker import _find_active_group_output

    roots = {(slot.material.node_tree, ()) for obj in objects for slot in obj.material_slots
             if slot.material and slot.material.node_tree is not None} if enabled else ()
    restore = []
    seen = set()
    try:
        for _, _, node in iter_cache_nodes(roots, descend_parked=True):
            nt = node.node_tree
            if nt in seen:
                continue
            seen.add(nt)
            parked = parked_node(node)
            group_output = _find_active_group_output(nt)
            if parked is None or group_output is None:
                continue
            for rec_idx, socket in enumerate(group_output.inputs):
                if not socket.is_linked:
                    continue
                target = _resolve_parked_output(nt, parked, rec_idx, socket.name)
                if target is None:
                    continue
                previous = socket.links[0]
                restore.append((nt, socket, previous.from_socket, previous.is_muted))
                nt.links.remove(previous)
                nt.links.new(target, socket)
        yield
    finally:
        for nt, socket, original, muted in reversed(restore):
            for link in list(socket.links):
                nt.links.remove(link)
            nt.links.new(original, socket).is_muted = muted


def _discard_cache_tree(tree):
    from .context_utils import count_real_node_group_users

    if tree is None or tree.name not in bpy.data.node_groups:
        return
    if count_real_node_group_users(tree) > 0:
        return
    images = {node.image for node in tree.nodes if node.type == "TEX_IMAGE" and node.image}
    tree.use_fake_user = False
    bpy.data.node_groups.remove(tree, do_unlink=True)
    for image in images:
        if image.name in bpy.data.images and image.users == 0:
            bpy.data.images.remove(image)


def _refresh_cache(context, tree, chain, wrapper, operator, digests):
    from .baker import _copy_node_settings, cache_selected_node, is_smart_cache_node
    from .context_utils import count_real_node_group_users

    _, images = _graph_and_images(wrapper, chain)
    if None in _image_signatures(images, digests, read_images=True):
        if operator:
            operator.report({"WARNING"}, f"Cannot refresh '{wrapper.label or wrapper.name}': upstream image unavailable")
        return False
    if count_real_node_group_users(wrapper.node_tree) > 1 or wrapper.node_tree.library is not None:
        cloned = wrapper.node_tree.copy()
        cloned.use_fake_user = False
        wrapper.node_tree = cloned
    parked = parked_node(wrapper)
    nt = wrapper.node_tree
    source = nt.nodes.get("BP_Cache_Source")
    if parked is None or source is None:
        return False
    indices = list(nt.get("bp_out_src_indices", ()))
    if not indices or max(indices) >= len(parked.outputs):
        return False
    active = tree.nodes.active
    selected = {node for node in tree.nodes if node.select}
    sample = tree.nodes.new(parked.bl_idname)
    _copy_node_settings(parked, sample)
    sinks = []
    baked_wrapper = None
    try:
        gin = next((node for node in nt.nodes if node.type == "GROUP_INPUT"), None)
        if gin is not None:
            for outside, inside in zip(wrapper.inputs, gin.outputs):
                for link in inside.links:
                    if link.to_node != parked:
                        continue
                    index = bake_presets._socket_index(parked.inputs, link.to_socket)
                    if outside.is_linked:
                        connection = outside.links[0]
                        tree.links.new(connection.from_socket, sample.inputs[index]).is_muted = connection.is_muted
                    elif hasattr(outside, "default_value"):
                        sample.inputs[index].default_value = outside.default_value
                        try:
                            parked.inputs[index].default_value = outside.default_value
                        except (TypeError, ValueError):
                            pass
        for index in indices:
            sink = tree.nodes.new("NodeReroute")
            sinks.append(sink)
            tree.links.new(sample.outputs[index], sink.inputs[0])
        tree.nodes.active = sample
        from .baker import _is_normal_vector_output

        kinds = list(nt.get("bp_out_bake_kinds", ()))
        inner_out = bake_presets._find_active_group_output(source.node_tree) if source.node_tree else None
        force_normals = set()
        for rec_idx, src_idx in enumerate(indices):
            if rec_idx < len(kinds) and kinds[rec_idx] == "NORMAL":
                force_normals.add(src_idx)
            elif (inner_out is not None and rec_idx < len(inner_out.inputs) and inner_out.inputs[rec_idx].is_linked
                  and inner_out.inputs[rec_idx].links[0].from_node.type == "NORMAL_MAP"):
                force_normals.add(src_idx)
            elif rec_idx < len(wrapper.outputs) and _is_normal_vector_output(
                    sample.outputs[src_idx], [lk.to_socket for lk in wrapper.outputs[rec_idx].links]):
                force_normals.add(src_idx)
        if not cache_selected_node(context, operator, _tree=tree, _chain=chain,
                                   _force_normal_indices=force_normals, _image_digests=digests):
            return False
        baked_wrapper = tree.nodes.active
        if not is_smart_cache_node(baked_wrapper):
            return False
        # Cycles can unload an image buffer during a bake. Check that any unloaded
        # source can still be read before publishing the replacement textures.
        for image in images:
            if not image.has_data and _image_digest(image) != digests[image.session_uid]:
                if operator:
                    operator.report({"WARNING"}, f"Source image '{image.name}' became unavailable during refresh")
                return False
        fresh_nt = baked_wrapper.node_tree
        fresh = fresh_nt.nodes["BP_Cache_Source"].node_tree
        old_cache = source.node_tree
        if len(source.outputs) != len(fresh_nt.nodes["BP_Cache_Source"].outputs):
            return False
        gout = bake_presets._find_active_group_output(nt)
        if gout is None:
            return False
        source.node_tree = fresh
        for socket, output in zip(gout.inputs, source.outputs):
            for link in list(socket.links):
                nt.links.remove(link)
            nt.links.new(output, socket)
        nt["bp_out_bake_kinds"] = list(fresh_nt.get("bp_out_bake_kinds", ()))
        record_cache_signature(wrapper, chain, context.active_object, digests=digests)
        _discard_cache_tree(old_cache)
        return True
    finally:
        if baked_wrapper is not None and is_smart_cache_node(baked_wrapper):
            fresh_wrapper_tree = baked_wrapper.node_tree
            fresh_src = fresh_wrapper_tree.nodes.get("BP_Cache_Source") if fresh_wrapper_tree is not None else None
            fresh_inner = fresh_src.node_tree if fresh_src is not None else None
            try:
                tree.nodes.remove(baked_wrapper)
            except (ReferenceError, RuntimeError):
                pass
            if (
                fresh_wrapper_tree is not None
                and fresh_wrapper_tree.name in bpy.data.node_groups
                and count_real_node_group_users(fresh_wrapper_tree) == 0
            ):
                fresh_wrapper_tree.use_fake_user = False
                bpy.data.node_groups.remove(fresh_wrapper_tree, do_unlink=True)
            _discard_cache_tree(fresh_inner)
        else:
            try:
                tree.nodes.remove(sample)
            except (ReferenceError, RuntimeError):
                pass
        for sink in sinks:
            try:
                tree.nodes.remove(sink)
            except (ReferenceError, RuntimeError):
                pass
        tree.nodes.active = active
        for node in tree.nodes:
            node.select = node in selected


def _isolate_group_chain(chain, mat_tree):
    """Give each shared group along `chain` a private copy so edits cannot leak into other users."""
    from .context_utils import count_real_node_group_users

    chain = list(chain)
    changed = False
    for idx, (_parent, group) in enumerate(chain):
        if group is None or group.node_tree is None:
            return None, [], changed
        if count_real_node_group_users(group.node_tree) > 1 or group.node_tree.library is not None:
            cloned = group.node_tree.copy()
            cloned.use_fake_user = False
            group.node_tree = cloned
            changed = True
        if idx + 1 < len(chain):
            rebound = group.node_tree.nodes.get(chain[idx + 1][1].name)
            if rebound is None:
                return None, [], changed
            chain[idx + 1] = (group.node_tree, rebound)
    return (chain[-1][1].node_tree if chain else mat_tree), chain, changed


def _has_upstream_cache(tree, chain, wrapper, remaining_ptrs, link_maps):
    """Return True if any socket feeding `wrapper` traces (across group boundaries) to a cache in `remaining_ptrs`."""
    stack0 = tuple(group for _parent, group in (chain or ()))
    links = bake_presets._get_tree_in_links(tree, link_maps)
    pending = [
        (lk.from_socket, stack0)
        for inp in wrapper.inputs
        if (lk := links.get(inp.as_pointer())) is not None and lk.from_socket is not None
    ]
    visited = set()
    wrapper_ptr = wrapper.as_pointer()
    while pending:
        sock, stack = pending.pop()
        if sock is None:
            continue
        key = (sock.as_pointer(), tuple(g.as_pointer() for g in stack))
        if key in visited:
            continue
        visited.add(key)
        node = sock.node
        n_ptr = node.as_pointer()
        if n_ptr in remaining_ptrs and n_ptr != wrapper_ptr:
            return True
        node_links = bake_presets._get_tree_in_links(node.id_data, link_maps)
        if node.mute:
            for il in node.internal_links:
                if il.to_socket == sock:
                    lk = node_links.get(il.from_socket.as_pointer())
                    if lk is not None and lk.from_socket is not None:
                        pending.append((lk.from_socket, stack))
            continue
        if node.type == "GROUP_INPUT" and stack:
            outer = stack[-1]
            outer_stack = stack[:-1]
            outer_in = bake_presets._match_socket(
                outer.inputs, sock,
                bake_presets._socket_index(node.outputs, sock),
            )
            if outer_in is not None:
                outer_links = bake_presets._get_tree_in_links(outer.id_data, link_maps)
                lk = outer_links.get(outer_in.as_pointer())
                if lk is not None and lk.from_socket is not None:
                    pending.append((lk.from_socket, outer_stack))
            continue
        if node.type == "GROUP" and node.node_tree is not None and not node.node_tree.get("bp_is_cache_wrapper"):
            stack_trees = {g.node_tree.as_pointer() for g in stack if g.node_tree is not None} | {node.id_data.as_pointer()}
            if node.node_tree.as_pointer() not in stack_trees:
                gout = bake_presets._find_active_group_output(node.node_tree)
                if gout is not None:
                    g_in = bake_presets._match_socket(
                        gout.inputs, sock,
                        bake_presets._socket_index(node.outputs, sock),
                    )
                    if g_in is not None:
                        in_links = bake_presets._get_tree_in_links(node.node_tree, link_maps)
                        lk = in_links.get(g_in.as_pointer())
                        if lk is not None and lk.from_socket is not None:
                            pending.append((lk.from_socket, (*stack, node)))
            continue
        for inp in node.inputs:
            lk = node_links.get(inp.as_pointer())
            if lk is not None and lk.from_socket is not None:
                pending.append((lk.from_socket, stack))
    return False


def manage_all_caches(context, *, refresh, operator=None):
    from .baker import revert_cached_node
    from .context_utils import get_active_material
    from .node_viewer import restore_all_solo_previews

    restore_all_solo_previews()
    mat = get_active_material(context)
    if mat is None or mat.node_tree is None or not mat.is_editable:
        return False
    if not list(iter_cache_nodes(((mat.node_tree, ()),))):
        return False
    if not refresh:
        outcomes = []
        failed = set()
        for _ in range(512):
            entries = [entry for entry in iter_cache_nodes(((mat.node_tree, ()),))
                       if (entry[0].as_pointer(), entry[2].name) not in failed]
            if not entries:
                break
            tree, chain, node = entries[0]
            if chain:
                tree, _chain, _changed = _isolate_group_chain(chain, mat.node_tree)
            target = tree.nodes.get(node.name) if tree is not None else None
            if target is None:
                failed.add((entries[0][0].as_pointer(), node.name))
                outcomes.append(False)
                continue
            tree.nodes.active = target
            ok = revert_cached_node(context, operator, _tree=tree)
            outcomes.append(ok)
            if not ok:
                failed.add((tree.as_pointer(), target.name))
        return bool(outcomes) and all(outcomes)

    for _ in range(512):
        changed = False
        for _tree, chain, _node in list(iter_cache_nodes(((mat.node_tree, ()),))):
            if chain:
                _leaf, _chain, did_clone = _isolate_group_chain(chain, mat.node_tree)
                changed = changed or did_clone
        if not changed:
            break
    unique, keys = [], set()
    for entry in iter_cache_nodes(((mat.node_tree, ()),)):
        key = (entry[0].as_pointer(), entry[2].name)
        if key not in keys:
            keys.add(key)
            unique.append(entry)
    nodes = unique
    # Refresh upstream caches before reading their output into downstream caches (even across groups).
    remaining_ptrs = {node.as_pointer() for _, _, node in nodes}
    link_maps = {}
    ordered = []
    while nodes:
        deferred = []
        for entry in nodes:
            tree, chain, node = entry
            if _has_upstream_cache(tree, chain, node, remaining_ptrs, link_maps):
                deferred.append(entry)
            else:
                remaining_ptrs.discard(node.as_pointer())
                ordered.append(entry)
        if len(deferred) == len(nodes):
            ordered.extend(deferred)
            break
        nodes = deferred
    digests = {}
    outcomes = [_refresh_cache(context, tree, chain, node, operator, digests) for tree, chain, node in ordered]
    from .shader_stats import invalidate_cache

    invalidate_cache()
    return all(outcomes)
