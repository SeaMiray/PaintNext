"""Fast EEVEE-compatible geometry curvature & cavity attribute baker."""

from __future__ import annotations

import hashlib
import math

import bmesh
import bpy
import numpy as np

from .context_utils import get_scene_props
from .node_builders import spawn_attribute_mask

_CURV_GEOM_SIG_PROP = "bp_curv_geom_sig"


def _hash_geom_arrays(
    n_verts: int,
    n_edges: int,
    n_polys: int,
    n_loops: int,
    co_f32: np.ndarray,
    edge_verts_i32: np.ndarray,
    poly_totals_i32: np.ndarray,
    loop_verts_i32: np.ndarray,
) -> str:
    h = hashlib.blake2b(digest_size=8)
    h.update(f"{n_verts}:{n_edges}:{n_polys}:{n_loops}:".encode("ascii"))
    if co_f32.size > 0:
        h.update(np.ascontiguousarray(co_f32, dtype=np.float32).tobytes())
    if edge_verts_i32.size > 0:
        h.update(np.ascontiguousarray(edge_verts_i32, dtype=np.int32).tobytes())
    if poly_totals_i32.size > 0:
        h.update(np.ascontiguousarray(poly_totals_i32, dtype=np.int32).tobytes())
    if loop_verts_i32.size > 0:
        h.update(np.ascontiguousarray(loop_verts_i32, dtype=np.int32).tobytes())
    return h.hexdigest()


def compute_mesh_geometry_signature(mesh: bpy.types.Mesh) -> str:
    """Compute a fast geometry signature (topology + face winding + vertex coordinates) for staleness detection."""
    n_verts = len(mesh.vertices)
    n_edges = len(mesh.edges)
    n_polys = len(mesh.polygons)
    n_loops = len(mesh.loops)
    co = np.empty(n_verts * 3, dtype=np.float32)
    if n_verts > 0:
        mesh.vertices.foreach_get("co", co)
    ev = np.empty(n_edges * 2, dtype=np.int32)
    if n_edges > 0:
        mesh.edges.foreach_get("vertices", ev)
    poly_totals = np.empty(n_polys, dtype=np.int32)
    if n_polys > 0:
        mesh.polygons.foreach_get("loop_total", poly_totals)
    loop_verts = np.empty(n_loops, dtype=np.int32)
    if n_loops > 0:
        mesh.loops.foreach_get("vertex_index", loop_verts)
    return _hash_geom_arrays(n_verts, n_edges, n_polys, n_loops, co, ev, poly_totals, loop_verts)


def _compute_bmesh_geometry_signature(bm: bmesh.types.BMesh, eu: np.ndarray, ev: np.ndarray) -> str:
    bm.verts.ensure_lookup_table()
    bm.verts.index_update()
    bm.faces.ensure_lookup_table()
    n_verts = len(bm.verts)
    n_polys = len(bm.faces)
    co = (
        np.fromiter((c for v in bm.verts for c in v.co), dtype=np.float32, count=n_verts * 3)
        if n_verts > 0
        else np.empty(0, dtype=np.float32)
    )
    edges_i32 = (
        np.column_stack((eu, ev)).astype(np.int32).ravel()
        if len(eu) > 0
        else np.empty(0, dtype=np.int32)
    )
    poly_totals = (
        np.fromiter((len(f.loops) for f in bm.faces), dtype=np.int32, count=n_polys)
        if n_polys > 0
        else np.empty(0, dtype=np.int32)
    )
    n_loops = int(poly_totals.sum()) if n_polys > 0 else 0
    loop_verts = (
        np.fromiter((lp.vert.index for f in bm.faces for lp in f.loops), dtype=np.int32, count=n_loops)
        if n_loops > 0
        else np.empty(0, dtype=np.int32)
    )
    return _hash_geom_arrays(n_verts, len(bm.edges), n_polys, n_loops, co, edges_i32, poly_totals, loop_verts)


def is_curvature_stale(obj: bpy.types.Object | None, max_verts: int | None = None) -> bool:
    """Return True if curvature attributes exist on `obj` but geometry changed since they were baked."""
    if obj is None or obj.type != "MESH" or obj.data is None:
        return False
    if get_live_curvature(obj, enabled=True) is not None:
        return False
    mesh = obj.data
    attrs = mesh.attributes
    if attrs.get("bp_edges") is None or attrs.get("bp_cavity") is None:
        return False
    if max_verts is not None and len(mesh.vertices) > max_verts:
        return False
    stored = mesh.get(_CURV_GEOM_SIG_PROP)
    if not isinstance(stored, str) or not stored:
        return True
    if obj.mode == "EDIT":
        bm = bmesh.from_edit_mesh(mesh)
        bm.verts.ensure_lookup_table()
        bm.verts.index_update()
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        eu = np.array([e.verts[0].index for e in bm.edges], dtype=np.int32)
        ev = np.array([e.verts[1].index for e in bm.edges], dtype=np.int32)
        return stored != _compute_bmesh_geometry_signature(bm, eu, ev)
    return stored != compute_mesh_geometry_signature(mesh)


def needs_curvature_update(obj: bpy.types.Object | None) -> bool:
    """Return True if `obj` is missing curvature attributes or its geometry changed since baking."""
    if obj is None or obj.type != "MESH" or obj.data is None:
        return False
    if get_live_curvature(obj, enabled=True) is not None:
        return False
    attrs = obj.data.attributes
    if attrs.get("bp_edges") is None or attrs.get("bp_cavity") is None:
        return True
    return is_curvature_stale(obj)


def _ensure_float_point_attr(mesh: bpy.types.Mesh, name: str, values: np.ndarray) -> None:
    attr = mesh.attributes.get(name)
    if attr is None or attr.data_type != "FLOAT" or attr.domain != "POINT":
        if attr is not None:
            mesh.attributes.remove(attr)
        attr = mesh.attributes.new(name=name, type="FLOAT", domain="POINT")
    attr.data.foreach_set("value", np.ascontiguousarray(values, dtype=np.float32))


def bake_curvature_attributes(
    obj: bpy.types.Object,
    contrast: float = 2.0,
    smooth_iters: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute bp_edges (convex), bp_cavity (concave), and bp_curvature mesh attributes.

    Uses signed dihedral edge angles via bmesh + NumPy neighbor smoothing.
    Renders in real-time in both EEVEE and Cycles with zero ShaderNodeBevel/AO overhead.
    """
    mesh = obj.data
    is_edit = obj.mode == "EDIT"
    bm = bmesh.from_edit_mesh(mesh) if is_edit else bmesh.new()
    try:
        if not is_edit:
            bm.from_mesh(mesh)
        bm.normal_update()
        bm.verts.ensure_lookup_table()
        bm.verts.index_update()
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        n_verts = len(bm.verts)
        if n_verts == 0:
            return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)

        n_edges = len(bm.edges)
        angle_sum = np.zeros(n_verts, dtype=np.float64)
        angle_cnt = np.zeros(n_verts, dtype=np.int32)
        peak_ang = np.zeros(n_verts, dtype=np.float64)
        peak_abs = np.zeros(n_verts, dtype=np.float64)
        eu = np.empty(n_edges, dtype=np.int32)
        ev = np.empty(n_edges, dtype=np.int32)

        for ei, edge in enumerate(bm.edges):
            u = edge.verts[0].index
            v = edge.verts[1].index
            eu[ei] = u
            ev[ei] = v
            if len(edge.link_faces) == 2:
                # Positive signed angle corresponds to convex ridge; negative to concave valley.
                # Blender bmesh calc_face_angle_signed returns >0 for convex edges on outward-oriented meshes.
                ang = edge.calc_face_angle_signed(0.0)
                abs_ang = abs(ang)
                angle_sum[u] += ang
                angle_cnt[u] += 1
                if abs_ang > peak_abs[u]:
                    peak_abs[u] = abs_ang
                    peak_ang[u] = ang
                angle_sum[v] += ang
                angle_cnt[v] += 1
                if abs_ang > peak_abs[v]:
                    peak_abs[v] = abs_ang
                    peak_ang[v] = ang

        has_ang = angle_cnt > 0
        mean_ang = np.zeros(n_verts, dtype=np.float64)
        mean_ang[has_ang] = angle_sum[has_ang] / angle_cnt[has_ang]
        signed_curv = (0.6 * peak_ang + 0.4 * mean_ang).astype(np.float32)

        # Optional vectorizable neighbor smoothing passes
        if smooth_iters > 0 and n_edges > 0:
            src_idx = np.concatenate((eu, ev))
            dst_idx = np.concatenate((ev, eu))
            deg = np.bincount(src_idx, minlength=n_verts).astype(np.float32)
            deg = np.maximum(deg, 1.0)
            for _ in range(smooth_iters):
                acc = np.zeros(n_verts, dtype=np.float32)
                np.add.at(acc, src_idx, signed_curv[dst_idx])
                nbr_avg = acc / deg
                signed_curv = 0.5 * signed_curv + 0.5 * nbr_avg

        scale = float(contrast) / (math.pi * 0.5)
        norm_signed = np.clip(signed_curv * scale, -1.0, 1.0)
        convex = np.clip(norm_signed, 0.0, 1.0).astype(np.float32)
        concave = np.clip(-norm_signed, 0.0, 1.0).astype(np.float32)
        centered = np.clip(0.5 + 0.5 * norm_signed, 0.0, 1.0).astype(np.float32)

        if is_edit:
            layers = []
            for attr_name in ("bp_edges", "bp_cavity", "bp_curvature"):
                layer = bm.verts.layers.float.get(attr_name)
                if layer is None:
                    layer = bm.verts.layers.float.new(attr_name)
                layers.append(layer)
            l_edges, l_cavity, l_curv = layers
            c_list = convex.tolist()
            k_list = concave.tolist()
            m_list = centered.tolist()
            for vert in bm.verts:
                vi = vert.index
                vert[l_edges] = c_list[vi]
                vert[l_cavity] = k_list[vi]
                vert[l_curv] = m_list[vi]
            bmesh.update_edit_mesh(mesh, loop_triangles=False, destructive=False)
            mesh[_CURV_GEOM_SIG_PROP] = _compute_bmesh_geometry_signature(bm, eu, ev)
            return convex, concave
    finally:
        if not is_edit:
            bm.free()

    _ensure_float_point_attr(mesh, "bp_edges", convex)
    _ensure_float_point_attr(mesh, "bp_cavity", concave)
    _ensure_float_point_attr(mesh, "bp_curvature", centered)
    mesh[_CURV_GEOM_SIG_PROP] = compute_mesh_geometry_signature(mesh)
    mesh.update()
    return convex, concave


def bake_curvature_for_context(context: bpy.types.Context, obj: bpy.types.Object) -> None:
    """Bake curvature attributes onto obj and spawn bp_edges node if invoked from Shader Editor."""
    props = get_scene_props(context)
    contrast = props.curvature_contrast if props else 2.0
    smooth = props.curvature_smooth_iters if props else 1
    bake_curvature_attributes(obj, contrast=contrast, smooth_iters=smooth)

    space = getattr(context, "space_data", None)
    if space is not None and getattr(space, "type", "") == "NODE_EDITOR":
        spawn_attribute_mask(context, "bp_edges")


LIVE_CURVATURE_ATTRIBUTES = ("bp_edges", "bp_cavity", "bp_curvature")


def get_live_curvature(obj, *, enabled=False):
    if obj is None or obj.type != "MESH":
        return None
    for mod in obj.modifiers:
        if mod.type == "NODES" and mod.node_group and mod.node_group.get("bp_live_curvature"):
            if not enabled or (mod.show_viewport and mod.show_render):
                return mod
    return None


def build_live_curvature_tree():
    for tree in bpy.data.node_groups:
        if (tree.bl_idname == "GeometryNodeTree" and tree.get("bp_live_curvature")
                and any(item.item_type == "SOCKET" and item.name == "Flat Threshold"
                        for item in tree.interface.items_tree)):
            return tree
    tree = bpy.data.node_groups.new("BP Live Curvature", "GeometryNodeTree")
    tree["bp_live_curvature"] = True
    interface = tree.interface
    for direction in ("INPUT", "OUTPUT"):
        interface.new_socket(name="Geometry", in_out=direction, socket_type="NodeSocketGeometry")
    contrast = interface.new_socket(name="Contrast", in_out="INPUT", socket_type="NodeSocketFloat")
    contrast.default_value, contrast.min_value, contrast.max_value = 2.0, 0.1, 20.0
    smooth = interface.new_socket(name="Smooth Passes", in_out="INPUT", socket_type="NodeSocketInt")
    smooth.default_value, smooth.min_value, smooth.max_value = 1, 0, 8
    flat = interface.new_socket(name="Flat Threshold", in_out="INPUT", socket_type="NodeSocketFloat")
    flat.default_value, flat.min_value, flat.max_value = 0.01, 0.0, 0.5
    try:
        flat.subtype = "ANGLE"
    except (AttributeError, TypeError):
        pass

    def node(kind, label, column, row=0):
        result = tree.nodes.new(kind)
        result.label = label
        result.location = (column * 190, row * -190)
        return result

    def set_input(destination, value):
        if isinstance(value, bpy.types.NodeSocket):
            tree.links.new(value, destination)
        else:
            destination.default_value = value

    def math_node(operation, values, label, column, row=0):
        result = node("ShaderNodeMath", label, column, row)
        result.operation = operation
        for socket, value in zip(result.inputs, values):
            set_input(socket, value)
        return result.outputs[0]

    gin = node("NodeGroupInput", "", 0, -1)
    neighbors = node("GeometryNodeInputMeshEdgeNeighbors", "", 0, 2)
    compare = node("FunctionNodeCompare", "Interior Edges", 1, 2)
    compare.data_type, compare.operation = "INT", "EQUAL"
    operands = [socket for socket in compare.inputs if socket.enabled]
    set_input(operands[0], neighbors.outputs["Face Count"])
    operands[1].default_value = 2
    manifold = compare.outputs["Result"]
    angle = node("GeometryNodeInputMeshEdgeAngle", "", 0)
    above = math_node("GREATER_THAN", (angle.outputs["Unsigned Angle"], gin.outputs["Flat Threshold"]),
                      "Above Flat Threshold", 1, 3)
    active_edge = math_node("MULTIPLY", (manifold, above), "Active Interior Edge", 2, 3)
    signed = math_node("MULTIPLY", (angle.outputs["Signed Angle"], active_edge), "Signed Angle", 2)
    weights = math_node("MULTIPLY", (angle.outputs["Unsigned Angle"], active_edge),
                        "Absolute Interior Angle", 2, 1)
    weights = math_node("MULTIPLY", (weights, -1.0), "Sort by Largest Angle", 3, 1)
    edges = node("GeometryNodeEdgesOfVertex", "", 4, 1)
    set_input(edges.inputs["Weights"], weights)
    peak = node("GeometryNodeFieldAtIndex", "Peak Signed Angle", 5, 1)
    peak.domain, peak.data_type = "EDGE", "FLOAT"
    set_input(peak.inputs["Index"], edges.outputs["Edge Index"])
    set_input(peak.inputs["Value"], signed)
    domains = []
    for row, field in enumerate((signed, manifold), start=3):
        domain = node("GeometryNodeFieldOnDomain", "Average Edge Field", 4, row)
        domain.domain, domain.data_type = "POINT", "FLOAT"
        set_input(domain.inputs["Value"], field)
        domains.append(domain.outputs["Value"])
    count = math_node("MAXIMUM", (domains[1], 1e-6), "Interior Edge Fraction", 5, 4)
    mean = math_node("DIVIDE", (domains[0], count), "Mean Signed Angle", 6, 3)
    mean_weighted = math_node("MULTIPLY", (mean, 0.4), "Mean Weight", 7, 3)
    blended = math_node("MULTIPLY_ADD", (peak.outputs["Value"], 0.6, mean_weighted),
                        "Weighted Curvature", 8, 1)
    blur = node("GeometryNodeBlurAttribute", "Smooth Curvature", 9, 1)
    blur.data_type = "FLOAT"
    set_input(blur.inputs["Value"], blended)
    set_input(blur.inputs["Iterations"], gin.outputs["Smooth Passes"])
    blur.inputs["Weight"].default_value = 0.5
    scale = math_node("MULTIPLY", (gin.outputs["Contrast"], 2.0 / math.pi), "Angle Scale", 9, 2)
    signed = math_node("MULTIPLY", (blur.outputs["Value"], scale), "Signed Curvature", 10, 1)
    weights = (
        signed,
        math_node("MULTIPLY", (signed, -1.0), "Concave", 11, 2),
        math_node("MULTIPLY_ADD", (signed, 0.5, 0.5), "Centered", 11, 3),
    )
    geometry = gin.outputs["Geometry"]
    for column, (name, field) in enumerate(zip(LIVE_CURVATURE_ATTRIBUTES, weights), start=12):
        clamp = node("ShaderNodeClamp", name, column, 1)
        set_input(clamp.inputs["Value"], field)
        store = node("GeometryNodeStoreNamedAttribute", name, column)
        store.domain, store.data_type = "POINT", "FLOAT"
        set_input(store.inputs["Geometry"], geometry)
        set_input(store.inputs["Name"], name)
        set_input(store.inputs["Value"], clamp.outputs[0])
        geometry = store.outputs["Geometry"]
    gout = node("NodeGroupOutput", "", 15)
    set_input(gout.inputs["Geometry"], geometry)
    return tree


def add_live_curvature(obj):
    existing = get_live_curvature(obj)
    if existing is not None:
        existing.show_viewport = existing.show_render = True
        return existing
    tree = build_live_curvature_tree()
    mod = obj.modifiers.new("BP_LiveCurvature", "NODES")
    mod.node_group = tree
    return mod


def apply_live_curvature(context, obj):
    mod = get_live_curvature(obj)
    if mod is None or obj.mode != "OBJECT":
        return False
    mesh_before = obj.data
    if mesh_before.users > 1:
        obj.data = mesh_before.copy()
    try:
        with context.temp_override(object=obj, active_object=obj):
            applied = bpy.ops.object.modifier_apply(modifier=mod.name) == {"FINISHED"}
    except RuntimeError:
        applied = False
    if applied:
        obj.data[_CURV_GEOM_SIG_PROP] = compute_mesh_geometry_signature(obj.data)
    elif obj.data != mesh_before:
        failed_mesh = obj.data
        obj.data = mesh_before
        bpy.data.meshes.remove(failed_mesh)
    return applied
