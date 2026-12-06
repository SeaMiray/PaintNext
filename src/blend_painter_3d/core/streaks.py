"""Fast, recursion-free & UV-seam-safe geometry Streaks attribute generator."""

from __future__ import annotations

from collections import deque
import math

import bmesh
import bpy
import numpy as np

from .context_utils import (
    deselect_nodes,
    ensure_material_node_tree,
    get_active_material,
    get_edit_node_tree,
    get_node_editor_center,
    get_scene_props,
)
from .library_loader import append_node_group


def _collect_face_islands(
    bm: bmesh.types.BMesh,
    angle_threshold: float,
    normal_mat=None,
) -> list[list[bmesh.types.BMFace]]:
    """Group connected faces within angle_threshold via iterative BFS (no recursion limit, never mutates seams)."""
    bm.faces.ensure_lookup_table()
    n_faces = len(bm.faces)
    if n_faces == 0:
        return []

    unit_normals: list[tuple[float, float, float] | None] = [None] * n_faces
    if normal_mat is not None:
        for idx, f in enumerate(bm.faces):
            vn = normal_mat @ f.normal
            ln = vn.length
            if ln > 1e-6:
                inv = 1.0 / ln
                unit_normals[idx] = (vn.x * inv, vn.y * inv, vn.z * inv)
    else:
        for idx, f in enumerate(bm.faces):
            vn = f.normal
            ln = vn.length
            if ln > 1e-6:
                inv = 1.0 / ln
                unit_normals[idx] = (vn.x * inv, vn.y * inv, vn.z * inv)

    always_match = angle_threshold > math.pi
    never_match = angle_threshold <= 0.0
    cos_thresh = math.cos(min(max(angle_threshold, 0.0), math.pi))

    visited = bytearray(n_faces)
    islands: list[list[bmesh.types.BMFace]] = []

    for seed in bm.faces:
        s_idx = seed.index
        if visited[s_idx]:
            continue
        island: list[bmesh.types.BMFace] = []
        queue: deque[bmesh.types.BMFace] = deque([seed])
        visited[s_idx] = 1

        while queue:
            face = queue.popleft()
            island.append(face)
            fn = unit_normals[face.index]
            for loop in face.loops:
                link_faces = loop.edge.link_faces
                if len(link_faces) != 2:
                    continue
                f1, f2 = link_faces[0], link_faces[1]
                other = f2 if f1 == face else f1
                o_idx = other.index
                if visited[o_idx]:
                    continue
                on = unit_normals[o_idx]
                if fn is not None and on is not None:
                    if always_match or (
                        not never_match and (fn[0] * on[0] + fn[1] * on[1] + fn[2] * on[2]) > cos_thresh
                    ):
                        visited[o_idx] = 1
                        queue.append(other)

        islands.append(island)
    return islands


def generate_streaks_attributes(
    context: bpy.types.Context,
    obj: bpy.types.Object,
    auto_mid: bool = False,
    max_ray_distance: float = 2.0,
    angle_threshold: float = 0.6981317,
) -> tuple[int, int]:
    """Compute bp_vertical_gradient (loop float) & bp_no_covered (vert int) consistently in world space."""
    if obj is None or obj.type != "MESH" or obj.data is None or obj.data.library is not None:
        return 0, 0
    prev_mode = obj.mode
    if prev_mode != "OBJECT":
        try:
            bpy.ops.object.mode_set(mode="OBJECT")
        except RuntimeError:
            return 0, 0

    try:
        return _generate_streaks_attributes_object_mode(
            context,
            obj,
            auto_mid=auto_mid,
            max_ray_distance=max_ray_distance,
            angle_threshold=angle_threshold,
        )
    finally:
        if prev_mode != "OBJECT" and obj.name in bpy.data.objects and obj.mode != prev_mode:
            try:
                bpy.ops.object.mode_set(mode=prev_mode)
            except RuntimeError:
                pass


def _generate_streaks_attributes_object_mode(
    context: bpy.types.Context,
    obj: bpy.types.Object,
    auto_mid: bool = False,
    max_ray_distance: float = 2.0,
    angle_threshold: float = 0.6981317,
) -> tuple[int, int]:
    mesh = obj.data
    n_verts = len(mesh.vertices)
    n_loops = len(mesh.loops)

    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        bm.normal_update()
        bm.verts.ensure_lookup_table()
        bm.verts.index_update()
        bm.faces.index_update()

        matrix_world = obj.matrix_world
        rot_3x3 = matrix_world.to_3x3()
        normal_mat = rot_3x3.inverted_safe().transposed()
        islands = _collect_face_islands(bm, angle_threshold, normal_mat=normal_mat)

        if n_verts == 0:
            return len(islands), 0

        co_arr = np.empty(n_verts * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", co_arr)
        co_arr = co_arr.reshape((n_verts, 3)).astype(np.float64)

        n_faces = len(mesh.polygons)
        loop_starts = np.empty(n_faces, dtype=np.int32)
        if n_faces > 0:
            mesh.polygons.foreach_get("loop_start", loop_starts)
        ls_list = loop_starts.tolist()

        mw_arr = np.asarray(matrix_world, dtype=np.float64)
        vert_world = co_arr @ mw_arr[:3, :3].T + mw_arr[:3, 3]
        vert_world_z = vert_world[:, 2]
        world_span_z = float(vert_world_z.max() - vert_world_z.min()) if n_verts > 0 else 0.0
        vert_z_list = vert_world_z.tolist()

        grad_vals = np.zeros(n_loops, dtype=np.float32)
        for island in islands:
            z_max = float("-inf")
            z_min = float("inf")
            for face in island:
                for loop in face.loops:
                    z = vert_z_list[loop.vert.index]
                    if z > z_max:
                        z_max = z
                    if z < z_min:
                        z_min = z

            if auto_mid:
                z_min = z_max - (z_max - z_min) * 0.5
            else:
                z_min = z_max - world_span_z

            span = z_max - z_min
            a = (1.0 / span) if abs(span) > 1e-7 else 0.0
            b = 1.0 - a * z_max

            for face in island:
                base = ls_list[face.index]
                for off, loop in enumerate(face.loops):
                    grad_vals[base + off] = a * vert_z_list[loop.vert.index] + b

        n_arr = np.empty((n_verts, 3), dtype=np.float64)
        for vi, vert in enumerate(bm.verts):
            n = vert.normal
            n_arr[vi, 0] = n.x
            n_arr[vi, 1] = n.y
            n_arr[vi, 2] = n.z
        nm_arr = np.asarray(normal_mat, dtype=np.float64)
        n_world = n_arr @ nm_arr.T
        norms = np.linalg.norm(n_world, axis=1, keepdims=True)
        valid_norms = norms[:, 0] > 1e-6
        n_world[valid_norms] /= norms[valid_norms]

        max_dim = max(float(obj.dimensions.x), float(obj.dimensions.y), float(obj.dimensions.z), 1e-4)
        offset_factor = 0.01 * max_dim
        start_coords = (vert_world + n_world * offset_factor).tolist()

        ray_dir = (0.0, 0.0, 1.0)
        depsgraph = context.evaluated_depsgraph_get()
        scene_ray_cast = context.scene.ray_cast
        covered_vals = np.empty(n_verts, dtype=np.int32)
        for vi, start_pos in enumerate(start_coords):
            hit, _loc, _nrm, _idx, _hit_obj, _mat = scene_ray_cast(
                depsgraph,
                start_pos,
                ray_dir,
                distance=max_ray_distance,
            )
            covered_vals[vi] = 0 if hit else 1
    finally:
        bm.free()

    grad_attr = mesh.attributes.get("bp_vertical_gradient")
    if grad_attr is None or grad_attr.data_type != "FLOAT" or grad_attr.domain != "CORNER":
        if grad_attr is not None:
            mesh.attributes.remove(grad_attr)
        grad_attr = mesh.attributes.new(name="bp_vertical_gradient", type="FLOAT", domain="CORNER")
    if n_loops > 0:
        grad_attr.data.foreach_set("value", grad_vals)

    cov_attr = mesh.attributes.get("bp_no_covered")
    if cov_attr is None or cov_attr.data_type != "INT" or cov_attr.domain != "POINT":
        if cov_attr is not None:
            mesh.attributes.remove(cov_attr)
        cov_attr = mesh.attributes.new(name="bp_no_covered", type="INT", domain="POINT")
    if n_verts > 0:
        cov_attr.data.foreach_set("value", covered_vals)

    mesh.update()
    return len(islands), len(mesh.vertices)


def generate_streaks(context: bpy.types.Context, obj: bpy.types.Object, insert_node: bool = True) -> None:
    """Compute streaks geometry attributes and optionally drop Streaks Mask node."""
    props = get_scene_props(context)
    auto_mid = props.auto_mid if props else False
    max_dist = props.max_ray_distance if props else 2.0
    ang = props.angle_threshold if props else 0.6981317

    generate_streaks_attributes(
        context,
        obj,
        auto_mid=auto_mid,
        max_ray_distance=max_dist,
        angle_threshold=ang,
    )

    if insert_node:
        mat = get_active_material(context)
        if mat is None:
            return
        tree = get_edit_node_tree(context) or ensure_material_node_tree(mat)
        if tree is None:
            return
        deselect_nodes(tree.nodes)
        node = append_node_group("Streaks Mask", tree)
        node.location = get_node_editor_center(context, node)
        if props is not None and "Scale" in node.inputs:
            node.inputs["Scale"].default_value *= props.scale_scale
        node.select = True
        tree.nodes.active = node
