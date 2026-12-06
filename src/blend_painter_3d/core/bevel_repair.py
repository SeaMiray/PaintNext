"""Edit Mode geometry untangling and interactive corner bevel reconstruction (Repair Bevel)."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import bmesh
import bpy
from mathutils import Vector
from mathutils.geometry import intersect_line_line

_EPS = 1e-7
_REV_TURN_RAD = 1.85  # ~106 deg turn indicates folded / overshot reversal


@dataclass
class BevelSpan:
    """Geometric description of one bevel corner or smooth span in Edit Mesh space."""

    vert_indices: list[int]
    p_start: Vector
    p_end: Vector
    u0: Vector
    u1: Vector
    c0: Vector | None
    c1: Vector | None
    len0: float
    len1: float
    base_off0: float
    base_off1: float
    max_off0: float
    max_off1: float
    h_circ: float
    is_corner_mode: bool
    is_overshot: bool
    is_closed_corner: bool = False
    rail_id0: int | None = None
    rail_id1: int | None = None


@dataclass
class BevelRepairSession:
    """Restorable snapshot + analyzed bevel spans for a live BMesh edit session."""

    bm: bmesh.types.BMesh
    spans: list[BevelSpan]
    alt_spans: list[BevelSpan] = field(default_factory=list)
    orig_positions: dict[int, Vector] = field(default_factory=dict)
    dirty_verts: set[int] = field(default_factory=set)
    closed_loop_count: int = 0
    open_chain_count: int = 0
    overshot_count: int = 0
    rail_lengths: dict[int, float] = field(default_factory=dict)
    alt_rail_lengths: dict[int, float] = field(default_factory=dict)


def _seg_intersect_2d(
    a0: Vector,
    a1: Vector,
    b0: Vector,
    b1: Vector,
    eps: float = 1e-6,
) -> tuple[float, float, Vector] | None:
    """Return (t, u, point) if 2D segments a0->a1 and b0->b1 intersect, else None."""
    da = a1 - a0
    db = b1 - b0
    denom = da.x * db.y - da.y * db.x
    if abs(denom) <= 1e-12:
        return None
    diff = b0 - a0
    t = (diff.x * db.y - diff.y * db.x) / denom
    u = (diff.x * da.y - diff.y * da.x) / denom
    if -eps <= t <= 1.0 + eps and -eps <= u <= 1.0 + eps:
        return (t, u, a0 + da * t)
    return None


def _fit_loop_plane(pts: list[Vector]) -> tuple[Vector, Vector, Vector, Vector]:
    """Compute best-fit plane center, orthonormal (axis_u, axis_v), and unit normal."""
    n = len(pts)
    if n == 0:
        return Vector((0.0, 0.0, 0.0)), Vector((1.0, 0.0, 0.0)), Vector((0.0, 1.0, 0.0)), Vector((0.0, 0.0, 1.0))

    center = sum(pts, Vector((0.0, 0.0, 0.0))) / float(n)
    normal = Vector((0.0, 0.0, 0.0))
    for i in range(n):
        a = pts[i] - center
        b = pts[(i + 1) % n] - center
        normal.x += (a.y - b.y) * (a.z + b.z)
        normal.y += (a.z - b.z) * (a.x + b.x)
        normal.z += (a.x - b.x) * (a.y + b.y)

    if normal.length <= 1e-8 and n >= 3:
        best_area = 0.0
        best_n = Vector((0.0, 0.0, 1.0))
        step = max(1, n // 12)
        p0 = pts[0]
        for i in range(1, n - 1, step):
            for j in range(i + 1, n, step):
                cr = (pts[i] - p0).cross(pts[j] - p0)
                if cr.length > best_area:
                    best_area = cr.length
                    best_n = cr
        normal = best_n

    if normal.length <= 1e-8:
        normal = Vector((0.0, 0.0, 1.0))
    else:
        normal.normalize()

    ref = Vector((1.0, 0.0, 0.0)) if abs(normal.x) < 0.9 else Vector((0.0, 1.0, 0.0))
    axis_u = normal.cross(ref).normalized()
    axis_v = normal.cross(axis_u).normalized()
    return center, axis_u, axis_v, normal


def _project_points(pts: list[Vector]) -> list[Vector]:
    """Project 3D points onto their best-fit 2D plane."""
    center, axis_u, axis_v, _normal = _fit_loop_plane(pts)
    return [Vector(((p - center).dot(axis_u), (p - center).dot(axis_v))) for p in pts]


def find_2d_crossings(pts_3d: list[Vector], closed: bool = True) -> list[tuple[int, int]]:
    """Return sorted non-adjacent edge-index crossing pairs for a 3D polyline projected onto its plane."""
    n = len(pts_3d)
    if n < 4:
        return []
    p2 = _project_points(pts_3d)
    edge_count = n if closed else n - 1
    if edge_count < 32:
        hits: list[tuple[int, int]] = []
        for i in range(edge_count):
            a0 = p2[i]
            a1 = p2[(i + 1) % n]
            if (a1 - a0).length <= _EPS:
                continue
            for j in range(i + 2, edge_count):
                if closed and i == 0 and j == edge_count - 1:
                    continue
                b0 = p2[j]
                b1 = p2[(j + 1) % n]
                if (b1 - b0).length <= _EPS:
                    continue
                if _seg_intersect_2d(a0, a1, b0, b1) is not None:
                    hits.append((i, j))
        return hits

    # X-axis sweep-and-prune for long polylines (identical pair order to naive scan)
    segs: list[tuple[float, float, float, float, float, int, Vector, Vector]] = []
    for i in range(edge_count):
        a0 = p2[i]
        a1 = p2[(i + 1) % n]
        if (a1 - a0).length <= _EPS:
            continue
        min_x = min(a0.x, a1.x)
        max_x = max(a0.x, a1.x)
        min_y = min(a0.y, a1.y)
        max_y = max(a0.y, a1.y)
        pad = 1e-4 + 2e-6 * max(max_x - min_x, max_y - min_y)
        segs.append((min_x, max_x, min_y, max_y, pad, i, a0, a1))

    segs.sort(key=lambda item: item[0])
    max_pad = max((s[4] for s in segs), default=0.0)
    hits_set: set[tuple[int, int]] = set()
    m = len(segs)
    for idx_a in range(m):
        _ax0, ax1, ay0, ay1, apad, i, a0, a1 = segs[idx_a]
        for idx_b in range(idx_a + 1, m):
            bx0, _bx1, by0, by1, bpad, j, b0, b1 = segs[idx_b]
            if bx0 > ax1 + max_pad:
                break
            pad = max(apad, bpad)
            if bx0 > ax1 + pad:
                continue
            if ay1 + pad < by0 or by1 + pad < ay0:
                continue
            lo, p_lo0, p_lo1, hi, p_hi0, p_hi1 = (
                (i, a0, a1, j, b0, b1) if i < j else (j, b0, b1, i, a0, a1)
            )
            if hi <= lo + 1:
                continue
            if closed and lo == 0 and hi == edge_count - 1:
                continue
            if _seg_intersect_2d(p_lo0, p_lo1, p_hi0, p_hi1) is not None:
                hits_set.add((lo, hi))
    return sorted(hits_set)


def count_2d_self_intersections(pts_3d: list[Vector], closed: bool = True) -> int:
    """Count non-adjacent edge self-intersections on the best-fit 2D projection plane."""
    return len(find_2d_crossings(pts_3d, closed=closed))


def _circular_handle_ratio(u0: Vector, u1: Vector) -> float:
    """Compute exact cubic Bezier handle ratio (4/3 * tan(phi/2) / tan(phi)) for circular fillets."""
    if u0.length <= _EPS or u1.length <= _EPS:
        return 0.55228475
    dot_val = max(-0.999999, min(0.999999, -u0.normalized().dot(u1.normalized())))
    theta = math.acos(dot_val)
    phi = max(1e-4, min(math.pi * 0.5 - 1e-4, (math.pi - theta) * 0.5))
    tan_phi = math.tan(phi)
    if abs(tan_phi) <= 1e-6:
        return 2.0 / 3.0
    ratio = (4.0 / 3.0) * (math.tan(phi * 0.5) / tan_phi)
    return max(0.05, min(0.99, ratio))


def _eval_cubic_bezier(p0: Vector, p1: Vector, p2: Vector, p3: Vector, t: float) -> Vector:
    mt = 1.0 - t
    return (
        (mt * mt * mt) * p0
        + (3.0 * mt * mt * t) * p1
        + (3.0 * mt * t * t) * p2
        + (t * t * t) * p3
    )


def _sample_bezier_arclen(
    p0: Vector,
    p1: Vector,
    p2: Vector,
    p3: Vector,
    count: int,
    slide: float = 0.0,
) -> list[Vector]:
    """Sample `count` points along a cubic Bezier parameterized uniformly by arc length."""
    if count <= 0:
        return []
    if count == 1:
        return [p0.copy()]
    if count == 2:
        return [p0.copy(), p3.copy()]

    lut_steps = 48
    lut_pts = [_eval_cubic_bezier(p0, p1, p2, p3, step / float(lut_steps)) for step in range(lut_steps + 1)]
    cum_len = [0.0]
    total = 0.0
    for i in range(1, len(lut_pts)):
        total += (lut_pts[i] - lut_pts[i - 1]).length
        cum_len.append(total)

    if total <= 1e-12:
        return [p0.copy() for _ in range(count)]

    out: list[Vector] = [p0.copy()]
    clamped_slide = max(-0.95, min(0.95, float(slide)))
    exp = 2.0 ** (-clamped_slide)

    for i in range(1, count - 1):
        frac = i / float(count - 1)
        u = frac ** exp
        target_s = u * total
        lo = 0
        hi = lut_steps
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if cum_len[mid] <= target_s:
                lo = mid
            else:
                hi = mid
        seg_len = cum_len[hi] - cum_len[lo]
        alpha = (target_s - cum_len[lo]) / seg_len if seg_len > 1e-12 else 0.0
        t = (lo + alpha) / float(lut_steps)
        out.append(_eval_cubic_bezier(p0, p1, p2, p3, t))

    out.append(p3.copy())
    return out


def _safe_rail_dirs(pts: list[Vector]) -> tuple[Vector, Vector]:
    """Resolve stable incoming rail directions u0 (at start) and u1 (at end)."""
    n = len(pts)
    u0 = Vector((1.0, 0.0, 0.0))
    for k in range(1, n):
        d = pts[k] - pts[0]
        if d.length > _EPS:
            u0 = d.normalized()
            break

    u1 = Vector((-1.0, 0.0, 0.0))
    for k in range(n - 2, -1, -1):
        d = pts[k] - pts[n - 1]
        if d.length > _EPS:
            u1 = d.normalized()
            break
    return u0, u1


def _build_open_chain_span(
    vert_indices: list[int],
    orig_positions: dict[int, Vector],
) -> BevelSpan | None:
    """Analyze an open chain `[v0, ..., v_{n-1}]` into a BevelSpan."""
    if len(vert_indices) < 4:
        return None
    pts = [orig_positions[vi].copy() for vi in vert_indices]
    p_start = pts[0]
    p_end = pts[-1]
    chord = (p_end - p_start).length
    if chord <= 1e-9:
        return None

    u0, u1 = _safe_rail_dirs(pts)
    cross_mag = u0.cross(u1).length

    is_corner_mode = False
    c0: Vector | None = None
    c1: Vector | None = None
    len0 = chord * 0.5
    len1 = chord * 0.5

    if cross_mag > 1e-3:
        res = intersect_line_line(p_start, p_start + u0, p_end, p_end + u1)
        if res is not None:
            ix0, ix1 = res
            s0 = (ix0 - p_start).dot(u0)
            s1 = (ix1 - p_end).dot(u1)
            skew = (ix0 - ix1).length
            if s0 > _EPS and s1 > _EPS and s0 < chord * 10.0 and s1 < chord * 10.0 and skew < chord * 2.0:
                is_corner_mode = True
                c0 = ix0
                c1 = ix1
                len0 = s0
                len1 = s1

    if is_corner_mode and c0 is not None and c1 is not None:
        cur_s0 = (pts[1] - p_start).length
        cur_s1 = (pts[-2] - p_end).length
        has_cross = count_2d_self_intersections(pts, closed=False) > 0

        # Detect backward reversals / overshoot past intersection
        p2 = _project_points(pts)
        has_reversal = False
        for k in range(1, len(p2) - 1):
            a = p2[k] - p2[k - 1]
            b = p2[k + 1] - p2[k]
            if a.length > _EPS and b.length > _EPS and a.angle(b, 0.0) > _REV_TURN_RAD:
                has_reversal = True
                break

        overshot = (
            has_cross
            or has_reversal
            or cur_s0 >= len0 * 0.98
            or cur_s1 >= len1 * 0.98
            or cur_s0 <= 1e-6
            or cur_s1 <= 1e-6
        )

        max_off0 = len0 * 0.98
        max_off1 = len1 * 0.98
        if overshot:
            safe = min(max_off0, max_off1, min(len0, len1) * 0.35)
            base_off0 = min(max_off0, max(1e-6, safe))
            base_off1 = min(max_off1, max(1e-6, safe))
        else:
            base_off0 = min(max_off0, max(1e-6, len0 - cur_s0))
            base_off1 = min(max_off1, max(1e-6, len1 - cur_s1))

        h_circ = _circular_handle_ratio(u0, u1)
        return BevelSpan(
            vert_indices=list(vert_indices),
            p_start=p_start,
            p_end=p_end,
            u0=u0,
            u1=u1,
            c0=c0,
            c1=c1,
            len0=len0,
            len1=len1,
            base_off0=base_off0,
            base_off1=base_off1,
            max_off0=max_off0,
            max_off1=max_off1,
            h_circ=h_circ,
            is_corner_mode=True,
            is_overshot=overshot,
            is_closed_corner=False,
        )

    # Fallback Hermite spline for parallel / S-curve chains
    h_len = chord / 3.0
    return BevelSpan(
        vert_indices=list(vert_indices),
        p_start=p_start,
        p_end=p_end,
        u0=u0,
        u1=u1,
        c0=None,
        c1=None,
        len0=chord,
        len1=chord,
        base_off0=h_len,
        base_off1=h_len,
        max_off0=chord * 1.5,
        max_off1=chord * 1.5,
        h_circ=0.55,
        is_corner_mode=False,
        is_overshot=count_2d_self_intersections(pts, closed=False) > 0,
        is_closed_corner=False,
    )


def _cyclic_slice(seq: list[int], start: int, end: int) -> list[int]:
    """Return closed-list vertices walking forward modulo len(seq) from start to end inclusive."""
    n = len(seq)
    out = [seq[start]]
    idx = start
    while idx != end:
        idx = (idx + 1) % n
        out.append(seq[idx])
        if len(out) > n:
            break
    return out


def _cyclic_edge_dist(n: int, a: int, b: int) -> int:
    return (b - a) % n


def _build_closed_loop_spans(
    loop_verts: list[int],
    orig_positions: dict[int, Vector],
    rail_lengths_out: dict[int, float],
    rail_id_offset: int,
) -> tuple[list[BevelSpan], int, int]:
    """Decompose a closed polygonal/beveled loop into non-overlapping corner BevelSpans + shared rail budgets."""
    n = len(loop_verts)
    if n < 4:
        return ([], 0, rail_id_offset)

    pts = [orig_positions[vi].copy() for vi in loop_verts]
    p2 = _project_points(pts)
    edge_lens = [(p2[(i + 1) % n] - p2[i]).length for i in range(n)]
    turns: list[float] = []
    for i in range(n):
        ea = p2[i] - p2[(i - 1) % n]
        eb = p2[(i + 1) % n] - p2[i]
        turns.append(ea.angle(eb, 0.0) if ea.length > _EPS and eb.length > _EPS else 0.0)

    crossings = find_2d_crossings(pts, closed=True)
    is_rail = [False] * n
    protected_arc = [False] * n

    # Pass 1: Inverted rails flanked by sharp overshoot reversals (> ~106 deg at both ends)
    for e in range(n):
        if turns[e] > _REV_TURN_RAD and turns[(e + 1) % n] > _REV_TURN_RAD:
            is_rail[e] = True

    # Pass 1b: Edges bounded strictly between two consecutive Pass-1 rails (smooth crossed arcs)
    pass1_rails = [e for e in range(n) if is_rail[e]]
    if len(pass1_rails) >= 2:
        for idx_r in range(len(pass1_rails)):
            ra = pass1_rails[idx_r]
            rb = pass1_rails[(idx_r + 1) % len(pass1_rails)]
            gap = _cyclic_edge_dist(n, (ra + 1) % n, rb)
            if 1 <= gap <= n // 2:
                for k_off in range(gap):
                    protected_arc[(ra + 1 + k_off) % n] = True

    # Pass 2: Direct crossing rail pairs whose shorter cyclic arc doesn't already wrap an inverted rail
    if crossings:
        sorted_lens = sorted(l for l in edge_lens if l > _EPS)
        med_len = sorted_lens[len(sorted_lens) // 2] if sorted_lens else 0.0
        for i, j in crossings:
            d_ij = _cyclic_edge_dist(n, (i + 1) % n, j)
            d_ji = _cyclic_edge_dist(n, (j + 1) % n, i)
            if d_ij <= d_ji:
                arc_edges = [(i + 1 + k) % n for k in range(d_ij)]
            else:
                arc_edges = [(j + 1 + k) % n for k in range(d_ji)]

            if any(is_rail[ae] for ae in arc_edges):
                continue
            if len(arc_edges) >= 1 and (edge_lens[i] >= med_len * 0.5 or edge_lens[j] >= med_len * 0.5):
                is_rail[i] = True
                is_rail[j] = True
                for ae in arc_edges:
                    protected_arc[ae] = True

    # Pass 3: Identify non-crossed straight polygon rails separating smooth bevel arcs
    non_zero_turns = [k for k in range(n) if turns[k] > 0.02]
    sorted_lens = sorted(l for l in edge_lens if l > _EPS)
    min_len = sorted_lens[0] if sorted_lens else 0.0
    max_len = sorted_lens[-1] if sorted_lens else 0.0
    if max_len > min_len * 1.35 or len(non_zero_turns) > 0:
        for e in range(n):
            if is_rail[e] or protected_arc[e]:
                continue
            len_e = edge_lens[e]
            len_prev = edge_lens[(e - 1) % n]
            len_next = edge_lens[(e + 1) % n]
            t_a = turns[e]
            t_b = turns[(e + 1) % n]

            # Never misclassify interior curved bevel segments (smooth bend at both ends & not strictly longer than both neighbors)
            if 0.04 < t_a < 0.75 and 0.04 < t_b < 0.75 and not (len_e > len_prev * 1.6 and len_e > len_next * 1.6):
                continue

            # Un-beveled sharp rectangle/polygon edge where both ends turn sharply (> ~50 deg)
            if t_a >= 0.90 and t_b >= 0.90 and (len_e >= min_len * 1.4 or len_prev >= min_len * 1.4):
                is_rail[e] = True
            # Straight rail edge noticeably longer than neighboring bevel segments
            elif len_e > min_len * 2.2 and (len_e > len_prev * 1.35 or len_e > len_next * 1.35):
                is_rail[e] = True
            # Straight rail edge leading out of a clean sharp corner into a smaller bevel edge
            elif (t_a >= 0.90 and len_e > len_next * 1.5) or (t_b >= 0.90 and len_e > len_prev * 1.5):
                is_rail[e] = True

    # Pass 3b: Fallback for ultra-wide clamped bevels whose flat rails shrank below arc segment length:
    # identify straight tangent flats as strict local minima of summed endpoint turn angles (circles have constant turns).
    if sum(1 for r in is_rail if r) < 2 and len(non_zero_turns) > 0:
        turn_sums = [turns[e] + turns[(e + 1) % n] for e in range(n)]
        for e in range(n):
            if protected_arc[e]:
                continue
            ts = turn_sums[e]
            if ts < turn_sums[(e - 1) % n] * 0.88 and ts < turn_sums[(e + 1) % n] * 0.88:
                is_rail[e] = True

    rail_edges = [e for e in range(n) if is_rail[e]]
    if len(rail_edges) < 2:
        return ([], 0, rail_id_offset)

    # Order intervals between consecutive rail edges around the loop:
    # For rail edge r_k, corner/vertex gap sits from vertex (r_k + 1) % n to vertex r_{k+1}.
    m_rails = len(rail_edges)
    node_points: list[Vector] = []
    corner_slices: list[list[int]] = []
    corner_is_overshot: list[bool] = []
    rail_ids: list[int] = []

    crossing_edge_set = {e for pair in crossings for e in pair}

    for k in range(m_rails):
        r_in = rail_edges[k]
        r_out = rail_edges[(k + 1) % m_rails]
        v_start_idx = (r_in + 1) % n
        v_end_idx = r_out
        v_slice = _cyclic_slice(loop_verts, v_start_idx, v_end_idx)
        corner_slices.append(v_slice)

        rail_ids.append(rail_id_offset + k)

        if len(v_slice) == 1:
            # Un-beveled sharp vertex
            node_points.append(orig_positions[v_slice[0]].copy())
            corner_is_overshot.append(False)
            continue

        a0 = orig_positions[loop_verts[r_in]]
        a1 = orig_positions[loop_verts[(r_in + 1) % n]]
        b0 = orig_positions[loop_verts[r_out]]
        b1 = orig_positions[loop_verts[(r_out + 1) % n]]

        da = a1 - a0
        db = b1 - b0
        mid_pt = (orig_positions[v_slice[0]] + orig_positions[v_slice[-1]]) * 0.5
        chord_len = (orig_positions[v_slice[-1]] - orig_positions[v_slice[0]]).length
        ref_scale = max(chord_len, da.length, db.length, 1e-4)
        ix_pt = None
        if da.length > _EPS and db.length > _EPS and da.normalized().cross(db.normalized()).length > 1e-3:
            res = intersect_line_line(a0, a1, b0, b1)
            if res is not None:
                ix_a, ix_b = res
                cand_pt = (ix_a + ix_b) * 0.5
                if (
                    all(math.isfinite(c) for c in cand_pt)
                    and (ix_a - ix_b).length <= ref_scale * 2.0 + 0.05
                    and (cand_pt - mid_pt).length <= ref_scale * 25.0
                ):
                    ix_pt = cand_pt
        if ix_pt is None:
            ix_pt = mid_pt

        node_points.append(ix_pt)

        s_pts = [orig_positions[vi] for vi in v_slice]
        has_fold = any(turns[(v_start_idx + off) % n] > _REV_TURN_RAD for off in range(len(v_slice)))
        has_cross = (r_in in crossing_edge_set and r_out in crossing_edge_set) or find_2d_crossings(s_pts, closed=False) != []
        if not has_cross and crossings:
            # Check edge-length / direction inversion on adjacent bevel edges too
            p2_slice = [p2[(v_start_idx + off) % n] for off in range(len(v_slice))]
            for si in range(len(p2_slice) - 2):
                va = p2_slice[si + 1] - p2_slice[si]
                vb = p2_slice[si + 2] - p2_slice[si + 1]
                if va.length > _EPS and vb.length > _EPS and va.angle(vb, 0.0) > _REV_TURN_RAD:
                    has_fold = True
                    break
        corner_is_overshot.append(has_fold or has_cross or bool(crossings))

    next_rail_offset = rail_id_offset + m_rails
    # Rail edge r_out connects corner node k to corner node (k + 1) % m_rails!
    # Wait: rail edge r_in enters node k from node (k - 1) % m_rails, and r_out exits node k to node (k + 1) % m_rails.
    spans: list[BevelSpan] = []
    overshot_total = 0

    for k in range(m_rails):
        v_slice = corner_slices[k]
        if len(v_slice) < 2:
            continue

        c_prev = node_points[(k - 1) % m_rails]
        c_curr = node_points[k]
        c_next = node_points[(k + 1) % m_rails]

        v_in = c_curr - c_prev
        v_out = c_curr - c_next
        len_in = v_in.length
        len_out = v_out.length
        if len_in <= 1e-8 or len_out <= 1e-8:
            continue

        u0 = v_in / len_in
        u1 = v_out / len_out

        # Rail segment index connecting node (k-1)->node k is rail_ids[(k-1)%m], and node k->node (k+1) is rail_ids[k]
        rid_in = rail_ids[(k - 1) % m_rails]
        rid_out = rail_ids[k]
        rail_lengths_out[rid_in] = len_in
        rail_lengths_out[rid_out] = len_out

        prev_is_movable = len(corner_slices[(k - 1) % m_rails]) >= 2
        next_is_movable = len(corner_slices[(k + 1) % m_rails]) >= 2

        p_orig_s = orig_positions[v_slice[0]]
        p_orig_e = orig_positions[v_slice[-1]]
        cur_off0 = (c_curr - p_orig_s).dot(u0)
        cur_off1 = (c_curr - p_orig_e).dot(u1)

        safe_cap_in = len_in * (0.46 if prev_is_movable else 0.92)
        safe_cap_out = len_out * (0.46 if next_is_movable else 0.92)

        is_over = (
            corner_is_overshot[k]
            or cur_off0 <= 1e-6
            or cur_off1 <= 1e-6
            or cur_off0 > safe_cap_in
            or cur_off1 > safe_cap_out
        )
        if is_over:
            overshot_total += 1
            safe_off = min(safe_cap_in, safe_cap_out, min(len_in, len_out) * 0.30)
            base_off0 = max(1e-6, safe_off)
            base_off1 = max(1e-6, safe_off)
        else:
            base_off0 = min(len_in * 0.98, max(1e-6, cur_off0))
            base_off1 = min(len_out * 0.98, max(1e-6, cur_off1))

        h_circ = _circular_handle_ratio(u0, u1)
        is_corner_mode = u0.cross(u1).length > 1e-3

        spans.append(
            BevelSpan(
                vert_indices=list(v_slice),
                p_start=c_prev,
                p_end=c_next,
                u0=u0,
                u1=u1,
                c0=c_curr.copy(),
                c1=c_curr.copy(),
                len0=len_in,
                len1=len_out,
                base_off0=base_off0,
                base_off1=base_off1,
                max_off0=len_in * 0.98,
                max_off1=len_out * 0.98,
                h_circ=h_circ,
                is_corner_mode=is_corner_mode,
                is_overshot=is_over,
                is_closed_corner=True,
                rail_id0=rid_in if prev_is_movable else None,
                rail_id1=rid_out if next_is_movable else None,
            )
        )

    return (spans, overshot_total, next_rail_offset)


def _trace_boundary_loops(boundary_edges: list[bmesh.types.BMEdge]) -> list[list[int]]:
    """Trace closed boundary loops from edges having exactly 1 selected face."""
    adj: dict[int, list[int]] = {}
    for e in boundary_edges:
        a, b = e.verts[0].index, e.verts[1].index
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)

    if not adj or any(len(nbs) != 2 for nbs in adj.values()):
        return []

    visited: set[int] = set()
    loops: list[list[int]] = []
    for start in sorted(adj):
        if start in visited:
            continue
        loop: list[int] = []
        prev = -1
        cur = start
        while True:
            visited.add(cur)
            loop.append(cur)
            nbs = adj[cur]
            nxt = nbs[0] if nbs[0] != prev else nbs[1]
            if nxt == start:
                break
            if nxt in visited:
                return []
            prev = cur
            cur = nxt
        if len(loop) >= 4:
            loops.append(loop)
    return loops


def _analyze_quad_strip_edges(
    quads: list[bmesh.types.BMFace],
) -> tuple[list[list[int]], list[list[int]], list[list[int]], list[list[int]]]:
    """Decompose a grid of quads into two orthogonal families of (open_chains, closed_loops)."""
    edge_class: dict[int, int] = {}
    quad_loops: dict[int, tuple[bmesh.types.BMLoop, ...]] = {q.index: tuple(q.loops) for q in quads}

    # Build edge -> quads adjacency
    edge_to_quads: dict[int, list[bmesh.types.BMFace]] = {}
    for q in quads:
        for lp in q.loops:
            edge_to_quads.setdefault(lp.edge.index, []).append(q)

    visited_q: set[int] = set()
    for seed_q in quads:
        if seed_q.index in visited_q:
            continue
        seed_loops = quad_loops[seed_q.index]
        edge_class[seed_loops[0].edge.index] = 0
        edge_class[seed_loops[2].edge.index] = 0
        edge_class[seed_loops[1].edge.index] = 1
        edge_class[seed_loops[3].edge.index] = 1

        q_queue: deque[bmesh.types.BMFace] = deque([seed_q])
        visited_q.add(seed_q.index)
        while q_queue:
            q = q_queue.popleft()
            lps = quad_loops[q.index]
            c0 = edge_class.get(lps[0].edge.index)
            if c0 is None:
                c0 = edge_class.get(lps[2].edge.index)
            c1 = edge_class.get(lps[1].edge.index)
            if c1 is None:
                c1 = edge_class.get(lps[3].edge.index)
            if c0 is None and c1 is None:
                continue
            if c0 is None:
                c0 = 1 - c1
            if c1 is None:
                c1 = 1 - c0
            if c0 == c1:
                return ([], [], [], [])
            for idx, cls_val in ((0, c0), (2, c0), (1, c1), (3, c1)):
                e_idx = lps[idx].edge.index
                if e_idx in edge_class and edge_class[e_idx] != cls_val:
                    return ([], [], [], [])
                edge_class[e_idx] = cls_val
                for nq in edge_to_quads.get(e_idx, ()):
                    if nq.index not in visited_q:
                        visited_q.add(nq.index)
                        q_queue.append(nq)

    def _trace_class(cls_val: int) -> tuple[list[list[int]], list[list[int]]]:
        adj: dict[int, list[int]] = {}
        edge_objs: set[int] = set()
        for q in quads:
            for e in q.edges:
                if e.index in edge_class and edge_class[e.index] == cls_val and e.index not in edge_objs:
                    edge_objs.add(e.index)
                    a, b = e.verts[0].index, e.verts[1].index
                    adj.setdefault(a, []).append(b)
                    adj.setdefault(b, []).append(a)
        return _partition_edge_graph(adj)

    open0, closed0 = _trace_class(0)
    open1, closed1 = _trace_class(1)
    return (open0, closed0, open1, closed1)


def _partition_edge_graph(adj: dict[int, list[int]]) -> tuple[list[list[int]], list[list[int]]]:
    """Partition degree <= 2 vertex adjacency graph into open chains and closed loops."""
    if not adj or any(len(nbs) > 2 for nbs in adj.values()):
        return ([], [])

    visited: set[int] = set()
    open_chains: list[list[int]] = []
    closed_loops: list[list[int]] = []

    # Open chains starting from degree-1 endpoints
    for start in sorted(adj):
        if start in visited or len(adj[start]) != 1:
            continue
        chain = [start]
        visited.add(start)
        prev = -1
        cur = start
        while True:
            nbs = [x for x in adj[cur] if x != prev]
            if not nbs:
                break
            nxt = nbs[0]
            if nxt in visited:
                break
            visited.add(nxt)
            chain.append(nxt)
            prev = cur
            cur = nxt
        if len(chain) >= 4:
            open_chains.append(chain)

    # Closed loops (all degree-2)
    for start in sorted(adj):
        if start in visited:
            continue
        loop: list[int] = []
        prev = -1
        cur = start
        ok = True
        while True:
            visited.add(cur)
            loop.append(cur)
            nbs = adj[cur]
            if len(nbs) != 2:
                ok = False
                break
            nxt = nbs[0] if nbs[0] != prev else nbs[1]
            if nxt == start:
                break
            if nxt in visited:
                ok = False
                break
            prev = cur
            cur = nxt
        if ok and len(loop) >= 4:
            closed_loops.append(loop)

    return (open_chains, closed_loops)


def _compile_family(
    open_chains: list[list[int]],
    closed_loops: list[list[int]],
    orig_positions: dict[int, Vector],
) -> tuple[list[BevelSpan], dict[int, float], int, int, int]:
    """Build BevelSpans and shared rail budgets for one family of open chains and closed loops."""
    spans: list[BevelSpan] = []
    rail_lengths: dict[int, float] = {}
    rail_offset = 0
    overshot_count = 0
    open_cnt = 0
    closed_cnt = 0

    for chain in open_chains:
        sp = _build_open_chain_span(chain, orig_positions)
        if sp is not None:
            spans.append(sp)
            open_cnt += 1
            if sp.is_overshot:
                overshot_count += 1

    for loop in closed_loops:
        lspans, lover, rail_offset = _build_closed_loop_spans(loop, orig_positions, rail_lengths, rail_offset)
        if lspans:
            spans.extend(lspans)
            closed_cnt += 1
            overshot_count += lover

    return (spans, rail_lengths, open_cnt, closed_cnt, overshot_count)


def _family_bend_score(
    open_chains: list[list[int]],
    closed_loops: list[list[int]],
    orig_positions: dict[int, Vector],
) -> float:
    """Measure cumulative directional turn so bevel-arc axis outranks straight extrusion rails."""
    score = 0.0
    for seq in open_chains + closed_loops:
        if len(seq) < 3:
            continue
        pts = [orig_positions[vi] for vi in seq]
        for i in range(1, len(pts) - 1):
            a = pts[i] - pts[i - 1]
            b = pts[i + 1] - pts[i]
            if a.length > _EPS and b.length > _EPS:
                score += a.angle(b, 0.0)
    return score


def analyze_selection(bm: bmesh.types.BMesh) -> BevelRepairSession | None:
    """Analyze selected Edit Mesh edges or faces into a non-destructive BevelRepairSession."""
    bm.verts.ensure_lookup_table()
    bm.verts.index_update()
    bm.edges.ensure_lookup_table()
    bm.edges.index_update()
    bm.faces.ensure_lookup_table()
    bm.faces.index_update()

    sel_faces = [f for f in bm.faces if f.select]
    sel_edges = [e for e in bm.edges if e.select]

    def _snapshot_indices(vert_seqs: list[list[int]]) -> dict[int, Vector]:
        snaps: dict[int, Vector] = {}
        bm_verts = bm.verts
        for seq in vert_seqs:
            for vi in seq:
                if vi not in snaps:
                    snaps[vi] = bm_verts[vi].co.copy()
        return snaps

    def _trim_orig_positions(snaps: dict[int, Vector], *span_lists: list[BevelSpan]) -> dict[int, Vector]:
        used = {vi for span_list in span_lists for sp in span_list for vi in sp.vert_indices}
        return {vi: snaps[vi] for vi in used if vi in snaps}

    # Candidate quad grids from selected faces or completely-selected edge quads
    quads: list[bmesh.types.BMFace] = []
    if len(sel_faces) >= 2 and all(len(f.verts) == 4 for f in sel_faces):
        quads = sel_faces
    elif not sel_faces and sel_edges:
        sel_edge_set = {e.index for e in sel_edges}
        seen_quads: set[int] = set()
        cand_quads: list[bmesh.types.BMFace] = []
        covered_edges: set[int] = set()
        for e in sel_edges:
            for f in e.link_faces:
                if f.index in seen_quads:
                    continue
                seen_quads.add(f.index)
                if len(f.verts) == 4 and all(fe.index in sel_edge_set for fe in f.edges):
                    cand_quads.append(f)
                    for fe in f.edges:
                        covered_edges.add(fe.index)
        if cand_quads and sel_edge_set.issubset(covered_edges):
            quads = cand_quads

    if quads:
        o0, c0, o1, c1 = _analyze_quad_strip_edges(quads)
        cand_pos = _snapshot_indices(o0 + c0 + o1 + c1)
        sp0, rl0, op0, cl0, ov0 = _compile_family(o0, c0, cand_pos)
        sp1, rl1, op1, cl1, ov1 = _compile_family(o1, c1, cand_pos)

        if sp0 or sp1:
            if sp0 and sp1:
                b0 = _family_bend_score(o0, c0, cand_pos)
                b1 = _family_bend_score(o1, c1, cand_pos)
                if b1 > b0 + 1e-4:
                    primary = (sp1, rl1, op1, cl1, ov1)
                    alt = (sp0, rl0)
                else:
                    primary = (sp0, rl0, op0, cl0, ov0)
                    alt = (sp1, rl1)
            elif sp0:
                primary = (sp0, rl0, op0, cl0, ov0)
                alt = ([], {})
            else:
                primary = (sp1, rl1, op1, cl1, ov1)
                alt = ([], {})

            return BevelRepairSession(
                bm=bm,
                spans=primary[0],
                alt_spans=alt[0],
                orig_positions=_trim_orig_positions(cand_pos, primary[0], alt[0]),
                closed_loop_count=primary[3],
                open_chain_count=primary[2],
                overshot_count=primary[4],
                rail_lengths=primary[1],
                alt_rail_lengths=alt[1],
            )

    # Selected faces forming closed inset face(s) -> trace boundary loop(s)
    if sel_faces:
        sel_face_set = {f.index for f in sel_faces}
        seen_be: set[int] = set()
        boundary_edges: list[bmesh.types.BMEdge] = []
        for f in sel_faces:
            for e in f.edges:
                if e.index in seen_be:
                    continue
                seen_be.add(e.index)
                if sum(1 for lf in e.link_faces if lf.index in sel_face_set) == 1:
                    boundary_edges.append(e)
        closed_loops = _trace_boundary_loops(boundary_edges)
        if closed_loops:
            cand_pos = _snapshot_indices(closed_loops)
            spans, rl, op_cnt, cl_cnt, ov_cnt = _compile_family([], closed_loops, cand_pos)
            if spans:
                return BevelRepairSession(
                    bm=bm,
                    spans=spans,
                    orig_positions=_trim_orig_positions(cand_pos, spans),
                    closed_loop_count=cl_cnt,
                    open_chain_count=op_cnt,
                    overshot_count=ov_cnt,
                    rail_lengths=rl,
                )

    # Selected edge chains / closed loops
    if sel_edges:
        adj: dict[int, list[int]] = {}
        for e in sel_edges:
            a, b = e.verts[0].index, e.verts[1].index
            adj.setdefault(a, []).append(b)
            adj.setdefault(b, []).append(a)
        open_chains, closed_loops = _partition_edge_graph(adj)
        if open_chains or closed_loops:
            cand_pos = _snapshot_indices(open_chains + closed_loops)
            spans, rl, op_cnt, cl_cnt, ov_cnt = _compile_family(open_chains, closed_loops, cand_pos)
            if spans:
                return BevelRepairSession(
                    bm=bm,
                    spans=spans,
                    orig_positions=_trim_orig_positions(cand_pos, spans),
                    closed_loop_count=cl_cnt,
                    open_chain_count=op_cnt,
                    overshot_count=ov_cnt,
                    rail_lengths=rl,
                )

    return None


def _compute_span_endpoints(span: BevelSpan, off0: float, off1: float) -> tuple[Vector, Vector, Vector, Vector]:
    """Compute (p0, c_h0, c_h1, p3) for a corner-mode BevelSpan."""
    assert span.c0 is not None and span.c1 is not None
    p0 = span.c0 - off0 * span.u0
    p3 = span.c1 - off1 * span.u1
    return (p0, span.c0, span.c1, p3)


def apply_session(
    session: BevelRepairSession,
    *,
    width: float = 1.0,
    tension: float = 1.0,
    slide: float = 0.0,
    clamp_overlap: bool = True,
    merge_corner: bool = False,
    use_alt_axis: bool = False,
) -> int:
    """Restore previously dirtied coordinates and apply smooth untangled corner bevels for the given parameters."""
    if not getattr(session.bm, "is_valid", False):
        return 0
    bm_verts = session.bm.verts
    bm_verts.ensure_lookup_table()
    vert_count = len(bm_verts)
    for vi in session.dirty_verts:
        orig_co = session.orig_positions.get(vi)
        if orig_co is not None and 0 <= vi < vert_count:
            bm_verts[vi].co = orig_co.copy()
    session.dirty_verts.clear()

    spans = session.alt_spans if (use_alt_axis and session.alt_spans) else session.spans
    rail_lengths = session.alt_rail_lengths if (use_alt_axis and session.alt_spans) else session.rail_lengths
    if not spans:
        return 0

    w_factor = max(0.0, float(width))
    t_factor = max(0.0, float(tension))

    offs: list[list[float]] = []
    for sp in spans:
        if merge_corner:
            offs.append([0.0, 0.0])
            continue
        o0 = sp.base_off0 * w_factor
        o1 = sp.base_off1 * w_factor
        if clamp_overlap:
            o0 = min(max(0.0, o0), sp.max_off0)
            o1 = min(max(0.0, o1), sp.max_off1)
        offs.append([o0, o1])

    # Global neighbor clamping along shared closed-loop rails so adjacent corners cannot cross
    if clamp_overlap and not merge_corner and rail_lengths:
        rail_users: dict[int, list[tuple[int, int]]] = {}
        for s_idx, sp in enumerate(spans):
            if sp.rail_id0 is not None:
                rail_users.setdefault(sp.rail_id0, []).append((s_idx, 0))
            if sp.rail_id1 is not None:
                rail_users.setdefault(sp.rail_id1, []).append((s_idx, 1))

        for rid, members in rail_users.items():
            l_rail = rail_lengths.get(rid, 0.0)
            if l_rail <= 1e-8:
                continue
            budget = l_rail * 0.96
            demand = sum(offs[s_idx][end_idx] for s_idx, end_idx in members)
            if demand > budget and demand > 1e-12:
                scale = budget / demand
                for s_idx, end_idx in members:
                    offs[s_idx][end_idx] *= scale

    updated = 0
    for s_idx, sp in enumerate(spans):
        count = len(sp.vert_indices)
        if count < 2:
            continue

        o0, o1 = offs[s_idx]

        if merge_corner and sp.is_corner_mode and sp.c0 is not None and sp.c1 is not None:
            corner_pt = (sp.c0 + sp.c1) * 0.5
            inner_start = 0 if sp.is_closed_corner else 1
            inner_end = count if sp.is_closed_corner else count - 1
            for k in range(inner_start, inner_end):
                vi = sp.vert_indices[k]
                if 0 <= vi < vert_count:
                    bm_verts[vi].co = corner_pt.copy()
                    session.dirty_verts.add(vi)
                    updated += 1
            continue

        if sp.is_corner_mode and sp.c0 is not None and sp.c1 is not None:
            p0, ch0, ch1, p3 = _compute_span_endpoints(sp, o0, o1)
            k_handle = sp.h_circ * t_factor
            if clamp_overlap:
                k_handle = min(0.99, k_handle)
            p1 = p0 + (ch0 - p0) * k_handle
            p2 = p3 + (ch1 - p3) * k_handle
            if sp.is_closed_corner:
                sampled = _sample_bezier_arclen(p0, p1, p2, p3, count, slide=slide)
                for k in range(count):
                    vi = sp.vert_indices[k]
                    if 0 <= vi < vert_count:
                        bm_verts[vi].co = sampled[k]
                        session.dirty_verts.add(vi)
                        updated += 1
            else:
                # Open corner chain: v[0] and v[-1] are fixed outer rail anchors, while
                # v[1]..v[-2] form the bevel curve from tangent p0 to tangent p3.
                inner_count = count - 2
                sampled = _sample_bezier_arclen(p0, p1, p2, p3, inner_count, slide=slide)
                for k in range(inner_count):
                    vi = sp.vert_indices[k + 1]
                    if 0 <= vi < vert_count:
                        bm_verts[vi].co = sampled[k]
                        session.dirty_verts.add(vi)
                        updated += 1
        else:
            p0 = sp.p_start
            p3 = sp.p_end
            chord = (p3 - p0).length
            h_scale = o0 * t_factor if sp.base_off0 > 1e-8 else (chord / 3.0) * w_factor * t_factor
            if clamp_overlap:
                h_scale = min(chord * 0.65, h_scale)
            p1 = p0 + sp.u0 * h_scale
            p2 = p3 + sp.u1 * h_scale
            sampled = _sample_bezier_arclen(p0, p1, p2, p3, count, slide=slide)
            for k in range(1, count - 1):
                vi = sp.vert_indices[k]
                if 0 <= vi < vert_count:
                    bm_verts[vi].co = sampled[k]
                    session.dirty_verts.add(vi)
                    updated += 1

    return updated


def restore_session(session: BevelRepairSession) -> None:
    """Restore every vertex dirtied during the session to its initial pre-operator coordinates."""
    if not getattr(session.bm, "is_valid", False):
        session.dirty_verts.clear()
        return
    bm_verts = session.bm.verts
    bm_verts.ensure_lookup_table()
    vert_count = len(bm_verts)
    to_restore = session.dirty_verts if session.dirty_verts else session.orig_positions.keys()
    for vi in to_restore:
        orig_co = session.orig_positions.get(vi)
        if orig_co is not None and 0 <= vi < vert_count:
            bm_verts[vi].co = orig_co.copy()
    session.dirty_verts.clear()


def finalize_merge(
    session: BevelRepairSession,
    use_alt_axis: bool = False,
    merge_dist: float = 1e-4,
) -> int:
    """Weld collapsed corner vertices per span when Merge Corner is active."""
    if not getattr(session.bm, "is_valid", False):
        return 0
    spans = session.alt_spans if (use_alt_axis and session.alt_spans) else session.spans
    session.bm.verts.ensure_lookup_table()
    # Collect BMVert objects upfront so earlier remove_doubles calls do not shift indices
    # and distinct corner spans never weld across separate mesh islands or corners.
    span_groups: list[list[bmesh.types.BMVert]] = []
    bm_verts = session.bm.verts
    vert_count = len(bm_verts)
    for sp in spans:
        if not sp.is_corner_mode:
            continue
        start_k = 0 if sp.is_closed_corner else 1
        end_k = len(sp.vert_indices) if sp.is_closed_corner else len(sp.vert_indices) - 1
        grp: list[bmesh.types.BMVert] = []
        seen: set[bmesh.types.BMVert] = set()
        for k in range(start_k, end_k):
            vi = sp.vert_indices[k]
            if 0 <= vi < vert_count:
                v = bm_verts[vi]
                if v not in seen:
                    seen.add(v)
                    grp.append(v)
        if len(grp) >= 2:
            span_groups.append(grp)
    if not span_groups:
        return 0
    before = len(session.bm.verts)
    for grp in span_groups:
        live_verts = [v for v in grp if v.is_valid]
        if len(live_verts) >= 2:
            bmesh.ops.remove_doubles(session.bm, verts=live_verts, dist=merge_dist)
    session.bm.verts.ensure_lookup_table()
    return max(0, before - len(session.bm.verts))
