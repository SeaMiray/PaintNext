"""Offline 4x-supersampled monochrome SDF/vector icon generator for 3D Blend Painter.

Generates the curated 35 core icons (`bp_*.png`) into `src/blend_painter_3d/assets/icons/`
with a Blender-native monochrome palette (reserving a single understated cyan brand accent
exclusively on `bp_logo.png`), removes retired/legacy PNGs, and optionally renders a labeled
contact sheet preview on Dark, Active-Blue, and Light Blender UI chips.

Usage:
    python scripts/generate_icons.py
    python scripts/generate_icons.py --preview path/to/icon_contact_sheet.png
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
ICONS_DIR = WORKSPACE_ROOT / "src" / "blend_painter_3d" / "assets" / "icons"

# Monochrome Blender-Native Palette (RGB 0..1)
MONO_HI = (0.937, 0.949, 0.969)    # #EFF2F7 Primary bright stroke / silhouette
MONO_MID = (0.678, 0.725, 0.784)   # #ADB9C8 Secondary depth / body tone
MONO_LOW = (0.396, 0.443, 0.514)   # #657183 Recessed plane / structural shade
MONO_DARK = (0.145, 0.176, 0.220)  # #252D38 Subtle interior shadow / backing

# Exclusive single accent for the add-on header brand mark (bp_logo)
BRAND_ACCENT = (0.322, 0.722, 0.910)      # #52B8E8
BRAND_ACCENT_DEEP = (0.145, 0.525, 0.765) # #2586C3


# ---------------------------------------------------------------------------
# Analytic 2D SDF Canvas (4x Supersampled)
# ---------------------------------------------------------------------------


class Canvas:
    """Float32 RGBA SDF vector drawing canvas with normalized [0..1] coordinates."""

    def __init__(self, size: int = 256) -> None:
        self.size = size
        self.aa = 1.6 / float(size)
        coords = (np.arange(size, dtype=np.float32) + 0.5) / float(size)
        self.gx, self.gy = np.meshgrid(coords, coords)
        self.rgb = np.zeros((size, size, 3), dtype=np.float32)
        self.alpha = np.zeros((size, size), dtype=np.float32)

    def _fill_array(self, fill: tuple | np.ndarray) -> np.ndarray:
        if isinstance(fill, np.ndarray):
            return fill
        arr = np.empty((self.size, self.size, 3), dtype=np.float32)
        arr[..., 0] = fill[0]
        arr[..., 1] = fill[1]
        arr[..., 2] = fill[2]
        return arr

    def grad_v(self, c1: tuple, c2: tuple, y0: float = 0.14, y1: float = 0.86) -> np.ndarray:
        t = np.clip((self.gy - y0) / max(1e-5, y1 - y0), 0.0, 1.0)[..., None]
        return np.array(c1, np.float32) * (1.0 - t) + np.array(c2, np.float32) * t

    def grad_h(self, c1: tuple, c2: tuple, x0: float = 0.14, x1: float = 0.86) -> np.ndarray:
        t = np.clip((self.gx - x0) / max(1e-5, x1 - x0), 0.0, 1.0)[..., None]
        return np.array(c1, np.float32) * (1.0 - t) + np.array(c2, np.float32) * t

    def grad_diag(self, c1: tuple, c2: tuple) -> np.ndarray:
        t = np.clip(((self.gx - 0.15) + (self.gy - 0.15)) / 1.4, 0.0, 1.0)[..., None]
        return np.array(c1, np.float32) * (1.0 - t) + np.array(c2, np.float32) * t

    def _smooth_mask(self, d: np.ndarray) -> np.ndarray:
        edge = np.clip((self.aa - d) / (2.0 * self.aa), 0.0, 1.0)
        return edge * edge * (3.0 - 2.0 * edge)

    def composite_mask(self, mask: np.ndarray, fill: tuple | np.ndarray, opacity: float = 1.0) -> None:
        src_a = np.clip(mask * opacity, 0.0, 1.0)
        src_rgb = self._fill_array(fill)
        out_a = src_a + self.alpha * (1.0 - src_a)
        safe_a = np.maximum(out_a, 1e-6)
        self.rgb = (src_rgb * src_a[..., None] + self.rgb * (self.alpha * (1.0 - src_a))[..., None]) / safe_a[..., None]
        self.alpha = out_a

    def fill(self, d: np.ndarray, fill: tuple | np.ndarray, opacity: float = 1.0) -> None:
        self.composite_mask(self._smooth_mask(d), fill, opacity=opacity)

    def stroke(self, d: np.ndarray, width: float, fill: tuple | np.ndarray, opacity: float = 1.0) -> None:
        ring = np.abs(d) - width * 0.5
        self.fill(ring, fill, opacity=opacity)

    def subtract_sdf(self, d: np.ndarray, opacity: float = 1.0) -> None:
        """Punch out shape `d < 0` cleanly into alpha."""
        cut = self._smooth_mask(d) * opacity
        self.alpha = np.clip(self.alpha * (1.0 - cut), 0.0, 1.0)

    # --- SDF Primitives ---

    def sd_circle(self, cx: float, cy: float, r: float) -> np.ndarray:
        return np.hypot(self.gx - cx, self.gy - cy) - r

    def sd_ellipse(self, cx: float, cy: float, rx: float, ry: float, angle_deg: float = 0.0) -> np.ndarray:
        dx = self.gx - cx
        dy = self.gy - cy
        if angle_deg != 0.0:
            rad = math.radians(angle_deg)
            ca, sa = math.cos(rad), math.sin(rad)
            dx, dy = dx * ca + dy * sa, -dx * sa + dy * ca
        nx = dx / max(1e-5, rx)
        ny = dy / max(1e-5, ry)
        return (np.hypot(nx, ny) - 1.0) * min(rx, ry)

    def sd_round_box(
        self,
        cx: float,
        cy: float,
        hx: float,
        hy: float,
        r: float = 0.04,
        angle_deg: float = 0.0,
    ) -> np.ndarray:
        dx = self.gx - cx
        dy = self.gy - cy
        if angle_deg != 0.0:
            rad = math.radians(angle_deg)
            ca, sa = math.cos(rad), math.sin(rad)
            dx, dy = dx * ca + dy * sa, -dx * sa + dy * ca
        qx = np.abs(dx) - (hx - r)
        qy = np.abs(dy) - (hy - r)
        return np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0)) + np.minimum(np.maximum(qx, qy), 0.0) - r

    def sd_segment(self, ax: float, ay: float, bx: float, by: float, r: float = 0.0) -> np.ndarray:
        pax = self.gx - ax
        pay = self.gy - ay
        bax = bx - ax
        bay = by - ay
        denom = max(1e-8, bax * bax + bay * bay)
        h = np.clip((pax * bax + pay * bay) / denom, 0.0, 1.0)
        return np.hypot(pax - bax * h, pay - bay * h) - r

    def sd_polyline(self, pts: list[tuple[float, float]], r: float = 0.03) -> np.ndarray:
        d = self.sd_segment(pts[0][0], pts[0][1], pts[1][0], pts[1][1], r)
        for i in range(1, len(pts) - 1):
            d = np.minimum(d, self.sd_segment(pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1], r))
        return d

    def sd_polygon(self, pts: list[tuple[float, float]]) -> np.ndarray:
        n = len(pts)
        d2 = (self.gx - pts[0][0]) ** 2 + (self.gy - pts[0][1]) ** 2
        s = np.ones_like(self.gx)
        for i in range(n):
            j = (i - 1) % n
            vx, vy = pts[i]
            wx, wy = pts[j]
            ex, ey = wx - vx, wy - vy
            px, py = self.gx - vx, self.gy - vy
            t = np.clip((px * ex + py * ey) / max(1e-8, ex * ex + ey * ey), 0.0, 1.0)
            bx = px - ex * t
            by = py - ey * t
            d2 = np.minimum(d2, bx * bx + by * by)

            c1 = self.gy >= vy
            c2 = self.gy < wy
            c3 = ex * py > ey * px
            flip = (c1 & c2 & c3) | ((~c1) & (~c2) & (~c3))
            s = np.where(flip, -s, s)
        return s * np.sqrt(d2)

    def sd_arc(self, cx: float, cy: float, r: float, a0_deg: float, a1_deg: float, thickness: float) -> np.ndarray:
        steps = max(24, int(abs(a1_deg - a0_deg) / 4))
        pts = []
        for i in range(steps + 1):
            ang = math.radians(a0_deg + (a1_deg - a0_deg) * (i / steps))
            pts.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))
        return self.sd_polyline(pts, r=thickness * 0.5)

    def sd_bezier(
        self,
        p0: tuple[float, float],
        p1: tuple[float, float],
        p2: tuple[float, float],
        p3: tuple[float, float],
        thickness: float,
        steps: int = 24,
    ) -> np.ndarray:
        pts = []
        for i in range(steps + 1):
            t = i / steps
            u = 1.0 - t
            x = u**3 * p0[0] + 3 * u**2 * t * p1[0] + 3 * u * t**2 * p2[0] + t**3 * p3[0]
            y = u**3 * p0[1] + 3 * u**2 * t * p1[1] + 3 * u * t**2 * p2[1] + t**3 * p3[1]
            pts.append((x, y))
        return self.sd_polyline(pts, r=thickness * 0.5)

    def sd_star(self, cx: float, cy: float, r_outer: float, r_inner: float, n_pts: int = 4) -> np.ndarray:
        pts = []
        for i in range(n_pts * 2):
            ang = -math.pi * 0.5 + math.pi * i / n_pts
            r = r_outer if i % 2 == 0 else r_inner
            pts.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))
        return self.sd_polygon(pts)

    def sd_arrow_head(self, tip: tuple[float, float], angle_deg: float, length: float = 0.14, width: float = 0.14) -> np.ndarray:
        rad = math.radians(angle_deg)
        fx, fy = math.cos(rad), math.sin(rad)
        nx, ny = -fy, fx
        bx, by = tip[0] - fx * length, tip[1] - fy * length
        return self.sd_polygon([tip, (bx + nx * width * 0.5, by + ny * width * 0.5), (bx - nx * width * 0.5, by - ny * width * 0.5)])

    def to_pil(self, out_size: int = 64, add_halo: bool = True) -> Image.Image:
        rgb = np.clip(self.rgb, 0.0, 1.0)
        a = np.clip(self.alpha, 0.0, 1.0)

        if add_halo:
            halo_radius = max(3, int(round(self.size * 0.024)))
            a_u8 = (a * 255.0).astype(np.uint8)
            dilated = Image.fromarray(a_u8, mode="L").filter(ImageFilter.MaxFilter(halo_radius * 2 + 1))
            soft_halo = dilated.filter(ImageFilter.GaussianBlur(radius=max(1.0, self.size * 0.009)))
            halo_a = (np.asarray(soft_halo, dtype=np.float32) / 255.0) * 0.58

            halo_rgb = np.array([12.0 / 255.0, 15.0 / 255.0, 20.0 / 255.0], dtype=np.float32)
            out_a = a + halo_a * (1.0 - a)
            safe_a = np.maximum(out_a, 1e-6)
            rgb = (rgb * a[..., None] + halo_rgb * (halo_a * (1.0 - a))[..., None]) / safe_a[..., None]
            a = out_a

        rgba = np.empty((self.size, self.size, 4), dtype=np.uint8)
        rgba[..., :3] = np.round(np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)
        rgba[..., 3] = np.round(np.clip(a, 0.0, 1.0) * 255.0).astype(np.uint8)
        img = Image.fromarray(rgba, mode="RGBA")
        if img.size != (out_size, out_size):
            arr = rgba.astype(np.float32)
            af = arr[..., 3:4] / 255.0
            arr[..., :3] *= af
            pm_img = Image.fromarray(np.round(arr).astype(np.uint8), mode="RGBA")
            resized = pm_img.resize((out_size, out_size), Image.Resampling.LANCZOS)
            r_arr = np.asarray(resized, dtype=np.float32)
            raf = np.maximum(r_arr[..., 3:4] / 255.0, 1e-6)
            r_arr[..., :3] = np.where(r_arr[..., 3:4] > 0, np.clip(r_arr[..., :3] / raf, 0.0, 255.0), 0.0)
            img = Image.fromarray(np.round(r_arr).astype(np.uint8), mode="RGBA")
        return img


# ---------------------------------------------------------------------------
# Monochrome Helper Primitives
# ---------------------------------------------------------------------------


def _draw_iso_plane(c: Canvas, cy: float, rx: float = 0.34, ry: float = 0.13, thick: float = 0.045, top_fill=MONO_HI, side_fill=MONO_LOW) -> None:
    pts = [(0.50, cy - ry), (0.50 + rx, cy), (0.50, cy + ry), (0.50 - rx, cy)]
    d_top = c.sd_polygon(pts)
    d_bot = c.sd_polygon([(x, y + thick) for x, y in pts])
    d_side = np.minimum(
        c.sd_polygon([(0.50 - rx, cy), (0.50, cy + ry), (0.50, cy + ry + thick), (0.50 - rx, cy + thick)]),
        c.sd_polygon([(0.50 + rx, cy), (0.50, cy + ry), (0.50, cy + ry + thick), (0.50 + rx, cy + thick)]),
    )
    c.fill(np.minimum(d_side, d_bot), side_fill)
    c.fill(d_top, top_fill)


def _draw_mono_sphere(c: Canvas, cx: float, cy: float, r: float, bright: bool = True) -> None:
    d = c.sd_circle(cx, cy, r)
    if bright:
        c.fill(d, c.grad_diag(MONO_HI, MONO_LOW))
        hi = c.sd_ellipse(cx - r * 0.28, cy - r * 0.32, r * 0.26, r * 0.14, angle_deg=-35.0)
        c.fill(np.maximum(hi, d), MONO_HI, opacity=0.70)
    else:
        c.fill(d, c.grad_diag(MONO_LOW, MONO_DARK))
        c.stroke(d, 0.025, MONO_MID, opacity=0.75)


def _draw_sticker(c: Canvas, face_top=MONO_MID, face_bot=MONO_LOW) -> None:
    pts = [(0.19, 0.18), (0.64, 0.18), (0.81, 0.35), (0.81, 0.82), (0.19, 0.82)]
    c.fill(c.sd_polygon(pts) - 0.028, c.grad_diag(face_top, face_bot))
    fold = c.sd_polygon([(0.64, 0.16), (0.83, 0.35), (0.64, 0.35)]) - 0.015
    c.fill(fold, MONO_HI)


# ---------------------------------------------------------------------------
# 35 Curated Monochrome Core Feature Icons
# ---------------------------------------------------------------------------


def _icon_bp_logo(c: Canvas) -> None:
    # Sleek monochrome isometric painter block with one restrained cyan brand wave
    top_pts = [(0.50, 0.14), (0.83, 0.31), (0.50, 0.48), (0.17, 0.31)]
    left_pts = [(0.17, 0.31), (0.50, 0.48), (0.50, 0.85), (0.17, 0.68)]
    right_pts = [(0.83, 0.31), (0.50, 0.48), (0.50, 0.85), (0.83, 0.68)]
    c.fill(c.sd_polygon(left_pts), MONO_MID)
    c.fill(c.sd_polygon(right_pts), MONO_LOW)
    c.fill(c.sd_polygon(top_pts), MONO_HI)

    # Single crisp cyan brush wave across the faces (only color accent in the suite)
    ribbon = c.sd_bezier((0.20, 0.59), (0.37, 0.44), (0.60, 0.64), (0.81, 0.40), thickness=0.125)
    c.fill(ribbon, c.grad_h(BRAND_ACCENT, BRAND_ACCENT_DEEP, 0.20, 0.82))
    c.stroke(c.sd_polygon(top_pts), 0.022, MONO_HI, opacity=0.9)
    c.fill(c.sd_circle(0.50, 0.31, 0.065), MONO_DARK)
    c.fill(c.sd_circle(0.50, 0.31, 0.032), BRAND_ACCENT)


def _icon_bp_layer(c: Canvas) -> None:
    _draw_iso_plane(c, 0.61, rx=0.33, ry=0.135, thick=0.05, top_fill=MONO_MID, side_fill=MONO_LOW)
    _draw_iso_plane(c, 0.35, rx=0.33, ry=0.135, thick=0.05, top_fill=MONO_HI, side_fill=MONO_MID)


def _icon_bp_decal_mixer(c: Canvas) -> None:
    _draw_iso_plane(c, 0.68, rx=0.33, ry=0.12, thick=0.04, top_fill=MONO_MID, side_fill=MONO_LOW)
    _draw_iso_plane(c, 0.47, rx=0.33, ry=0.12, thick=0.04, top_fill=MONO_HI, side_fill=MONO_MID)
    c.fill(c.sd_round_box(0.50, 0.27, 0.145, 0.11, 0.03, angle_deg=-8.0), MONO_HI)
    c.stroke(c.sd_circle(0.50, 0.27, 0.055), 0.025, MONO_DARK)


def _icon_bp_expand_layers(c: Canvas) -> None:
    _draw_iso_plane(c, 0.72, rx=0.30, ry=0.105, thick=0.04, top_fill=MONO_MID, side_fill=MONO_LOW)
    _draw_iso_plane(c, 0.26, rx=0.30, ry=0.105, thick=0.04, top_fill=MONO_HI, side_fill=MONO_MID)
    c.fill(c.sd_segment(0.39, 0.50, 0.61, 0.50, 0.038), MONO_HI)
    c.fill(c.sd_segment(0.50, 0.40, 0.50, 0.60, 0.038), MONO_HI)


def _icon_bp_mix_layers(c: Canvas) -> None:
    b1 = c.sd_round_box(0.39, 0.45, 0.21, 0.21, 0.06)
    b2 = c.sd_round_box(0.61, 0.56, 0.21, 0.21, 0.06)
    c.fill(b1, MONO_LOW)
    c.stroke(b1, 0.045, MONO_MID)
    c.fill(b2, MONO_MID, opacity=0.82)
    c.stroke(b2, 0.048, MONO_HI)


def _icon_bp_auto_connect(c: Canvas) -> None:
    c.fill(c.sd_bezier((0.23, 0.72), (0.50, 0.72), (0.50, 0.28), (0.77, 0.28), 0.075), MONO_HI)
    for px, py in ((0.23, 0.72), (0.77, 0.28)):
        c.fill(c.sd_circle(px, py, 0.11), MONO_HI)
        c.fill(c.sd_circle(px, py, 0.05), MONO_DARK)


def _icon_bp_height_stack(c: Canvas) -> None:
    c.fill(c.sd_round_box(0.50, 0.72, 0.35, 0.095, 0.035), MONO_LOW)
    c.fill(c.sd_round_box(0.50, 0.51, 0.26, 0.095, 0.035), MONO_MID)
    c.fill(c.sd_round_box(0.50, 0.30, 0.17, 0.095, 0.035), MONO_HI)


def _icon_bp_smart_cache(c: Canvas) -> None:
    c.fill(c.sd_round_box(0.50, 0.50, 0.33, 0.33, 0.08), MONO_DARK)
    c.stroke(c.sd_round_box(0.50, 0.50, 0.33, 0.33, 0.08), 0.052, MONO_MID)
    bolt = c.sd_polygon([(0.55, 0.23), (0.35, 0.53), (0.50, 0.53), (0.45, 0.77), (0.67, 0.46), (0.52, 0.46)])
    c.fill(bolt, MONO_HI)


def _icon_bp_revert_cache(c: Canvas) -> None:
    r = 0.30
    end_deg = -150.0
    c.fill(c.sd_arc(0.51, 0.52, r, 45.0, end_deg, 0.09), c.grad_h(MONO_HI, MONO_MID))
    ex = 0.51 + r * math.cos(math.radians(end_deg))
    ey = 0.52 + r * math.sin(math.radians(end_deg))
    tx = ex + 0.08 * math.cos(math.radians(end_deg - 90.0))
    ty = ey + 0.08 * math.sin(math.radians(end_deg - 90.0))
    c.fill(c.sd_arrow_head((tx, ty), end_deg - 90.0, 0.19, 0.21), MONO_HI)


def _icon_bp_masks(c: Canvas) -> None:
    d = c.sd_round_box(0.50, 0.50, 0.34, 0.34, 0.07)
    c.fill(d, MONO_DARK)
    c.stroke(d, 0.055, MONO_MID)
    c.fill(c.sd_circle(0.50, 0.50, 0.175), MONO_HI)


def _icon_bp_mask_adjust(c: Canvas) -> None:
    for y, kx in ((0.29, 0.62), (0.50, 0.34), (0.71, 0.66)):
        c.fill(c.sd_segment(0.18, y, 0.82, y, 0.032), MONO_LOW)
        c.fill(c.sd_circle(kx, y, 0.085), MONO_HI)


def _icon_bp_mask_curvature(c: Canvas) -> None:
    c.fill(c.sd_bezier((0.18, 0.70), (0.35, 0.18), (0.65, 0.18), (0.82, 0.70), 0.11), MONO_LOW)
    c.fill(c.sd_bezier((0.20, 0.65), (0.35, 0.22), (0.65, 0.22), (0.80, 0.65), 0.045), MONO_HI)


def _icon_bp_mask_edges(c: Canvas) -> None:
    box = c.sd_round_box(0.50, 0.50, 0.31, 0.31, 0.04)
    c.fill(box, MONO_DARK)
    c.stroke(box, 0.068, MONO_HI)
    c.fill(c.sd_segment(0.20, 0.20, 0.80, 0.80, 0.032), MONO_MID)


def _icon_bp_mask_cavity(c: Canvas) -> None:
    pts = [(0.17, 0.26), (0.37, 0.26), (0.50, 0.65), (0.63, 0.26), (0.83, 0.26), (0.83, 0.78), (0.17, 0.78)]
    c.fill(c.sd_polygon(pts), MONO_LOW)
    c.fill(c.sd_circle(0.50, 0.63, 0.13), MONO_HI)


def _icon_bp_mask_streaks(c: Canvas) -> None:
    for sx, top_y, bot_y, col in ((0.27, 0.19, 0.74, MONO_HI), (0.43, 0.23, 0.83, MONO_MID), (0.59, 0.17, 0.66, MONO_HI), (0.74, 0.26, 0.78, MONO_MID)):
        c.fill(c.sd_segment(sx, top_y, sx, bot_y, 0.048), c.grad_v(col, MONO_LOW, top_y, bot_y))


def _icon_bp_mask_attribute(c: Canvas) -> None:
    c.stroke(c.sd_round_box(0.50, 0.50, 0.27, 0.27, 0.02), 0.032, MONO_LOW)
    c.fill(c.sd_circle(0.23, 0.23, 0.092), MONO_HI)
    c.fill(c.sd_circle(0.77, 0.77, 0.092), MONO_HI)
    c.fill(c.sd_circle(0.77, 0.23, 0.088), MONO_MID)
    c.fill(c.sd_circle(0.77, 0.23, 0.040), MONO_DARK)
    c.fill(c.sd_circle(0.23, 0.77, 0.088), MONO_MID)
    c.fill(c.sd_circle(0.23, 0.77, 0.040), MONO_DARK)


def _icon_bp_paint_mask(c: Canvas) -> None:
    c.fill(c.sd_bezier((0.18, 0.74), (0.35, 0.56), (0.56, 0.80), (0.79, 0.66), 0.105), MONO_MID)
    c.fill(c.sd_segment(0.38, 0.60, 0.76, 0.22, 0.062), MONO_HI)
    c.fill(c.sd_ellipse(0.32, 0.66, 0.105, 0.06, angle_deg=-45.0), MONO_HI)


def _icon_bp_paint_multiply(c: Canvas) -> None:
    c.fill(c.sd_round_box(0.50, 0.50, 0.35, 0.35, 0.08), MONO_DARK)
    c.stroke(c.sd_round_box(0.50, 0.50, 0.35, 0.35, 0.08), 0.045, MONO_MID)
    c.fill(c.sd_segment(0.31, 0.31, 0.69, 0.69, 0.062), MONO_HI)
    c.fill(c.sd_segment(0.69, 0.31, 0.31, 0.69, 0.062), MONO_HI)


def _icon_bp_paint_difference(c: Canvas) -> None:
    c.fill(c.sd_round_box(0.50, 0.50, 0.35, 0.35, 0.08), MONO_DARK)
    c.stroke(c.sd_round_box(0.50, 0.50, 0.35, 0.35, 0.08), 0.045, MONO_MID)
    c.fill(c.sd_segment(0.28, 0.50, 0.72, 0.50, 0.068), MONO_HI)


def _icon_bp_paint_edit(c: Canvas) -> None:
    c.fill(c.sd_bezier((0.25, 0.72), (0.44, 0.55), (0.60, 0.79), (0.80, 0.62), 0.085), MONO_MID)
    c.fill(c.sd_segment(0.33, 0.65, 0.75, 0.23, 0.072), MONO_HI)
    c.fill(c.sd_polygon([(0.20, 0.78), (0.28, 0.58), (0.40, 0.70)]), MONO_HI)


def _icon_bp_decal(c: Canvas) -> None:
    _draw_sticker(c, MONO_MID, MONO_LOW)
    c.stroke(c.sd_circle(0.47, 0.54, 0.145), 0.048, MONO_HI)


def _icon_bp_decal_worn(c: Canvas) -> None:
    _draw_sticker(c, MONO_MID, MONO_LOW)
    c.subtract_sdf(c.sd_segment(0.24, 0.63, 0.52, 0.35, 0.036))
    c.fill(c.sd_segment(0.31, 0.73, 0.64, 0.41, 0.038), MONO_HI)


def _icon_bp_decal_normal(c: Canvas) -> None:
    _draw_sticker(c, MONO_LOW, MONO_DARK)
    _draw_mono_sphere(c, 0.47, 0.54, 0.18, bright=True)


def _icon_bp_decal_pbr(c: Canvas) -> None:
    _draw_sticker(c, MONO_LOW, MONO_DARK)
    c.fill(c.sd_round_box(0.47, 0.36, 0.185, 0.052, 0.02), MONO_HI)
    c.fill(c.sd_round_box(0.47, 0.53, 0.185, 0.052, 0.02), MONO_MID)
    c.fill(c.sd_round_box(0.47, 0.70, 0.185, 0.052, 0.02), MONO_HI)


def _icon_bp_preview_eevee(c: Canvas) -> None:
    _draw_mono_sphere(c, 0.50, 0.50, 0.33, bright=False)
    bolt = c.sd_polygon([(0.54, 0.24), (0.37, 0.53), (0.50, 0.53), (0.45, 0.76), (0.64, 0.46), (0.51, 0.46)])
    c.fill(bolt, MONO_HI)


def _icon_bp_preview_dlss(c: Canvas) -> None:
    _draw_mono_sphere(c, 0.46, 0.54, 0.30, bright=False)
    c.fill(c.sd_star(0.75, 0.25, 0.165, 0.052, 4), MONO_HI)


def _icon_bp_baker(c: Canvas) -> None:
    c.stroke(c.sd_circle(0.50, 0.50, 0.34), 0.068, MONO_MID)
    c.fill(c.sd_circle(0.50, 0.56, 0.18), MONO_LOW)
    c.fill(c.sd_segment(0.50, 0.16, 0.50, 0.36, 0.048), MONO_HI)
    c.fill(c.sd_arrow_head((0.50, 0.47), 90.0, 0.16, 0.20), MONO_HI)


def _icon_bp_bake_toggle(c: Canvas) -> None:
    # Clean non-overlapping pair: left procedural node ring <-> right solid baked block + top swap chevron
    c.fill(c.sd_circle(0.30, 0.57, 0.155), MONO_DARK)
    c.stroke(c.sd_circle(0.30, 0.57, 0.155), 0.048, MONO_MID)
    c.fill(c.sd_circle(0.30, 0.57, 0.052), MONO_HI)
    c.fill(c.sd_round_box(0.70, 0.57, 0.155, 0.155, 0.04), MONO_HI)
    c.fill(c.sd_segment(0.34, 0.26, 0.64, 0.26, 0.036), MONO_HI)
    c.fill(c.sd_arrow_head((0.74, 0.26), 0.0, 0.13, 0.14), MONO_HI)
    c.fill(c.sd_arrow_head((0.26, 0.26), 180.0, 0.13, 0.14), MONO_MID)


def _icon_bp_repair_bevel(c: Canvas) -> None:
    c.fill(c.sd_bezier((0.20, 0.76), (0.20, 0.30), (0.30, 0.20), (0.78, 0.20), 0.095), MONO_HI)
    c.fill(c.sd_segment(0.47, 0.47, 0.77, 0.77, 0.055), MONO_MID)
    c.fill(c.sd_circle(0.36, 0.36, 0.065), MONO_HI)


def _icon_bp_library(c: Canvas) -> None:
    for r in range(3):
        for col_i in range(3):
            cx = 0.26 + col_i * 0.24
            cy = 0.26 + r * 0.24
            fill = MONO_HI if (r == 1 and col_i == 1) else (MONO_MID if (r + col_i) % 2 == 0 else MONO_LOW)
            c.fill(c.sd_round_box(cx, cy, 0.088, 0.088, 0.025), fill)


def _icon_bp_saved_materials(c: Canvas) -> None:
    _draw_mono_sphere(c, 0.50, 0.42, 0.24, bright=True)
    c.fill(c.sd_round_box(0.50, 0.76, 0.33, 0.072, 0.03), MONO_MID)


def _icon_bp_save_material(c: Canvas) -> None:
    _draw_mono_sphere(c, 0.42, 0.42, 0.22, bright=False)
    c.fill(c.sd_segment(0.72, 0.34, 0.72, 0.65, 0.05), MONO_HI)
    c.fill(c.sd_arrow_head((0.72, 0.79), 90.0, 0.17, 0.21), MONO_HI)


def _icon_bp_apply_material(c: Canvas) -> None:
    _draw_mono_sphere(c, 0.50, 0.50, 0.31, bright=False)
    c.fill(c.sd_polyline([(0.34, 0.52), (0.46, 0.64), (0.68, 0.38)], r=0.052), MONO_HI)


def _icon_bp_append_material(c: Canvas) -> None:
    c.fill(c.sd_round_box(0.37, 0.60, 0.20, 0.20, 0.05), MONO_LOW)
    _draw_mono_sphere(c, 0.64, 0.37, 0.18, bright=True)
    c.fill(c.sd_segment(0.28, 0.30, 0.48, 0.30, 0.042), MONO_HI)
    c.fill(c.sd_segment(0.38, 0.20, 0.38, 0.40, 0.042), MONO_HI)


def _icon_bp_utilities(c: Canvas) -> None:
    c.fill(c.sd_segment(0.28, 0.72, 0.64, 0.36, 0.062), MONO_MID)
    head = np.maximum(c.sd_circle(0.68, 0.32, 0.155), -c.sd_round_box(0.75, 0.25, 0.088, 0.068, 0.02, angle_deg=-45.0))
    c.fill(head, MONO_HI)
    c.fill(c.sd_circle(0.28, 0.72, 0.045), MONO_HI)


# Registry of ALL 35 Curated Monochrome Core Icons: name -> (size, draw_fn)
ICON_SPECS: dict[str, tuple[int, Callable[[Canvas], None]]] = {
    "bp_logo": (128, _icon_bp_logo),
    "bp_layer": (64, _icon_bp_layer),
    "bp_decal_mixer": (64, _icon_bp_decal_mixer),
    "bp_expand_layers": (64, _icon_bp_expand_layers),
    "bp_mix_layers": (64, _icon_bp_mix_layers),
    "bp_auto_connect": (64, _icon_bp_auto_connect),
    "bp_height_stack": (64, _icon_bp_height_stack),
    "bp_smart_cache": (64, _icon_bp_smart_cache),
    "bp_revert_cache": (64, _icon_bp_revert_cache),
    "bp_masks": (64, _icon_bp_masks),
    "bp_mask_adjust": (64, _icon_bp_mask_adjust),
    "bp_mask_curvature": (64, _icon_bp_mask_curvature),
    "bp_mask_edges": (64, _icon_bp_mask_edges),
    "bp_mask_cavity": (64, _icon_bp_mask_cavity),
    "bp_mask_streaks": (64, _icon_bp_mask_streaks),
    "bp_mask_attribute": (64, _icon_bp_mask_attribute),
    "bp_paint_mask": (64, _icon_bp_paint_mask),
    "bp_paint_multiply": (64, _icon_bp_paint_multiply),
    "bp_paint_difference": (64, _icon_bp_paint_difference),
    "bp_paint_edit": (64, _icon_bp_paint_edit),
    "bp_decal": (64, _icon_bp_decal),
    "bp_decal_worn": (64, _icon_bp_decal_worn),
    "bp_decal_normal": (64, _icon_bp_decal_normal),
    "bp_decal_pbr": (64, _icon_bp_decal_pbr),
    "bp_preview_eevee": (64, _icon_bp_preview_eevee),
    "bp_preview_dlss": (64, _icon_bp_preview_dlss),
    "bp_baker": (64, _icon_bp_baker),
    "bp_bake_toggle": (64, _icon_bp_bake_toggle),
    "bp_repair_bevel": (64, _icon_bp_repair_bevel),
    "bp_library": (64, _icon_bp_library),
    "bp_saved_materials": (64, _icon_bp_saved_materials),
    "bp_save_material": (64, _icon_bp_save_material),
    "bp_apply_material": (64, _icon_bp_apply_material),
    "bp_append_material": (64, _icon_bp_append_material),
    "bp_utilities": (64, _icon_bp_utilities),
}


def render_contact_sheet(rendered: list[tuple[str, Image.Image]], preview_path: Path) -> None:
    """Create a labeled contact sheet showing each icon at 64px and 20px on Dark, Active-Blue, and Light UI chips."""
    cols = 7
    rows = math.ceil(len(rendered) / cols)
    cell_w, cell_h = 216, 128
    pad = 16
    sheet = Image.new("RGBA", (cols * cell_w + pad * 2, rows * cell_h + pad * 2 + 44), (24, 26, 32, 255))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    draw.text(
        (pad, 14),
        f"3D Blend Painter Monochrome Core Icons ({len(rendered)}) - 64px Dark / 20px Dark, Blue & Light",
        fill=(235, 240, 248, 255),
        font=font,
    )

    for idx, (name, img) in enumerate(rendered):
        r, c_i = divmod(idx, cols)
        x0 = pad + c_i * cell_w
        y0 = 44 + pad + r * cell_h
        draw.rounded_rectangle([x0 + 3, y0 + 3, x0 + cell_w - 6, y0 + cell_h - 6], radius=8, fill=(42, 44, 50, 255), outline=(66, 70, 82, 255))

        # 64px Dark Chip (#303030)
        draw.rounded_rectangle([x0 + 10, y0 + 12, x0 + 78, y0 + 80], radius=6, fill=(48, 48, 48, 255))
        icon_64 = img.resize((64, 64), Image.Resampling.LANCZOS) if img.size != (64, 64) else img
        sheet.paste(icon_64, (x0 + 12, y0 + 14), icon_64)

        # 20px Dark (#545454), Active Blue (#4772B3), Light (#DCDCDC)
        icon_20 = img.resize((20, 20), Image.Resampling.LANCZOS)
        for dx, bg in ((88, (84, 84, 84, 255)), (124, (71, 114, 179, 255)), (160, (220, 220, 220, 255))):
            draw.rounded_rectangle([x0 + dx, y0 + 14, x0 + dx + 30, y0 + 44], radius=5, fill=bg)
            sheet.paste(icon_20, (x0 + dx + 5, y0 + 19), icon_20)

        label = name[3:] if len(name) > 22 else name
        draw.text((x0 + 10, y0 + 92), label, fill=(215, 225, 240, 255), font=font)

    preview_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(preview_path, "PNG")


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate 35 curated monochrome 3D Blend Painter icons")
    parser.add_argument("--preview", type=str, default="", help="Optional contact sheet PNG output path")
    args = parser.parse_args()

    ICONS_DIR.mkdir(parents=True, exist_ok=True)

    # Remove all legacy and retired PNGs not present in ICON_SPECS
    removed = 0
    for old_fp in sorted(ICONS_DIR.glob("*.png")):
        if old_fp.stem not in ICON_SPECS:
            old_fp.unlink()
            removed += 1

    rendered: list[tuple[str, Image.Image]] = []
    for name, (out_size, draw_fn) in ICON_SPECS.items():
        canvas = Canvas(size=out_size * 4)
        draw_fn(canvas)
        img = canvas.to_pil(out_size=out_size, add_halo=True)
        out_fp = ICONS_DIR / f"{name}.png"
        img.save(out_fp, "PNG", optimize=True)
        rendered.append((name, img))

    if args.preview:
        render_contact_sheet(rendered, Path(args.preview))
        print(f"Contact sheet written: {args.preview}")

    print(f"Generated {len(rendered)} monochrome icons in {ICONS_DIR} (removed {removed} unused PNGs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
