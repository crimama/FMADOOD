"""Draw the two-column ScopeAD overview from the archived 2-shot walnut example.

Run with --sync-paper to update the figure included in main_ko.tex. All score
maps and support histograms are saved observations; no inference is performed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import Circle, FancyArrowPatch, Polygon, Rectangle
from matplotlib.transforms import Affine2D

PAPER = Path(__file__).resolve().parents[1]
FIGURES = PAPER / "figures"
SOURCE = FIGURES / "source"
CACHE = SOURCE / "overview_v3"
OUT = SOURCE / "overview_submission" / "fig_scopead_overview_submission"
SAMPLE = "walnuts_s02_006_shift_2"
SCALES = (448, 672, 896, 1120)
LAYERS = (5, 11, 23)
LAYER_WEIGHTS = {5: 0.125, 11: 0.5, 23: 0.5}
RANK_WEIGHTS = np.array([1 / 16, 7 / 48, 13 / 48, 25 / 48])

# Crisp IEEE 2-column full width (7.97 in x 4.04 in), origin at upper left
WIDTH, HEIGHT = 574.0, 291.0
ZMAX = 2.0
FONT = "Times New Roman"

# User fonts may be visible to fontconfig before Matplotlib refreshes its cache.
if shutil.which("fc-list"):
    paths = subprocess.check_output(["fc-list", "-f", "%{file}\n", FONT], text=True)
    for path in paths.splitlines():
        if path.strip():
            font_manager.fontManager.addfont(path.strip())
font_manager.findfont(FONT, fallback_to_default=False)

BLACK = "#111111"
CHARCOAL = "#333333"
MUTED = "#555555"
HAIRLINE = "#C8C8C8"
OFFLINE_BG = "#F6FAFA"
OFFLINE_EC = "#6EA69E"

BLUE = "#1D5B9B"
BLUE_LIGHT = "#D9E8F6"
TEAL = "#137A6E"
TEAL_LIGHT = "#DCF2EE"
ORANGE = "#D6491F"
ORANGE_LIGHT = "#FDEBE4"
RED = "#C62828"
PLUM = "#6A4C93"
PLUM_LIGHT = "#EFEAF7"

plt.rcParams.update({
    "font.family": FONT,
    "mathtext.fontset": "custom",
    "mathtext.rm": FONT,
    "mathtext.it": f"{FONT}:italic",
    "mathtext.bf": f"{FONT}:bold",
    "mathtext.bfit": f"{FONT}:italic:bold",
    "mathtext.cal": FONT,
    "mathtext.sf": FONT,
    "mathtext.tt": FONT,
    "font.size": 8.5,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "image.composite_image": False,
})


class Canvas:
    def __init__(self):
        self.fig = plt.figure(figsize=(WIDTH / 72.0, HEIGHT / 72.0), facecolor="white")
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set(xlim=(0, WIDTH), ylim=(HEIGHT, 0), aspect="equal")
        self.ax.axis("off")
        self.labels = []

    def box(self, x, y, w, h, fc="white", ec=BLACK, lw=0.95, ls="-", z=3, alpha=1.0):
        p = Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z, alpha=alpha)
        self.ax.add_patch(p)
        return p

    def poly(self, pts, fc="white", ec=BLACK, lw=0.95, ls="-", z=3, alpha=1.0):
        p = Polygon(pts, closed=True, facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z, alpha=alpha)
        self.ax.add_patch(p)
        return p

    def text(self, x, y, s, size=8.0, color=BLACK, bold=False, italic=False, ha="center", va="center", z=12, bbox=None):
        artist = self.ax.text(
            x, y, s, fontsize=size, color=color, ha=ha, va=va,
            fontfamily=FONT,
            weight="bold" if bold else "normal",
            style="italic" if italic else "normal",
            linespacing=1.10, zorder=z, bbox=bbox
        )
        self.labels.append(artist)
        return artist

    def line(self, pts, color=CHARCOAL, lw=0.95, ls="-", z=4):
        xs, ys = zip(*pts)
        self.ax.plot(xs, ys, color=color, lw=lw, ls=ls, zorder=z, solid_capstyle="round", solid_joinstyle="round")

    def arrow(self, p0, p1, color=BLACK, lw=1.3, rad=0.0, head=8.0, z=7):
        arr = FancyArrowPatch(
            p0, p1,
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle=f"-|>,head_length={head*0.55},head_width={head*0.34}",
            color=color, linewidth=lw, shrinkA=0, shrinkB=0, zorder=z
        )
        self.ax.add_patch(arr)
        return arr

    def ortho_arrow(self, pts, color=BLACK, lw=1.3, head=4.4, z=7):
        p_prev = np.asarray(pts[-2], dtype=float)
        p_tip = np.asarray(pts[-1], dtype=float)
        vec = p_tip - p_prev
        d = vec / max(np.linalg.norm(vec), 1e-6)
        side = np.array([-d[1], d[0]]) * head * 0.48
        base = p_tip - head * d
        self.line([*pts[:-1], tuple(base + 0.4 * d)], color=color, lw=lw, z=z)
        self.ax.add_patch(Polygon([p_tip, base + side, base - side], fc=color, ec="none", zorder=z + 0.5))

    def dot(self, x, y, r, fc, ec=BLACK, lw=0.7, z=7, alpha=1.0):
        self.ax.add_patch(Circle((x, y), r, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z, alpha=alpha))

    def ring(self, x, y, r, ec=BLACK, lw=0.95, ls="--", fc="none", z=4, alpha=1.0):
        self.ax.add_patch(Circle((x, y), r, facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z, alpha=alpha))

    def snowflake(self, cx, cy, r=3.8, color=BLUE, z=10):
        for deg in (0, 60, 120):
            rad = np.deg2rad(deg)
            dx, dy = r * np.cos(rad), r * np.sin(rad)
            self.line([(cx - dx, cy - dy), (cx + dx, cy + dy)], color=color, lw=0.95, z=z)
            for sign in (-1, 1):
                tx, ty = cx + sign * 0.62 * dx, cy + sign * 0.62 * dy
                for bdeg in (deg + 42, deg - 42):
                    brad = np.deg2rad(bdeg)
                    bx, by = sign * 0.34 * r * np.cos(brad), sign * 0.34 * r * np.sin(brad)
                    self.line([(tx, ty), (tx + bx, ty + by)], color=color, lw=0.7, z=z)
        self.dot(cx, cy, r * 0.22, "white", color, 0.6, z=z + 0.5)

    def image(self, x, y, w, h, array, *, score=False, angle=0.0, ec=BLACK, lw=0.85, ls="-", z=4):
        tr = Affine2D().rotate_deg_around(x + w / 2, y + h / 2, angle) + self.ax.transData
        opts = dict(cmap="inferno", vmin=0, vmax=ZMAX) if score else {}
        im = self.ax.imshow(
            array, origin="upper", extent=(x, x + w, y + h, y),
            interpolation="none" if angle else "bilinear",
            transform=tr, zorder=z, **opts
        )
        rect = Rectangle((x, y), w, h, fill=False, ec=ec, lw=lw, ls=ls, transform=tr, zorder=z + 0.3)
        if angle:
            im.set_clip_path(rect.get_path(), rect.get_transform())
        self.ax.add_patch(rect)
        return rect

    def validate_text_bounds(self):
        self.fig.canvas.draw()
        renderer = self.fig.canvas.get_renderer()
        bounds = self.fig.bbox
        outside = []
        for artist in self.labels:
            box = artist.get_window_extent(renderer)
            if (box.x0 < bounds.x0 or box.y0 < bounds.y0 or
                    box.x1 > bounds.x1 or box.y1 > bounds.y1):
                outside.append(artist.get_text())
        if outside:
            raise RuntimeError(f"Labels outside the exported page: {outside}")


def draw_histograms(c: Canvas, stats, x0, baseline, width, height, *, aligned):
    span = 1.85 if aligned else 0.56
    layers_cfg = ((5, ORANGE, ORANGE_LIGHT), (11, PLUM, PLUM_LIGHT), (23, TEAL, TEAL_LIGHT))
    q_last = x0
    for layer, col, fill in layers_cfg:
        h = stats["lso_histograms"][f"L{layer}_r672"]
        div = h["q95"] if aligned else 1.0
        edges = np.asarray(h["edges"], dtype=float)
        xs = x0 + width * edges / (span * div)
        mid = 0.5 * (xs[1:] + xs[:-1])
        mask = mid <= x0 + width + 0.5
        mid = mid[mask]
        dens = np.asarray(h["density"], dtype=float)[mask]
        ys = baseline - height * (dens / max(dens.max(), 1e-9))
        c.ax.fill_between(mid, baseline, ys, facecolor=fill, alpha=0.55, zorder=3)
        c.line(list(zip(mid, ys)), color=col, lw=1.1, z=5)
        q = x0 + width * (h["q95"] / (span * div))
        q_last = q
        if not aligned:
            c.line([(q, baseline - height - 1), (q, baseline)], color=col, lw=0.95, ls="--", z=6)
    if aligned:
        c.line([(q_last, baseline - height - 1), (q_last, baseline)], color=BLACK, lw=1.3, ls="--", z=7)
    c.line([(x0 - 1, baseline), (x0 + width + 1, baseline)], color=BLACK, lw=0.9, z=6)


def draw_diagram(c: Canvas, data, stats) -> float:
    rgb = data["rgb"]
    patch_norm = rgb[160:250, 180:270]
    patch_def = rgb[375:475, 92:192]

    # Whole-figure outer outline + integrated legend divider
    c.box(3, 3, WIDTH - 6, HEIGHT - 6, fc="none", ec=BLACK, lw=1.1, z=15)
    c.line([(3, 264), (WIDTH - 3, 264)], color=BLACK, lw=0.95, z=15)

    # Top phase headers (Horizontal Axis: Phase 1 vs. Phase 2)
    c.line([(10, 21.5), (294, 21.5)], color=TEAL, lw=1.6, z=3)
    c.text(152, 13.0, "Phase 1.  Independent Memory Banks, 1-NN & SFE Penalty", size=9.2, color=TEAL, bold=True)

    c.line([(302, 21.5), (564, 21.5)], color=BLUE, lw=1.6, z=3)
    c.text(433, 13.0, "Phase 2.  Q95 Scaling & Multi-Scale Integration", size=9.2, color=BLUE, bold=True)

    # Single vertical dashed divider between Phase 1 and Phase 2
    c.line([(298, 25), (298, 259)], color=HAIRLINE, lw=0.85, ls="--", z=2.5)

    # Support Time (Offline, Once per Class) dashed teal enclosure
    c.box(10, 26, 385, 102, fc=OFFLINE_BG, ec=OFFLINE_EC, lw=0.85, ls="--", z=1.5)
    c.text(14, 34.5, "Support Time (Offline)\nOnce per Class", size=6.7, color=TEAL, bold=True, italic=True, ha="left")

    # Top-Left (Support Time): (a) Support + Pose Gate -> Frozen DINOv2
    c.image(14, 49, 23, 18.5, data["support_0"], angle=0, ec=BLACK, lw=0.85, z=4)
    c.image(27, 55, 23, 18.5, data["support_0"], angle=36, ec=BLACK, lw=0.85, z=5)
    c.image(41, 49, 23, 18.5, data["support_1"], angle=0, ec="#888888", lw=0.75, ls="--", z=4)
    c.line([(42, 66.5), (63, 50)], color=RED, lw=1.45, z=7)
    c.text(13, 91.5, "(a) Support + Pose Gate", size=7.1, color=BLACK, bold=True, ha="left")
    c.text(13, 101.5, "Keep valid views; prune rest", size=6.0, color=MUTED, italic=True, ha="left")

    c.arrow((66, 63), (75, 63), color=TEAL, lw=1.25)

    c.poly([(76, 43), (111, 50), (111, 80), (76, 87)], fc=BLUE_LIGHT, ec=BLACK, lw=1.0, z=4)
    c.snowflake(93.5, 55, r=3.6, color=BLUE, z=6)
    c.text(93.5, 66.5, "DINOv2", size=7.3, bold=True, z=6)
    c.text(93.5, 76, "4 Scales", size=6.4, color=BLUE, bold=True, z=6)

    c.arrow((112, 65), (130, 65), color=TEAL, lw=1.5, head=8.2)

    # Dotted shared-weight connector
    c.line([(93.5, 87), (93.5, 125)], color=BLUE, lw=0.9, ls=":", z=3)
    c.line([(93.5, 142), (93.5, 151)], color=BLUE, lw=0.9, ls=":", z=3)
    c.text(97.5, 109, "shared", size=6.1, color=BLUE, italic=True, ha="left")

    # Bottom-Left (Query Time): Query Image -> Shared DINOv2 -> 12 Memory Banks
    c.text(13, 136, "Query Time (Online, Per Query)", size=7.1, color=BLUE, bold=True, italic=True, ha="left")
    qx, qy, qw, qh = 13, 149, 53, 46
    c.image(qx, qy, qw, qh, rgb, ec=BLACK, lw=1.0, z=4)
    for k in range(1, 4):
        c.line([(qx + k * qw / 4, qy), (qx + k * qw / 4, qy + qh)], color="white", lw=0.55, z=5)
        c.line([(qx, qy + k * qh / 4), (qx + qw, qy + k * qh / 4)], color="white", lw=0.55, z=5)
    c.box(qx + 15.8, qy + 14.2, 9.5, 9.5, fc="none", ec="#4EA1F3", lw=1.45, z=6)
    c.box(qx + 6.6, qy + 31.6, 10.6, 10.6, fc="none", ec=RED, lw=1.45, z=6)
    c.text(39.5, 206, "Query Image", size=7.8, bold=True)
    c.text(39.5, 216.5, "Patch tokens", size=6.4, color=MUTED, italic=True)

    c.arrow((68, 172), (75, 172), color=BLACK, lw=1.25)
    c.poly([(76, 151), (111, 158), (111, 188), (76, 195)], fc=BLUE_LIGHT, ec=BLACK, lw=1.0, z=4)
    c.snowflake(93.5, 163, r=3.6, color=BLUE, z=6)
    c.text(93.5, 174.5, "Shared", size=7.1, bold=True, z=6)
    c.text(93.5, 184, "DINOv2", size=7.1, color=BLUE, bold=True, z=6)

    c.ortho_arrow([(112, 172), (121, 172), (121, 103), (130, 103)], color=BLACK, lw=1.4)
    c.text(121, 141, "Pose\nfilter", size=5.9, color=CHARCOAL, italic=True,
           bbox=dict(fc="white", ec="none", pad=0.6))

    # Center Hero Hub: 12 Independent Memory Banks
    c.box(131, 30, 158, 94, fc="white", ec=TEAL, lw=1.35, z=3)
    c.text(210, 39.0, "12 Independent Memory Banks", size=8.4, color=BLACK, bold=True)
    c.text(210, 48.0, "3 Layers × 4 Scales · Prototypes + Frequency", size=6.4, color=MUTED, italic=True)

    layers_meta = [("L5", ORANGE, ORANGE_LIGHT), ("L11", PLUM, PLUM_LIGHT), ("L23", TEAL, TEAL_LIGHT)]
    bx0, by0 = 156, 63
    cw, ch = 29.0, 14.8
    gx_gap, gy_gap = 3.5, 4.0

    for j, sc in enumerate(SCALES):
        c.text(bx0 + j * (cw + gx_gap) + cw / 2, by0 - 5.2, str(sc), size=6.8, color=CHARCOAL, bold=True)

    focus_rect = None
    for i, (lname, ec, fc) in enumerate(layers_meta):
        ry = by0 + i * (ch + gy_gap)
        c.text(bx0 - 4.0, ry + ch / 2, lname, size=7.1, color=ec, bold=True, ha="right")
        for j in range(4):
            rx = bx0 + j * (cw + gx_gap)
            is_focus = (i == 2 and j == 1)
            c.box(rx, ry, cw, ch, fc=fc, ec=BLACK if is_focus else ec, lw=1.45 if is_focus else 0.85, z=5 if is_focus else 4)
            if is_focus:
                focus_rect = (rx, ry, cw, ch)
            radii = np.roll([3.0, 1.4, 2.2, 1.6], (i + 2 * j) % 4)
            offsets = [(-8.6, 0.6), (-2.3, -2.5), (3.7, 1.7), (8.9, -1.6)]
            for (dx, dy), rr in zip(offsets, radii):
                c.dot(rx + cw / 2 + dx, ry + ch / 2 + dy, rr, ec, "none", 0, z=6)

    # Pure Magnified Inset: (b) Inside Each Bank (no pipeline arrows attached)
    fx, fy, fw, fh = focus_rect
    c.poly([(fx, fy + fh), (fx + fw, fy + fh), (289, 144), (131, 144)], fc="#F4F9F8", ec="none", lw=0, z=2, alpha=0.8)
    c.line([(fx, fy + fh), (131, 144)], color=TEAL, lw=0.9, ls="--", z=5)
    c.line([(fx + fw, fy + fh), (289, 144)], color=TEAL, lw=0.9, ls="--", z=5)

    c.box(131, 144, 158, 114, fc="white", ec="#7A9A96", lw=0.9, ls="--", z=3)
    c.text(210, 153.5, "(b) Inside Each Bank: 1-NN → + SFE Penalty", size=7.6, color=BLACK, bold=True)

    c.line([(215, 162), (215, 241)], color="#E0E6EA", lw=0.8, ls=":", z=3)
    c.text(174, 163, "1. Raw 1-NN", size=6.2, color=BLUE, bold=True)
    c.text(253, 163, "2. + SFE Penalty", size=6.2, color=ORANGE, bold=True)

    c.image(136, 173, 19, 19, patch_norm, ec=BLUE, lw=1.15, z=5)
    c.ax.plot(162.5, 182.5, marker="^", color=BLUE, mec=BLACK, mew=0.8, ms=7.2, zorder=8)
    c.arrow((168, 182.5), (199.5, 182.5), color=BLUE, lw=1.6, z=7)
    c.text(183.5, 175, "1-NN", size=6.5, color=BLUE, bold=True)
    c.ring(215, 182.5, 13.0, ec=BLUE, lw=0.9, ls="--", fc="#EBF4FC", z=3.5, alpha=0.55)
    for dx, dy, rr in [(0, 0, 3.6), (-6.0, -3.8, 2.2), (6.0, -4.8, 2.1), (-5.0, 5.5, 2.0), (5.5, 4.4, 2.3), (0, -6.8, 1.8)]:
        c.dot(215 + dx, 182.5 + dy, rr, "#4EA1F3", BLACK, 0.65, z=6)
    c.text(259, 182.5, "Dense\n→ No pen.", size=6.7, color=BLUE, bold=True)

    c.image(136, 213, 19, 19, patch_def, ec=RED, lw=1.15, z=5)
    c.ax.plot(162.5, 222.5, marker="^", color=RED, mec=BLACK, mew=0.8, ms=7.2, zorder=8)
    c.arrow((168, 222.5), (199.5, 222.5), color=BLUE, lw=1.6, z=7)
    c.text(183.5, 215, "Same 1-NN", size=6.3, color=BLUE, italic=True)
    c.ring(215, 222.5, 11.2, ec=ORANGE, lw=0.9, ls="--", fc="#FFF5F0", z=3.5, alpha=0.6)
    c.dot(215, 222.5, 2.5, "#888888", BLACK, 0.75, z=6)
    c.arrow((219.5, 222.5), (281, 222.5), color=ORANGE, lw=2.1, z=7)
    c.text(251, 213.5, "+ Rarity Pen.", size=6.8, color=ORANGE, bold=True)
    c.text(251, 232, "Rare → High", size=6.4, color=RED, italic=True)

    c.text(210, 250, "Executed independently per (layer, scale) bank", size=6.2, color=MUTED, italic=True)

    # Phase 1 -> Phase 2 handoffs directly from 12 Independent Memory Banks
    c.arrow((290, 67), (314, 67), color=TEAL, lw=1.45, head=8.0)
    c.text(302, 55, "Normal\nSFE", size=5.9, color=TEAL, bold=True,
           bbox=dict(fc=OFFLINE_BG, ec="none", pad=0.6))

    c.ortho_arrow([(290, 106), (303, 106), (303, 182), (314, 182)], color=BLACK, lw=1.45)
    c.text(303, 144, "12 SFE\nmaps", size=6.0, color=BLACK, bold=True,
           bbox=dict(fc="white", ec="none", pad=0.6))

    # Normal Q95 Reference (inside Support Time enclosure)
    c.text(353, 36, "Normal Q95 Ref.", size=7.6, color=BLACK, bold=True)
    for lx, col, lbl in [(318, ORANGE, "L5"), (341, PLUM, "L11"), (366, TEAL, "L23")]:
        c.line([(lx, 46), (lx + 5.5, 46)], color=col, lw=1.5, z=6)
        c.text(lx + 7.5, 46, lbl, size=6.4, color=BLACK, ha="left")
    draw_histograms(c, stats, 315, 93, 76, 38, aligned=False)
    c.text(353, 102, "Mismatched scales", size=6.2, color=MUTED, italic=True)

    c.arrow((353, 109), (353, 134), color=TEAL, lw=1.55, head=8.2)
    c.text(359, 121, "÷ Q95", size=7.3, color=TEAL, bold=True, ha="left")

    # (c) 3. Q95 Scaling (Query Time)
    c.text(353, 143, "(c) 3. Q95 Scaling", size=7.8, color=BLACK, bold=True)
    draw_histograms(c, stats, 315, 223, 76, 60, aligned=True)
    c.text(353, 234, "Aligned (Q95 = 1)", size=7.2, color=BLACK, bold=True)
    c.text(353, 245, "12 calibrated maps", size=6.3, color=MUTED, italic=True)

    c.ortho_arrow([(393, 180), (402, 180), (402, 92), (410, 92)], color=BLACK, lw=1.4)

    # Top-Right: (d) Layer Fusion (12 -> 4)
    c.text(487, 34, "(d) Layer Fusion (12 → 4)", size=8.2, color=BLACK, bold=True)
    layer_info = [("L5", ORANGE, 69, 0.9), ("L11", PLUM, 92, 1.5), ("L23", TEAL, 115, 1.5)]
    for lbl, col, ly, lw_l in layer_info:
        c.box(411, ly - 7.0, 24, 14, fc="white", ec=col, lw=1.05, z=4)
        c.text(423, ly, lbl, size=7.4, color=BLACK, bold=True, z=6)
        c.line([(435.5, ly), (446, 92)], color=col, lw=lw_l, z=5)

    c.dot(451.5, 92, 5.8, "white", BLACK, 1.05, z=7)
    c.text(451.5, 92.3, "+", size=9.6, color=BLACK, bold=True, z=8)
    c.arrow((458, 92), (468, 92), color=BLACK, lw=1.2)

    grid_pos = [(470, 46, 448), (519, 46, 672), (470, 90, 896), (519, 90, 1120)]
    for gx, gy, r in grid_pos:
        c.image(gx, gy, 43, 33, data[f"S_r{r}"], score=True, ec=BLACK, lw=0.7, z=4)
        c.text(gx + 21.5, gy + 38.5, f"{r} px", size=6.4, color=BLACK)

    c.arrow((488, 135), (488, 146), color=BLACK, lw=1.25, head=7.2)

    # Compact Rank Aggregation (4 -> 1)
    c.box(411, 147, 152, 26, fc="#F9FAFB", ec="#C6D1DC", lw=0.75, z=3)
    c.text(418, 155.5, "Rank Agg. (4 → 1)", size=6.8, color=CHARCOAL, bold=True, ha="left")
    c.text(418, 165.5, "Per-pixel sorted weights", size=5.8, color=MUTED, italic=True, ha="left")

    pcts = ["6%", "15%", "27%", "52%"]
    cols = ["#D6E6F5", "#9EC5E8", "#4D8DD1", BLUE]
    mini_base = 164.5
    c.line([(495, mini_base), (558, mini_base)], color=CHARCOAL, lw=0.65, z=5)
    for j, (w_val, pct, col) in enumerate(zip(RANK_WEIGHTS, pcts, cols)):
        bh = 2.0 + float(w_val) * 20.0
        bx = 498 + j * 15.0
        c.box(bx, mini_base - bh, 11.0, bh, fc=col, ec=BLACK, lw=0.55, z=5)
        c.text(bx + 5.5, mini_base + 5.0, pct, size=5.3, color=CHARCOAL, bold=(j == 3))

    c.arrow((488, 174), (488, 185), color=BLACK, lw=1.3, head=7.6)

    # Bottom-Right: Anomaly Map (A_raw, no Region Correction) -> Top-1% mean -> Image Score
    a_agg = data["A_raw"]
    k = max(1, int(np.ceil(0.01 * a_agg.size)))
    top1_score = float(np.mean(np.partition(a_agg.ravel(), -k)[-k:]))

    c.image(411, 187, 70, 56, a_agg, score=True, ec=BLACK, lw=1.0, z=4)
    c.text(446, 251.5, "Anomaly Map", size=7.8, bold=True)

    c.arrow((483, 215), (507, 215), color=BLACK, lw=1.3)
    c.text(495, 205.5, "Top-1%", size=6.9, color=BLACK, bold=True)
    c.text(495, 223.5, "mean", size=6.5, color=CHARCOAL, italic=True)

    c.box(509, 192, 54, 46, fc="white", ec=BLACK, lw=1.05, z=4)
    c.text(536, 204.5, "Image Score", size=7.6, bold=True)
    c.text(536, 223.5, f"{top1_score:.2f}", size=10.6, color=ORANGE, bold=True)
    return top1_score


def draw_bottom_legend(c: Canvas):
    ym = 276.0

    c.arrow((11, ym), (24, ym), color=TEAL, lw=1.5, head=6.2, z=6)
    c.text(27.5, ym, "Support (offline)", size=6.9, color=TEAL, bold=True, ha="left")

    c.arrow((94, ym), (107, ym), color=BLACK, lw=1.5, head=6.2, z=6)
    c.text(110.5, ym, "Query (online)", size=6.9, color=BLACK, bold=True, ha="left")

    c.snowflake(174, ym, r=3.4, color=BLUE, z=6)
    c.text(180.5, ym, "Frozen", size=6.9, color=BLACK, ha="left")

    c.box(212, ym - 4.0, 13.5, 8.0, fc=TEAL_LIGHT, ec=TEAL, lw=0.8, z=5)
    c.dot(216.5, ym, 2.0, TEAL, "none", 0, z=6)
    c.dot(221.8, ym + 0.5, 1.1, TEAL, "none", 0, z=6)
    c.text(229, ym, "Bank (dot=freq.)", size=6.9, color=BLACK, ha="left")

    c.ax.plot(303, ym, marker="^", color=BLUE, mec=BLACK, mew=0.6, ms=5.2, zorder=6)
    c.ax.plot(312.5, ym, marker="^", color=RED, mec=BLACK, mew=0.6, ms=5.2, zorder=6)
    c.text(319.5, ym, "Query (norm./def.)", size=6.9, color=BLACK, ha="left")

    c.arrow((399, ym), (412, ym), color=ORANGE, lw=1.6, head=6.2, z=6)
    c.text(415.5, ym, "Rarity pen.", size=6.9, color=BLACK, ha="left")

    cb_y = ym + 2.2
    c.text(485, cb_y, "Low", size=6.4, color=CHARCOAL, ha="right")
    c.ax.imshow(
        np.linspace(0, ZMAX, 256)[None, :],
        extent=(488, 543, cb_y + 3.0, cb_y - 3.0),
        cmap="inferno", vmin=0, vmax=ZMAX, aspect="auto", zorder=5
    )
    c.box(488, cb_y - 3.0, 55, 6.0, fc="none", ec=BLACK, lw=0.6, z=6)
    c.text(515.5, cb_y - 6.3, "Anomaly score", size=6.2, color=BLACK, ha="center")
    c.text(546, cb_y, "High", size=6.4, color=CHARCOAL, ha="left")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--sync-paper", action="store_true")
    parser.add_argument("--cache", type=Path, default=CACHE,
                        help="directory with the paired cache and stats")
    args = parser.parse_args()

    cache = args.cache / f"{SAMPLE}_cache.npz"
    records = args.cache / f"{SAMPLE}_stats.json"
    stats = json.loads(records.read_text())

    c = Canvas()
    with np.load(cache) as data:
        top1_score = draw_diagram(c, data, stats)
        draw_bottom_legend(c)
    c.validate_text_bounds()

    out = args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    for fmt in ("pdf", "svg", "png"):
        c.fig.savefig(
            out.with_suffix("." + fmt),
            dpi=450 if fmt == "png" else 300,
            facecolor="white",
            pad_inches=0,
        )

    metadata = {
        "method": "ScopeAD",
        "method_source": "sec_ko/3_method.tex",
        "generator": Path(__file__).name,
        "width_inches": float(c.fig.get_figwidth()),
        "height_inches": float(c.fig.get_figheight()),
        "minimum_text_size_pt": min(t.get_fontsize() for t in c.labels),
        "design": "memory-bank-centric 2-phase overview with offline support enclosure, magnified 1-NN -> +SFE inset, Q95 scaling, layer fusion, compact rank aggregation, and no region correction",
        "display_hw": stats["cache_hw"],
        "layers": list(LAYERS),
        "scales": list(SCALES),
        "bank_count": len(LAYERS) * len(SCALES),
        "calibration": "Normal SFE Q95 per bank; LSO for N>1 and LNO for N=1",
        "font": FONT,
        "layer_weights": LAYER_WEIGHTS,
        "aggregation_order": "layer fusion -> bilinear resize -> pixelwise ascending sort -> rank-weighted sum",
        "scale_rank_weights": RANK_WEIGHTS.tolist(),
        "output": "A_agg (A_raw, no region correction) -> top-1% pixel mean image score",
        "displayed_image_score": round(top1_score, 4),
        "ground_truth_use": "none",
        "display_range": [0, ZMAX],
        "layer_maps_and_histogram": "12 independent banks; L5/L11/L23 at 672 px empirical LSO histograms normalized by peak",
        "illustrations": "support view angles, patch grids, prototype areas, and 1-NN/SFE distances are schematic",
        "evidence": {
            k: stats[k]
            for k in (
                "dataset",
                "class",
                "shots",
                "seed",
                "support_files",
                "query",
                "native_hw",
                "image_score",
                "rot_gate_open",
                "active_rot_views_per_source",
            )
        },
        "source_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (cache, records)
        },
    }
    out.with_suffix(".meta.json").write_text(json.dumps(metadata, indent=2) + "\n")
    if args.sync_paper:
        for ext in (".pdf", ".meta.json"):
            shutil.copyfile(out.with_suffix(ext), FIGURES / OUT.with_suffix(ext).name)
    plt.close(c.fig)
    print(f"Synced {out} (font={FONT}, top1_score={top1_score:.2f})")


if __name__ == "__main__":
    main()
