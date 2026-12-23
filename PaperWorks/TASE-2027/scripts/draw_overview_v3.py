#!/usr/bin/env python3
"""Generate a clean, minimalist NeurIPS/CVPR-style Figure 2 overview for ScopeAD
(TASE-2027) on a pure white canvas with genuine embedded Times New Roman fonts.

Architecture:
  Pure left-to-right, non-redundant 4-core-module layout (no background fills,
  no drop shadows, no nested dashboard cards, visual-first geometric mechanisms):
    (a) Multi-Observation Prototype Banks  (12 decoupled banks, mass cells, pose gate)
    (b) Saturated Free-Energy Matching     (dense vs. sparse normal mass + saturation curve)
    (c) Support-Referenced Calibration     (empirical LSO raw -> Q95-aligned distributions)
    (d) Layer & Rényi Rank Fusion          (asymmetric layers + pixelwise rank sort -> map)

Data provenance:
  Uses genuine FP16 ScopeAD (BP-SFE) cached maps and empirical LSO distributions
  from PaperWorks/TASE-2027/figures/source/overview_v3/walnuts_s02_006_shift_2_*.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse, FancyBboxPatch, PathPatch, Polygon, Rectangle
from matplotlib.path import Path as MPath
import numpy as np

# ---------------------------------------------------------------------------
# Genuine local Times New Roman TTF fonts (Regular / Bold / Italic / BoldItalic)
# ---------------------------------------------------------------------------
TNR_DIR = Path("/home/hun/.local/share/orca-home/.local/share/fonts/times-new-roman")
for _ttf in sorted(TNR_DIR.glob("*.TTF")):
    fm.fontManager.addfont(str(_ttf))

mpl.rcParams.update({
    "font.family": "Times New Roman",
    "font.size": 7.2,
    "mathtext.fontset": "custom",
    "mathtext.rm": "Times New Roman",
    "mathtext.it": "Times New Roman:italic",
    "mathtext.bf": "Times New Roman:bold",
    "mathtext.cal": "Times New Roman:italic",
    "mathtext.sf": "Times New Roman",
    "mathtext.tt": "Times New Roman",
    "mathtext.fallback": None,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "svg.hashsalt": "scopead-v3-clean-white",
    "axes.unicode_minus": False,
})

# ---------------------------------------------------------------------------
# Paths & dimensions (IEEE 2-column exact width = 7.16 in = 515.5 pt)
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures"
CACHE_DIR = FIG_DIR / "source" / "overview_v3"
OUT_PDF = FIG_DIR / "fig_scopead_overview_v3.pdf"
OUT_PNG = CACHE_DIR / "fig_scopead_overview_v3.png"
OUT_SVG = CACHE_DIR / "fig_scopead_overview_v3.svg"
OUT_META = CACHE_DIR / "fig_scopead_overview_v3.meta.json"

W, H = 515.5, 240.0  # crisp classic NeurIPS/CVPR horizontal aspect (7.16 x 3.33 in)

# ---------------------------------------------------------------------------
# Restrained academic ink palette (pure white ground, semantic strokes only)
# ---------------------------------------------------------------------------
WHITE = "#FFFFFF"
INK = "#111827"          # crisp black-slate primary ink
INK2 = "#374151"         # secondary dark gray
MUTED = "#6B7280"        # calm muted annotations
RULE = "#D1D5DB"         # subtle hairline divider

# Semantic accents (restrained, print-safe, colorblind-friendly)
TEAL = "#0F766E"         # offline normal support / prototypes / Q95 reference
TEAL_PALE = "#E6F4F1"    # very light tint ONLY inside small density circles
CRIMSON = "#B91C1C"      # query patch / defect / sparsity boost
NAVY = "#1E3A8A"         # deep layer L23 / base distance / top ranks
BLUE = "#2563EB"         # mid-deep layer L11
AMBER = "#C2410C"        # shallow layer L5 / rotated views

SCALES = [448, 672, 896, 1120]
SCALE_COLS = {
    448: "#2B6CB0",
    672: "#B91C1C",
    896: "#0F766E",
    1120: "#6B46C1",
}
LAYERS = [23, 11, 5]
W_RANK = np.array([1 / 16, 7 / 48, 13 / 48, 25 / 48])
W_TXT = ["1/16", "7/48", "13/48", "25/48"]
CELL_COLS = ["#2563EB", "#0F766E", "#D97706", "#7C3AED"]
ZMAX = 2.0


class Canvas:
    """Minimalist top-down PDF-point vector canvas (pure white ground)."""

    def __init__(self, w: float, h: float):
        self.w, self.h = w, h
        self.fig = plt.figure(figsize=(w / 72.0, h / 72.0), dpi=180, facecolor=WHITE)
        self.ax = self.fig.add_axes([0.0, 0.0, 1.0, 1.0])
        self.ax.set_xlim(0.0, w)
        self.ax.set_ylim(h, 0.0)
        self.ax.axis("off")

    def text(
        self, x: float, y: float, s: str, *,
        size: float = 7.0, color: str = INK, weight: str = "normal",
        style: str = "normal", ha: str = "center", va: str = "center",
        z: int = 12, **kw,
    ):
        return self.ax.text(
            x, y, s, fontsize=size, color=color, fontweight=weight,
            fontstyle=style, ha=ha, va=va, zorder=z, **kw,
        )

    def box(
        self, x: float, y: float, w: float, h: float, *,
        fc: str = "none", ec: str = INK, lw: float = 0.65,
        r: float = 0.0, ls: str | tuple = "-", alpha: float = 1.0, z: int = 3,
    ):
        if r > 0:
            p = FancyBboxPatch(
                (x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls,
                alpha=alpha, zorder=z,
            )
        else:
            p = Rectangle(
                (x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=lw,
                linestyle=ls, alpha=alpha, zorder=z,
            )
        self.ax.add_patch(p)
        return p

    def line(
        self, pts: list[tuple[float, float]], *,
        color: str = RULE, lw: float = 0.75, ls: str | tuple = "-", alpha: float = 1.0, z: int = 4,
    ):
        xs, ys = zip(*pts)
        self.ax.plot(
            xs, ys, color=color, lw=lw, ls=ls, alpha=alpha,
            solid_capstyle="round", solid_joinstyle="round", zorder=z,
        )

    def poly(
        self, pts: list[tuple[float, float]], *,
        fc: str, ec: str = "none", lw: float = 0.6,
        ls: str | tuple = "-", alpha: float = 1.0, z: int = 4,
    ):
        p = Polygon(
            pts, closed=True, facecolor=fc, edgecolor=ec, linewidth=lw,
            linestyle=ls, alpha=alpha, joinstyle="round", zorder=z,
        )
        self.ax.add_patch(p)
        return p

    def dot(
        self, x: float, y: float, r: float, *,
        fc: str, ec: str = "none", lw: float = 0.45, alpha: float = 1.0, z: int = 6,
    ):
        c = Circle((x, y), r, facecolor=fc, edgecolor=ec, linewidth=lw, alpha=alpha, zorder=z)
        self.ax.add_patch(c)
        return c

    def diamond(self, x: float, y: float, r: float = 2.6, fc: str = CRIMSON, ec: str = WHITE, lw: float = 0.45, z: int = 9):
        return self.poly([(x, y - r), (x + r, y), (x, y + r), (x - r, y)], fc=fc, ec=ec, lw=lw, z=z)

    def arrow(
        self, x1: float, y1: float, x2: float, y2: float, *,
        color: str = INK, lw: float = 0.9, head: float = 3.1, ls: str | tuple = "-", z: int = 6,
    ):
        p1 = np.array([x1, y1], dtype=float)
        p2 = np.array([x2, y2], dtype=float)
        d = p2 - p1
        n = np.linalg.norm(d)
        if n < 1e-6:
            return
        u = d / n
        v = np.array([-u[1], u[0]]) * head * 0.50
        self.line([(x1, y1), tuple(p2 - u * head * 0.85)], color=color, lw=lw, ls=ls, z=z)
        self.poly([tuple(p2), tuple(p2 - u * head + v), tuple(p2 - u * head - v)], fc=color, z=z + 1)

    def ortho_arrow(
        self, pts: list[tuple[float, float]], *,
        color: str = INK, lw: float = 0.9, head: float = 3.1, ls: str | tuple = "-", z: int = 6,
    ):
        if len(pts) < 2:
            return
        if len(pts) > 2:
            self.line(pts[:-1], color=color, lw=lw, ls=ls, z=z)
        self.arrow(*pts[-2], *pts[-1], color=color, lw=lw, head=head, ls=ls, z=z)

    def bezier(
        self, p0, p1, p2, p3, *,
        color: str, lw: float = 1.2, halo: bool = True, z: int = 5,
    ):
        path = MPath([p0, p1, p2, p3], [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4])
        if halo:
            self.ax.add_patch(PathPatch(path, fc="none", ec=WHITE, lw=lw + 1.6, zorder=z, capstyle="round"))
        self.ax.add_patch(PathPatch(path, fc="none", ec=color, lw=lw, zorder=z + 1, capstyle="round"))

    def op_circle(self, x: float, y: float, sym: str, r: float = 5.5, *, size: float = 8.8, z: int = 8):
        self.dot(x, y, r, fc=WHITE, ec=INK, lw=0.75, z=z)
        self.text(x, y + 0.2, sym, size=size, color=INK, weight="bold", z=z + 1)

    def snowflake(self, cx: float, cy: float, r: float = 3.8, color: str = INK2, z: int = 7):
        for k in range(6):
            ang = k * np.pi / 3.0
            u = np.array([np.cos(ang), np.sin(ang)])
            v = np.array([-u[1], u[0]])
            p0 = np.array([cx, cy])
            self.line([tuple(p0), tuple(p0 + r * u)], color=color, lw=0.68, z=z)
            b = p0 + r * 0.62 * u
            self.line([tuple(b + r * 0.25 * (u + v)), tuple(b), tuple(b + r * 0.25 * (u - v))], color=color, lw=0.55, z=z)

    def stage_header(self, x0: float, x1: float, title: str, accent: str = INK):
        """Crisp minimalist NeurIPS module title with thin rule (no background fill)."""
        self.line([(x0, 18.0), (x1, 18.0)], color=RULE, lw=0.65, z=2)
        self.line([(x0, 18.0), (x0 + 20.0, 18.0)], color=accent, lw=1.4, z=3)
        self.text(x0 + 0.5, 11.2, title, size=7.65, color=INK, weight="bold", ha="left", z=5)

    def pose_tile(self, cx: float, cy: float, angle_deg: float, *, size: float = 7.6, mode: str = "keep", z: int = 6):
        """Minimalist rotated frame with directional arrow (clean geometric linework)."""
        a = np.deg2rad(angle_deg)
        u = np.array([np.sin(a), -np.cos(a)])
        v = np.array([-u[1], u[0]])
        p = np.array([cx, cy])
        half = size / 2.0
        corners = [tuple(p + half * (i * u + j * v)) for i, j in [(-1, -1), (1, -1), (1, 1), (-1, 1)]]
        if mode == "keep":
            ec, ls, col = TEAL, "-", TEAL
        elif mode == "rot":
            ec, ls, col = AMBER, (0, (1.8, 1.2)), AMBER
        else:  # prune
            ec, ls, col = "#9CA3AF", (0, (1.6, 1.2)), "#9CA3AF"
        self.poly(corners, fc=WHITE, ec=ec, lw=0.72, ls=ls, z=z)
        self.arrow(*(p - 0.55 * half * u), *(p + 0.60 * half * u), color=col, lw=0.75, head=2.0, z=z + 1)
        if mode == "prune":
            self.line([(cx - half * 0.9, cy + half * 0.9), (cx + half * 0.9, cy - half * 0.9)],
                      color=CRIMSON, lw=0.95, z=z + 3)

    def image(
        self, arr: np.ndarray, x: float, y: float, w: float, *,
        score: bool = False, vmin: float = 0.0, vmax: float = ZMAX,
        ec: str = INK, lw: float = 0.65, mark_xy: tuple[float, float] | None = None, z: int = 5,
    ) -> float:
        h = w * arr.shape[0] / arr.shape[1]
        if score:
            self.ax.imshow(
                arr, cmap="inferno", vmin=vmin, vmax=vmax,
                extent=[x, x + w, y + h, y], aspect="auto",
                interpolation="bilinear", zorder=z,
            )
        else:
            self.ax.imshow(
                arr, extent=[x, x + w, y + h, y], aspect="auto",
                interpolation="lanczos", zorder=z,
            )
        self.box(x, y, w, h, fc="none", ec=ec, lw=lw, z=z + 2)
        if mark_xy is not None:
            mx = x + w * (mark_xy[0] / arr.shape[1])
            my = y + h * (mark_xy[1] / arr.shape[0])
            self.dot(mx, my, 2.8, fc="none", ec=INK, lw=1.25, z=z + 3)
            self.dot(mx, my, 2.8, fc="none", ec=WHITE, lw=0.8, z=z + 4)
        return h


def smooth_density(edges: list[float], density: list[float]) -> tuple[np.ndarray, np.ndarray]:
    e = np.asarray(edges, dtype=float)
    d = np.asarray(density, dtype=float)
    xc = 0.5 * (e[:-1] + e[1:])
    ker = np.array([1.0, 2.5, 4.0, 2.5, 1.0])
    ker /= ker.sum()
    ds = np.convolve(np.pad(d, (2, 2), mode="edge"), ker, mode="valid")
    return xc, ds


def build() -> None:
    npz = np.load(CACHE_DIR / "walnuts_s02_006_shift_2_cache.npz")
    stats = json.loads((CACHE_DIR / "walnuts_s02_006_shift_2_stats.json").read_text(encoding="utf-8"))
    mark_xy = tuple(stats["marked_pixel_cache_xy"])

    c = Canvas(W, H)

    # Subtle vertical stage dividers separating the 4 core modules on pure white
    for x_div in (161.0, 283.0, 369.0):
        c.line([(x_div, 23.0), (x_div, 219.0)], color="#E5E7EB", lw=0.65, ls=(0, (2.2, 2.2)), z=1)

    # =========================================================================
    # MODULE 1: (a) Multi-Observation Banks (x: 5 -> 156)
    # =========================================================================
    c.stage_header(5.0, 156.0, "(a) Multi-Observation Banks", accent=TEAL)

    # Real Support & Query inputs (clean thin frames, zero shadows)
    sx0, sy0, sw = 7.5, 31.0, 25.0
    for idx in reversed(range(2)):
        c.image(npz[f"support_{idx}"], sx0 + idx * 3.5, sy0 - idx * 2.5, sw, ec=INK2, lw=0.6, z=4 + (1 - idx))
    c.text(21.5, 58.0, "Supports", size=6.2, color=TEAL, weight="bold")
    c.text(21.5, 65.0, r"($N$ normal)", size=5.4, color=MUTED)

    qx0, qy0, qw = 7.5, 79.5, 28.0
    qh = c.image(npz["rgb"], qx0, qy0, qw, ec=CRIMSON, lw=0.8, mark_xy=mark_xy, z=5)
    c.text(21.5, qy0 + qh + 6.2, r"Query $x^q$", size=6.2, color=CRIMSON, weight="bold")

    # Clean, flat, minimalist Frozen DINOv2 trapezoid (white ground, crisp outline)
    ex0, ex1, ey0, ey1 = 42.5, 69.5, 33.0, 109.0
    c.poly([(ex0, ey0), (ex1, ey0 + 6.5), (ex1, ey1 - 6.5), (ex0, ey1)], fc=WHITE, ec=INK, lw=0.85, z=3)
    # Subtle internal horizontal layer dividers suggesting ViT depth
    c.line([(ex0 + 2.5, 56.0), (ex1 - 2.5, 56.0)], color=RULE, lw=0.5, z=4)
    c.line([(ex0 + 2.5, 86.0), (ex1 - 2.5, 86.0)], color=RULE, lw=0.5, z=4)
    c.snowflake((ex0 + ex1) / 2, 46.5, r=3.6, color=NAVY, z=6)
    c.text((ex0 + ex1) / 2, 65.5, "DINOv2", size=6.35, color=INK, weight="bold")
    c.text((ex0 + ex1) / 2, 74.0, "ViT-L/14", size=5.4, color=INK2)
    c.text((ex0 + ex1) / 2, 81.5, "frozen", size=5.2, color=MUTED, style="italic")
    c.text((ex0 + ex1) / 2, 94.5, "4 scales", size=5.3, color=INK2)
    c.text((ex0 + ex1) / 2, 101.0, r"$\times$ 3 layers", size=5.15, color=INK2)

    c.arrow(37.0, 43.0, ex0 - 1.0, 43.0, color=TEAL, lw=0.95, head=2.8)
    c.arrow(37.0, 91.5, ex0 - 1.0, 91.5, color=INK, lw=0.95, head=2.8)

    # 3x4 Decoupled Banks Matrix (pure white cells, crisp colored outlines)
    gx0, gy0 = 89.5, 36.5
    cw, ch, cgap, rgap = 14.3, 16.0, 2.2, 4.2
    g_right = gx0 + 4 * cw + 3 * cgap
    c.text((gx0 + g_right) / 2, 25.0, r"12 Decoupled Banks $B_m$", size=6.35, color=INK, weight="bold")
    for j, sc in enumerate(SCALES):
        c.text(gx0 + j * (cw + cgap) + cw / 2, 32.0, str(sc), size=5.4, color=SCALE_COLS[sc], weight="bold")

    layer_specs = [(23, NAVY), (11, BLUE), (5, AMBER)]
    for ri, (lay, col) in enumerate(layer_specs):
        ry = gy0 + ri * (ch + rgap)
        cy = ry + ch / 2
        c.text(gx0 - 2.2, cy, f"L{lay}", size=5.55, color=col, weight="bold", ha="right")
        for cj, sc in enumerate(SCALES):
            rx = gx0 + cj * (cw + cgap)
            c.box(rx, ry, cw, ch, fc=WHITE, ec=col, lw=0.7, r=1.5, z=3)
            ang = (ri * 4 + cj) * 1.25
            qcx = rx + cw * 0.5 + 0.8 * np.cos(ang)
            qcy = ry + ch * 0.5 + 0.7 * np.sin(2 * ang)
            for pi, (dx, dy, pr) in enumerate([(-3.5, -3.2, 1.65), (3.5, -3.4, 1.0), (-3.0, 3.2, 1.15), (3.4, 3.0, 1.4)]):
                px = rx + cw / 2 + dx + 0.5 * np.sin(ang + pi)
                py = ry + ch / 2 + dy + 0.4 * np.cos(ang - pi)
                c.dot(px, py, pr, fc=TEAL, z=5)
            c.diamond(qcx, qcy, r=1.65, z=7)

    # Clean bracket arrows from DINOv2 into the 12 decoupled banks (generous gap before L23)
    c.arrow(ex1 + 1.0, 50.0, 74.5, 50.0, color=TEAL, lw=0.9, head=2.4)
    c.arrow(ex1 + 1.0, 86.0, 74.5, 86.0, color=INK, lw=0.9, head=2.4)
    c.line([(76.5, 43.0), (75.0, 43.0), (75.0, 93.0), (76.5, 93.0)], color=MUTED, lw=0.65, z=3)
    c.text((gx0 + g_right) / 2, 100.5, "Separate search per unit (no concat.)", size=5.5, color=MUTED, style="italic")

    # Directly integrated sub-mechanisms of Module 1 (clean on pure white, dashed separator)
    c.line([(6.0, 118.0), (154.0, 118.0)], color=RULE, lw=0.55, ls=(0, (2.0, 2.0)), z=2)

    # Left sub-mechanism: Mass-Weighted Prototypes (Voronoi cells -> sized circles)
    c.text(39.0, 126.5, "Mass-Weighted Prototypes", size=6.1, color=INK, weight="bold")
    grid_lab = np.array([
        [1, 1, 1, 0, 0],
        [1, 1, 1, 0, 0],
        [1, 1, 2, 0, 0],
        [1, 3, 2, 2, 0],
    ])
    cs = 4.6
    gx_m, gy_m = 9.0, 136.0
    for rr in range(4):
        for cc in range(5):
            c.box(gx_m + cc * cs, gy_m + rr * cs, cs, cs,
                  fc=CELL_COLS[grid_lab[rr, cc]], ec=WHITE, lw=0.45, alpha=0.88, z=4)
    c.text(gx_m + 2.5 * cs, gy_m + 4 * cs + 7.5, "Patch cells", size=5.4, color=MUTED)
    c.arrow(gx_m + 5 * cs + 2.0, gy_m + 2 * cs, gx_m + 5 * cs + 10.0, gy_m + 2 * cs, color=TEAL, lw=0.85, head=2.4)

    counts = [int((grid_lab == k).sum()) for k in range(4)]
    bc_x, bc_y = 45.5, gy_m + 0.5
    b_pos = [(6.5, 5.5), (17.5, 5.5), (8.0, 14.5), (17.5, 14.0)]
    for k, (ox, oy) in zip(sorted(range(4), key=lambda i: -counts[i]), b_pos):
        c.dot(bc_x + ox, bc_y + oy, 1.45 * np.sqrt(counts[k]), fc=CELL_COLS[k], ec=WHITE, lw=0.35, z=5)
    c.text(bc_x + 12.0, gy_m + 4 * cs + 7.5, "Size = mass", size=5.4, color=TEAL, weight="bold")
    c.text(39.0, 174.5, "Preserves normal frequency", size=5.4, color=INK2, style="italic")

    # Minimal clean legend for frequent vs rare dot
    c.dot(14.0, 189.5, 3.5, fc=TEAL, z=5)
    c.text(20.5, 189.5, "Frequent normal", size=5.45, color=INK, ha="left")
    c.dot(14.0, 202.5, 1.35, fc=CRIMSON, z=5)
    c.text(20.5, 202.5, "Rare patch", size=5.45, color=CRIMSON, ha="left")

    # Vertical thin hairline between Prototypes and Pose Views
    c.line([(74.0, 123.0), (74.0, 214.0)], color="#E5E7EB", lw=0.55, z=2)

    # Right sub-mechanism: 2-Stage Pose-Aware Views (Class Gate + Query Filter)
    c.text(115.5, 126.5, "Pose-Aware Views", size=6.1, color=INK, weight="bold")
    c.text(115.5, 134.5, "1. Class gate (supports)", size=5.5, color=TEAL, weight="bold")
    c.pose_tile(84.0, 148.5, 0, size=7.8, mode="keep")
    for j, ang in enumerate([45, 90, 135]):
        c.pose_tile(96.5 + j * 11.2, 148.5, ang, size=7.6, mode="rot")
    c.arrow(125.0, 148.5, 132.5, 148.5, color=TEAL, lw=0.8, head=2.2)
    c.box(133.5, 142.0, 20.5, 13.0, fc=WHITE, ec=TEAL, lw=0.65, r=1.8, z=4)
    c.text(143.75, 148.5, "Gate", size=5.7, color=TEAL, weight="bold")
    c.text(115.5, 161.5, "Adds rotations if varied (or 1-shot)", size=5.15, color=MUTED, style="italic")

    c.text(115.5, 174.0, "2. Query filter & distance shift", size=5.5, color=INK, weight="bold")
    c.pose_tile(84.5, 189.0, 0, size=7.8, mode="keep")
    c.pose_tile(97.0, 189.0, 45, size=7.8, mode="keep")
    c.pose_tile(109.5, 189.0, 90, size=7.8, mode="prune")
    c.text(90.75, 198.5, "kept", size=5.1, color=TEAL, weight="bold")
    c.text(109.5, 198.5, "pruned", size=5.0, color=CRIMSON, style="italic")
    # Clean push-away shift icon
    c.dot(121.0, 189.0, 1.7, fc=TEAL, z=5)
    c.arrow(123.8, 189.0, 136.5, 189.0, color=AMBER, lw=0.9, head=2.2)
    c.dot(139.2, 189.0, 1.7, fc=AMBER, z=5)
    c.text(135.0, 198.5, "+ pose shift", size=5.15, color=AMBER, weight="bold")
    c.text(115.5, 209.5, "Reuses 448/L23 tokens (0 extra pass)", size=5.05, color=MUTED, style="italic")

    # =========================================================================
    # MODULE 2: (b) Saturated Free-Energy Matching (x: 166 -> 278)
    # =========================================================================
    c.stage_header(166.0, 278.0, "(b) Saturated Free Energy", accent=CRIMSON)
    c.text(222.0, 27.5, r"Same nearest distance $d$, opposite density", size=5.85, color=MUTED, style="italic")

    # Clean horizontal input arrow from Module 1 banks -> Module 2
    c.arrow(g_right + 1.5, 65.0, 172.0, 65.0, color=INK, lw=1.0, head=3.0)

    def draw_sfe_row(cx: float, cy: float, sparse: bool):
        rad = 12.0
        ring = Circle((cx, cy), rad, fc=WHITE, ec="#9CA3AF", lw=0.7, ls=(0, (2.0, 1.4)), zorder=3)
        c.ax.add_patch(ring)
        c.line([(cx, cy), (cx + rad, cy)], color=INK, lw=0.85, z=6)
        c.text(cx + rad * 0.48, cy - 3.8, r"$d$", size=6.5, color=INK, weight="bold")
        if not sparse:
            c.ax.add_patch(Ellipse((cx + 1.0, cy), 33.0, 25.0, fc=TEAL_PALE, ec="none", alpha=0.85, zorder=2))
            for dx, dy, r in [
                (12.0, 0.0, 2.5), (-12.2, -1.5, 3.1), (-5.5, 11.0, 2.6),
                (4.6, -11.2, 2.8), (-4.5, -10.4, 2.0), (12.2, 6.6, 2.4),
                (10.8, -7.0, 2.2), (1.8, 12.2, 2.1), (-14.0, -7.5, 2.1),
            ]:
                c.dot(cx + dx, cy + dy, r, fc=TEAL, ec=WHITE, lw=0.35, z=6)
        else:
            c.dot(cx + 12.0, cy, 1.4, fc=TEAL, ec=WHITE, lw=0.35, z=6)
            for dx, dy, r in [(17.5, -9.5, 1.0), (-15.5, 8.8, 1.05), (-11.8, -11.8, 0.95)]:
                c.dot(cx + dx, cy + dy, r, fc="#B5D6D2", ec=WHITE, lw=0.25, z=5)
        c.diamond(cx, cy, r=2.9, z=8)

    # Row 1: Dense normal cluster (no penalty)
    draw_sfe_row(192.0, 56.5, sparse=False)
    c.text(221.0, 44.5, "Dense normal cluster", size=6.0, color=TEAL, weight="bold", ha="left")
    c.box(221.0, 51.0, 26.0, 6.2, fc=NAVY, ec="none", r=0.8, z=4)
    c.text(234.0, 54.1, r"$d$", size=5.5, color=WHITE, weight="bold")
    c.text(221.0, 64.0, "High mass: no penalty", size=5.5, color=INK2, ha="left")

    # Subtle separator between the two cases
    c.line([(170.0, 79.0), (274.0, 79.0)], color="#E5E7EB", lw=0.55, ls=(0, (1.8, 1.8)), z=2)

    # Row 2: Isolated rare patch (same d, boosted!)
    draw_sfe_row(192.0, 104.5, sparse=True)
    c.text(221.0, 92.5, "Isolated rare patch", size=6.0, color=CRIMSON, weight="bold", ha="left")
    c.box(221.0, 99.0, 25.0, 6.2, fc=NAVY, ec="none", r=0.8, z=4)
    c.box(246.0, 99.0, 21.5, 6.2, fc=CRIMSON, ec="none", r=0.8, z=4)
    c.text(233.5, 102.1, r"$d$", size=5.5, color=WHITE, weight="bold")
    c.text(256.75, 102.1, "+ boost", size=5.1, color=WHITE, weight="bold")
    c.text(221.0, 112.0, "Low mass: reveals defect", size=5.45, color=CRIMSON, ha="left")

    # Bottom: Minimalist Saturation Hinge Curve directly on pure white!
    c.line([(170.0, 128.0), (274.0, 128.0)], color=RULE, lw=0.55, ls=(0, (2.0, 2.0)), z=2)
    c.text(222.0, 137.0, "One-sided saturation curve", size=6.1, color=INK, weight="bold")

    ax0, ax1 = 186.0, 268.0
    ayt, ayb = 148.0, 188.0
    rho0_x = ax0 + 34.0
    c.line([(ax0, ayt), (ax0, ayb), (ax1, ayb)], color=INK, lw=0.75, z=5)
    t = np.linspace(0.06, 1.0, 45)
    xs_h = ax0 + t * (rho0_x - ax0)
    ys_h = ayb - np.clip(-np.log(t) / 2.8, 0.0, 1.0) * (ayb - ayt - 2.5)
    # Soft minimal fill ONLY under the sparse boost curve
    c.poly([(xs_h[0], ayb), *zip(xs_h, ys_h), (rho0_x, ayb)], fc="#FEE2E2", alpha=0.65, z=3)
    c.line(list(zip(xs_h, ys_h)) + [(ax1 - 1.5, ayb)], color=CRIMSON, lw=1.45, z=6)
    c.line([(rho0_x, ayt + 2.0), (rho0_x, ayb)], color=TEAL, lw=0.85, ls=(0, (2.0, 1.3)), z=5)
    c.dot(rho0_x, ayb, 1.7, fc=TEAL, z=7)
    c.text(ax0 - 3.0, (ayt + ayb) / 2 - 4.0, "extra\nboost", size=5.3, color=CRIMSON, weight="bold", ha="right")
    c.text(ax0 - 3.0, ayb, "0", size=5.2, color=MUTED, ha="right")
    c.text(rho0_x, ayb + 6.5, r"$\rho_0$", size=6.2, color=TEAL, weight="bold")
    c.text(ax0 + 13.0, ayb + 6.5, "sparse", size=5.3, color=CRIMSON)
    c.text(ax1 - 15.0, ayb + 6.5, "dense", size=5.3, color=TEAL)
    c.text(rho0_x + 3.0, ayb - 8.5, "saturated (0 penalty)", size=5.2, color=TEAL, weight="bold", ha="left")
    c.text(222.0, 206.5, "Penalizes isolated matches only;", size=5.4, color=INK2, style="italic")
    c.text(222.0, 214.0, "dense normal distances stay intact", size=5.4, color=INK2, style="italic")

    # =========================================================================
    # MODULE 3: (c) Support Calibration (x: 288 -> 364, REAL LSO Before -> After!)
    # =========================================================================
    c.stage_header(288.0, 364.0, "(c) Support Calibration", accent=TEAL)
    c.text(326.0, 27.5, "LSO / LNO tail alignment", size=5.8, color=MUTED, style="italic")

    hists = stats["lso_histograms"]
    curve_specs = [
        ("L5_r672", AMBER, "L5"),
        ("L11_r672", BLUE, "L11"),
        ("L23_r672", NAVY, "L23"),
    ]
    max_raw_x = max(hists[k]["q95"] for k, _, _ in curve_specs) * 1.24

    px0, px1 = 291.5, 361.5

    # TOP PLOT: Raw Energies (Misaligned Q95 tails)
    yt1, yb1 = 43.0, 88.0
    c.text(326.5, 37.5, "Raw energies (misaligned)", size=5.9, color=INK, weight="bold")
    c.line([(px0, yb1), (px1, yb1)], color=INK2, lw=0.65, z=3)
    for key, col, lbl in curve_specs:
        xc, ds = smooth_density(hists[key]["edges"], hists[key]["density"])
        ds_n = ds / max(ds.max(), 1e-9)
        q95 = hists[key]["q95"]
        mask = xc <= max_raw_x
        gx = px0 + (xc[mask] / max_raw_x) * (px1 - px0)
        gy = yb1 - ds_n[mask] * (yb1 - yt1) * 0.88
        c.poly([(gx[0], yb1), *zip(gx, gy), (gx[-1], yb1)], fc=col, alpha=0.09, z=3)
        c.line(list(zip(gx, gy)), color=col, lw=1.0, z=5)
        qx = px0 + (q95 / max_raw_x) * (px1 - px0)
        c.line([(qx, yt1 + 3.0), (qx, yb1)], color=col, lw=0.8, ls=(0, (1.8, 1.3)), z=6)
        c.dot(qx, yb1, 1.4, fc=col, z=7)
    c.text(326.5, yb1 + 6.2, "different Q95 tails", size=5.35, color=MUTED, style="italic")

    # Compact inline legend for L5, L11, L23
    for idx, (_, col, lbl) in enumerate(curve_specs):
        lx = 294.0 + idx * 23.5
        c.line([(lx, 102.0), (lx + 5.5, 102.0)], color=col, lw=1.25, z=6)
        c.text(lx + 7.5, 102.0, lbl, size=5.4, color=col, weight="bold", ha="left")

    # MIDDLE TRANSITION: ÷ Q95 scaling operator connecting raw -> calibrated AND online query!
    c.arrow(326.5, 108.0, 326.5, 121.0, color=TEAL, lw=1.0, head=2.8)
    c.text(332.0, 114.5, r"$\div$ Q95", size=6.0, color=TEAL, weight="bold", ha="left")

    # BOTTOM PLOT: Calibrated Scores (All Q95 tails snapped to 1.0!)
    yt2, yb2 = 132.0, 177.0
    c.text(326.5, 126.5, r"Calibrated $z_m$ (aligned)", size=5.9, color=TEAL, weight="bold")
    c.line([(px0, yb2), (px1, yb2)], color=INK2, lw=0.65, z=3)
    max_cal_x = 1.32
    for key, col, lbl in curve_specs:
        xc, ds = smooth_density(hists[key]["edges"], hists[key]["density"])
        ds_n = ds / max(ds.max(), 1e-9)
        q95 = hists[key]["q95"]
        xc_cal = xc / q95
        mask = xc_cal <= max_cal_x
        gx = px0 + (xc_cal[mask] / max_cal_x) * (px1 - px0)
        gy = yb2 - ds_n[mask] * (yb2 - yt2) * 0.88
        c.poly([(gx[0], yb2), *zip(gx, gy), (gx[-1], yb2)], fc=col, alpha=0.09, z=3)
        c.line(list(zip(gx, gy)), color=col, lw=1.0, z=5)
    ax_q95 = px0 + (1.0 / max_cal_x) * (px1 - px0)
    c.line([(ax_q95, yt2 + 1.0), (ax_q95, yb2)], color=TEAL, lw=1.2, ls=(0, (2.2, 1.3)), z=7)
    c.dot(ax_q95, yb2, 1.65, fc=TEAL, z=8)
    c.text(ax_q95, yb2 + 6.2, "Q95 = 1.0", size=5.6, color=TEAL, weight="bold")

    # Clean online signal pass-through at bottom of Module 3: F_m -> ÷ c_m -> z_m
    cal_y = 202.0
    c.ortho_arrow([(271.0, 102.0), (280.0, 102.0), (280.0, cal_y), (310.0, cal_y)], color=INK, lw=0.95, head=2.8)
    c.text(294.0, cal_y - 6.0, r"$F_m$", size=6.6, color=INK, weight="bold")
    c.op_circle(316.5, cal_y, r"$\div$", r=5.6, size=9.2)
    c.arrow(316.5, yb2 + 10.5, 316.5, cal_y - 6.2, color=TEAL, lw=0.85, head=2.5, ls=(0, (2.0, 1.4)))
    c.text(321.0, (yb2 + 10.5 + cal_y - 6.2) / 2, r"$c_m$", size=6.1, color=TEAL, weight="bold", ha="left")
    c.arrow(322.8, cal_y, 350.0, cal_y, color=INK, lw=0.95, head=2.8)
    c.text(336.5, cal_y - 6.2, r"$z_m$", size=6.6, color=INK, weight="bold")

    # =========================================================================
    # MODULE 4: (d) Layer & Rényi Rank Fusion (x: 374 -> 510)
    # =========================================================================
    c.stage_header(374.0, 510.0, "(d) Layer & Rényi Rank Fusion", accent=NAVY)

    # Connect z_m from Module 3 into the 3 layer maps
    bus_x = 374.0
    c.line([(350.0, cal_y), (366.5, cal_y), (366.5, 62.0), (bus_x, 62.0)], color=INK, lw=0.95, z=5)

    # TOP-LEFT OF MODULE 4: Asymmetric Layer Fusion (thick deep vs slim shallow arrows)
    c.text(404.0, 26.5, "Asymmetric layer fusion", size=5.85, color=INK, weight="bold")
    lx0, lw_m = 379.0, 21.0
    layer_y = {23: 33.0, 11: 56.5, 5: 80.0}
    layer_lw = {23: 1.75, 11: 1.75, 5: 0.7}
    layer_lbl = {23: "0.5", 11: "0.5", 5: r"$\lambda$"}
    layer_col = {23: NAVY, 11: BLUE, 5: AMBER}
    plus_x, plus_y = 421.0, 65.5

    c.line([(bus_x, layer_y[23] + 8.8), (bus_x, layer_y[5] + 8.8)], color=INK, lw=0.85, z=5)
    for lay in LAYERS:
        yy = layer_y[lay]
        col = layer_col[lay]
        mh = c.image(npz[f"z_L{lay}_r672"], lx0, yy, lw_m, score=True, ec=col, lw=0.85, z=5)
        mid_y = yy + mh / 2
        c.arrow(bus_x, mid_y, lx0 - 0.8, mid_y, color=INK, lw=0.8, head=2.2)
        c.box(lx0 + 0.7, yy + 0.7, 10.5, 5.8, fc=col, ec="none", alpha=0.88, r=0.8, z=9)
        c.text(lx0 + 5.95, yy + 3.6, f"L{lay}", size=5.0, color=WHITE, weight="bold", z=10)
        tx = plus_x - 5.8
        ty = plus_y + (mid_y - plus_y) * 0.25
        c.arrow(lx0 + lw_m + 1.0, mid_y, tx, ty, color=col, lw=layer_lw[lay], head=2.8 if lay != 5 else 2.1)
        mx = (lx0 + lw_m + 1.0 + tx) / 2
        if lay == 23:
            c.text(mx + 2.5, mid_y + 4.8, layer_lbl[lay], size=5.6, color=col, weight="bold")
        elif lay == 11:
            c.text(mx - 1.0, mid_y - 4.5, layer_lbl[lay], size=5.6, color=col, weight="bold")
        else:
            c.text(mx + 1.5, (mid_y + ty) / 2 + 5.5, layer_lbl[lay], size=5.6, color=col, weight="bold")

    c.op_circle(plus_x, plus_y, "+", r=5.2, size=9.0)
    c.text(plus_x + 0.5, plus_y - 13.5, "per scale", size=5.0, color=MUTED, style="italic")

    # Downward arrow from + into Per-Pixel Rényi Rank Aggregation below
    c.arrow(plus_x, plus_y + 5.6, plus_x, 114.0, color=INK, lw=0.95, head=2.8)
    c.text(plus_x - 3.0, 96.5, r"$S_r$", size=6.3, color=INK, weight="bold", ha="right")

    # TOP-RIGHT OF MODULE 4: Final Anomaly Map A(x^q) & Image Score s(x^q)
    fx0, fy0, fw = 446.5, 34.0, 50.5
    c.text(fx0 + fw / 2 + 2.0, 26.5, r"Anomaly Map $A(x^q)$", size=6.2, color=INK, weight="bold")
    fh = c.image(npz["A_final"], fx0, fy0, fw, score=True, ec=INK, lw=0.85, mark_xy=mark_xy, z=5)

    cbx, cby, cbw, cbh = fx0 + fw + 2.5, fy0, 3.2, fh
    grad = np.linspace(ZMAX, 0.0, 128).reshape(-1, 1)
    c.ax.imshow(grad, cmap="inferno", vmin=0.0, vmax=ZMAX, extent=[cbx, cbx + cbw, cby + cbh, cby], aspect="auto", zorder=5)
    c.box(cbx, cby, cbw, cbh, fc="none", ec=INK2, lw=0.45, z=6)
    c.text(cbx + cbw + 1.5, cby + 1.5, "2", size=5.0, color=MUTED, ha="left")
    c.text(cbx + cbw + 1.5, cby + cbh / 2, "1", size=5.0, color=MUTED, ha="left")
    c.text(cbx + cbw + 1.5, cby + cbh - 1.0, "0", size=5.0, color=MUTED, ha="left")

    iscore = float(stats["image_score"])
    c.text(fx0 + fw / 2 + 2.0, fy0 + fh + 6.5, "Component fill (Q99)", size=5.35, color=INK2, weight="bold")
    c.text(fx0 + fw / 2 + 2.0, fy0 + fh + 13.5, rf"Image score $s(x^q) = {iscore:.2f}$", size=5.6, color=CRIMSON, weight="bold")

    # Clean upward arrow in open white channel between + and Anomaly Map A(x^q) (zero overlaps!)
    c.ortho_arrow([(434.5, 111.0), (434.5, 55.0), (fx0 - 1.8, 55.0)], color=NAVY, lw=1.0, head=2.9)

    # BOTTOM OF MODULE 4: Per-Pixel Rényi Rank Aggregation (full width, clean on white!)
    c.line([(375.0, 111.0), (508.0, 111.0)], color=RULE, lw=0.55, ls=(0, (2.0, 2.0)), z=2)
    c.text(438.0, 120.0, r"Per-pixel Rényi rank aggregation (at $p^*$)", size=5.95, color=INK, weight="bold")

    col_x = {
        "scale": 382.5,
        "thumb": 391.5,
        "val": 412.5,
        "sort_l": 420.5,
        "sort_r": 440.5,
        "rank": 449.5,
        "times": 458.5,
        "wt": 469.5,
        "bar": 481.0,
    }
    c.text(col_x["scale"], 130.5, "Scale", size=5.2, color=MUTED, weight="bold")
    c.text(col_x["val"], 130.5, r"$S_r$", size=5.2, color=MUTED, weight="bold")
    c.text((col_x["sort_l"] + col_x["sort_r"]) / 2, 130.5, "Sort", size=5.2, color=MUTED, weight="bold")
    c.text(col_x["rank"], 130.5, "Rank", size=5.2, color=MUTED, weight="bold")
    c.text(col_x["bar"] + 10.0, 130.5, "Weight", size=5.2, color=MUTED, weight="bold")

    p_vals = np.array([float(stats["pixel_S"][str(sc)]) for sc in SCALES])
    order = np.argsort(p_vals)
    rank_of = np.argsort(order)
    ys_row = [141.5, 155.5, 169.5, 183.5]
    bar_max_w = 24.5

    for j, sc in enumerate(SCALES):
        y0 = ys_row[j]
        rk = int(rank_of[j])
        y1 = ys_row[rk]
        col = SCALE_COLS[sc]
        c.text(col_x["scale"], y0, str(sc), size=5.65, color=INK, weight="bold")
        th_w = 11.5
        th_h = th_w * npz[f"S_r{sc}"].shape[0] / npz[f"S_r{sc}"].shape[1]
        c.image(npz[f"S_r{sc}"], col_x["thumb"], y0 - th_h / 2, th_w, score=True, ec=col, lw=0.6, z=5)
        c.text(col_x["val"], y0, f"{p_vals[j]:.2f}", size=5.85, color=col, weight="bold")
        xl, xr = col_x["sort_l"], col_x["sort_r"]
        xm1, xm2 = xl + (xr - xl) * 0.45, xl + (xr - xl) * 0.55
        c.bezier((xl, y0), (xm1, y0), (xm2, y1), (xr, y1), color=col, lw=1.2, halo=True, z=5)
        c.dot(xl, y0, 1.2, fc=col, z=8)
        c.dot(xr, y1, 1.2, fc=col, z=8)

    for k, idx in enumerate(order):
        yk = ys_row[k]
        sc = SCALES[idx]
        col = SCALE_COLS[sc]
        c.text(col_x["rank"], yk, f"{p_vals[idx]:.2f}", size=5.85, color=col, weight="bold")
        c.text(col_x["times"], yk, r"$\times$", size=5.6, color=MUTED)
        c.text(col_x["wt"], yk, W_TXT[k], size=5.45, color=INK if k >= 2 else MUTED, weight="bold")
        c.box(col_x["bar"], yk - 2.6, bar_max_w, 5.2, fc="#E5E7EB", ec="none", r=0.8, z=3)
        c.box(col_x["bar"], yk - 2.6, bar_max_w * (W_RANK[k] / W_RANK.max()), 5.2,
              fc=NAVY if k >= 2 else "#9CA3AF", ec="none", r=0.8, z=4)

    # (upward arrow moved cleanly to open channel at x=434.5 above)

    renyi_v = float(stats["pixel_renyi_pre_fill"])
    mean_v = float(stats["pixel_mean_pre_fill"])
    c.text(441.0, 198.5, rf"Rényi = {renyi_v:.2f}  vs.  mean = {mean_v:.2f}  (preserves peak)",
           size=5.65, color=NAVY, weight="bold")
    c.text(441.0, 208.0, "Noise guard: uses 448 & 672 only if noisy", size=5.2, color=MUTED, style="italic")

    # =========================================================================
    # MINIMALIST BOTTOM LEGEND LINE (pure white, thin top rule only)
    # =========================================================================
    c.line([(5.0, 223.0), (510.5, 223.0)], color=RULE, lw=0.55, z=2)
    ly = 231.5

    lx = 10.0
    c.arrow(lx, ly, lx + 12.0, ly, color=TEAL, lw=0.95, head=2.5)
    c.text(lx + 15.0, ly, "Offline fitting (once)", size=5.8, color=INK2, ha="left")

    lx = 98.0
    c.arrow(lx, ly, lx + 12.0, ly, color=INK, lw=0.95, head=2.5)
    c.text(lx + 15.0, ly, "Online inference", size=5.8, color=INK2, ha="left")

    lx = 175.0
    c.line([(lx, ly), (lx + 12.0, ly)], color=TEAL, lw=0.9, ls=(0, (2.0, 1.4)))
    c.text(lx + 15.0, ly, "Fixed offline reference", size=5.8, color=INK2, ha="left")

    lx = 272.0
    c.diamond(lx + 2.5, ly, r=2.3, z=7)
    c.text(lx + 8.0, ly, "Query patch", size=5.8, color=INK2, ha="left")

    lx = 332.0
    c.dot(lx + 2.0, ly, 1.35, fc=TEAL)
    c.dot(lx + 6.2, ly, 2.3, fc=TEAL)
    c.text(lx + 11.5, ly, "Prototype (size = mass)", size=5.8, color=INK2, ha="left")

    lx = 435.0
    c.box(lx, ly - 2.3, 4.6, 4.6, fc=WHITE, ec=NAVY, lw=0.75, r=0.6)
    c.box(lx + 6.0, ly - 2.3, 4.6, 4.6, fc=WHITE, ec=AMBER, lw=0.75, r=0.6)
    c.text(lx + 13.5, ly, "Deep / Shallow", size=5.8, color=INK2, ha="left")

    # -------------------------------------------------------------------------
    # Layout bounds + overlap check + PDF/SVG/PNG export
    # -------------------------------------------------------------------------
    c.fig.canvas.draw()
    renderer = c.fig.canvas.get_renderer()
    boxes = []
    for t in c.ax.texts:
        if not t.get_visible() or not t.get_text():
            continue
        bb = t.get_window_extent(renderer)
        if bb.x0 < -1 or bb.y0 < -1 or bb.x1 > c.fig.bbox.x1 + 1 or bb.y1 > c.fig.bbox.y1 + 1:
            raise ValueError(f"Text outside figure bounds: {t.get_text()!r} -> {bb}")
        boxes.append((t.get_text(), bb))
    overlaps = []
    for i in range(len(boxes)):
        t1, b1 = boxes[i]
        for j in range(i + 1, len(boxes)):
            t2, b2 = boxes[j]
            ix = min(b1.x1, b2.x1) - max(b1.x0, b2.x0)
            iy = min(b1.y1, b2.y1) - max(b1.y0, b2.y0)
            if ix > 1.0 and iy > 1.0:
                overlaps.append((t1, t2, round(ix, 1), round(iy, 1)))
    if overlaps:
        print(f"WARNING: {len(overlaps)} text overlap(s) detected:")
        for item in overlaps:
            print("  OVERLAP:", item)
    else:
        print("Layout check: 0 text overlaps, 0 out-of-bounds labels.")

    c.fig.savefig(
        OUT_PDF, dpi=400, facecolor=WHITE,
        metadata={"CreationDate": None, "Title": "ScopeAD Overview (Minimalist Pure-White, Times New Roman)"},
    )
    c.fig.savefig(OUT_SVG, dpi=400, facecolor=WHITE, metadata={"Date": None})
    c.fig.savefig(OUT_PNG, dpi=360, facecolor=WHITE)
    plt.close(c.fig)

    import pymupdf
    with pymupdf.open(OUT_PDF) as doc:
        fonts = {f[0]: f[3] for f in doc[0].get_fonts()}
        unembedded = [name for xref, name in fonts.items() if not doc.extract_font(xref)[3]]
        non_tnr = [name for name in fonts.values() if "TimesNewRoman" not in name]
        assert not unembedded, f"Unembedded fonts: {unembedded}"
        assert not non_tnr, f"Non-TNR fonts found: {non_tnr}"
        print(f"Saved {OUT_PDF} ({W}x{H} pt) | pure embedded TNR fonts ({len(fonts)}): {sorted(set(fonts.values()))}")

    meta = {
        "figure": "ScopeAD Main Overview (Minimalist pure-white 4-module architecture, Times New Roman)",
        "font": "Times New Roman (100% embedded TrueType)",
        "background": "pure white (#FFFFFF), no panel fills",
        "width_pt": W,
        "height_pt": H,
        "data_provenance": {
            "dataset": stats["dataset"],
            "class": stats["class"],
            "shots": stats["shots"],
            "seed": stats["seed"],
            "query": stats["query"],
            "marked_pixel_native_xy": stats["marked_pixel_native_xy"],
            "pixel_S": stats["pixel_S"],
            "pixel_renyi_pre_fill": stats["pixel_renyi_pre_fill"],
            "pixel_mean_pre_fill": stats["pixel_mean_pre_fill"],
            "image_score": stats["image_score"],
        },
    }
    OUT_META.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    build()
