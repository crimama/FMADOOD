"""Draw a standalone four-stage ScopeAD overview from the TASE walnut example."""

import argparse
import json
import subprocess
from fractions import Fraction
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.patheffects as effects
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon


HERE = Path(__file__).resolve().parent
SAMPLE = "walnuts_s02_006_shift_2"
W, H = 540, 270  # points at full width
LAYERS = (5, 11, 23)
RESOLUTIONS = (448, 672, 896, 1120)
LAYER_WEIGHTS = (0.125, 0.5, 0.5)
RANK_WEIGHTS = (Fraction(1, 16), Fraction(7, 48), Fraction(13, 48), Fraction(25, 48))
INK = "#20272b"
MUTED = "#46555c"
LINE = "#aab5bd"
BLUE = "#255f7a"
BLUE_PALE = "#dce8f3"
TEAL = "#296b5e"
TEAL_PALE = "#dfeee8"
AMBER = "#bc6529"
SCALE_COLORS = {448: "#507da6", 672: "#214d79", 896: "#658aac", 1120: "#829cb6"}
MAP_MAX = 2


def sans_family():
    for name in ("Arial", "Liberation Sans"):
        try:
            paths = [subprocess.check_output(
                ["fc-match", "-f", "%{file}", f"{name}:style={style}"], text=True,
            ).strip() for style in ("Regular", "Bold")]
            if all(font_manager.FontProperties(fname=p).get_name() == name for p in paths):
                for path in paths:
                    font_manager.fontManager.addfont(path)
                return name
        except (OSError, RuntimeError, subprocess.CalledProcessError):
            continue
    return "DejaVu Sans"


plt.rcParams.update({
    "font.family": sans_family(), "mathtext.fontset": "stix", "pdf.fonttype": 42,
    "svg.fonttype": "none", "svg.hashsalt": "scopead-main-ltr-20261216",
    "savefig.facecolor": "white",
})


class Canvas:
    def __init__(self):
        self.figure = plt.figure(figsize=(W / 72, H / 72), dpi=144)
        self.ax = self.figure.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(H, 0))
        self.ax.set_axis_off()

    def text(self, x, y, label, size=8.3, *, color=INK, align="center", bold=False):
        self.ax.text(x, y, label, va="center", ha=align, fontsize=size, color=color,
                     fontweight="bold" if bold else "normal", zorder=9)

    def box(self, x, y, w, h, *, color="white", edge="none", lw=0.65, r=0, z=1):
        box = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                             facecolor=color, edgecolor=edge, linewidth=lw, zorder=z)
        self.ax.add_patch(box)

    def line(self, *points, color=LINE, lw=0.65, dash=False, z=4):
        xx, yy = zip(*points)
        self.ax.plot(xx, yy, color=color, lw=lw, ls=(0, (2.5, 2)) if dash else "-",
                     solid_capstyle="round", solid_joinstyle="round", zorder=z)

    def arrow(self, *points, color=BLUE, lw=0.75, dash=False, tip=7, bend=0):
        if len(points) > 2:
            self.line(*points[:-1], color=color, lw=lw, dash=dash, z=6)
        self.ax.add_patch(FancyArrowPatch(
            points[-2], points[-1], arrowstyle="-|>", mutation_scale=tip, color=color,
            lw=lw, ls=(0, (2.5, 2)) if dash else "-", shrinkA=0, shrinkB=0, zorder=6,
            connectionstyle=f"arc3,rad={bend}",
        ))

    def circle(self, x, y, radius, *, color=TEAL, edge="none", lw=0.8, z=6):
        circle = Circle((x, y), radius, facecolor=color, edgecolor=edge, lw=lw, zorder=z)
        self.ax.add_patch(circle)
        return circle

    def image(self, data, x, y, w, *, score=False, marker=None, border=LINE):
        rows, cols = data.shape[:2]
        h = w * rows / cols
        style = {"cmap": "inferno", "vmin": 0, "vmax": MAP_MAX} if score else {}
        self.ax.imshow(data, extent=(x, x+w, y+h, y), origin="upper", interpolation="none",
                       zorder=3, **style)
        self.box(x, y, w, h, color="none", edge=border, lw=0.55, z=4)
        if marker is not None:
            px, py = marker
            ring = self.circle(x+(px+0.5)*w/cols, y+(py+0.5)*h/rows, max(1.5, w*0.065),
                               color="none", edge="white", lw=0.8, z=7)
            ring.set_path_effects([effects.Stroke(linewidth=1.3, foreground="#2f2433"), effects.Normal()])
        return h

    def heading(self, left, letter, first, second):
        self.text(left, 85, letter, 8.4, color=BLUE, align="left", bold=True)
        self.text(left+16, 85, first, 9.5, align="left", bold=True)
        self.text(left+16, 96.2, second, 9.5, align="left", bold=True)


def support_setup(c, data, stats):
    c.text(17, 19.4, "Fit once on normal supports", 9, align="left", bold=True)
    c.image(data["support_0"], 18, 32, 22)
    c.image(data["support_1"], 43, 32, 22)
    c.arrow((67, 41), (74, 41), color=TEAL)
    c.box(75, 31.5, 47, 19, edge=LINE, lw=0.65, r=3)
    c.text(98.5, 41, "Frozen ViT", 8.2, bold=True)
    c.arrow((124, 41), (140, 41), color=TEAL)
    c.text(191.5, 36.7, "Class gate and banks", 8.6, bold=True)
    c.text(191.5, 47.3, r"$B_m,\ \tau_m$ and pose state", 8.2, color=TEAL)
    c.arrow((245, 41), (260, 41), color=TEAL)

    hist = stats["lso_histograms"]["L23_r672"]
    edges = np.asarray(hist["edges"])
    density = np.asarray(hist["density"])
    xs = 264 + 75 * edges / edges[-1]
    ys = 48 - 16.5 * density / density.max()
    c.ax.stairs(ys, xs, baseline=48, fill=True, color=TEAL_PALE, zorder=2)
    c.ax.stairs(ys, xs, baseline=48, color=TEAL, lw=0.59, zorder=3)
    qx = 264 + 75 * hist["q95"] / edges[-1]
    c.line((qx, 28.5), (qx, 48), color=TEAL, dash=True)
    c.text(qx+3, 30.7, "Q95", 7.4, color=TEAL, align="left", bold=True)
    c.text(301.5, 55, "Normal SFE per bank", 7.7)
    c.arrow((342, 41), (352, 41), color=TEAL)
    c.text(364.5, 41.5, r"$c_m$", 10, color=TEAL)


def legend(c):
    c.text(404, 20, "Shared map score", 8.0, align="left", bold=True)
    c.ax.imshow(np.linspace(0, MAP_MAX, 256)[None, :], extent=(405, 516, 35.5, 30.5),
                origin="upper", aspect="auto", cmap="inferno", vmin=0, vmax=MAP_MAX, zorder=3)
    c.text(405, 42, "0", 7.6, color=MUTED, align="left")
    c.text(517, 42, r"$\geq 2$", 7.6, color=MUTED, align="right")
    c.box(405, 49.5, 9, 9, color="#332047", r=1)
    c.circle(409.5, 54, 2.1, color="none", edge="white", lw=0.8)
    c.text(419, 54, "Same marked pixel", 7.7, color=MUTED, align="left")


def observations(c, data, marker):
    c.heading(16, "(a)", "Observation", "expansion")
    c.image(data["rgb"], 18, 111.6, 26, marker=marker)
    c.arrow((46.5, 122.5), (55, 122.5), lw=0.75, tip=6)
    c.box(56, 113.4, 52, 18.2, edge=LINE, lw=0.65, r=3)
    c.text(82, 122.5, "Frozen ViT", 8.7, bold=True)
    c.text(82, 138.7, "12 token sets", 7.9, color=BLUE)
    c.text(67, 150.5, "Layer × resolution", 8.4, bold=True)
    for j, res in enumerate(RESOLUTIONS):
        x = 43.5 + j*20
        c.text(x, 166, str(res), 7.6, bold=res == 672, color=SCALE_COLORS[res])
        for i, layer in enumerate(LAYERS):
            y = 183 + 20*i
            if j == 0:
                c.text(24.3, y, f"L{layer}", 7.8, color=MUTED)
            c.box(x-4.9, y-4.9, 11.5, 8, color="white", edge=SCALE_COLORS[res], r=1.1, lw=0.55)
            c.box(x-6.5, y-3.1, 11.5, 8, color=BLUE_PALE, edge=SCALE_COLORS[res], r=1.1, lw=0.55, z=2)
            c.line((x-4, y-0.5), (x+2.2, y-0.5), color=SCALE_COLORS[res], lw=0.5)
            c.line((x-4, y+1.95), (x+2.2, y+1.95), color=SCALE_COLORS[res], lw=0.5)
    c.text(67, 246, "One bank per pair", 8.1, color=MUTED)


def pose_icon(c, x, y, angle, color):
    vertices = np.array([[-4.5, -5], [-1, -5], [-1, 1.6], [4.5, 1.6], [4.5, 4.8], [-4.5, 4.8]])
    a = np.deg2rad(angle)
    xy = vertices @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) + (x, y)
    c.ax.add_patch(Polygon(xy, closed=True, facecolor=color, edgecolor="none", zorder=5))


def matching(c):
    c.heading(140, "(b)", "Pose-aware", "support views")
    c.text(194.5, 117.9, "Select views → SFE", 8.7, bold=True)
    c.text(194.5, 128, "12 energy maps", 8.4, color=BLUE)
    c.text(194.5, 147.5, "View selection schematic", 7.9, color=MUTED)
    for x, angle, label, color in (
        (156, 0, "Base", TEAL), (194.5, 36, "+ Offset", TEAL), (233, 126, "Drop", "#acb7c1"),
    ):
        pose_icon(c, x, 162, angle, color)
        c.text(x, 174.2, label, 7.7, color=TEAL if x < 230 else MUTED)
    c.line((228, 167.7), (239, 156.5), color=MUTED, lw=0.75, z=6)

    c.line((144, 184), (245, 184), color=LINE, lw=0.52)
    c.text(194.5, 193, "SFE at equal distance", 8.5, bold=True)
    for y, ample in ((209.7, True), (230, False)):
        c.line((148.5, y), (165.5, y), color=MUTED, dash=True)
        c.ax.add_patch(Polygon([(148.5, y-3.4), (151.9, y), (148.5, y+3.4), (145.1, y)],
                               closed=True, facecolor=BLUE, edgecolor="none", zorder=6))
        c.text(155.8, y-6, r"$d_m$", 7.3, color=MUTED)
        for dx, dy, radius in ((0, 0, 3.65), (8.4, -4.5, 2.6), (8.8, 4.8, 2.9)):
            c.circle(165.5+dx, y+dy, radius if ample else 0.45*radius)
        c.text(181, y, "High mass" if ample else "Low mass", 7.65, align="left")
        c.box(222, y-2.35, 14, 4.7, color=BLUE, z=6)
        if not ample:
            c.box(236, y-2.35, 9, 4.7, color=AMBER, z=6)
    c.text(194.5, 245, r"Penalty when $\rho_m<\rho_0$", 7.8, color=AMBER)


def fusion(c, data, marker):
    c.heading(271, "(c)", "Scale calibration", "and layer fusion")
    c.text(324, 117.9, "Q95 → asymmetric fusion", 8.0, bold=True)
    c.text(324, 128, "4 resolution maps", 8.4, color=BLUE)
    c.text(324, 151, r"$z_m=F_m/c_m$", 10)
    c.text(324, 165, "672 px example", 7.9, color=SCALE_COLORS[672], bold=True)
    centers = (286, 324, 362)
    for x, layer, weight in zip(centers, LAYERS, LAYER_WEIGHTS):
        c.text(x, 177, f"L{layer}", 7.8, color=BLUE if layer > 5 else MUTED)
        h = c.image(data[f"z_L{layer}_r672"], x-15, 182, 30, score=True, marker=marker)
        c.line((x, 182+h), (x, 212), color=LINE)
        c.text(x, 217, f"×{weight:g}", 8.25, color=BLUE if layer > 5 else MUTED)
        c.line((x, 222), (x, 228), color=BLUE, lw=0.62)
    c.line((286, 228), (362, 228), color=BLUE, lw=0.62)
    c.arrow((324, 228), (324, 233), lw=0.62)
    c.circle(324, 238.5, 5.5, color="white", edge=BLUE)
    c.line((321.5, 238.5), (326.5, 238.5), color=BLUE, lw=0.75, z=7)
    c.line((324, 236), (324, 241), color=BLUE, lw=0.75, z=7)
    c.text(324, 251.5, "Repeat at each resolution", 7.8, color=MUTED)


def aggregation(c, data, stats, marker):
    c.heading(399, "(d)", "Multi-resolution", "aggregation")
    c.text(461.5, 117.9, "Resize → rank by pixel", 8.7, bold=True)
    c.text(461.5, 128, "1 anomaly map", 8.4, color=BLUE)
    maps = (413.5, 445.5, 477.5, 509.5)
    for x, r in zip(maps, RESOLUTIONS):
        c.image(data[f"S_r{r}"], x-13.75, 147, 27.5, score=True, marker=marker)
        c.text(x, 176, str(r), 7.65, color=SCALE_COLORS[r], bold=True)
        c.line((x, 180.5), (x, 184), color=LINE)
    c.line((maps[0], 184), (maps[-1], 184))
    c.arrow((433.5, 184), (433.5, 187.5), color=MUTED, lw=0.6, tip=5.5)
    c.text(433.5, 192.3, "At marked pixel", 7.7, color=MUTED)

    order = sorted(RESOLUTIONS, key=lambda r: stats["pixel_S"][str(r)])
    baseline = 223.5
    c.line((399, baseline), (469, baseline))
    for x, r, weight in zip((404.3, 423.8, 443.3, 462.8), order, RANK_WEIGHTS):
        score = stats["pixel_S"][str(r)]
        height = 10 * score
        c.box(x-5.75, baseline-height, 11.5, height, color=SCALE_COLORS[r], z=5)
        c.text(x, baseline-height-4.5, f"{score:.2f}", 7.1, bold=True)
        c.text(x, 229.7, str(r), 7.15, color=MUTED)
        c.text(x, 239.5, str(weight), 7.0, color=BLUE)
    c.text(433.5, 251, "Weight by rank", 7.6, color=BLUE)

    c.text(501, 193, "Component fill", 7.5, color=MUTED)
    c.arrow((469.3, 219), (477, 219), tip=6)
    c.image(data["A_final"], 478, 197, 48, score=True, marker=marker, border=INK)
    c.text(502, 244, "Anomaly map", 7.9, bold=True)
    c.text(502, 255, rf"$s={stats['image_score']:.4f}$", 8.5)


def draw(data, stats):
    c = Canvas()
    marker = stats["marked_pixel_cache_xy"]
    support_setup(c, data, stats)
    legend(c)
    observations(c, data, marker)
    matching(c)
    fusion(c, data, marker)
    aggregation(c, data, stats, marker)

    c.arrow((230, 54), (239, 111), color=TEAL, dash=True, bend=0.20)
    c.arrow((364.5, 48), (373, 111), color=TEAL, dash=True, bend=0.12)
    for xa, xb, value in ((111.5, 145, r"$f_m$"), (241, 268, r"$F_m$"), (377, 407, r"$S_r$")):
        c.arrow((xa, 122.5), (xb, 122.5), color=BLUE, lw=1.0, tip=8.3)
        c.text((xa+xb)/2, 115.6, value, 8.0, color=BLUE)
    c.ax.set_aspect("auto")
    return c.figure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=HERE.parent / "overview_v3")
    parser.add_argument("--output-dir", type=Path, default=HERE)
    args = parser.parse_args()
    stats = json.loads((args.cache_dir / f"{SAMPLE}_stats.json").read_text(encoding="utf-8"))
    with np.load(args.cache_dir / f"{SAMPLE}_cache.npz", allow_pickle=False) as data:
        figure = draw(data, stats)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    base = args.output_dir / "fig_scopead_main_ltr"
    meta = {"Title": "ScopeAD four-stage method overview", "Creator": "draw_overview.py"}
    for ext in ("pdf", "svg"):
        figure.savefig(base.with_suffix(f".{ext}"), dpi=360, metadata=meta)
    figure.savefig(base.with_suffix(".png"), dpi=360)
    plt.close(figure)
    print(f"Wrote {base.name}.pdf, .svg, and .png to {args.output_dir}")


if __name__ == "__main__":
    main()
