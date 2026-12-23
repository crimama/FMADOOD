"""Draw the four-stage ScopeAD overview in the reference PowerPoint style."""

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
W, H = 540, 250  # points at full two-column width
LAYERS = (5, 11, 23)
RESOLUTIONS = (448, 672, 896, 1120)
LAYER_WEIGHTS = {5: 0.125, 11: 0.5, 23: 0.5}
RANK_WEIGHTS = (Fraction(1, 16), Fraction(7, 48), Fraction(13, 48), Fraction(25, 48))
MAP_MAX = 2

INK = "#1c1c1c"
MUTED = "#55595d"
FLOW = "#2c708e"       # stage-to-stage arrows in the reference
FROZEN = "#608bb2"     # frozen backbone blocks
PROPOSED = "#ed9857"   # ScopeAD operations
SUPPORT = "#3f8a6e"    # statistics fitted once on normal supports
PENALTY = "#c4532a"
STAGES = {
    "a": ("#5d7fa3", "#e1eaf3"),
    "b": ("#d98a45", "#fadfc5"),
    "c": ("#8f8c84", "#edece7"),
    "d": ("#7a9e5c", "#e3edd8"),
    "s": ("#3f8a6e", "#e0efe8"),
}
SIZE_SHADES = {448: "#86a7c6", 672: "#3d6c97", 896: "#a3bcd4", 1120: "#c0d1e2"}


def sans_family():
    for name in ("Arial", "Liberation Sans"):
        try:
            paths = [subprocess.check_output(
                ["fc-match", "-f", "%{file}", f"{name}:style={style}"], text=True,
            ).strip() for style in ("Regular", "Bold")]
        except (OSError, subprocess.CalledProcessError):
            continue
        if all(font_manager.FontProperties(fname=p).get_name() == name for p in paths):
            for path in paths:
                font_manager.fontManager.addfont(path)
            return name
    return "DejaVu Sans"


plt.rcParams.update({
    "font.family": sans_family(), "mathtext.fontset": "stix", "pdf.fonttype": 42,
    "svg.fonttype": "none", "svg.hashsalt": "scopead-main-stage-20261216",
    "savefig.facecolor": "white",
})


class Canvas:
    def __init__(self):
        self.figure = plt.figure(figsize=(W / 72, H / 72), dpi=144)
        self.ax = self.figure.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(H, 0))
        self.ax.set_axis_off()

    def text(self, x, y, label, size=7.6, *, color=INK, align="center", bold=False, rotation=0):
        self.ax.text(x, y, label, va="center", ha=align, fontsize=size, color=color,
                     fontweight="bold" if bold else "normal", rotation=rotation, zorder=9)

    def box(self, x, y, w, h, *, fill="white", edge="none", lw=0.7, r=2.5, z=1, dash=False):
        self.ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", facecolor=fill,
            edgecolor=edge, linewidth=lw, linestyle=(0, (2.4, 1.8)) if dash else "-", zorder=z,
        ))

    def block(self, x, y, w, h, label, fill, *, size=7.4):
        self.box(x, y, w, h, fill=fill, edge="#2f2f2f", lw=0.55, r=1.6, z=3)
        self.text(x + w / 2, y + h / 2, label, size, color="white", bold=True)

    def line(self, *points, color=MUTED, lw=0.7, dash=False, z=4):
        xx, yy = zip(*points)
        self.ax.plot(xx, yy, color=color, lw=lw, ls=(0, (2.4, 1.8)) if dash else "-",
                     solid_capstyle="round", solid_joinstyle="round", zorder=z)

    def arrow(self, *points, color=FLOW, lw=0.8, dash=False, tip=6.5):
        if len(points) > 2:
            self.line(*points[:-1], color=color, lw=lw, dash=dash, z=6)
        self.ax.add_patch(FancyArrowPatch(
            points[-2], points[-1], arrowstyle="-|>", mutation_scale=tip, color=color, lw=lw,
            ls=(0, (2.4, 1.8)) if dash else "-", shrinkA=0, shrinkB=0, zorder=6,
        ))

    def chunky(self, x0, x1, y, label):
        # Block arrow between stages, as in the reference figure.
        head = 6.2
        shape = [(x0, y - 3), (x1 - head, y - 3), (x1 - head, y - 6.5), (x1, y),
                 (x1 - head, y + 6.5), (x1 - head, y + 3), (x0, y + 3)]
        self.ax.add_patch(Polygon(shape, closed=True, facecolor=FLOW, edgecolor="none", zorder=7))
        self.text((x0 + x1) / 2, y - 12.5, label, 9.2, color=FLOW)

    def circle(self, x, y, r, *, fill=SUPPORT, edge="none", lw=0.8, z=6):
        patch = Circle((x, y), r, facecolor=fill, edgecolor=edge, linewidth=lw, zorder=z)
        self.ax.add_patch(patch)
        return patch

    def image(self, data, x, y, w, *, score=False, marker=None, edge="#3a3a3a"):
        rows, cols = data.shape[:2]
        h = w * rows / cols
        style = {"cmap": "inferno", "vmin": 0, "vmax": MAP_MAX} if score else {}
        self.ax.imshow(data, extent=(x, x + w, y + h, y), origin="upper",
                       interpolation="none", zorder=3, **style)
        self.box(x, y, w, h, fill="none", edge=edge, lw=0.5, r=0, z=4)
        if marker is not None:
            px, py = marker
            ring = self.circle(x + (px + 0.5) * w / cols, y + (py + 0.5) * h / rows,
                               max(1.6, 0.068 * w), fill="none", edge="white", lw=0.8, z=7)
            ring.set_path_effects([effects.Stroke(linewidth=1.35, foreground="#2a1f33"),
                                   effects.Normal()])
        return h

    def panel(self, key, x, y, w, h, lines):
        edge, tint = STAGES[key]
        band = 11 * len(lines) + 5
        self.box(x, y, w, h, edge=edge, lw=1.15, r=4.5, z=0)
        self.ax.add_patch(FancyBboxPatch(
            (x + 0.6, y + 0.6), w - 1.2, band, boxstyle="round,pad=0,rounding_size=4",
            facecolor=tint, edgecolor="none", zorder=0.5,
        ))
        self.line((x + 0.6, y + band + 0.6), (x + w - 0.6, y + band + 0.6), color=edge, lw=0.7, z=1)
        for i, label in enumerate(lines):
            self.text(x + w / 2, y + 8.6 + 11 * i, label, 8.6, bold=True)


def pose_icon(c, x, y, angle, color):
    shape = np.array([[-4.5, -5], [-1, -5], [-1, 1.6], [4.5, 1.6], [4.5, 4.8], [-4.5, 4.8]])
    a = np.deg2rad(angle)
    xy = shape @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) + (x, y)
    c.ax.add_patch(Polygon(xy, closed=True, facecolor=color, edgecolor="none", zorder=5))


def observation_expansion(c, data, marker):
    c.panel("a", 4, 4, 118, 146, ("(a) Observation", "Expansion"))
    for k in (3, 2, 1):
        c.box(9 + 2 * k, 62 - 2 * k, 32, 26.8, fill="white", edge="#8f9aa5", lw=0.45, r=0, z=2)
    c.image(data["rgb"], 9, 62, 32, marker=marker)
    c.text(25, 96, "Query", 7.6, bold=True)
    c.text(25, 105, "4 input sizes", 6.8, color=MUTED)
    c.arrow((43, 75), (50, 75), tip=5.5)

    c.box(50, 34, 67, 92, edge=FROZEN, lw=0.8, r=2.5, z=1)
    c.text(83.5, 42.5, "Frozen ViT", 7.8, bold=True)
    for i, layer in enumerate(LAYERS):
        y = 51 + 24 * i
        c.block(56, y, 55, 14, f"Layer {layer}", FROZEN)
        if i < 2:
            c.arrow((83.5, y + 14), (83.5, y + 24), color=FROZEN, lw=0.7, tip=5)
    c.text(63, 135, "12 observations", 7.6, bold=True)
    c.text(63, 144, "3 layers × 4 sizes, one bank each", 6.5, color=MUTED)


def support_views(c):
    c.panel("b", 134, 4, 132, 146, ("(b) Pose-Aware", "Support Views"))
    edge = STAGES["b"][0]
    c.box(140, 33, 120, 44, edge=edge, lw=0.6, r=2.5)
    c.text(200, 41, "Select support views", 7.4, bold=True)
    for x, angle, label, color in ((162, 0, "Base", SUPPORT), (200, 36, "+ Offset", SUPPORT),
                                   (238, 126, "Drop", "#a9b0b6")):
        pose_icon(c, x, 56, angle, color)
        c.text(x, 70, label, 6.9, color=SUPPORT if x < 230 else MUTED)
    c.line((232.5, 61.5), (243.5, 50.5), color=MUTED, lw=0.7, z=6)
    c.arrow((200, 77), (200, 83), color=edge, lw=0.7, tip=5)

    c.box(140, 83, 120, 63, fill="#fff8f1", edge=edge, lw=0.6, r=2.5)
    c.text(200, 91, "Saturated free energy (SFE)", 7.4, bold=True)
    for y, ample in ((106, True), (125, False)):
        c.line((150, y), (166, y), color=MUTED, dash=True)
        c.ax.add_patch(Polygon([(150, y - 3.3), (153.3, y), (150, y + 3.3), (146.7, y)],
                               closed=True, facecolor=FROZEN, edgecolor="none", zorder=6))
        c.text(158.3, y - 5.6, r"$d_m$", 7.2, color=MUTED)
        for dx, dy, radius in ((0, 0, 3.5), (8.2, -4.4, 2.5), (8.6, 4.6, 2.8)):
            c.circle(166 + dx, y + dy, radius if ample else 0.45 * radius)
        c.text(183, y, "High mass" if ample else "Low mass", 7.0, align="left")
        c.box(226, y - 2.4, 17, 4.8, fill=FROZEN, r=0, z=6)
        if not ample:
            c.box(243, y - 2.4, 11, 4.8, fill=PENALTY, r=0, z=6)
    c.text(200, 139, r"Penalty only if $\rho_m<\rho_0$", 7.0, color=PENALTY)


def layer_fusion(c, data, marker):
    c.panel("c", 278, 4, 126, 146, ("(c) Scale Calibration", "& Layer Fusion"))
    c.box(284, 36, 16, 104, fill=PROPOSED, edge="#2f2f2f", lw=0.55, r=1.6, z=3)
    c.text(292, 88, r"Q95 calibration   $\div\, c_m$", 7.3, color="white", bold=True, rotation=90)
    for (layer, y) in ((23, 38), (11, 75), (5, 112)):
        h = c.image(data[f"z_L{layer}_r672"], 306, y, 32, score=True, marker=marker)
        c.arrow((300.5, y + h / 2), (305.5, y + h / 2), color=MUTED, lw=0.6, tip=4.5)
        c.text(353, y + 8, f"L{layer}", 7.2, color=FROZEN if layer > 5 else MUTED, bold=True)
        c.text(353, y + 18, f"×{LAYER_WEIGHTS[layer]:g}", 7.4)
        c.line((364, y + h / 2), (379, 88), color=MUTED, lw=0.65)
    c.circle(385, 88, 5.6, fill="white", edge=INK, lw=0.75)
    c.line((382.2, 88), (387.8, 88), color=INK, lw=0.75, z=7)
    c.line((385, 85.2), (385, 90.8), color=INK, lw=0.75, z=7)
    c.text(352, 145, "672 px shown, same at each size", 6.3, color=MUTED)


def aggregation(c, data, stats, marker):
    c.panel("d", 416, 4, 120, 242, ("(d) Multi-Resolution", "Aggregation"))
    centers = (432.5, 461.5, 490.5, 519.5)
    for x, r in zip(centers, RESOLUTIONS):
        c.image(data[f"S_r{r}"], x - 12.5, 36, 25, score=True, marker=marker)
        c.text(x, 62.5, str(r), 6.9, color=SIZE_SHADES[672] if r == 672 else MUTED, bold=r == 672)
        c.line((x, 66.5), (x, 69.5), color="#9aa1a7", lw=0.6)
    c.line((centers[0], 69.5), (centers[-1], 69.5), color="#9aa1a7", lw=0.6)
    c.arrow((476, 69.5), (476, 75), color=MUTED, lw=0.6, tip=4.5)
    c.text(476, 81, "Sort scores at marked pixel", 7.0, bold=True)

    order = sorted(RESOLUTIONS, key=lambda r: stats["pixel_S"][str(r)])
    baseline = 120
    c.line((421, baseline), (531, baseline), color="#9aa1a7", lw=0.6)
    for x, r, weight in zip(centers, order, RANK_WEIGHTS):
        score = stats["pixel_S"][str(r)]
        height = 10 * score
        c.box(x - 7, baseline - height, 14, height, fill=SIZE_SHADES[r], edge="#2f2f2f", lw=0.45, r=0, z=5)
        c.text(x, baseline - height - 4.5, f"{score:.2f}", 6.8, bold=True)
        c.text(x, 126, str(r), 6.6, color=MUTED)
        c.text(x, 135.5, str(weight), 6.9, color="#b0601f", bold=True)
    c.text(476, 145, "Rényi weight by rank", 6.9, color="#b0601f")

    c.arrow((476, 150), (476, 157), color=MUTED, lw=0.6, tip=4.5)
    c.text(480.5, 153.2, "component fill", 6.3, color=MUTED, align="left")
    c.image(data["A_final"], 444, 158, 64, score=True, marker=marker, edge=INK)
    c.text(476, 219, "Anomaly map", 7.8, bold=True)
    c.text(476, 229, rf"$s={stats['image_score']:.4f}$", 8.4)
    c.text(476, 238.5, "top 1% mean", 6.4, color=MUTED)


def support_fitting(c, data, stats):
    edge, _ = STAGES["s"]
    c.box(4, 164, 400, 82, edge=edge, lw=1.0, r=4.5, z=0, dash=True)
    c.text(10, 172.5, "Normal support fitting (once)", 8.4, align="left", bold=True)
    c.image(data["support_0"], 11, 192, 26)
    c.image(data["support_1"], 40, 192, 26)
    c.text(38.5, 222.5, "Normal supports", 6.8, color=MUTED)
    c.arrow((68, 203), (76, 203), color=SUPPORT, tip=5)
    c.block(76, 195.5, 38, 15, "Frozen ViT", FROZEN, size=6.6)
    c.arrow((95, 210.5), (95, 219.5), color=SUPPORT, tip=4.5)
    c.block(76, 219.5, 38, 14, "Class gate", PROPOSED, size=6.6)
    c.arrow((114.5, 203), (124, 203), color=SUPPORT, tip=5)
    c.arrow((114.5, 226.5), (124, 226.5), color=SUPPORT, tip=5)

    c.box(124, 186, 72, 52, edge=edge, lw=0.65, r=2.5)
    c.text(160, 194.5, r"Banks $B_m$, temp. $\tau_m$", 6.9, bold=True)
    for dx, r in ((0, 5.2), (13, 3.6), (23.5, 2.2), (31.5, 1.2)):
        c.circle(140 + dx, 211, r)
    c.text(160, 228.5, r"prototype mass $\pi_k$", 6.6, color=MUTED)
    c.arrow((196.5, 203), (204, 203), color=SUPPORT, tip=5)

    hist = stats["lso_histograms"]["L23_r672"]
    edges = np.asarray(hist["edges"])
    density = np.asarray(hist["density"])
    xs = 206 + 60 * edges / edges[-1]
    ys = 214 - 21 * density / density.max()
    c.ax.stairs(ys, xs, baseline=214, fill=True, color="#cfe6dc", zorder=2)
    c.ax.stairs(ys, xs, baseline=214, color=SUPPORT, lw=0.55, zorder=3)
    qx = 206 + 60 * hist["q95"] / edges[-1]
    c.line((qx, 190), (qx, 214), color=PENALTY, lw=0.75, dash=True)
    c.text(qx + 2.5, 191.5, "Q95", 6.8, color=PENALTY, align="left", bold=True)
    c.text(236, 222.5, "LSO normal SFE", 6.8, color=MUTED)
    c.arrow((268, 203), (280, 203), color=SUPPORT, tip=5)
    c.box(280, 194, 24, 18, edge=edge, lw=0.75, r=2)
    c.text(292, 203.5, r"$c_m$", 9.4, color=SUPPORT)

    # Support statistics feed the matching stage and the calibration bar.
    c.arrow((175, 186), (175, 146.5), color=SUPPORT, dash=True, lw=0.85)
    c.text(179, 157, r"$B_m,\ \tau_m$, pose state", 6.9, color=SUPPORT, align="left")
    c.arrow((292, 194), (292, 140.5), color=SUPPORT, dash=True, lw=0.85)
    c.text(296, 157, r"$c_m$", 8.4, color=SUPPORT, align="left")

    # Legend.
    c.ax.add_patch(Polygon([(314, 183), (326, 183), (326, 180.5), (331, 185.5), (326, 190.5),
                            (326, 188), (314, 188)], closed=True, facecolor=FLOW, edgecolor="none", zorder=6))
    c.text(335, 185.5, "Query path", 6.8, align="left")
    c.arrow((314, 197.5), (331, 197.5), color=SUPPORT, dash=True, lw=0.85, tip=5)
    c.text(335, 197.5, "Support statistics", 6.8, align="left")
    c.box(316, 205.5, 13, 7, fill=FROZEN, edge="#2f2f2f", lw=0.45, r=1)
    c.text(335, 209, "Frozen backbone", 6.8, align="left")
    c.box(316, 216.5, 13, 7, fill=PROPOSED, edge="#2f2f2f", lw=0.45, r=1)
    c.text(335, 220, "ScopeAD operation", 6.8, align="left")
    c.ax.imshow(np.linspace(0, MAP_MAX, 256)[None, :], extent=(316, 358, 234.5, 229.5),
                origin="upper", aspect="auto", cmap="inferno", vmin=0, vmax=MAP_MAX, zorder=3)
    c.text(316, 240.5, "0", 6.3, color=MUTED, align="left")
    c.text(358, 240.5, r"$\geq 2$", 6.6, color=MUTED, align="right")
    c.text(362, 232, "Map score", 6.6, align="left")


def draw(data, stats):
    c = Canvas()
    marker = stats["marked_pixel_cache_xy"]
    observation_expansion(c, data, marker)
    support_views(c)
    layer_fusion(c, data, marker)
    aggregation(c, data, stats, marker)
    support_fitting(c, data, stats)
    c.chunky(122.5, 133.5, 88, r"$f_m$")
    c.chunky(266.5, 277.5, 88, r"$F_m$")
    c.chunky(392, 415.5, 88, r"$S_r$")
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
    base = args.output_dir / "fig_scopead_main_stage"
    meta = {"Title": "ScopeAD four-stage method overview", "Creator": "draw_overview.py"}
    for ext in ("pdf", "svg"):
        figure.savefig(base.with_suffix(f".{ext}"), dpi=360, metadata=meta)
    figure.savefig(base.with_suffix(".png"), dpi=360)
    plt.close(figure)
    print(f"Wrote {base.name}.pdf, .svg, and .png to {args.output_dir}")


if __name__ == "__main__":
    main()
