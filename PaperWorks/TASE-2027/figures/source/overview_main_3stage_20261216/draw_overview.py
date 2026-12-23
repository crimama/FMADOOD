"""Draw the three-stage ScopeAD overview that follows the revised Korean method section."""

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
W, H = 540, 262  # points at full two-column width
LAYERS = (5, 11, 23)
RESOLUTIONS = (448, 672, 896, 1120)
LAYER_WEIGHTS = {5: 0.125, 11: 0.5, 23: 0.5}
RANK_WEIGHTS = (Fraction(1, 16), Fraction(7, 48), Fraction(13, 48), Fraction(25, 48))
MAP_MAX = 2

INK = "#1c1c1c"
MUTED = "#55595d"
FLOW = "#2c708e"       # stage arrows and support fitting, as in the reference
QUERY = "#d6372e"      # query-only path, as in the reference
FROZEN = "#608bb2"
PROPOSED = "#ed9857"
MASS = "#3f8a6e"
PENALTY = "#c4532a"
STAGES = {
    "a": ("#5d7fa3", "#e1eaf3"),
    "b": ("#d98a45", "#fadfc5"),
    "c": ("#7a9e5c", "#e3edd8"),
}
LAYER_COLORS = {5: "#9aa3ab", 11: "#7fa2c4", 23: "#2f5f8c"}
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
    "svg.fonttype": "none", "svg.hashsalt": "scopead-main-3stage-20261216",
    "savefig.facecolor": "white",
})


class Canvas:
    def __init__(self):
        self.figure = plt.figure(figsize=(W / 72, H / 72), dpi=144)
        self.ax = self.figure.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(H, 0))
        self.ax.set_axis_off()

    def text(self, x, y, label, size=7.0, *, color=INK, align="center", bold=False, rotation=0):
        self.ax.text(x, y, label, va="center", ha=align, fontsize=size, color=color,
                     fontweight="bold" if bold else "normal", rotation=rotation, zorder=9)

    def box(self, x, y, w, h, *, fill="white", edge="none", lw=0.7, r=2.5, z=1, dash=False):
        self.ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", facecolor=fill,
            edgecolor=edge, linewidth=lw, linestyle=(0, (2.4, 1.8)) if dash else "-", zorder=z,
        ))

    def block(self, x, y, w, h, label, fill, *, size=6.8):
        self.box(x, y, w, h, fill=fill, edge="#2f2f2f", lw=0.55, r=1.6, z=3)
        self.text(x + w / 2, y + h / 2, label, size, color="white", bold=True)

    def line(self, *points, color=MUTED, lw=0.7, dash=False, z=4):
        xx, yy = zip(*points)
        self.ax.plot(xx, yy, color=color, lw=lw, ls=(0, (2.4, 1.8)) if dash else "-",
                     solid_capstyle="round", solid_joinstyle="round", zorder=z)

    def arrow(self, *points, color=FLOW, lw=0.8, dash=False, tip=5.5):
        if len(points) > 2:
            self.line(*points[:-1], color=color, lw=lw, dash=dash, z=6)
        self.ax.add_patch(FancyArrowPatch(
            points[-2], points[-1], arrowstyle="-|>", mutation_scale=tip, color=color, lw=lw,
            ls=(0, (2.4, 1.8)) if dash else "-", shrinkA=0, shrinkB=0, zorder=6,
        ))

    def chunky(self, x0, x1, y, label, *, label_y=None):
        head = 6.0
        shape = [(x0, y - 3), (x1 - head, y - 3), (x1 - head, y - 6.3), (x1, y),
                 (x1 - head, y + 6.3), (x1 - head, y + 3), (x0, y + 3)]
        self.ax.add_patch(Polygon(shape, closed=True, facecolor=FLOW, edgecolor="none", zorder=7))
        self.text((x0 + x1) / 2, y - 12 if label_y is None else label_y, label, 8.4, color=FLOW)

    def circle(self, x, y, r, *, fill=MASS, edge="none", lw=0.8, z=6):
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
            self.text(x + w / 2, y + 8.6 + 11 * i, label, 8.2, bold=True)


def pose_icon(c, x, y, angle, color, scale=1.0):
    shape = scale * np.array([[-4.5, -5], [-1, -5], [-1, 1.6], [4.5, 1.6], [4.5, 4.8], [-4.5, 4.8]])
    a = np.deg2rad(angle)
    xy = shape @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) + (x, y)
    c.ax.add_patch(Polygon(xy, closed=True, facecolor=color, edgecolor="none", zorder=5))


def bank_construction(c, data, marker):
    c.panel("a", 4, 4, 146, 238, ("(a) Multi-Observation", "Bank Construction"))

    c.image(data["support_1"], 12, 40, 26)
    c.image(data["support_0"], 8, 44, 26)
    c.text(21, 73, "Supports", 6.8, bold=True)
    c.image(data["rgb"], 8, 90, 26, marker=marker)
    c.text(21, 117, "Query", 6.8, bold=True, color=QUERY)
    c.arrow((38.5, 56), (45, 56), color=FLOW)
    c.arrow((34.5, 101), (45, 101), color=QUERY)

    c.box(45, 37, 40, 89, edge=FROZEN, lw=0.8, r=2.5, z=1)
    c.text(65, 44.5, "Frozen ViT", 6.8, bold=True)
    rows = {}
    for i, layer in enumerate(LAYERS):
        y = 52 + 24 * i
        rows[layer] = y + 6.5
        c.block(49, y, 32, 13, f"L{layer}", FROZEN, size=7.0)
        if i < 2:
            c.arrow((65, y + 13), (65, y + 24), color=FROZEN, lw=0.6, tip=4.5)
    c.text(65, 120, "4 input sizes", 5.9, color=MUTED)

    c.text(119, 44.5, r"12 banks $B_m$", 6.8, bold=True)
    for layer, y in rows.items():
        c.arrow((85.5, y), (93, y), color=FLOW, lw=0.65, tip=4.5)
        for j, x in enumerate((100, 113, 126, 139)):
            c.box(x - 5.5, y - 5.5, 11, 11, edge=MASS, lw=0.5, r=1, z=2)
            c.circle(x - 1.6, y + 0.6, 2.5)
            c.circle(x + 2.6, y - 2.3, 1.0)
            c.circle(x + 2.4, y + 2.8, 0.7)
    c.text(119, 120, r"prototype mass $\pi_k$", 6.2, color=MASS)

    edge = STAGES["b"][0]
    c.box(8, 132, 138, 106, edge=edge, lw=0.6, r=2.5)
    c.text(77, 140, "Pose-aware support views", 7.0, bold=True)
    for k, angle in enumerate((0, 45, 90, 135)):
        pose_icon(c, 20 + 13 * k, 158, angle, MASS if k == 0 else "#8fb8a7", scale=0.85)
    c.text(39.5, 172, "rotated supports", 6.0, color=MUTED)
    c.arrow((63, 158), (72, 158), color=FLOW, tip=4.5)
    c.block(72, 151, 66, 14, "Class gate", PROPOSED, size=6.8)
    c.text(105, 172, "open if poses vary", 6.0, color=MUTED)
    c.arrow((105, 176.5), (105, 184), color=FLOW, tip=4.5)

    c.text(77, 190, "Per-query selection", 6.6, bold=True, color=QUERY)
    for x, angle, label, color in ((32, 0, "Base", MASS), (77, 36, "+ Offset", MASS),
                                   (122, 126, "Drop", "#a9b0b6")):
        pose_icon(c, x, 206, angle, color)
        c.text(x, 220, label, 6.6, color=MASS if x < 115 else MUTED)
    c.line((116.5, 211.5), (127.5, 200.5), color=MUTED, lw=0.7, z=6)
    c.text(77, 230.5, r"pose mismatch $\Delta^q$ with the query", 5.9, color=QUERY)


def mass_matching(c):
    c.panel("b", 162, 4, 104, 238, ("(b) Mass-Weighted", "Free Energy Matching"))
    for top, ample in ((38, True), (106, False)):
        c.text(168, top + 7, "High local mass" if ample else "Low local mass", 7.0, bold=True, align="left")
        y = top + 24
        c.line((177, y), (206, y), color=MUTED, dash=True)
        c.ax.add_patch(Polygon([(177, y - 3.4), (180.4, y), (177, y + 3.4), (173.6, y)],
                               closed=True, facecolor=FROZEN, edgecolor="none", zorder=6))
        c.text(191.5, y - 6, r"$d_m$", 7.4, color=MUTED)
        for dx, dy, radius in ((0, 0, 5.0), (11, -6, 3.6), (11.5, 6.2, 4.0)):
            c.circle(206 + dx, y + dy, radius if ample else 0.42 * radius)
        c.text(244, y, r"$\rho_m\geq\rho_0$" if ample else r"$\rho_m<\rho_0$", 8.0)
        by = top + 47
        c.text(168, by, r"$F_m$", 8.0, align="left")
        c.box(184, by - 2.8, 36, 5.6, fill=FROZEN, r=0, z=6)
        if not ample:
            c.box(220, by - 2.8, 24, 5.6, fill=PENALTY, r=0, z=6)
            c.text(232, by - 9.5, "penalty", 6.3, color=PENALTY)
    c.line((168, 98), (260, 98), color="#d6c4b2", lw=0.5)
    c.line((168, 170), (260, 170), color="#d6c4b2", lw=0.5)
    c.text(214, 185, "same nearest distance,", 6.3, color=MUTED)
    c.text(214, 193.5, "different neighbor mass", 6.3, color=MUTED)
    c.text(214, 208, r"$F_m=d_m$", 8.2)
    c.text(214, 220, r"$+\,\tau_m\,[\log\rho_0-\log\rho_m]_+$", 8.2)
    c.text(214, 233, r"12 energy maps $F_m$", 6.4, color=MUTED)


def tail_plot(c, stats, x0, y0, w, h, *, aligned):
    xmax = 1.7 if aligned else 0.56
    c.line((x0, y0 + h), (x0 + w, y0 + h), color="#8b9197", lw=0.5)
    for layer in LAYERS:
        hist = stats["lso_histograms"][f"L{layer}_r672"]
        edges = np.asarray(hist["edges"]) / (hist["q95"] if aligned else 1)
        density = np.asarray(hist["density"])
        keep = int(np.searchsorted(edges, xmax, side="right")) - 1
        xs = x0 + w * edges[:keep + 1] / xmax
        ys = y0 + h - h * density[:keep] / density.max()
        c.ax.stairs(ys, xs, baseline=y0 + h, color=LAYER_COLORS[layer], lw=0.75, zorder=4)
        if not aligned:
            qx = x0 + w * hist["q95"] / xmax
            c.line((qx, y0 + 4), (qx, y0 + h), color=LAYER_COLORS[layer], lw=0.7, dash=True, z=5)
    if aligned:
        qx = x0 + w / xmax
        c.line((qx, y0 + 2), (qx, y0 + h), color=PENALTY, lw=0.8, dash=True, z=5)
        c.text(qx + 2, y0 + 4, "1", 7.2, color=PENALTY, align="left", bold=True)


def integration(c, data, stats, marker):
    c.panel("c", 278, 4, 258, 238, ("(c) Normal-Tail Scale Alignment", "& Multi-Scale Integration"))
    centre = 110.5

    # Q95 tail alignment.
    c.text(314, 42, "Q95 tail alignment", 7.0, bold=True)
    tail_plot(c, stats, 286, 52, 56, 32, aligned=False)
    c.text(314, 90, "normal SFE (LSO)", 5.9, color=MUTED)
    c.arrow((314, 94), (314, 103.5), color=FLOW, tip=4.5)
    c.text(318, 98.5, r"$c_m$", 7.4, color=FLOW, align="left")
    c.block(292, 103.5, 44, 14, "", PROPOSED)
    c.text(314, 110.5, r"$z_m=F_m/c_m$", 7.6, color="white")
    c.arrow((314, 117.5), (314, 126), color=MUTED, lw=0.6, tip=4.5)
    tail_plot(c, stats, 286, 130, 56, 32, aligned=True)
    c.text(314, 168, "tails aligned at 1", 5.9, color=MUTED)
    for k, layer in enumerate(LAYERS):
        c.text(294 + 20 * k, 178, f"L{layer}", 6.4, color=LAYER_COLORS[layer], bold=True)
    c.arrow((278.5, centre), (292, centre), color=FLOW, lw=0.9, tip=5)

    # Asymmetric layer fusion at the 672 px example.
    c.text(378, 42, "Asymmetric", 7.0, bold=True)
    c.text(378, 51, "layer fusion", 7.0, bold=True)
    for layer, top in ((23, 63), (11, 99), (5, 135)):
        h = c.image(data[f"z_L{layer}_r672"], 349, top, 28, score=True, marker=marker)
        mid = top + h / 2
        c.arrow((336.5, centre), (349, mid), color=MUTED, lw=0.55, tip=4)
        c.text(390, mid - 5, f"L{layer}", 6.6, color=LAYER_COLORS[layer], bold=True)
        c.text(390, mid + 5, f"×{LAYER_WEIGHTS[layer]:g}", 6.8)
        c.line((401.5, mid), (406.5, centre), color=MUTED, lw=0.6)
    c.circle(410.5, centre, 4.1, fill="white", edge=INK, lw=0.7)
    c.line((408.3, centre), (412.7, centre), color=INK, lw=0.7, z=7)
    c.line((410.5, centre - 2.2), (410.5, centre + 2.2), color=INK, lw=0.7, z=7)
    c.text(378, 168, r"$S_{672}$ shown,", 6.2, color=MUTED)
    c.text(378, 177, "same for 4 sizes", 6.2, color=MUTED)
    c.arrow((414.6, centre), (421, centre), color=MUTED, lw=0.6, tip=4)

    # Rényi rank aggregation and region post-processing.
    c.text(476, 42, "Rényi rank aggregation", 7.0, bold=True)
    centers = (434.5, 461.5, 488.5, 515.5)
    for x, r in zip(centers, RESOLUTIONS):
        c.image(data[f"S_r{r}"], x - 12, 50, 24, score=True, marker=marker)
        c.text(x, 75.5, str(r), 6.3, color=SIZE_SHADES[672] if r == 672 else MUTED, bold=r == 672)
        c.line((x, 79.5), (x, 82.5), color="#9aa1a7", lw=0.6)
    c.line((centers[0], 82.5), (centers[-1], 82.5), color="#9aa1a7", lw=0.6)
    c.arrow((475, 82.5), (475, 88), color=MUTED, lw=0.6, tip=4)
    c.text(475, 93.5, "sort scores at marked pixel", 6.3, bold=True)

    order = sorted(RESOLUTIONS, key=lambda r: stats["pixel_S"][str(r)])
    baseline = 133
    c.line((424, baseline), (527, baseline), color="#9aa1a7", lw=0.6)
    for x, r, weight in zip(centers, order, RANK_WEIGHTS):
        score = stats["pixel_S"][str(r)]
        height = 10 * score
        c.box(x - 6.5, baseline - height, 13, height, fill=SIZE_SHADES[r], edge="#2f2f2f", lw=0.45, r=0, z=5)
        c.text(x, baseline - height - 4.3, f"{score:.2f}", 6.4, bold=True)
        c.text(x, 139, str(r), 6.2, color=MUTED)
        c.text(x, 148, str(weight), 6.6, color="#b0601f", bold=True)
    c.text(475, 157, "weight by rank", 6.3, color="#b0601f")
    c.arrow((475, 161), (475, 168), color=MUTED, lw=0.6, tip=4)
    c.text(479, 164.5, "region fill", 5.9, color=MUTED, align="left")
    c.image(data["A_final"], 447, 169, 56, score=True, marker=marker, edge=INK)
    c.text(475, 223, "Anomaly map", 7.2, bold=True)
    c.text(475, 233.5, rf"$s={stats['image_score']:.4f}$  (top 1%)", 7.0)


def legend(c):
    y = 253
    x = 8
    c.arrow((x, y), (x + 15, y), color=FLOW, lw=0.9, tip=5)
    c.text(x + 19, y, "Support fitting (once)", 6.6, align="left")
    x += 104
    c.arrow((x, y), (x + 15, y), color=QUERY, lw=0.9, tip=5)
    c.text(x + 19, y, "Query inference", 6.6, align="left")
    x += 84
    c.box(x, y - 3.5, 12, 7, fill=FROZEN, edge="#2f2f2f", lw=0.45, r=1)
    c.text(x + 16, y, "Frozen backbone", 6.6, align="left")
    x += 76
    c.box(x, y - 3.5, 12, 7, fill=PROPOSED, edge="#2f2f2f", lw=0.45, r=1)
    c.text(x + 16, y, "ScopeAD operation", 6.6, align="left")
    x += 84
    c.ax.add_patch(Polygon([(x, y - 3.4), (x + 3.4, y), (x, y + 3.4), (x - 3.4, y)],
                           closed=True, facecolor=FROZEN, edgecolor="none", zorder=6))
    c.circle(x + 10, y, 3.0)
    c.text(x + 17, y, "query patch, prototype", 6.6, align="left")
    x += 92
    c.ax.imshow(np.linspace(0, MAP_MAX, 256)[None, :], extent=(x, x + 36, y + 2.5, y - 2.5),
                origin="upper", aspect="auto", cmap="inferno", vmin=0, vmax=MAP_MAX, zorder=3)
    c.text(x + 40, y, r"score 0 to $\geq 2$", 6.6, align="left")


def draw(data, stats):
    c = Canvas()
    marker = stats["marked_pixel_cache_xy"]
    bank_construction(c, data, marker)
    mass_matching(c)
    integration(c, data, stats, marker)
    c.chunky(150.5, 161.5, 82, "", label_y=70)
    c.text(156, 63, r"$f_m$", 8.0, color=FLOW)
    c.text(156, 72, r"$B_m$", 8.0, color=FLOW)
    c.chunky(146.5, 161.5, 206, "", label_y=194)
    c.text(155.5, 195, r"$o_{i,v}$", 7.6, color=FLOW)
    c.chunky(266.5, 277.5, 110.5, r"$F_m$")
    legend(c)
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
    base = args.output_dir / "fig_scopead_main_3stage"
    meta = {"Title": "ScopeAD three-stage method overview", "Creator": "draw_overview.py"}
    for ext in ("pdf", "svg"):
        figure.savefig(base.with_suffix(f".{ext}"), dpi=360, metadata=meta)
    figure.savefig(base.with_suffix(".png"), dpi=360)
    plt.close(figure)
    print(f"Wrote {base.name}.pdf, .svg, and .png to {args.output_dir}")


if __name__ == "__main__":
    main()
