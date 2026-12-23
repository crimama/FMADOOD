"""Draw a standalone ScopeAD method figure from the Korean manuscript's walnut example."""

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
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle


HERE = Path(__file__).resolve().parent
SAMPLE = "walnuts_s02_006_shift_2"
WIDTH, HEIGHT = 528, 266  # physical points at full width
LAYERS = (5, 11, 23)
RESOLUTIONS = (448, 672, 896, 1120)
LAYER_WEIGHTS = (0.125, 0.5, 0.5)
RANK_WEIGHTS = (Fraction(1, 16), Fraction(7, 48), Fraction(13, 48), Fraction(25, 48))
INK = "#202a32"
GRAY = "#526270"
RULE = "#c0ccd4"
TEAL = "#296e61"
TEAL_PALE = "#e0efe9"
BLUE = "#2e608c"
BLUE_PALE = "#e0eaf3"
AMBER = "#b96325"
SCALE_COLORS = {448: "#4d77a3", 672: "#294f78", 896: "#6287ac", 1120: "#7896b1"}
COLOR_MAX = 2.0


def serif_family():
    family = "Times New Roman"
    try:
        for style in ("Regular", "Bold"):
            path = subprocess.check_output(
                ["fc-match", "-f", "%{file}", f"{family}:style={style}"], text=True,
            ).strip()
            if font_manager.FontProperties(fname=path).get_name() != family:
                break
            font_manager.fontManager.addfont(path)
        else:
            return family
    except (OSError, RuntimeError, subprocess.CalledProcessError):
        pass
    return "STIXGeneral"


plt.rcParams.update(
    {
        "font.family": serif_family(),
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": "scopead-main-20261216",
        "savefig.facecolor": "white",
    }
)


class Drawing:
    def __init__(self):
        self.figure = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72), dpi=144)
        self.ax = self.figure.add_axes([0, 0, 1, 1], xlim=(0, WIDTH), ylim=(HEIGHT, 0))
        self.ax.set_axis_off()

    def text(self, x, y, text, size=8.4, *, color=INK, align="center", bold=False):
        return self.ax.text(
            x, y, text, color=color, fontsize=size, ha=align, va="center",
            fontweight="bold" if bold else "normal", zorder=8,
        )

    def box(self, x, y, w, h, *, fill="white", edge=RULE, lw=0.6, radius=0, z=1):
        if radius:
            patch = FancyBboxPatch(
                (x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}",
                fc=fill, ec=edge, lw=lw, zorder=z,
            )
        else:
            patch = Rectangle((x, y), w, h, fc=fill, ec=edge, lw=lw, zorder=z)
        self.ax.add_patch(patch)

    def panel(self, x, y, w, h, title, *, fill="#f7f9fb"):
        self.box(x, y, w, h, fill=fill, edge="none", lw=0, radius=4, z=0)
        self.text(x + 6, y + 12, title, 10.0, align="left", bold=True)

    def line(self, *points, color=GRAY, lw=0.68, dash=False, z=3):
        x, y = zip(*points)
        self.ax.plot(
            x, y, color=color, lw=lw, ls=(0, (2.4, 1.9)) if dash else "-",
            solid_capstyle="round", solid_joinstyle="round", zorder=z,
        )

    def arrow(self, *points, color=GRAY, lw=0.75, dash=False, z=4):
        if len(points) > 2:
            self.line(*points[:-1], color=color, lw=lw, dash=dash, z=z)
        self.ax.add_patch(
            FancyArrowPatch(
                points[-2], points[-1], arrowstyle="-|>", mutation_scale=7,
                color=color, linewidth=lw, linestyle=(0, (2.4, 1.9)) if dash else "-",
                shrinkA=0, shrinkB=0, zorder=z,
            )
        )

    def circle(self, x, y, r, *, fill=TEAL, edge="none", lw=0.75, z=5):
        patch = Circle((x, y), r, fc=fill, ec=edge, lw=lw, zorder=z)
        self.ax.add_patch(patch)
        return patch

    def image(self, data, x, y, w, *, score=False, marker=None, border=RULE):
        rows, cols = data.shape[:2]
        height = w * rows / cols
        style = {"cmap": "inferno", "vmin": 0, "vmax": COLOR_MAX} if score else {}
        self.ax.imshow(
            data, extent=(x, x + w, y + height, y), origin="upper",
            interpolation="none", zorder=2, **style,
        )
        self.box(x, y, w, height, fill="none", edge=border, lw=0.6, z=3)
        if marker is not None:
            px, py = marker
            ring = self.circle(
                x + (px + 0.5) * w / cols, y + (py + 0.5) * height / rows,
                max(2.1, w * 0.067), fill="none", edge="white", lw=0.88, z=6,
            )
            ring.set_path_effects([effects.Stroke(linewidth=1.65, foreground="#282633"), effects.Normal()])
        return height

    def encoder(self, x, y, w=48, h=20):
        self.box(x, y, w, h, fill="white", edge=RULE, radius=2.5)
        self.text(x + w / 2, y + h / 2, "Frozen ViT", 8.2, bold=True)


def draw_reference(c, data, stats):
    c.panel(11, 9, 314, 79, "(a) Fit normal references", fill="#f0f7f4")
    c.image(data["support_0"], 16, 34, 23)
    c.image(data["support_1"], 42, 34, 23)
    c.text(40.5, 63, "Normal supports", 8.0)
    c.arrow((67, 44), (75, 44))
    c.encoder(76, 34)

    # Base tokens feed the banks directly. Support comparisons gate rotations.
    c.line((124, 44), (131, 44), (131, 53))
    c.arrow((100, 54), (100, 65), color=TEAL)
    c.box(75, 65, 50, 13, fill=TEAL_PALE, edge="none", radius=2)
    c.text(100, 71.5, "Class gate", 7.8, color=TEAL)
    c.line((125, 71.5), (131, 71.5), (131, 53), color=TEAL)
    c.arrow((131, 53), (139, 53))

    # Each layer has its own prototypes. Rows share patch cells within a resolution.
    c.box(139, 28, 99, 40.5, fill="white", edge="#bacfc7", radius=2.1)
    for column, resolution in enumerate(RESOLUTIONS):
        x = 168 + 20 * column
        c.text(x, 33.5, str(resolution), 7.5, color=GRAY)
        for row, layer in enumerate(LAYERS):
            y = 43 + 10 * row
            if column == 0:
                c.text(147, y, f"L{layer}", 7.5, color=GRAY)
            c.box(x - 7.5, y - 2.9, 15, 5.8, fill=TEAL_PALE, edge=TEAL, lw=0.5, radius=0.7)
    c.text(198, 75, "12 banks with prototype mass", 8.0)
    c.arrow((239, 52), (249, 52))

    hist = stats["lso_histograms"]["L23_r672"]
    edges = np.asarray(hist["edges"])
    density = np.asarray(hist["density"])
    left, span, baseline = 251.5, 65.5, 61.0
    hist_x = left + span * edges / edges[-1]
    hist_y = baseline - 24 * density / density.max()
    c.ax.stairs(hist_y, hist_x, baseline=baseline, color=TEAL_PALE, fill=True, zorder=2)
    c.ax.stairs(hist_y, hist_x, baseline=baseline, color=TEAL, lw=0.6, zorder=3)
    q95_x = left + span * hist["q95"] / edges[-1]
    c.line((q95_x, 35), (q95_x, 62), color=TEAL, dash=True)
    c.text(q95_x + 3, 36.5, "Q95", 7.9, color=TEAL, align="left", bold=True)
    c.text(284, 70, "Normal SFE · LSO", 8.0)
    c.text(284, 80, "L23 at 672 px", 7.5, color=GRAY)


def pose_icon(c, x, y, degrees, color):
    shape = np.array([[-4.6, -5.2], [-1.3, -5.2], [-1.3, 1.5], [4.7, 1.5], [4.7, 4.8], [-4.6, 4.8]])
    a = np.deg2rad(degrees)
    points = shape @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) + (x, y)
    c.ax.add_patch(Polygon(points, closed=True, fc=color, ec="none", zorder=5))


def draw_matching(c, data, marker):
    c.panel(11, 99, 185, 158, "(b) Pose and SFE matching")
    c.image(data["rgb"], 17, 124.5, 37, marker=marker)
    c.text(35.5, 162.0, "Query", 8.2, bold=True)
    c.arrow((55.5, 141.5), (62.5, 141.5), color=BLUE)
    c.encoder(63, 131.5, 46)
    c.arrow((109, 141.5), (116, 141.5), color=BLUE)

    c.box(116, 122.5, 74, 41, fill="white", edge=RULE, radius=2.5)
    c.text(151, 129.3, "Select support views", 7.9, bold=True)
    for x, angle, name, color in (
        (127, 0, "Base", TEAL), (153, 37, "+ Offset", TEAL), (178, 126, "Drop", "#abb6bd"),
    ):
        pose_icon(c, x, 143.8, angle, color)
        c.text(x, 156.5, name, 7.5, color=GRAY if x == 178 else TEAL)
    c.line((172.5, 149.6), (184.2, 137.6), color=GRAY, lw=0.8, z=6)

    # The query tokens and the selected support views both enter the matcher.
    c.line((86, 151.5), (86, 168), (153, 168), color=BLUE)
    c.arrow((153, 163.5), (153, 175), color=BLUE)
    c.box(17, 175, 173, 75, fill="white", edge=RULE, radius=3)
    c.text(23, 184, "Saturated free energy", 8.7, align="left", bold=True)
    c.text(183, 184, "Schematic", 7.3, align="right", color=GRAY)

    for y, high_mass in ((202, True), (228, False)):
        c.line((29, y), (54, y), color=GRAY, dash=True)
        c.ax.add_patch(Polygon(
            [(29, y - 3.9), (32.9, y), (29, y + 3.9), (25.1, y)],
            closed=True, fc=BLUE, ec="none", zorder=5,
        ))
        c.text(40, y - 5.5, r"$d_m$", 7.5, color=GRAY)
        for dx, dy, radius in ((0, 0, 4.7), (11, -5.4, 3.4), (12, 5.4, 3.7)):
            c.circle(54 + dx, y + dy, radius if high_mass else 0.45 * radius)
        c.text(78, y - 2.6, "High mass" if high_mass else "Low mass", 8.1, align="left", bold=True)
        c.text(78, y + 6, r"$\rho_m\geq\rho_0$" if high_mass else r"$\rho_m<\rho_0$", 8.2, align="left", color=GRAY)
        c.box(119, y - 3.5, 35, 7, fill=BLUE, edge="none", z=5)
        if not high_mass:
            c.box(154, y - 3.5, 24, 7, fill=AMBER, edge="none", z=5)
            c.text(165.5, y + 8.4, "Penalty", 7.4, color=AMBER)

    c.text(26, 244, r"$F_m=d_m+\tau_m\,\max\{0,\ \log\rho_0-\log\rho_m\}$", 8.6, align="left")


def draw_layer_fusion(c, data, marker):
    c.panel(203, 99, 122, 158, "(c) Layer fusion")
    c.box(216, 124, 96, 21, fill=TEAL_PALE, edge="none", radius=2.5)
    c.text(264, 129.9, "Q95 calibration", 7.8, bold=True, color=TEAL)
    c.text(264, 139, r"$z_m=F_m/c_m$", 9.2)

    centers = (224, 264, 304)
    c.line((264, 145), (264, 149))
    c.line((224, 149), (304, 149))
    for xc, layer, weight in zip(centers, LAYERS, LAYER_WEIGHTS):
        c.arrow((xc, 149), (xc, 153), lw=0.62)
        c.text(xc, 158.5, f"L{layer}", 7.8, color=GRAY if layer == 5 else BLUE, bold=True)
        h = c.image(data[f"z_L{layer}_r672"], xc - 15.6, 164, 31.2, score=True, marker=marker)
        shade = GRAY if layer == 5 else BLUE
        c.line((xc, 164 + h), (xc, 195), color=shade, lw=0.6)
        c.text(xc, 200, f"×{weight:g}", 8.4, color=shade)
        c.line((xc, 205), (xc, 211), color=shade, lw=0.6)
    c.line((224, 211), (304, 211), color=BLUE)
    c.arrow((264, 211), (264, 215), color=BLUE)
    c.circle(264, 222, 6.5, fill="white", edge=BLUE)
    c.line((261, 222), (267, 222), color=BLUE, lw=0.8, z=6)
    c.line((264, 219), (264, 225), color=BLUE, lw=0.8, z=6)
    c.text(264, 237, "Per resolution · 672 px shown", 7.9, color=GRAY)

    c.text(209, 250, "Map score", 7.5, align="left", color=GRAY)
    c.text(250, 250, "0", 7.5, align="right", color=GRAY)
    c.ax.imshow(
        np.linspace(0, COLOR_MAX, 256)[None, :], extent=(254, 298, 252, 248),
        origin="upper", aspect="auto", cmap="inferno", vmin=0, vmax=COLOR_MAX, zorder=3,
    )
    c.text(302, 250, r"$\geq 2$", 7.5, align="left", color=GRAY)


def draw_aggregation(c, data, stats, marker):
    c.panel(337, 9, 180, 248, "(d) Rényi rank aggregation", fill="#f1f6fa")
    c.text(427, 35, "Resize to query grid", 8.3, color=GRAY)

    centers = (363.2, 405.7, 448.2, 490.7)
    order = sorted(RESOLUTIONS, key=lambda r: stats["pixel_S"][str(r)])
    for xc, resolution in zip(centers, RESOLUTIONS):
        c.image(data[f"S_r{resolution}"], xc - 19.25, 45, 38.5, score=True, marker=marker)
        c.box(xc - 13.5, 82.9, 3.6, 3.6, fill=SCALE_COLORS[resolution], edge="none", z=5)
        c.text(xc + 2.8, 84.7, str(resolution), 7.9)
        c.line((xc, 90), (xc, 96), color=RULE)
    c.line((centers[0], 96), (centers[-1], 96), color=RULE)
    c.arrow((427, 96), (427, 102))
    c.text(427, 109, "Sort scores at each pixel", 8.8, bold=True)

    # Heights encode measured scores. The fractions under them are rank weights.
    baseline = 149.5
    c.line((347, baseline), (507, baseline), color=RULE, lw=0.6)
    for xc, resolution, weight in zip(centers, order, RANK_WEIGHTS):
        score = stats["pixel_S"][str(resolution)]
        height = 16.0 * score
        c.box(xc - 10, baseline - height, 20, height, fill=SCALE_COLORS[resolution], edge="none", z=5)
        c.text(xc, baseline - height - 5.3, f"{score:.2f}", 7.8, bold=True)
        c.text(xc, 155.7, str(resolution), 7.8, color=GRAY)
        c.text(xc, 165.8, str(weight), 8.5, color=BLUE)

    c.text(347, 174.8, "Weight by rank", 7.7, align="left", color=BLUE)
    c.arrow((427, 172), (427, 176), (411, 176), (411, 179), color=BLUE)
    c.box(371, 179, 80, 12, fill=BLUE_PALE, edge="none", radius=2)
    c.text(411, 185, "Component max fill", 7.7, bold=True)
    c.arrow((411, 191), (411, 194), color=BLUE)

    c.image(data["A_final"], 379, 194, 64, score=True, marker=marker, border=INK)
    c.text(411, 253.5, "Anomaly map", 8.2, bold=True)
    c.arrow((444, 221), (458, 221), color=BLUE)
    c.box(458, 207, 52, 31, fill="white", edge=RULE, radius=2.5)
    c.text(484, 213.5, "Image score", 8.0, bold=True)
    c.text(484, 223.4, rf"$s={stats['image_score']:.4f}$", 9.0)
    c.text(484, 232.5, "Top 1% mean", 7.4, color=GRAY)


def draw(data, stats):
    canvas = Drawing()
    marker = stats["marked_pixel_cache_xy"]
    draw_reference(canvas, data, stats)
    draw_matching(canvas, data, marker)
    draw_layer_fusion(canvas, data, marker)
    draw_aggregation(canvas, data, stats, marker)

    # Transfer only fitted support state. Solid connectors carry query quantities.
    canvas.arrow((178, 81), (178, 122.5), color=TEAL, dash=True)
    canvas.text(174, 93, "Pose state", 7.7, align="right", color=TEAL)
    canvas.arrow((194, 81), (194, 193), (190, 193), color=TEAL, dash=True)
    canvas.text(198, 93, r"$B_m,\ \tau_m$", 8.3, align="left", color=TEAL)
    canvas.arrow((303, 85), (303, 124), color=TEAL, dash=True)
    canvas.text(310.3, 93, r"$c_m$", 8.6, color=TEAL)
    canvas.arrow((190, 206), (199.5, 206), (199.5, 134.5), (216, 134.5), color=BLUE)
    canvas.text(207.5, 128.5, r"$F_m$", 8.3, color=BLUE)
    canvas.arrow((271, 222), (330.5, 222), (330.5, 35), (381, 35), color=BLUE)
    canvas.text(298, 228.5, r"All $S_r$", 8.2, color=BLUE)
    canvas.ax.set_aspect("auto")
    return canvas.figure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=HERE.parent / "overview_v3")
    parser.add_argument("--output-dir", type=Path, default=HERE)
    args = parser.parse_args()
    stats = json.loads((args.cache_dir / f"{SAMPLE}_stats.json").read_text(encoding="utf-8"))
    with np.load(args.cache_dir / f"{SAMPLE}_cache.npz", allow_pickle=False) as data:
        figure = draw(data, stats)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    base = args.output_dir / "fig_scopead_main"
    metadata = {"Title": "ScopeAD method overview", "Creator": "draw_overview.py"}
    figure.savefig(base.with_suffix(".pdf"), dpi=360, metadata=metadata)
    figure.savefig(base.with_suffix(".svg"), dpi=360, metadata=metadata)
    figure.savefig(base.with_suffix(".png"), dpi=360)
    plt.close(figure)
    print(f"Wrote {base.name}.pdf, .svg, and .png to {args.output_dir}")


if __name__ == "__main__":
    main()
