#!/usr/bin/env python3
"""Render T-ASE Figure 2 from the bundled FP16 capture subset, without inference.

Run with Python and Matplotlib, NumPy, Pillow, and Lato installed:
    python3 scripts/draw_overview_v5.py
"""

from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import Circle, FancyBboxPatch, PathPatch, Polygon, Rectangle
from matplotlib.path import Path as PlotPath
from matplotlib.transforms import Affine2D
from PIL import Image


FIGURES = Path(__file__).resolve().parents[1] / "figures"
ASSETS = FIGURES / "source" / "overview_v5"
NAME = "fig_scopead_overview_v5"
WIDTH, HEIGHT = 516, 245

INK, SLATE, STROKE = "#14253A", "#47596D", "#BBC7D0"
TEAL, TEAL_LIGHT, FIT_BG = "#176E64", "#DDF0EA", "#F1F8F6"
ROSE, ROSE_LIGHT = "#9B3653", "#F9EDF2"
BLUE_LIGHT, INSET, WHITE = "#EAF0F7", "#F5F7FA", "#FFFFFF"
LAYER_COLORS = ("#A85021", "#346B9D", "#414F99")
LAYER_FILLS = ("#F9E9DA", "#E3EFFA", "#E9EAF8")
SCALE_COLORS = ("#485FA0", "#963D59", "#167369", "#646B7C")
RESOLUTIONS = (448, 672, 896, 1120)
WEIGHTS = np.array([3, 7, 13, 25]) / 48
WEIGHT_LABELS = ("1/16", "7/48", "13/48", "25/48")

mpl.rcParams.update({
    "font.family": "Lato", "font.size": 8, "mathtext.fontset": "stix",
    "pdf.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": "scopead-tase-v5",
})


def register_lato():
    """Use the installed faces even when Matplotlib's font cache predates them."""
    faces = {"Lato-Regular.ttf", "Lato-Bold.ttf"}
    for font in sorted(font_manager.findSystemFonts()):
        if Path(font).name in faces:
            font_manager.fontManager.addfont(font)
    font_manager.findfont(font_manager.FontProperties(family="Lato"), fallback_to_default=False)


class Overview:
    def __init__(self):
        register_lato()
        self.fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72), dpi=144)
        self.ax = self.fig.add_axes((0, 0, 1, 1))
        self.ax.set(xlim=(0, WIDTH), ylim=(HEIGHT, 0), aspect="equal")
        self.ax.axis("off")

    def text(self, x, y, value, size=8, *, color=INK, align="left", bold=False):
        return self.ax.text(x, y, value, ha=align, va="center", fontsize=size,
                            weight="bold" if bold else "normal", color=color, zorder=10)

    def box(self, x, y, w, h, *, fill=WHITE, edge="none", lw=.6, rounding=2.5, z=1):
        self.ax.add_patch(FancyBboxPatch((x, y), w, h,
                          boxstyle=f"round,pad=0,rounding_size={rounding}",
                          facecolor=fill, edgecolor=edge, linewidth=lw, zorder=z))

    def line(self, points, *, color=STROKE, lw=.7, dash=False, z=4):
        self.ax.plot(*zip(*points), color=color, lw=lw, ls=(0, (2.1, 2.1)) if dash else "-",
                     solid_capstyle="round", solid_joinstyle="round", zorder=z)

    def polygon(self, points, *, fill, edge="none", lw=.7, z=7):
        self.ax.add_patch(Polygon(points, facecolor=fill, edgecolor=edge, linewidth=lw, zorder=z))

    def arrow(self, *points, color=INK, lw=.9, head=3.8, dash=False, z=5):
        points = np.array(points, dtype=float)
        tip = points[-1]
        direction = tip - points[-2]
        direction /= np.linalg.norm(direction)
        stem = tip - direction * head * .84
        normal = np.array([-direction[1], direction[0]]) * (head * .46)
        self.line([*points[:-1], stem], color=color, lw=lw, dash=dash, z=z)
        self.polygon([tip, stem + normal, stem - normal], fill=color, z=z)

    def circle(self, x, y, r, *, fill, edge="none", lw=.7, z=7):
        self.ax.add_patch(Circle((x, y), r, facecolor=fill, edgecolor=edge, linewidth=lw, zorder=z))

    def image(self, data, x, y, w, *, marker=None, z=3, **kwargs):
        h = w * data.shape[0] / data.shape[1]
        artist = self.ax.imshow(data, extent=(x, x + w, y + h, y), interpolation="antialiased",
                                zorder=z, **kwargs)
        artist.set_clip_path(Polygon([(x, y), (x + w, y), (x + w, y + h), (x, y + h)],
                                     transform=self.ax.transData))
        self.ax.add_patch(Rectangle((x, y), w, h, fc="none", ec=WHITE, lw=.75, zorder=z + .1))
        if marker is not None:
            mx, my = x + marker[0] * w, y + marker[1] * h
            self.circle(mx, my, 3.55, fill="none", edge=INK, lw=1.75)
            self.circle(mx, my, 3.55, fill="none", edge=WHITE, lw=1.1, z=8)
        return h

    def title(self, x, y, letter, name):
        self.text(x, y, f"({letter})", 10.5, bold=True)
        self.text(x + 19, y, name, 10.5, bold=True)

    def encoder(self, x, y):
        self.box(x, y, 55, 24, fill=WHITE, edge=STROKE)
        self.text(x + 27.5, y + 7.4, "DINOv2", 9, align="center", bold=True)
        self.text(x + 27.5, y + 17.3, "Frozen ViT-L/14", 7.1, align="center", color=SLATE)

    def view(self, x, y, angle, *, rotated):
        rotate = Affine2D().rotate_deg_around(x, y, angle) + self.ax.transData
        self.ax.add_patch(Rectangle((x - 5.7, y - 6.7), 11.4, 13.4, transform=rotate,
                                    fc=WHITE if rotated else TEAL_LIGHT, ec=TEAL,
                                    ls=(0, (1.8, 1.2)) if rotated else "-", lw=.75, zorder=4))
        self.ax.add_patch(Polygon([(x, y - 4.1), (x + 2.5, y - 1), (x + .7, y - 1),
                                   (x + .7, y + 3.1), (x - .7, y + 3.1),
                                   (x - .7, y - 1), (x - 2.5, y - 1)],
                                  transform=rotate, fc=TEAL, ec="none", zorder=5))

    def support(self, supports):
        self.box(8, 7, 500, 75, fill=FIT_BG)
        self.title(15, 17.5, "a", "Fit the normal reference")
        self.text(501, 17.5, "ONCE PER SUPPORT SET", 7.5, color=TEAL, align="right", bold=True)

        self.image(supports[1], 21, 32, 35)
        self.image(supports[0], 16, 37, 35, z=4)
        self.text(16, 71, "Normal support", 8, color=TEAL, bold=True)
        self.arrow((61, 49), (76, 49), color=TEAL)
        self.encoder(80, 37)
        self.arrow((138, 49), (152, 49), color=TEAL)

        self.text(156, 33, "Gate support rotations", 8.4, bold=True)
        self.view(165, 49, 0, rotated=False)
        self.text(179, 49, "+", 9.5, align="center", color=TEAL)
        self.view(196, 49, 42, rotated=True)
        self.view(215, 49, -74, rotated=True)
        self.text(156, 67.5, "Canonical + gated views", 7.2, color=TEAL)
        self.arrow((229, 49), (242, 49), color=TEAL)

        self.text(247, 33, "Build prototypes", 8.4, bold=True)
        cell_colors = ("#89ABCB", "#F1B889", "#7BB8A7")
        memberships = ((0, 0, 2, 1), (0, 2, 0, 1), (1, 0, 2, 0))
        for i, row in enumerate(memberships):
            for j, cluster in enumerate(row):
                self.box(247 + 5.05 * j, 41 + 5.05 * i, 4.65, 4.65,
                         fill=cell_colors[cluster], rounding=.25)
        self.arrow((271, 48.4), (285, 48.4), color=TEAL, lw=.7, head=3.1)
        for x, radius, color in zip((293.5, 304, 313.5), (4.65, 3.3, 3.3), cell_colors):
            self.circle(x, 48.4, radius, fill=color)
        self.text(247, 67.5, "Cell means + mass", 7.2, color=TEAL)
        self.arrow((320, 49), (329, 49), color=TEAL, head=3.1)

        self.text(374, 32, "12 separate banks", 8.4, align="center", bold=True)
        for j, scale in enumerate(RESOLUTIONS):
            x = 350 + 17 * j
            self.text(x, 42.7, str(scale), 7, color=SLATE, align="center")
            for i, (color, tint) in enumerate(zip(LAYER_COLORS, LAYER_FILLS)):
                y = 51.5 + i * 9.2
                if j == 0:
                    self.text(338, y, ("L5", "L11", "L23")[i], 7, color=color,
                              align="right", bold=True)
                self.box(x - 6.7, y - 3.1, 13.4, 6.2, fill=tint, edge=color, lw=.55,
                         rounding=1.55)
                for offset, radius in ((-3.6, .85), (-.6, 1.35), (3.4, 1.0)):
                    self.circle(x + offset, y, radius, fill=color, z=5)
        self.arrow((410, 55), (420, 55), color=TEAL, head=3.1)

        self.text(425, 33, "Fit per bank", 8.4, bold=True)
        self.text(425, 47, r"Token distances $\to \tau_m$", 7.6, color=TEAL)
        self.text(425, 60, r"Energy Q95 $\to c_m$", 7.6, color=TEAL)
        self.text(425, 72.2, "Support held out", 7.1, color=SLATE)

        # The shared line carries fitted state. Labels at the two ports identify its use.
        self.line([(388, 75.2), (388, 89.4), (465, 89.4), (465, 77.5)], color=TEAL, dash=True)
        self.line([(388, 89.4), (199, 89.4)], color=TEAL, dash=True)
        self.arrow((199, 89.4), (199, 120.8), color=TEAL, lw=.75, dash=True, head=3.4)
        self.arrow((254, 89.4), (254, 120.8), color=TEAL, lw=.75, dash=True, head=3.4)
        self.text(204, 104, r"$B_m,\tau_m$", 7.8, color=TEAL)
        self.text(259, 104, r"$c_m$", 7.8, color=TEAL)

    def neighborhood(self, x, y, *, dense):
        # Both nearest prototype centers are 13 points from the query. Areas encode mass.
        neighbors = ([(-18, 2, 3.8), (-13, -10.5, 2.1), (1, -15, 4.1),
                      (13, 0, 3.5), (4, 15, 3.5), (18, 12, 2.7), (-12, 11, 2.7)]
                     if dense else
                     [(-19, 5, 3.1), (-13, -14.5, 2.0), (13, 0, 1.45), (19, -14, 2.6),
                      (21, 13, 2.1), (-11, 15, 2.1)])
        self.line([(x, y), (x + 13, y)], color=INK, lw=.8, z=5)
        self.text(x + 5.6, y - 5.1, r"$d_m$", 7.6, align="center")
        for dx, dy, r in neighbors:
            self.circle(x + dx, y + dy, r, fill=TEAL, edge=WHITE, lw=.45)
        self.polygon([(x, y - 3.8), (x + 3.8, y), (x, y + 3.8), (x - 3.8, y)],
                     fill=ROSE, edge=WHITE, lw=.5, z=8)

    def score(self, query, marker):
        self.title(15, 104, "b", "Score each query patch")
        self.text(15, 122, r"Query $x^q$", 8.4, bold=True)
        h = self.image(query, 14.7, 129, 61.5, marker=marker)
        self.arrow((45.45, 129 + h + 1.1), (45.45, 186.8), lw=.75, head=2.7)
        self.box(18, 188, 55, 12, fill=INSET)
        self.text(45.5, 194, "Noise guard", 7.4, color=SLATE, align="center")
        self.arrow((45.45, 200.6), (45.45, 205.5), lw=.75, head=2.7)
        self.encoder(18, 207)
        self.arrow((74.7, 219), (83.5, 219), (83.5, 135.5), (92, 135.5), lw=.85)
        self.text(45.5, 236, r"Patch tokens $f_m$", 7.25, color=SLATE, align="center")

        self.box(93, 121, 123, 29, fill=BLUE_LIGHT)
        self.text(154.5, 130, r"Saturated free energy $F_m$", 8.65, align="center", bold=True)
        self.text(154.5, 141.4, "Filter rotated views and add offsets", 7.5, color=SLATE, align="center")
        self.arrow((217.4, 135.5), (227, 135.5), head=3.3)
        self.box(228, 121, 51, 29, fill=FIT_BG, edge=TEAL_LIGHT)
        self.text(253.5, 129, "Calibrate", 8.2, align="center", bold=True)
        self.text(253.5, 141.3, r"$z_m=F_m / c_m$", 10.2, align="center", color=TEAL)
        self.arrow((280.3, 135.5), (293.3, 135.5), head=3.5)

        self.box(93, 155.3, 123, 77.7, fill=INSET)
        self.text(154.5, 162.6, "Same nearest distance", 8.15, align="center", bold=True)
        self.neighborhood(117.9, 184.3, dense=True)
        self.neighborhood(180.2, 184.3, dense=False)
        self.text(123.7, 207.1, "Enough mass", 7.75, align="center", bold=True)
        self.text(185.2, 207.1, "Low mass", 7.75, align="center", bold=True)
        self.text(123.7, 218.3, r"$F_m=d_m$", 9.5, color=TEAL, align="center")
        self.text(185.2, 218.3, r"$F_m>d_m$", 9.5, color=ROSE, align="center")
        self.circle(101, 227, 2.05, fill=TEAL)
        self.text(106, 227, r"Area $\propto$ mass", 7.1, color=SLATE)
        self.polygon([(175, 224.7), (177.3, 227), (175, 229.3), (172.7, 227)], fill=ROSE)
        self.text(180, 227, "Query", 7.1, color=SLATE)
        self.line([(154.5, 170), (154.5, 219.8)], color=STROKE, lw=.55)

        # Illustrative support-energy distribution, not a histogram of the example.
        self.text(253.5, 163, "Normal energy", 7.55, align="center", bold=True)
        grid = np.linspace(.01, 5, 90)
        density = grid**2 * np.exp(-1.8 * grid)
        xs = 229.5 + grid * 9.45
        ys = 197.5 - 21 * density / max(density)
        tail_idx = np.searchsorted(grid, 3.48)
        self.ax.fill_between(xs, ys, 197.5, color=TEAL_LIGHT, lw=0, zorder=2)
        self.ax.fill_between(xs[tail_idx:], ys[tail_idx:], 197.5, color="#8CBFB1", lw=0, zorder=3)
        self.line(list(zip(xs, ys)), color=TEAL, lw=.95)
        self.line([(229.5, 197.5), (277.1, 197.5)], color=STROKE, lw=.65)
        self.line([(xs[tail_idx], 175.1), (xs[tail_idx], 197.5)], color=TEAL, lw=.7, dash=True)
        self.text(xs[tail_idx], 171.2, "Q95", 7.1, color=TEAL, align="center", bold=True)
        self.text(253.5, 206, "Energy relative", 7.1, align="center", color=SLATE)
        self.text(253.5, 215, "to normal Q95", 7.1, align="center", color=SLATE)

    def fusion(self, scores, ranked, aggregate):
        self.title(294, 104, "c", "Fuse and rank")
        self.box(294, 121, 126, 29, fill=BLUE_LIGHT)
        self.text(357, 128.8, "Fuse layers within each scale", 8.35, align="center", bold=True)
        for x, layer, alpha, color in zip((315, 357, 399), (5, 11, 23), (.125, .5, .5), LAYER_COLORS):
            self.text(x, 140.6, f"L{layer} ×{alpha:g}", 8.1, align="center", bold=True, color=color)
        for x in (336, 378):
            self.text(x, 140.6, "+", 7.7, align="center", color=SLATE)
        self.text(357, 157.4, r"Align maps and sort at pixel $p$", 7.9, align="center", bold=True)

        self.text(304, 168, r"$r$", 7.85, align="center", color=SLATE)
        self.text(331, 168, r"$S_r(p)$", 8, align="center", color=SLATE)
        self.text(381.5, 168, r"$S_{(k)}(p)$", 8, align="center", color=SLATE)
        self.text(407.5, 168, r"$\times\,w_k$", 8, align="center", color=SLATE)
        rows = (178.5, 189, 199.5, 210)
        self.box(369, rows[-1] - 4.55, 51, 9.1, fill=ROSE_LIGHT, rounding=1.55)
        for i, y in enumerate(rows):
            color = SCALE_COLORS[i]
            self.text(313, y, str(RESOLUTIONS[i]), 7.8, align="right", color=SLATE)
            self.text(338.5, y, f"{scores[i]:.2f}", 8.3, align="right", color=color, bold=True)
            y2 = rows[int(np.flatnonzero(ranked == i)[0])]
            curve = PlotPath([(343.3, y), (354.4, y), (358.2, y2), (369.1, y2)],
                             [PlotPath.MOVETO] + [PlotPath.CURVE4] * 3)
            for path_color, lw in [(WHITE, 2.5), (color, 1.08)]:
                self.ax.add_patch(PathPatch(curve, facecolor="none", edgecolor=path_color,
                                            linewidth=lw, capstyle="round", zorder=4 + .1 * i))
            self.circle(343.3, y, 1.16, fill=color, z=6)
            self.circle(369.1, y2, 1.16, fill=color, z=6)
            dest_color = SCALE_COLORS[ranked[i]]
            self.text(390, y, f"{scores[ranked[i]]:.2f}", 8.3, align="right",
                      color=dest_color, bold=True)
            self.text(416, y, WEIGHT_LABELS[i], 7.65, align="right", bold=i == 3)

        self.box(294, 219, 126, 14, fill=INK)
        self.text(300, 226.2, "Rényi weighted sum", 7.6, color=WHITE, bold=True)
        self.text(413.5, 226.2, f"{aggregate:.2f}", 9.7, color=WHITE, align="right", bold=True)

    def prediction(self, final_map, marker):
        self.title(435, 104, "d", "Predict")
        self.text(470, 114.5, "Walnuts · 16-shot", 7.1, color=SLATE, align="center")
        self.box(435, 121, 70, 15, fill=BLUE_LIGHT)
        self.text(470, 128.5, "Component fill", 8.05, align="center", bold=True)
        self.arrow((421.4, 226), (427.5, 226), (427.5, 128.5), (433.6, 128.5),
                   lw=.7, head=3.15)
        self.arrow((470, 136.9), (470, 143.4), lw=.75, head=3.15)
        h = self.image(final_map, 435, 145, 70, marker=marker, cmap="inferno", vmin=0, vmax=2.5)
        self.text(470, 145 + h + 6.7, r"Anomaly map $A$", 8.55, align="center", bold=True)
        self.text(470, 222.8, r"Image score $s$", 7.5, align="center", bold=True)
        self.text(470, 232, r"Mean of top 1% of $A$", 7.15, align="center", color=SLATE)

    def save(self):
        self.fig.canvas.draw()
        renderer = self.fig.canvas.get_renderer()
        for text in self.ax.texts:
            bounds = text.get_window_extent(renderer).transformed(self.fig.dpi_scale_trans.inverted())
            if min(bounds.x0, bounds.y0) < 4 / 72 or bounds.x1 > (WIDTH - 4) / 72 or bounds.y1 > (HEIGHT - 4) / 72:
                raise ValueError(f"Label outside the figure frame: {text.get_text()!r}")
        self.fig.savefig(FIGURES / f"{NAME}.pdf", metadata={
            "Title": "ScopeAD method overview", "CreationDate": None, "ModDate": None,
        })
        self.fig.savefig(ASSETS / f"{NAME}.svg", metadata={"Date": None})
        self.fig.savefig(ASSETS / f"{NAME}.png", dpi=300)
        plt.close(self.fig)


def main():
    query = np.asarray(Image.open(ASSETS / "query_rgb.png").convert("RGB"))
    supports = [np.asarray(Image.open(ASSETS / f"support_{i}.png").convert("RGB")) for i in (1, 2)]
    with np.load(ASSETS / "score_maps.npz") as capture:
        final_map = capture["A"]
        scores = np.array([float(capture[f"S{r}"]) for r in RESOLUTIONS])
        x, y = capture["pixel_xy_native"]
        native_h, native_w = capture["native_shape_hw"]
    marker = ((x + .5) / native_w, (y + .5) / native_h)
    ranked = np.argsort(scores, kind="stable")
    aggregate = float(np.dot(WEIGHTS, scores[ranked]))

    overview = Overview()
    overview.box(3.5, 3.5, 509, 238, edge="#9AA1A7", lw=.65, rounding=0)
    overview.support(supports)
    overview.score(query, marker)
    overview.fusion(scores, ranked, aggregate)
    overview.prediction(final_map, marker)
    overview.save()


if __name__ == "__main__":
    main()
