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
from matplotlib.patches import Circle, Polygon, Rectangle
from matplotlib.transforms import Affine2D

PAPER = Path(__file__).resolve().parents[1]
FIGURES = PAPER / "figures"
SOURCE = FIGURES / "source"
CACHE = SOURCE / "overview_v3"
OUT = SOURCE / "overview_submission" / "fig_scopead_overview_submission"
SAMPLE = "walnuts_s02_006_shift_2"
SCALES = (448, 672, 896, 1120)
LAYERS = (5, 11, 23)
LAYER_WEIGHTS = {5: .125, 11: .5, 23: .5}
RANK_WEIGHTS = np.array([1 / 16, 7 / 48, 13 / 48, 25 / 48])
# Coordinates in the displayed S_r arrays, in (x, y) order. No mask is used.
POINTS = {"P": (131, 373), "Q": (274, 203)}
WIDTH, HEIGHT = 520, 244  # PDF points, origin at the upper left
FONT = "Times New Roman"
INK, GRAY, RULE = "#172B3E", "#41566A", "#B5C8D3"
TEAL, SEA, MINT = "#006F67", "#3AAB98", "#E4F4F0"
BLUE, SKY, PALE = "#185B9D", "#639ED1", "#E6F0FA"
ORANGE = "#CC5519"
ZMAX = 2.0

# User fonts may be visible to fontconfig before Matplotlib refreshes its cache.
if shutil.which("fc-list"):
    paths = subprocess.check_output(["fc-list", "-f", "%{file}\n", FONT], text=True)
    for path in paths.splitlines():
        font_manager.fontManager.addfont(path)
font_manager.findfont(FONT, fallback_to_default=False)

plt.rcParams.update({
    "font.family": FONT, "mathtext.fontset": "custom",
    "mathtext.rm": FONT, "mathtext.it": f"{FONT}:italic",
    "mathtext.bf": f"{FONT}:bold", "mathtext.bfit": f"{FONT}:italic:bold",
    "mathtext.cal": FONT, "mathtext.sf": FONT, "mathtext.tt": FONT,
    "font.size": 8, "svg.fonttype": "none", "pdf.fonttype": 42,
    "ps.fonttype": 42, "image.composite_image": False,
})


class Canvas:
    def __init__(self):
        self.fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72), facecolor="white")
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set(xlim=(0, WIDTH), ylim=(HEIGHT, 0), aspect="equal")
        self.ax.axis("off")
        self.labels = []

    def text(self, x, y, label, size=8, color=INK, bold=False, ha="center", **opts):
        artist = self.ax.text(x, y, label, fontsize=size, color=color, ha=ha,
                              va="center", weight="bold" if bold else "normal",
                              linespacing=1.1, zorder=12, **opts)
        self.labels.append(artist)

    def title(self, x, y, letter, label, color=BLUE):
        self.text(x, y, f"({letter})", 10, color, True, "left")
        self.text(x+15, y, label, 10, INK, True, "left")

    def line(self, pts, color=GRAY, width=.8, style="-", z=3):
        self.ax.plot(*zip(*pts), color=color, lw=width, ls=style, zorder=z,
                     solid_capstyle="butt", solid_joinstyle="round")

    def arrow(self, *pts, color=GRAY, width=1, head=4.2):
        tip = np.asarray(pts[-1], float)
        vec = tip - pts[-2]
        d = vec / np.linalg.norm(vec)
        side = np.array([-d[1], d[0]]) * head * .54
        base = tip - head*d
        self.line([*pts[:-1], base + .6*d], color, width, z=6)
        self.ax.add_patch(Polygon([tip, base+side, base-side], fc=color,
                                  ec="none", zorder=7))

    def box(self, x, y, w, h, fill="white", edge=RULE, lw=.6, z=2):
        self.ax.add_patch(Rectangle((x, y), w, h, facecolor=fill,
                                    edgecolor=edge, linewidth=lw, zorder=z))

    def dot(self, x, y, r, color, edge="none", lw=0, z=7):
        self.ax.add_patch(Circle((x, y), r, facecolor=color, edgecolor=edge,
                                 linewidth=lw, zorder=z))

    def image(self, x, y, w, array, *, score=False, angle=0, z=2):
        h = w*array.shape[0]/array.shape[1]
        tr = Affine2D().rotate_deg_around(x+w/2, y+h/2, angle) + self.ax.transData
        opts = dict(cmap="inferno", vmin=0, vmax=ZMAX) if score else {}
        raster = self.ax.imshow(array, origin="upper", extent=(x, x+w, y+h, y),
                                interpolation="none" if angle else "bilinear",
                                transform=tr, zorder=z, **opts)
        edge = Rectangle((x, y), w, h, fill=False, ec="white",
                         lw=.65, transform=tr, zorder=z+.2)
        if angle:
            # Clip the rasterized bounding box to the tilted photo also in Agg.
            raster.set_clip_path(edge.get_path(), edge.get_transform())
        self.ax.add_patch(edge)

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


def encoder(c, x, y, color, fill):
    # Overlapping patch grids denote the different input resolutions.
    for i, n in enumerate((3, 4, 5, 6)):
        xx, yy = x-8+i*5, y-14+i*3
        s = 19+i*2
        c.box(xx-s/2, yy, s, s, fill, color, .65, 2+i)
        for k in range(1, n):
            v = k*s/n
            c.line([(xx-s/2+v, yy), (xx-s/2+v, yy+s)], color, .35, z=2.5+i)
            c.line([(xx-s/2, yy+v), (xx+s/2, yy+v)], color, .35, z=2.5+i)


def reference_scores(c, stats, x0, baseline, height, *, aligned):
    """Two empirical support histograms with a common Q95 after scaling."""
    span = 1.8 if aligned else .56
    width = 64
    for layer, color, fill in ((23, TEAL, MINT), (11, "#545986", "#E5E7F6")):
        h = stats["lso_histograms"][f"L{layer}_r672"]
        divisor = h["q95"] if aligned else 1
        x = x0 + width * np.asarray(h["edges"]) / (span*divisor)
        mid = (x[1:]+x[:-1])/2
        y = baseline - height * np.array(h["density"])/max(h["density"])
        c.ax.fill_between(mid, baseline, y, facecolor=fill, alpha=.72)
        c.line(list(zip(mid, y)), color, .75)
        if not aligned or layer == 23:
            q = x0 + width*h["q95"]/(span*divisor)
            c.line([(q, baseline-height-1), (q, baseline)], INK if aligned else color,
                   .85, (0, (2.2, 1.25)))
    c.line([(x0-1, baseline), (x0+width, baseline)], GRAY, .6)
    if aligned:
        c.text(q, baseline+5.4, "1", 7.5, INK, True)
    else:
        c.text(x0+32, baseline-height-7, "Q95", 8, TEAL, True)


def support(c, data, stats):
    c.title(2, 8, "a", "Observation expansion", TEAL)
    c.text(308, 8, "Once per class", 7.8, TEAL, True, "right")
    c.line([(2, 19), (309, 19)], TEAL, .85)
    # The rotated cards illustrate candidate views, not selected angles.
    c.image(10, 32, 41, data["support_1"], angle=15)
    c.image(6, 38, 41, data["support_0"], angle=-9, z=3)
    c.image(3, 43, 42, data["support_0"], z=4)
    c.text(27, 88, "Supports", bold=True)
    c.text(27, 98, "Gated rotations", 7.4, TEAL)
    c.arrow((57, 55), (69, 55))
    encoder(c, 90, 53, TEAL, MINT)
    c.text(90, 88, "Frozen ViT", bold=True)
    c.text(90, 98, "4 resolutions", 7.5, GRAY)
    c.arrow((111, 55), (123, 55))

    # One bank per (layer, resolution). Circle areas denote prototype masses.
    for i, layer in enumerate(LAYERS):
        y = 42 + 15*i
        c.text(139, y, f"L{layer}", 7.6, GRAY, True, "right")
        for j, scale in enumerate(SCALES):
            x = 153 + j*21
            if i == 0:
                c.text(x, 28, str(scale), 7.5, GRAY, True)
            c.box(x-9.4, y-6.3, 18.8, 12.6, MINT, "#9ACDC2", .5)
            sizes = np.roll([3.35, 1.6, 2.25], (i+2*j) % 3)
            for (dx, dy), r in zip([(-4.8, .6), (.4, -2.2), (4.8, 1.7)], sizes):
                c.dot(x+dx, y+dy, r, TEAL)
    c.text(180, 90, r"12 prototype banks  $B_m$", 8.2, TEAL, True)
    c.arrow((229, 55), (241, 55))
    reference_scores(c, stats, 245, 76, 40, aligned=False)
    c.text(277, 90, r"Reference $c_m$", 8.2, TEAL, True)


def matching(c, data, stats):
    c.title(2, 117, "b", "Query matching & calibration")
    c.text(228, 117, "Per query", 7.8, BLUE, True)
    c.line([(2, 128), (309, 128)], BLUE, .8)
    c.image(2, 153, 50, data["rgb"])
    c.text(27, 211, "Query", bold=True)
    c.arrow((56, 174), (68, 174))
    encoder(c, 90, 171, BLUE, PALE)
    c.text(90, 211, "Shared ViT", bold=True)
    c.text(90, 222, "4 resolutions", 7.5, GRAY)
    c.arrow((113, 178), (122, 178))
    # Direct hand-off from normal reference construction to query scoring.
    for x in (180, 277):
        c.box(x-3, 124, 6, 8, "white", "none", z=4)
        c.arrow((x, 99), (x, 136), color=TEAL, width=1.15)
    c.text(180, 145, "Pose-aware view selection", 8, TEAL, True)
    for y, high in [(166, True), (197, False)]:
        c.text(126, y, "High" if high else "Low", 7.6, INK, True, "left")
        c.text(126, y+9, "mass", 7.5, GRAY, False, "left")
        c.line([(153, y+4), (189, y+4)], BLUE, 2.5)
        c.ax.plot(153, y+4, marker="D", color=BLUE, ms=5.2, zorder=8)
        c.text(168, y-4, r"$d$", 9, BLUE)
        if not high:
            c.line([(189, y+4), (229, y+4)], ORANGE, 2.5)
            c.text(214, y-4, "Penalty", 7.6, ORANGE, True)
        for dx, dy, r in [(0, 0, 4.8), (7, -5, 3.1), (8, 4, 3.4)]:
            c.dot(189+dx, y+4+dy, r if high else .47*r, TEAL, "white", .5)
    c.text(180, 224, r"Saturated free energy $F_m$", 8.1, INK, True)
    c.arrow((231, 178), (241, 178))
    c.text(277, 145, r"$z_m=F_m\,/\,c_m$", 11, BLUE)
    reference_scores(c, stats, 245, 196, 34, aligned=True)
    c.text(277, 224, "Aligned scores", 8, INK, True)
    c.arrow((305, 145), (318, 145), (318, 50), (326, 50), color=BLUE)
    c.line([(332, 33), (328, 33), (328, 67), (332, 67)], BLUE, .8)


def fusion(c, data):
    c.title(333, 8, "c", "Layer fusion")
    c.text(518, 8, "12 → 4 maps", 8, BLUE, True, "right")
    c.line([(333, 19), (518, 19)], BLUE, .85)
    c.text(357, 27, "Weight", 7.5, BLUE, True)
    for i, layer in enumerate(LAYERS):
        y = 39+i*11
        c.text(345, y, f"L{layer}", 7.5, GRAY, True, "right")
        c.text(357, y, f"{LAYER_WEIGHTS[layer]:g}", 7.6, BLUE, True)
    for j, r in enumerate(SCALES):
        x = 384+j*38.4
        c.text(x, 27, str(r), 7.7, INK, True)
        for i in range(3):
            y = 39+i*11
            c.box(x-14, y-3.8, 20, 7.6, PALE if i == 0 else "#BDDAEF", BLUE, .55)
            c.line([(x+6, y), (x+13, 50)], BLUE, .55 if i == 0 else 1.25)
        c.dot(x+13, 50, 4.1, "white", BLUE, .8)
        c.line([(x+10.5, 50), (x+15.5, 50)], BLUE, .8, z=8)
        c.line([(x+13, 47.5), (x+13, 52.5)], BLUE, .8, z=8)
        c.arrow((x+13, 54), (x+13, 68), (x, 68), (x, 76), color=BLUE, head=3.5)
        c.image(x-18.5, 78, 37, data[f"S_r{r}"], score=True)
    c.text(349, 93, r"$S_r$", 10, BLUE)
    c.arrow((436, 111), (436, 119), color=BLUE, head=3.5)


def rank_fusion(c, data):
    c.title(333, 127, "d", "Pixel-wise rank fusion")
    c.text(518, 127, "4 → 1 map", 8, BLUE, True, "right")
    c.line([(333, 137), (518, 137)], BLUE, .85)
    maps = np.array([data[f"S_r{r}"] for r in SCALES])
    pixels = {}
    for j, r in enumerate(SCALES):
        c.text(354+22*j, 147, str(r), 7.4, GRAY, True)
    for i, (name, (x, y)) in enumerate(POINTS.items()):
        v = maps[:, y, x]
        order = v.argsort()
        weights = RANK_WEIGHTS[order.argsort()]
        pixels[name] = {"xy_display": [x, y], "resolution_order_low_to_high":
                        [SCALES[k] for k in order], "scores": v.tolist(),
                        "rank_weights": weights.tolist()}
        base = 172+i*26
        c.dot(337, base-7, 5.2, BLUE)
        c.text(337, base-7, name, 7.5, "white", True)
        c.line([(345, base), (430, base)], RULE, .6)
        for j, w in enumerate(weights):
            h = w*34
            c.box(347+22*j, base-h, 14, h, BLUE if j == order[-1] else SKY, "none")
    c.text(386, 211, "Rank weights", 8, GRAY, True)
    c.arrow((434, 175), (444, 175))
    c.image(447, 146, 71, data["A_final"], score=True)
    # P and Q are sampled before fusion. The markers on the map locate them.
    for name, (px, py) in POINTS.items():
        x, y = 447+(px+.5)*71/maps.shape[2], 146+(py+.5)*71/maps.shape[2]
        dx, dy = (-8, -9) if name == "P" else (10, -9)
        c.dot(x, y, 2.1, "none", INK, 1.7)
        c.dot(x, y, 2.1, "none", "white", .95, 8)
        c.line([(x+dx*.19, y+dy*.19), (x+dx, y+dy)], "white", .6, z=9)
        c.dot(x+dx, y+dy, 5, BLUE, "white", .75, z=10)
        c.text(x+dx, y+dy, name, 7.5, "white", True)
    c.text(482, 213, r"Anomaly map $A$", 8, INK, True)
    c.arrow((482, 219), (482, 227), color=GRAY, head=3.3)
    c.text(481, 235, r"Image score $s$", 8, INK, True)
    c.text(449, 224, "Top 1% mean", 7.5, GRAY)
    c.ax.imshow(np.linspace(0, ZMAX, 256)[None, :], extent=(347, 403, 234, 229),
                cmap="inferno", vmin=0, vmax=ZMAX, aspect="auto")
    c.text(340, 231, "0", 7.5, GRAY)
    c.text(413, 231, "2+", 7.5, GRAY)
    return pixels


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
        support(c, data, stats)
        matching(c, data, stats)
        fusion(c, data)
        pixels = rank_fusion(c, data)
    c.validate_text_bounds()
    out = args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    for fmt in ("pdf", "svg", "png"):
        c.fig.savefig(out.with_suffix("." + fmt),
                       dpi=450 if fmt == "png" else 300,
                       facecolor="white", pad_inches=0)
    metadata = {
        "method": "ScopeAD",
        "method_source": "sec_ko/3_method.tex",
        "generator": Path(__file__).name,
        "width_inches": float(c.fig.get_figwidth()),
        "height_inches": float(c.fig.get_figheight()),
        "minimum_text_size_pt": min(t.get_fontsize() for t in c.labels),
        "design": "normal reference fitting; 12 to 4 to 1 query maps; pixel and image outputs",
        "display_points": pixels, "display_hw": stats["cache_hw"],
        "layers": list(LAYERS), "scales": list(SCALES), "bank_count": len(LAYERS)*len(SCALES),
        "calibration": "Normal SFE Q95 per bank; LSO for N>1 and LNO for N=1",
        "font": FONT, "layer_weights": LAYER_WEIGHTS,
        "aggregation_order": "layer fusion -> bilinear resize -> pixelwise ascending sort -> rank-weighted sum",
        "scale_rank_weights": RANK_WEIGHTS.tolist(),
        "output": "A_raw -> Q99 8-connected component maxima -> A_final -> top-1% mean",
        "score_source": "Rank examples from displayed S_r grids; no new inference",
        "ground_truth_use": "none",
        "display_range": [0, ZMAX], "layer_maps_and_histogram": "schematic grid; L11 and L23, 672 px, empirical profiles normalized by peak",
        "illustrations": "support fan angles, patch grids, prototype areas and SFE distances are schematic",
        "evidence": {k: stats[k] for k in ("dataset", "class", "shots", "seed", "support_files",
            "query", "native_hw", "image_score", "rot_gate_open", "active_rot_views_per_source")},
        "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (cache, records)},
    }
    out.with_suffix(".meta.json").write_text(json.dumps(metadata, indent=2) + "\n")
    if args.sync_paper:
        for ext in (".pdf", ".meta.json"):
            shutil.copyfile(out.with_suffix(ext), FIGURES / OUT.with_suffix(ext).name)
    plt.close(c.fig)
    print(out)


if __name__ == "__main__":
    main()
