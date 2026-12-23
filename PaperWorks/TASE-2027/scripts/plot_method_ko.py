#!/usr/bin/env python3
"""Typeset the Korean paper's Figure 3 (Phase 1 & Phase 2 detail) matching Figure 2's style.

Run: python3 scripts/plot_method_ko.py in PaperWorks/TASE-2027.
"""
import json
import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle
from matplotlib.transforms import Affine2D

from draw_overview_submission import (
    CACHE, Canvas, FIGURES, LAYERS, POINTS, RANK_WEIGHTS, SAMPLE, SCALES, plt,
)

# Exact Figure 2 palette (Times New Roman, 100% pure black text, flat vector)
BLACK        = "#000000"
WHITE        = "#FFFFFF"
LINE_GREY    = "#64748B"
OUTLINE_GREY = "#94A3B8"
RULE_GREY    = "#CBD5E1"
ORG          = "#B85214"   # Phase 1 accent (muted sienna)
ORG_LIGHT    = "#E2B28B"
ORG_TINT     = "#FFFBF8"
BLU          = "#1D4E89"   # Phase 2 accent (IEEE navy)
BLU_LIGHT    = "#94B4D8"
BLU_TINT     = "#F7FAFD"
BLU_CELL     = "#EAF1F8"
RED_PEN      = "#B23524"   # Pruned / rarity penalty
TEAL_LN      = "#006F67"   # L23 / 672
TEAL_FILL    = "#E4F4F0"
PURP_LN      = "#545986"   # L11 / 672
PURP_FILL    = "#E7E9F6"


class Panel(Canvas):
    """Flat-vector publication canvas; coordinates in points from top-left."""
    def __init__(self, width=516, height=162):
        self.W, self.H = width, height
        self.fig = plt.figure(figsize=(width / 72, height / 72), facecolor=WHITE)
        self.ax = self.fig.add_axes((0, 0, 1, 1), xlim=(0, width), ylim=(height, 0))
        self.ax.axis("off")
        self.labels = []

    def rbox(self, x, y, w, h, fill=WHITE, edge=OUTLINE_GREY, lw=0.75, r=4.0, ls="-", z=1):
        patch = FancyBboxPatch(
            (x, y), w, h,
            boxstyle=f"round,pad=0,rounding_size={r}",
            facecolor=fill, edgecolor=edge, linewidth=lw, linestyle=ls, zorder=z,
        )
        self.ax.add_patch(patch)

    def diamond(self, x, y, r=3.4, color=BLU, z=8):
        self.ax.add_patch(
            Polygon([(x - r, y), (x, y - r), (x + r, y), (x, y + r)],
                    fc=color, ec="none", zorder=z)
        )

    def dashed_circle(self, x, y, r, edge, lw=0.95, z=3):
        self.ax.add_patch(
            Circle((x, y), r, facecolor="none", edgecolor=edge,
                   linewidth=lw, linestyle=(0, (3.0, 2.0)), zorder=z)
        )

    def thumb(self, x, y, w, array, *, edge=ORG, lw=1.1, angle=0, dashed=False, z=4):
        h = w * array.shape[0] / array.shape[1]
        tr = Affine2D().rotate_deg_around(x + w / 2, y + h / 2, angle) + self.ax.transData
        raster = self.ax.imshow(
            array, origin="upper", extent=(x, x + w, y + h, y),
            interpolation="bilinear", transform=tr, zorder=z,
        )
        frame = Rectangle(
            (x, y), w, h, fill=False, ec=edge, lw=lw,
            ls=(0, (3.0, 2.0)) if dashed else "-", transform=tr, zorder=z + 0.3,
        )
        if angle:
            raster.set_clip_path(frame.get_path(), frame.get_transform())
        self.ax.add_patch(frame)
        return h

    def export(self, name, title):
        self.fig.savefig(
            FIGURES / f"fig_scopead_{name}_ko.pdf", dpi=360,
            metadata={"Title": title, "CreationDate": None},
        )
        plt.close(self.fig)


def ref_hist(p, stats, x0, baseline, height, width, *, aligned):
    """Empirical L11/672 and L23/672 normal score distributions matching Fig. 2."""
    span = 1.75 if aligned else 0.56
    q_last = x0
    for layer, col, fill in ((23, TEAL_LN, TEAL_FILL), (11, PURP_LN, PURP_FILL)):
        h = stats["lso_histograms"][f"L{layer}_r672"]
        divisor = h["q95"] if aligned else 1.0
        xs = x0 + width * np.asarray(h["edges"]) / (span * divisor)
        mid = 0.5 * (xs[1:] + xs[:-1])
        ys = baseline - height * np.asarray(h["density"]) / max(h["density"])
        p.ax.fill_between(mid, baseline, ys, facecolor=fill, alpha=0.72, zorder=2)
        p.line(list(zip(mid, ys)), col, 0.9, z=3)
        if not aligned or layer == 23:
            q_last = x0 + width * h["q95"] / (span * divisor)
            p.line(
                [(q_last, baseline - height - 2), (q_last, baseline)],
                BLACK if aligned else col, 0.9, (0, (2.2, 1.3)), z=4,
            )
    p.line([(x0 - 1, baseline), (x0 + width, baseline)], LINE_GREY, 0.7, z=5)
    if aligned:
        p.text(q_last, baseline + 6.5, "1", 7.8, BLACK, True)
        p.text(x0 + width * 0.5, baseline - height - 7.5, "Aligned (Q95 = 1)", 7.8, BLACK, True)
    else:
        p.text(x0 + width * 0.5, baseline - height - 7.5, "Mismatched Q95", 7.8, BLACK, True)


def draw_phase1(p, data):
    # Phase 1 rounded card matching Fig. 2 (warm sienna border, pure black title)
    x0, y0, w, h = 6, 6, 248, 150
    p.rbox(x0, y0, w, h, fill=ORG_TINT, edge=ORG, lw=0.95, r=5.0, z=1)
    p.text(x0 + 8, y0 + 10.5, "(a) Phase 1: Pose & Frequency Cues", 9.4, BLACK, True, "left")
    p.line([(x0 + 7, y0 + 18.5), (x0 + w - 7, y0 + 18.5)], ORG_LIGHT, 0.85, z=2)

    # Top sub-block: Pose view selection using authentic rotated walnut thumbnails
    tw = 26.5
    th = tw * data["support_0"].shape[0] / data["support_0"].shape[1]
    ty = 29.5
    lbl_y = ty + th + 10.0
    p.thumb(14, ty, tw, data["rgb"], edge=BLU, lw=1.15)
    p.text(14 + tw / 2, lbl_y, "Query", 7.6, BLACK, True)

    p.arrow((44.5, ty + th / 2), (60.5, ty + th / 2), color=ORG, width=1.15, head=4.2)

    # 0 deg Original
    p.thumb(64.5, ty, tw, data["support_0"], edge=ORG, lw=1.15)
    p.text(64.5 + tw / 2, lbl_y, "0\u00b0 Original", 7.5, BLACK, True)

    # 45 deg Keep (scaled slightly so rotated corners stay cleanly above label)
    tw_r = tw * 0.78
    th_r = tw_r * data["support_0"].shape[0] / data["support_0"].shape[1]
    p.thumb(106 + (tw - tw_r) / 2, ty + (th - th_r) / 2, tw_r, data["support_0"],
            edge=ORG, lw=1.15, angle=45)
    p.text(106 + tw / 2, lbl_y, "45\u00b0 Keep", 7.5, BLACK, True)

    # 180 deg Omit (pruned with crimson slash)
    ox = 146.5
    p.thumb(ox, ty, tw, data["support_0"], edge=OUTLINE_GREY, lw=1.0, angle=180, dashed=True)
    p.line([(ox + 3, ty + th - 2), (ox + tw - 3, ty + 2)], RED_PEN, 1.5, z=8)
    p.text(ox + tw / 2, lbl_y, "180\u00b0 Omit", 7.5, BLACK, False)

    p.text(215, ty + th / 2 - 4.5, "Select views", 8.0, BLACK, True)
    p.text(215, ty + th / 2 + 5.5, "by pose", 8.0, BLACK, False, style="italic")

    # Subtle internal divider
    p.line([(x0 + 8, 70.5), (x0 + w - 8, 70.5)], RULE_GREY, 0.65, z=2)

    # Bottom sub-block: Frequency / Local mass SFE (exact Fig. 2 visual grammar)
    p.text(15, 79, "Equal distance", 8.0, BLACK, True, "left")
    p.text(105, 79, "Local mass", 8.0, BLACK, True, "center")
    p.text(203, 79, "Patch score", 8.0, BLACK, True, "center")

    # Row 1: Common normal (High mass -> Low score)
    y1 = 99
    p.diamond(21, y1, 3.6, color=BLU)
    p.line([(25, y1), (49, y1)], BLU, 1.6, z=5)
    p.text(37, y1 - 6.5, "d", 8.0, BLACK, False, style="italic")
    cx1 = 64
    p.dashed_circle(cx1, y1, 11.5, ORG_LIGHT, lw=0.95)
    for dx, dy, rad in [(0, 0, 3.6), (-6, -1, 2.0), (-3, -7, 1.8), (5, -5, 1.9), (6, 2, 1.8), (-1, 7, 1.9)]:
        p.dot(cx1 + dx, y1 + dy, rad, ORG, z=6)
    p.text(105, y1, "High", 8.2, BLACK, False, style="italic")
    p.arrow((123, y1), (143, y1), color=LINE_GREY, width=1.0, head=3.8)
    p.box(148, y1 - 5.2, 40, 10.4, BLU, "none", z=4)
    p.text(194, y1, "Low score", 7.8, BLACK, False, "left")

    # Row 2: Rare match (Low mass -> + Rarity penalty)
    y2 = 128
    p.diamond(21, y2, 3.6, color=RED_PEN)
    p.line([(25, y2), (49, y2)], BLU, 1.6, z=5)
    p.text(37, y2 - 6.5, "d", 8.0, BLACK, False, style="italic")
    p.dashed_circle(cx1, y2, 11.5, RULE_GREY, lw=0.95)
    p.dot(cx1 - 5.5, y2 + 0.5, 2.5, LINE_GREY, z=6)
    p.text(105, y2, "Low", 8.2, BLACK, False, style="italic")
    p.arrow((123, y2), (143, y2), color=LINE_GREY, width=1.0, head=3.8)
    p.box(148, y2 - 5.2, 40, 10.4, BLU, "none", z=4)
    p.box(188, y2 - 5.2, 45, 10.4, RED_PEN, "none", z=4)
    p.text(210.5, y2 - 10.5, "+ Rarity penalty", 7.6, BLACK, True)

    # Legend at bottom of Phase 1 card
    p.diamond(21, 147, 2.8, color=BLU)
    p.text(27, 147, "Query patch", 7.4, BLACK, False, "left")
    p.dot(82, 147, 2.3, ORG, z=6)
    p.text(88, 147, "Normal prototype", 7.4, BLACK, False, "left")


def draw_phase2(p, data, stats):
    # Phase 2 rounded card matching Fig. 2 (IEEE navy border, pure black title)
    x0, y0, w, h = 262, 6, 248, 150
    p.rbox(x0, y0, w, h, fill=BLU_TINT, edge=BLU, lw=0.95, r=5.0, z=1)
    p.text(x0 + 8, y0 + 10.5, "(b) Phase 2: Scale Alignment & Pixel-Wise Ranks", 9.4, BLACK, True, "left")
    p.line([(x0 + 7, y0 + 18.5), (x0 + w - 7, y0 + 18.5)], BLU_LIGHT, 0.85, z=2)

    # Top sub-block: Q95 Scale alignment histograms
    ref_hist(p, stats, 271, 61, 22, 62, aligned=False)
    p.arrow((338, 49), (362, 49), color=BLU, width=1.15, head=4.2)
    p.text(350, 41.5, "\u00f7 Q95", 7.8, BLACK, True)
    ref_hist(p, stats, 367, 61, 22, 62, aligned=True)

    # Compact curve legend on the right
    for ly, lbl, col in [(41, "L11 / 672", PURP_LN), (54, "L23 / 672", TEAL_LN)]:
        p.line([(439, ly), (452, ly)], col, 1.5, z=4)
        p.text(456, ly, lbl, 7.6, BLACK, False, "left")

    # Subtle internal divider
    p.line([(x0 + 8, 72.5), (x0 + w - 8, 72.5)], RULE_GREY, 0.65, z=2)

    # Bottom sub-block: Authentic query photo with P, Q + Rényi rank weight matrix
    iw = 72.0
    ih = iw * data["rgb"].shape[0] / data["rgb"].shape[1]
    ix, iy = 272, 83
    p.thumb(ix, iy, iw, data["rgb"], edge=BLU, lw=1.0)

    # Resolution headers
    col_xs = [386 + 32 * j for j in range(4)]
    for x, r in zip(col_xs, SCALES):
        p.text(x, 84, str(r), 7.8, BLACK, True)

    for i, (tag, (px, py)) in enumerate(POINTS.items()):
        u = ix + (px + 0.5) * iw / data["rgb"].shape[1]
        v = iy + (py + 0.5) * ih / data["rgb"].shape[0]
        p.dot(u, v, 2.7, "none", WHITE, 1.0, z=8)
        dx = 10 if i else -8
        p.dot(u + dx, v - 10, 5.2, BLU, WHITE, 0.6, z=9)
        p.text(u + dx, v - 10, tag, 7.3, WHITE, True)

        cy = 101 + i * 23
        p.dot(358, cy, 6.2, BLU, z=7)
        p.text(358, cy, tag, 8.0, WHITE, True)

        vals = np.array([data[f"S_r{r}"][py, px] for r in SCALES])
        weights = RANK_WEIGHTS[vals.argsort().argsort()]
        for x, wt in zip(col_xs, weights):
            best = wt == RANK_WEIGHTS[-1]
            p.rbox(
                x - 14, cy - 8.8, 28, 17.6,
                fill=BLU if best else BLU_CELL,
                edge=BLU if best else BLU_LIGHT,
                lw=0.65, r=2.0, z=4,
            )
            p.text(x, cy, f"{100 * wt:.1f}", 8.2, WHITE if best else BLACK, best)

    p.text(434, 145, "Weight at each location (%)", 8.0, BLACK, True)


def main():
    stats = json.loads((CACHE / f"{SAMPLE}_stats.json").read_text(encoding="utf-8"))
    with np.load(CACHE / f"{SAMPLE}_cache.npz") as data:
        p = Panel(width=516, height=162)
        # Subtle slate-grey outer hairline outline matching Figure 2
        p.rbox(1.2, 1.2, 513.6, 159.6, fill=WHITE, edge=OUTLINE_GREY, lw=0.7, r=6.0, z=0)
        draw_phase1(p, data)
        draw_phase2(p, data, stats)
        p.export("phases", "ScopeAD: matching uncertainty and spatially varying fusion weights")


if __name__ == "__main__":
    main()
