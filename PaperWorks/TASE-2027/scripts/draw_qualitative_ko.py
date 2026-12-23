#!/usr/bin/env python3
"""Lay out the three archived fixed-threshold cases, with native GT details.

The predictor panels are embedded rasters from exp26, displayed on their
original color scale. GT is used only to mark and enlarge the same region.
"""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image

from experiment_style import BLUE, GRAY, INK, configure

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT.parents[1] / "results/remote_runs/dsba4/tase2027_rebuttal_20261212"
OUT = ROOT / "figures/fig_qualitative_ko.pdf"
CASES = [("fabric", 5, 18), ("walnuts", 20, 107), ("can", 0, 196)]
TITLES = ("Input", "GT detail", "SuperAD (1120)", "SuperAD (4-res)", "ScopeAD")
METHODS = ("superad_1120", "superad_4res", "scopead")
W, H = 520, 250
CENTERS = (89, 182, 275, 371, 467)


def panel(fig, x, y, width, height):
    ax = fig.add_axes([(x-width/2)/W, 1-(y+height)/H, width/W, height/H])
    ax.set_axis_off()
    return ax


def draw_can_detail(fig, rgb, mask, roi, top, width, side):
    """Show the full marked square alongside a native-pixel crop of the defect."""
    x0, y0, x1, y1 = roi
    x, y = (x0+x1)//2, (y0+y1)//2
    # The 8 x 8 GT bounding box gets eight pixels of context on each side.
    r = 12
    inner = (x-r, y-r, x+r, y+r)
    offset = (width-side)/2
    left, right = CENTERS[1]-offset, CENTERS[1]+offset
    context = panel(fig, left, top, side, side)
    context.imshow(rgb.crop(roi), extent=(x0, x1, y1, y0), interpolation="none")
    for color, lw in (("#132334", 1.4), ("white", .8)):
        context.add_patch(Rectangle(inner[:2], 2*r, 2*r, fill=False, ec=color, lw=lw))

    zoom = panel(fig, right, top, side, side)
    zoom.imshow(rgb.crop(inner), interpolation="none")
    # Trace actual pixel edges, including the one-pixel steps of this tiny mask.
    gt = np.asarray(mask.crop(inner)) > 0
    vy, vx = np.nonzero(gt[:, :-1] != gt[:, 1:])
    hy, hx = np.nonzero(gt[:-1, :] != gt[1:, :])
    for color, lw in (("white", 1.8), ("#da1426", 1.0)):
        zoom.vlines(vx+.5, vy-.5, vy+.5, colors=color, linewidths=lw, capstyle="round")
        zoom.hlines(hy+.5, hx-.5, hx+.5, colors=color, linewidths=lw, capstyle="round")
    for center, n in ((left, x1-x0), (right, 2*r)):
        fig.text(center/W, 1-(top+side+6)/H, f"{n} × {n} px", ha="center", va="center",
                 size=8, color=GRAY)


def draw_case(fig, directory, row, offset, top, rasters):
    label = row["object"]
    folder = directory / label / "test_public"
    name = Path(row["image_path"])
    mask = Image.open(folder / "ground_truth/bad" / (name.stem + "_mask.png")).convert("L")
    rgb = Image.open(folder / "bad" / name.name).convert("RGB")
    w, h = rgb.size
    x0, y0, x1, y1 = mask.getbbox()
    # The same square (8% of the original width) is projected into all panels.
    r = round(.04*w)
    x, y = (x0+x1)//2, (y0+y1)//2
    roi = (x-r, y-r, x+r, y+r)
    pw, ph = 86, 86*h/w
    fig.text(0.001, 1-(top+ph/2)/H, label.capitalize(), va="center", size=9, weight="bold")
    if label == "can":
        draw_can_detail(fig, rgb, mask, roi, top, pw, ph)
    else:
        detail = panel(fig, CENTERS[1], top, ph, ph)
        detail.imshow(rgb.crop(roi), interpolation="none")
        detail.contour(np.asarray(mask.crop(roi)) > 0, [.5], colors=["#ff3434"], linewidths=.85)
    for col in (0, 2, 3, 4):
        ax = panel(fig, CENTERS[col], top, pw, ph)
        img = rgb if col == 0 else Image.open(rasters[offset+col]).convert("RGB")
        ax.imshow(img, extent=(0, w, h, 0), interpolation="none" if col else "bilinear")
        for color, lw in (("#132334", 1.6), ("white", .86)):
            ax.add_patch(Rectangle(roi[:2], 2*r, 2*r, fill=False, ec=color, lw=lw))
        if col >= 2:
            key = METHODS[col-2]
            pro, fpr = row["pro_at_cal1p"][key], row["px_fpr_at_cal1p"][key]
            rate = "<0.01" if 0 < fpr < .01 else f"{fpr:.2f}"
            fig.text(CENTERS[col]/W, 1-(top+ph+6)/H, f"PRO {pro:.1f}   FPR {rate}",
                     va="center", ha="center", size=8, color=BLUE if col == 4 else GRAY)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("/home/hun/Volume/DATA/mvtec_ad_2"))
    args = parser.parse_args()
    meta = json.loads((ARCHIVE / "exp26_qualitative_metadata.json").read_text())
    records = {row["object"]: row for row in meta["cases"]}
    configure()
    fig = plt.figure(figsize=(W/72, H/72), facecolor="white")
    for x, title in zip(CENTERS, TITLES):
        fig.text(x/W, 1-7/H, title, ha="center", va="center", weight="bold",
                 size=9.5, color=BLUE if title == "ScopeAD" else INK)
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["pdfimages", "-png", str(ARCHIVE / "exp26_qualitative_comparison.pdf"),
                        str(Path(tmp) / "panel")], check=True)
        rasters = sorted(Path(tmp).glob("panel-*.png"))
        for label, offset, top in CASES:
            draw_case(fig, args.data, records[label], offset, top, rasters)
        fig.savefig(OUT, dpi=350)
        plt.close(fig)


if __name__ == "__main__":
    main()
