#!/usr/bin/env python3
"""Draw the standalone vector key for the two exp26 prediction columns.

Source: scripts/tase2027_rebuttal/exp25_26_fixed_fpr_qual.py, make_qual_panel.
Each method's pixel scores are divided by its calibration Q99 and clipped to
[0, 2] before applying inferno. The fixed detection threshold is therefore 1.
"""
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from experiment_style import INK, configure


OUT = Path(__file__).resolve().parents[1] / "figures/fig_threshold_legend_ko.pdf"
WIDTH, HEIGHT = 252, 19  # PDF points


def main():
    configure()
    fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, WIDTH), ylim=(0, HEIGHT))
    ax.set_axis_off()

    # Match the input column centre and the span of the two heatmaps, leaving
    # room for the endpoint labels within the 252 pt column.
    left, right = 96, 249
    bottom, height = 11.5, 6.5
    ax.text(52.5, HEIGHT / 2, "Score / Q99", ha="center", va="center",
            fontsize=8.5, fontweight="bold")

    # Use the original 8-bit palette. Overlap one bin underneath the next
    # vector strip to prevent white hairlines in antialiased PDF viewers.
    cmap = mpl.colormaps["inferno"]
    colors = cmap(np.arange(cmap.N), bytes=True)[:, :3] / 255
    edges = np.linspace(left, right, cmap.N + 1)
    widths = np.minimum(2 * np.diff(edges), right - edges[:-1])
    ax.bar(edges[:-1], height, width=widths, bottom=bottom, align="edge",
           color=colors, linewidth=0, rasterized=False)
    ax.add_patch(Rectangle((left, bottom), right - left, height, fill=False,
                           edgecolor=INK, linewidth=0.35))

    mid = (left + right) / 2
    ax.vlines([left, mid, right], bottom - 2, bottom, colors=INK, linewidth=0.55)
    ax.vlines(mid, bottom, bottom + height, colors="white", linewidth=0.75)
    for x, label in ((left, "0"), (mid, "1 (threshold)"), (right, "2")):
        ax.text(x, 4.7, label, ha="center", va="center", fontsize=8)

    fig.savefig(OUT, metadata={"Title": "Score / Q99: fixed pixel threshold"})
    plt.close(fig)


if __name__ == "__main__":
    main()
