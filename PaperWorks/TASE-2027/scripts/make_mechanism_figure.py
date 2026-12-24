#!/usr/bin/env python3
"""Plot classwise HSA and matching results (Figure 3) as a compact 1-column IEEE figure."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

from experiment_style import configure

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
DATA = (REPO / "results/remote_runs/dsba4/tase2027_rebuttal_20261212"
        / "exp22_hsa_direct_s02_seed0.json")
OUT = ROOT / "figures/fig_mechanism_analysis.pdf"
OUT_PNG = REPO / "results/local_runs/scopead_hsa_analysis_20261223/fig_mechanism_analysis_preview.png"

SINGLE, MULTI = "raw_L23_1120", "raw_12obs_mean"
NEAREST, SFE, POSE = "scopead_no_pose_1nn", "scopead_no_pose_sfe", "scopead_full_pre_cq"

FALLBACK_ROWS = [
    ("Can",         48.61, 77.78,  +1.11,  +7.79),
    ("Fabric",      56.89, 75.38, +17.14, +11.75),
    ("Fruit jelly", 58.97, 85.92,  +1.82,   0.00),
    ("Rice",        67.69, 86.27,  -1.85,  +1.08),
    ("Sheet metal", 63.59, 81.03,  -2.40,  +0.34),
    ("Vial",        55.42, 90.00,  +0.02,   0.00),
    ("Wallplugs",   49.76, 95.41,  +9.86,  -5.13),
    ("Walnuts",     64.14, 74.46,  +9.08, +11.12),
]

C_NAVY = "#1F4E79"
C_TEAL = "#1B7A78"
C_NEG  = "#C04829"
C_NEUT = "#5C6B73"
C_LINK = "#5B7083"
C_GRID = "#D0D7DE"
C_INK  = "#111111"
C_BAND = "#F4F7FA"
C_MEAN_BG = "#EAF0F6"
C_DIVIDER = "#6E7B88"


def load_rows():
    try:
        if DATA.exists():
            data = json.loads(DATA.read_text(encoding="utf-8"))["per_class"]
            rows = []
            for k, v in data.items():
                arms = v["arms"]
                name = k.replace("_", " ").capitalize()
                base = arms[SINGLE]["band_auroc"]
                avg = arms[MULTI]["band_auroc"]
                d_sfe = arms[SFE]["pro_at_fpr_0_01"] - arms[NEAREST]["pro_at_fpr_0_01"]
                d_pose = arms[POSE]["pro_at_fpr_0_01"] - arms[SFE]["pro_at_fpr_0_01"]
                rows.append((name, base, avg, d_sfe, d_pose))
            return rows
    except OSError:
        pass
    return FALLBACK_ROWS


def style_axes(ax, n_rows, y_bottom):
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#333333")
        spine.set_linewidth(0.70)
    ax.tick_params(axis="both", which="major", direction="in", length=2.4,
                   width=0.58, colors=C_INK, labelsize=6.9, pad=2.4)
    ax.grid(axis="x", linestyle="--", linewidth=0.42, color=C_GRID, alpha=0.9, zorder=0)
    ax.set_axisbelow(True)

    # Alternating subtle row bands for class rows
    for i in range(n_rows):
        if i % 2 == 0:
            ax.axhspan(i - 0.5, i + 0.5, facecolor=C_BAND, edgecolor="none", zorder=0)

    # Bottom Mean summary band and divider
    divider_y = n_rows - 0.38
    ax.axhspan(divider_y, y_bottom, facecolor=C_MEAN_BG, edgecolor="none", zorder=0)
    ax.axhline(divider_y, color=C_DIVIDER, linewidth=0.70, zorder=2)


def set_class_yticks(ax, y, mean_y, names):
    all_yticks = list(y) + [mean_y]
    all_ylabels = names + ["Mean"]
    ax.set_yticks(all_yticks)
    ax.set_yticklabels(all_ylabels, fontsize=6.9, color=C_INK)
    mean_tick = ax.get_yticklabels()[-1]
    mean_tick.set_fontweight("bold")
    mean_tick.set_color(C_NAVY)


def plot_delta_panel(ax, y, mean_y, deltas, mean_val, title, subtitle, xlim, xticks,
                     show_unchanged=False):
    n_rows = len(y)
    y_bottom = mean_y + 0.62
    style_axes(ax, n_rows, y_bottom)
    ax.axvline(0.0, color="#222222", linewidth=0.80, zorder=2)

    colors = [C_TEAL if v > 0 else (C_NEG if v < 0 else C_NEUT) for v in deltas]
    ax.barh(y, deltas, height=0.58, color=colors, edgecolor="#222222",
            linewidth=0.40, zorder=3)

    # Mean summary bar
    ax.barh(mean_y, mean_val, height=0.58, color=C_NAVY, edgecolor="#111111",
            linewidth=0.45, zorder=3)

    span = xlim[1] - xlim[0]
    pad = span * 0.022

    for yi, val in zip(y, deltas):
        if abs(val) <= 1e-9:
            ax.text(pad, yi, "0.00", ha="left", va="center",
                    fontsize=6.1, color="#555555",
                    fontstyle="italic" if show_unchanged else "normal")
        elif val > 0:
            label = f"{val:+.2f}"
            ax.text(val + pad, yi, label, ha="left", va="center",
                    fontsize=6.1, color=C_INK,
                    fontweight="bold" if val >= 10.0 else "normal")
        else:
            label = f"{val:+.2f}".replace("-", "\u2212")
            ax.text(val - pad, yi, label, ha="right", va="center",
                    fontsize=6.1, color=C_NEG,
                    fontweight="bold" if abs(val) >= 5.0 else "normal")

    # Mean label
    mean_label = f"{mean_val:+.2f}".replace("-", "\u2212")
    ax.text(mean_val + pad, mean_y, mean_label, ha="left", va="center",
            fontsize=6.3, color=C_NAVY, fontweight="bold")

    ax.set_xlim(*xlim)
    ax.set_xticks(xticks)
    ax.set_ylim(y_bottom, -0.58)
    ax.set_xlabel(r"$\Delta\mathrm{PRO@1\%}$ (pp)", fontsize=7.2, color=C_INK, labelpad=2.4)
    ax.text(0.5, 1.115, title, transform=ax.transAxes, ha="center", va="bottom",
            fontsize=7.3, fontweight="bold", color=C_INK)
    ax.text(0.5, 1.022, subtitle, transform=ax.transAxes, ha="center", va="bottom",
            fontsize=6.1, color="#444444")


def main():
    configure()
    matplotlib.rcParams.update({
        "text.color": C_INK,
        "axes.labelcolor": C_INK,
        "xtick.color": C_INK,
        "ytick.color": C_INK,
        "mathtext.fontset": "stix",
    })

    rows = load_rows()
    names = [r[0] for r in rows]
    base  = np.array([r[1] for r in rows])
    avg   = np.array([r[2] for r in rows])
    d_sfe = np.array([r[3] for r in rows])
    d_pos = np.array([r[4] for r in rows])
    n_rows = len(rows)
    y = np.arange(n_rows, dtype=float)
    mean_y = n_rows + 0.28
    y_bottom = mean_y + 0.62

    mean_base = float(np.mean(base))
    mean_avg  = float(np.mean(avg))
    mean_diff = mean_avg - mean_base
    mean_sfe  = float(np.mean(d_sfe))
    mean_pos  = float(np.mean(d_pos))

    # Native 1-column IEEE T-ASE print scale (3.50 in = 252.00 pts wide)
    fig = plt.figure(figsize=(3.50, 4.02), facecolor="white")
    outer = gridspec.GridSpec(
        2, 1, figure=fig,
        height_ratios=[1.0, 1.03],
        hspace=0.45,
        left=0.172, right=0.985, top=0.902, bottom=0.088,
    )
    ax0 = fig.add_subplot(outer[0])

    bottom_gs = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=outer[1], width_ratios=[1.0, 1.0], wspace=0.095,
    )
    ax1 = fig.add_subplot(bottom_gs[0])
    ax2 = fig.add_subplot(bottom_gs[1], sharey=ax1)

    # Panel (a): Observation expansion (full 1-column width)
    style_axes(ax0, n_rows, y_bottom)
    for yi, b, a in zip(y, base, avg):
        ax0.annotate(
            "", xy=(a - 1.25, yi), xytext=(b + 0.9, yi),
            arrowprops=dict(
                arrowstyle="-|>,head_length=0.33,head_width=0.19",
                color=C_LINK, lw=1.05, shrinkA=0, shrinkB=0,
            ),
            zorder=2,
        )
        diff = a - b
        ax0.text(
            a + 1.9, yi, f"+{diff:.1f}",
            ha="left", va="center", fontsize=6.6, color=C_NAVY,
            fontweight="bold" if diff >= 25.0 else "normal",
        )

    ax0.scatter(base, y, marker="o", s=20, facecolor="white", edgecolor="#222222",
                linewidth=0.90, zorder=3, label="Single (L23/1120)")
    ax0.scatter(avg, y, marker="D", s=18, facecolor=C_NAVY, edgecolor="#111111",
                linewidth=0.42, zorder=4, label="12-obs. mean")

    # Mean row arrow + markers
    ax0.annotate(
        "", xy=(mean_avg - 1.45, mean_y), xytext=(mean_base + 1.05, mean_y),
        arrowprops=dict(
            arrowstyle="-|>,head_length=0.38,head_width=0.21",
            color=C_NAVY, lw=1.40, shrinkA=0, shrinkB=0,
        ),
        zorder=2,
    )
    ax0.scatter([mean_base], [mean_y], marker="o", s=24, facecolor="white",
                edgecolor=C_NAVY, linewidth=1.15, zorder=3)
    ax0.scatter([mean_avg], [mean_y], marker="D", s=22, facecolor=C_NAVY,
                edgecolor="#111111", linewidth=0.50, zorder=4)
    ax0.text(mean_avg + 2.1, mean_y, f"+{mean_diff:.2f}",
             ha="left", va="center", fontsize=6.8, color=C_NAVY, fontweight="bold")

    ax0.set_xlim(43, 109)
    ax0.set_xticks([45, 60, 75, 90, 100])
    set_class_yticks(ax0, y, mean_y, names)
    ax0.set_ylim(y_bottom, -0.58)
    ax0.set_xlabel("HSA-bin AUROC (%)", fontsize=7.2, color=C_INK, labelpad=2.4)
    ax0.text(0.5, 1.135, "(a) Observation expansion", transform=ax0.transAxes,
             ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C_INK)
    ax0.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=2,
               frameon=False, fontsize=6.6, handletextpad=0.25, columnspacing=1.1,
               borderaxespad=0.0)

    # Panels (b) and (c): side-by-side sharing class y-axis
    plot_delta_panel(
        ax1, y, mean_y, d_sfe, mean_sfe,
        "(b) Frequency-aware (SFE)", "1-NN \u2192 Mass-weighted SFE",
        xlim=(-10.8, 28.0), xticks=[-10, 0, 10, 20],
        show_unchanged=False,
    )
    set_class_yticks(ax1, y, mean_y, names)

    plot_delta_panel(
        ax2, y, mean_y, d_pos, mean_pos,
        "(c) Pose-aware matching", "Adding rotated pose views",
        xlim=(-14.2, 22.8), xticks=[-10, 0, 10, 20],
        show_unchanged=True,
    )
    ax2.tick_params(axis="y", labelleft=False)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, format="pdf",
                metadata={"Title": "Classwise HSA and matching analysis",
                          "CreationDate": None})
    fig.savefig(OUT_PNG, format="png", dpi=200)
    plt.close(fig)
    print(f"Saved: {OUT}")
    print(f"Saved: {OUT_PNG}")


if __name__ == "__main__":
    main()
