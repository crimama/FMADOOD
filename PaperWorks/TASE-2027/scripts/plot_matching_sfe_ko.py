#!/usr/bin/env python3
"""Plot MVTec AD 2 matching & SFE size comparisons (Figure 4) as a compact 1-column figure."""
import csv
import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

from experiment_style import configure

PAPER = Path(__file__).resolve().parents[1]
RUNS = PAPER.parents[1] / "results/remote_runs"
SUITE = "scopead_tase_followup_20261219"
MATCHING = RUNS / "dsba3" / SUITE / "exp_a_independent_matching/summary.tsv"
SIZES = RUNS / "dsba2" / SUITE / "exp_cd_hsa_and_size/metrics.json"
OUT = PAPER / "figures/fig_matching_sfe_ko.pdf"

ARMS = (
    ("indep_L23_1120",    "L23 / 1120"),
    ("indep_L23_4res",    "L23 / 4-res"),
    ("joint_3layer_1120", "L5,11,23 / 1120\n(Joint)"),
    ("indep_3layer_1120", "L5,11,23 / 1120\n(Indep.)"),
    ("joint_12obs_mean",  "L5,11,23 / 4-res\n(Joint)"),
    ("indep_12obs_mean",  "L5,11,23 / 4-res\n(Indep.)"),
)

FALLBACK_MATCHING = [
    (Decimal("26.96"), Decimal("35.82")),
    (Decimal("36.97"), Decimal("44.61")),
    (Decimal("37.56"), Decimal("46.24")),
    (Decimal("39.96"), Decimal("47.83")),
    (Decimal("41.23"), Decimal("49.43")),
    (Decimal("44.06"), Decimal("51.34")),
]

# Verified 3-split pooled means on MVTec AD 2 (2-shot, no pose-aware matching):
# (label, n_regions_per_split, pro_1nn, pro_unif_sfe, pro_freq_sfe,
#  delta_pro_freq_vs_unif_pp, delta_rec_freq_vs_unif_pp)
# Sources: exp_cd_hsa_and_size (1-NN) & scopead_controls_20261222/mass (Uniform vs Freq.-weighted SFE).
SIZE_CONTROL_ROWS = [
    (r"$a < 0.01\%$",          427, 31.49, 35.01, 39.17, +4.16, +3.37),
    (r"$0.01 \leq a < 0.1\%$", 706, 51.86, 53.08, 53.62, +0.54, +0.29),
    (r"$a \geq 0.1\%$",        482, 65.53, 65.86, 66.00, +0.15, -0.12),
]

C_NAVY   = "#1F4E79"
C_STEEL  = "#5B9BD5"
C_TEAL   = "#1B7A78"
C_SLATE  = "#9AAAB8"
C_ORANGE = "#C85A28"
C_GRID   = "#D0D7DE"
C_INK    = "#111111"


def load_matching():
    try:
        if MATCHING.exists():
            with MATCHING.open(newline="", encoding="utf-8") as stream:
                rows = {row["arm"]: row for row in csv.DictReader(stream, delimiter="\t")
                        if row["scope"] == "seed_mean"}
            return [(Decimal(rows[arm]["pro_at_fpr_0_01"]), Decimal(rows[arm]["aupro_0_05"]))
                    for arm, _ in ARMS]
    except OSError:
        pass
    return FALLBACK_MATCHING


def load_sizes():
    return SIZE_CONTROL_ROWS


def style_axes(ax, grid_axis="x"):
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#333333")
        spine.set_linewidth(0.7)
    ax.tick_params(axis="both", which="major", direction="in", length=2.6,
                   width=0.6, colors=C_INK, labelsize=7.5, pad=2.6)
    ax.grid(axis=grid_axis, linestyle="--", linewidth=0.45, color=C_GRID, alpha=0.9, zorder=0)
    ax.set_axisbelow(True)


def plot_panel_a(ax):
    style_axes(ax, grid_axis="x")
    scores = load_matching()
    pro = [float(p[0]) for p in scores]
    aupro = [float(p[1]) for p in scores]
    y = np.arange(len(ARMS))
    h = 0.35

    ax.barh(y - h / 2, aupro, height=h, color=C_NAVY, edgecolor="#222222",
            linewidth=0.4, label=r"$\mathrm{AUPRO}_{0.05}$", zorder=3)
    ax.barh(y + h / 2, pro,   height=h, color=C_TEAL, edgecolor="#222222",
            linewidth=0.4, label="PRO@1%", zorder=3)

    for i, pair in enumerate(scores):
        p_str = str(pair[0].quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
        a_str = str(pair[1].quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
        ax.text(aupro[i] + 0.6, y[i] - h / 2, a_str, ha="left", va="center",
                fontsize=6.8, color=C_NAVY, fontweight="bold" if i in (3, 5) else "normal")
        ax.text(pro[i] + 0.6, y[i] + h / 2, p_str, ha="left", va="center",
                fontsize=6.8, color=C_TEAL)

    for sep_y in (1.5, 3.5):
        ax.axhline(sep_y, color="#B8C4CE", linestyle=":", linewidth=0.65, zorder=1)

    for i in (2, 4):
        delta = scores[i + 1][1] - scores[i][1]
        bx = 57.2
        y0, y1 = y[i] - h / 2, y[i + 1] - h / 2
        ax.plot([bx - 0.9, bx, bx, bx - 0.9], [y0, y0, y1, y1],
                color=C_NAVY, linewidth=0.8, zorder=4)
        ax.text(bx + 0.7, 0.5 * (y0 + y1), f"+{delta:.2f}\npp",
                ha="left", va="center", fontsize=6.8, fontweight="bold",
                color=C_NAVY, linespacing=1.0)

    ax.set_yticks(y)
    ax.set_yticklabels([lbl for _, lbl in ARMS], fontsize=6.8, color=C_INK, linespacing=1.0)
    ax.set_ylim(len(ARMS) - 0.45, -0.55)
    ax.set_xlim(20, 64.5)
    ax.set_xticks([20, 30, 40, 50, 60])
    ax.set_xlabel("Score (%)", fontsize=7.8, color=C_INK, labelpad=2.4)
    ax.set_title("(a) Observation expansion & neighbor selection", fontsize=8.3,
                 fontweight="bold", color=C_INK, pad=4.8)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#BBBBBB",
              framealpha=0.95, fontsize=6.8, handlelength=1.0, handletextpad=0.35,
              borderpad=0.26, labelspacing=0.2)


def plot_panel_b(ax_top, ax_bot):
    rows = load_sizes()
    x = np.arange(len(rows))
    w3 = 0.255

    style_axes(ax_top, grid_axis="y")
    pro_1nn  = [r[2] for r in rows]
    pro_unif = [r[3] for r in rows]
    pro_freq = [r[4] for r in rows]

    b1 = ax_top.bar(x - w3, pro_1nn,  width=w3, color=C_SLATE, edgecolor="#222222",
                    linewidth=0.38, label="1-NN", zorder=3)
    b2 = ax_top.bar(x,      pro_unif, width=w3, color=C_STEEL, edgecolor="#222222",
                    linewidth=0.38, label="Uniform SFE", zorder=3)
    b3 = ax_top.bar(x + w3, pro_freq, width=w3, color=C_NAVY,  edgecolor="#222222",
                    linewidth=0.38, label="Freq. SFE", zorder=3)

    for bar in b1:
        v = bar.get_height()
        ax_top.text(bar.get_x() + bar.get_width() / 2, v + 2.0, f"{v:.1f}",
                    ha="center", va="bottom", fontsize=6.3, color="#444444")
    for bar in b2:
        v = bar.get_height()
        ax_top.text(bar.get_x() + bar.get_width() / 2, v + 2.0, f"{v:.1f}",
                    ha="center", va="bottom", fontsize=6.3, color="#2C5E8A")
    for bar in b3:
        v = bar.get_height()
        ax_top.text(bar.get_x() + bar.get_width() / 2, v + 2.0, f"{v:.1f}",
                    ha="center", va="bottom", fontsize=6.4, color=C_NAVY, fontweight="bold")

    ax_top.set_ylim(0, 112)
    ax_top.set_yticks([0, 25, 50, 75, 100])
    ax_top.set_ylabel("PRO@1% (%)", fontsize=7.6, color=C_INK, labelpad=2.4)
    ax_top.tick_params(axis="x", labelbottom=False)
    ax_top.set_title("(b) Frequency-weighted SFE by defect area ratio", fontsize=8.3,
                     fontweight="bold", color=C_INK, pad=4.8)
    ax_top.legend(loc="upper left", ncol=3, frameon=True, facecolor="white",
                  edgecolor="#BBBBBB", framealpha=0.95, fontsize=6.5,
                  handlelength=0.9, handletextpad=0.3, borderpad=0.24,
                  columnspacing=0.65)

    style_axes(ax_bot, grid_axis="y")
    w2 = 0.30
    d_pro = [r[5] for r in rows]
    d_rec = [r[6] for r in rows]
    ax_bot.axhline(0.0, color="#222222", linewidth=0.75, zorder=2)

    g1 = ax_bot.bar(x - w2 / 2, d_pro, width=w2, color=C_TEAL, edgecolor="#222222",
                    linewidth=0.38, label=r"$\Delta\mathrm{PRO@1\%}$", zorder=3)
    g2 = ax_bot.bar(x + w2 / 2, d_rec, width=w2, color=C_ORANGE, edgecolor="#222222",
                    linewidth=0.38, label=r"$\Delta\mathrm{Recall}$", zorder=3)

    for bar, col in [(b, C_TEAL) for b in g1] + [(b, C_ORANGE) for b in g2]:
        v = bar.get_height()
        lbl = f"{v:+.2f}".replace("-", "\u2212")
        if v >= 0:
            ax_bot.text(bar.get_x() + bar.get_width() / 2, v + 0.32, lbl,
                        ha="center", va="bottom", fontsize=6.7, color=col, fontweight="bold")
        else:
            ax_bot.text(bar.get_x() + bar.get_width() / 2, v - 0.35, lbl,
                        ha="center", va="top", fontsize=6.7, color=col, fontweight="bold")

    ax_bot.set_ylim(-1.9, 6.2)
    ax_bot.set_yticks([0, 2, 4])
    ax_bot.set_ylabel("Freq. − Unif. (pp)", fontsize=7.4, color=C_INK, labelpad=2.4)
    ax_bot.set_xticks(x)
    ax_bot.set_xticklabels([f"{r[0]}\n$(n={r[1]})$" for r in rows],
                           fontsize=7.2, color=C_INK, linespacing=1.08)
    ax_bot.set_xlabel(r"Defect area ratio $a$", fontsize=7.8, color=C_INK, labelpad=2.6)
    ax_bot.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#BBBBBB",
                  framealpha=0.95, fontsize=6.7, handlelength=0.9, handletextpad=0.3,
                  borderpad=0.24, ncol=2, columnspacing=0.65)


def main():
    configure()
    matplotlib.rcParams.update({
        "text.color": C_INK,
        "axes.labelcolor": C_INK,
        "xtick.color": C_INK,
        "ytick.color": C_INK,
        "mathtext.fontset": "stix",
    })

    # Compact 1-column IEEE layout (3.50 in wide)
    fig = plt.figure(figsize=(3.50, 3.92), facecolor="white")
    outer = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[1.10, 1.02],
                              hspace=0.33, left=0.255, right=0.985, top=0.95, bottom=0.105)
    ax_a = fig.add_subplot(outer[0])

    inner_b = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[1],
                                               height_ratios=[1.25, 1.0], hspace=0.12)
    ax_b_top = fig.add_subplot(inner_b[0])
    ax_b_bot = fig.add_subplot(inner_b[1], sharex=ax_b_top)

    plot_panel_a(ax_a)
    plot_panel_b(ax_b_top, ax_b_bot)

    for ax in (ax_b_top, ax_b_bot):
        pos = ax.get_position()
        ax.set_position([0.145, pos.y0, 0.985 - 0.145, pos.height])

    fig.savefig(OUT, format="pdf", metadata={"Title": "Neighbor selection and frequency-weighted SFE by defect size",
                                            "CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
