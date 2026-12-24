#!/usr/bin/env python3
"""Generate IEEE T-ASE 1-column HSA analytical diagnostics figure (fig_hsa_diagnostics.pdf)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.ndimage import gaussian_filter1d

from experiment_style import configure

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
DIAG_JSON = REPO / "results/local_runs/scopead_hsa_analysis_20261223/diagnostics.json"
OUT_PDF = ROOT / "figures/fig_hsa_diagnostics.pdf"
OUT_PNG = REPO / "results/local_runs/scopead_hsa_analysis_20261223/fig_hsa_diagnostics_preview.png"

# IEEE T-ASE palette matching make_mechanism_figure.py
C_NAVY = "#1F4E79"
C_BLUE_FILL = "#5B9BD5"
C_RED = "#C04829"
C_ORANGE_FILL = "#D9754D"
C_TEAL = "#1B7A78"
C_INK = "#111111"
C_MUTED = "#4A5865"
C_GRID = "#D0D7DE"
C_BAND = "#E8EEF4"
C_DIV = "#6E7B88"


def style_box(ax):
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#333333")
        spine.set_linewidth(0.70)
    ax.tick_params(
        axis="both", which="major", direction="in",
        length=2.3, width=0.58, colors=C_INK, labelsize=6.8, pad=2.3,
    )


def plot_panel_a(fig, gs_slot, macro, hist_spec):
    sub_gs = gs_slot.subgridspec(3, 1, hspace=0.20)
    n_bins = int(hist_spec["n_bins"])
    edges = np.linspace(float(hist_spec["min"]), float(hist_spec["max"]), n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    bw = edges[1] - edges[0]

    arms = [
        ("raw_L23_1120", "Single (L23/1120)", 0.9),
        ("raw_12obs_mean", "12-obs. mean", 1.8),
        ("scopead_pre_cq", "ScopeAD", 1.8),
    ]
    xlim = (0.35, 1.85)
    axes = []
    for i, (arm_key, label, sigma) in enumerate(arms):
        ax = fig.add_subplot(sub_gs[i])
        axes.append(ax)
        d = macro["dist_in_band"][arm_key]
        p_norm = np.asarray(d["class_equal_normal_pmf"][:n_bins], dtype=float) / bw
        p_def = np.asarray(d["class_equal_defect_pmf"][:n_bins], dtype=float) / bw
        if sigma > 0:
            s_norm = gaussian_filter1d(p_norm, sigma=sigma, mode="nearest")
            s_def = gaussian_filter1d(p_def, sigma=sigma, mode="nearest")
        else:
            s_norm, s_def = p_norm, p_def

        # Subtle [0.9, 1.1] HSA-band highlight on top sub-axis
        if i == 0:
            ax.axvspan(0.9, 1.1, facecolor=C_BAND, edgecolor="none", zorder=0)

        ax.fill_between(centers, 0.0, s_norm, facecolor=C_BLUE_FILL, alpha=0.46, zorder=2)
        ax.plot(centers, s_norm, color=C_NAVY, linewidth=1.00, zorder=3)
        ax.fill_between(centers, 0.0, s_def, facecolor=C_ORANGE_FILL, alpha=0.40, zorder=2)
        ax.plot(centers, s_def, color=C_RED, linewidth=1.00, zorder=4)

        ax.axvline(1.0, color="#222222", linestyle="--", linewidth=0.80, zorder=5)

        ymax = float(max(s_norm.max(), s_def.max())) * 1.28
        ax.set_xlim(*xlim)
        ax.set_ylim(0.0, ymax)
        ax.set_yticks([])
        style_box(ax)
        ax.grid(axis="x", linestyle=":", linewidth=0.38, color=C_GRID, alpha=0.85, zorder=0)

        # Stage label (top-left)
        ax.text(
            0.022, 0.89, label, transform=ax.transAxes,
            ha="left", va="top", fontsize=6.6, fontweight="bold",
            color=C_NAVY if arm_key == "scopead_pre_cq" else C_INK,
        )
        # Compact exact-JSON stats in right-hand whitespace
        n_med = d["normal_median_over_q99"]
        d_med = d["defect_median_over_q99"]
        n_lt = d["normal_below_0p9_pct"]
        d_ge = d["defect_above_1p0_pct"]
        stat_str = (
            f"N med. {n_med:.2f} (<0.9: {n_lt:.0f}%)\n"
            f"D med. {d_med:.2f} (≥1.0: {d_ge:.0f}%)"
        )
        ax.text(
            0.980, 0.89, stat_str, transform=ax.transAxes,
            ha="right", va="top", fontsize=5.7, linespacing=1.24,
            color=C_MUTED,
            bbox=dict(boxstyle="square,pad=0.06", fc="white", ec="none", alpha=0.82),
        )
        if i == 0:
            ax.text(
                1.012, 0.90, r"$Q_{99}$", transform=ax.get_xaxis_transform(),
                ha="left", va="top", fontsize=5.5, color="#222222",
                bbox=dict(boxstyle="square,pad=0.04", fc=C_BAND, ec="none", alpha=0.90),
            )
            ax.text(
                0.888, 0.14, "HSA\n[0.9, 1.1]", transform=ax.get_xaxis_transform(),
                ha="right", va="bottom", fontsize=5.2, color="#556575",
                linespacing=1.06,
            )

        ax.set_xticks([0.5, 0.75, 1.0, 1.25, 1.5, 1.75])
        if i < 2:
            ax.tick_params(axis="x", labelbottom=False)
        else:
            ax.set_xticklabels(["0.5", "0.75", "1.0", "1.25", "1.5", "1.75"])
            ax.set_xlabel(r"Score / $Q_{99}$", fontsize=7.2, color=C_INK, labelpad=2.2)

    # Panel title and inline legend above top sub-axis
    axes[0].text(
        0.5, 1.38, "(a) HSA-band score distribution",
        transform=axes[0].transAxes, ha="center", va="bottom",
        fontsize=7.8, fontweight="bold", color=C_INK,
    )
    leg_handles = [
        Patch(facecolor=C_BLUE_FILL, edgecolor=C_NAVY, linewidth=0.75, alpha=0.65, label="Normal"),
        Patch(facecolor=C_ORANGE_FILL, edgecolor=C_RED, linewidth=0.75, alpha=0.62, label="Defect"),
    ]
    axes[0].legend(
        handles=leg_handles, loc="lower center", bbox_to_anchor=(0.5, 1.02),
        ncol=2, frameon=False, fontsize=6.6, handlelength=1.1, handletextpad=0.35,
        columnspacing=1.1, borderaxespad=0.0,
    )
    axes[1].set_ylabel("Smoothed density", fontsize=7.2, color=C_INK, labelpad=6.0)


def plot_panel_b(fig, gs_slot, macro):
    ax = fig.add_subplot(gs_slot)
    ag = macro["agreement_in_band"]
    k = np.arange(12)
    p_norm = np.asarray(ag["q95_normal_pmf"], dtype=float) * 100.0
    p_def = np.asarray(ag["q95_defect_pmf"], dtype=float) * 100.0
    m_norm = float(ag["q95_normal_mean"])
    m_def = float(ag["q95_defect_mean"])

    w = 0.40
    ax.bar(
        k - w / 2, p_norm, width=w, color=C_BLUE_FILL, edgecolor=C_NAVY,
        linewidth=0.52, alpha=0.86, label="Normal", zorder=3,
    )
    ax.bar(
        k + w / 2, p_def, width=w, color=C_ORANGE_FILL, edgecolor=C_RED,
        linewidth=0.52, alpha=0.86, label="Defect", zorder=3,
    )

    ax.axvline(m_norm, color=C_NAVY, linestyle="--", linewidth=1.00, zorder=4)
    ax.axvline(m_def, color=C_RED, linestyle="--", linewidth=1.00, zorder=4)

    ymax = 29.0
    ax.text(
        m_norm + 0.14, 27.6, f"N μ={m_norm:.2f}",
        ha="left", va="top", fontsize=6.1, fontweight="bold", color=C_NAVY,
        bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none", alpha=0.85),
        zorder=5,
    )
    ax.text(
        m_def + 0.14, 25.0, f"D μ={m_def:.2f}",
        ha="left", va="top", fontsize=6.1, fontweight="bold", color=C_RED,
        bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none", alpha=0.85),
        zorder=5,
    )

    ax.set_xlim(-0.65, 11.65)
    ax.set_ylim(0.0, ymax)
    ax.set_xticks(k)
    ax.set_yticks([0, 5, 10, 15, 20, 25])
    ax.grid(axis="y", linestyle="--", linewidth=0.42, color=C_GRID, alpha=0.9, zorder=0)
    ax.set_axisbelow(True)
    style_box(ax)

    ax.set_xlabel(r"Other 11 obs. exceeding $Q_{95}$ ($k$)", fontsize=7.2, color=C_INK, labelpad=2.2)
    ax.set_ylabel("HSA-band pixels (%)", fontsize=7.2, color=C_INK, labelpad=3.0)
    ax.text(
        0.5, 1.155, "(b) Cross-observation agreement",
        transform=ax.transAxes, ha="center", va="bottom",
        fontsize=7.8, fontweight="bold", color=C_INK,
    )
    ax.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.005),
        ncol=2, frameon=False, fontsize=6.6, handlelength=1.1, handletextpad=0.35,
        columnspacing=1.1, borderaxespad=0.0,
    )


def plot_panel_c(fig, gs_slot, macro):
    ax = fig.add_subplot(gs_slot)
    ag = macro["agreement_in_band"]
    q95 = ag["by_outcome_q95_mean"]
    q99 = ag["by_outcome_q99_mean"]

    rows = [
        ("FP_to_TN", "FP → TN", False),
        ("FP_to_FP", "FP → FP", False),
        ("TN_to_FP", "TN → FP", False),
        ("FN_to_TP", "FN → TP", True),
        ("TP_to_TP", "TP → TP", True),
        ("FN_to_FN", "FN → FN", True),
        ("TP_to_FN", "TP → FN", True),
    ]
    y_pos = np.array([0.0, 1.0, 2.0, 3.45, 4.45, 5.45, 6.45])
    div_y = 2.725

    ax.axhspan(-0.62, div_y, facecolor="#F2F6FA", edgecolor="none", zorder=0)
    ax.axhspan(div_y, 7.08, facecolor="#FBF4F2", edgecolor="none", zorder=0)
    ax.axhline(div_y, color=C_DIV, linestyle="-", linewidth=0.70, zorder=2)

    vals95 = np.array([float(q95[r[0]]) for r in rows])
    vals99 = np.array([float(q99[r[0]]) for r in rows])
    bar_colors = [C_ORANGE_FILL if r[2] else C_BLUE_FILL for r in rows]
    edge_colors = [C_RED if r[2] else C_NAVY for r in rows]

    ax.barh(
        y_pos, vals95, height=0.58, color=bar_colors,
        edgecolor=edge_colors, linewidth=0.55, alpha=0.88, zorder=3,
    )
    ax.scatter(
        vals99, y_pos, marker="D", s=16, facecolor="white",
        edgecolor=edge_colors, linewidth=0.95, zorder=4,
    )

    for yi, v95, (_, _, is_def) in zip(y_pos, vals95, rows):
        txt_col = C_RED if is_def else C_NAVY
        ax.text(
            v95 + 0.18, yi, f"{v95:.2f}",
            ha="left", va="center", fontsize=6.25, fontweight="bold", color=txt_col,
        )

    ax.text(
        10.78, -0.49, "Normal", ha="right", va="top",
        fontsize=5.8, color=C_NAVY, fontstyle="italic",
    )
    ax.text(
        10.78, 2.86, "Defect", ha="right", va="top",
        fontsize=5.8, color=C_RED, fontstyle="italic",
    )

    ax.set_xlim(0.0, 11.0)
    ax.set_xticks([0, 2, 4, 6, 8, 10])
    ax.set_yticks(y_pos)
    ax.set_yticklabels([r[1] for r in rows], fontsize=6.6, color=C_INK)
    for tick, (_, _, is_def) in zip(ax.get_yticklabels(), rows):
        tick.set_color(C_RED if is_def else C_NAVY)
        tick.set_fontweight("bold")

    ax.set_ylim(7.05, -0.62)
    ax.grid(axis="x", linestyle="--", linewidth=0.42, color=C_GRID, alpha=0.9, zorder=0)
    ax.set_axisbelow(True)
    style_box(ax)

    ax.set_xlabel("Mean agreeing obs. (out of 11)", fontsize=7.2, color=C_INK, labelpad=2.2)
    ax.text(
        0.5, 1.138, "(c) Outcome failure-mode diagnosis",
        transform=ax.transAxes, ha="center", va="bottom",
        fontsize=7.8, fontweight="bold", color=C_INK,
    )
    leg_c = [
        Patch(facecolor="#B0BEC5", edgecolor="#333333", linewidth=0.55, label=r"Bar: $> Q_{95}$"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="white",
               markeredgecolor="#333333", markeredgewidth=0.95, markersize=3.8,
               label=r"$> Q_{99}$"),
    ]
    ax.legend(
        handles=leg_c, loc="lower center", bbox_to_anchor=(0.5, 1.005),
        ncol=2, frameon=False, fontsize=6.5, handlelength=1.1, handletextpad=0.32,
        columnspacing=1.0, borderaxespad=0.0,
    )


def main():
    configure()
    matplotlib.rcParams.update({
        "text.color": C_INK,
        "axes.labelcolor": C_INK,
        "xtick.color": C_INK,
        "ytick.color": C_INK,
        "mathtext.fontset": "stix",
    })

    data = json.loads(DIAG_JSON.read_text(encoding="utf-8"))
    macro = data["macro"]
    hist_spec = data["hist_spec"]

    # Native 1-column IEEE T-ASE print scale (3.50 in = 252.00 pts wide)
    fig = plt.figure(figsize=(3.50, 4.65), facecolor="white")
    gs_a = gridspec.GridSpec(1, 1, left=0.145, right=0.982, bottom=0.678, top=0.922)
    gs_b = gridspec.GridSpec(1, 1, left=0.145, right=0.982, bottom=0.378, top=0.556)
    gs_c = gridspec.GridSpec(1, 1, left=0.145, right=0.982, bottom=0.064, top=0.262)

    plot_panel_a(fig, gs_a[0], macro, hist_spec)
    plot_panel_b(fig, gs_b[0], macro)
    plot_panel_c(fig, gs_c[0], macro)

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        OUT_PDF, format="pdf",
        metadata={"Title": "HSA analytical diagnostics", "CreationDate": None},
    )
    fig.savefig(OUT_PNG, format="png", dpi=200)
    plt.close(fig)
    print(f"Saved: {OUT_PDF}")
    print(f"Saved: {OUT_PNG}")


if __name__ == "__main__":
    main()
