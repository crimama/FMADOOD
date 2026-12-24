#!/usr/bin/env python3
"""Generate IEEE T-ASE qualitative spatial transition figure (fig_hsa_qualitative.pdf)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from matplotlib.patches import Patch, Rectangle
from matplotlib.lines import Line2D
from PIL import Image
from scipy import ndimage

from experiment_style import configure

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
RUN_DIR = REPO / "results/local_runs/scopead_hsa_analysis_20261223"
DIAG_JSON = RUN_DIR / "diagnostics.json"
CACHE_DIR = RUN_DIR / "qualitative_cache"
OUT_PDF = ROOT / "figures/fig_hsa_qualitative.pdf"
OUT_PNG = RUN_DIR / "fig_hsa_qualitative_preview.png"

C_INK = "#111111"
C_NAVY = "#1F4E79"
C_GRAY = "#4A5865"

# Transition map colors (exact FPR=1% Single -> ScopeAD transitions)
COL_FP_TN = np.array([27, 158, 119], dtype=np.uint8)   # #1B9E77 teal/green
COL_FN_TP = np.array([29, 99, 184], dtype=np.uint8)    # #1D63B8 blue
COL_TP_TP = np.array([230, 171, 2], dtype=np.uint8)    # #E6AB02 gold
COL_NEG   = np.array([217, 43, 43], dtype=np.uint8)    # #D92B2B red (TP->FN or TN->FP)
COL_FP_FP = np.array([235, 118, 42], dtype=np.uint8)   # #EB762A orange (persistent FP)
GT_CONTOUR_COLOR = "#FF3B30"
GT_TRANS_COLOR = "#FF4FD8"  # magenta dashed contour on transition panel

COL_TITLES = [
    "Input (GT)",
    "Single (L23/1120)",
    "12-obs. mean",
    "ScopeAD",
    "Transition (FPR 1%)",
]

# Carefully selected 4 rows: 3 successes (incl. Fig. 1 revisit) + 1 failure/trade-off
CASES = [
    {
        "cls": "sheet_metal",
        "stem": "007_shift_2",
        "npz": "sheet_metal_007_shift_2_fig1_revisit.npz",
        "label": "Sheet metal\n007_shift_2\n(Fig. 1 revisit)",
        "crop_x": (0, 384),  # 2:1 crop covering 100% of GT + 81% of FP->TN
        "zoom": None,
        "role": "ok",
    },
    {
        "cls": "walnuts",
        "stem": "012_shift_3",
        "npz": "walnuts_012_shift_3_best_recovery.npz",
        "label": "Walnuts\n012_shift_3\n(Strong recov.)",
        "crop_x": None,
        # Tight zoom around GT defect at x=[561,575], y=[519,532]
        "zoom": {"cx": 568, "cy": 525, "r": 26, "corner": "tr", "size_frac": 0.34},
        "role": "ok",
    },
    {
        "cls": "fabric",
        "stem": "007_underexposed",
        "npz": "fabric_007_underexposed_best_recovery.npz",
        "label": "Fabric\n007_underexp.\n(Beats 12-obs.)",
        "crop_x": None,
        # Zoom around CC 1 at x=[427,430], y=[125,127]; box also drawn around CC 2
        "zoom": {"cx": 428, "cy": 126, "r": 16, "corner": "br", "size_frac": 0.34},
        "extra_box": (278, 332, 16),
        "role": "ok",
    },
    {
        "cls": "fruit_jelly",
        "stem": "007_underexposed",
        "npz": "fruit_jelly_007_underexposed_failure_or_tradeoff.npz",
        "label": "Fruit jelly\n007_underexp.\n(Failure case)",
        "crop_x": None,
        "zoom": None,
        "role": "fail",
    },
]


def load_rgb_resized(img_path: str, hw):
    h, w = hw
    rgb = Image.open(img_path).convert("RGB").resize((w, h), Image.BILINEAR)
    return np.asarray(rgb, dtype=np.uint8)


def make_transition_rgb(rgb, gt, p0, p2, dilate_defect_px=0):
    """Build dimmed grayscale background overlaid with exact FPR=1% transition classes."""
    gray = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2])
    # Dim background slightly so colored transitions pop clearly
    dim = np.clip(gray * 0.62 + 24.0, 0, 255).astype(np.uint8)
    out = np.stack([dim, dim, dim], axis=-1)

    norm = ~gt
    fp_tn = norm & p0 & ~p2
    fp_fp = norm & p0 & p2
    tn_fp = norm & ~p0 & p2
    fn_tp = gt & ~p0 & p2
    tp_tp = gt & p0 & p2
    tp_fn = gt & p0 & ~p2

    out[fp_tn] = COL_FP_TN
    out[tn_fp] = COL_NEG
    out[fp_fp] = COL_FP_FP

    if dilate_defect_px > 0:
        struct = np.ones((2 * dilate_defect_px + 1, 2 * dilate_defect_px + 1), dtype=bool)
        out[ndimage.binary_dilation(fn_tp, structure=struct)] = COL_FN_TP
        out[ndimage.binary_dilation(tp_tp, structure=struct)] = COL_TP_TP
        out[ndimage.binary_dilation(tp_fn, structure=struct)] = COL_NEG
    else:
        out[fn_tp] = COL_FN_TP
        out[tp_tp] = COL_TP_TP
        out[tp_fn] = COL_NEG
    return out


def draw_pixel_boundary(ax, mask, color, lw=0.75, ls="-", zorder=6):
    if not mask.any():
        return
    ax.contour(mask.astype(float), levels=[0.5], colors=[color], linewidths=lw,
               linestyles=[ls], zorder=zorder)


def add_zoom_inset(ax, img_arr, zoom, is_mask_overlay=False, gt_mask=None,
                   is_contour_only=False, contour_color=GT_CONTOUR_COLOR,
                   cmap=None, vmin=0.0, vmax=2.0, ls="-"):
    h, w = img_arr.shape[:2]
    cx, cy, r = zoom["cx"], zoom["cy"], zoom["r"]
    x0, x1 = max(0, cx - r), min(w, cx + r)
    y0, y1 = max(0, cy - r), min(h, cy + r)

    # Box around source ROI on main image
    for ec, lw in (("#111111", 1.15), ("white", 0.58)):
        ax.add_patch(Rectangle(
            (x0, y0), x1 - x0, y1 - y0,
            fill=False, edgecolor=ec, linewidth=lw, zorder=7,
        ))

    sf = zoom["size_frac"]
    # Keep inset square in display space matching image aspect
    inset_h = sf
    inset_w = sf * (h / w)
    pad = 0.025
    corner = zoom["corner"]
    if corner == "tr":
        bx0, by0 = 1.0 - inset_w - pad, 1.0 - inset_h - pad
    elif corner == "br":
        bx0, by0 = 1.0 - inset_w - pad, pad
    elif corner == "tl":
        bx0, by0 = pad, 1.0 - inset_h - pad
    else:
        bx0, by0 = pad, pad

    ins = ax.inset_axes([bx0, by0, inset_w, inset_h])
    crop = img_arr[y0:y1, x0:x1]
    if cmap is not None:
        ins.imshow(crop, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    else:
        ins.imshow(crop, interpolation="nearest")

    if gt_mask is not None:
        gt_crop = gt_mask[y0:y1, x0:x1]
        if gt_crop.any():
            ins.contour(gt_crop.astype(float), levels=[0.5], colors=[contour_color],
                        linewidths=0.72, linestyles=[ls], zorder=8)

    ins.set_xticks([])
    ins.set_yticks([])
    for sp in ins.spines.values():
        sp.set_visible(True)
        sp.set_color("white")
        sp.set_linewidth(0.85)
    # Thin outer dark hairline for crisp separation on bright areas
    rect_bg = Rectangle(
        (bx0 - 0.004, by0 - 0.004), inset_w + 0.008, inset_h + 0.008,
        transform=ax.transAxes, fill=False, edgecolor="#111111", linewidth=0.45, zorder=9,
    )
    ax.add_patch(rect_bg)
    return ins


def main():
    configure()
    matplotlib.rcParams.update({
        "text.color": C_INK,
        "axes.labelcolor": C_INK,
        "mathtext.fontset": "stix",
    })

    diag = json.loads(DIAG_JSON.read_text(encoding="utf-8"))
    per_image_lookup = {}
    for cls, pc in diag["per_class"].items():
        for rec in pc["per_image_bad"]:
            per_image_lookup[(cls, rec["stem"])] = rec

    # Compute exact row heights so all 5 columns align vertically at equal width
    fig_w = 5.75
    left_label_w = 0.74
    right_pad = 0.02
    col_gap = 0.045
    n_cols = 5
    col_w = (fig_w - left_label_w - right_pad - (n_cols - 1) * col_gap) / n_cols

    row_heights = []
    for c in CASES:
        z = np.load(CACHE_DIR / c["npz"], allow_pickle=True)
        h, w = z["gt"].shape
        if c["crop_x"] is not None:
            w = c["crop_x"][1] - c["crop_x"][0]
        row_heights.append(col_w * (h / w))

    top_header_h = 0.145
    row_gap = 0.140
    bottom_bar_h = 0.368
    sub_cap_drop = 0.058
    fig_h = top_header_h + sum(row_heights) + (len(CASES) - 1) * row_gap + bottom_bar_h

    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="white")
    cmap = plt.get_cmap("inferno")
    norm_heat = Normalize(vmin=0.0, vmax=2.0)

    # Column headers
    for col_i, title in enumerate(COL_TITLES):
        x_center = (left_label_w + col_i * (col_w + col_gap) + col_w / 2) / fig_w
        y_hdr = 1.0 - (top_header_h * 0.46) / fig_h
        fig.text(
            x_center, y_hdr, title, ha="center", va="center",
            fontsize=6.8, fontweight="bold",
            color=C_NAVY if title in ("ScopeAD", "Transition (FPR 1%)") else C_INK,
        )

    y_cursor = top_header_h
    for row_i, c in enumerate(CASES):
        rh = row_heights[row_i]
        z = np.load(CACHE_DIR / c["npz"], allow_pickle=True)
        rec = per_image_lookup[(c["cls"], c["stem"])]

        gt_full = z["gt"].astype(bool)
        rgb_full = load_rgb_resized(str(z["image_path"]), gt_full.shape)

        arms = ["raw_L23_1120", "raw_12obs_mean", "scopead_pre_cq"]
        maps_norm = {a: z[f"map_{a}"].astype(np.float32) / float(z[f"q99_{a}"]) for a in arms}
        preds = {a: (z[f"map_{a}"] >= float(z[f"thr1p_{a}"])) for a in arms}

        # Exact cache FPR for 12-obs mean (full-res mean12 FPR is not stored in per_image_bad)
        fpr12_cache = 100.0 * preds["raw_12obs_mean"][~gt_full].mean()
        metrics_txt = {
            "raw_L23_1120": f"PRO {rec['pro_at_1p']['raw_L23_1120']:.1f} / FPR {rec['fpr_ref_pct']:.2f}%",
            "raw_12obs_mean": f"PRO {rec['pro_at_1p']['raw_12obs_mean']:.1f} / FPR {fpr12_cache:.2f}%*",
            "scopead_pre_cq": f"PRO {rec['pro_at_1p']['scopead_pre_cq']:.1f} / FPR {rec['fpr_scope_pct']:.2f}%",
        }

        # Transition map uses exact pixel decisions (no dilation when zoom inset is present)
        trans_full = make_transition_rgb(
            rgb_full, gt_full, preds["raw_L23_1120"], preds["scopead_pre_cq"],
            dilate_defect_px=0,
        )

        # Apply optional crop (for 4:1 sheet_metal -> 2:1)
        if c["crop_x"] is not None:
            x0, x1 = c["crop_x"]
            rgb = rgb_full[:, x0:x1]
            gt = gt_full[:, x0:x1]
            trans = trans_full[:, x0:x1]
            maps_c = {a: maps_norm[a][:, x0:x1] for a in arms}
        else:
            rgb, gt, trans, maps_c = rgb_full, gt_full, trans_full, maps_norm

        # Row label on left
        y_mid = 1.0 - (y_cursor + rh / 2) / fig_h
        lbl_col = "#9A3018" if c["role"] == "fail" else C_INK
        fig.text(
            0.008, y_mid, c["label"], ha="left", va="center",
            fontsize=6.35, fontweight="bold" if row_i == 0 else "normal",
            linespacing=1.18, color=lbl_col,
        )

        # Subtle thin divider before failure row
        if c["role"] == "fail":
            y_div = 1.0 - (y_cursor - row_gap * 0.44) / fig_h
            fig.add_artist(plt.Line2D(
                [0.008, 0.996], [y_div, y_div],
                transform=fig.transFigure, color="#B0BAC5", linestyle="--", linewidth=0.55,
            ))

        # Place 5 panels
        y_bottom_norm = 1.0 - (y_cursor + rh) / fig_h
        y_sub_norm = y_bottom_norm - sub_cap_drop / fig_h
        rh_norm = rh / fig_h
        cw_norm = col_w / fig_w

        for col_i in range(n_cols):
            x_left_norm = (left_label_w + col_i * (col_w + col_gap)) / fig_w
            ax = fig.add_axes([x_left_norm, y_bottom_norm, cw_norm, rh_norm])
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_color("#3A4550")
                sp.set_linewidth(0.45)

            if col_i == 0:
                ax.imshow(rgb, interpolation="bilinear")
                draw_pixel_boundary(ax, gt, GT_CONTOUR_COLOR, lw=0.62, ls="-")
                if c.get("extra_box") is not None:
                    ex, ey, er = c["extra_box"]
                    ax.add_patch(Rectangle(
                        (ex - er, ey - er), 2 * er, 2 * er,
                        fill=False, edgecolor="#FFFFFF", linewidth=0.58, linestyle=":", zorder=6,
                    ))
                if c["zoom"] is not None:
                    add_zoom_inset(ax, rgb, c["zoom"], gt_mask=gt,
                                   contour_color=GT_CONTOUR_COLOR, ls="-")
                # Sub-caption
                sub = f"GT: {rec['defect_pixels']:,} px ({rec['region_count']} CC)"
                fig.text(
                    x_left_norm + cw_norm / 2, y_sub_norm,
                    sub, ha="center", va="center", fontsize=5.6, color=C_GRAY,
                )

            elif col_i in (1, 2, 3):
                ak = arms[col_i - 1]
                ax.imshow(maps_c[ak], cmap=cmap, norm=norm_heat, interpolation="bilinear")
                # Keep GT hint subtle on heatmaps via thin white contour for tiny defects
                if c["cls"] == "fabric":
                    draw_pixel_boundary(ax, gt, "#FFFFFF", lw=0.40, ls=":")
                if c["zoom"] is not None and col_i == 3:
                    add_zoom_inset(ax, maps_c[ak], c["zoom"], gt_mask=gt,
                                   contour_color="#FFFFFF", cmap=cmap, vmin=0.0, vmax=2.0, ls=":")
                fig.text(
                    x_left_norm + cw_norm / 2, y_sub_norm,
                    metrics_txt[ak], ha="center", va="center",
                    fontsize=5.6,
                    color=C_NAVY if col_i == 3 else C_GRAY,
                    fontweight="bold" if col_i == 3 else "normal",
                )

            else:
                # Transition panel (exact pixels + thin white/magenta dashed GT contour)
                ax.imshow(trans, interpolation="nearest")
                gt_w_lw = 0.65 if c["cls"] == "sheet_metal" else 0.85
                gt_m_lw = 0.42 if c["cls"] == "sheet_metal" else 0.54
                draw_pixel_boundary(ax, gt, "#FFFFFF", lw=gt_w_lw, ls="-", zorder=5)
                draw_pixel_boundary(ax, gt, GT_TRANS_COLOR, lw=gt_m_lw, ls="--", zorder=6)
                if c.get("extra_box") is not None:
                    ex, ey, er = c["extra_box"]
                    ax.add_patch(Rectangle(
                        (ex - er, ey - er), 2 * er, 2 * er,
                        fill=False, edgecolor="#FFFFFF", linewidth=0.58, linestyle=":", zorder=6,
                    ))
                if c["zoom"] is not None:
                    add_zoom_inset(ax, trans, c["zoom"], gt_mask=gt,
                                   contour_color=GT_TRANS_COLOR, ls="--")
                tr = rec["transitions_ref_to_scopead"]
                sub = f"FP→TN {tr['FP_to_TN']:,} | FN→TP {tr['FN_to_TP']:,}"
                if c["role"] == "fail":
                    sub = f"FP→FP {tr['FP_to_FP']:,} | FN→FN {tr['FN_to_FN']:,}"
                fig.text(
                    x_left_norm + cw_norm / 2, y_sub_norm,
                    sub, ha="center", va="center",
                    fontsize=4.9,
                    color="#9A3018" if c["role"] == "fail" else "#156E53",
                    fontweight="bold",
                )

        y_cursor += rh + row_gap

    # Compact bottom strip (single shared horizontal band):
    # subtle separator + footnote (left margin) + colorbar (left half) + 2x3 legend (right half)
    y_sep = 0.256 / fig_h
    fig.add_artist(plt.Line2D(
        [0.008, 0.996], [y_sep, y_sep],
        transform=fig.transFigure, color="#D0D7DE", linewidth=0.45,
    ))

    # Footnote tucked cleanly in the unused left margin under row labels
    fig.text(
        0.008, 0.128 / fig_h,
        "*12-obs. mean FPR\nfrom cached map.",
        ha="left", va="center", fontsize=4.75, color="#6A7682",
        fontstyle="italic", linespacing=1.18,
    )

    # Left half: horizontal colorbar aligned cleanly with Col 0..Col 1
    cb_left = left_label_w / fig_w
    cb_width = (2.0 * col_w + col_gap) / fig_w
    cb_y = 0.180 / fig_h
    cb_h = 0.056 / fig_h
    cb_ax = fig.add_axes([cb_left, cb_y, cb_width, cb_h])
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm_heat)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cb_ax, orientation="horizontal")
    cb.set_ticks([0.0, 0.5, 1.0, 1.5, 2.0])
    cb.set_ticklabels(["0", "0.5", r"1.0 ($Q_{99}$)", "1.5", r"$\geq 2.0$"])
    cb.ax.tick_params(labelsize=5.05, length=1.6, width=0.45, pad=1.1, colors=C_INK)
    cb.outline.set_linewidth(0.45)
    cb.outline.set_edgecolor("#3A4550")
    fig.text(
        cb_left + cb_width / 2, 0.030 / fig_h,
        r"Score / $Q_{99}$",
        ha="center", va="center", fontsize=5.35, color=C_INK,
    )

    # Right half: compact 2-row x 3-col transition legend aligned over Col 2..Col 4
    leg_handles = [
        Patch(facecolor=COL_FP_TN / 255.0, edgecolor="#222", lw=0.35, label="FP→TN (resolved)"),
        Patch(facecolor=COL_FN_TP / 255.0, edgecolor="#222", lw=0.35, label="FN→TP (recov.)"),
        Patch(facecolor=COL_TP_TP / 255.0, edgecolor="#222", lw=0.35, label="TP→TP (retain.)"),
        Patch(facecolor=COL_FP_FP / 255.0, edgecolor="#222", lw=0.35, label="FP→FP (persist.)"),
        Patch(facecolor=COL_NEG / 255.0, edgecolor="#222", lw=0.35, label="TP→FN / TN→FP"),
        Line2D([0], [0], color=GT_TRANS_COLOR, lw=1.0, ls="--", label="GT contour"),
    ]
    # Order row-major by matplotlib's column-first legend packing (ncol=3 fills col 0, 1, 2)
    leg_x_center = (left_label_w + 2 * (col_w + col_gap) + (3 * col_w + 2 * col_gap) / 2) / fig_w
    fig.legend(
        handles=[leg_handles[0], leg_handles[3], leg_handles[1],
                 leg_handles[4], leg_handles[2], leg_handles[5]],
        loc="center", bbox_to_anchor=(leg_x_center, 0.128 / fig_h),
        ncol=3, frameon=False, fontsize=5.35,
        handlelength=0.95, handleheight=0.70, handletextpad=0.30,
        columnspacing=0.95, labelspacing=0.45,
    )

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        OUT_PDF, format="pdf", dpi=250, bbox_inches="tight", pad_inches=0.02,
        metadata={"Title": "HSA qualitative spatial transitions", "CreationDate": None},
    )
    fig.savefig(OUT_PNG, format="png", dpi=220, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"Saved: {OUT_PDF}")
    print(f"Saved: {OUT_PNG}")


if __name__ == "__main__":
    main()
