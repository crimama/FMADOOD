#!/usr/bin/env python3
"""ScopeAD main figure drawn from one shape list -> PPTX (editable) + PDF/SVG/PNG.

Geometry follows the paper-main-figure prompt for sec_ko/3_method.tex.
Coordinates are inches, origin at the top-left corner.
"""
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Circle
from matplotlib.lines import Line2D
from pptx import Presentation
from pptx.util import Emu, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.oxml.ns import qn
from lxml import etree

OUT = Path(__file__).resolve().parent
STEM = "scopead_main_vector"
W, H = 7.16, 3.58
FONT_MPL, FONT_PPT = "Liberation Sans", "Arial"

DARK = "#3A3A3A"; GRAY = "#8A8F94"; STAGE = "#C3C8CD"
TEAL = "#2F8F86"; TEAL_L = "#D3EBE7"; TEAL_M = "#7CC0B7"
BLUE = "#3567B0"; APRI = "#F2B380"; APRI_D = "#D9823E"
GREEN = "#4C9A5B"
RES = {"448": "#A9BCDD", "672": "#EDCB91", "896": "#AFD3A6", "1120": "#CFB0D2"}

S = []  # shape list

def rect(x, y, w, h, fill=None, line=DARK, lw=0.7, dash=False, r=0.0):
    S.append(dict(k="rect", x=x, y=y, w=w, h=h, fill=fill, line=line, lw=lw, dash=dash, r=r))

def circ(cx, cy, rad, fill=TEAL_M, line=TEAL, lw=0.6):
    S.append(dict(k="circ", cx=cx, cy=cy, rad=rad, fill=fill, line=line, lw=lw))

def poly(pts, fill=None, line=DARK, lw=0.7, closed=True, dash=False):
    S.append(dict(k="poly", pts=pts, fill=fill, line=line, lw=lw, closed=closed, dash=dash))

def arrow(pts, color=DARK, lw=0.8, dash=False):
    S.append(dict(k="arrow", pts=pts, color=color, lw=lw, dash=dash))

def txt(x, y, s, size=7.0, color=DARK, ha="center", va="center", bold=False, italic=False):
    S.append(dict(k="text", x=x, y=y, s=s, size=size, color=color, ha=ha, va=va, bold=bold, italic=italic))

def rot_square(cx, cy, side, deg):
    h = side / 2; a = math.radians(deg)
    return [(cx + dx * math.cos(a) - dy * math.sin(a), cy + dx * math.sin(a) + dy * math.cos(a))
            for dx, dy in [(-h, -h), (h, -h), (h, h), (-h, h)]]

def _curve(n):
    return [((i / n * 6.0) ** 1.6) * math.exp(-(i / n * 6.0) / 0.9) for i in range(n + 1)]

def density(x0, base, width, height, n=40):
    """One-sided curve with a long right tail (schematic)."""
    v = _curve(n); vmax = max(v)
    return [(x0 + i / n * width, base - height * v[i] / vmax) for i in range(n + 1)]

def tail_frac(q=0.95, n=400):
    v = _curve(n); tot = sum(v); c = 0
    for i, a in enumerate(v):
        c += a
        if c / tot >= q:
            return i / n
    return 1.0

TF = tail_frac()

# ---------------------------------------------------------------- layout
M = 0.04 * W                       # outer margin
X0, X1, Y0, Y1 = M, W - M, M, H - M
CW = X1 - X0
fx = lambda p: X0 + p * CW
TOP0, TOP1 = Y0, Y0 + 0.32 * (Y1 - Y0)
BOT0, BOT1 = TOP1 + 0.11, Y1
TS = 7.6   # stage title size
LS = 6.8   # label size
layers = ["L5", "L11", "L23"]; scales = ["448", "672", "896", "1120"]
A1, C0, C1, D0 = 0.476, 0.488, 0.672, 0.688   # stage edges (fractions of content width)
B0, Q1 = 0.137, 0.123                          # matching start, query column end

def stage(x0, y0, x1, y1, title):
    rect(x0, y0, x1 - x0, y1 - y0, line=STAGE, lw=0.8, r=0.06)
    if title:
        txt(x0 + 0.08, y0 + 0.12, title, TS, ha="left", bold=True)

# ---- (a) Coverage expansion (top band, left)
stage(fx(0), TOP0, fx(A1), TOP1, "(a) Coverage expansion")
sq = 0.27; sy = TOP0 + 0.31
s0 = fx(0) + 0.10
for sx in [s0, s0 + sq + 0.06]:
    rect(sx, sy, sq, sq, fill="#FFFFFF", line=GRAY, lw=0.6)
sup_r = s0 + 2 * sq + 0.06
lab_y = sy + sq + 0.14
txt((s0 + sup_r) / 2, lab_y, "Normal supports", LS - 0.3)
fcx, fcy, fs = sup_r + 0.42, sy + sq / 2, 0.22
piv = (fcx, fcy + 0.24)
def rot_about(pts, c, deg):
    a = math.radians(deg)
    return [(c[0] + (x - c[0]) * math.cos(a) - (y - c[1]) * math.sin(a),
             c[1] + (x - c[0]) * math.sin(a) + (y - c[1]) * math.cos(a)) for x, y in pts]
for d in (-26, -13, 13, 26):
    poly(rot_about(rot_square(fcx, fcy, fs, 0), piv, d), fill="#FFFFFF", line=TEAL, lw=0.6, dash=True)
poly(rot_square(fcx, fcy, fs, 0), fill="#FFFFFF", line=TEAL, lw=1.0)
txt(fcx, lab_y, "Rotated views", LS - 0.3)
arrow([(sup_r + 0.04, fcy), (fcx - 0.22, fcy)])
gx, gy = fcx + 0.56, fcy
poly([(gx - 0.13, gy - 0.12), (gx - 0.13, gy + 0.12)], line=DARK, lw=1.4, closed=False)
poly([(gx + 0.13, gy - 0.12), (gx + 0.13, gy + 0.12)], line=DARK, lw=1.4, closed=False)
poly([(gx - 0.13, gy + 0.03), (gx + 0.08, gy - 0.08)], line=TEAL, lw=1.4, closed=False)
circ(gx - 0.13, gy + 0.03, 0.022, fill=TEAL, line=TEAL)
txt(gx, lab_y, "Class gate", LS - 0.3)
arrow([(fcx + 0.22, fcy), (gx - 0.18, fcy)])
cw, ch, gap = 0.205, 0.15, 0.02
gx0, gy0 = fx(A1) - 0.06 - (4 * cw + 3 * gap), TOP0 + 0.27
for j, s in enumerate(scales):
    txt(gx0 + j * (cw + gap) + cw / 2, gy0 - 0.075, s, 5.8, color=GRAY)
patterns = [[0.033, 0.024, 0.015, 0.020, 0.011], [0.029, 0.020, 0.026, 0.012, 0.017],
            [0.022, 0.031, 0.014, 0.019, 0.010], [0.026, 0.018, 0.030, 0.013, 0.020]]
for i, l in enumerate(layers):
    txt(gx0 - 0.04, gy0 + i * (ch + gap) + ch / 2, l, 5.8, color=GRAY, ha="right")
    for j in range(4):
        cx0, cy0 = gx0 + j * (cw + gap), gy0 + i * (ch + gap)
        rect(cx0, cy0, cw, ch, fill="#F7FBFA", line=TEAL_M, lw=0.5, r=0.03)
        for k, rad in enumerate(patterns[(i + j) % 4]):
            circ(cx0 + 0.033 + k * 0.035, cy0 + ch / 2 + (0.02 if k % 2 else -0.02) * (0.4 if rad > 0.03 else 1), rad, lw=0.4)
grid_r = gx0 + 4 * cw + 3 * gap
grid_b = gy0 + 3 * ch + 2 * gap
grid_cx = (gx0 + grid_r) / 2
txt(grid_cx, grid_b + 0.10, "12 observation banks", LS)
arrow([(gx + 0.17, fcy), (gx0 - 0.19, fcy)])

# ---- Q95 reference group (top band, above alignment stage)
qx0, qx1 = fx(C0), fx(C1)
stage(qx0, TOP0, qx1, TOP1, None)
txt((qx0 + qx1) / 2, TOP0 + 0.14, "Normal score tails", LS)
cb = TOP0 + 0.74; cx_ = qx0 + 0.12
widths = [0.50, 0.72, 0.92]; heights = [0.36, 0.30, 0.25]; cols = ["#7CC0B7", TEAL, "#1F6A63"]
for wv, hv, c in zip(widths, heights, cols):
    poly(density(cx_, cb, wv, hv), fill=None, line=c, lw=0.9, closed=False)
    tx = cx_ + TF * wv
    poly([(tx, cb - hv * 0.62), (tx, cb + 0.02)], line=c, lw=0.7, closed=False, dash=True)
poly([(cx_, cb), (cx_ + 0.97, cb)], line=GRAY, lw=0.5, closed=False)
txt(cx_ + TF * 0.92 + 0.05, cb - 0.25, "Q95", LS, color=TEAL, ha="left", bold=True)
arrow([(fx(A1) + 0.005, fcy), (qx0 - 0.005, fcy)], color=TEAL)

# ---------------------------------------------------------------- bottom band
qsz = 0.50
qx, qy = (fx(0) + fx(Q1)) / 2 - qsz / 2, BOT0 + 0.26
txt(qx + qsz / 2, BOT0 + 0.11, "Query", TS, color=BLUE, bold=True)
rect(qx, qy, qsz, qsz, fill="#FFFFFF", line=BLUE, lw=0.9)
sel_y = qy + qsz + 0.20
txt(fx(0) + 0.06, sel_y, "Select views", LS + 0.2, ha="left", bold=True)
vx = fx(0) + 0.17
for k, (deg, lab, col) in enumerate([(22, "Keep", GREEN), (-30, "+ Offset", APRI_D), (60, "Drop", GRAY)]):
    vy = sel_y + 0.24 + k * 0.25
    poly(rot_square(vx, vy, 0.15, deg), fill="#FFFFFF", line=TEAL, lw=0.6, dash=True)
    if k == 0:
        poly([(vx - 0.05, vy), (vx - 0.012, vy + 0.04), (vx + 0.06, vy - 0.05)], line=GREEN, lw=1.3, closed=False)
    elif k == 1:
        rect(vx - 0.065, vy - 0.02, 0.13, 0.04, fill=APRI, line=APRI_D, lw=0.4)
    else:
        poly([(vx - 0.05, vy - 0.05), (vx + 0.05, vy + 0.05)], line=GRAY, lw=1.2, closed=False)
        poly([(vx - 0.05, vy + 0.05), (vx + 0.05, vy - 0.05)], line=GRAY, lw=1.2, closed=False)
    txt(vx + 0.16, vy, lab, LS - 0.2, color=col, ha="left")

# ---- (b) mass-aware matching
bx0, bx1 = fx(B0), fx(A1)
stage(bx0, BOT0, bx1, BOT1, "(b) Mass-aware matching")
txt((bx0 + bx1) / 2, BOT0 + 0.38, "Saturated free energy (SFE)", LS + 0.5)
dmx = bx0 + 0.24; bar0 = dmx + 0.13; bar1 = bar0 + 0.95
def diamond(cx, cy, s=0.07):
    poly([(cx, cy - s), (cx + s, cy), (cx, cy + s), (cx - s, cy)], fill=BLUE, line=BLUE, lw=0.5)
for case, cy in enumerate([BOT0 + 0.76, BOT0 + 1.24]):
    diamond(dmx, cy)
    rect(bar0, cy - 0.022, bar1 - bar0, 0.044, fill=DARK, line=DARK, lw=0.3)
    txt((bar0 + bar1) / 2, cy - 0.11, "d", LS + 0.8, italic=True)
    if case == 0:
        for (ox, oy, rr) in [(0.095, 0.0, 0.085), (0.245, -0.065, 0.075), (0.245, 0.085, 0.068), (0.39, 0.015, 0.08)]:
            circ(bar1 + ox, cy + oy, rr, lw=0.6)
        txt(bar1 + 0.245, cy + 0.235, "High mass", LS, color=TEAL)
    else:
        circ(bar1 + 0.035, cy, 0.03, lw=0.6)
        rect(bar1 + 0.08, cy - 0.022, 0.40, 0.044, fill=APRI, line=APRI_D, lw=0.4)
        txt(bar1 + 0.035, cy + 0.13, "Low mass", LS, color=TEAL)
        txt(bar1 + 0.28, cy - 0.11, "Penalty", LS, color=APRI_D)

# ---- (c) tail alignment
cx0s, cx1s = fx(C0), fx(C1)
stage(cx0s, BOT0, cx1s, BOT1, "(c) Tail alignment")
abase = BOT0 + 1.00
lw0 = cx0s + 0.09
for wv, hv, c in zip([0.20, 0.30, 0.40], heights, cols):
    poly(density(lw0, abase, wv, hv), fill=None, line=c, lw=0.9, closed=False)
poly([(lw0, abase), (lw0 + 0.42, abase)], line=GRAY, lw=0.5, closed=False)
ar0 = lw0 + 0.45
arrow([(ar0, abase - 0.13), (ar0 + 0.16, abase - 0.13)])
txt(ar0 + 0.08, abase - 0.52, "Divide by Q95", LS)
rw0 = ar0 + 0.20; target = rw0 + 0.28
for hv, c in zip(heights, cols):
    poly(density(rw0, abase, 0.28 / TF, hv), fill=None, line=c, lw=0.9, closed=False)
poly([(target, abase - 0.36), (target, abase + 0.02)], line=TEAL, lw=0.8, closed=False, dash=True)
poly([(rw0, abase), (rw0 + 0.40, abase)], line=GRAY, lw=0.5, closed=False)
txt(target, abase + 0.13, "1", LS + 0.4, color=TEAL, bold=True)

# ---- (d) fusion and aggregation (full height, read top to bottom)
dx0, dx1 = fx(D0), fx(1.0)
stage(dx0, TOP0, dx1, BOT1, "(d) Fusion and aggregation")
col = dx0 + 0.62 * (dx1 - dx0)          # shared centre line of the right-hand stack
ms, mg = 0.30, 0.17
my = TOP0 + 0.50
mxs = [col - 1.5 * ms - mg + k * (ms + mg) for k in range(3)]
plus = (col, my + ms + 0.30)
for l, mx in zip(layers, mxs):
    txt(mx + ms / 2, my - 0.09, l, LS - 0.2, color=GRAY)
    rect(mx, my, ms, ms, fill="#FFFFFF", line=GRAY, lw=0.6)
    sx_ = mx + ms / 2
    arrow([(sx_, my + ms + 0.03), (plus[0] + (sx_ - plus[0]) * 0.12, plus[1] - 0.075)], lw=0.6)
circ(plus[0], plus[1], 0.065, fill="#FFFFFF", line=DARK, lw=0.7)
poly([(plus[0] - 0.035, plus[1]), (plus[0] + 0.035, plus[1])], line=DARK, lw=0.8, closed=False)
poly([(plus[0], plus[1] - 0.035), (plus[0], plus[1] + 0.035)], line=DARK, lw=0.8, closed=False)
rs, rg = 0.13, 0.065
roww = 4 * rs + 3 * rg; rx0 = col - roww / 2
iy = plus[1] + 0.24
arrow([(plus[0], plus[1] + 0.07), (plus[0], iy - 0.03)])
for k, s in enumerate(scales):
    x = rx0 + k * (rs + rg)
    rect(x, iy, rs, rs, fill=RES[s], line=GRAY, lw=0.4)
    txt(x + rs / 2, iy + rs + 0.075, s, 5.6, color=GRAY)
sy2 = iy + rs + 0.38
arrow([(col, iy + rs + 0.15), (col, sy2 - 0.03)])
txt(rx0 - 0.08, sy2 + rs / 2, "Sorted per pixel", LS - 0.2, ha="right")
order = ["1120", "896", "448", "672"]
wts = [1 / 16, 7 / 48, 13 / 48, 25 / 48]
bbase = sy2 + rs + 0.33
for k, (s, wv) in enumerate(zip(order, wts)):
    x = rx0 + k * (rs + rg)
    rect(x, sy2, rs, rs, fill=RES[s], line=GRAY, lw=0.4)
    bh = 0.28 * wv / wts[-1]
    rect(x + 0.02, bbase - bh, rs - 0.04, bh, fill="#9AA0A6", line="#9AA0A6", lw=0.3)
poly([(rx0 - 0.02, bbase), (rx0 + roww + 0.02, bbase)], line=GRAY, lw=0.5, closed=False)
txt(rx0 - 0.08, bbase - 0.12, "Rank weights", LS - 0.2, ha="right")
amsz = 0.50
amy = BOT1 - 0.10 - amsz
arrow([(col, bbase + 0.05), (col, amy - 0.03)])
rect(col - amsz / 2, amy, amsz, amsz, fill="#FFFFFF", line=DARK, lw=0.9)
txt(col - amsz / 2 - 0.08, amy + amsz / 2, "Anomaly map", LS + 0.2, ha="right", bold=True)

# ---------------------------------------------------------------- connections
bank_x = min(grid_cx - 0.25, bx1 - 0.3)
arrow([(bank_x, grid_b + 0.19), (bank_x, BOT0 - 0.01)], color=TEAL, lw=0.9)
qmid = (qx0 + qx1) / 2
arrow([(qmid, TOP1 + 0.005), (qmid, BOT0 - 0.005)], color=TEAL, lw=0.9)
lane = (fx(Q1) + bx0) / 2
mid_gap = (TOP1 + BOT0) / 2
arrow([(fcx, lab_y + 0.08), (fcx, mid_gap), (lane, mid_gap), (lane, sel_y), (fx(Q1) - 0.04, sel_y)], color=TEAL, lw=0.8, dash=True)
arrow([(qx + qsz + 0.03, qy + qsz / 2), (bx0 - 0.01, qy + qsz / 2)], color=BLUE, lw=1.0)
midy = BOT0 + 1.00
arrow([(bx1 + 0.005, midy), (cx0s - 0.005, midy)])
lane2 = (cx1s + dx0) / 2
arrow([(cx1s + 0.005, midy), (lane2, midy), (lane2, my + ms / 2), (mxs[0] - 0.04, my + ms / 2)])

# ---------------------------------------------------------------- backends
def render_mpl(paths):
    plt.rcParams.update({"pdf.fonttype": 42, "svg.fonttype": "none", "font.family": FONT_MPL})
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
    for z, s in enumerate(S):
        k = s["k"]
        if k == "rect":
            ls = (0, (3, 2)) if s["dash"] else "-"
            fc = s["fill"] or "none"; ec = s["line"] or "none"
            if s["r"] > 0:
                p = FancyBboxPatch((s["x"], s["y"]), s["w"], s["h"], boxstyle=f"round,pad=0,rounding_size={s['r']}",
                                   fc=fc, ec=ec, lw=s["lw"], ls=ls, zorder=z)
            else:
                x, y, w, h = s["x"], s["y"], s["w"], s["h"]
                p = Polygon([(x, y), (x + w, y), (x + w, y + h), (x, y + h)], closed=True, fc=fc, ec=ec,
                            lw=s["lw"], ls=ls, zorder=z, joinstyle="miter")
            ax.add_patch(p)
        elif k == "circ":
            ax.add_patch(Circle((s["cx"], s["cy"]), s["rad"], fc=s["fill"] or "none", ec=s["line"], lw=s["lw"], zorder=z))
        elif k == "poly":
            ls = (0, (3, 2)) if s["dash"] else "-"
            if s["closed"]:
                ax.add_patch(Polygon(s["pts"], closed=True, fc=s["fill"] or "none", ec=s["line"], lw=s["lw"], ls=ls, zorder=z))
            else:
                xs, ys = zip(*s["pts"])
                ax.add_line(Line2D(xs, ys, color=s["line"], lw=s["lw"], ls=ls, zorder=z, solid_capstyle="butt"))
        elif k == "arrow":
            pts = s["pts"]; ls = (0, (3, 2)) if s["dash"] else "-"
            (x1, y1), (x2, y2) = pts[-2], pts[-1]
            L = math.hypot(x2 - x1, y2 - y1); ux, uy = (x2 - x1) / L, (y2 - y1) / L
            hl, hw = 0.055, 0.024
            bx, by = x2 - ux * hl, y2 - uy * hl
            xs, ys = zip(*(pts[:-1] + [(bx, by)]))
            ax.add_line(Line2D(xs, ys, color=s["color"], lw=s["lw"], ls=ls, zorder=z, solid_capstyle="butt"))
            ax.add_patch(Polygon([(x2, y2), (bx - uy * hw, by + ux * hw), (bx + uy * hw, by - ux * hw)], closed=True,
                                 fc=s["color"], ec="none", zorder=z))
        elif k == "text":
            ax.text(s["x"], s["y"], s["s"], fontsize=s["size"], color=s["color"], ha=s["ha"], va=s["va"],
                    fontweight="bold" if s["bold"] else "normal", fontstyle="italic" if s["italic"] else "normal",
                    zorder=z + 1000)
    for p in paths:
        fig.savefig(p, dpi=300 if str(p).endswith(".png") else None)
    plt.close(fig)

def E(v):
    return Emu(int(round(v * 914400)))

def set_line(shape, color, lw, dash):
    if color is None:
        shape.line.fill.background(); return
    shape.line.color.rgb = RGBColor.from_string(color.lstrip("#").upper())
    shape.line.width = Pt(lw)
    if dash:
        shape.line.dash_style = MSO_LINE_DASH_STYLE.DASH

def set_fill(shape, color):
    if color is None:
        shape.fill.background()
    else:
        shape.fill.solid(); shape.fill.fore_color.rgb = RGBColor.from_string(color.lstrip("#").upper())

def no_shadow(shape):
    spPr = shape._element.spPr
    if spPr.find(qn("a:effectLst")) is None:
        etree.SubElement(spPr, qn("a:effectLst"))

def freeform(slide, pts, closed):
    b = slide.shapes.build_freeform(E(pts[0][0]), E(pts[0][1]), scale=1.0)
    b.add_line_segments([(E(x), E(y)) for x, y in pts[1:]], close=closed)
    return b.convert_to_shape()

def render_pptx(path):
    prs = Presentation(); prs.slide_width, prs.slide_height = E(W), E(H)
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    for s in S:
        k = s["k"]
        if k == "rect":
            kind = MSO_SHAPE.ROUNDED_RECTANGLE if s["r"] > 0 else MSO_SHAPE.RECTANGLE
            sh = slide.shapes.add_shape(kind, E(s["x"]), E(s["y"]), E(s["w"]), E(s["h"]))
            if s["r"] > 0:
                sh.adjustments[0] = min(0.5, s["r"] / min(s["w"], s["h"]))
            set_fill(sh, s["fill"]); set_line(sh, s["line"], s["lw"], s["dash"])
        elif k == "circ":
            r = s["rad"]
            sh = slide.shapes.add_shape(MSO_SHAPE.OVAL, E(s["cx"] - r), E(s["cy"] - r), E(2 * r), E(2 * r))
            set_fill(sh, s["fill"]); set_line(sh, s["line"], s["lw"], False)
        elif k == "poly":
            sh = freeform(slide, s["pts"], s["closed"])
            set_fill(sh, s["fill"] if s["closed"] else None); set_line(sh, s["line"], s["lw"], s["dash"])
        elif k == "arrow":
            sh = freeform(slide, s["pts"], False)
            set_fill(sh, None); set_line(sh, s["color"], s["lw"], s["dash"])
            ln = sh.line._get_or_add_ln()
            tail = etree.SubElement(ln, qn("a:tailEnd")); tail.set("type", "triangle"); tail.set("w", "med"); tail.set("len", "med")
        elif k == "text":
            bw = max(0.2, len(s["s"]) * s["size"] / 72 * 0.62 + 0.1); bh = s["size"] / 72 * 1.5
            x = {"left": s["x"], "center": s["x"] - bw / 2, "right": s["x"] - bw}[s["ha"]]
            sh = slide.shapes.add_textbox(E(x), E(s["y"] - bh / 2), E(bw), E(bh))
            tf = sh.text_frame; tf.word_wrap = False
            tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
            tf.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = tf.paragraphs[0]
            p.alignment = {"left": PP_ALIGN.LEFT, "center": PP_ALIGN.CENTER, "right": PP_ALIGN.RIGHT}[s["ha"]]
            run = p.add_run(); run.text = s["s"]
            f = run.font; f.name = FONT_PPT; f.size = Pt(s["size"]); f.bold = s["bold"]; f.italic = s["italic"]
            f.color.rgb = RGBColor.from_string(s["color"].lstrip("#").upper())
            continue
        no_shadow(sh)
    prs.save(path)

if __name__ == "__main__":
    render_mpl([OUT / f"{STEM}.pdf", OUT / f"{STEM}.svg", OUT / f"{STEM}.png"])
    render_pptx(OUT / f"{STEM}.pptx")
    print("shapes:", len(S))

