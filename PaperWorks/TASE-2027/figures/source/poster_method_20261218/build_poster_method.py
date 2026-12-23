#!/usr/bin/env python3
"""ScopeAD method figure for posters / two-column papers (editable PPTX).

Method source: PaperWorks/TASE-2027/sec_ko/3_method.tex
Example assets: figures/source/overview_v3 (MVTec AD 2 walnuts, 2-shot, seed 0).
No new inference. Raster images and histograms are real cached outputs;
bank circles, view icons and SFE bars are schematic.
Minimum font is 16.5 pt on a 17 in canvas (>= 6.5 pt at 17.5 cm width).
"""
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
from matplotlib import cm
from PIL import Image, ImageDraw
from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
CACHE = HERE.parent / "overview_v3"
SAMPLE = "walnuts_s02_006_shift_2"
ASSETS = HERE / "assets"
ASSETS.mkdir(exist_ok=True)
OUT = HERE / "scopead_poster_method.pptx"

W, H = 17.0, 8.3
FONT = "Times New Roman"
MIN_PT = 16.5
FH, FSUB, F, FS = 24, 18, 17.5, 16.5          # header, subtitle, label, small
INK = "222A30"; GRAY = "5F676E"; RULE = "B9C0C6"
TEAL = "2F8F86"; TEAL_M = "7CC0B7"
BLUE = "2F5F9E"; BLUE_L = "DCE6F3"
ORANGE = "D9823E"; ORANGE_L = "F6D3B5"; GREEN = "3E8E52"
L_COL = {5: "D9823E", 11: "6F9BD1", 23: "1F4E8C"}
ZMAX = 2.0
LAMBDA = 0.125      # sec_ko/4_experiments.tex
V = 8               # rotation candidates incl. base view

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(W), Inches(H)
slide = prs.slides.add_slide(prs.slide_layouts[6])
SH = slide.shapes


def rgb(h):
    return RGBColor.from_string(h)


def _line(shape, color, width, dash=None):
    if color is None:
        shape.line.fill.background(); return
    shape.line.color.rgb = rgb(color); shape.line.width = Pt(width)
    if dash:
        d = etree.SubElement(shape.line._get_or_add_ln(), qn("a:prstDash")); d.set("val", dash)


def _alpha(shp, a):
    clr = shp.fill._xPr.find(qn("a:solidFill"))[0]
    etree.SubElement(clr, qn("a:alpha")).set("val", str(int(a * 100000)))


def box(x, y, w, h, fill=None, line=RULE, lw=1.0, rounded=0.0, dash=None, alpha=None):
    shp = SH.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE,
                       Inches(x), Inches(y), Inches(w), Inches(h))
    if rounded:
        shp.adjustments[0] = rounded
    if fill:
        shp.fill.solid(); shp.fill.fore_color.rgb = rgb(fill)
        if alpha is not None:
            _alpha(shp, alpha)
    else:
        shp.fill.background()
    _line(shp, line, lw, dash)
    return shp


def oval(cx, cy, r, fill=TEAL_M, line=TEAL, lw=0.8):
    shp = SH.add_shape(MSO_SHAPE.OVAL, Inches(cx - r), Inches(cy - r), Inches(2 * r), Inches(2 * r))
    if fill:
        shp.fill.solid(); shp.fill.fore_color.rgb = rgb(fill)
    else:
        shp.fill.background()
    _line(shp, line, lw)
    return shp


def text(x, y, w, h, s, size=F, color=INK, bold=False, italic=False, align="c", anchor="m", runs=None):
    tb = SH.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = {"t": MSO_ANCHOR.TOP, "m": MSO_ANCHOR.MIDDLE, "b": MSO_ANCHOR.BOTTOM}[anchor]
    lines = s.split("\n") if runs is None else [None]
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}[align]
        for t, st in (runs if runs is not None else [(ln, {})]):
            sz = st.get("size", size)
            assert sz >= MIN_PT, (t, sz)
            r = p.add_run(); r.text = t
            fo = r.font; fo.name = FONT; fo.size = Pt(sz)
            fo.bold = st.get("bold", bold); fo.italic = st.get("italic", italic)
            fo.color.rgb = rgb(st.get("color", color))
            if st.get("sub"):
                r._r.get_or_add_rPr().set("baseline", "-25000")
    return tb


def _head(shp):
    e = etree.SubElement(shp.line._get_or_add_ln(), qn("a:tailEnd"))
    e.set("type", "triangle"); e.set("w", "med"); e.set("len", "med")


def arrow(pts, color=INK, lw=1.8, dash=None, head=True):
    if len(pts) == 2:
        (x1, y1), (x2, y2) = pts
        c = SH.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    else:
        fb = SH.build_freeform(Inches(pts[0][0]), Inches(pts[0][1]), scale=1.0)
        fb.add_line_segments([(Inches(px), Inches(py)) for px, py in pts[1:]], close=False)
        c = fb.convert_to_shape(); c.fill.background()
    _line(c, color, lw, dash)
    if head:
        _head(c)
    return c


def poly(pts, fill=None, line=INK, lw=1.0, close=True, alpha=None):
    fb = SH.build_freeform(Inches(pts[0][0]), Inches(pts[0][1]), scale=1.0)
    fb.add_line_segments([(Inches(px), Inches(py)) for px, py in pts[1:]], close=close)
    shp = fb.convert_to_shape()
    if fill:
        shp.fill.solid(); shp.fill.fore_color.rgb = rgb(fill)
        if alpha is not None:
            _alpha(shp, alpha)
    else:
        shp.fill.background()
    _line(shp, line, lw)
    return shp


def pic(path, x, y, w=None, h=None, border=None, lw=1.0):
    p = SH.add_picture(str(path), Inches(x), Inches(y), Inches(w) if w else None, Inches(h) if h else None)
    if border:
        _line(p, border, lw)
    return p


def badge(cx, cy, n, color=TEAL):
    o = oval(cx, cy, 0.25, fill=color, line=None)
    tf = o.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = str(n)
    r.font.name = FONT; r.font.size = Pt(22); r.font.bold = True; r.font.color.rgb = rgb("FFFFFF")


def header(x, y, n, title, sub, color=TEAL, w=6.0, sub_runs=None):
    badge(x + 0.25, y + 0.27, n, color)
    text(x + 0.62, y - 0.04, w, 0.42, title, FH, INK, bold=True, align="l")
    text(x + 0.62, y + 0.38, w, 0.32, sub, FSUB, color, italic=True, align="l", runs=sub_runs)


def cm_runs(before="", after="", **st):
    return [(before + "c", dict(st)), ("m", dict(st, sub=True)), (after, dict(st))] if after else \
        [(before + "c", dict(st)), ("m", dict(st, sub=True))]


# ------------------------------------------------------------------ assets
data = np.load(CACHE / f"{SAMPLE}_cache.npz")
stats = json.loads((CACHE / f"{SAMPLE}_stats.json").read_text())
CYAN = (0, 235, 255); LIME = (110, 255, 60)


def save_rgb(arr, name):
    p = ASSETS / f"{name}.png"; Image.fromarray(arr).save(p); return p


def save_map(arr, name, gt=None, mark=None):
    a = (cm.inferno(np.clip(arr / ZMAX, 0, 1))[..., :3] * 255).astype(np.uint8)
    if gt is not None:
        m = gt > 127
        edge = m & ~(np.roll(m, 1, 0) & np.roll(m, -1, 0) & np.roll(m, 1, 1) & np.roll(m, -1, 1))
        for _ in range(2):
            edge = edge | np.roll(edge, 1, 0) | np.roll(edge, 1, 1)
        a[edge] = LIME
    img = Image.fromarray(a)
    if mark is not None:
        d = ImageDraw.Draw(img); cx, cy = mark; r = 42
        d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=CYAN, width=8)
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            d.line([cx + dx * (r + 6), cy + dy * (r + 6), cx + dx * (r + 40), cy + dy * (r + 40)], fill=CYAN, width=8)
    p = ASSETS / f"{name}.png"; img.save(p); return p


def rotated(arr, deg, name):
    h, w = arr.shape[:2]; pad = max(h, w) // 2
    big = np.pad(arr, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
    im = Image.fromarray(big).rotate(deg, resample=Image.BICUBIC)
    s = min(h, w); cx, cy = big.shape[1] // 2, big.shape[0] // 2
    im = im.crop((cx - s // 2, cy - s // 2, cx + s // 2, cy + s // 2))
    p = ASSETS / f"{name}.png"; im.save(p); return p


def square(arr, name):
    h, w = arr.shape[:2]; s = min(h, w); x0 = (w - s) // 2; y0 = (h - s) // 2
    return save_rgb(np.ascontiguousarray(arr[y0:y0 + s, x0:x0 + s]), name)


mark = stats["marked_pixel_cache_xy"]
step = 360 / V
A = dict(sup0=save_rgb(data["support_0"], "support_0"), sup1=save_rgb(data["support_1"], "support_1"),
         sup0_sq=square(data["support_0"], "support_0_square"),
         rot1=rotated(data["support_0"], step, "support_0_rot45"),
         rot2=rotated(data["support_0"], 2 * step, "support_0_rot90"),
         query=save_rgb(data["rgb"], "query"),
         final=save_map(data["A_final"], "anomaly_map"))
for l in (5, 11, 23):
    A[f"z{l}"] = save_map(data[f"z_L{l}_r672"], f"z_L{l}_r672")
for r in (448, 672, 896, 1120):
    A[f"S{r}"] = save_map(data[f"S_r{r}"], f"S_r{r}")
cb = (cm.inferno(np.linspace(0, 1, 256))[None, :, :3] * 255).astype(np.uint8).repeat(16, 0)
A["cbar"] = save_rgb(cb, "colorbar")
ASP = data["rgb"].shape[0] / data["rgb"].shape[1]
hist = stats["lso_histograms"]


def curve(key, x0, y0, w, h, xmax, scale=1.0, color=BLUE, lw=2.0, tail_from=None, smooth=3):
    e = np.array(hist[key]["edges"]) / scale; d = np.array(hist[key]["density"], float)
    d = np.convolve(d, np.ones(smooth) / smooth, mode="same")
    c = 0.5 * (e[1:] + e[:-1]); keep = c <= xmax; c, d = c[keep], d[keep]; d = d / d.max()
    X = lambda v: x0 + w * v / xmax
    pts = [(X(ci), y0 + h - h * di) for ci, di in zip(c, d)]
    if tail_from is not None:
        tail = [(X(ci), y0 + h - h * di) for ci, di in zip(c, d) if ci >= tail_from]
        poly([(X(tail_from), y0 + h)] + tail + [(tail[-1][0], y0 + h)], ORANGE_L, None, 0, alpha=0.9)
    poly(pts, None, color, lw, close=False)




def view_icon(cx, cy, deg, kind):
    s = 0.2; a = math.radians(deg)
    pts = [(cx + dx * math.cos(a) - dy * math.sin(a), cy + dx * math.sin(a) + dy * math.cos(a))
           for dx, dy in [(-s, -s), (s, -s), (s, s), (-s, s), (-s, -s)]]
    col = {"keep": GREEN, "off": ORANGE, "drop": "9AA0A6"}[kind]
    poly(pts, "FFFFFF", col, 1.8, close=False)
    if kind == "keep":
        poly([(cx - 0.1, cy), (cx - 0.02, cy + 0.09), (cx + 0.12, cy - 0.1)], None, GREEN, 2.6, close=False)
    elif kind == "off":
        box(cx - 0.13, cy - 0.04, 0.26, 0.08, ORANGE_L, ORANGE, 0.9)
    else:
        arrow([(cx - 0.11, cy - 0.11), (cx + 0.11, cy + 0.11)], "9AA0A6", 2.2, head=False)
        arrow([(cx - 0.11, cy + 0.11), (cx + 0.11, cy - 0.11)], "9AA0A6", 2.2, head=False)


# ------------------------------------------------------------------ layout
def card(x0, x1, y0, y1, n, title):
    box(x0, y0, x1 - x0, y1 - y0, "FFFFFF", RULE, 1.3, rounded=0.035)
    badge(x0 + 0.37, y0 + 0.36, n)
    text(x0 + 0.72, y0 + 0.13, x1 - x0 - 0.8, 0.45, title, FH, INK, bold=True, align="l")


T0, T1 = 0.25, 3.1           # top row: built once from normal supports
B0, B1 = 3.75, 8.05          # bottom row: query
SPINE = 6.0
E = (0.25, 6.4); NT = (6.75, 12.7)
M = (2.4, 6.4); AL = (6.75, 9.35); FU = (9.7, 15.25)
card(*E, T0, T1, 1, "Expand coverage")
card(*NT, T0, T1, 2, "Normal tail scale")
card(*M, B0, B1, 3, "Density match")
card(*AL, B0, B1, 4, "Align tails")
card(*FU, B0, B1, 5, "Fuse scales")
text(12.95, 1.0, 3.8, 1.0, "Steps 1\u20132: built once\nfrom normal supports", F, GRAY, italic=True, align="l")

# ------------------------------------------------------------------ 1 expand
sw = 1.1; sh = sw * ASP
pic(A["sup1"], 0.65, 1.0, sw, sh, border="FFFFFF", lw=1.5)
pic(A["sup0"], 0.5, 1.13, sw, sh, border="FFFFFF", lw=1.5)
text(0.35, 2.15, 1.5, 0.32, "supports", FS, GRAY)
arrow([(1.88, 1.6), (2.25, 1.6)], INK, 2.2)
rs = 0.72
for i, key in enumerate(("rot2", "rot1", "sup0_sq")):
    pic(A[key], 2.68 - 0.15 * i, 0.98 + 0.14 * i, rs, rs, border=TEAL, lw=1.2)
text(2.15, 2.15, 1.6, 0.32, "+ rotations", FS, TEAL, bold=True)
arrow([(3.5, 1.6), (3.87, 1.6)], INK, 2.2)
gx0, gy0, tw, th = 4.55, 1.0, 0.36, 0.3
rng = np.random.default_rng(3)
for i, l in enumerate((5, 11, 23)):
    y = gy0 + i * 0.37
    text(3.95, y - 0.02, 0.52, th + 0.04, f"L{l}", FS, L_COL[l], bold=True, align="r")
    for j in range(4):
        x = gx0 + j * 0.42
        box(x, y, tw, th, "FFFFFF", TEAL_M, 0.9, rounded=0.15)
        for (u, v, rad) in [(0.2, 0.5, 0.07), (0.45, 0.35, 0.04), (0.65, 0.62, 0.05), (0.85, 0.36, 0.028)]:
            oval(x + u * tw, y + v * th, rad * (0.85 + 0.3 * rng.random()), TEAL_M, TEAL, 0.5)
text(4.35, 2.15, 1.9, 0.32, "12 banks", FS, INK, bold=True)

# ------------------------------------------------------------------ 2 normal tail
iw = 0.85; ih = iw * ASP
pic(A["sup0"], 7.05, 1.05, iw, ih, border=BLUE, lw=1.8)
arrow([(7.95, 1.05 + ih / 2), (8.3, 1.05 + ih / 2)], TEAL, 2.2)
box(8.35, 1.05, iw, ih, "FFFFFF", TEAL, 1.5, rounded=0.1)
for (u, v, rad) in [(0.3, 0.4, 0.12), (0.62, 0.6, 0.08), (0.76, 0.28, 0.055), (0.38, 0.76, 0.045)]:
    oval(8.35 + u * iw, 1.05 + v * ih, rad)
text(6.9, 2.15, 2.5, 0.32, "leave one source out", FS, GRAY)
arrow([(6.4 - 0.1, 1.48), (6.75 + 0.1, 1.48)], INK, 2.2)
arrow([(9.35, 1.5), (9.75, 1.5)], INK, 2.2)
hx, hy, hw, hh = 9.95, 1.2, 2.15, 0.95
k = "L23_r672"; q = hist[k]["q95"]; xmax = 0.5; qx = hx + hw * q / xmax
curve(k, hx, hy, hw, hh, xmax, color=TEAL, lw=2.2, tail_from=q)
arrow([(hx, hy + hh), (hx + hw + 0.08, hy + hh)], GRAY, 1.2)
arrow([(qx, hy - 0.2), (qx, hy + hh)], TEAL, 1.8, dash="dash", head=False)
text(qx - 1.3, 2.3, 2.0, 0.34, "", runs=cm_runs("Q95 = ", bold=True, color=TEAL))

# links into the query row
arrow([(5.36, 2.55), (5.36, 3.85)], TEAL, 2.6)
text(5.45, 3.2, 1.0, 0.3, "banks", FS, TEAL, bold=True, align="l")
arrow([(qx, 2.72), (qx, 3.4), (9.15, 3.4), (9.15, 3.85)], TEAL, 2.6)
text(9.25, 3.42, 0.6, 0.3, "", runs=cm_runs(bold=True, color=TEAL), align="l")

# ------------------------------------------------------------------ query
qw = 1.75; qh = qw * ASP
pic(A["query"], 0.3, SPINE - qh / 2, qw, qh, border=BLUE, lw=2.0)
text(0.3, SPINE - qh / 2 - 0.42, qw, 0.34, "query", F, BLUE, bold=True)
for a, b in ((2.05, M[0]), (M[1], AL[0]), (AL[1], FU[0]), (FU[1], 15.5)):
    arrow([(a + 0.03, SPINE), (b + 0.12, SPINE)], INK, 3.0)

# ------------------------------------------------------------------ 3 match
for i, (deg, kind, lab, col) in enumerate([(0, "keep", "keep", GREEN), (25, "off", "offset", ORANGE),
                                           (60, "drop", "drop", "9AA0A6")]):
    cx = 2.95 + i * 0.95
    view_icon(cx, 4.85, deg, kind)
    text(cx - 0.5, 5.13, 1.0, 0.3, lab, FS, col, bold=True)
arrow([(3.9, 5.5), (3.9, 5.8)], INK, 2.0)


def qdiamond(cx, cy, s=0.13):
    d = SH.add_shape(MSO_SHAPE.DIAMOND, Inches(cx - s), Inches(cy - s), Inches(2 * s), Inches(2 * s))
    d.fill.solid(); d.fill.fore_color.rgb = rgb(BLUE); _line(d, None, 0)


sx = 2.7
for yy, dense in ((6.15, True), (7.0, False)):
    qdiamond(sx, yy)
    box(sx + 0.18, yy - 0.05, 1.0, 0.1, "3A3F44", None)
    if dense:
        for (u, v, rad) in [(0.0, 0.0, 0.14), (0.25, -0.11, 0.11), (0.26, 0.14, 0.1), (0.46, 0.02, 0.12)]:
            oval(sx + 1.31 + u, yy + v, rad)
        text(4.75, yy - 0.18, 1.5, 0.36, "d", F, INK, italic=True, align="l")
    else:
        oval(sx + 1.24, yy, 0.06)
        box(sx + 1.32, yy - 0.05, 0.5, 0.1, ORANGE, None)
        text(4.62, yy - 0.18, 1.75, 0.36, "", runs=[("d", {"italic": True}), (" + penalty", {"color": ORANGE, "bold": True})], align="l")
qdiamond(2.7, 7.62, 0.1)
text(2.88, 7.46, 1.4, 0.32, "query patch", FS, GRAY, align="l")
oval(4.4, 7.62, 0.09)
text(4.55, 7.46, 1.6, 0.32, "normal mass", FS, GRAY, align="l")

# ------------------------------------------------------------------ 4 align
ax0, pw, ph = 6.95, 1.95, 0.75
by = 4.75
for l in (5, 11, 23):
    kk = f"L{l}_r672"
    curve(kk, ax0, by, pw, ph, 0.5, color=L_COL[l], lw=1.8)
    xq = ax0 + pw * hist[kk]["q95"] / 0.5
    arrow([(xq, by - 0.05), (xq, by + ph)], L_COL[l], 1.5, dash="dash", head=False)
arrow([(ax0, by + ph), (ax0 + pw + 0.08, by + ph)], GRAY, 1.2)
arrow([(7.75, 5.65), (7.75, 6.15)], TEAL, 2.4)
text(7.9, 5.7, 1.0, 0.4, "", runs=cm_runs("\u00f7 ", size=20, bold=True, color=TEAL), align="l")
ay = 6.35
for l in (5, 11, 23):
    kk = f"L{l}_r672"
    curve(kk, ax0, ay, pw, ph, 1.6, scale=hist[kk]["q95"], color=L_COL[l], lw=1.8)
x1 = ax0 + pw / 1.6
arrow([(x1, ay - 0.05), (x1, ay + ph)], TEAL, 1.8, dash="dash", head=False)
arrow([(ax0, ay + ph), (ax0 + pw + 0.08, ay + ph)], GRAY, 1.2)
text(x1 - 0.2, ay + ph + 0.03, 0.4, 0.3, "1", F, TEAL, bold=True)

# ------------------------------------------------------------------ 5 fuse
mw = 0.78; mh = mw * ASP; lx = 10.45
for i, l in enumerate((23, 11, 5)):
    yy = SPINE - mh / 2 + (i - 1) * 0.86
    pic(A[f"z{l}"], lx, yy, mw, mh, border=L_COL[l], lw=2.4)
    text(9.8, yy + mh / 2 - 0.3, 0.6, 0.6, f"L{l}\n" + {23: "\u00d70.5", 11: "\u00d70.5", 5: "\u00d7\u03bb"}[l],
         FS, L_COL[l], bold=True, align="r")
    arrow([(lx + mw + 0.04, yy + mh / 2), (11.44, SPINE + (i - 1) * 0.12)], L_COL[l], 2.0)
px = 11.6
oval(px, SPINE, 0.17, "FFFFFF", INK, 1.8)
arrow([(px - 0.1, SPINE), (px + 0.1, SPINE)], INK, 1.8, head=False)
arrow([(px, SPINE - 0.1), (px, SPINE + 0.1)], INK, 1.8, head=False)
arrow([(px + 0.18, SPINE), (11.95, SPINE)], INK, 2.0)
rw = 0.6; rh = rw * ASP; pitch = 0.62
ry0 = SPINE - (3 * pitch + rh) / 2
for i, r in enumerate((448, 672, 896, 1120)):
    y = ry0 + i * pitch
    pic(A[f"S{r}"], 12.0, y, rw, rh, border=RULE, lw=1.0)
    text(12.65, y + rh / 2 - 0.16, 0.5, 0.32, str(r), FS, GRAY, align="l")
arrow([(13.17, SPINE), (13.4, SPINE)], INK, 2.0)
vals = [1 / 16, 7 / 48, 13 / 48, 25 / 48]; wts = ["1/16", "7/48", "13/48", "25/48"]
for i, (v, wlab) in enumerate(zip(vals, wts)):
    y = SPINE - 0.78 + i * 0.42
    box(13.5, y, v * 1.6, 0.27, BLUE_L, BLUE, 1.0)
    text(13.56 + v * 1.6, y - 0.03, 0.6, 0.32, wlab, FS, BLUE, align="l")
arrow([(13.5, SPINE - 0.88), (13.5, SPINE + 0.9)], GRAY, 1.2, head=False)
for xx, lab in ((10.0, "layers"), (11.7, "resolutions"), (13.3, "rank weights")):
    text(xx, 4.38, 1.85, 0.32, lab, FS, INK, bold=True, align="l")
text(13.3, 7.15, 1.9, 0.32, "sorted per pixel", FS, GRAY, align="l")

# ------------------------------------------------------------------ output
fw = 1.15; fh = fw * ASP
pic(A["final"], 15.55, SPINE - fh / 2, fw, fh, border=INK, lw=2.0)
text(15.45, SPINE - fh / 2 - 0.72, 1.35, 0.65, "anomaly\nmap", F, INK, bold=True)

for el in list(slide.shapes._spTree.iter(qn("p:style"))):
    el.getparent().remove(el)
prs.save(OUT)
print(OUT)
