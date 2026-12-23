#!/usr/bin/env python3
"""Draw the T-ASE ScopeAD overview, using the bundled thumbnails (no inference).

Run: python3 scripts/draw_overview_v4.py. Requires Matplotlib, NumPy, Pillow
and Lato. Diagram units are PDF points. All symbols, arrows, and plots are
vector objects. The local matching and pixel examples are schematic; the
wallplugs images and final colored output are from the actual 2-shot split.
"""
from pathlib import Path
import hashlib
import json

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle, PathPatch
from matplotlib.path import Path as Shape
import numpy as np
from PIL import Image

FIG = Path(__file__).resolve().parents[1] / 'figures'
SRC = FIG / 'source' / 'overview_v4'
OUT = 'fig_scopead_overview_v4'
W, H = 514, 237
INK, MUTED, RULE = '#14283D', '#475D70', '#CAD6DE'
TEAL, MINT = '#087B71', '#E5F5F1'
ORANGE, BLUE, DEEP = '#C36523', '#427CBB', '#244F96'
RED, GOLD = '#B23A51', '#F1A834'
WHITE = '#FFFFFF'
LAYERS, SCALES = [5, 11, 23], [448, 672, 896, 1120]
ALPHA = [.125, .5, .5]
WEIGHTS = np.array([3, 7, 13, 25]) / 48
SCORES = np.array([.8, 1.8, .5, 1.1])  # worked pixel, not recovered from the heatmap
mpl.rcParams.update({'font.family': 'Lato', 'font.size': 7.6, 'mathtext.fontset': 'stix',
                     'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
                     'svg.hashsalt': 'scopead-4', 'axes.unicode_minus': False})

def label(x, y, s, size=7.6, color=INK, weight='normal', align='center', **kw):
    return ax.text(x, y, s, fontsize=size, ha=align, va='center', fontweight=weight,
                   color=color, zorder=9, **kw)


def line(points, color=RULE, lw=.65, z=3, **kw):
    ax.plot(*zip(*points), color=color, lw=lw, solid_capstyle='round',
            solid_joinstyle='round', zorder=z, **kw)


def poly(points, fc, edge='none', lw=.6, z=4):
    ax.add_patch(Polygon(points, closed=True, facecolor=fc, edgecolor=edge,
                         linewidth=lw, joinstyle='round', zorder=z))


def dot(x, y, r, fc, edge='none', lw=.55, z=5):
    ax.add_patch(Circle((x,y), r, fc=fc, ec=edge, lw=lw, zorder=z))


def box(x, y, w, h, fc, ec='none', lw=.6, radius=0, z=2):
    args = dict(fc=fc, ec=ec, lw=lw, zorder=z)
    if radius:
        p = FancyBboxPatch((x,y), w, h, boxstyle=f'round,pad=0,rounding_size={radius}', **args)
    else:
        p = Rectangle((x,y), w, h, **args)
    ax.add_patch(p)


def arrow(x1,y1,x2,y2,color=INK,lw=1,head=3.5):
    p = np.array([x2,y2]); u = p - [x1,y1]; u = u / np.linalg.norm(u)
    v = np.array([-u[1],u[0]]) * head * .55
    line([(x1,y1),p-u*head*.8],color,lw,5)
    poly([p, p-u*head+v, p-u*head-v],color,z=6)

def photograph(name,x,y,w,z=4):
    im = np.asarray(Image.open(SRC / (name+'.png')).convert('RGB'))
    h = w * im.shape[0] / im.shape[1]
    ax.imshow(im,extent=[x,x+w,y+h,y],aspect='auto',interpolation='none',zorder=z)
    box(x,y,w,h,'none',WHITE,.7,z=z+1)
    return h


def diamond(x,y,r=3):
    poly([(x,y-r),(x+r,y),(x,y+r),(x-r,y)],RED,WHITE,.55,8)


def encoder():
    label(10,13,'(a)  Shared encoder',9.4,INK,'heavy','left')
    photograph('177_regular',16,24,36,3)
    photograph('086_regular',10,29,36,5)
    label(31,65,'Normal support',7.2,TEAL,'bold')
    photograph('010_shift_1',10,73,42,4)
    label(31,114,'Query',7.5,RED,'bold')
    arrow(53,43,65,43,TEAL)
    arrow(53,84,65,84,RED)
    poly([(66,25),(105,34),(105,87),(66,95)],'#EAF0F6','#9AAEC2',.8)
    for ang in np.arange(6)*np.pi/3:
        u = np.array([np.cos(ang),np.sin(ang)])
        v = np.array([u[1],-u[0]])
        p = np.array([85,43])
        line([p,p+7*u],DEEP,.95)
        line([p+5.8*u+1.9*v,p+4*u,p+5.8*u-1.9*v],DEEP,.9)
    label(85,56,'Frozen',7.3,MUTED)
    label(85,66,'DINOv2',8.6,INK,'heavy')
    label(85,76,'ViT-L/14',7.3,INK)
    arrow(106.5,60,118,60)


def pose_views():
    # Example with the class gate open; the original view is never discarded.
    def view(x,y,angle,keep=True):
        t = np.deg2rad(angle)
        u = np.array([np.sin(t),-np.cos(t)])
        v = np.array([-u[1],u[0]])
        p = np.array([x,y])
        poly([p+4.8*(i*u+j*v) for i,j in [(-1,-1),(1,-1),(1,1),(-1,1)]],
             MINT if keep else '#F8F9FA',TEAL if keep else '#9EAEBB',.65)
        arrow(*(p-3*u),*(p+3.3*u),TEAL if keep else '#A6B4C0',.85,2.3)
        if not keep:
            line([(x-5,y+5),(x+5,y-5)],RED,.95,z=7)
    for j,rot in enumerate([0,45,90]):
        view(72+15*j,105,rot)
        view(158+15*j,105,rot,j!=2)
    arrow(112,105,147,105,TEAL,.85,3)
    label(130,98,'Pose filter',7.2,TEAL,'bold')
    label(87,116,'Class-gated rotations',7.1,TEAL,'bold')
    label(179,116,'Query-specific views',7.1,TEAL,'bold')
    label(211,105,'+ offset',7.1,MUTED)
    arrow(173,97,173,89,TEAL,.9,3.1)


def banks():
    label(173,13,'12 independent banks',9.4,INK,'heavy')
    # Per-bank search, with a different prototype layout for each observation.
    xx = 145 + 23*np.arange(4)
    yy = 41 + 19*np.arange(3)
    for x,r in zip(xx,SCALES):
        label(x,26,str(r),7.4,MUTED,'bold')
    for row,(y,l,col,fc) in enumerate(zip(yy,LAYERS,[ORANGE,BLUE,DEEP],
            ['#FFF1DE','#EAF4FD','#E1EAF9'])):
        label(132,y,'L'+str(l),7.3,col,'heavy','right')
        for j,x in enumerate(xx):
            box(x-10.1,y-8.1,20.2,16.2,fc,col,.55,1.8)
            a = (3*row+j)*1.24
            cx,cy=x+1.1*np.cos(a), y+.8*np.sin(2*a)
            for t,(dx,dy,radius) in enumerate([(-6,-3,1.9),(5,-3,1.25),(-4,3,1.3),(5,3,1.8)]):
                px,py = x+dx+np.sin(t+a),y+dy+.8*np.cos(a-t)
                line([(cx,cy),(px,py)],'#70AFA6',.48,4)
                dot(px,py,radius+.55*np.sin(t*3+a),TEAL)
            diamond(cx,cy,2.6)
    pose_views()
    line([(226,60),(231,60),(231,90)],INK,1)
    arrow(231,90,240,90)


def calibration():
    x=280
    label(x,13,'(b)  Match & calibrate',9.4,INK,'heavy')
    label(x,27,'Support cross-matches',7.4,TEAL,'bold')
    xx = np.linspace(0,1,150)
    density = xx**2 * (1-xx)**5
    c = np.interp(.95,np.cumsum(density)/density.sum(),xx)
    pts = np.column_stack([242+76*xx,53-19*density/density.max()])
    poly(pts,MINT,z=2)
    tail=pts[xx>=c]
    poly([*tail,(tail[0,0],53)],'#8ED1BC',z=3)
    line(pts,TEAL,1)
    line([(242,53),(318,53)],MUTED,.6)
    pos=242+c*76
    line([(pos,36),(pos,53)],TEAL,.9,ls=(0,(2,1.6)))
    label(pos+3,37,'Q95',7.1,TEAL,'heavy','left')
    label(x,63,r'Reference scale $c_m$',7.6,TEAL)
    arrow(x,70,x,78,TEAL,.9,3)
    box(241,79,78,22,'#F0F4F8','#CCD9E3',.6,3)
    label(x,90,r'$z_m = F_m\,/\,c_m$',11.6)
    label(x,111,'Per-bank score',7.6,MUTED,'bold')
    line([(321,90),(327,90),(327,43)],INK,1)
    arrow(327,43,335,43,head=3)


def fusion():
    label(379,13,'(c)  Score fusion',9.4,INK,'heavy')
    label(379,27,'Layers at each scale',7.5,MUTED,'bold')
    for j,(layer,col,coef) in enumerate(zip(LAYERS,[ORANGE,BLUE,DEEP],ALPHA)):
        x = 348+31*j
        poly([(x-11,39),(x+4,39),(x+10,45),(x-5,45)],col)
        label(x,36,'L'+str(layer),7.1,col,'bold')
        label(x,52,[r'$\times\,\lambda$',r'$\times\,0.5$',r'$\times\,0.5$'][j],8.5,col)
        line([(x,58),(379,68)],col,.8)
    dot(379,68,5.6,WHITE,INK,.8)
    label(379,67.7,'+',10,INK,'bold')
    label(379,81,r'Four maps $S_r$',7.8)
    for i,col in enumerate(RANK_COLORS):
        x=345+i*22
        box(x-7,89,14,8,col,radius=1)
        line([(x,98),(379,104)],col,.8)
    label(379,112,'Rank at each pixel',7.8,INK,'bold')
    line([(414,112),(429,112),(429,66)],INK,1)
    arrow(429,66,435,66,head=3)


RANK_COLORS = ['#508AB7', '#AE425E', '#288678', '#795AAA']


def output():
    label(471,13,'Anomaly map',9.4,INK,'heavy')
    label(471,27,'After component fill',7.3,MUTED)
    photograph('010_shift_1_scopead',436,36,70)
    label(471,104,'Image score',7.7,INK,'heavy')
    label(471,114,'Mean of top 1%',7.3,MUTED)


def neighborhood(x,y,sparse):
    # Illustrate equal nearest distances. Circle area encodes mass, not distance.
    ring=Circle((x,y),14,fc='#F5F8FA',ec='#97A9B7',lw=.7,ls=(0,(2,1.8)))
    ax.add_patch(ring)
    line([(x,y),(x+14,y)],INK,.9)
    label(x+7,y-5,r'$d$',8.7)
    common=[(14,0,2.8),(21,-10,1.8),(-18,9,2.3),(-13,-17,1.9), (8,19,1.4)]
    dense=[(-15,-2,4.2),(-7,13,3.5),(5,-14,3.6),(-6,-14,2.5),
           (15,8,3.1),(13,-9,2.7),(2,15,2.5),(-18,-11,2.9)]
    for dx,dy,r in common+(dense if not sparse else []):
        dot(x+dx,y+dy,r if not sparse else (1.5 if dx==14 else r),TEAL,WHITE,.45)
    diamond(x,y,4.3)


def matching_detail():
    label(10,134,'(b)  Same nearest distance, different normal mass',9.3,INK,'heavy','left')
    diamond(15,148,3.5)
    label(22,148,'Query patch',7.3,RED,'bold','left')
    for x,r in [(83,1.5),(89,2.35),(97,3.4)]:
        dot(x,148,r,TEAL)
    label(104,148,r'Prototype area $\propto$ patch frequency',7.5,TEAL,'bold','left')
    for i in range(2):
        x = 35+119*i
        neighborhood(x,180,i)
        label(x+31,164,['Sufficient mass','Low mass'][i],7.8,INK,'heavy','left')
        label(x+31,176,[r'$\rho \geq \rho_0$',r'$\rho < \rho_0$'][i],9.8,MUTED,'normal','left')
        box(x+31,185,35,7,DEEP)
        if i:
            box(x+66,185,24,7,RED)
        label(x+31,201,[r'$F=d$',r'$F=d+\mathrm{penalty}$'][i],9.8,DEEP if not i else RED,'normal','left')
    box(10,211,233,18,'#F1F5F8',radius=2)
    label(18,220,'Saturated free energy',7.5,INK,'bold','left')
    label(172,220,r'$F = d + \tau\,[\log(\rho_0/\rho)]_+$',10.8)


def ranking_detail():
    label(261,134,'(c)  Pixelwise ranking across scales',9.3,INK,'heavy','left')
    label(504,134,'Illustrative pixel',7.2,MUTED,'bold','right')
    for x,s in [(275,'Scale'),(313,r'Score $S_r(p)$'),(365,'Sort'),(405,'Ranked'),(467,'Rank weight')]:
        label(x,149,s,7.4,MUTED,'bold')
    ys = np.arange(4)*13 + 162
    for j,k in enumerate(np.argsort(SCORES)):
        y0,y = ys[k],ys[j]
        col,v = RANK_COLORS[k],SCORES[k]
        label(275,y0,str(SCALES[k]),8,INK,'bold')
        box(293,y0-3.6,33*v/1.8,7.2,col)
        label(337,y0,f'{v:.1f}',7.8,col,'heavy')
        path = Shape([(347,y0),(362,y0),(368,y),(383,y)],
                     [Shape.MOVETO,Shape.CURVE4,Shape.CURVE4,Shape.CURVE4])
        for stroke,lw in [(WHITE,3.5),(col,1.25)]:
            ax.add_patch(PathPatch(path,fc='none',ec=stroke,lw=lw,zorder=4))
        dot(347,y0,1.6,col);dot(383,y,1.6,col)
        label(396,y,f'{v:.1f}',8.2,col,'heavy')
        label(413,y,'×',8.4,MUTED)
        label(432,y,['1/16','7/48','13/48','25/48'][j],7.9,INK,'bold')
        box(449,y-3.6,53,7.2,'#EDF2F6')
        box(449,y-3.6,53*WEIGHTS[j]/WEIGHTS.max(),7.2,INK)
    box(261,211,243,18,'#F1F5F8',radius=2)
    val = WEIGHTS @ np.sort(SCORES)
    label(270,220,'Rényi aggregation',7.5,INK,'bold','left')
    label(419,220,rf'$A(p) = \sum w_k\,S_{{(k)}}(p) \approx {val:.2f}$',10.6)


def write_metadata():
    source = {
        'dataset': 'MVTec AD 2', 'class': 'wallplugs', 'shots': 2, 'seed': 0,
        'support_manifest': 'configs/methods/VOID_support_2.json',
        'support': ['train/good/086_regular.png', 'train/good/177_regular.png'],
        'query': 'test_public/bad/010_shift_1.png',
        'qualitative_figure': 'figures/exp26_qualitative_comparison.pdf',
        'image_xrefs': {'query': 28, 'scopead_final': 32},
        'experiment': 'results/remote_runs/dsba4/tase2027_rebuttal_20261212/exp26_qualitative_metadata.json',
        'display': 'Existing postprocessed map; inferno, clipped to [0,2] in units of calibration-normal Q99 (1.036472). Display only, distinct from bank Q95.',
        'thumbnail_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                             for p in sorted(SRC.glob('[0-9]*.png'))},
    }
    meta = {
        'figure': 'ScopeAD overview, T-ASE Korean edition', 'inputs_and_output': source,
        'schematic': 'Views, prototype neighborhoods, reference density, scores and ranks illustrate the equations; these are not measurements of the pictured query.',
        'layers': LAYERS, 'layer_weights': ALPHA, 'resolutions': SCALES,
        'banks': len(LAYERS)*len(SCALES), 'support_energy_quantile': .95,
        'rank_weights_ascending': WEIGHTS.tolist(),
        'illustrative_scores_by_resolution': SCORES.tolist(),
        'illustrative_rank_aggregate_before_fill': float(WEIGHTS @ np.sort(SCORES)),
    }
    (SRC/(OUT+'.meta.json')).write_text(json.dumps(meta,indent=2)+'\n',encoding='utf-8')


def draw():
    global ax
    fig = plt.figure(figsize=(W/72,H/72),dpi=180,facecolor='white')
    ax = fig.add_axes([0,0,1,1],xlim=(0,W),ylim=(H,0))
    ax.axis('off')
    box(.4,.4,W-.8,H-.8,'none','#9AA1A7',.7)
    line([(8,123),(506,123)],RULE,.8)
    line([(252,130),(252,229)],RULE,.8)
    encoder()
    banks()
    calibration()
    fusion()
    output()
    matching_detail()
    ranking_detail()
    fig.savefig(FIG/(OUT+'.pdf'),metadata={'CreationDate':None, 'Title':'ScopeAD: patch scoring and rank aggregation'})
    fig.savefig(SRC/(OUT+'.svg'),metadata={'Date':None})
    fig.savefig(SRC/(OUT+'.png'),dpi=288)
    plt.close(fig)
    write_metadata()


if __name__ == '__main__':
    draw()
