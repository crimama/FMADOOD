#!/usr/bin/env python3
"""Typeset Figure 2 from the 2-shot walnuts cache (no model or data directory).

Run python3 scripts/draw_overview_v7.py in PaperWorks/TASE-2027.
Text is editable in SVG; Times New Roman is embedded in the PDF.
"""
from pathlib import Path
import hashlib
import json

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Circle, Rectangle, Polygon, PathPatch
from matplotlib.path import Path as Shape
import numpy as np

FIG = Path(__file__).resolve().parents[1] / 'figures'
CACHE = FIG / 'source/overview_v3'
STEM = 'walnuts_s02_006_shift_2'
SRC = FIG / 'source/overview_v7'
OUT = 'fig_scopead_overview_v7'
W,H = 514,163
INK, MUTED, RULE = '#1D2630', '#485867', '#B8C2C8'
TEAL, PALE, RUST = '#256E70', '#E9F2F2', '#B44F21'
WHITE = '#FFFFFF'
LAYERS, SCALES = (5,11,23), (448,672,896,1120)
WEIGHTS = np.array([3,7,13,25])/48
FONT = 'Times New Roman'
for folder in [Path.home() / '.local/share/fonts/times-new-roman',
               Path.home() / '.local/share/orca-home/.local/share/fonts/times-new-roman']:
    for font in folder.glob('*.TTF'):
        font_manager.fontManager.addfont(str(font))
for weight in ('normal','bold'):
    font_manager.findfont(font_manager.FontProperties(family=FONT, weight=weight),
                          fallback_to_default=False)
mpl.rcParams.update({'font.family': FONT, 'font.size': 8.0,
                     'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
                     'svg.hashsalt': 'scopead-7', 'axes.unicode_minus': False})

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


def box(x,y,w,h,fc,ec='none',lw=.6,z=2):
    ax.add_patch(Rectangle((x,y),w,h,facecolor=fc,edgecolor=ec,lw=lw,zorder=z))


def arrow(x1,y1,x2,y2,color=INK,lw=1,head=3.5):
    p = np.array([x2,y2]); u = p - [x1,y1]; u = u / np.linalg.norm(u)
    v = np.array([-u[1],u[0]]) * head * .55
    line([(x1,y1),p-u*head*.8],color,lw,5)
    poly([p, p-u*head+v, p-u*head-v],color,z=6)


def photo(key,x,y,w,mark=False,z=4):
    arr=data[key]
    h=w*arr.shape[0]/arr.shape[1]
    ax.imshow(arr,cmap='inferno',vmin=0,vmax=2,extent=(x,x+w,y+h,y),
              interpolation='none',aspect='auto',zorder=z)
    box(x,y,w,h,'none',WHITE,.5,z+1)
    if mark:
        px,py=stats['marked_pixel_cache_xy']
        u,v=x+w*px/arr.shape[1],y+h*py/arr.shape[0]
        r=max(2.2,w*.066)
        dot(u,v,r,'none','#171A23',1.35,z+2)
        dot(u,v,r,'none',WHITE,.83,z+3)


def title(x,end,letter,name):
    label(x,13,'('+letter+')  '+name,10,INK,'bold','left')
    line([(x,22),(end,22)],RULE,.5)


def expand():
    title(9,143,'a','Observation expansion')
    photo('support_1',14,34,42,z=3)
    photo('support_0',9,39,42,z=5)
    label(32,82,'Support',8,INK)
    photo('rgb',9,98,47,True)
    label(32,146,'Query',8,INK)
    for y in (55,118):
        arrow(57,y,64,y,INK,.8,3)
    box(65.5,34,14,103,'#F1F3F5','#84939B',.5)
    label(72.5,85.5,'Frozen DINOv2',8.4,INK,'normal',rotation=90)
    arrow(81,85,88,85,INK,.8,3)
    # Rows are scales, and columns are layers. Each tile is a separate bank.
    label(117,36,'12 memory banks',8.3,INK,'bold')
    for j,l in enumerate(LAYERS):
        label(111+j*14,51,'L'+str(l),7.3,MUTED)
    for i,r in enumerate(SCALES):
        y=64+i*14
        label(103,y,str(r),7.1,MUTED,'normal','right')
        for j in range(3):
            x=111+j*14
            box(x-6,y-5,12,10,PALE,TEAL,.45)
            for dx,dy,k in [(-3,-1.4,1),(1,-1,1.55),(-1,2,1.05),(3.4,1.8,.75)]:
                dot(x+(-1)**(i+j)*dx, y+(-1)**j*dy,k,TEAL)
    label(116,126,'Pose-aware',8,INK)
    label(116,136,'view selection',8,INK)
    arrow(146,85,157,85,INK,.87,3.5)


def match():
    title(160,312,'b','Saturated free energy (SFE)')
    label(236,35,'Same nearest distance',8.5,INK)
    # Equal radii and common nearest center. Disk area represents prototype mass.
    shared=[(16,0,1.8),(-20,13,2.3),(21,-16,1.85),(-13,-21,1.45)]
    extra=[(-18,0,3.5),(-9,15,3.9),(-5,-16,3.7),(-15,-10,2.6),
           (16,10,2.7),(14,-10,3),(3,17,2.2),(-23,-6,1.8),(7,-16,2.1)]
    for i,x in enumerate((197,275)):
        y=73
        ax.add_patch(Circle((x,y),16,fc='none',ec='#82919B',lw=.6,ls=(0,(2,2))))
        for dx,dy,r in shared+([] if i else extra):
            dot(x+dx,y+dy,r,TEAL)
        line([(x,y),(x+14,y)],INK,.85)
        line([(x+8,y-2),(x+8,y+2)],INK,.67)
        poly([(x-4,y),(x,y-4),(x+4,y),(x,y+4)],INK)
        label(x,105,['High normal mass','Low normal mass'][i],8.3,INK,'bold')
        box(x-26,115,34,5,INK)
        if i:
            box(x+8,115,18,5,RUST)
        label(x,130,['Distance only','Added penalty'][i],7.9,RUST if i else INK)
    poly([(180,148),(183,145),(186,148),(183,151)],INK)
    label(189,148,'Query patch',7.9,MUTED,'normal','left')
    dot(240,148,2.4,TEAL)
    label(246,148,'Normal prototype',7.9,MUTED,'normal','left')
    arrow(308,85,320,85,INK,.87,3.5)


def fuse():
    title(324,505,'c','Pixelwise Rényi rank aggregation')
    label(413,34,'Q95 scaling and asymmetric layer fusion',8.2,INK)
    scores=np.array([stats['pixel_S'][str(r)] for r in SCALES])
    ranks=scores.argsort().argsort()
    for i,(r,s,rank) in enumerate(zip(SCALES,scores,ranks)):
        y=53+i*29
        label(343,y,str(r),8.1,INK,'normal','right')
        photo('S_r'+str(r),348,y-12.1,29,True)
        label(391,y,f'{s:.2f}',8.5,INK,'bold' if rank==3 else 'normal')
        path=Shape([(404,y),(419,y),(425,96),(438,96)],
                   [Shape.MOVETO,Shape.CURVE4,Shape.CURVE4,Shape.CURVE4])
        ax.add_patch(PathPatch(path,fc='none',ec=INK,lw=9*WEIGHTS[rank],zorder=3))
    poly([(437.6,93.6),(443,96),(437.6,98.4)],INK)
    photo('A_final',445,70,60,True)
    label(475,60,'Anomaly map',8.3,INK,'bold')
    label(475,130,f"Pixel score: {stats['pixel_A_final']:.2f}",8.1,INK)


def draw():
    global ax,data,stats
    SRC.mkdir(exist_ok=True,parents=True)
    npz=CACHE/(STEM+'_cache.npz')
    info=CACHE/(STEM+'_stats.json')
    stats=json.loads(info.read_text())
    with np.load(npz) as arr:
        data={key:arr[key] for key in ['rgb','support_0','support_1','A_final']+
              ['S_r'+str(r) for r in SCALES]}
    fig=plt.figure(figsize=(W/72,H/72),dpi=180,facecolor=WHITE)
    ax=fig.add_axes([0,0,1,1],xlim=(0,W),ylim=(H,0))
    ax.axis('off')
    box(.4,.4,W-.8,H-.8,'none','#9AA1A7',.7)
    expand()
    match()
    fuse()
    fig.savefig(FIG/(OUT+'.pdf'),metadata={'CreationDate':None,'Title':'ScopeAD: independent patch matching and rank aggregation'})
    fig.savefig(SRC/(OUT+'.svg'),metadata={'Date':None})
    fig.savefig(SRC/(OUT+'.png'),dpi=288)
    plt.close(fig)
    meta={key:stats[key] for key in ('dataset','class','query','support_files','shots','seed',
        'marked_pixel_native_xy','pixel_S','pixel_renyi_pre_fill','pixel_A_final','image_score')}
    meta.update({'font':FONT,'source':str(CACHE.relative_to(FIG)),
        'source_sha256':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in [npz,info]},
        'layers':LAYERS,'scales':SCALES,'weights_ascending':WEIGHTS.tolist(),
        'display': 'All aligned maps and final map: inferno [0,2]. White circles track one pixel.',
        'schematic': 'Bank and SFE diagrams illustrate the method; no measured patch distances implied.'})
    (SRC/(OUT+'.meta.json')).write_text(json.dumps(meta,indent=2)+'\n')


if __name__=='__main__':
    draw()
