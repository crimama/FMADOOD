#!/usr/bin/env python3
"""Draw the T-ASE ScopeAD overview, using the bundled thumbnails (no inference).

Run: python3 scripts/draw_overview_v6.py. Requires Matplotlib, NumPy, Pillow
and Times New Roman. Diagram units are PDF points. All symbols, arrows, and plots are
vector objects. The local matching and pixel examples are schematic; the
wallplugs images and final colored output are from the actual 2-shot split.
"""
from pathlib import Path
import hashlib
import json

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle, PathPatch
from matplotlib.path import Path as Shape
import numpy as np
from PIL import Image

FIG = Path(__file__).resolve().parents[1] / 'figures'
ASSETS = FIG / 'source' / 'overview_v4'  # Shared experiment thumbnails
SRC = FIG / 'source' / 'overview_v6'
OUT = 'fig_scopead_overview_v6'
W, H = 514, 237
INK, MUTED, RULE = '#14283D', '#475D70', '#CAD6DE'
TEAL, MINT = '#087B71', '#E5F5F1'
ORANGE, BLUE, DEEP = '#C36523', '#427CBB', '#244F96'
RED, GOLD = '#B23A51', '#F1A834'
WHITE = '#FFFFFF'
LAYERS, SCALES = [5, 11, 23], [448, 672, 896, 1120]
ALPHA = [.125, .5, .5]
WEIGHTS = np.array([3, 7, 13, 25]) / 48
# Two illustrative pixels at the same four scales, linked to the fusion graphic.
SCORES = np.array([[.34, .97, .14, .52], [.60, .17, .96, .42]])
SCALE_COLORS = ['#306FA7', '#B63950', '#08816F', '#7751A4']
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
                     'svg.hashsalt': 'scopead-6', 'axes.unicode_minus': False})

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
    im = np.asarray(Image.open(ASSETS / (name+'.png')).convert('RGB'))
    h = w * im.shape[0] / im.shape[1]
    ax.imshow(im,extent=[x,x+w,y+h,y],aspect='auto',interpolation='none',zorder=z)
    box(x,y,w,h,'none',WHITE,.7,z=z+1)
    return h


def diamond(x,y,r=3):
    poly([(x,y-r),(x+r,y),(x,y+r),(x-r,y)],RED,WHITE,.55,8)


def encoder():
    label(10,12,'Shared encoder',9.6,INK,'bold','left')
    photograph('177_regular',16,24,36,3)
    photograph('086_regular',10,29,36,5)
    label(31,65,'Normal support',7.6,TEAL,'bold')
    photograph('010_shift_1',11,71,39.5,4)
    label(31,110,'Query',8.4,RED,'bold')
    arrow(53,43,65,43,TEAL)
    arrow(53,84,65,84,RED)
    poly([(66,25),(105,34),(105,87),(66,95)],'#EAF0F6','#9AAEC2',.8)
    for ang in np.arange(6)*np.pi/3:
        u = np.array([np.cos(ang),np.sin(ang)])
        v = np.array([u[1],-u[0]])
        p = np.array([85,43])
        line([p,p+7*u],DEEP,.95,5)
        line([p+5.8*u+1.9*v,p+4*u,p+5.8*u-1.9*v],DEEP,.9,5)
    label(85,56,'Frozen',7.3,MUTED)
    label(85,66,'DINOv2',9.2,INK,'bold')
    label(85,76,'ViT-L/14',7.3,INK)
    arrow(106.5,60,115.2,60,head=3.2)


def heading(x, y, key, title, tone, align='center',size=9.6):
    label(x,y,f'({key})  {title}',size,tone,'bold',align)


def banks():
    heading(171,12,'a','Patch matching',TEAL)
    xx=143+22.5*np.arange(4)
    for x,r in zip(xx,SCALES):
        label(x,25,str(r),7.8,MUTED,'bold')
    for row,(y,l,col,fc) in enumerate(zip([40,59,78],LAYERS,[ORANGE,BLUE,DEEP],
            ['#FFF1DE','#EAF4FD','#E1EAF9'])):
        label(130,y,'L'+str(l),8.0,col,'bold','right')
        for j,x in enumerate(xx):
            box(x-9.8,y-8,19.6,16,fc,col,.55,1.8)
            a = (3*row+j)*1.24
            cx,cy=x+1.1*np.cos(a), y+.8*np.sin(2*a)
            for t,(dx,dy,radius) in enumerate([(-6,-3,1.9),(5,-3,1.25),(-4,3,1.3),(5,3,1.8)]):
                px,py = x+dx+np.sin(t+a),y+dy+.8*np.cos(a-t)
                line([(cx,cy),(px,py)],'#70AFA6',.48,4)
                dot(px,py,radius+.55*np.sin(t*3+a),TEAL)
            diamond(cx,cy,2.6)
    label(170,95,'12 separate banks',8.3,INK,'bold')
    dot(72,106,3,TEAL)
    label(78,106,'Normal prototype',7.7,TEAL,'bold','left')
    diamond(151,106,3.5)
    label(157,106,'Query patch',7.7,RED,'bold','left')
    arrow(222,59,231,59,head=3.1)


def calibration():
    # Rescale reference strips. A dashed marker tracks each bank's normal tail.
    heading(273,12,'b','Score calibration',DEEP)
    label(273,25,'Normal patch scores',8,MUTED,'bold')
    for i,(c,width) in enumerate(zip([ORANGE,BLUE,DEEP],[28,45,62])):
        for b,w in [(34+9*i,width),(76+9*i,45)]:
            shade=np.array(mpl.colors.to_rgb(c))
            for j in range(11):
                strength=0.12+.87*(j/10)**1.6
                box(239+j*w/10,b-3,w/10-.35,6,1-(1-shade)*strength)
            line([(239+w,b-3.55),(239+w,b+3.55)],INK,.8,5)
    line([(284,71),(284,99)],TEAL,.92,ls=(0,(2,1)))
    label(293,85,'Q95',7.5,TEAL,'bold','left')
    arrow(251,59,251,70,DEEP,.95,3)
    label(258,64,'Rescale',8,DEEP,'bold','left')
    label(273,106,'Aligned references',8,INK,'bold')
    line([(311,86),(320,86),(320,52)],INK,.9)
    arrow(320,52,329,52,head=3.1)


def plane(x,y,w,h,color,values,slant=.35):
    """Oblique projection of a vector patch grid with one value per cell."""
    def at(a,b):
        return (x+w*(a-.5)+slant*h*(b-.5),y+h*(b-.5))
    def cell(a,b,c,d):
        return [at(a,b),at(c,b),at(c,d),at(a,d)]
    rows,cols=values.shape
    ink=np.array(mpl.colors.to_rgb(color))
    for i,j in np.ndindex(rows,cols):
        fc=1-(1-ink)*values[i,j]
        poly(cell(j/cols,i/rows,(j+1)/cols,(i+1)/rows),fc,WHITE,.23,5)
    poly(cell(0,0,1,1),'none',color,.6,6)


def tile(x,y,k,w=17,h=12,spots=False):
    # Fixed patch coordinates link the two examples across all four resolutions.
    grid=np.array([[.08,.20,.14,.12,.07], [.13,.11,.16,.07,.10],
                   [.06,.11,.08,.16,.11],[.13,.08,.11,.12,.08]])
    grid[1,1],grid[2,3]=SCORES[:,k]
    plane(x,y,w,h,SCALE_COLORS[k],grid,0)
    if spots:
        for j,(a,b) in enumerate([(-.2,-.125),(.2,.125)]):
            cx,cy=x+a*w,y+b*h
            box(cx-w/10,cy-h/8,w/5,h/4,'none',INK,.65,z=7)


def fusion():
    x=380
    heading(x,12,'c','Score fusion','#64418D')
    label(x,26,'Fuse layers per scale',8,MUTED,'bold')
    grids=np.array([[[.14,.85,.42,.10],[.37,.13,.61,.23],[.14,.54,.27,.07]],
                    [[.13,.25,.18,.10],[.20,.34,.92,.65],[.16,.18,.65,.35]],
                    [[.20,.15,.30,.08],[.17,.21,.97,.49],[.15,.11,.31,.23]]])
    for i,(layer,color,weight) in enumerate(zip(LAYERS,[ORANGE,BLUE,DEEP],ALPHA)):
        y=38+i*14
        label(351,y,'L'+str(layer),7.8,color,'bold','right')
        plane(364,y,18,10,color,grids[i])
        line([(376,y),(393,52)],color,weight*5.2)
    arrow(393,52,400,52,INK,1.2,3.4)
    plane(412,52,20,15,DEEP,np.einsum('i,ijk->jk',ALPHA,grids))
    arrow(412,62,412,73,INK,.85,3)
    label(x,80,'Four aligned maps',8,MUTED,'bold')
    for k in range(4):
        px=346+22.5*k
        tile(px,93,k,18,12,True)
        line([(px,101),(380,106)],SCALE_COLORS[k],.78)
    label(x,110,'Rank at each pixel',8,INK,'bold')
    line([(414,110),(429,110),(429,66)],INK,.9)
    arrow(429,66,435,66,head=3.3)


def output():
    label(471,12,'Anomaly map',10,INK,'bold')
    label(471,25,'After component fill',7.9,MUTED)
    photograph('010_shift_1_scopead',436,32,70)
    label(471,100,'Image score',7.7,INK,'bold')
    label(471,110,'Mean of top 1%',7.9,MUTED)


def neighborhood(x,y,sparse):
    # Illustrate equal nearest distances. Circle area encodes mass, not distance.
    ring=Circle((x,y),14,fc='#F5F8FA',ec='#97A9B7',lw=.7,ls=(0,(2,1.8)))
    ax.add_patch(ring)
    line([(x,y),(x+14,y)],INK,.9)
    line([(x+7,y-1.7),(x+7,y+1.7)],INK,.7)
    common=[(14,0,2.8),(21,-10,1.8),(-18,9,2.3),(-13,-17,1.9), (8,19,1.4)]
    dense=[(-15,-2,4.2),(-7,13,3.5),(5,-14,3.6),(-6,-14,2.5),
           (15,8,3.1),(13,-9,2.7),(2,15,2.5),(-18,-11,2.9)]
    for dx,dy,r in common+(dense if not sparse else []):
        dot(x+dx,y+dy,r if not sparse else (1.5 if dx==14 else r),TEAL,WHITE,.45)
    diamond(x,y,4.3)


def plug(x,y,angle,color):
    """Wall-plug silhouette: a flared rim, split tapered body and ribs."""
    t=np.deg2rad(angle)
    def at(u,v):
        return (x+u*np.cos(t)-v*np.sin(t),y+v*np.cos(t)+u*np.sin(t))
    poly([at(u,v) for u,v in [(-3.8,-9),(3.8,-9),(3.8,-7),(2.7,-7),(2.7,4),(1.8,9),
         (-1.8,9),(-2.7,4),(-2.7,-7),(-3.8,-7)]],color,z=5)
    for i in [-3,0,3]:
        line([at(-3.5,i),at(3.5,i)],color,1.2,6)
    line([at(0,-3),at(0,9)],WHITE,.85,7)
    line([at(-2,-6),at(2,-6)],WHITE,.7,7)


def pose_detail():
    heading(9,128,'a','Pose-aware view selection',TEAL,'left')
    label(76,141,'Class gate allows rotation',8,INK,'bold')
    for j,a in enumerate([0,45,90]):
        x=24+52*j
        box(x-13,149,26,24,MINT,TEAL,.6,2)
        plug(x,161,a,TEAL)
        if j<2:
            arrow(x+16,161,x+36,161,TEAL,.9,3.4)
    label(24,180,'Original',7.7,TEAL,'bold')
    label(101,180,'Rotated views',7.7,TEAL,'bold')
    line([(8,188),(144,188)],RULE,.55)
    box(10,196,27,24,'#FCEEF0',RED,.6,2)
    plug(23.5,208,33,RED)
    label(23.5,228,'Query',7.8,RED,'bold')
    arrow(40,208,55,208,INK,.85,3)
    for i,a in enumerate([0,45,90]):
        x=70+29*i
        col=TEAL if i<2 else '#92A4B3'
        plug(x,208,a,col)
        if i==2:
            line([(x-10,218),(x+10,198)],RED,1.4,8)
    label(84,228,'Keep',7.9,TEAL,'bold')
    label(128,228,'Drop',7.9,RED,'bold')


def matching_detail():
    heading(159,128,'b','Mass-aware patch scoring',DEEP,'left')
    label(235,141,'Same nearest distance',8.1,INK,'bold')
    for i,x in enumerate([197,275]):
        neighborhood(x,170,i)
        label(x,198,['High normal mass','Low normal mass'][i],7.7,INK,'bold')
        box(x-27,205,54,7,'#E7EFF5',radius=.5)
        box(x-27,205,32,7,DEEP,radius=.5,z=4)
        if i:
            box(x+5,205,22,7,RED,radius=.4,z=4)
        label(x,219,['Distance only','Added penalty'][i],7.9,DEEP if not i else RED,'bold')
    line([(235,151),(235,221)],RULE,.65)
    label(235,230,'Larger dots represent more patches',7.5,TEAL)


def ranking_detail():
    heading(326,128,'c','Pixelwise rank fusion','#64418D','left')
    label(337,142,'Scale',7.9,INK,'bold')
    ys = 159 + 18*np.arange(4)
    for pos,px,py,letter in [(356,359,ys[0]-3.5,'A'),(374,371,ys[0],'B')]:
        label(pos,142,letter,8.2,INK,'bold')
        line([(pos,146),(px,py)],INK,.6,z=8)
    for k,(r,y) in enumerate(zip(SCALES,ys)):
        label(345,y,str(r),7.8,SCALE_COLORS[k],'bold','right')
        tile(365,y,k,30,14,True)
    for i,x in enumerate([395,459]):
        cy=186
        label(x+20,142,['Pixel A','Pixel B'][i],8.2,INK,'bold')
        # Darkness encodes local response; the four widths are fixed by rank.
        order=np.argsort(SCORES[i])
        for rank,k in enumerate(order):
            y0=ys[k]
            col=SCALE_COLORS[k]
            ink=np.array(mpl.colors.to_rgb(col))
            box(x-5,y0-5,10,10,1-(1-ink)*SCORES[i,k],col,.6,1,z=6)
            path=Shape([(x+5,y0),(x+21,y0),(x+22,cy),(x+36,cy)],
                       [Shape.MOVETO,Shape.CURVE4,Shape.CURVE4,Shape.CURVE4])
            lw=WEIGHTS[rank]*11.5
            for stroke,width in [(WHITE,lw+1),(col,lw)]:
                ax.add_patch(PathPatch(path,fc='none',ec=stroke,lw=width,zorder=4))
        dot(x+37,cy,6.7,WHITE,INK,.85,6)
        line([(x+33.5,cy),(x+40.5,cy)],INK,1,7)
        line([(x+37,cy-3.5),(x+37,cy+3.5)],INK,1,7)
        winner=order[-1]
        label(x+33,cy+26,f'Top: {SCALES[winner]}',7.6,SCALE_COLORS[winner],'bold')
    label(416,229,'Darker cells: higher scores.  Wider paths: larger weights.',7.15,MUTED)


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
                             for p in sorted(ASSETS.glob('[0-9]*.png'))},
    }
    meta = {
        'figure': 'ScopeAD overview, T-ASE Korean edition', 'inputs_and_output': source,
        'schematic': 'Views, prototype neighborhoods, reference strips, scores and ranks illustrate the equations; these are not measurements of the pictured query.',
        'layers': LAYERS, 'layer_weights': ALPHA, 'resolutions': SCALES,
        'banks': len(LAYERS)*len(SCALES), 'support_energy_quantile': .95,
        'rank_weights_ascending': WEIGHTS.tolist(),
        'font': FONT, 'assets': str(ASSETS.relative_to(FIG)),
        'illustrative_scores_by_resolution': {'A': SCORES[0].tolist(), 'B': SCORES[1].tolist()},
        'illustrative_rank_aggregate_before_fill': (np.sort(SCORES,axis=1) @ WEIGHTS).tolist(),
    }
    (SRC/(OUT+'.meta.json')).write_text(json.dumps(meta,indent=2)+'\n',encoding='utf-8')


def draw():
    global ax
    SRC.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(W/72,H/72),dpi=180,facecolor='white')
    ax = fig.add_axes([0,0,1,1],xlim=(0,W),ylim=(H,0))
    ax.axis('off')
    box(.4,.4,W-.8,H-.8,'none','#9AA1A7',.7)
    line([(8,117),(506,117)],RULE,.8)
    for x in [152,318]:
        line([(x,122),(x,231)],RULE,.75)
    encoder()
    banks()
    calibration()
    fusion()
    output()
    pose_detail()
    matching_detail()
    ranking_detail()
    fig.savefig(FIG/(OUT+'.pdf'),metadata={'CreationDate':None, 'Title':'ScopeAD: patch scoring and rank aggregation'})
    fig.savefig(SRC/(OUT+'.svg'),metadata={'Date':None})
    fig.savefig(SRC/(OUT+'.png'),dpi=288)
    plt.close(fig)
    write_metadata()


if __name__ == '__main__':
    draw()
