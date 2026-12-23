"""Draw Figure 2 from vector primitives. Run with the project Python environment.

The plate, relative distances and maps are schematic. No sample, mask or
prediction from an experiment is used. Angles in the pose detail illustrate
three of the candidate rotations, with the unrotated view always retained.
"""
from pathlib import Path
from subprocess import check_output

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, fontManager
from matplotlib.patches import Circle, Polygon, Rectangle, PathPatch
from matplotlib.path import Path as Curve
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
STEM = 'fig_scopead_mechanisms'
SRC = ROOT / 'figures' / 'source' / 'mechanisms'
SRC.mkdir(parents=True, exist_ok=True)
fonts = {}
for style in ('Regular', 'Bold', 'Italic'):
    filename = check_output(['fc-match', '-f', '%{file}', 'Times New Roman:style=' + style], text=True)
    fontManager.addfont(filename)
    fp = FontProperties(fname=filename, family='Times New Roman')
    if fp.get_name() != 'Times New Roman':
        raise RuntimeError('Install Times New Roman before rendering.')
    fonts[style] = fp
mpl.rcParams.update({'pdf.fonttype': 42, 'svg.fonttype': 'none', 'svg.hashsalt': STEM,
                     'font.family': 'Times New Roman', 'axes.linewidth': 0.5})
W, H = 516, 208
fig = plt.figure(figsize=(W/72, H/72), facecolor='white')
ax = fig.add_axes((0, 0, 1, 1), xlim=(0, W), ylim=(H, 0))
ax.axis('off')
ink, gray, rule = '#18222c', '#4b5963', '#a6b3bb'
blue, teal, edge, warm = '#3455a4', '#54b7a4', '#14665f', '#c0441f'
bluewash, greenwash = '#e8effb', '#e2f4ef'


def text(x,y,s,size=8,style='Regular',color=ink,align='center'):
    ax.text(x,y,s,fontsize=size, fontproperties=fonts[style],fontweight='bold' if style=='Bold' else 'normal',
            fontstyle='italic' if style=='Italic' else 'normal',va='center', ha=align,color=color,
            linespacing=1.03,zorder=8)


def box(x,y,w,h,fill='white',stroke='none',lw=.5):
    ax.add_patch(Rectangle((x,y),w,h,facecolor=fill,edgecolor=stroke,lw=lw,zorder=2))


def dot(x,y,r,fill,stroke='none',lw=.5,**kwargs):
    ax.add_patch(Circle((x,y),r,facecolor=fill,edgecolor=stroke,lw=lw,zorder=2,**kwargs))


def poly(points,fill,stroke='none',lw=.5):
    ax.add_patch(Polygon(points,closed=True,facecolor=fill,edgecolor=stroke,lw=lw,joinstyle='round',zorder=2))


def line(points,color=ink,lw=.72,dash=None):
    ax.plot(*zip(*points),color=color,lw=lw,solid_joinstyle='round',solid_capstyle='round',
            ls=(0,dash) if dash else '-',zorder=2)


def arrow(points,color=ink,lw=.8,length=4):
    a,b = np.asarray(points[-2:]); v = b-a; v = length*v/np.linalg.norm(v)
    t = np.array([-v[1],v[0]])*.43
    line([*points[:-1],b-.79*v],color,lw)
    poly([b,b-v+t,b-v-t],color)


def query(x,y,r=3):
    poly([(x,y-r),(x+r,y),(x,y+r),(x-r,y)],blue,'#1e3778',.45)


def plate(x,y,size,angle=0,crack=False,heat=False):
    # One asymmetric part, drawn in a common local coordinate system.
    theta = np.deg2rad(angle)
    rotation = np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
    def at(u,v): return np.array([x,y]) + size*rotation@np.array([u,v])/100
    def path(pts): return np.array([at(*p) for p in pts])
    def disc(u,v,r,fc,ec='none',lw=.45): dot(*at(u,v),size*r/100,fc,ec,lw)
    contour=[(-36,-20),(-40,-29),(-31,-38),(-21,-34), (32,-16),
             (47,-11),(47,11),(32,16), (-21,34),(-31,38),(-40,29),(-36,20),
             (-43,6),(-43,-6),(-36,-20)]
    codes=[Curve.MOVETO]+[Curve.CURVE4]*3+[Curve.LINETO]+[Curve.CURVE4]*3+[Curve.LINETO]+[Curve.CURVE4]*6+[Curve.CLOSEPOLY]
    for depth in (3.4,0):
        c=Curve(path(contour+[contour[0]]) + [0,depth*size/100],codes)
        fill=('#607381' if depth else '#c5d4db') if not heat else '#2f668e'
        ax.add_patch(PathPatch(c,facecolor=fill,edgecolor='#3c505e' if not heat else '#16416e',lw=.62,zorder=2))
    for u,v,r in [(-15,0,13),(29,0,5.3),(-28,23,3.3),(-28,-23,3.3)]:
        disc(u,v,r*1.42,'#eaf1f3' if not heat else '#4a81a0','#627a85' if not heat else '#24516f')
        disc(u,v,r,'#60757e' if not heat else '#162d51')
        disc(u,v+1,r*.89,'white' if not heat else '#142641')
    if crack:
        line(path([(1,-26),(4,-20),(2,-16),(10,-12),(8,-7)]),warm,max(.9,size*.044))
        line(path([(3,-17),(-2,-15)]),warm,.78)
    if heat:
        for r,col in [(16,'#3496af'),(12,'#68ccc2'),(9,'#f7d975'),(6.2,'#fb9043'),(3.7,'#c73421')]:
            disc(5,-16,r,col)


def grid(x,y,size,n,hot,colors):
    step=size/n
    for row in range(n):
        for col in range(n):
            box(x+step*col,y+step*row,step,step,colors[hot.get((row,col),0)],'white',.31)
    box(x,y,size,size,'none','#557089',.4)

def overview():
    text(3,7,'(a)  ScopeAD',10,'Bold',align='left')
    text(27,18,'Normal support',7.7,'Regular',edge)
    plate(28,32,26,-48); plate(19,36,28)
    plate(23,68,33,90,crack=True); text(23,89,'Query',8,'Regular',blue)
    arrow([(43,34),(58,34)],edge)
    arrow([(43,68),(58,68)],blue)
    poly([(60,21),(102,33),(102,69),(60,81)],'#ecf0f3','#687c8a',.65)
    text(80,45,'Frozen',8.2,'Italic'); text(80,56,'DINOv2',8.8,'Bold')
    arrow([(102,51),(113,51)])
    text(166,7,'Independent banks',9.2,'Bold')
    for j,res in enumerate((448,672,896,1120)):
        cx=140+j*20
        text(cx,20,str(res),7.4)
        for i in range(3):
            cy=34+17*i
            box(cx-9,cy-7.5,18,15,'#f6faf9','#789c99',.5)
            for a,b,r in [(-5,-3,1.85),(3,-3,1.1),(4,3.4,2.2),(-4,3.3,1.25)]:
                k=(i+2*j)%3-1
                dot(cx+a+k*.65,cy+b+(i-j%3)*.48,r*(1+((i+j)%3-1)*.12),teal,edge,.4)
            query(cx-.5,cy,1.65)
    for i,l in enumerate((5,11,23)):
        text(127.5,34+17*i,'L'+str(l),7.5,align='right')
    text(165,88,'3 layers × 4 resolutions',8.1,'Italic')
    arrow([(211,51),(219,51),(219,32),(228,32)])
    text(274,7,'Patch matching',9.2,'Bold')
    box(230,20,88,24,greenwash,edge,.65)
    text(274,32,'(b)  Pose selection',8.7,'Bold',edge)
    arrow([(274,44),(274,56)])
    box(230,57,88,24,bluewash,blue,.65)
    text(274,69,'(c)  Mass-weighted SFE',8.1,'Bold',blue)
    arrow([(318,69),(329,69),(329,51),(342,51)])
    text(391,7,'Calibrated fusion',9.2,'Bold')
    colors=['#dce7f0','#96b9ce','#4c86a8','#ebad62','#c7451f']
    for i in (2,1,0):
        grid(345+i*3.5,38-i*3.5,27,5,{(2,3):3,(3,3):2,(1,3):1,(0,2):1,(2,4):2,(4,2):1,(3,1):1},colors)
    text(362,21,'Bank maps',7.9)
    text(362,78,'Q95 scaling',8)
    arrow([(381,50),(395,50)])
    for i in range(4):
        coords = [(3,3),(0,1),(3,2),(1,1)]
        grid(398+21*(i%2),30+21*(i//2),19,5,{(2,3):[2,3,4,3][i],(2,4):2,(3,1):1,coords[i]:2,(1,3):1},colors)
    text(418,21,'Scale maps',7.9)
    text(418,78,'Layer fusion',8)
    arrow([(441,50),(465,50)])
    text(453,36,'Rank',7.5);text(453,44,'fusion',7.5)
    box(469,29,42,42,'#142641');plate(490,50,42,90,heat=True)
    text(489,78,'Anomaly map',7.9,'Bold')


def pose_detail():
    text(3,108,'(b)  Pose-aware support views',10,'Bold',edge,'left')
    text(5,124,'Support',8,'Regular',edge,'left')
    plate(18,142,29)
    text(19,191,'Query',8,'Regular',blue)
    plate(18,171,30,90,crack=True)
    arrow([(36,142),(65,142)],edge)
    text(50,123,'Open',7.7);text(50,132,'gate',7.7)
    arrow([(36,171),(59,171),(59,161),(68,161)],blue)
    text(50,183,'Pose',7.6,'Italic',blue)
    text(50,191,'match',7.6,'Italic',blue)
    for i,(a,s,caption) in enumerate([(0,'Original','Keep'),(90,'90°','Keep'),(45,'45°','Add offset'),(180,'180°','Exclude')]):
        x=86+i*44
        text(x,123,s,8.2)
        plate(x,142,33,a)
        if i==3:
            line([(x-12,154),(x+12,130)],warm,1.45)
        line([(x,158),(x,165)],gray,.65)
        if i==3:
            line([(x-4,165),(x+4,165)],gray,1.05)
        else:
            arrow([(x,165),(x,175)],edge if i<2 else warm,.8,3.5)
        text(x,183,caption,8.3,'Bold',edge if i<2 else warm if i==2 else gray)
    line([(67,161),(226,161)],blue,.65,(1.8,2.1))
    text(151,199,'A closed class gate retains only the original view.',8.1,'Italic')


def mass_detail():
    text(254,108,'(c)  Mass-weighted patch scoring (SFE)',10,'Bold',blue,'left')
    for i,cx in enumerate([318,450]):
        text(cx,124,['Sufficient local mass','Low local mass'][i],8.7,'Bold')
        # Same query and nearest centre in both diagrams. Other centres are farther away.
        x,y=cx-12,150
        dot(x,y,17,'#f1f5fa','#8299b3',.55,linestyle=(0,(2.8,2.5)))
        sites=[(17,0,4.3),(19,-10,4.6),(25,6,3.7),(30,-4,3.15),(15,11,3.75),
               (8,-16,2.9),(34,10,2.7),(-23,8,2.1),(-20,-10,3.25),(-27,-4,2.0)]
        if i:
            sites=[(17,0,1.7),(29,-14,2.1),(39,-9,4.2),(34,3,2),(43,6,3.1),
                   (37,13,3.7),(29,10,2.75),(-23,8,2.1),(-20,-10,3.25),(-27,-4,2.0)]
        for dx,dy,r in sites: dot(x+dx,y+dy,r,teal,edge,.55)
        line([(x,y),(x+17,y)],ink,.9); query(x,y,3.5)
        dot(x+17,y,.85,ink)
        text(x+8.5,y-5,'d',8,'Italic')
        box(cx-32,174,41,6,blue)
        if i: box(cx+9,174,23,6,warm)
        text(cx,188,['Nearest distance','Distance + penalty'][i],8.3,'Bold',ink if not i else warm)
    query(271,200,2.9);text(278,200,'Query patch',7.8,align='left')
    dot(335,200,2,teal,edge,.5);dot(343,200,3.35,teal,edge,.5)
    text(350,200,'Prototype mass',7.8,align='left')
    line([(412,200),(425,200)],ink,.9);text(430,200,'Same nearest distance',7.8,align='left')


overview()
line([(2,97),(514,97)],rule,.6,(3,2))
line([(244,103),(244,204)],rule,.55)
pose_detail()
mass_detail()
fig.savefig(ROOT/'figures'/f'{STEM}.pdf',metadata={'Title':'ScopeAD – independent matching, pose selection and mass-weighted scoring','CreationDate':None})
fig.savefig(SRC/f'{STEM}.svg',metadata={'Date':None})
fig.savefig(SRC/f'{STEM}.png',dpi=300)

