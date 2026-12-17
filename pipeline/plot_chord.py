"""从 e10 的两份画图脚本整理，使用本机 fsLR 32k 脑表面与 Brainnetome 标签。"""
from pathlib import Path
import numpy as np
import pandas as pd
import nibabel as nib
from scipy.sparse import coo_matrix, diags
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb, LinearSegmentedColormap, Normalize
from matplotlib.patches import Patch, Wedge
from matplotlib.cm import ScalarMappable
import shap
from plot_brain import TASKS, REGION_IDS
def chord(data, INFO, path, dpi):
    """每幅图按贡献排序，内部线宽分图定标，外部共享固定平方根标尺。"""
    TOP_INTRA, TOP_INTER = 20, 30
    TITLES = [label for _,label in TASKS]
    TASKS_KEYS = [key for key,_ in TASKS]
    ENDPOINT_ERRORS = []
    LABEL_COUNT = 0
    MAXIMUM = .15  # 固定参考刻度，跨队列可比，不截断大于此值的连接
    GROUPS = {'Anterior': [177,178,179,180,187,188], 'Middle': [183,184,185,186], 'Posterior': [175,176,181,182]}
    GROUP_COLORS = {'Anterior':'#DB6B6A', 'Middle':'#88C5E7', 'Posterior':'#8B98AB'}
    GROUP_FOR = {n:g for g,ns in GROUPS.items() for n in ns}
    CG = set(GROUP_FOR)
    ROI_COLORS = {175:'#88C5E7',176:'#5797BF',177:'#FACAC6',178:'#D89C97',179:'#DB6B6A',180:'#C75354',181:'#CDECFA',182:'#9DC7DD',183:'#FFEEC0',184:'#D9BE7A',185:'#BDC4D1',186:'#8B98AB',187:'#E99596',188:'#A83F46'}
    EXTERNAL_COLOR = '#BDC4D1'
    LOBES = ['Frontal Lobe','Parietal Lobe','Temporal Lobe','Insular Lobe','Limbic Lobe','Occipital Lobe','Subcortical Nuclei']

    def color(n,net):
        if n not in CG:
            return EXTERNAL_COLOR
        return ROI_COLORS[n] if net == 'inter' else GROUP_COLORS[GROUP_FOR[n]]

    def external_width(w):
        return .12 + 5.2*np.sqrt(w/MAXIMUM)

    def layout(net):
        blocks = list(GROUPS.items())
        if net == 'inter':
            for lobe in LOBES:
                nodes = sorted(n for n in INFO if n not in CG and INFO[n][0] == lobe)
                if nodes:
                    blocks.append((lobe,nodes))
        gap = np.deg2rad(5 if net == 'intra' else 2)
        total = sum(4 if net == 'inter' and n in CG else 1 for _,nodes in blocks for n in nodes)
        unit = (2*np.pi-gap*len(blocks))/total
        current = np.pi/2
        angles,spans = {},{}
        for _,nodes in blocks:
            for n in nodes:
                span = unit*(4 if net == 'inter' and n in CG else 1)
                angles[n] = current-span/2
                spans[n] = span
                current -= span
            current -= gap
        assert len(angles) == (14 if net == 'intra' else 246)
        return angles,spans

    def edge(ax,u,v,w,net,panel_max,angles,spans):
        t = np.linspace(0,1,160)
        endpoint_radius = .973 if net == 'intra' else .948
        a = endpoint_radius*np.array([np.cos(angles[u]),np.sin(angles[u])])
        b = endpoint_radius*np.array([np.cos(angles[v]),np.sin(angles[v])])
        p = (1-t[:,None])**3*a + 3*(1-t[:,None])**2*t[:,None]*(.22*a) + 3*(1-t[:,None])*t[:,None]**2*(.22*b) + t[:,None]**3*b
        segments = np.stack([p[:-1],p[1:]],axis=1)
        mid = (t[:-1]+t[1:])/2
        mix = mid*mid*(3-2*mid)
        c0,c1 = np.array(to_rgb(color(u,net))),np.array(to_rgb(color(v,net)))
        rgb = np.repeat(c0[None,:],len(mid),axis=0) if net == 'inter' else (1-mix[:,None])*c0 + mix[:,None]*c1
        alpha = np.full(len(mid),.88) if net == 'inter' else 1-.22*np.sin(np.pi*mid)**2
        body_width = .7+4.8*w/panel_max if net == 'intra' else external_width(w)
        widths = np.full(len(mid),body_width)
        if net == 'inter':
            # Taper display ports to fit their actual individual ROI sectors.
            x0,x1 = ax.get_xlim()
            points_per_unit = ax.get_window_extent().width/ax.figure.dpi*72/(x1-x0)
            au,av = .945*spans[u]*points_per_unit,.945*spans[v]*points_per_unit
            pu,pv = min(body_width,.52*au),min(body_width,.52*av)
            begin,end = np.clip(1-mid/.14,0,1),np.clip((mid-.86)/.14,0,1)
            begin,end = begin*begin*(3-2*begin),end*end*(3-2*end)
            widths = body_width-(body_width-pu)*begin-(body_width-pv)*end
            assert pu <= au*.52+1e-10 and pv <= av*.52+1e-10
        for pnt,n in [(a,u),(b,v)]:
            error = abs(float(np.angle(np.exp(1j*(np.arctan2(pnt[1],pnt[0])-angles[n])))))
            ENDPOINT_ERRORS.append(error)
            assert error < 1e-10
        ax.add_collection(LineCollection(segments,colors=np.column_stack([rgb,alpha]),linewidths=widths,capstyle='round',antialiased=True,zorder=1))

    def spread_labels(desired,low=-1.16,high=1.16,min_gap=.087):
        desired = np.asarray(desired,dtype=float)
        if len(desired) < 2:
            return np.clip(desired,low,high)
        gap = min(min_gap,(high-low)/(len(desired)-1))
        ys = np.clip(desired.copy(),low,high)
        for i in range(1,len(ys)):
            ys[i] = max(ys[i],ys[i-1]+gap)
        if ys[-1] > high:
            ys -= ys[-1]-high
        for i in range(len(ys)-2,-1,-1):
            ys[i] = min(ys[i],ys[i+1]-gap)
        if ys[0] < low:
            ys += low-ys[0]
        assert np.all(np.diff(ys) >= gap-1e-9)
        return ys

    def external_labels(ax,active,angles):
        nonlocal LABEL_COUNT
        for side in [-1,1]:
            nodes = [n for n in active if (1 if np.cos(angles[n])>=0 else -1) == side]
            nodes.sort(key=lambda n:np.sin(angles[n]))
            ys = spread_labels([np.sin(angles[n])*1.08 for n in nodes])
            for n,y in zip(nodes,ys):
                unit = np.array([np.cos(angles[n]),np.sin(angles[n])])
                start,elbow = unit*1.005,unit*1.065
                end = np.array([side*1.22,y])
                ax.plot([start[0],elbow[0],end[0]],[start[1],elbow[1],end[1]],color='#98A2AC',lw=.38,zorder=3)
                ax.text(side*1.245,y,INFO[n][1],ha='left' if side>0 else 'right',va='center',fontsize=6.8,color='#30343A',zorder=4)
                LABEL_COUNT += 1

    def circle(ax,edges,net):
        angles,spans = layout(net)
        shown = edges[:TOP_INTRA if net == 'intra' else TOP_INTER]
        active = {u for u,v,w in shown}|{v for u,v,w in shown}
        ax.set_xlim(-1.79,1.79)
        ax.set_ylim(-1.32,1.32)
        ax.set_aspect('equal')
        ax.apply_aspect()
        for u,v,w in reversed(shown):
            edge(ax,u,v,w,net,shown[0][2],angles,spans)
        for n in angles:
            theta,half = np.degrees(angles[n]),np.degrees(spans[n])*.475
            ax.add_patch(Wedge((0,0),1,theta-half,theta+half,width=(.030 if net=='intra' else .055),facecolor=color(n,net),edgecolor='white',linewidth=.25 if net=='inter' else .55,zorder=3))
            if net == 'intra':
                a = angles[n]
                pos = np.array([np.cos(a),np.sin(a)])*1.045
                rotation = np.degrees(a)
                ha = 'left'
                if np.cos(a)<0:
                    rotation += 180
                    ha = 'right'
                ax.text(*pos,INFO[n][1],ha=ha,va='center',rotation=rotation,rotation_mode='anchor',fontsize=7.3,color='#333333',zorder=4)
        if net == 'inter':
            external_labels(ax,active,angles)
        ax.axis('off')

    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})
    fig = plt.figure(figsize=(19.5,9.65),facecolor='white')
    fig.text(.01,.955,"A",fontsize=22,weight="bold")
    grid = fig.add_gridspec(2,3,left=.045,right=.996,top=.932,bottom=.022,wspace=.04,hspace=.16)
    for row,net in enumerate(['intra','inter']):
        for col,task in enumerate(TASKS_KEYS):
            ax = fig.add_subplot(grid[row,col])
            circle(ax,data[task,net],net)
            if row == 0:
                ax.set_title(TITLES[col],fontsize=19,weight='bold',pad=14)
    fig.text(.016,.725,f'Within cingulate (top {TOP_INTRA})',rotation=90,ha='center',va='center',fontsize=14,weight='bold')
    fig.text(.016,.235,f'Cingulate to other regions (top {TOP_INTER})',rotation=90,ha='center',va='center',fontsize=14,weight='bold')
    fig.legend(handles=[Patch(facecolor=GROUP_COLORS[g],label=g+' cingulate') for g in GROUPS],loc='center',bbox_to_anchor=(.53,.485),ncol=3,frameon=False,fontsize=11,columnspacing=2)
    assert len(ENDPOINT_ERRORS) == 2*sum(min(len(edges),20 if key[1]=='intra' else 30)
                                          for key,edges in data.items())
    fig.savefig(path,dpi=dpi,facecolor='white')
    plt.close(fig)
