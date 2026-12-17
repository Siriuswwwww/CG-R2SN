# -*- coding: utf-8 -*-
"""绘制原队列和 MCAD 的连接 SHAP 贡献弦图（两个 PNG）。

直接运行本文件即可。默认输出到 result/e10/00_医院。
推荐环境：example/user/.conda/envs/nii_read/python.exe
依赖：numpy pandas matplotlib scipy openpyxl。

三列依次为 MCI vs NC、MCI vs AD、AD vs NC；
MCI vs AD 读取 AD_vs_MCI 模型的绝对 SHAP 贡献，不改变模型标签。
上排内部网络前20条，下排外部网络前30条，分别按 mean(|SHAP|) 排序。
内部网络线宽只用于同一小图内比较；外部网络线身使用共同平方根标尺。
前/中/后是用于展示的空间分组：A24rv/A32p/A32sg；A24cd/A23c；A23d/A23v。
下排每个扣带回亚区使用独立颜色，连线为纯色，外部脑区统一灰蓝。
简称和 L/R 从 BNA_subregions.xlsx 读取；外圈附近收细以对齐脑区扇区。
只保存 PNG，不写入新的分析表、NIfTI 或模型文件，也不重新训练。

可选命令行参数：--output-dir 路径 --dpi 300 --top-intra 20 --top-inter 30
"""
from pathlib import Path
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch, Wedge


import argparse

DEFAULT_PROJECT_ROOT = Path(r'example/project')
DEFAULT_OUTPUT_DIR = DEFAULT_PROJECT_ROOT / 'result/e10/00_医院'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--dpi', type=int, default=300)
    parser.add_argument('--top-intra', type=int, default=20)
    parser.add_argument('--top-inter', type=int, default=30)
    args = parser.parse_args()
    if args.dpi <= 0 or args.top_intra <= 0 or args.top_inter <= 0:
        parser.error('dpi 和连接展示数量必须为正整数')
    ROOT = DEFAULT_PROJECT_ROOT
    OUT = Path(args.output_dir)
    OUT.mkdir(parents=True,exist_ok=True)
    TOP_INTRA, TOP_INTER = args.top_intra, args.top_inter
    TASKS = ['MCI_vs_NC', 'AD_vs_MCI', 'AD_vs_NC']
    TITLES = ['MCI vs NC', 'MCI vs AD', 'AD vs NC']
    GROUPS = {'Anterior': [177,178,179,180,187,188], 'Middle': [183,184,185,186], 'Posterior': [175,176,181,182]}
    GROUP_COLORS = {'Anterior':'#DB6B6A', 'Middle':'#88C5E7', 'Posterior':'#8B98AB'}
    GROUP_FOR = {n:g for g,ns in GROUPS.items() for n in ns}
    CG = set(GROUP_FOR)
    ROI_COLORS = {175:'#88C5E7',176:'#5797BF',177:'#FACAC6',178:'#D89C97',179:'#DB6B6A',180:'#C75354',181:'#CDECFA',182:'#9DC7DD',183:'#FFEEC0',184:'#D9BE7A',185:'#BDC4D1',186:'#8B98AB',187:'#E99596',188:'#A83F46'}
    EXTERNAL_COLOR = '#BDC4D1'
    LOBES = ['Frontal Lobe','Parietal Lobe','Temporal Lobe','Insular Lobe','Limbic Lobe','Occipital Lobe','Subcortical Nuclei']

    atlas_table = pd.read_excel(ROOT / '材料参考/BNA_subregions.xlsx')
    assert len(atlas_table) == 123
    atlas_table['Lobe'] = atlas_table['Lobe'].ffill()
    INFO = {}
    for _, row in atlas_table.iterrows():
        short = str(row['Unnamed: 5']).split(',')[0].strip()
        assert short and short != 'nan'
        for hemi, col in [('L','Label ID.L'),('R','Label ID.R')]:
            key = int(row[col])
            assert key not in INFO
            INFO[key] = (str(row['Lobe']).strip(), short + '_' + hemi)
    assert set(INFO) == set(range(1,247))
    assert len({v[1] for v in INFO.values()}) == 246

    def parse_cingulate(s):
        match = re.fullmatch(r'R([1-7])_?([LR])', s)
        assert match, s
        return 175 + 2*(int(match[1])-1) + (match[2] == 'R')

    DATA = {}
    AUDIT = []
    all_weights = []
    for cohort in ['result_4', 'MCAD_external_result_4']:
        for task in TASKS:
            folder = ROOT / 'result/e5' / cohort / task / 'shap'
            fname = 'shap_feature_importance.csv' if cohort == 'result_4' else 'SHAP_selected_imaging_feature_ranking.csv'
            wc = 'mean_abs_shap' if cohort == 'result_4' else 'mean_abs_SHAP'
            ranking = pd.read_csv(folder / fname)
            selected = ranking[ranking.feature.str.startswith(('intra:', 'inter:'))]
            subjects_file = 'shap_values_by_subject.csv' if cohort == 'result_4' else 'SHAP_values_by_subject.csv'
            values = pd.read_csv(folder / subjects_file, usecols=selected.feature.tolist())
            calculated = values.abs().mean()
            expected = selected.set_index('feature')[wc]
            assert np.allclose(calculated.loc[expected.index], expected, rtol=1e-8, atol=1e-12)
            for net in ['intra', 'inter']:
                net_rows = ranking[ranking.feature.str.startswith(net + ':')]
                training_features = pd.read_csv(ROOT / 'result/e5/result_4' / task / f'{net}_selected_features.csv')
                assert set(net_rows.feature.str.split(':',n=1).str[1].str.strip()) == set(training_features.feature)
                edges = []
                for _, row in net_rows.iterrows():
                    name = row.feature.split(':',1)[1].strip()
                    if net == 'intra':
                        u,v = map(parse_cingulate, name.removeprefix('Intra_').split('-'))
                        assert u in CG and v in CG and u != v
                    else:
                        source,target = name.removeprefix('Inter_').split('_')
                        u,v = parse_cingulate(source),int(target)
                        assert u in CG and v in INFO and v not in CG
                    w = float(row[wc])
                    assert np.isfinite(w) and w >= 0
                    edges.append((int(u),int(v),w))
                assert len({(u,v) for u,v,w in edges}) == len(edges)
                edges.sort(key=lambda x:x[2], reverse=True)
                DATA[cohort,task,net] = edges
                all_weights.extend(w for u,v,w in edges)
                shown = edges[:TOP_INTRA if net == 'intra' else TOP_INTER]
                AUDIT.append({'cohort':cohort,'task':task,'network':net,'candidates':len(edges),'displayed':len(shown),'subjects':len(values),'cutoff_mean_abs_SHAP':shown[-1][2],'annotated_endpoints':len({u for u,v,w in shown}|{v for u,v,w in shown})})
    MAXIMUM = max(all_weights)
    ENDPOINT_ERRORS = []
    LABEL_COUNT = 0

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
    paths = []
    for cohort in ['result_4','MCAD_external_result_4']:
        fig = plt.figure(figsize=(19.5,12),facecolor='white')
        grid = fig.add_gridspec(2,3,left=.055,right=.993,top=.925,bottom=.20,wspace=.045,hspace=.17)
        for row,net in enumerate(['intra','inter']):
            for col,task in enumerate(TASKS):
                ax = fig.add_subplot(grid[row,col])
                circle(ax,DATA[cohort,task,net],net)
                if row == 0:
                    ax.set_title(TITLES[col],fontsize=19,weight='bold',pad=14)
        fig.text(.022,.745,f'Within cingulate (top {TOP_INTRA})',rotation=90,ha='center',va='center',fontsize=14,weight='bold')
        fig.text(.022,.345,f'Cingulate to other regions (top {TOP_INTER})',rotation=90,ha='center',va='center',fontsize=14,weight='bold')
        fig.legend(handles=[Patch(facecolor=GROUP_COLORS[g],label=g+' cingulate') for g in GROUPS],loc='lower center',bbox_to_anchor=(.53,.550),ncol=3,frameon=False,fontsize=11,columnspacing=2)
        path = OUT / ('01_原队列_连接SHAP弦图.png' if cohort=='result_4' else '02_MCAD_连接SHAP弦图.png')
        fig.savefig(path,dpi=args.dpi,facecolor='white',bbox_inches='tight',pad_inches=.08)
        plt.show()
        plt.close(fig)
        paths.append(str(path))
    expected_endpoints = 2*sum(len(edges[:TOP_INTRA if key[2]=='intra' else TOP_INTER]) for key,edges in DATA.items())
    assert len(ENDPOINT_ERRORS) == expected_endpoints
    print('图谱简称、入选特征、逐受试者 SHAP 汇总及连接端点均已核对。')
    for item in AUDIT:
        print(f"[数据] {item['cohort']} | {item['task']} | {item['network']}: "
              f"{item['displayed']}/{item['candidates']} 条连接，n={item['subjects']}")
    print('内部网络按各图最大贡献独立缩放线宽；外部网络共用平方根线宽标尺。')
    print('Top N 是展示截断，不是统计显著性阈值；没有显示不代表没有连接或贡献为零。')
    for path in paths:
        print(f'[已保存] {path}')


if __name__ == '__main__':
    main()
