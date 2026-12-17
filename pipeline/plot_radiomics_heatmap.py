"""内部队列 14 × 47 项影像组学组间比较，按诊断对分别进行 BH-FDR 校正。
包括训练和内部留出受试者，限于探索性描述。结果不用于特征筛选、训练或调参。
沿用 e2 的等方差双侧独立样本 t 检验。每幅图展示本组 658 项检验的 -log10(q)。
"""
import os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import ttest_ind, false_discovery_control
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize

ROOT = Path(os.environ.get('CG_ROOT', r'example/project'))
SPLIT = ROOT / 'result/e5/result_4/global_patient_split.csv'
RAW = (Path(os.environ.get('CG_DATA', 'example/data')) / 'data_clean/R2SN')
TASKS = [('AD','NC'), ('MCI','NC'), ('AD','MCI')]
NODES = [f'CG_{side}_7_{k}' for k in range(1,8) for side in 'LR']

def load_data():
    df = pd.read_csv(SPLIT, dtype={'subject_id':str})
    if not df.subject_id.is_unique or df.diagnosis.value_counts().to_dict() != {'NC':213,'MCI':288,'AD':422}:
        raise ValueError('内部队列名单与原始 923 人不符')
    blocks = []
    names = None
    for row in df.itertuples(index=False):
        path = RAW/row.center/(row.center+'_CG')/'radiomics'/(row.subject_id+'.csv')
        rad = pd.read_csv(path)
        if names is None:
            names = list(rad.columns)
        if rad.shape != (14,47) or list(rad.columns) != names:
            raise ValueError(f'特征维度或名称不一致 {path}')
        blocks.append(rad.to_numpy(float))
    return np.stack(blocks), df.diagnosis.to_numpy(), names

ALPHA = 0.05

def significance(x, labels, names):
    """每次比较仅对自身的 658 个原始 P 值校正，计算使用未舍入数值。"""
    arrays, tables, summaries = [], [], []
    for a,b in TASKS:
        xa, xb = x[labels==a], x[labels==b]
        stat, p = ttest_ind(xa, xb, axis=0, equal_var=True,
                            nan_policy='omit', alternative='two-sided')
        if p.shape != (14,47):
            raise ValueError('每项比较须包含 14 × 47 个检验')
        if np.any(~np.isfinite(p) | (p <= 0) | (p>1)):
            raise ValueError(f'{a} vs {b} 有不可用的 P 值，请检查原始数据')
        q = false_discovery_control(p.ravel(), method='bh').reshape(p.shape)
        strength = -np.log10(q)
        arrays.append(strength)
        task = f'{a}_vs_{b}'
        tables.append(pd.DataFrame({
            'task': task,
            'BNA_ID': np.repeat(np.arange(175,189),47),
            'region': np.repeat(NODES,47),
            'feature': np.tile(names,14),
            'group_A': a, 'group_B': b,
            'n_A': np.isfinite(xa).sum(axis=0).ravel(),
            'n_B': np.isfinite(xb).sum(axis=0).ravel(),
            't_A_minus_B': stat.ravel(),
            'p_raw': p.ravel(), 'q_BH_FDR': q.ravel(),
            'neg_log10_q': strength.ravel(), 'q_lt_0.05': (q < ALPHA).ravel()
        }))
        summaries.append(dict(task=task, n_tests=p.size, p_lt_0_05=int((p<ALPHA).sum()),
                              q_lt_0_05=int((q<ALPHA).sum()), min_q=q.min(),
                              max_neg_log10_q=strength.max()))
    return np.stack(arrays), pd.concat(tables,ignore_index=True), pd.DataFrame(summaries)


# 同一线性色轴用于三项比较。浅色起点为色卡浅蓝与白色的混合色。
STOPS = [(0, '#F4FAFD'), (1.2, '#CDECFA'), (5, '#88C5E7'), 
         (10, '#BDC4D1'), (15, '#FFEEC0'), (20, '#FACAC6'),
         (30, '#DB6B6A'), (40, '#C75354')]

def draw(mats, names):
    plt.rcParams.update({'font.family':'DejaVu Sans', 'text.color':'black',
                         'axes.labelcolor':'black', 'pdf.fonttype':42})
    cm = LinearSegmentedColormap.from_list('CG_paper',[(x/40,c) for x,c in STOPS],N=1024)
    vmax = max(40, 5*np.ceil(mats.max()/5))
    scale = Normalize(0, vmax)
    fig = plt.figure(figsize=(22,13.6), facecolor='white')
    grid = fig.add_gridspec(3,1,left=.087,right=.924,bottom=.232,top=.947,hspace=.245)
    for i,((a,b),matrix) in enumerate(zip(TASKS,mats)):
        ax=fig.add_subplot(grid[i])
        mesh=ax.imshow(matrix, aspect='auto',cmap=cm,norm=scale,interpolation='nearest')
        ax.set_title(f'{a} vs. {b}',size=20,weight='bold',pad=10)
        ax.set_yticks(np.arange(14),NODES,fontsize=10.3)
        ax.set_ylabel('Cingulate subregions',fontsize=13,labelpad=13)
        if i==2:
            ax.set_xticks(np.arange(47),names,rotation=60,ha='right',va='center',
                          rotation_mode='anchor',fontsize=10.6)
        else:
            ax.set_xticks([])
        ax.set_xticks(np.arange(.5,46),minor=True)
        ax.set_yticks(np.arange(.5,13),minor=True)
        ax.grid(which='minor',linewidth=.38,color='white',alpha=.6)
        ax.tick_params(which='both',length=0,pad=6)
        for side in ax.spines.values():
            side.set_color('#C6D1DB')
            side.set_linewidth(.6)
    cax=fig.add_axes([.943,.301,.012,.577])
    cb=fig.colorbar(mesh,cax=cax,ticks=np.arange(0,vmax+1,5))
    cb.ax.tick_params(labelsize=13,length=3,pad=5)
    cb.outline.set_linewidth(.6)
    cb.outline.set_edgecolor('#8998A8')
    cb.set_label(r'$-\log_{10}(q)$',size=16,labelpad=10)
    return fig

def run():
    from config import FIG, DPI, TABLES, save
    x,y,names = load_data()
    mats, detail, summary = significance(x,y,names)
    save(detail, TABLES/'Internal_radiomics_BH_FDR.csv')
    save(summary, TABLES/'Internal_radiomics_BH_FDR_summary.csv')
    print(summary.to_string(index=False))
    print('Internal cohort',len(y),'matrix',mats.shape,'max',mats.max(axis=(1,2)))
    fig = draw(mats,names)
    FIG.mkdir(parents=True, exist_ok=True)
    path=FIG/'Internal_radiomics_heatmap.png'
    fig.savefig(path,dpi=DPI,facecolor='white',bbox_inches='tight',pad_inches=.18)
    plt.close(fig)
    print(path)

if __name__ == '__main__':
    run()

