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
def beeswarm(x, phi, names, title, path, dpi, seed):
    """影像特征与年龄、性别共同排序，展示前10项。先取前十再画，避免将其他特征合并到第十行。"""
    top = np.argsort(-np.abs(phi).mean(axis=0),kind='stable')[:10]
    exp = shap.Explanation(values=phi[:,top],data=x[:,top],feature_names=[names[i] for i in top])
    cmap = LinearSegmentedColormap.from_list('blue_red',['#79BDE7','#B9DDF2','#FACAC6','#EB8687','#DD5559'])
    fig,ax = plt.subplots(figsize=(10.6,6.5),facecolor='white')
    fig.subplots_adjust(left=.238,right=.872,bottom=.12,top=.9)
    np.random.seed(seed)
    shap.plots.beeswarm(exp, order=np.arange(len(top)), max_display=len(top),color=cmap,
                        color_bar=False,group_remaining_features=False,show=False,
                        plot_size=None,s=13 if len(x)<200 else 8,ax=ax,alpha=.88)
    ax.set_title(title,fontsize=16,weight='bold',pad=12)
    ax.set_xlabel('SHAP value (final-model log-odds)',fontsize=11,labelpad=8)
    ax.tick_params(axis='both',labelsize=10,colors='black')
    cax = fig.add_axes([.914,.12,.0065,.78])
    cb = fig.colorbar(ScalarMappable(norm=Normalize(0,1),cmap=cmap), cax=cax)
    cb.set_ticks([0,1],labels=['Low','High'])
    cb.ax.tick_params(length=0,labelsize=10)
    cb.outline.set_visible(False)
    cb.set_label('Feature value',fontsize=11)
    fig.savefig(path,dpi=dpi,facecolor='white')
    plt.close(fig)
