from config import TASKS, FIG, DPI
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
def require(condition, message):
    if not condition:
        raise ValueError(message)


def set_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "text.color": "black",
        "axes.labelcolor": "black",
        "axes.titlecolor": "black",
        "xtick.color": "black",
        "ytick.color": "black",
        "axes.edgecolor": "black",
        "axes.linewidth": 0.8,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    })


def draw_figure(data):
    tasks=TASKS
    blue='#88C5E7'
    red='#C75354'
    fig,axes=plt.subplots(1,3,figsize=(19.2,6.4))
    fig.subplots_adjust(left=.047,right=.993,bottom=.13,top=.88,wspace=.25)
    for k,((task,title,negative,positive),ax) in enumerate(zip(tasks,axes)):
        ax.set_facecolor('white')
        ax.plot([0,1],[0,1],color='#BDC4D1',lw=1.1,ls=(0,(4,4)),zorder=1)
        for external,color,label,style in [(False,blue,'Internal test','-'),(True,red,'MCAD external',(0,(4,2)))]:
            d=data[external,task];lo,hi=d['ci']
            ax.plot(d['fpr'],d['tpr'],color=color,lw=2.6 if not external else 2.3,ls=style,label=f"{label}: {d['auc']:.3f} ({lo:.3f}-{hi:.3f})",zorder=3)
        ax.set_xlim(-.015,1.015);ax.set_ylim(-.015,1.015);ax.set_aspect('equal')
        ax.set_xticks(np.linspace(0,1,6));ax.set_yticks(np.linspace(0,1,6))
        ax.grid(True,color='#E9EDF3',lw=.65,zorder=0)
        ax.spines['top'].set_visible(False);ax.spines['right'].set_visible(False)
        ax.set_xlabel('False positive rate',labelpad=8,fontsize=12,color='black')
        ax.set_ylabel('True positive rate',labelpad=8,fontsize=12,color='black')
        ax.tick_params(axis='both',colors='black',labelsize=11)
        ax.set_title(title,fontsize=17,weight='bold',pad=16,color='black')
        legend=ax.legend(loc='lower right',fontsize=8.2,title='AUC (95% CI)',title_fontsize=9,frameon=True,facecolor='white',edgecolor='#E7EBF0',borderpad=.75,labelspacing=.75,handlelength=2.5,labelcolor='black')
        legend.get_title().set_color('black')
        legend.get_frame().set_alpha(.97)
    return fig



def run(data):
    set_style()
    fig=draw_figure(data)
    FIG.mkdir(exist_ok=True,parents=True)
    fig.savefig(FIG/"roc.png",dpi=DPI,bbox_inches="tight",pad_inches=.18,facecolor="white")
    plt.close(fig)
