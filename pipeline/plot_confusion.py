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
    blue_cmap=LinearSegmentedColormap.from_list('reference_blue',['#FFFFFF','#CDECFA','#88C5E7','#8B98AB'])
    red_cmap=LinearSegmentedColormap.from_list('reference_red',['#FFFFFF','#FACAC6','#DB6B6A','#C75354'])
    fig=plt.figure(figsize=(18.5,10.5),facecolor='white')
    grid=fig.add_gridspec(2,3,left=.085,right=.915,top=.92,bottom=.085,wspace=.20,hspace=.22)
    for row,external in enumerate([False,True]):
        cmap=red_cmap if external else blue_cmap
        color_max=1
        for col,(task,title,negative,positive) in enumerate(tasks):
            ax=fig.add_subplot(grid[row,col]);d=data[external,task];cm=d['cm']
            # 行为真实类别、列为预测类别；每行的颜色数值之和为1。
            proportion=cm/cm.sum(axis=1,keepdims=True)
            require(np.allclose(proportion.sum(axis=1),1), '逐行归一化失败')
            ax.imshow(proportion,cmap=cmap,vmin=0,vmax=color_max,interpolation='nearest')
            for i in range(2):
                for j in range(2):
                    ax.text(j,i,str(int(cm[i,j])),ha='center',va='center',fontsize=18,weight='normal',color='black')
            ax.set_xticks([0,1],d['classes'],fontsize=13,color='black');ax.set_yticks([0,1],d['classes'],fontsize=13,color='black')
            ax.tick_params(axis='both',length=0,pad=8,colors='black')
            ax.set_xticks([-.5,.5,1.5],minor=True);ax.set_yticks([-.5,.5,1.5],minor=True)
            ax.grid(which='minor',color='white',linewidth=4);ax.tick_params(which='minor',length=0)
            for spine in ax.spines.values():spine.set_visible(False)
            ax.set_xlabel('Predicted class',fontsize=12,labelpad=9,color='black')
            ax.set_ylabel('True class',fontsize=12,labelpad=9,color='black')
            if row==0:ax.set_title(title,fontsize=17,weight='bold',pad=14,color='black')
        fig.canvas.draw()
        position=ax.get_position()
        cax=fig.add_axes([.946,position.y0,.008,position.height])
        cb=fig.colorbar(ScalarMappable(norm=Normalize(0,color_max),cmap=cmap),cax=cax)
        cb.set_ticks([0,.2,.4,.6,.8,1]);cb.set_ticklabels(['0','0.2','0.4','0.6','0.8','1']);cb.set_label('Row-normalized proportion',labelpad=10,fontsize=11,color='black')
        cb.outline.set_visible(True);cb.outline.set_linewidth(.6);cb.outline.set_edgecolor('black');cb.ax.tick_params(length=3,labelsize=10,colors='black')
    fig.text(.025,.731,'Internal test cohort',rotation=90,va='center',ha='center',fontsize=13,weight='normal',color='black')
    fig.text(.025,.273,'MCAD external validation',rotation=90,va='center',ha='center',fontsize=13,weight='normal',color='black')
    return fig



def run(data):
    set_style()
    fig=draw_figure(data)
    FIG.mkdir(exist_ok=True,parents=True)
    fig.savefig(FIG/"confusion.png",dpi=DPI,bbox_inches="tight",pad_inches=.18,facecolor="white")
    plt.close(fig)
