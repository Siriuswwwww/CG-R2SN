#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""绘制原队列与MCAD的逐行归一化混淆矩阵。

格内数字保留人数；颜色为每个真实类别内部的预测比例，两排色条均为0–1。
依赖：numpy、pandas、matplotlib、scikit-learn。
直接运行输出300dpi PNG；可用 --input-root、--output-dir、--dpi 修改配置。
"""

from pathlib import Path
import argparse

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

DEFAULT_INPUT = Path(r"example/project\result\e5")
DEFAULT_OUTPUT = Path(r"example/project\result\e10\00_医院")
# 中间任务仅调整展示名称，仍使用原始 AD=1、MCI=0 的概率和标签。
TASKS = [
    ("MCI_vs_NC", "MCI vs NC", "NC", "MCI"),
    ("AD_vs_MCI", "MCI vs AD", "MCI", "AD"),
    ("AD_vs_NC", "AD vs NC", "NC", "AD"),
]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT,
                        help="包含 result_4 和 MCAD_external_result_4 的目录")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT,
                        help="输出图片目录")
    parser.add_argument("--dpi", type=int, default=300, help="图片分辨率，默认300")
    args = parser.parse_args()
    if args.dpi <= 0:
        parser.error("dpi必须为正整数")
    return args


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


def load_results(root):
    """读取最终Stacking预测；核对标签、阈值、人数和原始指标。"""
    results = {}
    for external in (False, True):
        cohort = "MCAD_external_result_4" if external else "result_4"
        for task, title, negative, positive in TASKS:
            folder = root / cohort / task
            prediction_file = "external_predictions.csv" if external else "test_predictions.csv"
            predictions = pd.read_csv(folder / prediction_file)
            y = predictions["y_true"].to_numpy(dtype=int)
            score = predictions["stacking_probability"].to_numpy(dtype=float)
            guess = predictions["y_pred"].to_numpy(dtype=int)
            context = str(folder)
            require(np.isfinite(score).all() and ((score >= 0) & (score <= 1)).all(),
                    f"预测概率不在0–1范围内：{context}")
            require(set(np.unique(y)) == {0, 1}, f"真实标签必须包含0和1：{context}")
            coded = predictions["diagnosis"].map({negative: 0, positive: 1})
            require(coded.notna().all() and np.array_equal(y, coded.to_numpy(dtype=int)),
                    f"诊断与标签编码不一致：{context}")
            require(np.array_equal(guess, (score >= 0.5).astype(int)),
                    f"保存的预测分类与0.5阈值不一致：{context}")
            cm = confusion_matrix(y, guess, labels=[0, 1])
            auc = roc_auc_score(y, score)
            if external:
                metrics = pd.read_csv(folder / "external_metrics.csv")
                selected = metrics.loc[metrics["model"] == "stacking"]
                require(len(selected) == 1, f"未找到唯一的stacking指标行：{context}")
                metric = selected.iloc[0]
            else:
                metrics = pd.read_csv(folder / "test_metrics.csv")
                require(len(metrics) == 1, f"原队列指标必须为一行：{context}")
                metric = metrics.iloc[0]
            require(np.isclose(float(metric["AUC"]), auc, atol=1e-12, rtol=0),
                    f"AUC与原始指标不一致：{context}")
            expected_cm = metric[["TN", "FP", "FN", "TP"]].to_numpy(dtype=int)
            require(np.array_equal(cm.ravel(), expected_cm),
                    f"混淆矩阵与原始指标不一致：{context}")
            results[external, task] = {
                "folder": folder, "predictions": predictions, "metric": metric,
                "auc": auc, "cm": cm, "score": score, "y": y,
                "n": len(y), "classes": [negative, positive],
            }
    return results

from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable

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


def main():
    args = parse_args()
    set_style()
    data = load_results(args.input_root)
    fig = draw_figure(data)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    destination = args.output_dir / "06_归一化混淆矩阵_原队列与MCAD.png"
    fig.savefig(destination, dpi=args.dpi, bbox_inches="tight",
                pad_inches=0.15, facecolor="white")
    plt.close(fig)
    print(f"Saved: {destination}")
    print("Cell text: subject counts; cell color: row-normalized proportion (0–1).")
    for (external, task), item in data.items():
        print(f"{'MCAD' if external else 'Internal'} | {task} | "
              f"n={item['n']} | matrix={item['cm'].tolist()}")


if __name__ == "__main__":
    main()
