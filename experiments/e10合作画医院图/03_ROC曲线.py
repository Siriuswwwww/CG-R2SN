#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""绘制原队列与MCAD三种二分类任务的ROC曲线。

依赖：numpy、pandas、matplotlib、scikit-learn。
直接运行即输出300dpi PNG；可用 --input-root、--output-dir、--dpi 修改路径或分辨率。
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


def add_roc_data(results):
    """使用已有95%CI；原队列CI须匹配同一组R+I+E预测。"""
    for (external, task), item in results.items():
        folder = item["folder"]
        if external:
            low = float(item["metric"]["AUC_CI_low"])
            high = float(item["metric"]["AUC_CI_high"])
        else:
            ci_table = pd.read_csv(folder / "ablation" / "metrics_with_AUC_CI.csv")
            selected = ci_table.loc[ci_table["model"] == "R+I+E"]
            require(len(selected) == 1, f"未找到唯一的R+I+E置信区间：{folder}")
            ci = selected.iloc[0]
            probabilities = pd.read_csv(
                folder / "ablation" / "test_model_probabilities.csv"
            ).set_index("subject_id")
            ids = item["predictions"]["subject_id"]
            require(not ids.duplicated().any() and not probabilities.index.duplicated().any(),
                    f"存在重复受试者编号：{folder}")
            matched = probabilities.loc[ids, "R+I+E"].to_numpy(dtype=float)
            require(np.allclose(matched, item["score"], atol=1e-10, rtol=1e-10),
                    f"R+I+E与Stacking预测不同，不能直接沿用其CI：{folder}")
            require(np.isclose(float(ci["AUC"]), item["auc"], atol=1e-12, rtol=0),
                    f"置信区间表的AUC不匹配：{folder}")
            low, high = float(ci["CI_low"]), float(ci["CI_high"])
        require(0 <= low <= item["auc"] <= high <= 1,
                f"置信区间范围不正确：{folder}")
        item["ci"] = (low, high)
        item["fpr"], item["tpr"], _ = roc_curve(
            item["y"], item["score"], drop_intermediate=False
        )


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


def main():
    args = parse_args()
    set_style()
    data = load_results(args.input_root)
    add_roc_data(data)
    fig = draw_figure(data)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    destination = args.output_dir / "05_ROC_原队列与MCAD.png"
    fig.savefig(destination, dpi=args.dpi, bbox_inches="tight",
                pad_inches=0.15, facecolor="white")
    plt.close(fig)
    print(f"Saved: {destination}")
    for (external, task), item in data.items():
        low, high = item["ci"]
        print(f"{'MCAD' if external else 'Internal'} | {task} | "
              f"n={item['n']} | AUC={item['auc']:.6f} | "
              f"95%CI=({low:.6f}, {high:.6f})")


if __name__ == "__main__":
    main()
