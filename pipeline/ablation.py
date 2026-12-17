# -*- coding: utf-8 -*-
"""对比有无年龄和性别时的 AUC，输出内部测试集及 MCAD 各一张 300 dpi PNG。

直接运行即可。推荐环境 example/user/.conda/envs/nii_read/python.exe
依赖 numpy、pandas、scipy、scikit-learn、matplotlib。
读取 e5 保存的 SVM 分支概率，仅在内部训练集上分别拟合六个逻辑回归元模型。
R、I、E 为局部影像组学、扣带回内部连接及外部连接，C 为年龄和性别。
MCI vs AD 面板沿用 AD_vs_MCI 的阳性类别 AD。
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from config import PRED, TABLES, FIG as OUTPUT, COHORTS, DPI, save
FILES = ("08_原始队列_协变量消融_AUC.png", "09_MCAD_协变量消融_AUC.png")
TASKS = (("MCI_vs_NC", "MCI vs NC"), ("AD_vs_MCI", "MCI vs AD"), ("AD_vs_NC", "AD vs NC"))
LABELS = ("R+I+E+C", "R+I+E", "C", "R", "I", "E")
COLORS = ("#DC686A", "#8596AE", "#B5C0CF", "#7EC2E9", "#F4A7A4", "#FFDA84")
COVARIATES = ["age", "sex"]
N_BOOT = 5000



def read_data(path):
    frame = pd.read_csv(path, dtype={"subject_id": str})
    if frame.subject_id.isna().any() or not frame.subject_id.is_unique:
        raise ValueError(f"受试者编号缺失或重复 {path}")
    if set(frame.y_true) != {0, 1}:
        raise ValueError(f"二分类标签异常 {path}")
    return frame


def inputs(frame, cov, training):
    suffix = "validation_probability" if training else "mean_probability"
    image = frame[[f"{key}_{suffix}" for key in ("rad", "intra", "inter")]].to_numpy()
    # 顺序与 LABELS 对应。除了第一行和第三行，其他模型均不含协变量。
    return [np.c_[image, cov], image, cov, image[:, [0]], image[:, [1]], image[:, [2]]]


def paired_auc(y, scores):
    """各模型共用分层重采样索引。区间反映固定模型在评价集上的抽样变异。"""
    auc = np.array([roc_auc_score(y, p) for p in scores.T])
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    n, m = len(pos), len(neg)
    rng = np.random.default_rng(7042)
    samples = np.empty((N_BOOT, scores.shape[1]))
    for start in range(0, N_BOOT, 100):
        batch = min(100, N_BOOT - start)
        ids = np.column_stack([rng.choice(pos, (batch, n)), rng.choice(neg, (batch, m))])
        ranks = rankdata(scores[ids], axis=1, method="average")
        samples[start:start+batch] = (ranks[:, :n].sum(axis=1) - n*(n+1)/2) / (n*m)
    lo, hi = np.quantile(samples, [.025, .975], axis=0)
    delta_ci = np.quantile(samples[:, 0] - samples[:, 1], [.025, .975])
    return auc, lo, hi, delta_ci, np.quantile(samples[:,0]-samples[:,2],[.025,.975])


def evaluate(task):
    train=read_data(PRED/'Train'/task/'oof.csv')
    imp = SimpleImputer(strategy="median")
    scale = StandardScaler()
    cov_train = scale.fit_transform(imp.fit_transform(train[COVARIATES]))
    models = []
    for features in inputs(train, cov_train, training=True):
        model = LogisticRegression(solver="lbfgs", C=1.0, class_weight="balanced",
                                   max_iter=3000, random_state=42)
        models.append(model.fit(features, train.y_true))

    for cohort, name in enumerate(COHORTS):
        test=read_data(PRED/name/task/'paired.csv')
        test=test.rename(columns={c:c.removeprefix('CG_') for c in test if c.startswith('CG_')})
        test['stacking_probability']=test.probability
        if cohort == 0 and not set(train.subject_id).isdisjoint(test.subject_id):
            raise ValueError(f"训练集与内部测试集存在重复编号 {task}")
        cov_test = scale.transform(imp.transform(test[COVARIATES]))
        matrices = inputs(test, cov_test, training=False)
        scores = np.column_stack([model.predict_proba(x)[:, 1]
                                  for model, x in zip(models, matrices)])
        # 先复现完整模型，再使用原始预测概率以保持主分析的排序与并列值。
        np.testing.assert_allclose(scores[:, 0], test.stacking_probability, rtol=0, atol=1e-9)
        scores[:, 0] = test.stacking_probability
        auc, lo, hi, ci, ci_img = paired_auc(test.y_true.to_numpy(), scores)
        yield cohort, (auc,lo,hi), ci, ci_img, len(test)


def draw(results, destination, dpi=DPI):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "text.color": "black", "axes.labelcolor": "black"})
    ypos = [5.18, 4.18, 3.18, 1.98, .98, -.02]
    fig = plt.figure(figsize=(16.4, 4.12), facecolor="white")
    for k, (task, title) in enumerate(TASKS):
        ax = fig.add_axes([.071+.332*k, .199, .222, .666])
        auc, lo, hi = results[task]
        ax.set_xlim(.4, 1.0)
        ax.set_ylim(-.58, 5.76)
        ax.set_xticks(np.arange(.4, 1.01, .1))
        ax.set_yticks(ypos, LABELS)
        ax.spines[["top", "left", "right"]].set_visible(False)
        ax.spines["bottom"].set_color("#6F767D")
        ax.tick_params(axis="y", length=0, pad=8, labelsize=11)
        ax.tick_params(axis="x", length=3, pad=4, labelsize=10.5)
        ax.set_xlabel("AUC (95% CI)", labelpad=8, fontsize=11)
        ax.set_title(title, fontsize=16, weight="bold", pad=12)
        ax.axhspan(4.7, 5.66, xmin=-.005, xmax=1.187, facecolor="#FCF0EE",
                   clip_on=False, zorder=-3)
        for grid in ax.get_xticks():
            chance = np.isclose(grid, .5)
            ax.axvline(grid, ls="--" if chance else "-", lw=.95 if chance else .65,
                       color="#BFC8D2" if chance else "#E9EEF1", zorder=-1)
        ax.axhline(2.58, xmin=0, xmax=1.17, clip_on=False, color="#DFE5EA", lw=.85)
        for j, (pos, color) in enumerate(zip(ypos, COLORS)):
            ax.errorbar(auc[j], pos, xerr=[[auc[j]-lo[j]], [hi[j]-auc[j]]],
                        fmt="D" if j == 0 else "o", ms=8 if j == 0 else 7.5,
                        elinewidth=3.1, ecolor=color, color=color, markeredgewidth=.9,
                        markeredgecolor="#687685" if j else "#914544",
                        capsize=3.3, capthick=1.1, zorder=3)
            ax.text(1.155, pos, f"{auc[j]:.3f}", transform=ax.get_yaxis_transform(),
                    ha="right", va="center", fontsize=11.3,
                    weight="bold" if j == 0 else "normal")
    fig.savefig(destination, dpi=dpi, facecolor="white", bbox_inches="tight", pad_inches=.13)
    plt.close(fig)


def run():
    results = [{}, {}]
    rows, contrasts, imaging = [], [], []
    for task, _ in TASKS:
        for cohort, values, ci, ci_img, n in evaluate(task):
            results[cohort][task]=values
            auc,lo,hi=values
            for j,label in enumerate(LABELS):
                rows.append(dict(cohort=COHORTS[cohort],task=task,n=n,model=label,
                                 AUC=auc[j],CI_low=lo[j],CI_high=hi[j]))
            contrasts.append(dict(cohort=COHORTS[cohort],task=task,n=n,contrast='R+I+E+C vs R+I+E',
                                  delta_AUC=auc[0]-auc[1],CI_low=ci[0],CI_high=ci[1]))
            imaging.append(dict(cohort=COHORTS[cohort],task=task,n=n,contrast='R+I+E+C vs C',
                                delta_AUC=auc[0]-auc[2],CI_low=ci_img[0],CI_high=ci_img[1]))
    save(pd.DataFrame(imaging),TABLES/'add_imaging.csv')
    save(pd.DataFrame(rows),TABLES/'ablation.csv')
    save(pd.DataFrame(contrasts),TABLES/'add_covariates.csv')
    OUTPUT.mkdir(parents=True,exist_ok=True)
    for cohort,filename in enumerate(FILES):
        draw(results[cohort],OUTPUT/filename)
    print(pd.DataFrame(contrasts).round(5).to_string(index=False))

if __name__=='__main__':
    run()
