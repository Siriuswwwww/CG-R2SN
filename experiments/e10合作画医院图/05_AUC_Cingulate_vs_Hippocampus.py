# -*- coding: utf-8 -*-
"""Cingulate cortex versus hippocampus: AUC point estimates and 95% CIs.

直接运行即可生成英文版双点区间图，默认输出300 dpi PNG。
依赖：numpy、pandas、scipy、scikit-learn、matplotlib。
推荐环境：example/user/.conda/envs/nii_read/python.exe

数据口径：
1. 原始队列使用 e5/result_4/hippocampus_comparison 中同一测试人群的
   CG、H预测及已经保存的AUC置信区间。
2. MCAD使用 e6/result2_误分类 的海马—扣带回配对预测，
   并核对 e6/result7_误分类/MCAD分类结果 中的AUC。
   这与 e5/MCAD_external_result_4 的独立预测输出不同，不混用。
3. MCAD置信区间为5000次按真实类别分层的受试者bootstrap，
   每次两个模型使用同一组重采样受试者；保持模型固定，不重新训练。
4. 图中区间是各模型AUC的95% CI，不是两个模型AUC差值的CI。
"""

from pathlib import Path
import argparse
import re

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.text import Text


PROJECT_ROOT = Path(r"example/project")
OUTPUT_DIR = Path(r"example/local\demo\paper\00_医院")
OUTPUT_NAME = "05_AUC_Cingulate_vs_Hippocampus.png"

TASKS = [
    ("MCI_vs_NC", "MCI vs NC", "MCI", "NC"),
    ("AD_vs_MCI", "MCI vs AD", "AD", "MCI"),
    ("AD_vs_NC", "AD vs NC", "AD", "NC"),
]
COLORS = {"CG": "#88C5E5", "H": "#DC6B6C"}
COHORT_TITLES = {
    "Internal": "Original cohort test set",
    "MCAD": "MCAD external validation",
}

# 与最终预览保持一致的图形参数。
INTERVAL_LINE_WIDTH = 3.6
CAP_LINE_WIDTH = 2.5
CAP_SIZE = 5
MARKER_SIZE = 7.5
FIGURE_SIZE = (14.6, 6.6)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42000)
    args = parser.parse_args()
    if args.dpi <= 0 or args.bootstrap <= 0:
        parser.error("--dpi and --bootstrap must be positive integers.")
    return args


def check_predictions(table, columns, positive, negative, context):
    require(not table["subject_id"].isna().any(),
            f"Missing subject IDs: {context}")
    require(not table["subject_id"].astype(str).str.casefold().duplicated().any(),
            f"Duplicate subject IDs: {context}")
    y = table["y_true"].to_numpy(dtype=int)
    require(set(np.unique(y)) == {0, 1},
            f"Both outcome classes are required: {context}")
    coded = table["diagnosis"].map({negative: 0, positive: 1})
    require(coded.notna().all() and np.array_equal(y, coded.to_numpy(dtype=int)),
            f"Diagnosis and binary labels do not match: {context}")
    scores = table[columns].to_numpy(dtype=float)
    require(np.isfinite(scores).all() and ((scores >= 0) & (scores <= 1)).all(),
            f"Probabilities must be finite and in [0, 1]: {context}")
    return y, scores


def load_internal(result_root):
    records = []
    root = result_root / "e5" / "result_4" / "hippocampus_comparison"
    for task, title, positive, negative in TASKS:
        folder = root / task
        prediction = pd.read_csv(folder / "test_model_probabilities.csv")
        metrics = pd.read_csv(folder / "metrics_with_AUC_CI.csv")
        require(not metrics["model"].duplicated().any(),
                f"Duplicate model metrics: {folder}")
        metrics = metrics.set_index("model")
        y, probabilities = check_predictions(
            prediction, ["CG", "H"], positive, negative, folder
        )
        for index, model in enumerate(["CG", "H"]):
            row = metrics.loc[model]
            auc = roc_auc_score(y, probabilities[:, index])
            low, high = float(row["CI_low"]), float(row["CI_high"])
            require(int(row["n"]) == len(prediction),
                    f"Sample count does not match: {folder}/{model}")
            require(np.isclose(auc, float(row["AUC"]), atol=1e-12, rtol=0),
                    f"AUC does not match saved metrics: {folder}/{model}")
            require(0 <= low <= auc <= high <= 1,
                    f"Invalid AUC CI: {folder}/{model}")
            records.append({
                "task": title, "model": model, "n": len(prediction),
                "auc": float(auc), "low": low, "high": high,
            })
    return records


def paired_stratified_auc_ci(y, probabilities, repeats, seed):
    """固定各类别人数，两个模型始终重采样同一批受试者。"""
    positive = np.flatnonzero(y == 1)
    negative = np.flatnonzero(y == 0)
    n_positive, n_negative = len(positive), len(negative)
    rng = np.random.default_rng(seed)
    bootstrap_values = []
    for start in range(0, repeats, 250):
        batch_size = min(250, repeats - start)
        indices = np.concatenate([
            rng.choice(positive, size=(batch_size, n_positive)),
            rng.choice(negative, size=(batch_size, n_negative)),
        ], axis=1)
        batch = []
        for column in range(2):
            ranks = rankdata(
                probabilities[indices, column], axis=1, method="average"
            )
            aucs = (
                ranks[:, :n_positive].sum(axis=1)
                - n_positive * (n_positive + 1) / 2
            ) / (n_positive * n_negative)
            batch.append(aucs)
        bootstrap_values.append(np.column_stack(batch))
    values = np.concatenate(bootstrap_values, axis=0)
    require(values.shape == (repeats, 2),
            "Unexpected bootstrap output shape.")
    require(np.isfinite(values).all(), "Non-finite bootstrap AUCs.")
    return np.quantile(values, [0.025, 0.975], axis=0)


def load_mcad(result_root, repeats, seed):
    records = []
    paired_root = result_root / "e6" / "result2_误分类"
    summary_path = (
        result_root / "e6" / "result7_误分类"
        / "MCAD分类结果" / "MCAD分类指标汇总.csv"
    )
    summary = pd.read_csv(summary_path)
    for task_index, (task, title, positive, negative) in enumerate(TASKS):
        path = paired_root / task / "全部配对预测.csv"
        prediction = pd.read_csv(path)
        y, probabilities = check_predictions(
            prediction, ["CG_阳性概率", "H_阳性概率"],
            positive, negative, path,
        )
        intervals = paired_stratified_auc_ci(
            y, probabilities, repeats, seed + task_index
        )
        for column, model in enumerate(["CG", "H"]):
            selected = summary.loc[
                summary["任务"].eq(task) & summary["模型"].eq(model)
            ]
            require(len(selected) == 1,
                    f"Expected one MCAD metric row: {task}/{model}")
            row = selected.iloc[0]
            auc = roc_auc_score(y, probabilities[:, column])
            low, high = (float(value) for value in intervals[:, column])
            require(len(prediction) == int(row["配对样本数"]),
                    f"MCAD sample count mismatch: {task}/{model}")
            require(np.isclose(auc, float(row["AUC"]), atol=1e-12, rtol=0),
                    f"MCAD AUC does not match result7 metrics: {task}/{model}")
            require(0 <= low <= auc <= high <= 1,
                    f"Invalid MCAD AUC CI: {task}/{model}")
            records.append({
                "task": title, "model": model, "n": len(prediction),
                "auc": float(auc), "low": low, "high": high,
            })
    return records


def draw_figure(results):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.unicode_minus": False,
        "text.color": "black",
        "axes.labelcolor": "black",
        "xtick.color": "black",
        "ytick.color": "black",
        "axes.edgecolor": "black",
        "figure.facecolor": "white",
    })
    fig, axes = plt.subplots(1, 2, figsize=FIGURE_SIZE)
    fig.subplots_adjust(
        left=0.11, right=0.98, bottom=0.13, top=0.78, wspace=0.36
    )
    for ax, cohort in zip(axes, ["Internal", "MCAD"]):
        records = results[cohort]
        for task_index, (_, title, _, _) in enumerate(TASKS):
            y = 2 - task_index
            group = {
                row["model"]: row for row in records if row["task"] == title
            }
            ax.plot(
                [group["CG"]["auc"], group["H"]["auc"]],
                [y + 0.13, y - 0.13],
                color="#D5D9DE", linewidth=1.4, zorder=1,
            )
            for model, offset, marker in [
                ("CG", 0.13, "o"), ("H", -0.13, "s")
            ]:
                row = group[model]
                position = y + offset
                ax.errorbar(
                    row["auc"], position,
                    xerr=[
                        [row["auc"] - row["low"]],
                        [row["high"] - row["auc"]],
                    ],
                    fmt=marker, color=COLORS[model], ecolor=COLORS[model],
                    markersize=MARKER_SIZE, linewidth=INTERVAL_LINE_WIDTH,
                    capsize=CAP_SIZE, capthick=CAP_LINE_WIDTH, zorder=3,
                )
                ax.text(
                    row["auc"],
                    position + (0.12 if model == "CG" else -0.12),
                    f"{row['auc']:.3f}",
                    ha="center",
                    va="bottom" if model == "CG" else "top",
                    fontsize=11, color="black",
                )
        ax.set_yticks(
            [2, 1, 0], [title for _, title, _, _ in TASKS], fontsize=12
        )
        ax.set_ylim(-0.55, 2.55)
        ax.set_xlim(0.5, 1.0)
        ax.set_xticks(np.arange(0.5, 1.01, 0.1))
        ax.set_xlabel("AUC", fontsize=13, labelpad=10)
        ax.set_title(
            COHORT_TITLES[cohort], fontsize=17, weight="bold", pad=20
        )
        ax.tick_params(axis="y", length=0, pad=9)
        ax.grid(axis="x", color="#E6EAF0", linewidth=0.7, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles = [
        Line2D(
            [0], [0], color=COLORS["CG"], marker="o",
            linewidth=INTERVAL_LINE_WIDTH, markersize=7,
            label="Cingulate cortex",
        ),
        Line2D(
            [0], [0], color=COLORS["H"], marker="s",
            linewidth=INTERVAL_LINE_WIDTH, markersize=7,
            label="Hippocampus",
        ),
    ]
    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.54, 0.98),
        ncol=2, frameon=False, fontsize=12, columnspacing=2.5,
    )
    require(
        not any(re.search(r"[\u4e00-\u9fff]", item.get_text())
                for item in fig.findobj(Text)),
        "Non-English text remains in the figure.",
    )
    return fig


def main():
    args = parse_args()
    result_root = args.project_root / "result"
    results = {
        "Internal": load_internal(result_root),
        "MCAD": load_mcad(result_root, args.bootstrap, args.seed),
    }
    fig = draw_figure(results)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    destination = args.output_dir / OUTPUT_NAME
    fig.savefig(
        destination, format="png", dpi=args.dpi,
        bbox_inches="tight", pad_inches=0.2, facecolor="white",
    )
    plt.close(fig)
    print(f"Saved: {destination}")
    for cohort, records in results.items():
        print(f"\n{cohort}")
        for row in records:
            print(
                f"{row['task']} | {row['model']} | n={row['n']} | "
                f"AUC={row['auc']:.6f} | "
                f"95% CI [{row['low']:.6f}, {row['high']:.6f}]"
            )


if __name__ == "__main__":
    main()
