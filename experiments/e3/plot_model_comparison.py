# -*- coding: utf-8 -*-
"""
读取已经保存的模型比较结果，绘制：
1. 单模态与多模态 ROC 对比图
2. AUC及95%置信区间对比图

不重新训练，不重新筛选特征，不修改原始结果。

依赖：
pip install numpy pandas matplotlib scikit-learn
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score


# ==================== 1. 配置 ====================

# 修改为你已经生成模型比较结果的目录
RESULT_DIR = Path(
    r"example/project\result\10.18\result_4"
)

SAVE_DIR = RESULT_DIR / "Paper_model_comparison"

TASK_NAMES = [
    "AD vs NC",
    "MCI vs NC",
    "AD vs MCI",
]

MODEL_KEYS = [
    "clinical",
    "rad",
    "intra",
    "inter",
    "imaging",
    "combined",
]

MODEL_LABELS = {
    "clinical": "Age + sex",
    "rad": "Radiomics",
    "intra": "Intra-CG",
    "inter": "Inter-CG",
    "imaging": "Three-source stacking",
    "combined": "Stacking + age/sex",
}

# 使用你指定的配色，所有图保持一致
MODEL_COLORS = {
    "clinical": "#440154",
    "rad": "#414487",
    "intra": "#2A788E",
    "inter": "#22A884",
    "imaging": "#7AD151",
    "combined": "#FDE725",
}

SHOW_FIGURES = True
SAVE_DPI = 600

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "font.size": 11,
    "axes.titlesize": 16,
    "axes.labelsize": 14,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


# ==================== 2. 读取与检查结果 ====================

def load_results():
    packs = []

    for task in TASK_NAMES:
        folder = (
            RESULT_DIR
            / task.replace(" ", "_")
            / "model_comparison"
        )

        probability_file = folder / "test_model_probabilities.csv"
        metric_file = folder / "test_model_metrics_with_CI.csv"

        for file in [probability_file, metric_file]:
            if not file.is_file():
                raise FileNotFoundError(
                    f"缺少文件：\n{file}\n\n"
                    "请确认RESULT_DIR正确，且原程序已经完成模型比较。"
                )

        prediction = pd.read_csv(
            probability_file,
            dtype={"subject_id": str},
        )
        metrics = pd.read_csv(metric_file)

        required_prediction = ["subject_id", "y_true"] + MODEL_KEYS
        missing = [
            col for col in required_prediction
            if col not in prediction.columns
        ]
        if missing:
            raise ValueError(f"{task}：预测表缺少列 {missing}")

        required_metrics = ["model", "AUC", "CI_low", "CI_high"]
        missing = [
            col for col in required_metrics
            if col not in metrics.columns
        ]
        if missing:
            raise ValueError(f"{task}：指标表缺少列 {missing}")

        if prediction["subject_id"].isna().any():
            raise ValueError(f"{task}：存在缺失的患者ID。")

        if prediction["subject_id"].duplicated().any():
            raise ValueError(f"{task}：存在重复患者ID。")

        if metrics["model"].duplicated().any():
            raise ValueError(f"{task}：指标表存在重复模型。")

        metrics = metrics.set_index("model")

        missing_models = [
            key for key in MODEL_KEYS if key not in metrics.index
        ]
        if missing_models:
            raise ValueError(f"{task}：缺少模型指标 {missing_models}")

        y = pd.to_numeric(
            prediction["y_true"], errors="raise"
        ).to_numpy(dtype=float)

        if not np.isfinite(y).all() or set(np.unique(y)) != {0, 1}:
            raise ValueError(f"{task}：y_true必须同时包含0和1。")

        prediction["y_true"] = y.astype(int)

        for key in MODEL_KEYS:
            p = pd.to_numeric(
                prediction[key], errors="raise"
            ).to_numpy(dtype=float)

            if (
                not np.isfinite(p).all()
                or np.any((p < 0) | (p > 1))
            ):
                raise ValueError(f"{task}/{key}：存在无效概率。")

            prediction[key] = p

            values = pd.to_numeric(
                metrics.loc[key, ["AUC", "CI_low", "CI_high"]],
                errors="raise",
            ).to_numpy(dtype=float)

            if not np.isfinite(values).all():
                raise ValueError(f"{task}/{key}：AUC或置信区间缺失。")

            auc_value, ci_low, ci_high = values

            if not (
                0 <= auc_value <= 1
                and 0 <= ci_low <= ci_high <= 1
            ):
                raise ValueError(f"{task}/{key}：指标范围异常。")

            # 防止混用不同运行产生的概率和指标文件
            calculated_auc = roc_auc_score(y, p)

            if not np.isclose(
                calculated_auc, auc_value,
                atol=1e-6, rtol=0,
            ):
                raise ValueError(
                    f"{task}/{key}：概率计算的AUC与指标表不一致。\n"
                    "请使用同一次运行生成的结果。"
                )

            metrics.loc[
                key, ["AUC", "CI_low", "CI_high"]
            ] = values

        packs.append((task, prediction, metrics))

        print(f"已读取：{task}，测试患者数 = {len(prediction)}")

    return packs


# ==================== 3. 公共样式及保存 ====================

def style_axis(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out")
    ax.set_axisbelow(True)


def save_figure(fig, name):
    SAVE_DIR.mkdir(parents=True, exist_ok=True)

    for extension in ["png", "pdf"]:
        path = SAVE_DIR / f"{name}.{extension}"
        fig.savefig(
            path,
            dpi=SAVE_DPI,
            bbox_inches="tight",
            facecolor="white",
        )
        print("已保存：", path)


# ==================== 4. ROC对比图 ====================

def plot_roc_comparison(packs):
    fig, axes = plt.subplots(
        1, len(packs),
        figsize=(19, 6.2),
        squeeze=False,
    )

    for index, (task, prediction, metrics) in enumerate(packs):
        ax = axes[0, index]
        y = prediction["y_true"].to_numpy()

        for key in MODEL_KEYS:
            fpr, tpr, _ = roc_curve(
                y, prediction[key].to_numpy()
            )
            auc_value = float(metrics.loc[key, "AUC"])

            ax.plot(
                fpr,
                tpr,
                color=MODEL_COLORS[key],
                linewidth=2.8 if key == "combined" else 2,
                linestyle="--" if key == "combined" else "-",
                label=(
                    f"{MODEL_LABELS[key]} "
                    f"(AUC = {auc_value:.3f})"
                ),
            )

        ax.plot(
            [0, 1], [0, 1],
            color="gray",
            linestyle="--",
            linewidth=1,
            zorder=0,
        )

        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.set_xticks(np.linspace(0, 1, 6))
        ax.set_yticks(np.linspace(0, 1, 6))

        ax.set_xlabel("False positive rate")
        ax.set_ylabel("True positive rate")
        ax.set_title(
            f"{task} (N = {len(prediction)})",
            pad=12,
            fontweight="bold",
        )

        ax.text(
            -0.13, 1.06,
            chr(65 + index),
            transform=ax.transAxes,
            fontsize=20,
            fontweight="bold",
        )

        ax.legend(
            loc="lower right",
            fontsize=9,
            frameon=False,
            handlelength=2.5,
        )

        ax.grid(alpha=0.15)
        ax.set_aspect("equal", adjustable="box")
        style_axis(ax)

    fig.tight_layout(w_pad=2.5)
    save_figure(fig, "Figure_1_single_multimodal_ROC")
    return fig


# ==================== 5. AUC及置信区间对比图 ====================

def plot_auc_comparison(packs):
    fig, axes = plt.subplots(
        1, len(packs),
        figsize=(19, 6),
        squeeze=False,
    )

    # 三个任务采用相同的横轴范围
    all_low = [
        float(metrics.loc[key, "CI_low"])
        for _, _, metrics in packs
        for key in MODEL_KEYS
    ]
    all_high = [
        float(metrics.loc[key, "CI_high"])
        for _, _, metrics in packs
        for key in MODEL_KEYS
    ]

    x_min = max(0, min(0.5, min(all_low)) - 0.04)
    x_max = min(1, max(0.5, max(all_high)) + 0.04)

    for index, (task, _, metrics) in enumerate(packs):
        ax = axes[0, index]

        for row, key in enumerate(MODEL_KEYS):
            auc_value = float(metrics.loc[key, "AUC"])
            ci_low = float(metrics.loc[key, "CI_low"])
            ci_high = float(metrics.loc[key, "CI_high"])
            color = MODEL_COLORS[key]

            # 水平线及端点表示95%置信区间
            ax.hlines(
                row, ci_low, ci_high,
                color=color,
                linewidth=2.3,
            )
            ax.vlines(
                [ci_low, ci_high],
                row - 0.07, row + 0.07,
                color=color,
                linewidth=1.5,
            )

            # 点表示AUC；最终融合模型使用菱形
            ax.scatter(
                auc_value,
                row,
                color=color,
                s=75 if key == "combined" else 58,
                marker="D" if key == "combined" else "o",
                edgecolor="#333333",
                linewidth=0.5,
                zorder=3,
            )

            ax.annotate(
                f"{auc_value:.3f} [{ci_low:.3f}, {ci_high:.3f}]",
                xy=(auc_value, row),
                xytext=(0, 11),
                textcoords="offset points",
                ha="center",
                fontsize=9,
            )

        ax.axvline(
            0.5,
            color="gray",
            linestyle="--",
            linewidth=1,
        )

        ax.set_yticks(
            range(len(MODEL_KEYS)),
            [MODEL_LABELS[key] for key in MODEL_KEYS],
        )

        ax.set_xlim(x_min, x_max)
        ax.set_ylim(len(MODEL_KEYS) - 0.5, -0.8)

        ax.set_xlabel("AUC (95% confidence interval)")
        ax.set_title(task, pad=14, fontweight="bold")

        ax.text(
            -0.13, 1.06,
            chr(65 + index),
            transform=ax.transAxes,
            fontsize=20,
            fontweight="bold",
        )

        ax.grid(axis="x", alpha=0.15)
        style_axis(ax)

    fig.tight_layout(rect=[0, 0.05, 1, 1], w_pad=2.5)

    fig.text(
        0.5, 0.015,
        "Independent test set; stratified paired patient bootstrap.",
        ha="center",
        fontsize=10,
    )

    save_figure(fig, "Figure_2_single_multimodal_AUC_CI")
    return fig


# ==================== 6. 运行 ====================

def main():
    packs = load_results()

    figures = [
        plot_roc_comparison(packs),
        plot_auc_comparison(packs),
    ]

    if SHOW_FIGURES:
        plt.show()

    for fig in figures:
        plt.close(fig)


if __name__ == "__main__":
    main()