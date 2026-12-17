import re

def require(ok,msg):
    if not ok:
        raise ValueError(msg)

from config import FIG, DPI
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.text import Text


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



def run(results):
    fig=draw_figure(results)
    FIG.mkdir(parents=True,exist_ok=True)
    fig.savefig(FIG/OUTPUT_NAME,dpi=DPI,bbox_inches="tight",pad_inches=.2,facecolor="white")
    plt.close(fig)
