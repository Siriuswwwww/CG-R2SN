exec(r'''
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde

RUN = Path(
    r"example/project\result\e6\梯度\result_5"
    r"\mapalign_group_G1_G3_20261111_114633_230634"
    r"\figures\li_style_network_ridgelines"
)
BNA_TABLE = Path(r"example/data\fMRI\brant_roi_info.csv")
OUT = RUN / "named_rois"
SHOW = False

NETWORKS = ["DMN", "VN", "LN", "FPN", "VAN", "DAN", "SMN"]
COLORS = ["#bf3859", "#7f3e97", "#a99b42", "#dc8b29",
          "#a44acc", "#39815b", "#3979af"]


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


# 从 BNA 对照表生成名称，例如 A24cd_l → L_A24cd。
roi_names = {}
for row in read_csv(BNA_TABLE):
    label_id = int(row["index"])
    if 175 <= label_id <= 188:
        area, side = row["label"].strip().rsplit("_", 1)
        if side.lower() not in {"l", "r"}:
            raise ValueError(f"BNA {label_id} 的半球后缀不正确：{side}")
        roi_names[label_id] = f"{side.upper()}_{area}"

if set(roi_names) != set(range(175, 189)):
    raise ValueError("BNA 对照表缺少 175–188 中的编号。")

rows = read_csv(RUN / "01_vertex_network_assignment.csv")
roi = np.array([int(row["BNA_label"]) for row in rows])
network = np.array([row["assigned_network"] for row in rows])
scores = np.array([[float(row[g]) for g in ("G1", "G2", "G3")] for row in rows])

if set(roi) != set(roi_names) or not np.isfinite(scores).all():
    raise ValueError("已保存的亚区编号或梯度分数异常。")

palette = plt.get_cmap("tab20").colors
network_groups = [(name, network == name, color)
                  for name, color in zip(NETWORKS, COLORS)]
roi_groups = [(roi_names[label_id], roi == label_id, palette[i])
              for i, label_id in enumerate(sorted(roi_names))]


def draw_ridges(ax, values, groups, grid, title):
    positions, labels = [], []
    for i, (name, mask, color) in enumerate(groups):
        baseline = len(groups) - 1 - i
        sample = values[mask]
        positions.append(baseline)
        labels.append(f"{name} ")
        ax.hlines(baseline, grid[0], grid[-1], color="0.65", lw=0.6)

        if len(sample) >= 3 and np.ptp(sample) > 1e-12:
            density = gaussian_kde(sample)(grid)
            curve = baseline + 0.8 * density / density.max()
            ax.fill_between(grid, baseline, curve, color=color, alpha=0.85)
            ax.plot(grid, curve, color="0.25", lw=0.55)
        elif len(sample):
            ax.plot(sample, np.full(len(sample), baseline), "|", color=color)
        else:
            ax.text(grid[0], baseline + 0.12, "No assigned vertices",
                    fontsize=8, color="0.45")

        if len(sample):
            ax.vlines(sample.mean(), baseline, baseline + 0.8,
                      color="0.2", linestyle="--", linewidth=0.9)

    ax.set_yticks(positions, labels)
    ax.set(xlim=(grid[0], grid[-1]), ylim=(-0.3, len(groups)), title=title)
    ax.tick_params(axis="y", length=0)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)


OUT.mkdir(parents=True, exist_ok=True)
for g, name in enumerate(("G1", "G2", "G3")):
    values = scores[:, g]
    padding = max(0.12 * float(np.ptp(values)), 1e-6)
    grid = np.linspace(values.min() - padding, values.max() + padding, 500)

    fig, axes = plt.subplots(
        1, 2, figsize=(12, 7.5), sharex=True, layout="constrained"
    )
    draw_ridges(axes[0], values, network_groups, grid,
                "Maximum-correlation networks")
    draw_ridges(axes[1], values, roi_groups, grid, "Brainnetome subregions")

    for ax in axes:
        ax.set_xlabel(f"Group {name} score")
    fig.suptitle(f"Cingulate {name} | dashed markers show group means")

    path = OUT / f"{name}_ridgelines_named_rois.png"
    fig.savefig(path, dpi=250, bbox_inches="tight", facecolor="white")
    print(f"已保存：{path}")
    if not SHOW:
        plt.close(fig)

if SHOW:
    plt.show()
''')