#
# from pathlib import Path
#
# import matplotlib.pyplot as plt
# import numpy as np
# from matplotlib.colors import Normalize, TwoSlopeNorm
#
# # 读取已经计算好的 809 人组结果。
# RUN = Path(
#     r"example/project\result\e6\梯度\result_5"
#     r"\mapalign_group_G1_G3_20261111_114633_230634"
# )
# OUT = RUN / "figures" / "matrix_recolor"
#
# # 改这两行换配色。
# PEARSON_CMAP = "viridis"  # 负值蓝色、0 白色、正值红色
# AFFINITY_CMAP = "viridis" # 低值深紫、高值亮黄，也可改成 "viridis"
#
# # 这里改的是显示范围。超出范围的值用端点颜色显示。
# PEARSON_LIMIT = 0.166
# AFFINITY_MIN, AFFINITY_MAX = 0.500, 0.859
#
# SHOW = True  # False 时仅保存 PNG。
#
#
# def block_means(matrix, max_rows, max_cols):
#     """按连续行列分块取平均，供热图显示。"""
#     n_rows, n_cols = matrix.shape
#     row_edges = np.linspace(0, n_rows, min(n_rows, max_rows) + 1, dtype=int)
#     col_edges = np.linspace(0, n_cols, min(n_cols, max_cols) + 1, dtype=int)
#     result = np.empty((len(row_edges) - 1, len(col_edges) - 1))
#
#     for i, (start, stop) in enumerate(zip(row_edges[:-1], row_edges[1:])):
#         column_sums = matrix[start:stop].sum(axis=0, dtype=np.float64)
#         block_sums = np.add.reduceat(column_sums, col_edges[:-1])
#         result[i] = block_sums / ((stop - start) * np.diff(col_edges))
#
#     return result
#
#
# def draw_matrix(matrix, filename, title, xlabel, bar_label,
#                 cmap, norm, max_cols, figsize, aspect):
#     display = block_means(matrix, max_rows=600, max_cols=max_cols)
#     n_rows, n_cols = matrix.shape
#
#     fig, ax = plt.subplots(figsize=figsize, layout="constrained")
#     image = ax.imshow(
#         display,
#         cmap=cmap,
#         norm=norm,
#         origin="upper",
#         interpolation="nearest",
#         extent=(0, n_cols, n_rows, 0),
#         aspect=aspect,
#     )
#     ax.set_title(
#         f"{title} ({n_rows:,} × {n_cols:,})\n"
#         f"Block means | color limits: {norm.vmin:.3f} to {norm.vmax:.3f}"
#     )
#     ax.set_xlabel(xlabel)
#     ax.set_ylabel("Cingulate vertex index")
#
#     below = display.min() < norm.vmin
#     above = display.max() > norm.vmax
#     extend = {(False, False): "neither", (True, False): "min",
#               (False, True): "max", (True, True): "both"}[below, above]
#     fig.colorbar(image, ax=ax, label=bar_label, extend=extend)
#
#     path = OUT / filename
#     fig.savefig(path, dpi=240, bbox_inches="tight", facecolor="white")
#     print(f"已保存：{path}")
#     if not SHOW:
#         plt.close(fig)
#
#
# pearson = np.load(RUN / "03_group_pearson.npy", mmap_mode="r")
# affinity = np.load(RUN / "03_group_affinity.npy", mmap_mode="r")
# OUT.mkdir(parents=True, exist_ok=True)
#
# draw_matrix(
#     pearson, "01_group_pearson_recolored.png",
#     "Group Pearson connectivity", "Outside-cortex vertex index",
#     "Block-mean Pearson r", PEARSON_CMAP,
#     TwoSlopeNorm(vmin=-PEARSON_LIMIT, vcenter=0, vmax=PEARSON_LIMIT),
#     max_cols=850, figsize=(11, 6), aspect="auto",
# )
#
# draw_matrix(
#     affinity, "02_group_affinity_recolored.png",
#     "Group normalized-angle affinity", "Cingulate vertex index",
#     "Block-mean affinity", AFFINITY_CMAP,
#     Normalize(vmin=AFFINITY_MIN, vmax=AFFINITY_MAX),
#     max_cols=600, figsize=(8, 7), aspect="equal",
# )
#
# if SHOW:
#     plt.show()



import csv
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from nibabel.cifti2 import BrainModelAxis, SeriesAxis
from numba.core.cgutils import true_bit
from scipy.stats import gaussian_kde


RUN = Path(
    r"example/project\result\e6\梯度\result_5"
    r"\mapalign_group_G1_G3_20261111_114633_230634"
)
CLEAN = Path(r"example/data\fMRI\MCAD\MCAD_clean")

CACHE = RUN / "figures" / "network_winner_take_all" / "01_vertex_network_assignment.csv"
OUT = RUN / "figures" / "li_style_network_ridgelines"
SHOW = True

NETWORKS = ["DMN", "VN", "LN", "FPN", "VAN", "DAN", "SMN"]
COLORS = ["#bf3859", "#7f3e97", "#a99b42", "#dc8b29",
          "#a44acc", "#39815b", "#3979af"]
GRADIENTS = ["G1", "G2", "G3"]
HEMISPHERES = {
    "CIFTI_STRUCTURE_CORTEX_LEFT": "L",
    "CIFTI_STRUCTURE_CORTEX_RIGHT": "R",
}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def vertex_key(row):
    return row["hemisphere"], int(row["vertex_id"])


def checked_vertex_keys(rows):
    if [int(row["matrix_index"]) for row in rows] != list(range(len(rows))):
        raise ValueError("顶点表的矩阵顺序不正确。")
    keys = [vertex_key(row) for row in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("顶点表包含重复顶点。")
    return keys


# 1. 读取已经算好的组梯度。
source_rows = read_csv(RUN / "01_cingulate_vertices.csv")
source_keys = checked_vertex_keys(source_rows)
roi_labels = np.array([int(row["BNA_label"]) for row in source_rows])

image = nib.load(RUN / "04_group_G1_G3.dscalar.nii")
brain = image.header.get_axis(1)
scores = np.asarray(image.dataobj, dtype=np.float64).T
cifti_keys = [
    (HEMISPHERES[str(structure)], int(vertex))
    for structure, vertex in zip(brain.name, brain.vertex)
]

if cifti_keys != source_keys:
    raise ValueError("组梯度和扣带回顶点表的顺序不一致。")
if scores.shape != (len(source_keys), 3) or not np.isfinite(scores).all():
    raise ValueError("组梯度应为有效的 顶点数 × 3 矩阵。")

OUT.mkdir(parents=True, exist_ok=True)
assignment_path = OUT / "01_vertex_network_assignment.csv"
correlation_columns = [f"r_to_mean_{name}_BOLD" for name in NETWORKS]


def load_saved_correlations(path):
    rows = read_csv(path)
    keyed = {vertex_key(row): row for row in rows}
    if len(rows) != len(keyed) or set(keyed) != set(source_keys):
        raise ValueError(f"已保存的网络归属表与本次组梯度的顶点不一致：{path}")
    values = np.array([
        [float(keyed[key][column]) for column in correlation_columns]
        for key in source_keys
    ])
    if not np.isfinite(values).all() or np.any(np.abs(values) > 1):
        raise ValueError(f"已保存的网络相关值异常：{path}")
    return values


def standardize(values):
    if not np.isfinite(values).all():
        raise ValueError("BOLD 时序含 NaN 或 Inf。")
    varying = np.ptp(values, axis=0) > 0
    values -= values.mean(axis=0, dtype=np.float64).astype(np.float32)
    energy = np.einsum("ij,ij->j", values, values, dtype=np.float64)
    std = np.sqrt(energy / len(values))
    varying &= std > 0
    np.divide(values, std, out=values, where=varying)
    values[:, ~varying] = 0
    return values


def columns_by_vertex(axis):
    if not isinstance(axis, BrainModelAxis):
        raise ValueError("BOLD 文件缺少 BrainModelAxis。")
    lookup = {}
    for structure, columns, model in axis.iter_structures():
        hemisphere = HEMISPHERES.get(str(structure))
        if hemisphere is None:
            continue
        if axis.nvertices[structure] != 32492:
            raise ValueError("BOLD 皮层网格与 fsLR 32k 不匹配。")
        for col, vertex in zip(range(*columns.indices(len(axis))), model.vertex):
            lookup[(hemisphere, int(vertex))] = col
    return lookup


def calculate_network_correlations():
    target_rows = read_csv(RUN / "01_outside_cortex_vertices.csv")
    target_keys = checked_vertex_keys(target_rows)
    network_keys = [
        [
            key for key, row in zip(target_keys, target_rows)
            if row["Yeo_network"].strip() == network
        ]
        for network in NETWORKS
    ]
    if any(not keys for keys in network_keys):
        raise ValueError("区外顶点表缺少至少一个 Yeo 网络。")

    included = read_csv(RUN / "02_included_subjects.csv")
    if not included:
        raise ValueError("原纳入被试名单为空。")

    n_vertices, n_networks = len(source_keys), len(NETWORKS)
    cross = np.zeros((n_vertices, n_networks))
    sum_x, sum_y = np.zeros(n_vertices), np.zeros(n_networks)
    ss_x, ss_y = np.zeros(n_vertices), np.zeros(n_networks)
    total_frames = 0

    for index, row in enumerate(included, 1):
        subject = row["subject"]
        frames = int(row["frames"])
        filename = (
            f"{subject}_ses-1_task-rest_run-0_"
            "space-fsLR_den-91k_bold_filter.dtseries.nii"
        )
        bold = nib.load(CLEAN / subject / filename)
        time = bold.header.get_axis(0)
        if (
            not isinstance(time, SeriesAxis)
            or time.unit.upper() != "SECOND"
            or not np.isclose(time.step, 2.0, atol=1e-6, rtol=0)
            or bold.shape[0] != frames
        ):
            raise ValueError(f"{subject} 的 BOLD 时间轴与原组分析不一致。")

        lookup = columns_by_vertex(bold.header.get_axis(1))
        try:
            source_cols = [lookup[key] for key in source_keys]
            target_cols = [[lookup[key] for key in keys] for keys in network_keys]
        except KeyError as error:
            raise ValueError(f"{subject} 缺少固定掩膜顶点：{error}") from error

        data = np.asarray(bold.dataobj, dtype=np.float32)
        x = standardize(np.ascontiguousarray(data[:, source_cols])).astype(np.float64)
        y = np.empty((frames, n_networks), dtype=np.float64)
        for j, cols in enumerate(target_cols):
            # 先对同一网络的标准化 BOLD 按时间点取平均。
            vertex_ts = standardize(np.ascontiguousarray(data[:, cols]))
            y[:, j] = vertex_ts.mean(axis=1, dtype=np.float64)

        # 只累计顶点 × 7 网络的统计量。
        cross += x.T @ y
        sum_x += x.sum(axis=0)
        sum_y += y.sum(axis=0)
        ss_x += np.einsum("ij,ij->j", x, x)
        ss_y += np.einsum("ij,ij->j", y, y)
        total_frames += frames

        if index == 1 or index % 25 == 0 or index == len(included):
            print(f"网络时序进度：{index}/{len(included)} 人", flush=True)

    energy_x = ss_x - sum_x**2 / total_frames
    energy_y = ss_y - sum_y**2 / total_frames
    if np.any(energy_x <= 0) or np.any(energy_y <= 0):
        raise ValueError("组拼接时序中存在恒定列，无法计算 Pearson。")

    numerator = cross - np.outer(sum_x, sum_y) / total_frames
    return np.clip(numerator / np.sqrt(np.outer(energy_x, energy_y)), -1, 1)


# 2. 有最大相关归属表时直接复用。
if assignment_path.is_file():
    print(f"复用网络时序相关：{assignment_path}")
    correlations = load_saved_correlations(assignment_path)
elif CACHE.is_file():
    print(f"复用上一版网络时序相关：{CACHE}")
    correlations = load_saved_correlations(CACHE)
else:
    print("未找到最大相关归属表，开始补算顶点到 7 条网络时序的相关。", flush=True)
    correlations = calculate_network_correlations()

if not np.isfinite(correlations).all():
    raise ValueError("网络时序相关矩阵存在无效值。")

# 有符号最大值。若精确并列，取 NETWORKS 中排在前面的网络。
winner = np.argmax(correlations, axis=1)
counts = np.bincount(winner, minlength=len(NETWORKS))
ranked = np.sort(correlations, axis=1)
margin = ranked[:, -1] - ranked[:, -2]

write_csv(
    assignment_path,
    ["hemisphere", "vertex_id", "BNA_label", "assigned_network",
     "winning_r", "margin_vs_second", *correlation_columns, *GRADIENTS],
    (
        [side, vertex, roi_labels[i], NETWORKS[winner[i]],
         ranked[i, -1], margin[i], *correlations[i], *scores[i]]
        for i, (side, vertex) in enumerate(source_keys)
    ),
)

network_means = np.full((len(NETWORKS), 3), np.nan)
for j in range(len(NETWORKS)):
    if counts[j]:
        network_means[j] = scores[winner == j].mean(axis=0)

write_csv(
    OUT / "02_network_mean_gradients.csv",
    ["assigned_network", "n_vertices", "mean_G1", "mean_G2", "mean_G3"],
    ([name, counts[j], *network_means[j]] for j, name in enumerate(NETWORKS)),
)
print("重新分配后的顶点数：", dict(zip(NETWORKS, counts.tolist())))


# 3. 对已有的梯度分数做分组绘图。
def draw_ridges(ax, values, groups, grid, title):
    positions, labels = [], []
    for i, (name, mask, color) in enumerate(groups):
        baseline = len(groups) - 1 - i
        sample = values[mask]
        positions.append(baseline)
        labels.append(f"{name} (n={len(sample)})")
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


network_groups = [
    (name, winner == j, COLORS[j]) for j, name in enumerate(NETWORKS)
]
palette = plt.get_cmap("tab20").colors
roi_groups = [
    (f"BNA {label}", roi_labels == label, palette[j])
    for j, label in enumerate(sorted(np.unique(roi_labels)))
]

for k, name in enumerate(GRADIENTS):
    values = scores[:, k]
    padding = max(0.12 * float(np.ptp(values)), 1e-6)
    grid = np.linspace(values.min() - padding, values.max() + padding, 500)

    fig, axes = plt.subplots(
        1, 2, figsize=(12, 7.5), sharex=True, layout="constrained"
    )
    draw_ridges(axes[0], values, network_groups, grid, "Maximum-correlation networks")
    draw_ridges(axes[1], values, roi_groups, grid, "Brainnetome subregions")
    for ax in axes:
        ax.set_xlabel(f"Group {name} score")
    fig.suptitle(f"Cingulate {name} | dashed markers show group means")

    path = OUT / f"03_{name}_ridgelines.png"
    fig.savefig(path, dpi=250, bbox_inches="tight", facecolor="white")
    print(f"已保存：{path}")
    if not SHOW:
        plt.close(fig)

print(f"全部输出：{OUT}")
if SHOW:
    plt.show()
