
import csv
from datetime import datetime
from pathlib import Path

import nibabel as nib
import numpy as np
from brainspace.gradient import GradientMaps

run = Path(r"example/project\result\e6\梯度\result_2\run_20261110_102329_416320")
out = run / f"brainspace_compare_{datetime.now():%Y%m%d_%H%M%S}"
out.mkdir(exist_ok=False)

N_GRADIENTS = 5
SPARSITY = 0.90
ALPHA = 0.5
KERNELS = ("normalized_angle", "cosine")

# 读取已有组 Pearson。行是扣带回顶点，列是区外皮层顶点。
pearson = np.load(run / "03_group_pearson.npy", mmap_mode="r")
old_image = nib.load(run / "04_group_G1_G5.dscalar.nii")
old_gradients = old_image.get_fdata().T

if pearson.shape[0] != old_gradients.shape[0]:
    raise ValueError("Pearson 矩阵与原组梯度的顶点数不一致。")

# Pearson r 转 Fisher z。分块处理以减少临时内存占用。
fisher_z = np.empty(pearson.shape, dtype=np.float32)
for start in range(0, pearson.shape[0], 64):
    rows = slice(start, start + 64)
    block = pearson[rows]
    if not np.isfinite(block).all():
        raise ValueError("组 Pearson 矩阵含缺失值，请先检查连接覆盖。")
    np.clip(block, -1 + 1e-7, 1 - 1e-7, out=fisher_z[rows])
    np.arctanh(fisher_z[rows], out=fisher_z[rows])

def compare_g1(first, second):
    r = float(np.corrcoef(first, second)[0, 1])
    # 仅为比较高分顶点统一方向。保存的原始梯度仍采用各自输出的符号。
    oriented = second if r >= 0 else -second
    k = max(1, int(len(first) * 0.10))
    first_top = np.argsort(first)[-k:]
    second_top = np.argsort(oriented)[-k:]
    overlap = np.intersect1d(first_top, second_top).size
    return r, abs(r), overlap, k

results = {}

for kernel in KERNELS:
    print(f"BrainSpace 正在计算：{kernel}", flush=True)

    model = GradientMaps(
        n_components=N_GRADIENTS,
        approach="dm",
        kernel=kernel,
        random_state=0,
    )
    model.fit(fisher_z, sparsity=SPARSITY, alpha=ALPHA)

    gradients = model.gradients_
    results[kernel] = gradients

    # 沿用原组梯度的 CIFTI 轴，保证新结果写回同一套扣带回顶点。
    image = nib.Cifti2Image(
        gradients.T.astype(np.float32),
        header=old_image.header,
        nifti_header=old_image.nifti_header.copy(),
    )
    nib.save(image, out / f"group_{kernel}_G1_G5.dscalar.nii")
    np.save(out / f"{kernel}_eigenvalues.npy", model.lambdas_)

comparisons = [
    ("原组梯度_vs_BrainSpace归一化角度",
     old_gradients[:, 0], results["normalized_angle"][:, 0]),
    ("BrainSpace归一化角度_vs_纯余弦",
     results["normalized_angle"][:, 0], results["cosine"][:, 0]),
]

with (out / "G1_comparison.csv").open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "comparison", "signed_pearson_r", "absolute_pearson_r",
        "top_10pct_shared_vertices_after_sign_alignment", "top_10pct_vertex_count"
    ])
    for name, first, second in comparisons:
        r, abs_r, overlap, k = compare_g1(first, second)
        writer.writerow([name, r, abs_r, overlap, k])
        print(f"{name} | r={r:.5f} | 统一方向后高分顶点重合 {overlap}/{k}")

print(f"结果目录：{out}")


import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from brainspace.gradient.kernels import compute_affinity
from nilearn.plotting import plot_surf_stat_map

# 沿用上一段代码里的 run、out、fisher_z、SPARSITY、KERNELS 和 results。
surface_dir = Path(r"example/local\iwen codex\codex_gradient")

with (run / "01_cingulate_vertices.csv").open(
    encoding="utf-8-sig", newline=""
) as f:
    vertices = sorted(csv.DictReader(f), key=lambda row: int(row["matrix_index"]))

labels = np.array([int(row["BNA_label"]) for row in vertices])
if len(labels) != fisher_z.shape[0]:
    raise ValueError("扣带回顶点清单和组连接矩阵的行数不一致。")

brain = old_image.header.get_axis(1)
gradient_names = list(old_image.header.get_axis(0).name)
models = {
    structure: (columns, model)
    for structure, columns, model in brain.iter_structures()
}

roi_ids, roi_counts = np.unique(labels, return_counts=True)
roi_order = np.argsort(labels, kind="stable")
roi_edges = np.r_[0, np.cumsum(roi_counts)]
roi_centers = (roi_edges[:-1] + roi_edges[1:] - 1) / 2

# 1. 生成连接谱相似度矩阵，并按 BNA 亚区排列后绘制热图。
fig_aff, aff_axes = plt.subplots(
    1, len(KERNELS), figsize=(12, 5.6), layout="constrained"
)

for ax, kernel in zip(aff_axes, KERNELS):
    print(f"BrainSpace 正在生成相似度矩阵：{kernel}", flush=True)

    affinity = compute_affinity(
        fisher_z,
        kernel=kernel,
        sparsity=SPARSITY,
    ).astype(np.float32)

    # .npy 保留原顶点顺序，与 01_cingulate_vertices.csv 的 matrix_index 一致。
    np.save(out / f"affinity_{kernel}.npy", affinity)

    # 只在热图里按 BNA 亚区重新排列行列。
    heatmap = ax.imshow(
        affinity[np.ix_(roi_order, roi_order)],
        cmap="viridis", vmin=0, vmax=1,
        interpolation="nearest",
    )
    ax.set_title(kernel)
    ax.set_xticks(roi_centers, roi_ids, rotation=90, fontsize=7)
    ax.set_yticks(roi_centers, roi_ids, fontsize=7)
    ax.set_xlabel("Brainnetome label")
    ax.set_ylabel("Brainnetome label")
    for edge in roi_edges[1:-1]:
        ax.axhline(edge - 0.5, color="white", linewidth=0.25, alpha=0.7)
        ax.axvline(edge - 0.5, color="white", linewidth=0.25, alpha=0.7)

    del affinity

fig_aff.colorbar(heatmap, ax=aff_axes, shrink=0.8, label="Affinity")
fig_aff.suptitle("Cingulate connectivity-profile affinity")
fig_aff.savefig(out / "affinity_kernel_comparison.png", dpi=200)

# 2. 将 G1–G5 写回左右半球表面。每行左右半球共用一个色标。
for kernel in KERNELS:
    gradients = results[kernel]
    fig = plt.figure(figsize=(9, 11), layout="constrained")
    grid = fig.add_gridspec(len(gradient_names), 3, width_ratios=[1, 1, 0.045])

    for row, gradient_name in enumerate(gradient_names):
        scores = gradients[:, row]
        limit = float(np.nanmax(np.abs(scores))) or 1.0

        for col, (side, hemi) in enumerate((("L", "left"), ("R", "right"))):
            structure = f"CIFTI_STRUCTURE_CORTEX_{hemi.upper()}"
            columns, model = models[structure]
            surf = surface_dir / f"tpl-fsLR_den-32k_hemi-{side}_midthickness.surf.gii"

            surface_values = np.full(brain.nvertices[structure], np.nan)
            surface_values[model.vertex] = scores[columns]

            ax = fig.add_subplot(grid[row, col], projection="3d")
            plot_surf_stat_map(
                str(surf), surface_values,
                hemi=hemi, view="medial",
                cmap="RdBu_r", vmin=-limit, vmax=limit,
                threshold=None, colorbar=False,
                axes=ax, figure=fig,
                title=f"{gradient_name} | {hemi} medial",
            )

        bar_ax = fig.add_subplot(grid[row, 2])
        scale = plt.cm.ScalarMappable(norm=Normalize(-limit, limit), cmap="RdBu_r")
        bar = fig.colorbar(scale, cax=bar_ax, ticks=[-limit, 0, limit], format="%.3g")
        bar.ax.tick_params(labelsize=8)

    fig.suptitle(f"MCAD group cingulate gradients | {kernel}")
    fig.savefig(out / f"group_{kernel}_G1_G5_medial.png", dpi=200)

# 3. 按 Brainnetome 亚区取平均，绘制 14 亚区 × 5 梯度热图。
# 为了共用色标，每条梯度先在全部扣带回顶点上做 z-score，仅用于此图。
roi_maps = {}
for kernel in KERNELS:
    g = results[kernel]
    g_z = (g - g.mean(axis=0)) / g.std(axis=0)
    roi_maps[kernel] = np.stack([
        g_z[labels == roi].mean(axis=0) for roi in roi_ids
    ])

limit = max(float(np.abs(matrix).max()) for matrix in roi_maps.values()) or 1.0
fig_roi, roi_axes = plt.subplots(
    1, len(KERNELS), figsize=(8, 6), layout="constrained"
)

for ax, kernel in zip(roi_axes, KERNELS):
    panel = ax.imshow(
        roi_maps[kernel], cmap="RdBu_r",
        vmin=-limit, vmax=limit, aspect="auto",
    )
    ax.set_title(kernel)
    ax.set_xticks(range(len(gradient_names)), gradient_names)
    ax.set_yticks(range(len(roi_ids)), roi_ids)
    ax.set_ylabel("Brainnetome label")

fig_roi.colorbar(panel, ax=roi_axes, shrink=0.8, label="Mean standardized gradient")
fig_roi.suptitle("Group gradients across 14 cingulate subregions")
fig_roi.savefig(out / "group_Brainnetome14_G1_G5_heatmap.png", dpi=200)

print(f"矩阵和图片已保存到：{out}")
plt.show()