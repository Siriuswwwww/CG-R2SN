
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from matplotlib.colors import Normalize
from matplotlib.ticker import FormatStrFormatter
from nilearn.plotting import plot_surf_stat_map

run = Path(r"example/project\result\e6\梯度\result_2\run_20261110_102329_416320")
surfaces = Path(r"example/local\iwen codex\codex_gradient")
out = Path(r"example/project\result\e6\梯度\result_2\run_20261110_102329_416320\group_G1_G5_medial.png")

# 读取组参考梯度，以及 CIFTI 中每一列对应的皮层顶点 ID
image = nib.load(run / "04_group_G1_G5.dscalar.nii")
values = image.get_fdata(dtype=np.float32)
names = image.header.get_axis(0).name
brain = image.header.get_axis(1)
models = {
    name: (columns, model)
    for name, columns, model in brain.iter_structures()
}

fig = plt.figure(figsize=(9.2, 11.6), facecolor="white")
grid = fig.add_gridspec(
    len(names), 4,
    width_ratios=[0.16, 1, 1, 0.22],
    left=0.045, right=0.94, top=0.89, bottom=0.055,
    hspace=0.05, wspace=0.04,
)

for row, name in enumerate(names):
    scores = values[row]
    finite = scores[np.isfinite(scores)]
    limit = float(np.max(np.abs(finite))) if finite.size else 1.0
    limit = limit or 1.0

    label = fig.add_subplot(grid[row, 0])
    label.set_axis_off()
    label.text(
        0.5, 0.5, name, ha="center", va="center",
        fontsize=16, fontweight="bold", color="#1b2a41",
    )

    for col, (side, hemi) in enumerate((("L", "left"), ("R", "right")), 1):
        structure = f"CIFTI_STRUCTURE_CORTEX_{hemi.upper()}"
        columns, model = models[structure]
        surf = surfaces / f"tpl-fsLR_den-32k_hemi-{side}_midthickness.surf.gii"

        # 按顶点 ID 把扣带回梯度分数填回对应半球的 fsLR 表面
        surface_values = np.full(brain.nvertices[structure], np.nan)
        surface_values[model.vertex] = scores[columns]

        ax = fig.add_subplot(grid[row, col], projection="3d")
        plot_surf_stat_map(
            str(surf), surface_values,
            hemi=hemi, view="medial",
            cmap="RdBu_r", vmin=-limit, vmax=limit,
            threshold=None, colorbar=False, axes=ax, figure=fig,
        )

        if row == 0:
            pos = grid[row, col].get_position(fig)
            fig.text(
                (pos.x0 + pos.x1) / 2, 0.91,
                f"{hemi.capitalize()} hemisphere",
                ha="center", fontsize=12, color="#334155",
            )

    # 同一梯度的左右半球共用一个色标
    holder = fig.add_subplot(grid[row, 3])
    holder.set_axis_off()
    bar_ax = holder.inset_axes([0.10, 0.22, 0.20, 0.56])
    scale = plt.cm.ScalarMappable(norm=Normalize(-limit, limit), cmap="RdBu_r")
    bar = fig.colorbar(
        scale, cax=bar_ax, ticks=[-limit, 0, limit],
        format=FormatStrFormatter("%.3g"),
    )
    bar.ax.tick_params(labelsize=8, length=2)
    bar.outline.set_linewidth(0.35)

fig.text(
    0.5, 0.975, "MCAD group cingulate gradients", ha="center",
    fontsize=19, fontweight="bold", color="#14213d",
)
fig.text(
    0.5, 0.949, "Cingulate-to-rest-of-cortex functional connectivity",
    ha="center", fontsize=11, color="#475569",
)
fig.text(
    0.5, 0.027, "Each row has its own color scale, shared by the two hemispheres.",
    ha="center", fontsize=9, color="#475569",
)

fig.savefig(out, dpi=200, facecolor="white")
print(f"图片已保存：{out}")
plt.show()
