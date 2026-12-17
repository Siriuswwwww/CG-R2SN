# exec(r'''
# import csv
# from pathlib import Path
#
# import matplotlib.pyplot as plt
# import nibabel as nib
# import numpy as np
# from matplotlib.patches import Patch
# from mpl_toolkits.mplot3d.art3d import Poly3DCollection
# from nibabel.cifti2 import BrainModelAxis
#
#
# ATLAS = Path(r"example/local\iwen codex\codex_gradient")
# BNA_TABLE = Path(r"example/data\fMRI\brant_roi_info.csv")
# BOLD = Path(
#     r"example/data\fMRI\MCAD\MCAD_clean\sub-EXAMPLEA"
#     r"\sub-EXAMPLEA_ses-1_task-rest_run-0_space-fsLR_den-91k_bold_filter.dtseries.nii"
# )
# RUN = Path(
#     r"example/project\result\e6\梯度\result_5"
#     r"\mapalign_group_G1_G3_20261111_114633_230634"
# )
# OUT = RUN / "figures" / "alignment_check"
# SHOW = True
#
# N_MESH = 32492
# ROI_IDS = range(175, 189)
# STRUCTURES = {
#     "L": "CIFTI_STRUCTURE_CORTEX_LEFT",
#     "R": "CIFTI_STRUCTURE_CORTEX_RIGHT",
# }
#
# # 用你本地 BNA 对照表生成名称，例如 A24cd_l → L_A24cd。
# with BNA_TABLE.open(encoding="utf-8-sig", newline="") as file:
#     names = {}
#     for row in csv.DictReader(file):
#         label_id = int(row["index"])
#         if label_id in ROI_IDS:
#             area, hemi = row["label"].strip().rsplit("_", 1)
#             names[label_id] = f"{hemi.upper()}_{area}"
#
# if set(names) != set(ROI_IDS):
#     raise ValueError("BNA 对照表缺少 175–188 中的编号。")
#
# # 只读取 BOLD 的头信息，取得该文件实际包含的皮层顶点 ID。
# brain = nib.load(BOLD).header.get_axis(1)
# if not isinstance(brain, BrainModelAxis):
#     raise ValueError("BOLD CIFTI 缺少 BrainModelAxis。")
#
# palette = plt.get_cmap("tab20").colors
# # 同一亚区的左右半球使用同一种颜色。
# area_colors = np.asarray(palette)[[0, 2, 4, 6, 8, 10, 12], :3]
# green = np.array([0.16, 0.62, 0.42])
# orange = np.array([0.97, 0.47, 0.12])
#
# hemisphere_data = {}
# matched_keys = []
#
# for side, structure in STRUCTURES.items():
#     if brain.nvertices.get(structure) != N_MESH:
#         raise ValueError(f"{side} 半球的 CIFTI 网格不是 fsLR 32k。")
#
#     # in_cifti[顶点ID] 为 True，表示这个顶点在 CIFTI 里有 BOLD 列。
#     in_cifti = np.zeros(N_MESH, dtype=bool)
#     in_cifti[brain.vertex[brain.name == structure]] = True
#
#     label_image = nib.load(ATLAS / f"Fan_2016.32k.{side}.label.gii")
#     expected_side = "CortexLeft" if side == "L" else "CortexRight"
#     if label_image.meta.get("AnatomicalStructurePrimary") != expected_side:
#         raise ValueError(f"{side} 半球的 Brainnetome 标签文件不匹配。")
#
#     keys = np.asarray(label_image.agg_data(), dtype=int)
#     if keys.shape != (N_MESH,):
#         raise ValueError(f"{side} 半球的 Brainnetome 标签不是 32k 网格。")
#
#     # 沿用正式分析的映射：每侧图谱标签 88–94 → 双侧 BNA 175–188。
#     atlas_mask = np.isin(keys, np.arange(88, 95))
#     matched = atlas_mask & in_cifti
#     missing = atlas_mask & ~in_cifti
#     matched_keys.extend((side, int(v)) for v in np.flatnonzero(matched))
#
#     mesh = nib.load(
#         ATLAS / f"tpl-fsLR_den-32k_hemi-{side}_midthickness.surf.gii"
#     )
#     coords = np.asarray(mesh.agg_data("pointset"), dtype=float)
#     faces = np.asarray(mesh.agg_data("triangle"), dtype=int)
#     if coords.shape != (N_MESH, 3):
#         raise ValueError(f"{side} 半球的显示网格顶点数不正确。")
#
#     hemisphere_data[side] = (keys, atlas_mask, matched, missing, coords, faces)
#     print(
#         f"{side}：图谱扣带回 {atlas_mask.sum()} 个，"
#         f"匹配 {matched.sum()} 个，未收录 {missing.sum()} 个"
#     )
#
# # 与 809 人正式结果的扣带回顶点清单逐行核对。
# with (RUN / "01_cingulate_vertices.csv").open(
#     encoding="utf-8-sig", newline=""
# ) as file:
#     saved_keys = [
#         (row["hemisphere"], int(row["vertex_id"]))
#         for row in csv.DictReader(file)
#     ]
#
# if matched_keys != saved_keys:
#     raise ValueError("本次匹配的半球或顶点顺序与正式结果不一致。")
#
# print(f"与正式分析清单完全一致：{len(matched_keys)} 个扣带回顶点。")
#
#
# def draw_mesh(ax, coords, faces, colors, side):
#     triangles = coords[faces]
#     normals = np.cross(
#         triangles[:, 1] - triangles[:, 0],
#         triangles[:, 2] - triangles[:, 0],
#     )
#     normals /= np.maximum(
#         np.linalg.norm(normals, axis=1, keepdims=True), 1e-12
#     )
#     outward = triangles.mean(axis=1) - coords.mean(axis=0)
#     if np.median(np.einsum("ij,ij->i", normals, outward)) < 0:
#         normals *= -1
#
#     light = np.array([0.75 if side == "L" else -0.75, -0.25, 0.55])
#     light /= np.linalg.norm(light)
#     shade = 0.68 + 0.32 * np.maximum(normals @ light, 0)
#
#     ax.add_collection3d(Poly3DCollection(
#         triangles, facecolors=colors * shade[:, None],
#         linewidths=0, antialiased=False,
#     ))
#     ax.set(
#         xlim=(coords[:, 0].min(), coords[:, 0].max()),
#         ylim=(coords[:, 1].min(), coords[:, 1].max()),
#         zlim=(coords[:, 2].min(), coords[:, 2].max()),
#     )
#     ax.set_box_aspect(np.ptp(coords, axis=0), zoom=1.20)
#     ax.set_proj_type("ortho")
#     ax.view_init(elev=0, azim=0 if side == "L" else 180)
#     ax.set_axis_off()
#
#
# def roi_face_colors(keys, mask, faces):
#     colors = np.full((len(faces), 3), 0.80)
#     for key in range(88, 95):
#         # 一个三角面至少两个顶点属于同一亚区时，用该亚区颜色。
#         in_roi = mask & (keys == key)
#         face_mask = in_roi[faces].sum(axis=1) >= 2
#         colors[face_mask] = area_colors[key - 88]
#     return colors
#
#
# fig = plt.figure(figsize=(13, 8), layout="constrained")
# grid = fig.add_gridspec(3, 3, height_ratios=[1, 1, 0.14])
#
# for row, side in enumerate(("L", "R")):
#     keys, atlas_mask, matched, missing, coords, faces = hemisphere_data[side]
#
#     atlas_colors = roi_face_colors(keys, atlas_mask, faces)
#     matched_colors = roi_face_colors(keys, matched, faces)
#
#     qc_colors = np.full((len(faces), 3), 0.80)
#     qc_colors[matched[faces].sum(axis=1) >= 2] = green
#     # 橙色只用于提醒存在未收录顶点，精确数量以标题为准。
#     qc_colors[missing[faces].any(axis=1)] = orange
#
#     panels = [
#         (atlas_colors, f"{side} | Brainnetome labels (n={atlas_mask.sum()})"),
#         (matched_colors, f"{side} | Matched BOLD vertices (n={matched.sum()})"),
#         (qc_colors, f"{side} | Coverage check (missing={missing.sum()})"),
#     ]
#     for column, (colors, title) in enumerate(panels):
#         ax = fig.add_subplot(grid[row, column], projection="3d")
#         draw_mesh(ax, coords, faces, colors, side)
#         ax.set_title(title, fontsize=11)
#
# legend_ax = fig.add_subplot(grid[2, :])
# legend_ax.axis("off")
# handles = [
#     Patch(
#         facecolor=area_colors[i],
#         label=f"{names[175 + 2*i]} / {names[176 + 2*i]}",
#     )
#     for i in range(7)
# ]
# handles += [
#     Patch(facecolor=green, label="Matched"),
#     Patch(facecolor=orange, label="Not in BOLD CIFTI"),
# ]
# legend_ax.legend(handles=handles, loc="center", ncol=5, frameon=False, fontsize=9)
#
# fig.suptitle("Brainnetome-to-BOLD vertex matching | fsLR 32k | sub-EXAMPLEA")
#
# # OUT.mkdir(parents=True, exist_ok=True)
# # path = OUT / "01_brainnetome_bold_vertex_matching.png"
# # fig.savefig(path, dpi=240, bbox_inches="tight", facecolor="white")
# # print(f"已保存：{path}")
#
# if SHOW:
#     plt.show()
# else:
#     plt.close(fig)
# ''')

exec(r'''
from pathlib import Path
import runpy

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import nibabel as nib
import numpy as np

ATLAS = Path(r"example/local\iwen codex\codex_gradient")
RUN = Path(
    r"example/project\result\e6\梯度\result_5"
    r"\mapalign_group_G1_G3_20261111_114633_230634"
)
OUT = RUN / "figures" / "05_G1_G3_midthickness_same_colors.png"
SHOW = True

# 只加载之前的渲染函数，绘图脚本的 main() 不会执行。
helpers = runpy.run_path(str(ATLAS / "redraw_cingulate_gradients.py"))
render_surface = helpers["render_surface"]

# 与原蓝黄图读取同一个梯度文件。
image = nib.load(RUN / "04_group_G1_G3.dscalar.nii")
brain = image.header.get_axis(1)
scores = np.asarray(image.dataobj).T

if scores.shape != (len(brain), 3) or not np.isfinite(scores).all():
    raise ValueError("组梯度文件的尺寸或数值异常。")

structures = {
    "L": "CIFTI_STRUCTURE_CORTEX_LEFT",
    "R": "CIFTI_STRUCTURE_CORTEX_RIGHT",
}

meshes = {}
for side, structure in structures.items():
    mesh_path = ATLAS / f"tpl-fsLR_den-32k_hemi-{side}_midthickness.surf.gii"
    mesh = nib.load(mesh_path)
    points = np.asarray(mesh.agg_data("pointset"), dtype=float)
    faces = np.asarray(mesh.agg_data("triangle"), dtype=int)
    if points.shape != (32492, 3) or brain.nvertices.get(structure) != 32492:
        raise ValueError(f"{side} 半球的网格与梯度文件不匹配。")
    meshes[side] = (points, faces)

fig = plt.figure(figsize=(10, 8), layout="constrained")
grid = fig.add_gridspec(3, 3, width_ratios=[1, 1, 0.04])

# 保留原图的配色和每条梯度各自的对称色条。
cmap = plt.get_cmap("cividis")

for g, name in enumerate(("G1", "G2", "G3")):
    limit = float(np.max(np.abs(scores[:, g]))) or 1.0
    norm = Normalize(vmin=-limit, vmax=limit)

    for col, (side, structure) in enumerate(structures.items()):
        mask = brain.name == structure
        values = np.full(32492, np.nan)
        values[brain.vertex[mask]] = scores[mask, g]

        ax = fig.add_subplot(grid[g, col], projection="3d")
        render_surface(ax, meshes[side], values, side, norm, cmap)
        ax.set_title(f"{name} | {side} medial", pad=1)

    scale = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    fig.colorbar(
        scale,
        cax=fig.add_subplot(grid[g, 2]),
        label="Gradient score",
    )

fig.savefig(OUT, dpi=240, bbox_inches="tight", facecolor="white")
print(f"已保存：{OUT}")

if SHOW:
    plt.show()
else:
    plt.close(fig)
''')