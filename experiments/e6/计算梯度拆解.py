#
# import csv
# import json
# from datetime import datetime
# from pathlib import Path
#
# import brainspace
# import nibabel as nib
# import numpy as np
# from brainspace.gradient import GradientMaps
# from brainspace.gradient.alignment import procrustes
# from brainspace.gradient.kernels import compute_affinity
# from nibabel.cifti2 import BrainModelAxis, ScalarAxis
# from scipy.sparse.linalg import ArpackNoConvergence
#
# CLEAN = Path(r"example/data\fMRI\MCAD\MCAD_clean")
# COHORT = Path(r"example/data\data_nii\fMRI\MCAD_info_809_fmriprep_withTIV_ts_length_new.csv")
# ATLAS = Path(r"example/local\iwen codex\codex_gradient")
# ROOT = Path(r"example/project\result\e6\梯度\梯度计算拆解")
#
# KERNEL = "normalized_angle"
# SPARSITY = 0.90
# ALPHA = 0.5
# N_GRADIENTS = 5
# MIN_FRAMES = 170
# TR_SECONDS = 2.0
# BLOCK_ROWS = 64
# N_MESH = 32492
#
# HEMIS = ("L", "R")
# STRUCTURES = ("CIFTI_STRUCTURE_CORTEX_LEFT", "CIFTI_STRUCTURE_CORTEX_RIGHT")
# ROI_IDS = tuple(range(175, 189))
# G_NAMES = [f"G{i}" for i in range(1, N_GRADIENTS + 1)]
#
# def cifti_path(subject):
#     name = f"{subject}_ses-1_task-rest_run-0_space-fsLR_den-91k_bold_filter.dtseries.nii"
#     return CLEAN / subject / name
#
# def write_csv(path, header, rows):
#     with path.open("w", encoding="utf-8-sig", newline="") as file:
#         writer = csv.writer(file)
#         writer.writerow(header)
#         writer.writerows(rows)
#
# def blocks(n_rows):
#     for start in range(0, n_rows, BLOCK_ROWS):
#         yield slice(start, min(start + BLOCK_ROWS, n_rows))
#
# with COHORT.open(encoding="utf-8-sig", newline="") as file:
#     candidates = [
#         (row["sub"].strip(), (row.get("mean-FD") or "").strip())
#         for row in csv.DictReader(file)
#     ]
#
# candidate_ids = [subject for subject, _ in candidates]
# if not candidate_ids or len(set(candidate_ids)) != len(candidate_ids):
#     raise ValueError("被试名单为空或含重复 ID。")
#
# OUT = ROOT / f"brainspace_from_start_{datetime.now():%Y%m%d_%H%M%S_%f}"
# OUT.mkdir(parents=True, exist_ok=False)
#
# settings = {
#     "brainspace_version": brainspace.__version__,
#     "kernel": KERNEL,
#     "sparsity": SPARSITY,
#     "alpha": ALPHA,
#     "n_gradients": N_GRADIENTS,
#     "min_frames": MIN_FRAMES,
#     "tr_seconds": TR_SECONDS,
#     "group_fc": "subject-wise z-score; pairwise valid segments; frame weighted",
# }
# (OUT / "00_settings.json").write_text(
#     json.dumps(settings, ensure_ascii=False, indent=2), encoding="utf-8"
# )
#
# print(f"第 1 段完成。候选被试 {len(candidates)} 人")
# print(f"结果目录：{OUT}")
#
#
# def cortical_lookup(brain):
#     if not isinstance(brain, BrainModelAxis):
#         raise ValueError("CIFTI 第二轴不是 BrainModelAxis。")
#
#     lookup = np.full((2, N_MESH), -1, dtype=int)
#     for structure, columns, model in brain.iter_structures():
#         if structure in STRUCTURES:
#             side = STRUCTURES.index(structure)
#             if brain.nvertices[structure] != N_MESH:
#                 raise ValueError(f"{structure} 的网格与 fsLR 32k 不匹配。")
#             lookup[side, model.vertex] = np.arange(len(brain))[columns]
#
#     if np.any(np.all(lookup < 0, axis=1)):
#         raise ValueError("CIFTI 缺少一侧皮层。")
#     return lookup
#
# def save_dscalar(path, values, names, brain_axis):
#     header = nib.Cifti2Header.from_axes((ScalarAxis(names), brain_axis))
#     image = nib.Cifti2Image(np.asarray(values, dtype=np.float32), header)
#     image.nifti_header.set_intent("ConnDenseScalar")
#     nib.save(image, path)
#
# ref_image = nib.load(cifti_path("sub-EXAMPLEA"))
# ref_brain = ref_image.header.get_axis(1)
# ref_lookup = cortical_lookup(ref_brain)
#
# atlas_labels = np.zeros_like(ref_lookup)
# for side, hemi in enumerate(HEMIS):
#     image = nib.load(ATLAS / f"Fan_2016.32k.{hemi}.label.gii")
#     expected_hemi = ("CortexLeft", "CortexRight")[side]
#     if image.meta.get("AnatomicalStructurePrimary") != expected_hemi:
#         raise ValueError(f"{hemi} 图谱的半球信息不匹配。")
#
#     keys = np.asarray(image.agg_data(), dtype=int)
#     if keys.shape != (N_MESH,):
#         raise ValueError(f"{hemi} 图谱的顶点数不匹配。")
#
#     cingulate = np.isin(keys, np.arange(88, 95))
#     atlas_labels[side, cingulate] = 2 * keys[cingulate] - (side == 0)
#
# source = np.where((ref_lookup >= 0) & (atlas_labels > 0))
# target = np.where((ref_lookup >= 0) & (atlas_labels == 0))
# labels = atlas_labels[source]
# N_SOURCE, N_TARGET = len(source[0]), len(target[0])
#
# if set(labels) != set(ROI_IDS) or N_TARGET == 0:
#     raise ValueError("掩膜缺少扣带回亚区或区外皮层顶点。")
#
# for name, indices in (("cingulate", source), ("outside_cortex", target)):
#     mask = np.zeros((1, len(ref_brain)), dtype=np.float32)
#     mask[0, ref_lookup[indices]] = 1
#     save_dscalar(OUT / f"01_{name}_mask.dscalar.nii", mask, [name], ref_brain)
#
#     write_csv(
#         OUT / f"01_{name}_vertices.csv",
#         ["matrix_index", "hemisphere", "vertex_id", "BNA_label"],
#         (
#             (i, HEMIS[h], v, atlas_labels[h, v] or "")
#             for i, (h, v) in enumerate(zip(*indices))
#         ),
#     )
#
# source_axis = (
#     BrainModelAxis.from_surface(
#         source[1][source[0] == 0], N_MESH, name=STRUCTURES[0]
#     )
#     + BrainModelAxis.from_surface(
#         source[1][source[0] == 1], N_MESH, name=STRUCTURES[1]
#     )
# )
#
# print(f"第 2 段完成。固定连接矩阵：{N_SOURCE} × {N_TARGET}")
#
#
# if (OUT / "03_group_pair_subject_count.npy").exists():
#     raise RuntimeError("这个目录里有旧版逐对筛选结果。请先重新运行第 1、2 段。")
#
# def standardize_columns(data, subject, region):
#     # 对有限的恒定时序，中心化后保留为零段。
#     if not np.isfinite(data).all():
#         raise FloatingPointError(f"{subject} 的{region}时序含 NaN 或 Inf。")
#
#     data -= data.mean(axis=0, dtype=np.float64).astype(np.float32)
#     ss = np.einsum("ij,ij->j", data, data, dtype=np.float64)
#     std = np.sqrt(ss / len(data))
#     varying = std > 0
#
#     np.divide(data, std, out=data, where=varying)
#     data[:, ~varying] = 0
#     return data, varying
#
# def read_subject(subject):
#     image = nib.load(cifti_path(subject))
#     time = image.header.get_axis(0)
#
#     if time.unit.upper() != "SECOND" or not np.isclose(
#         time.step, TR_SECONDS, atol=1e-6, rtol=0
#     ):
#         raise ValueError(f"TR 不符合 {TR_SECONDS} 秒。")
#     if image.shape[0] < MIN_FRAMES:
#         raise ValueError(f"帧数不足：{image.shape[0]}")
#
#     lookup = cortical_lookup(image.header.get_axis(1))
#     source_cols = lookup[source]
#     target_cols = lookup[target]
#     if np.any(source_cols < 0) or np.any(target_cols < 0):
#         raise ValueError("CIFTI 缺少固定掩膜中的顶点列。")
#
#     data = np.asarray(image.dataobj, dtype=np.float32)
#     x, valid_x = standardize_columns(
#         np.ascontiguousarray(data[:, source_cols]), subject, "扣带回"
#     )
#     y, valid_y = standardize_columns(
#         np.ascontiguousarray(data[:, target_cols]), subject, "区外皮层"
#     )
#     return x, y, valid_x, valid_y
#
# # 累计拼接后 Pearson 所需的量。每条连接使用相同的总帧数。
# cross_sum = np.zeros((N_SOURCE, N_TARGET), dtype=np.float64)
# sum_x = np.zeros(N_SOURCE, dtype=np.float64)
# sum_y = np.zeros(N_TARGET, dtype=np.float64)
# ss_x = np.zeros(N_SOURCE, dtype=np.float64)
# ss_y = np.zeros(N_TARGET, dtype=np.float64)
# total_frames = 0
#
# included, frames, source_flags, target_flags, qc_rows = [], [], [], [], []
#
# for i, (subject, fd) in enumerate(candidates, 1):
#     try:
#         x, y, valid_x, valid_y = read_subject(subject)
#     except (OSError, ValueError, nib.filebasedimages.ImageFileError) as error:
#         qc_rows.append(
#             [subject, "excluded", str(error), "", fd, "", *([""] * len(ROI_IDS))]
#         )
#         continue
#
#     sum_x += x.sum(axis=0, dtype=np.float64)
#     sum_y += y.sum(axis=0, dtype=np.float64)
#     ss_x += np.einsum("ij,ij->j", x, x, dtype=np.float64)
#     ss_y += np.einsum("ij,ij->j", y, y, dtype=np.float64)
#
#     for rows in blocks(N_SOURCE):
#         cross_sum[rows] += x[:, rows].T @ y
#
#     total_frames += len(x)
#     included.append(subject)
#     frames.append(len(x))
#     source_flags.append(valid_x)
#     target_flags.append(valid_y)
#
#     coverage = [int(np.count_nonzero(valid_x & (labels == roi))) for roi in ROI_IDS]
#     qc_rows.append(
#         [subject, "included", "", len(x), fd, int(valid_y.sum()), *coverage]
#     )
#
#     if i == 1 or i % 25 == 0 or i == len(candidates):
#         print(f"组连接累计：{i}/{len(candidates)}，已纳入 {len(included)} 人", flush=True)
#
# write_csv(
#     OUT / "02_subject_qc.csv",
#     ["subject", "status", "reason", "frames", "mean_fd_mm", "valid_outside",
#      *[f"valid_BNA_{roi}" for roi in ROI_IDS]],
#     qc_rows,
# )
# if len(included) < 2:
#     raise ValueError("纳入被试少于 2 人，请查看 02_subject_qc.csv。")
#
# write_csv(OUT / "02_included_subjects.csv", ["subject", "frames"], zip(included, frames))
#
# # 保留逐人时序标记，供第 5 段判断哪些顶点能算个体梯度。
# source_flags = np.asarray(source_flags, dtype=bool)
# target_flags = np.asarray(target_flags, dtype=bool)
# np.savez_compressed(
#     OUT / "02_valid_vertex_flags.npz",
#     subjects=np.asarray(included),
#     cingulate=source_flags,
#     outside=target_flags,
# )
#
# # 用完整拼接时间轴的列均值和方差计算 Pearson。
# energy_x = ss_x - sum_x**2 / total_frames
# energy_y = ss_y - sum_y**2 / total_frames
#
# if np.any(energy_x <= 0) or np.any(energy_y <= 0):
#     raise ValueError(
#         f"有顶点在整条组拼接时序上仍然恒定：扣带回 {np.count_nonzero(energy_x <= 0)} 个，"
#         f"区外皮层 {np.count_nonzero(energy_y <= 0)} 个。"
#     )
#
# norm_x = np.sqrt(energy_x)
# norm_y = np.sqrt(energy_y)
# group_r = np.lib.format.open_memmap(
#     OUT / "03_group_pearson.npy",
#     mode="w+", dtype=np.float32, shape=(N_SOURCE, N_TARGET),
# )
#
# for rows in blocks(N_SOURCE):
#     numerator = cross_sum[rows] - sum_x[rows, None] * sum_y[None, :] / total_frames
#     denominator = norm_x[rows, None] * norm_y[None, :]
#     group_r[rows] = np.clip(numerator / denominator, -1, 1)
#
# group_r.flush()
# del group_r, cross_sum
#
# settings["group_fc"] = "single concatenated timeline for all connections"
# settings["constant_series"] = "zero segment after centering"
# settings["n_included"] = len(included)
# settings["total_group_frames"] = total_frames
# (OUT / "00_settings.json").write_text(
#     json.dumps(settings, ensure_ascii=False, indent=2), encoding="utf-8"
# )
#
# print(f"第 3 段完成。纳入 {len(included)} 人，所有连接共用 {total_frames} 帧。")
# print(f"组 Pearson 矩阵：{OUT / '03_group_pearson.npy'}")
#
#
# def fisher_transform(pearson):
#     transformed = np.empty(pearson.shape, dtype=np.float32)
#     for rows in blocks(pearson.shape[0]):
#         r = pearson[rows]
#         if not np.isfinite(r).all():
#             raise ValueError(
#                 "连接矩阵有缺失值，请先检查对应的顶点和连接贡献人数。"
#             )
#         np.clip(r, -1 + 1e-7, 1 - 1e-7, out=transformed[rows])
#         np.arctanh(transformed[rows], out=transformed[rows])
#     return transformed
#
# def roi_summary(gradient):
#     means = np.full((len(ROI_IDS), N_GRADIENTS), np.nan)
#     counts = []
#     finite = np.isfinite(gradient).all(axis=1)
#
#     for i, roi in enumerate(ROI_IDS):
#         use = (labels == roi) & finite
#         counts.append(int(use.sum()))
#         if use.any():
#             means[i] = gradient[use].mean(axis=0)
#
#     return means, counts
#
# group_r = np.load(OUT / "03_group_pearson.npy", mmap_mode="r")
# group_z = fisher_transform(group_r)
#
# print("BrainSpace 正在构建组亲和矩阵……", flush=True)
# group_affinity = compute_affinity(
#     group_z, kernel=KERNEL, sparsity=SPARSITY
# )
# np.save(OUT / "03_group_affinity.npy", group_affinity.astype(np.float32))
# del group_z
#
# print("BrainSpace 正在提取组 G1–G5……", flush=True)
# group_model = GradientMaps(
#     n_components=N_GRADIENTS,
#     approach="dm",
#     kernel=None,
#     random_state=0,
# )
# group_model.fit(group_affinity, sparsity=0, alpha=ALPHA)
#
# reference = np.asarray(group_model.gradients_, dtype=np.float64)
# if reference.shape != (N_SOURCE, N_GRADIENTS) or not np.isfinite(reference).all():
#     raise ValueError("组梯度的维度或数值异常。")
#
# np.save(OUT / "04_group_eigenvalues.npy", group_model.lambdas_)
# save_dscalar(OUT / "04_group_G1_G5.dscalar.nii", reference.T, G_NAMES, source_axis)
#
# group_roi, group_counts = roi_summary(reference)
# write_csv(
#     OUT / "04_group_roi.csv",
#     ["BNA_label", "n_vertices", *G_NAMES],
#     ([roi, n, *g] for roi, n, g in zip(ROI_IDS, group_counts, group_roi)),
# )
# del group_affinity, group_model, group_r
#
# print(f"第 4 段完成。组梯度：{reference.shape}")
# print("组图文件：", OUT / "04_group_G1_G5.dscalar.nii")
#
#
# def component_correlations(first, second):
#     return [
#         float(np.corrcoef(first[:, j], second[:, j])[0, 1])
#         for j in range(N_GRADIENTS)
#     ]
#
# aligned = np.lib.format.open_memmap(
#     OUT / "05_aligned_vertex_gradients.npy",
#     mode="w+", dtype=np.float32,
#     shape=(len(included), N_SOURCE, N_GRADIENTS),
# )
# aligned[:] = np.nan
#
# feature_rows, coverage_rows, alignment_rows = [], [], []
#
# for i, subject in enumerate(included):
#     status = "ok"
#     n_align = 0
#     before = [np.nan] * N_GRADIENTS
#     after = [np.nan] * N_GRADIENTS
#
#     try:
#         x, y, valid_x, valid_y = read_subject(subject)
#         if (
#             len(x) != frames[i]
#             or not np.array_equal(valid_x, source_flags[i])
#             or not np.array_equal(valid_y, target_flags[i])
#         ):
#             raise ValueError("当前 CIFTI 的帧数或有效顶点与组计算时不一致。")
#
#         person_r = (x[:, valid_x].T @ y[:, valid_y]) / len(x)
#         person_z = fisher_transform(person_r)
#         del person_r
#
#         model = GradientMaps(
#             n_components=N_GRADIENTS,
#             approach="dm",
#             kernel=KERNEL,
#             random_state=0,
#         )
#         model.fit(person_z, sparsity=SPARSITY, alpha=ALPHA)
#         del person_z
#
#         personal = np.asarray(model.gradients_, dtype=np.float64)
#         source_ids = np.flatnonzero(valid_x)
#         common = (
#             np.isfinite(personal).all(axis=1)
#             & np.isfinite(reference[source_ids]).all(axis=1)
#         )
#         source_ids = source_ids[common]
#         personal = personal[common]
#         template = reference[source_ids]
#         n_align = len(source_ids)
#
#         if n_align < N_GRADIENTS or np.linalg.matrix_rank(
#             personal.T @ template
#         ) < N_GRADIENTS:
#             raise ValueError("对齐所需的有效顶点数或矩阵秩不足。")
#
#         before = component_correlations(personal, template)
#         mapped = procrustes(personal, template)
#         after = component_correlations(mapped, template)
#         aligned[i, source_ids] = mapped
#
#     except (OSError, ValueError, np.linalg.LinAlgError,
#             ArpackNoConvergence, nib.filebasedimages.ImageFileError) as error:
#         status = str(error)
#         print(f"{subject} 梯度未完成：{error}", flush=True)
#
#     means, counts = roi_summary(aligned[i])
#     feature_rows.append([subject, *means.ravel()])
#     coverage_rows.append([subject, *counts])
#     alignment_rows.append([subject, status, n_align, *before, *after])
#
#     if i == 0 or (i + 1) % 10 == 0 or i + 1 == len(included):
#         aligned.flush()
#         print(f"个体梯度：{i + 1}/{len(included)}", flush=True)
#
# aligned.flush()
#
# write_csv(
#     OUT / "05_individual_roi_G1_G5.csv",
#     ["subject", *[f"BNA_{roi}_{g}" for roi in ROI_IDS for g in G_NAMES]],
#     feature_rows,
# )
# write_csv(
#     OUT / "05_roi_vertices_used.csv",
#     ["subject", *[f"BNA_{roi}" for roi in ROI_IDS]],
#     coverage_rows,
# )
# write_csv(
#     OUT / "05_alignment_qc.csv",
#     ["subject", "status", "n_alignment_vertices",
#      *[f"{g}_r_before" for g in G_NAMES],
#      *[f"{g}_r_after" for g in G_NAMES]],
#     alignment_rows,
# )
#
# print(f"第 5 段完成。结果目录：{OUT}")
#
#


exec(r'''
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap, Normalize
from nilearn.plotting import plot_surf_stat_map

RUN = Path(
    r"example/project\result\e6\梯度\梯度计算拆解\brainspace_from_start_20261110_222606_536092"
)
SURF = Path(r"example/local\iwen codex\codex_gradient")
OUT = RUN / "figures_G1_G3"
OUT.mkdir(exist_ok=True)

# 读取现有矩阵和梯度。mmap_mode="r" 让大矩阵按块从磁盘读取。
pearson = np.load(RUN / "03_group_pearson.npy", mmap_mode="r")
affinity = np.load(RUN / "03_group_affinity.npy", mmap_mode="r")
eigenvalues = np.load(RUN / "04_group_eigenvalues.npy").ravel()

image = nib.load(RUN / "04_group_G1_G5.dscalar.nii")
brain = image.header.get_axis(1)
map_names = list(image.header.get_axis(0).name)
g_names = ["G1", "G2", "G3"]
g = image.get_fdata(dtype=np.float32)[[map_names.index(name) for name in g_names]].T

# 通过半球和顶点 ID 匹配 BNA 标签，供散点图着色。
with (RUN / "01_cingulate_vertices.csv").open(encoding="utf-8-sig", newline="") as file:
    vertex_rows = sorted(csv.DictReader(file), key=lambda row: int(row["matrix_index"]))

csv_keys = [(row["hemisphere"], int(row["vertex_id"])) for row in vertex_rows]
cifti_keys = [
    (structure.rsplit("_", 1)[-1][0], int(vertex))
    for structure, vertex in zip(brain.name, brain.vertex)
]
if csv_keys != cifti_keys:
    raise ValueError("扣带回清单和 CIFTI 梯度的顶点顺序不一致。")
if pearson.shape[0] != len(csv_keys) or affinity.shape != (len(csv_keys), len(csv_keys)):
    raise ValueError("矩阵尺寸与扣带回顶点清单不一致。")
if not np.isfinite(g).all() or eigenvalues.size < 3:
    raise ValueError("梯度值或特征值不完整。")

labels = np.array([int(row["BNA_label"]) for row in vertex_rows])
roi_ids, roi_colors = np.unique(labels, return_inverse=True)

# 仅用于画图。将相邻矩阵格子分块平均，保留原始索引顺序。
def display_blocks(matrix, max_rows=450, max_cols=1000):
    n_rows, n_cols = matrix.shape
    row_step = int(np.ceil(n_rows / max_rows))
    col_step = int(np.ceil(n_cols / max_cols))
    row_edges = np.r_[np.arange(0, n_rows, row_step), n_rows]
    col_edges = np.r_[np.arange(0, n_cols, col_step), n_cols]
    pixels = np.full((len(row_edges) - 1, len(col_edges) - 1), np.nan)

    for i, (start, stop) in enumerate(zip(row_edges[:-1], row_edges[1:])):
        block = matrix[start:stop]
        finite = np.isfinite(block)
        sums = np.where(finite, block, 0).sum(axis=0, dtype=np.float64)
        counts = finite.sum(axis=0)
        totals = np.add.reduceat(sums, col_edges[:-1])
        n = np.add.reduceat(counts, col_edges[:-1])
        np.divide(totals, n, out=pixels[i], where=n > 0)

    return row_edges, col_edges, pixels

def plot_matrix(matrix, filename, title, xlabel, colorbar_label, signed):
    row_edges, col_edges, pixels = display_blocks(matrix)
    values = pixels[np.isfinite(pixels)]
    if values.size == 0:
        raise ValueError(f"{title} 没有可绘制的数值。")

    if signed:
        limit = float(np.percentile(np.abs(values), 99)) or 1.0
        vmin, vmax, cmap = -limit, limit, "RdBu_r"
    else:
        vmin, vmax = np.percentile(values, [1, 99])
        if vmin == vmax:
            vmin, vmax = 0, 1
        cmap = "viridis"

    fig, ax = plt.subplots(figsize=(11, 6), layout="constrained")
    heat = ax.pcolormesh(
        col_edges - 0.5, row_edges - 0.5, pixels,
        cmap=cmap, vmin=vmin, vmax=vmax, shading="flat",
    )
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Cingulate vertex index")
    ax.set_title(f"{title} | {matrix.shape[0]:,} x {matrix.shape[1]:,}")
    fig.colorbar(heat, ax=ax, label=colorbar_label, extend="both")
    fig.savefig(OUT / filename, dpi=200, facecolor="white")

# 1. 组 Pearson 连接矩阵。
plot_matrix(
    pearson, "01_group_pearson.png", "Group Pearson connectivity",
    "Outside-cortex vertex index", "Pearson r (display block mean)", True,
)

# 2. 扣带回顶点之间的亲和矩阵。
plot_matrix(
    affinity, "02_group_affinity.png", "Cingulate connectivity-profile affinity",
    "Cingulate vertex index", "Affinity (display block mean)", False,
)

# 3. 降维图。每个点是一个扣带回顶点。
fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), layout="constrained")
cmap = ListedColormap(plt.get_cmap("tab20").colors[:len(roi_ids)])
norm = BoundaryNorm(np.arange(len(roi_ids) + 1) - 0.5, cmap.N)

for ax, j in zip(axes[:2], (1, 2)):
    scatter = ax.scatter(
        g[:, 0], g[:, j], c=roi_colors, cmap=cmap, norm=norm,
        s=8, alpha=0.75, linewidths=0,
    )
    ax.set_xlabel("G1")
    ax.set_ylabel(g_names[j])
    ax.set_title(f"G1 vs {g_names[j]}")
    ax.grid(alpha=0.15)

bar = fig.colorbar(scatter, ax=axes[:2], ticks=np.arange(len(roi_ids)))
bar.set_ticklabels([str(roi) for roi in roi_ids])
bar.set_label("Brainnetome label")

components = np.arange(1, len(eigenvalues) + 1)
axes[2].plot(components, eigenvalues, "o-", color="0.55")
axes[2].scatter(components[:3], eigenvalues[:3], color="#2166ac", zorder=3)
axes[2].set_xticks(components, [f"G{i}" for i in components])
axes[2].set_ylabel("Diffusion eigenvalue")
axes[2].set_title("Scree plot")
axes[2].grid(axis="y", alpha=0.2)

fig.suptitle("Low-dimensional embedding of cingulate vertices")
fig.savefig(OUT / "03_group_embedding.png", dpi=200, facecolor="white")

# 4. 把 G1–G3 按 CIFTI 顶点 ID 画回左右半球内侧面。
models = {
    structure: (columns, model)
    for structure, columns, model in brain.iter_structures()
}
fig = plt.figure(figsize=(10, 8), layout="constrained")
grid = fig.add_gridspec(3, 3, width_ratios=[1, 1, 0.04])

for row, name in enumerate(g_names):
    scores = g[:, row]
    limit = float(np.max(np.abs(scores))) or 1.0

    for col, (side, hemi) in enumerate((("L", "left"), ("R", "right"))):
        structure = f"CIFTI_STRUCTURE_CORTEX_{hemi.upper()}"
        columns, model = models[structure]
        mesh = SURF / f"tpl-fsLR_den-32k_hemi-{side}_midthickness.surf.gii"

        surface_scores = np.full(brain.nvertices[structure], np.nan)
        surface_scores[model.vertex] = scores[columns]

        ax = fig.add_subplot(grid[row, col], projection="3d")
        plot_surf_stat_map(
            str(mesh), surface_scores, hemi=hemi, view="medial",
            cmap="RdBu_r", vmin=-limit, vmax=limit, threshold=None,
            colorbar=False, axes=ax, figure=fig, title=f"{name} | {hemi} medial",
        )

    cax = fig.add_subplot(grid[row, 2])
    scale = plt.cm.ScalarMappable(norm=Normalize(-limit, limit), cmap="RdBu_r")
    fig.colorbar(scale, cax=cax, ticks=[-limit, 0, limit], format="%.3g")

fig.suptitle("MCAD group cingulate gradients G1–G3")
fig.savefig(OUT / "04_group_G1_G3_medial.png", dpi=200, facecolor="white")

print(f"四张图已保存：{OUT}")
plt.show()
''')