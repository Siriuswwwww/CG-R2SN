
import csv
import json
from datetime import datetime
from pathlib import Path

import brainspace
import nibabel as nib
import numpy as np
from brainspace.gradient import GradientMaps
from brainspace.gradient.alignment import procrustes
from brainspace.gradient.kernels import compute_affinity
from nibabel.cifti2 import BrainModelAxis, ScalarAxis, SeriesAxis
from scipy.sparse.linalg import ArpackNoConvergence


# ============================================================
# 第 1 步：设置路径和参数，读取候选被试名单
# ============================================================

CLEAN = Path(r"example/data\fMRI\MCAD\MCAD_clean")
COHORT = Path(r"example/data\data_nii\fMRI\MCAD_info_809_fmriprep_withTIV_ts_length_new.csv")
ATLAS = Path(r"example/local\iwen codex\codex_gradient")
ROOT = Path(r"example/project\result\e6\梯度\result_3")

N_GRADIENTS = 3
G_NAMES = ["G1", "G2", "G3"]
KERNEL = "normalized_angle"
SPARSITY = 0.90
ALPHA = 0.5
TR_SECONDS = 2.0
MIN_FRAMES = 170
BLOCK_ROWS = 64

N_MESH = 32492
ROI_IDS = tuple(range(175, 189))
HEMISPHERES = ("L", "R")
STRUCTURES = (
    "CIFTI_STRUCTURE_CORTEX_LEFT",
    "CIFTI_STRUCTURE_CORTEX_RIGHT",
)

def cifti_path(subject):
    filename = (
        f"{subject}_ses-1_task-rest_run-0_"
        "space-fsLR_den-91k_bold_filter.dtseries.nii"
    )
    return CLEAN / subject / filename

def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)

def blocks(n_rows):
    for start in range(0, n_rows, BLOCK_ROWS):
        yield slice(start, min(start + BLOCK_ROWS, n_rows))

def save_dscalar(path, values, names, brain_axis):
    header = nib.Cifti2Header.from_axes((ScalarAxis(names), brain_axis))
    image = nib.Cifti2Image(np.asarray(values, dtype=np.float32), header)
    image.nifti_header.set_intent("ConnDenseScalar")
    nib.save(image, path)

with COHORT.open(encoding="utf-8-sig", newline="") as file:
    reader = csv.DictReader(file)
    if "sub" not in (reader.fieldnames or []):
        raise ValueError("被试名单缺少 sub 列。")
    candidates = [
        (row["sub"].strip(), (row.get("mean-FD") or "").strip())
        for row in reader
    ]

subject_ids = [subject for subject, _ in candidates]
if not subject_ids or any(not subject for subject in subject_ids):
    raise ValueError("被试名单为空，或包含空白被试 ID。")
if len(set(subject_ids)) != len(subject_ids):
    raise ValueError("被试名单有重复 ID。")

OUT = ROOT / f"brainspace_G1_G3_{datetime.now():%Y%m%d_%H%M%S_%f}"
OUT.mkdir(parents=True, exist_ok=False)

settings = {
    "brainspace_version": brainspace.__version__,
    "reference_header": "sub-EXAMPLEA",
    "n_gradients": N_GRADIENTS,
    "alignment_dimensions": N_GRADIENTS,
    "kernel": KERNEL,
    "sparsity": SPARSITY,
    "alpha": ALPHA,
    "tr_seconds": TR_SECONDS,
    "min_frames": MIN_FRAMES,
    "group_fc": "single concatenated timeline for all connections",
    "constant_series": "zero segment after centering",
}
(OUT / "00_settings.json").write_text(
    json.dumps(settings, ensure_ascii=False, indent=2), encoding="utf-8"
)

print(f"第 1 步完成。候选被试 {len(candidates)} 人")
print(f"结果目录：{OUT}", flush=True)


# ============================================================
# 第 2 步：重建固定掩膜，确定相关矩阵的行和列
# ============================================================

def cortical_lookup(brain):
    if not isinstance(brain, BrainModelAxis):
        raise ValueError("CIFTI 缺少 BrainModelAxis。")

    lookup = np.full((2, N_MESH), -1, dtype=int)
    for structure, columns, model in brain.iter_structures():
        if structure in STRUCTURES:
            side = STRUCTURES.index(structure)
            if brain.nvertices[structure] != N_MESH:
                raise ValueError(f"{structure} 的表面网格与 fsLR 32k 不匹配。")
            lookup[side, model.vertex] = np.arange(len(brain))[columns]

    if np.any(np.all(lookup < 0, axis=1)):
        raise ValueError("CIFTI 缺少一侧皮层。")
    return lookup

ref_brain = nib.load(cifti_path("sub-EXAMPLEA")).header.get_axis(1)
ref_lookup = cortical_lookup(ref_brain)

atlas_labels = np.zeros_like(ref_lookup)
for side, hemi in enumerate(HEMISPHERES):
    atlas_image = nib.load(ATLAS / f"Fan_2016.32k.{hemi}.label.gii")
    expected_hemi = ("CortexLeft", "CortexRight")[side]
    if atlas_image.meta.get("AnatomicalStructurePrimary") != expected_hemi:
        raise ValueError(f"{hemi} 图谱的半球信息不匹配。")

    keys = np.asarray(atlas_image.agg_data(), dtype=int)
    if keys.shape != (N_MESH,):
        raise ValueError(f"{hemi} 图谱的顶点数不匹配。")

    in_cingulate = np.isin(keys, np.arange(88, 95))
    atlas_labels[side, in_cingulate] = (
        2 * keys[in_cingulate] - (side == 0)
    )

source = np.where((ref_lookup >= 0) & (atlas_labels > 0))
target = np.where((ref_lookup >= 0) & (atlas_labels == 0))
labels = atlas_labels[source]
N_SOURCE, N_TARGET = len(source[0]), len(target[0])

if set(labels) != set(ROI_IDS) or N_TARGET < 10:
    raise ValueError("固定掩膜缺少扣带回亚区或区外皮层顶点。")

for name, indices in (("cingulate", source), ("outside_cortex", target)):
    mask = np.zeros((1, len(ref_brain)), dtype=np.float32)
    mask[0, ref_lookup[indices]] = 1
    save_dscalar(
        OUT / f"01_{name}_mask.dscalar.nii", mask, [name], ref_brain
    )
    write_csv(
        OUT / f"01_{name}_vertices.csv",
        ["matrix_index", "hemisphere", "vertex_id", "BNA_label"],
        (
            (i, HEMISPHERES[side], vertex, atlas_labels[side, vertex] or "")
            for i, (side, vertex) in enumerate(zip(*indices))
        ),
    )

# 用和矩阵行相同的顶点顺序构建组梯度的 CIFTI 轴。
source_axis = ref_brain[ref_lookup[source]]
print(f"第 2 步完成。固定连接矩阵：{N_SOURCE} × {N_TARGET}", flush=True)


# ============================================================
# 第 3 步：逐人 z-score，计算整条拼接时间轴上的组 Pearson
# ============================================================

def standardize_columns(data, subject, region):
    if not np.isfinite(data).all():
        raise FloatingPointError(f"{subject} 的{region} BOLD 时序含 NaN 或 Inf。")

    data -= data.mean(axis=0, dtype=np.float64).astype(np.float32)
    sum_squares = np.einsum("ij,ij->j", data, data, dtype=np.float64)
    std = np.sqrt(sum_squares / len(data))
    varying = std > 0

    np.divide(data, std, out=data, where=varying)
    data[:, ~varying] = 0
    return data, varying

def read_subject(subject):
    image = nib.load(cifti_path(subject))
    time = image.header.get_axis(0)
    if not isinstance(time, SeriesAxis) or time.unit.upper() != "SECOND":
        raise ValueError("CIFTI 时间轴异常。")
    if not np.isclose(time.step, TR_SECONDS, atol=1e-6, rtol=0):
        raise ValueError(f"TR 不符合设定的 {TR_SECONDS} 秒。")
    if image.shape[0] < MIN_FRAMES:
        raise ValueError(f"帧数不足：{image.shape[0]}")

    lookup = cortical_lookup(image.header.get_axis(1))
    source_cols, target_cols = lookup[source], lookup[target]
    if np.any(source_cols < 0) or np.any(target_cols < 0):
        raise ValueError("CIFTI 缺少固定掩膜中的顶点列。")

    raw = np.asarray(image.dataobj, dtype=np.float32)
    x, valid_x = standardize_columns(
        np.ascontiguousarray(raw[:, source_cols]), subject, "扣带回"
    )
    y, valid_y = standardize_columns(
        np.ascontiguousarray(raw[:, target_cols]), subject, "区外皮层"
    )
    return x, y, valid_x, valid_y

cross_sum = np.zeros((N_SOURCE, N_TARGET), dtype=np.float64)
sum_x = np.zeros(N_SOURCE, dtype=np.float64)
sum_y = np.zeros(N_TARGET, dtype=np.float64)
ss_x = np.zeros(N_SOURCE, dtype=np.float64)
ss_y = np.zeros(N_TARGET, dtype=np.float64)

included, frames = [], []
source_flags, target_flags = [], []
total_frames = 0

with (OUT / "02_subject_qc.csv").open(
    "w", encoding="utf-8-sig", newline=""
) as file:
    writer = csv.writer(file)
    writer.writerow([
        "subject", "status", "reason", "frames", "mean_fd_mm",
        "valid_outside_vertices", *[f"valid_BNA_{roi}" for roi in ROI_IDS],
    ])

    for i, (subject, fd) in enumerate(candidates, 1):
        try:
            x, y, valid_x, valid_y = read_subject(subject)
        except (OSError, ValueError, nib.filebasedimages.ImageFileError) as error:
            writer.writerow([
                subject, "excluded", str(error), "", fd, "", *([""] * len(ROI_IDS))
            ])
            continue

        # 分块累计，等价于把所有人的标准化时序拼接后计算相关。
        for rows in blocks(N_SOURCE):
            cross_sum[rows] += x[:, rows].T @ y

        sum_x += x.sum(axis=0, dtype=np.float64)
        sum_y += y.sum(axis=0, dtype=np.float64)
        ss_x += np.einsum("ij,ij->j", x, x, dtype=np.float64)
        ss_y += np.einsum("ij,ij->j", y, y, dtype=np.float64)

        total_frames += len(x)
        included.append(subject)
        frames.append(len(x))
        source_flags.append(valid_x)
        target_flags.append(valid_y)

        coverage = [
            int(np.count_nonzero(valid_x & (labels == roi)))
            for roi in ROI_IDS
        ]
        writer.writerow([
            subject, "included", "", len(x), fd, int(valid_y.sum()), *coverage
        ])

        if i == 1 or i % 25 == 0 or i == len(candidates):
            file.flush()
            print(f"组连接累计：{i}/{len(candidates)}，已纳入 {len(included)} 人",
                  flush=True)

if len(included) < 2:
    raise ValueError("纳入人数少于 2，请查看 02_subject_qc.csv。")

write_csv(OUT / "02_included_subjects.csv", ["subject", "frames"], zip(included, frames))
source_flags = np.asarray(source_flags, dtype=bool)
target_flags = np.asarray(target_flags, dtype=bool)
np.savez_compressed(
    OUT / "02_valid_vertex_flags.npz",
    subjects=np.asarray(included), cingulate=source_flags, outside=target_flags,
)

energy_x = ss_x - sum_x**2 / total_frames
energy_y = ss_y - sum_y**2 / total_frames
if np.any(energy_x <= 0) or np.any(energy_y <= 0):
    raise ValueError(
        f"整条组拼接时序仍然恒定的顶点："
        f"扣带回 {np.count_nonzero(energy_x <= 0)} 个，"
        f"区外皮层 {np.count_nonzero(energy_y <= 0)} 个。"
    )

norm_x, norm_y = np.sqrt(energy_x), np.sqrt(energy_y)
pearson_path = OUT / "03_group_pearson.npy"
group_r = np.lib.format.open_memmap(
    pearson_path, mode="w+", dtype=np.float32, shape=(N_SOURCE, N_TARGET)
)

for rows in blocks(N_SOURCE):
    numerator = cross_sum[rows] - sum_x[rows, None] * sum_y[None, :] / total_frames
    denominator = norm_x[rows, None] * norm_y[None, :]
    group_r[rows] = np.clip(numerator / denominator, -1, 1)

group_r.flush()
del group_r, cross_sum, x, y

settings["n_included"] = len(included)
settings["total_group_frames"] = total_frames
(OUT / "00_settings.json").write_text(
    json.dumps(settings, ensure_ascii=False, indent=2), encoding="utf-8"
)

print(f"第 3 步完成。纳入 {len(included)} 人，组时序共 {total_frames} 帧。",
      flush=True)


# ============================================================
# 第 4 步：组 Pearson → 亲和矩阵 → BrainSpace 组 G1–G3
# ============================================================

def fisher_transform(pearson, *, copy):
    z = np.array(pearson, dtype=np.float32, copy=True) if copy else pearson
    for rows in blocks(z.shape[0]):
        block = z[rows]
        if not np.isfinite(block).all():
            raise ValueError("Pearson 矩阵中有非有限值。")
        np.clip(block, -1 + 1e-7, 1 - 1e-7, out=block)
        np.arctanh(block, out=block)
    return z

def roi_summary(gradients):
    scores = np.full((len(ROI_IDS), N_GRADIENTS), np.nan)
    counts = []
    finite = np.isfinite(gradients).all(axis=1)
    for i, roi in enumerate(ROI_IDS):
        use = (labels == roi) & finite
        counts.append(int(use.sum()))
        if use.any():
            scores[i] = gradients[use].mean(axis=0)
    return scores, counts

group_r = np.load(pearson_path, mmap_mode="r")
group_z = fisher_transform(group_r, copy=True)
del group_r

print("BrainSpace 正在构建组亲和矩阵……", flush=True)
group_affinity = compute_affinity(group_z, kernel=KERNEL, sparsity=SPARSITY)
np.save(OUT / "03_group_affinity.npy", group_affinity.astype(np.float32))
del group_z

print("BrainSpace 正在计算组 G1–G3……", flush=True)
group_model = GradientMaps(
    n_components=N_GRADIENTS, approach="dm", kernel=None, random_state=0
)
# 亲和矩阵已构建，这里直接嵌入。
group_model.fit(group_affinity, sparsity=0, alpha=ALPHA)
del group_affinity

reference = np.asarray(group_model.gradients_, dtype=np.float64)
if reference.shape != (N_SOURCE, N_GRADIENTS) or not np.isfinite(reference).all():
    raise ValueError("组梯度的形状或数值异常。")

np.save(OUT / "04_group_eigenvalues.npy", group_model.lambdas_)
save_dscalar(OUT / "04_group_G1_G3.dscalar.nii", reference.T, G_NAMES, source_axis)

group_roi, group_counts = roi_summary(reference)
write_csv(
    OUT / "04_group_roi_G1_G3.csv",
    ["BNA_label", "n_vertices", *G_NAMES],
    ([roi, n, *g] for roi, n, g in zip(ROI_IDS, group_counts, group_roi)),
)

print(f"第 4 步完成。组梯度形状：{reference.shape}", flush=True)


# ============================================================
# 第 5 步：计算个体 G1–G3，用三维 Procrustes 对齐，再汇总
# ============================================================

def component_correlations(first, second):
    return [
        float(np.corrcoef(first[:, j], second[:, j])[0, 1])
        for j in range(N_GRADIENTS)
    ]

aligned = np.lib.format.open_memmap(
    OUT / "05_aligned_vertex_G1_G3.npy",
    mode="w+", dtype=np.float32,
    shape=(len(included), N_SOURCE, N_GRADIENTS),
)
aligned[:] = np.nan
feature_rows, coverage_rows, alignment_rows = [], [], []

for i, subject in enumerate(included):
    status, reason, n_align = "ok", "", 0
    before = [np.nan] * N_GRADIENTS
    after = [np.nan] * N_GRADIENTS

    try:
        x, y, valid_x, valid_y = read_subject(subject)
        if (len(x) != frames[i]
                or not np.array_equal(valid_x, source_flags[i])
                or not np.array_equal(valid_y, target_flags[i])):
            raise ValueError("当前时序的帧数或有效顶点与组计算时不一致。")

        source_ids = np.flatnonzero(valid_x)
        if len(source_ids) < N_GRADIENTS + 2 or valid_y.sum() < 10:
            raise ValueError("有效顶点不足，无法计算个体梯度。")

        # 个体 Pearson 只使用该被试有波动的顶点。
        person_r = x[:, valid_x].T @ y[:, valid_y]
        person_r /= len(x)
        person_z = fisher_transform(person_r, copy=False)

        model = GradientMaps(
            n_components=N_GRADIENTS, approach="dm",
            kernel=KERNEL, random_state=0,
        )
        model.fit(person_z, sparsity=SPARSITY, alpha=ALPHA)
        del person_z, person_r

        personal = np.asarray(model.gradients_, dtype=np.float64)
        template = reference[source_ids]
        n_align = len(source_ids)
        if not np.isfinite(personal).all():
            raise ValueError("个体梯度包含非有限值。")
        if np.linalg.matrix_rank(personal.T @ template) < N_GRADIENTS:
            raise ValueError("三维 Procrustes 的矩阵秩不足。")

        before = component_correlations(personal, template)
        mapped = procrustes(personal, template)
        after = component_correlations(mapped, template)
        aligned[i, source_ids] = mapped

    except (OSError, ValueError, FloatingPointError, np.linalg.LinAlgError,
            ArpackNoConvergence, nib.filebasedimages.ImageFileError) as error:
        status, reason = "failed", str(error)
        print(f"{subject} 个体梯度未完成：{reason}", flush=True)

    means, counts = roi_summary(aligned[i])
    feature_rows.append([subject, *means.ravel()])
    coverage_rows.append([subject, *counts])
    alignment_rows.append([subject, status, reason, n_align, *before, *after])

    if i == 0 or (i + 1) % 10 == 0 or i + 1 == len(included):
        aligned.flush()
        print(f"个体梯度：{i + 1}/{len(included)}", flush=True)

aligned.flush()
write_csv(
    OUT / "05_individual_roi_G1_G3.csv",
    ["subject", *[f"BNA_{roi}_{g}" for roi in ROI_IDS for g in G_NAMES]],
    feature_rows,
)
write_csv(
    OUT / "05_roi_vertices_used.csv",
    ["subject", *[f"BNA_{roi}" for roi in ROI_IDS]],
    coverage_rows,
)
write_csv(
    OUT / "05_alignment_qc.csv",
    ["subject", "status", "reason", "n_alignment_vertices",
     *[f"{g}_r_before" for g in G_NAMES], *[f"{g}_r_after" for g in G_NAMES]],
    alignment_rows,
)

n_ok = sum(row[1] == "ok" for row in alignment_rows)
print(f"全部完成。个体对齐成功 {n_ok}/{len(included)} 人。")
print(f"结果目录：{OUT}")


# 画图
# import csv
# from pathlib import Path
#
# import matplotlib.pyplot as plt
# import nibabel as nib
# import numpy as np
# from matplotlib.colors import BoundaryNorm, ListedColormap, Normalize
# from nilearn.plotting import plot_surf_stat_map
#
# ROOT = Path(r"example/project\result\e6\梯度\result_3")
# SURF = Path(r"example/local\iwen codex\codex_gradient")
#
# # 默认找最近一次完成组 G1–G3 的目录。
# # 如果要指定某一轮，把 None 改成 Path(r"你的完整结果目录")。
# RUN = None
#
# required = [
#     "01_cingulate_vertices.csv",
#     "03_group_pearson.npy",
#     "03_group_affinity.npy",
#     "04_group_eigenvalues.npy",
#     "04_group_G1_G3.dscalar.nii",
# ]
#
# if RUN is None:
#     candidates = [
#         folder for folder in ROOT.glob("brainspace_G1_G3_*")
#         if folder.is_dir() and all((folder / name).is_file() for name in required)
#     ]
#     if not candidates:
#         raise FileNotFoundError("找不到完整的 G1–G3 组结果，请在 RUN 填写结果目录。")
#     RUN = max(
#         candidates,
#         key=lambda folder: (folder / "04_group_G1_G3.dscalar.nii").stat().st_mtime
#     )
# else:
#     RUN = Path(RUN)
#     for name in required:
#         if not (RUN / name).is_file():
#             raise FileNotFoundError(RUN / name)
#
# FIGURES = RUN / "figures_3D"
# FIGURES.mkdir(exist_ok=True)
# print(f"本次读取：{RUN}", flush=True)
#
# # 读取已经保存的矩阵和梯度。
# pearson = np.load(RUN / "03_group_pearson.npy", mmap_mode="r")
# affinity = np.load(RUN / "03_group_affinity.npy", mmap_mode="r")
# eigenvalues = np.load(RUN / "04_group_eigenvalues.npy").ravel()
#
# image = nib.load(RUN / "04_group_G1_G3.dscalar.nii")
# brain = image.header.get_axis(1)
# names = list(image.header.get_axis(0).name)
# g_names = ["G1", "G2", "G3"]
# g = image.get_fdata(dtype=np.float32)[
#     [names.index(name) for name in g_names]
# ].T
#
# # 核对顶点顺序，读取每个顶点的 BNA 亚区标签。
# with (RUN / "01_cingulate_vertices.csv").open(
#     encoding="utf-8-sig", newline=""
# ) as file:
#     rows = sorted(csv.DictReader(file), key=lambda row: int(row["matrix_index"]))
#
# csv_keys = [(row["hemisphere"], int(row["vertex_id"])) for row in rows]
# cifti_keys = [
#     (structure.rsplit("_", 1)[-1][0], int(vertex))
#     for structure, vertex in zip(brain.name, brain.vertex)
# ]
# if csv_keys != cifti_keys:
#     raise ValueError("顶点清单与梯度文件的顶点顺序不一致。")
# if pearson.shape[0] != len(rows) or affinity.shape != (len(rows), len(rows)):
#     raise ValueError("矩阵大小与扣带回顶点数不一致。")
# if not np.isfinite(g).all() or eigenvalues.size < 3:
#     raise ValueError("前三个梯度或特征值不完整。")
#
# labels = np.array([int(row["BNA_label"]) for row in rows])
# roi_ids, roi_color_ids = np.unique(labels, return_inverse=True)
#
# # 大矩阵按相邻格子分块平均，仅用于整幅热图显示。
# def display_blocks(matrix, max_rows=450, max_cols=1000):
#     n_rows, n_cols = matrix.shape
#     row_step = int(np.ceil(n_rows / max_rows))
#     col_step = int(np.ceil(n_cols / max_cols))
#     row_edges = np.r_[np.arange(0, n_rows, row_step), n_rows]
#     col_edges = np.r_[np.arange(0, n_cols, col_step), n_cols]
#     pixels = np.full((len(row_edges) - 1, len(col_edges) - 1), np.nan)
#
#     for i, (start, stop) in enumerate(zip(row_edges[:-1], row_edges[1:])):
#         block = matrix[start:stop]
#         finite = np.isfinite(block)
#         sums = np.where(finite, block, 0).sum(axis=0, dtype=np.float64)
#         counts = finite.sum(axis=0)
#         totals = np.add.reduceat(sums, col_edges[:-1])
#         n = np.add.reduceat(counts, col_edges[:-1])
#         np.divide(totals, n, out=pixels[i], where=n > 0)
#
#     return row_edges, col_edges, pixels
#
# def plot_matrix(matrix, filename, title, xlabel, signed):
#     row_edges, col_edges, pixels = display_blocks(matrix)
#     values = pixels[np.isfinite(pixels)]
#     if values.size == 0:
#         raise ValueError(f"{title} 没有可绘制的有限数值。")
#
#     if signed:
#         limit = float(np.percentile(np.abs(values), 99)) or 1.0
#         vmin, vmax, cmap = -limit, limit, "RdBu_r"
#         bar_label = "Pearson r (display block mean)"
#     else:
#         vmin, vmax = np.percentile(values, [1, 99])
#         if vmin == vmax:
#             vmin, vmax = 0, 1
#         cmap = "viridis"
#         bar_label = "Affinity (display block mean)"
#
#     fig, ax = plt.subplots(figsize=(11, 6), layout="constrained")
#     heat = ax.pcolormesh(
#         col_edges - 0.5, row_edges - 0.5, pixels,
#         cmap=cmap, vmin=vmin, vmax=vmax, shading="flat",
#     )
#     ax.invert_yaxis()
#     ax.set_xlabel(xlabel)
#     ax.set_ylabel("Cingulate vertex index")
#     ax.set_title(f"{title} | {matrix.shape[0]:,} x {matrix.shape[1]:,}")
#     fig.colorbar(heat, ax=ax, label=bar_label, extend="both")
#     fig.savefig(FIGURES / filename, dpi=200, facecolor="white")
#
#
# # 图 1：组 Pearson 连接矩阵。
# print("绘制 Pearson 矩阵……", flush=True)
# plot_matrix(
#     pearson, "01_group_pearson.png", "Group Pearson connectivity",
#     "Outside-cortex vertex index", signed=True,
# )
#
# # 图 2：扣带回顶点之间的亲和矩阵。
# print("绘制亲和矩阵……", flush=True)
# plot_matrix(
#     affinity, "02_group_affinity.png", "Cingulate connectivity-profile affinity",
#     "Cingulate vertex index", signed=False,
# )
#
# # 图 3：三维降维散点图，旁边显示前三个特征值。
# print("绘制三维降维散点图……", flush=True)
# fig = plt.figure(figsize=(12, 6), layout="constrained")
# grid = fig.add_gridspec(1, 2, width_ratios=[1.8, 1])
# ax = fig.add_subplot(grid[0, 0], projection="3d")
#
# cmap = ListedColormap(plt.get_cmap("tab20").colors[:len(roi_ids)])
# norm = BoundaryNorm(np.arange(len(roi_ids) + 1) - 0.5, cmap.N)
#
# points = ax.scatter(
#     g[:, 0], g[:, 1], g[:, 2],
#     c=roi_color_ids, cmap=cmap, norm=norm,
#     s=9, alpha=0.8, linewidths=0, depthshade=False,
# )
# ax.set_xlabel("G1", labelpad=8)
# ax.set_ylabel("G2", labelpad=8)
# ax.set_zlabel("G3", labelpad=8)
# ax.set_title("Each point is one cingulate vertex")
# ax.view_init(elev=22, azim=40)
#
# bar = fig.colorbar(
#     points, ax=ax, ticks=np.arange(len(roi_ids)),
#     shrink=0.75, pad=0.08,
# )
# bar.set_ticklabels([str(roi) for roi in roi_ids])
# bar.set_label("Brainnetome label")
# bar.ax.tick_params(labelsize=8)
#
# scree = fig.add_subplot(grid[0, 1])
# scree.plot([1, 2, 3], eigenvalues[:3], "o-", color="#2166ac")
# scree.set_xticks([1, 2, 3], g_names)
# scree.set_ylabel("Diffusion eigenvalue")
# scree.set_title("Scree plot")
# scree.grid(axis="y", alpha=0.2)
#
# fig.suptitle("MCAD group cingulate embedding G1–G3")
# fig.savefig(FIGURES / "03_group_embedding_3D.png", dpi=220, facecolor="white")
#
# # 图 4：G1–G3 双侧扣带回内侧面。
# print("绘制扣带回梯度表面图……", flush=True)
# models = {
#     structure: (columns, model)
#     for structure, columns, model in brain.iter_structures()
# }
# fig = plt.figure(figsize=(10, 8), layout="constrained")
# grid = fig.add_gridspec(3, 3, width_ratios=[1, 1, 0.045])
#
# for row, name in enumerate(g_names):
#     scores = g[:, row]
#     limit = float(np.max(np.abs(scores))) or 1.0
#
#     for col, (side, hemi) in enumerate((("L", "left"), ("R", "right"))):
#         structure = f"CIFTI_STRUCTURE_CORTEX_{hemi.upper()}"
#         columns, model = models[structure]
#         mesh = SURF / f"tpl-fsLR_den-32k_hemi-{side}_midthickness.surf.gii"
#
#         surface_scores = np.full(brain.nvertices[structure], np.nan)
#         surface_scores[model.vertex] = scores[columns]
#
#         ax = fig.add_subplot(grid[row, col], projection="3d")
#         plot_surf_stat_map(
#             str(mesh), surface_scores,
#             hemi=hemi, view="medial",
#             cmap="RdBu_r", vmin=-limit, vmax=limit,
#             threshold=None, colorbar=False,
#             axes=ax, figure=fig, title=f"{name} | {hemi} medial",
#         )
#
#     cax = fig.add_subplot(grid[row, 2])
#     scale = plt.cm.ScalarMappable(norm=Normalize(-limit, limit), cmap="RdBu_r")
#     fig.colorbar(scale, cax=cax, ticks=[-limit, 0, limit], format="%.3g")
#
# fig.suptitle("MCAD group cingulate gradients G1–G3")
# fig.savefig(FIGURES / "04_group_G1_G3_medial.png", dpi=220, facecolor="white")
#
# print(f"四张图已保存：{FIGURES}")
# plt.show()
#