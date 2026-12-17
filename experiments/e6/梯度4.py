
import csv
import json
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import brainspace
import nibabel as nib
import numpy as np

# 修改 1：使用 Li 代码调用的 mapalign 计算扩散映射。
from mapalign import embed

# 亲和矩阵及固定参考对齐仍使用 BrainSpace。
from brainspace.gradient.kernels import compute_affinity
from brainspace.gradient.alignment import procrustes

from nibabel.cifti2 import BrainModelAxis, ScalarAxis, SeriesAxis
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import ArpackNoConvergence


# ============================================================
# 第 1 步：路径、参数与被试名单
# ============================================================

CLEAN = Path(r"example/data\fMRI\MCAD\MCAD_clean")
COHORT = Path(
    r"example/data\data_nii\fMRI\MCAD_info_809_fmriprep_withTIV_ts_length_new.csv"
)
ATLAS = Path(r"example/local\iwen codex\codex_gradient")
ROOT = Path(r"example/project\result\e6\梯度\result_test1")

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
    header = nib.Cifti2Header.from_axes(
        (ScalarAxis(names), brain_axis)
    )
    image = nib.Cifti2Image(
        np.asarray(values, dtype=np.float32), header
    )
    image.nifti_header.set_intent("ConnDenseScalar")
    nib.save(image, path)


# 修改 2：组与个体共用 mapalign 扩散映射调用。
# 没有按最大绝对值确定正号，也没有人为乘 -1。
def fit_mapalign(affinity):
    affinity = np.asarray(affinity, dtype=np.float64)

    if affinity.ndim != 2 or affinity.shape[0] != affinity.shape[1]:
        raise ValueError("亲和矩阵必须是方阵。")
    if affinity.shape[0] <= N_GRADIENTS + 2:
        raise ValueError("亲和矩阵顶点数不足。")
    if not np.isfinite(affinity).all():
        raise ValueError("亲和矩阵含 NaN 或 Inf。")
    if np.any(affinity < 0):
        raise ValueError("扩散映射的亲和矩阵不能包含负值。")
    if not np.allclose(affinity, affinity.T, rtol=1e-7, atol=1e-10):
        raise ValueError("亲和矩阵不对称。")

    # 在外部完成图连通性检查，避免部分 mapalign 版本
    # 调用旧版 sklearn 私有模块产生兼容性错误。
    n_components_graph = connected_components(
        csr_matrix(affinity > 0),
        directed=False,
        return_labels=False,
    )
    if n_components_graph != 1:
        raise ValueError(
            f"亲和矩阵不连通，包含 {n_components_graph} 个连通分量。"
        )

    # 核心采用 Li 的 mapalign 调用。
    # skip_checks=True 仅因上面已完成输入和连通性检查。
    gradients, res = embed.compute_diffusion_map(
        affinity,
        n_components=N_GRADIENTS,
        alpha=ALPHA,
        return_result=True,
        skip_checks=True,
    )

    gradients = np.asarray(gradients, dtype=np.float64)
    eigenvalues = np.asarray(res["lambdas"], dtype=np.float64)

    expected = (affinity.shape[0], N_GRADIENTS)
    if gradients.shape != expected:
        raise ValueError(f"梯度维度异常：{gradients.shape}")
    if not np.isfinite(gradients).all():
        raise ValueError("梯度包含 NaN 或 Inf。")
    if not np.isfinite(eigenvalues).all():
        raise ValueError("特征值包含 NaN 或 Inf。")

    return gradients, eigenvalues


with COHORT.open(encoding="utf-8-sig", newline="") as file:
    reader = csv.DictReader(file)
    if "sub" not in (reader.fieldnames or []):
        raise ValueError("被试名单缺少 sub 列。")

    candidates = [
        (
            (row["sub"] or "").strip(),
            (row.get("mean-FD") or "").strip(),
        )
        for row in reader
    ]

# # ============================================================
# # 测试模式：仅使用名单中的前 25 个被试
# # 必须放在读取 candidates 之后、生成 subject_ids 和 OUT 之前
# # ============================================================
#
# TEST_N = 5
#
# # 保存完整名单人数，方便核对。
# total_candidates = len(candidates)
#
# # 按 CSV 原有顺序选择前 25 人，不随机抽样。
# candidates = candidates[:TEST_N]
#
# if not candidates:
#     raise ValueError("被试名单为空，无法测试。")
#
# # 单独保存测试结果。
# ROOT = Path(
#     r"example/project\result\e6\梯度\result_3\test_25"
# )
#
# print(f"完整名单：{total_candidates} 人")
# print(f"本次测试：{len(candidates)} 人")
# print("测试被试：")
# for number, (subject, _) in enumerate(candidates, start=1):
#     print(f"  {number:02d}. {subject}")
#
# print(f"测试结果根目录：{ROOT}", flush=True)
# # ============================================================

subject_ids = [subject for subject, _ in candidates]
if not subject_ids or any(not subject for subject in subject_ids):
    raise ValueError("被试名单为空，或包含空白被试 ID。")
if len(set(subject_ids)) != len(subject_ids):
    raise ValueError("被试名单有重复 ID。")

OUT = ROOT / f"mapalign_G1_G3_{datetime.now():%Y%m%d_%H%M%S_%f}"
OUT.mkdir(parents=True, exist_ok=False)

settings = {
    "brainspace_version": brainspace.__version__,
    "mapalign_version": version("mapalign"),
    "numpy_version": np.__version__,
    "scipy_version": version("scipy"),
    "embedding": "mapalign.embed.compute_diffusion_map",
    "reference_header": "sub-EXAMPLEA",
    "n_gradients": N_GRADIENTS,
    "alignment": "BrainSpace procrustes to fixed group reference",
    "alignment_dimensions": N_GRADIENTS,
    "kernel": KERNEL,
    "sparsity": SPARSITY,
    "alpha": ALPHA,
    "diffusion_time": 0,
    "manual_gradient_sign_flip": False,
    "tr_seconds": TR_SECONDS,
    "min_frames": MIN_FRAMES,
    "group_fc": "single concatenated timeline for all connections",
    "constant_series": "zero segment after centering",
    "affinity_order": "Fisher z, row sparsity, normalized angle",
}


def save_settings():
    (OUT / "00_settings.json").write_text(
        json.dumps(settings, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


save_settings()
print(f"第 1 步完成。候选被试 {len(candidates)} 人")
print(f"结果目录：{OUT}", flush=True)


# ============================================================
# 第 2 步：固定扣带回与区外皮层掩膜
# 与原代码相同，按半球和 fsLR 顶点 ID 匹配。
# ============================================================

def cortical_lookup(brain):
    if not isinstance(brain, BrainModelAxis):
        raise ValueError("CIFTI 缺少 BrainModelAxis。")

    lookup = np.full((2, N_MESH), -1, dtype=int)

    for structure, columns, model in brain.iter_structures():
        if structure in STRUCTURES:
            side = STRUCTURES.index(structure)

            if brain.nvertices[structure] != N_MESH:
                raise ValueError(
                    f"{structure} 的网格与 fsLR 32k 不匹配。"
                )

            lookup[side, model.vertex] = np.arange(len(brain))[columns]

    if np.any(np.all(lookup < 0, axis=1)):
        raise ValueError("CIFTI 缺少一侧皮层。")

    return lookup


ref_brain = nib.load(cifti_path("sub-EXAMPLEA")).header.get_axis(1)
ref_lookup = cortical_lookup(ref_brain)

atlas_labels = np.zeros_like(ref_lookup)

for side, hemi in enumerate(HEMISPHERES):
    atlas_image = nib.load(
        ATLAS / f"Fan_2016.32k.{hemi}.label.gii"
    )
    expected_hemi = ("CortexLeft", "CortexRight")[side]

    if atlas_image.meta.get("AnatomicalStructurePrimary") != expected_hemi:
        raise ValueError(f"{hemi} 图谱的半球信息不匹配。")

    keys = np.asarray(atlas_image.agg_data(), dtype=int)
    if keys.shape != (N_MESH,):
        raise ValueError(f"{hemi} 图谱的顶点数不匹配。")

    # 沿用你已使用的 Fan_2016 半球标签映射。
    # 半球标签 88–94 对应双侧 BNA 175–188。
    in_cingulate = np.isin(keys, np.arange(88, 95))
    atlas_labels[side, in_cingulate] = (
        2 * keys[in_cingulate] - (side == 0)
    )

source = np.where((ref_lookup >= 0) & (atlas_labels > 0))
target = np.where((ref_lookup >= 0) & (atlas_labels == 0))

labels = atlas_labels[source]
N_SOURCE = len(source[0])
N_TARGET = len(target[0])

if set(labels) != set(ROI_IDS) or N_TARGET < 10:
    raise ValueError("固定掩膜缺少扣带回亚区或区外皮层顶点。")

for name, indices in (
    ("cingulate", source),
    ("outside_cortex", target),
):
    mask = np.zeros((1, len(ref_brain)), dtype=np.float32)
    mask[0, ref_lookup[indices]] = 1

    save_dscalar(
        OUT / f"01_{name}_mask.dscalar.nii",
        mask,
        [name],
        ref_brain,
    )

    write_csv(
        OUT / f"01_{name}_vertices.csv",
        ["matrix_index", "hemisphere", "vertex_id", "BNA_label"],
        (
            (
                i,
                HEMISPHERES[side],
                vertex,
                atlas_labels[side, vertex] or "",
            )
            for i, (side, vertex) in enumerate(zip(*indices))
        ),
    )

source_axis = ref_brain[ref_lookup[source]]

print(
    f"第 2 步完成。固定连接矩阵：{N_SOURCE} × {N_TARGET}",
    flush=True,
)


# ============================================================
# 第 3 步：逐人标准化，累计拼接时间轴上的组 Pearson
# 保留原来的常量时序处理与有效顶点记录。
# ============================================================

def standardize_columns(data, subject, region):
    if not np.isfinite(data).all():
        raise FloatingPointError(
            f"{subject} 的{region} BOLD 时序含 NaN 或 Inf。"
        )

    data -= data.mean(axis=0, dtype=np.float64).astype(np.float32)
    sum_squares = np.einsum(
        "ij,ij->j", data, data, dtype=np.float64
    )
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
    source_cols = lookup[source]
    target_cols = lookup[target]

    if np.any(source_cols < 0) or np.any(target_cols < 0):
        raise ValueError("CIFTI 缺少固定掩膜中的顶点列。")

    raw = np.asarray(image.dataobj, dtype=np.float32)

    x, valid_x = standardize_columns(
        np.ascontiguousarray(raw[:, source_cols]),
        subject,
        "扣带回",
    )
    y, valid_y = standardize_columns(
        np.ascontiguousarray(raw[:, target_cols]),
        subject,
        "区外皮层",
    )

    return x, y, valid_x, valid_y


cross_sum = np.zeros((N_SOURCE, N_TARGET), dtype=np.float64)
sum_x = np.zeros(N_SOURCE, dtype=np.float64)
sum_y = np.zeros(N_TARGET, dtype=np.float64)
ss_x = np.zeros(N_SOURCE, dtype=np.float64)
ss_y = np.zeros(N_TARGET, dtype=np.float64)

included = []
frames = []
source_flags = []
target_flags = []
total_frames = 0

with (OUT / "02_subject_qc.csv").open(
    "w", encoding="utf-8-sig", newline=""
) as file:
    writer = csv.writer(file)
    writer.writerow([
        "subject", "status", "reason", "frames", "mean_fd_mm",
        "valid_outside_vertices",
        *[f"valid_BNA_{roi}" for roi in ROI_IDS],
    ])

    for i, (subject, fd) in enumerate(candidates, 1):
        try:
            x, y, valid_x, valid_y = read_subject(subject)
        except (OSError, ValueError, nib.filebasedimages.ImageFileError) as error:
            writer.writerow([
                subject, "excluded", str(error), "", fd, "",
                *([""] * len(ROI_IDS)),
            ])
            continue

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
            subject, "included", "", len(x), fd,
            int(valid_y.sum()), *coverage,
        ])

        del x, y

        if i == 1 or i % 25 == 0 or i == len(candidates):
            file.flush()
            print(
                f"组连接累计：{i}/{len(candidates)}，"
                f"已纳入 {len(included)} 人",
                flush=True,
            )

if len(included) < 2:
    raise ValueError("纳入人数少于 2，请查看 02_subject_qc.csv。")

write_csv(
    OUT / "02_included_subjects.csv",
    ["subject", "frames"],
    zip(included, frames),
)

source_flags = np.asarray(source_flags, dtype=bool)
target_flags = np.asarray(target_flags, dtype=bool)

np.savez_compressed(
    OUT / "02_valid_vertex_flags.npz",
    subjects=np.asarray(included),
    cingulate=source_flags,
    outside=target_flags,
)

energy_x = ss_x - sum_x**2 / total_frames
energy_y = ss_y - sum_y**2 / total_frames

if np.any(energy_x <= 0) or np.any(energy_y <= 0):
    raise ValueError(
        f"整条组拼接时序仍然恒定的顶点："
        f"扣带回 {np.count_nonzero(energy_x <= 0)} 个，"
        f"区外皮层 {np.count_nonzero(energy_y <= 0)} 个。"
    )

norm_x = np.sqrt(energy_x)
norm_y = np.sqrt(energy_y)

pearson_path = OUT / "03_group_pearson.npy"
group_r = np.lib.format.open_memmap(
    pearson_path,
    mode="w+",
    dtype=np.float32,
    shape=(N_SOURCE, N_TARGET),
)

for rows in blocks(N_SOURCE):
    numerator = (
        cross_sum[rows]
        - sum_x[rows, None] * sum_y[None, :] / total_frames
    )
    denominator = norm_x[rows, None] * norm_y[None, :]
    group_r[rows] = np.clip(numerator / denominator, -1, 1)

group_r.flush()
del group_r, cross_sum

settings["n_included"] = len(included)
settings["total_group_frames"] = total_frames
settings["n_source"] = N_SOURCE
settings["n_target"] = N_TARGET
save_settings()

print(
    f"第 3 步完成。纳入 {len(included)} 人，"
    f"组时序共 {total_frames} 帧。",
    flush=True,
)


# ============================================================
# 第 4 步：Fisher z → 亲和矩阵 → mapalign 组 G1–G3
# ============================================================

def fisher_transform(pearson, *, copy):
    z = (
        np.array(pearson, dtype=np.float32, copy=True)
        if copy else pearson
    )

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

group_affinity = compute_affinity(
    group_z,
    kernel=KERNEL,
    sparsity=SPARSITY,
)
del group_z

np.save(
    OUT / "03_group_affinity.npy",
    group_affinity.astype(np.float32),
)

# 修改 3：组梯度改为 mapalign，不再调用 GradientMaps。
print("mapalign 正在计算组 G1–G3……", flush=True)

reference, group_eigenvalues = fit_mapalign(group_affinity)
del group_affinity

# 保存原始输出，没有手动翻转符号。
np.save(OUT / "04_group_vertex_G1_G3.npy", reference)
np.save(OUT / "04_group_eigenvalues.npy", group_eigenvalues)

save_dscalar(
    OUT / "04_group_G1_G3.dscalar.nii",
    reference.T,
    G_NAMES,
    source_axis,
)

group_roi, group_counts = roi_summary(reference)
write_csv(
    OUT / "04_group_roi_G1_G3.csv",
    ["BNA_label", "n_vertices", *G_NAMES],
    (
        [roi, count, *scores]
        for roi, count, scores in zip(
            ROI_IDS, group_counts, group_roi
        )
    ),
)

print(
    f"第 4 步完成。组梯度形状：{reference.shape}",
    flush=True,
)


# ============================================================
# 第 5 步：个体 mapalign 梯度 → 固定参考对齐 → 亚区均值
# ============================================================

def component_correlations(first, second):
    values = []
    for j in range(N_GRADIENTS):
        a = first[:, j]
        b = second[:, j]
        if np.std(a) == 0 or np.std(b) == 0:
            values.append(np.nan)
        else:
            values.append(float(np.corrcoef(a, b)[0, 1]))
    return values


aligned = np.lib.format.open_memmap(
    OUT / "05_aligned_vertex_G1_G3.npy",
    mode="w+",
    dtype=np.float32,
    shape=(len(included), N_SOURCE, N_GRADIENTS),
)
aligned[:] = np.nan

# 新增保存对齐前结果，便于检查对齐造成的变化。
unaligned = np.lib.format.open_memmap(
    OUT / "05_unaligned_vertex_G1_G3.npy",
    mode="w+",
    dtype=np.float32,
    shape=(len(included), N_SOURCE, N_GRADIENTS),
)
unaligned[:] = np.nan

individual_eigenvalues = np.full(
    (len(included), N_GRADIENTS), np.nan
)

feature_rows = []
coverage_rows = []
alignment_rows = []

for i, subject in enumerate(included):
    status, reason, n_align = "ok", "", 0
    before = [np.nan] * N_GRADIENTS
    after = [np.nan] * N_GRADIENTS

    try:
        x, y, valid_x, valid_y = read_subject(subject)

        if (
            len(x) != frames[i]
            or not np.array_equal(valid_x, source_flags[i])
            or not np.array_equal(valid_y, target_flags[i])
        ):
            raise ValueError(
                "当前时序的帧数或有效顶点与组计算时不一致。"
            )

        source_ids = np.flatnonzero(valid_x)

        if len(source_ids) < N_GRADIENTS + 3 or valid_y.sum() < 10:
            raise ValueError("有效顶点不足，无法计算个体梯度。")

        # 沿用原来的个体计算方式。
        person_r = x[:, valid_x].T @ y[:, valid_y]
        person_r /= len(x)
        del x, y

        person_z = fisher_transform(person_r, copy=False)

        # 修改 4：显式生成个体亲和矩阵，再用 mapalign。
        person_affinity = compute_affinity(
            person_z,
            kernel=KERNEL,
            sparsity=SPARSITY,
        )
        del person_z, person_r

        personal, person_eigenvalues = fit_mapalign(person_affinity)
        del person_affinity

        unaligned[i, source_ids] = personal
        individual_eigenvalues[i] = person_eigenvalues[:N_GRADIENTS]

        template = reference[source_ids]
        n_align = len(source_ids)

        if np.linalg.matrix_rank(personal.T @ template) < N_GRADIENTS:
            raise ValueError("三维 Procrustes 的矩阵秩不足。")

        before = component_correlations(personal, template)

        # 保留原来的固定组参考对齐。
        # 对齐允许旋转或反射，但没有按脑区高低手动翻号。
        mapped = procrustes(personal, template)

        after = component_correlations(mapped, template)
        aligned[i, source_ids] = mapped

    except (
        OSError,
        ValueError,
        FloatingPointError,
        np.linalg.LinAlgError,
        ArpackNoConvergence,
        nib.filebasedimages.ImageFileError,
    ) as error:
        status, reason = "failed", str(error)
        print(
            f"{subject} 个体梯度未完成：{reason}",
            flush=True,
        )

    means, counts = roi_summary(aligned[i])
    feature_rows.append([subject, *means.ravel()])
    coverage_rows.append([subject, *counts])
    alignment_rows.append([
        subject, status, reason, n_align, *before, *after,
    ])

    if i == 0 or (i + 1) % 10 == 0 or i + 1 == len(included):
        aligned.flush()
        unaligned.flush()
        print(
            f"个体梯度：{i + 1}/{len(included)}",
            flush=True,
        )

aligned.flush()
unaligned.flush()

np.save(
    OUT / "05_individual_eigenvalues.npy",
    individual_eigenvalues,
)

write_csv(
    OUT / "05_individual_roi_G1_G3.csv",
    [
        "subject",
        *[
            f"BNA_{roi}_{g}"
            for roi in ROI_IDS
            for g in G_NAMES
        ],
    ],
    feature_rows,
)

write_csv(
    OUT / "05_roi_vertices_used.csv",
    ["subject", *[f"BNA_{roi}" for roi in ROI_IDS]],
    coverage_rows,
)

write_csv(
    OUT / "05_alignment_qc.csv",
    [
        "subject", "status", "reason", "n_alignment_vertices",
        *[f"{g}_r_before" for g in G_NAMES],
        *[f"{g}_r_after" for g in G_NAMES],
    ],
    alignment_rows,
)

n_ok = sum(row[1] == "ok" for row in alignment_rows)
settings["n_individual_success"] = n_ok
save_settings()

print(f"全部完成。个体对齐成功 {n_ok}/{len(included)} 人。")
print(f"结果目录：{OUT}")

# ============================================================
# 第 6 步：读取已保存结果并绘图
# 不重新计算连接、亲和矩阵或梯度。
# 不翻转梯度符号。
# ============================================================

import csv
from pathlib import Path

import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt

from matplotlib.colors import BoundaryNorm, ListedColormap, Normalize
from nilearn.plotting import plot_surf_stat_map


# 接在计算代码后运行时，自动使用本次 OUT。
RUN = Path(OUT)

# 如果以后只想重新画图：
# 单独运行这一整段，并把上面的 RUN = Path(OUT) 改成实际结果路径。
# 例如：
# RUN = Path(r"example/local\mapalign_G1_G3_实际时间戳")

SURF = Path(r"example/local\iwen codex\codex_gradient")
FIGURES = RUN / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

# True：保存后显示图片。
# False：只保存，不弹出图片窗口。
SHOW_FIGURES = True

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "savefig.facecolor": "white",
})

print(f"读取结果：{RUN}", flush=True)


# ------------------------------------------------------------
# 6.1 读取矩阵、组梯度、特征值和顶点清单
# ------------------------------------------------------------

required_files = [
    "03_group_pearson.npy",
    "03_group_affinity.npy",
    "04_group_G1_G3.dscalar.nii",
    "04_group_eigenvalues.npy",
    "01_cingulate_vertices.csv",
]

for filename in required_files:
    if not (RUN / filename).is_file():
        raise FileNotFoundError(f"缺少绘图文件：{RUN / filename}")

pearson_plot = np.load(
    RUN / "03_group_pearson.npy",
    mmap_mode="r",
)
affinity_plot = np.load(
    RUN / "03_group_affinity.npy",
    mmap_mode="r",
)

gradient_img = nib.load(RUN / "04_group_G1_G3.dscalar.nii")
gradient_brain = gradient_img.header.get_axis(1)

# CIFTI 保存的是“梯度 × 顶点”，转成“顶点 × 梯度”。
gradient_scores = np.asarray(
    gradient_img.dataobj, dtype=np.float64
).T

eigenvalues_plot = np.asarray(
    np.load(RUN / "04_group_eigenvalues.npy"),
    dtype=np.float64,
).reshape(-1)

with (RUN / "01_cingulate_vertices.csv").open(
    encoding="utf-8-sig", newline=""
) as file:
    vertex_rows = list(csv.DictReader(file))

if gradient_scores.ndim != 2 or gradient_scores.shape[1] < 3:
    raise ValueError("保存的组梯度不足三个。")

gradient_scores = gradient_scores[:, :3]
plot_names = ["G1", "G2", "G3"]

if not np.isfinite(gradient_scores).all():
    raise ValueError("组梯度包含 NaN 或 Inf，停止绘图。")

if len(eigenvalues_plot) < 3:
    raise ValueError("保存的特征值不足三个。")

if not np.isfinite(eigenvalues_plot[:3]).all():
    raise ValueError("特征值包含 NaN 或 Inf。")

n_plot_vertices = gradient_scores.shape[0]

if len(vertex_rows) != n_plot_vertices:
    raise ValueError("顶点清单长度和组梯度顶点数不一致。")

if pearson_plot.shape[0] != n_plot_vertices:
    raise ValueError("Pearson 矩阵行数和梯度顶点数不一致。")

if affinity_plot.shape != (n_plot_vertices, n_plot_vertices):
    raise ValueError("亲和矩阵形状和梯度顶点数不一致。")

# 核对 CSV 行顺序，避免标签颜色与梯度顶点错配。
matrix_indices = [int(row["matrix_index"]) for row in vertex_rows]
if matrix_indices != list(range(n_plot_vertices)):
    raise ValueError("顶点 CSV 的 matrix_index 顺序异常。")

csv_vertex_keys = [
    (row["hemisphere"], int(row["vertex_id"]))
    for row in vertex_rows
]

structure_to_hemi = {
    "CIFTI_STRUCTURE_CORTEX_LEFT": "L",
    "CIFTI_STRUCTURE_CORTEX_RIGHT": "R",
}

cifti_vertex_keys = [
    (structure_to_hemi.get(str(structure), "?"), int(vertex))
    for structure, vertex in zip(
        gradient_brain.name,
        gradient_brain.vertex,
    )
]

if csv_vertex_keys != cifti_vertex_keys:
    raise ValueError("顶点 CSV 和梯度 CIFTI 的半球/顶点顺序不一致。")

plot_labels = np.array(
    [int(row["BNA_label"]) for row in vertex_rows],
    dtype=int,
)
plot_roi_ids = np.array(sorted(np.unique(plot_labels)))

if not np.array_equal(plot_roi_ids, np.arange(175, 189)):
    raise ValueError("绘图清单不是预期的 BNA 175–188 共 14 个亚区。")


def save_plot(fig, filename):
    path = FIGURES / filename
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    print(f"已保存：{path}", flush=True)
    if not SHOW_FIGURES:
        plt.close(fig)


# ------------------------------------------------------------
# 6.2 大矩阵分块均值，仅用于显示
# ------------------------------------------------------------

def matrix_block_mean(matrix, max_rows=500, max_cols=800):
    """
    把连续的矩阵行、列分组，计算每个矩形块的平均值。
    不更改原始文件，也不参与梯度计算。
    """
    nr, nc = matrix.shape
    display_rows = min(nr, max_rows)
    display_cols = min(nc, max_cols)

    row_edges = np.linspace(0, nr, display_rows + 1, dtype=int)
    col_edges = np.linspace(0, nc, display_cols + 1, dtype=int)

    reduced = np.empty(
        (display_rows, display_cols), dtype=np.float64
    )

    for i, (start, stop) in enumerate(
        zip(row_edges[:-1], row_edges[1:])
    ):
        block = np.asarray(matrix[start:stop], dtype=np.float64)

        if not np.isfinite(block).all():
            raise ValueError("待绘制矩阵包含 NaN 或 Inf。")

        # 先沿行累加，再按列区间累加。
        column_sums = block.sum(axis=0)
        totals = np.add.reduceat(column_sums, col_edges[:-1])

        counts = (stop - start) * np.diff(col_edges)
        reduced[i] = totals / counts

    return reduced


print("绘制组 Pearson 矩阵……", flush=True)
pearson_display = matrix_block_mean(pearson_plot)

fig, ax = plt.subplots(figsize=(11, 6))
im = ax.imshow(
    pearson_display,
    origin="upper",
    aspect="auto",
    interpolation="nearest",
    cmap="RdBu_r",
    vmin=-1,
    vmax=1,
    extent=(
        -0.5,
        pearson_plot.shape[1] - 0.5,
        pearson_plot.shape[0] - 0.5,
        -0.5,
    ),
)
ax.set_xlabel("Outside-cortex vertex index")
ax.set_ylabel("Cingulate vertex index")
ax.set_title(
    f"Group Pearson matrix: {pearson_plot.shape[0]} "
    f"x {pearson_plot.shape[1]}\n"
    "Display uses contiguous block means"
)
fig.colorbar(im, ax=ax, label="Mean Pearson r in display block")
fig.tight_layout()
save_plot(fig, "01_group_pearson.png")
del pearson_display


print("绘制组亲和矩阵……", flush=True)
affinity_display = matrix_block_mean(
    affinity_plot, max_rows=650, max_cols=650
)

fig, ax = plt.subplots(figsize=(8, 7))
im = ax.imshow(
    affinity_display,
    origin="upper",
    aspect="equal",
    interpolation="nearest",
    cmap="viridis",
    vmin=0,
    vmax=1,
    extent=(
        -0.5,
        n_plot_vertices - 0.5,
        n_plot_vertices - 0.5,
        -0.5,
    ),
)
ax.set_xlabel("Cingulate vertex index")
ax.set_ylabel("Cingulate vertex index")
ax.set_title(
    "Group normalized-angle affinity\n"
    "Display uses contiguous block means"
)
fig.colorbar(im, ax=ax, label="Mean affinity in display block")
fig.tight_layout()
save_plot(fig, "02_group_affinity.png")
del affinity_display


# ------------------------------------------------------------
# 6.3 离散亚区颜色
# ------------------------------------------------------------

roi_cmap = ListedColormap(
    plt.get_cmap("tab20")(np.linspace(0, 1, len(plot_roi_ids)))
)
roi_norm = BoundaryNorm(
    np.arange(174.5, 189.5, 1),
    roi_cmap.N,
)


# ------------------------------------------------------------
# 6.4 二维散点图和碎石图
# ------------------------------------------------------------

print("绘制二维散点图和碎石图……", flush=True)

fig, axes = plt.subplots(
    1, 3, figsize=(16, 4.8), layout="constrained"
)

for ax, second_axis in zip(axes[:2], [1, 2]):
    scatter = ax.scatter(
        gradient_scores[:, 0],
        gradient_scores[:, second_axis],
        c=plot_labels,
        cmap=roi_cmap,
        norm=roi_norm,
        s=6,
        alpha=0.85,
        linewidths=0,
    )
    ax.set_xlabel("G1")
    ax.set_ylabel(plot_names[second_axis])
    ax.set_title(f"G1 vs {plot_names[second_axis]}")
    ax.grid(alpha=0.18)

fig.colorbar(
    scatter,
    ax=list(axes[:2]),
    ticks=plot_roi_ids,
    label="Brainnetome label",
    fraction=0.025,
    pad=0.02,
)

axes[2].plot(
    [1, 2, 3],
    eigenvalues_plot[:3],
    "o-",
    color="#2166ac",
    linewidth=1.5,
)
axes[2].set_xticks([1, 2, 3])
axes[2].set_xticklabels(plot_names)
axes[2].set_ylabel("Multiscale diffusion weight")
axes[2].set_title("Scree plot: three computed components")
axes[2].grid(axis="y", alpha=0.2)

fig.suptitle("Group cingulate embedding")
save_plot(fig, "03_embedding_2D_scree.png")


# ------------------------------------------------------------
# 6.5 三维散点图
# 每个点对应一个扣带回顶点。
# ------------------------------------------------------------

print("绘制三维梯度散点图……", flush=True)

fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection="3d")

scatter = ax.scatter(
    gradient_scores[:, 0],
    gradient_scores[:, 1],
    gradient_scores[:, 2],
    c=plot_labels,
    cmap=roi_cmap,
    norm=roi_norm,
    s=7,
    alpha=0.85,
    linewidths=0,
    depthshade=False,
)

ax.set_xlabel("G1")
ax.set_ylabel("G2")
ax.set_zlabel("G3")
ax.set_title("Group cingulate embedding: G1-G2-G3")
ax.view_init(elev=22, azim=-60)

# 按三条轴的数据跨度设置绘图区比例。
# 不单独标准化任何一列梯度。
spans = np.ptp(gradient_scores, axis=0)
ax.set_box_aspect(np.maximum(spans, 1e-12))

fig.colorbar(
    scatter,
    ax=ax,
    ticks=plot_roi_ids,
    label="Brainnetome label",
    shrink=0.7,
    pad=0.1,
)
save_plot(fig, "04_embedding_3D.png")


# ------------------------------------------------------------
# 6.6 G1-G3 双侧脑表面内侧面
# 按 CIFTI 顶点 ID 写回原生 fsLR 32k 网格。
# 不改变符号，不取绝对值，不进行额外平滑。
# ------------------------------------------------------------

print("绘制 G1-G3 脑表面图……", flush=True)

surface_models = {
    str(structure): (columns, model)
    for structure, columns, model in gradient_brain.iter_structures()
}

surface_inputs = []

for side, hemi in (("L", "left"), ("R", "right")):
    structure = f"CIFTI_STRUCTURE_CORTEX_{hemi.upper()}"
    mesh_path = (
        SURF / f"tpl-fsLR_den-32k_hemi-{side}_midthickness.surf.gii"
    )

    if not mesh_path.is_file():
        raise FileNotFoundError(f"缺少脑表面网格：{mesh_path}")
    if structure not in surface_models:
        raise ValueError(f"梯度 CIFTI 缺少 {structure}")

    n_vertices = int(gradient_brain.nvertices[structure])
    mesh_image = nib.load(mesh_path)
    pointsets = mesh_image.get_arrays_from_intent("NIFTI_INTENT_POINTSET")

    if len(pointsets) != 1 or len(pointsets[0].data) != n_vertices:
        raise ValueError(f"{side} 表面网格顶点数与 CIFTI 不一致。")

    columns, model = surface_models[structure]
    surface_inputs.append(
        (side, hemi, mesh_path, n_vertices, columns, model)
    )

fig = plt.figure(figsize=(12, 11), layout="constrained")
grid = fig.add_gridspec(
    3, 3,
    width_ratios=[1, 1, 0.045],
)

for row, name in enumerate(plot_names):
    scores = gradient_scores[:, row]

    # 绝对值只用于确定对称色条范围，不修改梯度分数。
    limit = float(np.max(np.abs(scores)))
    if limit == 0:
        limit = 1.0

    for col, (
        side, hemi, mesh_path, n_vertices, columns, model
    ) in enumerate(surface_inputs):

        surface_scores = np.full(n_vertices, np.nan)
        surface_scores[model.vertex] = scores[columns]

        ax = fig.add_subplot(grid[row, col], projection="3d")

        plot_surf_stat_map(
            str(mesh_path),
            surface_scores,
            hemi=hemi,
            view="medial",
            engine="matplotlib",
            cmap="RdBu_r",
            vmin=-limit,
            vmax=limit,
            symmetric_cbar=True,
            threshold=None,
            colorbar=False,
            axes=ax,
            figure=fig,
            title=f"{name} | {hemi} medial",
        )

    cax = fig.add_subplot(grid[row, 2])
    scale = plt.cm.ScalarMappable(
        norm=Normalize(vmin=-limit, vmax=limit),
        cmap="RdBu_r",
    )
    fig.colorbar(
        scale,
        cax=cax,
        ticks=[-limit, 0, limit],
        format="%.3g",
        label=name,
    )

fig.suptitle("Group cingulate gradients: original mapalign orientation")
save_plot(fig, "05_group_G1_G3_medial.png")


# ------------------------------------------------------------
# 6.7 14 个亚区的组梯度均值
# 这里只对已保存的组梯度求均值，不重新提取梯度。
# ------------------------------------------------------------

roi_means_plot = np.vstack([
    gradient_scores[plot_labels == roi].mean(axis=0)
    for roi in plot_roi_ids
])

fig, axes = plt.subplots(
    1, 3,
    figsize=(10, 7),
    layout="constrained",
    sharey=True,
)

for j, ax in enumerate(axes):
    values = roi_means_plot[:, j:j + 1]
    limit = float(np.max(np.abs(values))) or 1.0

    im = ax.imshow(
        values,
        cmap="RdBu_r",
        vmin=-limit,
        vmax=limit,
        aspect="auto",
        interpolation="nearest",
    )

    ax.set_xticks([0])
    ax.set_xticklabels([plot_names[j]])
    ax.set_yticks(np.arange(len(plot_roi_ids)))
    ax.set_yticklabels([f"BNA {roi}" for roi in plot_roi_ids])
    ax.set_title(f"{plot_names[j]} ROI means")

    for i, value in enumerate(values[:, 0]):
        text_color = "white" if abs(value) > 0.65 * limit else "black"
        ax.text(
            0, i, f"{value:.3f}",
            ha="center", va="center",
            color=text_color, fontsize=9,
        )

    fig.colorbar(im, ax=ax, shrink=0.8, label="Gradient score")

fig.suptitle("Group mean gradient score within each cingulate ROI")
save_plot(fig, "06_group_roi_scores.png")

# 释放大矩阵的只读映射。
del pearson_plot, affinity_plot

print("\n绘图完成。")
print(f"全部图片保存在：{FIGURES}")

if SHOW_FIGURES:
    plt.show()