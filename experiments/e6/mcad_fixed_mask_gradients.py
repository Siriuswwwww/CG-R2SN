import csv
import json
from datetime import datetime
from pathlib import Path

import nibabel as nib
import numpy as np
from brainspace.gradient.alignment import procrustes
from brainspace.gradient.embedding import diffusion_mapping
from brainspace.gradient.utils import dominant_set
from nibabel.cifti2 import BrainModelAxis, ScalarAxis


CLEAN = Path(r"example/data\fMRI\MCAD\MCAD_clean")
COHORT = Path(r"example/data\data_nii\fMRI\MCAD_info_809_fmriprep_withTIV_ts_length_new.csv")
ATLAS = Path(r"example/local\iwen codex\codex_gradient")
RESULT = Path(r"example/project\result\e6\梯度\result_2")
REFERENCE_SUBJECT = "sub-EXAMPLEA"  # 只用它的 CIFTI 头部确定固定网格
MAX_SUBJECTS = None             # 例如改为 5，可先试跑名单前 5 人
MIN_FRAMES = 170
EXPECTED_TR = 2.0
MAX_MEAN_FD = None              # 如需按平均 FD 排除被试，填写 mm 阈值
N_GRADIENTS = 5
ALPHA = 0.5
TOP_FRACTION = 0.10
BLOCK = 64
N_MESH = 32492
ROI_IDS = tuple(range(175, 189))
GRADIENTS = [f"G{i}" for i in range(1, N_GRADIENTS + 1)]
HEMISPHERES = ("L", "R")
STRUCTURES = ("CIFTI_STRUCTURE_CORTEX_LEFT", "CIFTI_STRUCTURE_CORTEX_RIGHT")


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def cohort_rows():
    with COHORT.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if "sub" not in (reader.fieldnames or []):
            raise ValueError("被试 CSV 缺少 sub 列。")
        rows = [(r["sub"].strip(), (r.get("mean-FD") or "").strip()) for r in reader]
    ids = [subject for subject, _ in rows]
    if not rows or not all(s.startswith("sub-") and s[4:].isdigit() for s in ids):
        raise ValueError("被试名单为空，或 sub 列含有无效编号。")
    if len(set(ids)) != len(ids):
        raise ValueError("被试名单有重复编号。")
    return rows[:MAX_SUBJECTS]


def cifti_path(subject):
    return CLEAN / subject / f"{subject}_ses-1_task-rest_run-0_space-fsLR_den-91k_bold_filter.dtseries.nii"


def cortical_lookup(brain):
    if not isinstance(brain, BrainModelAxis):
        raise ValueError("CIFTI 第二轴不是 BrainModelAxis。")
    lookup = np.full((2, N_MESH), -1, dtype=int)
    for structure, columns, model in brain.iter_structures():
        if structure in STRUCTURES:
            side = STRUCTURES.index(structure)
            if brain.nvertices[structure] != N_MESH:
                raise ValueError(f"{structure} 的网格不是 fsLR 32k。")
            lookup[side, model.vertex] = np.arange(len(brain))[columns]
    if np.any(np.all(lookup < 0, axis=1)):
        raise ValueError("CIFTI 缺少左侧或右侧皮层。")
    return lookup


def save_cifti(path, data, names, axis):
    header = nib.Cifti2Header.from_axes((ScalarAxis(names), axis))
    image = nib.Cifti2Image(np.asarray(data, dtype=np.float32), header)
    image.nifti_header.set_intent("ConnDenseScalar")
    nib.save(image, path)


def build_masks(output):
    image = nib.load(cifti_path(REFERENCE_SUBJECT))
    brain = image.header.get_axis(1)
    lookup = cortical_lookup(brain)
    atlas_labels = np.zeros_like(lookup)
    for side, hemi in enumerate(HEMISPHERES):
        label_image = nib.load(ATLAS / f"Fan_2016.32k.{hemi}.label.gii")
        if label_image.meta.get("AnatomicalStructurePrimary") != ("CortexLeft", "CortexRight")[side]:
            raise ValueError(f"Brainnetome {hemi} 标签的半球信息不匹配。")
        keys = np.asarray(label_image.agg_data(), dtype=int)
        if keys.shape != (N_MESH,):
            raise ValueError(f"Brainnetome {hemi} 标签的顶点数不匹配。")
        cingulate = np.isin(keys, np.arange(88, 95))
        atlas_labels[side, cingulate] = 2 * keys[cingulate] - (side == 0)

    source = np.where((lookup >= 0) & (atlas_labels > 0))
    target = np.where((lookup >= 0) & (atlas_labels == 0))
    labels = atlas_labels[source]
    if set(labels) != set(ROI_IDS) or len(target[0]) == 0:
        raise ValueError("固定掩膜未覆盖全部 14 亚区，或没有区外皮层顶点。")

    for name, indices in (("cingulate", source), ("outside_cortex", target)):
        mask = np.zeros((1, len(brain)), dtype=np.float32)
        mask[0, lookup[indices]] = 1
        save_cifti(output / f"01_{name}_mask.dscalar.nii", mask, [name], brain)
        write_csv(
            output / f"01_{name}_vertices.csv",
            ["matrix_index", "hemisphere", "vertex_id", "reference_cifti_column", "BNA_label"],
            ((i, HEMISPHERES[h], v, lookup[h, v], atlas_labels[h, v] or "")
             for i, (h, v) in enumerate(zip(*indices))),
        )
    return source, target, labels


def zscore_columns(data):
    """无效列用零占位，valid 单独记录。组相关的分母排除这些占位。"""
    valid = np.isfinite(data).all(axis=0)
    data[:, ~valid] = 0
    data -= data.mean(axis=0, dtype=np.float64).astype(data.dtype)
    std = np.sqrt(np.einsum("ij,ij->j", data, data, dtype=np.float64) / len(data))
    valid &= np.isfinite(std) & (std > 0)
    data[:, ~valid] = 0
    np.divide(data, std, out=data, where=valid)
    return data, valid


def read_subject(subject, fd, source, target):
    if MAX_MEAN_FD is not None and (not fd or not np.isfinite(float(fd)) or float(fd) > MAX_MEAN_FD):
        raise ValueError("mean-FD 缺失或超过阈值。")
    image = nib.load(cifti_path(subject))
    series = image.header.get_axis(0)
    if series.unit.upper() != "SECOND" or not np.isclose(series.step, EXPECTED_TR, atol=1e-6, rtol=0):
        raise ValueError(f"TR 不符合设定的 {EXPECTED_TR} 秒。")
    if image.shape[0] < MIN_FRAMES:
        raise ValueError(f"时序只有 {image.shape[0]} 帧。")
    lookup = cortical_lookup(image.header.get_axis(1))
    source_cols, target_cols = lookup[source], lookup[target]
    if np.any(source_cols < 0) or np.any(target_cols < 0):
        raise ValueError("CIFTI 缺少固定掩膜中的顶点列。")

    raw = np.asarray(image.dataobj, dtype=np.float32)
    x, valid_x = zscore_columns(np.ascontiguousarray(raw[:, source_cols]))
    y, valid_y = zscore_columns(np.ascontiguousarray(raw[:, target_cols]))
    if valid_x.sum() <= N_GRADIENTS + 1 or not valid_y.any():
        raise ValueError("有效扣带回顶点或区外顶点太少。")
    return x, y, valid_x, valid_y


def unit_profiles(correlation, supported):
    """Fisher z 后，只在有数据支持的连接中选每行前 10%。"""
    corr = np.clip(correlation, -1 + 1e-7, 1 - 1e-7)
    np.arctanh(corr, out=corr)
    corr[~supported] = -np.inf
    n_valid = supported.sum(axis=1)
    k_per_row = np.where(n_valid > 0, np.maximum(1, (n_valid * TOP_FRACTION).astype(int)), 0)
    profiles = np.zeros_like(corr)
    for k in np.unique(k_per_row[k_per_row > 0]):
        rows = np.flatnonzero(k_per_row == k)
        profiles[rows] = dominant_set(corr[rows], int(k), as_sparse=False)
    norm = np.sqrt(np.einsum("ij,ij->i", profiles, profiles, dtype=np.float64))
    nonzero = np.isfinite(norm) & (norm > 0)
    np.divide(profiles, norm[:, None], out=profiles, where=nonzero[:, None])
    profiles[~nonzero] = 0
    return profiles, nonzero


def embed(profiles, usable):
    if usable.sum() <= N_GRADIENTS + 1:
        raise ValueError("可嵌入的扣带回顶点不足。")
    unit = profiles if usable.all() else profiles[usable]
    # 用 BLAS 计算余弦相似度。下面的变换与 BrainSpace normalized_angle 相同。
    affinity = (unit @ unit.T).astype(np.float64)
    np.clip(affinity, -1, 1, out=affinity)
    np.fill_diagonal(affinity, 1.0)
    np.arccos(affinity, out=affinity)
    affinity *= -1.0 / np.pi
    affinity += 1.0
    values, eigenvalues = diffusion_mapping(
        affinity, n_components=N_GRADIENTS, alpha=ALPHA, random_state=0,
    )
    if not np.isfinite(values).all():
        raise ValueError("扩散映射得到非有限值。")
    full = np.full((len(usable), N_GRADIENTS), np.nan, dtype=np.float64)
    full[usable] = values
    return full, eigenvalues


def block_slices(n):
    for start in range(0, n, BLOCK):
        yield slice(start, min(n, start + BLOCK))


def subject_embedding(x, y, valid_x, valid_y, cross_sum):
    profiles = np.empty(cross_sum.shape, dtype=np.float32)
    usable = np.zeros(len(valid_x), dtype=bool)
    for rows in block_slices(len(valid_x)):
        cross = x[:, rows].T @ y
        cross_sum[rows] += cross
        supported = valid_x[rows, None] & valid_y[None, :]
        profiles[rows], usable[rows] = unit_profiles(cross / len(x), supported)
    return embed(profiles, usable)[0]


def group_embedding(output, cross_sum, frames, source_valid, target_valid):
    source_valid = np.asarray(source_valid, dtype=np.float32)
    target_valid = np.asarray(target_valid, dtype=np.float32)
    weighted_source = source_valid * np.asarray(frames, dtype=np.float32)[:, None]
    shape = cross_sum.shape
    pearson = np.lib.format.open_memmap(output / "03_group_pearson.npy", "w+", np.float32, shape)
    counts = np.lib.format.open_memmap(output / "03_group_pair_subject_count.npy", "w+", np.uint16, shape)
    profiles = np.empty(shape, dtype=np.float32)
    usable = np.zeros(shape[0], dtype=bool)
    for rows in block_slices(shape[0]):
        denominator = weighted_source[:, rows].T @ target_valid
        support = denominator > 0
        correlation = np.full(denominator.shape, np.nan, dtype=np.float32)
        np.divide(cross_sum[rows], denominator, out=correlation, where=support)
        np.clip(correlation, -1, 1, out=correlation)
        pearson[rows] = correlation
        counts[rows] = source_valid[:, rows].T @ target_valid
        profiles[rows], usable[rows] = unit_profiles(correlation, support)
    pearson.flush()
    counts.flush()
    return embed(profiles, usable)


def roi_summary(gradient, labels):
    valid = np.isfinite(gradient).all(axis=1)
    result = np.full((len(ROI_IDS), N_GRADIENTS), np.nan)
    counts = []
    for i, roi in enumerate(ROI_IDS):
        use = (labels == roi) & valid
        counts.append(int(use.sum()))
        if use.any():
            result[i] = gradient[use].mean(axis=0)
    return result, counts


def write_results(output, source, labels, subjects, personal, reference, eigenvalues):
    axis = BrainModelAxis.from_surface(source[1][source[0] == 0], N_MESH, name=STRUCTURES[0])
    axis += BrainModelAxis.from_surface(source[1][source[0] == 1], N_MESH, name=STRUCTURES[1])
    save_cifti(output / "04_group_G1_G5.dscalar.nii", reference.T, GRADIENTS, axis)
    np.save(output / "04_group_eigenvalues.npy", eigenvalues)
    group_means, group_counts = roi_summary(reference, labels)
    write_csv(output / "04_group_roi.csv", ["BNA_label", "n_vertices", *GRADIENTS],
              ([roi, n, *scores] for roi, n, scores in zip(ROI_IDS, group_counts, group_means)))

    feature_rows, count_rows, alignment_rows = [], [], []
    aligned = np.full((len(subjects), len(labels), N_GRADIENTS), np.nan, dtype=np.float32)
    for i, (subject, gradient) in enumerate(zip(subjects, personal)):
        common = np.isfinite(gradient).all(axis=1) & np.isfinite(reference).all(axis=1)
        n = int(common.sum())
        status = "ok"
        if n >= N_GRADIENTS and np.linalg.matrix_rank(gradient[common].T @ reference[common]) == N_GRADIENTS:
            aligned[i, common] = procrustes(gradient[common], reference[common])
        else:
            status = "insufficient_alignment_vertices_or_rank"
        means, counts = roi_summary(aligned[i], labels)
        feature_rows.append([subject, *means.ravel()])
        count_rows.append([subject, *counts])
        alignment_rows.append([subject, n, status])

    np.save(output / "05_aligned_vertex_gradients.npy", aligned)
    write_csv(output / "05_individual_roi_G1_G5.csv",
              ["subject", *(f"BNA_{roi}_{g}" for roi in ROI_IDS for g in GRADIENTS)], feature_rows)
    write_csv(output / "05_roi_vertices_used.csv", ["subject", *(f"BNA_{roi}" for roi in ROI_IDS)], count_rows)
    write_csv(output / "05_alignment_qc.csv", ["subject", "alignment_vertices", "status"], alignment_rows)


def main():
    candidates = cohort_rows()
    output = RESULT / datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True, exist_ok=False)
    print(f"本轮输出目录：{output}", flush=True)
    source, target, labels = build_masks(output)
    shape = (len(source[0]), len(target[0]))
    print(f"固定连接矩阵：{shape[0]} × {shape[1]}；候选被试：{len(candidates)}", flush=True)
    cross_sum = np.zeros(shape, dtype=np.float64)
    subjects, frames, source_valid, target_valid, personal = [], [], [], [], []
    with (output / "02_subject_qc.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["subject", "status", "reason", "frames", "mean_fd_mm", "valid_outside_vertices",
                         *(f"valid_BNA_{roi}" for roi in ROI_IDS)])
        for i, (subject, fd) in enumerate(candidates, 1):
            print(f"[{i}/{len(candidates)}] {subject}", flush=True)
            try:
                x, y, valid_x, valid_y = read_subject(subject, fd, source, target)
            except (OSError, ValueError, nib.filebasedimages.ImageFileError) as error:
                writer.writerow([subject, "excluded", str(error), "", fd, "", *([""] * len(ROI_IDS))])
                file.flush()
                continue

            gradient = subject_embedding(x, y, valid_x, valid_y, cross_sum)
            subjects.append(subject)
            frames.append(len(x))
            source_valid.append(valid_x)
            target_valid.append(valid_y)
            personal.append(gradient)
            coverage = [int(np.count_nonzero(valid_x & (labels == roi))) for roi in ROI_IDS]
            writer.writerow([subject, "included", "", len(x), fd, int(valid_y.sum()), *coverage])
            file.flush()

    if len(subjects) < 2:
        raise ValueError("纳入被试少于 2 人，请查看 02_subject_qc.csv。")
    write_csv(output / "02_included_subjects.csv", ["subject", "frames"], zip(subjects, frames))
    np.savez_compressed(output / "02_valid_vertex_flags.npz", subjects=np.asarray(subjects),
                        cingulate=np.asarray(source_valid), outside_cortex=np.asarray(target_valid))
    print(f"纳入 {len(subjects)} 人，开始计算组参考。", flush=True)
    reference, eigenvalues = group_embedding(output, cross_sum, frames, source_valid, target_valid)
    del cross_sum
    write_results(output, source, labels, subjects, personal, reference, eigenvalues)
    metadata = {
        "n_included": len(subjects), "matrix_shape": shape, "reference_header": REFERENCE_SUBJECT,
        "min_frames": MIN_FRAMES, "expected_tr_seconds": EXPECTED_TR, "max_mean_fd_mm": MAX_MEAN_FD,
        "gradients": GRADIENTS, "diffusion_alpha": ALPHA, "top_fraction": TOP_FRACTION,
        "kernel": "normalized_angle", "connection_order": "pearson -> fisher_z -> row_top_fraction",
        "group_reference": "pairwise eligible subject segments, subject-wise z-score, frame weighted",
        "individual_alignment": "orthogonal Procrustes on vertices with gradients in individual and reference",
    }
    (output / "06_run_settings.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"完成：{output}", flush=True)


if __name__ == "__main__":
    main()
