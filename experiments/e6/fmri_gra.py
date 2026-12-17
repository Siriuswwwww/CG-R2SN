
import csv
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from brainspace.gradient import GradientMaps
from nibabel.cifti2 import BrainModelAxis, ScalarAxis
from nilearn.plotting import plot_surf_stat_map
from scipy.linalg import orthogonal_procrustes


# 1. 路径和运行设置
CLEAN_DIR = Path(r"example/data\fMRI\MCAD\MCAD_clean")
PREP_DIR = Path(r"example/data\fMRI\MCAD\MCAD_prep")
ATLAS_DIR = Path(r"example/local\iwen codex\codex_gradient")
OUTPUT_ROOT = Path(r"example/project\result\e6\梯度")

INCLUDE_TXT = Path(r"example/project\result\e6\梯度\include_subjects_809.txt")
FD_CSV = Path(r"example/project\result\e6\梯度\mean_fd_809.csv")

# 可选 CSV，表头为 subject,mean_fd，mean_fd 的单位为 mm
MIN_ROI_COVERAGE = 0.85
FD_CSV = Path(r"example/project\result\e6\梯度\mean_fd_809.csv")
MAX_MEAN_FD = None
REQUIRE_FD = False

MIN_FRAMES = 170
MIN_SUBJECT_COVERAGE = 0.90
MIN_COMMON_COVERAGE = 0.70
N_GRADIENTS = 3
SPARSITY = 0.90

# 每人 FC 都会计算。只有设为 True 才会另存每个人的 FC 矩阵。
SAVE_SUBJECT_FC = False

# 所有人的 G1 都会写入 CIFTI 和 CSV。这里控制单独画 PNG 的被试。
PLOT_SUBJECTS = ("sub-EXAMPLEA", "sub-EXAMPLEB")

SIDES = ("L", "R")
STRUCTURES = ("CIFTI_STRUCTURE_CORTEX_LEFT", "CIFTI_STRUCTURE_CORTEX_RIGHT")
N_MESH_VERTICES = 32492
CINGULATE_BNA_IDS = np.arange(175, 189)
CINGULATE_SURFACE_KEYS = np.arange(88, 95)


def write_csv(path, columns, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        writer.writerows(rows)


def read_subjects():
    if not CLEAN_DIR.is_dir():
        raise FileNotFoundError(CLEAN_DIR)

    if INCLUDE_TXT is not None:
        with Path(INCLUDE_TXT).open(encoding="utf-8-sig") as file:
            subjects = [
                line.strip() for line in file
                if line.strip() and not line.lstrip().startswith("#")
            ]
        if len(subjects) != len(set(subjects)):
            raise ValueError("入组名单有重复被试 ID，请检查。")
    else:
        subjects = sorted(
            p.name for p in CLEAN_DIR.iterdir()
            if p.is_dir() and p.name.startswith("sub-")
        )

    if not subjects or any(
        not s.startswith("sub-") or not s[4:].isdigit() for s in subjects
    ):
        raise ValueError("名单需要每行一个有效的 sub-xxxx ID。")
    return subjects


def read_fd_lookup():
    if FD_CSV is None:
        return {}

    lookup = {}
    with Path(FD_CSV).open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not {"subject", "mean_fd"}.issubset(reader.fieldnames or []):
            raise ValueError("FD_CSV 需要 subject 和 mean_fd 两列。")
        for row in reader:
            subject = row["subject"].strip()
            value = row["mean_fd"].strip()
            if subject in lookup:
                raise ValueError(f"FD_CSV 中有重复被试 ID：{subject}")
            lookup[subject] = (
                float(value) if value.lower() not in {"", "nan", "n/a"} else np.nan
            )
    return lookup


def subject_mean_fd(subject, fd_lookup):
    if subject in fd_lookup and np.isfinite(fd_lookup[subject]):
        return fd_lookup[subject]

    path = (
        PREP_DIR / subject / "ses-1" / "func"
        / f"{subject}_ses-1_task-rest_run-0_desc-confounds_timeseries.tsv"
    )
    if not path.is_file():
        return None

    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, delimiter="\t")
        values = []
        for row in reader:
            value = row.get("framewise_displacement", "").strip()
            if value.lower() not in {"", "nan", "n/a"}:
                number = float(value)
                if np.isfinite(number):
                    values.append(number)

    return float(np.mean(values)) if values else None


# 2. 建立固定的 Brainnetome 扣带回候选顶点清单
def load_cingulate_atlas():
    atlas = {}
    for i, (side, structure) in enumerate(zip(SIDES, STRUCTURES)):
        path = ATLAS_DIR / f"Fan_2016.32k.{side}.label.gii"
        img = nib.load(path)
        expected_hemi = ("CortexLeft", "CortexRight")[i]
        if img.meta.get("AnatomicalStructurePrimary") != expected_hemi:
            raise ValueError(f"图谱半球信息不匹配：{path}")

        keys = np.asarray(img.agg_data())
        if keys.shape != (N_MESH_VERTICES,):
            raise ValueError(f"图谱顶点数不符合 fsLR 32k：{path}")
        if not np.isin(CINGULATE_SURFACE_KEYS, keys).all():
            raise ValueError(f"图谱缺少扣带回标签键 88–94：{path}")

        vertices = np.flatnonzero(np.isin(keys, CINGULATE_SURFACE_KEYS))
        # 已核对的 Fan 表面标签键到原 BNA 编号映射
        bna_ids = 2 * keys[vertices] - (1 if side == "L" else 0)
        atlas[side] = (structure, vertices, bna_ids.astype(int))
    return atlas


# 3. 按半球和顶点 ID 从 CIFTI 提取候选时序
def extract_timeseries(path, atlas):
    image = nib.load(path)
    series = image.header.get_axis(0)
    brain = image.header.get_axis(1)

    if series.unit.upper() != "SECOND":
        raise ValueError("CIFTI 时间轴单位不是秒。")

    structures = {
        name: (section, model)
        for name, section, model in brain.iter_structures()
    }
    raw = np.asanyarray(image.dataobj)
    parts = []

    for side in SIDES:
        structure, vertices, _ = atlas[side]
        section, model = structures[structure]
        if brain.nvertices.get(structure) != N_MESH_VERTICES:
            raise ValueError(f"{side} 半球的 CIFTI 网格不匹配。")

        lookup = np.full(N_MESH_VERTICES, -1, dtype=int)
        lookup[model.vertex] = np.arange(image.shape[1])[section]
        columns = lookup[vertices]
        found = columns >= 0

        # 未在 CIFTI 中匹配到的顶点记为 NaN，供后续覆盖质控。
        signals = np.full((image.shape[0], vertices.size), np.nan, dtype=np.float32)
        signals[:, found] = raw[:, columns[found]]
        parts.append(signals)

    return np.concatenate(parts, axis=1), float(series.step)


def screen_subjects(subjects, atlas, fd_lookup, cache_dir, output):
    candidate_count = sum(atlas[side][1].size for side in SIDES)
    common = np.ones(candidate_count, dtype=bool)
    accepted = []
    qc_rows = []
    candidate_labels = np.concatenate([atlas[side][2] for side in SIDES])
    roi_qc_rows = []

    for i, subject in enumerate(subjects, start=1):
        path = (
            CLEAN_DIR / subject
            / f"{subject}_ses-1_task-rest_run-0_space-fsLR_den-91k_bold_filter.dtseries.nii"
        )
        frames = tr = mean_fd = valid_count = coverage = ""
        reasons = []

        try:
            x, tr = extract_timeseries(path, atlas)
            frames = x.shape[0]
            finite = np.isfinite(x).all(axis=0)
            valid = finite.copy()
            valid[finite] = np.ptp(x[:, finite], axis=0) > 0

            valid_count = int(valid.sum())
            roi_qc_rows.append([
                subject,
                *[
                    int(np.count_nonzero(valid & (candidate_labels == label)))
                    for label in CINGULATE_BNA_IDS
                ],
            ])
            coverage = valid_count / candidate_count
            fd = subject_mean_fd(subject, fd_lookup)
            mean_fd = "" if fd is None else fd

            if not np.isclose(tr, 2.0, atol=1e-6, rtol=0):
                reasons.append("TR 不是 2 秒")
            if frames < MIN_FRAMES:
                reasons.append("帧数不足")
            if coverage < MIN_SUBJECT_COVERAGE:
                reasons.append("扣带回有效顶点覆盖不足")
            low_coverage_labels = [
                str(label)
                for label in CINGULATE_BNA_IDS
                if valid[candidate_labels == label].mean() < MIN_ROI_COVERAGE
            ]

            if low_coverage_labels:
                reasons.append(
                    "亚区有效顶点覆盖不足：" + ", ".join(low_coverage_labels)
                )
            if fd is None and (REQUIRE_FD or MAX_MEAN_FD is not None):
                reasons.append("缺少平均 FD")
            if fd is not None and MAX_MEAN_FD is not None and fd > MAX_MEAN_FD:
                reasons.append("平均 FD 超阈值")

            if not reasons:
                np.save(cache_dir / f"{subject}.npy", x)
                accepted.append(subject)
                common &= valid

        except (OSError, ValueError, KeyError, nib.filebasedimages.ImageFileError) as error:
            reasons.append(f"输入读取或核对失败：{error}")

        qc_rows.append([
            subject, str(path), frames, tr, mean_fd,
            "missing" if mean_fd == "" else "available",
            valid_count, coverage, "excluded" if reasons else "included",
            "；".join(reasons),
        ])

        if i % 25 == 0 or i == len(subjects):
            print(f"时序质控 {i}/{len(subjects)}，已纳入 {len(accepted)} 人", flush=True)

    write_csv(
        output / "01_subject_qc.csv",
        ["subject", "input_cifti", "frames", "tr_seconds", "mean_fd_mm",
         "fd_status", "valid_vertices", "coverage", "status", "reason"],
        qc_rows,
    )

    write_csv(
        output / "01_subject_roi_coverage.csv",
        ["subject", *[f"BNA_{label}" for label in CINGULATE_BNA_IDS]],
        roi_qc_rows,
    )

    if len(accepted) < 2:
        raise ValueError("有效被试少于 2 人，请查看 01_subject_qc.csv。")
    return accepted, common


# 4. 计算单人的扣带回内部 Pearson 连接矩阵和梯度
def pearson_matrix(timeseries):
    centered = timeseries - timeseries.mean(axis=0, keepdims=True)
    centered /= np.linalg.norm(centered, axis=0, keepdims=True)
    fc = centered.T @ centered
    np.clip(fc, -1, 1, out=fc)
    np.fill_diagonal(fc, 1)
    return fc


def extract_gradients(fc):
    work = fc.copy()
    np.fill_diagonal(work, 0)
    model = GradientMaps(
        n_components=N_GRADIENTS,
        approach="dm",
        kernel="normalized_angle",
        random_state=0,
    )
    model.fit(work, sparsity=SPARSITY)
    gradients = np.asarray(model.gradients_, dtype=np.float64)
    if not np.isfinite(gradients).all():
        raise ValueError("扩散映射产生了非有限的梯度值。")
    return gradients


# 5. 保存可在 Workbench 中打开的表面数据，以及内侧面 PNG
def save_dscalar(path, values, map_names, hemi, vertices):
    axes = [
        BrainModelAxis.from_surface(vertices[hemi == side], N_MESH_VERTICES, name=structure)
        for side, structure in zip(SIDES, STRUCTURES)
    ]
    header = nib.Cifti2Header.from_axes((ScalarAxis(map_names), axes[0] + axes[1]))
    image = nib.Cifti2Image(np.asarray(values, dtype=np.float32), header=header)
    image.to_filename(str(path))


def save_medial_png(path, g1, hemi, vertices, title):
    limit = float(np.max(np.abs(g1))) or 1.0
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), subplot_kw={"projection": "3d"})

    for i, (side, side_name) in enumerate(zip(SIDES, ("left", "right"))):
        surface_values = np.full(N_MESH_VERTICES, np.nan)
        select = hemi == side
        surface_values[vertices[select]] = g1[select]
        mesh = ATLAS_DIR / f"tpl-fsLR_den-32k_hemi-{side}_midthickness.surf.gii"

        plot_surf_stat_map(
            str(mesh), surface_values, hemi=side_name, view="medial",
            cmap="RdBu_r", vmin=-limit, vmax=limit, threshold=None,
            colorbar=(i == 1), axes=axes[i], figure=fig,
            title=f"{title} | {side_name}",
        )

    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    subjects = read_subjects()
    atlas = load_cingulate_atlas()
    fd_lookup = read_fd_lookup()
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d_%H%M%S")
    output = OUTPUT_ROOT / f"cingulate_{stamp}"
    output.mkdir(parents=True, exist_ok=False)
    print(f"输出目录：{output}\n候选被试：{len(subjects)}", flush=True)

    all_vertices = np.concatenate([atlas[s][1] for s in SIDES])
    all_labels = np.concatenate([atlas[s][2] for s in SIDES])
    all_hemi = np.repeat(SIDES, [atlas[s][1].size for s in SIDES])

    with TemporaryDirectory(prefix="_roi_cache_", dir=output) as cache:
        cache_dir = Path(cache)
        included, common = screen_subjects(subjects, atlas, fd_lookup, cache_dir, output)
        hemi, vertices, labels = all_hemi[common], all_vertices[common], all_labels[common]
        n = int(common.sum())

        write_csv(
            output / "02_common_vertices.csv",
            ["matrix_index", "hemisphere", "vertex_id", "BNA_label"],
            [(i, h, v, b) for i, (h, v, b) in enumerate(zip(hemi, vertices, labels))],
        )
        print(f"纳入 {len(included)} 人，共同有效顶点 {n}/{common.size}", flush=True)

        if n / common.size < MIN_COMMON_COVERAGE:
            raise ValueError("共同顶点覆盖低于设定阈值，请先查看质控表。")
        if not np.isin(CINGULATE_BNA_IDS, labels).all():
            raise ValueError("共同掩膜缺少扣带回亚区，请检查 02_common_vertices.csv。")

        # 每人的 FC 逐项累加，同时保留个人梯度。
        fc_sum = np.zeros((n, n), dtype=np.float64)
        personal = []
        if SAVE_SUBJECT_FC:
            (output / "subject_FC").mkdir()

        for i, subject in enumerate(included, start=1):
            x = np.load(cache_dir / f"{subject}.npy")[:, common]
            fc = pearson_matrix(x)
            fc_sum += fc
            if SAVE_SUBJECT_FC:
                np.save(output / "subject_FC" / f"{subject}_pearson.npy", fc)
            try:
                personal.append(extract_gradients(fc))
            except (ValueError, RuntimeError) as error:
                raise RuntimeError(f"{subject} 梯度计算失败：{error}") from error

            if i % 25 == 0 or i == len(included):
                print(f"个人 FC 与梯度 {i}/{len(included)}", flush=True)

    # 6. 先从组平均 FC 得到参考梯度，再对齐每个人的梯度轴。
    group_fc = (fc_sum / len(included)).astype(np.float32)
    np.save(output / "03_group_mean_pearson.npy", group_fc)
    reference = extract_gradients(group_fc)

    g_names = [f"G{i + 1}" for i in range(N_GRADIENTS)]
    save_dscalar(output / "04_group_gradients.dscalar.nii", reference.T, g_names, hemi, vertices)
    save_medial_png(output / "04_group_G1_medial.png", reference[:, 0], hemi, vertices, "Group G1")

    aligned_g1 = []
    alignment_qc = []
    for subject, gradient in zip(included, personal):
        rotation, _ = orthogonal_procrustes(gradient, reference)
        aligned = gradient @ rotation
        g1 = aligned[:, 0]
        aligned_g1.append(g1)
        alignment_qc.append([
            subject,
            np.corrcoef(gradient[:, 0], reference[:, 0])[0, 1],
            np.corrcoef(g1, reference[:, 0])[0, 1],
        ])
        if subject in PLOT_SUBJECTS:
            save_medial_png(output / f"{subject}_aligned_G1.png", g1, hemi, vertices, subject)

    g1_matrix = np.stack(aligned_g1)
    save_dscalar(output / "05_individual_aligned_G1.dscalar.nii", g1_matrix, included, hemi, vertices)
    vertex_columns = [f"{h}_{v}" for h, v in zip(hemi, vertices)]
    write_csv(
        output / "05_individual_aligned_G1.csv",
        ["subject", *vertex_columns],
        ([subject, *g1] for subject, g1 in zip(included, g1_matrix)),
    )
    write_csv(
        output / "06_alignment_qc.csv",
        ["subject", "G1_r_before", "G1_r_after"],
        alignment_qc,
    )
    print(f"\n计算完成。个人 G1 矩阵：{g1_matrix.shape}\n结果目录：{output}", flush=True)


main()
