
import csv
import json
import re
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from brainspace.gradient.kernels import compute_affinity
from mapalign import embed
from matplotlib.colors import Normalize
from nibabel.cifti2 import BrainModelAxis, LabelAxis, ScalarAxis, SeriesAxis
from nilearn.plotting import plot_surf_stat_map
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import gaussian_kde, pearsonr


# ============================================================
# 1. 输入文件、输出目录和参数
# ============================================================

CLEAN = Path(r"example/data\fMRI\MCAD\MCAD_clean")
COHORT = Path(r"example/data\data_nii\fMRI\MCAD_info_809_fmriprep_withTIV_ts_length_new.csv")
ATLAS = Path(r"example/local\iwen codex\codex_gradient")
ROOT = Path(r"example/project\result\e6\梯度\result_5")
YEO_FILE = ATLAS / "RSN-networks.32k_fs_LR.dlabel.nii"

N_MESH = 32492
MIN_FRAMES = 170
TR = 2.0
BLOCK_ROWS = 64
ALPHA = 0.5
SPARSITY = 0.90
G_NAMES = ["G1", "G2", "G3"]
ROI_IDS = range(175, 189)

# True 时全部保存完成后再弹出图窗。
SHOW_FIGURES = False

STRUCTURES = {
    "CIFTI_STRUCTURE_CORTEX_LEFT": "L",
    "CIFTI_STRUCTURE_CORTEX_RIGHT": "R",
}

# Yeo 7 网络编号。
NETWORKS = {
    1: ("VN", "#781286"),
    2: ("SMN", "#4682B4"),
    3: ("DAN", "#007D46"),
    4: ("VAN", "#C43AFA"),
    5: ("LN", "#B09D2D"),
    6: ("FPN", "#E69422"),
    7: ("DMN", "#CD3E4E"),
}
NETWORK_ORDER = [7, 1, 5, 6, 4, 3, 2]


def bold_file(subject):
    return CLEAN / subject / (
        f"{subject}_ses-1_task-rest_run-0_"
        "space-fsLR_den-91k_bold_filter.dtseries.nii"
    )


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def save_dscalar(path, values, names, brain):
    header = nib.Cifti2Header.from_axes((ScalarAxis(names), brain))
    image = nib.Cifti2Image(np.asarray(values, dtype=np.float32), header)
    image.nifti_header.set_intent("ConnDenseScalar")
    nib.save(image, path)


def cortical_columns(brain):
    if not isinstance(brain, BrainModelAxis):
        raise ValueError("CIFTI 缺少 BrainModelAxis。")

    result = np.full((2, N_MESH), -1, dtype=int)
    for structure, columns, model in brain.iter_structures():
        hemi = STRUCTURES.get(str(structure))
        if hemi is None:
            continue
        if brain.nvertices[structure] != N_MESH:
            raise ValueError(f"{structure} 与 fsLR 32k 网格不匹配。")
        result[0 if hemi == "L" else 1, model.vertex] = np.arange(len(brain))[columns]

    if np.any(np.all(result < 0, axis=1)):
        raise ValueError("CIFTI 缺少一侧皮层。")
    return result


def load_yeo():
    image = nib.load(YEO_FILE)
    maps = image.header.get_axis(0)
    brain = image.header.get_axis(1)
    if not isinstance(maps, LabelAxis):
        raise ValueError("Yeo 文件应为 CIFTI-2 dlabel。")

    columns = cortical_columns(brain)
    values = np.asarray(image.dataobj)
    matches = []

    for index, table in enumerate(maps.label):
        mapping = {}
        for label_id, (name, _) in table.items():
            match = re.fullmatch(r"7Networks_([1-7])", name.strip())
            if match:
                mapping[int(label_id)] = int(match.group(1))
        if set(mapping.values()) == set(NETWORKS):
            if set(mapping).issubset(set(np.unique(values[index]))):
                matches.append((index, mapping))

    if len(matches) != 1:
        raise ValueError(f"无法唯一识别 Yeo 7 网络图：{list(maps.name)}")

    index, mapping = matches[0]
    labels = np.zeros_like(columns)
    valid = columns >= 0
    labels[valid] = [
        mapping.get(int(value), 0) for value in values[index, columns[valid]]
    ]
    print(f"已识别 Yeo 图谱：{maps.name[index]}", flush=True)
    return labels


meshes = {
    hemi: ATLAS / f"tpl-fsLR_den-32k_hemi-{hemi}_midthickness.surf.gii"
    for hemi in ("L", "R")
}
atlas_files = {
    hemi: ATLAS / f"Fan_2016.32k.{hemi}.label.gii"
    for hemi in ("L", "R")
}

for path in [COHORT, bold_file("sub-EXAMPLEA"), YEO_FILE,
             *meshes.values(), *atlas_files.values()]:
    if not path.is_file():
        raise FileNotFoundError(f"缺少文件：{path}")

yeo_labels = load_yeo()

with COHORT.open(encoding="utf-8-sig", newline="") as f:
    reader = csv.DictReader(f)
    if "sub" not in (reader.fieldnames or []):
        raise ValueError("被试名单缺少 sub 列。")
    candidates = [(row["sub"] or "").strip() for row in reader]

if not candidates or not all(candidates) or len(set(candidates)) != len(candidates):
    raise ValueError("被试名单为空、含空白 ID，或存在重复 ID。")

OUT = ROOT / f"mapalign_group_G1_G3_{datetime.now():%Y%m%d_%H%M%S_%f}"
FIGURES = OUT / "figures"
NETWORK_FIGURES = FIGURES / "network_analysis"
NETWORK_FIGURES.mkdir(parents=True, exist_ok=False)

print(f"候选被试：{len(candidates)} 人", flush=True)
print(f"结果目录：{OUT}", flush=True)


# ============================================================
# 2. 提取扣带回和区外皮层的固定顶点
# ============================================================

reference_brain = nib.load(bold_file("sub-EXAMPLEA")).header.get_axis(1)
reference_columns = cortical_columns(reference_brain)
brainnetome = np.zeros_like(reference_columns)

for side, hemi in enumerate(("L", "R")):
    label_image = nib.load(atlas_files[hemi])
    expected_hemi = "CortexLeft" if hemi == "L" else "CortexRight"
    if label_image.meta.get("AnatomicalStructurePrimary") != expected_hemi:
        raise ValueError(f"Brainnetome 图谱的半球信息不匹配：{hemi}")

    keys = np.asarray(label_image.agg_data(), dtype=int)
    if keys.shape != (N_MESH,):
        raise ValueError(f"Brainnetome 图谱顶点数不正确：{hemi}")
    use = np.isin(keys, np.arange(88, 95))
    brainnetome[side, use] = 2 * keys[use] - (side == 0)

source = np.where((reference_columns >= 0) & (brainnetome > 0))
target = np.where((reference_columns >= 0) & (brainnetome == 0))

roi_labels = brainnetome[source]
source_yeo = yeo_labels[source]
target_yeo = yeo_labels[target]
n_source, n_target = len(source[0]), len(target[0])

if set(roi_labels) != set(ROI_IDS) or n_target == 0:
    raise ValueError("固定掩膜缺少扣带回亚区或区外皮层顶点。")
if not set(NETWORKS).issubset(set(target_yeo)):
    raise ValueError("区外皮层顶点未覆盖全部七个 Yeo 网络，请核对图谱。")

source_brain = reference_brain[reference_columns[source]]

for name, vertices in (("cingulate", source), ("outside_cortex", target)):
    mask = np.zeros((1, len(reference_brain)), dtype=np.float32)
    mask[0, reference_columns[vertices]] = 1
    save_dscalar(
        OUT / f"01_{name}_mask.dscalar.nii", mask, [name], reference_brain
    )
    write_csv(
        OUT / f"01_{name}_vertices.csv",
        ["matrix_index", "hemisphere", "vertex_id", "BNA_label", "Yeo_network"],
        (
            (i, ("L", "R")[side], vertex, brainnetome[side, vertex] or "",
             NETWORKS.get(int(yeo_labels[side, vertex]), ("", ""))[0])
            for i, (side, vertex) in enumerate(zip(*vertices))
        ),
    )

print(f"固定连接矩阵：{n_source} × {n_target}", flush=True)


# ============================================================
# 3. 逐人标准化，累计拼接时间轴上的组 Pearson
# ============================================================

def standardize(values):
    if not np.isfinite(values).all():
        raise FloatingPointError("BOLD 时序含 NaN 或 Inf。")

    varying = np.ptp(values, axis=0) > 0
    values -= values.mean(axis=0, dtype=np.float64).astype(np.float32)
    energy = np.einsum("ij,ij->j", values, values, dtype=np.float64)
    scale = np.sqrt(energy / len(values))
    varying &= scale > 0

    np.divide(values, scale, out=values, where=varying)
    values[:, ~varying] = 0
    return values, varying


def subject_timeseries(subject):
    image = nib.load(bold_file(subject))
    time = image.header.get_axis(0)
    if not isinstance(time, SeriesAxis) or time.unit.upper() != "SECOND":
        raise ValueError("CIFTI 时间轴异常。")
    if not np.isclose(time.step, TR, atol=1e-6, rtol=0):
        raise ValueError(f"TR 为 {time.step} 秒，预期 {TR} 秒。")
    if image.shape[0] < MIN_FRAMES:
        raise ValueError(f"帧数不足：{image.shape[0]}")

    lookup = cortical_columns(image.header.get_axis(1))
    s_cols, t_cols = lookup[source], lookup[target]
    if np.any(s_cols < 0) or np.any(t_cols < 0):
        raise ValueError("缺少固定掩膜中的顶点列。")

    raw = np.asarray(image.dataobj, dtype=np.float32)
    x, vx = standardize(np.ascontiguousarray(raw[:, s_cols]))
    y, vy = standardize(np.ascontiguousarray(raw[:, t_cols]))
    return x, y, vx, vy


cross_sum = np.zeros((n_source, n_target), dtype=np.float64)
sum_x, sum_y = np.zeros(n_source), np.zeros(n_target)
ss_x, ss_y = np.zeros(n_source), np.zeros(n_target)
included = []
total_frames = 0

with (OUT / "02_subject_qc.csv").open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "subject", "status", "reason", "frames",
        "varying_cingulate_vertices", "varying_outside_vertices",
    ])
    for number, subject in enumerate(candidates, 1):
        try:
            x, y, vx, vy = subject_timeseries(subject)
        except (OSError, ValueError, FloatingPointError,
                nib.filebasedimages.ImageFileError) as error:
            writer.writerow([subject, "excluded", str(error), "", "", ""])
        else:
            for start in range(0, n_source, BLOCK_ROWS):
                rows = slice(start, start + BLOCK_ROWS)
                cross_sum[rows] += x[:, rows].T @ y

            sum_x += x.sum(axis=0, dtype=np.float64)
            sum_y += y.sum(axis=0, dtype=np.float64)
            ss_x += np.einsum("ij,ij->j", x, x, dtype=np.float64)
            ss_y += np.einsum("ij,ij->j", y, y, dtype=np.float64)
            total_frames += len(x)
            included.append((subject, len(x)))
            writer.writerow([subject, "included", "", len(x), vx.sum(), vy.sum()])
            del x, y

        if number == 1 or number % 25 == 0 or number == len(candidates):
            f.flush()
            print(f"已检查 {number}/{len(candidates)}，纳入 {len(included)} 人",
                  flush=True)

if len(included) < 2:
    raise ValueError("有效被试少于 2 人，请查看 02_subject_qc.csv。")

write_csv(OUT / "02_included_subjects.csv", ["subject", "frames"], included)

energy_x = ss_x - sum_x**2 / total_frames
energy_y = ss_y - sum_y**2 / total_frames
if np.any(energy_x <= 0) or np.any(energy_y <= 0):
    raise ValueError("拼接后的组时序仍有恒定顶点，无法计算其 Pearson 相关。")

pearson_path = OUT / "03_group_pearson.npy"
group_r = np.lib.format.open_memmap(
    pearson_path, mode="w+", dtype=np.float32, shape=(n_source, n_target)
)

for start in range(0, n_source, BLOCK_ROWS):
    rows = slice(start, start + BLOCK_ROWS)
    numerator = cross_sum[rows] - sum_x[rows, None] * sum_y / total_frames
    denominator = np.sqrt(energy_x[rows, None] * energy_y)
    group_r[rows] = np.clip(numerator / denominator, -1, 1)

group_r.flush()
del group_r, cross_sum
print(f"组 Pearson 完成：纳入 {len(included)} 人，共 {total_frames} 帧",
      flush=True)


# ============================================================
# 4. 组 Pearson → Fisher z → 亲和矩阵 → mapalign G1–G3
# ============================================================

group_r = np.load(pearson_path, mmap_mode="r")
group_z = np.array(group_r, dtype=np.float32, copy=True)
if not np.isfinite(group_z).all():
    raise ValueError("组 Pearson 矩阵含有非有限值。")

np.clip(group_z, -1 + 1e-7, 1 - 1e-7, out=group_z)
np.arctanh(group_z, out=group_z)

affinity = compute_affinity(
    group_z, kernel="normalized_angle", sparsity=SPARSITY
)
del group_z

if not np.isfinite(affinity).all() or np.any(affinity < 0):
    raise ValueError("组亲和矩阵含有无效值。")
if not np.allclose(affinity, affinity.T, rtol=1e-7, atol=1e-10):
    raise ValueError("组亲和矩阵不对称。")
if connected_components(
    csr_matrix(affinity > 0), directed=False, return_labels=False
) != 1:
    raise ValueError("组亲和矩阵不连通。")

np.save(OUT / "03_group_affinity.npy", affinity.astype(np.float32))

scores, result = embed.compute_diffusion_map(
    np.asarray(affinity, dtype=np.float64),
    n_components=3,
    alpha=ALPHA,
    diffusion_time=0,
    return_result=True,
    skip_checks=True,
)
weights = np.asarray(result["lambdas"])
if scores.shape != (n_source, 3) or not np.isfinite(scores).all():
    raise ValueError("组梯度尺寸或数值异常。")
if len(weights) < 3 or not np.isfinite(weights[:3]).all():
    raise ValueError("扩散权重异常。")

np.save(OUT / "04_group_vertex_G1_G3.npy", scores)
np.save(OUT / "04_group_eigenvalues.npy", weights)
save_dscalar(OUT / "04_group_G1_G3.dscalar.nii", scores.T, G_NAMES, source_brain)

roi_means = np.vstack([scores[roi_labels == roi].mean(axis=0) for roi in ROI_IDS])
write_csv(
    OUT / "04_group_roi_G1_G3.csv",
    ["BNA_label", "n_vertices", *G_NAMES],
    (
        [roi, int(np.sum(roi_labels == roi)), *row]
        for roi, row in zip(ROI_IDS, roi_means)
    ),
)
(OUT / "00_settings.json").write_text(
    json.dumps({
        "candidate_subjects": len(candidates),
        "included_subjects": len(included),
        "total_frames": total_frames,
        "n_source": n_source,
        "n_target": n_target,
        "reference_header": "sub-EXAMPLEA",
        "solver": "mapalign",
        "kernel": "normalized_angle",
        "sparsity": SPARSITY,
        "alpha": ALPHA,
        "diffusion_time": 0,
        "manual_sign_flip": False,
        "constant_subject_series": "zero segment",
        "nonfinite_subject_series": "exclude and record",
        "yeo_file": str(YEO_FILE),
    }, indent=2, ensure_ascii=False),
    encoding="utf-8",
)
print(f"组 G1–G3 完成：{scores.shape}", flush=True)


# ============================================================
# 5. 画组连接、亲和矩阵、散点图、碎石图、脑表面图
# ============================================================

def save_figure(fig, path):
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    print(f"已保存：{path.name}", flush=True)
    if not SHOW_FIGURES:
        plt.close(fig)


def block_means(matrix, max_rows=500, max_cols=750):
    nr, nc = matrix.shape
    rows = np.linspace(0, nr, min(nr, max_rows) + 1, dtype=int)
    cols = np.linspace(0, nc, min(nc, max_cols) + 1, dtype=int)
    reduced = np.empty((len(rows) - 1, len(cols) - 1))
    for i, (start, stop) in enumerate(zip(rows[:-1], rows[1:])):
        sums = matrix[start:stop].sum(axis=0, dtype=np.float64)
        reduced[i] = np.add.reduceat(sums, cols[:-1]) / ((stop - start) * np.diff(cols))
    return reduced


for filename, matrix, title, xlabel, cmap, low in [
    ("01_group_pearson.png", group_r, "Group Pearson r", "Outside-cortex vertex", "RdBu_r", -1),
    ("02_group_affinity.png", affinity, "Group normalized-angle affinity", "Cingulate vertex", "viridis", 0),
]:
    fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
    im = ax.imshow(
        block_means(matrix), aspect="auto", interpolation="nearest",
        cmap=cmap, vmin=low, vmax=1,
        extent=(0, matrix.shape[1], matrix.shape[0], 0),
    )
    ax.set(title=f"{title} | display block means",
           xlabel=xlabel, ylabel="Cingulate vertex")
    fig.colorbar(im, ax=ax)
    save_figure(fig, FIGURES / filename)
del affinity

palette = plt.get_cmap("tab20").colors
vertex_colors = [palette[int(roi) - 175] for roi in roi_labels]

fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), layout="constrained")
for ax, index in zip(axes[:2], [1, 2]):
    ax.scatter(scores[:, 0], scores[:, index], c=vertex_colors, s=5, linewidths=0)
    ax.set(xlabel="G1", ylabel=G_NAMES[index], title=f"G1 vs {G_NAMES[index]}")
axes[2].plot([1, 2, 3], weights[:3], "o-")
axes[2].set_xticks([1, 2, 3], G_NAMES)
axes[2].set(ylabel="Multiscale diffusion weight", title="Scree plot")
save_figure(fig, FIGURES / "03_embedding_2D_scree.png")

fig = plt.figure(figsize=(9, 7))
ax = fig.add_subplot(111, projection="3d")
ax.scatter(*scores.T, c=vertex_colors, s=6, linewidths=0, depthshade=False)
ax.set(xlabel="G1", ylabel="G2", zlabel="G3", title="Group cingulate embedding")
ax.set_box_aspect(np.maximum(np.ptp(scores, axis=0), 1e-12))
ax.view_init(elev=22, azim=-60)
save_figure(fig, FIGURES / "04_embedding_3D.png")

surface_models = {
    STRUCTURES[str(structure)]: (columns, model.vertex)
    for structure, columns, model in source_brain.iter_structures()
}

fig = plt.figure(figsize=(12, 10), layout="constrained")
grid = fig.add_gridspec(3, 3, width_ratios=[1, 1, 0.045])

for g, name in enumerate(G_NAMES):
    limit = float(np.max(np.abs(scores[:, g]))) or 1.0
    for column, (side, hemi) in enumerate([("L", "left"), ("R", "right")]):
        columns, vertices = surface_models[side]
        data = np.full(N_MESH, np.nan)
        data[vertices] = scores[columns, g]
        ax = fig.add_subplot(grid[g, column], projection="3d")
        plot_surf_stat_map(
            str(meshes[side]), data, hemi=hemi, view="medial",
            engine="matplotlib", cmap="RdBu_r", vmin=-limit, vmax=limit,
            symmetric_cbar=True, threshold=None, colorbar=False,
            figure=fig, axes=ax, title=f"{name} | {hemi} medial",
        )

    scale = plt.cm.ScalarMappable(norm=Normalize(-limit, limit), cmap="RdBu_r")
    fig.colorbar(scale, cax=fig.add_subplot(grid[g, 2]), label=name)

save_figure(fig, FIGURES / "05_group_G1_G3_medial.png")

fig, axes = plt.subplots(1, 3, figsize=(10, 6), layout="constrained", sharey=True)
for g, ax in enumerate(axes):
    values = roi_means[:, g]
    limit = float(np.max(np.abs(values))) or 1.0
    im = ax.imshow(values[:, None], cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
    ax.set_xticks([0], [G_NAMES[g]])
    ax.set_yticks(range(len(ROI_IDS)), [f"BNA {roi}" for roi in ROI_IDS])
    for i, value in enumerate(values):
        ax.text(0, i, f"{value:+.3f}", ha="center", va="center",
                color="white" if abs(value) > 0.65 * limit else "black")
    fig.colorbar(im, ax=ax, shrink=0.8)
save_figure(fig, FIGURES / "06_group_roi_scores.png")


# ============================================================
# 6. 网络连接相关热图和梯度山脊图
# ============================================================

network_names = [NETWORKS[i][0] for i in NETWORK_ORDER]
mean_network_r = np.empty((n_source, len(NETWORK_ORDER)))
target_counts = []

for j, network in enumerate(NETWORK_ORDER):
    columns = np.flatnonzero(target_yeo == network)
    target_counts.append(len(columns))
    for start in range(0, n_source, BLOCK_ROWS):
        rows = slice(start, start + BLOCK_ROWS)
        mean_network_r[rows, j] = group_r[rows, columns].mean(axis=1, dtype=np.float64)

del group_r

write_csv(
    NETWORK_FIGURES / "01_vertex_network_connectivity.csv",
    ["hemisphere", "vertex_id", "BNA_label", "vertex_Yeo_network",
     *G_NAMES, *[f"mean_r_to_{name}" for name in network_names]],
    (
        [("L", "R")[side], vertex, roi_labels[i],
         NETWORKS.get(source_yeo[i], ("", ""))[0],
         *scores[i], *mean_network_r[i]]
        for i, (side, vertex) in enumerate(zip(*source))
    ),
)

correlations = np.full((3, len(NETWORK_ORDER)), np.nan)
for g in range(3):
    for j in range(len(NETWORK_ORDER)):
        x, y = scores[:, g], mean_network_r[:, j]
        if np.ptp(x) > 0 and np.ptp(y) > 0:
            correlations[g, j] = pearsonr(x, y)[0]

write_csv(
    NETWORK_FIGURES / "02_gradient_network_correlations.csv",
    ["gradient", "outside_network", "pearson_r",
     "n_cingulate_vertices", "n_outside_network_vertices"],
    (
        [name, network_names[j], correlations[g, j], n_source, target_counts[j]]
        for g, name in enumerate(G_NAMES) for j in range(len(NETWORK_ORDER))
    ),
)

fig, ax = plt.subplots(figsize=(9, 3.8), layout="constrained")
im = ax.imshow(correlations, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
ax.set_xticks(range(len(NETWORK_ORDER)), network_names)
ax.set_yticks(range(3), G_NAMES)
ax.set(xlabel="Outside-cortex Yeo network",
       title="Gradient score vs. mean network connectivity")

for (g, j), value in np.ndenumerate(correlations):
    ax.text(
        j, g, f"{value:+.2f}" if np.isfinite(value) else "NA",
        ha="center", va="center",
        color="white" if abs(value) > 0.55 else "black",
    )

fig.colorbar(im, ax=ax, label="Spatial Pearson r")
save_figure(fig, NETWORK_FIGURES / "02_gradient_network_correlations.png")


def draw_ridges(ax, values, groups, x_grid, title):
    ticks, labels = [], []
    for i, (name, mask, color) in enumerate(groups):
        baseline = len(groups) - 1 - i
        subset = values[mask]
        ticks.append(baseline)
        labels.append(f"{name} (n={len(subset)})")
        ax.hlines(baseline, x_grid[0], x_grid[-1], color="0.65", lw=0.6)

        if len(subset) >= 3 and np.ptp(subset) > 1e-12:
            density = gaussian_kde(subset)(x_grid)
            height = 0.85 * density / density.max()
            ax.fill_between(x_grid, baseline, baseline + height, color=color, alpha=0.85)
            ax.plot(x_grid, baseline + height, color="0.25", lw=0.6)
        elif len(subset):
            ax.plot(subset, np.full(len(subset), baseline), "|", color=color)

    ax.axvline(0, color="0.5", ls="--", lw=0.7)
    ax.set_yticks(ticks, labels)
    ax.set(xlim=(x_grid[0], x_grid[-1]), ylim=(-0.3, len(groups)), title=title)
    ax.tick_params(axis="y", length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)


network_groups = [
    (NETWORKS[i][0], source_yeo == i, NETWORKS[i][1])
    for i in NETWORK_ORDER
]
roi_groups = [
    (f"BNA {roi}", roi_labels == roi, palette[j])
    for j, roi in enumerate(ROI_IDS)
]

for g, name in enumerate(G_NAMES):
    values = scores[:, g]
    margin = max(0.10 * float(np.ptp(values)), 1e-6)
    x_grid = np.linspace(values.min() - margin, values.max() + margin, 450)
    fig, axes = plt.subplots(
        1, 2, figsize=(12, 7.5), sharex=True, layout="constrained"
    )
    draw_ridges(axes[0], values, network_groups, x_grid, "Yeo networks")
    draw_ridges(axes[1], values, roi_groups, x_grid, "Brainnetome subregions")
    for ax in axes:
        ax.set_xlabel(f"Group {name} score")
    fig.suptitle(f"Cingulate {name} | vertex score distributions")
    save_figure(fig, NETWORK_FIGURES / f"03_group_{name}_ridgelines.png")

print(f"\n全部完成。组梯度纳入 {len(included)} 人，共 {total_frames} 帧。")
print(f"结果目录：{OUT}")
print(f"组图目录：{FIGURES}")
print(f"网络图和表格：{NETWORK_FIGURES}")

if SHOW_FIGURES:
    plt.show()
