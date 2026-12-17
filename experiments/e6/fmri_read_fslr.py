from pathlib import Path
import csv

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from brainspace.gradient import GradientMaps
from nilearn.plotting import plot_surf_stat_map


ROOT = Path(r"example/data\fMRI\MCAD")

BOLD = (
    ROOT / "MCAD_clean" / "sub-EXAMPLEA"
    / "sub-EXAMPLEA_ses-1_task-rest_run-0_space-fsLR_den-91k_bold_filter.dtseries.nii"
)
HERE = Path(__file__).resolve().parent
ATLAS = tuple(HERE / f"Fan_2016.32k.{hemi}.label.gii" for hemi in ("L", "R"))
MESHES = tuple(
    HERE / f"tpl-fsLR_den-32k_hemi-{hemi}_midthickness.surf.gii"
    for hemi in ("L", "R")
)
OUTPUT = HERE / "sub-EXAMPLEA_Brainnetome_fsLR"
CHECK_ONLY = False
CG_LABELS = np.arange(175, 189)
CG_SURFACE_KEYS = np.arange(88, 95)


def save_medial_plot(meshes, maps, filename, *, is_mask):
    """画左右半球内侧面。"""
    fig, axes = plt.subplots(
        1, 2, figsize=(11, 5), subplot_kw={"projection": "3d"}
    )

    if is_mask:
        vmin, vmax, threshold, cmap = 0, 1, 0.5, "Reds"
    else:
        limit = max(float(np.nanmax(np.abs(values))) for values in maps)
        vmin, vmax, threshold, cmap = -limit, limit, None, "RdBu_r"

    for i, hemi in enumerate(("left", "right")):
        plot_surf_stat_map(
            surf_mesh=str(meshes[i]),
            stat_map=maps[i],
            hemi=hemi,
            view="medial",
            cmap=cmap,
            threshold=threshold,
            vmin=vmin,
            vmax=vmax,
            colorbar=(not is_mask and i == 1),
            axes=axes[i],
            figure=fig,
            title=f"{hemi.capitalize()} medial",
        )

    fig.savefig(OUTPUT / filename, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    for path in (BOLD, *ATLAS, *MESHES):
        if not path.is_file():
            raise FileNotFoundError(f"找不到文件：{path}")

    OUTPUT.mkdir(parents=True, exist_ok=True)

    # 1. 读取已发表的 Brainnetome fsLR 32k 皮层标签。
    # DiedrichsenLab/fs_LR_32 的 Fan_2016 标签每侧重新编号。
    # 键 88–94 对应左侧 BNA 175、177、…、187，右侧 176、178、…、188。
    surface_labels = []
    for side, path in enumerate(ATLAS):
        atlas = nib.load(path)
        hemisphere = ("CortexLeft", "CortexRight")[side]
        if atlas.meta.get("AnatomicalStructurePrimary") != hemisphere:
            raise ValueError(f"表面标签的半球标记不匹配：{path}")
        keys = np.asarray(atlas.agg_data())
        if keys.shape != (32492,) or not np.isin(CG_SURFACE_KEYS, keys).all():
            raise ValueError(f"表面标签的顶点数或扣带回编号不符合预期：{path}")
        labels = np.zeros(keys.shape, dtype=np.int16)
        for key, bna_id in zip(CG_SURFACE_KEYS, CG_LABELS[side::2]):
            labels[keys == key] = bna_id
        surface_labels.append(labels)

    # 2. 用 CIFTI 文件中的顶点 ID 找到每个顶点对应的 BOLD 列。
    bold = nib.load(BOLD)
    brain_axis = bold.header.get_axis(1)
    bold_data = np.asanyarray(bold.dataobj)
    structures = {
        name: (section, model)
        for name, section, model in brain_axis.iter_structures()
    }

    selected = []
    for hemi, structure, labels in zip(
        ("L", "R"),
        ("CIFTI_STRUCTURE_CORTEX_LEFT", "CIFTI_STRUCTURE_CORTEX_RIGHT"),
        surface_labels,
    ):
        section, model = structures[structure]
        if labels.shape != (brain_axis.nvertices[structure],):
            raise ValueError(f"{hemi} 半球的表面标签与 CIFTI 网格不匹配。")

        vertex_ids = model.vertex
        in_roi = np.isin(labels[vertex_ids], CG_LABELS)
        vertices = vertex_ids[in_roi]
        columns = np.arange(bold.shape[1])[section][in_roi]
        signals = np.asarray(bold_data[:, columns], dtype=np.float32)

        # 只保留数值有限且有时间变化的顶点。
        valid = np.isfinite(signals).all(axis=0)
        valid[valid] = np.std(signals[:, valid], axis=0) > 0
        vertices = vertices[valid]
        signals = signals[:, valid]

        if vertices.size == 0:
            raise ValueError(f"{hemi} 半球没有选到有效的扣带回顶点。")

        roi_labels = np.zeros_like(labels)
        roi_labels[vertices] = labels[vertices]
        np.save(OUTPUT / f"{hemi}_Brainnetome_cingulate_labels.npy", roi_labels)
        selected.append((hemi, vertices, labels[vertices], signals, roi_labels))

        ids, counts = np.unique(labels[vertices], return_counts=True)
        print(f"{hemi} 半球有效顶点数：{vertices.size}")
        print("各标签顶点数：", dict(zip(ids.tolist(), counts.tolist())))

    save_medial_plot(
        MESHES,
        [(item[4] > 0).astype(float) for item in selected],
        "01_roi_mask.png",
        is_mask=True,
    )
    print(f"输出目录：{OUTPUT}")

    found_labels = np.unique(np.concatenate([item[2] for item in selected]))
    missing = np.setdiff1d(CG_LABELS, found_labels)
    if missing.size:
        print("以下亚区没有匹配到有效顶点：", missing.tolist())

    if CHECK_ONLY:
        print("请先打开 01_roi_mask.png 核对位置，确认后改 CHECK_ONLY = False。")
        return

    if missing.size:
        raise ValueError("部分扣带回亚区未覆盖，请先检查掩膜和 CIFTI 顶点对应关系。")

    # 3. 计算扣带回内部 Pearson 相关。时间在行，顶点在列。
    timeseries = np.concatenate([item[3] for item in selected], axis=1)
    centered = timeseries - timeseries.mean(axis=0, keepdims=True)
    normalized = centered / np.linalg.norm(centered, axis=0, keepdims=True)
    correlation = normalized.T @ normalized
    np.clip(correlation, -1, 1, out=correlation)
    np.fill_diagonal(correlation, 1)
    np.save(OUTPUT / "02_correlation.npy", correlation)

    fig, ax = plt.subplots(figsize=(7, 6))
    heatmap = ax.imshow(
        correlation, cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest"
    )
    ax.set(xlabel="Cingulate vertex", ylabel="Cingulate vertex")
    fig.colorbar(heatmap, ax=ax, label="Pearson r")
    fig.savefig(OUTPUT / "02_correlation.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 4. 去掉自相关，再按连接模式的相似度计算 G1。
    np.fill_diagonal(correlation, 0)
    model = GradientMaps(
        n_components=1,
        approach="dm",
        kernel="normalized_angle",
        random_state=0,
    )
    model.fit(correlation, sparsity=0.9)
    g1 = model.gradients_[:, 0]

    # 5. 按同一顶点顺序保存结果，并将 G1 放回左右半球。
    surface_g1 = []
    offset = 0
    with (OUTPUT / "03_vertex_G1.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:
        writer = csv.writer(file)
        writer.writerow(["matrix_index", "hemisphere", "vertex_id", "BNA_label", "G1"])
        for hemi, vertices, labels, _, roi_labels in selected:
            values = g1[offset:offset + vertices.size]
            surface_map = np.full(roi_labels.shape, np.nan)
            surface_map[vertices] = values
            surface_g1.append(surface_map)
            for i, (vertex, label, value) in enumerate(zip(vertices, labels, values)):
                writer.writerow([offset + i, hemi, int(vertex), int(label), float(value)])
            offset += vertices.size

    save_medial_plot(MESHES, surface_g1, "03_G1_medial.png", is_mask=False)
    print(f"时间序列矩阵：{timeseries.shape}")
    print(f"顶点相关矩阵：{correlation.shape}")
    print(f"G1 已保存到：{OUTPUT}")


if __name__ == "__main__":
    main()
