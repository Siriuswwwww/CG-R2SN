from pathlib import Path
import inspect
import warnings

import nibabel as nib
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, LinearSegmentedColormap
from matplotlib.cm import ScalarMappable

import nilearn
from nilearn import datasets, surface, plotting


# ============================================================
# 1. 路径及绘图设置
# ============================================================

# BNA 246图谱
ATLAS_PATH = Path(
    r"example/project\材料参考\BN_Atlas_246_2mm.nii.gz"
)

# MCAD外部验证结果目录
RESULT_ROOT = Path(
    r"example/project\result\e4\MCAD_external_result_6"
)

# 原开发队列结果目录
MODEL_ROOT = Path(
    r"example/project\result\e3\10.23"
    r"\result_1_full_SHAP_20261023"
)

# external：绘制MCAD外部验证结果
# original：绘制原开发队列结果
DATASET = "external"

# percent：14个扣带回亚区的贡献百分比
# contribution：未归一化的脑区SHAP贡献
VALUE_COLUMN = "percent"

# 标准脑表面缓存目录
SURFACE_CACHE = Path(
    r"example/project\材料参考\nilearn_surface_cache"
)

# fsaverage5速度较快
# 如需要更细致的网格，可改为fsaverage6
SURFACE_MESH = "fsaverage5"

# inflated：膨胀表面，更容易看到沟内脑区
# pial：保留自然脑沟外观
SURFACE_STYLE = "inflated"

# 保存分辨率
SAVE_DPI = 400

TASKS = [
    ("AD_vs_NC", "AD vs NC"),
    ("MCI_vs_NC", "MCI vs NC"),
    ("AD_vs_MCI", "AD vs MCI"),
]

# BNA扣带回编号及名称
REGION_INFO = {
    175: ("CG_L_7_1", "A23d", "L"),
    176: ("CG_R_7_1", "A23d", "R"),
    177: ("CG_L_7_2", "A24rv", "L"),
    178: ("CG_R_7_2", "A24rv", "R"),
    179: ("CG_L_7_3", "A32p", "L"),
    180: ("CG_R_7_3", "A32p", "R"),
    181: ("CG_L_7_4", "A23v", "L"),
    182: ("CG_R_7_4", "A23v", "R"),
    183: ("CG_L_7_5", "A24cd", "L"),
    184: ("CG_R_7_5", "A24cd", "R"),
    185: ("CG_L_7_6", "A23c", "L"),
    186: ("CG_R_7_6", "A23c", "R"),
    187: ("CG_L_7_7", "A32sg", "L"),
    188: ("CG_R_7_7", "A32sg", "R"),
}

EXPECTED_IDS = set(REGION_INFO)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.unicode_minus": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})

# 贡献度渐变色：浅黄 → 橙色 → 深红
CONTRIBUTION_CMAP = LinearSegmentedColormap.from_list(
    "cingulate_contribution",
    [
        "#FFF3CF",
        "#FDD58A",
        "#F9A65A",
        "#EC7045",
        "#CF3E38",
        "#8F1838",
    ],
    N=256,
)


# ============================================================
# 2. 定位贡献表
# ============================================================

def get_table_path(task):
    if DATASET == "external":
        candidates = [
            RESULT_ROOT
            / task
            / "shap"
            / "cingulate_14_region_contribution.csv",

            RESULT_ROOT
            / task
            / "shap"
            / "SHAP_cingulate_regions_percent.csv",
        ]

    elif DATASET == "original":
        candidates = [
            MODEL_ROOT
            / task
            / "shap"
            / "cingulate_14_region_contribution_ranking.csv",

            MODEL_ROOT
            / task
            / "shap"
            / "cingulate_14_region_contribution.csv",

            RESULT_ROOT
            / "original_data_region_percent"
            / task
            / "original_cingulate_region_percent.csv",
        ]

    else:
        raise ValueError(
            "DATASET只能设置为'external'或'original'。"
        )

    for path in candidates:
        if path.is_file():
            return path

    attempted = "\n".join(str(path) for path in candidates)

    raise FileNotFoundError(
        f"\n找不到{task}的脑区贡献表。\n"
        f"已经检查以下位置：\n{attempted}\n"
        "请确认结果目录正确，并且该任务已经保存脑区贡献表。"
    )


# ============================================================
# 3. 读取、核对贡献值
# ============================================================

def load_contribution_table(task):
    path = get_table_path(task)

    print(f"\n读取贡献表：{path}")

    table = pd.read_csv(
        path,
        encoding="utf-8-sig"
    )

    table.columns = table.columns.astype(str).str.strip()

    # 兼容只有R1_L等编码、没有BNA_ID的表
    if "BNA_ID" not in table.columns:
        if "region" not in table.columns:
            raise ValueError(
                f"{path.name}缺少BNA_ID或region列。"
            )

        bna_map = {
            f"R{i // 2 + 1}_{'L' if i % 2 == 0 else 'R'}":
                175 + i
            for i in range(14)
        }

        table["BNA_ID"] = (
            table["region"]
            .astype(str)
            .str.strip()
            .map(bna_map)
        )

    ids = pd.to_numeric(
        table["BNA_ID"],
        errors="raise"
    ).to_numpy(dtype=float)

    if not np.isfinite(ids).all():
        raise ValueError(
            f"{task}存在缺失或无法识别的BNA编号。"
        )

    if not np.equal(ids, np.rint(ids)).all():
        raise ValueError(
            f"{task}的BNA编号必须为整数。"
        )

    table["BNA_ID"] = ids.astype(int)

    if table["BNA_ID"].duplicated().any():
        raise ValueError(
            f"{task}存在重复BNA编号。"
        )

    if set(table["BNA_ID"]) != EXPECTED_IDS:
        missing = sorted(
            EXPECTED_IDS - set(table["BNA_ID"])
        )
        extra = sorted(
            set(table["BNA_ID"]) - EXPECTED_IDS
        )

        raise ValueError(
            f"{task}应恰好包含175—188这14个扣带回亚区。\n"
            f"缺少：{missing}\n"
            f"额外编号：{extra}"
        )

    # 若有原始贡献值，按14亚区总和计算百分比
    if "contribution" in table.columns:
        contributions = pd.to_numeric(
            table["contribution"],
            errors="raise"
        ).to_numpy(dtype=float)

        if (
            not np.isfinite(contributions).all()
            or (contributions < 0).any()
            or contributions.sum() <= 0
        ):
            raise ValueError(
                f"{task}的contribution列包含无效贡献值。"
            )

        table["contribution"] = contributions

        if VALUE_COLUMN == "percent":
            table["percent"] = (
                contributions
                / contributions.sum()
                * 100.0
            )

    if VALUE_COLUMN not in table.columns:
        raise ValueError(
            f"{task}的表格缺少{VALUE_COLUMN}列。"
        )

    values = pd.to_numeric(
        table[VALUE_COLUMN],
        errors="raise"
    ).to_numpy(dtype=float)

    if (
        not np.isfinite(values).all()
        or (values < 0).any()
        or values.sum() <= 0
    ):
        raise ValueError(
            f"{task}的绘图数值包含缺失、负数或全部为0。"
        )

    if (
        VALUE_COLUMN == "percent"
        and not np.isclose(
            values.sum(),
            100.0,
            atol=0.01
        )
    ):
        raise ValueError(
            f"{task}的percent合计为{values.sum():.6f}，"
            "不是100%，请核对贡献表。"
        )

    table[VALUE_COLUMN] = values

    # 补充完整标签，便于输出核对
    table["BNA_label"] = table["BNA_ID"].map(
        lambda roi: REGION_INFO[roi][0]
    )

    table["anatomical_code"] = table["BNA_ID"].map(
        lambda roi: REGION_INFO[roi][1]
    )

    table["hemisphere"] = table["BNA_ID"].map(
        lambda roi: REGION_INFO[roi][2]
    )

    table = table.sort_values(
        "BNA_ID"
    ).reset_index(drop=True)

    print(
        table[
            [
                "BNA_ID",
                "BNA_label",
                VALUE_COLUMN,
            ]
        ].to_string(index=False)
    )

    return table


# ============================================================
# 4. 获取标准脑表面
# ============================================================

def load_standard_surface():
    SURFACE_CACHE.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n正在读取标准脑表面……")
    print(f"Nilearn版本：{nilearn.__version__}")
    print(f"表面类型：{SURFACE_MESH}")
    print(f"缓存目录：{SURFACE_CACHE}")
    print("首次运行可能需要联网获取，后续重复使用缓存。")

    try:
        fsaverage = datasets.fetch_surf_fsaverage(
            mesh=SURFACE_MESH,
            data_dir=str(SURFACE_CACHE),
        )

    except Exception as exc:
        raise RuntimeError(
            "标准脑表面获取失败。\n"
            "请检查网络连接，或确认缓存文件是否完整。\n"
            f"缓存目录：{SURFACE_CACHE}\n"
            f"原始错误：{exc}"
        ) from exc

    required_keys = [
        "pial_left",
        "pial_right",
        "white_left",
        "white_right",
        "sulc_left",
        "sulc_right",
    ]

    if SURFACE_STYLE == "inflated":
        required_keys += [
            "infl_left",
            "infl_right",
        ]

    for key in required_keys:
        if key not in fsaverage:
            raise KeyError(
                f"标准表面缺少必要文件：{key}"
            )

    return fsaverage


# ============================================================
# 5. 将BNA离散标签投影到表面
# ============================================================

def project_atlas_labels(atlas_img, fsaverage):
    projected = {}
    coverage_rows = []

    # 0.12及以上版本支持nearest_most_frequent
    version_parts = nilearn.__version__.split(".")

    try:
        major = int(version_parts[0])
        minor = int(version_parts[1])
    except (ValueError, IndexError):
        major, minor = 0, 0

    supports_mode_sampling = (
        major >= 1
        or (major == 0 and minor >= 12)
    )

    for hemi in ["left", "right"]:
        print(f"\n正在投影{hemi}半球脑区标签……")

        kwargs = dict(
            img=atlas_img,
            surf_mesh=fsaverage[f"pial_{hemi}"],
            inner_mesh=fsaverage[f"white_{hemi}"],
            kind="depth",
        )

        if supports_mode_sampling:
            texture = surface.vol_to_surf(
                **kwargs,
                interpolation="nearest_most_frequent",
                depth=np.linspace(0.1, 0.9, 9),
            )

        else:
            # 旧版采用单个中间深度的最近邻，
            # 避免跨深度平均BNA脑区编号。
            texture = surface.vol_to_surf(
                **kwargs,
                interpolation="nearest",
                depth=[0.5],
            )

        labels = np.rint(
            np.nan_to_num(
                texture,
                nan=0.0,
                posinf=0.0,
                neginf=0.0
            )
        ).astype(np.int16)

        # 限制左右半球归属
        hemisphere_ids = (
            np.arange(175, 189, 2)
            if hemi == "left"
            else np.arange(176, 189, 2)
        )

        labels[
            ~np.isin(labels, hemisphere_ids)
        ] = 0

        projected[hemi] = labels

        missing_ids = []

        for roi_id in hemisphere_ids:
            vertex_count = int(
                np.count_nonzero(labels == roi_id)
            )

            coverage_rows.append({
                "BNA_ID": int(roi_id),
                "BNA_label": REGION_INFO[int(roi_id)][0],
                "hemisphere": hemi,
                "surface_vertex_count": vertex_count,
            })

            print(
                f"{roi_id} "
                f"{REGION_INFO[int(roi_id)][0]}："
                f"{vertex_count}个表面顶点"
            )

            if vertex_count == 0:
                missing_ids.append(int(roi_id))

        if missing_ids:
            warnings.warn(
                f"{hemi}半球以下脑区未投影到表面："
                f"{missing_ids}。\n"
                "可以尝试将SURFACE_MESH改为fsaverage6，"
                "并结合原始切片图核对。\n"
                "代码不会为未投影区域伪造贡献值。"
            )

        if not np.any(labels):
            raise RuntimeError(
                f"{hemi}半球没有任何扣带回顶点。\n"
                "请核对图谱空间、图谱文件与标准表面。"
            )

    return projected, pd.DataFrame(coverage_rows)


# ============================================================
# 6. 单个三维脑表面面板
# ============================================================

def draw_surface_panel(
    fig,
    ax,
    fsaverage,
    hemi,
    values,
    vmax,
):
    if SURFACE_STYLE == "inflated":
        mesh = fsaverage[f"infl_{hemi}"]
    else:
        mesh = fsaverage[f"pial_{hemi}"]

    kwargs = dict(
        surf_mesh=mesh,
        stat_map=values,
        bg_map=fsaverage[f"sulc_{hemi}"],
        hemi=hemi,
        view="medial",
        engine="matplotlib",
        cmap=CONTRIBUTION_CMAP,
        colorbar=False,
        threshold=1e-12,
        vmin=0.0,
        vmax=vmax,
        symmetric_cbar=False,
        avg_method="median",
        bg_on_data=False,
        alpha=1.0,
        axes=ax,
        figure=fig,
    )

    # 兼容部分Nilearn版本的参数差异
    parameters = inspect.signature(
        plotting.plot_surf_stat_map
    ).parameters

    if "engine" not in parameters:
        kwargs.pop("engine")

    plotting.plot_surf_stat_map(**kwargs)

    ax.set_axis_off()


# ============================================================
# 7. 绘制三行两列贡献图
# ============================================================

def plot_all_tasks(
    tables,
    fsaverage,
    projected_labels,
    save_dir,
):
    vmax = max(
        float(table[VALUE_COLUMN].max())
        for table in tables.values()
    )

    if not np.isfinite(vmax) or vmax <= 0:
        raise ValueError("无法确定有效的统一色标范围。")

    norm = Normalize(
        vmin=0.0,
        vmax=vmax
    )

    fig = plt.figure(
        figsize=(12, 12),
        dpi=160,
        facecolor="white"
    )

    grid = fig.add_gridspec(
        nrows=3,
        ncols=2,
        left=0.10,
        right=0.90,
        bottom=0.13,
        top=0.89,
        wspace=0.02,
        hspace=0.03,
    )

    for row, (task, task_title) in enumerate(TASKS):
        lookup = (
            tables[task]
            .set_index("BNA_ID")[VALUE_COLUMN]
            .to_dict()
        )

        for col, hemi in enumerate(["left", "right"]):
            labels = projected_labels[hemi]

            values = np.zeros(
                labels.shape,
                dtype=float
            )

            # 投影后的脑区标签 → 对应贡献值
            for roi_id, contribution in lookup.items():
                values[labels == roi_id] = float(
                    contribution
                )

            ax = fig.add_subplot(
                grid[row, col],
                projection="3d"
            )

            draw_surface_panel(
                fig=fig,
                ax=ax,
                fsaverage=fsaverage,
                hemi=hemi,
                values=values,
                vmax=vmax,
            )

            # 保存用于核对的表面顶点数值
            np.save(
                save_dir
                / f"{task}_{hemi}_surface_values.npy",
                values
            )

        row_position = grid[row, 0].get_position(fig)

        fig.text(
            0.045,
            (row_position.y0 + row_position.y1) / 2,
            task_title,
            ha="center",
            va="center",
            rotation=90,
            fontsize=13,
            fontweight="semibold",
            color="#263445",
        )

    # 左右半球标题
    left_position = grid[0, 0].get_position(fig)
    right_position = grid[0, 1].get_position(fig)

    for position, title in [
        (left_position, "Left hemisphere | Medial"),
        (right_position, "Right hemisphere | Medial"),
    ]:
        fig.text(
            (position.x0 + position.x1) / 2,
            0.915,
            title,
            ha="center",
            va="center",
            fontsize=13,
            fontweight="medium",
            color="#374151",
        )

    dataset_title = (
        "MCAD external validation"
        if DATASET == "external"
        else "Original internal test data"
    )

    fig.suptitle(
        "Cingulate regional SHAP contributions",
        y=0.98,
        fontsize=19,
        fontweight="semibold",
        color="#263445",
    )

    fig.text(
        0.5,
        0.948,
        dataset_title,
        ha="center",
        va="center",
        fontsize=12,
        color="#6B7280",
    )

    # 三个任务统一色条
    colorbar_ax = fig.add_axes(
        [0.32, 0.080, 0.36, 0.014]
    )

    mappable = ScalarMappable(
        norm=norm,
        cmap=CONTRIBUTION_CMAP
    )
    mappable.set_array([])

    colorbar = fig.colorbar(
        mappable,
        cax=colorbar_ax,
        orientation="horizontal",
    )

    colorbar.outline.set_visible(False)

    colorbar.ax.tick_params(
        labelsize=10,
        length=3
    )

    if VALUE_COLUMN == "percent":
        colorbar_label = "Regional contribution (%)"

        footnote = (
            "Relative contribution within 14 cingulate subregions; "
            "each task sums to 100%."
        )
    else:
        colorbar_label = (
            "Allocated mean absolute SHAP (log-odds)"
        )

        footnote = (
            "Feature mean absolute SHAP allocated to "
            "cingulate subregions."
        )

    colorbar.set_label(
        colorbar_label,
        fontsize=11,
        labelpad=7
    )

    fig.text(
        0.5,
        0.025,
        footnote,
        ha="center",
        va="center",
        fontsize=9,
        color="#6B7280",
    )

    output_stem = save_dir / (
        f"cingulate_medial_{DATASET}_{VALUE_COLUMN}"
    )

    png_path = output_stem.with_suffix(".png")
    pdf_path = output_stem.with_suffix(".pdf")

    print("\n正在保存PNG……")

    fig.savefig(
        png_path,
        dpi=SAVE_DPI,
        facecolor="white",
        bbox_inches="tight",
        pad_inches=0.15,
    )

    print("正在保存PDF……")

    fig.savefig(
        pdf_path,
        facecolor="white",
        bbox_inches="tight",
        pad_inches=0.15,
    )

    plt.close(fig)

    return png_path, pdf_path


# ============================================================
# 8. 主程序
# ============================================================

def main():
    if DATASET not in {"external", "original"}:
        raise ValueError(
            "DATASET必须为external或original。"
        )

    if VALUE_COLUMN not in {"percent", "contribution"}:
        raise ValueError(
            "VALUE_COLUMN必须为percent或contribution。"
        )

    if SURFACE_STYLE not in {"inflated", "pial"}:
        raise ValueError(
            "SURFACE_STYLE必须为inflated或pial。"
        )

    if not ATLAS_PATH.is_file():
        raise FileNotFoundError(
            f"找不到BNA图谱：\n{ATLAS_PATH}"
        )

    save_dir = Path(
        r"example/project\result\e4\脑区展示_1"
    )

    save_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 65)
    print("扣带回脑区贡献度：左右半球三维内侧面")
    print("=" * 65)
    print(f"数据集：{DATASET}")
    print(f"绘图数值：{VALUE_COLUMN}")
    print(f"图谱：{ATLAS_PATH}")
    print(f"输出目录：{save_dir}")

    # 先核对三个任务的贡献表，再获取标准表面
    tables = {
        task: load_contribution_table(task)
        for task, _ in TASKS
    }

    fsaverage = load_standard_surface()

    print("\n读取BNA图谱……")

    original_atlas = nib.load(
        str(ATLAS_PATH)
    )

    raw_data = original_atlas.get_fdata()

    if not np.isfinite(raw_data).all():
        raise ValueError(
            "图谱包含NaN或无穷值，请核对图谱文件。"
        )

    if not np.allclose(
        raw_data,
        np.rint(raw_data),
        atol=1e-5,
        rtol=0
    ):
        raise ValueError(
            "输入图像不是整数标签图谱，请核对BNA文件。"
        )

    atlas_data = np.rint(
        raw_data
    ).astype(np.int16)

    present_ids = set(
        np.unique(atlas_data).tolist()
    )

    missing_ids = sorted(
        EXPECTED_IDS - present_ids
    )

    if missing_ids:
        raise ValueError(
            f"BNA图谱中缺少扣带回编号：{missing_ids}"
        )

    # 保留完整图谱进行标签投影，
    # 投影后再提取左右扣带回，避免改变采样竞争关系。
    atlas_img = nib.Nifti1Image(
        atlas_data,
        original_atlas.affine
    )

    projected_labels, coverage = project_atlas_labels(
        atlas_img=atlas_img,
        fsaverage=fsaverage,
    )

    coverage.to_csv(
        save_dir / "surface_region_coverage.csv",
        index=False,
        encoding="utf-8-sig"
    )

    for hemi, labels in projected_labels.items():
        np.save(
            save_dir / f"BNA_cingulate_{hemi}_labels.npy",
            labels
        )

    png_path, pdf_path = plot_all_tasks(
        tables=tables,
        fsaverage=fsaverage,
        projected_labels=projected_labels,
        save_dir=save_dir,
    )

    # 保存绘图源数值，原贡献文件保持不变
    combined = pd.concat(
        [
            table.assign(task=task)
            for task, table in tables.items()
        ],
        ignore_index=True
    )

    combined.to_csv(
        save_dir / "surface_plot_source_values.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\n" + "=" * 65)
    print("绘图完成")
    print("=" * 65)
    print(f"PNG：{png_path}")
    print(f"PDF：{pdf_path}")
    print(
        "脑区表面覆盖核对表："
        f"{save_dir / 'surface_region_coverage.csv'}"
    )
    print(
        "绘图源数值："
        f"{save_dir / 'surface_plot_source_values.csv'}"
    )
    print("\n颜色越深，表示脑区贡献越大。")
    print("灰色为未着色脑表面，不表示负贡献。")

    if VALUE_COLUMN == "percent":
        print(
            "百分比的分母为每个任务的14个扣带回亚区"
            "贡献总和，不是整个模型的贡献总和。"
        )


if __name__ == "__main__":
    main()