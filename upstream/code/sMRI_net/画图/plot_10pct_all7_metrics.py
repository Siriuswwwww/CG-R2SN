from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, ScalarFormatter


# ==================== 路径设置 ====================

INPUT_DIR = Path(
    r"example/project\result\e10\new_sub\group_ttests"
)

OUTPUT_DIR = INPUT_DIR / "final"

# ==================== 绘图设置 ====================

COLOR_NC = "#6DACC4"
COLOR_OTHER = "#E07D84"

POINT_SIZE = 2
POINT_ALPHA = 0.55
POINT_COLOR = "#454545"
POINT_JITTER = 0.055

SHOW_FIGURES = True

METRICS = [
    ("mean_clustering", r"$C_p$"),
    ("transitivity", r"$T$"),
    ("global_efficiency", r"$E_{\mathrm{glob}}$"),
    ("characteristic_path_length", r"$L_p$"),
    ("sigma", r"$\sigma$"),
    ("gamma", r"$\gamma$"),
    ("lambda_ratio", r"$\lambda$"),
]


def finite_values(series):
    """保留有限数值，不填补缺失值。"""
    values = pd.to_numeric(series, errors="coerce").to_numpy(float)
    return values[np.isfinite(values)]


def significance_label(tests, comparison, metric):
    """读取已有显著性结果，不重新计算检验。"""
    selected = tests.loc[
        (tests["comparison"] == comparison)
        & (tests["metric"] == metric)
    ]

    if len(selected) != 1:
        raise ValueError(
            f"{comparison} / {metric} 应对应一行检验结果，"
            f"实际找到 {len(selected)} 行。"
        )

    label = str(selected.iloc[0]["significance"]).strip()

    if label not in {"ns", "*", "**", "***", "****"}:
        raise ValueError(f"无法识别显著性标记：{label}")

    return label


def draw_panel(ax, values, groups, symbol, mark, limits, seed):
    positions = [0, 1]

    # 1. 小提琴分布
    for position, array, color in zip(
        positions, values, [COLOR_NC, COLOR_OTHER]
    ):
        if len(array) >= 2 and np.ptp(array) > 0:
            violin = ax.violinplot(
                [array],
                positions=[position],
                widths=0.60,
                showmeans=False,
                showmedians=False,
                showextrema=False,
                points=180,
                bw_method="scott",
            )

            for body in violin["bodies"]:
                body.set(
                    facecolor=color,
                    edgecolor="#333333",
                    linewidth=0.85,
                    alpha=1.0,
                    zorder=1,
                )

    # 2. 白色内部箱线
    box = ax.boxplot(
        values,
        positions=positions,
        widths=0.18,
        patch_artist=True,
        showfliers=False,
        whis=1.5,
        manage_ticks=False,
        zorder=3,
        boxprops={
            "facecolor": "white",
            "edgecolor": "#333333",
            "linewidth": 0.85,
        },
        medianprops={
            "color": "#111111",
            "linewidth": 1.15,
        },
        whiskerprops={
            "color": "#333333",
            "linewidth": 0.80,
        },
        capprops={
            "color": "#333333",
            "linewidth": 0.80,
        },
    )

    # 3. 全部样本的小散点，叠加在白色箱体上方
    rng = np.random.default_rng(seed)

    for position, array in zip(positions, values):
        x = position + rng.uniform(
            -POINT_JITTER,
            POINT_JITTER,
            size=len(array),
        )

        ax.scatter(
            x,
            array,
            s=POINT_SIZE,
            c=POINT_COLOR,
            alpha=POINT_ALPHA,
            edgecolors="none",
            zorder=5,
            rasterized=True,
        )

    # 中位数线置于散点上方
    for median in box["medians"]:
        median.set_zorder(6)

    # 4. 显著性括号，仅显示星号或 ns
    lower, upper = limits
    span = upper - lower

    if span <= 0:
        span = max(abs(upper) * 0.1, 0.01)

    bracket_y = upper + 0.09 * span
    bracket_height = 0.035 * span

    ax.plot(
        [0, 0, 1, 1],
        [
            bracket_y - bracket_height,
            bracket_y,
            bracket_y,
            bracket_y - bracket_height,
        ],
        color="#333333",
        linewidth=0.80,
        clip_on=False,
    )

    ax.text(
        0.5,
        bracket_y + 0.025 * span,
        mark,
        ha="center",
        va="bottom",
        fontsize=11,
    )

    # 5. 坐标轴
    ax.set_xlim(-0.58, 1.58)
    ax.set_ylim(lower - 0.08 * span, upper + 0.31 * span)
    ax.set_xticks(positions)
    ax.set_xticklabels(groups)
    ax.set_ylabel(symbol, fontsize=11)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.tick_params(
        axis="both",
        direction="out",
        length=3,
        width=0.75,
        labelsize=9,
        pad=3,
    )

    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))

    formatter = ScalarFormatter(useOffset=False)
    formatter.set_scientific(False)
    ax.yaxis.set_major_formatter(formatter)


def main():
    data_path = INPUT_DIR / "匹配后分析数据.csv"
    tests_path = INPUT_DIR / "全部_t检验_FDR_效应量.csv"

    for path in (data_path, tests_path):
        if not path.is_file():
            raise FileNotFoundError(f"找不到输入文件：{path}")

    data = pd.read_csv(data_path, encoding="utf-8-sig")
    tests = pd.read_csv(tests_path, encoding="utf-8-sig")

    # 新增：读取10%密度的gamma、lambda，以及上次已保存的补充检验。
    # 原来五项指标及其检验结果保持不变，不重新计算。
    small_world_path = (
        INPUT_DIR.parent / "06_small_world" / "small_world_metrics.csv"
    )
    extra_tests_path = (
        INPUT_DIR / "final" / "10pct_gamma_lambda"
        / "10pct_gamma_lambda_Welch_FDR_效应量.csv"
    )

    for path in (small_world_path, extra_tests_path):
        if not path.is_file():
            raise FileNotFoundError(f"找不到新增指标所需文件：{path}")

    small_world = pd.read_csv(small_world_path, encoding="utf-8-sig")
    if not np.allclose(small_world["density"], 0.10):
        raise ValueError("小世界结果表必须为10%密度。")

    data = data.merge(
        small_world[["subject", "sub", "gamma", "lambda_ratio"]],
        on=["subject", "sub"],
        how="left",
        validate="one_to_one",
        indicator="_gamma_lambda_merge",
    )
    if not data["_gamma_lambda_merge"].eq("both").all():
        raise ValueError("部分样本未匹配到gamma、lambda，请核对subject和sub。")
    data = data.drop(columns="_gamma_lambda_merge")

    extra_tests = pd.read_csv(extra_tests_path, encoding="utf-8-sig")
    extra_tests = extra_tests.loc[
        extra_tests["metric"].isin(["gamma", "lambda_ratio"])
    ].copy()
    if len(extra_tests) != 4 or not np.allclose(extra_tests["density"], 0.10):
        raise ValueError("新增检验表应包含10%密度下gamma、lambda的四项比较。")
    if tests["metric"].isin(["gamma", "lambda_ratio"]).any():
        raise ValueError("原检验表已有gamma或lambda，避免重复加入，请核对输入。")
    tests = pd.concat([tests, extra_tests], ignore_index=True)

    required = {"group_label"} | {key for key, _ in METRICS}
    missing = required - set(data.columns)

    if missing:
        raise ValueError(f"分析数据缺少列：{sorted(missing)}")

    test_required = {"comparison", "metric", "significance"}
    missing = test_required - set(tests.columns)

    if missing:
        raise ValueError(f"检验结果缺少列：{sorted(missing)}")

    data["group_label"] = (
        data["group_label"].astype(str).str.strip().str.upper()
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.linewidth": 0.80,
        "axes.unicode_minus": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    })

    # 同一指标在两张图中使用相同的纵轴范围
    limits = {}

    for key, _ in METRICS:
        array = finite_values(
            data.loc[
                data["group_label"].isin(["NC", "AD", "MCI"]),
                key,
            ]
        )

        if len(array) == 0:
            raise ValueError(f"{key} 没有可用数值。")

        limits[key] = (float(array.min()), float(array.max()))

    for disease in ["AD", "MCI"]:
        groups = ["NC", disease]
        comparison = f"{disease}_vs_NC"

        fig, axes = plt.subplots(3, 3, figsize=(7.5, 7.8))

        fig.subplots_adjust(
            left=0.10,
            right=0.985,
            bottom=0.09,
            top=0.98,
            wspace=0.72,
            hspace=0.45,
        )

        for index, (key, symbol) in enumerate(METRICS):
            values = [
                finite_values(
                    data.loc[data["group_label"] == group, key]
                )
                for group in groups
            ]

            if any(len(array) == 0 for array in values):
                raise ValueError(
                    f"{comparison} / {key} 某组没有可用数值。"
                )

            mark = significance_label(tests, comparison, key)

            draw_panel(
                ax=axes.flat[index],
                values=values,
                groups=groups,
                symbol=symbol,
                mark=mark,
                limits=limits[key],
                seed=2026 + index,
            )

            print(
                f"[绘图] {key}: "
                f"NC={len(values[0])}个点，"
                f"{disease}={len(values[1])}个点"
            )

        for unused_ax in list(axes.flat)[len(METRICS):]:
            unused_ax.axis("off")

        for extension in ["png", "svg", "pdf"]:
            output_path = (
                OUTPUT_DIR
                / f"NC_vs_{disease}_小提琴图.{extension}"
            )

            fig.savefig(
                output_path,
                dpi=400,
                bbox_inches="tight",
                pad_inches=0.08,
                facecolor="white",
            )

            print(f"[保存] {output_path}")

    print(f"\n完成，图片保存在：{OUTPUT_DIR}")

    if SHOW_FIGURES:
        plt.show()
    else:
        plt.close("all")


if __name__ == "__main__":
    main()