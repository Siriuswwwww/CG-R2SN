from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr, t, ttest_ind
from matplotlib.ticker import MaxNLocator
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

from pathlib import Path

# 输入：三个任务的配对预测 CSV
PRED_ROOT = Path(r"example/project\result\e6\result2_误分类")

# 输入：MCAD 临床总表
CLINICAL_FILE = Path(r"example/data\data_nii\MCAD_info_809_fmriprep_withTIV.xlsx")

# 输出：统计 Excel 和所有图片
OUT = Path(r"example/project\result\e6\result7_误分类")

SHEET_NAME = "Sheet1"
ID_COLUMN = "sub"
THRESHOLD = 0.5

# 左边是输出名称，右边是临床 Excel 中的实际列名。
COLUMN_NAMES = {
    "Age": "Age",
    "MMSE": "MMSE",
    "平均CDR": "平均",
    "延迟记忆": "延迟记忆",
    "原词辨认": "原词辨认",
    "新词辨认": "新词辨认",
    "MoCA": "MOCA",
    "eTIV": "eTIV",
    "TIV": "TIV",
}

TASKS = [
    ("AD_vs_NC", "AD", "NC"),
    ("MCI_vs_NC", "MCI", "NC"),
    ("AD_vs_MCI", "AD", "MCI"),
]
GROUPS = ["双对", "扣带回对海马错", "海马对扣带回错", "双错"]
GROUP_LABELS = ["双对", "扣带回对\n海马错", "海马对\n扣带回错", "双错"]
COLORS = ["#76A88E", "#2A788E", "#E3A33D", "#9E6A9E"]

CONTRASTS = [
    ("双错－双对", "双错", "双对"),
    ("两种单错之差", "扣带回对海马错", "海马对扣带回错"),
]
PROB_COLS = ["CG_阳性概率", "H_阳性概率"]
COGNITION = ["MMSE", "平均", "延迟记忆", "原词辨认", "新词辨认", "MoCA"]
MIN_N = 5  # 每组至少 5 个有效值才计算临床组间检验

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


# ==================== 2. 读表、匹配和分组 ====================
def normalize_ids(values):
    return (
        values.astype("string").str.strip()
        .str.replace(r"(?i)\.csv$", "", regex=True)
        .str.casefold()
    )


def check_ids(ids, source):
    if ids.isna().any() or ids.eq("").any() or ids.duplicated().any():
        raise ValueError(f"{source} 有空白或重复的受试者 ID，请先核对。")


def load_clinical():
    raw = pd.read_excel(CLINICAL_FILE, sheet_name=SHEET_NAME, dtype=str)
    raw.columns = raw.columns.str.strip()
    if ID_COLUMN not in raw:
        raise ValueError(f"临床表缺少 ID 列 {ID_COLUMN}")

    result = pd.DataFrame({"id_key": normalize_ids(raw[ID_COLUMN])})
    result = result.loc[result["id_key"].fillna("").ne("")].copy()
    check_ids(result["id_key"], "临床表")

    variables = []
    for label, column in COLUMN_NAMES.items():
        if column not in raw:
            print(f"临床表找不到 {column!r}，跳过 {label}。")
            continue

        values = pd.to_numeric(raw.loc[result.index, column], errors="coerce")
        result[label] = values.where(np.isfinite(values))
        variables.append(label)

    if not variables:
        raise ValueError("临床表中没有匹配到任何分析指标，请检查 COLUMN_NAMES。")
    return result, variables


def load_predictions(task, positive, negative, clinical, variables):
    path = PRED_ROOT / task / "全部配对预测.csv"
    df = pd.read_csv(path, dtype={"subject_id": "string"}, float_precision="round_trip")
    required = {"subject_id", "diagnosis", *PROB_COLS}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{task} 预测表缺少列 {sorted(missing)}")

    df["id_key"] = normalize_ids(df["subject_id"])
    check_ids(df["id_key"], task)
    df["diagnosis"] = df["diagnosis"].astype("string").str.strip()
    if set(df["diagnosis"].dropna()) != {positive, negative} or df["diagnosis"].isna().any():
        raise ValueError(f"{task} 的真实诊断应同时包含 {positive} 和 {negative}。")

    actual = df["diagnosis"].eq(positive)
    correct = []
    for column in PROB_COLS:
        prob = pd.to_numeric(df[column], errors="coerce")
        if not prob.between(0, 1).all():
            raise ValueError(f"{task} 的 {column} 有缺失或无效概率。")
        df[column] = prob
        correct.append(prob.ge(THRESHOLD).eq(actual))

    cg_ok, h_ok = correct
    df["分组"] = np.select(
        [cg_ok & h_ok, cg_ok & ~h_ok, ~cg_ok & h_ok],
        GROUPS[:3],
        default=GROUPS[3],
    )

    return df.drop(columns=variables, errors="ignore").merge(
        clinical, on="id_key", how="left", validate="one_to_one", indicator=True,
    )


# ==================== 3. 两个预设对比 ====================
def compare_groups(a, b, variable):
    row = {
        "组A有效n": len(a), "组B有效n": len(b), "方法": "仅描述",
        "效应名称": "", "效应值": np.nan,
        "95% CI下限": np.nan, "95% CI上限": np.nan, "p": np.nan,
    }
    if min(len(a), len(b)) < MIN_N:
        row["方法"] = f"仅描述：至少一组有效 n < {MIN_N}"
        return row


    if variable == "CDR平均":
        if pd.concat([a, b]).nunique() < 2:
            row["方法"] = "仅描述：CDR平均无变异"
            return row
        u, p = mannwhitneyu(a, b, alternative="two-sided", method="asymptotic")
        row.update({
            "方法": "Mann–Whitney U",
            "效应名称": "秩二列相关",
            "效应值": 2 * u / (len(a) * len(b)) - 1,
            "p": p,
        })
        return row

    difference = float(a.mean() - b.mean())
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se2 = va + vb
    if not np.isfinite(se2) or se2 <= 0:
        row.update({
            "方法": "仅描述：无法估计均值差的标准误",
            "效应名称": "均值差", "效应值": difference,
        })
        return row

    df = se2**2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1))
    half_width = t.ppf(0.975, df) * np.sqrt(se2)
    row.update({
        "方法": "Welch独立样本t检验",
        "效应名称": "均值差",
        "效应值": difference,
        "95% CI下限": difference - half_width,
        "95% CI上限": difference + half_width,
        "p": ttest_ind(a, b, equal_var=False).pvalue,
    })
    return row


def add_fdr(table, family_column):
    table = table.copy()
    table["q_BH"] = np.nan
    for _, family in table.groupby(family_column, sort=False):
        p = family["p"].dropna().sort_values()
        if len(p):
            adjusted = p.to_numpy() * len(p) / np.arange(1, len(p) + 1)
            table.loc[p.index, "q_BH"] = np.minimum.accumulate(
                adjusted[::-1]
            )[::-1].clip(0, 1)
    return table

def significance_mark(q):
    if pd.isna(q):
        return ""
    if q < 0.001:
        return "***"
    if q < 0.01:
        return "**"
    if q < 0.05:
        return "*"
    return ""

def group_values(part, variable):
    return [
        part.loc[part["分组"].eq(group), variable].dropna()
        for group in GROUPS
    ]


def describe(values, variable):
    n = len(values)
    if not n:
        return "—；n=0"
    if variable == "CDR平均":
        return (
            f"{values.median():.2f} [{values.quantile(.25):.2f}, "
            f"{values.quantile(.75):.2f}]；n={n}"
        )
    sd = f"{values.std():.2f}" if n > 1 else "—"
    return f"{values.mean():.2f} ± {sd}；n={n}"


def collect_statistics(parts, variables):
    descriptions, tests, correlations, counts = [], [], [], []
    for (task, diagnosis), part in parts.items():
        key = {"任务": task, "真实诊断": diagnosis}
        sizes = part["分组"].value_counts().reindex(GROUPS, fill_value=0)

        for group, n in sizes.items():
            counts.append({
                **key, "分组": group, "人数": int(n),
                "诊断层总人数": len(part), "组内比例": n / len(part),
            })

        for variable in variables:
            values = dict(zip(GROUPS, group_values(part, variable)))
            for group, valid in values.items():
                row = {
                    **key, "指标": variable, "分组": group,
                    "组总人数": int(sizes[group]), "有效n": len(valid),
                    "缺失n": int(sizes[group]) - len(valid),
                    "展示": describe(valid, variable),
                }

                if len(valid):
                    row.update({
                        "均值": valid.mean(), "SD": valid.std(),
                        "中位数": valid.median(),
                        "Q1": valid.quantile(.25), "Q3": valid.quantile(.75),
                    })
                descriptions.append(row)

            for label, group_a, group_b in CONTRASTS:
                tests.append({
                    **key, "指标": variable, "对比": label,
                    "组A": group_a, "组B": group_b,
                    "校正范围": "MMSE主指标" if variable == "MMSE" else "其他探索指标",
                    **compare_groups(values[group_a], values[group_b], variable),
                })

            if variable in COGNITION:
                for model, column in zip(["扣带回", "海马"], PROB_COLS):
                    xy = part[[variable, column]].dropna()
                    rho, p = np.nan, np.nan
                    if len(xy) >= MIN_N and xy.nunique().gt(1).all():
                        rho, p = spearmanr(xy[variable], xy[column])
                    correlations.append({
                        **key, "指标": variable, "模型": model,
                        "有效n": len(xy), "rho": rho, "p": p,
                        "校正范围": "全部认知相关",
                    })

    tests = add_fdr(pd.DataFrame(tests), "校正范围")
    tests["显著性"] = tests["q_BH"].map(significance_mark)

    correlations = pd.DataFrame(correlations)
    if not correlations.empty:
        correlations = add_fdr(correlations, "校正范围")
        correlations["显著性"] = correlations["q_BH"].map(significance_mark)

    return pd.DataFrame(counts), pd.DataFrame(descriptions), tests, correlations

# ==================== 4. 绘图 ====================
def save_fig(fig, name):
    fig.savefig(OUT / name, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_composition(parts):
    fig, ax = plt.subplots(figsize=(10, 4.8))
    labels = []
    for y, ((task, diagnosis), part) in enumerate(parts.items()):
        counts = part["分组"].value_counts().reindex(GROUPS, fill_value=0)
        labels.append(f"{task.replace('_', ' ')} · 真实 {diagnosis}")
        left = 0.0
        for n, color in zip(counts, COLORS):
            width = 100 * n / len(part)
            ax.barh(y, width, left=left, color=color, height=.65)
            if width >= 10:
                ax.text(left + width / 2, y, f"{n}\n{width:.1f}%",
                        ha="center", va="center", fontsize=8)
            left += width

    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("占该真实诊断层的比例 (%)")
    ax.set_title("MCAD 双模型联合误分类的四组构成")
    ax.legend(
        handles=[Patch(facecolor=color, label=group) for group, color in zip(GROUPS, COLORS)],
        loc="upper center", bbox_to_anchor=(.5, -.16), ncol=4, frameon=False,
    )
    save_fig(fig, "01_四组构成.png")


def plot_clinical(parts, task, positive, negative, variables, tests):
    diagnosis_colors = {
        "AD": "#6A3474",
        "MCI": "#52C06B",
        "NC": "#5593A3",
    }

    # 每组中心位置为 1、2、3、4，两种真实诊断在组内左右并排。
    centers = np.arange(1, 5)
    layouts = [
        (positive, -0.18, 1),   # 左侧箱，显著性括号在上方
        (negative,  0.18, -1),  # 右侧箱，显著性括号在下方
    ]

    task_tests = tests.loc[tests["任务"].eq(task)]
    q_values = task_tests.set_index(["真实诊断", "指标", "对比"])["q_BH"]

    fig, axes = plt.subplots(3, 3, figsize=(19, 13))
    fig.subplots_adjust(
        left=0.065, right=0.985, top=0.88, bottom=0.09,
        wspace=0.27, hspace=0.65,
    )
    rng = np.random.default_rng(42)

    for ax, variable in zip(axes.flat, COLUMN_NAMES):
        ax.set_title(variable, fontsize=12, weight="bold", pad=8)

        if variable not in variables:
            ax.text(
                0.5, 0.5, "临床表缺少此列",
                transform=ax.transAxes, ha="center", va="center",
                color="#666666",
            )
            ax.set_axis_off()
            continue

        counts = {}

        for diagnosis, offset, _ in layouts:
            color = diagnosis_colors[diagnosis]
            values = group_values(parts[(task, diagnosis)], variable)
            counts[diagnosis] = [len(valid) for valid in values]

            for x, valid in zip(centers + offset, values):
                if valid.empty:
                    continue

                y = valid.to_numpy(dtype=float)

                ax.boxplot(
                    y,
                    positions=[x],
                    widths=0.29,
                    manage_ticks=False,
                    patch_artist=True,
                    showfliers=False,
                    boxprops={
                        "facecolor": color,
                        "edgecolor": color,
                        "alpha": 0.8,
                    },
                    whiskerprops={"color": color, "linewidth": 1.0},
                    capprops={"color": color, "linewidth": 1.0},
                    medianprops={"color": color, "linewidth": 1.7},
                )

                ax.scatter(
                    x + rng.uniform(-0.08, 0.08, len(y)),
                    y,
                    s=11,
                    color=color,
                    alpha=0.7,
                    linewidths=0,
                    zorder=3,
                )

        if any(sum(group_counts) for group_counts in counts.values()):
            data_bottom, data_top = ax.get_ylim()
            span = data_top - data_bottom
            data_ticks = [
                tick for tick in ax.get_yticks()
                if data_bottom <= tick <= data_top
            ]
            bottom, top = data_bottom, data_top

            for diagnosis, offset, direction in layouts:
                color = diagnosis_colors[diagnosis]
                edge = data_top if direction == 1 else data_bottom
                level = 0

                # 短括号连接两种单错，长括号连接双对和双错。
                for contrast, left_idx, right_idx in [
                    ("两种单错之差", 1, 2),
                    ("双错－双对", 0, 3),
                ]:
                    q = q_values.get((diagnosis, variable, contrast), np.nan)
                    if pd.isna(q) or q >= 0.05:
                        continue

                    stars = significance_mark(q)
                    x1 = centers[left_idx] + offset
                    x2 = centers[right_idx] + offset
                    y = edge + direction * (0.06 + 0.13 * level) * span
                    tip = y - direction * 0.025 * span

                    ax.plot(
                        [x1, x1, x2, x2],
                        [tip, y, y, tip],
                        color=color,
                        linewidth=1.1,
                    )
                    ax.text(
                        (x1 + x2) / 2,
                        y + direction * 0.015 * span,
                        stars,
                        ha="center",
                        va="bottom" if direction == 1 else "top",
                        color=color,
                        fontsize=11,
                        weight="bold",
                    )
                    level += 1

                if level:
                    margin = (0.14 + 0.13 * (level - 1)) * span
                    if direction == 1:
                        top = data_top + margin
                    else:
                        bottom = data_bottom - margin

            # 延伸的上下空间用于放括号，纵轴刻度保留在原显示范围内。
            ax.set_yticks(data_ticks)
            ax.set_ylim(bottom, top)
        else:
            ax.text(
                0.5, 0.5, "无有效值",
                transform=ax.transAxes,
                ha="center", va="center",
                color="#666666",
            )

        labels = [
            f"{label}"
            for i, label in enumerate(GROUP_LABELS)
        ]
        ax.set_xticks(centers, labels, fontsize=8.5)
        ax.set_xlim(0.5, 4.5)
        ax.tick_params(axis="x", length=0, pad=5)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.4)
        ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle(
        f"{task.replace('_', ' ')}",
        y=0.97, fontsize=17, weight="bold",
    )
    fig.legend(
        handles=[
            Patch(
                facecolor=diagnosis_colors[positive],
                label=f"真实{positive} ",
            ),
            Patch(
                facecolor=diagnosis_colors[negative],
                label=f"真实{negative}",
            ),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.93),
        ncol=2,
        frameon=False,
        fontsize=11,
    )
    fig.text(
        0.5, 0.025,
        "BH-FDR 校正后 * q<0.05，** q<0.01，*** q<0.001",
        ha="center",
        fontsize=10,
        color="#555555",
    )

    save_fig(fig, f"02_{task}_组内并排箱线图_3x3.png")

def plot_mmse_differences(tests):
    rows = tests.loc[tests["指标"].eq("MMSE") & tests["95% CI下限"].notna()]
    if rows.empty:
        return

    fig, ax = plt.subplots(figsize=(9, max(3.5, .40 * len(rows) + 1.4)))
    labels = []
    for y, (_, row) in enumerate(rows.iterrows()):
        estimate = row["效应值"]
        ax.errorbar(
            estimate, y,
            xerr=[[estimate - row["95% CI下限"]], [row["95% CI上限"] - estimate]],
            fmt="o", color="#2A788E", capsize=3,
        )
        labels.append(
            f"{row['任务'].replace('_', ' ')} · "
            f"真实{row['真实诊断']} · {row['对比']} {row['显著性']}"
        )

    ax.axvline(0, linestyle="--", color="#777777", linewidth=1)
    ax.set_yticks(range(len(labels)), labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("MMSE 均值差（组 A − 组 B）及 95% CI")
    ax.set_title("四组中的两个预设比较")
    save_fig(fig, "03_MMSE均值差及置信区间.png")


def plot_correlations(part, task, diagnosis):
    indicators = part["指标"].drop_duplicates().tolist()
    models = ["扣带回", "海马"]
    indexed = part.set_index(["指标", "模型"])
    matrix = part.pivot(index="指标", columns="模型", values="rho").reindex(
        index=indicators, columns=models
    )

    fig, ax = plt.subplots(figsize=(5.8, max(3.4, .65 * len(indicators) + 1.5)))
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#EEEEEE")
    image = ax.imshow(
        np.ma.masked_invalid(matrix.to_numpy(dtype=float)),
        vmin=-1, vmax=1, cmap=cmap, aspect="auto",
    )
    ax.set_xticks(range(len(models)), models)
    ax.set_yticks(range(len(indicators)), indicators)
    for i, variable in enumerate(indicators):
        for j, model in enumerate(models):
            row = indexed.loc[(variable, model)]
            rho, q, n = row["rho"], row["q_BH"], int(row["有效n"])
            if pd.notna(rho):
                mark = row["显著性"]
                suffix = mark if mark.startswith("*") else ""
                label = f"{rho:.2f}{suffix}\nn={n}"
            else:
                label = f"—\nn={n}"
            color = "white" if pd.notna(rho) and abs(rho) >= .65 else "#222222"
            ax.text(j, i, label, ha="center", va="center", color=color, fontsize=9)

    fig.colorbar(image, ax=ax, label="Spearman ρ")
    ax.set_title(f"{task.replace('_', ' ')} · 真实 {diagnosis}")
    ax.set_xlabel("BH-FDR 校正后  * q<0.05，** q<0.01，*** q<0.001")
    save_fig(fig, f"04_{task}_真实{diagnosis}_认知相关.png")


# ==================== 5. 写入 Excel ====================
def format_test(row):
    if pd.isna(row["p"]):
        return row["方法"]

    result = f"{row['效应名称']} {row['效应值']:.3g}"
    if pd.notna(row["95% CI下限"]):
        result += f" [95% CI {row['95% CI下限']:.3g}, {row['95% CI上限']:.3g}]"
    return (
        f"{result}；p={row['p']:.3g}；q={row['q_BH']:.3g}"
        f"；{row['显著性']}"
    )

def write_excel(counts, descriptions, tests, correlations, unmatched, variables):
    path = OUT / "双模型四组统计.xlsx"

    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        counts.to_excel(writer, sheet_name="四组构成", index=False, freeze_panes=(1, 2))
        descriptions.to_excel(writer, sheet_name="完整描述", index=False, freeze_panes=(1, 3))
        tests.to_excel(writer, sheet_name="两个预设对比", index=False, freeze_panes=(1, 3))

        if not correlations.empty:
            correlations.to_excel(writer, sheet_name="Spearman相关", index=False, freeze_panes=(1, 3))
        unmatched.to_excel(writer, sheet_name="未匹配临床ID", index=False)

        for task, _, _ in TASKS:
            task_desc = descriptions.loc[descriptions["任务"].eq(task)]
            display_rows = []
            for diagnosis, diag_desc in task_desc.groupby("真实诊断", sort=False):
                sizes = (
                    counts.loc[counts["任务"].eq(task) & counts["真实诊断"].eq(diagnosis)]
                    .set_index("分组")["人数"]
                )
                count_row = {"真实诊断": diagnosis, "指标": "组总人数"}
                count_row.update({group: int(sizes[group]) for group in GROUPS})
                display_rows.append(count_row)

                for variable in variables:
                    values = diag_desc.loc[diag_desc["指标"].eq(variable)].set_index("分组")
                    results = tests.loc[
                        tests["任务"].eq(task) & tests["真实诊断"].eq(diagnosis)
                        & tests["指标"].eq(variable)
                    ].set_index("对比")
                    row = {"真实诊断": diagnosis, "指标": variable}
                    row.update({group: values.loc[group, "展示"] for group in GROUPS})
                    for label, _, _ in CONTRASTS:
                        row[label] = format_test(results.loc[label])
                    display_rows.append(row)

            pd.DataFrame(display_rows).to_excel(
                writer, sheet_name=task, index=False, freeze_panes=(1, 2)
            )

        notes = pd.DataFrame({"说明": [
            "两模型在同一真实诊断层内，按预测对错组成四个互斥亚组。",
            "效应方向固定为双错减双对，或扣带回对海马错减海马对扣带回错。",
            "连续指标报告均值 ± SD，CDR平均报告中位数 [Q1, Q3]。",
            "Welch检验报告原单位均值差和未经多重校正的95% CI。",
            "CDR平均用Mann–Whitney U检验，效应为秩二列相关。",
            "组间检验按MMSE主指标和其他探索指标分别做BH-FDR。",
            "全部认知概率相关另作一批BH-FDR，使用各指标的有效配对。",
            "未匹配临床表的受试者仍计入四组构成。",
        ]})
        notes.to_excel(writer, sheet_name="统计口径", index=False)

        for sheet in writer.sheets.values():
            for column in sheet.columns:
                letter = column[0].column_letter
                longest = max(len(str(cell.value or "")) for cell in column)
                sheet.column_dimensions[letter].width = min(70, max(12, 1.4 * longest + 2))

def draw_mcad_matrix(ax, cm, negative, positive):
    # 沿用原始数据 draw_matrix() 的绘图设置。
    image = ax.imshow(cm, cmap="Blues", vmin=0)

    colorbar = ax.figure.colorbar(
        image, ax=ax, fraction=0.046, pad=0.04
    )
    colorbar.set_label("Number of patients")
    colorbar.locator = MaxNLocator(nbins=5, integer=True)
    colorbar.update_ticks()

    labels = [negative, positive]
    ax.set_xticks([0, 1], labels=labels)
    ax.set_yticks([0, 1], labels=labels)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")

    for i in range(2):
        for j in range(2):
            ax.text(
                j, i, str(cm[i, j]),
                ha="center", va="center", fontsize=17,
                color="white" if cm[i, j] > cm.max() / 2 else "black",
            )


def plot_mcad_classification(parts):
    folder = OUT / "MCAD分类结果"
    folder.mkdir(parents=True, exist_ok=True)

    models = [
        ("CG", "CG_阳性概率", "Cingulate Cortex Stacking"),
        ("H", "H_阳性概率", "Hippocampus Stacking"),
    ]
    rows = []

    with plt.rc_context({
        "font.sans-serif": ["SimHei", "Microsoft YaHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
    }):
        for model, probability_column, model_title in models:
            fig, axes = plt.subplots(2, 3, figsize=(16, 9))

            for j, (task, positive, negative) in enumerate(TASKS):
                data = pd.concat(
                    [parts[(task, positive)], parts[(task, negative)]],
                    ignore_index=True,
                )
                y = data["diagnosis"].eq(positive).to_numpy(dtype=int)
                p = data[probability_column].to_numpy(dtype=float)

                cm = confusion_matrix(y, p >= THRESHOLD, labels=[0, 1])
                tn, fp, fn, tp = (int(value) for value in cm.ravel())
                auc = roc_auc_score(y, p)
                acc = (tp + tn) / len(y)
                sen = tp / (tp + fn)
                spe = tn / (tn + fp)

                rows.append({
                    "任务": task,
                    "模型": model,
                    "配对样本数": len(y),
                    "阳性诊断": positive,
                    "阴性诊断": negative,
                    "分类阈值": THRESHOLD,
                    "AUC": auc,
                    "ACC": acc,
                    "SEN": sen,
                    "SPE": spe,
                    "TN": tn,
                    "FP": fp,
                    "FN": fn,
                    "TP": tp,
                })

                # 上排 ROC，沿用原 primary_plot() 的样式。
                fpr, tpr, _ = roc_curve(y, p)
                ax_roc = axes[0, j]
                ax_roc.plot(
                    fpr, tpr,
                    color="#e74c3c",
                    lw=2.5,
                    label=f"AUC = {auc:.3f}",
                )
                ax_roc.plot([0, 1], [0, 1], "--", color="gray", lw=1)
                ax_roc.set(
                    xlim=(0, 1),
                    ylim=(0, 1.02),
                    xlabel="False Positive Rate",
                    ylabel="True Positive Rate",
                    title=task.replace("_", " "),
                )
                ax_roc.legend(loc="lower right")
                ax_roc.grid(alpha=0.15)

                # 下排混淆矩阵，沿用原图配色、色条和数字标注。
                ax_cm = axes[1, j]
                draw_mcad_matrix(ax_cm, cm, negative, positive)
                ax_cm.set_title(
                    f"ACC={acc:.3f}  "
                    f"SEN={sen:.3f}  "
                    f"SPE={spe:.3f}"
                )

            fig.suptitle(
                f"{model_title}\nMCAD External Validation",
                fontsize=17,
            )
            fig.tight_layout(rect=[0, 0, 1, 0.93])

            stem = folder / f"MCAD_{model}_test_evaluation"
            fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
            fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
            plt.close(fig)

    summary = pd.DataFrame(rows)
    summary_path = folder / "MCAD分类指标汇总.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    print("\nMCAD 分类指标")
    print(summary.to_string(index=False))
    print(f"\n分类结果已保存到 {folder}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    clinical, variables = load_clinical()
    parts, unmatched = {}, []

    for task, positive, negative in TASKS:
        df = load_predictions(task, positive, negative, clinical, variables)
        missing = df.loc[df["_merge"].eq("left_only"), ["subject_id", "diagnosis"]].copy()
        missing.insert(0, "任务", task)
        unmatched.append(missing)

        for diagnosis in (positive, negative):
            parts[(task, diagnosis)] = df.loc[df["diagnosis"].eq(diagnosis)].copy()

        print(f"{task} 配对 {len(df)} 人，未匹配临床表 {len(missing)} 人。")
    plot_mcad_classification(parts)


    counts, descriptions, tests, correlations = collect_statistics(parts, variables)
    write_excel(
        counts, descriptions, tests, correlations,
        pd.concat(unmatched, ignore_index=True), variables,
    )

    plot_composition(parts)
    plot_mmse_differences(tests)

    # 每个任务只调用一次，两种真实诊断画进同一个 3×3 画布。
    for task, positive, negative in TASKS:
        plot_clinical(parts, task, positive, negative, variables, tests)

    # 认知概率相关热图仍按真实诊断分别输出。
    if not correlations.empty:
        for task, diagnosis in parts:
            corr = correlations.loc[
                correlations["任务"].eq(task)
                & correlations["真实诊断"].eq(diagnosis)
                ]
            if not corr.empty:
                plot_correlations(corr, task, diagnosis)

    print(f"\n完成。请打开 {OUT / '双模型四组统计.xlsx'}")


main()