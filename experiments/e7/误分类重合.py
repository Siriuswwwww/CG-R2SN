import os
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import matplotlib.pyplot as plt

from scipy.stats import fisher_exact, mannwhitneyu, t, ttest_ind
from scipy.stats.contingency import odds_ratio


CLINICAL_FILE = Path(os.environ.get("CG_CLINICAL_FILE", r"example/data\data_nii\MCAD_info_809_fmriprep_withTIV.xlsx"))
OUT = Path(os.environ.get("CG_OUT", r"example/project\result\e7\result_6"))

# 右侧是你临床表里的实际列名。
CLINICAL_COLUMNS = {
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

MIN_N = 2

plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei", "SimHei", "DejaVu Sans"
]
plt.rcParams["axes.unicode_minus"] = False
# 逐人预测的输入目录
PRED_ROOT = Path(os.environ.get("CG_PRED_ROOT", r"example/project\result\e6\result2_误分类"))

THRESHOLD = 0.5
TASKS = [
    ("AD_vs_NC", "AD", "NC"),
    ("MCI_vs_NC", "MCI", "NC"),
    ("AD_vs_MCI", "AD", "MCI"),
]
H_ONLY = "只有海马对"
CG_ONLY = "只有扣带回对"
GROUP_ORDER = ["双对", H_ONLY, CG_ONLY, "双错"]


def save_csv(table, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, encoding="utf-8-sig")


def percentage(numerator, denominator):
    return 100 * numerator / denominator if denominator else np.nan


def read_task(task, positive, negative):
    path = PRED_ROOT / task / "全部配对预测.csv"
    df = pd.read_csv(
        path,
        dtype={"subject_id": "string"},
        float_precision="round_trip",
    )

    required = {"subject_id", "diagnosis", "CG_阳性概率", "H_阳性概率"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{task} 缺少列 {sorted(missing)}")

    # 统一扩展名、空格和大小写，保留原 ID 供核对。
    df["id_key"] = (
        df["subject_id"].str.strip()
        .str.replace(r"(?i)\.csv$", "", regex=True)
        .str.casefold()
    )
    if (
        df["id_key"].isna().any()
        or df["id_key"].eq("").any()
        or df["id_key"].duplicated().any()
    ):
        raise ValueError(f"{task} 存在空白或重复受试者 ID")

    df["diagnosis"] = df["diagnosis"].astype("string").str.strip()
    if df["diagnosis"].isna().any() or not df["diagnosis"].isin([positive, negative]).all():
        raise ValueError(f"{task} 的真实诊断异常")

    actual = df["diagnosis"].eq(positive)
    correct = {}

    for model in ("CG", "H"):
        column = f"{model}_阳性概率"
        prob = pd.to_numeric(df[column], errors="coerce")
        if not prob.between(0, 1).all():
            raise ValueError(f"{task} 的 {column} 缺失或超出 0–1")
        correct[model] = prob.ge(THRESHOLD).eq(actual)

    df["分类组"] = np.select(
        [
            correct["CG"] & correct["H"],
            ~correct["CG"] & correct["H"],
            correct["CG"] & ~correct["H"],
        ],
        ["双对", H_ONLY, CG_ONLY],
        default="双错",
    )

    return df[["id_key", "subject_id", "diagnosis", "分类组"]].copy()

def plot_overlap(overlap):
    from matplotlib.patches import Patch

    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei", "SimHei", "DejaVu Sans"
    ]
    plt.rcParams["axes.unicode_minus"] = False

    # 沿用“同一种单错人群的跨任务重合度”汇总表列名。
    comparisons = [
        ("AD_vs_NC", "MCI_vs_NC", "NC"),
        ("AD_vs_NC", "AD_vs_MCI", "AD"),
        ("MCI_vs_NC", "AD_vs_MCI", "MCI"),
    ]
    groups = ["只有海马对", "只有扣带回对"]

    colors = ["#6A3474", "#FCEA60", "#5593A3"]
    fig, axes = plt.subplots(2, 3, figsize=(14, 9))

    def format_slice(percent):
        count = int(round(percent * total / 100))
        if count == 0:
            return ""
        return f"{percent:.1f}%\n{count}人"

    for row_index, group in enumerate(groups):
        for column_index, (task_a, task_b, diagnosis) in enumerate(comparisons):
            ax = axes[row_index, column_index]

            # 同时支持汇总表中任务 A、B 顺序相反的情况。
            forward = (
                overlap["任务A"].eq(task_a)
                & overlap["任务B"].eq(task_b)
            )
            reverse = (
                overlap["任务A"].eq(task_b)
                & overlap["任务B"].eq(task_a)
            )
            selected = overlap.loc[
                (forward | reverse)
                & overlap["真实诊断"].eq(diagnosis)
                & overlap["比较人群"].eq(group)
            ]

            ax.set_title(
                f"{group} · 真实 {diagnosis}\n"
                f"A  {task_a.replace('_', ' ')}\n"
                f"B  {task_b.replace('_', ' ')}",
                fontsize=10,
                pad=12,
            )

            if selected.empty:
                ax.text(
                    0.5, 0.5, "无共同受试者记录",
                    transform=ax.transAxes,
                    ha="center", va="center",
                )
                ax.set_axis_off()
                continue

            if len(selected) != 1:
                raise ValueError(
                    f"{task_a}/{task_b}/{group} 存在重复统计记录"
                )

            record = selected.iloc[0]
            count_a = int(record["任务A人数"])
            count_b = int(record["任务B人数"])

            if record["任务A"] != task_a:
                count_a, count_b = count_b, count_a

            intersection = int(record["交集人数"])
            sizes = [
                intersection,
                count_a - intersection,
                count_b - intersection,
            ]
            total = sum(sizes)

            if min(sizes) < 0 or total != int(record["并集人数"]):
                raise ValueError(f"{task_a}/{task_b}/{group} 的人数统计不一致")

            if total == 0:
                ax.text(
                    0.5, 0.5, "两份名单均为空",
                    transform=ax.transAxes,
                    ha="center", va="center",
                )
                ax.set_axis_off()
                continue

            wedges, _, texts = ax.pie(
                sizes,
                colors=colors,
                startangle=90,
                counterclock=False,
                autopct=format_slice,
                pctdistance=0.68,
                textprops={"fontsize": 10},
                wedgeprops={
                    "edgecolor": "white",
                    "linewidth": 1.5,
                },
            )

            # 紫色扇区用白字，其余扇区用深色字。
            for index, text in enumerate(texts):
                text.set_color("white" if index == 0 else "#222222")

            ax.set_xlabel(
                f"并集 {total}人 · 重合率 {intersection / total:.1%}",
                fontsize=10,
            )
            ax.set_aspect("equal")

    fig.suptitle(
        "模型独自正确识别个体的跨任务重合度",
        fontsize=16,
        y=0.98,
    )
    fig.legend(
        handles=[
            Patch(facecolor=colors[0], label="两个任务都出现"),
            Patch(facecolor=colors[1], label="仅任务A出现"),
            Patch(facecolor=colors[2], label="仅任务B出现"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.035),
        ncol=3,
        frameon=False,
        fontsize=11,
    )
    fig.text(
        0.5, 0.012,
        "每对任务仅比较共同受试者；每个饼的分母为对应两份单错名单的并集",
        ha="center",
        fontsize=9,
        color="#555555",
    )
    fig.tight_layout(rect=[0, 0.10, 1, 0.94])

    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        OUT / "单错人群跨任务重合度_饼图.png",
        dpi=300,
        bbox_inches="tight",
    )
    fig.savefig(
        OUT / "单错人群跨任务重合度_饼图.pdf",
        bbox_inches="tight",
    )
    plt.show()
    plt.close(fig)

def bh_fdr(table, family_column):
    table = table.copy()
    table["q_BH"] = np.nan

    for _, family in table.groupby(family_column, sort=False):
        ordered = family["p"].dropna().sort_values()
        count = len(ordered)
        if count == 0:
            continue

        adjusted = ordered.to_numpy() * count / np.arange(1, count + 1)
        adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
        table.loc[ordered.index, "q_BH"] = adjusted.clip(0, 1)

    return table


def stars(q):
    if pd.isna(q) or q >= 0.05:
        return ""
    if q < 0.001:
        return "***"
    if q < 0.01:
        return "**"
    return "*"


def load_clinical_for_overlap():
    raw = pd.read_excel(
        CLINICAL_FILE,
        sheet_name="Sheet1",
        dtype=str,
    )
    raw.columns = raw.columns.str.strip()

    clinical = pd.DataFrame({
        "id_key": (
            raw["sub"].astype("string").str.strip()
            .str.replace(r"(?i)\.csv$", "", regex=True)
            .str.casefold()
        )
    })
    clinical = clinical.loc[
        clinical["id_key"].fillna("").ne("")
    ].copy()

    if clinical["id_key"].duplicated().any():
        raise ValueError("临床表的 sub 存在重复，无法逐人匹配")

    available = []
    for variable, column in CLINICAL_COLUMNS.items():
        if column not in raw:
            print(f"临床表缺少 {column}，跳过 {variable}")
            continue

        values = pd.to_numeric(
            raw.loc[clinical.index, column], errors="coerce"
        )
        clinical[variable] = values.where(np.isfinite(values))
        available.append(variable)

    return clinical, available


def compare_clinical_groups(a, b, variable):
    result = {
        "组A有效n": len(a),
        "组B有效n": len(b),
        "方法": "仅描述：有效人数不足",
        "效应名称": "",
        "效应值": np.nan,
        "95%CI下限": np.nan,
        "95%CI上限": np.nan,
        "p": np.nan,
    }
    if min(len(a), len(b)) < MIN_N:
        return result

    if variable == "平均CDR":
        statistic, p = mannwhitneyu(
            a, b, alternative="two-sided", method="asymptotic"
        )
        result.update({
            "方法": "Mann–Whitney U",
            "效应名称": "秩二列相关",
            "效应值": 2 * statistic / (len(a) * len(b)) - 1,
            "p": p,
        })
        return result

    difference = a.mean() - b.mean()
    variance_a = a.var(ddof=1) / len(a)
    variance_b = b.var(ddof=1) / len(b)
    variance = variance_a + variance_b

    result.update({
        "效应名称": "组A减组B的均值差",
        "效应值": difference,
    })
    if not np.isfinite(variance) or variance <= 0:
        result["方法"] = "仅描述：无法估计标准误"
        return result

    degrees = variance**2 / (
        variance_a**2 / (len(a) - 1)
        + variance_b**2 / (len(b) - 1)
    )
    margin = t.ppf(0.975, degrees) * np.sqrt(variance)

    result.update({
        "方法": "Welch独立样本t检验",
        "95%CI下限": difference - margin,
        "95%CI上限": difference + margin,
        "p": ttest_ind(a, b, equal_var=False).pvalue,
    })
    return result


def plot_persistent_groups(part, diagnosis, variables, tests, folder):
    order = ["双对", H_ONLY, CG_ONLY, "双错"]
    labels = [
        "持续双对", "持续只有\n海马对",
        "持续只有\n扣带回对", "持续双错",
    ]
    colors = ["#76A88E", "#6A3474", "#5593A3", "#C77A70"]
    contrasts = [
        ("两种持续单错", 1, 2),
        ("持续双错减持续双对", 0, 3),
    ]

    fig, axes = plt.subplots(3, 3, figsize=(14, 11))
    rng = np.random.default_rng(42)

    for ax, variable in zip(axes.flat, CLINICAL_COLUMNS):
        ax.set_title(variable)

        if variable not in variables:
            ax.text(
                0.5, 0.5, "临床表缺少此列",
                transform=ax.transAxes, ha="center", va="center",
            )
            ax.set_axis_off()
            continue

        values = [
            part.loc[part["持续分组"].eq(group), variable].dropna()
            for group in order
        ]

        for position, valid, color in zip(range(1, 5), values, colors):
            if valid.empty:
                continue
            ax.boxplot(
                valid.to_numpy(),
                positions=[position],
                widths=0.5,
                manage_ticks=False,
                patch_artist=True,
                showfliers=False,
                boxprops={"facecolor": color, "alpha": 0.55},
                medianprops={"color": "#222222"},
            )
            ax.scatter(
                position + rng.uniform(-0.12, 0.12, len(valid)),
                valid,
                color=color, s=12, alpha=0.5, linewidths=0,
            )

        if any(len(valid) for valid in values):
            bottom, top = ax.get_ylim()
            span = top - bottom
            level = 0

            for contrast, left, right in contrasts:
                selected = tests.loc[
                    tests["真实诊断"].eq(diagnosis)
                    & tests["指标"].eq(variable)
                    & tests["对比"].eq(contrast)
                ]
                mark = stars(selected.iloc[0]["q_BH"])
                if not mark:
                    continue

                height = top + (0.05 + 0.14 * level) * span
                ax.plot(
                    [left + 1, left + 1, right + 1, right + 1],
                    [height - 0.025 * span, height,
                     height, height - 0.025 * span],
                    color="#333333", linewidth=1,
                )
                ax.text(
                    (left + right) / 2 + 1,
                    height + 0.01 * span,
                    mark, ha="center", va="bottom",
                )
                level += 1

            if level:
                ax.set_ylim(bottom, top + (0.13 + 0.14 * level) * span)

        ax.set_xticks(
            range(1, 5),
            [f"{label}\nn={len(valid)}"
             for label, valid in zip(labels, values)],
            fontsize=8,
        )
        ax.set_xlim(0.5, 4.5)
        ax.grid(axis="y", alpha=0.18)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle(
        f"真实 {diagnosis} · 跨任务持续分组的临床特征\n"
        "* q<0.05，** q<0.01，*** q<0.001",
        fontsize=14,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(
        folder / f"真实{diagnosis}_持续分组箱线图.png",
        dpi=300, bbox_inches="tight",
    )
    fig.savefig(
        folder / f"真实{diagnosis}_持续分组箱线图.pdf",
        bbox_inches="tight",
    )
    plt.close(fig)


def analyze_overlap_and_clinical(data):
    folder = OUT / "重合检验与持续分组"
    folder.mkdir(parents=True, exist_ok=True)

    clinical, variables = load_clinical_for_overlap()
    fisher_rows = []
    clinical_rows = []
    description_rows = []
    persistent_parts = []

    for task_a, task_b in combinations(data, 2):
        paired = data[task_a].merge(
            data[task_b],
            on="id_key",
            suffixes=("_A", "_B"),
            validate="one_to_one",
        )

        for diagnosis, part in paired.groupby("diagnosis_A", sort=False):
            key = {
                "任务A": task_a,
                "任务B": task_b,
                "真实诊断": diagnosis,
            }

            # 1. 同一单错组是否在两个任务中关联出现。
            for group in (H_ONLY, CG_ONLY):
                in_a = part["分类组_A"].eq(group)
                in_b = part["分类组_B"].eq(group)
                both = int((in_a & in_b).sum())
                only_a = int((in_a & ~in_b).sum())
                only_b = int((~in_a & in_b).sum())
                neither = int((~in_a & ~in_b).sum())
                counts = np.array([[both, only_a], [only_b, neither]])

                row = {
                    **key,
                    "比较人群": group,
                    "共同人数": len(part),
                    "两任务都有": both,
                    "仅任务A有": only_a,
                    "仅任务B有": only_b,
                    "两任务都没有": neither,
                    "独立情况下预期交集人数": (
                        in_a.sum() * in_b.sum() / len(part)
                    ),
                    "OR": np.nan,
                    "OR_95%CI下限": np.nan,
                    "OR_95%CI上限": np.nan,
                    "p": np.nan,
                    "说明": "某任务分组无变异，未检验",
                    "校正范围": "全部重合检验",
                }

                if (counts.sum(axis=0) > 0).all() and (counts.sum(axis=1) > 0).all():
                    estimate = odds_ratio(counts, kind="conditional")
                    interval = estimate.confidence_interval()
                    row.update({
                        "OR": estimate.statistic,
                        "OR_95%CI下限": interval.low,
                        "OR_95%CI上限": interval.high,
                        "p": fisher_exact(
                            counts, alternative="two-sided"
                        )[1],
                        "说明": "双侧Fisher精确检验",
                    })
                fisher_rows.append(row)

            # 2. 两任务分类组相同的受试者组成持续分组。
            persistent = part.loc[
                part["分类组_A"].eq(part["分类组_B"])
            ].copy()
            persistent["持续分组"] = persistent["分类组_A"]

            persistent = persistent.merge(
                clinical,
                on="id_key",
                how="left",
                validate="one_to_one",
                indicator="临床匹配",
            )
            persistent.insert(0, "任务B", task_b)
            persistent.insert(0, "任务A", task_a)
            persistent_parts.append((diagnosis, persistent))

            save_csv(
                persistent,
                folder / f"真实{diagnosis}_持续分组名单.csv",
            )

            for variable in variables:
                groups = {}
                for group in GROUP_ORDER:
                    members = persistent.loc[
                        persistent["持续分组"].eq(group)
                    ]
                    valid = members[variable].dropna()
                    groups[group] = valid
                    description_rows.append({
                        **key,
                        "分组": group,
                        "指标": variable,
                        "组总人数": len(members),
                        "有效n": len(valid),
                        "缺失n": int(members[variable].isna().sum()),
                        "均值": valid.mean(),
                        "SD": valid.std(),
                        "中位数": valid.median(),
                        "Q1": valid.quantile(0.25),
                        "Q3": valid.quantile(0.75),
                    })

                for contrast, group_a, group_b in [
                    ("两种持续单错", CG_ONLY, H_ONLY),
                    ("持续双错减持续双对", "双错", "双对"),
                ]:
                    clinical_rows.append({
                        **key,
                        "指标": variable,
                        "对比": contrast,
                        "组A": group_a,
                        "组B": group_b,
                        "校正范围": (
                            "MMSE主指标"
                            if variable == "MMSE"
                            else "其他探索指标"
                        ),
                        **compare_clinical_groups(
                            groups[group_a], groups[group_b], variable
                        ),
                    })

    fisher_table = bh_fdr(pd.DataFrame(fisher_rows), "校正范围")
    fisher_table["显著性"] = fisher_table["q_BH"].map(stars)
    save_csv(fisher_table, folder / "跨任务重合_Fisher检验.csv")

    descriptions = pd.DataFrame(description_rows)
    save_csv(descriptions, folder / "持续分组_临床描述.csv")

    clinical_tests = pd.DataFrame(clinical_rows)
    if not clinical_tests.empty:
        clinical_tests = bh_fdr(clinical_tests, "校正范围")
        clinical_tests["显著性"] = clinical_tests["q_BH"].map(stars)
        save_csv(clinical_tests, folder / "持续分组_临床检验.csv")

        for diagnosis, part in persistent_parts:
            plot_persistent_groups(
                part, diagnosis, variables, clinical_tests, folder
            )

    print("\n跨任务重合检验")
    print(
        fisher_table[
            ["真实诊断", "比较人群", "两任务都有",
             "独立情况下预期交集人数", "OR", "p", "q_BH", "显著性"]
        ].to_string(index=False)
    )
    print(f"\n新增结果保存在 {folder}")

def main():
    data = {
        task: read_task(task, positive, negative)
        for task, positive, negative in TASKS
    }
    OUT.mkdir(parents=True, exist_ok=True)

    # 汇总所有人的真实诊断，核对跨任务身份是否一致。
    identity = pd.concat(
        [df[["id_key", "subject_id", "diagnosis"]] for df in data.values()],
        ignore_index=True,
    )
    inconsistent = identity.groupby("id_key")["diagnosis"].nunique().gt(1)
    if inconsistent.any():
        bad_ids = inconsistent.index[inconsistent]
        save_csv(
            identity.loc[identity["id_key"].isin(bad_ids)],
            OUT / "跨任务诊断不一致.csv",
        )
        raise ValueError("同一 ID 在不同任务中的诊断不一致，请查看报告")

    individual = identity.drop_duplicates("id_key").copy()
    for task, df in data.items():
        individual = individual.merge(
            df[["id_key", "分类组"]].rename(columns={"分类组": task}),
            on="id_key",
            how="left",
            validate="one_to_one",
        )

    task_columns = [task for task, _, _ in TASKS]
    individual["只有海马对_任务数"] = individual[task_columns].eq(H_ONLY).sum(axis=1)
    individual["只有扣带回对_任务数"] = individual[task_columns].eq(CG_ONLY).sum(axis=1)
    individual["有效任务数"] = individual[task_columns].notna().sum(axis=1)
    save_csv(individual, OUT / "逐人跨任务分组.csv")

    counts = []
    for task, df in data.items():
        for diagnosis, part in df.groupby("diagnosis", sort=False):
            for group in GROUP_ORDER:
                counts.append({
                    "任务": task,
                    "真实诊断": diagnosis,
                    "分类组": group,
                    "人数": int(part["分类组"].eq(group).sum()),
                    "该诊断人数": len(part),
                })
    save_csv(pd.DataFrame(counts), OUT / "各任务四组人数.csv")

    overlap_rows = []
    direction_rows = []

    for task_a, task_b in combinations(task_columns, 2):
        paired = data[task_a].merge(
            data[task_b],
            on="id_key",
            suffixes=("_A", "_B"),
            validate="one_to_one",
        )
        if paired.empty:
            print(f"{task_a} 与 {task_b} 没有共同受试者")
            continue

        folder = OUT / f"{task_a}__{task_b}"
        save_csv(paired, folder / "共同受试者分组.csv")

        # 分诊断计算，保证两边使用同一个真实诊断层。
        for diagnosis, part in paired.groupby("diagnosis_A", sort=False):
            part = part.copy()
            key = {
                "任务A": task_a,
                "任务B": task_b,
                "真实诊断": diagnosis,
                "共同人数": len(part),
            }

            # 同一种单错人群，在两任务之间有多大重合。
            for group in (H_ONLY, CG_ONLY):
                in_a = part["分类组_A"].eq(group)
                in_b = part["分类组_B"].eq(group)
                intersection = int((in_a & in_b).sum())
                union = int((in_a | in_b).sum())

                overlap_rows.append({
                    **key,
                    "比较人群": group,
                    "任务A人数": int(in_a.sum()),
                    "任务B人数": int(in_b.sum()),
                    "交集人数": intersection,
                    "并集人数": union,
                    "Jaccard_百分比": percentage(intersection, union),
                    "A组在B中仍属该组_百分比": percentage(intersection, int(in_a.sum())),
                    "B组在A中仍属该组_百分比": percentage(intersection, int(in_b.sum())),
                })
                save_csv(
                    part.loc[in_a & in_b],
                    folder / f"真实{diagnosis}_{group}_共同名单.csv",
                )

            # 两任务都单错的人中，判对模型是否相同。
            both_single = (
                part["分类组_A"].isin([H_ONLY, CG_ONLY])
                & part["分类组_B"].isin([H_ONLY, CG_ONLY])
            )
            same_direction = (
                both_single & part["分类组_A"].eq(part["分类组_B"])
            )
            switched = (
                both_single & ~part["分类组_A"].eq(part["分类组_B"])
            )

            direction_rows.append({
                **key,
                "两任务都单错人数": int(both_single.sum()),
                "判对模型一致人数": int(same_direction.sum()),
                "判对模型相反人数": int(switched.sum()),
                "单错方向一致率_百分比": percentage(
                    int(same_direction.sum()), int(both_single.sum())
                ),
            })
            save_csv(
                part.loc[switched],
                folder / f"真实{diagnosis}_两种单错互相转换名单.csv",
            )

            # 行是任务 A 的分组，列是任务 B 的分组。
            transition = pd.crosstab(
                part["分类组_A"], part["分类组_B"]
            ).reindex(
                index=GROUP_ORDER, columns=GROUP_ORDER, fill_value=0
            )
            transition.index.name = "任务A分组"
            transition.columns.name = None
            save_csv(
                transition.reset_index(),
                folder / f"真实{diagnosis}_四组转换人数.csv",
            )

    overlap = pd.DataFrame(overlap_rows)
    directions = pd.DataFrame(direction_rows)
    save_csv(overlap, OUT / "两种单错_跨任务重合度.csv")
    save_csv(directions, OUT / "两任务都单错时_方向一致率.csv")

    # 使用本次计算结果直接画图
    if not overlap.empty:
        plot_overlap(overlap)

    analyze_overlap_and_clinical(data)

    print("\n同一种单错人群的跨任务重合度")
    print(overlap.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    print("\n两个任务都出现单错时，判对模型是否一致")
    print(directions.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print(f"\n结果保存在 {OUT}")


if __name__ == '__main__':
    main()

# from pathlib import Path
# from itertools import combinations
#
# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt
# from matplotlib.patches import Patch
#
# # 逐人预测的输入目录
# PRED_ROOT = Path(r"example/project\result\e6\result2_误分类")
#
# # 本次分析输出目录
# OUT = Path(r"example/project\result\e7\result_6")
#
# THRESHOLD = 0.5
# TASKS = [
#     ("AD_vs_NC", "AD", "NC"),
#     ("MCI_vs_NC", "MCI", "NC"),
#     ("AD_vs_MCI", "AD", "MCI"),
# ]
# H_ONLY = "只有海马对"
# CG_ONLY = "只有扣带回对"
# GROUP_ORDER = ["双对", H_ONLY, CG_ONLY, "双错"]
#
#
# def save_csv(table, path):
#     path.parent.mkdir(parents=True, exist_ok=True)
#     table.to_csv(path, index=False, encoding="utf-8-sig")
#
#
# def percentage(numerator, denominator):
#     return 100 * numerator / denominator if denominator else np.nan
#
#
# def read_task(task, positive, negative):
#     path = PRED_ROOT / task / "全部配对预测.csv"
#     df = pd.read_csv(
#         path,
#         dtype={"subject_id": "string"},
#         float_precision="round_trip",
#     )
#
#     required = {"subject_id", "diagnosis", "CG_阳性概率", "H_阳性概率"}
#     missing = required - set(df.columns)
#     if missing:
#         raise ValueError(f"{task} 缺少列 {sorted(missing)}")
#
#     # 统一扩展名、空格和大小写，保留原 ID 供核对。
#     df["id_key"] = (
#         df["subject_id"].str.strip()
#         .str.replace(r"(?i)\.csv$", "", regex=True)
#         .str.casefold()
#     )
#     if (
#         df["id_key"].isna().any()
#         or df["id_key"].eq("").any()
#         or df["id_key"].duplicated().any()
#     ):
#         raise ValueError(f"{task} 存在空白或重复受试者 ID")
#
#     df["diagnosis"] = df["diagnosis"].astype("string").str.strip()
#     if df["diagnosis"].isna().any() or not df["diagnosis"].isin([positive, negative]).all():
#         raise ValueError(f"{task} 的真实诊断异常")
#
#     actual = df["diagnosis"].eq(positive)
#     correct = {}
#
#     for model in ("CG", "H"):
#         column = f"{model}_阳性概率"
#         prob = pd.to_numeric(df[column], errors="coerce")
#         if not prob.between(0, 1).all():
#             raise ValueError(f"{task} 的 {column} 缺失或超出 0–1")
#         correct[model] = prob.ge(THRESHOLD).eq(actual)
#
#     df["分类组"] = np.select(
#         [
#             correct["CG"] & correct["H"],
#             ~correct["CG"] & correct["H"],
#             correct["CG"] & ~correct["H"],
#         ],
#         ["双对", H_ONLY, CG_ONLY],
#         default="双错",
#     )
#
#     return df[["id_key", "subject_id", "diagnosis", "分类组"]].copy()
#
# def plot_overlap(overlap):
#     plt.rcParams["font.sans-serif"] = [
#         "Microsoft YaHei", "SimHei", "DejaVu Sans"
#     ]
#     plt.rcParams["axes.unicode_minus"] = False
#
#     comparisons = [
#         (
#             "AD_vs_NC", "MCI_vs_NC", "NC",
#             "AD vs NC 与 MCI vs NC\n真实 NC",
#         ),
#         (
#             "AD_vs_NC", "AD_vs_MCI", "AD",
#             "AD vs NC 与 AD vs MCI\n真实 AD",
#         ),
#         (
#             "MCI_vs_NC", "AD_vs_MCI", "MCI",
#             "MCI vs NC 与 AD vs MCI\n真实 MCI",
#         ),
#     ]
#     groups = [
#         (H_ONLY, "#6A3474"),
#         (CG_ONLY, "#5593A3"),
#     ]
#
#     fig, ax = plt.subplots(figsize=(10, 5.5))
#     width = 0.32
#
#     for position, (task_a, task_b, diagnosis, _) in enumerate(comparisons):
#         task_match = (
#             (overlap["任务A"].eq(task_a) & overlap["任务B"].eq(task_b))
#             | (overlap["任务A"].eq(task_b) & overlap["任务B"].eq(task_a))
#         )
#
#         for group_index, (group, color) in enumerate(groups):
#             selected = overlap.loc[
#                 task_match
#                 & overlap["真实诊断"].eq(diagnosis)
#                 & overlap["比较人群"].eq(group)
#             ]
#
#             if len(selected) > 1:
#                 raise ValueError(
#                     f"{task_a} / {task_b} / {group} 存在重复统计记录"
#                 )
#
#             bar_x = position + (group_index - 0.5) * width
#
#             if selected.empty:
#                 ax.text(
#                     bar_x, 2, "无共同\n受试者",
#                     ha="center", va="bottom", fontsize=9,
#                     color="#666666",
#                 )
#                 continue
#
#             row = selected.iloc[0]
#             value = row["Jaccard_百分比"]
#
#             if pd.isna(value):
#                 ax.text(
#                     bar_x, 2, "并集为0\n未计算",
#                     ha="center", va="bottom", fontsize=9,
#                     color="#666666",
#                 )
#                 continue
#
#             ax.bar(
#                 bar_x,
#                 value,
#                 width=width,
#                 color=color,
#                 alpha=0.9,
#             )
#             ax.text(
#                 bar_x,
#                 value + 2,
#                 f"{value:.1f}%\n"
#                 f"{int(row['交集人数'])}/{int(row['并集人数'])}",
#                 ha="center",
#                 va="bottom",
#                 fontsize=10,
#             )
#
#     ax.set_xticks(
#         np.arange(len(comparisons)),
#         [item[3] for item in comparisons],
#         fontsize=10,
#     )
#     ax.set_ylim(0, 115)
#     ax.set_yticks(np.arange(0, 101, 20))
#     ax.set_ylabel("Jaccard 重合度 (%)", fontsize=11)
#     ax.set_title("两种单错人群的跨任务重合度", fontsize=14, pad=15)
#
#     ax.legend(
#         handles=[
#             Patch(facecolor=color, label=group)
#             for group, color in groups
#         ],
#         loc="upper center",
#         bbox_to_anchor=(0.5, 1.0),
#         ncol=2,
#         frameon=False,
#     )
#     ax.grid(axis="y", alpha=0.2)
#     ax.set_axisbelow(True)
#     ax.spines[["top", "right"]].set_visible(False)
#
#     fig.text(
#         0.5, 0.025,
#         "柱上标注重合度及交集／并集人数；每对任务仅比较共同受试者",
#         ha="center", fontsize=9, color="#555555",
#     )
#     fig.tight_layout(rect=[0, 0.06, 1, 1])
#
#     fig.savefig(
#         OUT / "单错人群跨任务重合度.png",
#         dpi=300,
#         bbox_inches="tight",
#     )
#     fig.savefig(
#         OUT / "单错人群跨任务重合度.pdf",
#         bbox_inches="tight",
#     )
#     plt.show()
#     plt.close(fig)
#
#
# def main():
#     data = {
#         task: read_task(task, positive, negative)
#         for task, positive, negative in TASKS
#     }
#     OUT.mkdir(parents=True, exist_ok=True)
#
#     # 汇总所有人的真实诊断，核对跨任务身份是否一致。
#     identity = pd.concat(
#         [df[["id_key", "subject_id", "diagnosis"]] for df in data.values()],
#         ignore_index=True,
#     )
#     inconsistent = identity.groupby("id_key")["diagnosis"].nunique().gt(1)
#     if inconsistent.any():
#         bad_ids = inconsistent.index[inconsistent]
#         save_csv(
#             identity.loc[identity["id_key"].isin(bad_ids)],
#             OUT / "跨任务诊断不一致.csv",
#         )
#         raise ValueError("同一 ID 在不同任务中的诊断不一致，请查看报告")
#
#     individual = identity.drop_duplicates("id_key").copy()
#     for task, df in data.items():
#         individual = individual.merge(
#             df[["id_key", "分类组"]].rename(columns={"分类组": task}),
#             on="id_key",
#             how="left",
#             validate="one_to_one",
#         )
#
#     task_columns = [task for task, _, _ in TASKS]
#     individual["只有海马对_任务数"] = individual[task_columns].eq(H_ONLY).sum(axis=1)
#     individual["只有扣带回对_任务数"] = individual[task_columns].eq(CG_ONLY).sum(axis=1)
#     individual["有效任务数"] = individual[task_columns].notna().sum(axis=1)
#     save_csv(individual, OUT / "逐人跨任务分组.csv")
#
#     counts = []
#     for task, df in data.items():
#         for diagnosis, part in df.groupby("diagnosis", sort=False):
#             for group in GROUP_ORDER:
#                 counts.append({
#                     "任务": task,
#                     "真实诊断": diagnosis,
#                     "分类组": group,
#                     "人数": int(part["分类组"].eq(group).sum()),
#                     "该诊断人数": len(part),
#                 })
#     save_csv(pd.DataFrame(counts), OUT / "各任务四组人数.csv")
#
#     overlap_rows = []
#     direction_rows = []
#
#     for task_a, task_b in combinations(task_columns, 2):
#         paired = data[task_a].merge(
#             data[task_b],
#             on="id_key",
#             suffixes=("_A", "_B"),
#             validate="one_to_one",
#         )
#         if paired.empty:
#             print(f"{task_a} 与 {task_b} 没有共同受试者")
#             continue
#
#         folder = OUT / f"{task_a}__{task_b}"
#         save_csv(paired, folder / "共同受试者分组.csv")
#
#         # 分诊断计算，保证两边使用同一个真实诊断层。
#         for diagnosis, part in paired.groupby("diagnosis_A", sort=False):
#             part = part.copy()
#             key = {
#                 "任务A": task_a,
#                 "任务B": task_b,
#                 "真实诊断": diagnosis,
#                 "共同人数": len(part),
#             }
#
#             # 同一种单错人群，在两任务之间有多大重合。
#             for group in (H_ONLY, CG_ONLY):
#                 in_a = part["分类组_A"].eq(group)
#                 in_b = part["分类组_B"].eq(group)
#                 intersection = int((in_a & in_b).sum())
#                 union = int((in_a | in_b).sum())
#
#                 overlap_rows.append({
#                     **key,
#                     "比较人群": group,
#                     "任务A人数": int(in_a.sum()),
#                     "任务B人数": int(in_b.sum()),
#                     "交集人数": intersection,
#                     "并集人数": union,
#                     "Jaccard_百分比": percentage(intersection, union),
#                     "A组在B中仍属该组_百分比": percentage(intersection, int(in_a.sum())),
#                     "B组在A中仍属该组_百分比": percentage(intersection, int(in_b.sum())),
#                 })
#                 save_csv(
#                     part.loc[in_a & in_b],
#                     folder / f"真实{diagnosis}_{group}_共同名单.csv",
#                 )
#
#             # 两任务都单错的人中，判对模型是否相同。
#             both_single = (
#                 part["分类组_A"].isin([H_ONLY, CG_ONLY])
#                 & part["分类组_B"].isin([H_ONLY, CG_ONLY])
#             )
#             same_direction = (
#                 both_single & part["分类组_A"].eq(part["分类组_B"])
#             )
#             switched = (
#                 both_single & ~part["分类组_A"].eq(part["分类组_B"])
#             )
#
#             direction_rows.append({
#                 **key,
#                 "两任务都单错人数": int(both_single.sum()),
#                 "判对模型一致人数": int(same_direction.sum()),
#                 "判对模型相反人数": int(switched.sum()),
#                 "单错方向一致率_百分比": percentage(
#                     int(same_direction.sum()), int(both_single.sum())
#                 ),
#             })
#             save_csv(
#                 part.loc[switched],
#                 folder / f"真实{diagnosis}_两种单错互相转换名单.csv",
#             )
#
#             # 行是任务 A 的分组，列是任务 B 的分组。
#             transition = pd.crosstab(
#                 part["分类组_A"], part["分类组_B"]
#             ).reindex(
#                 index=GROUP_ORDER, columns=GROUP_ORDER, fill_value=0
#             )
#             transition.index.name = "任务A分组"
#             transition.columns.name = None
#             save_csv(
#                 transition.reset_index(),
#                 folder / f"真实{diagnosis}_四组转换人数.csv",
#             )
#
#     overlap = pd.DataFrame(overlap_rows)
#     directions = pd.DataFrame(direction_rows)
#     save_csv(overlap, OUT / "两种单错_跨任务重合度.csv")
#     save_csv(directions, OUT / "两任务都单错时_方向一致率.csv")
#     # 使用本次计算结果直接画图
#     if not overlap.empty:
#         plot_overlap(overlap)
#
#     print("\n同一种单错人群的跨任务重合度")
#     print(overlap.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
#
#     print("\n两个任务都出现单错时，判对模型是否一致")
#     print(directions.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
#     print(f"\n结果保存在 {OUT}")
#
#
# main()