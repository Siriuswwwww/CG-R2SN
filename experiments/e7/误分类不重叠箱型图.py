import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import mannwhitneyu, t, ttest_ind


# ==================== 1. 配置 ====================
PRED_ROOT = Path(os.environ.get("CG_PRED_ROOT", r"example/project\result\e6\result2_误分类"))
CLINICAL_FILE = Path(os.environ.get("CG_CLINICAL_FILE", r"example/data\data_nii\MCAD_info_809_fmriprep_withTIV.xlsx"))
OUT = Path(os.environ.get("CG_OUT", r"example/project\result\e7\result_10"))

THRESHOLD = 0.5
MIN_N = 5

TASKS = [
    ("AD_vs_NC", "AD", "NC"),
    ("MCI_vs_NC", "MCI", "NC"),
    ("AD_vs_MCI", "AD", "MCI"),
]

# 右侧为临床总表里的实际列名。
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

GROUPS = ["海马组", "扣带回组"]
COLORS = ["#6A3474", "#5593A3"]

plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei", "SimHei", "DejaVu Sans"
]
plt.rcParams["axes.unicode_minus"] = False


def save_csv(table, filename):
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(
        OUT / filename, index=False, encoding="utf-8-sig"
    )


def save_figure(fig, filename):
    fig.savefig(
        OUT / f"{filename}.png", dpi=300, bbox_inches="tight"
    )
    fig.savefig(OUT / f"{filename}.pdf", bbox_inches="tight")
    plt.close(fig)


def normalize_id(values):
    return (
        values.astype("string").str.strip()
        .str.replace(r"(?i)\.csv$", "", regex=True)
        .str.casefold()
    )


def check_ids(ids, source):
    if ids.isna().any() or ids.eq("").any() or ids.duplicated().any():
        raise ValueError(f"{source} 存在空白或重复ID")


# ==================== 2. 从预测表筛出两组 ====================
def build_groups():
    records = []

    for task, positive, negative in TASKS:
        df = pd.read_csv(
            PRED_ROOT / task / "全部配对预测.csv",
            dtype={"subject_id": "string"},
            float_precision="round_trip",
        )
        required = {
            "subject_id", "diagnosis", "H_阳性概率", "CG_阳性概率"
        }
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"{task} 缺少列 {sorted(missing)}")
        if df.empty:
            raise ValueError(f"{task} 预测表为空")

        df["id_key"] = normalize_id(df["subject_id"])
        check_ids(df["id_key"], task)
        df["diagnosis"] = df["diagnosis"].astype("string").str.strip()

        if (
            df["diagnosis"].isna().any()
            or not df["diagnosis"].isin([positive, negative]).all()
        ):
            raise ValueError(f"{task} 的真实诊断异常")

        actual = df["diagnosis"].eq(positive)
        correct = {}

        for model in ("H", "CG"):
            probability = pd.to_numeric(
                df[f"{model}_阳性概率"], errors="coerce"
            )
            if not probability.between(0, 1).all():
                raise ValueError(f"{task} 的 {model} 概率异常")
            correct[model] = probability.ge(THRESHOLD).eq(actual)

        records.append(pd.DataFrame({
            "id_key": df["id_key"],
            "subject_id": df["subject_id"],
            "diagnosis": df["diagnosis"],
            "任务": task,
            "仅海马正确": correct["H"] & ~correct["CG"],
            "仅扣带回正确": correct["CG"] & ~correct["H"],
        }))

    records = pd.concat(records, ignore_index=True)

    inconsistent = records.groupby("id_key")["diagnosis"].nunique().gt(1)
    if inconsistent.any():
        raise ValueError("同一ID在不同任务中的真实诊断不一致")

    individuals = records.groupby("id_key", sort=False).agg(
        subject_id=("subject_id", "first"),
        diagnosis=("diagnosis", "first"),
        有效任务数=("任务", "nunique"),
        仅海马正确任务数=("仅海马正确", "sum"),
        仅扣带回正确任务数=("仅扣带回正确", "sum"),
    ).reset_index()

    h_member = individuals["仅海马正确任务数"].gt(0)
    cg_member = individuals["仅扣带回正确任务数"].gt(0)

    save_csv(
        individuals.loc[h_member & cg_member],
        "两份总名单交集_单独保存.csv",
    )

    selected = individuals.loc[h_member ^ cg_member].copy()
    selected["比较组"] = np.where(
        selected["仅海马正确任务数"].gt(0), "海马组", "扣带回组"
    )

    save_csv(
        records.loc[records["id_key"].isin(selected["id_key"])],
        "两组受试者_逐任务筛选记录.csv",
    )
    return selected


# ==================== 3. 匹配临床表 ====================
def merge_clinical(individuals):
    raw = pd.read_excel(
        CLINICAL_FILE, sheet_name="Sheet1", dtype=str
    )
    raw.columns = raw.columns.str.strip()
    if "sub" not in raw:
        raise ValueError("临床总表缺少 sub 列")

    clinical = pd.DataFrame({"id_key": normalize_id(raw["sub"])})
    clinical = clinical.loc[
        clinical["id_key"].fillna("").ne("")
    ].copy()
    check_ids(clinical["id_key"], "临床总表")

    variables = []
    for variable, column in COLUMN_NAMES.items():
        if column not in raw:
            print(f"临床总表缺少 {column}，跳过 {variable}")
            continue

        values = pd.to_numeric(
            raw.loc[clinical.index, column], errors="coerce"
        )
        clinical[variable] = values.where(np.isfinite(values))
        variables.append(variable)

    if not variables:
        raise ValueError("没有匹配到任何临床指标，请检查列名")

    merged = individuals.merge(
        clinical, on="id_key", how="left",
        validate="one_to_one", indicator="临床匹配",
    )
    save_csv(
        merged.loc[merged["临床匹配"].eq("left_only")],
        "未匹配临床表的受试者.csv",
    )
    save_csv(merged, "不重合两组_临床总名单.csv")

    for group in GROUPS:
        save_csv(
            merged.loc[merged["比较组"].eq(group)],
            f"{group}_名单及临床特征.csv",
        )

    return merged, variables


# ==================== 4. 描述和检验 ====================
def compare(a, b, variable):
    row = {
        "海马组有效n": len(a),
        "扣带回组有效n": len(b),
        "方法": "仅描述：至少一组有效人数不足",
        "效应名称": "",
        "效应值": np.nan,
        "95%CI下限": np.nan,
        "95%CI上限": np.nan,
        "p": np.nan,
    }
    if min(len(a), len(b)) < MIN_N:
        return row

    if variable == "平均CDR":
        statistic, p = mannwhitneyu(
            a, b, alternative="two-sided", method="asymptotic"
        )
        row.update({
            "方法": "Mann–Whitney U",
            "效应名称": "秩二列相关，正值偏向海马组较高",
            "效应值": 2 * statistic / (len(a) * len(b)) - 1,
            "p": p,
        })
        return row

    difference = float(a.mean() - b.mean())
    va = a.var(ddof=1) / len(a)
    vb = b.var(ddof=1) / len(b)
    variance = va + vb

    row.update({
        "效应名称": "海马组减扣带回组的均值差",
        "效应值": difference,
    })
    if not np.isfinite(variance) or variance <= 0:
        row["方法"] = "仅描述：无法估计标准误"
        return row

    degrees = variance**2 / (
        va**2 / (len(a) - 1) + vb**2 / (len(b) - 1)
    )
    margin = t.ppf(0.975, degrees) * np.sqrt(variance)

    row.update({
        "方法": "Welch独立样本t检验",
        "95%CI下限": difference - margin,
        "95%CI上限": difference + margin,
        "p": ttest_ind(a, b, equal_var=False).pvalue,
    })
    return row


def significance(q):
    if pd.isna(q) or q >= 0.05:
        return ""
    if q < 0.001:
        return "***"
    if q < 0.01:
        return "**"
    return "*"


def calculate_statistics(scopes, variables):
    descriptions, tests = [], []

    for scope, part in scopes.items():
        for variable in variables:
            values = {}
            for group in GROUPS:
                members = part.loc[part["比较组"].eq(group)]
                valid = members[variable].dropna()
                values[group] = valid
                descriptions.append({
                    "分析范围": scope,
                    "指标": variable,
                    "比较组": group,
                    "组总人数": len(members),
                    "有效n": len(valid),
                    "缺失n": len(members) - len(valid),
                    "均值": valid.mean(),
                    "SD": valid.std(),
                    "中位数": valid.median(),
                    "Q1": valid.quantile(0.25),
                    "Q3": valid.quantile(0.75),
                })

            tests.append({
                "分析范围": scope,
                "指标": variable,
                "校正类别": "MMSE" if variable == "MMSE" else "探索指标",
                **compare(values["海马组"], values["扣带回组"], variable),
            })

    tests = pd.DataFrame(tests)
    tests["q_BH"] = np.nan

    # 总体和诊断分层各自校正，MMSE与其他探索指标分别校正。
    tests["分析层级"] = np.where(
        tests["分析范围"].eq("总体"), "总体", "诊断分层"
    )
    for _, family in tests.groupby(["分析层级", "校正类别"]):
        p = family["p"].dropna().sort_values()
        if p.empty:
            continue
        adjusted = p.to_numpy() * len(p) / np.arange(1, len(p) + 1)
        tests.loc[p.index, "q_BH"] = np.minimum.accumulate(
            adjusted[::-1]
        )[::-1].clip(0, 1)

    tests["显著性"] = tests["q_BH"].map(significance)
    save_csv(pd.DataFrame(descriptions), "临床特征描述统计.csv")
    save_csv(tests, "临床特征组间检验.csv")
    return tests


# ==================== 5. 诊断构成和箱线图 ====================
def plot_diagnosis(table):
    counts = pd.crosstab(
        table["比较组"], table["diagnosis"]
    ).reindex(index=GROUPS, columns=["NC", "MCI", "AD"], fill_value=0)

    save_csv(counts.reset_index(), "两组诊断构成人数.csv")

    totals = counts.sum(axis=1)
    proportions = counts.div(
        totals.replace(0, np.nan), axis=0
    ).fillna(0) * 100

    fig, ax = plt.subplots(figsize=(6.5, 5))
    bottom = np.zeros(2)

    for diagnosis, color in zip(
        ["NC", "MCI", "AD"],
        ["#5593A3", "#FCEA60", "#6A3474"],
    ):
        heights = proportions[diagnosis].to_numpy()
        ax.bar(
            GROUPS, heights, bottom=bottom,
            color=color, label=diagnosis, width=0.55,
        )
        for position, height in enumerate(heights):
            if height > 0:
                ax.text(
                    position, bottom[position] + height / 2,
                    f"{counts.iloc[position][diagnosis]}人\n{height:.1f}%",
                    ha="center", va="center", fontsize=9,
                    color="white" if diagnosis == "AD" else "#222222",
                )
        bottom += heights

    ax.set_ylim(0, 100)
    ax.set_ylabel("组内比例 (%)")
    ax.set_title("不重合两组的诊断构成")
    ax.legend(
        frameon=False, ncol=3,
        loc="lower center", bbox_to_anchor=(0.5, 1.02),
    )
    fig.tight_layout()
    save_figure(fig, "01_两组诊断构成")


def plot_clinical(part, scope, variables, tests):
    fig, axes = plt.subplots(3, 3, figsize=(13, 11))
    rng = np.random.default_rng(42)

    for ax, variable in zip(axes.flat, COLUMN_NAMES):
        ax.set_title(variable)

        if variable not in variables:
            ax.text(
                0.5, 0.5, "缺少此列",
                transform=ax.transAxes, ha="center", va="center",
            )
            ax.set_axis_off()
            continue

        values = [
            part.loc[part["比较组"].eq(group), variable].dropna()
            for group in GROUPS
        ]

        for position, valid, color in zip([1, 2], values, COLORS):
            if valid.empty:
                continue
            ax.boxplot(
                valid.to_numpy(), positions=[position],
                widths=0.45, patch_artist=True,
                manage_ticks=False, showfliers=False,
                boxprops={"facecolor": color, "alpha": 0.55},
                medianprops={"color": "#222222", "linewidth": 1.5},
            )
            ax.scatter(
                position + rng.uniform(-0.12, 0.12, len(valid)),
                valid, s=12, color=color, alpha=0.5, linewidths=0,
            )

        row = tests.loc[
            tests["分析范围"].eq(scope) & tests["指标"].eq(variable)
        ].iloc[0]
        mark = row["显著性"]

        if mark and any(len(valid) for valid in values):
            low, high = ax.get_ylim()
            span = high - low
            height = high + 0.04 * span
            ax.plot(
                [1, 1, 2, 2],
                [height - 0.025 * span, height,
                 height, height - 0.025 * span],
                color="#333333", linewidth=1,
            )
            ax.text(
                1.5, height + 0.01 * span, mark,
                ha="center", va="bottom", fontsize=12,
            )
            ax.set_ylim(low, high + 0.22 * span)

        ax.set_xticks(
            [1, 2],
            [f"{group}\nn={len(valid)}"
             for group, valid in zip(GROUPS, values)],
        )
        ax.set_xlim(0.5, 2.5)
        ax.grid(axis="y", alpha=0.18)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle(
        f"{scope} · 不重合两组的临床特征\n"
        "BH-FDR校正后 * q<0.05，** q<0.01，*** q<0.001",
        fontsize=14,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save_figure(fig, f"02_{scope}_临床箱线图")


# ==================== 6. 运行 ====================
def main():
    OUT.mkdir(parents=True, exist_ok=True)

    individuals = build_groups()
    if individuals.empty:
        raise ValueError("没有进入两份名单且彼此不重合的受试者")

    table, variables = merge_clinical(individuals)

    scopes = {"总体": table}
    for diagnosis in ["NC", "MCI", "AD"]:
        part = table.loc[table["diagnosis"].eq(diagnosis)]
        if not part.empty:
            scopes[f"真实{diagnosis}"] = part

    tests = calculate_statistics(scopes, variables)

    plot_diagnosis(table)
    for scope, part in scopes.items():
        plot_clinical(part, scope, variables, tests)

    print("\n两组人数")
    print(
        table["比较组"].value_counts().reindex(
            GROUPS, fill_value=0
        ).to_string()
    )

    significant = tests.loc[tests["q_BH"].lt(0.05)]
    print("\nFDR校正后达到显著性的结果")
    if significant.empty:
        print("本次没有 q < 0.05 的结果")
    else:
        print(
            significant[
                ["分析范围", "指标", "方法",
                 "效应值", "p", "q_BH", "显著性"]
            ].to_string(index=False)
        )

    print(f"\n结果保存到 {OUT}")


if __name__ == '__main__':
    main()
