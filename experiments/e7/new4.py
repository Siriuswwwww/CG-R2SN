import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm

from scipy.stats import mannwhitneyu, t, ttest_ind


# ==================== 1. 配置 ====================

# 输入地址保持不变
PRED_ROOT = Path(os.environ.get("CG_PRED_ROOT", r"example/project\result\e6\result2_误分类"))

CLINICAL_FILE = Path(os.environ.get("CG_CLINICAL_FILE", r"example/data\data_nii\MCAD_info_809_fmriprep_withTIV.xlsx"))

# 新结果单独保存
OUT = Path(os.environ.get("CG_OUT", r"example/project\result\e7\result_10\诊断年龄校正"))

THRESHOLD = 0.5

# 至少一组有效人数不足5时，仅描述，不计算检验。
# 这是程序设定的最低人数限制，不代表达到5人就一定可靠。
MIN_N = 5

BOX_ALPHA = 0.55
SHOW_FIGURES = False

TASKS = [
    ("AD_vs_NC", "AD", "NC"),
    ("MCI_vs_NC", "MCI", "NC"),
    ("AD_vs_MCI", "AD", "MCI"),
]

# 左侧是输出名称，右侧是临床Excel实际列名。
COLUMNS = {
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
    "Microsoft YaHei",
    "SimHei",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False


# ==================== 2. 通用函数 ====================

def save_csv(df, name):
    OUT.mkdir(parents=True, exist_ok=True)

    df.to_csv(
        OUT / name,
        index=False,
        encoding="utf-8-sig",
    )


def save_fig(fig, name):
    fig.tight_layout(rect=[0, 0, 1, 0.93])

    fig.savefig(
        OUT / f"{name}.png",
        dpi=300,
        bbox_inches="tight",
    )

    fig.savefig(
        OUT / f"{name}.pdf",
        bbox_inches="tight",
    )

    if SHOW_FIGURES:
        plt.show()

    plt.close(fig)


def normalize_id(s):
    return (
        s.astype("string")
        .str.strip()
        .str.replace(r"(?i)\.csv$", "", regex=True)
        .str.casefold()
    )


def check_ids(s, source):
    if (
        s.isna().any()
        or s.eq("").any()
        or s.duplicated().any()
    ):
        raise ValueError(
            f"{source} 存在空白或重复ID"
        )


def star(q):
    if pd.isna(q) or q >= 0.05:
        return ""

    if q < 0.001:
        return "***"

    if q < 0.01:
        return "**"

    return "*"


# ==================== 3. 按原方法建立两组 ====================

def build_groups():
    records = []

    for task, positive, negative in TASKS:
        df = pd.read_csv(
            PRED_ROOT / task / "全部配对预测.csv",
            dtype={"subject_id": "string"},
            float_precision="round_trip",
        )

        required = {
            "subject_id",
            "diagnosis",
            "H_阳性概率",
            "CG_阳性概率",
        }

        missing = required - set(df.columns)

        if missing:
            raise ValueError(
                f"{task} 缺少列 {sorted(missing)}"
            )

        if df.empty:
            raise ValueError(
                f"{task} 预测表为空"
            )

        df["id_key"] = normalize_id(
            df["subject_id"]
        )
        check_ids(df["id_key"], task)

        df["diagnosis"] = (
            df["diagnosis"]
            .astype("string")
            .str.strip()
        )

        if not df["diagnosis"].isin(
            [positive, negative]
        ).all():
            raise ValueError(
                f"{task} 真实诊断异常"
            )

        actual = df["diagnosis"].eq(positive)
        correct = {}

        for model in ["H", "CG"]:
            probability = pd.to_numeric(
                df[f"{model}_阳性概率"],
                errors="coerce",
            )

            if not probability.between(0, 1).all():
                raise ValueError(
                    f"{task} 的 {model} 概率缺失或异常"
                )

            correct[model] = (
                probability.ge(THRESHOLD)
                .eq(actual)
            )

        records.append(
            df[
                ["id_key", "subject_id", "diagnosis"]
            ].assign(
                任务=task,
                仅海马正确=(
                    correct["H"] & ~correct["CG"]
                ),
                仅扣带回正确=(
                    correct["CG"] & ~correct["H"]
                ),
            )
        )

    records = pd.concat(
        records,
        ignore_index=True,
    )

    inconsistent = (
        records.groupby("id_key")["diagnosis"]
        .nunique()
        .gt(1)
    )

    if inconsistent.any():
        raise ValueError(
            "同一ID跨任务的真实诊断不一致"
        )

    people = (
        records.groupby("id_key", sort=False)
        .agg(
            subject_id=("subject_id", "first"),
            diagnosis=("diagnosis", "first"),
            有效任务数=("任务", "nunique"),
            仅海马正确任务数=("仅海马正确", "sum"),
            仅扣带回正确任务数=(
                "仅扣带回正确", "sum"
            ),
        )
        .reset_index()
    )

    # 至少一次仅海马正确 / 至少一次仅扣带回正确
    h_member = people[
        "仅海马正确任务数"
    ].gt(0)

    cg_member = people[
        "仅扣带回正确任务数"
    ].gt(0)

    # 两份名单的交集单独保存，不进入独立两组比较。
    save_csv(
        people.loc[h_member & cg_member],
        "两份总名单交集_单独保存.csv",
    )

    selected = people.loc[
        h_member ^ cg_member
    ].copy()

    selected["比较组"] = np.where(
        selected["仅海马正确任务数"].gt(0),
        "海马组",
        "扣带回组",
    )

    if selected.empty:
        raise ValueError(
            "没有符合条件的不重合受试者"
        )

    save_csv(
        records,
        "全部受试者_逐任务筛选记录.csv",
    )

    return selected


# ==================== 4. 匹配临床数据 ====================

def merge_clinical(people):
    raw = pd.read_excel(
        CLINICAL_FILE,
        sheet_name="Sheet1",
        dtype=str,
    )

    raw.columns = raw.columns.str.strip()

    if raw.columns.duplicated().any():
        raise ValueError(
            "临床表存在重复列名"
        )

    if "sub" not in raw:
        raise ValueError(
            "临床表缺少 sub 列"
        )

    clinical = pd.DataFrame({
        "id_key": normalize_id(raw["sub"])
    })

    # 排除Excel空白行。
    clinical = clinical.loc[
        clinical["id_key"].fillna("").ne("")
    ].copy()

    check_ids(
        clinical["id_key"],
        "临床表",
    )

    variables = []

    for variable, column in COLUMNS.items():
        if column not in raw:
            print(
                f"缺少临床列 {column}，"
                f"跳过 {variable}"
            )
            continue

        values = pd.to_numeric(
            raw.loc[clinical.index, column],
            errors="coerce",
        )

        clinical[variable] = values.where(
            np.isfinite(values)
        )

        variables.append(variable)

    if "Age" not in variables:
        raise ValueError(
            "年龄校正需要临床表含 Age 列"
        )

    # 不填补临床缺失值。
    # 每项检验分别使用该项分析需要的完整案例。
    table = people.merge(
        clinical,
        on="id_key",
        how="left",
        validate="one_to_one",
        indicator="临床匹配",
    )

    save_csv(
        table.loc[
            table["临床匹配"].eq("left_only")
        ],
        "未匹配临床表名单.csv",
    )

    save_csv(
        table,
        "不重合两组_临床总名单.csv",
    )

    for group in GROUPS:
        save_csv(
            table.loc[
                table["比较组"].eq(group)
            ],
            f"{group}_名单及临床特征.csv",
        )

    return table, variables


# ==================== 5. BH-FDR ====================

def apply_fdr(df):
    df = df.copy()
    df["q_BH"] = np.nan

    # 三个检验家族分别校正：
    # 1. 原始总体全部指标
    # 2. 调整总体全部可检验指标
    # 3. NC、MCI、AD分层的全部指标合在一起
    #
    # 本版不将MMSE单独划为一个检验家族。
    for _, family in df.groupby("分析类型"):
        p = (
            family["p"]
            .dropna()
            .sort_values()
        )

        if p.empty:
            continue

        adjusted = (
            p.to_numpy()
            * len(p)
            / np.arange(1, len(p) + 1)
        )

        df.loc[p.index, "q_BH"] = (
            np.minimum.accumulate(
                adjusted[::-1]
            )[::-1]
            .clip(0, 1)
        )

    df["显著性"] = df["q_BH"].map(star)

    return df


def empty_result():
    return {
        "方法": "",
        "效应名称": "",
        "效应值": np.nan,
        "95%CI下限": np.nan,
        "95%CI上限": np.nan,
        "p": np.nan,
        "说明": "",
    }


# ==================== 6. 原始两组比较 ====================

def raw_compare(a, b, variable):
    row = empty_result()

    if min(len(a), len(b)) < MIN_N:
        row["说明"] = (
            "至少一组有效人数不足，仅描述"
        )
        return row

    # CDR保留原来的非参数检验。
    if variable == "平均CDR":
        u, p = mannwhitneyu(
            a,
            b,
            alternative="two-sided",
            method="asymptotic",
        )

        row.update({
            "方法": "Mann–Whitney U",
            "效应名称": (
                "秩二列相关，"
                "正值偏向海马组较高"
            ),
            "效应值": (
                2 * u / (len(a) * len(b)) - 1
            ),
            "p": p,
        })

        return row

    difference = a.mean() - b.mean()

    va = a.var(ddof=1) / len(a)
    vb = b.var(ddof=1) / len(b)

    row.update({
        "效应名称": (
            "海马组减扣带回组的原始均值差"
        ),
        "效应值": difference,
    })

    if va + vb <= 0:
        row["说明"] = (
            "无法估计标准误，仅描述"
        )
        return row

    degrees = (
        (va + vb) ** 2
        / (
            va ** 2 / (len(a) - 1)
            + vb ** 2 / (len(b) - 1)
        )
    )

    margin = (
        t.ppf(0.975, degrees)
        * np.sqrt(va + vb)
    )

    row.update({
        "方法": "Welch独立样本t检验",
        "95%CI下限": difference - margin,
        "95%CI上限": difference + margin,
        "p": ttest_ind(
            a,
            b,
            equal_var=False,
        ).pvalue,
    })

    return row


# ==================== 7. 总体调整分析 ====================

def adjusted_sample(table, variable):
    required = [
        variable,
        "diagnosis",
        "比较组",
    ]

    if variable != "Age":
        required.append("Age")

    return table.dropna(
        subset=required
    ).copy()


def adjusted_compare(table, variable):
    part = adjusted_sample(
        table,
        variable,
    )

    row = empty_result()

    counts = part[
        "比较组"
    ].value_counts()

    row.update({
        "海马组有效n": int(
            counts.get("海马组", 0)
        ),
        "扣带回组有效n": int(
            counts.get("扣带回组", 0)
        ),
        "完整案例n": len(part),
        "校正变量": (
            "诊断"
            if variable == "Age"
            else "诊断、年龄"
        ),
    })

    if variable == "平均CDR":
        row.update({
            "校正变量": "",
            "说明": (
                "CDR保留原始Mann–Whitney检验，"
                "本版不做调整模型"
            ),
        })
        return row, []

    if min(
        row["海马组有效n"],
        row["扣带回组有效n"],
    ) < MIN_N:
        row["说明"] = (
            "至少一组完整案例不足，仅描述"
        )
        return row, []

    # H_group：
    # 海马组=1，扣带回组=0。
    #
    # 因此H_group系数表示：
    # 海马组减扣带回组的调整后均值差。
    x = pd.DataFrame(
        {
            "const": 1.0,
            "H_group": (
                part["比较组"]
                .eq("海马组")
                .astype(float)
            ),
        },
        index=part.index,
    )

    # Age作为结局时，不再把Age放入自变量。
    if variable != "Age":
        x["Age_centered"] = (
            part["Age"]
            - part["Age"].mean()
        )

    # 诊断按分类变量处理。
    # 不把NC/MCI/AD简单当成连续的0/1/2。
    diagnosis_dummies = pd.get_dummies(
        part["diagnosis"],
        prefix="Diagnosis",
        drop_first=True,
        dtype=float,
    )

    x = pd.concat(
        [x, diagnosis_dummies],
        axis=1,
    ).astype(float)

    if (
        len(part) <= x.shape[1]
        or np.linalg.matrix_rank(
            x.to_numpy()
        ) < x.shape[1]
    ):
        row["说明"] = (
            "模型不可辨识或没有残差自由度，"
            "跳过调整检验"
        )
        return row, []

    y = part[variable].astype(float)

    base = sm.OLS(y, x).fit()

    leverage = (
        base.get_influence()
        .hat_matrix_diag
    )

    if np.any(
        leverage >= 1 - 1e-10
    ):
        row["说明"] = (
            "出现极端杠杆值，"
            "无法可靠计算HC3标准误"
        )
        return row, []

    fit = sm.OLS(
        y,
        x,
    ).fit(
        cov_type="HC3",
        use_t=True,
    )

    group_se = float(
        fit.bse["H_group"]
    )

    if (
        not np.isfinite(group_se)
        or group_se <= 0
    ):
        row["说明"] = (
            "无法估计组别效应标准误"
        )
        return row, []

    ci = fit.conf_int()

    row.update({
        "方法": (
            "多元线性回归，HC3稳健标准误"
        ),
        "效应名称": (
            "海马组减扣带回组的调整后均值差"
        ),
        "效应值": fit.params["H_group"],
        "95%CI下限": ci.loc["H_group", 0],
        "95%CI上限": ci.loc["H_group", 1],
        "p": fit.pvalues["H_group"],
        "说明": (
            "估计共同组别效应，"
            "未包含组别与诊断交互项"
        ),
    })

    coefficients = []

    for term in x.columns:
        coefficients.append({
            "指标": variable,
            "模型变量": term,
            "系数": fit.params[term],
            "稳健标准误": fit.bse[term],
            "95%CI下限": ci.loc[term, 0],
            "95%CI上限": ci.loc[term, 1],
            "p": fit.pvalues[term],
        })

    return row, coefficients


# ==================== 8. 汇总统计 ====================

def statistics(table, variables):
    scopes = {"总体": table}

    for diagnosis in ["NC", "MCI", "AD"]:
        part = table.loc[
            table["diagnosis"].eq(diagnosis)
        ]

        if not part.empty:
            scopes[
                f"真实{diagnosis}"
            ] = part

    descriptions = []
    tests = []
    coefficients = []

    # 原始总体和诊断分层比较。
    for scope, part in scopes.items():
        for variable in variables:
            values = []

            for group in GROUPS:
                members = part.loc[
                    part["比较组"].eq(group)
                ]

                valid = members[
                    variable
                ].dropna()

                values.append(valid)

                descriptions.append({
                    "分析范围": scope,
                    "指标": variable,
                    "比较组": group,
                    "组总人数": len(members),
                    "有效n": len(valid),
                    "缺失n": (
                        len(members) - len(valid)
                    ),
                    "均值": valid.mean(),
                    "SD": valid.std(),
                    "中位数": valid.median(),
                    "Q1": valid.quantile(0.25),
                    "Q3": valid.quantile(0.75),
                })

            tests.append({
                "分析类型": (
                    "原始总体"
                    if scope == "总体"
                    else "诊断分层"
                ),
                "分析范围": scope,
                "指标": variable,
                "海马组有效n": len(values[0]),
                "扣带回组有效n": len(values[1]),
                **raw_compare(
                    values[0],
                    values[1],
                    variable,
                ),
            })

    # 新增总体诊断、年龄校正。
    for variable in variables:
        row, coef = adjusted_compare(
            table,
            variable,
        )

        tests.append({
            "分析类型": "调整总体",
            "分析范围": "总体",
            "指标": variable,
            **row,
        })

        coefficients.extend(coef)

    tests = apply_fdr(
        pd.DataFrame(tests)
    )

    save_csv(
        pd.DataFrame(descriptions),
        "01_临床特征原始描述统计.csv",
    )

    save_csv(
        tests,
        "02_全部检验结果.csv",
    )

    save_csv(
        tests.loc[
            tests["分析类型"].eq("调整总体")
        ],
        "03_总体诊断年龄校正结果.csv",
    )

    if coefficients:
        save_csv(
            pd.DataFrame(coefficients),
            "04_回归全部系数_仅组别p进入FDR.csv",
        )

    return scopes, tests


# ==================== 9. 诊断构成图 ====================

def plot_diagnosis(table):
    counts = pd.crosstab(
        table["比较组"],
        table["diagnosis"],
    ).reindex(
        index=GROUPS,
        columns=["NC", "MCI", "AD"],
        fill_value=0,
    )

    save_csv(
        counts.reset_index(),
        "两组诊断构成人数.csv",
    )

    proportions = (
        counts.div(
            counts.sum(axis=1).replace(
                0,
                np.nan,
            ),
            axis=0,
        )
        .fillna(0)
        * 100
    )

    fig, ax = plt.subplots(
        figsize=(6.5, 5)
    )

    bottom = np.zeros(2)

    for diagnosis, color in zip(
        ["NC", "MCI", "AD"],
        ["#5593A3", "#FCEA60", "#6A3474"],
    ):
        heights = proportions[
            diagnosis
        ].to_numpy()

        ax.bar(
            GROUPS,
            heights,
            bottom=bottom,
            color=color,
            label=diagnosis,
            width=0.55,
        )

        for j, height in enumerate(heights):
            if height > 0:
                n = counts.iloc[j][diagnosis]

                ax.text(
                    j,
                    bottom[j] + height / 2,
                    f"{n}人\n{height:.1f}%",
                    ha="center",
                    va="center",
                    color=(
                        "white"
                        if diagnosis == "AD"
                        else "#222222"
                    ),
                )

        bottom += heights

    ax.set(
        ylim=(0, 100),
        ylabel="组内比例 (%)",
        title="两组真实诊断构成",
    )

    ax.legend(
        frameon=False,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.15),
    )

    save_fig(
        fig,
        "05_两组诊断构成",
    )


# ==================== 10. 临床箱线图 ====================

def plot_boxes(
    table,
    scope,
    kind,
    variables,
    tests,
):
    fig, axes = plt.subplots(
        3,
        3,
        figsize=(13, 11),
    )

    rng = np.random.default_rng(42)

    for ax, variable in zip(
        axes.flat,
        COLUMNS,
    ):
        ax.set_title(variable)

        if variable not in variables:
            ax.text(
                0.5,
                0.5,
                "缺少此列",
                transform=ax.transAxes,
                ha="center",
            )
            ax.set_axis_off()
            continue

        if (
            kind == "调整总体"
            and variable == "平均CDR"
        ):
            ax.text(
                0.5,
                0.5,
                "CDR见原始比较图\n"
                "本版不做调整检验",
                transform=ax.transAxes,
                ha="center",
                va="center",
            )
            ax.set_axis_off()
            continue

        # 调整总体图使用对应回归的完整案例。
        # 箱体仍然展示这些人的原始测量值。
        if kind == "调整总体":
            part = adjusted_sample(
                table,
                variable,
            )
        else:
            part = table

        values = [
            part.loc[
                part["比较组"].eq(group),
                variable,
            ].dropna()
            for group in GROUPS
        ]

        for position, valid, color in zip(
            [1, 2],
            values,
            COLORS,
        ):
            if valid.empty:
                continue

            ax.boxplot(
                valid.to_numpy(),
                positions=[position],
                widths=0.45,
                patch_artist=True,
                manage_ticks=False,
                showfliers=False,
                boxprops={
                    "facecolor": color,
                    "alpha": BOX_ALPHA,
                },
                medianprops={
                    "color": "#222222",
                    "linewidth": 1.5,
                },
            )

            ax.scatter(
                position + rng.uniform(
                    -0.12,
                    0.12,
                    len(valid),
                ),
                valid,
                s=12,
                color=color,
                alpha=0.5,
                linewidths=0,
            )

        row = tests.loc[
            tests["分析类型"].eq(kind)
            & tests["分析范围"].eq(scope)
            & tests["指标"].eq(variable)
        ].iloc[0]

        mark = row["显著性"]

        # 仅画FDR显著结果，不显示ns。
        if mark:
            low, high = ax.get_ylim()
            span = high - low
            height = high + 0.04 * span

            ax.plot(
                [1, 1, 2, 2],
                [
                    height - 0.025 * span,
                    height,
                    height,
                    height - 0.025 * span,
                ],
                color="#333333",
                linewidth=1,
            )

            ax.text(
                1.5,
                height + 0.01 * span,
                mark,
                ha="center",
                va="bottom",
                fontsize=12,
            )

            ax.set_ylim(
                low,
                high + 0.22 * span,
            )

        ax.set_xticks(
            [1, 2],
            [
                f"{group}\nn={len(valid)}"
                for group, valid in zip(
                    GROUPS,
                    values,
                )
            ],
        )

        ax.set_xlim(0.5, 2.5)
        ax.grid(axis="y", alpha=0.18)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    if kind == "调整总体":
        note = (
            "箱体为回归样本的原始分布；"
            "星号为诊断、年龄校正后的组别检验"
            "（Age仅校正诊断）"
        )
    else:
        note = (
            "箱体与星号均对应未调整比较"
        )

    fig.suptitle(
        f"{scope} · {kind}\n"
        f"{note}\n"
        "BH-FDR：* q<0.05，"
        "** q<0.01，*** q<0.001",
        fontsize=12,
    )

    save_fig(
        fig,
        f"06_{scope}_{kind}_临床箱线图",
    )


# ==================== 11. 运行 ====================

def main():
    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    people = build_groups()

    table, variables = merge_clinical(
        people
    )

    scopes, tests = statistics(
        table,
        variables,
    )

    plot_diagnosis(table)

    # 原始总体 + 三个诊断分层箱线图。
    for scope, part in scopes.items():
        kind = (
            "原始总体"
            if scope == "总体"
            else "诊断分层"
        )

        plot_boxes(
            part,
            scope,
            kind,
            variables,
            tests,
        )

    # 新增总体调整检验对应的箱线图。
    plot_boxes(
        table,
        "总体",
        "调整总体",
        variables,
        tests,
    )

    print(
        "\n两组人数"
        "（每位受试者只计一次）"
    )

    print(
        table["比较组"]
        .value_counts()
        .reindex(
            GROUPS,
            fill_value=0,
        )
        .to_string()
    )

    columns = [
        "分析范围",
        "指标",
        "海马组有效n",
        "扣带回组有效n",
        "效应值",
        "95%CI下限",
        "95%CI上限",
        "p",
        "q_BH",
        "显著性",
    ]

    print(
        "\n总体调整结果"
        "（效应值=海马组−扣带回组）"
    )

    print(
        tests.loc[
            tests["分析类型"].eq("调整总体"),
            columns,
        ].to_string(index=False)
    )

    print(
        "\n达到FDR显著性的全部结果"
    )

    significant = tests.loc[
        tests["q_BH"].lt(0.05)
    ]

    if significant.empty:
        print(
            "没有 q<0.05 的结果"
        )
    else:
        print(
            significant[
                ["分析类型"] + columns
            ].to_string(index=False)
        )

    skipped = tests.loc[
        tests["分析类型"].eq("调整总体")
        & tests["p"].isna(),
        ["指标", "说明"],
    ]

    if not skipped.empty:
        print(
            "\n未进行总体调整检验的指标"
        )
        print(
            skipped.to_string(index=False)
        )

    print(
        f"\n结果保存在 {OUT}"
    )


if __name__ == "__main__":
    main()