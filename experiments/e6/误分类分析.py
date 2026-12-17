from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
from scipy.stats import binomtest, chi2_contingency, kruskal, spearmanr


# ==================== 路径及列名 ====================
PRED_ROOT = Path(r"example/project\result\e6\result2_误分类")
CLINICAL_FILE = Path(r"example/data\data_nii\MCAD_info_809_fmriprep_withTIV.xlsx")
SAVE_ROOT = PRED_ROOT / "统计与图"
SHEET_NAME = "Sheet1"
ID_COLUMN = "sub"
THRESHOLD = 0.5

# 左边是输出名称，右边是临床总表实际列名。
CLINICAL_COLUMNS = {
    "Gender": "Gender",
    "Age": "Age",
    "MMSE": "MMSE",
    "延迟记忆": "延迟记忆",
    "原词辨认": "原词辨认",
    "新词辨认": "新词辨认",
    "MOCA": "MOCA",
    "eTIV": "eTIV",
    "TIV": "TIV",
}

TASKS = [
    ("AD_vs_NC", "AD", "NC"),
    ("MCI_vs_NC", "MCI", "NC"),
    ("AD_vs_MCI", "AD", "MCI"),
]
MODELS = {"CG": "扣带回", "H": "海马"}
MODEL_COLORS = {"CG": "#2A788E", "H": "#E3A33D"}

GROUPS = {
    (True, True): "双对",
    (True, False): "扣带回对\n海马错",
    (False, True): "海马对\n扣带回错",
    (False, False): "双错",
}
GROUP_ORDER = list(GROUPS.values())
GROUP_COLORS = ["#76A88E", "#2A788E", "#E3A33D", "#9E6A9E"]
COGNITION = ["MMSE", "MOCA", "延迟记忆", "原词辨认", "新词辨认"]

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


# ==================== 读表和配对 ====================
def save_table(table, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, encoding="utf-8-sig")


def save_figure(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def normalize_id(values):
    return (
        values.astype("string").str.strip()
        .str.replace(r"(?i)\.csv$", "", regex=True)
        .str.casefold()
    )


def check_ids(ids, source):
    if ids.isna().any() or ids.eq("").any() or ids.duplicated().any():
        raise ValueError(f"{source} 存在空白或重复的受试者 ID。")


def load_clinical():
    raw = pd.read_excel(CLINICAL_FILE, sheet_name=SHEET_NAME, dtype=str)
    raw.columns = raw.columns.str.strip()
    if ID_COLUMN not in raw:
        raise ValueError(f"临床总表缺少 ID 列 {ID_COLUMN}")

    table = pd.DataFrame({"id_key": normalize_id(raw[ID_COLUMN])})
    table = table.loc[table["id_key"].fillna("").ne("")].copy()
    check_ids(table["id_key"], "临床总表")

    available = []
    for name, column in CLINICAL_COLUMNS.items():
        if column not in raw:
            print(f"临床总表缺少 {column}，跳过该指标。")
            continue

        values = raw.loc[table.index, column]
        if name == "Gender":
            table[name] = values.str.strip().str.lower().map({
                "1": "男", "1.0": "男", "男": "男", "m": "男", "male": "男",
                "2": "女", "2.0": "女", "女": "女", "f": "女", "female": "女",
            })
        else:
            values = pd.to_numeric(values, errors="coerce")
            table[name] = values.where(np.isfinite(values))

        available.append(name)

    return table, available


def load_task(task, positive, negative, clinical, variables):
    path = PRED_ROOT / task / "全部配对预测.csv"
    table = pd.read_csv(path, dtype={"subject_id": "string"})
    required = {
        "subject_id", "diagnosis", "CG_阳性概率", "H_阳性概率",
    }
    if missing := required.difference(table.columns):
        raise ValueError(f"{task} 预测表缺少列 {sorted(missing)}")

    table["id_key"] = normalize_id(table["subject_id"])
    check_ids(table["id_key"], task)
    table["diagnosis"] = table["diagnosis"].astype("string").str.strip()
    table["真实标签"] = table["diagnosis"].map({positive: 1, negative: 0})
    if table.empty or table["真实标签"].isna().any():
        raise ValueError(f"{task} 预测表为空或含有不属于该任务的诊断。")

    for model in MODELS:
        column = f"{model}_阳性概率"
        table[column] = pd.to_numeric(table[column], errors="coerce")
        if not table[column].between(0, 1).all():
            raise ValueError(f"{task} 的 {column} 含有缺失或无效概率。")
        table[f"{model}_错误"] = table[column].ge(THRESHOLD).ne(table["真实标签"])

    table["统计分组"] = [
        GROUPS[pair]
        for pair in zip(~table["CG_错误"], ~table["H_错误"])
    ]

    # 统一使用临床总表的列，避免与预测表里已有的 MMSE 同名。
    table = table.drop(columns=variables, errors="ignore").merge(
        clinical, on="id_key", how="left", validate="one_to_one", indicator=True,
    )
    missing_clinical = table.loc[table["_merge"].eq("left_only"), ["subject_id", "diagnosis"]]
    save_table(missing_clinical, SAVE_ROOT / task / "未匹配临床表.csv")
    print(f"{task}：配对 {len(table)} 人，未匹配临床表 {len(missing_clinical)} 人。")
    return table


# ==================== 1. 双向误判图 ====================
def plot_errors(table, task, positive, negative, folder):
    fig, ax = plt.subplots(figsize=(8.2, 3.3))
    rows = []

    for y, diagnosis in enumerate([positive, negative]):
        part = table.loc[table["diagnosis"].eq(diagnosis)]
        n = len(part)
        row = {"任务": task, "真实诊断": diagnosis, "人数": n,
               "误判类型": "FN" if y == 0 else "FP"}

        for model, sign in [("CG", -1), ("H", 1)]:
            count = int(part[f"{model}_错误"].sum())
            rate = 100 * count / n if n else np.nan
            row[f"{model}_误判人数"] = count
            row[f"{model}_误判率_百分比"] = rate

            if n:
                ax.barh(y, sign * rate, color=MODEL_COLORS[model], height=0.40)
                ax.annotate(
                    f"{count}/{n}  {rate:.1f}%",
                    (sign * rate, y),
                    xytext=(sign * 5, 0), textcoords="offset points",
                    ha="right" if sign < 0 else "left", va="center", fontsize=9,
                )

        rows.append(row)

    rates = pd.DataFrame(rows)
    max_rate = np.nanmax(rates[["CG_误判率_百分比", "H_误判率_百分比"]].to_numpy())
    limit = max(20, 1.30 * max_rate + 7)
    ax.set_xlim(-limit, limit)
    ax.set_ylim(1.55, -0.55)
    ax.axvline(0, color="#333333", linewidth=1.1)
    ax.set_yticks(
        [0, 1],
        [f"真实 {positive} · FN", f"真实 {negative} · FP"],
    )
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{abs(x):g}%"))
    ax.set_xlabel("真实诊断组内的误判比例")
    ax.set_title(task.replace("_", " ") + "  两模型误判率")
    ax.text(0.25, 1.01, "扣带回", transform=ax.transAxes,
            ha="center", color=MODEL_COLORS["CG"], weight="bold")
    ax.text(0.75, 1.01, "海马", transform=ax.transAxes,
            ha="center", color=MODEL_COLORS["H"], weight="bold")
    ax.grid(axis="x", alpha=0.18)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.tight_layout()
    save_figure(fig, folder / "01_双向误判图.png")

    cg_wrong = table["CG_错误"]
    h_wrong = table["H_错误"]
    cg_only_correct = int((~cg_wrong & h_wrong).sum())
    h_only_correct = int((cg_wrong & ~h_wrong).sum())
    discordant = cg_only_correct + h_only_correct
    p = binomtest(cg_only_correct, discordant, p=0.5).pvalue if discordant else 1.0

    paired = {
        "任务": task,
        "配对人数": len(table),
        "双对": int((~cg_wrong & ~h_wrong).sum()),
        "扣带回对_海马错": cg_only_correct,
        "海马对_扣带回错": h_only_correct,
        "双错": int((cg_wrong & h_wrong).sum()),
        "扣带回减海马_准确率差_百分点": 100 * (cg_only_correct - h_only_correct) / len(table),
        "McNemar精确p": p,
    }
    save_table(rates, folder / "01_按真实诊断分层误判率.csv")
    return paired


# ==================== 2. 四组临床特征 ====================
def clinical_analysis(part, task, diagnosis, variables, folder):
    summaries, tests = [], []
    if not variables:
        return summaries, tests

    ncols = 3
    nrows = (len(variables) + ncols - 1) // ncols
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(13, 3.5 * nrows), squeeze=False,
    )
    axes = axes.ravel()

    for ax, variable in zip(axes, variables):
        raw_groups = [
            part.loc[part["统计分组"].eq(group), variable] for group in GROUP_ORDER
        ]
        valid_groups = [series.dropna() for series in raw_groups]
        labels = [
            f"{group}\nn={len(valid)}"
            for group, valid in zip(GROUP_ORDER, valid_groups)
        ]
        p = np.nan
        method = "仅描述"

        for group, raw, valid in zip(GROUP_ORDER, raw_groups, valid_groups):
            row = {
                "任务": task, "真实诊断": diagnosis, "变量": variable,
                "分组": group.replace("\n", "_"), "组总人数": len(raw),
                "有效人数": len(valid), "缺失人数": int(raw.isna().sum()),
            }
            if variable == "Gender":
                row["男"] = int(valid.eq("男").sum())
                row["女"] = int(valid.eq("女").sum())
                row["男比例"] = row["男"] / len(valid) if len(valid) else np.nan
                row["女比例"] = row["女"] / len(valid) if len(valid) else np.nan
            elif len(valid):
                row.update({
                    "均值": valid.mean(), "标准差": valid.std(),
                    "中位数": valid.median(),
                    "Q1": valid.quantile(0.25), "Q3": valid.quantile(0.75),
                })
            summaries.append(row)

        positions = np.arange(1, 5)

        if variable == "Gender":
            counts = np.array([
                [valid.eq("男").sum(), valid.eq("女").sum()]
                for valid in valid_groups
            ])
            totals = counts.sum(axis=1, keepdims=True)
            proportions = np.divide(
                100.0 * counts, totals, out=np.zeros_like(counts, dtype=float),
                where=totals != 0,
            )
            ax.bar(positions, proportions[:, 0], color="#4C78A8", label="男")
            ax.bar(positions, proportions[:, 1], bottom=proportions[:, 0],
                   color="#E39A9F", label="女")
            ax.set_ylim(0, 105)
            ax.set_ylabel("有效样本比例 (%)")
            ax.legend(frameon=False, fontsize=8)

            if (counts.sum(axis=1) > 0).all() and (counts.sum(axis=0) > 0).all():
                _, candidate_p, _, expected = chi2_contingency(counts, correction=False)
                if (expected >= 5).all():
                    method, p = "卡方检验", candidate_p
                else:
                    method = "仅描述：性别期望频数偏小"
        else:
            for x, valid, color in zip(positions, valid_groups, GROUP_COLORS):
                if valid.empty:
                    continue
                ax.boxplot(
                    valid.to_numpy(), positions=[x], widths=0.52,
                    patch_artist=True, showfliers=False,
                    boxprops={"facecolor": color, "alpha": 0.65},
                    medianprops={"color": "#222222", "linewidth": 1.2},
                )
                rng = np.random.default_rng(42 + x)
                ax.scatter(
                    x + rng.uniform(-0.14, 0.14, len(valid)), valid,
                    s=9, color=color, alpha=0.55, linewidths=0,
                )
            if all(len(valid) >= 5 for valid in valid_groups):
                pooled = pd.concat(valid_groups)
                if pooled.nunique() > 1:
                    method, p = "Kruskal–Wallis", kruskal(*valid_groups).pvalue
            else:
                method = "仅描述：至少一组有效人数不足5"

        ax.set_title(variable)
        ax.set_xticks(positions, labels, fontsize=8)
        ax.set_xlim(0.5, 4.5)
        ax.grid(axis="y", alpha=0.18)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        tests.append({
            "任务": task, "真实诊断": diagnosis, "变量": variable,
            "四组总体检验": method, "p": p,
        })

    for ax in axes[len(variables):]:
        ax.set_visible(False)

    fig.suptitle(f"{task.replace('_', ' ')}  真实 {diagnosis} 的四组临床特征", y=1.01)
    fig.tight_layout()
    save_figure(fig, folder / f"02_四组临床特征_真实{diagnosis}.png")
    return summaries, tests


# ==================== 3. 认知分数与模型概率 ====================
def correlation_rows(part, task, diagnosis, cognition):
    rows = []
    for variable in cognition:
        for model in MODELS:
            pairs = part[[variable, f"{model}_阳性概率"]].dropna()
            n = len(pairs)
            rho, p = np.nan, np.nan

            # 两列均需有变化。样本太少时保留有效人数。
            if n >= 5 and (pairs.nunique() > 1).all():
                result = spearmanr(pairs.iloc[:, 0], pairs.iloc[:, 1])
                rho, p = float(result.statistic), float(result.pvalue)

            rows.append({
                "任务": task, "真实诊断": diagnosis, "认知指标": variable,
                "模型": model, "有效人数": n, "rho": rho, "p": p,
            })
    return rows


def add_bh_fdr(table, p_col="p", q_col="q_BH"):
    table = table.copy()
    table[q_col] = np.nan
    ordered = table[p_col].dropna().sort_values()
    m = len(ordered)
    if m:
        adjusted = ordered.to_numpy() * m / np.arange(1, m + 1)
        adjusted = np.minimum.accumulate(adjusted[::-1])[::-1].clip(0, 1)
        table.loc[ordered.index, q_col] = adjusted
    return table


def plot_correlations(table, task, diagnosis, cognition, folder):
    values = (
        table.pivot(index="认知指标", columns="模型", values="rho")
        .reindex(index=cognition, columns=list(MODELS))
    )
    details = table.set_index(["认知指标", "模型"])

    fig, ax = plt.subplots(figsize=(5.7, max(3.2, 0.65 * len(cognition) + 1.6)))
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#EEEEEE")
    image = ax.imshow(
        np.ma.masked_invalid(values.to_numpy(dtype=float)),
        cmap=cmap, vmin=-1, vmax=1, aspect="auto",
    )
    ax.set_xticks(range(len(MODELS)), list(MODELS.values()))
    ax.set_yticks(range(len(cognition)), cognition)

    for i, variable in enumerate(cognition):
        for j, model in enumerate(MODELS):
            row = details.loc[(variable, model)]
            n = int(row["有效人数"])
            rho = row["rho"]
            if pd.isna(rho):
                label = f"未计算\nn={n}"
            else:
                star = "*" if row["q_BH"] < 0.05 else ""
                label = f"{rho:.2f}{star}\nn={n}"
            color = "white" if pd.notna(rho) and abs(rho) >= 0.63 else "#222222"
            ax.text(j, i, label, ha="center", va="center", color=color, fontsize=9)

    fig.colorbar(image, ax=ax, label="Spearman ρ")
    ax.set_title(f"{task.replace('_', ' ')}  真实 {diagnosis}")
    ax.set_xlabel("与模型阳性概率的相关性  ·  * q < 0.05")
    fig.tight_layout()
    save_figure(fig, folder / f"03_认知概率相关_真实{diagnosis}.png")


# ==================== 运行三个任务 ====================
def main():
    clinical, variables = load_clinical()
    cognition = [variable for variable in COGNITION if variable in variables]

    error_results, summaries, tests, correlations = [], [], [], []
    completed_tasks = []

    for task, positive, negative in TASKS:
        path = PRED_ROOT / task / "全部配对预测.csv"
        if not path.is_file():
            print(f"跳过 {task}，找不到 {path}")
            continue

        folder = SAVE_ROOT / task
        table = load_task(task, positive, negative, clinical, variables)
        error_results.append(plot_errors(table, task, positive, negative, folder))
        completed_tasks.append((task, positive, negative))

        for diagnosis in (positive, negative):
            part = table.loc[table["diagnosis"].eq(diagnosis)]
            if part.empty:
                continue

            descriptions, group_tests = clinical_analysis(
                part, task, diagnosis, variables, folder,
            )
            summaries.extend(descriptions)
            tests.extend(group_tests)
            correlations.extend(correlation_rows(part, task, diagnosis, cognition))

    if not completed_tasks:
        raise FileNotFoundError(f"{PRED_ROOT} 下没有找到任何任务的完整配对预测表。")

    errors = add_bh_fdr(pd.DataFrame(error_results), p_col="McNemar精确p")
    save_table(errors, SAVE_ROOT / "01_三个任务配对误判汇总.csv")

    if summaries:
        save_table(pd.DataFrame(summaries), SAVE_ROOT / "02_四组临床特征描述统计.csv")
        group_tests = add_bh_fdr(pd.DataFrame(tests))
        save_table(group_tests, SAVE_ROOT / "02_四组临床特征检验.csv")

    if correlations:
        # 在所有已计算的认知相关检验上做一次 BH-FDR。
        corr = add_bh_fdr(pd.DataFrame(correlations))
        save_table(corr, SAVE_ROOT / "03_认知分数与模型概率_Spearman.csv")

        for task, positive, negative in completed_tasks:
            for diagnosis in (positive, negative):
                subset = corr.loc[corr["任务"].eq(task) & corr["真实诊断"].eq(diagnosis)]
                if not subset.empty:
                    plot_correlations(subset, task, diagnosis, cognition, SAVE_ROOT / task)

    print("\n配对误判汇总")
    print(errors.to_string(index=False))
    print(f"\n结果保存至 {SAVE_ROOT}")


main()