# -*- coding: utf-8 -*-
"""绘制原始队列或MCAD的三任务模型评分–MMSE相关图。

直接运行本程序，默认输出一张300 dpi PNG至result/e10/00_医院。
依赖：numpy、pandas、scipy、matplotlib；MCAD另需openpyxl。
推荐环境：example/user/.conda/envs/nii_read/python.exe。

横轴为MMSE，纵轴为最终Stacking评分log-odds，并非SVM超平面距离。
两类散点叠加，仅绘制全体受试者的描述性线性拟合及其bootstrap置信带。
标注统计量为Spearman rho；两侧置换检验后，在本队列三个任务间作BH-FDR。
不绘制组内拟合，不重新训练模型，不改写输入数据或额外导出分析表。
"""

from pathlib import Path
import argparse

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


COHORT = "Internal"
INPUT_ROOT = Path(r"example/project\result\e5")
OUTPUT_DIR = Path(r"example/project\result\e10\00_医院")
MCAD_CLINICAL = Path(r"example/data\data_nii\MCAD_info_809_fmriprep_withTIV.xlsx")
TASKS = [
    ("MCI_vs_NC", "MCI vs NC", "NC", "MCI"),
    ("AD_vs_MCI", "MCI vs AD", "MCI", "AD"),
    ("AD_vs_NC", "AD vs NC", "NC", "AD"),
]
# 从用户最后提供的色卡中取样；每个诊断在三幅图中保持相同颜色。
COLORS = {"NC": "#88C5E5", "MCI": "#FACAC7", "AD": "#DC6B6C"}
MARKERS = {"NC": "o", "MCI": "^", "AD": "D"}
# 与已确认的两队列预览采用相同纵轴范围；新数据超界时自动扩展。
Y_LIMITS = (-5.4, 5.65)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=INPUT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--mcad-clinical", type=Path, default=MCAD_CLINICAL)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--permutations", type=int, default=9999)
    parser.add_argument("--bootstraps", type=int, default=1000)
    args = parser.parse_args()
    for name in ("dpi", "permutations", "bootstraps"):
        if getattr(args, name) <= 0:
            parser.error(f"{name}必须为正整数")
    return args


def read_mcad_clinical(path):
    """沿用外部验证程序的ID清理和Group编码，一一匹配MMSE。"""
    raw = pd.read_excel(path, sheet_name="Sheet1", dtype=str, keep_default_na=False)
    raw.columns = raw.columns.astype(str).str.strip()
    require({"sub", "Group", "MMSE"}.issubset(raw.columns), "MCAD量表缺少必要列")
    ids = raw["sub"].str.strip().str.replace(r"(?i)\.csv$", "", regex=True).str.casefold()
    require(ids.ne("").all() and not ids.duplicated().any(), "MCAD量表ID为空或重复")
    diagnosis = pd.to_numeric(raw["Group"], errors="coerce").map(
        {1: "NC", 2: "MCI", 3: "AD"}
    )
    require(diagnosis.notna().all(), "MCAD的Group须为1=NC、2=MCI、3=AD")
    return pd.DataFrame({
        "_match_id": ids,
        "clinical_diagnosis": diagnosis,
        "MMSE": pd.to_numeric(raw["MMSE"].str.strip(), errors="coerce"),
    })


def load_data(args):
    external = COHORT == "MCAD"
    cohort_root = args.input_root / ("MCAD_external_result_4" if external else "result_4")
    clinical = read_mcad_clinical(args.mcad_clinical) if external else None
    frames = []
    for task, title, negative, positive in TASKS:
        folder = cohort_root / task
        name = "external_predictions.csv" if external else "test_predictions.csv"
        pred = pd.read_csv(folder / name)
        require(not pred["subject_id"].duplicated().any(), f"重复预测ID：{folder}")
        if external:
            pred["_match_id"] = pred["subject_id"].astype(str).str.strip().str.casefold()
            require(not pred["_match_id"].duplicated().any(), f"重复匹配ID：{folder}")
            merged = pred.merge(clinical, on="_match_id", how="left",
                                validate="one_to_one", indicator=True)
            require(merged["_merge"].eq("both").all(), f"MCAD量表ID匹配失败：{folder}")
            require(merged["diagnosis"].eq(merged["clinical_diagnosis"]).all(),
                    f"MCAD诊断与量表不一致：{folder}")
            valid = (np.isfinite(merged["MMSE"]) & merged["MMSE"].between(0, 30)
                     & np.isfinite(merged["stacking_score_log_odds"]))
            data = merged.loc[valid].copy().rename(columns={
                "stacking_score_log_odds": "score", "stacking_probability": "probability",
            })
        else:
            data = pd.read_csv(folder / "score_MMSE" / "whole_model_score_MMSE_data.csv")
            require(not data["subject_id"].duplicated().any(), f"重复MMSE数据ID：{folder}")
            original = pred.set_index("subject_id").loc[data["subject_id"]]
            require(np.allclose(data["score"], original["stacking_score_log_odds"],
                                rtol=1e-12, atol=1e-12), f"模型评分不匹配：{folder}")
            require(np.allclose(data["probability"], original["stacking_probability"],
                                rtol=1e-12, atol=1e-12), f"模型概率不匹配：{folder}")
        require(set(data["diagnosis"]) == {negative, positive}, f"任务诊断不正确：{folder}")
        require(np.isfinite(data[["score", "MMSE"]].to_numpy()).all(),
                f"评分或MMSE含非有限值：{folder}")
        require(data["MMSE"].between(0, 30).all(), f"MMSE超出0–30：{folder}")
        probability = data["probability"].to_numpy(dtype=float)
        require(((probability > 0) & (probability < 1)).all(), f"概率超界：{folder}")
        require(np.allclose(data["score"], np.log(probability / (1 - probability)),
                            rtol=1e-10, atol=1e-10), f"评分不是log-odds：{folder}")
        frames.append(data)
        print(f"{COHORT} | {title} | predictions={len(pred)} | "
              f"valid MMSE={len(data)} | excluded={len(pred) - len(data)}")
    return frames


def permutation_spearman(x, y, permutations):
    """双侧检验；加1校正避免有限置换产生P=0；与原分析使用相同种子。"""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    require(len(x) >= 3 and np.unique(x).size > 1 and np.unique(y).size > 1,
            "数据不足或变量恒定，无法计算相关")
    a, b = rankdata(x), rankdata(y)
    a -= a.mean()
    b -= b.mean()
    scale = np.linalg.norm(a) * np.linalg.norm(b)
    rho = float(np.dot(a, b) / scale)
    require(np.isclose(rho, spearmanr(x, y).statistic, atol=1e-12), "相关系数复核失败")
    rng = np.random.default_rng(8042)
    extreme = 0
    for _ in range(permutations):
        value = np.dot(a, rng.permutation(b)) / scale
        extreme += abs(value) >= abs(rho) - 1e-12
    return rho, (extreme + 1) / (permutations + 1)


def bh_fdr(pvalues):
    """仅在当前队列的三项合并相关检验之间校正，不混合两队列。"""
    pvalues = np.asarray(pvalues, dtype=float)
    order = np.argsort(pvalues)
    adjusted = pvalues[order] * len(order) / np.arange(1, len(order) + 1)
    result = np.empty(len(order))
    result[order] = np.minimum(1, np.minimum.accumulate(adjusted[::-1])[::-1])
    return result


def calculate_statistics(frames, args):
    rows = []
    for (task, _, _, _), data in zip(TASKS, frames):
        rho, p = permutation_spearman(data["score"], data["MMSE"], args.permutations)
        rows.append({"task": task.replace("_", " "), "n": len(data), "rho": rho, "p": p})
    stats = pd.DataFrame(rows)
    stats["q_BH_FDR"] = bh_fdr(stats["p"])
    if COHORT == "Internal" and args.permutations == 9999:
        saved_path = args.input_root / "result_4" / "score_MMSE_pooled_summary.csv"
        saved = pd.read_csv(saved_path).set_index("task").loc[stats["task"]]
        require(np.array_equal(saved["n"].to_numpy(), stats["n"].to_numpy()),
                "原始汇总表的样本量不匹配")
        for column in ("rho", "p", "q_BH_FDR"):
            require(np.allclose(saved[column], stats[column], rtol=0, atol=1e-12),
                    f"重新计算与原始汇总表不一致：{column}")
    return stats


def format_q(value):
    if value < 0.001:
        return "q < 0.001"
    return "q = " + np.format_float_positional(float(value), precision=5, trim="-")


def draw_figure(frames, stats, bootstraps):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11,
        "text.color": "black", "axes.labelcolor": "black", "axes.titlecolor": "black",
        "xtick.color": "black", "ytick.color": "black", "axes.edgecolor": "black",
        "axes.linewidth": 0.9, "figure.facecolor": "white", "savefig.facecolor": "white",
    })
    all_scores = np.concatenate([data["score"].to_numpy() for data in frames])
    ylow = min(Y_LIMITS[0], float(np.floor(all_scores.min()) - 0.4))
    yhigh = max(Y_LIMITS[1], float(np.ceil(all_scores.max()) + 0.65))
    fig, axes = plt.subplots(1, 3, figsize=(18.6, 5.7))
    fig.subplots_adjust(left=0.05, right=0.992, bottom=0.19, top=0.87, wspace=0.24)
    for k, ((task, title, negative, positive), data, ax) in enumerate(zip(TASKS, frames, axes)):
        row = stats.iloc[k]
        x, y = data["MMSE"].to_numpy(float), data["score"].to_numpy(float)
        grid = np.linspace(x.min(), x.max(), 160)
        rng = np.random.default_rng(9042 + k)
        lines = []
        for _ in range(bootstraps):
            indices = rng.integers(0, len(x), len(x))
            if np.unique(x[indices]).size > 1:
                lines.append(np.polyval(np.polyfit(x[indices], y[indices], 1), grid))
        require(len(lines) > 0, f"Bootstrap拟合失败：{task}")
        lower, upper = np.quantile(lines, [0.025, 0.975], axis=0)
        ax.fill_between(grid, lower, upper, color="#BDC4D1", alpha=0.33, lw=0, zorder=1)
        ax.plot(grid, np.polyval(np.polyfit(x, y, 1), grid), color="black", lw=2, zorder=4)
        handles = []
        for diagnosis in (negative, positive):
            group = data.loc[data["diagnosis"].eq(diagnosis)]
            ax.scatter(group["MMSE"], group["score"], s=32, marker=MARKERS[diagnosis],
                       facecolor=COLORS[diagnosis], edgecolor="#727272", linewidth=0.45,
                       alpha=0.95, zorder=3)
            handles.append(Line2D([0], [0], color=COLORS[diagnosis],
                                  marker=MARKERS[diagnosis], markersize=5.5,
                                  markeredgecolor="#727272", markeredgewidth=0.45,
                                  lw=0, ls="None", label=f"{diagnosis} (n = {len(group)})"))
        ax.text(0.035, 0.975, f"ρ = {row['rho']:.3f},  {format_q(row['q_BH_FDR'])}",
                transform=ax.transAxes, ha="left", va="top", fontsize=10.8, color="black")
        ax.set_title(title, fontsize=18, weight="bold", pad=18, color="black")
        ax.set_xlabel("MMSE", fontsize=13, labelpad=9, color="black")
        ax.set_ylabel("Model score (log-odds)", fontsize=12, labelpad=8, color="black")
        xmin, xmax = max(0, float(x.min()) - 1), min(31, float(x.max()) + 1)
        ax.set_xlim(xmin, xmax)
        ax.set_xticks(np.arange(np.ceil(xmin / 5) * 5, 31, 5))
        ax.set_ylim(ylow, yhigh)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, color="#E9EDF3", lw=0.6, zorder=0)
        ax.tick_params(labelsize=11, colors="black")
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.16),
                  ncol=2, frameon=False, fontsize=9.5, handlelength=2.2, columnspacing=1)
    return fig


def main():
    args = parse_args()
    frames = load_data(args)
    stats = calculate_statistics(frames, args)
    fig = draw_figure(frames, stats, args.bootstraps)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    name = ("08_MCAD_score_MMSE相关图.png" if COHORT == "MCAD"
            else "07_原始队列_score_MMSE相关图.png")
    destination = args.output_dir / name
    fig.savefig(destination, dpi=args.dpi, bbox_inches="tight", pad_inches=0.18,
                facecolor="white")
    plt.close(fig)
    print(stats.to_string(index=False, float_format=lambda value: f"{value:.12g}"))
    print(f"Saved: {destination}")
    print("Black line: pooled descriptive linear fit; shaded band: 95% bootstrap interval.")
    print("Statistics: Spearman rho and two-sided permutation P, with BH-FDR q across 3 tasks.")


if __name__ == "__main__":
    main()
