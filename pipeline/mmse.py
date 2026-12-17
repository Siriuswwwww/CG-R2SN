"""CG 最终 log-odds 与 MMSE 的合并 Spearman 相关，每个队列分别进行 BH 校正。"""
from config import TASKS, PRED, TABLES, FIG, BASE, CLINICAL, DPI, COHORTS, save
from types import SimpleNamespace
from e5_classifier import clinical_load
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


COLORS = {"NC": "#88C5E5", "MCI": "#FACAC7", "AD": "#DC6B6C"}
MARKERS = {"NC": "o", "MCI": "^", "AD": "D"}
# 与已确认的两队列预览采用相同纵轴范围；新数据超界时自动扩展。
Y_LIMITS = (-5.4, 5.65)


def require(condition, message):
    if not condition:
        raise ValueError(message)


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
        "_match_id": ids, "center":raw["center"].str.strip().replace("",np.nan),
        "clinical_diagnosis": diagnosis,
        "MMSE": pd.to_numeric(raw["MMSE"].str.strip(), errors="coerce"),
    })



def load_data(cohort):
    if cohort=='MCAD':
        clinical=read_mcad_clinical(CLINICAL)
    else:
        d=clinical_load()
        clinical=pd.DataFrame(dict(_match_id=d.subject_id.str.casefold(),clinical_diagnosis=d.diagnosis,MMSE=d.MMSE))
    frames=[]
    for key,_,neg,pos in TASKS:
        df=pd.read_csv(PRED/cohort/key/'paired.csv',dtype={'subject_id':str},float_precision='round_trip')
        df['_match_id']=df.subject_id.str.strip().str.casefold()
        m=df.merge(clinical,on='_match_id',how='left',validate='one_to_one')
        require(m.diagnosis.eq(m.clinical_diagnosis).all(),'量表与预测诊断不一致')
        m=m.rename(columns={'CG_score':'score','CG_probability':'probability'})
        m=m.loc[m.MMSE.between(0,30)].copy()
        np.testing.assert_allclose(m.score,np.log(m.probability/(1-m.probability)),atol=1e-9)
        frames.append(m)
        save(m[['subject_id','diagnosis','MMSE','score','probability']],PRED/cohort/key/'MMSE.csv')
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


def calculate_statistics(frames, args, cohort):
    rows = []
    for (task, _, _, _), data in zip(TASKS, frames):
        rho, p = permutation_spearman(data["score"], data["MMSE"], args.permutations)
        rows.append({"task": task.replace("_", " "), "n": len(data), "rho": rho, "p": p})
    stats = pd.DataFrame(rows)
    stats["q_BH_FDR"] = bh_fdr(stats["p"])
    if cohort == "Internal" and args.permutations == 9999:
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



def run():
    args=SimpleNamespace(input_root=BASE,permutations=9999,bootstraps=1000)
    FIG.mkdir(exist_ok=True,parents=True)
    tables=[]
    for cohort in COHORTS:
        frames=load_data(cohort)
        import mmse_secondary
        mmse_secondary.run(frames,cohort)
        stats=calculate_statistics(frames,args,cohort)
        fig=draw_figure(frames,stats,args.bootstraps)
        fig.savefig(FIG/f'{cohort}_score_MMSE.png',dpi=DPI,bbox_inches='tight',pad_inches=.18,facecolor='white')
        plt.close(fig)
        tables.append(stats.assign(cohort=cohort))
    save(pd.concat(tables,ignore_index=True),TABLES/'score_MMSE.csv')

if __name__=='__main__':
    run()
