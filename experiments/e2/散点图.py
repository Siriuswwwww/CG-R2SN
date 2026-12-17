# -*- coding: utf-8 -*-
"""
读取已有SHAP结果，与MMSE做相关分析。
不重新训练，不修改原来的分类模型和SHAP图。

依赖：
pip install numpy pandas matplotlib scipy openpyxl

默认每任务分析SHAP排名第1的影像特征，共3张散点图。
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, rankdata


# ============================================================
# 1. 路径与设置
# ============================================================

# 与你原代码的OUTPUT_DIR一致
RESULT_ROOT = Path(
    r'example/project\result\10.13\result_9'
)

# 必须包含subject_id和MMSE
CLINICAL_FILE = Path(
    r'example/data\data_nii\特征汇总.xlsx'
)

ID_COLUMN = 'subject_id'
MMSE_COLUMN = 'MMSE'

# 1：每个任务分析排名第1的特征，共3张图
# 3：每个任务分析排名前三的特征，共9张图
TOP_N = 1

# Spearman相关的双侧置换检验次数
N_PERMUTATIONS = 9999

# 描述性拟合线95%置信带的Bootstrap次数
N_BOOTSTRAP = 1000

RANDOM_STATE = 2026
SHOW_FIGURES = True
SAVE_FIGURES = True

TASKS = [
    ('AD vs NC', 'AD', 'NC'),
    ('MCI vs NC', 'MCI', 'NC'),
    ('AD vs MCI', 'AD', 'MCI'),
]

# 使用你此前给出的六色方案
GROUP_COLORS = {
    'NC': '#440154',
    'MCI': '#2A788E',
    'AD': '#FDE725',
}

LINE_COLOR = '#414487'
BAND_COLOR = '#7AD151'
EDGE_COLOR = '#22A884'

plt.rcParams['font.sans-serif'] = [
    'SimHei', 'DejaVu Sans'
]
plt.rcParams['axes.unicode_minus'] = False


# ============================================================
# 2. 文件读取与患者编号检查
# ============================================================

def read_table(path):
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(
            f'找不到文件：{path}'
        )

    if path.suffix.lower() in ['.xlsx', '.xls']:
        return pd.read_excel(path)

    return pd.read_csv(
        path,
        encoding='utf-8-sig'
    )


def check_ids(df, col, source):
    """患者编号必须唯一，不能按行顺序直接拼接。"""

    if col not in df:
        raise ValueError(
            f'{source}缺少ID列：{col}'
        )

    if df[col].isna().any():
        raise ValueError(
            f'{source}存在缺失ID。'
        )

    df = df.copy()
    df[col] = (
        df[col]
        .astype(str)
        .str.strip()
    )

    if (
        df[col].eq('').any()
        or df[col].duplicated().any()
    ):
        raise ValueError(
            f'{source}存在空ID或重复ID。'
            '请核对多访视记录，不能自动取第一条。'
        )

    return df


def load_mmse():
    """读取MMSE，不对缺失的认知评分进行填补。"""

    clinical = check_ids(
        read_table(CLINICAL_FILE),
        ID_COLUMN,
        '临床表'
    )

    column = MMSE_COLUMN

    if column not in clinical:
        aliases = [
            'MMSE',
            'mmse',
            'MMSE总分',
            'MMSE评分',
        ]

        found = [
            c for c in aliases
            if c in clinical
        ]

        if len(found) != 1:
            raise ValueError(
                '临床表找不到唯一MMSE列。\n'
                f'当前列：{clinical.columns.tolist()}\n'
                '请设置CLINICAL_FILE和MMSE_COLUMN。'
            )

        column = found[0]

    clinical = (
        clinical[[ID_COLUMN, column]]
        .rename(
            columns={
                ID_COLUMN: 'subject_id',
                column: 'MMSE',
            }
        )
        .copy()
    )

    clinical['MMSE'] = pd.to_numeric(
        clinical['MMSE'],
        errors='coerce'
    )

    invalid = (
        ~np.isfinite(clinical['MMSE'])
        | ~clinical['MMSE'].between(0, 30)
    )

    print(
        f'临床表共{len(clinical)}人；'
        f'MMSE缺失或超出0–30范围'
        f'{int(invalid.sum())}人。'
    )

    clinical.loc[invalid, 'MMSE'] = np.nan

    return clinical


# ============================================================
# 3. Spearman相关、置换P值和FDR校正
# ============================================================

def spearman_test(x, y, seed):
    """
    计算Spearman rho。

    使用双侧Monte Carlo置换检验，
    适合当前解释样本较少、MMSE存在并列分数的情况。
    """

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if (
        len(x) < 3
        or np.unique(x).size < 2
        or np.unique(y).size < 2
    ):
        return (
            np.nan,
            np.nan,
            'too_few_samples_or_constant'
        )

    rho = float(
        spearmanr(x, y).statistic
    )

    # Spearman等价于秩的Pearson相关
    a = rankdata(x)
    b = rankdata(y)

    a = a - a.mean()
    b = b - b.mean()

    scale = (
        np.linalg.norm(a)
        * np.linalg.norm(b)
    )

    observed = abs(
        np.dot(a, b) / scale
    )

    rng = np.random.default_rng(seed)
    extreme = 0

    for _ in range(N_PERMUTATIONS):
        permuted = abs(
            np.dot(
                a,
                rng.permutation(b)
            ) / scale
        )

        extreme += (
            permuted >= observed - 1e-12
        )

    # +1校正，避免输出P=0
    p_value = (
        (extreme + 1)
        / (N_PERMUTATIONS + 1)
    )

    return (
        rho,
        p_value,
        'two_sided_permutation'
    )


def bh_fdr(values):
    """Benjamini-Hochberg FDR校正。"""

    p = np.asarray(
        values,
        dtype=float
    )

    q = np.full(
        p.shape,
        np.nan
    )

    valid = np.flatnonzero(
        np.isfinite(p)
    )

    if not len(valid):
        return q

    order = valid[
        np.argsort(
            p[valid],
            kind='stable'
        )
    ]

    adjusted = (
        p[order]
        * len(order)
        / np.arange(
            1,
            len(order) + 1
        )
    )

    q[order] = np.minimum(
        1,
        np.minimum.accumulate(
            adjusted[::-1]
        )[::-1]
    )

    return q


# ============================================================
# 4. 读取排名、SHAP值和原测试集诊断
# ============================================================

def prepare_task(
    task,
    positive,
    negative,
    clinical
):
    folder = (
        RESULT_ROOT
        / task.replace(' ', '_')
    )

    ranking = read_table(
        folder
        / 'shap'
        / 'shap_feature_importance.csv'
    )

    shap_df = check_ids(
        read_table(
            folder
            / 'shap'
            / 'shap_values_by_subject.csv'
        ),
        'subject_id',
        f'{task} SHAP表'
    )

    split = check_ids(
        read_table(
            folder
            / 'patient_split.csv'
        ),
        'subject_id',
        f'{task}患者划分表'
    )

    if (
        'feature' not in ranking
        or 'rank' not in ranking
    ):
        raise ValueError(
            f'{task}排名表需要包含'
            'feature和rank列。'
        )

    ranking = ranking.copy()

    ranking['rank'] = pd.to_numeric(
        ranking['rank'],
        errors='raise'
    )

    if (
        ranking['feature'].duplicated().any()
        or ranking['rank'].duplicated().any()
    ):
        raise ValueError(
            f'{task}排名表存在重复特征或排名。'
        )

    # 先依据已经得到的SHAP排名选特征。
    # 不根据MMSE相关方向、相关大小或P值选择特征。
    ranking = (
        ranking
        .sort_values(
            'rank',
            kind='stable'
        )
        .head(TOP_N)
    )

    if ranking.empty:
        raise ValueError(
            f'{task}没有可分析的排名特征。'
        )

    features = (
        ranking['feature']
        .astype(str)
        .tolist()
    )

    for feature in features:
        if feature.startswith(
            (
                'Covariate:',
                'Other imaging features',
            )
        ):
            raise ValueError(
                '仅分析单项影像特征，'
                '不选择协变量或Other合并组。'
            )

        if feature not in shap_df:
            raise ValueError(
                f'{task} SHAP表缺少特征：'
                f'{feature}'
            )

    if not {
        'subset',
        'diagnosis'
    }.issubset(split.columns):
        raise ValueError(
            f'{task}患者划分表需要'
            'subset和diagnosis列。'
        )

    # 按subject_id匹配原划分信息
    linked = shap_df[
        ['subject_id'] + features
    ].merge(
        split[
            [
                'subject_id',
                'subset',
                'diagnosis',
            ]
        ],
        on='subject_id',
        how='left',
        validate='one_to_one',
        indicator=True
    )

    if not linked['_merge'].eq('both').all():
        raise ValueError(
            f'{task}的SHAP患者未全部对应到'
            '原患者划分表，可能混用了不同运行结果。'
        )

    if not linked['subset'].eq('test').all():
        raise ValueError(
            f'{task}包含训练患者，'
            '不能当作当前独立测试解释样本。'
        )

    if not linked['diagnosis'].isin(
        [positive, negative]
    ).all():
        raise ValueError(
            f'{task}诊断标签不匹配。'
        )

    # 再按subject_id匹配MMSE
    linked = (
        linked
        .drop(columns=['_merge'])
        .merge(
            clinical,
            on='subject_id',
            how='left',
            validate='one_to_one'
        )
    )

    output = (
        folder
        / 'shap'
        / 'MMSE_correlation'
    )

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    jobs = []

    for rank, feature in zip(
        ranking['rank'],
        features
    ):
        data = linked[
            [
                'subject_id',
                'diagnosis',
                'MMSE',
                feature,
            ]
        ].rename(
            columns={
                feature: 'SHAP_value'
            }
        ).copy()

        data['SHAP_value'] = pd.to_numeric(
            data['SHAP_value'],
            errors='coerce'
        )

        # 保留SHAP正负号，不能取绝对值后再做此分析
        valid = (
            np.isfinite(data['MMSE'])
            & np.isfinite(data['SHAP_value'])
        )

        excluded = data.loc[
            ~valid
        ].copy()

        data = data.loc[
            valid
        ].copy()

        data.to_csv(
            output
            / f'rank_{int(rank):02d}_scatter_data.csv',
            index=False,
            encoding='utf-8-sig'
        )

        excluded.to_csv(
            output
            / f'rank_{int(rank):02d}_excluded.csv',
            index=False,
            encoding='utf-8-sig'
        )

        jobs.append(
            dict(
                task=task,
                positive=positive,
                negative=negative,
                rank=int(rank),
                feature=feature,
                data=data,
                output=output,
                n_shap_subjects=len(linked),
                n_excluded=len(excluded),
            )
        )

    return jobs


# ============================================================
# 5. 描述性拟合直线和95%置信带
# ============================================================

def linear_fit_band(data, seed):
    """
    散点上的直线用于描述趋势。

    它是原始MMSE和SHAP值的线性拟合，
    不等同于Spearman相关模型。
    置信带表示均值拟合的不确定性，不是预测区间。
    """

    x = data['MMSE'].to_numpy(
        dtype=float
    )
    y = data['SHAP_value'].to_numpy(
        dtype=float
    )

    if (
        len(x) < 3
        or np.unique(x).size < 2
    ):
        return None

    grid = np.linspace(
        x.min(),
        x.max(),
        150
    )

    fit = np.polyval(
        np.polyfit(x, y, 1),
        grid
    )

    rng = np.random.default_rng(seed)
    predictions = []

    for _ in range(N_BOOTSTRAP):
        ids = rng.integers(
            0,
            len(x),
            len(x)
        )

        if np.unique(x[ids]).size >= 2:
            predictions.append(
                np.polyval(
                    np.polyfit(
                        x[ids],
                        y[ids],
                        1
                    ),
                    grid
                )
            )

    if len(predictions) < 20:
        return (
            grid,
            fit,
            None,
            None
        )

    lo, hi = np.quantile(
        predictions,
        [.025, .975],
        axis=0
    )

    return grid, fit, lo, hi


def fmt_p(p):
    if not np.isfinite(p):
        return 'NA'

    if p < .001:
        return f'{p:.2e}'

    return f'{p:.4f}'


# ============================================================
# 6. 绘制散点图
# ============================================================

def plot_scatter(job, row, seed):
    data = job['data']

    fig, ax = plt.subplots(
        figsize=(9.5, 7.5)
    )

    for diagnosis in [
        'NC',
        'MCI',
        'AD',
    ]:
        group = data[
            data['diagnosis'].eq(diagnosis)
        ]

        if len(group):
            ax.scatter(
                group['MMSE'],
                group['SHAP_value'],
                s=52,
                alpha=.78,
                color=GROUP_COLORS[diagnosis],
                edgecolors=EDGE_COLOR,
                linewidths=.25,
                label=(
                    f'{diagnosis} '
                    f'(n={len(group)})'
                ),
                zorder=3
            )

    band = linear_fit_band(
        data,
        seed
    )

    if band is not None:
        x, fit, lo, hi = band

        if lo is not None:
            ax.fill_between(
                x,
                lo,
                hi,
                color=BAND_COLOR,
                alpha=.20,
                linewidth=0,
                zorder=1
            )

        ax.plot(
            x,
            fit,
            color=LINE_COLOR,
            linewidth=2.3,
            zorder=2
        )

    if not len(data):
        ax.text(
            .5,
            .5,
            'No valid MMSE–SHAP pairs',
            transform=ax.transAxes,
            ha='center'
        )

    ax.axhline(
        0,
        color='#909291',
        linewidth=.8,
        linestyle='--',
        alpha=.65
    )

    text = (
        f'n = {row["n"]}\n'
        f'Spearman ρ = {row["rho"]:.3f}\n'
        f'P = {fmt_p(row["p"])}\n'
        f'FDR q = {fmt_p(row["q"])}'
    )

    if not np.isfinite(row['rho']):
        text = (
            f'n = {row["n"]}\n'
            'Correlation unavailable'
        )

    ax.text(
        .03,
        .97,
        text,
        transform=ax.transAxes,
        ha='left',
        va='top',
        fontsize=13,
        bbox=dict(
            facecolor='white',
            edgecolor='none',
            alpha=.85
        ),
        zorder=5
    )

    ax.set_xlabel(
        'MMSE',
        fontsize=16
    )

    ax.set_ylabel(
        'SHAP value (positive-class log odds)',
        fontsize=16
    )

    ax.set_title(
        f'{job["task"]}: SHAP rank {job["rank"]}\n'
        f'{job["feature"]}',
        fontsize=14,
        weight='bold'
    )

    ax.tick_params(
        axis='both',
        labelsize=13
    )

    if len(data):
        ax.legend(
            loc='upper center',
            bbox_to_anchor=(.5, -.16),
            ncol=2,
            fontsize=12,
            frameon=False
        )

    ax.grid(alpha=.12)

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    fig.tight_layout()

    if SAVE_FIGURES:
        for suffix in ['png', 'pdf']:
            fig.savefig(
                job['output']
                / (
                    f'rank_{job["rank"]:02d}'
                    f'_SHAP_MMSE.{suffix}'
                ),
                dpi=300,
                bbox_inches='tight'
            )

    if SHOW_FIGURES:
        plt.show()

    plt.close(fig)


# ============================================================
# 7. 执行三个任务并输出结果
# ============================================================

def main():
    if (
        TOP_N < 1
        or N_PERMUTATIONS < 1
        or N_BOOTSTRAP < 20
    ):
        raise ValueError(
            'TOP_N必须>=1；'
            'N_PERMUTATIONS必须>=1；'
            'N_BOOTSTRAP必须>=20。'
        )

    clinical = load_mmse()

    jobs = []

    for task, positive, negative in TASKS:
        jobs.extend(
            prepare_task(
                task,
                positive,
                negative,
                clinical
            )
        )

    overall = []
    within = []

    for i, job in enumerate(jobs):
        data = job['data']

        rho, p, status = spearman_test(
            data['MMSE'],
            data['SHAP_value'],
            RANDOM_STATE + i
        )

        overall.append(
            dict(
                task=job['task'],
                rank=job['rank'],
                feature=job['feature'],
                n=len(data),
                n_shap_subjects=job['n_shap_subjects'],
                n_excluded=job['n_excluded'],
                rho=rho,
                p=p,
                status=status,
            )
        )

        # 诊断组内分析：检查总体关系是否主要来自组间差异
        for diagnosis in [
            job['negative'],
            job['positive'],
        ]:
            group = data[
                data['diagnosis'].eq(diagnosis)
            ]

            group_seed = (
                RANDOM_STATE
                + 1000
                + i * 10
                + ['NC', 'MCI', 'AD'].index(diagnosis)
            )

            rho, p, status = spearman_test(
                group['MMSE'],
                group['SHAP_value'],
                group_seed
            )

            within.append(
                dict(
                    task=job['task'],
                    rank=job['rank'],
                    feature=job['feature'],
                    diagnosis=diagnosis,
                    n=len(group),
                    rho=rho,
                    p=p,
                    status=status,
                )
            )

    overall = pd.DataFrame(overall)
    within = pd.DataFrame(within)

    # 总体分析为一个检验族：
    # 默认三任务×Top1，共3个P值
    overall['q'] = bh_fdr(
        overall['p']
    )

    # 组内探索性分析作为另一个检验族校正
    within['q'] = bh_fdr(
        within['p']
    )

    output = (
        RESULT_ROOT
        / 'SHAP_MMSE_summary'
    )

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    overall.to_csv(
        output
        / 'pooled_correlations.csv',
        index=False,
        encoding='utf-8-sig'
    )

    within.to_csv(
        output
        / 'within_diagnosis_correlations.csv',
        index=False,
        encoding='utf-8-sig'
    )

    print(
        '\n===== 三任务：'
        '排名靠前特征的有符号SHAP与MMSE ====='
    )

    print(
        overall.to_string(index=False)
    )

    print(
        '\n===== 同一诊断组内相关'
        '（探索性） ====='
    )

    print(
        within.to_string(index=False)
    )

    for i, job in enumerate(jobs):
        plot_scatter(
            job,
            overall.iloc[i].to_dict(),
            RANDOM_STATE + 2000 + i
        )

    print(
        '\n分析完成。'
        '默认每任务1张散点图，共3张；'
        '原有图像不覆盖。'
    )

    print(
        '总体相关可能包含诊断组间差异；'
        '组内样本少或MMSE范围窄时，'
        '相关系数可能不稳定。'
    )

    print(
        '这是探索性临床一致性分析，'
        '不代表因果关系或未来认知下降预测。'
    )

    print(
        '结果汇总目录：',
        output
    )


if __name__ == '__main__':
    main()