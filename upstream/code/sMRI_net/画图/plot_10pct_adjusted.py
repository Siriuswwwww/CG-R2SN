"""10%网络指标的协变量调整、稳健组间检验和小提琴图。

运行：python plot_10pct_adjusted.py
仅保存不弹窗：python plot_10pct_adjusted.py --no-show
依赖：numpy pandas scipy statsmodels matplotlib
"""
from pathlib import Path
import argparse
import hashlib
import json
import sys

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
import matplotlib
if '--no-show' in sys.argv:
    matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, ScalarFormatter


INPUT_DIR = Path(r'example/project\result\e10\new_sub\group_ttests')
OUTPUT_DIR = INPUT_DIR / '调整'
SMALL_WORLD_FILE = INPUT_DIR.parent / '06_small_world' / 'small_world_metrics.csv'
COLOR_NC = '#6DACC4'
COLOR_OTHER = '#E07D84'
POINT_SIZE = 2
POINT_ALPHA = 0.55
POINT_JITTER = 0.055
METRICS = [
    ('mean_clustering', r'$C_p$', 'primary'),
    ('transitivity', r'$T$', 'primary'),
    ('global_efficiency', r'$E_{glob}$', 'primary'),
    ('characteristic_path_length', r'$L_p$', 'supplementary'),
    ('sigma', r'$\sigma$', 'supplementary'),
    ('gamma', r'$\gamma$', 'supplementary'),
    ('lambda_ratio', r'$\lambda$', 'supplementary'),
]
FORMULA_RHS = 'C(group_label) + Age_z + C(Gender) + C(center) + TIV_z'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stars(q):
    return '***' if q < .001 else '**' if q < .01 else '*' if q < .05 else 'ns'


def save_csv(frame, path):
    frame.to_csv(path, index=False, encoding='utf-8-sig')


def load_data(input_dir, small_world):
    data_path = input_dir / '匹配后分析数据.csv'
    for path in (data_path, small_world):
        if not path.is_file():
            raise FileNotFoundError(f'找不到输入文件：{path}')
    hashes = {str(p): sha(p) for p in (data_path, small_world)}
    d = pd.read_csv(data_path, dtype={'subject': str, 'sub': str})
    sw = pd.read_csv(small_world, dtype={'subject': str, 'sub': str})
    required = {'subject', 'sub', 'density', 'group_label', 'Age', 'Gender', 'center', 'TIV'}
    required.update(key for key, _, _ in METRICS if key not in {'gamma', 'lambda_ratio'})
    if required - set(d.columns):
        raise ValueError(f'分析表缺少列：{sorted(required - set(d.columns))}')
    if {'subject', 'sub', 'density', 'gamma', 'lambda_ratio'} - set(sw.columns):
        raise ValueError('小世界结果表缺少subject/sub/density/gamma/lambda_ratio。')
    if not np.allclose(d.density, .1) or not np.allclose(sw.density, .1):
        raise ValueError('本脚本只分析10%密度，请核对输入。')
    if not d.subject.is_unique or not d['sub'].is_unique or d['sub'].isna().any():
        raise ValueError('分析表存在重复或缺失身份，需先核对独立样本。')
    if not sw.subject.is_unique:
        raise ValueError('小世界结果中存在重复subject。')
    d = d.drop(columns=['gamma', 'lambda_ratio'], errors='ignore')
    d = d.merge(sw[['subject', 'sub', 'gamma', 'lambda_ratio']],
                on=['subject', 'sub'], how='left', validate='one_to_one', indicator='sw_match')
    if not d.sw_match.eq('both').all():
        raise ValueError('部分样本没有匹配到小世界结果。')
    d = d.drop(columns='sw_match')
    for column in ['Age', 'Gender', 'center', 'TIV'] + [m[0] for m in METRICS]:
        d[column] = pd.to_numeric(d[column], errors='coerce')
    d['group_label'] = d.group_label.astype('string').str.strip().str.upper()
    if not d.group_label.isin(['NC', 'MCI', 'AD']).all():
        raise ValueError('诊断分组存在缺失或未知类别。')
    cov_columns = ['Age', 'Gender', 'center', 'TIV']
    cov_valid = np.isfinite(d[cov_columns].to_numpy(float)).all(axis=1)
    exclusions = []
    for _, r in d.loc[~cov_valid].iterrows():
        exclusions.append(dict(subject=r.subject, sub=r['sub'], group_label=r.group_label,
                               metric='all', reason='missing or nonfinite covariate'))
    d = d.loc[cov_valid].copy()
    for column in ['Gender', 'center']:
        if not np.equal(d[column], np.floor(d[column])).all():
            raise ValueError(f'{column}应为整数类别编码。')
        d[column] = d[column].astype(int).astype(str)
    d['group_label'] = pd.Categorical(d.group_label, categories=['NC', 'MCI', 'AD'])
    scaling = {}
    for column in ['Age', 'TIV']:
        mean, sd = float(d[column].mean()), float(d[column].std(ddof=1))
        if not np.isfinite(sd) or sd <= 0:
            raise ValueError(f'{column}无法标准化。')
        scaling[column] = dict(mean=mean, sd=sd)
        d[column + '_z'] = (d[column] - mean) / sd
    return d, hashes, exclusions, scaling


def fit_models(data, exclusions):
    results, parameters, diagnostics, summaries = [], [], [], []
    adjusted, long_frames = {}, []
    for key, _, family in METRICS:
        valid = np.isfinite(data[key].to_numpy(float))
        for _, r in data.loc[~valid].iterrows():
            exclusions.append(dict(subject=r.subject, sub=r['sub'], group_label=str(r.group_label),
                                   metric=key, reason='nonfinite metric; no imputation'))
        x = data.loc[valid].copy()
        counts = x.group_label.value_counts()
        if any(counts.get(g, 0) < 3 for g in ['NC', 'MCI', 'AD']):
            raise ValueError(f'{key}某组有效样本不足3。')
        fit = smf.ols(f'{key} ~ {FORMULA_RHS}', data=x).fit(cov_type='HC3', use_t=True)
        design, names = fit.model.exog, fit.model.exog_names
        rank = int(np.linalg.matrix_rank(design))
        if rank != design.shape[1]:
            raise ValueError(f'{key}设计矩阵不满秩，请核对协变量。')
        if not np.isfinite(fit.cov_params()).all().all():
            raise ValueError(f'{key}稳健协方差无法计算。')
        x['raw_value'] = x[key]
        x['adjusted_value'] = np.nan
        refs = {}
        # 用本指标全部有效被试的共同协变量分布进行边际标准化。
        # 个体调整值 = 模型残差 + 该诊断组的标准化预测均值。
        for group in ['NC', 'MCI', 'AD']:
            reference = design.mean(axis=0).copy()
            for g in ['MCI', 'AD']:
                reference[names.index(f'C(group_label)[T.{g}]')] = float(group == g)
            refs[group] = reference
            mean = float(reference @ fit.params.to_numpy())
            mask = x.group_label == group
            x.loc[mask, 'adjusted_value'] = fit.resid.loc[mask] + mean
            if not np.isclose(x.loc[mask, 'adjusted_value'].mean(), mean, atol=1e-10):
                raise RuntimeError('调整值与边际均值校验不一致。')
            mean_test = fit.t_test(reference)
            ci = np.asarray(mean_test.conf_int())[0]
            values = x.loc[mask, 'adjusted_value']
            summaries.append(dict(metric=key, group=group, n=int(mask.sum()),
                raw_mean=float(x.loc[mask, key].mean()), adjusted_mean=mean,
                adjusted_mean_ci95_low=float(ci[0]), adjusted_mean_ci95_high=float(ci[1]),
                adjusted_sd=float(values.std(ddof=1)), adjusted_median=float(values.median())))
        for group in ['AD', 'MCI']:
            contrast = refs[group] - refs['NC']
            test = fit.t_test(contrast)
            delta = float(test.effect.item())
            se = float(test.sd.item())
            p = float(test.pvalue.item())
            t = float(test.tvalue.item())
            if not np.isclose(p, 2 * stats.t.sf(abs(t), fit.df_resid), rtol=1e-9, atol=0):
                raise RuntimeError('稳健t检验p值校验失败。')
            if not np.isclose(delta, fit.params[f'C(group_label)[T.{group}]'], atol=1e-12):
                raise RuntimeError('边际对比与组别系数不一致。')
            ci = np.asarray(test.conf_int())[0]
            results.append(dict(density=.1, metric=key, family=family, comparison=group+'_vs_NC',
                n_group=int((x.group_label == group).sum()), n_NC=int((x.group_label == 'NC').sum()),
                adjusted_difference=delta, se_HC3=se, t=t, df_resid=float(fit.df_resid),
                ci95_low=float(ci[0]), ci95_high=float(ci[1]), p_raw=p))
        for term in names:
            ci = fit.conf_int().loc[term]
            parameters.append(dict(metric=key, term=term, coefficient=float(fit.params[term]),
                se_HC3=float(fit.bse[term]), p_raw=float(fit.pvalues[term]),
                ci95_low=float(ci.iloc[0]), ci95_high=float(ci.iloc[1])))
        diagnostics.append(dict(metric=key, n=len(x), n_missing_metric=int((~valid).sum()),
            n_parameters=design.shape[1], rank=rank, r_squared=float(fit.rsquared),
            max_leverage=float(fit.get_influence().hat_matrix_diag.max())))
        x['metric'] = key
        long_frames.append(x[['subject', 'sub', 'group_label', 'metric', 'raw_value',
                              'adjusted_value', 'Age', 'Gender', 'center', 'TIV']])
        adjusted[key] = x
        print(f'[模型] {key}：有效样本{len(x)}；缺失指标{int((~valid).sum())}')
    results = pd.DataFrame(results)
    for family, count in [('primary', 6), ('supplementary', 8)]:
        mask = results.family == family
        if mask.sum() != count:
            raise RuntimeError('FDR比较数量不符。')
        p = results.loc[mask, 'p_raw'].to_numpy()
        q = multipletests(p, method='fdr_bh')[1]
        order = np.argsort(p)
        manual = np.minimum.accumulate((p[order] * len(p) / np.arange(1, len(p)+1))[::-1])[::-1]
        if not np.allclose(q[order], np.minimum(manual, 1)):
            raise RuntimeError('BH-FDR校验失败。')
        results.loc[mask, 'q_fdr_bh'] = q
    results['significance'] = results.q_fdr_bh.map(stars)
    return results, adjusted, pd.concat(long_frames, ignore_index=True), parameters, diagnostics, summaries


def draw_panel(ax, x, key, symbol, group, mark, seed):
    arrays = [x.loc[x.group_label == g, 'adjusted_value'].to_numpy(float) for g in ['NC', group]]
    violin = ax.violinplot(arrays, positions=[0, 1], widths=.60, showextrema=False, points=180, bw_method='scott')
    for body, color in zip(violin['bodies'], [COLOR_NC, COLOR_OTHER]):
        body.set(facecolor=color, edgecolor='#333333', linewidth=.85, alpha=1, zorder=1)
    box = ax.boxplot(arrays, positions=[0, 1], widths=.18, patch_artist=True, showfliers=False,
        manage_ticks=False, zorder=3, boxprops=dict(facecolor='white', edgecolor='#333333', linewidth=.85),
        medianprops=dict(color='#111111', linewidth=1.15),
        whiskerprops=dict(color='#333333', linewidth=.8), capprops=dict(color='#333333', linewidth=.8))
    rng = np.random.default_rng(seed)
    for pos, a in zip([0, 1], arrays):
        ax.scatter(pos + rng.uniform(-POINT_JITTER, POINT_JITTER, len(a)), a,
            s=POINT_SIZE, color='#454545', alpha=POINT_ALPHA, edgecolors='none', zorder=5, rasterized=True)
    for median in box['medians']:
        median.set_zorder(6)
    lo, hi = x.adjusted_value.min(), x.adjusted_value.max()
    span = hi-lo if hi > lo else max(abs(hi)*.1, .01)
    y, h = hi+.09*span, .035*span
    ax.plot([0, 0, 1, 1], [y-h, y, y, y-h], color='#333333', lw=.8)
    ax.text(.5, y+.025*span, mark, ha='center', va='bottom', fontsize=11)
    ax.set(xlim=(-.58, 1.58), ylim=(lo-.08*span, hi+.31*span), ylabel=symbol)
    ax.set_xticks([0, 1], ['NC', group])
    ax.spines[['top', 'right']].set_visible(False)
    ax.tick_params(direction='out', length=3, width=.75, labelsize=9, pad=3)
    ax.yaxis.set_major_locator(MaxNLocator(4))
    formatter = ScalarFormatter(useOffset=False)
    formatter.set_scientific(False)
    ax.yaxis.set_major_formatter(formatter)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, default=INPUT_DIR)
    parser.add_argument('--output-dir', type=Path, default=None)
    parser.add_argument('--small-world', type=Path, default=None)
    parser.add_argument('--no-show', action='store_true')
    args = parser.parse_args()
    output = args.output_dir or args.input_dir / '调整'
    small_world = args.small_world or args.input_dir.parent / '06_small_world' / 'small_world_metrics.csv'
    data, hashes, exclusions, scaling = load_data(args.input_dir, small_world)
    tests, adjusted, long_data, parameters, diagnostics, summaries = fit_models(data, exclusions)
    output.mkdir(parents=True, exist_ok=True)
    save_csv(tests, output/'调整后组间检验_HC3_FDR.csv')
    save_csv(long_data, output/'绘图数据_原始值与调整值.csv')
    save_csv(pd.DataFrame(summaries), output/'调整后各组描述与边际均值.csv')
    save_csv(pd.DataFrame(parameters), output/'模型全部系数_HC3.csv')
    save_csv(pd.DataFrame(diagnostics), output/'模型检查.csv')
    save_csv(pd.DataFrame(exclusions, columns=['subject', 'sub', 'group_label', 'metric', 'reason']), output/'排除记录.csv')
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.linewidth': .8,
                         'axes.unicode_minus': False, 'svg.fonttype': 'none', 'pdf.fonttype': 42})
    for group in ['AD', 'MCI']:
        fig, axes = plt.subplots(2, 4, figsize=(11.5, 5.4))
        fig.subplots_adjust(left=.075, right=.985, bottom=.09, top=.98, wspace=.75, hspace=.43)
        for i, (key, symbol, _) in enumerate(METRICS):
            mark = tests.loc[(tests.metric == key) & (tests.comparison == group+'_vs_NC'), 'significance'].iloc[0]
            draw_panel(axes.flat[i], adjusted[key], key, symbol, group, mark, 2026+i)
        axes.flat[7].axis('off')
        for extension in ['png', 'svg', 'pdf']:
            path = output / f'10pct_NC_vs_{group}_调整后.{extension}'
            fig.savefig(path, dpi=400, bbox_inches='tight', pad_inches=.08, facecolor='white')
            print(f'[保存] {path}')
        if args.no_show:
            plt.close(fig)
    for path, old_hash in hashes.items():
        if sha(Path(path)) != old_hash:
            raise RuntimeError('输入文件在分析期间发生改变。')
    plan = dict(density=.1, model=f'metric ~ {FORMULA_RHS}',
        covariates=['age continuous linear', 'sex categorical', 'center categorical', 'TIV continuous linear'],
        group_reference='NC', standard_error='HC3', test='two-sided t; OLS residual degrees of freedom',
        primary_fdr='6 comparisons: Cp/T/Eglob x AD-NC/MCI-NC',
        supplementary_fdr='8 comparisons: Lp/sigma/gamma/lambda x AD-NC/MCI-NC',
        plot_values='OLS residual + diagnosis-group predicted mean standardized to pooled complete-case covariate distribution for each metric',
        covariate_scaling=scaling, valid_covariate_n=len(data),
        assumptions=['additive model; common linear age/TIV slopes; independent subjects',
                     'missing metrics excluded per metric; no imputation',
                     'gamma and lambda rescale clustering and path length under shared random reference; not independent evidence',
                     'adjustment does not establish causality or remove all possible confounding'],
        colors=dict(NC=COLOR_NC, AD=COLOR_OTHER, MCI=COLOR_OTHER),
        source_sha256=hashes, source_unchanged=True)
    (output/'分析方法与输入校验.json').write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding='utf-8')
    print(tests[['metric', 'comparison', 'adjusted_difference', 'q_fdr_bh', 'significance']].to_string(index=False))
    print(f'\n完成，结果保存在：{output}')
    if not args.no_show:
        plt.show()


if __name__ == '__main__':
    main()
