"""补充统计。分诊断组 Spearman 与 HC3，保持 e5 的分层校正规则。"""
import pandas as pd
import numpy as np
from scipy.stats import rankdata
from statistics_auc import fdr
from config import TASKS, TABLES, REFERENCE, save
MMSE_PERMUTATIONS=9999
def perm_spearman(x, y, seed):
    x = np.asarray(
        x,
        dtype=float,
    )
    y = np.asarray(
        y,
        dtype=float,
    )

    if (
        len(x) < 3
        or np.unique(x).size < 2
        or np.unique(y).size < 2
    ):
        return np.nan, np.nan

    a = rankdata(x)
    b = rankdata(y)

    a -= a.mean()
    b -= b.mean()

    scale = (
        np.linalg.norm(a)
        * np.linalg.norm(b)
    )

    observed = float(
        np.dot(a, b) / scale
    )

    rng = np.random.default_rng(seed)
    extreme = 0

    for _ in range(MMSE_PERMUTATIONS):
        permuted = (
            np.dot(
                a,
                rng.permutation(b),
            )
            / scale
        )

        extreme += (
            abs(permuted)
            >= abs(observed) - 1e-12
        )

    return (
        observed,
        (extreme + 1)
        / (MMSE_PERMUTATIONS + 1),
    )


def adjusted_mmse(
    d,
    task,
    level,
    group="all",
):
    import statsmodels.api as sm

    if level == "unadjusted":
        covs = []
    else:
        covs = [
            "age",
            "sex",
            "center",
        ]

    if level == "diagnosis_adjusted":
        covs += ["diagnosis"]

    f = (
        d[
            ["MMSE", "score"] + covs
        ]
        .replace(
            [np.inf, -np.inf],
            np.nan,
        )
        .dropna()
        .copy()
    )

    if "sex" in f.columns:
        f = f[
            f["sex"].isin([0, 1])
        ]

    row = {
        "task": task,
        "level": level,
        "group": group,
        "n": len(f),
        "beta": np.nan,
        "SE_HC3": np.nan,
        "CI_low": np.nan,
        "CI_high": np.nan,
        "p": np.nan,
        "status": "not_fitted",
    }

    if (
        len(f) < 5
        or f["MMSE"].nunique() < 2
        or f["score"].nunique() < 2
    ):
        row["status"] = (
            "too_few_samples_or_constant"
        )
        return row

    def z(a):
        return (
            a - a.mean()
        ) / a.std(ddof=0)

    design = pd.DataFrame(
        {
            "const": np.ones(len(f)),
            "score_z": z(
                f["score"]
            ).to_numpy(),
        },
        index=f.index,
    )

    for k in ["age", "sex"]:
        if (
            k in covs
            and f[k].nunique() > 1
        ):
            design[k] = z(f[k])

    for k in [
        "center",
        "diagnosis",
    ]:
        if (
            k in covs
            and f[k].nunique() > 1
        ):
            design = pd.concat(
                [
                    design,
                    pd.get_dummies(
                        f[k],
                        prefix=k,
                        drop_first=True,
                        dtype=float,
                    ),
                ],
                axis=1,
            )

    invalid_design = (
        len(f) <= design.shape[1] + 2
        or np.linalg.matrix_rank(
            design.to_numpy()
        ) < design.shape[1]
    )

    if invalid_design:
        row["status"] = (
            "insufficient_df_or_rank_deficient"
        )
        return row

    fit = sm.OLS(
        z(f["MMSE"]),
        design,
    ).fit(
        cov_type="HC3",
        use_t=True,
    )

    lo, hi = (
        fit.conf_int()
        .loc["score_z"]
    )

    row.update({
        "beta": float(
            fit.params["score_z"]
        ),
        "SE_HC3": float(
            fit.bse["score_z"]
        ),
        "CI_low": float(lo),
        "CI_high": float(hi),
        "p": float(
            fit.pvalues["score_z"]
        ),
        "status": "ok",
    })

    return row



def run(frames,cohort):
    within,reg=[],[]
    for (key,_,neg,pos),d in zip(TASKS,frames):
        task=key.replace('_',' ')
        for group in (neg,pos):
            g=d[d.diagnosis==group]
            rho,p=perm_spearman(g.score,g.MMSE,8043)
            within.append(dict(task=task,diagnosis=group,n=len(g),rho=rho,p=p))
        for level in ('unadjusted','age_sex_center','diagnosis_adjusted'):
            reg.append(adjusted_mmse(d,task,level))
        if 'MCI' in (neg,pos):
            reg.append(adjusted_mmse(d[d.diagnosis=='MCI'],task,'age_sex_center','MCI'))
    w=pd.DataFrame(within)
    w['q_BH_FDR']=fdr(w.p)
    r=pd.DataFrame(reg)
    r['q_BH_FDR']=r.groupby(['level','group']).p.transform(fdr)
    if cohort=='Internal':
        for df,name,keys,cols in [(w,'within_diagnosis_summary',['task','diagnosis'],['n','rho','p','q_BH_FDR']),
                                    (r,'HC3_regressions',['task','level','group'],['n','beta','p','q_BH_FDR'])]:
            old=pd.read_csv(REFERENCE/f'score_MMSE_{name}.csv').set_index(keys).sort_index()
            new=df.set_index(keys).sort_index()
            pd.testing.assert_index_equal(new.index,old.index)
            np.testing.assert_allclose(new[cols],old[cols],atol=1e-9,rtol=1e-7,equal_nan=True)
    save(w,TABLES/f'{cohort}_MMSE_within.csv')
    save(r,TABLES/f'{cohort}_MMSE_HC3.csv')
