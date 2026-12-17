"""与 e5 一致的分层配对 Bootstrap 和 BH 校正。"""
import numpy as np
from scipy.stats import rankdata
BOOTSTRAPS = 5000
def fdr(p):
    p = np.asarray(
        p,
        dtype=float,
    )

    q = np.full(
        len(p),
        np.nan,
    )

    valid = np.flatnonzero(
        np.isfinite(p)
    )

    order = valid[
        np.argsort(p[valid])
    ]

    if len(order):
        adjusted = (
            p[order]
            * len(order)
            / np.arange(
                1,
                len(order) + 1,
            )
        )

        q[order] = np.minimum(
            1,
            np.minimum.accumulate(
                adjusted[::-1]
            )[::-1],
        )

    return q


def boot_auc(y, ps, seed):
    """
    按类别分层、受试者配对重采样。
    所有模型共用同一套抽样索引。
    不包含重新训练模型的不确定性。
    """
    ps = np.asarray(
        ps,
        dtype=float,
    )

    rng = np.random.default_rng(seed)

    a = np.flatnonzero(y == 1)
    b = np.flatnonzero(y == 0)

    out = np.empty((
        BOOTSTRAPS,
        ps.shape[1],
    ))

    for start in range(
        0,
        BOOTSTRAPS,
        100,
    ):
        n = min(
            100,
            BOOTSTRAPS - start,
        )

        ids = np.column_stack([
            rng.choice(
                a,
                (n, len(a)),
                replace=True,
            ),
            rng.choice(
                b,
                (n, len(b)),
                replace=True,
            ),
        ])

        ranks = rankdata(
            ps[ids],
            axis=1,
            method="average",
        )

        out[start:start + n] = (
            ranks[:, :len(a)].sum(axis=1)
            - len(a) * (len(a) + 1) / 2
        ) / (
            len(a) * len(b)
        )

    return out
