"""判断"这个矩阵像不像一个脑网络"。

三项不需要外部图谱就能做的检查：
    spectrum_report   谱退化：有效秩、前几个主成分占比
    distance_profile  距离衰减：r 随空间距离怎么掉；与 exp(-d/λ)、1/(1+d) 零模型比
    homotopy_profile  同伦对称：左脑某点 vs 右脑镜像点，是否比随机配对更像

真正的效度检验（重测 ICC、跨站点、Schaefer/Glasser ARI、预测增益 + spin test）
要外部数据，见 README「怎么算有用」。
"""

from __future__ import annotations

import numpy as np

from .network import spectrum


def _open(R):
    """接受 ndarray / .npy 路径；路径用 mmap，避免把 21 GB 读进内存。"""
    if isinstance(R, str):
        return np.load(R, mmap_mode="r")
    return R


DEFAULT_BINS = (0.0, 4.5, 9.0, 15.0, 30.0, 60.0, 120.0, np.inf)


def distance_profile(
    R,
    xyz: np.ndarray,
    n_sample: int = 3000,
    bins=DEFAULT_BINS,
    seed: int = 0,
) -> dict:
    """按欧氏距离分箱统计平均 r，并与两个零模型（指数衰减、1/(1+d)）做拟合比较。

    Returns dict: bins, mean_r, n_pairs, fit_exp(lambda, R2), fit_inv(R2)
    """
    R = _open(R)
    xyz = np.asarray(xyz, dtype=np.float64)
    n = xyz.shape[0]
    rng = np.random.default_rng(seed)
    n_sample = int(min(n_sample, n))
    idx = rng.choice(n, size=n_sample, replace=False)

    d = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=-1) if n <= 4000 else None
    pairs = []
    if d is not None:
        iu, ju = np.triu_indices(n, k=1)
        pairs = list(zip(iu, ju))
    else:
        # 大矩阵：从抽样体素出发，每点随机配 4 个
        for i in idx:
            js = rng.choice(n, size=min(4, n), replace=False)
            for j in js:
                if i != j:
                    pairs.append((int(i), int(j)))
    ii = np.fromiter((p[0] for p in pairs), dtype=np.int64, count=len(pairs))
    jj = np.fromiter((p[1] for p in pairs), dtype=np.int64, count=len(pairs))
    dd = np.linalg.norm(xyz[ii] - xyz[jj], axis=1)
    rr = np.asarray(R[ii, jj], dtype=np.float64)

    edges = np.asarray(bins, dtype=np.float64)
    mean_r, cnt = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (dd >= a) & (dd < b)
        mean_r.append(float(rr[m].mean()) if m.any() else np.nan)
        cnt.append(int(m.sum()))

    # 拟合：r = a*exp(-d/lam) + b  ；r = a/(1+d) + b
    fit_exp = _fit(np.column_stack([np.exp(-dd / 6.0), np.ones_like(dd)]), rr)
    fit_inv = _fit(np.column_stack([1.0 / (1.0 + dd), np.ones_like(dd)]), rr)
    return {
        "bins": [float(b) for b in edges],
        "mean_r": mean_r,
        "n_pairs": cnt,
        "n_total_pairs": int(len(rr)),
        "fit_exp_lambda6": fit_exp,
        "fit_inv": fit_inv,
        "pearson_r_exp": float(np.corrcoef(rr, np.exp(-dd / 6.0))[0, 1]) if len(rr) > 2 else np.nan,
    }


def _fit(X: np.ndarray, y: np.ndarray) -> dict:
    """最小二乘 y ~ X beta，返回系数与 R²。"""
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ beta
    ss_res = float(((y - pred) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return {"coef": [float(b) for b in beta], "r2": float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0}


def homotopy_profile(R, xyz: np.ndarray, max_dist: float = 4.0, min_abs_x: float = 15.0, seed: int = 0) -> dict:
    """同伦对称性：x 镜像配对（|x|>min_abs_x 才用）的平均 r vs 随机配对。

    用 cKDTree 找 (-x, y, z) 最近邻，距离 > max_dist 的视为无对应点。
    """
    from scipy.spatial import cKDTree

    R = _open(R)
    xyz = np.asarray(xyz, dtype=np.float64)
    keep = np.abs(xyz[:, 0]) > min_abs_x
    src = np.flatnonzero(keep)
    if len(src) < 10:
        return {"n_pairs": 0, "mean_r_mirror": np.nan, "mean_r_random": np.nan}
    tree = cKDTree(xyz)
    mir = xyz[src].copy()
    mir[:, 0] *= -1.0
    dist, j = tree.query(mir, k=1)
    ok = dist <= max_dist
    i = src[ok]
    j = j[ok]
    r_mirror = float(np.mean(np.asarray(R[i, j], dtype=np.float64)))

    rng = np.random.default_rng(seed)
    rand = rng.integers(0, len(xyz), size=len(i))
    r_random = float(np.mean(np.asarray(R[i, rand], dtype=np.float64)))
    return {
        "n_pairs": int(ok.sum()),
        "mean_r_mirror": r_mirror,
        "mean_r_random": r_random,
        "gap": r_mirror - r_random,
    }


def spectrum_report(features, top: int = 10) -> dict:
    """谱摘要 + 一句人话判断（不依赖外部图谱）。"""
    s = spectrum(features, top=top)
    share = float(np.sum(np.asarray(s["explained"][:3])))
    verdict = "collapsed" if share > 0.8 else ("smooth-kernel-like" if s["effective_rank"] < 20 else "many-dim")
    s["verdict"] = verdict
    return s
