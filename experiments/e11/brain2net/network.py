"""网络：相似度矩阵（单张图）与协方差矩阵（跨被试）。

两个矩阵回答不同问题
    similarity_matrix : 一张图内部，任意两体素的特征相似度 —— R[v,w] = cos(z_v, z_w)，
                        行中心化后等价于 Pearson 相关。存盘巨大（3mm 72836^2 ≈ 21 GB）。
    covariance_matrix : 跨被试，每个体素一条"被试轴"的曲线 —— R[v,w] = cov(x_v, x_w)。
                        只有 N×N 体素矩阵，1000 人 3mm ≈ 21 GB 也可以分块算/存。

为什么单图矩阵"当连接组讲不成立"
    它由 39 维特征（本质是局部平滑核）决定，秩 ≤ 39；实测有效秩 5.8、前 5 个成分
    占 86.5%。真正跨被试的连接组要后者。
"""

from __future__ import annotations

import os

import numpy as np

try:  # 只在需要时用
    from scipy.sparse.linalg import eigsh
except Exception:  # pragma: no cover
    eigsh = None


def _as_matrix(x) -> np.ndarray:
    """接受 (N,C) 数组、npz 文件路径或 load_features 的 dict。"""
    if isinstance(x, dict):
        return np.asarray(x["features"], dtype=np.float32)
    if isinstance(x, str):
        from .io import load_features

        return np.asarray(load_features(x)["features"], dtype=np.float32)
    return np.asarray(x, dtype=np.float32)


def standardize(x, ddof: int = 1) -> np.ndarray:
    """逐列 z-score（列内均值 0、标准差 1）；常数列不动。"""
    X = _as_matrix(x).astype(np.float64)
    mu = X.mean(axis=0)
    sd = X.std(axis=0, ddof=ddof)
    sd[sd == 0] = 1.0
    return ((X - mu) / sd).astype(np.float32)


def _row_norm(Z: np.ndarray) -> np.ndarray:
    Z = Z - Z.mean(axis=1, keepdims=True)          # 去每个体素自己的均值
    nrm = np.sqrt((Z * Z).sum(axis=1, keepdims=True))
    nrm[nrm == 0] = 1.0
    return Z / nrm


def similarity_matrix(
    features,
    out_path: str | None = None,
    block_rows: int = 2048,
    dtype=np.float32,
    verbose: bool = False,
) -> np.ndarray | str:
    """R = 行归一化后的 Z @ Z.T，Z = 逐列 z-score 后再按行去均值/归一化。

    分块计算，块内不实例化整块矩阵；给 out_path 时用 memmap 落盘（3mm 约 21 GB）。
    返回 out_path（给了路径）或 ndarray。
    """
    X = _as_matrix(features)
    Z = _row_norm(standardize(X)).astype(dtype)
    m = Z.shape[0]
    if out_path:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
        R = np.lib.format.open_memmap(out_path, mode="w+", dtype=dtype, shape=(m, m))
    else:
        R = np.empty((m, m), dtype=dtype)
    for r0 in range(0, m, block_rows):
        r1 = min(m, r0 + block_rows)
        R[r0:r1] = Z[r0:r1] @ Z.T
        if verbose:
            print("[network] rows %d-%d / %d" % (r0, r1, m), flush=True)
    if out_path:
        R.flush()
        del R
        return out_path
    return R


def covariance_matrix(
    subjects,
    out_path: str | None = None,
    block_cols: int = 4096,
    ddof: int = 1,
    dtype=np.float32,
    verbose: bool = False,
) -> np.ndarray | str:
    """跨被试协方差 R = Z.T @ Z / (N-1)，Z 为按体素去均值后的 (被试, 体素) 矩阵。

    Parameters
    ----------
    subjects : list，元素可以是 (V,) 数组、npz 路径（取 features 的某一列）
               或 (N_sub, V) 的 ndarray
    out_path : 落盘路径（.npy memmap）
    """
    from .io import load_features

    mats = []
    for s in subjects:
        if isinstance(s, str):
            mats.append(np.asarray(load_features(s)["features"][:, 0], dtype=np.float32))
        else:
            a = np.asarray(s, dtype=np.float32)
            mats.append(a if a.ndim == 1 else a.reshape(a.shape[0], -1)[:, 0])
    Z = np.stack(mats, axis=0)                     # (N_sub, V)
    Z = Z - Z.mean(axis=0, keepdims=True)
    n, v = Z.shape
    if out_path:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
        R = np.lib.format.open_memmap(out_path, mode="w+", dtype=dtype, shape=(v, v))
    else:
        R = np.empty((v, v), dtype=dtype)
    denom = max(1, n - ddof)
    for c0 in range(0, v, block_cols):
        c1 = min(v, c0 + block_cols)
        R[:, c0:c1] = (Z[:, c0:c1].T @ Z) / denom
    if out_path:
        R.flush()
        del R
        return out_path
    return R


def spectrum(features, top: int = 10, ddof: int = 1) -> dict:
    """单图特征的谱：特征值、占比、有效秩、参与率。

    因为 Z 只有 C=39 列，走 (C,C) 的 Gram 矩阵即可，不必算 N×N。
    """
    X = _as_matrix(features)
    Z = _row_norm(standardize(X, ddof=ddof)).astype(np.float64)
    n = Z.shape[0]
    G = Z @ Z.T if n <= Z.shape[1] else Z.T @ Z
    w = np.linalg.eigvalsh(G)[::-1] if G.shape[0] <= 3000 else _top_eig(G, top)
    w = np.clip(np.asarray(w, dtype=np.float64), 0, None)
    wsum = w.sum()
    frac = w / wsum if wsum > 0 else w
    pr = float((wsum * wsum) / (w * w).sum()) if (w * w).sum() > 0 else 0.0
    return {
        "eigenvalues": w,
        "explained": frac,
        "n": int(n),
        "n_channels": int(X.shape[1]),
        "trace": float(wsum),
        "top_share": float(frac[:3].sum()),
        "top5_share": float(frac[:5].sum()),
        "participation_ratio": pr,          # (Σw)²/Σw² = 等效成分数
        "effective_rank": pr,               # 同上：PR 本身就是"有效秩"
        "n_above_1pct": int((frac > 0.01).sum()),
    }


def matrix_spectrum(R, k: int = 20) -> dict:
    """已有 N×N 矩阵的顶部特征值（稀疏 Lanczos，适合 72836×72836）。"""
    R = np.asarray(R)
    n = R.shape[0]
    if eigsh is None:
        raise RuntimeError("需要 scipy")
    k = min(k, n - 1)
    w = eigsh(R, k=k, which="LA", return_eigenvectors=False)
    w = np.sort(w)[::-1]
    wsum = float(np.trace(R))
    frac = w / wsum
    return {
        "eigenvalues": w,
        "explained": frac,
        "top_share": float(frac[:3].sum()),
        "top5_share": float(frac[:5].sum()),
        "trace": wsum,
        "n": int(n),
    }


def _top_eig(G: np.ndarray, k: int) -> np.ndarray:
    w = np.linalg.eigvalsh(G)[::-1][:k]
    return np.sort(w)[::-1]
