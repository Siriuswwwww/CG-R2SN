"""池化：1mm 特征 -> 3mm 网格（3x3x3 块平均），坐标/计数一起保留。

为什么是"块平均"而不是"先重采样图像再算特征"
    重采样会改掉局部统计（平滑、混入邻近组织），特征是重采样后的、不是原始的；
    块平均是对已算好的特征做平均，等价于在原始分辨率上积分，可解释、可复现。
    代价：块内亚 3mm 的差异被抹掉（实测 39 通道平均只保留 72.5% 的方差）。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .io import to_xyz


@dataclass
class BlockTable:
    """3mm（或任意 block）网格上的特征表。"""

    features: np.ndarray     # (M, C) float32
    ijk: np.ndarray          # (M, 3) int, 块中心体素下标（1mm 网格）
    xyz: np.ndarray          # (M, 3) float32, 块中心 MNI 毫米
    counts: np.ndarray       # (M,) int, 每块里落了多少个 1mm 体素（1..block^3）
    block: int
    shape3: tuple[int, int, int]   # 3mm 网格尺寸
    shape1: tuple[int, int, int]   # 原 1mm 网格尺寸
    n1: int                        # 原 1mm 体素数

    def __len__(self) -> int:
        return len(self.features)


def block_pool(
    features: np.ndarray,
    ijk: np.ndarray,
    block: int = 3,
    shape: tuple[int, int, int] | None = None,
    affine: np.ndarray | None = None,
    min_count: int = 1,
    reduce: str = "mean",
) -> BlockTable:
    """把 1mm 体素上的 (N, C) 特征按 block^3 分块聚合。

    Parameters
    ----------
    features : (N, C) float32
    ijk : (N, 3) int, 0 基体素下标
    block : 边长（体素），3 对应 3mm
    shape : 原 1mm 网格 (X, Y, Z)；None 时取 ijk.max()+1
    affine : 4x4，用于算块中心 MNI 坐标
    min_count : 块内体素数下限；低于它视为"擦边块"，丢掉
    reduce : "mean"（count-weighted 平均）或 "sum"

    Returns
    -------
    BlockTable
    """
    features = np.asarray(features, dtype=np.float32)
    ijk = np.asarray(ijk)
    if features.shape[0] != ijk.shape[0]:
        raise ValueError("features 行数 %d 与 ijk 行数 %d 不一致" % (len(features), len(ijk)))
    if reduce not in ("mean", "sum"):
        raise ValueError("reduce 只能是 'mean' 或 'sum'")

    if shape is None:
        shape = tuple(int(v) + 1 for v in ijk.max(axis=0))
    shape = tuple(int(v) for v in shape)

    n3 = tuple((s + block - 1) // block for s in shape)
    b = ijk.astype(np.int64) // block
    flat = (b[:, 0] * n3[1] + b[:, 1]) * n3[2] + b[:, 2]
    nb = int(np.prod(n3))

    counts_all = np.bincount(flat, minlength=nb)
    keep = np.flatnonzero(counts_all >= max(1, int(min_count)))
    cnt = counts_all[keep].astype(np.float64)

    out = np.empty((len(keep), features.shape[1]), dtype=np.float32)
    for c in range(features.shape[1]):
        s = np.bincount(flat, weights=features[:, c].astype(np.float64), minlength=nb)[keep]
        # 注意：块平均按块内实际体素数加权（边缘块体素少，直接除 27 会压低）
        out[:, c] = (s / cnt if reduce == "mean" else s).astype(np.float32)

    kd = np.stack(np.unravel_index(keep, n3), axis=1)          # (M,3) 块下标
    ijk_center = kd * block + block // 2
    ijk_center = np.minimum(ijk_center, np.asarray(shape) - 1)  # 末块中心不越界
    xyz_center = to_xyz(ijk_center, affine)

    return BlockTable(
        features=out,
        ijk=ijk_center.astype(np.int32),
        xyz=xyz_center,
        counts=cnt.astype(np.int32),
        block=block,
        shape3=n3,
        shape1=shape,
        n1=int(len(features)),
    )


def pool_report(table: BlockTable) -> dict:
    """块计数的分布摘要，用来判断边缘块该不该丢。"""
    c = np.asarray(table.counts)
    full = int(table.block ** 3)
    return {
        "block": table.block,
        "n_blocks": int(len(c)),
        "full_blocks": int((c == full).sum()),
        "min_count": int(c.min()),
        "median_count": float(np.median(c)),
        "max_count": int(c.max()),
        "n_single": int((c == 1).sum()),
        "n_below_8": int((c < 8).sum()),
        "frac_ge_8": float((c >= 8).mean()),
        "frac_ge_16": float((c >= 16).mean()),
        "coverage_ge_8": float((c[c >= 8].sum()) / (c.sum())),
    }
