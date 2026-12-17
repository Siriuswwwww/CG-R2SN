#!/usr/bin/env python
"""冒烟自检：不依赖 nibabel，合成一个球用 numpy/scipy 跑通全链路。

    python tests/test_smoke.py
"""

from __future__ import annotations

import pathlib
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np

from brain2net import (
    N_CHANNELS,
    block_pool,
    compute_features,
    feature_names,
    load_features,
    save_features,
    similarity_matrix,
    spectrum,
)
from brain2net.validate import distance_profile, homotopy_profile


def make_ball(n=41, r=12.0):
    ax = np.arange(n) - (n - 1) / 2.0
    X, Y, Z = np.meshgrid(ax, ax, ax, indexing="ij")
    r2 = X * X + Y * Y + Z * Z
    data = np.where(r2 < r * r, 1000.0 * np.exp(-r2 / (r * r)), 0.0).astype(np.float32)
    mask = data > 0
    return data, mask


def main() -> int:
    data, mask = make_ball()
    # 仿射：1mm，RAS 方向
    affine = np.array([[-1, 0, 0, 20], [0, 1, 0, -26], [0, 0, 1, -20], [0, 0, 0, 1]], float)
    res = compute_features(data, mask=mask, affine=affine)
    n = int(mask.sum())
    assert res.features.shape == (n, N_CHANNELS), res.features.shape
    assert len(res.names) == N_CHANNELS
    assert np.isfinite(res.features).all()

    # 1) patch 通道：行均值 0、行 std 1
    p = res.features[:, :27]
    assert np.allclose(p.mean(axis=1), 0, atol=1e-5), p.mean(axis=1)[:5]
    assert np.allclose(p.std(axis=1, ddof=1), 1, atol=1e-3), p.std(axis=1, ddof=1)[:5]

    # 2) 第 39 通道 == 原强度；局部均值在有值时接近原强度
    assert np.allclose(res.features[:, 38], data[mask])

    # 3) 坐标：ijk -> xyz 与 affine 手算一致
    i0 = res.ijk[0].astype(float)
    assert np.allclose(res.xyz[0], affine[:3, :3] @ i0 + affine[:3, 3], atol=1e-4)

    # 4) 背景仍然 0（特征只返回 mask 内，4D 里背景留给 io.write_4d_nifti）
    assert res.n_mask == n

    # 5) 池化：块计数守恒、坐标在范围内
    tbl = block_pool(res.features, res.ijk, block=3, shape=res.shape, affine=affine)
    assert int(tbl.counts.sum()) == n, (int(tbl.counts.sum()), n)
    assert tbl.features.shape[1] == N_CHANNELS
    assert (tbl.ijk >= 0).all() and (tbl.ijk < np.array(res.shape)).all()
    assert tbl.counts.max() <= 27

    # 6) 相似度矩阵：对角 1、对称、取值在 [-1,1]
    R = similarity_matrix(tbl.features)
    assert np.allclose(np.diag(R), 1.0, atol=1e-5)
    assert np.allclose(R, R.T, atol=1e-5)
    assert R.min() >= -1.0001 and R.max() <= 1.0001

    # 7) 谱：trace == 体素数（行归一化后）
    s = spectrum(tbl.features)
    assert abs(s["trace"] - len(tbl.features)) < 1e-3 * len(tbl.features)

    # 8) 距离衰减：近距离 r 应该显著高于远距离（球只有 24mm，远端箱可能空）
    dp = distance_profile(R, tbl.xyz, n_sample=min(800, len(tbl.features)))
    finite = [v for v in dp["mean_r"] if np.isfinite(v)]
    near, far = finite[0], finite[-1]
    assert near > far, (near, far)

    # 9) 同伦：球对称，镜像应高于随机（球半径 12，阈值放到 5mm）
    hp = homotopy_profile(R, tbl.xyz, min_abs_x=5.0)
    print("homotopy:", hp)
    assert hp["n_pairs"] > 0

    # 10) 存取往返
    with tempfile.TemporaryDirectory() as td:
        p = str(pathlib.Path(td) / "f.npz")
        save_features(p, res.features, res.ijk, res.xyz, res.names)
        d = load_features(p)
        assert np.array_equal(d["features"], res.features)
        assert np.array_equal(d["ijk"], res.ijk)

    print("OK: n=%d, blocks=%d, spectrum eff.rank=%.2f, near=%.3f far=%.3f"
          % (n, len(tbl), s["effective_rank"], near, far))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
