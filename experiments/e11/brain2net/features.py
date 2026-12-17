"""每体素 39 维特征。

通道定义（与 multi-atlas 海马分割工具箱 getfeatures.m / MakeKernels.m 的思路一致，
但把 36 个方向导数/掩膜换成了 12 个正交、可解释的描述子）：

    1-27   3x3x3 原始强度 patch 的 z-score，(dx,dy,dz) 遍历 {-1,0,1}^3，
           顺序 F 序：dz 最慢、dx 最快（等价 MATLAB patch(:)）
           归一化用 patch 自身的 mean/std(ddof=1)；std=0 时按 1 处理
    28     局部均值        (3x3x3 uniform)
    29     局部标准差      (3x3x3, ddof=1)
    30     局部极差        max - min over 3x3x3
    31-33  dI/dx, dI/dy, dI/dz   （高斯 sigma=sigma_grad 平滑后中心差分）
    34     梯度幅值
    35     Laplacian
    36-38  Hessian 特征值（sigma=sigma_hess，升序 ev1<=ev2<=ev3）
    39     中心体素原始强度

关键约定
    * 28-39 一律算在**原始强度**上，不能算在 z-score 后的 patch 上
      （那样均值和方差恒为 0 / 1，特征全废）
    * 背景判定 = mask；不给 mask 时用 data != 0
    * 特征只在 mask 内返回，内存 = N_mask * 39 * 4 字节
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi

from .io import to_xyz

PATCH_OFFSETS = [(dx, dy, dz) for dz in (-1, 0, 1) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
N_PATCH = len(PATCH_OFFSETS)          # 27
N_CHANNELS = N_PATCH + 12             # 39

DESCRIPTOR_NAMES = [
    "local_mean",
    "local_std",
    "local_range",
    "grad_x",
    "grad_y",
    "grad_z",
    "grad_mag",
    "laplacian",
    "hess_ev1",
    "hess_ev2",
    "hess_ev3",
    "intensity",
]


def feature_names() -> list[str]:
    """39 个通道名，顺序与 compute_features 的输出列一一对应。"""
    names = ["patch_dx%+d_dy%+d_dz%+d" % o for o in PATCH_OFFSETS]
    names += list(DESCRIPTOR_NAMES)
    assert len(names) == N_CHANNELS
    return names


@dataclass
class FeaturesResult:
    """compute_features 的返回值。"""

    features: np.ndarray      # (N, 39) float32
    ijk: np.ndarray           # (N, 3) int16, 0 基体素下标
    xyz: np.ndarray           # (N, 3) float32, MNI 毫米（affine 为 None 时等于 ijk）
    names: list[str]
    shape: tuple[int, int, int]
    affine: np.ndarray | None
    n_mask: int

    def __len__(self) -> int:
        return len(self.features)


def _shift(a: np.ndarray, dx: int, dy: int, dz: int) -> np.ndarray:
    """按 (dx,dy,dz) 平移，边界用 edge 复制（与 `getboundedpatch` 的钳位等价）。"""
    nx, ny, nz = a.shape
    pad = np.pad(a, 1, mode="edge")
    return pad[1 + dx:1 + dx + nx, 1 + dy:1 + dy + ny, 1 + dz:1 + dz + nz]


def compute_features(
    data: np.ndarray,
    mask: np.ndarray | None = None,
    affine: np.ndarray | None = None,
    sigma_grad: float = 0.6,
    sigma_hess: float = 1.0,
    slab: int = 16,
    chunk_voxels: int = 4_000_000,
    dtype=np.float32,
    verbose: bool = False,
) -> FeaturesResult:
    """在 3D 强度体上算 39 维特征，只保留 mask 内体素。

    Parameters
    ----------
    data : (X, Y, Z) 3D 数组，float32 最好
    mask : 同形状 bool；None 时取 data != 0
    affine : 4x4，用于把 ijk 换算成 MNI 毫米坐标（xyz）；可为 None
    sigma_grad / sigma_hess : 梯度 / Hessian 的高斯平滑尺度（毫米，1mm 网格时即体素）
    slab : Hessian 特征值分块沿第 0 轴运算的厚度，控制峰值内存
    chunk_voxels : 每次写入的行数上限（只影响写入节奏，不影响结果）

    Returns
    -------
    FeaturesResult
    """
    data = np.asarray(data, dtype=np.float32)
    if data.ndim != 3:
        raise ValueError("data 必须是 3D，收到 shape=%r" % (data.shape,))
    if mask is None:
        mask = data != 0
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != data.shape:
        raise ValueError("mask 形状 %r 与 data %r 不一致" % (mask.shape, data.shape))

    nx, ny, nz = data.shape
    n = int(mask.sum())
    if n == 0:
        raise ValueError("mask 为空")

    def log(msg: str) -> None:
        if verbose:
            print("[features] " + msg, flush=True)

    out = np.empty((n, N_CHANNELS), dtype=dtype)

    # ---- 1-27: z-scored 3x3x3 patch ----
    k = float(N_PATCH)
    mean3 = ndi.uniform_filter(data, size=3, mode="nearest")
    m2 = ndi.uniform_filter(data * data, size=3, mode="nearest")
    var = np.maximum(m2 - mean3 * mean3, 0.0) * (k / (k - 1.0))
    std3 = np.sqrt(var).astype(np.float32)
    std_safe = np.where(std3 > 0, std3, np.float32(1.0)).astype(np.float32)
    del m2, var

    for i, (dx, dy, dz) in enumerate(PATCH_OFFSETS):
        out[:, i] = ((_shift(data, dx, dy, dz) - mean3) / std_safe)[mask]
    log("channels 1-27 (patch z-score)")

    # ---- 28-30 ----
    out[:, 27] = mean3[mask]
    out[:, 28] = std3[mask]
    rng = ndi.maximum_filter(data, size=3, mode="nearest") - ndi.minimum_filter(data, size=3, mode="nearest")
    out[:, 29] = rng[mask]
    del rng
    log("channels 28-30 (mean/std/range)")

    # ---- 31-35 ----
    sm = ndi.gaussian_filter(data, sigma_grad, mode="nearest")
    gx = np.gradient(sm, axis=0).astype(np.float32)
    gy = np.gradient(sm, axis=1).astype(np.float32)
    gz = np.gradient(sm, axis=2).astype(np.float32)
    out[:, 30] = gx[mask]
    out[:, 31] = gy[mask]
    out[:, 32] = gz[mask]
    out[:, 33] = np.sqrt(gx * gx + gy * gy + gz * gz)[mask]
    del sm, gx, gy, gz
    out[:, 34] = ndi.laplace(ndi.gaussian_filter(data, sigma_grad, mode="nearest"))[mask]
    log("channels 31-35 (gradient/laplacian)")

    # ---- 36-38: Hessian eigenvalues, slab-wise ----
    def d2(order):
        return ndi.gaussian_filter(data, sigma_hess, order=order, mode="nearest").astype(np.float32)

    dxx, dyy, dzz = d2((2, 0, 0)), d2((0, 2, 0)), d2((0, 0, 2))
    dxy, dxz, dyz = d2((1, 1, 0)), d2((1, 0, 1)), d2((0, 1, 1))
    ev = np.empty(data.shape + (3,), dtype=np.float32)
    for x0 in range(0, nx, slab):
        x1 = min(nx, x0 + slab)
        h = np.empty((x1 - x0, ny, nz, 3, 3), dtype=np.float32)
        h[..., 0, 0] = dxx[x0:x1]
        h[..., 0, 1] = h[..., 1, 0] = dxy[x0:x1]
        h[..., 0, 2] = h[..., 2, 0] = dxz[x0:x1]
        h[..., 1, 1] = dyy[x0:x1]
        h[..., 1, 2] = h[..., 2, 1] = dyz[x0:x1]
        h[..., 2, 2] = dzz[x0:x1]
        ev[x0:x1] = np.linalg.eigvalsh(h)
    del dxx, dyy, dzz, dxy, dxz, dyz
    out[:, 35:38] = ev[mask]
    del ev
    log("channels 36-38 (Hessian eigenvalues)")

    # ---- 39 ----
    out[:, 38] = data[mask]

    ijk = np.argwhere(mask).astype(np.int16)
    xyz = to_xyz(ijk, affine)
    log("done: %d voxels x %d channels (%.1f MB)" % (n, N_CHANNELS, out.nbytes / 1e6))
    return FeaturesResult(
        features=out,
        ijk=ijk,
        xyz=xyz,
        names=feature_names(),
        shape=(nx, ny, nz),
        affine=None if affine is None else np.asarray(affine, dtype=np.float64),
        n_mask=n,
    )

