"""读写：特征表（npz）、4D NIfTI、坐标换算。nibabel 只在需要 NIfTI 时才导入。"""

from __future__ import annotations

import json
import os

import numpy as np


def to_xyz(ijk: np.ndarray, affine: np.ndarray | None) -> np.ndarray:
    """体素下标（0 基）-> 世界坐标（MNI 毫米，float32）。affine=None 时原样返回。"""
    ijk = np.asarray(ijk)
    if affine is None:
        return ijk.astype(np.float32)
    aff = np.asarray(affine, dtype=np.float64)
    return (ijk.astype(np.float64) @ aff[:3, :3].T + aff[:3, 3]).astype(np.float32)


def save_features(
    path: str,
    features: np.ndarray,
    ijk: np.ndarray,
    xyz: np.ndarray | None = None,
    names: list[str] | None = None,
    **extra,
) -> str:
    """保存特征表为压缩 npz。

    keys: features (N,C) f32, ijk (N,3), xyz (N,3), names (C,)，其余 **extra 原样存。
    """
    payload = {
        "features": np.asarray(features, dtype=np.float32),
        "ijk": np.asarray(ijk),
        "names": np.array(names if names is not None else [], dtype=object),
    }
    if xyz is not None:
        payload["xyz"] = np.asarray(xyz, dtype=np.float32)
    for k, v in extra.items():
        payload[k] = np.asarray(v)
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    np.savez_compressed(path, **payload)
    return path


def load_features(path: str) -> dict:
    """读回特征表，返回 dict（features / ijk / xyz / names / ...）。

    兼容早期脚本写出的别名键：ijk3 -> ijk、xyz3 -> xyz（两者同时存在时保留原名）。
    """
    with np.load(path, allow_pickle=True) as z:
        out = {k: z[k] for k in z.files}
    if "names" in out:
        out["names"] = [str(x) for x in out["names"]]
    for alias, canon in (("ijk3", "ijk"), ("xyz3", "xyz"), ("npix", "n_mask")):
        if canon not in out and alias in out:
            out[canon] = out[alias]
    return out


def write_4d_nifti(
    path: str,
    features: np.ndarray,
    ijk: np.ndarray,
    shape: tuple[int, int, int],
    affine: np.ndarray,
    descrip: str = "brain2net features",
    dtype=np.float32,
) -> str:
    """把 (N,C) 特征表铺回 (X,Y,Z,C) 的 4D NIfTI，背景填 0，网格与模板一致。"""
    import nibabel as nib

    features = np.asarray(features)
    n, c = features.shape
    ijk = np.asarray(ijk).astype(np.int64)
    vol = np.zeros(tuple(shape) + (c,), dtype=dtype)
    vol[ijk[:, 0], ijk[:, 1], ijk[:, 2], :] = features
    hdr = nib.Nifti1Header()
    hdr.set_data_dtype(dtype)
    hdr.set_xyzt_units("mm")
    img = nib.Nifti1Image(vol, np.asarray(affine, dtype=np.float64), hdr)
    img.header["descrip"] = descrip.encode()[:79]
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    nib.save(img, path)
    return path


def load_nifti(path: str) -> tuple[np.ndarray, np.ndarray]:
    """读 NIfTI，返回 (data float32, affine 4x4)。"""
    import nibabel as nib

    img = nib.load(path)
    return np.asanyarray(img.dataobj, dtype=np.float32), np.asarray(img.affine, dtype=np.float64)


def read_meta(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_meta(path: str, meta: dict) -> str:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    return path
