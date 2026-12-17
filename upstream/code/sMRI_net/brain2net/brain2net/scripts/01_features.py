#!/usr/bin/env python
"""01 特征：T1（MNI 1mm）-> 每体素 39 维 -> npz / 4D NIfTI。

用法
    python scripts/01_features.py --t1 MNI152_T1_1mm.nii.gz --out-dir out/run1
    python scripts/01_features.py --t1 sub-01_T1w.nii.gz --mask sub-01_brainmask.nii.gz \
        --out-dir out/sub-01
"""

from __future__ import annotations

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np

from brain2net import compute_features, save_features, write_4d_nifti
from brain2net.io import load_nifti, write_meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--t1", required=True, help="1mm T1（MNI 或原生空间的 1mm 网格）")
    ap.add_argument("--mask", default=None, help="脑掩膜；不给则用 t1 != 0")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--prefix", default="feat39")
    ap.add_argument("--no-4d", action="store_true", help="不写 4D NIfTI（只写 npz）")
    ap.add_argument("--sigma-grad", type=float, default=0.6)
    ap.add_argument("--sigma-hess", type=float, default=1.0)
    args = ap.parse_args()

    out = pathlib.Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    data, affine = load_nifti(args.t1)
    mask = None
    if args.mask:
        mask, _ = load_nifti(args.mask)
        mask = mask > 0.5
        print("[01] mask: %d voxels" % int(mask.sum()))
    else:
        print("[01] no mask, using t1 != 0: %d voxels" % int((data != 0).sum()))

    res = compute_features(
        data, mask=mask, affine=affine,
        sigma_grad=args.sigma_grad, sigma_hess=args.sigma_hess,
        verbose=True,
    )
    npz = str(out / (args.prefix + "_nz.npz"))
    save_features(npz, res.features, res.ijk, res.xyz, res.names, shape=res.shape, affine=affine)
    print("[01] wrote %s  %.1f MB" % (npz, pathlib.Path(npz).stat().st_size / 1e6))

    if not args.no_4d:
        p4 = str(out / (args.prefix + "_4d.nii.gz"))
        write_4d_nifti(p4, res.features, res.ijk, res.shape, affine)
        print("[01] wrote %s  %.1f MB" % (p4, pathlib.Path(p4).stat().st_size / 1e6))

    write_meta(str(out / (args.prefix + "_meta.json")), {
        "t1": str(args.t1),
        "mask": str(args.mask) if args.mask else None,
        "n_voxels": int(res.n_mask),
        "n_channels": int(res.features.shape[1]),
        "shape": list(res.shape),
        "sigma_grad": args.sigma_grad,
        "sigma_hess": args.sigma_hess,
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
