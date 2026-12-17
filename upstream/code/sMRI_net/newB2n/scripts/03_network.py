#!/usr/bin/env python
"""03 网络：单图相似度矩阵 或 跨被试协方差矩阵。

单图（一张 T1 内部）
    python scripts/03_network.py --npz out/run1/feat39_3mm_nz.npz \
        --out out/run1/corr_3mm.npy --block-rows 2048

跨被试（每人体素值 -> 被试轴）
    python scripts/03_network.py --subjects out/*/feat39_3mm_nz.npz \
        --out out/cov_3mm.npy --block-cols 4096
"""

from __future__ import annotations

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np

from brain2net import covariance_matrix, similarity_matrix


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default=None, help="单图特征表")
    ap.add_argument("--subjects", nargs="*", default=None, help="跨被试：多个 npz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--block-rows", type=int, default=2048)
    ap.add_argument("--block-cols", type=int, default=4096)
    ap.add_argument("--use-channel", type=int, default=0,
                    help="跨被试时用第几列特征（默认 0 = 第一个 patch 通道）")
    args = ap.parse_args()

    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    if args.subjects:
        mats = []
        for p in args.subjects:
            from brain2net.io import load_features
            mats.append(load_features(p)["features"][:, args.use_channel])
        print("[03] covariance over %d subjects, %d voxels" % (len(mats), len(mats[0])))
        p = covariance_matrix(mats, out_path=args.out, block_cols=args.block_cols, verbose=True)
    else:
        if not args.npz:
            ap.error("要么给 --npz，要么给 --subjects")
        from brain2net.io import load_features
        f = load_features(args.npz)["features"]
        print("[03] similarity over %d voxels x %d channels" % f.shape)
        p = similarity_matrix(f, out_path=args.out, block_rows=args.block_rows, verbose=True)

    size = pathlib.Path(p).stat().st_size
    print("[03] wrote %s  %.2f GB" % (p, size / 1e9))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
