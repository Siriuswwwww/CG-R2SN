#!/usr/bin/env python
"""02 池化：1mm 特征表 -> 3mm 网格（3x3x3 块平均），坐标与块内计数一起存。

用法
    python scripts/02_pool3mm.py --npz out/run1/feat39_nz.npz --out-dir out/run1 \
        --block 3 --min-count 1
"""

from __future__ import annotations

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np

from brain2net import block_pool, save_features
from brain2net.io import load_features, write_meta
from brain2net.pool import pool_report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--prefix", default="feat39_3mm")
    ap.add_argument("--block", type=int, default=3)
    ap.add_argument("--min-count", type=int, default=1)
    ap.add_argument("--reduce", choices=["mean", "sum"], default="mean")
    args = ap.parse_args()

    d = load_features(args.npz)
    feats = d["features"]
    ijk = d["ijk"]
    affine = d.get("affine")
    shape = tuple(d["shape"]) if "shape" in d else None
    if shape is None:
        shape = tuple(int(v) + 1 for v in ijk.max(axis=0))
    print("[02] in: %d voxels x %d channels, grid %s" % (feats.shape[0], feats.shape[1], shape))

    tbl = block_pool(feats, ijk, block=args.block, shape=shape, affine=affine,
                     min_count=args.min_count, reduce=args.reduce)
    rep = pool_report(tbl)
    print("[02] out: %d blocks, counts %d..%d (median %g), %.1f MB"
          % (len(tbl), tbl.counts.min(), tbl.counts.max(), float(np.median(tbl.counts)),
             tbl.features.nbytes / 1e6))

    out = pathlib.Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    npz = str(out / (args.prefix + "_nz.npz"))
    save_features(npz, tbl.features, tbl.ijk, tbl.xyz, d.get("names"),
                  counts=tbl.counts, shape3=np.array(tbl.shape3), block=tbl.block)
    print("[02] wrote %s  %.2f MB" % (npz, pathlib.Path(npz).stat().st_size / 1e6))
    write_meta(str(out / (args.prefix + "_meta.json")), {"source": args.npz, **rep})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
