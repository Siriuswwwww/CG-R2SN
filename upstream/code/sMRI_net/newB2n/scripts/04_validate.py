#!/usr/bin/env python
"""04 体检：谱、距离衰减、同伦对称 —— 判断这个网络值不值得往下做。

用法
    python scripts/04_validate.py --npz out/run1/feat39_3mm_nz.npz --out out/run1/validate.json
    python scripts/04_validate.py --matrix out/run1/corr_3mm.npy --out out/run1/validate.json
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np

from brain2net.io import load_features
from brain2net.network import matrix_spectrum
from brain2net.validate import distance_profile, homotopy_profile, spectrum_report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default=None)
    ap.add_argument("--matrix", default=None)
    ap.add_argument("--xyz-npz", default=None, help="只给 --matrix 时，用它提供坐标做距离/同伦检查")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-sample", type=int, default=3000)
    args = ap.parse_args()

    rep: dict = {}
    xyz = None
    if args.npz:
        d = load_features(args.npz)
        f = d["features"]
        xyz = d["xyz"]
        s = spectrum_report(f)
        rep["spectrum"] = {
            "effective_rank": s["effective_rank"],
            "top3_share": float(np.sum(s["explained"][:3])),
            "top5_share": s["top5_share"],
            "verdict": s["verdict"],
            "eigenvalues_top10": [float(x) for x in s["eigenvalues"][:10]],
        }
        print("[04] spectrum:", rep["spectrum"]["verdict"], "eff.rank=%.2f" % s["effective_rank"])

    if xyz is None and args.xyz_npz:
        xyz = load_features(args.xyz_npz)["xyz"]

    R = None
    if args.matrix:
        R = np.load(args.matrix, mmap_mode="r")
        rep["matrix_spectrum"] = {
            k: (v if not hasattr(v, "tolist") else v.tolist())
            for k, v in matrix_spectrum(R, k=20).items()
        }
        print("[04] matrix spectrum top5 share=%.3f" % rep["matrix_spectrum"]["top5_share"])

    if R is not None and xyz is not None:
        rep["distance"] = distance_profile(R, xyz, n_sample=args.n_sample)
        rep["homotopy"] = homotopy_profile(R, xyz)
        print("[04] distance bins r:", ["%.3f" % v for v in rep["distance"]["mean_r"]])
        print("[04] homotopy mirror=%.3f random=%.3f"
              % (rep["homotopy"]["mean_r_mirror"], rep["homotopy"]["mean_r_random"]))

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False, default=float)
    print("[04] wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
