"""用真实 3mm 特征做子集自检：相似度矩阵性质 + 距离衰减，与既有结论对照。

    python tests/check_real_subset.py [feat39_brain_3mm.npz]
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np

from brain2net import load_features, spectrum
from brain2net.network import _row_norm, standardize
from brain2net.validate import distance_profile, homotopy_profile

DEFAULT = r"example/user\Desktop\衰老时钟\_data\feat39_brain_3mm.npz"


def main() -> int:
    path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT
    d = load_features(path)
    f, ijk, xyz = d["features"], d["ijk"], d["xyz"]
    print("N=%d C=%d counts=%g..%g" % (len(f), f.shape[1], d["counts"].min(), d["counts"].max()))

    s = spectrum(f)
    print("spectrum: eff.rank=%.2f top3=%.3f top5=%.3f eig[:5]=%s"
          % (s["effective_rank"], s["top_share"], s["top5_share"], np.round(s["eigenvalues"][:5], 1)))

    rng = np.random.default_rng(0)
    idx = np.sort(rng.choice(len(f), size=6000, replace=False))
    Z = _row_norm(standardize(f))
    R = (Z[idx] @ Z[idx].T).astype(np.float64)
    print("diag max|1-r|=%.2e symmetry max|d|=%.2e range [%.3f, %.3f]"
          % (np.abs(np.diag(R) - 1).max(), np.abs(R - R.T).max(), R.min(), R.max()))

    key = {tuple(v): i for i, v in enumerate(map(tuple, ijk[idx]))}
    step = np.array([3, 0, 0])
    pairs = [(i, key[tuple(v + step)]) for i, v in enumerate(ijk[idx]) if tuple(v + step) in key]
    print("adjacent pairs=%d mean r=%.3f" % (len(pairs), float(np.mean([R[a, b] for a, b in pairs]))))

    dp = distance_profile(R, xyz[idx], n_sample=len(idx))
    print("distance mean_r:", ["%.3f" % v for v in dp["mean_r"]], "n_pairs:", dp["n_pairs"])
    hp = homotopy_profile(R, xyz[idx])
    print("homotopy mirror=%.3f random=%.3f gap=%.3f n=%d"
          % (hp["mean_r_mirror"], hp["mean_r_random"], hp["gap"], hp["n_pairs"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
