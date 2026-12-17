"""brain2net —— 从一张 T1（MNI 空间）走到体素级特征、3mm 网格、相关/协方差矩阵。

模块划分
    io         读写（npz 特征表、4D NIfTI、ijk<->xyz）
    features   每体素 39 维特征（3x3x3 patch z-score + 12 个低层描述子）
    pool       3x3x3 块平均，降到 3mm（保留坐标）
    network    相似度矩阵（单图）与协方差矩阵（跨被试）
    validate   谱退化、距离零模型、同伦对称 —— 判断"这个网络有没有用"

典型用法见 README.md 与 scripts/。
"""

from .features import N_CHANNELS, N_PATCH, PATCH_OFFSETS, FeaturesResult, compute_features, feature_names
from .io import load_features, save_features, to_xyz, write_4d_nifti
from .network import covariance_matrix, similarity_matrix, spectrum
from .pool import BlockTable, block_pool
from .validate import distance_profile, homotopy_profile, spectrum_report

__all__ = [
    "N_CHANNELS",
    "N_PATCH",
    "PATCH_OFFSETS",
    "FeaturesResult",
    "compute_features",
    "feature_names",
    "BlockTable",
    "block_pool",
    "similarity_matrix",
    "covariance_matrix",
    "spectrum",
    "spectrum_report",
    "distance_profile",
    "homotopy_profile",
    "save_features",
    "load_features",
    "write_4d_nifti",
    "to_xyz",
]

__version__ = "1.0.0"
