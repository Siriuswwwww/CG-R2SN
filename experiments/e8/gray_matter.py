'''方法一：使用fsl模板重采样'''
# from pathlib import Path
#
# import nibabel as nib
# import numpy as np
# import matplotlib.pyplot as plt
# from nibabel.processing import resample_from_to
# from nilearn import plotting
#
#
# def main():
#     # ---------- 本地文件路径 ----------
#     folder = Path(r"example/data\mask")
#
#     t1_path = folder / "MNI152_T1_1mm_brain.nii.gz"
#     resampled_path = folder / "GM_prior_on_T1_1mm.nii.gz"
#     original_path = folder / "avg152T1_gray.hdr"
#
#     # 与后续程序 mask > 0.5 的规则一致。
#     display_threshold = 0.5
#
#     if not t1_path.is_file():
#         raise FileNotFoundError(f"找不到 T1：{t1_path}")
#
#     if resampled_path.is_file():
#         gm_path = resampled_path
#     else:
#         gm_path = original_path
#         img_path = original_path.with_suffix(".img")
#         if not gm_path.is_file() or not img_path.is_file():
#             raise FileNotFoundError(
#                 "请将 GM_prior_on_T1_1mm.nii.gz 放入 example/data\\mask，"
#                 "或者确保 avg152T1_gray.hdr 和 avg152T1_gray.img 同时存在。"
#             )
#
#     # ---------- 读取图像 ----------
#     t1 = nib.load(str(t1_path))
#     gm_original = nib.load(str(gm_path))
#
#     if len(t1.shape) != 3:
#         raise ValueError(f"T1 必须是三维图像，当前：{t1.shape}")
#
#     gm_data = np.squeeze(
#         gm_original.get_fdata(dtype=np.float32)
#     )
#     if gm_data.ndim != 3:
#         raise ValueError(f"灰质图必须能转换为三维，当前：{gm_data.shape}")
#     if not np.isfinite(gm_data).all():
#         raise ValueError("灰质图包含 NaN 或 Inf，请先检查文件。")
#
#     gm = nib.Nifti1Image(gm_data, gm_original.affine)
#
#     print("T1：", t1_path)
#     print("灰质先验：", gm_path)
#     print("T1 尺寸：", t1.shape)
#     print("灰质先验尺寸：", gm.shape)
#     print("T1 体素大小：", t1.header.get_zooms())
#     print("灰质先验方向：", nib.aff2axcodes(gm.affine))
#     print("T1 方向：", nib.aff2axcodes(t1.affine))
#
#     same_grid = (
#         gm.shape == t1.shape
#         and np.allclose(gm.affine, t1.affine, rtol=0, atol=1e-4)
#     )
#
#     # ---------- 必要时仅为显示统一网格 ----------
#     if not same_grid:
#         print("\n网格不同，正在内存中重采样到 T1 网格。")
#         print("注意：这不是解剖配准，不会自动修正模板错位。")
#         gm = resample_from_to(
#             gm,
#             (t1.shape, t1.affine),
#             order=1,
#             mode="constant",
#             cval=0,
#         )
#     else:
#         print("\n网格已经一致。")
#
#     values = gm.get_fdata(dtype=np.float32)
#     print("灰质先验数值范围：", float(values.min()), float(values.max()))
#     print(
#         f"先验 > {display_threshold} 的体素数：",
#         int((values > display_threshold).sum()),
#     )
#
#     if not np.any(values > display_threshold):
#         raise ValueError("显示阈值以上没有体素，请检查先验数值范围。")
#
#     # ---------- 三个方向分别显示 ----------
#     views = [
#         ("z", [-40, -20, 0, 20, 40, 60], "Axial"),
#         ("y", [-80, -60, -40, -20, 0, 20, 40], "Coronal"),
#         ("x", [-60, -40, -20, 0, 20, 40, 60], "Sagittal"),
#     ]
#
#     for mode, coordinates, title in views:
#         plotting.plot_stat_map(
#             gm,
#             bg_img=t1,
#             threshold=display_threshold,
#             display_mode=mode,
#             cut_coords=coordinates,
#             cmap="autumn",
#             alpha=0.6,
#             symmetric_cbar=False,
#             colorbar=True,
#             title=f"{title}: GM prior > {display_threshold} over T1",
#         )
#
#     print("\n灰色：T1；彩色：灰质先验大于 0.5 的区域。")
#     print("请检查皮层、深部灰质、脑室周围是否对应，有无整体偏移。")
#     print("图像网格一致不代表解剖位置一定准确对齐。")
#
#     plt.show()
#
#
# if __name__ == "__main__":
#     main()

'''方法2：使用原始序列+组织标签图'''
from pathlib import Path

import nibabel as nib
import numpy as np

folder = Path(r"example/data\data_nii\sMRI\MCAD\S01")

label_img = nib.load(str(folder / "p01_NC001.nii"))
t1_img = nib.load(str(folder / "1_NC001.nii"))

if (
    label_img.shape != t1_img.shape
    or not np.allclose(
        label_img.affine, t1_img.affine, rtol=0, atol=1e-4
    )
):
    raise ValueError("组织标签图与原始T1网格不一致")

labels = label_img.get_fdata(dtype=np.float32)

gm_mask = (
    np.isfinite(labels)
    & (labels > 1.5)
    & (labels < 2.5)
).astype(np.uint8)

output = folder / "GM_mask_native_NC001.nii.gz"

mask_img = nib.Nifti1Image(gm_mask, label_img.affine)
mask_img.set_data_dtype(np.uint8)
nib.save(mask_img, str(output))

print("已保存：", output)
print("灰质mask体素数：", int(gm_mask.sum()))