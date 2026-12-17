from pathlib import Path

import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
from nibabel.processing import resample_from_to


# 输入灰质图
INPUT = Path(r"example/data\gradiend\test\mwp11_NC001.nii")

# 已核对过的本地解剖图谱
ATLAS = Path(
    r"example/data\fMRI\MCAD\MCAD_time_series"
    r"\BN_Atlas_274_with_cerebellum_without_255.nii.gz"
)

# 输出mask，不覆盖原灰质图
OUTPUT = INPUT.parent / "GM_mask_noCerebellum_NC001.nii.gz"


# 1. 读取原图
image = nib.load(INPUT)
data = image.get_fdata(dtype=np.float32)

if data.ndim != 3 or not np.isfinite(data).all():
    raise ValueError("输入必须是没有NaN/Inf的三维图像。")


# 2. 将解剖标签最近邻重采样到NC001的网格
atlas_image = nib.load(ATLAS)
atlas_on_input = resample_from_to(
    atlas_image,
    (image.shape, image.affine),
    order=0,  # 离散标签使用最近邻
)
labels = np.rint(atlas_on_input.get_fdata()).astype(np.int16)


# 3. 此本地图谱中，247—274是小脑标签；255缺失不影响判断
cerebellum = (labels >= 247) & (labels <= 274)

original_mask = data != 0
new_mask = original_mask & ~cerebellum


# 4. 保存0/1 mask，与输入图像保持同尺寸、同affine
mask_image = nib.Nifti1Image(
    new_mask.astype(np.uint8),
    image.affine,
)
nib.save(mask_image, OUTPUT)

print(f"原非零体素：{original_mask.sum():,}")
print(f"排除的小脑标签内体素：{(original_mask & cerebellum).sum():,}")
print(f"保留体素：{new_mask.sum():,}")
print(f"mask已保存：{OUTPUT}")


# 5. 检查图：上排原图，下排应用mask后的分析范围
views = [
    ("Axial z=-45", 2, -45),
    ("Coronal y=-60", 1, -60),
    ("Sagittal x=0", 0, 0),
]

fig, axes = plt.subplots(2, 3, figsize=(12, 8))
vmax = np.percentile(data[data > 0], 99)
inverse_affine = np.linalg.inv(image.affine)

for col, (title, axis, position) in enumerate(views):
    world = np.zeros(3)
    world[axis] = position
    index = nib.affines.apply_affine(inverse_affine, world)
    cut = int(np.rint(index[axis]))

    original_slice = np.take(data, cut, axis=axis).T
    keep_slice = np.take(new_mask, cut, axis=axis).T
    retained_slice = np.where(keep_slice, original_slice, 0)

    for row, array in enumerate((original_slice, retained_slice)):
        axes[row, col].imshow(
            array,
            origin="lower",
            cmap="gray",
            vmin=0,
            vmax=vmax,
        )
        axes[row, col].set_title(
            f"{title} | {'Original' if row == 0 else 'Mask applied'}"
        )
        axes[row, col].axis("off")

plt.tight_layout()
plt.show()