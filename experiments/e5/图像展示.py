# import nibabel as nib
# import numpy as np
#
# # 读取完整的 BNA 图谱
# atlas_img = nib.load('example/local\大学\大四下\毕设\code\提取扣带回\BN_Atlas_246_2mm.nii.gz')
# atlas_data = atlas_img.get_fdata()
#
# # 定义你需要同时点亮的 ROI 编号（例如扣带回的 14 个子区）
# target_rois = [175, 176, 177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187, 188]
#
# # 提取目标区域：在图谱矩阵中找到属于这些编号的体素，设为 1，其余设为 0
# mask_data = np.isin(atlas_data, target_rois).astype(int)
#
# # 保存为全新的合并掩膜文件
# new_img = nib.Nifti1Image(mask_data, atlas_img.affine, atlas_img.header)
# nib.save(new_img, 'example/local\大学\大四下\毕设\code\提取扣带回\CG_combined_mask.nii.gz')

# import matplotlib.pyplot as plt
# from nilearn import plotting
#
# mask_path = 'example/local\大学\大四下\毕设\code\提取扣带回\CG_combined_mask.nii.gz'
#
# # display_mode='ortho' 表示显示三个正交切片
# # cut_coords 可以指定切片的中心坐标，如果不填，系统会自动寻找区域的中心
# plotting.plot_roi(mask_path,
#                   display_mode='ortho',
#                   title="Cingulate Gyrus (14 Subregions)",
#                   cmap='Paired') # 可以自定义颜色映射
#
# plt.show()

# import nibabel as nib
# import numpy as np
# from nilearn import plotting, datasets
# import matplotlib.pyplot as plt
#
# # 1. 读取完整的 BNA 图谱
# atlas_img = nib.load('example/local\大学\大四下\毕设\code\提取扣带回\BN_Atlas_246_2mm.nii.gz')
# atlas_data = atlas_img.get_fdata()
#
# # 2. 定义目标 ROI 编号 (扣带回的 14 个子区)
# target_rois = [175, 176, 177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187, 188]
#
# # 3. 构建仅包含扣带回的 NIfTI 图像用于色块填充
# filled_data = np.zeros_like(atlas_data)
# mask = np.isin(atlas_data, target_rois)
# filled_data[mask] = atlas_data[mask]
# filled_img = nib.Nifti1Image(filled_data, atlas_img.affine, atlas_img.header)
#
# # 4. 加载标准 MNI152 脑模板作为背景解剖图
# mni_template = datasets.load_mni152_template()
#
# # 5. [新增] 创建一个尺寸较大的画布 (宽10，高8)，防止图片过小
# fig = plt.figure(figsize=(26, 20))
#
# # 6. 第一层绘制：底层的色块填充
# display = plotting.plot_roi(roi_img=filled_img,
#                             bg_img=mni_template,
#                             display_mode='xz',  # [修改] 'xz' 表示同时显示 x 和 z 切面
#                             cut_coords=[0, 23],  # [修改] 依次传入 x=0 和 z=23 的坐标
#                             cmap='tab20',
#                             draw_cross=False,
#                             black_bg=False,
#                             annotate=False,
#                             colorbar=False,
#                             figure=fig,
#                             title="Cingulate Gyrus Filled & Contoured (x=0, z=23)")
#
# # 7. 第二层绘制：循环为每个子区添加独立边框
# for roi_val in target_rois:
#     roi_mask = (atlas_data == roi_val).astype(int)
#
#     if np.sum(roi_mask) > 0:
#         roi_img = nib.Nifti1Image(roi_mask, atlas_img.affine, atlas_img.header)
#
#         # 叠加黑色边框
#         display.add_contours(roi_img,
#                              levels=[0.5],
#                              colors=['k'],
#                              linewidths=1.0)
#
# plt.show()

'''最终'''
# import nibabel as nib
# import numpy as np
# from nilearn import plotting, datasets
# import matplotlib.pyplot as plt
#
# # 1. 读取完整的 BNA 图谱
# atlas_img = nib.load('example/local\大学\大四下\毕设\code\提取扣带回\BN_Atlas_246_2mm.nii.gz')
# atlas_data = atlas_img.get_fdata()
#
# # 2. [修改] 目标 ROI 编号：仅保留【左半球】的 7 个子区（奇数编号）
# target_rois = [175, 177, 179, 181, 183, 185, 187]
#
# # 脑区标签字典：保留对应的左脑标签
# label_dict = {
#     175: '175 (L_PCC)',
#     177: '177 (L_ACC)',
#     179: '179 (L_ACC)',
#     181: '181 (L_PCC)',
#     183: '183 (L_MCC)',
#     185: '185 (L_PCC)',
#     187: '187 (L_sgACC)'
# }
#
# # 3. 构建仅包含左侧扣带回的 NIfTI 图像用于色块填充
# filled_data = np.zeros_like(atlas_data)
# mask = np.isin(atlas_data, target_rois)
# filled_data[mask] = atlas_data[mask]
# filled_img = nib.Nifti1Image(filled_data, atlas_img.affine, atlas_img.header)
#
# # 4. 加载标准 MNI152 脑模板作为背景解剖图
# mni_template = datasets.load_mni152_template()
#
# # 5. 创建画布
# fig = plt.figure(figsize=(14, 7))
#
# # 6. 第一层绘制：底层的色块填充 (保留 x=0 和 z=23)
# display = plotting.plot_roi(roi_img=filled_img,
#                             bg_img=mni_template,
#                             display_mode='xz',
#                             cut_coords=[0, 23],
#                             cmap='tab20',
#                             draw_cross=False,
#                             black_bg=False,
#                             annotate=False,
#                             colorbar=False,
#                             figure=fig)
#
# # 7. 第二层与第三层绘制：添加黑色描边 & 添加标注线
# for roi_val in target_rois:
#     roi_mask = (atlas_data == roi_val)
#
#     if np.sum(roi_mask) > 0:
#         # --- 绘制黑色轮廓描边 ---
#         roi_img_bin = nib.Nifti1Image(roi_mask.astype(int), atlas_img.affine, atlas_img.header)
#         display.add_contours(roi_img_bin, levels=[0.5], colors=['k'], linewidths=1.0)
#
#         # --- 计算该脑区的 MNI 几何中心坐标 ---
#         coords = np.array(np.where(roi_mask)).T
#         mni_coords = nib.affines.apply_affine(atlas_img.affine, coords)
#         x_mni, y_mni, z_mni = np.mean(mni_coords, axis=0)
#
#         roi_name = label_dict[roi_val]
#
#         # --- 在矢状面 (x=0) 上添加标注 ---
#         if abs(x_mni - 0) < 15:
#             ax_x = display.axes['x'].ax
#             text_y = y_mni + (25 if y_mni > 0 else -25)
#             text_z = z_mni + (20 if z_mni > 10 else -20)
#
#             ax_x.annotate(roi_name,
#                           xy=(y_mni, z_mni),
#                           xytext=(text_y, text_z),
#                           arrowprops=dict(arrowstyle="-|>", color='black', lw=1.2),
#                           bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="black", alpha=0.9),
#                           fontsize=16, ha='center', va='center', zorder=10)
#
#         # --- 在横切面 (z=23) 上添加标注 ---
#         if abs(z_mni - 23) < 15:
#             ax_z = display.axes['z'].ax
#             # 因为只有左脑 (MNI坐标 x < 0)，引线全部统一向左侧外延
#             text_x = x_mni - 30
#             text_y = y_mni + (15 if y_mni > 0 else -15)
#
#             ax_z.annotate(roi_name,
#                           xy=(x_mni, y_mni),
#                           xytext=(text_x, text_y),
#                           arrowprops=dict(arrowstyle="-|>", color='black', lw=1.2),
#                           bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="black", alpha=0.9),
#                           fontsize=16, ha='center', va='center', zorder=10)
#
# plt.show()

'''脑区绘制手动'''
# import nibabel as nib
# import numpy as np
# from nilearn import plotting, datasets
# import matplotlib.pyplot as plt
#
# # 1. 读取完整的 BNA 图谱
# # (路径前加 'r' 防止 Windows 路径中的反斜杠被转义)
# atlas_img = nib.load(r'example/local\大学\大四下\毕设\code\提取扣带回\BN_Atlas_246_2mm.nii.gz')
# atlas_data = atlas_img.get_fdata()
#
# # 2. 目标 ROI 编号：180, 187, 188
# target_rois = [175, 178, 184]
#
# # 脑区标签字典 (奇数为左 L，偶数为右 R)
# label_dict = {
#     175: '175 (L_PCC)',
#     181: '181 (L_PCC)',
#
#     184: '184 (R_MACC)'
# }
#
# # 3. 构建仅包含目标区域的 NIfTI 图像用于色块填充
# filled_data = np.zeros_like(atlas_data)
# mask = np.isin(atlas_data, target_rois)
# filled_data[mask] = atlas_data[mask]
# filled_img = nib.Nifti1Image(filled_data, atlas_img.affine, atlas_img.header)
#
# # 4. 加载标准 MNI152 脑模板作为背景解剖图
# mni_template = datasets.load_mni152_template()
#
# # 5. 创建画布 (拉宽画布以适应两个切面并排显示)
# fig = plt.figure(figsize=(16, 7))
#
# # 6. 第一层绘制：同时显示 x=0 和 z=23 切面
# display = plotting.plot_roi(roi_img=filled_img,
#                             bg_img=mni_template,
#                             display_mode='xz',
#                             cut_coords=[0, 23],
#                             cmap='tab20',
#                             draw_cross=False,
#                             black_bg=False,
#                             annotate=False,
#                             colorbar=False,
#                             figure=fig)
#
# # 7. 第二层与第三层绘制：添加黑色描边 & 添加标注线
# for roi_val in target_rois:
#     roi_mask = (atlas_data == roi_val)
#
#     if np.sum(roi_mask) > 0:
#         # --- 绘制黑色轮廓描边 ---
#         roi_img_bin = nib.Nifti1Image(roi_mask.astype(int), atlas_img.affine, atlas_img.header)
#         display.add_contours(roi_img_bin, levels=[0.5], colors=['k'], linewidths=1.0)
#
#         # --- 计算该脑区的 MNI 几何中心坐标 ---
#         coords = np.array(np.where(roi_mask)).T
#         mni_coords = nib.affines.apply_affine(atlas_img.affine, coords)
#         x_mni, y_mni, z_mni = np.mean(mni_coords, axis=0)
#
#         roi_name = label_dict[roi_val]
#
#         # --- 在矢状面 (x=0) 上添加标注 ---
#         if abs(x_mni - 0) < 15:
#             ax_x = display.axes['x'].ax
#
#             # 动态调整引线方向，防止 187(左) 和 188(右) 在中心切面上标签重叠
#             if roi_val % 2 == 0:  # 偶数右脑，往右上引出
#                 text_y = y_mni + 25
#                 text_z = z_mni + 20
#             else:  # 奇数左脑，往左下引出
#                 text_y = y_mni - 25
#                 text_z = z_mni - 20
#
#             ax_x.annotate(roi_name,
#                           xy=(y_mni, z_mni),
#                           xytext=(text_y, text_z),
#                           arrowprops=dict(arrowstyle="-|>", color='black', lw=1.2),
#                           bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="black", alpha=0.9),
#                           fontsize=14, ha='center', va='center', zorder=10)
#
#         # --- 在横切面 (z=23) 上添加标注 ---
#         if abs(z_mni - 23) < 15:
#             ax_z = display.axes['z'].ax
#
#             # 左脑向左偏，右脑向右偏
#             text_x = x_mni + (30 if x_mni > 0 else -30)
#             text_y = y_mni + (20 if y_mni > 0 else -20)
#
#             ax_z.annotate(roi_name,
#                           xy=(x_mni, y_mni),
#                           xytext=(text_x, text_y),
#                           arrowprops=dict(arrowstyle="-|>", color='black', lw=1.2),
#                           bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="black", alpha=0.9),
#                           fontsize=14, ha='center', va='center', zorder=10)
#
# plt.show()


'''脑区绘制自动，手动在上面'''

import nibabel as nib
import numpy as np
from nilearn import plotting, datasets
import matplotlib.pyplot as plt

# 1. 读取完整的 BNA 图谱
atlas_img = nib.load(
    r'example/project\材料参考\BN_Atlas_246_2mm.nii.gz'
)
atlas_data = atlas_img.get_fdata()

# 2. 完整的14个扣带回脑区列表
# 按照 BNA_subregions.xlsx 整理
# 奇数为左侧 L，偶数为右侧 R
cingulate_regions = {
    175: ('CG_L_7_1', 'L_A23d', 'dorsal area 23'),
    176: ('CG_R_7_1', 'R_A23d', 'dorsal area 23'),

    177: ('CG_L_7_2', 'L_A24rv', 'rostroventral area 24'),
    178: ('CG_R_7_2', 'R_A24rv', 'rostroventral area 24'),

    179: ('CG_L_7_3', 'L_A32p', 'pregenual area 32'),
    180: ('CG_R_7_3', 'R_A32p', 'pregenual area 32'),

    181: ('CG_L_7_4', 'L_A23v', 'ventral area 23'),
    182: ('CG_R_7_4', 'R_A23v', 'ventral area 23'),

    183: ('CG_L_7_5', 'L_A24cd', 'caudodorsal area 24'),
    184: ('CG_R_7_5', 'R_A24cd', 'caudodorsal area 24'),

    185: ('CG_L_7_6', 'L_A23c', 'caudal area 23'),
    186: ('CG_R_7_6', 'R_A23c', 'caudal area 23'),

    187: ('CG_L_7_7', 'L_A32sg', 'subgenual area 32'),
    188: ('CG_R_7_7', 'R_A32sg', 'subgenual area 32'),
}

# 在控制台显示完整列表，便于查询
print('\n扣带回14个脑区编号与名称：')
print('-' * 80)
print(f'{"编号":<8} {"脑区标签":<15} {"亚区名称":<15} 解剖名称')

for roi_id, (region_label, region_name, description) in cingulate_regions.items():
    print(
        f'{roi_id:<10} '
        f'{region_label:<15} '
        f'{region_name:<15} '
        f'{description}'
    )

print('-' * 80)

# ============================================================
# 以后只需要修改这一行，填写想绘制的 BNA 编号
# ============================================================
target_rois = [178, 181, 187]

# 如果要绘制全部14个扣带回区域，使用下面这一行：
# target_rois = list(cingulate_regions.keys())

# 检查输入的编号是否属于扣带回
invalid_rois = [
    roi_id for roi_id in target_rois
    if roi_id not in cingulate_regions
]

if invalid_rois:
    raise ValueError(
        f'以下编号不在扣带回14个脑区列表中：{invalid_rois}。'
        f'请输入175—188之间的编号。'
    )

# 自动生成绘图标注，无需手动修改
label_dict = {
    roi_id: f'{roi_id} ({info[1]})'
    for roi_id, info in cingulate_regions.items()
}

print('\n本次绘制：')
for roi_id in target_rois:
    print(f'{label_dict[roi_id]}：{cingulate_regions[roi_id][2]}')

# 3. 构建仅包含目标区域的 NIfTI 图像用于色块填充
filled_data = np.zeros_like(atlas_data)
mask = np.isin(atlas_data, target_rois)
filled_data[mask] = atlas_data[mask]
filled_img = nib.Nifti1Image(
    filled_data,
    atlas_img.affine,
    atlas_img.header
)

# 4. 加载标准 MNI152 脑模板作为背景解剖图
mni_template = datasets.load_mni152_template()

# 5. 创建画布
fig = plt.figure(figsize=(16, 7))

# 6. 第一层绘制：同时显示 x=0 和 z=23 切面
display = plotting.plot_roi(
    roi_img=filled_img,
    bg_img=mni_template,
    display_mode='xz',
    cut_coords=[0, 23],
    cmap='tab20',
    draw_cross=False,
    black_bg=False,
    annotate=False,
    colorbar=False,
    figure=fig
)

# 7. 第二层与第三层绘制：添加黑色描边和标注线
for roi_val in target_rois:
    roi_mask = (atlas_data == roi_val)

    if np.sum(roi_mask) > 0:
        # 绘制黑色轮廓描边
        roi_img_bin = nib.Nifti1Image(
            roi_mask.astype(int),
            atlas_img.affine,
            atlas_img.header
        )
        display.add_contours(
            roi_img_bin,
            levels=[0.5],
            colors=['k'],
            linewidths=1.0
        )

        # 计算该脑区的 MNI 几何中心坐标
        coords = np.array(np.where(roi_mask)).T
        mni_coords = nib.affines.apply_affine(
            atlas_img.affine,
            coords
        )
        x_mni, y_mni, z_mni = np.mean(mni_coords, axis=0)

        roi_name = label_dict[roi_val]

        # 在矢状面 (x=0) 上添加标注
        if abs(x_mni - 0) < 15:
            ax_x = display.axes['x'].ax

            if roi_val % 2 == 0:
                # 偶数右脑，往右上引出
                text_y = y_mni + 25
                text_z = z_mni + 20
            else:
                # 奇数左脑，往左下引出
                text_y = y_mni - 25
                text_z = z_mni - 20

            ax_x.annotate(
                roi_name,
                xy=(y_mni, z_mni),
                xytext=(text_y, text_z),
                arrowprops=dict(
                    arrowstyle="-|>",
                    color='black',
                    lw=1.2
                ),
                bbox=dict(
                    boxstyle="round,pad=0.3",
                    fc="white",
                    ec="black",
                    alpha=0.9
                ),
                fontsize=14,
                ha='center',
                va='center',
                zorder=10
            )

        # 在横切面 (z=23) 上添加标注
        if abs(z_mni - 23) < 15:
            ax_z = display.axes['z'].ax

            text_x = x_mni + (30 if x_mni > 0 else -30)
            text_y = y_mni + (20 if y_mni > 0 else -20)

            ax_z.annotate(
                roi_name,
                xy=(x_mni, y_mni),
                xytext=(text_x, text_y),
                arrowprops=dict(
                    arrowstyle="-|>",
                    color='black',
                    lw=1.2
                ),
                bbox=dict(
                    boxstyle="round,pad=0.3",
                    fc="white",
                    ec="black",
                    alpha=0.9
                ),
                fontsize=14,
                ha='center',
                va='center',
                zorder=10
            )

plt.show()
'''技术路线'''
# import nibabel as nib
# import numpy as np
# import matplotlib.pyplot as plt
#
# from nilearn import plotting, datasets
# from matplotlib.colors import ListedColormap
# from matplotlib.patches import Patch
#
# # ==================================================
# # 1. 读取完整的 Brainnetome Atlas 246 图谱
# # ==================================================
#
# atlas_path = (
#     r'example/local\大学\大四下\毕设\code'
#     r'\提取扣带回\BN_Atlas_246_2mm.nii.gz'
# )
#
# atlas_img = nib.load(atlas_path)
# atlas_data = np.asarray(atlas_img.dataobj)
#
# # ==================================================
# # 2. 扣带回全部 14 个 ROI
# # 来自 BNA_subregions.xlsx
# # ==================================================
#
# # 左侧扣带回
# left_rois = [
#     175, 177, 179, 181, 183, 185, 187
# ]
#
# # 右侧扣带回
# right_rois = [
#     176, 178, 180, 182, 184, 186, 188
# ]
#
# target_rois = left_rois + right_rois
#
# # 检查图谱中是否存在全部 ROI
# present_rois = set(np.unique(atlas_data).astype(int))
# missing_rois = sorted(
#     set(target_rois) - present_rois
# )
#
# if missing_rois:
#     raise ValueError(
#         f"图谱缺少这些扣带回 ROI: {missing_rois}"
#     )
#
# # ==================================================
# # 3. 构建整个扣带回的二值掩膜
# # ==================================================
#
# left_mask = np.isin(atlas_data, left_rois)
# right_mask = np.isin(atlas_data, right_rois)
#
# whole_mask = left_mask | right_mask
#
# def make_mask_img(mask):
#     return nib.Nifti1Image(
#         mask.astype(np.uint8),
#         atlas_img.affine,
#         atlas_img.header.copy()
#     )
#
# left_img = make_mask_img(left_mask)
# right_img = make_mask_img(right_mask)
# whole_img = make_mask_img(whole_mask)
#
# print("左侧扣带回:", left_rois)
# print("右侧扣带回:", right_rois)
#
# print("左侧体素数:", int(left_mask.sum()))
# print("右侧体素数:", int(right_mask.sum()))
# print("整个扣带回体素数:", int(whole_mask.sum()))
#
# # ==================================================
# # 4. 设置颜色
# # ==================================================
#
# LEFT_COLOR = "#3274A1"       # 蓝色
# RIGHT_COLOR = "#E49B4F"      # 橙色
# OUTLINE_COLOR = "#263238"    # 深灰色轮廓
#
# # 标准 MNI152 解剖背景
# mni_template = datasets.load_mni152_template()
#
# # ==================================================
# # 5. 创建画布：左、右矢状面与横断面
# # ==================================================
#
# fig, axes = plt.subplots(
#     1, 3,
#     figsize=(16, 5),
#     facecolor="white"
# )
#
# views = [
#     ("x", -6, "Left hemisphere (x = -6 mm)"),
#     ("x",  6, "Right hemisphere (x = 6 mm)"),
#     ("z", 25, "Axial view (z = 25 mm)")
# ]
#
# for ax, (view, coord, title) in zip(axes, views):
#
#     # 第一层：绘制标准脑解剖背景
#     display = plotting.plot_anat(
#         anat_img=mni_template,
#         display_mode=view,
#         cut_coords=[coord],
#         axes=ax,
#         figure=fig,
#         black_bg=False,
#         draw_cross=False,
#         annotate=False,
#         dim=0,
#         title=title
#     )
#
#     # 第二层：左侧扣带回蓝色填充
#     display.add_overlay(
#         left_img,
#         cmap=ListedColormap([LEFT_COLOR]),
#         threshold=0.5,
#         alpha=0.88
#     )
#
#     # 第三层：右侧扣带回橙色填充
#     display.add_overlay(
#         right_img,
#         cmap=ListedColormap([RIGHT_COLOR]),
#         threshold=0.5,
#         alpha=0.88
#     )
#
#     # 第四层：整个扣带回轮廓
#     display.add_contours(
#         whole_img,
#         levels=[0.5],
#         colors=[OUTLINE_COLOR],
#         linewidths=0.8
#     )
#
# # ==================================================
# # 6. 设置图例
# # ==================================================
#
# legend_handles = [
#     Patch(
#         facecolor=LEFT_COLOR,
#         edgecolor=OUTLINE_COLOR,
#         label="Left cingulate gyrus"
#     ),
#     Patch(
#         facecolor=RIGHT_COLOR,
#         edgecolor=OUTLINE_COLOR,
#         label="Right cingulate gyrus"
#     )
# ]
#
# fig.legend(
#     handles=legend_handles,
#     loc="lower center",
#     bbox_to_anchor=(0.5, 0.025),
#     ncol=2,
#     frameon=False,
#     fontsize=12
# )
#
# plt.subplots_adjust(
#     left=0.02,
#     right=0.98,
#     top=0.90,
#     bottom=0.16,
#     wspace=0.07
# )
#
# plt.show()
