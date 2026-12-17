# import ants
# import numpy as np
# import os
# import argparse
#
# def reg_run(input_img, out_dir, atlas):
#     print(input_img)
#     image = ants.image_read(input_img)
#     base_name = os.path.basename(input_img)
#
#     imagedenoise = ants.denoise_image(image, ants.get_mask(image))
#     image_n4 = ants.n4_bias_field_correction(imagedenoise)
#
#     out = ants.registration(atlas, image_n4, type_of_transform='SyN')
#     reg_img = out['warpedmovout']
#     ants.image_write(reg_img, os.path.join(out_dir, base_name))
#
# if __name__ == "__main__":
#     atlas_dir = ants.image_read(r'example/server/MNI152_T1_1mm.nii')
#
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--input_img", type=str, required=True)
#     parser.add_argument("--output_dir", type=str, required=True)
#     parser.add_argument("--atlas_dir", type=str, default=atlas_dir, required=False)
#     args = parser.parse_args()
#
#     reg_run(args.input_img, args.output_dir, args.atlas_dir)

import ants
import numpy as np
import os
import argparse


def reg_run(input_img, out_dir, atlas):
    print(f"Processing {input_img}...")
    image = ants.image_read(input_img)
    base_name = os.path.basename(input_img)

    # 图像去噪和N4偏场校正
    imagedenoise = ants.denoise_image(image, ants.get_mask(image))
    image_n4 = ants.n4_bias_field_correction(imagedenoise)

    # 配准操作
    out = ants.registration(atlas, image_n4, type_of_transform='SyN')
    reg_img = out['warpedmovout']

    # 保存配准后的图像
    ants.image_write(reg_img, os.path.join(out_dir, base_name))
    print(f"Registered image saved to {os.path.join(out_dir, base_name)}")


def process_directory(input_dir, out_dir, atlas_dir):
    # 获取文件夹中所有的文件
    files = os.listdir(input_dir)

    # 遍历文件夹，处理每个文件
    for file in files:
        input_img_path = os.path.join(input_dir, file)

        # 只处理图像文件（假设是 .nii 格式，你可以根据需要调整）
        if file.endswith('.nii') or file.endswith('.nii.gz'):
            reg_run(input_img_path, out_dir, atlas_dir)


if __name__ == "__main__":
    # 默认的atlas图像路径
    atlas_dir = ants.image_read(r'example/server/MNI152_T1_1mm.nii')

    # 创建ArgumentParser对象
    parser = argparse.ArgumentParser()

    # 输入的文件夹路径和输出路径
    parser.add_argument("--input_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--atlas_dir", type=str, default=atlas_dir, required=False)

    # 解析命令行参数
    args = parser.parse_args()

    # 处理目录中的所有图像文件
    process_directory(args.input_dir, args.output_dir, args.atlas_dir)
