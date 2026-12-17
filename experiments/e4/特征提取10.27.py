'''扣带回与其他脑区的连接'''
# import glob
# import os
# import numpy as np
# import pandas as pd
#
# # ===============================
# # Step 0: 路径设置
# # ===============================
# input_dir = r"example/data\data_clean\R2SN\T4\T4\R2SN"
# output_dir = r"example/data\data_clean\R2SN\T4\T4_CG\other_R2SN"
#
# os.makedirs(output_dir, exist_ok=True)
# csv_files = glob.glob(os.path.join(input_dir, "*.csv"))
#
# # ===============================
# # Step 1: 定义 ROI 编号 (1-based)
# # ===============================
# # 1. 扣带回 14 个亚区的原始编号：175 ~ 188 (共 14 个)
# cg_rois = np.arange(175, 189)
#
# # 2. 全部 246 个脑区的原始编号：1 ~ 246
# all_rois = np.arange(1, 247)
#
# # 3. 除去扣带回后的脑区编号：1~174 与 189~246 (共 232 个，自动跳过 175~188)
# other_rois = np.setdiff1d(all_rois, cg_rois)
#
# # ===============================
# # Step 2: 转换为 0-based 索引 (用于 Python 矩阵切片)
# # ===============================
# cg_idx = cg_rois - 1
# other_idx = other_rois - 1
#
# # ===============================
# # Step 3: 提取 14 x 232 矩阵并保存
# # ===============================
# for file_path in csv_files:
#     file_name = os.path.basename(file_path)
#
#     # 读取原始 246 x 246 矩阵
#     # 注意：如果你的原始 CSV 带有行列索引或表头，请把 header=None 改为 header=0, index_col=0
#     matrix = pd.read_csv(file_path, header=None).values
#
#     # 使用 np.ix_ 进行二维切片，提取 14 行 x 232 列
#     sub_matrix = matrix[np.ix_(cg_idx, other_idx)]
#
#     # 构建 DataFrame：
#     # 行名 (index) 为 175 ~ 188
#     # 列名 (columns) 为 1 ~ 174, 189 ~ 246
#     df_sub = pd.DataFrame(sub_matrix, index=cg_rois, columns=other_rois)
#
#     # 保存为 CSV
#     output_path = os.path.join(output_dir, file_name)
#     df_sub.to_csv(output_path)
#
# print(f"处理完成！所有 14x232 脑网络矩阵已保存至：{output_dir}")

'''提取海马体与海马体的R2SN'''
# import pandas as pd
# import os
# import glob
# import numpy as np
#
# # 原始文件夹路径
# input_dir = r"example/data\data_clean\R2SN\T4\T4\R2SN"
# output_dir = r"example/data\data_clean\R2SN\T4\T4_H\H_R2SN"
#
# # 确保目标文件夹存在
# os.makedirs(output_dir, exist_ok=True)
#
# # 获取所有CSV文件路径
# csv_files = glob.glob(os.path.join(input_dir, "*.csv"))
#
# # 遍历所有CSV文件
# for input_file in csv_files:
#     file_name = os.path.basename(input_file)
#
#     # 读取原始 CSV 文件（无表头）
#     df = pd.read_csv(input_file, header=None)
#
#     # 提取 175–188 行列（索引 174–187）
#     df_selected = df.iloc[174:187, 174:187]
#
#     # 只保留上三角（含主对角线）
#     upper_tri = np.triu(df_selected.values)
#
#     # 转回 DataFrame
#     df_upper = pd.DataFrame(upper_tri)
#
#     # 输出路径
#     output_file = os.path.join(output_dir, file_name)
#
#     # 保存（无行列名）
#     df_upper.to_csv(output_file, index=False, header=False)
#
#     print(f"文件处理完成，已保存为: {output_file}")
#
# print("所有文件处理完成！")


'''提取扣带回区域radiomics'''
import os
import pandas as pd

# 输入目录和输出目录
input_dir = r"example/data\exter_data\ADNI\radiomics"
output_dir = r"example/data\exter_data\CG\radiomics"

# 获取输入目录下所有CSV文件
csv_files = [f for f in os.listdir(input_dir) if f.endswith('.csv')]

# 遍历所有CSV文件
for csv_file in csv_files:
    # 构建完整的文件路径
    input_file = os.path.join(input_dir, csv_file)
    output_file = os.path.join(output_dir, csv_file)

    # 读取CSV文件
    df = pd.read_csv(input_file)

    # 提取第215到218行，注意行索引是从0开始的，所以是214到187
    extracted_df = df.iloc[174:188]

    # 保存提取后的数据到新文件
    extracted_df.to_csv(output_file, index=False)

    print(f"处理完成：{csv_file}，保存至：{output_file}")