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

'''差异图'''
from collections import Counter
from itertools import combinations
import os
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import ttest_ind
from sklearn.feature_selection import SelectFromModel, VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_predict,
)
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.svm import SVC

os.environ["LOKY_MAX_CPU_COUNT"] = "4"

# ====================== 1. 配置项 ======================
target_classes = ["NC", "MCI", "AD"]
label_map = {"NC": 0, "MCI": 1, "AD": 2}
label_name = "临床诊断"
excel_path = r"example/data\data_nii\特征汇总.xlsx"
centers = ["T2", "T3", "T4"]
nodes = [
    "CG_L_7_1",
    "CG_R_7_1",
    "CG_L_7_2",
    "CG_R_7_2",
    "CG_L_7_3",
    "CG_R_7_3",
    "CG_L_7_4",
    "CG_R_7_4",
    "CG_L_7_5",
    "CG_R_7_5",
    "CG_L_7_6",
    "CG_R_7_6",
    "CG_L_7_7",
    "CG_R_7_7",
]


# ====================== 2. 数据加载函数 (已更新读取方式) ======================
def load_data():
    df = pd.read_excel(excel_path)
    df = df[df[label_name].isin(target_classes)]
    df["subject_id"] = df["subject_id"].astype(str)
    X_rad, X_intra, X_inter, cov, y = [], [], [], [], []

    for _, r in df.iterrows():
        for c in centers:
            base = rf"example/data\data_clean\R2SN\{c}\{c}_CG"
            p_rad = os.path.join(base, "radiomics", f"{r.subject_id}.csv")
            p_in = os.path.join(base, "CG_R2SN", f"{r.subject_id}.csv")
            p_out = os.path.join(base, "other_R2SN", f"{r.subject_id}.csv")

            if all(map(os.path.exists, [p_rad, p_in, p_out])):
                # 1. 读取组学特征
                X_rad.append(pd.read_csv(p_rad).values.flatten())

                # 2. 读取扣带回内部网络 (14 x 14)
                mat = pd.read_csv(p_in).values
                X_intra.append(mat[np.triu_indices_from(mat, 1)])

                # 3. 读取扣带回与其他脑区网络 (14 x 232)
                # 使用 index_col=0 忽略第一列行索引(175~188)，并将 14x232 矩阵展平为一维数组 (长度 3248)
                df3 = pd.read_csv(p_out, index_col=0)
                X_inter.append(df3.values.flatten())

                # 4. 协变量与标签
                cov.append([r["年龄"], 1 if "男" in str(r["性别"]) else 0])
                y.append(label_map[r[label_name]])
                break

    return (
        np.array(X_rad),
        np.array(X_intra),
        np.array(X_inter),
        np.array(cov),
        np.array(y),
        df,
    )


# ====================== 3. 数据加载与特征维度解析 ======================
print("==== 1. 开始加载组学与网络数据 ====")
X1_raw, X2_raw, X3_raw, Xcov_raw, y, df = load_data()

print(f"成功读取样本数: {X1_raw.shape[0]}")
print(f"影像组学总特征维度: {X1_raw.shape[1]}")
print(f"扣带回与外部脑区网络特征维度: {X3_raw.shape[1]}")  # 3248 (14*232)

# 获取组学特征名称（用于 X 轴绘制）
sample_subject = df["subject_id"].iloc[0]
rad_df = None
for c in centers:
    test_path = (
        rf"example/data\data_clean\R2SN\{c}\{c}_CG\radiomics\{sample_subject}.csv"
    )
    if os.path.exists(test_path):
        rad_df = pd.read_csv(test_path)
        break

if rad_df is None:
    raise FileNotFoundError("未找到可用于提取特征列名的 radiomics CSV 文件！")

radiomics_feature_names = list(rad_df.columns)

n_nodes = len(nodes)
total_features = X1_raw.shape[1]
n_rad_features_per_node = total_features // n_nodes
feature_names_list = radiomics_feature_names[:n_rad_features_per_node]


# ====================== 4. 计算显著性矩阵 (0 ~ 15 截断) ======================
def get_significance_matrix(X, y, neg, pos):
    idx_neg = np.where(y == neg)[0]
    idx_pos = np.where(y == pos)[0]
    matrix = np.zeros((n_nodes, n_rad_features_per_node))

    for i in range(n_nodes):
        for j in range(n_rad_features_per_node):
            feat_idx = i * n_rad_features_per_node + j
            _, p = ttest_ind(
                X[idx_neg, feat_idx], X[idx_pos, feat_idx], nan_policy="omit"
            )
            if p > 0 and not np.isnan(p):
                log_p = -np.log10(p)
                matrix[i, j] = min(log_p, 15.0)  # 强制最高截断至 15
            else:
                matrix[i, j] = 0.0
    return matrix


print("==== 2. 计算差异显著性矩阵 ====")
mat_ad_nc = get_significance_matrix(X1_raw, y, 0, 2)
mat_mci_nc = get_significance_matrix(X1_raw, y, 0, 1)
mat_ad_mci = get_significance_matrix(X1_raw, y, 1, 2)

# ====================== 5. 绘制全特征显著性热图 (范围 0-15) ======================
print("==== 3. 开始绘制热图 ====")
plt.rcParams["font.sans-serif"] = ["SimHei"]  # 支持中文
plt.rcParams["axes.unicode_minus"] = False  # 支持负号

fig, axes = plt.subplots(3, 1, figsize=(28, 24))
plt.subplots_adjust(left=0.08, right=0.95, bottom=0.30, top=0.94, hspace=0.4)

comparison_mats = [mat_ad_nc, mat_mci_nc, mat_ad_mci]
titles = ["AD vs. NC", "MCI vs. NC", "AD vs. MCI"]

for i, ax in enumerate(axes):
    sns.heatmap(
        comparison_mats[i],
        ax=ax,
        cmap="hot",
        vmin=0.0,
        vmax=15.0,  # 显式设定颜色区间上限为 15
        cbar_kws={
            "shrink": 0.8,
            "pad": 0.01,
            "fraction": 0.02,
            "label": r"\(-\log_{10}(P)\)",
        },
        yticklabels=nodes,
        xticklabels=False,
    )

    ax.set_title(titles[i], fontsize=22, fontweight="bold", pad=15)
    ax.set_ylabel("扣带回亚区", fontsize=16)
    ax.tick_params(axis="y", labelsize=15, width=2)

# 底部设置 X 轴标签
tick_positions = np.arange(len(feature_names_list)) + 0.5
axes[2].set_xticks(tick_positions)
axes[2].set_xticklabels(
    feature_names_list, rotation=60, ha="right", fontsize=12
)
axes[2].set_xlabel("Radiomics Features", fontsize=18, labelpad=40)

plt.suptitle(
    "Cingulate Gyrus Radiomics Significance Across All Features",
    fontsize=28,
    fontweight="bold",
    y=0.98,
)

plt.show()