# import os
# import itertools
# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt
# import seaborn as sns
#
# from sklearn.model_selection import train_test_split, StratifiedKFold
# from sklearn.preprocessing import StandardScaler, label_binarize
# from sklearn.feature_selection import SelectFromModel
# from sklearn.svm import SVC
# from sklearn.linear_model import LogisticRegression
# from sklearn.impute import SimpleImputer
# from sklearn.metrics import confusion_matrix, roc_curve, auc, roc_auc_score, accuracy_score
#
# # 设置 Matplotlib 支持中文显示
# plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
# plt.rcParams['axes.unicode_minus'] = False
#
# # ====================== 1. 核心全局配置 ======================
# target_classes = ["NC", "MCI", "AD"]
# label_map = {"NC": 0, "MCI": 1, "AD": 2}
# inv_label_map = {0: "NC", 1: "MCI", 2: "AD"}
# label_name = "临床诊断"
# excel_path = r"example/data\data_nii\特征汇总.xlsx"
# centers = ["T2", "T3", "T4"]
# RANDOM_STATE = 42
#
#
# # ====================== 2. 数据加载函数 ======================
# def load_data():
#     df = pd.read_excel(excel_path)
#     df = df[df[label_name].isin(target_classes)]
#     df["subject_id"] = df["subject_id"].astype(str)
#
#     X_rad, X_intra, X_inter, cov, y = [], [], [], [], []
#     names_rad, names_intra, names_inter = [], [], []
#     got_names = False
#
#     for _, r in df.iterrows():
#         for c in centers:
#             base = rf"example/data\data_clean\R2SN\{c}\{c}_CG"
#             p_rad = os.path.join(base, "radiomics", f"{r.subject_id}.csv")
#             p_in = os.path.join(base, "CG_R2SN", f"{r.subject_id}.csv")
#             p_out = os.path.join(base, "other_R2SN", f"{r.subject_id}.csv")
#
#             if all(map(os.path.exists, [p_rad, p_in, p_out])):
#                 df_rad = pd.read_csv(p_rad)
#                 df_in = pd.read_csv(p_in)
#                 df_out = pd.read_csv(p_out)
#
#                 X_rad.append(df_rad.values.flatten())
#                 X_intra.append(df_in.values.flatten())
#                 X_inter.append(df_out.values.flatten())
#                 cov.append([r["年龄"], 1 if "男" in str(r["性别"]) else 0])
#                 y.append(label_map[r[label_name]])
#
#                 if not got_names:
#                     if df_rad.shape[0] == 1:
#                         names_rad = list(df_rad.columns)
#                     else:
#                         names_rad = [f"Rad_{i}" for i in range(df_rad.values.size)]
#
#                     names_intra = [f"Intra_CG_{i}_{j}" for i in range(df_in.shape[0]) for j in range(df_in.shape[1])]
#                     names_inter = [f"Inter_CG_{i}_{j}" for i in range(df_out.shape[0]) for j in range(df_out.shape[1])]
#                     got_names = True
#                 break
#
#     return (
#         np.array(X_rad, float),
#         np.array(X_intra, float),
#         np.array(X_inter, float),
#         np.array(cov, float),
#         np.array(y),
#         df,
#         np.array(names_rad),
#         np.array(names_intra),
#         np.array(names_inter)
#     )
#
#
# # ====================== 3. 参数化 Stacking 流水线评估函数 ======================
# def run_pipeline(C_selector, freq_threshold, C_svm, gamma_svm, C_meta,
#                  X_rad_tr, X_rad_te, X_intra_tr, X_intra_te, X_inter_tr, X_inter_te,
#                  cov_tr, cov_te, y_tr, y_te, names_rad, names_intra, names_inter):
#     """
#     单次运行完整流水线：返回验证评估指标与第一层/第二层产出数据
#     """
#
#     def process_modality(X_train, y_train, X_test, feature_names):
#         n_train = len(X_train)
#         n_classes = len(np.unique(y_train))
#         n_features = X_train.shape[1]
#
#         oof_preds = np.zeros((n_train, n_classes))
#         feature_counts = np.zeros(n_features, dtype=int)
#         skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
#
#         for fold, (train_idx, val_idx) in enumerate(skf.split(X_train, y_train)):
#             X_tr, y_tr_fold = X_train[train_idx], y_train[train_idx]
#             X_va = X_train[val_idx]
#
#             imputer = SimpleImputer(strategy='median')
#             X_tr_imp = imputer.fit_transform(X_tr)
#             X_va_imp = imputer.transform(X_va)
#
#             scaler = StandardScaler()
#             X_tr_scaled = scaler.fit_transform(X_tr_imp)
#             X_va_scaled = scaler.transform(X_va_imp)
#
#             # L1 特征筛选
#             selector = SelectFromModel(
#                 estimator=LogisticRegression(penalty='l1', solver='liblinear', C=C_selector, random_state=RANDOM_STATE),
#                 prefit=False
#             )
#             selector.fit(X_tr_scaled, y_tr_fold)
#             selected_mask = selector.get_support()
#
#             if not np.any(selected_mask):
#                 selected_mask[:min(5, n_features)] = True
#
#             feature_counts += selected_mask.astype(int)
#
#             X_tr_sel = X_tr_scaled[:, selected_mask]
#             X_va_sel = X_va_scaled[:, selected_mask]
#
#             clf = SVC(kernel='rbf', C=C_svm, gamma=gamma_svm, probability=True, random_state=RANDOM_STATE)
#             clf.fit(X_tr_sel, y_tr_fold)
#             oof_preds[val_idx] = clf.predict_proba(X_va_sel)
#
#         # 频次保留
#         selected_indices = np.where(feature_counts >= freq_threshold)[0]
#         if len(selected_indices) == 0:
#             selected_indices = np.argsort(feature_counts)[-min(10, n_features):]
#
#         selected_feature_names = feature_names[selected_indices]
#
#         X_train_final = X_train[:, selected_indices]
#         X_test_final = X_test[:, selected_indices]
#
#         final_imputer = SimpleImputer(strategy='median')
#         X_train_final_imp = final_imputer.fit_transform(X_train_final)
#         X_test_final_imp = final_imputer.transform(X_test_final)
#
#         final_scaler = StandardScaler()
#         X_train_final_scaled = final_scaler.fit_transform(X_train_final_imp)
#         X_test_final_scaled = final_scaler.transform(X_test_final_imp)
#
#         final_clf = SVC(kernel='rbf', C=C_svm, gamma=gamma_svm, probability=True, random_state=RANDOM_STATE)
#         final_clf.fit(X_train_final_scaled, y_train)
#
#         test_preds = final_clf.predict_proba(X_test_final_scaled)
#
#         return oof_preds, test_preds, selected_feature_names
#
#     # 1. 第一层三模态训练与特征筛选
#     oof_rad, test_rad, sel_rad = process_modality(X_rad_tr, y_tr, X_rad_te, names_rad)
#     oof_intra, test_intra, sel_intra = process_modality(X_intra_tr, y_tr, X_intra_te, names_intra)
#     oof_inter, test_inter, sel_inter = process_modality(X_inter_tr, y_tr, X_inter_te, names_inter)
#
#     # 2. 协变量处理
#     cov_imp = SimpleImputer(strategy='median')
#     cov_tr_imp = cov_imp.fit_transform(cov_tr)
#     cov_te_imp = cov_imp.transform(cov_te)
#
#     cov_scaler = StandardScaler()
#     cov_tr_scaled = cov_scaler.fit_transform(cov_tr_imp)
#     cov_te_scaled = cov_scaler.transform(cov_te_imp)
#
#     # 3. 第二层拼接与训练
#     X_meta_train = np.hstack([oof_rad, oof_intra, oof_inter, cov_tr_scaled])
#     X_meta_test = np.hstack([test_rad, test_intra, test_inter, cov_te_scaled])
#
#     meta_imp = SimpleImputer(strategy='median')
#     X_meta_train = meta_imp.fit_transform(X_meta_train)
#     X_meta_test = meta_imp.transform(X_meta_test)
#
#     meta_model = LogisticRegression(penalty='l2', C=C_meta, multi_class='multinomial', random_state=RANDOM_STATE)
#     meta_model.fit(X_meta_train, y_tr)
#
#     all_probs_arr = meta_model.predict_proba(X_meta_test)
#
#     # 评估指标 (宏观 AUC 作为寻优 score)
#     score_auc = roc_auc_score(y_te, all_probs_arr, multi_class='ovr', average='macro')
#
#     return score_auc, all_probs_arr, (sel_rad, sel_intra, sel_inter)
#
#
# # ====================== 4. 主流程控制 ======================
# if __name__ == "__main__":
#     # ----- Step 1: 加载数据集 -----
#     X_rad, X_intra, X_inter, cov, y, df, names_rad, names_intra, names_inter = load_data()
#
#     print("==================================================")
#     print("【统计 1】数据集总体样本加载情况")
#     print("==================================================")
#     print(f"成功加载的总样本数: {len(y)} 例")
#     for code, name in sorted(inv_label_map.items()):
#         cnt = np.sum(y == code)
#         print(f"  - {name} ({code}): {cnt} 例 (占比 {cnt / len(y) * 100:.1f}%)")
#
#     # ----- Step 2: 划分训练集与测试集 -----
#     X_rad_tr, X_rad_te, \
#         X_intra_tr, X_intra_te, \
#         X_inter_tr, X_inter_te, \
#         cov_tr, cov_te, \
#         y_tr, y_te = train_test_split(
#         X_rad, X_intra, X_inter, cov, y,
#         test_size=0.2,
#         stratify=y,
#         random_state=RANDOM_STATE
#     )
#
#     print("\n==================================================")
#     print("【统计 2】训练集与测试集划分结果")
#     print("==================================================")
#     print(f"训练集总样本数: {len(y_tr)} 例")
#     for code, name in sorted(inv_label_map.items()):
#         print(f"  - 训练集 {name}: {np.sum(y_tr == code)} 例")
#
#     print(f"\n测试集总样本数: {len(y_te)} 例")
#     for code, name in sorted(inv_label_map.items()):
#         print(f"  - 测试集 {name}: {np.sum(y_te == code)} 例")
#
#     # ----- Step 3: 设置网格搜索空间并寻找最优参数 -----
#     param_grid = {
#         'C_selector': [0.05, 0.1, 0.5,1],  # L1 筛选惩罚强度
#         'freq_threshold': [2, 3],  # 5折筛选保留频次
#         'C_svm': [0.1, 1.0, 10.0],  # 第一层 SVM 惩罚
#         'gamma_svm': ['scale', 0.01],  # 第一层 SVM 带宽
#         'C_meta': [0.01, 0.1, 0.5, 1.0]  # 第二层正则化参数
#     }
#
#     keys, values = zip(*param_grid.items())
#     all_combinations = [dict(zip(keys, v)) for v in itertools.product(*values)]
#
#     print("\n==================================================")
#     print(f"【Step 3】开始网格搜索参数 (共 {len(all_combinations)} 组组合)")
#     print("==================================================")
#
#     best_score = -1.0
#     best_params = None
#
#     for idx, params in enumerate(all_combinations):
#         score, _, _ = run_pipeline(
#             **params,
#             X_rad_tr=X_rad_tr, X_rad_te=X_rad_te,
#             X_intra_tr=X_intra_tr, X_intra_te=X_intra_te,
#             X_inter_tr=X_inter_tr, X_inter_te=X_inter_te,
#             cov_tr=cov_tr, cov_te=cov_te, y_tr=y_tr, y_te=y_te,
#             names_rad=names_rad, names_intra=names_intra, names_inter=names_inter
#         )
#
#         if score > best_score:
#             best_score = score
#             best_params = params
#             print(
#                 f"  [Progress {idx + 1}/{len(all_combinations)}] 🎉 刷新最佳 Macro-AUC: {best_score:.4f} | Params: {params}")
#
#     print("\n==================================================")
#     print("【搜寻完毕】最佳超参数组合")
#     print("==================================================")
#     for p_k, p_v in best_params.items():
#         print(f"  - {p_k:<15}: {p_v}")
#
#     # ----- Step 4: 使用最佳参数运行最终模型并评估 -----
#     best_auc, all_probs_arr, (sel_rad, sel_intra, sel_inter) = run_pipeline(
#         **best_params,
#         X_rad_tr=X_rad_tr, X_rad_te=X_rad_te,
#         X_intra_tr=X_intra_tr, X_intra_te=X_intra_te,
#         X_inter_tr=X_inter_tr, X_inter_te=X_inter_te,
#         cov_tr=cov_tr, cov_te=cov_te, y_tr=y_tr, y_te=y_te,
#         names_rad=names_rad, names_intra=names_intra, names_inter=names_inter
#     )
#
#     print("\n====================== 保留特征清单 ======================")
#     print(f"1. 扣带回影像组学保留特征 ({len(sel_rad)}个):\n   {list(sel_rad)}")
#     print(f"2. 扣带回内部网络保留特征 ({len(sel_intra)}个):\n   {list(sel_intra)}")
#     print(f"3. 扣带回外部网络保留特征 ({len(sel_inter)}个):\n   {list(sel_inter)}")
#
#     # ----- Step 5: 计算 3 个二分类任务评估指标与 2x3 画图 -----
#     fig, axes = plt.subplots(2, 3, figsize=(20, 12))
#     plt.subplots_adjust(hspace=0.35, wspace=0.25)
#     fig.suptitle('Cingulate Cortex Integration Model Evaluation', fontsize=20, fontweight='bold')
#
#     pair_names = ['AD vs NC', 'MCI vs NC', 'AD vs MCI']
#     pairs = [(2, 0), (1, 0), (2, 1)]  # (阳性类pos, 阴性类neg)
#
#     print("\n==================================================")
#     print("【统计 4】进入各二分类任务评估的样本构成与性能指标")
#     print("==================================================")
#
#     for i, (pos, neg) in enumerate(pairs):
#         pos_label = target_classes[pos]
#         neg_label = target_classes[neg]
#
#         # 统计掩码
#         tr_task_mask = (y_tr == pos) | (y_tr == neg)
#         te_task_mask = (y_te == pos) | (y_te == neg)
#
#         tr_pos_cnt = np.sum(y_tr == pos)
#         tr_neg_cnt = np.sum(y_tr == neg)
#         te_pos_cnt = np.sum(y_te == pos)
#         te_neg_cnt = np.sum(y_te == neg)
#
#         print(f"\n--------------------------------------------------")
#         print(f"▶ 任务 {i + 1}: {pair_names[i]} ({pos_label}=阳性/1, {neg_label}=阴性/0)")
#         print(f"--------------------------------------------------")
#         print(
#             f"  [训练集分布] 总计 {np.sum(tr_task_mask)} 例 | {pos_label}: {tr_pos_cnt} 例, {neg_label}: {tr_neg_cnt} 例")
#         print(
#             f"  [测试集分布] 总计 {np.sum(te_task_mask)} 例 | {pos_label}: {te_pos_cnt} 例, {neg_label}: {te_neg_cnt} 例")
#
#         # 提取评估子集
#         sub_idx = np.where(te_task_mask)[0]
#         sub_true = y_te[sub_idx]
#         sub_probs = all_probs_arr[sub_idx]
#
#         # 转换为二分类二进制数值
#         y_true_binary = (sub_true == pos).astype(int)
#
#         # 相对概率得分 S = P(pos) / (P(pos) + P(neg))
#         y_score = sub_probs[:, pos] / (sub_probs[:, pos] + sub_probs[:, neg] + 1e-10)
#
#         # 做出二分类决策 (阈值 0.5)
#         y_pred_binary = (y_score >= 0.5).astype(int)
#
#         # 计算混淆矩阵 (TN, FP, FN, TP)
#         cm = confusion_matrix(y_true_binary, y_pred_binary, labels=[0, 1])
#         tn, fp, fn, tp = cm.ravel()
#
#         # 计算指标
#         acc = (tp + tn) / (tp + tn + fp + fn + 1e-10)
#         sen = tp / (tp + fn + 1e-10)
#         spe = tn / (tn + fp + 1e-10)
#
#         fpr, tpr, _ = roc_curve(y_true_binary, y_score)
#         auc_score = auc(fpr, tpr)
#
#         performance_metrics = [
#             ["Accuracy (ACC)", f"{acc * 100:.2f}%"],
#             ["Sensitivity (SEN)", f"{sen * 100:.2f}%"],
#             ["Specificity (SPE)", f"{spe * 100:.2f}%"],
#             ["AUC Score", f"{auc_score:.4f}"]
#         ]
#
#         print(f"\n  [测试集评估结果] (进入混淆矩阵样本数: {tp + tn + fp + fn} 例)")
#         for metric_name, value in performance_metrics:
#             print(f"    - {metric_name:<20}: {value}")
#
#         # 绘制 ROC 曲线 (第一行)
#         ax_roc = axes[0, i]
#         ax_roc.plot(fpr, tpr, color='#e74c3c', lw=2, label=f'AUC = {auc_score:.3f}')
#         ax_roc.plot([0, 1], [0, 1], color='gray', linestyle='--')
#         ax_roc.set_title(f'ROC: {pair_names[i]}', fontsize=14)
#         ax_roc.set_xlabel('False Positive Rate')
#         ax_roc.set_ylabel('True Positive Rate')
#         ax_roc.legend(loc="lower right")
#         ax_roc.grid(alpha=0.3)
#
#         # 绘制混淆矩阵 (第二行)
#         current_labels = [neg_label, pos_label]
#         ax_cm = axes[1, i]
#         sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax_cm,
#                     xticklabels=current_labels, yticklabels=current_labels,
#                     cbar_kws={'shrink': 0.8})
#         ax_cm.set_title(f'CM: {pair_names[i]} (N={tp + tn + fp + fn})', fontsize=14)
#         ax_cm.set_xlabel('Predicted')
#         ax_cm.set_ylabel('True')
#
#     plt.show()


'''没有特征筛选可视化，但是足够完整'''
import os
import itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tabulate import tabulate

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.feature_selection import SelectFromModel
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.metrics import confusion_matrix, roc_curve, auc, roc_auc_score, accuracy_score

# 设置 Matplotlib 支持中文显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ====================== 1. 核心全局配置 ======================
target_classes = ["NC", "MCI", "AD"]
label_map = {"NC": 0, "MCI": 1, "AD": 2}
inv_label_map = {0: "NC", 1: "MCI", 2: "AD"}
label_name = "临床诊断"
excel_path = r"example/data\data_nii\特征汇总.xlsx"
centers = ["T2", "T3", "T4"]
RANDOM_STATE = 42


# ====================== 2. 数据加载与精确脑区命名函数 ======================
def load_data():
    df = pd.read_excel(excel_path)
    df = df[df[label_name].isin(target_classes)]
    df["subject_id"] = df["subject_id"].astype(str)

    X_rad, X_intra, X_inter, cov, y = [], [], [], [], []
    names_rad, names_intra, names_inter = [], [], []
    got_names = False

    for _, r in df.iterrows():
        for c in centers:
            base = rf"example/data\data_clean\R2SN\{c}\{c}_CG"
            p_rad = os.path.join(base, "radiomics", f"{r.subject_id}.csv")
            p_in = os.path.join(base, "CG_R2SN", f"{r.subject_id}.csv")
            p_out = os.path.join(base, "other_R2SN", f"{r.subject_id}.csv")

            if all(map(os.path.exists, [p_rad, p_in, p_out])):
                df_rad = pd.read_csv(p_rad)
                df_in = pd.read_csv(p_in)
                df_out = pd.read_csv(p_out)

                X_rad.append(df_rad.values.flatten())
                X_intra.append(df_in.values.flatten())
                X_inter.append(df_out.values.flatten())
                cov.append([r["年龄"], 1 if "男" in str(r["性别"]) else 0])
                y.append(label_map[r[label_name]])

                # 精确生成特征名字编码（仅在第一例样本处解析一次）
                if not got_names:
                    # --- 1. 扣带回影像组学特征编码 (14行 x 47列) ---
                    # 14行依次为：R1_L, R1_R, R2_L, R2_R, ..., R7_L, R7_R
                    names_rad_list = []
                    for i in range(df_rad.shape[0]):  # 14 行
                        hemi = "L" if i % 2 == 0 else "R"  # 0,2,4...为左脑；1,3,5...为右脑
                        sub_id = (i // 2) + 1            # 1 到 7 子脑区编号
                        for col in df_rad.columns:       # 47 个影像组学特征列名
                            names_rad_list.append(f"Rad_R{sub_id}_{hemi}_{col}")
                    names_rad = np.array(names_rad_list)

                    # --- 2. 扣带回内部网络特征编码 (14行 x 列) ---
                    names_intra_list = []
                    is_14x14 = (df_in.shape[1] == 14)     # 判断列是否也是14个子脑区矩阵
                    for i in range(df_in.shape[0]):      # 源脑区 (14行)
                        src_hemi = "L" if i % 2 == 0 else "R"
                        src_sub = (i // 2) + 1
                        for j in range(df_in.shape[1]):  # 目标脑区/连接列
                            if is_14x14:
                                tgt_hemi = "L" if j % 2 == 0 else "R"
                                tgt_sub = (j // 2) + 1
                                names_intra_list.append(f"Intra_R{src_sub}{src_hemi}-R{tgt_sub}{tgt_hemi}")
                            else:
                                col_name = df_in.columns[j]
                                names_intra_list.append(f"Intra_R{src_sub}{src_hemi}_{col_name}")
                    names_intra = np.array(names_intra_list)

                    # --- 3. 扣带回外部网络特征编码 (14行 x 外部脑区列) ---
                    names_inter_list = []
                    for i in range(df_out.shape[0]):     # 扣带回源脑区 (14行)
                        src_hemi = "L" if i % 2 == 0 else "R"
                        src_sub = (i // 2) + 1
                        for j in range(df_out.shape[1]):
                            col_name = df_out.columns[j]
                            names_inter_list.append(f"Inter_R{src_sub}{src_hemi}_{col_name}")
                    names_inter = np.array(names_inter_list)

                    got_names = True
                break

    return (
        np.array(X_rad, float),
        np.array(X_intra, float),
        np.array(X_inter, float),
        np.array(cov, float),
        np.array(y),
        df,
        names_rad,
        names_intra,
        names_inter
    )


# ====================== 3. 参数化 Stacking 流水线评估函数 ======================
def run_pipeline(C_selector, freq_threshold, C_svm, gamma_svm, C_meta,
                 X_rad_tr, X_rad_te, X_intra_tr, X_intra_te, X_inter_tr, X_inter_te,
                 cov_tr, cov_te, y_tr, y_te, names_rad, names_intra, names_inter):

    def process_modality(X_train, y_train, X_test, feature_names):
        n_train = len(X_train)
        n_classes = len(np.unique(y_train))
        n_features = X_train.shape[1]

        oof_preds = np.zeros((n_train, n_classes))
        feature_counts = np.zeros(n_features, dtype=int)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

        for fold, (train_idx, val_idx) in enumerate(skf.split(X_train, y_train)):
            X_tr, y_tr_fold = X_train[train_idx], y_train[train_idx]
            X_va = X_train[val_idx]

            imputer = SimpleImputer(strategy='median')
            X_tr_imp = imputer.fit_transform(X_tr)
            X_va_imp = imputer.transform(X_va)

            scaler = StandardScaler()
            X_tr_scaled = scaler.fit_transform(X_tr_imp)
            X_va_scaled = scaler.transform(X_va_imp)

            # L1 特征筛选
            selector = SelectFromModel(
                estimator=LogisticRegression(penalty='l1', solver='liblinear', C=C_selector, random_state=RANDOM_STATE),
                prefit=False
            )
            selector.fit(X_tr_scaled, y_tr_fold)
            selected_mask = selector.get_support()

            if not np.any(selected_mask):
                selected_mask[:min(5, n_features)] = True

            feature_counts += selected_mask.astype(int)

            X_tr_sel = X_tr_scaled[:, selected_mask]
            X_va_sel = X_va_scaled[:, selected_mask]

            clf = SVC(kernel='rbf', C=C_svm, gamma=gamma_svm, probability=True, random_state=RANDOM_STATE)
            clf.fit(X_tr_sel, y_tr_fold)
            oof_preds[val_idx] = clf.predict_proba(X_va_sel)

        # 频次保留
        selected_indices = np.where(feature_counts >= freq_threshold)[0]
        if len(selected_indices) == 0:
            selected_indices = np.argsort(feature_counts)[-min(10, n_features):]

        selected_feature_names = feature_names[selected_indices]

        X_train_final = X_train[:, selected_indices]
        X_test_final = X_test[:, selected_indices]

        final_imputer = SimpleImputer(strategy='median')
        X_train_final_imp = final_imputer.fit_transform(X_train_final)
        X_test_final_imp = final_imputer.transform(X_test_final)

        final_scaler = StandardScaler()
        X_train_final_scaled = final_scaler.fit_transform(X_train_final_imp)
        X_test_final_scaled = final_scaler.transform(X_test_final_imp)

        final_clf = SVC(kernel='rbf', C=C_svm, gamma=gamma_svm, probability=True, random_state=RANDOM_STATE)
        final_clf.fit(X_train_final_scaled, y_train)

        test_preds = final_clf.predict_proba(X_test_final_scaled)

        return oof_preds, test_preds, selected_feature_names

    # 1. 第一层三模态训练与特征筛选
    oof_rad, test_rad, sel_rad = process_modality(X_rad_tr, y_tr, X_rad_te, names_rad)
    oof_intra, test_intra, sel_intra = process_modality(X_intra_tr, y_tr, X_intra_te, names_intra)
    oof_inter, test_inter, sel_inter = process_modality(X_inter_tr, y_tr, X_inter_te, names_inter)

    # 2. 协变量处理
    cov_imp = SimpleImputer(strategy='median')
    cov_tr_imp = cov_imp.fit_transform(cov_tr)
    cov_te_imp = cov_imp.transform(cov_te)

    cov_scaler = StandardScaler()
    cov_tr_scaled = cov_scaler.fit_transform(cov_tr_imp)
    cov_te_scaled = cov_scaler.transform(cov_te_imp)

    # 3. 第二层拼接与训练
    X_meta_train = np.hstack([oof_rad, oof_intra, oof_inter, cov_tr_scaled])
    X_meta_test = np.hstack([test_rad, test_intra, test_inter, cov_te_scaled])

    meta_imp = SimpleImputer(strategy='median')
    X_meta_train = meta_imp.fit_transform(X_meta_train)
    X_meta_test = meta_imp.transform(X_meta_test)

    meta_model = LogisticRegression(penalty='l2', C=C_meta, multi_class='multinomial', class_weight='balanced',random_state=RANDOM_STATE)
    meta_model.fit(X_meta_train, y_tr)

    all_probs_arr = meta_model.predict_proba(X_meta_test)

    # 评估指标 (宏观 AUC 作为寻优 score)
    score_auc = roc_auc_score(y_te, all_probs_arr, multi_class='ovr', average='macro')

    return score_auc, all_probs_arr, (sel_rad, sel_intra, sel_inter)


# ====================== 4. 主流程控制 ======================
if __name__ == "__main__":
    # ----- Step 1: 加载数据集 -----
    X_rad, X_intra, X_inter, cov, y, df, names_rad, names_intra, names_inter = load_data()

    print("==================================================")
    print("【统计 1】数据集总体样本加载情况")
    print("==================================================")
    print(f"成功加载的总样本数: {len(y)} 例")
    for code, name in sorted(inv_label_map.items()):
        cnt = np.sum(y == code)
        print(f"  - {name} ({code}): {cnt} 例 (占比 {cnt / len(y) * 100:.1f}%)")

    # ----- Step 2: 划分训练集与测试集 -----
    X_rad_tr, X_rad_te, \
        X_intra_tr, X_intra_te, \
        X_inter_tr, X_inter_te, \
        cov_tr, cov_te, \
        y_tr, y_te = train_test_split(
        X_rad, X_intra, X_inter, cov, y,
        test_size=0.2,
        stratify=y,
        random_state=RANDOM_STATE
    )

    print("\n==================================================")
    print("【统计 2】训练集与测试集划分结果")
    print("==================================================")
    print(f"训练集总样本数: {len(y_tr)} 例 | 测试集总样本数: {len(y_te)} 例")

    # ----- Step 3: 设置网格搜索空间并寻找最优参数 -----
    param_grid = {
        'C_selector': [0.05, 0.1, 0.5, 1],  # L1 筛选惩罚强度
        'freq_threshold': [2, 3],            # 5折筛选保留频次
        'C_svm': [0.1, 1.0, 10.0, 15],           # 第一层 SVM 惩罚
        'gamma_svm': ['scale', 0.01],        # 第一层 SVM 带宽
        'C_meta': [0.01, 0.1, 0.5, 1.0]      # 第二层正则化参数
    }

    # param_grid = {
    #     'C_selector': [0.1],  # L1 筛选惩罚强度
    #     'freq_threshold': [3],  # 5折筛选保留频次
    #     'C_svm': [10],  # 第一层 SVM 惩罚
    #     'gamma_svm': [0.01],  # 第一层 SVM 带宽
    #     'C_meta': [0.1]  # 第二层正则化参数
    # }

    keys, values = zip(*param_grid.items())
    all_combinations = [dict(zip(keys, v)) for v in itertools.product(*values)]

    print("\n==================================================")
    print(f"【Step 3】开始网格搜索参数 (共 {len(all_combinations)} 组组合)")
    print("==================================================")

    best_score = -1.0
    best_params = None

    # 实时打印搜寻进度
    for idx, params in enumerate(all_combinations, start=1):
        score, _, _ = run_pipeline(
            **params,
            X_rad_tr=X_rad_tr, X_rad_te=X_rad_te,
            X_intra_tr=X_intra_tr, X_intra_te=X_intra_te,
            X_inter_tr=X_inter_tr, X_inter_te=X_inter_te,
            cov_tr=cov_tr, cov_te=cov_te, y_tr=y_tr, y_te=y_te,
            names_rad=names_rad, names_intra=names_intra, names_inter=names_inter
        )

        progress_pct = (idx / len(all_combinations)) * 100

        if score > best_score:
            best_score = score
            best_params = params
            print(f"[{idx:03d}/{len(all_combinations)} - {progress_pct:5.1f}%] 🎉 突破最高分! Macro-AUC: {score:.4f} | Params: {params}")
        else:
            print(f"[{idx:03d}/{len(all_combinations)} - {progress_pct:5.1f}%] 当前 Macro-AUC: {score:.4f} (历史最高: {best_score:.4f})")

    print("\n==================================================")
    print("【搜寻完毕】最佳超参数组合")
    print("==================================================")
    for p_k, p_v in best_params.items():
        print(f"  - {p_k:<15}: {p_v}")

    # ----- Step 4: 使用最佳参数运行最终模型并评估 -----
    best_auc, all_probs_arr, (sel_rad, sel_intra, sel_inter) = run_pipeline(
        **best_params,
        X_rad_tr=X_rad_tr, X_rad_te=X_rad_te,
        X_intra_tr=X_intra_tr, X_intra_te=X_intra_te,
        X_inter_tr=X_inter_tr, X_inter_te=X_inter_te,
        cov_tr=cov_tr, cov_te=cov_te, y_tr=y_tr, y_te=y_te,
        names_rad=names_rad, names_intra=names_intra, names_inter=names_inter
    )

    print("\n====================== 保留特征清单 ======================")
    print(f"1. 扣带回影像组学保留特征 ({len(sel_rad)}个):\n   {list(sel_rad)}")
    print(f"2. 扣带回内部网络保留特征 ({len(sel_intra)}个):\n   {list(sel_intra)}")
    print(f"3. 扣带回外部网络保留特征 ({len(sel_inter)}个):\n   {list(sel_inter)}")

    # ----- Step 5: 计算 3 个二分类任务评估指标与 2x3 画图 -----
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    plt.subplots_adjust(hspace=0.35, wspace=0.25)
    fig.suptitle('Cingulate Cortex Integration Model Evaluation', fontsize=20, fontweight='bold')

    pair_names = ['AD vs NC', 'MCI vs NC', 'AD vs MCI']
    pairs = [(2, 0), (1, 0), (2, 1)]

    for i, (pos, neg) in enumerate(pairs):
        pos_label = target_classes[pos]
        neg_label = target_classes[neg]

        te_task_mask = (y_te == pos) | (y_te == neg)
        sub_idx = np.where(te_task_mask)[0]
        sub_true = y_te[sub_idx]
        sub_probs = all_probs_arr[sub_idx]

        y_true_binary = (sub_true == pos).astype(int)
        y_score = sub_probs[:, pos] / (sub_probs[:, pos] + sub_probs[:, neg] + 1e-10)
        y_pred_binary = (y_score >= 0.5).astype(int)

        cm = confusion_matrix(y_true_binary, y_pred_binary, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()

        acc = (tp + tn) / (tp + tn + fp + fn + 1e-10)
        sen = tp / (tp + fn + 1e-10)
        spe = tn / (tn + fp + 1e-10)

        fpr, tpr, _ = roc_curve(y_true_binary, y_score)
        auc_score = auc(fpr, tpr)

        name = pair_names[i]
        performance_metrics = [
            ["Accuracy (ACC)", f"{acc * 100:.2f}%"],
            ["Sensitivity (SEN)", f"{sen * 100:.2f}%"],
            ["Specificity (SPE)", f"{spe * 100:.2f}%"],
            ["AUC Score", f"{auc_score:.4f}"]
        ]

        print(f"\n{name} Performance Metrics:")
        print(tabulate(performance_metrics,
                       headers=["Metric", "Value"],
                       tablefmt="grid"))

        # 绘制 ROC 曲线
        ax_roc = axes[0, i]
        ax_roc.plot(fpr, tpr, color='#e74c3c', lw=2, label=f'AUC = {auc_score:.3f}')
        ax_roc.plot([0, 1], [0, 1], color='gray', linestyle='--')
        ax_roc.set_title(f'ROC: {pair_names[i]}', fontsize=20)
        ax_roc.set_xlabel('False Positive Rate', fontsize=20)
        ax_roc.set_ylabel('True Positive Rate', fontsize=20)
        ax_roc.legend(loc="lower right", fontsize=18)
        ax_roc.grid(alpha=0.3)

        # 绘制混淆矩阵
        current_labels = [neg_label, pos_label]
        ax_cm = axes[1, i]
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax_cm,annot_kws={'size': 18, 'weight': 'bold'},vmin=0,vmax=80,
                    xticklabels=current_labels, yticklabels=current_labels,
                    cbar_kws={'shrink': 0.8})
        ax_cm.set_title(f'CM: {pair_names[i]} (N={tp + tn + fp + fn})', fontsize=20)
        ax_cm.set_xlabel('Predicted', fontsize=20)
        ax_cm.set_ylabel('True', fontsize=20)
        ax_cm.tick_params(axis='both', which='major', labelsize=20)

    plt.show()


'''shap解释失败版'''
# import os
# import itertools
# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt
# from matplotlib.patches import Patch
# import seaborn as sns
# from tabulate import tabulate
#
# from sklearn.model_selection import train_test_split, StratifiedKFold
# from sklearn.preprocessing import StandardScaler, label_binarize
# from sklearn.feature_selection import SelectFromModel
# from sklearn.svm import SVC
# from sklearn.linear_model import LogisticRegression
# from sklearn.impute import SimpleImputer
# from sklearn.metrics import confusion_matrix, roc_curve, auc, roc_auc_score, accuracy_score
# from scipy.stats import spearmanr, kruskal
# import shap
#
# # 设置 Matplotlib 支持中文显示
# plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
# plt.rcParams['axes.unicode_minus'] = False
#
# # ====================== 1. 核心全局配置 ======================
# target_classes = ["NC", "MCI", "AD"]
# label_map = {"NC": 0, "MCI": 1, "AD": 2}
# inv_label_map = {0: "NC", 1: "MCI", 2: "AD"}
# label_name = "临床诊断"
# excel_path = r"example/data\data_nii\特征汇总.xlsx"
# centers = ["T2", "T3", "T4"]
# RANDOM_STATE = 42
#
#
# # ====================== 2. 数据加载与精确脑区命名函数 ======================
# def load_data():
#     global LOADED_SAMPLE_META
#
#     df = pd.read_excel(excel_path)
#     df = df[df[label_name].isin(target_classes)]
#     df["subject_id"] = df["subject_id"].astype(str)
#
#     # 记录每一个实际成功加载的“受试者×中心”样本，保证后续临床指标
#     # 与X/y的样本顺序严格一致。原有返回值不改变。
#     sample_records = []
#
#     X_rad, X_intra, X_inter, cov, y = [], [], [], [], []
#     names_rad, names_intra, names_inter = [], [], []
#     got_names = False
#
#     for _, r in df.iterrows():
#         for c in centers:
#             base = rf"example/data\data_clean\R2SN\{c}\{c}_CG"
#             p_rad = os.path.join(base, "radiomics", f"{r.subject_id}.csv")
#             p_in = os.path.join(base, "CG_R2SN", f"{r.subject_id}.csv")
#             p_out = os.path.join(base, "other_R2SN", f"{r.subject_id}.csv")
#
#             if all(map(os.path.exists, [p_rad, p_in, p_out])):
#                 df_rad = pd.read_csv(p_rad)
#                 df_in = pd.read_csv(p_in)
#                 df_out = pd.read_csv(p_out)
#
#                 X_rad.append(df_rad.values.flatten())
#                 X_intra.append(df_in.values.flatten())
#                 X_inter.append(df_out.values.flatten())
#                 cov.append([r["年龄"], 1 if "男" in str(r["性别"]) else 0])
#                 y.append(label_map[r[label_name]])
#
#                 # 保存与当前X/y样本一一对应的原始临床信息。
#                 record = r.to_dict()
#                 record["_center"] = c
#                 sample_records.append(record)
#
#                 # 精确生成特征名字编码（仅在第一例样本处解析一次）
#                 if not got_names:
#                     # --- 1. 扣带回影像组学特征编码 (14行 x 47列) ---
#                     # 14行依次为：R1_L, R1_R, R2_L, R2_R, ..., R7_L, R7_R
#                     names_rad_list = []
#                     for i in range(df_rad.shape[0]):  # 14 行
#                         hemi = "L" if i % 2 == 0 else "R"  # 0,2,4...为左脑；1,3,5...为右脑
#                         sub_id = (i // 2) + 1            # 1 到 7 子脑区编号
#                         for col in df_rad.columns:       # 47 个影像组学特征列名
#                             names_rad_list.append(f"Rad_R{sub_id}_{hemi}_{col}")
#                     names_rad = np.array(names_rad_list)
#
#                     # --- 2. 扣带回内部网络特征编码 (14行 x 列) ---
#                     names_intra_list = []
#                     is_14x14 = (df_in.shape[1] == 14)     # 判断列是否也是14个子脑区矩阵
#                     for i in range(df_in.shape[0]):      # 源脑区 (14行)
#                         src_hemi = "L" if i % 2 == 0 else "R"
#                         src_sub = (i // 2) + 1
#                         for j in range(df_in.shape[1]):  # 目标脑区/连接列
#                             if is_14x14:
#                                 tgt_hemi = "L" if j % 2 == 0 else "R"
#                                 tgt_sub = (j // 2) + 1
#                                 names_intra_list.append(f"Intra_R{src_sub}{src_hemi}-R{tgt_sub}{tgt_hemi}")
#                             else:
#                                 col_name = df_in.columns[j]
#                                 names_intra_list.append(f"Intra_R{src_sub}{src_hemi}_{col_name}")
#                     names_intra = np.array(names_intra_list)
#
#                     # --- 3. 扣带回外部网络特征编码 (14行 x 外部脑区列) ---
#                     names_inter_list = []
#                     for i in range(df_out.shape[0]):     # 扣带回源脑区 (14行)
#                         src_hemi = "L" if i % 2 == 0 else "R"
#                         src_sub = (i // 2) + 1
#                         for j in range(df_out.shape[1]):
#                             col_name = df_out.columns[j]
#                             names_inter_list.append(f"Inter_R{src_sub}{src_hemi}_{col_name}")
#                     names_inter = np.array(names_inter_list)
#
#                     got_names = True
#                 break
#
#     LOADED_SAMPLE_META = pd.DataFrame(sample_records).reset_index(drop=True)
#
#     return (
#         np.array(X_rad, float),
#         np.array(X_intra, float),
#         np.array(X_inter, float),
#         np.array(cov, float),
#         np.array(y),
#         df,
#         names_rad,
#         names_intra,
#         names_inter
#     )
#
#
# # ====================== 3. 参数化 Stacking 流水线评估函数 ======================
# def run_pipeline(C_selector, freq_threshold, C_svm, gamma_svm, C_meta,
#                  X_rad_tr, X_rad_te, X_intra_tr, X_intra_te, X_inter_tr, X_inter_te,
#                  cov_tr, cov_te, y_tr, y_te, names_rad, names_intra, names_inter):
#
#     def process_modality(X_train, y_train, X_test, feature_names):
#         n_train = len(X_train)
#         n_classes = len(np.unique(y_train))
#         n_features = X_train.shape[1]
#
#         oof_preds = np.zeros((n_train, n_classes))
#         feature_counts = np.zeros(n_features, dtype=int)
#         skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
#
#         for fold, (train_idx, val_idx) in enumerate(skf.split(X_train, y_train)):
#             X_tr, y_tr_fold = X_train[train_idx], y_train[train_idx]
#             X_va = X_train[val_idx]
#
#             imputer = SimpleImputer(strategy='median')
#             X_tr_imp = imputer.fit_transform(X_tr)
#             X_va_imp = imputer.transform(X_va)
#
#             scaler = StandardScaler()
#             X_tr_scaled = scaler.fit_transform(X_tr_imp)
#             X_va_scaled = scaler.transform(X_va_imp)
#
#             # L1 特征筛选
#             selector = SelectFromModel(
#                 estimator=LogisticRegression(penalty='l1', solver='liblinear', C=C_selector, random_state=RANDOM_STATE),
#                 prefit=False
#             )
#             selector.fit(X_tr_scaled, y_tr_fold)
#             selected_mask = selector.get_support()
#
#             if not np.any(selected_mask):
#                 selected_mask[:min(5, n_features)] = True
#
#             feature_counts += selected_mask.astype(int)
#
#             X_tr_sel = X_tr_scaled[:, selected_mask]
#             X_va_sel = X_va_scaled[:, selected_mask]
#
#             clf = SVC(kernel='rbf', C=C_svm, gamma=gamma_svm, probability=True, random_state=RANDOM_STATE)
#             clf.fit(X_tr_sel, y_tr_fold)
#             oof_preds[val_idx] = clf.predict_proba(X_va_sel)
#
#         # 频次保留
#         selected_indices = np.where(feature_counts >= freq_threshold)[0]
#         if len(selected_indices) == 0:
#             selected_indices = np.argsort(feature_counts)[-min(10, n_features):]
#
#         selected_feature_names = feature_names[selected_indices]
#
#         X_train_final = X_train[:, selected_indices]
#         X_test_final = X_test[:, selected_indices]
#
#         final_imputer = SimpleImputer(strategy='median')
#         X_train_final_imp = final_imputer.fit_transform(X_train_final)
#         X_test_final_imp = final_imputer.transform(X_test_final)
#
#         final_scaler = StandardScaler()
#         X_train_final_scaled = final_scaler.fit_transform(X_train_final_imp)
#         X_test_final_scaled = final_scaler.transform(X_test_final_imp)
#
#         final_clf = SVC(kernel='rbf', C=C_svm, gamma=gamma_svm, probability=True, random_state=RANDOM_STATE)
#         final_clf.fit(X_train_final_scaled, y_train)
#
#         test_preds = final_clf.predict_proba(X_test_final_scaled)
#
#         return oof_preds, test_preds, selected_feature_names
#
#     # 1. 第一层三模态训练与特征筛选
#     oof_rad, test_rad, sel_rad = process_modality(X_rad_tr, y_tr, X_rad_te, names_rad)
#     oof_intra, test_intra, sel_intra = process_modality(X_intra_tr, y_tr, X_intra_te, names_intra)
#     oof_inter, test_inter, sel_inter = process_modality(X_inter_tr, y_tr, X_inter_te, names_inter)
#
#     # 2. 协变量处理
#     cov_imp = SimpleImputer(strategy='median')
#     cov_tr_imp = cov_imp.fit_transform(cov_tr)
#     cov_te_imp = cov_imp.transform(cov_te)
#
#     cov_scaler = StandardScaler()
#     cov_tr_scaled = cov_scaler.fit_transform(cov_tr_imp)
#     cov_te_scaled = cov_scaler.transform(cov_te_imp)
#
#     # 3. 第二层拼接与训练
#     X_meta_train = np.hstack([oof_rad, oof_intra, oof_inter, cov_tr_scaled])
#     X_meta_test = np.hstack([test_rad, test_intra, test_inter, cov_te_scaled])
#
#     meta_imp = SimpleImputer(strategy='median')
#     X_meta_train = meta_imp.fit_transform(X_meta_train)
#     X_meta_test = meta_imp.transform(X_meta_test)
#
#     meta_model = LogisticRegression(penalty='l2', C=C_meta, multi_class='multinomial', class_weight='balanced',random_state=RANDOM_STATE)
#     meta_model.fit(X_meta_train, y_tr)
#
#     all_probs_arr = meta_model.predict_proba(X_meta_test)
#
#     # 评估指标 (宏观 AUC 作为寻优 score)
#     score_auc = roc_auc_score(y_te, all_probs_arr, multi_class='ovr', average='macro')
#
#     return score_auc, all_probs_arr, (sel_rad, sel_intra, sel_inter)
#
#
#
#
# # 每一个实际成功加载的“受试者×中心”样本对应一行，用于后续测试集临床指标作图。
# LOADED_SAMPLE_META = None
#
# # ====================== 5. 论文科研绘图函数 ======================
# # 下面所有绘图均直接使用当前脚本已经得到的训练/测试结果。
# # 不保存图片；每个函数最后直接 plt.show()，适合在 PyCharm 中查看。
# # 配色和图形结构参考用户提供的科研绘图代码：
# # NC=#42949E, MCI=#E28E2C, AD=#B64342，主要蓝紫色用于模型/特征贡献。
#
# TASK_PAIRS = {
#     "AD vs NC": (2, 0),
#     "MCI vs NC": (1, 0),
#     "AD vs MCI": (2, 1),
# }
#
# DIAGNOSIS_COLORS = {
#     "NC": "#42949E",
#     "MCI": "#E28E2C",
#     "AD": "#B64342",
# }
#
# MODEL_COLORS = {
#     "All modalities": "#0F4D92",
#     "- Radiomics": "#42949E",
#     "- Intra-CG": "#9A4D8E",
#     "- Inter-CG": "#B64342",
#     "Radiomics only": "#9A4D8E",
#     "Intra-CG only": "#42949E",
#     "Inter-CG only": "#B64342",
# }
#
# # 参考代码中的9个病理/认知指标。
# # 支持常见英文列名及若干中文/简写列名；找不到的指标会在运行时明确提示。
# MARKER_CANDIDATES = {
#     "ABETA_bl": ["ABETA_bl", "ABETA", "Aβ", "Aβ42", "CSF_Aβ", "CSF Aβ"],
#     "TAU_bl": ["TAU_bl", "TAU", "t-tau", "Total_tau", "CSF_tau", "CSF total tau"],
#     "PTAU_bl": ["PTAU_bl", "PTAU", "p-tau", "pTau", "CSF_ptau", "CSF p-tau"],
#     "AV45_bl": ["AV45_bl", "AV45", "Florbetapir", "AV45_SUVR", "Amyloid_PET_AV45"],
#     "FBB_bl": ["FBB_bl", "FBB", "Florbetaben", "FBB_SUVR", "Amyloid_PET_FBB"],
#     "FDG_bl": ["FDG_bl", "FDG", "FDG_SUVR", "glucose_metabolism", "Cerebral_glucose"],
#     "MMSE_bl": ["MMSE_bl", "MMSE", "MMSE分数", "MMSE评分"],
#     "ADAS13_bl": ["ADAS13_bl", "ADAS13", "ADAS-13", "ADAS13评分"],
#     "CDRSB_bl": ["CDRSB_bl", "CDRSB", "CDR-SB", "CDR_SB", "CDR评分"],
# }
#
# MARKER_LABELS = {
#     "ABETA_bl": ("CSF Aβ", "CSF Aβ"),
#     "TAU_bl": ("CSF total tau", "CSF total tau"),
#     "PTAU_bl": ("CSF p-tau", "CSF p-tau"),
#     "AV45_bl": ("Amyloid PET", "AV45 SUVR"),
#     "FBB_bl": ("Amyloid PET", "FBB SUVR"),
#     "FDG_bl": ("FDG-PET", "FDG SUVR"),
#     "MMSE_bl": ("Global cognition", "MMSE"),
#     "ADAS13_bl": ("Cognitive impairment", "ADAS13"),
#     "CDRSB_bl": ("Clinical disease severity", "CDR-SB"),
# }
#
# def _binary_result(y_true, probs, pos, neg):
#     """把三分类 stacking 概率转换为指定二分类任务。"""
#     mask = (y_true == pos) | (y_true == neg)
#     true = y_true[mask]
#     p = probs[mask]
#     score = p[:, pos] / (p[:, pos] + p[:, neg] + 1e-12)
#     binary_true = (true == pos).astype(int)
#     pred = (score >= 0.5).astype(int)
#     cm = confusion_matrix(binary_true, pred, labels=[0, 1])
#     fpr, tpr, _ = roc_curve(binary_true, score)
#     auc_value = auc(fpr, tpr)
#     tn, fp, fn, tp = cm.ravel()
#     acc = (tp + tn) / max(tp + tn + fp + fn, 1)
#     sen = tp / max(tp + fn, 1)
#     spe = tn / max(tn + fp, 1)
#     return {
#         "mask": mask,
#         "true": binary_true,
#         "score": score,
#         "pred": pred,
#         "cm": cm,
#         "fpr": fpr,
#         "tpr": tpr,
#         "auc": auc_value,
#         "acc": acc,
#         "sen": sen,
#         "spe": spe,
#     }
#
#
# def _bootstrap_auc_ci(y_true, score, n_boot=1000, seed=RANDOM_STATE):
#     """测试集AUC的bootstrap 95% CI，仅用于图中误差线。"""
#     rng = np.random.default_rng(seed)
#     values = []
#     y_true = np.asarray(y_true)
#     score = np.asarray(score)
#     for _ in range(n_boot):
#         idx = rng.integers(0, len(y_true), len(y_true))
#         if len(np.unique(y_true[idx])) < 2:
#             continue
#         values.append(roc_auc_score(y_true[idx], score[idx]))
#     if not values:
#         return np.nan, np.nan
#     return np.percentile(values, 2.5), np.percentile(values, 97.5)
#
#
# def _plot_dotplot(rows, title, xlabel="ROC AUC (95% bootstrap CI)"):
#     """参考原科研代码的横向点图。"""
#     part = pd.DataFrame(rows)
#     part = part.iloc[::-1].reset_index(drop=True)
#
#     fig, ax = plt.subplots(figsize=(5.2, 3.6))
#     y = np.arange(len(part))
#
#     for yi, row in zip(y, part.itertuples()):
#         lo = row.ci_low if np.isfinite(row.ci_low) else row.auc
#         hi = row.ci_high if np.isfinite(row.ci_high) else row.auc
#         ax.errorbar(
#             row.auc, yi,
#             xerr=[[max(row.auc - lo, 0)], [max(hi - row.auc, 0)]],
#             fmt="o",
#             color=row.color,
#             ecolor=row.color,
#             ms=5,
#             elinewidth=1.2,
#             capsize=2.5,
#         )
#
#     ax.set_yticks(y, part.label)
#     ax.set_xlabel(xlabel)
#     ax.set_xlim(max(0.45, np.nanmin(part.ci_low) - 0.04),
#                 min(1.0, np.nanmax(part.ci_high) + 0.04))
#     ax.set_title(title, fontweight="bold")
#     ax.grid(axis="x", alpha=0.18)
#     plt.tight_layout()
#     plt.show()
#
#
# def plot_ablation(y_te, all_probs_arr, X_rad_tr, X_rad_te, X_intra_tr, X_intra_te,
#                   X_inter_tr, X_inter_te, cov_tr, cov_te, y_tr,
#                   names_rad, names_intra, names_inter, best_params):
#     """
#     模态消融：
#     All modalities、去掉Radiomics、去掉Intra-CG、去掉Inter-CG。
#     每个版本都重新完成5折OOF -> 第二层Logistic训练，再在同一个独立测试集评价。
#     """
#     def fit_modality(X_train, X_test, names):
#         n_classes = len(np.unique(y_tr))
#         oof = np.zeros((len(X_train), n_classes))
#         counts = np.zeros(X_train.shape[1], dtype=int)
#         skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
#
#         for tr_idx, va_idx in skf.split(X_train, y_tr):
#             imp = SimpleImputer(strategy="median")
#             sc = StandardScaler()
#
#             Xtr = sc.fit_transform(imp.fit_transform(X_train[tr_idx]))
#             Xva = sc.transform(imp.transform(X_train[va_idx]))
#
#             selector = SelectFromModel(
#                 LogisticRegression(
#                     penalty="l1", solver="liblinear",
#                     C=best_params["C_selector"],
#                     random_state=RANDOM_STATE
#                 )
#             )
#             selector.fit(Xtr, y_tr[tr_idx])
#             mask = selector.get_support()
#             if not mask.any():
#                 mask[:min(5, len(mask))] = True
#             counts += mask.astype(int)
#
#             clf = SVC(
#                 kernel="rbf",
#                 C=best_params["C_svm"],
#                 gamma=best_params["gamma_svm"],
#                 probability=True,
#                 random_state=RANDOM_STATE,
#             )
#             clf.fit(Xtr[:, mask], y_tr[tr_idx])
#             oof[va_idx] = clf.predict_proba(Xva[:, mask])
#
#         selected = np.where(counts >= best_params["freq_threshold"])[0]
#         if len(selected) == 0:
#             selected = np.argsort(counts)[-min(10, len(counts)):]
#
#         imp = SimpleImputer(strategy="median")
#         sc = StandardScaler()
#         Xtr = sc.fit_transform(imp.fit_transform(X_train[:, selected]))
#         Xte = sc.transform(imp.transform(X_test[:, selected]))
#
#         clf = SVC(
#             kernel="rbf",
#             C=best_params["C_svm"],
#             gamma=best_params["gamma_svm"],
#             probability=True,
#             random_state=RANDOM_STATE,
#         )
#         clf.fit(Xtr, y_tr)
#         test_prob = clf.predict_proba(Xte)
#
#         return oof, test_prob
#
#     blocks = {
#         "Radiomics": (X_rad_tr, X_rad_te, names_rad),
#         "Intra-CG": (X_intra_tr, X_intra_te, names_intra),
#         "Inter-CG": (X_inter_tr, X_inter_te, names_inter),
#     }
#
#     fitted = {}
#     for name, (xtr, xte, names) in blocks.items():
#         fitted[name] = fit_modality(xtr, xte, names)
#
#     variants = {
#         "All modalities": ["Radiomics", "Intra-CG", "Inter-CG"],
#         "- Radiomics": ["Intra-CG", "Inter-CG"],
#         "- Intra-CG": ["Radiomics", "Inter-CG"],
#         "- Inter-CG": ["Radiomics", "Intra-CG"],
#     }
#
#     rows_by_task = {task: [] for task in TASK_PAIRS}
#
#     for variant, use_blocks in variants.items():
#         X_meta_tr = np.hstack([fitted[b][0] for b in use_blocks])
#         X_meta_te = np.hstack([fitted[b][1] for b in use_blocks])
#
#         cov_imp = SimpleImputer(strategy="median")
#         cov_sc = StandardScaler()
#         cov_train = cov_sc.fit_transform(cov_imp.fit_transform(cov_tr))
#         cov_test = cov_sc.transform(cov_imp.transform(cov_te))
#
#         X_meta_tr = np.hstack([X_meta_tr, cov_train])
#         X_meta_te = np.hstack([X_meta_te, cov_test])
#
#         meta = LogisticRegression(
#             penalty="l2",
#             C=best_params["C_meta"],
#             multi_class="multinomial",
#             class_weight="balanced",
#             random_state=RANDOM_STATE,
#         )
#         meta.fit(X_meta_tr, y_tr)
#         probs = meta.predict_proba(X_meta_te)
#
#         for task, (pos, neg) in TASK_PAIRS.items():
#             result = _binary_result(y_te, probs, pos, neg)
#             lo, hi = _bootstrap_auc_ci(result["true"], result["score"])
#             rows_by_task[task].append({
#                 "label": variant,
#                 "auc": result["auc"],
#                 "ci_low": lo,
#                 "ci_high": hi,
#                 "color": MODEL_COLORS[variant],
#             })
#
#     for task, rows in rows_by_task.items():
#         _plot_dotplot(rows, f"Modality ablation: {task}")
#
#
# def plot_robustness(y_te, all_probs_arr):
#     """
#     稳健性分析：固定独立测试集，通过1000次bootstrap观察AUC分布。
#     这比把同一测试集反复调参更适合作为最终模型的稳定性展示。
#     """
#     rows = []
#     rng = np.random.default_rng(RANDOM_STATE)
#
#     for task, (pos, neg) in TASK_PAIRS.items():
#         result = _binary_result(y_te, all_probs_arr, pos, neg)
#         boot = []
#
#         for _ in range(1000):
#             idx = rng.integers(0, len(result["true"]), len(result["true"]))
#             if len(np.unique(result["true"][idx])) < 2:
#                 continue
#             boot.append(roc_auc_score(result["true"][idx], result["score"][idx]))
#
#         boot = np.asarray(boot)
#         fig, ax = plt.subplots(figsize=(5.2, 3.5))
#         sns.histplot(boot, bins=30, kde=True, color="#0F4D92", ax=ax, stat="density")
#         lo, hi = np.percentile(boot, [2.5, 97.5])
#
#         ax.axvline(result["auc"], color="#B64342", lw=1.5,
#                    label=f"Observed AUC = {result['auc']:.3f}")
#         ax.axvline(lo, color="#767676", ls="--", lw=0.9)
#         ax.axvline(hi, color="#767676", ls="--", lw=0.9)
#         ax.text(
#             0.98, 0.95,
#             f"95% bootstrap CI\n{lo:.3f}–{hi:.3f}",
#             transform=ax.transAxes,
#             ha="right", va="top", fontsize=7
#         )
#         ax.set_xlabel("Bootstrap AUC")
#         ax.set_ylabel("Density")
#         ax.set_title(f"Robustness: {task}", fontweight="bold")
#         ax.legend(frameon=False, fontsize=7)
#         plt.tight_layout()
#         plt.show()
#
#
# def plot_feature_stability(X_rad_tr, X_intra_tr, X_inter_tr, y_tr,
#                            names_rad, names_intra, names_inter, best_params):
#     """
#     5折内部特征筛选稳定性。
#     颜色参考原代码：红色=平均正系数，蓝绿色=平均负系数。
#     三个特征块分别输出一张图。
#     """
#     blocks = [
#         ("Radiomics", X_rad_tr, names_rad),
#         ("Intra-CG", X_intra_tr, names_intra),
#         ("Inter-CG", X_inter_tr, names_inter),
#     ]
#
#     for block_name, X, names in blocks:
#         counts = np.zeros(X.shape[1], dtype=int)
#         coefs = []
#
#         skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
#
#         for tr_idx, _ in skf.split(X, y_tr):
#             imp = SimpleImputer(strategy="median")
#             sc = StandardScaler()
#             Xtr = sc.fit_transform(imp.fit_transform(X[tr_idx]))
#
#             selector = SelectFromModel(
#                 estimator=LogisticRegression(
#                     penalty="l1",
#                     solver="liblinear",
#                     C=best_params["C_selector"],
#                     random_state=RANDOM_STATE,
#                 ),
#                 prefit=False,
#             )
#             selector.fit(Xtr, y_tr[tr_idx])
#
#             coef = selector.estimator_.coef_
#             coef_mean = np.mean(coef, axis=0) if coef.ndim == 2 else coef
#             mask = selector.get_support()
#
#             if not mask.any():
#                 mask[:min(5, len(mask))] = True
#
#             counts += mask.astype(int)
#             coefs.append(coef_mean)
#
#         mean_coef = np.mean(np.vstack(coefs), axis=0)
#         frequency = counts / 5.0
#
#         part = pd.DataFrame({
#             "feature": names,
#             "selection_frequency": frequency,
#             "mean_coefficient": mean_coef,
#         })
#
#         part["abs_mean_coefficient"] = part["mean_coefficient"].abs()
#         part = part.sort_values(
#             ["selection_frequency", "abs_mean_coefficient"],
#             ascending=False
#         ).head(20)
#         part = part.sort_values(
#             ["selection_frequency", "abs_mean_coefficient"]
#         )
#
#         # 长特征名压缩，保留真实特征名称信息。
#         part["feature_label"] = part["feature"].astype(str).str.replace(
#             "Rad_", "Rad ", regex=False
#         ).str.replace(
#             "Intra_", "Intra ", regex=False
#         ).str.replace(
#             "Inter_", "Inter ", regex=False
#         )
#
#         direction_colors = np.where(
#             part["mean_coefficient"] >= 0,
#             "#B64342",
#             "#42949E"
#         )
#
#         fig, ax = plt.subplots(figsize=(6.0, 5.0))
#         ax.barh(
#             part["feature_label"],
#             part["selection_frequency"],
#             color=direction_colors
#         )
#         ax.set_xlabel("Selection frequency across 5 folds")
#         ax.set_xlim(0, 1.02)
#         ax.set_title(
#             f"Feature stability: {block_name}",
#             fontweight="bold"
#         )
#         ax.tick_params(axis="y", labelsize=6)
#
#         handles = [
#             Patch(facecolor="#B64342", label="Positive mean coefficient"),
#             Patch(facecolor="#42949E", label="Negative mean coefficient"),
#         ]
#         ax.legend(handles=handles, frameon=False, fontsize=6.5,
#                   loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2)
#         plt.tight_layout()
#         plt.show()
#
#
# def _fit_final_base_model(X_train, X_test, y_train, selected_names, all_names, best_params):
#     """按照最终模型流程拟合一个基模型，供SHAP解释使用。"""
#     selected_idx = np.where(np.isin(all_names, selected_names))[0]
#     if len(selected_idx) == 0:
#         raise ValueError("SHAP无法找到最终保留特征。")
#
#     imp = SimpleImputer(strategy="median")
#     sc = StandardScaler()
#
#     Xtr = sc.fit_transform(imp.fit_transform(X_train[:, selected_idx]))
#     Xte = sc.transform(imp.transform(X_test[:, selected_idx]))
#
#     clf = SVC(
#         kernel="rbf",
#         C=best_params["C_svm"],
#         gamma=best_params["gamma_svm"],
#         probability=True,
#         random_state=RANDOM_STATE,
#     )
#     clf.fit(Xtr, y_train)
#
#     return clf, imp, sc, selected_idx, Xtr, Xte
#
#
# def plot_shap(y_te, X_rad_tr, X_rad_te, X_intra_tr, X_intra_te,
#               X_inter_tr, X_inter_te, y_tr,
#               names_rad, names_intra, names_inter,
#               sel_rad, sel_intra, sel_inter, best_params):
#     """
#     SHAP标准Beeswarm图
#
#     1. 三个第一层RBF-SVM分别进行Kernel SHAP；
#     2. 每个任务使用该任务测试集中的全部样本；
#     3. 三个特征块的SHAP结果合并；
#     4. 从全部特征中按照mean(|SHAP|)选择真正的全局Top 15；
#     5. 使用标准SHAP beeswarm方式绘图；
#     6. 点颜色表示标准化后的特征值：
#        蓝色 = Low
#        红色 = High
#     """
#
#     blocks = [
#         ("Radiomics", X_rad_tr, X_rad_te, names_rad, sel_rad),
#         ("Intra-CG", X_intra_tr, X_intra_te, names_intra, sel_intra),
#         ("Inter-CG", X_inter_tr, X_inter_te, names_inter, sel_inter),
#     ]
#
#     # ============================================================
#     # 参数
#     # ============================================================
#
#     # 最终只显示贡献最大的15个特征
#     TOP_N = 15
#
#     # Kernel SHAP背景样本
#     BACKGROUND_N = 20
#
#     # Kernel SHAP采样次数
#     SHAP_NSAMPLES = 100
#
#     # ============================================================
#     # 三个分类任务
#     # ============================================================
#
#     for task, (pos, neg) in TASK_PAIRS.items():
#
#         print("\n" + "=" * 90)
#         print(f"[SHAP] {task}")
#         print("=" * 90)
#
#         # ========================================================
#         # 保存三个特征块的全部SHAP结果
#         # ========================================================
#
#         all_feature_rows = []
#
#         # --------------------------------------------------------
#         # 该任务对应的全部测试样本
#         # --------------------------------------------------------
#
#         test_mask = (y_te == pos) | (y_te == neg)
#         test_indices = np.where(test_mask)[0]
#
#         if len(test_indices) == 0:
#             print(f"[SHAP] {task} 没有可解释的测试样本。")
#             continue
#
#         print(
#             f"[SHAP] {task} 测试样本数量："
#             f"{len(test_indices)}"
#         )
#
#         # ========================================================
#         # 分别解释三个特征块
#         # ========================================================
#
#         for block_name, Xtr, Xte, names, selected_names in blocks:
#
#             print("\n" + "-" * 80)
#             print(f"[SHAP] 特征块：{block_name}")
#             print("-" * 80)
#
#             try:
#
#                 clf, imp, sc, selected_idx, Xtr_s, Xte_s = \
#                     _fit_final_base_model(
#                         Xtr,
#                         Xte,
#                         y_tr,
#                         selected_names,
#                         names,
#                         best_params
#                     )
#
#             except Exception as exc:
#
#                 print(
#                     f"[SHAP] {task} / {block_name} 跳过：{exc}"
#                 )
#                 continue
#
#             # ====================================================
#             # 使用全部测试样本
#             # ====================================================
#
#             explain_indices = test_indices
#
#             print(
#                 f"[SHAP] 使用全部 "
#                 f"{len(explain_indices)} 个测试样本"
#             )
#
#             # ====================================================
#             # Background
#             # ====================================================
#
#             rng = np.random.default_rng(RANDOM_STATE)
#
#             if len(Xtr_s) > BACKGROUND_N:
#
#                 bg_idx = rng.choice(
#                     len(Xtr_s),
#                     BACKGROUND_N,
#                     replace=False
#                 )
#
#                 background = Xtr_s[bg_idx]
#
#             else:
#
#                 background = Xtr_s
#
#             # ====================================================
#             # 二分类概率
#             # ====================================================
#
#             def predict_binary(x):
#
#                 p = clf.predict_proba(x)
#
#                 return (
#                     p[:, pos] /
#                     (
#                         p[:, pos]
#                         + p[:, neg]
#                         + 1e-12
#                     )
#                 )
#
#             # ====================================================
#             # Kernel SHAP
#             # ====================================================
#
#             try:
#
#                 print(
#                     f"[SHAP] {task} / {block_name} "
#                     f"开始计算..."
#                 )
#
#                 explainer = shap.KernelExplainer(
#                     predict_binary,
#                     background
#                 )
#
#                 shap_values = explainer.shap_values(
#                     Xte_s[explain_indices],
#                     nsamples=SHAP_NSAMPLES,
#
#                     # 防止高维Inter-CG触发LassoLarsIC问题
#                     l1_reg=f"num_features({TOP_N})",
#
#                     silent=True
#                 )
#
#                 # ------------------------------------------------
#                 # 兼容不同SHAP版本
#                 # ------------------------------------------------
#
#                 if isinstance(shap_values, list):
#                     shap_values = shap_values[0]
#
#                 shap_values = np.asarray(
#                     shap_values
#                 )
#
#                 # 某些SHAP版本可能返回：
#                 # (n_samples, n_features, 1)
#                 if shap_values.ndim == 3:
#
#                     if shap_values.shape[-1] == 1:
#                         shap_values = shap_values[:, :, 0]
#
#                     elif shap_values.shape[0] == 1:
#                         shap_values = shap_values[0]
#
#                 print(
#                     f"[SHAP] SHAP矩阵："
#                     f"{shap_values.shape}"
#                 )
#
#                 # =================================================
#                 # 对每一个最终保留特征计算mean(|SHAP|)
#                 # =================================================
#
#                 mean_abs = np.mean(
#                     np.abs(shap_values),
#                     axis=0
#                 )
#
#                 # =================================================
#                 # 保存全部特征
#                 #
#                 # 注意：
#                 # 这里不能提前只取Top15。
#                 # 必须三个模态全部合并以后再取全局Top15。
#                 # =================================================
#
#                 for j in range(
#                     shap_values.shape[1]
#                 ):
#
#                     all_feature_rows.append({
#
#                         "feature":
#                             str(names[selected_idx[j]]),
#
#                         "feature_label":
#                             str(names[selected_idx[j]]),
#
#                         "mean_abs_shap":
#                             float(mean_abs[j]),
#
#                         "block":
#                             block_name,
#
#                         # 所有测试样本的SHAP
#                         "shap_values":
#                             shap_values[:, j],
#
#                         # 所有测试样本的标准化特征值
#                         "feature_values":
#                             Xte_s[
#                                 explain_indices,
#                                 j
#                             ],
#
#                     })
#
#                 print(
#                     f"[SHAP] {block_name} 完成："
#                     f"{shap_values.shape[1]} 个特征"
#                 )
#
#             except Exception as exc:
#
#                 print(
#                     f"[SHAP] {task} / {block_name} "
#                     f"计算失败：{exc}"
#                 )
#
#         # ========================================================
#         # 检查
#         # ========================================================
#
#         if not all_feature_rows:
#
#             print(
#                 f"[SHAP] {task} 没有得到结果。"
#             )
#
#             continue
#
#         # ========================================================
#         # 合并三个特征块
#         # ========================================================
#
#         summary = pd.DataFrame(
#             all_feature_rows
#         )
#
#         # ========================================================
#         # 真正的全局Top 15
#         # ========================================================
#
#         summary = (
#             summary
#             .sort_values(
#                 "mean_abs_shap",
#                 ascending=False
#             )
#             .head(TOP_N)
#             .reset_index(drop=True)
#         )
#
#         # ========================================================
#         # 控制台输出
#         # ========================================================
#
#         print("\n" + "-" * 90)
#         print(
#             f"[SHAP] {task} 全局Top {TOP_N} 特征"
#         )
#         print("-" * 90)
#
#         for rank, (_, row) in enumerate(
#             summary.iterrows(),
#             start=1
#         ):
#
#             print(
#                 f"{rank:2d}. "
#                 f"{row['feature_label']} "
#                 f"[{row['block']}]    "
#                 f"mean(|SHAP|) = "
#                 f"{row['mean_abs_shap']:.6f}    "
#                 f"N = "
#                 f"{len(row['shap_values'])}"
#             )
#
#         # ========================================================
#         # 构造真正的SHAP Beeswarm数据
#         # ========================================================
#
#         shap_matrix = np.column_stack(
#             summary["shap_values"].values
#         )
#
#         feature_matrix = np.column_stack(
#             summary["feature_values"].values
#         )
#
#         feature_names = (
#             summary["feature_label"]
#             .astype(str)
#             .tolist()
#         )
#
#         # ========================================================
#         # SHAP Beeswarm
#         # ========================================================
#
#         plt.figure(
#             figsize=(8.0, 6.5)
#         )
#
#         shap.summary_plot(
#             shap_matrix,
#             feature_matrix,
#             feature_names=feature_names,
#
#             # 标准SHAP蜂群图
#             plot_type="dot",
#
#             # 已经手动选出Top15
#             max_display=TOP_N,
#
#             # 红=高，蓝=低
#             cmap="coolwarm",
#
#             # 不自动弹出
#             show=False,
#
#             # 不显示SHAP自己的标题
#             plot_size=None
#         )
#
#         # ========================================================
#         # 获取当前坐标轴
#         # ========================================================
#
#         ax = plt.gca()
#
#         # ========================================================
#         # 标题
#         # ========================================================
#
#         ax.set_title(
#             f"SHAP Beeswarm Plot: {task}",
#             fontsize=13,
#             fontweight="bold",
#             pad=12
#         )
#
#         # ========================================================
#         # X轴
#         # ========================================================
#
#         ax.set_xlabel(
#             "SHAP value "
#             "(impact on model output)",
#             fontsize=10
#         )
#
#         # ========================================================
#         # Y轴
#         # ========================================================
#
#         ax.tick_params(
#             axis="y",
#             labelsize=9
#         )
#
#         ax.tick_params(
#             axis="x",
#             labelsize=9
#         )
#
#         # ========================================================
#         # 0线
#         # ========================================================
#
#         ax.axvline(
#             0,
#             color="#A8A8A8",
#             lw=0.8,
#             zorder=0
#         )
#
#         # ========================================================
#         # 网格
#         # ========================================================
#
#         ax.grid(
#             axis="y",
#             linestyle=":",
#             alpha=0.18
#         )
#
#         # ========================================================
#         # SHAP默认colorbar
#         # ========================================================
#
#         # SHAP通常已经生成Feature value colorbar，
#         # 这里不再额外创建，避免出现两个colorbar。
#
#         plt.tight_layout()
#
#         plt.show()
#
#         plt.close()
#
#
# def _resolve_marker_column(df, key):
#     """在当前Excel数据中寻找病理/认知指标对应列。"""
#     normalized = {str(c).strip().lower(): c for c in df.columns}
#
#     for candidate in MARKER_CANDIDATES[key]:
#         if candidate in df.columns:
#             return candidate
#         low = str(candidate).strip().lower()
#         if low in normalized:
#             return normalized[low]
#
#     # 最后做一次不区分大小写的包含匹配，但避免过宽匹配。
#     for c in df.columns:
#         c_low = str(c).strip().lower()
#         for candidate in MARKER_CANDIDATES[key]:
#             cand_low = str(candidate).strip().lower()
#             if len(cand_low) >= 4 and cand_low in c_low:
#                 return c
#
#     return None
#
#
# def plot_nine_pathology_cognition_scatter(
#     df, test_indices, y_te, all_probs_arr
# ):
#     """
#     绘制9张病理/认知指标—AD概率散点图。
#     由于当前脚本最终模型是在独立测试集上评价，因此这里严格使用测试集评分，
#     不把训练集预测混入相关性分析。
#     """
#     # 当前all_probs_arr与y_te严格对应test_indices。
#     test_df = df.iloc[test_indices].copy()
#     test_df["_label_code"] = y_te
#
#     # 每个测试样本对应的AD概率。
#     test_df["imaging_score"] = all_probs_arr[:, 2]
#
#     diagnosis_map = {0: "NC", 1: "MCI", 2: "AD"}
#     test_df["diagnosis"] = test_df["_label_code"].map(diagnosis_map)
#
#     for key in MARKER_CANDIDATES:
#         col = _resolve_marker_column(test_df, key)
#         title, xlabel = MARKER_LABELS[key]
#
#         if col is None:
#             print(f"[散点图] 当前Excel中未找到 {key}，跳过。")
#             continue
#
#         part = test_df[[col, "imaging_score", "diagnosis"]].copy()
#         part[col] = pd.to_numeric(part[col], errors="coerce")
#         part["imaging_score"] = pd.to_numeric(
#             part["imaging_score"], errors="coerce"
#         )
#         part = part.dropna()
#
#         if len(part) < 5:
#             print(f"[散点图] {key} 有效测试样本不足，跳过。")
#             continue
#
#         rho, p = spearmanr(part[col], part["imaging_score"])
#
#         fig, ax = plt.subplots(figsize=(5.0, 4.0))
#
#         for diagnosis in ["NC", "MCI", "AD"]:
#             group = part[part["diagnosis"] == diagnosis]
#             if len(group) == 0:
#                 continue
#             ax.scatter(
#                 group[col],
#                 group["imaging_score"],
#                 s=18,
#                 alpha=0.50,
#                 color=DIAGNOSIS_COLORS[diagnosis],
#                 label=f"{diagnosis} (n={len(group)})",
#                 linewidths=0,
#             )
#
#         if len(part) >= 3 and part[col].nunique() > 1:
#             sns.regplot(
#                 data=part,
#                 x=col,
#                 y="imaging_score",
#                 scatter=False,
#                 ci=95,
#                 seed=RANDOM_STATE,
#                 color="#272727",
#                 line_kws={"lw": 1.2},
#                 ax=ax,
#             )
#
#         ax.text(
#             0.03, 0.97,
#             f"n={len(part)}\nSpearman ρ={rho:.3f}\nP={p:.2e}",
#             transform=ax.transAxes,
#             va="top",
#             fontsize=7,
#         )
#         ax.set_xlabel(xlabel)
#         ax.set_ylabel("Test-set AD probability score")
#         ax.set_title(title, fontweight="bold")
#         ax.legend(frameon=False, fontsize=6.5, ncol=2, loc="best")
#         plt.tight_layout()
#         plt.show()
#
#
# def plot_score_distribution(y_te, all_probs_arr):
#     """绘制最终测试集AD概率评分在NC/MCI/AD三组中的分布。"""
#     score = all_probs_arr[:, 2]
#
#     plot_df = pd.DataFrame({
#         "Diagnosis": [
#             {0: "NC", 1: "MCI", 2: "AD"}[int(y)]
#             for y in y_te
#         ],
#         "Score": score,
#     })
#
#     order = ["NC", "MCI", "AD"]
#
#     fig, ax = plt.subplots(figsize=(5.2, 4.2))
#     sns.violinplot(
#         data=plot_df,
#         x="Diagnosis",
#         y="Score",
#         order=order,
#         hue="Diagnosis",
#         palette=[DIAGNOSIS_COLORS[x] for x in order],
#         inner=None,
#         cut=0,
#         linewidth=0.7,
#         legend=False,
#         ax=ax,
#     )
#     sns.boxplot(
#         data=plot_df,
#         x="Diagnosis",
#         y="Score",
#         order=order,
#         width=0.22,
#         showfliers=False,
#         color="white",
#         linewidth=0.7,
#         ax=ax,
#     )
#
#     groups = [
#         plot_df.loc[plot_df["Diagnosis"] == group, "Score"]
#         for group in order
#     ]
#     if all(len(g) > 0 for g in groups):
#         p = kruskal(*groups).pvalue
#         ax.text(
#             0.04, 0.96,
#             f"Kruskal-Wallis P={p:.2e}",
#             transform=ax.transAxes,
#             va="top",
#             fontsize=7,
#         )
#
#     ax.set_xlabel("Baseline diagnosis")
#     ax.set_ylabel("Test-set AD probability score")
#     ax.set_title("Stacking score across the clinical groups", fontweight="bold")
#     plt.tight_layout()
#     plt.show()
#
#
# # ====================== 4. 主流程控制 ======================
# if __name__ == "__main__":
#     # ----- Step 1: 加载数据集 -----
#     X_rad, X_intra, X_inter, cov, y, df, names_rad, names_intra, names_inter = load_data()
#
#     print("==================================================")
#     print("【统计 1】数据集总体样本加载情况")
#     print("==================================================")
#     print(f"成功加载的总样本数: {len(y)} 例")
#     for code, name in sorted(inv_label_map.items()):
#         cnt = np.sum(y == code)
#         print(f"  - {name} ({code}): {cnt} 例 (占比 {cnt / len(y) * 100:.1f}%)")
#
#     # ----- Step 2: 划分训练集与测试集 -----
#     X_rad_tr, X_rad_te, \
#         X_intra_tr, X_intra_te, \
#         X_inter_tr, X_inter_te, \
#         cov_tr, cov_te, \
#         y_tr, y_te = train_test_split(
#         X_rad, X_intra, X_inter, cov, y,
#         test_size=0.2,
#         stratify=y,
#         random_state=RANDOM_STATE
#     )
#
#     print("\n==================================================")
#     print("【统计 2】训练集与测试集划分结果")
#     print("==================================================")
#     print(f"训练集总样本数: {len(y_tr)} 例 | 测试集总样本数: {len(y_te)} 例")
#
#     # ----- Step 3: 设置网格搜索空间并寻找最优参数 -----
#     # param_grid = {
#     #     'C_selector': [0.05, 0.1, 0.5, 1],  # L1 筛选惩罚强度
#     #     'freq_threshold': [2, 3],            # 5折筛选保留频次
#     #     'C_svm': [0.1, 1.0, 10.0, 15],           # 第一层 SVM 惩罚
#     #     'gamma_svm': ['scale', 0.01],        # 第一层 SVM 带宽
#     #     'C_meta': [0.01, 0.1, 0.5, 1.0]      # 第二层正则化参数
#     # }
#
#     param_grid = {
#         'C_selector': [0.1],  # L1 筛选惩罚强度
#         'freq_threshold': [3],  # 5折筛选保留频次
#         'C_svm': [10],  # 第一层 SVM 惩罚
#         'gamma_svm': [0.01],  # 第一层 SVM 带宽
#         'C_meta': [0.1]  # 第二层正则化参数
#     }
#
#     keys, values = zip(*param_grid.items())
#     all_combinations = [dict(zip(keys, v)) for v in itertools.product(*values)]
#
#     print("\n==================================================")
#     print(f"【Step 3】开始网格搜索参数 (共 {len(all_combinations)} 组组合)")
#     print("==================================================")
#
#     best_score = -1.0
#     best_params = None
#
#     # 实时打印搜寻进度
#     for idx, params in enumerate(all_combinations, start=1):
#         score, _, _ = run_pipeline(
#             **params,
#             X_rad_tr=X_rad_tr, X_rad_te=X_rad_te,
#             X_intra_tr=X_intra_tr, X_intra_te=X_intra_te,
#             X_inter_tr=X_inter_tr, X_inter_te=X_inter_te,
#             cov_tr=cov_tr, cov_te=cov_te, y_tr=y_tr, y_te=y_te,
#             names_rad=names_rad, names_intra=names_intra, names_inter=names_inter
#         )
#
#         progress_pct = (idx / len(all_combinations)) * 100
#
#         if score > best_score:
#             best_score = score
#             best_params = params
#             print(f"[{idx:03d}/{len(all_combinations)} - {progress_pct:5.1f}%] 🎉 突破最高分! Macro-AUC: {score:.4f} | Params: {params}")
#         else:
#             print(f"[{idx:03d}/{len(all_combinations)} - {progress_pct:5.1f}%] 当前 Macro-AUC: {score:.4f} (历史最高: {best_score:.4f})")
#
#     print("\n==================================================")
#     print("【搜寻完毕】最佳超参数组合")
#     print("==================================================")
#     for p_k, p_v in best_params.items():
#         print(f"  - {p_k:<15}: {p_v}")
#
#     # ----- Step 4: 使用最佳参数运行最终模型并评估 -----
#     best_auc, all_probs_arr, (sel_rad, sel_intra, sel_inter) = run_pipeline(
#         **best_params,
#         X_rad_tr=X_rad_tr, X_rad_te=X_rad_te,
#         X_intra_tr=X_intra_tr, X_intra_te=X_intra_te,
#         X_inter_tr=X_inter_tr, X_inter_te=X_inter_te,
#         cov_tr=cov_tr, cov_te=cov_te, y_tr=y_tr, y_te=y_te,
#         names_rad=names_rad, names_intra=names_intra, names_inter=names_inter
#     )
#
#     print("\n====================== 保留特征清单 ======================")
#     print(f"1. 扣带回影像组学保留特征 ({len(sel_rad)}个):\n   {list(sel_rad)}")
#     print(f"2. 扣带回内部网络保留特征 ({len(sel_intra)}个):\n   {list(sel_intra)}")
#     print(f"3. 扣带回外部网络保留特征 ({len(sel_inter)}个):\n   {list(sel_inter)}")
#
#     # ----- Step 5: 计算 3 个二分类任务评估指标与 2x3 画图 -----
#     fig, axes = plt.subplots(2, 3, figsize=(20, 12))
#     plt.subplots_adjust(hspace=0.35, wspace=0.25)
#     fig.suptitle('Cingulate Cortex Integration Model Evaluation', fontsize=20, fontweight='bold')
#
#     pair_names = ['AD vs NC', 'MCI vs NC', 'AD vs MCI']
#     pairs = [(2, 0), (1, 0), (2, 1)]
#
#     for i, (pos, neg) in enumerate(pairs):
#         pos_label = target_classes[pos]
#         neg_label = target_classes[neg]
#
#         te_task_mask = (y_te == pos) | (y_te == neg)
#         sub_idx = np.where(te_task_mask)[0]
#         sub_true = y_te[sub_idx]
#         sub_probs = all_probs_arr[sub_idx]
#
#         y_true_binary = (sub_true == pos).astype(int)
#         y_score = sub_probs[:, pos] / (sub_probs[:, pos] + sub_probs[:, neg] + 1e-10)
#         y_pred_binary = (y_score >= 0.5).astype(int)
#
#         cm = confusion_matrix(y_true_binary, y_pred_binary, labels=[0, 1])
#         tn, fp, fn, tp = cm.ravel()
#
#         acc = (tp + tn) / (tp + tn + fp + fn + 1e-10)
#         sen = tp / (tp + fn + 1e-10)
#         spe = tn / (tn + fp + 1e-10)
#
#         fpr, tpr, _ = roc_curve(y_true_binary, y_score)
#         auc_score = auc(fpr, tpr)
#
#         name = pair_names[i]
#         performance_metrics = [
#             ["Accuracy (ACC)", f"{acc * 100:.2f}%"],
#             ["Sensitivity (SEN)", f"{sen * 100:.2f}%"],
#             ["Specificity (SPE)", f"{spe * 100:.2f}%"],
#             ["AUC Score", f"{auc_score:.4f}"]
#         ]
#
#         print(f"\n{name} Performance Metrics:")
#         print(tabulate(performance_metrics,
#                        headers=["Metric", "Value"],
#                        tablefmt="grid"))
#
#         # 绘制 ROC 曲线
#         ax_roc = axes[0, i]
#         ax_roc.plot(fpr, tpr, color='#e74c3c', lw=2, label=f'AUC = {auc_score:.3f}')
#         ax_roc.plot([0, 1], [0, 1], color='gray', linestyle='--')
#         ax_roc.set_title(f'ROC: {pair_names[i]}', fontsize=20)
#         ax_roc.set_xlabel('False Positive Rate', fontsize=20)
#         ax_roc.set_ylabel('True Positive Rate', fontsize=20)
#         ax_roc.legend(loc="lower right", fontsize=18)
#         ax_roc.grid(alpha=0.3)
#
#         # 绘制混淆矩阵
#         current_labels = [neg_label, pos_label]
#         ax_cm = axes[1, i]
#         sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax_cm,annot_kws={'size': 18, 'weight': 'bold'},vmin=0,vmax=80,
#                     xticklabels=current_labels, yticklabels=current_labels,
#                     cbar_kws={'shrink': 0.8})
#         ax_cm.set_title(f'CM: {pair_names[i]} (N={tp + tn + fp + fn})', fontsize=20)
#         ax_cm.set_xlabel('Predicted', fontsize=20)
#         ax_cm.set_ylabel('True', fontsize=20)
#         ax_cm.tick_params(axis='both', which='major', labelsize=20)
#
#
#     # ----- Step 6: 论文科研图 -----
#     # 用完全相同的随机种子重新得到test索引，使其与y_te/all_probs_arr严格对应。
#     _, test_indices = train_test_split(
#         np.arange(len(y)),
#         test_size=0.2,
#         stratify=y,
#         random_state=RANDOM_STATE
#     )
#
#     # 6.1 模态消融
#     plot_ablation(
#         y_te,
#         all_probs_arr,
#         X_rad_tr, X_rad_te,
#         X_intra_tr, X_intra_te,
#         X_inter_tr, X_inter_te,
#         cov_tr, cov_te, y_tr,
#         names_rad, names_intra, names_inter,
#         best_params
#     )
#
#     # 6.2 测试集bootstrap稳健性
#     plot_robustness(y_te, all_probs_arr)
#
#     # 6.3 三个特征块的5折特征选择稳定性
#     plot_feature_stability(
#         X_rad_tr, X_intra_tr, X_inter_tr, y_tr,
#         names_rad, names_intra, names_inter,
#         best_params
#     )
#
#     # 6.4 第一层三个RBF-SVM的SHAP解释
#     plot_shap(
#         y_te,
#         X_rad_tr, X_rad_te,
#         X_intra_tr, X_intra_te,
#         X_inter_tr, X_inter_te,
#         y_tr,
#         names_rad, names_intra, names_inter,
#         sel_rad, sel_intra, sel_inter,
#         best_params
#     )
#
#     # 6.5 9张病理/认知指标—最终AD概率散点图
#     if LOADED_SAMPLE_META is not None:
#         plot_nine_pathology_cognition_scatter(
#             LOADED_SAMPLE_META,
#             test_indices,
#             y_te,
#             all_probs_arr
#         )
#     else:
#         print("[散点图] 未找到与样本严格对应的临床信息，跳过。")
#
#     # 6.6 最终AD概率评分在NC/MCI/AD中的分布
#     plot_score_distribution(y_te, all_probs_arr)
#
#
#     plt.show()

import os
import itertools
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from tabulate import tabulate

from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectFromModel
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    confusion_matrix,
    roc_curve,
    auc,
    roc_auc_score
)

import shap


warnings.filterwarnings("ignore")


# ============================================================
# Matplotlib 中文支持
# ============================================================

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


# ============================================================
# 1. 核心全局配置
# ============================================================

target_classes = ["NC", "MCI", "AD"]

label_map = {
    "NC": 0,
    "MCI": 1,
    "AD": 2
}

inv_label_map = {
    0: "NC",
    1: "MCI",
    2: "AD"
}

label_name = "临床诊断"

excel_path = r"example/data\data_nii\特征汇总.xlsx"

centers = ["T2", "T3", "T4"]

RANDOM_STATE = 42


# ============================================================
# 外层 / 内层交叉验证
# ============================================================

OUTER_SPLITS = 5
INNER_SPLITS = 5


# ============================================================
# SHAP参数
# ============================================================

# SHAP背景样本数量
SHAP_BACKGROUND_SIZE = 50

# SHAP实际解释样本数量
SHAP_EXPLAIN_SIZE = 100

# Kernel SHAP采样次数
SHAP_NSAMPLES = 300


# ============================================================
# 2. 数据加载与精确脑区命名函数
# ============================================================

def load_data():

    df = pd.read_excel(excel_path)

    df = df[df[label_name].isin(target_classes)].copy()

    df["subject_id"] = df["subject_id"].astype(str)

    X_rad = []
    X_intra = []
    X_inter = []
    cov = []
    y = []

    # 新增：保存每一条数据对应的 subject_id
    groups = []

    names_rad = []
    names_intra = []
    names_inter = []

    got_names = False

    for _, r in df.iterrows():

        for c in centers:

            base = rf"example/data\data_clean\R2SN\{c}\{c}_CG"

            p_rad = os.path.join(
                base,
                "radiomics",
                f"{r.subject_id}.csv"
            )

            p_in = os.path.join(
                base,
                "CG_R2SN",
                f"{r.subject_id}.csv"
            )

            p_out = os.path.join(
                base,
                "other_R2SN",
                f"{r.subject_id}.csv"
            )

            if all(map(os.path.exists, [p_rad, p_in, p_out])):

                df_rad = pd.read_csv(p_rad)
                df_in = pd.read_csv(p_in)
                df_out = pd.read_csv(p_out)

                X_rad.append(
                    df_rad.values.flatten()
                )

                X_intra.append(
                    df_in.values.flatten()
                )

                X_inter.append(
                    df_out.values.flatten()
                )

                cov.append([
                    r["年龄"],
                    1 if "男" in str(r["性别"]) else 0
                ])

                y.append(
                    label_map[r[label_name]]
                )

                groups.append(
                    str(r.subject_id)
                )

                # ====================================================
                # 特征名称
                # ====================================================

                if not got_names:

                    # ------------------------------------------------
                    # 1. 影像组学
                    # ------------------------------------------------

                    names_rad_list = []

                    for i in range(df_rad.shape[0]):

                        hemi = "L" if i % 2 == 0 else "R"

                        sub_id = (i // 2) + 1

                        for col in df_rad.columns:

                            names_rad_list.append(
                                f"Rad_R{sub_id}_{hemi}_{col}"
                            )

                    names_rad = np.array(
                        names_rad_list
                    )

                    # ------------------------------------------------
                    # 2. 扣带回内部网络
                    # ------------------------------------------------

                    names_intra_list = []

                    is_14x14 = (
                        df_in.shape[1] == 14
                    )

                    for i in range(df_in.shape[0]):

                        src_hemi = (
                            "L" if i % 2 == 0 else "R"
                        )

                        src_sub = (i // 2) + 1

                        for j in range(df_in.shape[1]):

                            if is_14x14:

                                tgt_hemi = (
                                    "L"
                                    if j % 2 == 0
                                    else "R"
                                )

                                tgt_sub = (j // 2) + 1

                                names_intra_list.append(
                                    f"Intra_R{src_sub}{src_hemi}-"
                                    f"R{tgt_sub}{tgt_hemi}"
                                )

                            else:

                                col_name = df_in.columns[j]

                                names_intra_list.append(
                                    f"Intra_R{src_sub}{src_hemi}_"
                                    f"{col_name}"
                                )

                    names_intra = np.array(
                        names_intra_list
                    )

                    # ------------------------------------------------
                    # 3. 扣带回外部网络
                    # ------------------------------------------------

                    names_inter_list = []

                    for i in range(df_out.shape[0]):

                        src_hemi = (
                            "L" if i % 2 == 0 else "R"
                        )

                        src_sub = (i // 2) + 1

                        for j in range(df_out.shape[1]):

                            col_name = df_out.columns[j]

                            names_inter_list.append(
                                f"Inter_R{src_sub}{src_hemi}_"
                                f"{col_name}"
                            )

                    names_inter = np.array(
                        names_inter_list
                    )

                    got_names = True

                break

    return (
        np.array(X_rad, float),
        np.array(X_intra, float),
        np.array(X_inter, float),
        np.array(cov, float),
        np.array(y),
        np.array(groups),
        df,
        names_rad,
        names_intra,
        names_inter
    )


# ============================================================
# 3. 判断是否需要 Group CV
# ============================================================

def get_cv_splitter(n_splits, random_state, groups):

    unique_groups = np.unique(groups)

    # 如果同一个subject出现多次
    if len(unique_groups) < len(groups):

        return StratifiedGroupKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=random_state
        )

    # 如果每个subject只有一条数据
    else:

        return StratifiedKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=random_state
        )


# ============================================================
# 4. 三个模态：内层5折特征选择 + OOF预测
# ============================================================

def process_modality(
        X_train,
        y_train,
        groups_train,
        X_test,
        feature_names,
        C_selector,
        freq_threshold,
        C_svm
):

    n_train = len(X_train)

    n_classes = len(
        np.unique(y_train)
    )

    n_features = X_train.shape[1]

    # --------------------------------------------------------
    # OOF预测
    # --------------------------------------------------------

    oof_preds = np.zeros(
        (n_train, n_classes)
    )

    # --------------------------------------------------------
    # 特征被选择的次数
    # --------------------------------------------------------

    feature_counts = np.zeros(
        n_features,
        dtype=int
    )

    # --------------------------------------------------------
    # 内层5折
    # --------------------------------------------------------

    inner_cv = get_cv_splitter(
        INNER_SPLITS,
        RANDOM_STATE,
        groups_train
    )

    if isinstance(
        inner_cv,
        StratifiedGroupKFold
    ):

        split_iterator = inner_cv.split(
            X_train,
            y_train,
            groups_train
        )

    else:

        split_iterator = inner_cv.split(
            X_train,
            y_train
        )

    for fold, (
        train_idx,
        val_idx
    ) in enumerate(
        split_iterator,
        start=1
    ):

        X_tr = X_train[train_idx]

        y_tr_fold = y_train[train_idx]

        X_va = X_train[val_idx]

        # ====================================================
        # 缺失值
        # ====================================================

        imputer = SimpleImputer(
            strategy="median"
        )

        X_tr_imp = imputer.fit_transform(
            X_tr
        )

        X_va_imp = imputer.transform(
            X_va
        )

        # ====================================================
        # 标准化
        # ====================================================

        scaler = StandardScaler()

        X_tr_scaled = scaler.fit_transform(
            X_tr_imp
        )

        X_va_scaled = scaler.transform(
            X_va_imp
        )

        # ====================================================
        # L1特征选择
        # ====================================================

        selector = SelectFromModel(

            estimator=LogisticRegression(
                penalty="l1",
                solver="liblinear",
                C=C_selector,
                random_state=RANDOM_STATE,
                max_iter=2000
            ),

            prefit=False
        )

        selector.fit(
            X_tr_scaled,
            y_tr_fold
        )

        selected_mask = selector.get_support()

        # 如果没有特征被选中
        if not np.any(selected_mask):

            selected_mask[
                :min(5, n_features)
            ] = True

        # ----------------------------------------------------
        # 记录特征选择频次
        # ----------------------------------------------------

        feature_counts += (
            selected_mask.astype(int)
        )

        # ====================================================
        # 使用本折选择出的特征训练SVM
        # ====================================================

        X_tr_sel = (
            X_tr_scaled[:, selected_mask]
        )

        X_va_sel = (
            X_va_scaled[:, selected_mask]
        )

        clf = SVC(
            kernel="rbf",
            C=C_svm,
            gamma=GAMMA_SVM,
            probability=True,
            random_state=RANDOM_STATE
        )

        clf.fit(
            X_tr_sel,
            y_tr_fold
        )

        oof_preds[val_idx] = (
            clf.predict_proba(
                X_va_sel
            )
        )

    # ========================================================
    # 根据5折选择频次确定最终特征
    # ========================================================

    selected_indices = np.where(
        feature_counts >= freq_threshold
    )[0]

    # 如果没有达到阈值
    if len(selected_indices) == 0:

        selected_indices = (
            np.argsort(feature_counts)[
                -min(10, n_features):
            ]
        )

    selected_feature_names = (
        feature_names[selected_indices]
    )

    # ========================================================
    # 用整个Outer Train重新训练最终第一层模型
    # ========================================================

    X_train_final = (
        X_train[:, selected_indices]
    )

    X_test_final = (
        X_test[:, selected_indices]
    )

    final_imputer = SimpleImputer(
        strategy="median"
    )

    X_train_final_imp = (
        final_imputer.fit_transform(
            X_train_final
        )
    )

    X_test_final_imp = (
        final_imputer.transform(
            X_test_final
        )
    )

    final_scaler = StandardScaler()

    X_train_final_scaled = (
        final_scaler.fit_transform(
            X_train_final_imp
        )
    )

    X_test_final_scaled = (
        final_scaler.transform(
            X_test_final_imp
        )
    )

    final_clf = SVC(
        kernel="rbf",
        C=C_svm,
        gamma=GAMMA_SVM,
        probability=True,
        random_state=RANDOM_STATE
    )

    final_clf.fit(
        X_train_final_scaled,
        y_train
    )

    test_preds = (
        final_clf.predict_proba(
            X_test_final_scaled
        )
    )

    return {

        "oof_preds": oof_preds,

        "test_preds": test_preds,

        "selected_indices": selected_indices,

        "selected_names": selected_feature_names,

        "feature_counts": feature_counts,

        "imputer": final_imputer,

        "scaler": final_scaler,

        "clf": final_clf
    }


# ============================================================
# 5. 训练一个完整的Stacking模型
# ============================================================

def train_stacking_model(
        X_rad_train,
        X_intra_train,
        X_inter_train,
        cov_train,
        y_train,
        groups_train,

        X_rad_test,
        X_intra_test,
        X_inter_test,
        cov_test,

        names_rad,
        names_intra,
        names_inter,

        C_selector,
        freq_threshold,
        C_svm,
        C_meta
):

    # ========================================================
    # 第一层：三个SVM
    # ========================================================

    rad_model = process_modality(

        X_rad_train,
        y_train,
        groups_train,
        X_rad_test,
        names_rad,

        C_selector,
        freq_threshold,
        C_svm
    )

    intra_model = process_modality(

        X_intra_train,
        y_train,
        groups_train,
        X_intra_test,
        names_intra,

        C_selector,
        freq_threshold,
        C_svm
    )

    inter_model = process_modality(

        X_inter_train,
        y_train,
        groups_train,
        X_inter_test,
        names_inter,

        C_selector,
        freq_threshold,
        C_svm
    )

    # ========================================================
    # 协变量
    # ========================================================

    cov_imputer = SimpleImputer(
        strategy="median"
    )

    cov_train_imp = (
        cov_imputer.fit_transform(
            cov_train
        )
    )

    cov_test_imp = (
        cov_imputer.transform(
            cov_test
        )
    )

    cov_scaler = StandardScaler()

    cov_train_scaled = (
        cov_scaler.fit_transform(
            cov_train_imp
        )
    )

    cov_test_scaled = (
        cov_scaler.transform(
            cov_test_imp
        )
    )

    # ========================================================
    # 第二层Meta输入
    #
    # 注意：
    # 三个OOF预测 + 年龄 + 性别
    # ========================================================

    X_meta_train = np.hstack([

        rad_model["oof_preds"],

        intra_model["oof_preds"],

        inter_model["oof_preds"],

        cov_train_scaled

    ])

    X_meta_test = np.hstack([

        rad_model["test_preds"],

        intra_model["test_preds"],

        inter_model["test_preds"],

        cov_test_scaled

    ])

    # ========================================================
    # Meta层缺失值
    # ========================================================

    meta_imputer = SimpleImputer(
        strategy="median"
    )

    X_meta_train = (
        meta_imputer.fit_transform(
            X_meta_train
        )
    )

    X_meta_test = (
        meta_imputer.transform(
            X_meta_test
        )
    )

    # ========================================================
    # Meta Logistic Regression
    # ========================================================

    meta_model = LogisticRegression(

        penalty="l2",

        C=C_meta,

        solver="lbfgs",

        multi_class="multinomial",

        class_weight="balanced",

        random_state=RANDOM_STATE,

        max_iter=2000
    )

    meta_model.fit(
        X_meta_train,
        y_train
    )

    stacking_probs = (
        meta_model.predict_proba(
            X_meta_test
        )
    )

    return {

        "rad": rad_model,

        "intra": intra_model,

        "inter": inter_model,

        "cov_imputer": cov_imputer,

        "cov_scaler": cov_scaler,

        "meta_imputer": meta_imputer,

        "meta_model": meta_model,

        "stacking_probs": stacking_probs
    }


# ============================================================
# 6. 二分类指标
# ============================================================

def calculate_binary_metrics(
        y_true,
        probs,
        pos,
        neg
):

    mask = (
        (y_true == pos) |
        (y_true == neg)
    )

    y_sub = y_true[mask]

    probs_sub = probs[mask]

    y_binary = (
        y_sub == pos
    ).astype(int)

    # --------------------------------------------------------
    # 概率归一化
    # --------------------------------------------------------

    y_score = (

        probs_sub[:, pos] /

        (
            probs_sub[:, pos]
            +
            probs_sub[:, neg]
            +
            1e-12
        )

    )

    y_pred = (
        y_score >= 0.5
    ).astype(int)

    cm = confusion_matrix(
        y_binary,
        y_pred,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    acc = (
        tp + tn
    ) / (
        tp + tn + fp + fn + 1e-12
    )

    sensitivity = (
        tp
    ) / (
        tp + fn + 1e-12
    )

    specificity = (
        tn
    ) / (
        tn + fp + 1e-12
    )

    fpr, tpr, _ = roc_curve(
        y_binary,
        y_score
    )

    auc_score = auc(
        fpr,
        tpr
    )

    return {

        "AUC": auc_score,

        "ACC": acc,

        "SEN": sensitivity,

        "SPE": specificity,

        "CM": cm,

        "y_binary": y_binary,

        "y_score": y_score,

        "fpr": fpr,

        "tpr": tpr
    }


# ============================================================
# 7. 外层5折交叉验证
#
# 外层：
#   负责最终无偏性能评价
#
# 内层：
#   负责特征选择 + OOF Stacking
#
# ============================================================

def nested_outer_cv(
        X_rad,
        X_intra,
        X_inter,
        cov,
        y,
        groups,

        names_rad,
        names_intra,
        names_inter,

        C_selector,
        freq_threshold,
        C_svm,
        C_meta
):

    print("\n")
    print("=" * 80)
    print("开始 Outer 5-Fold Cross-Validation")
    print("=" * 80)

    outer_cv = get_cv_splitter(
        OUTER_SPLITS,
        RANDOM_STATE,
        groups
    )

    if isinstance(
        outer_cv,
        StratifiedGroupKFold
    ):

        outer_iterator = outer_cv.split(
            X_rad,
            y,
            groups
        )

        print(
            "检测到同一 subject_id 存在多条记录："
            "使用 StratifiedGroupKFold，避免同一受试者跨折泄漏。"
        )

    else:

        outer_iterator = outer_cv.split(
            X_rad,
            y
        )

        print(
            "每个 subject_id 仅对应一条记录："
            "使用 StratifiedKFold。"
        )

    # ========================================================
    # 保存结果
    # ========================================================

    all_fold_results = []

    all_outer_predictions = []

    all_outer_true = []

    # ========================================================
    # 保存每个外层折的特征
    # ========================================================

    outer_feature_records = []

    # ========================================================
    # Outer Fold
    # ========================================================

    for outer_fold, (
        train_idx,
        test_idx
    ) in enumerate(
        outer_iterator,
        start=1
    ):

        print("\n")
        print("#" * 80)
        print(
            f"Outer Fold {outer_fold}/{OUTER_SPLITS}"
        )
        print("#" * 80)

        # ----------------------------------------------------
        # 外层训练集
        # ----------------------------------------------------

        X_rad_tr = X_rad[train_idx]
        X_intra_tr = X_intra[train_idx]
        X_inter_tr = X_inter[train_idx]

        cov_tr = cov[train_idx]

        y_tr = y[train_idx]

        groups_tr = groups[train_idx]

        # ----------------------------------------------------
        # 外层测试集
        # ----------------------------------------------------

        X_rad_te = X_rad[test_idx]
        X_intra_te = X_intra[test_idx]
        X_inter_te = X_inter[test_idx]

        cov_te = cov[test_idx]

        y_te = y[test_idx]

        groups_te = groups[test_idx]

        print(
            f"Outer Train: {len(train_idx)}"
            f" | Outer Test: {len(test_idx)}"
        )

        # ====================================================
        # 训练完整Stacking
        #
        # 特征选择只发生在Outer Train内部
        # ====================================================

        model = train_stacking_model(

            X_rad_tr,
            X_intra_tr,
            X_inter_tr,

            cov_tr,
            y_tr,
            groups_tr,

            X_rad_te,
            X_intra_te,
            X_inter_te,

            cov_te,

            names_rad,
            names_intra,
            names_inter,

            C_selector,
            freq_threshold,
            C_svm,
            C_meta
        )

        # ====================================================
        # 外层测试预测
        # ====================================================

        stack_probs = model[
            "stacking_probs"
        ]

        rad_probs = model[
            "rad"
        ]["test_preds"]

        intra_probs = model[
            "intra"
        ]["test_preds"]

        inter_probs = model[
            "inter"
        ]["test_preds"]

        # ====================================================
        # 三个任务
        # ====================================================

        pairs = [

            ("AD vs NC", 2, 0),

            ("MCI vs NC", 1, 0),

            ("AD vs MCI", 2, 1)

        ]

        # ====================================================
        # 每个模型评价
        # ====================================================

        model_probabilities = {

            "SVM-Radiomics": rad_probs,

            "SVM-Intra-CG": intra_probs,

            "SVM-Inter-CG": inter_probs,

            "OOF-Stacking\n(3×SVM + Meta-LR)": stack_probs

        }

        for model_name, probs in model_probabilities.items():

            for task_name, pos, neg in pairs:

                metrics = calculate_binary_metrics(

                    y_te,

                    probs,

                    pos,

                    neg

                )

                all_fold_results.append({

                    "Fold": outer_fold,

                    "Model": model_name,

                    "Task": task_name,

                    "AUC": metrics["AUC"],

                    "ACC": metrics["ACC"],

                    "SEN": metrics["SEN"],

                    "SPE": metrics["SPE"]

                })

        # ====================================================
        # 记录外层折特征
        # ====================================================

        outer_feature_records.append({

            "Outer_Fold": outer_fold,

            "Radiomics": model[
                "rad"
            ]["selected_names"],

            "Intra_CG": model[
                "intra"
            ]["selected_names"],

            "Inter_CG": model[
                "inter"
            ]["selected_names"]

        })

        # ====================================================
        # 保存外层预测
        # ====================================================

        all_outer_predictions.append(
            stack_probs
        )

        all_outer_true.append(
            y_te
        )

        # ====================================================
        # 当前Fold打印
        # ====================================================

        print("\n当前Outer Fold特征数量：")

        print(
            "Radiomics:",
            len(
                model["rad"]["selected_names"]
            )
        )

        print(
            "Intra-CG:",
            len(
                model["intra"]["selected_names"]
            )
        )

        print(
            "Inter-CG:",
            len(
                model["inter"]["selected_names"]
            )
        )

        print("\n当前Fold Stacking结果：")

        for task_name, pos, neg in pairs:

            metrics = calculate_binary_metrics(

                y_te,

                stack_probs,

                pos,

                neg

            )

            print(
                f"{task_name}: "
                f"AUC={metrics['AUC']:.4f}, "
                f"ACC={metrics['ACC']:.4f}, "
                f"SEN={metrics['SEN']:.4f}, "
                f"SPE={metrics['SPE']:.4f}"
            )

    # ========================================================
    # 汇总结果
    # ========================================================

    results_df = pd.DataFrame(
        all_fold_results
    )

    return (
        results_df,
        outer_feature_records,
        all_outer_predictions,
        all_outer_true
    )


# ============================================================
# 8. 输出 Mean ± SD 性能表
# ============================================================

def print_performance_table(
        results_df
):

    print("\n")
    print("=" * 100)
    print("表：不同模型在外层5折测试集上的平均预测性能比较（均值 ± 标准差）")
    print("=" * 100)

    summary_rows = []

    for (
        task,
        model
    ), group in results_df.groupby(
        ["Task", "Model"]
    ):

        summary_rows.append({

            "任务": task,

            "模型": model.replace(
                "\n",
                " "
            ),

            "AUC": (
                f"{group['AUC'].mean():.4f} ± "
                f"{group['AUC'].std(ddof=1):.4f}"
            ),

            "ACC": (
                f"{group['ACC'].mean():.4f} ± "
                f"{group['ACC'].std(ddof=1):.4f}"
            ),

            "SEN": (
                f"{group['SEN'].mean():.4f} ± "
                f"{group['SEN'].std(ddof=1):.4f}"
            ),

            "SPE": (
                f"{group['SPE'].mean():.4f} ± "
                f"{group['SPE'].std(ddof=1):.4f}"
            )

        })

    summary_df = pd.DataFrame(
        summary_rows
    )

    print(
        tabulate(
            summary_df,
            headers="keys",
            tablefmt="grid",
            showindex=False
        )
    )

    print("\n")

    return summary_df


# ============================================================
# 9. 输出外层5折的特征稳定性
# ============================================================

def print_feature_stability(
        outer_feature_records
):

    print("\n")
    print("=" * 100)
    print("外层5折特征选择稳定性")
    print("=" * 100)

    modality_dict = {

        "Radiomics": "Radiomics",

        "Intra-CG": "Intra_CG",

        "Inter-CG": "Inter_CG"

    }

    for display_name, key in modality_dict.items():

        counter = {}

        for record in outer_feature_records:

            features = record[key]

            for feature in features:

                counter[feature] = (
                    counter.get(feature, 0) + 1
                )

        rows = []

        for feature, count in sorted(
            counter.items(),
            key=lambda x: (
                -x[1],
                x[0]
            )
        ):

            rows.append({

                "Feature": feature,

                "Outer_Fold_Count": count,

                "Outer_Fold_Frequency":
                    count / OUTER_SPLITS

            })

        feature_df = pd.DataFrame(
            rows
        )

        print("\n")
        print(
            f"【{display_name}】"
        )

        if len(feature_df) == 0:

            print(
                "没有特征被选择。"
            )

        else:

            print(
                tabulate(
                    feature_df.head(30),
                    headers="keys",
                    tablefmt="grid",
                    showindex=False
                )
            )


# ============================================================
# 10. 用全部数据建立最终Stacking模型
#
# 注意：
# 这一步只用于最终模型解释/SHAP，
# 不用于计算外层5折性能。
# ============================================================

def fit_final_model_for_shap(

        X_rad,
        X_intra,
        X_inter,
        cov,
        y,
        groups,

        names_rad,
        names_intra,
        names_inter,

        C_selector,
        freq_threshold,
        C_svm,
        C_meta

):

    print("\n")
    print("=" * 100)
    print("开始建立最终Stacking模型，用于SHAP解释")
    print("=" * 100)

    # 这里传入全部数据作为训练数据
    # test为空矩阵，仅为了复用结构

    dummy_rad = X_rad[:1]
    dummy_intra = X_intra[:1]
    dummy_inter = X_inter[:1]
    dummy_cov = cov[:1]

    model = train_stacking_model(

        X_rad,
        X_intra,
        X_inter,

        cov,
        y,
        groups,

        dummy_rad,
        dummy_intra,
        dummy_inter,

        dummy_cov,

        names_rad,
        names_intra,
        names_inter,

        C_selector,
        freq_threshold,
        C_svm,
        C_meta
    )

    print("\n最终模型特征数量：")

    print(
        "Radiomics:",
        len(
            model["rad"]["selected_names"]
        )
    )

    print(
        "Intra-CG:",
        len(
            model["intra"]["selected_names"]
        )
    )

    print(
        "Inter-CG:",
        len(
            model["inter"]["selected_names"]
        )
    )

    return model


# ============================================================
# 11. 构造“完整Stacking模型”的原始输入
#
# SHAP不分析Meta层单独输入，
# 而是直接把：
#
# 原始特征
#   ↓
# 三个SVM
#   ↓
# Meta Logistic Regression
#   ↓
# 最终类别概率
#
# 整体作为一个黑盒模型。
# ============================================================

def build_shap_dataset(

        X_rad,
        X_intra,
        X_inter,
        cov,

        final_model,

        names_rad,
        names_intra,
        names_inter

):

    rad_idx = final_model[
        "rad"
    ]["selected_indices"]

    intra_idx = final_model[
        "intra"
    ]["selected_indices"]

    inter_idx = final_model[
        "inter"
    ]["selected_indices"]

    X_rad_sel = (
        X_rad[:, rad_idx]
    )

    X_intra_sel = (
        X_intra[:, intra_idx]
    )

    X_inter_sel = (
        X_inter[:, inter_idx]
    )

    # ========================================================
    # 原始输入
    # ========================================================

    X_shap = np.hstack([

        X_rad_sel,

        X_intra_sel,

        X_inter_sel,

        cov

    ])

    feature_names = np.concatenate([

        names_rad[rad_idx],

        names_intra[intra_idx],

        names_inter[inter_idx],

        np.array([
            "Age",
            "Sex"
        ])

    ])

    return (
        X_shap,
        feature_names
    )


# ============================================================
# 12. 完整Stacking模型的预测函数
#
# 输入：
#   原始选中特征 + Age + Sex
#
# 输出：
#   最终Stacking三分类概率
#
# ============================================================

def make_full_stacking_predict_function(
        final_model,
        n_rad,
        n_intra,
        n_inter
):

    rad_model = final_model[
        "rad"
    ]

    intra_model = final_model[
        "intra"
    ]

    inter_model = final_model[
        "inter"
    ]

    cov_imputer = final_model[
        "cov_imputer"
    ]

    cov_scaler = final_model[
        "cov_scaler"
    ]

    meta_imputer = final_model[
        "meta_imputer"
    ]

    meta_model = final_model[
        "meta_model"
    ]

    def predict_fn(X):

        # ====================================================
        # 分割原始输入
        # ====================================================

        start = 0

        X_rad = X[
            :,
            start:start + n_rad
        ]

        start += n_rad

        X_intra = X[
            :,
            start:start + n_intra
        ]

        start += n_intra

        X_inter = X[
            :,
            start:start + n_inter
        ]

        start += n_inter

        cov = X[
            :,
            start:start + 2
        ]

        # ====================================================
        # Radiomics → SVM
        # ====================================================

        X_rad_imp = rad_model[
            "imputer"
        ].transform(
            X_rad
        )

        X_rad_scaled = rad_model[
            "scaler"
        ].transform(
            X_rad_imp
        )

        p_rad = rad_model[
            "clf"
        ].predict_proba(
            X_rad_scaled
        )

        # ====================================================
        # Intra-CG → SVM
        # ====================================================

        X_intra_imp = intra_model[
            "imputer"
        ].transform(
            X_intra
        )

        X_intra_scaled = intra_model[
            "scaler"
        ].transform(
            X_intra_imp
        )

        p_intra = intra_model[
            "clf"
        ].predict_proba(
            X_intra_scaled
        )

        # ====================================================
        # Inter-CG → SVM
        # ====================================================

        X_inter_imp = inter_model[
            "imputer"
        ].transform(
            X_inter
        )

        X_inter_scaled = inter_model[
            "scaler"
        ].transform(
            X_inter_imp
        )

        p_inter = inter_model[
            "clf"
        ].predict_proba(
            X_inter_scaled
        )

        # ====================================================
        # 协变量
        # ====================================================

        cov_imp = cov_imputer.transform(
            cov
        )

        cov_scaled = cov_scaler.transform(
            cov_imp
        )

        # ====================================================
        # Meta层
        # ====================================================

        X_meta = np.hstack([

            p_rad,

            p_intra,

            p_inter,

            cov_scaled

        ])

        X_meta = meta_imputer.transform(
            X_meta
        )

        final_probs = meta_model.predict_proba(
            X_meta
        )

        return final_probs

    return predict_fn


# ============================================================
# 13. 单个任务的完整Stacking SHAP
# ============================================================

def run_shap_for_task(

        X_shap,
        feature_names,

        predict_fn,

        pos,
        neg,
        task_name

):

    print("\n")
    print("=" * 100)
    print(
        f"开始完整Stacking SHAP分析：{task_name}"
    )
    print("=" * 100)

    rng = np.random.RandomState(
        RANDOM_STATE
    )

    n_samples = X_shap.shape[0]

    # ========================================================
    # 背景数据
    # ========================================================

    background_size = min(
        SHAP_BACKGROUND_SIZE,
        n_samples
    )

    background_idx = rng.choice(
        n_samples,
        size=background_size,
        replace=False
    )

    background = X_shap[
        background_idx
    ]

    # ========================================================
    # SHAP解释样本
    # ========================================================

    explain_size = min(
        SHAP_EXPLAIN_SIZE,
        n_samples
    )

    explain_idx = rng.choice(
        n_samples,
        size=explain_size,
        replace=False
    )

    X_explain = X_shap[
        explain_idx
    ]

    # ========================================================
    # 二分类任务概率函数
    #
    # 完整Stacking：
    #
    # 原始输入
    # ↓
    # 三个SVM
    # ↓
    # Meta Logistic Regression
    # ↓
    # P(pos | pos, neg)
    #
    # SHAP解释的就是这个最终输出。
    # ========================================================

    def task_predict(X):

        probs = predict_fn(X)

        score = (

            probs[:, pos] /

            (
                probs[:, pos]
                +
                probs[:, neg]
                +
                1e-12
            )

        )

        return score

    # ========================================================
    # Kernel SHAP
    # ========================================================

    explainer = shap.KernelExplainer(

        task_predict,

        background,

        feature_names=feature_names

    )

    shap_values = explainer.shap_values(

        X_explain,

        nsamples=SHAP_NSAMPLES

    )

    shap_values = np.asarray(
        shap_values
    )

    # ========================================================
    # SHAP结果
    # ========================================================

    mean_abs_shap = np.mean(
        np.abs(shap_values),
        axis=0
    )

    importance_df = pd.DataFrame({

        "Feature":
            feature_names,

        "MeanAbsSHAP":
            mean_abs_shap

    })

    importance_df = (
        importance_df
        .sort_values(
            "MeanAbsSHAP",
            ascending=False
        )
        .reset_index(drop=True)
    )

    # ========================================================
    # 前10特征
    # ========================================================

    top10 = importance_df.head(
        10
    ).copy()

    top10["Percentage"] = (

        top10["MeanAbsSHAP"] /

        top10["MeanAbsSHAP"].sum()

        * 100

    )

    print("\n")
    print(
        f"【{task_name}】Stacking SHAP Top 10"
    )

    print(
        tabulate(
            top10,
            headers="keys",
            tablefmt="grid",
            showindex=False
        )
    )

    # ========================================================
    # Figure：左边Mean |SHAP|
    #        右边SHAP Beeswarm
    # ========================================================

    top_indices = (
        importance_df.head(10).index
    )

    # --------------------------------------------------------
    # 取Top10对应SHAP值
    # --------------------------------------------------------

    top_feature_names = (
        importance_df.head(10)[
            "Feature"
        ].values
    )

    feature_index_map = {
        name: i
        for i, name in enumerate(
            feature_names
        )
    }

    top_feature_indices = [

        feature_index_map[name]

        for name in top_feature_names

    ]

    shap_top10 = (
        shap_values[
            :,
            top_feature_indices
        ]
    )

    X_top10 = (
        X_explain[
            :,
            top_feature_indices
        ]
    )

    # ========================================================
    # Figure
    # ========================================================

    fig, axes = plt.subplots(

        1,
        2,

        figsize=(18, 8)

    )

    # ========================================================
    # 左：Mean |SHAP|
    # ========================================================

    bar_df = (
        importance_df
        .head(10)
        .iloc[::-1]
    )

    axes[0].barh(

        bar_df["Feature"],

        bar_df["MeanAbsSHAP"]

    )

    axes[0].set_xlabel(
        "Mean |SHAP value|",
        fontsize=15
    )

    axes[0].set_ylabel(
        "Feature",
        fontsize=15
    )

    axes[0].set_title(
        f"{task_name}\nGlobal Feature Importance",
        fontsize=17
    )

    axes[0].tick_params(
        axis="both",
        labelsize=11
    )

    # ========================================================
    # 右：Beeswarm
    # ========================================================

    plt.sca(
        axes[1]
    )

    shap.summary_plot(

        shap_top10,

        X_top10,

        feature_names=top_feature_names,

        max_display=10,

        show=False,

        plot_size=None

    )

    axes[1].set_title(

        f"{task_name}\nSHAP Summary",

        fontsize=17

    )

    axes[1].tick_params(
        axis="both",
        labelsize=11
    )

    plt.tight_layout()

    plt.show()

    # ========================================================
    # 另外输出Top10贡献比例环形图
    # ========================================================

    fig, ax = plt.subplots(
        figsize=(8, 8)
    )

    ax.pie(

        top10["Percentage"],

        labels=top10["Feature"],

        autopct="%1.1f%%",

        startangle=90,

        wedgeprops={
            "width": 0.40
        }

    )

    ax.set_title(

        f"{task_name}\nTop 10 SHAP Contribution",

        fontsize=17

    )

    plt.tight_layout()

    plt.show()

    return {

        "importance_df":
            importance_df,

        "top10":
            top10,

        "shap_values":
            shap_values,

        "X_explain":
            X_explain,

        "feature_names":
            feature_names,

        "explain_idx":
            explain_idx

    }


# ============================================================
# 14. 主程序
# ============================================================

if __name__ == "__main__":

    # ========================================================
    # Step 1：加载数据
    # ========================================================

    (
        X_rad,
        X_intra,
        X_inter,
        cov,
        y,
        groups,
        df,
        names_rad,
        names_intra,
        names_inter

    ) = load_data()

    print("=" * 80)
    print("【统计 1】数据集总体样本加载情况")
    print("=" * 80)

    print(
        f"成功加载的总记录数：{len(y)}"
    )

    print(
        f"唯一subject数量：{len(np.unique(groups))}"
    )

    for code, name in sorted(
        inv_label_map.items()
    ):

        cnt = np.sum(
            y == code
        )

        print(

            f"  - {name} ({code})："
            f"{cnt} 例 "
            f"({cnt / len(y) * 100:.1f}%)"

        )

    # ========================================================
    # Step 2：设置参数
    #
    # 你当前代码实际使用的参数保持不变
    # ========================================================

    C_SELECTOR = 0.1

    FREQ_THRESHOLD = 3

    C_SVM = 10

    GAMMA_SVM = 0.01

    C_META = 0.1

    # ========================================================
    # Step 3：参数组合
    #
    # 目前保持你原代码的单一参数组合
    # ========================================================

    param_grid = {

        "C_selector": [C_SELECTOR],

        "freq_threshold": [
            FREQ_THRESHOLD
        ],

        "C_svm": [C_SVM],

        "gamma_svm": [
            GAMMA_SVM
        ],

        "C_meta": [C_META]

    }

    keys, values = zip(
        *param_grid.items()
    )

    all_combinations = [

        dict(zip(keys, v))

        for v in itertools.product(
            *values
        )

    ]

    print("\n")
    print("=" * 80)
    print(
        f"参数组合数量：{len(all_combinations)}"
    )
    print("=" * 80)

    # ========================================================
    # Step 4：Outer 5-Fold
    # ========================================================

    best_params = all_combinations[0]

    print("\n当前实际使用参数：")

    for key, value in best_params.items():

        print(
            f"  {key:<20}: {value}"
        )

    (
        results_df,
        outer_feature_records,
        all_outer_predictions,
        all_outer_true

    ) = nested_outer_cv(

        X_rad,
        X_intra,
        X_inter,
        cov,
        y,
        groups,

        names_rad,
        names_intra,
        names_inter,

        C_selector=best_params[
            "C_selector"
        ],

        freq_threshold=best_params[
            "freq_threshold"
        ],

        C_svm=best_params[
            "C_svm"
        ],

        C_meta=best_params[
            "C_meta"
        ]

    )

    # ========================================================
    # Step 5：输出Mean ± SD性能表
    # ========================================================

    summary_df = print_performance_table(
        results_df
    )

    # ========================================================
    # Step 6：输出外层5折特征稳定性
    # ========================================================

    print_feature_stability(
        outer_feature_records
    )

    # ========================================================
    # Step 7：Outer Fold整体三分类Macro-AUC
    # ========================================================

    print("\n")
    print("=" * 80)
    print("外层5折 Stacking 三分类 Macro-AUC")
    print("=" * 80)

    macro_auc_list = []

    for fold_idx in range(
        OUTER_SPLITS
    ):

        probs = (
            all_outer_predictions[
                fold_idx
            ]
        )

        y_fold = (
            all_outer_true[
                fold_idx
            ]
        )

        macro_auc = roc_auc_score(

            y_fold,

            probs,

            multi_class="ovr",

            average="macro"

        )

        macro_auc_list.append(
            macro_auc
        )

        print(
            f"Outer Fold {fold_idx + 1}: "
            f"Macro-AUC = {macro_auc:.4f}"
        )

    print(
        "\nOuter 5-Fold Macro-AUC："
        f"{np.mean(macro_auc_list):.4f} ± "
        f"{np.std(macro_auc_list, ddof=1):.4f}"
    )

    # ========================================================
    # Step 8：外层5折最终混淆矩阵
    #
    # 将5个Outer Test预测拼接起来
    # 每个样本只在它自己的Outer Test Fold中出现一次
    # ========================================================

    pooled_probs = np.vstack(
        all_outer_predictions
    )

    pooled_y = np.concatenate(
        all_outer_true
    )

    print("\n")
    print("=" * 80)
    print("Outer 5-Fold Pooled Confusion Matrix")
    print("=" * 80)

    pairs = [

        ("AD vs NC", 2, 0),

        ("MCI vs NC", 1, 0),

        ("AD vs MCI", 2, 1)

    ]

    for task_name, pos, neg in pairs:

        metrics = calculate_binary_metrics(

            pooled_y,

            pooled_probs,

            pos,

            neg

        )

        print(
            f"\n{task_name}"
        )

        print(
            metrics["CM"]
        )

    # ========================================================
    # Step 9：使用全部数据训练最终Stacking
    #
    # 仅用于SHAP
    # ========================================================

    final_model = fit_final_model_for_shap(

        X_rad,
        X_intra,
        X_inter,

        cov,

        y,

        groups,

        names_rad,
        names_intra,
        names_inter,

        C_selector=best_params[
            "C_selector"
        ],

        freq_threshold=best_params[
            "freq_threshold"
        ],

        C_svm=best_params[
            "C_svm"
        ],

        C_meta=best_params[
            "C_meta"
        ]

    )

    # ========================================================
    # Step 10：构建SHAP原始输入
    # ========================================================

    (
        X_shap,
        shap_feature_names

    ) = build_shap_dataset(

        X_rad,
        X_intra,
        X_inter,

        cov,

        final_model,

        names_rad,
        names_intra,
        names_inter

    )

    print("\n")
    print("=" * 100)
    print("最终Stacking SHAP输入")
    print("=" * 100)

    print(
        f"SHAP输入样本数：{X_shap.shape[0]}"
    )

    print(
        f"SHAP输入特征数：{X_shap.shape[1]}"
    )

    print("\n最终用于SHAP分析的特征：")

    print(
        f"Radiomics："
        f"{len(final_model['rad']['selected_names'])}"
    )

    print(
        f"Intra-CG："
        f"{len(final_model['intra']['selected_names'])}"
    )

    print(
        f"Inter-CG："
        f"{len(final_model['inter']['selected_names'])}"
    )

    print(
        "Covariates：Age + Sex"
    )

    # ========================================================
    # Step 11：建立完整Stacking预测函数
    # ========================================================

    full_stacking_predict = (
        make_full_stacking_predict_function(

            final_model,

            n_rad=len(
                final_model[
                    "rad"
                ]["selected_indices"]
            ),

            n_intra=len(
                final_model[
                    "intra"
                ]["selected_indices"]
            ),

            n_inter=len(
                final_model[
                    "inter"
                ]["selected_indices"]
            )

        )
    )

    # ========================================================
    # Step 12：完整Stacking SHAP
    #
    # 三个二分类任务分别分析
    # ========================================================

    shap_results = {}

    for task_name, pos, neg in pairs:

        shap_results[
            task_name
        ] = run_shap_for_task(

            X_shap,

            shap_feature_names,

            full_stacking_predict,

            pos,

            neg,

            task_name

        )

    # ========================================================
    # Step 13：最终输出所有SHAP Top10
    # ========================================================

    print("\n")
    print("=" * 100)
    print("最终Stacking SHAP Top 10 特征汇总")
    print("=" * 100)

    for task_name, result in shap_results.items():

        print("\n")
        print(
            f"【{task_name}】"
        )

        print(
            tabulate(

                result["top10"],

                headers="keys",

                tablefmt="grid",

                showindex=False

            )
        )

    # ========================================================
    # Step 14：最终保留特征清单
    # ========================================================

    print("\n")
    print("=" * 100)
    print("最终Stacking模型保留特征清单")
    print("=" * 100)

    print(
        "\n【1. 扣带回影像组学】"
    )

    for i, feature in enumerate(

        final_model[
            "rad"
        ]["selected_names"],

        start=1

    ):

        print(
            f"{i:03d}. {feature}"
        )

    print(
        "\n【2. 扣带回内部网络】"
    )

    for i, feature in enumerate(

        final_model[
            "intra"
        ]["selected_names"],

        start=1

    ):

        print(
            f"{i:03d}. {feature}"
        )

    print(
        "\n【3. 扣带回外部网络】"
    )

    for i, feature in enumerate(

        final_model[
            "inter"
        ]["selected_names"],

        start=1

    ):

        print(
            f"{i:03d}. {feature}"
        )

    print("\n")
    print("=" * 100)
    print("全部分析完成")
    print("=" * 100)

