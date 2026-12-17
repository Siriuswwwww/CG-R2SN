# import os
# import itertools
# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt
# import seaborn as sns
#
# from tabulate import tabulate
#
# from sklearn.model_selection import (
#     StratifiedKFold,
#     StratifiedGroupKFold
# )
# from sklearn.preprocessing import StandardScaler
# from sklearn.feature_selection import SelectFromModel
# from sklearn.svm import SVC
# from sklearn.linear_model import LogisticRegression
# from sklearn.impute import SimpleImputer
# from sklearn.metrics import (
#     confusion_matrix,
#     roc_curve,
#     roc_auc_score
# )
#
#
# # ============================================================
# # 1. 核心配置
# # ============================================================
# plt.rcParams["font.sans-serif"] = ["SimHei", "DejaVu Sans"]
# plt.rcParams["axes.unicode_minus"] = False
#
# target_classes = ["NC", "MCI", "AD"]
#
# # 数据加载仍然使用原来的标签编码
# label_map = {"NC": 0, "MCI": 1, "AD": 2}
# inv_label_map = {0: "NC", 1: "MCI", 2: "AD"}
#
# label_name = "临床诊断"
# excel_path = r"example/data\data_nii\特征汇总.xlsx"
#
# centers = ["T2", "T3", "T4"]
#
# RESULT_DIR = r"example/project\result"
#
# RANDOM_STATE = 42
#
# # 外层：独立测试评估
# OUTER_SPLITS = 5
#
# # 搜索内层：参数选择
# SEARCH_SPLITS = 5
#
# # Stacking内部：构造OOF与统计特征选择次数
# STACK_SPLITS = 5
#
# # 选择次数严格大于3，即至少4次
# MIN_SELECTION_COUNT = 4
#
# # 保留前面版本的24组参数范围
# PARAM_GRID = {
#     "C_selector": [0.1, 0.5],
#     "C_svm": [0.1, 1.0, 10.0],
#     "gamma_svm": ["scale", 0.01],
#     "C_meta": [0.1, 1.0]
# }
#
# # 任务名称、原始阳性标签、原始阴性标签
# TASKS = [
#     ("AD vs NC", 2, 0),
#     ("MCI vs NC", 1, 0),
#     ("AD vs MCI", 2, 1)
# ]
#
#
# # ============================================================
# # 2. 原始数据读取函数：保留原读取逻辑
# # ============================================================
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
#             p_rad = os.path.join(
#                 base, "radiomics", f"{r.subject_id}.csv"
#             )
#             p_in = os.path.join(
#                 base, "CG_R2SN", f"{r.subject_id}.csv"
#             )
#             p_out = os.path.join(
#                 base, "other_R2SN", f"{r.subject_id}.csv"
#             )
#
#             if all(map(os.path.exists, [p_rad, p_in, p_out])):
#                 df_rad = pd.read_csv(p_rad)
#                 df_in = pd.read_csv(p_in)
#                 df_out = pd.read_csv(p_out)
#
#                 X_rad.append(df_rad.values.flatten())
#                 X_intra.append(df_in.values.flatten())
#                 X_inter.append(df_out.values.flatten())
#                 cov.append([
#                     r["年龄"],
#                     1 if "男" in str(r["性别"]) else 0
#                 ])
#                 y.append(label_map[r[label_name]])
#
#                 if not got_names:
#                     # --- 1. 扣带回影像组学特征 ---
#                     names_rad_list = []
#
#                     for i in range(df_rad.shape[0]):
#                         hemi = "L" if i % 2 == 0 else "R"
#                         sub_id = (i // 2) + 1
#
#                         for col in df_rad.columns:
#                             names_rad_list.append(
#                                 f"Rad_R{sub_id}_{hemi}_{col}"
#                             )
#
#                     names_rad = np.array(names_rad_list)
#
#                     # --- 2. 扣带回内部网络特征 ---
#                     names_intra_list = []
#                     is_14x14 = (df_in.shape[1] == 14)
#
#                     for i in range(df_in.shape[0]):
#                         src_hemi = "L" if i % 2 == 0 else "R"
#                         src_sub = (i // 2) + 1
#
#                         for j in range(df_in.shape[1]):
#                             if is_14x14:
#                                 tgt_hemi = "L" if j % 2 == 0 else "R"
#                                 tgt_sub = (j // 2) + 1
#
#                                 names_intra_list.append(
#                                     f"Intra_R{src_sub}{src_hemi}"
#                                     f"-R{tgt_sub}{tgt_hemi}"
#                                 )
#                             else:
#                                 col_name = df_in.columns[j]
#
#                                 names_intra_list.append(
#                                     f"Intra_R{src_sub}{src_hemi}_{col_name}"
#                                 )
#
#                     names_intra = np.array(names_intra_list)
#
#                     # --- 3. 扣带回外部网络特征 ---
#                     names_inter_list = []
#
#                     for i in range(df_out.shape[0]):
#                         src_hemi = "L" if i % 2 == 0 else "R"
#                         src_sub = (i // 2) + 1
#
#                         for j in range(df_out.shape[1]):
#                             col_name = df_out.columns[j]
#
#                             names_inter_list.append(
#                                 f"Inter_R{src_sub}{src_hemi}_{col_name}"
#                             )
#
#                     names_inter = np.array(names_inter_list)
#
#                     got_names = True
#
#                 break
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
# # ============================================================
# # 3. 获取成功加载样本的subject_id
# #    不修改原始load_data()
# # ============================================================
# def loaded_groups(df):
#     ids = []
#
#     # 使用与load_data相同的行顺序、路径条件和break规则
#     for _, r in df.iterrows():
#         for c in centers:
#             base = rf"example/data\data_clean\R2SN\{c}\{c}_CG"
#
#             paths = [
#                 os.path.join(
#                     base,
#                     folder,
#                     f"{r.subject_id}.csv"
#                 )
#                 for folder in [
#                     "radiomics",
#                     "CG_R2SN",
#                     "other_R2SN"
#                 ]
#             ]
#
#             if all(os.path.exists(p) for p in paths):
#                 ids.append(str(r.subject_id))
#                 break
#
#     return np.asarray(ids)
#
#
# # ============================================================
# # 4. 交叉验证划分与预处理工具
# # ============================================================
# class NoSelectedFeaturesError(ValueError):
#     pass
#
#
# def make_splits(y, groups, n_splits, seed):
#     """
#     当前任务标签必须为0和1。
#
#     无重复subject_id：StratifiedKFold
#     有重复subject_id：StratifiedGroupKFold
#     """
#
#     if not np.array_equal(np.unique(y), [0, 1]):
#         raise ValueError(
#             "当前任务必须包含二分类标签0和1。"
#         )
#
#     repeated = len(np.unique(groups)) < len(groups)
#     dummy = np.zeros((len(y), 1))
#
#     if repeated:
#         cv = StratifiedGroupKFold(
#             n_splits=n_splits,
#             shuffle=True,
#             random_state=seed
#         )
#         splits = list(cv.split(dummy, y, groups))
#
#     else:
#         cv = StratifiedKFold(
#             n_splits=n_splits,
#             shuffle=True,
#             random_state=seed
#         )
#         splits = list(cv.split(dummy, y))
#
#     for train_idx, val_idx in splits:
#         if (
#             len(np.unique(y[train_idx])) != 2
#             or len(np.unique(y[val_idx])) != 2
#         ):
#             raise ValueError(
#                 "某折缺少类别，请检查独立受试者数量。"
#             )
#
#         if set(groups[train_idx]) & set(groups[val_idx]):
#             raise ValueError(
#                 "同一受试者跨训练折和验证/测试折。"
#             )
#
#     return splits
#
#
# def take_blocks(blocks, indices):
#     return tuple(
#         block[indices]
#         for block in blocks
#     )
#
#
# def make_lr(C, l1=False, balanced=False):
#     """兼容新旧scikit-learn的正则化参数。"""
#
#     import sklearn
#
#     major, minor = [
#         int(v)
#         for v in sklearn.__version__.split(".")[:2]
#     ]
#
#     kwargs = {
#         "C": C,
#         "solver": "liblinear" if l1 else "lbfgs",
#         "class_weight": "balanced" if balanced else None,
#         "max_iter": 5000,
#         "random_state": RANDOM_STATE
#     }
#
#     if (major, minor) >= (1, 8):
#         kwargs["l1_ratio"] = 1.0 if l1 else 0.0
#     else:
#         kwargs["penalty"] = "l1" if l1 else "l2"
#
#     return LogisticRegression(**kwargs)
#
#
# def preprocess_fit(X_train, X_test):
#     """
#     保留处理顺序：
#     中位数填补 → StandardScaler
#
#     只在当前训练数据上fit。
#     """
#
#     imputer = SimpleImputer(
#         strategy="median",
#         keep_empty_features=True
#     )
#
#     train_imp = imputer.fit_transform(X_train)
#     test_imp = imputer.transform(X_test)
#
#     scaler = StandardScaler()
#
#     train_scaled = scaler.fit_transform(train_imp)
#     test_scaled = scaler.transform(test_imp)
#
#     return train_scaled, test_scaled
#
#
# # ============================================================
# # 5. 三模态二分类Stacking
# # ============================================================
# def run_pipeline(
#     params,
#     blocks_train,
#     blocks_test,
#     cov_train,
#     cov_test,
#     y_train,
#     groups_train,
#     feature_names
# ):
#     """
#     保留原有核心逻辑：
#
#     每个模态：
#         Stacking五折内预处理、L1筛选、SVM训练
#         → OOF概率
#         → 统计特征选择次数
#         → 保留>3次的特征
#         → 全部当前训练数据重训SVM
#
#     第二层：
#         三个模态OOF概率 + 年龄、性别
#         → LogisticRegression
#
#     本函数不接收验证/测试标签。
#     """
#
#     stack_splits = make_splits(
#         y_train,
#         groups_train,
#         STACK_SPLITS,
#         RANDOM_STATE
#     )
#
#     def process_modality(
#         X_train,
#         X_test,
#         names,
#         modality
#     ):
#         # 保留两个类别概率作为元特征
#         oof = np.zeros((len(y_train), 2))
#
#         counts = np.zeros(
#             X_train.shape[1],
#             dtype=int
#         )
#
#         for fold, (train_idx, val_idx) in enumerate(
#             stack_splits,
#             start=1
#         ):
#             # 当前Stacking折内拟合预处理
#             X_tr, X_va = preprocess_fit(
#                 X_train[train_idx],
#                 X_train[val_idx]
#             )
#
#             # 当前折内L1筛选
#             selector = SelectFromModel(
#                 estimator=make_lr(
#                     params["C_selector"],
#                     l1=True
#                 ),
#                 threshold=1e-5
#             )
#
#             selector.fit(
#                 X_tr,
#                 y_train[train_idx]
#             )
#
#             mask = selector.get_support()
#
#             if not mask.any():
#                 raise NoSelectedFeaturesError(
#                     f"{modality}："
#                     f"Stacking第{fold}折无特征。"
#                 )
#
#             counts += mask.astype(int)
#
#             # 当前折SVM
#             svm = SVC(
#                 kernel="rbf",
#                 C=params["C_svm"],
#                 gamma=params["gamma_svm"],
#                 probability=True,
#                 random_state=RANDOM_STATE
#             )
#
#             svm.fit(
#                 X_tr[:, mask],
#                 y_train[train_idx]
#             )
#
#             if not np.array_equal(
#                 svm.classes_,
#                 [0, 1]
#             ):
#                 raise ValueError(
#                     "SVM概率列顺序错误。"
#                 )
#
#             # 验证样本未参与当前折预处理、筛选和SVM拟合
#             oof[val_idx] = svm.predict_proba(
#                 X_va[:, mask]
#             )
#
#         # 严格选择次数大于3，即4次或5次
#         selected_indices = np.flatnonzero(
#             counts >= MIN_SELECTION_COUNT
#         )
#
#         if len(selected_indices) == 0:
#             raise NoSelectedFeaturesError(
#                 f"{modality}："
#                 f"没有特征达到至少4/5次。"
#             )
#
#         # 保留原来的频次筛选后重训方式
#         X_train_final, X_test_final = preprocess_fit(
#             X_train[:, selected_indices],
#             X_test[:, selected_indices]
#         )
#
#         final_svm = SVC(
#             kernel="rbf",
#             C=params["C_svm"],
#             gamma=params["gamma_svm"],
#             probability=True,
#             random_state=RANDOM_STATE
#         )
#
#         final_svm.fit(
#             X_train_final,
#             y_train
#         )
#
#         selected_table = pd.DataFrame({
#             "特征类别": modality,
#             "原始列索引_从0开始": selected_indices,
#             "特征名称": names[selected_indices],
#             "五折选择次数": counts[selected_indices],
#             "保留条件": "选择次数>3（至少4/5次）"
#         })
#
#         return (
#             oof,
#             final_svm.predict_proba(X_test_final),
#             selected_table
#         )
#
#     train_preds = []
#     test_preds = []
#     selected_tables = []
#
#     modality_names = [
#         "扣带回影像组学",
#         "扣带回内部网络",
#         "扣带回外部网络"
#     ]
#
#     for X_tr, X_te, names, modality in zip(
#         blocks_train,
#         blocks_test,
#         feature_names,
#         modality_names
#     ):
#         oof, probs, table = process_modality(
#             X_tr,
#             X_te,
#             names,
#             modality
#         )
#
#         train_preds.append(oof)
#         test_preds.append(probs)
#         selected_tables.append(table)
#
#     # 年龄、性别只在当前训练数据拟合处理器
#     cov_tr, cov_te = preprocess_fit(
#         cov_train,
#         cov_test
#     )
#
#     # 第二层训练输入来自第一层OOF
#     meta_train = np.hstack(
#         train_preds + [cov_tr]
#     )
#
#     meta_test = np.hstack(
#         test_preds + [cov_te]
#     )
#
#     meta_imputer = SimpleImputer(
#         strategy="median",
#         keep_empty_features=True
#     )
#
#     meta_train = meta_imputer.fit_transform(
#         meta_train
#     )
#     meta_test = meta_imputer.transform(
#         meta_test
#     )
#
#     meta = make_lr(
#         params["C_meta"],
#         balanced=True
#     )
#
#     meta.fit(meta_train, y_train)
#
#     if not np.array_equal(meta.classes_, [0, 1]):
#         raise ValueError(
#             "第二层概率列顺序错误。"
#         )
#
#     # 当前任务的阳性类别概率
#     positive_score = meta.predict_proba(
#         meta_test
#     )[:, 1]
#
#     selected_features = pd.concat(
#         selected_tables,
#         ignore_index=True
#     )
#
#     return positive_score, selected_features
#
#
# # ============================================================
# # 6. 当前二分类任务的内层网格搜索
# # ============================================================
# def grid_search(
#     blocks,
#     cov,
#     y,
#     groups,
#     names,
#     title
# ):
#     search_splits = make_splits(
#         y,
#         groups,
#         SEARCH_SPLITS,
#         RANDOM_STATE + 1
#     )
#
#     keys = list(PARAM_GRID)
#
#     candidates = [
#         dict(zip(keys, values))
#         for values in itertools.product(
#             *(PARAM_GRID[key] for key in keys)
#         )
#     ]
#
#     best_score = -np.inf
#     best_params = None
#
#     for number, params in enumerate(
#         candidates,
#         start=1
#     ):
#         scores = []
#
#         try:
#             for fold, (train_idx, val_idx) in enumerate(
#                 search_splits,
#                 start=1
#             ):
#                 # 每个候选参数在当前搜索内折训练完整Stacking
#                 y_score, _ = run_pipeline(
#                     params=params,
#                     blocks_train=take_blocks(
#                         blocks, train_idx
#                     ),
#                     blocks_test=take_blocks(
#                         blocks, val_idx
#                     ),
#                     cov_train=cov[train_idx],
#                     cov_test=cov[val_idx],
#                     y_train=y[train_idx],
#                     groups_train=groups[train_idx],
#                     feature_names=names
#                 )
#
#                 # 当前任务的二分类AUC，不再计算三分类Macro-AUC
#                 value = roc_auc_score(
#                     y[val_idx],
#                     y_score
#                 )
#
#                 scores.append(value)
#
#                 print(
#                     f"{title} | "
#                     f"参数{number}/{len(candidates)} | "
#                     f"搜索内折{fold}/{SEARCH_SPLITS} | "
#                     f"二分类AUC={value:.4f}",
#                     flush=True
#                 )
#
#         except NoSelectedFeaturesError as exc:
#             print(
#                 f"{title} | 参数{number}无效：{exc}",
#                 flush=True
#             )
#             continue
#
#         mean_auc = float(np.mean(scores))
#
#         print(
#             f"{params} | 内层平均AUC={mean_auc:.4f}",
#             flush=True
#         )
#
#         if mean_auc > best_score:
#             best_score = mean_auc
#             best_params = params.copy()
#
#     if best_params is None:
#         raise NoSelectedFeaturesError(
#             "所有参数都不能满足>3次筛选规则，"
#             "可以扩充C_selector候选值。"
#         )
#
#     print(
#         f"{title}最佳参数：{best_params} | "
#         f"内层平均AUC={best_score:.4f}"
#     )
#
#     return best_params
#
#
# # ============================================================
# # 7. 二分类评估指标
# # ============================================================
# def binary_metrics(y, score):
#     pred = (score >= 0.5).astype(int)
#
#     cm = confusion_matrix(
#         y,
#         pred,
#         labels=[0, 1]
#     )
#
#     tn, fp, fn, tp = cm.ravel()
#
#     return {
#         "ACC": (tp + tn) / cm.sum(),
#         "SEN": tp / (tp + fn),
#         "SPE": tn / (tn + fp),
#         "AUC": roc_auc_score(y, score),
#         "TN": int(tn),
#         "FP": int(fp),
#         "FN": int(fn),
#         "TP": int(tp)
#     }
#
#
# # ============================================================
# # 8. 绘制三个独立任务的外层测试结果
# # ============================================================
# def plot_results(results):
#     fig, axes = plt.subplots(
#         2, 3, figsize=(20, 12)
#     )
#
#     plt.subplots_adjust(
#         hspace=0.35,
#         wspace=0.25
#     )
#
#     fig.suptitle(
#         "Independent Binary Stacking: Outer-CV Predictions",
#         fontsize=20,
#         fontweight="bold"
#     )
#
#     for i, (
#         name,
#         neg_name,
#         pos_name,
#         y,
#         score
#     ) in enumerate(results):
#
#         fpr, tpr, _ = roc_curve(y, score)
#         pooled_auc = roc_auc_score(y, score)
#
#         ax_roc = axes[0, i]
#
#         ax_roc.plot(
#             fpr,
#             tpr,
#             color="#e74c3c",
#             lw=2,
#             label=f"Pooled AUC = {pooled_auc:.3f}"
#         )
#
#         ax_roc.plot(
#             [0, 1],
#             [0, 1],
#             color="gray",
#             linestyle="--"
#         )
#
#         ax_roc.set_title(
#             f"ROC: {name}",
#             fontsize=20
#         )
#         ax_roc.set_xlabel(
#             "False Positive Rate",
#             fontsize=20
#         )
#         ax_roc.set_ylabel(
#             "True Positive Rate",
#             fontsize=20
#         )
#         ax_roc.legend(
#             loc="lower right",
#             fontsize=15
#         )
#         ax_roc.grid(alpha=0.3)
#
#         cm = confusion_matrix(
#             y,
#             (score >= 0.5).astype(int),
#             labels=[0, 1]
#         )
#
#         ax_cm = axes[1, i]
#
#         sns.heatmap(
#             cm,
#             annot=True,
#             fmt="d",
#             cmap="Blues",
#             ax=ax_cm,
#             annot_kws={
#                 "size": 18,
#                 "weight": "bold"
#             },
#             xticklabels=[neg_name, pos_name],
#             yticklabels=[neg_name, pos_name],
#             cbar_kws={"shrink": 0.8}
#         )
#
#         ax_cm.set_title(
#             f"CM: {name} (N={cm.sum()})",
#             fontsize=20
#         )
#         ax_cm.set_xlabel(
#             "Predicted",
#             fontsize=20
#         )
#         ax_cm.set_ylabel(
#             "True",
#             fontsize=20
#         )
#         ax_cm.tick_params(
#             axis="both",
#             labelsize=20
#         )
#
#     plt.show()
#
#
# # ============================================================
# # 9. 三个任务独立执行外层五折
# #    当前只评估，不进行全数据最终训练
# # ============================================================
# def main():
#     os.makedirs(
#         RESULT_DIR,
#         exist_ok=True
#     )
#
#     (
#         X_rad,
#         X_intra,
#         X_inter,
#         cov,
#         y_all,
#         df,
#         names_rad,
#         names_intra,
#         names_inter
#     ) = load_data()
#
#     blocks_all = (
#         X_rad,
#         X_intra,
#         X_inter
#     )
#
#     names = (
#         names_rad,
#         names_intra,
#         names_inter
#     )
#
#     groups_all = loaded_groups(df)
#
#     if len(groups_all) != len(y_all):
#         raise ValueError(
#             "成功加载样本与subject_id数量不一致。"
#         )
#
#     for sid in np.unique(groups_all):
#         if len(
#             np.unique(y_all[groups_all == sid])
#         ) != 1:
#             raise ValueError(
#                 f"同一subject_id存在不同诊断：{sid}"
#             )
#
#     print(
#         f"加载样本：{len(y_all)}；"
#         f"三类特征数："
#         f"{[block.shape[1] for block in blocks_all]}"
#     )
#
#     all_features = []
#     all_metrics = []
#     all_params = []
#     all_predictions = []
#
#     plot_data = []
#
#     # 每个任务单独筛选样本、划分数据、搜索参数和训练
#     for task, pos, neg in TASKS:
#
#         # 只保留当前两类，第三类完全不参与当前任务
#         task_idx = np.flatnonzero(
#             np.isin(y_all, [pos, neg])
#         )
#
#         blocks = take_blocks(
#             blocks_all,
#             task_idx
#         )
#         task_cov = cov[task_idx]
#         groups = groups_all[task_idx]
#
#         # 不修改原始y_all，只为当前任务建立局部二分类标签
#         y = (
#             y_all[task_idx] == pos
#         ).astype(int)
#
#         print("\n==================================================")
#         print(
#             f"{task}："
#             f"{inv_label_map[neg]}(0)={np.sum(y == 0)}；"
#             f"{inv_label_map[pos]}(1)={np.sum(y == 1)}"
#         )
#         print("==================================================")
#
#         outer_score = np.full(
#             len(y),
#             np.nan
#         )
#
#         fold_ids = np.zeros(
#             len(y),
#             dtype=int
#         )
#
#         task_metrics = []
#
#         outer_splits = make_splits(
#             y,
#             groups,
#             OUTER_SPLITS,
#             RANDOM_STATE + 2
#         )
#
#         for fold, (train_idx, test_idx) in enumerate(
#             outer_splits,
#             start=1
#         ):
#             title = f"{task} | 外折{fold}"
#
#             print(
#                 f"\n{title}："
#                 f"Train={len(train_idx)}，"
#                 f"Test={len(test_idx)}",
#                 flush=True
#             )
#
#             # ----------------------------------
#             # 仅在当前外层训练集内搜索
#             # 包含第二层C_meta
#             # ----------------------------------
#             params = grid_search(
#                 blocks=take_blocks(
#                     blocks,
#                     train_idx
#                 ),
#                 cov=task_cov[train_idx],
#                 y=y[train_idx],
#                 groups=groups[train_idx],
#                 names=names,
#                 title=title
#             )
#
#             # ----------------------------------
#             # 使用当前外折最佳参数重新拟合
#             # 并预测当前外层测试集
#             # ----------------------------------
#             score, selected = run_pipeline(
#                 params=params,
#                 blocks_train=take_blocks(
#                     blocks,
#                     train_idx
#                 ),
#                 blocks_test=take_blocks(
#                     blocks,
#                     test_idx
#                 ),
#                 cov_train=task_cov[train_idx],
#                 cov_test=task_cov[test_idx],
#                 y_train=y[train_idx],
#                 groups_train=groups[train_idx],
#                 feature_names=names
#             )
#
#             outer_score[test_idx] = score
#             fold_ids[test_idx] = fold
#
#             # 各任务、各外折分别记录实际使用特征
#             selected.insert(0, "外折", fold)
#             selected.insert(0, "任务", task)
#             selected.insert(
#                 0,
#                 "来源",
#                 "外层训练模型"
#             )
#
#             all_features.append(selected)
#
#             row = {
#                 "任务": task,
#                 "外折": fold,
#                 **binary_metrics(
#                     y[test_idx],
#                     score
#                 )
#             }
#
#             task_metrics.append(row)
#             all_metrics.append(row)
#
#             all_params.append({
#                 "任务": task,
#                 "外折": fold,
#                 **params
#             })
#
#             print(
#                 f"{title}测试指标：{row}",
#                 flush=True
#             )
#
#             # 每完成一个外折即保存进度
#             pd.concat(
#                 all_features,
#                 ignore_index=True
#             ).to_csv(
#                 os.path.join(
#                     RESULT_DIR,
#                     "新特征.csv"
#                 ),
#                 index=False,
#                 encoding="utf-8-sig"
#             )
#
#             pd.DataFrame(
#                 all_metrics
#             ).to_csv(
#                 os.path.join(
#                     RESULT_DIR,
#                     "外层五折性能.csv"
#                 ),
#                 index=False,
#                 encoding="utf-8-sig"
#             )
#
#             pd.DataFrame(
#                 all_params
#             ).to_csv(
#                 os.path.join(
#                     RESULT_DIR,
#                     "外层五折最佳参数.csv"
#                 ),
#                 index=False,
#                 encoding="utf-8-sig"
#             )
#
#         # --------------------------------------
#         # 当前任务五折完成，检查预测是否完整
#         # --------------------------------------
#         if (
#             not np.isfinite(outer_score).all()
#             or np.any(fold_ids == 0)
#         ):
#             raise RuntimeError(
#                 f"{task}外层测试预测不完整。"
#             )
#
#         prediction_df = pd.DataFrame({
#             "任务": task,
#             "subject_id": groups,
#             "外折": fold_ids,
#             "真实标签": y,
#             "真实诊断": [
#                 inv_label_map[pos]
#                 if value == 1
#                 else inv_label_map[neg]
#                 for value in y
#             ],
#             "阳性类别": inv_label_map[pos],
#             "阳性概率": outer_score,
#             "预测标签": (
#                 outer_score >= 0.5
#             ).astype(int)
#         })
#
#         all_predictions.append(
#             prediction_df
#         )
#
#         pd.concat(
#             all_predictions,
#             ignore_index=True
#         ).to_csv(
#             os.path.join(
#                 RESULT_DIR,
#                 "外层折外预测.csv"
#             ),
#             index=False,
#             encoding="utf-8-sig"
#         )
#
#         # --------------------------------------
#         # 当前任务五折均值±标准差
#         # --------------------------------------
#         metric_df = pd.DataFrame(
#             task_metrics
#         )
#
#         summary = [
#             [
#                 key,
#                 f"{metric_df[key].mean():.4f} ± "
#                 f"{metric_df[key].std(ddof=1):.4f}"
#             ]
#             for key in [
#                 "ACC",
#                 "SEN",
#                 "SPE",
#                 "AUC"
#             ]
#         ]
#
#         print(
#             f"\n{task}："
#             f"外层五折均值±标准差"
#             f"（不是置信区间）"
#         )
#
#         print(
#             tabulate(
#                 summary,
#                 headers=[
#                     "指标",
#                     "均值±标准差"
#                 ],
#                 tablefmt="grid"
#             )
#         )
#
#         # 与五折指标算术平均值区分
#         print(
#             f"\n{task}：合并外层测试预测的指标："
#             f"{binary_metrics(y, outer_score)}"
#         )
#
#         plot_data.append((
#             task,
#             inv_label_map[neg],
#             inv_label_map[pos],
#             y,
#             outer_score
#         ))
#
#     print(
#         f"\n特征清单已保存："
#         f"{os.path.join(RESULT_DIR, '新特征.csv')}"
#     )
#
#     # 三个独立模型任务的外层测试结果
#     plot_results(plot_data)
#
#
# if __name__ == "__main__":
#     main()

'''调试'''
# -*- coding: utf-8 -*-

import os
import itertools
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from packaging.version import Version
import sklearn

from sklearn.model_selection import (
    StratifiedKFold,
    StratifiedGroupKFold
)
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectFromModel
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve
)

try:
    from tabulate import tabulate
except ImportError:
    tabulate = None


# ====================== 1. 全局配置 ======================

plt.rcParams["font.sans-serif"] = ["SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

target_classes = ["NC", "MCI", "AD"]
label_map = {"NC": 0, "MCI": 1, "AD": 2}
inv_label_map = {0: "NC", 1: "MCI", 2: "AD"}

label_name = "临床诊断"
excel_path = r"example/data\data_nii\特征汇总.xlsx"
centers = ["T2", "T3", "T4"]

RANDOM_STATE = 42

RESULT_DIR = os.path.join(
    r"example/project\result",
    "第1次"
)

OUTER_SPLITS = 5
SEARCH_SPLITS = 5
STACK_SPLITS = 5

# 五折中选择次数 >3，即至少4次。
MIN_SELECTION_COUNT = 4

# 三个独立二分类任务。
# 元组顺序：任务名称、正类原编码、负类原编码。
TASKS = [
    ("AD vs NC", 2, 0),
    ("MCI vs NC", 1, 0),
    ("AD vs MCI", 2, 1)
]

MODALITIES = [
    "扣带回影像组学",
    "扣带回内部网络",
    "扣带回外部网络"
]

STACK_NAME = "Stacking"
MODEL_NAMES = MODALITIES + [STACK_NAME]

# 固定分类判定条件，不进行阈值搜索。
CLASSIFICATION_THRESHOLD = 0.5

SHOW_FIGURES = True

# 保留当前按AUC选参的逻辑。
SEARCH_SCORING = "roc_auc"

# 第一层参数候选方案。
# 各模态独立选择一个方案，再与第二层参数做笛卡尔积。
# 4×4×4×4×2 = 512 个组合，不是随机搜索。
#
# 第一层：三个模态共用同一组参数
BASE_PARAM_GRID = {
    "C_selector": [0.1, 0.5],
    "C_svm": [0.1, 1.0, 10.0],
    "gamma_svm": ["scale", 0.01]
}

# 自动生成全部 2×3×2=12 个组合
BASE_OPTIONS = [
    {
        "C_selector": C_selector,
        "C_svm": C_svm,
        "gamma_svm": gamma_svm
    }
    for C_selector, C_svm, gamma_svm in itertools.product(
        BASE_PARAM_GRID["C_selector"],
        BASE_PARAM_GRID["C_svm"],
        BASE_PARAM_GRID["gamma_svm"]
    )
]

# 第二层参数仍然独立搜索
META_C_GRID = [0.01, 0.1, 0.5, 1.0]
META_WEIGHT_GRID = [None, "balanced"]

# 这是模型训练参数，不是分类阈值。
META_WEIGHT_GRID = [None, "balanced"]


# ====================== 2. 原始读取函数：保持不变 ======================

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


# ====================== 3. 样本对齐和交叉验证 ======================

class NoSelectedFeaturesError(ValueError):
    pass


def loaded_subject_ids(df):
    """
    重建原读取函数实际加载的受试者编号及顺序。
    不改变load_data()的读取行为。
    """
    ids = []

    for _, r in df.iterrows():
        for c in centers:
            base = rf"example/data\data_clean\R2SN\{c}\{c}_CG"

            paths = [
                os.path.join(
                    base,
                    folder,
                    f"{r.subject_id}.csv"
                )
                for folder in [
                    "radiomics",
                    "CG_R2SN",
                    "other_R2SN"
                ]
            ]

            if all(map(os.path.exists, paths)):
                ids.append(str(r.subject_id))
                break

    return np.asarray(ids)


def make_splits(y, groups, n_splits, seed):
    if set(np.unique(y)) != {0, 1}:
        raise ValueError(
            "当前任务必须同时包含正类1和负类0。"
        )

    # 同一受试者存在多条记录时，使用分组交叉验证。
    if len(np.unique(groups)) < len(groups):
        cv = StratifiedGroupKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=seed
        )

        splits = list(
            cv.split(
                np.zeros(len(y)),
                y,
                groups
            )
        )
    else:
        cv = StratifiedKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=seed
        )

        splits = list(
            cv.split(
                np.zeros(len(y)),
                y
            )
        )

    for tr, va in splits:
        if (
            len(np.unique(y[tr])) != 2
            or len(np.unique(y[va])) != 2
        ):
            raise ValueError(
                "某折仅有一个类别，"
                "请检查样本量和受试者分组。"
            )

        if set(groups[tr]) & set(groups[va]):
            raise ValueError(
                "同一受试者出现在训练折与验证折。"
            )

    return splits


# ====================== 4. 预处理和LR兼容函数 ======================

def make_lr(C, l1=False, class_weight=None):
    kwargs = dict(
        C=C,
        solver="liblinear" if l1 else "lbfgs",
        class_weight=class_weight,
        max_iter=5000,
        random_state=RANDOM_STATE
    )

    if Version(sklearn.__version__) >= Version("1.8"):
        kwargs["l1_ratio"] = 1.0 if l1 else 0.0
    else:
        kwargs["penalty"] = "l1" if l1 else "l2"

    return LogisticRegression(**kwargs)


def preprocess(Xtr, Xva):
    """
    仅在当前训练数据上拟合缺失值填补和标准化。
    需要scikit-learn >= 1.2。
    """
    imputer = SimpleImputer(
        strategy="median",
        keep_empty_features=True
    )
    scaler = StandardScaler()

    train = scaler.fit_transform(
        imputer.fit_transform(Xtr)
    )
    valid = scaler.transform(
        imputer.transform(Xva)
    )

    return train, valid


# ====================== 5. 第一层：单模态五折OOF ======================

def fit_modality(
    Xtr,
    Xva,
    ytr,
    groups,
    names,
    params
):
    """
    当前训练集内部完成：
    1. 五折特征筛选和SVM训练；
    2. 生成OOF预测；
    3. 保留五折中至少选中4次的特征；
    4. 在当前训练集重训第一层并预测Xva。

    Xva不参与拟合和特征选择。
    """
    oof = np.zeros((len(ytr), 2))
    counts = np.zeros(
        Xtr.shape[1],
        dtype=int
    )
    count_rows = []

    splits = make_splits(
        ytr,
        groups,
        STACK_SPLITS,
        RANDOM_STATE
    )

    for fold, (tr, va) in enumerate(splits, 1):
        train, valid = preprocess(
            Xtr[tr],
            Xtr[va]
        )

        # 这里的threshold是L1系数的特征筛选标准，
        # 不是分类概率阈值，不进行搜索。
        selector = SelectFromModel(
            make_lr(
                params["C_selector"],
                l1=True
            ),
            threshold=1e-5
        )
        selector.fit(train, ytr[tr])

        mask = selector.get_support()

        if not mask.any():
            raise NoSelectedFeaturesError(
                "L1筛选为空：该参数组合无效。"
            )

        counts += mask.astype(int)

        clf = SVC(
            kernel="rbf",
            C=params["C_svm"],
            gamma=params["gamma_svm"],
            probability=True,
            random_state=RANDOM_STATE
        )
        clf.fit(
            train[:, mask],
            ytr[tr]
        )

        # 当前验证样本没有参加此模型的训练。
        oof[va] = clf.predict_proba(
            valid[:, mask]
        )

        count_rows.append({
            "Stacking折": fold,
            "原始特征数": Xtr.shape[1],
            "本折选中特征数": int(mask.sum())
        })

    selected = np.flatnonzero(
        counts >= MIN_SELECTION_COUNT
    )

    if not len(selected):
        raise NoSelectedFeaturesError(
            "没有特征满足五折选中次数>3。"
        )

    # 只在当前训练集上重训。
    train, valid = preprocess(
        Xtr[:, selected],
        Xva[:, selected]
    )

    clf = SVC(
        kernel="rbf",
        C=params["C_svm"],
        gamma=params["gamma_svm"],
        probability=True,
        random_state=RANDOM_STATE
    )
    clf.fit(train, ytr)

    features = [
        {
            "原始列索引": int(i),
            "特征名称": str(names[i]),
            "五折选中次数": int(counts[i]),
            "保留条件": ">3（至少4/5）"
        }
        for i in selected
    ]

    for row in count_rows:
        row["最终保留特征数"] = len(selected)

    return {
        "oof": oof,
        "valid": clf.predict_proba(valid),
        "features": features,
        "counts": count_rows
    }


# ====================== 6. 第二层：Stacking LR ======================

def fit_meta(
    results,
    covtr,
    covva,
    ytr,
    C,
    class_weight
):
    cov_train, cov_valid = preprocess(
        covtr,
        covva
    )

    # 第二层训练输入：
    # 三模态OOF概率，共6列 + 年龄、性别。
    train = np.hstack(
        [r["oof"] for r in results]
        + [cov_train]
    )

    # 第二层验证/测试输入：
    # 三模态对验证/测试集的预测概率 + 协变量。
    valid = np.hstack(
        [r["valid"] for r in results]
        + [cov_valid]
    )

    imputer = SimpleImputer(
        strategy="median",
        keep_empty_features=True
    )
    train = imputer.fit_transform(train)
    valid = imputer.transform(valid)

    meta = make_lr(
        C,
        class_weight=class_weight
    )
    meta.fit(train, ytr)

    return meta.predict_proba(valid)[:, 1]


def run_pipeline(
    params,
    blocks_tr,
    blocks_va,
    covtr,
    covva,
    ytr,
    groups,
    names
):
    results = [
        fit_modality(
            Xtr,
            Xva,
            ytr,
            groups,
            feature_names,
            base_params
        )
        for Xtr, Xva, feature_names, base_params in zip(
            blocks_tr,
            blocks_va,
            names,
            params["base"]
        )
    ]

    stack = fit_meta(
        results,
        covtr,
        covva,
        ytr,
        params["C_meta"],
        params["class_weight_meta"]
    )

    return stack, results


# ====================== 7. 完整Stacking内层参数搜索 ======================

def search_params(
    blocks,
    cov,
    y,
    groups,
    names,
    task,
    outer_fold
):
    """
    所有输入均来自当前外层训练集。

    每个有效参数组合在全部五个搜索内折上评估。
    每个搜索内折内部独立生成第一层OOF，再训练第二层。
    外层测试集及其标签不参与这里的搜索。
    """
    if SEARCH_SCORING != "roc_auc":
        raise ValueError(
            "当前版本保留按AUC选参，"
            "请保持SEARCH_SCORING=roc_auc。"
        )

    splits = make_splits(
        y,
        groups,
        SEARCH_SPLITS,
        RANDOM_STATE + 1
    )

    # 缓存范围仅限当前外折。
    # 相同搜索内折、模态和第一层参数的输出可以复用。
    # 改变第二层参数不需要重复训练相同的第一层模型。
    cache = {}

    for fold, (tr, va) in enumerate(splits, 1):
        for m in range(3):
            for option, params in enumerate(BASE_OPTIONS):
                try:
                    result = fit_modality(
                        blocks[m][tr],
                        blocks[m][va],
                        y[tr],
                        groups[tr],
                        names[m],
                        params
                    )
                except NoSelectedFeaturesError:
                    result = None

                cache[fold, m, option] = result

            print(
                f"{task} | 外折{outer_fold} | "
                f"搜索内折{fold}/5 | "
                f"{MODALITIES[m]}第一层计算完成",
                flush=True
            )

    # 同一个方案编号重复三次：
    # 影像组学、内部网络、外部网络都使用该组参数。
    base_combinations = [
        (i, i, i)
        for i in range(len(BASE_OPTIONS))
    ]

    candidates = list(
        itertools.product(
            base_combinations,
            META_C_GRID,
            META_WEIGHT_GRID
        )
    )

    best_auc = -np.inf
    best_params = None
    grid_rows = []

    for index, (options, Cmeta, weight) in enumerate(
        candidates,
        1
    ):
        params = {
            "base": [
                dict(BASE_OPTIONS[i])
                for i in options
            ],
            "C_meta": Cmeta,
            "class_weight_meta": weight
        }

        fold_auc = []
        invalid = False

        for fold, (tr, va) in enumerate(splits, 1):
            results = [
                cache[fold, m, options[m]]
                for m in range(3)
            ]

            if any(r is None for r in results):
                invalid = True
                break

            scores = fit_meta(
                results,
                cov[tr],
                cov[va],
                y[tr],
                Cmeta,
                weight
            )

            fold_auc.append(
                roc_auc_score(
                    y[va],
                    scores
                )
            )

        mean_auc = (
            np.nan
            if invalid
            else float(np.mean(fold_auc))
        )

        row = {
            "任务": task,
            "外折": outer_fold,
            "参数序号": index,
            "参数": json.dumps(
                params,
                ensure_ascii=False
            ),
            "有效": not invalid,
            "内层平均AUC": mean_auc
        }

        row.update({
            f"内折{i}AUC": a
            for i, a in enumerate(fold_auc, 1)
        })

        grid_rows.append(row)

        if not invalid and mean_auc > best_auc:
            best_auc = mean_auc
            best_params = params

        if index % 20 == 0 or index == len(candidates):
            print(
                f"{task} | 外折{outer_fold} | "
                f"参数{index}/{len(candidates)} | "
                f"当前最佳内层平均AUC={best_auc:.4f}",
                flush=True
            )

    if best_params is None:
        raise ValueError(
            "所有组合均无法满足特征规则，"
            "请扩大C_selector候选值。"
        )

    return best_params, best_auc, grid_rows


# ====================== 8. 指标和CSV保存 ======================

def metrics(y, scores, pred):
    tn, fp, fn, tp = confusion_matrix(
        y,
        pred,
        labels=[0, 1]
    ).ravel()

    sen = tp / (tp + fn)
    spe = tn / (tn + fp)

    return {
        "ACC": accuracy_score(y, pred),
        "SEN": sen,
        "SPE": spe,
        "BA": (sen + spe) / 2,
        "AUC": roc_auc_score(y, scores),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp)
    }


def save_csv(filename, rows):
    pd.DataFrame(rows).to_csv(
        os.path.join(
            RESULT_DIR,
            filename
        ),
        index=False,
        encoding="utf-8-sig"
    )


def print_metrics(title, rows):
    table = pd.DataFrame(rows)[
        ["模型", "ACC", "SEN", "SPE", "BA", "AUC"]
    ]

    print("\n" + title)

    if tabulate is None:
        print(
            table.to_string(
                index=False,
                float_format=lambda x: f"{x:.4f}"
            )
        )
    else:
        print(
            tabulate(
                table,
                headers="keys",
                tablefmt="grid",
                showindex=False,
                floatfmt=".4f"
            )
        )


# ====================== 9. 三任务2×3绘图 ======================

def plot_results(task_results):
    fig, axes = plt.subplots(
        2,
        3,
        figsize=(20, 12)
    )

    fig.suptitle(
        "Cingulate Cortex Stacking Model Evaluation",
        fontsize=20,
        fontweight="bold"
    )

    for i, (
        task,
        positive,
        negative,
        y,
        scores,
        pred
    ) in enumerate(task_results):

        # 上排：合并外层测试预测的ROC。
        fpr, tpr, _ = roc_curve(y, scores)

        ax = axes[0, i]
        ax.plot(
            fpr,
            tpr,
            color="#e74c3c",
            lw=2,
            label=f"AUC={roc_auc_score(y, scores):.3f}"
        )
        ax.plot(
            [0, 1],
            [0, 1],
            "--",
            color="gray"
        )

        ax.set(
            title=f"ROC: {task}",
            xlabel="False Positive Rate",
            ylabel="True Positive Rate"
        )
        ax.legend(loc="lower right")
        ax.grid(alpha=0.3)

        # 下排：仅使用外层测试预测的混淆矩阵。
        cm = confusion_matrix(
            y,
            pred,
            labels=[0, 1]
        )

        ax = axes[1, i]
        im = ax.imshow(
            cm,
            cmap="Blues"
        )

        for (row, col), value in np.ndenumerate(cm):
            ax.text(
                col,
                row,
                str(value),
                ha="center",
                va="center",
                color=(
                    "white"
                    if value > cm.max() / 2
                    else "black"
                ),
                fontsize=14
            )

        labels = [
            inv_label_map[negative],
            inv_label_map[positive]
        ]

        ax.set(
            xticks=[0, 1],
            yticks=[0, 1],
            xticklabels=labels,
            yticklabels=labels,
            xlabel="Predicted",
            ylabel="True",
            title=f"CM: {task}（固定0.5）"
        )

        fig.colorbar(
            im,
            ax=ax,
            shrink=0.8
        )

    fig.tight_layout(
        rect=[0, 0, 1, 0.95]
    )

    fig.savefig(
        os.path.join(
            RESULT_DIR,
            "三任务_Stacking_ROC与混淆矩阵.png"
        ),
        dpi=200
    )

    if SHOW_FIGURES:
        plt.show()

    plt.close(fig)


# ====================== 10. 主流程 ======================

def main():
    os.makedirs(
        RESULT_DIR,
        exist_ok=True
    )

    (
        Xrad,
        Xintra,
        Xinter,
        cov,
        yall,
        df,
        nrad,
        nintra,
        ninter
    ) = load_data()

    blocks_all = (
        Xrad,
        Xintra,
        Xinter
    )
    names = (
        nrad,
        nintra,
        ninter
    )

    subject_ids = loaded_subject_ids(df)

    if (
        len(subject_ids) != len(yall)
        or not len(yall)
    ):
        raise ValueError(
            "加载样本与受试者编号无法对齐，"
            "或没有成功加载样本。"
        )

    for sid in np.unique(subject_ids):
        labels = yall[subject_ids == sid]

        if len(np.unique(labels)) > 1:
            raise ValueError(
                f"受试者{sid}有不同诊断，"
                "请先核对重复记录。"
            )

    print("输出目录：", RESULT_DIR)
    print("加载例数：", len(yall))
    print(
        "固定分类阈值：",
        CLASSIFICATION_THRESHOLD
    )

    for code, name in inv_label_map.items():
        print(
            name,
            int((yall == code).sum())
        )

    for modality, X in zip(
        MODALITIES,
        blocks_all
    ):
        print(
            modality,
            "原始维度：",
            X.shape[1]
        )

    if Xinter.shape[1] == 3262:
        print(
            "提示：外部网络3262维=14×233，"
            "请核对原始文件列数；程序不删除列。"
        )

    files = {
        name: []
        for name in [
            "新特征.csv",
            "特征筛选数量.csv",
            "单模态与集成性能.csv",
            "外层五折性能.csv",
            "外层五折最佳参数.csv",
            "内外层AUC对比.csv",
            "外层折外预测.csv",
            "内层网格搜索.csv",
            "五折均值与标准差.csv",
            "合并外层测试预测指标.csv"
        ]
    }

    def save_all():
        # 每完成一个外折，保存当前累计结果。
        for filename, rows in files.items():
            if rows:
                save_csv(filename, rows)

    task_results = []

    for task, positive, negative in TASKS:
        # 当前任务只使用对应两个类别。
        # 第三个无关类别不参加训练、搜索或评估。
        keep = np.flatnonzero(
            np.isin(
                yall,
                [positive, negative]
            )
        )

        blocks = tuple(
            X[keep]
            for X in blocks_all
        )
        ct = cov[keep]
        ids = subject_ids[keep]

        # 当前任务重新映射为正类1、负类0。
        y = (
            yall[keep] == positive
        ).astype(int)

        print(
            f"\n{task}："
            f"正类={inv_label_map[positive]}"
            f"({int(y.sum())})，"
            f"负类={inv_label_map[negative]}"
            f"({int((y == 0).sum())})"
        )

        outer = make_splits(
            y,
            ids,
            OUTER_SPLITS,
            RANDOM_STATE + 2
        )

        scores_all = {
            name: np.full(len(y), np.nan)
            for name in MODEL_NAMES
        }
        pred_all = {
            name: np.full(
                len(y),
                -1,
                dtype=int
            )
            for name in MODEL_NAMES
        }

        task_metrics = []

        for fold, (tr, te) in enumerate(outer, 1):
            btr = tuple(
                X[tr]
                for X in blocks
            )
            bte = tuple(
                X[te]
                for X in blocks
            )

            # 只在当前外层训练集内进行参数搜索。
            (
                params,
                inner_auc,
                grid_rows
            ) = search_params(
                btr,
                ct[tr],
                y[tr],
                ids[tr],
                names,
                task,
                fold
            )

            # 三个模态共用第一层参数，因此取第一组即可。
            shared_params = params["base"][0]

            print("\n" + "=" * 65)
            print(f"任务：{task} | 外层第{fold}折 | 最优参数组合")
            print("=" * 65)

            best_parameter_table = pd.DataFrame([
                ["三个模态共用 C_selector", shared_params["C_selector"]],
                ["三个模态共用 C_svm", shared_params["C_svm"]],
                ["三个模态共用 gamma_svm", shared_params["gamma_svm"]],
                ["第二层 C_meta", params["C_meta"]],
                ["第二层 class_weight", str(params["class_weight_meta"])],
                ["内层五折最佳平均 AUC", f"{inner_auc:.4f}"],
                ["固定分类阈值", CLASSIFICATION_THRESHOLD]
            ], columns=["参数/指标", "最优值"])

            print(best_parameter_table.to_string(index=False))
            print("=" * 65)

            # 在当前外层训练集重训完整Stacking。
            # 当前外层测试集只用于预测。
            stack, results = run_pipeline(
                params,
                btr,
                bte,
                ct[tr],
                ct[te],
                y[tr],
                ids[tr],
                names
            )

            files["内层网格搜索.csv"].extend(
                grid_rows
            )

            files["外层五折最佳参数.csv"].append({
                "任务": task,
                "外折": fold,
                "内层最佳平均AUC": inner_auc,
                "分类阈值": CLASSIFICATION_THRESHOLD,
                "选参指标": SEARCH_SCORING,
                "参数": json.dumps(
                    params,
                    ensure_ascii=False
                )
            })

            # 按任务、外折、模态保存稳定特征。
            for modality, result in zip(
                MODALITIES,
                results
            ):
                files["新特征.csv"].extend(
                    {
                        "任务": task,
                        "外折": fold,
                        "特征类别": modality,
                        "来源": "本外折训练集的Stacking五折",
                        **r
                    }
                    for r in result["features"]
                )

                files["特征筛选数量.csv"].extend(
                    {
                        "任务": task,
                        "外折": fold,
                        "特征类别": modality,
                        **r
                    }
                    for r in result["counts"]
                )

            scores = {
                modality: result["valid"][:, 1]
                for modality, result in zip(
                    MODALITIES,
                    results
                )
            }

            scores[STACK_NAME] = stack

            fold_metrics = []

            for model in MODEL_NAMES:
                cutoff = CLASSIFICATION_THRESHOLD

                # 所有模型使用相同的固定0.5规则。
                pred = (
                    scores[model] >= cutoff
                ).astype(int)

                scores_all[model][te] = scores[model]
                pred_all[model][te] = pred

                row = {
                    "任务": task,
                    "外折": fold,
                    "模型": model,
                    "阈值": cutoff,
                    **metrics(
                        y[te],
                        scores[model],
                        pred
                    )
                }

                fold_metrics.append(row)
                task_metrics.append(row)

                files["单模态与集成性能.csv"].append(
                    row
                )

                if model == STACK_NAME:
                    files["外层五折性能.csv"].append(
                        row
                    )

            outer_auc = roc_auc_score(
                y[te],
                stack
            )

            files["内外层AUC对比.csv"].append({
                "任务": task,
                "外折": fold,
                "内层最佳平均AUC": inner_auc,
                "外层测试AUC": outer_auc,
                "差值": inner_auc - outer_auc
            })

            # 每个样本仅记录其作为外层测试样本时的预测。
            for j, sample in enumerate(te):
                row = {
                    "任务": task,
                    "外折": fold,
                    "任务内样本序号": int(sample),
                    "subject_id": ids[sample],
                    "真实标签": int(y[sample]),
                    "正类": inv_label_map[positive],
                    "负类": inv_label_map[negative],
                    "分类阈值": CLASSIFICATION_THRESHOLD
                }

                for model in MODEL_NAMES:
                    row[model + "_概率"] = float(
                        scores[model][j]
                    )
                    row[model + "_预测"] = int(
                        pred_all[model][sample]
                    )

                files["外层折外预测.csv"].append(
                    row
                )

            print_metrics(
                f"{task} | 外折{fold} | 同一外层测试集",
                fold_metrics
            )

            print(
                f"内层最佳平均AUC={inner_auc:.4f}，"
                f"外层AUC={outer_auc:.4f}，"
                f"差值={inner_auc - outer_auc:.4f}，"
                f"固定阈值={CLASSIFICATION_THRESHOLD:.2f}"
            )

            save_all()

        # 当前任务五个外折结束后：
        # 汇总测试预测，不再进行全数据最终训练。
        mean_rows = []
        pooled_rows = []

        for model in MODEL_NAMES:
            if (
                np.isnan(scores_all[model]).any()
                or (pred_all[model] < 0).any()
            ):
                raise ValueError(
                    "外层预测不完整。"
                )

            rows = [
                r
                for r in task_metrics
                if r["模型"] == model
            ]

            summary = {
                "任务": task,
                "模型": model
            }
            shown = {
                "模型": model
            }

            for metric in [
                "ACC",
                "SEN",
                "SPE",
                "BA",
                "AUC"
            ]:
                values = np.array(
                    [r[metric] for r in rows]
                )

                mean = float(values.mean())
                std = float(
                    values.std(ddof=1)
                )

                summary[metric + "均值"] = mean
                summary[metric + "标准差"] = std

                shown[metric] = (
                    f"{mean:.4f} ± {std:.4f}"
                )

            files["五折均值与标准差.csv"].append(
                summary
            )
            mean_rows.append(shown)

            pooled = {
                "任务": task,
                "模型": model,
                **metrics(
                    y,
                    scores_all[model],
                    pred_all[model]
                )
            }

            files["合并外层测试预测指标.csv"].append(
                pooled
            )
            pooled_rows.append(pooled)

        print(
            f"\n{task}："
            "五折均值±标准差（不是置信区间）"
        )

        print(
            pd.DataFrame(mean_rows).to_string(
                index=False
            )
        )

        print_metrics(
            f"{task}：合并外层测试预测指标",
            pooled_rows
        )

        task_results.append((
            task,
            positive,
            negative,
            y.copy(),
            scores_all[STACK_NAME].copy(),
            pred_all[STACK_NAME].copy()
        ))

        save_all()

    # 所有任务结束后绘制2×3图。
    plot_results(task_results)

    print(
        "\n模型评估结束。所有CSV和图像保存至：",
        RESULT_DIR
    )
    print(
        "没有执行全数据最终训练；"
        "新特征.csv按任务、外折记录各自的稳定特征。"
    )


if __name__ == "__main__":
    main()