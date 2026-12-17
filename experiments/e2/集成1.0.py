# import os
# import numpy as np
# import pandas as pd
# import seaborn as sns
# import matplotlib.pyplot as plt
# from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier
# from sklearn.impute import SimpleImputer
# from sklearn.preprocessing import StandardScaler
# from sklearn.model_selection import StratifiedKFold, GridSearchCV
# from sklearn.svm import SVC
# from sklearn.linear_model import LogisticRegression
# from sklearn.feature_selection import VarianceThreshold, SelectFromModel
# from sklearn.metrics import confusion_matrix, classification_report, roc_curve, roc_auc_score, accuracy_score
# from sklearn.pipeline import Pipeline
# from tabulate import tabulate
# import lightgbm as lgb
# from xgboost import XGBClassifier
#
# os.environ["LOKY_MAX_CPU_COUNT"] = "4"
#
# # ====================== 配置 ======================
# target_classes = ["NC", "MCI", "AD"]
# label_map = {"NC":0, "MCI":1, "AD":2}
# label_name = "临床诊断"
# excel_path = r"example/data\data_nii\特征汇总.xlsx"
# centers = ["T2","T3","T4","T5"]
#
# # ====================== 数据加载 ======================
# def load_data():
#     df = pd.read_excel(excel_path)
#     df = df[df[label_name].isin(target_classes)]
#     df["subject_id"] = df["subject_id"].astype(str)
#     X_rad, X_intra, X_inter, Xcov, y = [], [], [], [], []
#     nodes = ["CG_L_7_1","CG_R_7_1","CG_L_7_2","CG_R_7_2","CG_L_7_3","CG_R_7_3",
#              "CG_L_7_4","CG_R_7_4","CG_L_7_5","CG_R_7_5","CG_L_7_6","CG_R_7_6",
#              "CG_L_7_7","CG_R_7_7"]
#     for _, r in df.iterrows():
#         for c in centers:
#             base = rf"example/data\data_clean\R2SN\{c}\{c}_CG"
#             p_rad = os.path.join(base, "radiomics", f"{r.subject_id}.csv")
#             p_in = os.path.join(base, "CG_R2SN", f"{r.subject_id}.csv")
#             p_out = os.path.join(base, "other_R2SN", f"{r.subject_id}.csv")
#             if all(map(os.path.exists,[p_rad,p_in,p_out])):
#                 X_rad.append(pd.read_csv(p_rad).values.flatten())
#                 mat = pd.read_csv(p_in).values
#                 X_intra.append(mat[np.triu_indices_from(mat,1)])
#                 df3 = pd.read_csv(p_out)
#                 X_inter.append(df3["CG_to_ROI_FC"].values)
#                 Xcov.append([r["年龄"], 1 if "男" in str(r["性别"]) else 0])
#                 y.append(label_map[r[label_name]])
#                 break
#     return np.array(X_rad), np.array(X_intra), np.array(X_inter), np.array(Xcov), np.array(y), df
#
# X1_raw, X2_raw, X3_raw, Xcov_raw, y, df = load_data()
# X_full_raw = np.hstack([X1_raw, X2_raw, X3_raw])
#
# from sklearn.feature_selection import RFE
#
# # ====================== 特征筛选 ======================
# def get_selectors():
#
#     return {
#
#         "Lasso":
#             SelectFromModel(
#                 LogisticRegression(penalty='l1', solver='liblinear',
#                                    class_weight='balanced')
#             ),
#
#         "Ridge":
#             SelectFromModel(
#                 LogisticRegression(penalty='l2', solver='liblinear',
#                                    class_weight='balanced')
#             ),
#
#         "Tree":
#             SelectFromModel(
#                 RandomForestClassifier(n_estimators=100)
#             ),
#
#         "RFE":
#             RFE(
#                 estimator=LogisticRegression(solver='liblinear'),
#                 n_features_to_select=30
#             )
#
#     }
#
# # ====================== 基学习器定义 ======================
# def get_models():
#
#     return {
#
#         "RF": RandomForestClassifier(random_state=42, class_weight='balanced'),
#
#         "ET": ExtraTreesClassifier(random_state=42, class_weight='balanced'),
#
#         "GB": GradientBoostingClassifier(random_state=42),
#
#         "XGB": XGBClassifier(random_state=42, eval_metric='logloss'),
#
#         "SVC": SVC(kernel='rbf', probability=True, class_weight='balanced'),
#
#         "LR_L1": LogisticRegression(penalty='l1', solver='liblinear',
#                                     class_weight='balanced', max_iter=1000),
#
#         "LR_L2": LogisticRegression(penalty='l2', solver='liblinear',
#                                     class_weight='balanced', max_iter=1000),
#
#     }
#
# # ====================== 二分类 Stack 训练 ======================
# binary_pairs = [(0,2,'NC vs AD'),(0,1,'NC vs MCI'),(1,2,'MCI vs AD')]
#
# for selector_name, selector in get_selectors().items():
#
#     for name_model, model in get_models().items():
#
#         print("\n===================================================")
#         print(f"Feature Selection: {selector_name} | Base Model: {name_model}")
#         print("===================================================")
#
#         fig, axes = plt.subplots(2,3,figsize=(20,12))
#         plt.subplots_adjust(hspace=0.3, wspace=0.25)
#         fig.suptitle(f'{selector_name} + {name_model}', fontsize=20, fontweight='bold')
#
#         for i, (neg,pos,name) in enumerate(binary_pairs):
#
#             idx = np.where((y==neg)|(y==pos))[0]
#
#             X_sub = X_full_raw[idx]
#             Xcov_sub = Xcov_raw[idx]
#             y_sub = y[idx]
#
#             skf_bin = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
#
#             all_true_bin, all_pred_bin, all_probs_bin = [], [], []
#
#             for tr, te in skf_bin.split(X_sub, y_sub):
#
#                 meta_tr_list, meta_te_list = [], []
#
#                 y_tr_bin = (y_sub[tr] == pos).astype(int)
#                 y_te_bin = (y_sub[te] == pos).astype(int)
#
#                 pipe = Pipeline([
#
#                     ('imputer', SimpleImputer(strategy="median")),
#                     ('var_filter', VarianceThreshold(0.001)),
#                     ('scaler', StandardScaler()),
#                     ('select', selector),
#                     ('clf', model)
#
#                 ])
#
#                 pipe.fit(X_sub[tr], y_tr_bin)
#
#                 meta_tr_list.append(pipe.predict_proba(X_sub[tr]))
#                 meta_te_list.append(pipe.predict_proba(X_sub[te]))
#
#                 meta_tr = np.hstack(meta_tr_list)
#                 meta_te = np.hstack(meta_te_list)
#
#                 cov_pipe = Pipeline([
#                     ('imputer',SimpleImputer(strategy="median")),
#                     ('scaler',StandardScaler())
#                 ])
#
#                 meta_tr = np.hstack([meta_tr, cov_pipe.fit_transform(Xcov_sub[tr])])
#                 meta_te = np.hstack([meta_te, cov_pipe.transform(Xcov_sub[te])])
#
#                 meta_clf = LogisticRegression(max_iter=1000, class_weight='balanced')
#
#                 param_grid_meta = {'C':[0.01,0.1,0.5,1.0]}
#
#                 grid_meta = GridSearchCV(meta_clf, param_grid_meta,
#                                          cv=3, scoring='f1_macro', n_jobs=4)
#
#                 grid_meta.fit(meta_tr, y_tr_bin)
#
#                 all_true_bin.extend(y_te_bin.tolist())
#                 all_pred_bin.extend(grid_meta.predict(meta_te).astype(int).tolist())
#                 all_probs_bin.append(grid_meta.predict_proba(meta_te))
#
#             all_true_bin = np.array(all_true_bin)
#             all_pred_bin = np.array(all_pred_bin)
#             all_probs_bin = np.vstack(all_probs_bin)
#
#             # ====================== ROC ======================
#
#             y_score = all_probs_bin[:,1]
#
#             fpr,tpr,_ = roc_curve(all_true_bin,y_score)
#
#             auc_score = roc_auc_score(all_true_bin,y_score)
#
#             ax_roc = axes[0,i]
#
#             ax_roc.plot(fpr,tpr,color='#e74c3c',lw=2,label=f'AUC={auc_score:.3f}')
#
#             ax_roc.plot([0,1],[0,1],color='gray',linestyle='--')
#
#             ax_roc.set_title(f'ROC: {name}', fontsize=14)
#
#             ax_roc.set_xlabel('False Positive Rate')
#             ax_roc.set_ylabel('True Positive Rate')
#
#             ax_roc.legend(loc="lower right")
#
#             ax_roc.grid(alpha=0.3)
#
#             # ====================== 混淆矩阵 ======================
#
#             cm = confusion_matrix(all_true_bin, all_pred_bin)
#
#             ax_cm = axes[1,i]
#
#             sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax_cm,
#                         xticklabels=[target_classes[neg], target_classes[pos]],
#                         yticklabels=[target_classes[neg], target_classes[pos]],
#                         cbar_kws={'shrink': 0.8})
#
#             ax_cm.set_title(f'CM: {name}')
#
#             ax_cm.set_xlabel('Predicted')
#             ax_cm.set_ylabel('True')
#
#             # ====================== 指标 ======================
#
#             tn, fp, fn, tp = cm.ravel()
#
#             acc = (tp + tn) / (tp + tn + fp + fn)
#
#             sen = tp / (tp + fn) if (tp + fn) > 0 else 0
#
#             spe = tn / (tn + fp) if (tn + fp) > 0 else 0
#
#             performance_metrics = [
#
#                 ["Accuracy (ACC)", f"{acc * 100:.2f}%"],
#
#                 ["Sensitivity (SEN)", f"{sen * 100:.2f}%"],
#
#                 ["Specificity (SPE)", f"{spe * 100:.2f}%"],
#
#                 ["AUC Score", f"{auc_score:.4f}"]
#
#             ]
#
#             print(f"\n{name} Performance Metrics:")
#
#             print(tabulate(performance_metrics,
#                            headers=["Metric", "Value"],
#                            tablefmt="grid"))
#
#         plt.tight_layout()
#         plt.show()

# # ====================== 脑区贡献柱状图 ======================
#
# node_impact_counts = {node:0 for node in nodes}
#
# # 构建 Intra-CG edge 对应关系
# intra_edges = build_intra_edges()
#
# # -------- Intra-CG 特征贡献 --------
# for fold in intra_fold_selected:
#     for idx in fold:
#
#         if idx < len(intra_edges):
#
#             edge = intra_edges[idx]
#             node1, node2 = edge.split("___")
#
#             node_impact_counts[node1] += 1
#             node_impact_counts[node2] += 1
#
#
# # -------- Inter-CG 特征贡献 --------
# for fold in inter_fold_selected:
#     for idx in fold:
#
#         if idx < len(nodes):
#
#             node = nodes[idx]
#             node_impact_counts[node] += 1
#
#
# # ====================== 计算归一化贡献 ======================
#
# total_counts = sum(node_impact_counts.values())
#
# impact_df = pd.DataFrame({
#     'Cingulate_Gyrus_Subregion': list(node_impact_counts.keys()),
#     'Total Feature Importance': [v/total_counts for v in node_impact_counts.values()]
# })
#
#
# # 排序并取Top8
# impact_df = impact_df.sort_values(
#     by='Total Feature Importance',
#     ascending=False
# ).head(8)
#
#
# # ====================== 绘图 ======================
#
# plt.figure(figsize=(12,5))
#
# # 获取坐标轴对象 ax
# ax = sns.barplot(
#     x='Cingulate_Gyrus_Subregion',
#     y='Total Feature Importance',
#     data=impact_df,
#     color='skyblue'
# )
#
# # --- 添加数值标注的代码 ---
# for p in ax.patches:
#     ax.annotate(
#         format(p.get_height(), '.3f'),      # 格式化保留4位小数
#         (p.get_x() + p.get_width() / 2., p.get_height()), # 标注位置：柱子顶部中心
#         ha = 'center',                      # 水平居中
#         va = 'center',                      # 垂直居中
#         xytext = (0, 9),                    # 向上偏移 9 个点
#         textcoords = 'offset points',
#         fontsize=10,
#         # fontweight='bold'
#     )
# # -----------------------
#
# plt.title(
#     'Cingulate Gyrus Subregion Importance for AD vs NC',
#     fontsize=11
# )
#
# plt.xlabel('Cingulate Gyrus Subregion')
# plt.ylabel('Total Feature Importance')
#
# plt.xticks(rotation=45)
#
# # 根据你的数据调整 y 轴范围，确保数字不会被顶框遮挡
# current_max = impact_df['Total Feature Importance'].max()
# plt.ylim(0, max(0.15, current_max * 1.2))
#
# plt.grid(axis='y', linestyle='--', alpha=0.6)
#
# plt.tight_layout()
#
# plt.show()

# # ====================== 消融实验 ROC 绘图 ======================
# from itertools import combinations
#
# # 定义模态及组合
# modalities = [("Radiomics", X1_raw), ("Intra-CG", X2_raw), ("Inter-CG", X3_raw)]
# ablation_combinations = []
# ablation_names = []
#
# # 单模态 + 双模态 + 全模态
# for r in range(1, 4):
#     for comb in combinations(modalities, r):
#         X_list = [x[1] for x in comb]
#         name_list = [x[0] for x in comb]
#         ablation_combinations.append(np.hstack(X_list))
#         ablation_names.append(" + ".join(name_list))
#
# # 二分类组合
# binary_pairs = [(0,2,'AD vs NC'), (0,1,'MCI vs NC'), (1,2,'AD vs MCI')]
#
# fig, axes = plt.subplots(1,3,figsize=(24,6))
# plt.subplots_adjust(wspace=0.3)
# for i, (neg,pos,name) in enumerate(binary_pairs):
#     idx = np.where((y==neg)|(y==pos))[0]
#     y_true_bin = (y[idx]==pos).astype(int)
#
#     results = []
#
#     for X_mod,name_mod in zip(ablation_combinations, ablation_names):
#         X_sub = X_mod[idx]
#         # Fisher-Z 转换
#         if "Radiomics" not in name_mod:
#             X_sub = np.arctanh(np.clip(X_sub,-0.99,0.99))
#
#         # 使用简单 SVM 或 LR
#         pipe = Pipeline([
#             ('imputer', SimpleImputer(strategy="median")),
#             ('scaler', StandardScaler()),
#             ('select', SelectFromModel(LogisticRegression(penalty='l1', solver='liblinear', class_weight='balanced'))),
#             ('clf', SVC(kernel='rbf', probability=True, class_weight='balanced', random_state=42))
#         ])
#         # cross_val_predict 得到概率
#         proba = cross_val_predict(pipe, X_sub, y_true_bin, cv=5, method='predict_proba', n_jobs=-1)
#         y_score = proba[:,1]
#
#         fpr,tpr,_ = roc_curve(y_true_bin, y_score)
#         auc_score = roc_auc_score(y_true_bin, y_score)
#         axes[i].plot(fpr,tpr,lw=2,label=f"{name_mod} (AUC={auc_score:.2f})")
#
#     axes[i].plot([0,1],[0,1],color='gray',linestyle='--')
#     axes[i].set_title(f"ROC: {name}", fontsize=14)
#     axes[i].set_xlabel("False Positive Rate")
#     axes[i].set_ylabel("True Positive Rate")
#     axes[i].legend(fontsize=10, loc='lower right')
#     axes[i].grid(alpha=0.3)
#
# plt.suptitle("Ablation Experiment ROC Curves", fontsize=18, fontweight='bold')
# plt.tight_layout(rect=[0,0,1,0.95])
# plt.show()

# # ====================== 消融实验结果整理表 ======================
# import pandas as pd
# from sklearn.model_selection import cross_val_predict
#
# results = []
#
# binary_pairs = [(0,2,'AD vs NC'), (0,1,'MCI vs NC'), (1,2,'AD vs MCI')]
# modalities = [("Radiomics", X1_raw), ("Intra-CG", X2_raw), ("Inter-CG", X3_raw)]
# ablation_combinations = []
# ablation_names = []
#
# # 单模态 + 双模态 + 全模态
# for r in range(1, 4):
#     for comb in combinations(modalities, r):
#         X_list = [x[1] for x in comb]
#         name_list = [x[0] for x in comb]
#         ablation_combinations.append(np.hstack(X_list))
#         ablation_names.append(" + ".join(name_list))
#
# # 遍历所有二分类任务和模态组合
# for X_mod, name_mod in zip(ablation_combinations, ablation_names):
#     row = {"Combination": name_mod}
#     for neg,pos,task_name in binary_pairs:
#         idx = np.where((y==neg)|(y==pos))[0]
#         y_true_bin = (y[idx]==pos).astype(int)
#         X_sub = X_mod[idx]
#
#         if "Radiomics" not in name_mod:
#             X_sub = np.arctanh(np.clip(X_sub,-0.99,0.99))
#
#         pipe = Pipeline([
#             ('imputer', SimpleImputer(strategy="median")),
#             ('scaler', StandardScaler()),
#             ('select', SelectFromModel(LogisticRegression(penalty='l1', solver='liblinear', class_weight='balanced'))),
#             ('clf', SVC(kernel='rbf', probability=True, class_weight='balanced', random_state=42))
#         ])
#
#         proba = cross_val_predict(pipe, X_sub, y_true_bin, cv=5, method='predict_proba', n_jobs=-1)
#         y_score = proba[:,1]
#         y_pred = (y_score>=0.5).astype(int)
#
#         auc_score = roc_auc_score(y_true_bin, y_score)
#         acc_score = accuracy_score(y_true_bin, y_pred)
#         f1 = f1_score(y_true_bin, y_pred)
#
#         row[f"{task_name} AUC"] = round(auc_score, 3)
#         row[f"{task_name} ACC"] = round(acc_score, 3)
#         row[f"{task_name} F1"] = round(f1, 3)
#
#     results.append(row)
#
# # 转换为 DataFrame
# ablation_df = pd.DataFrame(results)
# ablation_df = ablation_df.sort_values(by="AD vs NC AUC", ascending=False)
#
# # 显示表格
# print("\n=== 消融实验结果表 ===")
# print(ablation_df)
#
# # 按 AD vs NC AUC 排序
# ablation_df = ablation_df.sort_values(by="AD vs NC AUC", ascending=False)
# combinations = ablation_df["Combination"]
#
# # ====================== 消融实验指标折线图 ======================
#
# from sklearn.metrics import precision_score, recall_score
#
# results_metrics = []
#
# for X_mod, name_mod in zip(ablation_combinations, ablation_names):
#
#     idx = np.where((y==0)|(y==2))[0]  # 使用 AD vs NC 作为示例
#     y_true_bin = (y[idx]==2).astype(int)
#     X_sub = X_mod[idx]
#
#     if "Radiomics" not in name_mod:
#         X_sub = np.arctanh(np.clip(X_sub,-0.99,0.99))
#
#     pipe = Pipeline([
#         ('imputer', SimpleImputer(strategy="median")),
#         ('scaler', StandardScaler()),
#         ('select', SelectFromModel(LogisticRegression(penalty='l1', solver='liblinear', class_weight='balanced'))),
#         ('clf', SVC(kernel='rbf', probability=True, class_weight='balanced', random_state=42))
#     ])
#
#     proba = cross_val_predict(pipe, X_sub, y_true_bin, cv=5, method='predict_proba', n_jobs=-1)
#     y_score = proba[:,1]
#     y_pred = (y_score>=0.5).astype(int)
#
#     acc = accuracy_score(y_true_bin, y_pred)
#     sen = recall_score(y_true_bin, y_pred)
#     pre = precision_score(y_true_bin, y_pred)
#     f1 = f1_score(y_true_bin, y_pred)
#
#     tn, fp, fn, tp = confusion_matrix(y_true_bin, y_pred).ravel()
#     spe = tn / (tn + fp)
#
#     results_metrics.append({
#         "Combination": name_mod,
#         "ACC": acc,
#         "SEN": sen,
#         "SPE": spe,
#         "PRE": pre,
#         "F1": f1
#     })
#
# metrics_df = pd.DataFrame(results_metrics)
#
# # ====================== 消融实验折线图（ACC SEN SPE PRE F1） ======================
#
# from sklearn.metrics import precision_score, recall_score
#
# binary_tasks = [
#     (0,2,"AD vs NC"),
#     (2,1,"AD vs MCI"),
#     (0,1,"NC vs MCI")
# ]
#
# for (neg,pos,task_name) in binary_tasks:
#
#     metrics_list = []
#
#     for X_mod,name_mod in zip(ablation_combinations,ablation_names):
#
#         idx = np.where((y==neg)|(y==pos))[0]
#         y_true = (y[idx]==pos).astype(int)
#         X_sub = X_mod[idx]
#
#         if "Radiomics" not in name_mod:
#             X_sub = np.arctanh(np.clip(X_sub,-0.99,0.99))
#
#         pipe = Pipeline([
#             ('imputer', SimpleImputer(strategy="median")),
#             ('scaler', StandardScaler()),
#             ('select', SelectFromModel(LogisticRegression(
#                 penalty='l1',
#                 solver='liblinear',
#                 class_weight='balanced'
#             ))),
#             ('clf', SVC(
#                 kernel='rbf',
#                 probability=True,
#                 class_weight='balanced',
#                 random_state=42
#             ))
#         ])
#
#         proba = cross_val_predict(pipe,X_sub,y_true,cv=5,method="predict_proba",n_jobs=-1)
#
#         y_score = proba[:,1]
#         y_pred = (y_score>=0.5).astype(int)
#
#         acc = accuracy_score(y_true,y_pred)
#         sen = recall_score(y_true,y_pred)
#         pre = precision_score(y_true,y_pred)
#         f1 = f1_score(y_true,y_pred)
#
#         tn,fp,fn,tp = confusion_matrix(y_true,y_pred).ravel()
#         spe = tn/(tn+fp)
#
#         metrics_list.append([name_mod,acc,sen,spe,pre,f1])
#
#     metrics_df = pd.DataFrame(
#         metrics_list,
#         columns=["Combination","ACC","SEN","SPE","PRE","F1"]
#     )
#
#     # ===== 每个任务单独画图 =====
#     plt.figure(figsize=(7,5))
#
#     x = np.arange(5)
#     x_labels = ["ACC","SEN","SPE","PRE","F1"]
#
#     for _,row in metrics_df.iterrows():
#
#         y_vals = row[1:].values.astype(float)
#
#         plt.plot(
#             x,
#             y_vals,
#             marker='o',
#             linewidth=2,
#             label=row["Combination"]
#         )
#
#     plt.xticks(x,x_labels)
#
#     plt.ylim(0,1)
#
#     plt.title(f"Ablation Experiment: {task_name}",fontsize=14)
#
#     plt.ylabel("Performance")
#
#     plt.grid(alpha=0.3)
#
#     plt.legend(loc="lower right")
#
#     plt.tight_layout()
#
#     plt.show()

# # ====================== 适应画布并放大版：全特征显著性热图 ======================
# from scipy.stats import ttest_ind
#
# # 1. 自动计算参数
# n_nodes = len(nodes)
# total_features = X1_raw.shape[1]
# n_rad_features_per_node = total_features // n_nodes
# feature_names_list = radiomics_feature_names[:n_rad_features_per_node]
#
#
# def get_significance_matrix(X, y, neg, pos):
#     idx_neg = np.where(y == neg)[0]
#     idx_pos = np.where(y == pos)[0]
#     matrix = np.zeros((n_nodes, n_rad_features_per_node))
#     for i in range(n_nodes):
#         for j in range(n_rad_features_per_node):
#             feat_idx = i * n_rad_features_per_node + j
#             _, p = ttest_ind(X[idx_neg, feat_idx], X[idx_pos, feat_idx], nan_policy='omit')
#             matrix[i, j] = -np.log10(p) if (p > 0 and not np.isnan(p)) else 0
#     return matrix
#
#
# # 2. 计算矩阵
# mat_ad_nc = get_significance_matrix(X1_raw, y, 0, 2)
# mat_mci_nc = get_significance_matrix(X1_raw, y, 0, 1)
# mat_ad_mci = get_significance_matrix(X1_raw, y, 1, 2)
#
# auto_vmax = max(mat_ad_nc.max(), mat_mci_nc.max(), mat_ad_mci.max())
# # 3. 创建超大画布
# fig, axes = plt.subplots(3, 1, figsize=(28, 24))
#
# # 【放大核心 1】：减小左右边距 (left=0.08, right=0.95)，让图表横向横向撑满
# # bottom 留给长标签，top 留给标题
# plt.subplots_adjust(left=0.08, right=0.95, bottom=0.30, top=0.94, hspace=0.4)
#
# comparison_mats = [mat_ad_nc, mat_mci_nc, mat_ad_mci]
# titles = ['AD vs NC Significance', 'MCI vs NC Significance', 'AD vs MCI Significance']
#
# for i, ax in enumerate(axes):
#     # 【放大核心 2】：
#     # aspect='auto' 让矩形方块自动填满 ax 空间
#     # fraction=0.02 缩小颜色条宽度，pad=0.01 缩短颜色条与主图的距离
#     sns.heatmap(comparison_mats[i], ax=ax, cmap='hot',
#                 vmin=0,
#                 vmax=auto_vmax,
#                 cbar_kws={'shrink': 0.8, 'pad': 0.01, 'fraction': 0.02, 'label': r'$-\log_{10}(P)$'},
#                 yticklabels=nodes,
#                 xticklabels=False)
#
#     ax.set_title(titles[i], fontsize=22, fontweight='bold', pad=15)
#     ax.set_ylabel("Cingulate Subregions", fontsize=16)
#
#     # 稍微加粗 y 轴标签，防止被图像淹没
#     ax.tick_params(axis='y', labelsize=15, width=2)
#
# # 4. 底部标签优化
# tick_positions = np.arange(len(feature_names_list)) + 0.5
# axes[2].set_xticks(tick_positions)
#
# # 使用更陡的 75 度角，并进一步缩小字体，确保不重叠
# axes[2].set_xticklabels(feature_names_list, rotation=60, ha='right', fontsize=15)
# axes[2].set_xlabel("Radiomics Features", fontsize=18, labelpad=40)
#
# # 5. 总标题
# plt.suptitle("Cingulate Gyrus Radiomics Significance Across All Features",
#              fontsize=28, fontweight='bold', y=0.98)
#
# # 建议在运行前确保 matplotlib 窗口可以最大化查看
# plt.show()

# import os
# import numpy as np
# import pandas as pd
# import seaborn as sns
# import matplotlib.pyplot as plt
# from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier
# from sklearn.impute import SimpleImputer
# from sklearn.preprocessing import StandardScaler
# from sklearn.model_selection import StratifiedKFold, GridSearchCV
# from sklearn.svm import SVC
# from sklearn.linear_model import LogisticRegression
# from sklearn.feature_selection import VarianceThreshold, SelectFromModel
# from sklearn.metrics import confusion_matrix, classification_report, roc_curve, roc_auc_score, accuracy_score
# from sklearn.pipeline import Pipeline
# from tabulate import tabulate
# import lightgbm as lgb
# from xgboost import XGBClassifier
#
# os.environ["LOKY_MAX_CPU_COUNT"] = "4"
#
# # ====================== 配置 ======================
# target_classes = ["NC", "MCI", "AD"]
# label_map = {"NC":0, "MCI":1, "AD":2}
# label_name = "临床诊断"
# excel_path = r"example/data\data_nii\特征汇总.xlsx"
# centers = ["T2","T3","T4","T5"]
#
# # ====================== 数据加载 ======================
# def load_data():
#     df = pd.read_excel(excel_path)
#     df = df[df[label_name].isin(target_classes)]
#     df["subject_id"] = df["subject_id"].astype(str)
#     X_rad, X_intra, X_inter, Xcov, y = [], [], [], [], []
#     nodes = ["CG_L_7_1","CG_R_7_1","CG_L_7_2","CG_R_7_2","CG_L_7_3","CG_R_7_3",
#              "CG_L_7_4","CG_R_7_4","CG_L_7_5","CG_R_7_5","CG_L_7_6","CG_R_7_6",
#              "CG_L_7_7","CG_R_7_7"]
#     for _, r in df.iterrows():
#         for c in centers:
#             base = rf"example/data\data_clean\R2SN\{c}\{c}_CG"
#             p_rad = os.path.join(base, "radiomics", f"{r.subject_id}.csv")
#             p_in = os.path.join(base, "CG_R2SN", f"{r.subject_id}.csv")
#             p_out = os.path.join(base, "other_R2SN", f"{r.subject_id}.csv")
#             if all(map(os.path.exists,[p_rad,p_in,p_out])):
#                 X_rad.append(pd.read_csv(p_rad).values.flatten())
#                 mat = pd.read_csv(p_in).values
#                 X_intra.append(mat[np.triu_indices_from(mat,1)])
#                 df3 = pd.read_csv(p_out)
#                 X_inter.append(df3["CG_to_ROI_FC"].values)
#                 Xcov.append([r["年龄"], 1 if "男" in str(r["性别"]) else 0])
#                 y.append(label_map[r[label_name]])
#                 break
#     return np.array(X_rad), np.array(X_intra), np.array(X_inter), np.array(Xcov), np.array(y), df
#
# X1_raw, X2_raw, X3_raw, Xcov_raw, y, df = load_data()
# X_full_raw = np.hstack([X1_raw, X2_raw, X3_raw])
#
# from sklearn.feature_selection import RFE
#
# # ====================== 特征筛选 ======================
# def get_selectors():
#
#     return {
#
#         "Lasso":
#             SelectFromModel(
#                 LogisticRegression(penalty='l1', solver='liblinear',
#                                    class_weight='balanced')
#             ),
#
#         "Ridge":
#             SelectFromModel(
#                 LogisticRegression(penalty='l2', solver='liblinear',
#                                    class_weight='balanced')
#             ),
#
#         "Tree":
#             SelectFromModel(
#                 RandomForestClassifier(n_estimators=100)
#             ),
#
#         "RFE":
#             RFE(
#                 estimator=LogisticRegression(solver='liblinear'),
#                 n_features_to_select=30
#             )
#
#     }
#
# # ====================== 基学习器定义 ======================
# def get_models():
#
#     return {
#
#         "RF": RandomForestClassifier(random_state=42, class_weight='balanced'),
#
#         "ET": ExtraTreesClassifier(random_state=42, class_weight='balanced'),
#
#         "GB": GradientBoostingClassifier(random_state=42),
#
#         "XGB": XGBClassifier(random_state=42, eval_metric='logloss'),
#
#         "SVC": SVC(kernel='rbf', probability=True, class_weight='balanced'),
#
#         "LR_L1": LogisticRegression(penalty='l1', solver='liblinear',
#                                     class_weight='balanced', max_iter=1000),
#
#         "LR_L2": LogisticRegression(penalty='l2', solver='liblinear',
#                                     class_weight='balanced', max_iter=1000),
#
#     }
#
# # ====================== 基模型组合（三个一组） ======================
# def get_model_groups():
#
#     models = get_models()
#
#     return {
#
#         "Tree_Ensemble": [models["RF"], models["ET"], models["GB"]],
#
#         "Boost_Group": [models["XGB"], models["RF"], models["GB"]],
#
#         "Linear_Group": [models["LR_L1"], models["LR_L2"], models["SVC"]],
#
#         "Mixed_Group": [models["RF"], models["SVC"], models["XGB"]]
#
#     }
#
# # ====================== 二分类 Stack 训练 ======================
# binary_pairs = [(0,2,'NC vs AD'),(0,1,'NC vs MCI'),(1,2,'MCI vs AD')]
#
# for selector_name, selector in get_selectors().items():
#     for group_name, models in get_model_groups().items():
#
#         print("\n===================================================")
#         print(f"Feature Selection: {selector_name} | Model Group: {group_name}")
#         print("===================================================")
#
#         fig, axes = plt.subplots(2,3,figsize=(20,12))
#         plt.subplots_adjust(hspace=0.3, wspace=0.25)
#         fig.suptitle(f'{selector_name} + {group_name}', fontsize=20, fontweight='bold')
#
#         for i, (neg,pos,name) in enumerate(binary_pairs):
#
#             idx = np.where((y==neg)|(y==pos))[0]
#
#             X_sub = X_full_raw[idx]
#             Xcov_sub = Xcov_raw[idx]
#             y_sub = y[idx]
#
#             skf_bin = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
#
#             all_true_bin, all_pred_bin, all_probs_bin = [], [], []
#
#             for tr, te in skf_bin.split(X_sub, y_sub):
#
#                 meta_tr_list, meta_te_list = [], []
#
#                 y_tr_bin = (y_sub[tr] == pos).astype(int)
#                 y_te_bin = (y_sub[te] == pos).astype(int)
#
#                 meta_tr_list = []
#                 meta_te_list = []
#
#                 for model in models:
#                     pipe = Pipeline([
#
#                         ('imputer', SimpleImputer(strategy="median")),
#                         ('var_filter', VarianceThreshold(0.001)),
#                         ('scaler', StandardScaler()),
#                         ('select', selector),
#                         ('clf', model)
#
#                     ])
#
#                 pipe.fit(X_sub[tr], y_tr_bin)
#
#                 meta_tr_list.append(pipe.predict_proba(X_sub[tr]))
#                 meta_te_list.append(pipe.predict_proba(X_sub[te]))
#
#                 meta_tr = np.hstack(meta_tr_list)
#                 meta_te = np.hstack(meta_te_list)
#
#                 cov_pipe = Pipeline([
#                     ('imputer',SimpleImputer(strategy="median")),
#                     ('scaler',StandardScaler())
#                 ])
#
#                 meta_tr = np.hstack([meta_tr, cov_pipe.fit_transform(Xcov_sub[tr])])
#                 meta_te = np.hstack([meta_te, cov_pipe.transform(Xcov_sub[te])])
#
#                 meta_clf = LogisticRegression(max_iter=1000, class_weight='balanced')
#
#                 param_grid_meta = {'C':[0.01,0.1,0.5,1.0]}
#
#                 grid_meta = GridSearchCV(meta_clf, param_grid_meta,
#                                          cv=3, scoring='f1_macro', n_jobs=4)
#
#                 grid_meta.fit(meta_tr, y_tr_bin)
#
#                 all_true_bin.extend(y_te_bin.tolist())
#                 all_pred_bin.extend(grid_meta.predict(meta_te).astype(int).tolist())
#                 all_probs_bin.append(grid_meta.predict_proba(meta_te))
#
#             all_true_bin = np.array(all_true_bin)
#             all_pred_bin = np.array(all_pred_bin)
#             all_probs_bin = np.vstack(all_probs_bin)
#
#             # ====================== ROC ======================
#
#             y_score = all_probs_bin[:,1]
#
#             fpr,tpr,_ = roc_curve(all_true_bin,y_score)
#
#             auc_score = roc_auc_score(all_true_bin,y_score)
#
#             ax_roc = axes[0,i]
#
#             ax_roc.plot(fpr,tpr,color='#e74c3c',lw=2,label=f'AUC={auc_score:.3f}')
#
#             ax_roc.plot([0,1],[0,1],color='gray',linestyle='--')
#
#             ax_roc.set_title(f'ROC: {name}', fontsize=14)
#
#             ax_roc.set_xlabel('False Positive Rate')
#             ax_roc.set_ylabel('True Positive Rate')
#
#             ax_roc.legend(loc="lower right")
#
#             ax_roc.grid(alpha=0.3)
#
#             # ====================== 混淆矩阵 ======================
#
#             cm = confusion_matrix(all_true_bin, all_pred_bin)
#
#             ax_cm = axes[1,i]
#
#             sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax_cm,
#                         xticklabels=[target_classes[neg], target_classes[pos]],
#                         yticklabels=[target_classes[neg], target_classes[pos]],
#                         cbar_kws={'shrink': 0.8})
#
#             ax_cm.set_title(f'CM: {name}')
#
#             ax_cm.set_xlabel('Predicted')
#             ax_cm.set_ylabel('True')
#
#             # ====================== 指标 ======================
#
#             tn, fp, fn, tp = cm.ravel()
#
#             acc = (tp + tn) / (tp + tn + fp + fn)
#
#             sen = tp / (tp + fn) if (tp + fn) > 0 else 0
#
#             spe = tn / (tn + fp) if (tn + fp) > 0 else 0
#
#             performance_metrics = [
#
#                 ["Accuracy (ACC)", f"{acc * 100:.2f}%"],
#
#                 ["Sensitivity (SEN)", f"{sen * 100:.2f}%"],
#
#                 ["Specificity (SPE)", f"{spe * 100:.2f}%"],
#
#                 ["AUC Score", f"{auc_score:.4f}"]
#
#             ]
#
#             print(f"\n{name} Performance Metrics:")
#
#             print(tabulate(performance_metrics,
#                            headers=["Metric", "Value"],
#                            tablefmt="grid"))
#
#         plt.tight_layout()
#         plt.show()

import os
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import VarianceThreshold, SelectFromModel
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, roc_auc_score, accuracy_score
from sklearn.pipeline import Pipeline
from tabulate import tabulate
import lightgbm as lgb
from xgboost import XGBClassifier

os.environ["LOKY_MAX_CPU_COUNT"] = "4"

# ====================== 配置 ======================
target_classes = ["NC", "MCI", "AD"]
label_map = {"NC":0, "MCI":1, "AD":2}
label_name = "临床诊断"
excel_path = r"example/data\data_nii\特征汇总.xlsx"
centers = ["T2","T3","T4","T5"]

# ====================== 数据加载 ======================
def load_data():
    df = pd.read_excel(excel_path)
    df = df[df[label_name].isin(target_classes)]
    df["subject_id"] = df["subject_id"].astype(str)
    X_rad, X_intra, X_inter, Xcov, y = [], [], [], [], []
    nodes = ["CG_L_7_1","CG_R_7_1","CG_L_7_2","CG_R_7_2","CG_L_7_3","CG_R_7_3",
             "CG_L_7_4","CG_R_7_4","CG_L_7_5","CG_R_7_5","CG_L_7_6","CG_R_7_6",
             "CG_L_7_7","CG_R_7_7"]
    for _, r in df.iterrows():
        for c in centers:
            base = rf"example/data\data_clean\R2SN\{c}\{c}_CG"
            p_rad = os.path.join(base, "radiomics", f"{r.subject_id}.csv")
            p_in = os.path.join(base, "CG_R2SN", f"{r.subject_id}.csv")
            p_out = os.path.join(base, "other_R2SN", f"{r.subject_id}.csv")
            if all(map(os.path.exists,[p_rad,p_in,p_out])):
                X_rad.append(pd.read_csv(p_rad).values.flatten())
                mat = pd.read_csv(p_in).values
                X_intra.append(mat[np.triu_indices_from(mat,1)])
                df3 = pd.read_csv(p_out)
                X_inter.append(df3["CG_to_ROI_FC"].values)
                Xcov.append([r["年龄"], 1 if "男" in str(r["性别"]) else 0])
                y.append(label_map[r[label_name]])
                break
    return np.array(X_rad), np.array(X_intra), np.array(X_inter), np.array(Xcov), np.array(y), df

X1_raw, X2_raw, X3_raw, Xcov_raw, y, df = load_data()
X_full_raw = np.hstack([X1_raw, X2_raw, X3_raw])

from sklearn.feature_selection import RFE

# ====================== 特征筛选 ======================
def get_selectors():

    return {

        "Lasso":
            SelectFromModel(
                LogisticRegression(penalty='l1', solver='liblinear',
                                   class_weight='balanced')
            ),

        "Ridge":
            SelectFromModel(
                LogisticRegression(penalty='l2', solver='liblinear',
                                   class_weight='balanced')
            ),

        "Tree":
            SelectFromModel(
                RandomForestClassifier(n_estimators=100)
            ),

        "RFE":
            RFE(
                estimator=LogisticRegression(solver='liblinear'),
                n_features_to_select=30
            )

    }

# ====================== 基学习器定义 ======================
def get_models():

    return {

        "RF": RandomForestClassifier(random_state=42, class_weight='balanced'),

        "ET": ExtraTreesClassifier(random_state=42, class_weight='balanced'),

        "GB": GradientBoostingClassifier(random_state=42),

        "XGB": XGBClassifier(random_state=42, eval_metric='logloss'),

        "SVC": SVC(kernel='rbf', probability=True, class_weight='balanced'),

        "LR_L1": LogisticRegression(penalty='l1', solver='liblinear',
                                    class_weight='balanced', max_iter=1000),

        "LR_L2": LogisticRegression(penalty='l2', solver='liblinear',
                                    class_weight='balanced', max_iter=1000),

    }

from itertools import combinations

# ====================== 基模型组合（5个一组） ======================
def get_model_groups():

    models = get_models()

    model_names = list(models.keys())

    groups = {}

    for combo in combinations(model_names, 5):

        group_name = "_".join(combo)

        groups[group_name] = [models[m] for m in combo]

    return groups

# ====================== 二分类 Stack 训练 ======================
binary_pairs = [(0,2,'NC vs AD'),(0,1,'NC vs MCI'),(1,2,'MCI vs AD')]

for selector_name, selector in get_selectors().items():
    for group_name, models in get_model_groups().items():

        print("\n===================================================")
        print(f"Feature Selection: {selector_name} | Model Group: {group_name}")
        print("===================================================")

        fig, axes = plt.subplots(2,3,figsize=(20,12))
        plt.subplots_adjust(hspace=0.3, wspace=0.25)
        fig.suptitle(f'{selector_name} + {group_name}', fontsize=20, fontweight='bold')

        for i, (neg,pos,name) in enumerate(binary_pairs):

            idx = np.where((y==neg)|(y==pos))[0]

            X_sub = X_full_raw[idx]
            Xcov_sub = Xcov_raw[idx]
            y_sub = y[idx]

            skf_bin = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

            all_true_bin, all_pred_bin, all_probs_bin = [], [], []

            for tr, te in skf_bin.split(X_sub, y_sub):

                meta_tr_list, meta_te_list = [], []

                y_tr_bin = (y_sub[tr] == pos).astype(int)
                y_te_bin = (y_sub[te] == pos).astype(int)

                meta_tr_list = []
                meta_te_list = []

                for model in models:
                    pipe = Pipeline([

                        ('imputer', SimpleImputer(strategy="median")),
                        ('var_filter', VarianceThreshold(0.001)),
                        ('scaler', StandardScaler()),
                        ('select', selector),
                        ('clf', model)

                    ])

                    pipe.fit(X_sub[tr], y_tr_bin)

                    meta_tr_list.append(pipe.predict_proba(X_sub[tr]))
                    meta_te_list.append(pipe.predict_proba(X_sub[te]))

                meta_tr = np.hstack(meta_tr_list)
                meta_te = np.hstack(meta_te_list)

                cov_pipe = Pipeline([
                    ('imputer',SimpleImputer(strategy="median")),
                    ('scaler',StandardScaler())
                ])

                meta_tr = np.hstack([meta_tr, cov_pipe.fit_transform(Xcov_sub[tr])])
                meta_te = np.hstack([meta_te, cov_pipe.transform(Xcov_sub[te])])

                meta_clf = LogisticRegression(max_iter=1000, class_weight='balanced')

                param_grid_meta = {'C':[0.01,0.1,0.5,1.0]}

                grid_meta = GridSearchCV(meta_clf, param_grid_meta,
                                         cv=3, scoring='f1_macro', n_jobs=4)

                grid_meta.fit(meta_tr, y_tr_bin)

                all_true_bin.extend(y_te_bin.tolist())
                all_pred_bin.extend(grid_meta.predict(meta_te).astype(int).tolist())
                all_probs_bin.append(grid_meta.predict_proba(meta_te))

            all_true_bin = np.array(all_true_bin)
            all_pred_bin = np.array(all_pred_bin)
            all_probs_bin = np.vstack(all_probs_bin)

            # ====================== ROC ======================

            y_score = all_probs_bin[:,1]

            fpr,tpr,_ = roc_curve(all_true_bin,y_score)

            auc_score = roc_auc_score(all_true_bin,y_score)

            ax_roc = axes[0,i]

            ax_roc.plot(fpr,tpr,color='#e74c3c',lw=2,label=f'AUC={auc_score:.3f}')

            ax_roc.plot([0,1],[0,1],color='gray',linestyle='--')

            ax_roc.set_title(f'ROC: {name}', fontsize=14)

            ax_roc.set_xlabel('False Positive Rate')
            ax_roc.set_ylabel('True Positive Rate')

            ax_roc.legend(loc="lower right")

            ax_roc.grid(alpha=0.3)

            # ====================== 混淆矩阵 ======================

            cm = confusion_matrix(all_true_bin, all_pred_bin)

            ax_cm = axes[1,i]

            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax_cm,
                        xticklabels=[target_classes[neg], target_classes[pos]],
                        yticklabels=[target_classes[neg], target_classes[pos]],
                        cbar_kws={'shrink': 0.8})

            ax_cm.set_title(f'CM: {name}')

            ax_cm.set_xlabel('Predicted')
            ax_cm.set_ylabel('True')

            # ====================== 指标 ======================

            tn, fp, fn, tp = cm.ravel()

            acc = (tp + tn) / (tp + tn + fp + fn)

            sen = tp / (tp + fn) if (tp + fn) > 0 else 0

            spe = tn / (tn + fp) if (tn + fp) > 0 else 0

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

        plt.tight_layout()
        plt.show()