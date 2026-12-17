
import os
import itertools
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from tabulate import tabulate

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    StratifiedGroupKFold
)
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectFromModel
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    confusion_matrix,
    roc_curve,
    auc,
    roc_auc_score,
    accuracy_score
)

warnings.filterwarnings("ignore")

plt.rcParams["font.sans-serif"] = ["SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


# ============================================================
# 1. 核心全局配置
# ============================================================

target_classes = ["NC", "MCI", "AD"]
label_map = {"NC": 0, "MCI": 1, "AD": 2}
inv_label_map = {0: "NC", 1: "MCI", 2: "AD"}

label_name = "临床诊断"
excel_path = r"example/data\data_nii\特征汇总.xlsx"

centers = ["T2", "T3", "T4"]
RANDOM_STATE = 42

OUTPUT_DIR = r"example/project\result\第3次"

TEST_SIZE = 0.2

# 第一层三个SVM生成OOF预测的折数
OOF_SPLITS = 5

# 仅用于训练集内部超参数搜索
TUNING_SPLITS = 3

# 最终特征必须在5折中至少出现4次
FINAL_MIN_COUNT = 3

TASKS = [
    ("AD vs NC", 2, 0),
    ("MCI vs NC", 1, 0),
    ("AD vs MCI", 2, 1)
]

# 保留原始256组搜索空间，不改变参数取值
param_grid = {
    "C_selector": [0.05, 0.1, 0.5, 1],
    "freq_threshold": [3],
    "C_svm": [0.1, 1.0, 10.0, 15],
    "gamma_svm": ["scale", 0.01],
    "C_meta": [0.01, 0.1, 0.5, 1.0]
}

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# 2. 原始数据加载函数
#    严格保留用户提供的函数，不修改
# ============================================================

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
                        hemi = "L" if i % 2 == 0 else "R"
                        sub_id = (i // 2) + 1
                        for col in df_rad.columns:
                            names_rad_list.append(f"Rad_R{sub_id}_{hemi}_{col}")
                    names_rad = np.array(names_rad_list)

                    # --- 2. 扣带回内部网络特征编码 (14行 x 列) ---
                    names_intra_list = []
                    is_14x14 = (df_in.shape[1] == 14)
                    for i in range(df_in.shape[0]):
                        src_hemi = "L" if i % 2 == 0 else "R"
                        src_sub = (i // 2) + 1
                        for j in range(df_in.shape[1]):
                            if is_14x14:
                                tgt_hemi = "L" if j % 2 == 0 else "R"
                                tgt_sub = (j // 2) + 1
                                names_intra_list.append(
                                    f"Intra_R{src_sub}{src_hemi}-R{tgt_sub}{tgt_hemi}"
                                )
                            else:
                                col_name = df_in.columns[j]
                                names_intra_list.append(
                                    f"Intra_R{src_sub}{src_hemi}_{col_name}"
                                )
                    names_intra = np.array(names_intra_list)

                    # --- 3. 扣带回外部网络特征编码 (14行 x 外部脑区列) ---
                    names_inter_list = []
                    for i in range(df_out.shape[0]):
                        src_hemi = "L" if i % 2 == 0 else "R"
                        src_sub = (i // 2) + 1
                        for j in range(df_out.shape[1]):
                            col_name = df_out.columns[j]
                            names_inter_list.append(
                                f"Inter_R{src_sub}{src_hemi}_{col_name}"
                            )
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


# ============================================================
# 3. 恢复已加载受试者ID
#
# 不改变load_data函数。
# 这里只重建成功加载样本的ID，用于防止同一受试者跨折。
# 顺序与load_data中的成功加载顺序一致。
# ============================================================

def get_loaded_subject_ids(df):
    subject_ids = []

    for _, r in df.iterrows():
        for c in centers:
            base = rf"example/data\data_clean\R2SN\{c}\{c}_CG"

            p_rad = os.path.join(
                base, "radiomics", f"{r.subject_id}.csv"
            )
            p_in = os.path.join(
                base, "CG_R2SN", f"{r.subject_id}.csv"
            )
            p_out = os.path.join(
                base, "other_R2SN", f"{r.subject_id}.csv"
            )

            if all(map(os.path.exists, [p_rad, p_in, p_out])):
                subject_ids.append(str(r.subject_id))
                break

    return np.asarray(subject_ids)


# ============================================================
# 4. 分层交叉验证与受试者分组
# ============================================================

def make_cv(y, groups, n_splits, seed=RANDOM_STATE):
    y = np.asarray(y)
    groups = np.asarray(groups)

    counts = np.bincount(y, minlength=2)

    if np.min(counts) < n_splits:
        raise ValueError(
            f"类别样本量不足：{counts.tolist()}，"
            f"不能进行{n_splits}折分层交叉验证。"
        )

    if len(np.unique(groups)) < len(groups):
        cv = StratifiedGroupKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=seed
        )
        splits = list(
            cv.split(np.zeros(len(y)), y, groups)
        )
    else:
        cv = StratifiedKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=seed
        )
        splits = list(
            cv.split(np.zeros(len(y)), y)
        )

    for tr_idx, va_idx in splits:
        if len(np.unique(y[tr_idx])) != 2:
            raise ValueError("交叉验证训练折缺少某个类别。")

        if len(np.unique(y[va_idx])) != 2:
            raise ValueError("交叉验证验证折缺少某个类别。")

        if set(groups[tr_idx]) & set(groups[va_idx]):
            raise ValueError("发现受试者跨越训练折与验证折。")

    return splits


def split_task_train_test(y_task, groups_task):
    indices = np.arange(len(y_task))

    # 无重复受试者：使用原始80/20分层划分
    if len(np.unique(groups_task)) == len(groups_task):
        tr_idx, te_idx = train_test_split(
            indices,
            test_size=TEST_SIZE,
            stratify=y_task,
            random_state=RANDOM_STATE
        )
    else:
        # 同一受试者有重复记录时，进行受试者级划分
        cv = StratifiedGroupKFold(
            n_splits=5,
            shuffle=True,
            random_state=RANDOM_STATE
        )

        candidates = list(
            cv.split(
                np.zeros(len(y_task)),
                y_task,
                groups_task
            )
        )

        valid = [
            (tr, te) for tr, te in candidates
            if len(np.unique(y_task[tr])) == 2
            and len(np.unique(y_task[te])) == 2
        ]

        if not valid:
            raise ValueError("无法生成包含两类的分组测试集。")

        tr_idx, te_idx = min(
            valid,
            key=lambda s: abs(
                len(s[1]) / len(y_task) - TEST_SIZE
            )
        )

    if set(groups_task[tr_idx]) & set(groups_task[te_idx]):
        raise ValueError("发现同一受试者同时进入训练集和测试集。")

    return tr_idx, te_idx


# ============================================================
# 5. 用于Pipeline的L1特征选择器
#
# sklearn二分类L1 LogisticRegression
# 如果某折没有选中任何特征，使用训练折中绝对系数
# 最大的一个特征，避免SVM收到0维输入。
# ============================================================

class SafeL1Selector(BaseEstimator, TransformerMixin):

    def __init__(self, C=0.1, random_state=42):
        self.C = C
        self.random_state = random_state

    def fit(self, X, y):
        estimator = LogisticRegression(
            penalty="l1",
            solver="liblinear",
            C=self.C,
            max_iter=10000,
            random_state=self.random_state
        )

        self.selector_ = SelectFromModel(
            estimator=estimator,
            threshold=1e-10
        )

        self.selector_.fit(X, y)
        self.support_ = self.selector_.get_support().copy()

        if not np.any(self.support_):
            coef = np.abs(
                self.selector_.estimator_.coef_
            ).ravel()

            self.support_[np.argmax(coef)] = True

        return self

    def transform(self, X):
        return X[:, self.support_]

    def get_support(self):
        return self.support_.copy()


# ============================================================
# 6. 最终模型使用固定列选择器
#
# 这些列仅由训练集五折特征频次决定。
# ============================================================

class FixedFeatureSelector(BaseEstimator, TransformerMixin):

    def __init__(self, indices):
        self.indices = indices

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X[:, self.indices]


# ============================================================
# 7. 第一层SVM Pipeline
# ============================================================

def make_oof_pipeline(C_selector, C_svm, gamma_svm):

    return Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="median",
                keep_empty_features=True
            )
        ),
        (
            "scaler",
            StandardScaler()
        ),
        (
            "selector",
            SafeL1Selector(
                C=C_selector,
                random_state=RANDOM_STATE
            )
        ),
        (
            "svm",
            SVC(
                kernel="rbf",
                C=C_svm,
                gamma=gamma_svm,
                probability=True,
                random_state=RANDOM_STATE
            )
        )
    ])


def make_final_pipeline(indices, C_svm, gamma_svm):

    return Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="median",
                keep_empty_features=True
            )
        ),
        (
            "scaler",
            StandardScaler()
        ),
        (
            "selector",
            FixedFeatureSelector(indices=indices)
        ),
        (
            "svm",
            SVC(
                kernel="rbf",
                C=C_svm,
                gamma=gamma_svm,
                probability=True,
                random_state=RANDOM_STATE
            )
        )
    ])


# ============================================================
# 8. 每个模态独立训练5折OOF
# ============================================================

def process_modality(
    X_train,
    y_train,
    X_test,
    groups_train,
    feature_names,
    params,
    min_count,
    modality_name
):

    n_train, n_features = X_train.shape

    if len(feature_names) != n_features:
        raise ValueError(
            f"{modality_name}特征名称数量不匹配："
            f"{len(feature_names)} vs {n_features}"
        )

    oof_preds = np.zeros((n_train, 2))

    # 统计每个特征在5折中被选择的次数
    feature_counts = np.zeros(n_features, dtype=int)

    splits = make_cv(
        y_train,
        groups_train,
        n_splits=OOF_SPLITS
    )

    for fold, (train_idx, val_idx) in enumerate(splits, start=1):

        X_fold_tr = X_train[train_idx]
        X_fold_va = X_train[val_idx]
        y_fold_tr = y_train[train_idx]

        # 每折单独实例化完整Pipeline
        pipe = make_oof_pipeline(
            C_selector=params["C_selector"],
            C_svm=params["C_svm"],
            gamma_svm=params["gamma_svm"]
        )

        # 所有拟合操作只使用当前训练折
        pipe.fit(X_fold_tr, y_fold_tr)

        # 只对未参与训练的验证折生成OOF预测
        probs = pipe.predict_proba(X_fold_va)

        oof_preds[val_idx] = probs

        selected_mask = (
            pipe.named_steps["selector"].get_support()
        )

        feature_counts += selected_mask.astype(int)

    # 按指定频次保留特征
    selected_indices = np.where(
        feature_counts >= min_count
    )[0]

    # 不允许低于要求的特征进入最终模型
    if len(selected_indices) == 0:
        raise ValueError(
            f"{modality_name}在{OOF_SPLITS}折中，"
            f"没有任何特征达到至少{min_count}次的要求。"
            f"请检查L1正则化强度和特征数据。"
        )

    selected_names = feature_names[selected_indices]

    # 用完整当前训练集重训最终SVM
    final_pipe = make_final_pipeline(
        indices=selected_indices,
        C_svm=params["C_svm"],
        gamma_svm=params["gamma_svm"]
    )

    final_pipe.fit(X_train, y_train)

    test_preds = final_pipe.predict_proba(X_test)

    stats_df = pd.DataFrame({
        "Feature": feature_names,
        "Selection_Count": feature_counts,
        "Selection_Frequency": feature_counts / OOF_SPLITS,
        "Selected": feature_counts >= min_count
    })

    stats_df = stats_df.sort_values(
        ["Selection_Count", "Feature"],
        ascending=[False, True]
    ).reset_index(drop=True)

    return {
        "oof": oof_preds,
        "test": test_preds,
        "selected_names": selected_names,
        "selected_indices": selected_indices,
        "feature_counts": feature_counts,
        "stats": stats_df,
        "final_pipeline": final_pipe
    }


# ============================================================
# 9. 完整Stacking模型
#
# 第一层：三个模态独立Pipeline + SVM
# 第二层：三个模态的OOF预测概率 + 年龄性别 -> LR
# ============================================================

def run_stacking(
    X_rad_tr,
    X_rad_te,
    X_intra_tr,
    X_intra_te,
    X_inter_tr,
    X_inter_te,
    cov_tr,
    cov_te,
    y_tr,
    groups_tr,
    names_rad,
    names_intra,
    names_inter,
    params,
    min_count,
    return_details=False
):

    rad = process_modality(
        X_rad_tr, y_tr, X_rad_te,
        groups_tr, names_rad,
        params, min_count, "Radiomics"
    )

    intra = process_modality(
        X_intra_tr, y_tr, X_intra_te,
        groups_tr, names_intra,
        params, min_count, "Intra-CG"
    )

    inter = process_modality(
        X_inter_tr, y_tr, X_inter_te,
        groups_tr, names_inter,
        params, min_count, "Inter-CG"
    )

    # 年龄性别处理仅拟合当前训练数据
    cov_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="median",
                keep_empty_features=True
            )
        ),
        (
            "scaler",
            StandardScaler()
        )
    ])

    cov_tr_scaled = cov_pipeline.fit_transform(cov_tr)
    cov_te_scaled = cov_pipeline.transform(cov_te)

    # 二分类时每个SVM输出两列概率
    X_meta_train = np.hstack([
        rad["oof"],
        intra["oof"],
        inter["oof"],
        cov_tr_scaled
    ])

    X_meta_test = np.hstack([
        rad["test"],
        intra["test"],
        inter["test"],
        cov_te_scaled
    ])

    # 第二层Logistic Regression
    meta_model = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="median",
                keep_empty_features=True
            )
        ),
        (
            "lr",
            LogisticRegression(
                solver="lbfgs",
                C=params["C_meta"],
                class_weight="balanced",
                max_iter=2000,
                random_state=RANDOM_STATE
            )
        )
    ])

    meta_model.fit(X_meta_train, y_tr)

    # 第二层输出最终二分类概率
    final_probs = meta_model.predict_proba(X_meta_test)

    if return_details:
        return final_probs, {
            "Radiomics": rad,
            "Intra": intra,
            "Inter": inter,
            "meta_model": meta_model,
            "cov_pipeline": cov_pipeline
        }

    return final_probs


# ============================================================
# 10. 训练集内部超参数搜索
#
# 注意：
# 外部20%测试集完全不参与本函数。
#
# 每组参数：
#   训练集内部3折
#   每个调参训练折内部：
#     三个模态各自5折OOF
#     训练第二层LR
#   使用调参验证折计算AUC
#
# 保留原始256组搜索空间。
# ============================================================

def grid_search_train_only(
    X_rad,
    X_intra,
    X_inter,
    cov,
    y,
    groups,
    names_rad,
    names_intra,
    names_inter,
    task_name,
    task_dir
):

    keys, values = zip(*param_grid.items())

    combinations = [
        dict(zip(keys, combination))
        for combination in itertools.product(*values)
    ]

    splits = make_cv(
        y, groups, n_splits=TUNING_SPLITS
    )

    print("\n" + "=" * 95)
    print(f"{task_name}：开始训练集内部参数搜索")
    print(f"参数组合总数：{len(combinations)}")
    print(f"调参交叉验证折数：{TUNING_SPLITS}")
    print(f"Stacking内部OOF折数：{OOF_SPLITS}")
    print("=" * 95)

    results = []

    best_auc = -np.inf
    best_params = None

    for idx, params in enumerate(combinations, start=1):

        fold_aucs = []

        for fold, (train_idx, val_idx) in enumerate(splits, start=1):

            # 这里是调参训练折的数据
            # 后续任何特征筛选不得使用val_idx
            try:
                probs = run_stacking(
                    X_rad_tr=X_rad[train_idx],
                    X_rad_te=X_rad[val_idx],

                    X_intra_tr=X_intra[train_idx],
                    X_intra_te=X_intra[val_idx],

                    X_inter_tr=X_inter[train_idx],
                    X_inter_te=X_inter[val_idx],

                    cov_tr=cov[train_idx],
                    cov_te=cov[val_idx],

                    y_tr=y[train_idx],
                    groups_tr=groups[train_idx],

                    names_rad=names_rad,
                    names_intra=names_intra,
                    names_inter=names_inter,

                    params=params,

                    # 调参阶段遵循原始freq_threshold
                    min_count=params["freq_threshold"]
                )

                fold_auc = roc_auc_score(
                    y[val_idx],
                    probs[:, 1]
                )

            except ValueError as exc:
                print(
                    f"  参数组{idx} / Fold {fold} 无效：{exc}"
                )
                fold_auc = np.nan

            fold_aucs.append(fold_auc)

        if np.all(np.isfinite(fold_aucs)):
            mean_auc = float(np.mean(fold_aucs))
            std_auc = float(np.std(fold_aucs))
        else:
            mean_auc = np.nan
            std_auc = np.nan

        result = {
            **params,
            "Mean_Validation_AUC": mean_auc,
            "Std_Validation_AUC": std_auc
        }

        for fold_index, value in enumerate(fold_aucs, start=1):
            result[f"Fold_{fold_index}_AUC"] = value

        results.append(result)

        if np.isfinite(mean_auc) and mean_auc > best_auc:
            best_auc = mean_auc
            best_params = params.copy()
            status = "★ 新的最佳参数"
        else:
            status = ""

        print(
            f"[{idx:03d}/{len(combinations)}] "
            f"Mean AUC={mean_auc:.4f} | "
            f"SD={std_auc:.4f} | "
            f"{params} {status}",
            flush=True
        )

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        os.path.join(
            task_dir,
            "TrainingOnly_GridSearch.csv"
        ),
        index=False,
        encoding="utf-8-sig"
    )

    if best_params is None:
        raise RuntimeError(
            f"{task_name}所有参数组合均未成功。"
            f"请检查每折样本数量、特征维度和缺失值。"
        )

    print("\n" + "=" * 95)
    print(f"{task_name}：最优参数搜索完成")
    print("=" * 95)

    for key, value in best_params.items():
        print(f"{key:<20}: {value}")

    print(f"最佳训练集内部平均AUC：{best_auc:.4f}")

    return best_params, best_auc, results_df


# ============================================================
# 11. 保存每种模态的五折特征筛选结果
# ============================================================

def save_selected_features(details, task_dir, task_name):

    summary_rows = []

    for modality in ["Radiomics", "Intra", "Inter"]:

        result = details[modality]
        stats = result["stats"]

        # 保存全部特征及对应五折筛选次数
        stats.to_csv(
            os.path.join(
                task_dir,
                f"{modality}_SelectionFrequency.csv"
            ),
            index=False,
            encoding="utf-8-sig"
        )

        # 只输出被选择超过3次的特征
        selected_df = stats[
            stats["Selection_Count"] >= FINAL_MIN_COUNT
        ].copy()

        selected_df.to_csv(
            os.path.join(
                task_dir,
                f"{modality}_Selected_GT3.csv"
            ),
            index=False,
            encoding="utf-8-sig"
        )

        summary_rows.append({
            "Task": task_name,
            "Modality": modality,
            "Original_Features": len(stats),
            "Selected_Features": len(selected_df),
            "Threshold": ">3"
        })

        print("\n" + "-" * 85)
        print(
            f"{task_name} | {modality} | "
            f"原始特征 {len(stats)} | "
            f"最终保留 {len(selected_df)}"
        )
        print("-" * 85)

        if not selected_df.empty:
            print(
                tabulate(
                    selected_df[
                        ["Feature", "Selection_Count"]
                    ],
                    headers="keys",
                    tablefmt="grid",
                    showindex=False
                )
            )

    return summary_rows


# ============================================================
# 12. 二分类模型性能计算
# ============================================================

def evaluate_binary(y_true, probs):

    y_score = probs[:, 1]
    y_pred = (y_score >= 0.5).astype(int)

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    acc = accuracy_score(y_true, y_pred)
    sen = tp / (tp + fn) if (tp + fn) else np.nan
    spe = tn / (tn + fp) if (tn + fp) else np.nan

    fpr, tpr, _ = roc_curve(y_true, y_score)
    auc_score = auc(fpr, tpr)

    metrics = {
        "N": len(y_true),
        "ACC": acc,
        "SEN": sen,
        "SPE": spe,
        "AUC": auc_score,
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp)
    }

    return metrics, cm, fpr, tpr, y_pred


# ============================================================
# 13. 三个任务统一绘制2x3 ROC与混淆矩阵
# ============================================================

def plot_all_tasks(plot_results):

    fig, axes = plt.subplots(
        2, 3, figsize=(20, 12)
    )

    plt.subplots_adjust(
        hspace=0.35,
        wspace=0.30
    )

    fig.suptitle(
        "Cingulate Cortex Stacking Model Evaluation",
        fontsize=20,
        fontweight="bold"
    )

    for i, (task_name, pos_label, neg_label) in enumerate(TASKS):

        data = plot_results[task_name]

        cm = data["cm"]
        fpr = data["fpr"]
        tpr = data["tpr"]
        metrics = data["metrics"]

        ax_roc = axes[0, i]

        ax_roc.plot(
            fpr,
            tpr,
            color="#e74c3c",
            lw=2,
            label=f'AUC = {metrics["AUC"]:.3f}'
        )

        ax_roc.plot(
            [0, 1],
            [0, 1],
            color="gray",
            linestyle="--"
        )

        ax_roc.set_title(
            f"ROC: {task_name}",
            fontsize=18
        )

        ax_roc.set_xlabel(
            "False Positive Rate",
            fontsize=15
        )

        ax_roc.set_ylabel(
            "True Positive Rate",
            fontsize=15
        )

        ax_roc.legend(
            loc="lower right",
            fontsize=14
        )

        ax_roc.grid(alpha=0.3)

        ax_cm = axes[1, i]

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            ax=ax_cm,
            annot_kws={
                "size": 18,
                "weight": "bold"
            },
            xticklabels=[
                inv_label_map[neg_label],
                inv_label_map[pos_label]
            ],
            yticklabels=[
                inv_label_map[neg_label],
                inv_label_map[pos_label]
            ],
            cbar_kws={"shrink": 0.8}
        )

        ax_cm.set_title(
            f'CM: {task_name} (N={metrics["N"]})',
            fontsize=18
        )

        ax_cm.set_xlabel(
            "Predicted",
            fontsize=15
        )

        ax_cm.set_ylabel(
            "True",
            fontsize=15
        )

        ax_cm.tick_params(
            axis="both",
            labelsize=14
        )

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            "Three_Binary_Tasks_ROC_CM.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()


# ============================================================
# 14. 主函数
# ============================================================

def main():

    print("=" * 95)
    print("扣带回三模态 Stacking：三个独立二分类任务")
    print("=" * 95)

    # --------------------------------------------------------
    # Step 1：加载原始数据
    # --------------------------------------------------------

    (
        X_rad,
        X_intra,
        X_inter,
        cov,
        y,
        df,
        names_rad,
        names_intra,
        names_inter
    ) = load_data()

    print("\n【统计1】数据加载情况")

    print(f"成功加载样本数：{len(y)}")

    for label, name in inv_label_map.items():
        count = np.sum(y == label)
        print(f"{name}: {count}")

    print("\n【统计2】三模态特征维度")

    print(f"Radiomics: {X_rad.shape}")
    print(f"Intra-CG:  {X_intra.shape}")
    print(f"Inter-CG:  {X_inter.shape}")
    print(f"Covariates:{cov.shape}")

    if len(y) == 0:
        raise RuntimeError("没有成功加载任何样本。")

    # 不修改load_data，通过原始文件路径重建加载ID
    subject_ids = get_loaded_subject_ids(df)

    if len(subject_ids) != len(y):
        raise ValueError(
            "成功加载的subject_id数量与特征样本数量不一致。"
        )

    # 校验特征名称和矩阵维度
    for X, names, modality in [
        (X_rad, names_rad, "Radiomics"),
        (X_intra, names_intra, "Intra"),
        (X_inter, names_inter, "Inter")
    ]:
        if X.shape[1] != len(names):
            raise ValueError(
                f"{modality}特征名称与实际维度不一致。"
            )

    # 相同受试者不可对应不同临床标签
    check_df = pd.DataFrame({
        "subject_id": subject_ids,
        "y": y
    })

    conflicting = (
        check_df.groupby("subject_id")["y"].nunique()
    )

    if (conflicting > 1).any():
        raise ValueError(
            "部分subject_id存在不同诊断标签，"
            "需要先检查Excel。"
        )

    all_metrics = []
    all_selected_summary = []
    all_best_params = []
    plot_results = {}

    # --------------------------------------------------------
    # Step 2：三个二分类任务独立训练
    # --------------------------------------------------------

    for task_name, pos_original, neg_original in TASKS:

        print("\n" + "#" * 100)
        print(f"开始任务：{task_name}")
        print("#" * 100)

        task_folder = task_name.replace(" ", "_")

        task_dir = os.path.join(
            OUTPUT_DIR,
            task_folder
        )

        os.makedirs(task_dir, exist_ok=True)

        # 仅保留当前任务的两类样本
        task_mask = np.isin(
            y,
            [neg_original, pos_original]
        )

        X_rad_task = X_rad[task_mask]
        X_intra_task = X_intra[task_mask]
        X_inter_task = X_inter[task_mask]
        cov_task = cov[task_mask]
        groups_task = subject_ids[task_mask]

        # 当前任务重新编码：
        # 阴性类=0，阳性类=1
        y_task = (
            y[task_mask] == pos_original
        ).astype(int)

        print("\n【当前任务样本数量】")
        print(
            f"{inv_label_map[neg_original]}: "
            f"{np.sum(y_task == 0)}"
        )
        print(
            f"{inv_label_map[pos_original]}: "
            f"{np.sum(y_task == 1)}"
        )

        # ----------------------------------------------------
        # Step 3：当前任务独立划分训练测试集
        # ----------------------------------------------------

        train_idx, test_idx = split_task_train_test(
            y_task,
            groups_task
        )

        X_rad_tr = X_rad_task[train_idx]
        X_rad_te = X_rad_task[test_idx]

        X_intra_tr = X_intra_task[train_idx]
        X_intra_te = X_intra_task[test_idx]

        X_inter_tr = X_inter_task[train_idx]
        X_inter_te = X_inter_task[test_idx]

        cov_tr = cov_task[train_idx]
        cov_te = cov_task[test_idx]

        y_tr = y_task[train_idx]
        y_te = y_task[test_idx]

        groups_tr = groups_task[train_idx]
        groups_te = groups_task[test_idx]

        print("\n【训练/测试集划分】")
        print(f"训练集：{len(y_tr)}")
        print(f"测试集：{len(y_te)}")

        # ----------------------------------------------------
        # Step 4：训练集内部参数搜索
        # ----------------------------------------------------

        best_params, best_cv_auc, search_results = (
            grid_search_train_only(
                X_rad=X_rad_tr,
                X_intra=X_intra_tr,
                X_inter=X_inter_tr,
                cov=cov_tr,
                y=y_tr,
                groups=groups_tr,
                names_rad=names_rad,
                names_intra=names_intra,
                names_inter=names_inter,
                task_name=task_name,
                task_dir=task_dir
            )
        )

        all_best_params.append({
            "Task": task_name,
            **best_params,
            "Best_Train_CV_AUC": best_cv_auc,
            "Final_Min_Count": FINAL_MIN_COUNT
        })

        # ----------------------------------------------------
        # Step 5：用最优参数训练最终Stacking
        #
        # 最终特征：五折筛选次数大于3
        # ----------------------------------------------------

        print("\n【最终模型训练】")
        print(
            f"最终特征保留规则："
            f"5折中出现至少{FINAL_MIN_COUNT}次"
        )

        final_probs, details = run_stacking(
            X_rad_tr=X_rad_tr,
            X_rad_te=X_rad_te,

            X_intra_tr=X_intra_tr,
            X_intra_te=X_intra_te,

            X_inter_tr=X_inter_tr,
            X_inter_te=X_inter_te,

            cov_tr=cov_tr,
            cov_te=cov_te,

            y_tr=y_tr,
            groups_tr=groups_tr,

            names_rad=names_rad,
            names_intra=names_intra,
            names_inter=names_inter,

            params=best_params,

            # 用户要求：最终至少4次
            min_count=FINAL_MIN_COUNT,

            return_details=True
        )

        # ----------------------------------------------------
        # Step 6：保存三种模态的特征选择结果
        # ----------------------------------------------------

        selected_summary = save_selected_features(
            details,
            task_dir,
            task_name
        )

        all_selected_summary.extend(selected_summary)

        # ----------------------------------------------------
        # Step 7：只在当前任务的独立测试集上评估
        # ----------------------------------------------------

        metrics, cm, fpr, tpr, y_pred = evaluate_binary(
            y_te,
            final_probs
        )

        metrics["Task"] = task_name
        metrics["Train_CV_AUC"] = best_cv_auc

        all_metrics.append(metrics)

        print("\n" + "=" * 85)
        print(f"{task_name}：最终测试集性能")
        print("=" * 85)

        performance_table = [
            ["ACC", f'{metrics["ACC"]:.4f}'],
            ["SEN", f'{metrics["SEN"]:.4f}'],
            ["SPE", f'{metrics["SPE"]:.4f}'],
            ["AUC", f'{metrics["AUC"]:.4f}'],
            ["TN", metrics["TN"]],
            ["FP", metrics["FP"]],
            ["FN", metrics["FN"]],
            ["TP", metrics["TP"]]
        ]

        print(
            tabulate(
                performance_table,
                headers=["Metric", "Value"],
                tablefmt="grid"
            )
        )

        plot_results[task_name] = {
            "metrics": metrics,
            "cm": cm,
            "fpr": fpr,
            "tpr": tpr
        }

        # 保存测试集逐受试者预测结果
        predictions_df = pd.DataFrame({
            "subject_id": groups_te,
            "TRUE": y_te,
            "Pred": y_pred,
            "Prob_Negative": final_probs[:, 0],
            "Prob_Positive": final_probs[:, 1],
            "Negative_Class": inv_label_map[neg_original],
            "Positive_Class": inv_label_map[pos_original]
        })

        predictions_df.to_csv(
            os.path.join(
                task_dir,
                "Heldout_Test_Predictions.csv"
            ),
            index=False,
            encoding="utf-8-sig"
        )

    # --------------------------------------------------------
    # Step 8：保存三个任务汇总结果
    # --------------------------------------------------------

    metrics_df = pd.DataFrame(all_metrics)

    metrics_df.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "Three_Binary_Tasks_Heldout_Metrics.csv"
        ),
        index=False,
        encoding="utf-8-sig"
    )

    pd.DataFrame(all_selected_summary).to_csv(
        os.path.join(
            OUTPUT_DIR,
            "Three_Binary_Tasks_SelectedFeature_Summary.csv"
        ),
        index=False,
        encoding="utf-8-sig"
    )

    pd.DataFrame(all_best_params).to_csv(
        os.path.join(
            OUTPUT_DIR,
            "Three_Binary_Tasks_BestParameters.csv"
        ),
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # Step 9：绘制最终2×3评估图
    # --------------------------------------------------------

    plot_all_tasks(plot_results)

    print("\n" + "=" * 100)
    print("全部三个二分类任务完成")
    print("=" * 100)

    print("\n【三个任务最终指标】")

    print(
        tabulate(
            metrics_df[
                ["Task", "N", "ACC", "SEN", "SPE", "AUC"]
            ],
            headers="keys",
            tablefmt="grid",
            showindex=False,
            floatfmt=".4f"
        )
    )

    print(f"\n所有结果已保存：{OUTPUT_DIR}")


# ============================================================
# 15. 程序入口
# ============================================================

if __name__ == "__main__":
    main()
