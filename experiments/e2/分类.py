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