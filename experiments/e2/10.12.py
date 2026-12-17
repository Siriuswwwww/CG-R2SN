import os
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn

from packaging.version import Version

from sklearn.model_selection import (
    StratifiedKFold,
    StratifiedGroupKFold,
    ParameterGrid,
)
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import (
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    accuracy_score,
)


# ============================================================
# 0. 环境和绘图设置
# ============================================================

if Version(sklearn.__version__) < Version("1.2"):
    raise RuntimeError(
        "本代码要求 scikit-learn >= 1.2，请先升级 scikit-learn。"
    )

plt.rcParams["font.sans-serif"] = ["SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

RANDOM_STATE = 42

# 外层：最终性能评估
OUTER_SPLITS = 5

# 内层：参数搜索
SEARCH_SPLITS = 5

# 每次拟合 Stacking：生成基模型 OOF 预测
STACK_SPLITS = 5

# 是否在元模型中加入年龄、性别
USE_COVARIATES = True

# 二分类决策阈值固定为0.5，不使用测试集优化阈值
DECISION_THRESHOLD = 0.5

# 输出文件夹，可以自行修改
OUTPUT_DIR = Path(r"example/project\result\第7次")

# L1系数绝对值大于该阈值，视为入选
L1_COEF_THRESHOLD = 1e-8

MODALITY_NAMES = [
    "扣带回影像组学",
    "扣带回内部网络",
    "扣带回外部网络",
]

# 三个模态共享超参数数值，但各自独立拟合
BASE_PARAM_GRID = {
    "C_selector": [0.05, 0.1, 0.5, 1.0],
    "C_svm": [0.1, 1.0, 10.0],
    "gamma_svm": ["scale", 0.01],
}

META_C_GRID = [0.01, 0.1, 0.5, 1.0]

# task_name, 原始阳性标签, 原始阴性标签
TASKS = [
    ("AD vs NC", 2, 0),
    ("MCI vs NC", 1, 0),
    ("AD vs MCI", 2, 1),
]


# ============================================================
# 1. 核心全局配置
# ============================================================

target_classes = ["NC", "MCI", "AD"]
label_map = {"NC": 0, "MCI": 1, "AD": 2}
inv_label_map = {0: "NC", 1: "MCI", 2: "AD"}

label_name = "临床诊断"
excel_path = r"example/data\data_nii\特征汇总.xlsx"

centers = ["T2", "T3", "T4"]


# ============================================================
# 2. 你的加载函数：保留原有逻辑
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
                # 影像组学：保持原来的读取方式
                df_rad = pd.read_csv(p_rad)

                # 内部网络：没有表头，保留第一行数据
                df_in = pd.read_csv(p_in, header=None)

                # 外部网络：有表头，第一列为脑区行索引
                df_out = pd.read_csv(p_out, index_col=0)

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
                    for i in range(df_rad.shape[0]):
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
# 3. 加载前检查，并建立实际成功加载的患者信息
#
# 不修改load_data。
# 按照与load_data相同的文件匹配顺序，记录真正加载的患者。
# 避免直接把原始df行号当作X的患者行号。
# ============================================================

def inspect_input_files():
    df = pd.read_excel(excel_path)

    required = [
        "subject_id", label_name, "年龄", "性别"
    ]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"主Excel缺少列：{missing}")

    df = df[df[label_name].isin(target_classes)].copy()

    if df["subject_id"].isna().any():
        raise ValueError("主Excel中的subject_id存在缺失，请先处理。")

    df["subject_id"] = df["subject_id"].astype(str)

    expected_shapes = [
        (14, 47),
        (14, 14),
        (14, 232),
    ]

    reference_columns = [None, None, None]
    records = []
    skipped = []

    for excel_index, r in df.iterrows():
        matches = []

        for c in centers:
            base = rf"example/data\data_clean\R2SN\{c}\{c}_CG"
            paths = [
                os.path.join(base, "radiomics", f"{r.subject_id}.csv"),
                os.path.join(base, "CG_R2SN", f"{r.subject_id}.csv"),
                os.path.join(base, "other_R2SN", f"{r.subject_id}.csv"),
            ]

            if all(os.path.exists(p) for p in paths):
                matches.append((c, paths))

        if not matches:
            skipped.append(str(r.subject_id))
            continue

        # 原加载函数遇到第一个匹配中心就break。
        # 如果同一ID在多个中心均有文件，直接指出歧义。
        if len(matches) > 1:
            matched_centers = [item[0] for item in matches]
            raise ValueError(
                f"subject_id={r.subject_id} 在多个中心存在完整文件："
                f"{matched_centers}。原加载函数只取第一个匹配中心，"
                "请先确认subject_id是否在所有中心唯一。"
            )

        center, paths = matches[0]

        for m, path in enumerate(paths):
            if m == 0:
                # 影像组学：保持原读取方式
                table = pd.read_csv(path)

            elif m == 1:
                # 内部网络：无表头
                table = pd.read_csv(path, header=None)

            else:
                # 外部网络：第一列是脑区行索引
                table = pd.read_csv(path, index_col=0)

            # 以下继续保留原来的形状检查
            if table.shape != expected_shapes[m]:
                raise ValueError(
                    f"\n[形状异常] {MODALITY_NAMES[m]}\n"
                    f"subject_id={r.subject_id}, center={center}\n"
                    f"文件：{path}\n"
                    f"当前形状：{table.shape}\n"
                    f"期望形状：{expected_shapes[m]}\n"
                    "请检查是否包含额外索引列，以及脑区列是否一致。"
                )

            # 以下继续保留原来的列名、列顺序检查
            columns = tuple(table.columns.astype(str))

            if reference_columns[m] is None:
                reference_columns[m] = columns
            elif columns != reference_columns[m]:
                raise ValueError(
                    f"[列名/列顺序异常] {MODALITY_NAMES[m]}\n"
                    f"文件：{path}\n"
                    "与第一位患者的列名或顺序不一致。"
                )

            # 检查连接值是否可以转换为数字
            try:
                table.to_numpy(dtype=float)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"文件包含无法转成数字的内容：{path}"
                ) from exc

        records.append({
            "excel_index": excel_index,
            "subject_id": str(r.subject_id),
            "center": center,
            "diagnosis": r[label_name],
            "original_label": label_map[r[label_name]],
        })

    if not records:
        raise ValueError("没有找到三种模态均完整的患者。")

    metadata = pd.DataFrame(records)

    # 同一个subject_id不能有互相冲突的诊断
    diagnosis_counts = (
        metadata.groupby("subject_id")["original_label"].nunique()
    )
    conflicts = diagnosis_counts[diagnosis_counts > 1]
    if len(conflicts):
        raise ValueError(
            "以下subject_id存在互相冲突的诊断："
            f"{conflicts.index.tolist()}"
        )

    print(f"Excel中符合诊断条件的记录：{len(df)}")
    print(f"三模态完整、将实际加载的记录：{len(metadata)}")
    print(f"由于文件不完整而跳过的记录：{len(skipped)}")

    if skipped:
        print("前20个跳过的subject_id：", skipped[:20])

    if metadata["subject_id"].duplicated().any():
        print(
            "检测到重复subject_id：所有显式交叉验证均按subject_id分组。"
        )

    return metadata


# ============================================================
# 4. 通用工具
# ============================================================

def clean_numeric_array(X):
    X = np.asarray(X, dtype=float).copy()
    X[~np.isfinite(X)] = np.nan
    return X


def subset_modalities(X_list, indices):
    return [X[indices] for X in X_list]


def save_csv(df, path):
    df.to_csv(path, index=False, encoding="utf-8-sig")


def make_splits(y, groups, n_splits, seed, context):
    """
    有重复患者：StratifiedGroupKFold
    无重复患者：StratifiedKFold

    返回固定的索引列表，确保所有模态和候选参数使用相同划分。
    """
    y = np.asarray(y, dtype=int)
    groups = np.asarray(groups)

    if len(np.unique(y)) != 2:
        raise ValueError(f"{context}：数据不包含两个类别。")

    for cls in [0, 1]:
        count = len(np.unique(groups[y == cls]))
        if count < n_splits:
            raise ValueError(
                f"{context}：类别{cls}只有{count}个独立患者，"
                f"不足以做{n_splits}折。请减少折数。"
            )

    dummy_X = np.zeros((len(y), 1))

    if len(np.unique(groups)) < len(groups):
        splitter = StratifiedGroupKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=seed,
        )
        splits = list(splitter.split(dummy_X, y, groups))
    else:
        splitter = StratifiedKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=seed,
        )
        splits = list(splitter.split(dummy_X, y))

    for fold, (tr, va) in enumerate(splits, start=1):
        if len(np.unique(y[tr])) != 2 or len(np.unique(y[va])) != 2:
            raise ValueError(
                f"{context}第{fold}折出现单类别训练集或验证集，"
                "请减少折数或检查患者分组。"
            )

        if set(groups[tr]) & set(groups[va]):
            raise RuntimeError(f"{context}：患者组发生交叉。")

    return splits


def make_lr(C, l1, seed):
    """
    兼容新旧sklearn：
    >=1.8使用l1_ratio，旧版使用penalty。
    """
    kwargs = {
        "C": float(C),
        "solver": "saga" if l1 else "lbfgs",
        "class_weight": "balanced",
        "max_iter": 10000 if l1 else 3000,
        "random_state": seed,
    }

    if Version(sklearn.__version__) >= Version("1.8"):
        kwargs["l1_ratio"] = 1.0 if l1 else 0.0
    else:
        kwargs["penalty"] = "l1" if l1 else "l2"

    return LogisticRegression(**kwargs)


def positive_probability(model, X):
    indices = np.flatnonzero(np.asarray(model.classes_) == 1)
    if len(indices) != 1:
        raise RuntimeError("模型中没有唯一的阳性类别1。")
    return model.predict_proba(X)[:, indices[0]]


# ============================================================
# 5. 单模态模型：
#    填补 → 标准化 → L1筛选 → RBF-SVM
#
# 全部拟合操作只发生在传入的训练数据中。
# 若L1未选中任何特征，输出该训练子集的阳性比例，
# 不人为引入其他特征筛选方法。
# ============================================================

class L1SVMModel:
    def __init__(self, params, seed=42):
        self.params = dict(params)
        self.seed = seed

    def fit(self, X, y):
        X = clean_numeric_array(X)
        y = np.asarray(y, dtype=int)

        self.n_original_features_ = X.shape[1]
        self.prior_ = float(np.mean(y))
        self.support_ = np.zeros(X.shape[1], dtype=bool)
        self.l1_coefficients_ = np.zeros(X.shape[1], dtype=float)
        self.svm_ = None

        # 保留全缺失列的位置，确保特征名能准确映射
        self.imputer_ = SimpleImputer(
            strategy="median",
            keep_empty_features=True,
        )
        X_imp = self.imputer_.fit_transform(X)

        self.scaler_ = StandardScaler()
        X_scaled = self.scaler_.fit_transform(X_imp)

        # 仅排除训练子集中没有变化的列
        varying = np.var(X_scaled, axis=0) > 1e-12
        self.varying_mask_ = varying

        if not np.any(varying):
            return self

        self.selector_ = make_lr(
            C=self.params["C_selector"],
            l1=True,
            seed=self.seed,
        )
        self.selector_.fit(X_scaled[:, varying], y)

        coef = self.selector_.coef_[0]
        self.l1_coefficients_[varying] = coef

        varying_indices = np.flatnonzero(varying)
        chosen = np.abs(coef) > L1_COEF_THRESHOLD
        self.support_[varying_indices[chosen]] = True

        if not np.any(self.support_):
            return self

        self.svm_ = SVC(
            kernel="rbf",
            C=float(self.params["C_svm"]),
            gamma=self.params["gamma_svm"],
            probability=True,
            class_weight="balanced",
            random_state=self.seed,
            cache_size=512,
        )

        self.svm_.fit(X_scaled[:, self.support_], y)
        return self

    def predict_positive(self, X):
        X = clean_numeric_array(X)

        if X.shape[1] != self.n_original_features_:
            raise ValueError("预测数据的原始特征数与训练数据不一致。")

        if self.svm_ is None:
            return np.full(X.shape[0], self.prior_, dtype=float)

        X_imp = self.imputer_.transform(X)
        X_scaled = self.scaler_.transform(X_imp)

        return positive_probability(
            self.svm_,
            X_scaled[:, self.support_],
        )


# ============================================================
# 6. 构建一套Stacking的第一层
#
# 输入：
#   X_train_list：三个模态的训练数据
#   X_eval_list ：三个模态的未见数据
#
# 输出：
#   oof：训练患者的三列折外概率
#   eval_prob：三个完整训练集基模型对未见数据的概率
# ============================================================

def build_base_predictions(
    X_train_list,
    y_train,
    groups_train,
    X_eval_list,
    params,
    seed,
    context,
):
    n_train = len(y_train)
    n_eval = len(X_eval_list[0])

    oof = np.full((n_train, 3), np.nan, dtype=float)
    eval_prob = np.full((n_eval, 3), np.nan, dtype=float)

    splits = make_splits(
        y=y_train,
        groups=groups_train,
        n_splits=STACK_SPLITS,
        seed=seed,
        context=f"{context}/Stacking-OOF",
    )

    feature_counts = [
        np.zeros(X.shape[1], dtype=int)
        for X in X_train_list
    ]

    fold_records = []
    selection_records = []
    final_models = []
    coverage = np.zeros(n_train, dtype=int)

    for _, va in splits:
        coverage[va] += 1

    if not np.all(coverage == 1):
        raise RuntimeError("OOF划分错误：每位患者必须被验证且仅验证一次。")

    # 每个模态完整执行自己的五折。
    # 三个模态使用同一份患者划分。
    for m, modality in enumerate(MODALITY_NAMES):
        X_train = X_train_list[m]

        for fold, (tr, va) in enumerate(splits, start=1):
            model = L1SVMModel(
                params=params,
                seed=seed + 100 * m + fold,
            )
            model.fit(X_train[tr], y_train[tr])

            oof[va, m] = model.predict_positive(X_train[va])
            feature_counts[m] += model.support_.astype(int)

            fold_records.append({
                "模态": modality,
                "OOF折": fold,
                "训练样本数": len(tr),
                "验证样本数": len(va),
                "原始特征数": X_train.shape[1],
                "L1入选数": int(model.support_.sum()),
                "是否使用先验概率": model.svm_ is None,
            })

            # 记录每折实际入选的特征索引
            for feature_index in np.flatnonzero(model.support_):
                selection_records.append({
                    "modality_index": m,
                    "OOF折": fold,
                    "feature_index": int(feature_index),
                })

        # 最终基模型：只在完整训练数据上重新拟合
        final_model = L1SVMModel(
            params=params,
            seed=seed + 1000 + m,
        )
        final_model.fit(X_train, y_train)

        eval_prob[:, m] = final_model.predict_positive(X_eval_list[m])
        final_models.append(final_model)

    if not np.isfinite(oof).all():
        raise RuntimeError("OOF概率中存在未填充值或非有限数值。")

    if not np.isfinite(eval_prob).all():
        raise RuntimeError("未见数据预测概率存在非有限数值。")

    return {
        "oof": oof,
        "eval_prob": eval_prob,
        "feature_counts": feature_counts,
        "fold_records": fold_records,
        "selection_records": selection_records,
        "final_models": final_models,
    }


# ============================================================
# 7. 元模型输入
#
# 三个概率直接使用。
# 年龄、性别只用元模型训练部分拟合填补和标准化。
# ============================================================

def make_meta_inputs(base_train, base_eval, cov_train, cov_eval):
    if not USE_COVARIATES:
        return base_train.copy(), base_eval.copy()

    imputer = SimpleImputer(
        strategy="median",
        keep_empty_features=True,
    )
    scaler = StandardScaler()

    cov_train_imp = imputer.fit_transform(
        clean_numeric_array(cov_train)
    )
    cov_eval_imp = imputer.transform(
        clean_numeric_array(cov_eval)
    )

    cov_train_scaled = scaler.fit_transform(cov_train_imp)
    cov_eval_scaled = scaler.transform(cov_eval_imp)

    Z_train = np.column_stack([
        base_train,
        cov_train_scaled,
    ])
    Z_eval = np.column_stack([
        base_eval,
        cov_eval_scaled,
    ])

    return Z_train, Z_eval


# ============================================================
# 8. 参数搜索
#
# 每个搜索折：
#   搜索训练部分 → 完整拟合一套Stacking
#   搜索验证部分 → 评价整套Stacking的AUC
#
# 不是在预先生成的全训练集OOF矩阵上直接做LR交叉验证。
# ============================================================

def search_parameters(
    X_list,
    cov,
    y,
    groups,
    seed,
    task_name,
    outer_fold,
    task_dir,
):
    search_splits = make_splits(
        y=y,
        groups=groups,
        n_splits=SEARCH_SPLITS,
        seed=seed,
        context=f"{task_name}/外层{outer_fold}/参数搜索",
    )

    base_candidates = list(ParameterGrid(BASE_PARAM_GRID))
    n_combinations = len(base_candidates) * len(META_C_GRID)

    print(
        f"\n参数搜索：{len(base_candidates)}组基模型参数 × "
        f"{len(META_C_GRID)}组C_meta = {n_combinations}组组合",
        flush=True,
    )

    results = []
    best_score = -np.inf
    best_params = None

    for candidate_index, base_params in enumerate(
        base_candidates, start=1
    ):
        start_time = time.time()

        scores_by_meta = {
            float(C): [] for C in META_C_GRID
        }

        print(
            f"\n[外层{outer_fold}] "
            f"基模型参数 {candidate_index}/{len(base_candidates)}："
            f"{base_params}",
            flush=True,
        )

        for search_fold, (tr, va) in enumerate(
            search_splits, start=1
        ):
            # 相同搜索折对所有候选参数使用相同的随机种子
            fit_seed = seed + 100 * search_fold

            base_result = build_base_predictions(
                X_train_list=subset_modalities(X_list, tr),
                y_train=y[tr],
                groups_train=groups[tr],
                X_eval_list=subset_modalities(X_list, va),
                params=base_params,
                seed=fit_seed,
                context=(
                    f"{task_name}/外层{outer_fold}/"
                    f"搜索折{search_fold}"
                ),
            )

            Z_train, Z_val = make_meta_inputs(
                base_train=base_result["oof"],
                base_eval=base_result["eval_prob"],
                cov_train=cov[tr],
                cov_eval=cov[va],
            )

            # 只改变元模型C，不重新训练相同的基模型
            for C_meta in META_C_GRID:
                meta = make_lr(
                    C=C_meta,
                    l1=False,
                    seed=fit_seed,
                )
                meta.fit(Z_train, y[tr])

                probability = positive_probability(meta, Z_val)
                score = roc_auc_score(y[va], probability)

                scores_by_meta[float(C_meta)].append(float(score))

            print(
                f"  参数搜索折 {search_fold}/{SEARCH_SPLITS} 完成",
                flush=True,
            )

        for C_meta in META_C_GRID:
            fold_scores = scores_by_meta[float(C_meta)]

            mean_score = float(np.mean(fold_scores))
            std_score = float(np.std(fold_scores, ddof=1))

            params = {
                **base_params,
                "C_meta": float(C_meta),
            }

            row = {
                **params,
                "mean_inner_auc": mean_score,
                "std_inner_auc": std_score,
            }

            for k, score in enumerate(fold_scores, start=1):
                row[f"search_fold_{k}_auc"] = score

            results.append(row)

            print(
                f"  C_meta={C_meta:<5} "
                f"内层AUC={mean_score:.4f} ± {std_score:.4f}",
                flush=True,
            )

            if mean_score > best_score:
                best_score = mean_score
                best_params = params.copy()

        # 每完成一组基模型参数，就保存已完成的搜索结果
        result_df = pd.DataFrame(results).sort_values(
            "mean_inner_auc",
            ascending=False,
        )
        save_csv(
            result_df,
            task_dir / f"outer_{outer_fold}_parameter_search.csv",
        )

        print(
            f"  本组耗时：{(time.time() - start_time) / 60:.1f}分钟；"
            f"当前最佳内层AUC：{best_score:.4f}",
            flush=True,
        )

    return best_params, best_score


# ============================================================
# 9. 指标
# ============================================================

def calculate_metrics(y_true, probability):
    prediction = (
        np.asarray(probability) >= DECISION_THRESHOLD
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        prediction,
        labels=[0, 1],
    ).ravel()

    return {
        "ACC": float(accuracy_score(y_true, prediction)),
        "SEN": float(tp / (tp + fn)),
        "SPE": float(tn / (tn + fp)),
        "AUC": float(roc_auc_score(y_true, probability)),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }


# ============================================================
# 10. 完成一个二分类任务
# ============================================================

def run_task(
    task_name,
    positive_label,
    negative_label,
    X_all,
    cov_all,
    y_all,
    metadata,
    feature_names,
    task_seed,
):
    print("\n" + "=" * 90)
    print(
        f"{task_name}："
        f"{inv_label_map[positive_label]}=1，"
        f"{inv_label_map[negative_label]}=0"
    )
    print("=" * 90)

    task_dir = OUTPUT_DIR / task_name.replace(" ", "_")
    task_dir.mkdir(parents=True, exist_ok=True)

    mask = np.isin(y_all, [negative_label, positive_label])
    indices = np.flatnonzero(mask)

    X_list = subset_modalities(X_all, indices)
    cov = cov_all[indices]
    y = (y_all[indices] == positive_label).astype(int)

    task_meta = metadata.iloc[indices].reset_index(drop=True)
    groups = task_meta["subject_id"].to_numpy()

    print(
        f"样本数：{len(y)}；阴性：{np.sum(y == 0)}；"
        f"阳性：{np.sum(y == 1)}"
    )

    outer_splits = make_splits(
        y=y,
        groups=groups,
        n_splits=OUTER_SPLITS,
        seed=task_seed,
        context=f"{task_name}/外层评估",
    )

    pooled_prob = np.full(len(y), np.nan, dtype=float)
    pooled_fold = np.zeros(len(y), dtype=int)

    fold_metrics = []
    best_parameter_rows = []
    all_feature_rows = []
    all_selection_rows = []
    all_count_rows = []

    for outer_fold, (tr, te) in enumerate(
        outer_splits, start=1
    ):
        outer_start = time.time()

        print("\n" + "-" * 90)
        print(
            f"{task_name} | 外层 {outer_fold}/{OUTER_SPLITS} | "
            f"训练={len(tr)}，测试={len(te)}",
            flush=True,
        )
        print("-" * 90)

        X_train = subset_modalities(X_list, tr)
        X_test = subset_modalities(X_list, te)

        fold_seed = task_seed + 10000 * outer_fold

        # 只把外层训练数据交给参数搜索
        best_params, best_inner_auc = search_parameters(
            X_list=X_train,
            cov=cov[tr],
            y=y[tr],
            groups=groups[tr],
            seed=fold_seed,
            task_name=task_name,
            outer_fold=outer_fold,
            task_dir=task_dir,
        )

        print("\n本外层折最佳参数：")
        print(json.dumps(best_params, ensure_ascii=False, indent=2))
        print(f"最佳内层平均AUC：{best_inner_auc:.4f}")

        best_parameter_rows.append({
            "task": task_name,
            "outer_fold": outer_fold,
            **best_params,
            "best_inner_auc": best_inner_auc,
        })

        save_csv(
            pd.DataFrame(best_parameter_rows),
            task_dir / "best_parameters.csv",
        )

        # 选定参数后，在完整外层训练集上重新拟合Stacking
        base_result = build_base_predictions(
            X_train_list=X_train,
            y_train=y[tr],
            groups_train=groups[tr],
            X_eval_list=X_test,
            params=best_params,
            seed=fold_seed + 5000,
            context=f"{task_name}/外层{outer_fold}/最佳模型重训",
        )

        Z_train, Z_test = make_meta_inputs(
            base_train=base_result["oof"],
            base_eval=base_result["eval_prob"],
            cov_train=cov[tr],
            cov_eval=cov[te],
        )

        meta = make_lr(
            C=best_params["C_meta"],
            l1=False,
            seed=fold_seed,
        )
        meta.fit(Z_train, y[tr])

        test_probability = positive_probability(meta, Z_test)

        pooled_prob[te] = test_probability
        pooled_fold[te] = outer_fold

        metrics = calculate_metrics(y[te], test_probability)

        fold_metrics.append({
            "task": task_name,
            "outer_fold": outer_fold,
            **metrics,
        })

        print("\n外层测试集指标：")
        print(
            pd.DataFrame([metrics]).to_string(
                index=False,
                float_format=lambda x: f"{x:.4f}",
            )
        )

        # ----------------------------------------------------
        # 保存本外层折的预测
        # ----------------------------------------------------
        prediction_df = task_meta.iloc[te].copy()
        prediction_df["outer_fold"] = outer_fold
        prediction_df["y_true"] = y[te]
        prediction_df["probability"] = test_probability
        prediction_df["y_pred"] = (
            test_probability >= DECISION_THRESHOLD
        ).astype(int)

        for m, key in enumerate(["rad", "intra", "inter"]):
            prediction_df[f"{key}_probability"] = (
                base_result["eval_prob"][:, m]
            )

        save_csv(
            prediction_df,
            task_dir / f"outer_{outer_fold}_test_predictions.csv",
        )

        # 保存训练集OOF概率，方便检查元模型输入
        oof_df = task_meta.iloc[tr].copy()
        oof_df["y_true"] = y[tr]
        oof_df["rad_oof"] = base_result["oof"][:, 0]
        oof_df["intra_oof"] = base_result["oof"][:, 1]
        oof_df["inter_oof"] = base_result["oof"][:, 2]

        save_csv(
            oof_df,
            task_dir / f"outer_{outer_fold}_train_oof.csv",
        )

        # ----------------------------------------------------
        # 记录五折OOF筛选数量
        # ----------------------------------------------------
        count_df = pd.DataFrame(base_result["fold_records"])
        count_df.insert(0, "外层折", outer_fold)
        count_df.insert(0, "任务", task_name)

        print("\n最佳参数下，OOF各折的L1筛选数量：")
        print(count_df.to_string(index=False))

        all_count_rows.extend(count_df.to_dict("records"))

        # 各OOF折的具体入选特征
        for row in base_result["selection_records"]:
            m = row["modality_index"]
            j = row["feature_index"]

            all_selection_rows.append({
                "task": task_name,
                "outer_fold": outer_fold,
                "modality": MODALITY_NAMES[m],
                "oof_fold": row["OOF折"],
                "feature": feature_names[m][j],
            })

        # ----------------------------------------------------
        # 记录每个原始特征：
        # 1. OOF五折入选次数
        # 2. 完整外层训练集重训时是否入选
        #
        # L1系数仅作筛选记录，不称为最终Stacking重要性。
        # ----------------------------------------------------
        for m, modality in enumerate(MODALITY_NAMES):
            final_model = base_result["final_models"][m]
            counts = base_result["feature_counts"][m]

            print(
                f"{modality}：完整外层训练集重训时，"
                f"L1入选 {int(final_model.support_.sum())}/"
                f"{len(final_model.support_)} 个特征"
            )

            for j, name in enumerate(feature_names[m]):
                all_feature_rows.append({
                    "task": task_name,
                    "outer_fold": outer_fold,
                    "modality": modality,
                    "feature": name,
                    "oof_selected_count": int(counts[j]),
                    "oof_selected_fraction": float(
                        counts[j] / STACK_SPLITS
                    ),
                    "selected_in_outer_refit": int(
                        final_model.support_[j]
                    ),
                    "l1_coefficient_in_outer_refit": float(
                        final_model.l1_coefficients_[j]
                    ),
                })

        # 每完成一个外层折就保存当前记录
        save_csv(
            pd.DataFrame(fold_metrics),
            task_dir / "outer_fold_metrics.csv",
        )
        save_csv(
            pd.DataFrame(all_feature_rows),
            task_dir / "feature_selection_details.csv",
        )
        save_csv(
            pd.DataFrame(
                all_selection_rows,
                columns=[
                    "task", "outer_fold", "modality",
                    "oof_fold", "feature",
                ],
            ),
            task_dir / "oof_selected_feature_names.csv",
        )
        save_csv(
            pd.DataFrame(all_count_rows),
            task_dir / "oof_feature_counts.csv",
        )

        print(
            f"\n外层{outer_fold}总耗时："
            f"{(time.time() - outer_start) / 60:.1f}分钟",
            flush=True,
        )

    if not np.isfinite(pooled_prob).all():
        raise RuntimeError("外层测试概率未完整生成。")

    # --------------------------------------------------------
    # 外层五折均值、标准差
    # --------------------------------------------------------
    fold_df = pd.DataFrame(fold_metrics)
    summary_rows = []

    for metric in ["ACC", "SEN", "SPE", "AUC"]:
        summary_rows.append({
            "task": task_name,
            "metric": metric,
            "mean": float(fold_df[metric].mean()),
            "std": float(fold_df[metric].std(ddof=1)),
        })

    summary_df = pd.DataFrame(summary_rows)
    save_csv(summary_df, task_dir / "outer_cv_summary.csv")

    print("\n外层五折性能：")
    for row in summary_rows:
        print(
            f"{row['metric']}: "
            f"{row['mean']:.4f} ± {row['std']:.4f}"
        )

    # --------------------------------------------------------
    # 合并外层测试预测的指标
    # --------------------------------------------------------
    pooled_metrics = calculate_metrics(y, pooled_prob)

    print("\n合并全部外层测试预测后的指标：")
    print(
        pd.DataFrame([pooled_metrics]).to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    save_csv(
        pd.DataFrame([{"task": task_name, **pooled_metrics}]),
        task_dir / "pooled_test_metrics.csv",
    )

    pooled_df = task_meta.copy()
    pooled_df["outer_fold"] = pooled_fold
    pooled_df["y_true"] = y
    pooled_df["probability"] = pooled_prob
    pooled_df["y_pred"] = (
        pooled_prob >= DECISION_THRESHOLD
    ).astype(int)

    save_csv(
        pooled_df,
        task_dir / "pooled_test_predictions.csv",
    )

    # --------------------------------------------------------
    # 特征稳定性汇总
    # --------------------------------------------------------
    feature_df = pd.DataFrame(all_feature_rows)

    stability_df = (
        feature_df.groupby(
            ["task", "modality", "feature"],
            as_index=False,
            sort=False,
        )
        .agg(
            selected_outer_folds=(
                "selected_in_outer_refit", "sum"
            ),
            selected_oof_fits=(
                "oof_selected_count", "sum"
            ),
        )
    )

    stability_df["outer_selection_fraction"] = (
        stability_df["selected_outer_folds"] / OUTER_SPLITS
    )
    stability_df["oof_selection_fraction"] = (
        stability_df["selected_oof_fits"]
        / (OUTER_SPLITS * STACK_SPLITS)
    )

    stability_df = stability_df.sort_values(
        [
            "outer_selection_fraction",
            "oof_selection_fraction",
        ],
        ascending=False,
    )

    save_csv(
        stability_df,
        task_dir / "feature_selection_stability.csv",
    )

    for modality in MODALITY_NAMES:
        top = stability_df[
            (stability_df["modality"] == modality)
            & (
                (stability_df["selected_outer_folds"] > 0)
                | (stability_df["selected_oof_fits"] > 0)
            )
        ].head(10)

        print(f"\n{modality}：入选稳定性前10个特征")
        if top.empty:
            print("所有记录的拟合中均未选中特征。")
        else:
            print(
                top[
                    [
                        "feature",
                        "selected_outer_folds",
                        "outer_selection_fraction",
                        "oof_selection_fraction",
                    ]
                ].to_string(index=False)
            )

    return {
        "task": task_name,
        "positive_name": inv_label_map[positive_label],
        "negative_name": inv_label_map[negative_label],
        "y": y,
        "probability": pooled_prob,
        "pooled_metrics": pooled_metrics,
        "cv_summary": summary_rows,
    }


# ============================================================
# 11. 绘图：上排ROC，下排混淆矩阵
#
# 仅使用独立外层测试预测。
# ============================================================

def plot_results(results):
    fig, axes = plt.subplots(2, 3, figsize=(17, 10))

    colors = ["#3E608D", "#CB9475", "#42949E"]

    for col, result in enumerate(results):
        y = result["y"]
        probability = result["probability"]
        metrics = result["pooled_metrics"]

        ax = axes[0, col]
        fpr, tpr, _ = roc_curve(y, probability)

        ax.plot(
            fpr,
            tpr,
            color=colors[col],
            linewidth=2.5,
            label=f"Pooled AUC = {metrics['AUC']:.3f}",
        )
        ax.plot(
            [0, 1], [0, 1],
            linestyle="--",
            color="gray",
            linewidth=1,
        )
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title(result["task"])
        ax.legend(loc="lower right")
        ax.grid(alpha=0.2)

        prediction = (
            probability >= DECISION_THRESHOLD
        ).astype(int)
        cm = confusion_matrix(y, prediction, labels=[0, 1])

        ax = axes[1, col]
        ax.imshow(cm, cmap="Blues")

        names = [
            result["negative_name"],
            result["positive_name"],
        ]
        ax.set_xticks([0, 1], labels=names)
        ax.set_yticks([0, 1], labels=names)
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("True label")

        threshold = cm.max() / 2
        for i in range(2):
            for j in range(2):
                ax.text(
                    j,
                    i,
                    str(cm[i, j]),
                    ha="center",
                    va="center",
                    fontsize=18,
                    color="white" if cm[i, j] > threshold else "black",
                )

        ax.set_title(
            f"ACC={metrics['ACC']:.3f}   "
            f"SEN={metrics['SEN']:.3f}   "
            f"SPE={metrics['SPE']:.3f}"
        )

    fig.suptitle(
        "Cingulate Cortex L1-SVM Stacking\n"
        "Pooled Outer-Test Predictions",
        fontsize=17,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])

    fig.savefig(
        OUTPUT_DIR / "stacking_evaluation.png",
        dpi=300,
        bbox_inches="tight",
    )
    fig.savefig(
        OUTPUT_DIR / "stacking_evaluation.pdf",
        bbox_inches="tight",
    )

    plt.show()


# ============================================================
# 12. 主程序
# ============================================================

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("scikit-learn版本：", sklearn.__version__)
    print("输出目录：", OUTPUT_DIR)
    print("是否加入年龄、性别：", USE_COVARIATES)
    print(
        f"外层评估={OUTER_SPLITS}折；"
        f"参数搜索={SEARCH_SPLITS}折；"
        f"Stacking OOF={STACK_SPLITS}折"
    )

    # 先检查输入文件，但不修改你的加载函数
    metadata = inspect_input_files()

    (
        X_rad,
        X_intra,
        X_inter,
        cov,
        y,
        df,
        names_rad,
        names_intra,
        names_inter,
    ) = load_data()

    X_all = [
        clean_numeric_array(X_rad),
        clean_numeric_array(X_intra),
        clean_numeric_array(X_inter),
    ]
    cov = clean_numeric_array(cov)
    y = np.asarray(y, dtype=int)

    feature_names = [
        np.asarray(names_rad, dtype=str),
        np.asarray(names_intra, dtype=str),
        np.asarray(names_inter, dtype=str),
    ]

    if len(metadata) != len(y):
        raise RuntimeError(
            "检查阶段和实际加载阶段的样本数不一致，"
            "请检查文件是否在运行过程中发生变化。"
        )

    if not np.array_equal(
        metadata["original_label"].to_numpy(),
        y,
    ):
        raise RuntimeError("患者信息与实际加载标签未对齐。")

    for X, names, modality in zip(
        X_all, feature_names, MODALITY_NAMES
    ):
        if X.ndim != 2 or X.shape[0] != len(y):
            raise ValueError(f"{modality}的数据形状错误。")

        if X.shape[1] != len(names):
            raise ValueError(f"{modality}特征数与特征名称数不一致。")

        if len(np.unique(names)) != len(names):
            raise ValueError(f"{modality}存在重复特征名称。")

        print(f"{modality}输入形状：{X.shape}")

    print("协变量输入形状：", cov.shape)

    save_csv(metadata, OUTPUT_DIR / "loaded_subjects.csv")

    config = {
        "sklearn_version": sklearn.__version__,
        "random_state": RANDOM_STATE,
        "outer_splits": OUTER_SPLITS,
        "search_splits": SEARCH_SPLITS,
        "stack_splits": STACK_SPLITS,
        "use_covariates": USE_COVARIATES,
        "decision_threshold": DECISION_THRESHOLD,
        "base_param_grid": BASE_PARAM_GRID,
        "meta_C_grid": META_C_GRID,
        "centers": centers,
        "excel_path": excel_path,
    }

    with open(
        OUTPUT_DIR / "run_config.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    results = []
    total_start = time.time()

    for task_index, (
        task_name,
        positive_label,
        negative_label,
    ) in enumerate(TASKS):
        result = run_task(
            task_name=task_name,
            positive_label=positive_label,
            negative_label=negative_label,
            X_all=X_all,
            cov_all=cov,
            y_all=y,
            metadata=metadata,
            feature_names=feature_names,
            task_seed=RANDOM_STATE + 100000 * task_index,
        )
        results.append(result)

    pooled_summary = pd.DataFrame([
        {
            "task": result["task"],
            **result["pooled_metrics"],
        }
        for result in results
    ])

    cv_summary = pd.DataFrame([
        row
        for result in results
        for row in result["cv_summary"]
    ])

    save_csv(
        pooled_summary,
        OUTPUT_DIR / "all_tasks_pooled_metrics.csv",
    )
    save_csv(
        cv_summary,
        OUTPUT_DIR / "all_tasks_cv_summary.csv",
    )

    print("\n" + "=" * 90)
    print("三个任务：合并外层测试预测的结果")
    print("=" * 90)
    print(
        pooled_summary.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print(
        f"\n总耗时：{(time.time() - total_start) / 3600:.2f}小时"
    )
    print("结果已保存至：", OUTPUT_DIR)

    plot_results(results)


if __name__ == "__main__":
    main()