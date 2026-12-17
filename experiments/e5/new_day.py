# -*- coding: utf-8 -*-

import json
import traceback
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn

from packaging.version import Version
from matplotlib.ticker import MaxNLocator

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectFromModel
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    ParameterGrid,
)
from sklearn.metrics import (
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    accuracy_score,
)


# ============================================================
# 1. 配置
# ============================================================

RANDOM_STATE = 42
TEST_SIZE = 0.20
N_SPLITS = 5
DECISION_THRESHOLD = 0.5

# Elastic Net参数固定，不进行参数搜索。
C_SELECTOR = 0.5
L1_RATIO = 0.5
SELECT_THRESHOLD = 1e-8
SELECTOR_MAX_ITER = 20000

# 只搜索SVM参数，共3×3=9组。
SVM_GRID = {
    "C": [0.1, 1.0, 10.0],
    "gamma": ["scale", 0.001, 0.01],
}

# 第二层LR参数固定，不进行参数搜索。
C_META = 1.0

# 数据路径与原代码保持一致。
excel_path = r"example/data\data_nii\特征汇总.xlsx"
DATA_ROOT = Path(r"example/data\data_clean\R2SN")
centers = ["T2", "T3", "T4"]

OUTPUT_DIR = Path(r"example/project\result\e5\result_1")

label_name = "临床诊断"
target_classes = ["NC", "MCI", "AD"]
label_map = {"NC": 0, "MCI": 1, "AD": 2}
inv_label_map = {0: "NC", 1: "MCI", 2: "AD"}

MODALITY_NAMES = [
    "扣带回影像组学",
    "扣带回内部网络",
    "扣带回外部网络",
]
MODALITY_KEYS = ["rad", "intra", "inter"]

TASKS = [
    ("AD vs NC", 2, 0),
    ("MCI vs NC", 1, 0),
    ("AD vs MCI", 2, 1),
]

SHOW_FIGURE = True

plt.rcParams["font.sans-serif"] = [
    "SimHei",
    "Microsoft YaHei",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False

if Version(sklearn.__version__) < Version("1.2"):
    raise RuntimeError("请安装scikit-learn >= 1.2。")


# ============================================================
# 2. 工具函数
# ============================================================

def save_csv(df, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")


def save_json(data, path):
    Path(path).write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def clean_numeric(X):
    X = np.asarray(X, dtype=float).copy()
    X[~np.isfinite(X)] = np.nan
    return X


def encode_sex(v):
    if pd.isna(v):
        return np.nan

    s = str(v).strip().lower()

    if "男" in s or s in ["male", "m", "1", "1.0"]:
        return 1.0

    if "女" in s or s in ["female", "f", "0", "0.0"]:
        return 0.0

    return np.nan


def positive_probability(model, X):
    """提取类别1对应的概率，不假定概率列的固定位置。"""
    classes = np.asarray(model.classes_)
    column = np.flatnonzero(classes == 1)

    if len(column) != 1:
        raise RuntimeError("模型没有唯一的阳性类别1。")

    prob = np.asarray(model.predict_proba(X)[:, column[0]], dtype=float)

    if not np.isfinite(prob).all():
        raise RuntimeError("预测概率包含非有限值。")

    if np.any((prob < 0) | (prob > 1)):
        raise RuntimeError("预测概率超出0—1范围。")

    return prob


# ============================================================
# 3. 数据加载
#    沿用原代码的路径、CSV读取和特征展开规则。
# ============================================================

def extract_intra_upper_triangle(matrix):
    matrix = np.asarray(matrix, dtype=float)

    if matrix.shape != (14, 14):
        raise ValueError(
            f"内部网络原始矩阵必须14×14，当前{matrix.shape}。"
        )

    row, col = np.triu_indices(14, k=1)
    return matrix[row, col].copy()


def load_data():
    df = pd.read_excel(excel_path)

    required = ["subject_id", label_name, "年龄", "性别"]
    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(f"主Excel缺少列：{missing}")

    df = df[df[label_name].isin(target_classes)].copy()

    if df["subject_id"].isna().any():
        raise ValueError("subject_id存在缺失。")

    df["subject_id"] = df["subject_id"].astype(str).str.strip()

    if df["subject_id"].eq("").any():
        raise ValueError("subject_id存在空值。")

    duplicates = df.loc[
        df["subject_id"].duplicated(False), "subject_id"
    ].unique()

    if len(duplicates):
        raise ValueError(
            f"重复subject_id：{duplicates[:20].tolist()}。"
            "当前程序要求每位受试者一行，请先核实重复或多访视记录。"
        )

    arrays = [[], [], []]
    cov, y, rows, skipped = [], [], [], []

    names = None
    reference_columns = [None, None, None]
    reference_rows = None

    expected = [
        (14, 47),
        (14, 14),
        (14, 232),
    ]

    for _, r in df.iterrows():
        sid = r["subject_id"]
        matches = []

        for c in centers:
            base = DATA_ROOT / c / f"{c}_CG"

            paths = [
                base / sub / f"{sid}.csv"
                for sub in ["radiomics", "CG_R2SN", "other_R2SN"]
            ]

            if all(p.exists() for p in paths):
                matches.append((c, paths))

        if not matches:
            skipped.append(sid)
            continue

        if len(matches) > 1:
            raise ValueError(
                f"{sid}在多个中心均有完整文件，请核实ID是否唯一。"
            )

        c, paths = matches[0]

        tables = [
            pd.read_csv(paths[0]),
            pd.read_csv(paths[1], header=None),
            pd.read_csv(paths[2], index_col=0),
        ]

        for m, table in enumerate(tables):
            if table.shape != expected[m]:
                raise ValueError(
                    f"[形状异常] {MODALITY_NAMES[m]}，受试者{sid}\n"
                    f"文件：{paths[m]}\n"
                    f"当前{table.shape}，期望{expected[m]}"
                )

            cols = tuple(table.columns.astype(str))

            if reference_columns[m] is None:
                reference_columns[m] = cols
            elif reference_columns[m] != cols:
                raise ValueError(f"列名或顺序不一致：{paths[m]}")

            try:
                values = table.to_numpy(dtype=float)

                if m == 1:
                    vector = extract_intra_upper_triangle(values)
                else:
                    vector = values.flatten()

                arrays[m].append(vector)

            except (ValueError, TypeError) as exc:
                raise ValueError(
                    f"存在非数值特征：{paths[m]}"
                ) from exc

        current_rows = tuple(tables[2].index.astype(str))

        if reference_rows is None:
            reference_rows = current_rows
        elif current_rows != reference_rows:
            raise ValueError(f"外部网络行顺序不一致：{paths[2]}")

        age = pd.to_numeric(r["年龄"], errors="coerce")
        sex = encode_sex(r["性别"])

        cov.append([age, sex])
        y.append(label_map[r[label_name]])

        rows.append({
            "subject_id": sid,
            "center": c,
            "diagnosis": r[label_name],
            "age": age,
            "sex": sex,
        })

        if names is None:
            rad_names, intra_names, inter_names = [], [], []

            # 保留原代码的行位置命名规则。
            # 行序假定为R1_L、R1_R、……、R7_L、R7_R。
            # 程序不读取图谱验证其真实解剖名称。
            for i in range(14):
                hemi = "L" if i % 2 == 0 else "R"
                sub = i // 2 + 1

                rad_names.extend(
                    f"Rad_R{sub}_{hemi}_{col}"
                    for col in tables[0].columns
                )

                for j in range(i + 1, 14):
                    target_hemi = "L" if j % 2 == 0 else "R"
                    target_sub = j // 2 + 1

                    intra_names.append(
                        f"Intra_R{sub}{hemi}-"
                        f"R{target_sub}{target_hemi}"
                    )

                inter_names.extend(
                    f"Inter_R{sub}{hemi}_{col}"
                    for col in tables[2].columns
                )

            names = [
                np.asarray(v, dtype=str)
                for v in [rad_names, intra_names, inter_names]
            ]

    if not rows:
        raise ValueError("没有找到三个来源文件都完整的受试者。")

    print(
        f"成功加载{len(rows)}人；"
        f"文件不完整跳过{len(skipped)}人。",
        flush=True,
    )

    if skipped:
        print("前20个跳过ID：", skipped[:20])

    return (
        *[clean_numeric(v) for v in arrays],
        clean_numeric(cov),
        np.asarray(y, dtype=int),
        pd.DataFrame(rows),
        *names,
    )


# ============================================================
# 4. 固定参数Elastic Net筛选
# ============================================================

def make_elasticnet(seed):
    params = {
        "C": C_SELECTOR,
        "l1_ratio": L1_RATIO,
        "solver": "saga",
        "class_weight": "balanced",
        "max_iter": SELECTOR_MAX_ITER,
        "tol": 1e-4,
        "random_state": seed,
    }

    # 兼容不同scikit-learn版本的正则化参数接口。
    if Version(sklearn.__version__) < Version("1.8"):
        params["penalty"] = "elasticnet"

    return LogisticRegression(**params)


def fit_fixed_preprocessor(Xtrain, ytrain, feature_names,
                           task, key, folder, seed):
    """
    仅在完整80%训练集上拟合一次。

    imputer：学习每列中位数。
    scaler：学习每列均值和标准差。
    select：拟合Elastic Net逻辑回归，
            保留绝对系数>=SELECT_THRESHOLD的列。

    后续五个SVM共用这份已经拟合好的预处理和特征名单。
    """
    preprocessing = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="median",
                keep_empty_features=True,
            ),
        ),
        ("scaler", StandardScaler()),
        (
            "select",
            SelectFromModel(
                estimator=make_elasticnet(seed),
                threshold=SELECT_THRESHOLD,
            ),
        ),
    ])

    preprocessing.fit(Xtrain, ytrain)

    selector = preprocessing.named_steps["select"]
    support = selector.get_support()
    coef = selector.estimator_.coef_[0]
    n_iter = int(np.max(selector.estimator_.n_iter_))

    feature_table = pd.DataFrame({
        "task": task,
        "modality": key,
        "feature_index": np.arange(len(feature_names)),
        "feature": feature_names,
        "EN_coefficient": coef,
        "abs_EN_coefficient": np.abs(coef),
        "selected": support,
    })

    save_csv(
        feature_table,
        folder / f"{key}_all_feature_coefficients.csv",
    )
    save_csv(
        feature_table.loc[support].copy(),
        folder / f"{key}_selected_features.csv",
    )

    row = {
        "task": task,
        "modality": key,
        "fit_samples": len(ytrain),
        "original_features": len(support),
        "selected_features": int(support.sum()),
        "selected_fraction": float(support.mean()),
        "C_selector": C_SELECTOR,
        "l1_ratio": L1_RATIO,
        "selection_threshold": SELECT_THRESHOLD,
        "selector_iterations": n_iter,
        "selector_converged": n_iter < SELECTOR_MAX_ITER,
        "selection_scope": "full_80_percent_training_before_SVM_CV",
    }

    print(
        f"  {key}固定筛选："
        f"{len(support)} → {int(support.sum())}个特征；"
        f"Elastic Net迭代{n_iter}次。",
        flush=True,
    )

    if n_iter >= SELECTOR_MAX_ITER:
        warnings.warn(
            f"{task}/{key} Elastic Net达到迭代上限，"
            "请检查收敛状态。"
        )

    if not support.any():
        warnings.warn(
            f"{task}/{key}没有入选特征。"
            "该来源的各折模型将输出对应训练折的阳性比例。"
        )

    return preprocessing, row


# ============================================================
# 5. SVM五折参数搜索及概率保存
# ============================================================

def fit_one_svm(X, y, params, seed):
    if X.shape[1] == 0:
        # 零特征时使用当前训练折的类别比例。
        model = DummyClassifier(strategy="prior")
    else:
        model = SVC(
            C=params["C"],
            gamma=params["gamma"],
            kernel="rbf",
            probability=True,
            class_weight="balanced",
            random_state=seed,
            cache_size=256,
        )

    model.fit(X, y)
    return model


def search_svm_and_predict(
    Xtrain,
    ytrain,
    Xtest,
    preprocessing,
    folds,
    train_ids,
    test_ids,
    task,
    key,
    folder,
    seed,
):
    """
    固定预处理与特征名单后，搜索9组SVM参数。

    每组参数：
      1. 五次四折训练、一折验证；
      2. 保存所有训练受试者的验证概率；
      3. 按五折平均AUC选择最佳参数。

    选择完成后：
      1. 直接复用最佳参数组的验证概率；
      2. 复用该组已经拟合的五个模型；
      3. 五个模型预测测试集，逐人平均。

    不新增完整训练集SVM，不重新运行一轮OOF。
    """
    selected_train = preprocessing.transform(Xtrain)

    candidates = list(ParameterGrid(SVM_GRID))
    n_train = len(ytrain)

    all_probabilities = np.full(
        (n_train, len(candidates)),
        np.nan,
        dtype=float,
    )

    fold_assignment = np.zeros(n_train, dtype=int)
    coverage = np.zeros(n_train, dtype=int)

    for fold, (fit_idx, valid_idx) in enumerate(folds, start=1):
        if np.intersect1d(fit_idx, valid_idx).size:
            raise RuntimeError("SVM训练折与验证折重叠。")

        fold_assignment[valid_idx] = fold
        coverage[valid_idx] += 1

    if not np.all(coverage == 1):
        raise RuntimeError("每名训练受试者必须恰好被验证一次。")

    best_score = -np.inf
    best_index = None
    best_params = None
    best_models = None

    search_rows = []
    fold_rows = []

    print(
        f"\n  [{key}] SVM搜索："
        f"{len(candidates)}组参数 × {N_SPLITS}折。",
        flush=True,
    )

    for candidate_index, params in enumerate(candidates):
        current_models = []
        current_scores = []

        for fold, (fit_idx, valid_idx) in enumerate(folds, start=1):
            model = fit_one_svm(
                selected_train[fit_idx],
                ytrain[fit_idx],
                params=params,
                seed=seed + fold,
            )

            valid_prob = positive_probability(
                model,
                selected_train[valid_idx],
            )

            all_probabilities[
                valid_idx, candidate_index
            ] = valid_prob

            auc = float(
                roc_auc_score(ytrain[valid_idx], valid_prob)
            )

            current_scores.append(auc)
            current_models.append(model)

            fold_rows.append({
                "task": task,
                "modality": key,
                "candidate": candidate_index + 1,
                "fold": fold,
                "C": params["C"],
                "gamma": params["gamma"],
                "fit_samples": len(fit_idx),
                "validation_samples": len(valid_idx),
                "selected_features": selected_train.shape[1],
                "validation_AUC": auc,
            })

        mean_auc = float(np.mean(current_scores))

        search_rows.append({
            "task": task,
            "modality": key,
            "candidate": candidate_index + 1,
            "C": params["C"],
            "gamma": params["gamma"],
            "mean_validation_AUC": mean_auc,
            "std_validation_AUC": float(np.std(current_scores)),
        })

        print(
            f"    参数{candidate_index + 1:02d}/"
            f"{len(candidates)}："
            f"C={params['C']}，gamma={params['gamma']}，"
            f"五折平均AUC={mean_auc:.4f}",
            flush=True,
        )

        # 分数并列时保留网格中先出现的一组。
        if mean_auc > best_score:
            best_score = mean_auc
            best_index = candidate_index
            best_params = dict(params)
            best_models = current_models

    if best_models is None:
        raise RuntimeError("没有获得有效的SVM模型。")

    if not np.isfinite(all_probabilities).all():
        raise RuntimeError("验证概率没有完整填充。")

    search_table = pd.DataFrame(search_rows)
    search_table["is_selected"] = (
        search_table["candidate"] == best_index + 1
    )

    save_csv(
        search_table.sort_values(
            "mean_validation_AUC",
            ascending=False,
            kind="stable",
        ),
        folder / f"{key}_SVM_search.csv",
    )
    save_csv(
        pd.DataFrame(fold_rows),
        folder / f"{key}_SVM_fold_scores.csv",
    )

    probability_table = pd.DataFrame({
        "subject_id": np.asarray(train_ids, dtype=str),
        "y_true": ytrain,
        "validation_fold": fold_assignment,
    })

    for j in range(len(candidates)):
        probability_table[
            f"candidate_{j + 1:02d}_probability"
        ] = all_probabilities[:, j]

    train_probability = all_probabilities[:, best_index].copy()

    probability_table[
        "selected_candidate_probability"
    ] = train_probability

    save_csv(
        probability_table,
        folder / f"{key}_all_candidate_validation_probabilities.csv",
    )

    # 将同一份固定预处理与每个已拟合折模型组合起来。
    # 此处只组装Pipeline，不调用fit，不重新筛选或训练。
    fold_pipelines = [
        Pipeline(
            preprocessing.steps + [("svm", model)]
        )
        for model in best_models
    ]

    test_fold_probabilities = np.column_stack([
        positive_probability(pipe, Xtest)
        for pipe in fold_pipelines
    ])

    test_probability = test_fold_probabilities.mean(axis=1)

    test_table = pd.DataFrame({
        "subject_id": np.asarray(test_ids, dtype=str),
    })

    for fold in range(N_SPLITS):
        test_table[
            f"fold_{fold + 1}_probability"
        ] = test_fold_probabilities[:, fold]

    test_table["mean_probability"] = test_probability

    save_csv(
        test_table,
        folder / f"{key}_test_five_fold_probabilities.csv",
    )

    model_folder = folder / "models"

    for fold, pipe in enumerate(fold_pipelines, start=1):
        joblib.dump(
            pipe,
            model_folder / f"{key}_fold_{fold}_pipeline.joblib",
        )

    row = {
        "task": task,
        "modality": key,
        "candidate": best_index + 1,
        "C_svm": best_params["C"],
        "gamma_svm": best_params["gamma"],
        "mean_validation_AUC": best_score,
        "selected_features": selected_train.shape[1],
        "probability_source": (
            "validation_predictions_of_selected_parameter_candidate"
        ),
        "test_prediction": "mean_of_five_fitted_fold_pipelines",
    }

    print(
        f"  [{key}] 最佳参数：{best_params}；"
        f"测试集使用五个折模型的平均概率。",
        flush=True,
    )

    return (
        train_probability,
        test_probability,
        fold_pipelines,
        row,
    )


# ============================================================
# 6. 第二层LR
# ============================================================

def make_meta_pipeline(seed):
    """
    输入列顺序：
      0：影像组学概率
      1：内部网络概率
      2：外部网络概率
      3：年龄
      4：性别

    三列概率不变换。
    年龄和性别进行中位数填补、标准化。
    """
    preprocess = ColumnTransformer([
        ("probabilities", "passthrough", [0, 1, 2]),
        (
            "covariates",
            Pipeline([
                (
                    "imputer",
                    SimpleImputer(
                        strategy="median",
                        keep_empty_features=True,
                    ),
                ),
                ("scaler", StandardScaler()),
            ]),
            [3, 4],
        ),
    ], remainder="drop")

    params = {
        "C": C_META,
        "solver": "lbfgs",
        "class_weight": "balanced",
        "max_iter": 3000,
        "random_state": seed,
    }

    if Version(sklearn.__version__) >= Version("1.8"):
        params["l1_ratio"] = 0.0
    else:
        params["penalty"] = "l2"

    return Pipeline([
        ("preprocess", preprocess),
        ("lr", LogisticRegression(**params)),
    ])


# ============================================================
# 7. 指标
# ============================================================

def calculate_metrics(y_true, probability):
    prediction = (
        probability >= DECISION_THRESHOLD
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
# 8. 单个二分类任务
# ============================================================

def run_task(
    task,
    pos,
    neg,
    X_all,
    cov_all,
    y_all,
    metadata,
    feature_names,
    global_train_idx,
    global_test_idx,
):
    folder = OUTPUT_DIR / task.replace(" ", "_")
    model_folder = folder / "models"
    model_folder.mkdir(parents=True, exist_ok=True)

    # 筛出当前二分类任务，继承全局训练/测试归属。
    task_idx = np.flatnonzero(
        np.isin(y_all, [pos, neg])
    )

    X = [a[task_idx] for a in X_all]
    cov = cov_all[task_idx]
    y = (y_all[task_idx] == pos).astype(int)

    info = metadata.iloc[task_idx].reset_index(drop=True).copy()

    tr = np.flatnonzero(
        np.isin(task_idx, global_train_idx)
    )
    te = np.flatnonzero(
        np.isin(task_idx, global_test_idx)
    )

    if len(tr) == 0 or len(te) == 0:
        raise ValueError(f"{task}训练集或测试集为空。")

    train_ids = info.iloc[tr]["subject_id"].to_numpy()
    test_ids = info.iloc[te]["subject_id"].to_numpy()

    if set(train_ids) & set(test_ids):
        raise RuntimeError(f"{task}训练与测试受试者重叠。")

    ytrain = y[tr]
    ytest = y[te]

    if np.bincount(ytrain, minlength=2).min() < N_SPLITS:
        raise ValueError(
            f"{task}训练集中每个类别至少需要{N_SPLITS}人。"
        )

    if len(np.unique(ytest)) != 2:
        raise ValueError(f"{task}测试集必须同时包含两个类别。")

    folds = list(
        StratifiedKFold(
            n_splits=N_SPLITS,
            shuffle=True,
            random_state=RANDOM_STATE,
        ).split(np.zeros((len(tr), 1)), ytrain)
    )

    fold_assignment = np.zeros(len(tr), dtype=int)

    for fold, (_, valid_idx) in enumerate(folds, start=1):
        fold_assignment[valid_idx] = fold

    split_table = info.copy()
    split_table["binary_label"] = y
    split_table["subset"] = "test"
    split_table["validation_fold"] = 0
    split_table.loc[tr, "subset"] = "train"
    split_table.loc[tr, "validation_fold"] = fold_assignment

    save_csv(split_table, folder / "patient_split.csv")

    print("\n" + "=" * 65)
    print(
        f"{task}：训练{len(tr)}人，测试{len(te)}人。",
        flush=True,
    )
    print(
        f"训练阴性{int((ytrain == 0).sum())}人，"
        f"阳性{int((ytrain == 1).sum())}人；"
        f"测试阴性{int((ytest == 0).sum())}人，"
        f"阳性{int((ytest == 1).sum())}人。",
        flush=True,
    )

    # 阶段1：在完整80%训练集上分别拟合预处理与EN筛选。
    print("\n[阶段1] 固定三个来源的预处理与特征名单。")

    preprocessors = {}
    selection_rows = []

    for m, key in enumerate(MODALITY_KEYS):
        prep, row = fit_fixed_preprocessor(
            Xtrain=X[m][tr],
            ytrain=ytrain,
            feature_names=feature_names[m],
            task=task,
            key=key,
            folder=folder,
            seed=RANDOM_STATE + 100 + m,
        )

        preprocessors[key] = prep
        selection_rows.append(row)

        joblib.dump(
            prep,
            model_folder / f"{key}_fixed_preprocessor.joblib",
        )

    save_csv(
        pd.DataFrame(selection_rows),
        folder / "feature_selection_summary.csv",
    )

    # 阶段2：SVM五折搜索；保留最佳组验证概率及五个模型。
    print("\n[阶段2] SVM五折搜索、训练概率拼接、测试概率平均。")

    train_prob = np.empty((len(tr), 3), dtype=float)
    test_prob = np.empty((len(te), 3), dtype=float)

    fold_models = {}
    best_rows = []

    for m, key in enumerate(MODALITY_KEYS):
        ptrain, ptest, models, row = search_svm_and_predict(
            Xtrain=X[m][tr],
            ytrain=ytrain,
            Xtest=X[m][te],
            preprocessing=preprocessors[key],
            folds=folds,
            train_ids=train_ids,
            test_ids=test_ids,
            task=task,
            key=key,
            folder=folder,
            seed=RANDOM_STATE + m * 1000,
        )

        train_prob[:, m] = ptrain
        test_prob[:, m] = ptest
        fold_models[key] = models
        best_rows.append(row)

    save_csv(
        pd.DataFrame(best_rows),
        folder / "SVM_best_parameters.csv",
    )

    # 阶段3：固定参数LR，输入三列概率和年龄、性别。
    print("\n[阶段3] 三列训练概率＋年龄、性别，拟合第二层LR。")

    Ztrain = np.column_stack([train_prob, cov[tr]])
    Ztest = np.column_stack([test_prob, cov[te]])

    meta = make_meta_pipeline(RANDOM_STATE)
    meta.fit(Ztrain, ytrain)

    joblib.dump(meta, model_folder / "meta_LR.joblib")

    final_probability = positive_probability(meta, Ztest)
    final_prediction = (
        final_probability >= DECISION_THRESHOLD
    ).astype(int)

    metrics = calculate_metrics(ytest, final_probability)

    # 保存受试者级训练概率。
    train_table = info.iloc[tr].reset_index(drop=True).copy()
    train_table["y_true"] = ytrain
    train_table["validation_fold"] = fold_assignment

    # 保存受试者级测试预测。
    test_table = info.iloc[te].reset_index(drop=True).copy()
    test_table["y_true"] = ytest

    for m, key in enumerate(MODALITY_KEYS):
        train_table[
            f"{key}_validation_probability"
        ] = train_prob[:, m]

        test_table[
            f"{key}_five_fold_mean_probability"
        ] = test_prob[:, m]

    test_table["stacking_probability"] = final_probability
    test_table["stacking_score_log_odds"] = (
        meta.decision_function(Ztest)
    )
    test_table["y_pred"] = final_prediction

    save_csv(
        train_table,
        folder / "train_validation_probabilities.csv",
    )
    save_csv(
        test_table,
        folder / "test_predictions.csv",
    )

    save_csv(
        pd.DataFrame([{
            "task": task,
            "n_train": len(tr),
            "n_test": len(te),
            **metrics,
        }]),
        folder / "test_metrics.csv",
    )

    meta_names = [
        "rad_probability",
        "intra_probability",
        "inter_probability",
        "age_standardized",
        "sex_standardized",
    ]

    save_csv(
        pd.DataFrame({
            "meta_feature": meta_names,
            "coefficient": meta.named_steps["lr"].coef_[0],
        }),
        folder / "LR_coefficients.csv",
    )

    save_json({
        "C_meta": C_META,
        "penalty": "l2",
        "class_weight": "balanced",
        "intercept": float(meta.named_steps["lr"].intercept_[0]),
        "threshold": DECISION_THRESHOLD,
    }, folder / "LR_parameters.json")

    # 保存完整推理包。
    # 新受试者必须按相同来源和原始列顺序输入。
    # 每个来源通过五个Pipeline预测后取平均，再进入LR。
    joblib.dump({
        "task": task,
        "fold_pipelines": fold_models,
        "meta_pipeline": meta,
        "modality_keys": MODALITY_KEYS,
        "feature_names": {
            key: list(map(str, feature_names[m]))
            for m, key in enumerate(MODALITY_KEYS)
        },
        "covariate_names": ["age", "sex"],
        "positive_label": pos,
        "negative_label": neg,
        "positive_name": inv_label_map[pos],
        "negative_name": inv_label_map[neg],
        "decision_threshold": DECISION_THRESHOLD,
        "test_prediction": "five_fold_probability_mean",
        "sklearn_version": sklearn.__version__,
    }, model_folder / "stacking_bundle.joblib")

    save_json({
        "feature_selection": (
            "fixed_once_on_full_80_percent_training"
        ),
        "EN_parameter_search": False,
        "SVM_parameter_search": "nine_candidates_five_folds",
        "training_probabilities": (
            "validation_predictions_from_selected_candidate"
        ),
        "strict_full_pipeline_OOF": False,
        "limitations": [
            "Preprocessing and supervised selection use all training subjects.",
            "SVM validation labels also participate in parameter selection.",
            "Internal CV scores are not unbiased full-pipeline estimates.",
        ],
        "test_prediction": (
            "average_predictions_of_five_selected_fold_pipelines"
        ),
        "full_training_SVM_refit": False,
        "meta_parameter_search": False,
        "independent_evaluation": "held_out_20_percent_test_set",
    }, folder / "method_notes.json")

    print("\n[阶段4] 独立测试结果")
    print(
        f"AUC={metrics['AUC']:.4f}  "
        f"ACC={metrics['ACC']:.4f}  "
        f"SEN={metrics['SEN']:.4f}  "
        f"SPE={metrics['SPE']:.4f}"
    )
    print(
        f"TN={metrics['TN']}  FP={metrics['FP']}  "
        f"FN={metrics['FN']}  TP={metrics['TP']}"
    )

    return {
        "task": task,
        "positive_name": inv_label_map[pos],
        "negative_name": inv_label_map[neg],
        "y_test": ytest,
        "probability": final_probability,
        "metrics": metrics,
        "n_train": len(tr),
        "n_test": len(te),
    }


# ============================================================
# 9. 绘图：保留原代码的2行×3列形式
# ============================================================

def plot_results(results):
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))

    for col, r in enumerate(results):
        # 上排：ROC。
        ax = axes[0, col]

        fpr, tpr, _ = roc_curve(
            r["y_test"],
            r["probability"],
        )

        ax.plot(
            fpr,
            tpr,
            color="#e74c3c",
            linewidth=2.5,
            label=f"AUC = {r['metrics']['AUC']:.3f}",
        )
        ax.plot(
            [0, 1],
            [0, 1],
            "--",
            color="gray",
            linewidth=1,
        )

        ax.set(
            xlim=(0, 1),
            ylim=(0, 1.02),
            xlabel="False Positive Rate",
            ylabel="True Positive Rate",
            title=r["task"],
        )
        ax.legend(loc="lower right")
        ax.grid(alpha=0.15)

        # 下排：混淆矩阵。
        cm = confusion_matrix(
            r["y_test"],
            r["probability"] >= DECISION_THRESHOLD,
            labels=[0, 1],
        )

        ax = axes[1, col]
        im = ax.imshow(cm, cmap="Blues", vmin=0)

        colorbar = fig.colorbar(
            im,
            ax=ax,
            fraction=0.046,
            pad=0.04,
        )
        colorbar.set_label(
            "Number of patients",
            fontsize=12,
        )
        colorbar.ax.tick_params(labelsize=11)
        colorbar.locator = MaxNLocator(nbins=5, integer=True)
        colorbar.update_ticks()

        labels = [
            r["negative_name"],
            r["positive_name"],
        ]

        ax.set_xticks([0, 1], labels=labels)
        ax.set_yticks([0, 1], labels=labels)
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("True label")

        for i in range(2):
            for j in range(2):
                ax.text(
                    j,
                    i,
                    str(cm[i, j]),
                    ha="center",
                    va="center",
                    fontsize=18,
                    color=(
                        "white"
                        if cm[i, j] > cm.max() / 2
                        else "black"
                    ),
                )

        met = r["metrics"]

        ax.set_title(
            f"ACC={met['ACC']:.3f}  "
            f"SEN={met['SEN']:.3f}  "
            f"SPE={met['SPE']:.3f}"
        )

    fig.suptitle(
        "Cingulate Cortex Stacking\n"
        "Independent 20% Test Set",
        fontsize=17,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])

    fig.savefig(
        OUTPUT_DIR / "test_evaluation.png",
        dpi=300,
        bbox_inches="tight",
    )
    fig.savefig(
        OUTPUT_DIR / "test_evaluation.pdf",
        bbox_inches="tight",
    )

    if SHOW_FIGURE:
        plt.show()

    plt.close(fig)


# ============================================================
# 10. 主程序
# ============================================================

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("输出目录：", OUTPUT_DIR)
    print(
        "方法：完整训练集固定EN特征 → SVM五折搜索 → "
        "最佳组验证概率训练LR → 测试概率五折平均。"
    )
    print(
        "说明：训练概率不是全流程严格OOF；"
        "独立测试集不参与筛选、拟合或参数选择。\n"
    )

    rad, intra, inter, cov, y, info, nr, ni, ne = load_data()

    X = [rad, intra, inter]
    feature_names = [nr, ni, ne]

    for data, names, modality in zip(
        X, feature_names, MODALITY_NAMES
    ):
        if data.shape != (len(y), len(names)):
            raise ValueError(f"{modality}数据与特征名称没有对齐。")

        if len(set(names)) != len(names):
            raise ValueError(f"{modality}特征名称存在重复。")

        print(f"{modality}：{data.shape}")

    save_csv(info, OUTPUT_DIR / "loaded_patients.csv")

    # 全部受试者统一划分一次。
    global_train_idx, global_test_idx = train_test_split(
        np.arange(len(y)),
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    combined_idx = np.r_[
        global_train_idx,
        global_test_idx,
    ]

    if not np.array_equal(
        np.sort(combined_idx),
        np.arange(len(y)),
    ):
        raise RuntimeError("全局训练/测试划分重复或遗漏受试者。")

    global_split = info.copy()
    global_split["label"] = y
    global_split["subset"] = "test"
    global_split.loc[global_train_idx, "subset"] = "train"

    save_csv(
        global_split,
        OUTPUT_DIR / "global_patient_split.csv",
    )

    print("\n全局训练/测试人数：")
    print(
        pd.crosstab(
            global_split["diagnosis"],
            global_split["subset"],
        ).to_string()
    )

    save_json({
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "split_strategy": (
            "one_global_diagnosis_stratified_split_then_filter_tasks"
        ),
        "centers": centers,
        "input_features": {
            "rad": 658,
            "intra": 91,
            "inter": 3248,
        },
        "selector": "ElasticNet LogisticRegression",
        "selector_parameter_search": False,
        "C_selector": C_SELECTOR,
        "l1_ratio": L1_RATIO,
        "selection_threshold": SELECT_THRESHOLD,
        "selection_scope": "full_training_before_SVM_CV",
        "SVM_grid": SVM_GRID,
        "SVM_splits": N_SPLITS,
        "test_prediction": "mean_of_five_fold_models",
        "meta_model": "L2 LogisticRegression",
        "C_meta": C_META,
        "meta_parameter_search": False,
        "covariates": ["age", "sex"],
        "decision_threshold": DECISION_THRESHOLD,
        "strict_full_pipeline_OOF": False,
        "sklearn_version": sklearn.__version__,
    }, OUTPUT_DIR / "config.json")

    results = []

    for task, pos, neg in TASKS:
        result = run_task(
            task=task,
            pos=pos,
            neg=neg,
            X_all=X,
            cov_all=cov,
            y_all=y,
            metadata=info,
            feature_names=feature_names,
            global_train_idx=global_train_idx,
            global_test_idx=global_test_idx,
        )
        results.append(result)

    summary = pd.DataFrame([
        {
            "task": r["task"],
            "n_train": r["n_train"],
            "n_test": r["n_test"],
            **r["metrics"],
        }
        for r in results
    ])

    save_csv(
        summary,
        OUTPUT_DIR / "all_tasks_test_metrics.csv",
    )

    print("\n三个任务的独立测试结果：")
    print(summary.to_string(index=False))

    plot_results(results)

    print("\n运行完成。")
    print("结果目录：", OUTPUT_DIR)
    print("评价图：test_evaluation.png、test_evaluation.pdf")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        error_path = OUTPUT_DIR / "run_error.log"
        error_path.write_text(
            traceback.format_exc(),
            encoding="utf-8",
        )
        print(f"\n完整错误已保存：{error_path}", flush=True)
        raise