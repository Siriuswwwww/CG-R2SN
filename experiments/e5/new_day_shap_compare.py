# -*- coding: utf-8 -*-
"""
扣带回三来源Stacking扩展实验

包括：
1. Elastic Net、SVM、LR参数搜索。
2. 扣带回7种来源组合的消融。
3. 扣带回与海马三来源完整模型对比。
4. 官方shap.PermutationExplainer解释。
5. 完整模型score与MMSE关联。

训练策略：
在完整80%训练集上固定预处理和特征名单；
SVM五折搜索，复用最佳参数组的验证概率训练LR；
测试预测为五个折模型的概率平均。

该策略不是全流程严格OOF。
"""

import json
import hashlib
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
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import rankdata, spearmanr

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

SEED = 42
N_SPLITS = 5
TEST_SIZE = 0.20
THRESHOLD = 0.5

SEARCH_N_JOBS = 2

# Elastic Net固定参数，不搜索。
C_SELECTOR = 0.5
L1_RATIO = 0.5
SELECT_THRESHOLD = 1e-8
SELECTOR_MAX_ITER = 20000

# 只搜索SVM参数。
SVM_GRID = {
    "C": [0.1, 1.0, 10.0],
    "gamma": ["scale", 0.001, 0.01],
}

# 完整模型、消融模型和海马模型的第二层LR均固定。
C_META = 1.0

CLINICAL_FILE = Path(r"example/data\data_nii\特征汇总.xlsx")
DATA_ROOT = Path(r"example/data\data_clean\R2SN")

OUTPUT_DIR = Path(
    r"example/project\result\e5\result_3"
)

CENTERS = ["T2", "T3", "T4"]

# 海马默认目录：
# DATA_ROOT / T2 / T2_H
# DATA_ROOT / T3 / T3_H
# DATA_ROOT / T4 / T4_H
#
# 三个子目录：
# radiomics、H_R2SN、other_R2SN
#
# 如果实际目录不同，只修改这里。
# 示例：
# H_BASE_DIRS = {
#     "T2": Path(r"实际的T2_H目录"),
#     "T3": Path(r"实际的T3_H目录"),
#     "T4": Path(r"实际的T4_H目录"),
# }
HIPPO_EXTRA_ROOT = Path(
    r"example/data\data_nii\Hippocampus"
)

# 可指定某个中心的实际海马基目录。
# 该目录下应包含：
# radiomics、H_R2SN、other_R2SN。
#
# 手动指定后，该中心优先使用指定目录，不再自动搜索。
HIPPO_BASE_DIRS = {
    # "T2": Path(r"example/data\data_clean\R2SN\T2\T2_H"),
    # "T3": Path(r"example/data\data_clean\R2SN\T3\T3_H"),
    # "T4": Path(r"example/data\data_clean\R2SN\T4\T4_H"),
}

REGION_CONFIG = {
    "CG": dict(
        n_roi=14,
        roots=[DATA_ROOT],
        folder_suffixes=["CG"],
        subfolders=[
            "radiomics",
            "CG_R2SN",
            "other_R2SN",
        ],
        overrides={},
    ),
    "H": dict(
        n_roi=4,
        roots=[
            DATA_ROOT,
            HIPPO_EXTRA_ROOT,
        ],
        folder_suffixes=[
            "H",
            "Hipp",
            "Hippocampus",
        ],
        subfolders=[
            "radiomics",
            "H_R2SN",
            "other_R2SN",
        ],
        overrides=HIPPO_BASE_DIRS,
    ),
}

TASKS = [
    ("AD vs NC", 2, 0),
    ("MCI vs NC", 1, 0),
    ("AD vs MCI", 2, 1),
]

LABELS = {
    0: "NC",
    1: "MCI",
    2: "AD",
}

KEYS = ["rad", "intra", "inter"]

PALETTE = [
    "#440154",
    "#414487",
    "#2A788E",
    "#22A884",
    "#7AD151",
    "#FDE725",
]

# 两张指定图片的颜色。
FEATURE_BAR_COLOR = "#2A788E"
REGION_BAR_COLOR = "#440154"

RUN_ABLATION = True
RUN_HIPPO = True
RUN_SHAP = True
RUN_MMSE = True

# 数据、参数和版本一致时复用已保存模型。
RESUME_MODELS = True

# 默认保存图片，不弹窗阻断后续分析。
SHOW_FIGURES = False

BOOTSTRAPS = 5000

MMSE_PERMUTATIONS = 9999
MMSE_BOOTSTRAPS = 1000

# 全部入选影像特征都会计算，只有绘图限制为前10项。
SHAP_TOP_N = 10

# 置换采样预算。
# 特征多时计算较慢；这是近似估计，不是精确穷举。
SHAP_PERMUTATIONS = 30

# 前3位测试受试者额外计算双倍预算，检查采样稳定性。
SHAP_STABILITY_CASES = 3

SHAP_BATCH = 128
SHAP_RESUME = True

# 超过此值时提示小幅数值误差，但不一定中止。
SHAP_ADDITIVITY_WARN = 1e-5

# 允许的绝对误差。
SHAP_ADDITIVITY_ATOL = 1e-4

# 随模型评分大小调整的相对误差。
SHAP_ADDITIVITY_RTOL = 1e-6

plt.rcParams["font.sans-serif"] = [
    "SimHei",
    "Microsoft YaHei",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False

CMAP = LinearSegmentedColormap.from_list(
    "paper",
    PALETTE,
)


# ============================================================
# 2. 工具函数
# ============================================================

def csv(df, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(
        path,
        index=False,
        encoding="utf-8-sig",
    )


def jsave(obj, path):
    Path(path).write_text(
        json.dumps(
            obj,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def cv(seed):
    return StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=seed,
    )


def numeric(x):
    x = np.asarray(x, dtype=float).copy()
    x[~np.isfinite(x)] = np.nan
    return x


def sex_code(v):
    s = str(v).strip().lower()

    if "男" in s or s in ["male", "m", "1", "1.0"]:
        return 1.0

    if "女" in s or s in ["female", "f", "0", "0.0"]:
        return 0.0

    return np.nan


def probability(model, x):
    col = np.flatnonzero(
        np.asarray(model.classes_) == 1
    )

    if len(col) != 1:
        raise ValueError("模型缺少唯一的类别1。")

    p = np.asarray(
        model.predict_proba(x)[:, col[0]],
        dtype=float,
    )

    if not np.isfinite(p).all():
        raise ValueError("预测概率非有限。")

    return p


def fingerprint(*objects):
    return joblib.hash((
        "e5_extended_v1",
        sklearn.__version__,
        objects,
    ))


# ============================================================
# 3. 临床表与特征加载
# ============================================================

def clinical_load():
    d = pd.read_excel(CLINICAL_FILE)

    required = [
        "subject_id",
        "临床诊断",
        "年龄",
        "性别",
    ]

    if RUN_MMSE:
        required += ["MMSE"]

    missing = [
        c for c in required if c not in d.columns
    ]

    if missing:
        raise ValueError(
            f"临床表缺列：{missing}"
        )

    d = d[
        d["临床诊断"].isin(LABELS.values())
    ].copy()

    if d["subject_id"].isna().any():
        raise ValueError("subject_id缺失。")

    d["subject_id"] = (
        d["subject_id"].astype(str).str.strip()
    )

    if (
        d["subject_id"].eq("").any()
        or d["subject_id"].duplicated().any()
    ):
        raise ValueError(
            "subject_id为空或重复；"
            "当前程序按每位受试者一行处理。"
        )

    d["diagnosis"] = d["临床诊断"]

    d["label"] = d["diagnosis"].map({
        v: k for k, v in LABELS.items()
    })

    d["age"] = pd.to_numeric(
        d["年龄"],
        errors="coerce",
    )

    d["sex"] = d["性别"].map(sex_code)

    if "MMSE" in d.columns:
        d["MMSE"] = pd.to_numeric(
            d["MMSE"],
            errors="coerce",
        )
        d.loc[
            ~d["MMSE"].between(0, 30),
            "MMSE",
        ] = np.nan

    return d

def find_region_files(sid, region):
    """
    返回：
        [(center, [radiomics路径, 内部网络路径, 外部网络路径])]

    只有三份文件全部存在，才认为该位置有效。
    多个不同位置均存在完整文件时明确报错，
    避免误读重复数据。
    """
    cfg = REGION_CONFIG[region]
    matches = []

    for center in CENTERS:
        override = cfg["overrides"].get(center)

        if override is not None:
            # 手动指定目录时，只检查指定目录。
            bases = [Path(override)]

        elif region == "CG":
            # 保持原扣带回读取位置不变。
            bases = [
                DATA_ROOT / center / f"{center}_CG"
            ]

        else:
            bases = []

            for root in cfg["roots"]:
                root = Path(root)

                for suffix in cfg["folder_suffixes"]:
                    bases.extend([
                        # 例如：
                        # R2SN/T2/T2_H
                        root / center / f"{center}_{suffix}",

                        # 例如：
                        # R2SN/T2/H
                        root / center / suffix,

                        # 例如：
                        # Hippocampus/T2_H
                        root / f"{center}_{suffix}",
                    ])

                # 例如：
                # Hippocampus/T2/radiomics/subject.csv
                bases.append(root / center)

        # 去除重复候选路径。
        unique_bases = {}

        for base in bases:
            key = str(base.resolve()).casefold()
            unique_bases[key] = base

        complete = []

        for base in unique_bases.values():
            paths = [
                base / sub / f"{sid}.csv"
                for sub in cfg["subfolders"]
            ]

            if all(path.is_file() for path in paths):
                complete.append((base, paths))

        if len(complete) > 1:
            locations = "\n".join(
                str(base)
                for base, _ in complete
            )

            raise ValueError(
                f"{region}/{center}/{sid}"
                "在多个目录找到完整三来源文件：\n"
                f"{locations}\n"
                "请在HIPPO_BASE_DIRS中指定要使用的海马目录。"
            )

        if complete:
            _, paths = complete[0]
            matches.append((center, paths))

    return matches

def load_region(clinical, region):
    """
    CG读取规则与原代码一致：
      radiomics：默认表头。
      CG_R2SN：无表头。
      other_R2SN：第一列为行索引。

    H沿用相应表头规则，检查4个ROI。
    H的影像组学列数和外部网络列数由实际文件读取，
    不猜测为扣带回的47列或232列。
    """
    nroi = REGION_CONFIG[region]["n_roi"]

    arrays = [[], [], []]
    records = []
    skipped = []

    columns_ref = None
    rows_ref = None
    names = None

    for _, row in clinical.iterrows():
        sid = row["subject_id"]
        matches = find_region_files(
            sid,
            region,
        )

        if not matches:
            skipped.append({
                "subject_id": sid,
                "reason": "three_source_files_incomplete",
            })
            continue

        if len(matches) != 1:
            raise ValueError(
                f"{region}/{sid}"
                "在多个中心具有完整文件。"
            )

        center, paths = matches[0]

        tables = [
            pd.read_csv(paths[0]),
            pd.read_csv(
                paths[1],
                header=None,
            ),
            pd.read_csv(
                paths[2],
                index_col=0,
            ),
        ]

        if region == "CG":
            expected = [
                (14, 47),
                (14, 14),
                (14, 232),
            ]

            if [
                t.shape for t in tables
            ] != expected:
                raise ValueError(
                    f"{region}/{sid}形状异常："
                    f"{[t.shape for t in tables]}，"
                    f"期望{expected}"
                )

        else:
            invalid = (
                tables[0].shape[0] != 4
                or tables[1].shape != (4, 4)
                or tables[2].shape[0] != 4
                or min(
                    tables[0].shape[1],
                    tables[2].shape[1],
                ) < 1
            )

            if invalid:
                raise ValueError(
                    f"H/{sid}形状异常："
                    f"{[t.shape for t in tables]}。"
                    "请检查表头和索引读取规则。"
                )

        columns = [
            tuple(t.columns.astype(str))
            for t in tables
        ]

        rows = tuple(
            tables[2].index.astype(str)
        )

        if columns_ref is not None:
            if (
                columns != columns_ref
                or rows != rows_ref
            ):
                raise ValueError(
                    f"{region}/{sid}的列顺序"
                    "或外部网络行顺序不一致。"
                )

        columns_ref = columns
        rows_ref = rows

        vals = [
            t.to_numpy(dtype=float)
            for t in tables
        ]

        edge_i, edge_j = np.triu_indices(
            nroi,
            k=1,
        )

        vectors = [
            vals[0].ravel(),
            vals[1][edge_i, edge_j],
            vals[2].ravel(),
        ]

        if names is None:
            rois = [
                f"R{i // 2 + 1}"
                f"{'L' if i % 2 == 0 else 'R'}"
                for i in range(nroi)
            ]

            names = [
                np.array([
                    f"Rad_{roi[:-1]}_{roi[-1]}_{c}"
                    for roi in rois
                    for c in columns[0]
                ]),
                np.array([
                    f"Intra_{rois[i]}-{rois[j]}"
                    for i, j in zip(
                        edge_i,
                        edge_j,
                    )
                ]),
                np.array([
                    f"Inter_{roi}_{c}"
                    for roi in rois
                    for c in columns[2]
                ]),
            ]

        for m in range(3):
            arrays[m].append(
                vectors[m]
            )

        records.append({
            "subject_id": sid,
            "center": center,
            "diagnosis": row["diagnosis"],
            "age": row["age"],
            "sex": row["sex"],
            "label": int(row["label"]),
        })

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    csv(
        pd.DataFrame(
            skipped,
            columns=[
                "subject_id",
                "reason",
            ],
        ),
        OUTPUT_DIR / f"{region}_missing_files.csv",
    )

    if not records:
        raise ValueError(
            f"{region}未找到完整三来源数据。"
            f"检查目录及{region}_missing_files.csv。"
        )

    info = pd.DataFrame(records)

    x = [
        numeric(a)
        for a in arrays
    ]

    print(
        f"{region}加载{len(info)}人；"
        f"特征维数：{[a.shape[1] for a in x]}",
        flush=True,
    )

    return {
        "X": x,
        "info": info,
        "names": names,
        "region": region,
    }


# ============================================================
# 4. 模型定义
# ============================================================

def en_model(seed):
    kw = dict(
        C=C_SELECTOR,
        l1_ratio=L1_RATIO,
        solver="saga",
        class_weight="balanced",
        max_iter=SELECTOR_MAX_ITER,
        tol=1e-4,
        random_state=seed,
    )

    if Version(sklearn.__version__) < Version("1.8"):
        kw["penalty"] = "elasticnet"

    return LogisticRegression(**kw)

def meta_pipeline(nprob, seed):
    prep = ColumnTransformer([
        (
            "probabilities",
            "passthrough",
            list(range(nprob)),
        ),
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
                (
                    "scaler",
                    StandardScaler(),
                ),
            ]),
            [
                nprob,
                nprob + 1,
            ],
        ),
    ])

    kw = dict(
        C=C_META,
        solver="lbfgs",
        class_weight="balanced",
        max_iter=3000,
        random_state=seed,
    )

    if Version(sklearn.__version__) >= Version("1.8"):
        kw["l1_ratio"] = 0.0
    else:
        kw["penalty"] = "l2"

    return Pipeline([
        ("preprocess", prep),
        (
            "lr",
            LogisticRegression(**kw),
        ),
    ])


def mean_source(prep, models, x):
    """
    与五个Pipeline分别预测再平均等价。

    因五个模型共用同一个已固定的预处理器，
    此处只转换一次，以减少SHAP期间重复计算。
    """
    z = prep.transform(x)

    return np.column_stack([
        probability(m, z)
        for m in models
    ]).mean(axis=1)


# ============================================================
# 5. 一个来源的Elastic Net及SVM搜索
# ============================================================

def fit_source(
    x,
    y,
    xtest,
    names,
    folds,
    folder,
    key,
    seed,
):
    # 在完整80%训练集上拟合一次固定参数的筛选Pipeline。
    prep = Pipeline([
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
                estimator=en_model(seed),
                threshold=SELECT_THRESHOLD,
            ),
        ),
    ])

    prep.fit(x, y)

    selector = prep.named_steps["select"]
    support = selector.get_support()
    coef = selector.estimator_.coef_[0]
    iterations = int(
        np.max(selector.estimator_.n_iter_)
    )

    table = pd.DataFrame({
        "feature": names,
        "selected": support,
        "EN_coefficient": coef,
    })

    csv(
        table,
        folder / f"{key}_all_EN_features.csv",
    )
    csv(
        table[table["selected"]],
        folder / f"{key}_selected_features.csv",
    )

    print(
        f"  {key}: 固定Elastic Net，"
        f"C={C_SELECTOR}，l1_ratio={L1_RATIO}；"
        f"保留{int(support.sum())}/{len(support)}项。",
        flush=True,
    )

    if iterations >= SELECTOR_MAX_ITER:
        warnings.warn(
            f"{key} Elastic Net达到迭代上限。"
        )

    if not support.any():
        warnings.warn(
            f"{key}没有入选特征，"
            "各折模型将输出对应训练折的阳性比例。"
        )

    z = prep.transform(x)
    candidates = list(ParameterGrid(SVM_GRID))

    allp = np.full(
        (len(y), len(candidates)),
        np.nan,
    )

    best_auc = -np.inf
    models = None
    best_index = None

    summaries = []
    fold_rows = []

    for ci, params in enumerate(candidates):
        current = []
        scores = []

        for f, (a, b) in enumerate(folds, 1):
            if z.shape[1]:
                model = SVC(
                    **params,
                    kernel="rbf",
                    probability=True,
                    class_weight="balanced",
                    random_state=seed + f,
                    cache_size=256,
                )
            else:
                model = DummyClassifier(
                    strategy="prior"
                )

            model.fit(z[a], y[a])

            allp[b, ci] = probability(
                model,
                z[b],
            )

            auc = roc_auc_score(
                y[b],
                allp[b, ci],
            )

            scores.append(auc)
            current.append(model)

            fold_rows.append({
                "candidate": ci + 1,
                "fold": f,
                **params,
                "validation_AUC": auc,
            })

        score = float(np.mean(scores))

        summaries.append({
            "candidate": ci + 1,
            **params,
            "mean_AUC": score,
            "std_AUC": float(np.std(scores)),
        })

        print(
            f"  {key}: SVM "
            f"{ci + 1}/{len(candidates)}，"
            f"CV AUC={score:.4f}",
            flush=True,
        )

        if score > best_auc:
            best_auc = score
            models = current
            best_index = ci

    if models is None or not np.isfinite(allp).all():
        raise ValueError(
            "未获得有效模型或验证概率不完整。"
        )

    summ = pd.DataFrame(summaries)
    summ["selected"] = (
        np.arange(len(summ)) == best_index
    )

    csv(
        summ,
        folder / f"{key}_SVM_search.csv",
    )
    csv(
        pd.DataFrame(fold_rows),
        folder / f"{key}_SVM_fold_scores.csv",
    )

    # 仅使用最佳参数组已经训练好的五个模型。
    ztest = prep.transform(xtest)

    testfold = np.column_stack([
        probability(model, ztest)
        for model in models
    ])

    details = {
        "selector_parameter_search": False,
        "C_selector": C_SELECTOR,
        "l1_ratio": L1_RATIO,
        "selection_threshold": SELECT_THRESHOLD,
        "selector_iterations": iterations,
        "selected_features": int(support.sum()),
        "original_features": len(support),
        "SVM_params": candidates[best_index],
        "SVM_CV_AUC": best_auc,
    }

    jsave(
        details,
        folder / f"{key}_best_parameters.json",
    )

    return (
        prep,
        models,
        support,
        allp[:, best_index],
        testfold,
        allp,
    )


# ============================================================
# 6. 完整三来源Stacking
# ============================================================

def fit_system(
    task,
    pos,
    neg,
    data,
    splitmap,
    folder,
):
    folder = Path(folder)
    folder.mkdir(
        parents=True,
        exist_ok=True,
    )

    info = data["info"]

    idx = np.flatnonzero(
        info["label"].isin(
            [pos, neg]
        ).to_numpy()
    )

    current = (
        info.iloc[idx]
        .reset_index(drop=True)
        .copy()
    )

    subsets = current["subject_id"].map(
        splitmap
    )

    if subsets.isna().any():
        raise ValueError(
            "有受试者未对应到全局划分。"
        )

    tr = np.flatnonzero(
        subsets.eq("train")
    )
    te = np.flatnonzero(
        subsets.eq("test")
    )

    y = (
        current["label"].to_numpy() == pos
    ).astype(int)

    invalid = (
        not len(tr)
        or not len(te)
        or np.bincount(
            y[tr],
            minlength=2,
        ).min() < N_SPLITS
        or np.unique(y[te]).size != 2
    )

    if invalid:
        raise ValueError(
            f"{task}/{data['region']}："
            "训练类别人数不足5人，"
            "或测试集缺少类别。"
        )

    xt = [
        a[idx][tr]
        for a in data["X"]
    ]
    xe = [
        a[idx][te]
        for a in data["X"]
    ]

    ct = numeric(
        current.iloc[tr][
            ["age", "sex"]
        ]
    )
    ce = numeric(
        current.iloc[te][
            ["age", "sex"]
        ]
    )

    sig = fingerprint(
        "fixed_EN_fixed_LR_v2",
        task,
        data["region"],
        xt,
        xe,
        ct,
        ce,
        y,
        current,
        subsets.to_list(),
        data["names"],
        SEED,
        N_SPLITS,
        C_SELECTOR,
        L1_RATIO,
        SELECTOR_MAX_ITER,
        SELECT_THRESHOLD,
        SVM_GRID,
        C_META,
        THRESHOLD,
    )

    cache = folder / "system.joblib"

    if RESUME_MODELS and cache.is_file():
        old = joblib.load(cache)

        if old.get("fingerprint") == sig:
            print(
                f"复用模型："
                f"{task}/{data['region']}",
                flush=True,
            )
            return old

    folds = list(
        cv(SEED).split(
            np.zeros(
                (len(tr), 1)
            ),
            y[tr],
        )
    )

    assignments = np.zeros(
        len(tr),
        dtype=int,
    )

    for f, (_, b) in enumerate(folds, 1):
        assignments[b] = f

    split = current.copy()
    split["subset"] = subsets.to_numpy()
    split["binary_label"] = y
    split["validation_fold"] = 0

    split.loc[
        tr,
        "validation_fold",
    ] = assignments

    csv(
        split,
        folder / "patient_split.csv",
    )

    print(
        f"\n{task}/{data['region']}："
        f"训练{len(tr)}，测试{len(te)}",
        flush=True,
    )

    preps = []
    models = []
    supports = []
    train_p = []
    test_p = []

    for m, key in enumerate(KEYS):
        prep, mods, support, p, tf, allp = fit_source(
            xt[m],
            y[tr],
            xe[m],
            data["names"][m],
            folds,
            folder,
            key,
            SEED + 100 + m * 1000,
        )

        preps.append(prep)
        models.append(mods)
        supports.append(support)
        train_p.append(p)
        test_p.append(
            tf.mean(axis=1)
        )

        td = pd.DataFrame(
            tf,
            columns=[
                f"fold_{i + 1}_probability"
                for i in range(N_SPLITS)
            ],
        )

        td.insert(
            0,
            "subject_id",
            current.iloc[te][
                "subject_id"
            ].to_numpy(),
        )

        td["mean_probability"] = tf.mean(
            axis=1
        )

        csv(
            td,
            folder / f"{key}_test_fold_probabilities.csv",
        )

        vd = pd.DataFrame(
            allp,
            columns=[
                f"candidate_{i + 1}_probability"
                for i in range(allp.shape[1])
            ],
        )

        vd.insert(
            0,
            "subject_id",
            current.iloc[tr][
                "subject_id"
            ].to_numpy(),
        )

        vd["validation_fold"] = assignments
        vd["y_true"] = y[tr]

        csv(
            vd,
            folder / f"{key}_all_validation_probabilities.csv",
        )

    train_p = np.column_stack(train_p)
    test_p = np.column_stack(test_p)

    zs = np.column_stack([
        train_p,
        ct,
    ])
    ze = np.column_stack([
        test_p,
        ce,
    ])

    # 第二层LR直接拟合，不进行参数搜索。
    meta = meta_pipeline(3, SEED)
    meta.fit(zs, y[tr])

    score = meta.decision_function(ze)
    p = probability(meta, ze)

    traininfo = (
        current.iloc[tr]
        .reset_index(drop=True)
    )
    testinfo = (
        current.iloc[te]
        .reset_index(drop=True)
    )

    trainout = traininfo.copy()
    trainout["y_true"] = y[tr]
    trainout["validation_fold"] = assignments

    testout = testinfo.copy()
    testout["y_true"] = y[te]
    testout["stacking_probability"] = p
    testout["stacking_score_log_odds"] = score
    testout["y_pred"] = (
        p >= THRESHOLD
    ).astype(int)

    for m, key in enumerate(KEYS):
        trainout[
            f"{key}_validation_probability"
        ] = train_p[:, m]

        testout[
            f"{key}_mean_probability"
        ] = test_p[:, m]

    csv(
        trainout,
        folder / "train_validation_probabilities.csv",
    )

    csv(
        testout,
        folder / "test_predictions.csv",
    )

    csv(
        pd.DataFrame({
            "feature": [
                "rad_probability",
                "intra_probability",
                "inter_probability",
                "age_z",
                "sex_z",
            ],
            "coefficient": (
                meta.named_steps["lr"]
                .coef_[0]
            ),
        }),
        folder / "LR_coefficients.csv",
    )

    jsave(
        {
            "parameter_search": False,
            "C_meta": float(
                meta.named_steps["lr"].C
            ),
            "penalty": "l2",
            "class_weight": "balanced",
        },
        folder / "LR_best_parameters.json",
    )

    result = {
        "task": task,
        "positive": LABELS[pos],
        "negative": LABELS[neg],
        "region": data["region"],
        "preps": preps,
        "models": models,
        "supports": supports,
        "meta": meta,
        "names": data["names"],
        "Xtrain": xt,
        "Xtest": xe,
        "cov_train": ct,
        "cov_test": ce,
        "ytrain": y[tr],
        "ytest": y[te],
        "train_p": train_p,
        "test_p": test_p,
        "train_info": traininfo,
        "test_info": testinfo,
        "probability": p,
        "score": score,
        "fingerprint": sig,
        "folder": folder,
    }

    joblib.dump(
        result,
        cache,
    )

    csv(
        pd.DataFrame([
            {
                "task": task,
                **metrics(y[te], p),
            }
        ]),
        folder / "test_metrics.csv",
    )

    return result


# ============================================================
# 7. 指标与基础绘图
# ============================================================

def metrics(y, p):
    tn, fp, fn, tp = confusion_matrix(
        y,
        p >= THRESHOLD,
        labels=[0, 1],
    ).ravel()

    return {
        "AUC": float(
            roc_auc_score(y, p)
        ),
        "ACC": float(
            accuracy_score(
                y,
                p >= THRESHOLD,
            )
        ),
        "SEN": float(
            tp / (tp + fn)
        ),
        "SPE": float(
            tn / (tn + fp)
        ),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }


def figure_save(fig, path):
    fig.savefig(
        Path(path).with_suffix(".png"),
        dpi=300,
        bbox_inches="tight",
    )
    fig.savefig(
        Path(path).with_suffix(".pdf"),
        bbox_inches="tight",
    )
    plt.close(fig)


def draw_matrix(
    ax,
    y,
    p,
    negative,
    positive,
):
    cm = confusion_matrix(
        y,
        p >= THRESHOLD,
        labels=[0, 1],
    )

    im = ax.imshow(
        cm,
        cmap="Blues",
        vmin=0,
    )

    cb = ax.figure.colorbar(
        im,
        ax=ax,
        fraction=0.046,
        pad=0.04,
    )

    cb.set_label(
        "Number of patients"
    )
    cb.locator = MaxNLocator(
        nbins=5,
        integer=True,
    )
    cb.update_ticks()

    ax.set_xticks(
        [0, 1],
        labels=[
            negative,
            positive,
        ],
    )
    ax.set_yticks(
        [0, 1],
        labels=[
            negative,
            positive,
        ],
    )

    ax.set_xlabel(
        "Predicted label"
    )
    ax.set_ylabel(
        "True label"
    )

    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                fontsize=17,
                color=(
                    "white"
                    if cm[i, j] > cm.max() / 2
                    else "black"
                ),
            )


def primary_plot(results):
    fig, axes = plt.subplots(
        2,
        3,
        figsize=(16, 9),
    )

    for j, r in enumerate(results):
        m = metrics(
            r["ytest"],
            r["probability"],
        )

        fpr, tpr, _ = roc_curve(
            r["ytest"],
            r["probability"],
        )

        axes[0, j].plot(
            fpr,
            tpr,
            color="#e74c3c",
            lw=2.5,
            label=f"AUC = {m['AUC']:.3f}",
        )

        axes[0, j].plot(
            [0, 1],
            [0, 1],
            "--",
            color="gray",
            lw=1,
        )

        axes[0, j].set(
            xlim=(0, 1),
            ylim=(0, 1.02),
            xlabel="False Positive Rate",
            ylabel="True Positive Rate",
            title=r["task"],
        )

        axes[0, j].legend(
            loc="lower right"
        )
        axes[0, j].grid(
            alpha=0.15
        )

        draw_matrix(
            axes[1, j],
            r["ytest"],
            r["probability"],
            r["negative"],
            r["positive"],
        )

        axes[1, j].set_title(
            f"ACC={m['ACC']:.3f}  "
            f"SEN={m['SEN']:.3f}  "
            f"SPE={m['SPE']:.3f}"
        )

    fig.suptitle(
        "Cingulate Cortex Stacking\n"
        "Independent 20% Test Set",
        fontsize=17,
    )

    fig.tight_layout(
        rect=[0, 0, 1, 0.93]
    )

    fig.savefig(
        OUTPUT_DIR / "test_evaluation.png",
        dpi=300,
        bbox_inches="tight",
    )
    fig.savefig(
        OUTPUT_DIR / "test_evaluation.pdf",
        bbox_inches="tight",
    )

    if SHOW_FIGURES:
        plt.show()

    plt.close(fig)


# ============================================================
# 8. 配对Bootstrap和FDR
# ============================================================

def fdr(p):
    p = np.asarray(
        p,
        dtype=float,
    )

    q = np.full(
        len(p),
        np.nan,
    )

    valid = np.flatnonzero(
        np.isfinite(p)
    )

    order = valid[
        np.argsort(p[valid])
    ]

    if len(order):
        adjusted = (
            p[order]
            * len(order)
            / np.arange(
                1,
                len(order) + 1,
            )
        )

        q[order] = np.minimum(
            1,
            np.minimum.accumulate(
                adjusted[::-1]
            )[::-1],
        )

    return q


def boot_auc(y, ps, seed):
    """
    按类别分层、受试者配对重采样。
    所有模型共用同一套抽样索引。
    不包含重新训练模型的不确定性。
    """
    ps = np.asarray(
        ps,
        dtype=float,
    )

    rng = np.random.default_rng(seed)

    a = np.flatnonzero(y == 1)
    b = np.flatnonzero(y == 0)

    out = np.empty((
        BOOTSTRAPS,
        ps.shape[1],
    ))

    for start in range(
        0,
        BOOTSTRAPS,
        100,
    ):
        n = min(
            100,
            BOOTSTRAPS - start,
        )

        ids = np.column_stack([
            rng.choice(
                a,
                (n, len(a)),
                replace=True,
            ),
            rng.choice(
                b,
                (n, len(b)),
                replace=True,
            ),
        ])

        ranks = rankdata(
            ps[ids],
            axis=1,
            method="average",
        )

        out[start:start + n] = (
            ranks[:, :len(a)].sum(axis=1)
            - len(a) * (len(a) + 1) / 2
        ) / (
            len(a) * len(b)
        )

    return out


def compare_outputs(
    task,
    y,
    probs,
    info,
    folder,
    pairs,
):
    folder.mkdir(
        parents=True,
        exist_ok=True,
    )

    keys = list(probs)

    matrix = np.column_stack([
        probs[k]
        for k in keys
    ])

    table = info.copy()
    table["y_true"] = y

    for k in keys:
        table[k] = probs[k]

    csv(
        table,
        folder / "test_model_probabilities.csv",
    )

    bs = boot_auc(
        y,
        matrix,
        SEED + 7000,
    )

    rows = []

    for j, k in enumerate(keys):
        lo, hi = np.quantile(
            bs[:, j],
            [0.025, 0.975],
        )

        rows.append({
            "task": task,
            "model": k,
            "n": len(y),
            "CI_low": lo,
            "CI_high": hi,
            **metrics(y, probs[k]),
        })

    met = pd.DataFrame(rows)

    csv(
        met,
        folder / "metrics_with_AUC_CI.csv",
    )

    deltas = []

    for alt, ref in pairs:
        ia = keys.index(alt)
        ib = keys.index(ref)

        obs = (
            roc_auc_score(
                y,
                probs[alt],
            )
            - roc_auc_score(
                y,
                probs[ref],
            )
        )

        diff = (
            bs[:, ia]
            - bs[:, ib]
        )

        lo, hi = np.quantile(
            diff,
            [0.025, 0.975],
        )

        # 双侧中心化Bootstrap近似检验。
        p = (
            1
            + np.count_nonzero(
                np.abs(diff - obs)
                >= abs(obs)
            )
        ) / (
            len(diff) + 1
        )

        deltas.append({
            "task": task,
            "alternative": alt,
            "reference": ref,
            "delta_AUC": obs,
            "CI_low": lo,
            "CI_high": hi,
            "p": p,
        })

    csv(
        pd.DataFrame(deltas),
        folder / "paired_AUC_differences.csv",
    )

    colors = PALETTE + ["#777777"]

    fig, ax = plt.subplots(
        figsize=(8, 6)
    )

    for j, k in enumerate(keys):
        fp, tp, _ = roc_curve(
            y,
            probs[k],
        )

        auc = roc_auc_score(
            y,
            probs[k],
        )

        ax.plot(
            fp,
            tp,
            color=colors[
                j % len(colors)
            ],
            lw=2,
            label=f"{k}: {auc:.3f}",
        )

    ax.plot(
        [0, 1],
        [0, 1],
        "--",
        color="gray",
    )

    ax.legend(
        loc="lower right",
        fontsize=8,
    )

    ax.set(
        xlabel="False Positive Rate",
        ylabel="True Positive Rate",
        title=task,
        xlim=(0, 1),
        ylim=(0, 1.02),
    )

    fig.tight_layout()

    figure_save(
        fig,
        folder / "ROC_comparison",
    )

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    for j, row in enumerate(rows):
        color = colors[
            j % len(colors)
        ]

        ax.plot(
            [
                row["CI_low"],
                row["CI_high"],
            ],
            [j, j],
            color=color,
            lw=2,
        )

        ax.scatter(
            row["AUC"],
            j,
            color=color,
            s=45,
        )

        ax.text(
            row["CI_high"] + 0.01,
            j,
            f"{row['AUC']:.3f}",
            va="center",
        )

    ax.set_yticks(
        range(len(keys)),
        labels=keys,
    )
    ax.invert_yaxis()

    ax.set(
        xlim=(0, 1.15),
        xlabel=(
            "Test AUC "
            "(95% paired bootstrap CI)"
        ),
        title=task,
    )

    fig.tight_layout()

    figure_save(
        fig,
        folder / "AUC_comparison",
    )

    return deltas


# ============================================================
# 9. 扣带回来源消融
# ============================================================

def ablation(r):
    folder = r["folder"] / "ablation"
    folder.mkdir(exist_ok=True)

    combos = {
        "R+I+E": [0, 1, 2],
        "I+E": [1, 2],
        "R+E": [0, 2],
        "R+I": [0, 1],
        "R": [0],
        "I": [1],
        "E": [2],
    }

    # 完整模型直接复用主分析的结果。
    probs = {
        "R+I+E": r["probability"],
    }

    for key, cols in combos.items():
        if len(cols) == 3:
            continue

        zs = np.column_stack([
            r["train_p"][:, cols],
            r["cov_train"],
        ])

        ze = np.column_stack([
            r["test_p"][:, cols],
            r["cov_test"],
        ])

        # 每种组合独立拟合LR，C统一固定。
        model = meta_pipeline(
            len(cols),
            SEED,
        )
        model.fit(zs, r["ytrain"])

        probs[key] = probability(
            model,
            ze,
        )

        safe = key.replace("+", "_")

        joblib.dump(
            model,
            folder / f"{safe}_LR.joblib",
        )

        jsave(
            {
                "parameter_search": False,
                "C_meta": C_META,
                "probability_columns": cols,
                "covariates": ["age", "sex"],
            },
            folder / f"{safe}_LR_parameters.json",
        )

    return compare_outputs(
        r["task"],
        r["ytest"],
        probs,
        r["test_info"],
        folder,
        [
            ("R+I+E", k)
            for k in ["I+E", "R+E", "R+I"]
        ],
    )


# ============================================================
# 10. 扣带回与海马整体比较
# ============================================================

def subset_region(data, ids):
    idx = np.flatnonzero(
        data["info"]["subject_id"]
        .isin(ids)
        .to_numpy()
    )

    return {
        "X": [
            x[idx]
            for x in data["X"]
        ],
        "info": (
            data["info"]
            .iloc[idx]
            .reset_index(drop=True)
        ),
        "names": data["names"],
        "region": data["region"],
    }


def hippocampus_compare(
    task,
    pos,
    neg,
    cg,
    h,
    splitmap,
    main_result,
):
    ids = (
        set(cg["info"]["subject_id"])
        & set(h["info"]["subject_id"])
    )

    cgsub = subset_region(
        cg,
        ids,
    )
    hsub = subset_region(
        h,
        ids,
    )

    # 按扣带回的ID顺序重新排列海马。
    order = (
        hsub["info"]
        .set_index("subject_id")
        .index.get_indexer(
            cgsub["info"]["subject_id"]
        )
    )

    if np.any(order < 0):
        raise ValueError(
            "海马ID对齐失败。"
        )

    hsub["X"] = [
        x[order]
        for x in hsub["X"]
    ]

    hsub["info"] = (
        hsub["info"]
        .iloc[order]
        .reset_index(drop=True)
    )

    if not cgsub["info"]["diagnosis"].equals(
        hsub["info"]["diagnosis"]
    ):
        raise ValueError(
            "海马和扣带回诊断对应不一致。"
        )

    if not cgsub["info"]["center"].equals(
        hsub["info"]["center"]
    ):
        raise ValueError(
            "同一ID的海马与扣带回中心不一致。"
        )

    folder = (
        OUTPUT_DIR
        / "hippocampus_comparison"
        / task.replace(" ", "_")
    )

    folder.mkdir(
        parents=True,
        exist_ok=True,
    )

    csv(
        cgsub["info"],
        folder / "paired_cohort.csv",
    )

    task_ids = set(
        cgsub["info"].loc[
            cgsub["info"]["label"].isin(
                [pos, neg]
            ),
            "subject_id",
        ]
    )

    main_ids = (
        set(
            main_result["train_info"][
                "subject_id"
            ]
        )
        | set(
            main_result["test_info"][
                "subject_id"
            ]
        )
    )

    # 若该任务所有CG受试者都有H数据，
    # CG模型直接复用。
    # 否则在共同完整受试者的训练部分重新拟合CG比较模型。
    if task_ids == main_ids:
        cr = main_result
    else:
        cr = fit_system(
            task,
            pos,
            neg,
            cgsub,
            splitmap,
            folder / "CG_paired",
        )

    hr = fit_system(
        task,
        pos,
        neg,
        hsub,
        splitmap,
        folder / "H_paired",
    )

    if (
        cr["test_info"]["subject_id"].to_list()
        != hr["test_info"]["subject_id"].to_list()
        or not np.array_equal(
            cr["ytest"],
            hr["ytest"],
        )
    ):
        raise ValueError(
            "比较模型的测试人群或标签不一致。"
        )

    rows = compare_outputs(
        task,
        cr["ytest"],
        {
            "CG": cr["probability"],
            "H": hr["probability"],
        },
        cr["test_info"],
        folder,
        [("CG", "H")],
    )

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(10, 4.8),
    )

    for ax, name, r in zip(
        axes,
        ["CG", "H"],
        [cr, hr],
    ):
        draw_matrix(
            ax,
            r["ytest"],
            r["probability"],
            r["negative"],
            r["positive"],
        )

        ax.set_title(
            f"{task}: {name}"
        )

    fig.tight_layout()

    figure_save(
        fig,
        folder / "confusion_comparison",
    )

    return rows


# ============================================================
# 11. 完整score与MMSE
# ============================================================

def perm_spearman(x, y, seed):
    x = np.asarray(
        x,
        dtype=float,
    )
    y = np.asarray(
        y,
        dtype=float,
    )

    if (
        len(x) < 3
        or np.unique(x).size < 2
        or np.unique(y).size < 2
    ):
        return np.nan, np.nan

    a = rankdata(x)
    b = rankdata(y)

    a -= a.mean()
    b -= b.mean()

    scale = (
        np.linalg.norm(a)
        * np.linalg.norm(b)
    )

    observed = float(
        np.dot(a, b) / scale
    )

    rng = np.random.default_rng(seed)
    extreme = 0

    for _ in range(MMSE_PERMUTATIONS):
        permuted = (
            np.dot(
                a,
                rng.permutation(b),
            )
            / scale
        )

        extreme += (
            abs(permuted)
            >= abs(observed) - 1e-12
        )

    return (
        observed,
        (extreme + 1)
        / (MMSE_PERMUTATIONS + 1),
    )


def adjusted_mmse(
    d,
    task,
    level,
    group="all",
):
    import statsmodels.api as sm

    if level == "unadjusted":
        covs = []
    else:
        covs = [
            "age",
            "sex",
            "center",
        ]

    if level == "diagnosis_adjusted":
        covs += ["diagnosis"]

    f = (
        d[
            ["MMSE", "score"] + covs
        ]
        .replace(
            [np.inf, -np.inf],
            np.nan,
        )
        .dropna()
        .copy()
    )

    if "sex" in f.columns:
        f = f[
            f["sex"].isin([0, 1])
        ]

    row = {
        "task": task,
        "level": level,
        "group": group,
        "n": len(f),
        "beta": np.nan,
        "SE_HC3": np.nan,
        "CI_low": np.nan,
        "CI_high": np.nan,
        "p": np.nan,
        "status": "not_fitted",
    }

    if (
        len(f) < 5
        or f["MMSE"].nunique() < 2
        or f["score"].nunique() < 2
    ):
        row["status"] = (
            "too_few_samples_or_constant"
        )
        return row

    def z(a):
        return (
            a - a.mean()
        ) / a.std(ddof=0)

    design = pd.DataFrame(
        {
            "const": np.ones(len(f)),
            "score_z": z(
                f["score"]
            ).to_numpy(),
        },
        index=f.index,
    )

    for k in ["age", "sex"]:
        if (
            k in covs
            and f[k].nunique() > 1
        ):
            design[k] = z(f[k])

    for k in [
        "center",
        "diagnosis",
    ]:
        if (
            k in covs
            and f[k].nunique() > 1
        ):
            design = pd.concat(
                [
                    design,
                    pd.get_dummies(
                        f[k],
                        prefix=k,
                        drop_first=True,
                        dtype=float,
                    ),
                ],
                axis=1,
            )

    invalid_design = (
        len(f) <= design.shape[1] + 2
        or np.linalg.matrix_rank(
            design.to_numpy()
        ) < design.shape[1]
    )

    if invalid_design:
        row["status"] = (
            "insufficient_df_or_rank_deficient"
        )
        return row

    fit = sm.OLS(
        z(f["MMSE"]),
        design,
    ).fit(
        cov_type="HC3",
        use_t=True,
    )

    lo, hi = (
        fit.conf_int()
        .loc["score_z"]
    )

    row.update({
        "beta": float(
            fit.params["score_z"]
        ),
        "SE_HC3": float(
            fit.bse["score_z"]
        ),
        "CI_low": float(lo),
        "CI_high": float(hi),
        "p": float(
            fit.pvalues["score_z"]
        ),
        "status": "ok",
    })

    return row


def score_mmse(r, clinical):
    folder = (
        r["folder"]
        / "score_MMSE"
    )
    folder.mkdir(exist_ok=True)

    d = r["test_info"].copy()

    # 完整LR输出，不是SHAP之和或某个单项特征。
    d["score"] = r["score"]
    d["probability"] = r["probability"]

    d = d.merge(
        clinical[
            ["subject_id", "MMSE"]
        ],
        on="subject_id",
        how="left",
        validate="one_to_one",
    )

    valid = (
        np.isfinite(d["MMSE"])
        & np.isfinite(d["score"])
    )

    csv(
        d[~valid],
        folder / "excluded.csv",
    )

    d = d[valid].copy()

    csv(
        d,
        folder / "whole_model_score_MMSE_data.csv",
    )

    rho, p = perm_spearman(
        d["score"],
        d["MMSE"],
        SEED + 8000,
    )

    pooled = [{
        "task": r["task"],
        "n": len(d),
        "rho": rho,
        "p": p,
    }]

    within = []

    for name in [
        r["negative"],
        r["positive"],
    ]:
        g = d[
            d["diagnosis"].eq(name)
        ]

        a, b = perm_spearman(
            g["score"],
            g["MMSE"],
            SEED + 8001,
        )

        within.append({
            "task": r["task"],
            "diagnosis": name,
            "n": len(g),
            "rho": a,
            "p": b,
        })

    regressions = [
        adjusted_mmse(
            d,
            r["task"],
            level,
        )
        for level in [
            "unadjusted",
            "age_sex_center",
            "diagnosis_adjusted",
        ]
    ]

    if "MCI" in d["diagnosis"].values:
        regressions.append(
            adjusted_mmse(
                d[
                    d["diagnosis"].eq("MCI")
                ],
                r["task"],
                "age_sex_center",
                "MCI",
            )
        )

    fig, ax = plt.subplots(
        figsize=(7, 5.5)
    )

    for name, color in [
        ("NC", PALETTE[0]),
        ("MCI", PALETTE[2]),
        ("AD", PALETTE[5]),
    ]:
        g = d[
            d["diagnosis"].eq(name)
        ]

        if len(g):
            ax.scatter(
                g["score"],
                g["MMSE"],
                label=(
                    f"{name} "
                    f"(n={len(g)})"
                ),
                color=color,
                edgecolor=PALETTE[3],
                alpha=0.8,
            )

    # 描述性线性拟合及bootstrap均值拟合带，
    # 不把此直线当成Spearman模型。
    if (
        len(d) >= 3
        and d["score"].nunique() > 1
    ):
        x = d["score"].to_numpy()
        y = d["MMSE"].to_numpy()

        grid = np.linspace(
            x.min(),
            x.max(),
            100,
        )

        ax.plot(
            grid,
            np.polyval(
                np.polyfit(x, y, 1),
                grid,
            ),
            color=PALETTE[1],
            lw=2,
        )

        rng = np.random.default_rng(
            SEED + 9000
        )
        lines = []

        for _ in range(MMSE_BOOTSTRAPS):
            ids = rng.integers(
                0,
                len(x),
                len(x),
            )

            if np.unique(x[ids]).size > 1:
                lines.append(
                    np.polyval(
                        np.polyfit(
                            x[ids],
                            y[ids],
                            1,
                        ),
                        grid,
                    )
                )

        if lines:
            lo, hi = np.quantile(
                lines,
                [0.025, 0.975],
                axis=0,
            )

            ax.fill_between(
                grid,
                lo,
                hi,
                color=PALETTE[4],
                alpha=0.25,
            )

    ax.set(
        xlabel=(
            "Whole-model score "
            "(log-odds)"
        ),
        ylabel="MMSE",
        title=(
            f"{r['task']}: "
            f"Spearman rho={rho:.3f}, "
            f"P={p:.4g}"
        ),
    )

    ax.legend()
    ax.grid(alpha=0.15)
    fig.tight_layout()

    figure_save(
        fig,
        folder / "score_MMSE_scatter",
    )

    return (
        pooled,
        within,
        regressions,
    )


# ============================================================
# 12. 官方SHAP解释
# ============================================================

def median_vector(x):
    v = (
        pd.DataFrame(x)
        .median(
            axis=0,
            skipna=True,
        )
        .to_numpy(dtype=float)
    )

    return np.where(
        np.isfinite(v),
        v,
        0.0,
    )


def run_shap(r):
    import shap

    folder = r["folder"] / "shap"
    folder.mkdir(exist_ok=True)

    checkpoints = folder / "checkpoints"
    checkpoints.mkdir(exist_ok=True)

    locations = [
        np.flatnonzero(s)
        for s in r["supports"]
    ]

    lengths = [
        len(a)
        for a in locations
    ]

    cuts = np.r_[
        0,
        np.cumsum(lengths),
    ]

    names = [
        f"{key}: {name}"
        for m, key in enumerate(KEYS)
        for name in (
            r["names"][m][
                locations[m]
            ]
        )
    ]

    nimg = len(names)

    names += [
        "Covariate: Age",
        "Covariate: Sex",
    ]

    refs = [
        median_vector(x)
        for x in r["Xtrain"]
    ]
    refcov = median_vector(
        r["cov_train"]
    )

    # 单个训练集逐列中位数参考。
    # 不是健康常模，也不是某个真实受试者。
    reference = np.concatenate(
        [
            refs[m][locations[m]]
            for m in range(3)
        ]
        + [refcov]
    )

    values_in = np.column_stack(
        [
            r["Xtest"][m][
                :, locations[m]
            ]
            for m in range(3)
        ]
        + [r["cov_test"]]
    )

    def predict_logit(z):
        """
        原始入选特征
        → 各来源固定预处理
        → 五个SVM概率平均
        → 加年龄和性别
        → 原LR的decision_function。
        """
        z = np.atleast_2d(z)
        output = []

        for start in range(
            0,
            len(z),
            SHAP_BATCH,
        ):
            block = z[
                start:start + SHAP_BATCH
            ]

            probs = []

            for m in range(3):
                raw = np.tile(
                    refs[m],
                    (len(block), 1),
                )

                raw[:, locations[m]] = (
                    block[
                        :,
                        cuts[m]:cuts[m + 1],
                    ]
                )

                probs.append(
                    mean_source(
                        r["preps"][m],
                        r["models"][m],
                        raw,
                    )
                )

            meta_input = np.column_stack(
                probs + [
                    block[:, nimg:]
                ]
            )

            output.append(
                r["meta"].decision_function(
                    meta_input
                )
            )

        return np.concatenate(output)

    # 检查全部测试人，确保解释的确实是实际预测链。
    if not np.allclose(
        predict_logit(values_in),
        r["score"],
        atol=1e-7,
        rtol=1e-7,
    ):
        raise AssertionError(
            "SHAP封装函数不能重建全部测试评分。"
        )

    signature = fingerprint(
        r["fingerprint"],
        str(shap.__version__),
        reference,
        values_in,
        names,
        SHAP_PERMUTATIONS,
        SEED,
    )

    phis = []
    bases = []
    audit = []

    d = len(names)
    budget = (
        SHAP_PERMUTATIONS
        * (2 * d + 1)
    )

    print(
        f"\nSHAP {r['task']}："
        f"{nimg}项影像特征、"
        f"{len(values_in)}名测试受试者。",
        flush=True,
    )

    for i, x in enumerate(values_in):
        sid = str(
            r["test_info"]
            .iloc[i]["subject_id"]
        )

        name_hash = hashlib.sha256(
            sid.encode()
        ).hexdigest()[:20]

        path = (
            checkpoints
            / f"{name_hash}.npz"
        )

        phi = None
        base = None

        if (
            SHAP_RESUME
            and path.is_file()
        ):
            try:
                with np.load(
                    path,
                    allow_pickle=False,
                ) as old:
                    if (
                        str(old["signature"])
                        == signature
                    ):
                        v = old["phi"]
                        b = float(
                            old["base"]
                        )

                        target_score = float(
                            r["score"][i]
                        )

                        cache_error = abs(
                            b
                            + v.sum()
                            - target_score
                        )

                        cache_tolerance = (
                                SHAP_ADDITIVITY_ATOL
                                + SHAP_ADDITIVITY_RTOL
                                * abs(target_score)
                        )

                        valid_cache = (
                                v.shape == (d,)
                                and np.isfinite(v).all()
                                and np.isfinite(b)
                                and np.isfinite(target_score)
                                and np.isfinite(cache_error)
                                and cache_error <= cache_tolerance
                        )

                        if valid_cache:
                            phi = v
                            base = b

            except (
                ValueError,
                OSError,
                EOFError,
            ):
                # 中断导致检查点损坏时重新计算该人。
                phi = None
                base = None

        if phi is None:
            explainer = shap.PermutationExplainer(
                predict_logit,
                reference[None, :],
                feature_names=names,
                seed=SEED + i,
            )

            explanation = explainer(
                x[None, :],
                max_evals=budget,
                batch_size=SHAP_BATCH,
                silent=True,
            )

            phi = np.asarray(
                explanation.values
            ).reshape(-1)

            base = float(
                np.asarray(
                    explanation.base_values
                ).ravel()[0]
            )

            target_score = float(r["score"][i])

            error = abs(
                base
                + phi.sum()
                - target_score
            )

            tolerance = (
                    SHAP_ADDITIVITY_ATOL
                    + SHAP_ADDITIVITY_RTOL
                    * abs(target_score)
            )

            if (
                    not np.isfinite(phi).all()
                    or not np.isfinite(base)
                    or not np.isfinite(target_score)
                    or not np.isfinite(error)
                    or error > tolerance
            ):
                raise AssertionError(
                    f"{sid} SHAP重建失败："
                    f"误差={error:.8g}，"
                    f"允许容差={tolerance:.8g}，"
                    f"参考评分={base:.8g}，"
                    f"SHAP合计={phi.sum():.8g}，"
                    f"实际评分={target_score:.8g}"
                )

            if error > SHAP_ADDITIVITY_WARN:
                warnings.warn(
                    f"{sid} SHAP存在小幅数值重建误差："
                    f"{error:.8g}；"
                    f"在允许容差{tolerance:.8g}内。"
                    "保留原始贡献值，不分配或修正残差。"
                )

            np.savez_compressed(
                path,
                signature=signature,
                phi=phi,
                base=base,
            )

        phis.append(phi)
        bases.append(base)

        audit.append({
            "subject_id": sid,
            "prediction_log_odds": (
                r["score"][i]
            ),
            "base_value": base,
            "reconstruction_error": abs(
                base
                + phi.sum()
                - r["score"][i]
            ),
        })

        if (
            i == 0
            or (i + 1) % 5 == 0
            or i + 1 == len(values_in)
        ):
            print(
                f"  {r['task']} SHAP "
                f"{i + 1}/{len(values_in)}",
                flush=True,
            )

    phis = np.asarray(phis)

    importance = np.abs(
        phis[:, :nimg]
    ).mean(axis=0)

    ranking = pd.DataFrame({
        "feature": names[:nimg],
        "mean_abs_shap": importance,
        "mean_signed_shap": (
            phis[:, :nimg].mean(axis=0)
        ),
    }).sort_values(
        "mean_abs_shap",
        ascending=False,
    )

    ranking.insert(
        0,
        "rank",
        np.arange(
            1,
            len(ranking) + 1,
        ),
    )

    csv(
        ranking,
        folder / "shap_feature_importance.csv",
    )

    csv(
        pd.concat(
            [
                pd.DataFrame(audit),
                pd.DataFrame(
                    phis,
                    columns=names,
                ),
            ],
            axis=1,
        ),
        folder / "shap_values_by_subject.csv",
    )

    csv(
        pd.DataFrame(audit),
        folder / "shap_additivity_checks.csv",
    )

    csv(
        pd.DataFrame({
            "feature": names[nimg:],
            "mean_abs_shap": (
                np.abs(
                    phis[:, nimg:]
                ).mean(axis=0)
            ),
        }),
        folder / "covariate_SHAP.csv",
    )

    jsave(
        {
            "explainer": "shap.PermutationExplainer",
            "output": "full_model_log_odds",
            "prediction": (
                "five_fold_mean_probabilities"
                "_then_fitted_LR"
            ),
            "reference": (
                "single_training_column_median_vector"
            ),
            "n_imaging_features": nimg,
            "n_test": len(values_in),
            "permutation_budget": SHAP_PERMUTATIONS,
            "dependence": (
                "fixed_reference_replacement; "
                "correlations_not_conditionally_modeled"
            ),
            "ranking": (
                "all_selected_features; "
                "plots_only_top10"
            ),
        },
        folder / "SHAP_method.json",
    )

    # A：蜂群图，沿用原六色渐变，只显示前10项影像特征。
    if nimg:
        shap.summary_plot(
            phis[:, :nimg],
            values_in[:, :nimg],
            feature_names=names[:nimg],
            max_display=SHAP_TOP_N,
            cmap=CMAP,
            show=False,
            plot_size=(12, 7),
        )

        plt.title(
            f"SHAP summary: {r['task']}"
        )
        plt.xlabel(
            "SHAP value "
            "(final-model log-odds)"
        )
        plt.gcf().tight_layout()

        figure_save(
            plt.gcf(),
            folder / "figure_A_SHAP_beeswarm",
        )

        # B：前10项影像特征重要性，指定蓝绿色。
        top = ranking.head(
            SHAP_TOP_N
        )

        fig, ax = plt.subplots(
            figsize=(12, 7)
        )

        ax.barh(
            np.arange(len(top)),
            top["mean_abs_shap"],
            color=FEATURE_BAR_COLOR,
        )

        ax.set_yticks(
            np.arange(len(top)),
            labels=top["feature"],
        )

        ax.invert_yaxis()

        ax.set(
            xlabel=(
                "Mean |SHAP value| "
                "(positive-class log-odds units)"
            ),
            title=(
                "Individual imaging feature importance: "
                f"{r['task']}"
            ),
        )

        ax.grid(
            axis="x",
            alpha=0.12,
        )

        fig.tight_layout()

        figure_save(
            fig,
            folder / "figure_B_feature_importance",
        )

    # D：扣带回14个区域贡献。
    # 注意：这里保留完整14区域，不按前10特征截断。
    rois = [
        f"R{i}{h}"
        for i in range(1, 8)
        for h in ["L", "R"]
    ]

    scores = {
        k: 0.0
        for k in rois
    }
    counts = {
        k: 0
        for k in rois
    }

    offset = 0

    for m in range(3):
        for name in (
            r["names"][m][
                locations[m]
            ]
        ):
            if m == 0:
                parts = name.split("_")
                region = "".join(
                    parts[1:3]
                )
                assignments = [
                    (region, 1.0)
                ]

            elif m == 1:
                assignments = [
                    (k, 0.5)
                    for k in (
                        name.removeprefix(
                            "Intra_"
                        ).split("-")
                    )
                ]

            else:
                region = (
                    name.removeprefix(
                        "Inter_"
                    ).split("_")[0]
                )
                assignments = [
                    (region, 1.0)
                ]

            for region, weight in assignments:
                if region not in scores:
                    raise ValueError(
                        f"无法解析脑区：{name}"
                    )

                scores[region] += (
                    importance[offset]
                    * weight
                )
                counts[region] += 1

            offset += 1

    total = sum(scores.values())

    regions = pd.DataFrame([
        {
            "region": k,
            "contribution": scores[k],
            "percent": (
                100 * scores[k] / total
                if total else 0.0
            ),
            "selected_features": counts[k],
        }
        for k in rois
    ]).sort_values(
        "contribution",
        ascending=False,
    )

    regions.insert(
        0,
        "rank",
        np.arange(1, 15),
    )

    csv(
        regions,
        folder / "cingulate_14_region_contribution_ranking.csv",
    )

    fig, ax = plt.subplots(
        figsize=(11, 8)
    )

    yy = np.arange(14)

    ax.barh(
        yy,
        regions["percent"],
        color=REGION_BAR_COLOR,
    )

    ax.set_yticks(
        yy,
        labels=regions["region"],
    )
    ax.invert_yaxis()

    maximum = max(
        float(
            regions["percent"].max()
        ),
        1.0,
    )

    for y, p in zip(
        yy,
        regions["percent"],
    ):
        ax.text(
            p + maximum * 0.015,
            y,
            f"{p:.1f}%",
            va="center",
        )

    ax.set(
        xlim=(0, maximum * 1.2),
        xlabel="Regional contribution (%)",
        title=(
            "Cingulate region contribution ranking: "
            f"{r['task']}"
        ),
    )

    fig.text(
        0.5,
        0.015,
        "All selected imaging features; "
        "internal edges split 50/50; "
        "external edges assigned to CG.",
        ha="center",
        fontsize=9,
    )

    fig.tight_layout(
        rect=[0, 0.035, 1, 1]
    )

    figure_save(
        fig,
        folder / "figure_D_cingulate_14_regions",
    )

    # C：代表性个体。
    # 正确阳性中选择预测概率最接近中位数者。
    eligible = np.flatnonzero(
        (r["ytest"] == 1)
        & (
            r["probability"]
            >= THRESHOLD
        )
    )

    fallback = not len(eligible)

    if fallback:
        eligible = np.flatnonzero(
            r["ytest"] == 1
        )

    target = np.median(
        r["probability"][eligible]
    )

    person = sorted(
        eligible,
        key=lambda i: (
            abs(
                r["probability"][i]
                - target
            ),
            str(
                r["test_info"]
                .iloc[i]["subject_id"]
            ),
        ),
    )[0]

    local = pd.DataFrame({
        "feature": names,
        "SHAP": phis[person],
        "abs_SHAP": np.abs(
            phis[person]
        ),
    })

    csv(
        local,
        folder / "local_all_contributions.csv",
    )

    jsave(
        {
            "subject_id": str(
                r["test_info"]
                .iloc[person]["subject_id"]
            ),
            "fallback_no_TP": fallback,
            "probability": float(
                r["probability"][person]
            ),
            "base_value": bases[person],
            "prediction_log_odds": float(
                r["score"][person]
            ),
        },
        folder / "local_case.json",
    )

    chosen = (
        local.iloc[:nimg]
        .nlargest(
            SHAP_TOP_N,
            "abs_SHAP",
        )
    )

    if len(chosen):
        fig, ax = plt.subplots(
            figsize=(12, 7)
        )
        yy = np.arange(
            len(chosen)
        )

        ax.barh(
            yy,
            chosen["SHAP"],
            color=[
                PALETTE[3]
                if x >= 0
                else PALETTE[1]
                for x in chosen["SHAP"]
            ],
        )

        ax.set_yticks(
            yy,
            labels=chosen["feature"],
        )
        ax.invert_yaxis()

        ax.axvline(
            0,
            color="gray",
            lw=1,
        )

        omitted = float(
            phis[person].sum()
            - chosen["SHAP"].sum()
        )

        ax.set(
            xlabel=(
                "SHAP value "
                "(log-odds)"
            ),
            title=(
                "Individual prediction explanation: "
                f"{r['task']}"
            ),
        )

        fig.text(
            0.5,
            0.015,
            f"Base={bases[person]:.3f}; "
            f"omitted contributions={omitted:.3f}; "
            f"final log-odds={r['score'][person]:.3f}",
            ha="center",
        )

        fig.tight_layout(
            rect=[0, 0.04, 1, 1]
        )

        figure_save(
            fig,
            folder / "figure_C_individual",
        )

    # 采样稳定性检查：
    # 少量病例计算双倍预算。
    # 主SHAP仍解释全部测试受试者。
    checks = []

    for i in range(
        min(
            SHAP_STABILITY_CASES,
            len(values_in),
        )
    ):
        ex = shap.PermutationExplainer(
            predict_logit,
            reference[None, :],
            feature_names=names,
            seed=SEED + i,
        )

        more = np.asarray(
            ex(
                values_in[i:i + 1],
                max_evals=2 * budget,
                batch_size=SHAP_BATCH,
                silent=True,
            ).values
        ).ravel()

        a = np.abs(
            phis[i, :nimg]
        )
        b = np.abs(
            more[:nimg]
        )

        k = min(
            SHAP_TOP_N,
            nimg,
        )

        if k:
            overlap = len(
                set(
                    np.argsort(a)[-k:]
                )
                & set(
                    np.argsort(b)[-k:]
                )
            ) / k
        else:
            overlap = np.nan

        if (
            nimg > 1
            and np.unique(a).size > 1
            and np.unique(b).size > 1
        ):
            rho = float(
                spearmanr(
                    a,
                    b,
                ).statistic
            )
        else:
            rho = np.nan

        checks.append({
            "subject_id": (
                r["test_info"]
                .iloc[i]["subject_id"]
            ),
            "top10_overlap": overlap,
            "abs_SHAP_rank_rho": rho,
            "max_abs_change": float(
                np.max(
                    np.abs(
                        more - phis[i]
                    )
                )
            ),
        })

    csv(
        pd.DataFrame(checks),
        folder / "SHAP_sampling_stability.csv",
    )


# ============================================================
# 13. 汇总
# ============================================================

def finalize_tables(rows, path):
    if not rows:
        return

    d = pd.DataFrame(rows)
    d["q_BH_FDR"] = fdr(
        d["p"]
    )

    csv(d, path)


# ============================================================
# 14. 主程序
# ============================================================

def main():
    if Version(sklearn.__version__) < Version("1.2"):
        raise RuntimeError(
            "需要scikit-learn>=1.2。"
        )

    # 在耗时训练开始前检查可选依赖。
    if RUN_SHAP:
        import shap

    if RUN_MMSE:
        import statsmodels.api

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    clinical = clinical_load()

    cg = load_region(
        clinical,
        "CG",
    )

    if RUN_HIPPO:
        h = load_region(
            clinical,
            "H",
        )
    else:
        h = None

    # 全部输入预检查完成后再开始耗时训练。
    tr, te = train_test_split(
        np.arange(
            len(cg["info"])
        ),
        test_size=TEST_SIZE,
        stratify=cg["info"]["label"],
        random_state=SEED,
    )

    split = cg["info"].copy()
    split["subset"] = "test"
    split.loc[
        tr,
        "subset",
    ] = "train"

    csv(
        split,
        OUTPUT_DIR / "global_patient_split.csv",
    )

    splitmap = dict(
        zip(
            split["subject_id"],
            split["subset"],
        )
    )

    jsave(
        {
            "seed": SEED,
            "test_size": TEST_SIZE,
            "folds": N_SPLITS,

            "selector_parameter_search": False,
            "C_selector": C_SELECTOR,
            "l1_ratio": L1_RATIO,
            "selection_threshold": SELECT_THRESHOLD,
            "selector_max_iter": SELECTOR_MAX_ITER,

            "SVM_parameter_search": True,
            "SVM_grid": SVM_GRID,

            "meta_parameter_search": False,
            "C_meta": C_META,

            "strict_full_pipeline_OOF": False,
            "selection_scope": (
                "full_training_before_SVM_CV"
            ),
            "test_prediction": "five_fold_mean",
            "covariates": ["age", "sex"],

            "bootstrap_scope": (
                "test_subjects_only; no_retraining"
            ),
            "ablation": (
                "fixed_base_models; "
                "fixed_C_meta; "
                "all_include_age_sex"
            ),

            "SHAP_top_n": SHAP_TOP_N,
            "sklearn_version": sklearn.__version__,
        },
        OUTPUT_DIR / "config_extended.json",
    )

    print(
        pd.crosstab(
            split["diagnosis"],
            split["subset"],
        ),
        flush=True,
    )

    results = []
    failures = []

    abrows = []
    hrows = []

    pooled = []
    within = []
    regs = []

    for task, pos, neg in TASKS:
        r = fit_system(
            task,
            pos,
            neg,
            cg,
            splitmap,
            OUTPUT_DIR
            / task.replace(" ", "_"),
        )

        results.append(r)

        # 附加分析独立记录失败。
        # 不使已经完成的分类结果丢失。
        jobs = []

        if RUN_MMSE:
            jobs.append((
                "score_MMSE",
                lambda r=r: score_mmse(
                    r,
                    clinical,
                ),
            ))

        if RUN_ABLATION:
            jobs.append((
                "ablation",
                lambda r=r: ablation(r),
            ))

        if RUN_HIPPO:
            jobs.append((
                "hippocampus_comparison",
                lambda t=task, p=pos, n=neg, r=r:
                    hippocampus_compare(
                        t,
                        p,
                        n,
                        cg,
                        h,
                        splitmap,
                        r,
                    ),
            ))

        for name, fn in jobs:
            try:
                out = fn()

                if name == "score_MMSE":
                    a, b, c = out
                    pooled += a
                    within += b
                    regs += c

                elif name == "ablation":
                    abrows += out

                else:
                    hrows += out

            except Exception:
                log = OUTPUT_DIR / (
                    f"{task.replace(' ', '_')}"
                    f"_{name}_error.log"
                )

                log.write_text(
                    traceback.format_exc(),
                    encoding="utf-8",
                )

                failures.append({
                    "task": task,
                    "module": name,
                    "error_log": str(log),
                })

                print(
                    f"附加模块失败："
                    f"{task}/{name}，"
                    f"查看{log}",
                    flush=True,
                )

    summary = pd.DataFrame([
        {
            "task": r["task"],
            "n_train": len(
                r["ytrain"]
            ),
            "n_test": len(
                r["ytest"]
            ),
            **metrics(
                r["ytest"],
                r["probability"],
            ),
        }
        for r in results
    ])

    csv(
        summary,
        OUTPUT_DIR / "all_tasks_test_metrics.csv",
    )

    print(
        "\n三个任务的独立测试结果："
    )
    print(
        summary.to_string(
            index=False
        )
    )

    primary_plot(results)

    finalize_tables(
        abrows,
        OUTPUT_DIR / "ablation_paired_AUC_summary.csv",
    )

    finalize_tables(
        hrows,
        OUTPUT_DIR / "CG_H_paired_AUC_summary.csv",
    )

    finalize_tables(
        pooled,
        OUTPUT_DIR / "score_MMSE_pooled_summary.csv",
    )

    finalize_tables(
        within,
        OUTPUT_DIR / "score_MMSE_within_diagnosis_summary.csv",
    )

    if regs:
        d = pd.DataFrame(regs)
        d["q_BH_FDR"] = np.nan

        # 每个回归层级、每个分析组作为独立检验族。
        groups = d.groupby(
            ["level", "group"]
        ).groups

        for _, idx in groups.items():
            d.loc[
                idx,
                "q_BH_FDR",
            ] = fdr(
                d.loc[idx, "p"]
            )

        csv(
            d,
            OUTPUT_DIR / "score_MMSE_HC3_regressions.csv",
        )

    # SHAP最后执行。
    # 即使耗时较长或中断，前面的分类与MMSE结果已经保存。
    if RUN_SHAP:
        for r in results:
            try:
                run_shap(r)

            except Exception:
                log = (
                    r["folder"]
                    / "SHAP_error.log"
                )

                log.write_text(
                    traceback.format_exc(),
                    encoding="utf-8",
                )

                failures.append({
                    "task": r["task"],
                    "module": "SHAP",
                    "error_log": str(log),
                })

                print(
                    f"SHAP失败："
                    f"{r['task']}，"
                    f"查看{log}",
                    flush=True,
                )

    csv(
        pd.DataFrame(
            failures,
            columns=[
                "task",
                "module",
                "error_log",
            ],
        ),
        OUTPUT_DIR / "module_failures.csv",
    )

    print(
        f"\n结束。结果：{OUTPUT_DIR}；"
        f"失败模块数：{len(failures)}",
        flush=True,
    )

    if failures:
        raise RuntimeError(
            "部分附加分析失败，"
            "查看module_failures.csv；"
            "已完成结果已保存。"
        )


if __name__ == "__main__":
    try:
        main()

    except Exception:
        OUTPUT_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        (
            OUTPUT_DIR
            / "run_error.log"
        ).write_text(
            traceback.format_exc(),
            encoding="utf-8",
        )

        raise