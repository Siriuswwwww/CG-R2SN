"""e5 原始分类函数。特征筛选在任务训练集上完成，五折验证用于 SVM 参数搜索和元模型输入。"""
from config import OUT
OUTPUT_DIR = OUT/'refit'
RESUME_MODELS = True
RUN_MMSE = True
import json
import hashlib
import warnings
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from packaging.version import Version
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

CLINICAL_FILE = (Path(os.environ.get('CG_DATA', 'example/data')) / 'data_nii/特征汇总.xlsx')
DATA_ROOT = (Path(os.environ.get('CG_DATA', 'example/data')) / 'data_clean/R2SN')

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
HIPPO_EXTRA_ROOT = (Path(os.environ.get('CG_DATA', 'example/data')) / 'data_nii/Hippocampus')

# 可指定某个中心的实际海马基目录。
# 该目录下应包含：
# radiomics、H_R2SN、other_R2SN。
#
# 手动指定后，该中心优先使用指定目录，不再自动搜索。
HIPPO_BASE_DIRS = {
    # "T2": (Path(os.environ.get('CG_DATA', 'example/data')) / 'data_clean/R2SN/T2/T2_H'),
    # "T3": (Path(os.environ.get('CG_DATA', 'example/data')) / 'data_clean/R2SN/T3/T3_H'),
    # "T4": (Path(os.environ.get('CG_DATA', 'example/data')) / 'data_clean/R2SN/T4/T4_H'),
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
