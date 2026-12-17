# -*- coding: utf-8 -*-
"""
new_day冻结模型的MCAD外部验证
绘图类型、布局和配色沿用第二份代码。

依赖：
numpy pandas openpyxl scikit-learn joblib matplotlib shap

使用与new_day训练时相同的Python环境运行。

不重新训练、不重新筛选特征、不重新拟合标准化器。
不在外部数据上调整分类阈值。
"""

from pathlib import Path
import json
import hashlib
import traceback
import warnings

import joblib
import numpy as np
import pandas as pd
import sklearn

from sklearn.exceptions import InconsistentVersionWarning
from sklearn.metrics import roc_auc_score, roc_curve

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from typing import Any, cast
# ============================================================
# 1. 配置
# ============================================================

MODEL_ROOT = Path(
    r"example/project\result\e5\result_4"
)

EXCEL_PATH = Path(
    r"example/data\data_nii\MCAD_info_809_fmriprep_withTIV.xlsx"
)

SHEET_NAME = "Sheet1"

MCAD_FEATURE_ROOT = Path(
    r"example/data\data_clean\MCAD\CG"
)

OUTPUT_DIR = Path(
    r"example/project\result\e5\MCAD_external_result_4"
)

# 与new_day保持一致，不在MCAD上调整。
THRESHOLD = 0.5

BOOTSTRAPS = 2000
RANDOM_STATE = 42

SHAP_ENABLED = True
SHAP_PERMUTATIONS = 30
SHAP_BATCH_SIZE = 128
SHAP_TOP_N = 10
SHAP_SEED = 42
SHAP_RESUME = True

SHAP_ADDITIVITY_WARN = 1e-5
SHAP_ADDITIVITY_ATOL = 1e-4
SHAP_ADDITIVITY_RTOL = 1e-6

# MCAD量表编码沿用第二份代码：
# Group：1=NC，2=MCI，3=AD
# Gender：1=男，2=女
# 模型内部性别编码转换为：男1、女0。

KEYS = ["rad", "intra", "inter"]

SUBDIRS = [
    "radiomics",
    "CG_R2SN",
    "other_R2SN",
]

TASKS = [
    ("AD_vs_NC", "AD vs NC", 2, 0, "AD", "NC"),
    ("MCI_vs_NC", "MCI vs NC", 1, 0, "MCI", "NC"),
    ("AD_vs_MCI", "AD vs MCI", 2, 1, "AD", "MCI"),
]

MODEL_NAMES = {
    "rad": "Radiomics SVM",
    "intra": "Intra-CG SVM",
    "inter": "Inter-CG SVM",
    "stacking": "Stacking",
}

COLORS = {
    "rad": "#440154",
    "intra": "#414487",
    "inter": "#2A788E",
    "stacking": "#22A884",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 11,
    "axes.unicode_minus": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

TEXT_LOG = []


# ============================================================
# 2. 通用工具
# ============================================================

def log(text=""):
    text = str(text)
    print(text, flush=True)
    TEXT_LOG.append(text)


def save_csv(df, path):
    df.to_csv(
        path,
        index=False,
        encoding="utf-8-sig",
    )


def save_json(obj, path):
    path.write_text(
        json.dumps(
            obj,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
def fingerprint(*objects: Any) -> str:
    """
    joblib支持包含数组、列表、字典的对象。
    cast只用于消除静态类型误报，不改变运行行为。
    """
    return joblib.hash(cast(Any, objects))

def save_figure(fig, path):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    for extension in ["png", "pdf"]:
        fig.savefig(
            path.with_suffix("." + extension),
            dpi=300,
            bbox_inches="tight",
            facecolor="white",
        )

    plt.close(fig)


def clean_array(values):
    values = np.array(
        values,
        dtype=float,
        copy=True,
    )
    values[~np.isfinite(values)] = np.nan
    return values


def positive_probability(model, X):
    columns = np.flatnonzero(
        np.asarray(model.classes_) == 1
    )

    if len(columns) != 1:
        raise ValueError(
            "模型阳性类别1不明确。"
        )

    probability = model.predict_proba(X)[:, columns[0]]

    if (
        not np.isfinite(probability).all()
        or (
            (probability < 0)
            | (probability > 1)
        ).any()
    ):
        raise ValueError(
            "模型概率异常。"
        )

    return probability


def median_vector(X):
    X = clean_array(X)

    result = np.zeros(
        X.shape[1],
        dtype=float,
    )

    for j in range(X.shape[1]):
        valid = X[:, j][
            np.isfinite(X[:, j])
        ]

        result[j] = (
            np.median(valid)
            if len(valid)
            else 0.0
        )

    return result


# ============================================================
# 3. new_day冻结模型预测
# ============================================================

def mean_source(r, m, X):
    """
    同一个来源：
    原固定预处理与筛选
    → 五个原SVM
    → 阳性概率平均。
    """
    Z = r["preps"][m].transform(X)

    return np.column_stack([
        positive_probability(model, Z)
        for model in r["models"][m]
    ]).mean(axis=1)


def predict_system(r, X, cov):
    base = np.column_stack([
        mean_source(r, m, X[m])
        for m in range(3)
    ])

    meta_input = np.column_stack([
        base,
        cov,
    ])

    p = positive_probability(
        r["meta"],
        meta_input,
    )

    score = np.asarray(
        r["meta"].decision_function(
            meta_input
        )
    ).ravel()

    if not np.isfinite(score).all():
        raise ValueError(
            "LR评分存在非有限值。"
        )

    return base, p, score


def load_models():
    bundles = {}
    hashes = {}

    config = (
        MODEL_ROOT
        / "config_extended.json"
    )

    if config.is_file():
        settings = json.loads(
            config.read_text(
                encoding="utf-8"
            )
        )

        for name in [
            "threshold",
            "decision_threshold",
        ]:
            if (
                name in settings
                and float(settings[name])
                != THRESHOLD
            ):
                raise ValueError(
                    "原配置的分类阈值"
                    "与THRESHOLD不一致。"
                )

    required = {
        "preps",
        "models",
        "supports",
        "meta",
        "names",
        "region",
        "positive",
        "negative",
        "Xtrain",
        "cov_train",
        "train_info",
        "Xtest",
        "cov_test",
        "probability",
        "score",
        "test_info",
    }

    for task, title, _, _, pos, neg in TASKS:
        path = (
            MODEL_ROOT
            / task
            / "system.joblib"
        )

        if not path.is_file():
            raise FileNotFoundError(
                f"找不到new_day模型：{path}"
            )

        # 跨sklearn版本加载时停止，
        # 避免未经核对地继续使用。
        with warnings.catch_warnings():
            warnings.simplefilter(
                "error",
                InconsistentVersionWarning,
            )
            r = joblib.load(path)

        if not required.issubset(r):
            raise ValueError(
                f"{task}模型包缺少："
                f"{required - set(r)}"
            )

        if (
            r["region"] != "CG"
            or (
                r["positive"],
                r["negative"],
            ) != (pos, neg)
        ):
            raise ValueError(
                f"{task}脑区或阳性/"
                "阴性方向不一致。"
            )

        if not all(
            len(r[k]) == 3
            for k in [
                "preps",
                "models",
                "supports",
                "names",
            ]
        ):
            raise ValueError(
                f"{task}必须包含三个来源。"
            )

        for m, dim in enumerate([
            658,
            91,
            3248,
        ]):
            if (
                len(r["names"][m]) != dim
                or len(r["models"][m]) != 5
            ):
                raise ValueError(
                    f"{task}/{KEYS[m]}"
                    "维数或五折模型数量不一致。"
                )

            actual = (
                r["preps"][m]
                .named_steps["select"]
                .get_support()
            )

            if not np.array_equal(
                actual,
                r["supports"][m],
            ):
                raise ValueError(
                    f"{task}/{KEYS[m]}"
                    "筛选器与保存名单不一致。"
                )

        # 重现原测试结果，核对预测链。
        _, p, score = predict_system(
            r,
            r["Xtest"],
            r["cov_test"],
        )

        if not np.allclose(
            p,
            r["probability"],
            atol=1e-7,
            rtol=1e-7,
        ):
            raise AssertionError(
                f"{task}不能重现原测试概率。"
            )

        if not np.allclose(
            score,
            r["score"],
            atol=1e-7,
            rtol=1e-7,
        ):
            raise AssertionError(
                f"{task}不能重现原测试评分。"
            )

        bundles[task] = r

        hashes[task] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()

        log(
            f"{title}：原预测核对通过；"
            "入选数量="
            f"{[int(np.sum(s)) for s in r['supports']]}"
        )

    first = bundles[TASKS[0][0]]

    for r in bundles.values():
        for m in range(3):
            if (
                list(r["names"][m])
                != list(first["names"][m])
            ):
                raise ValueError(
                    "三个任务的原始特征"
                    "顺序不一致。"
                )

    return bundles, hashes


# ============================================================
# 4. MCAD特征读取
# ============================================================

def read_features(
    root,
    subject_id,
    expected_names,
):
    paths = [
        root / sub / (subject_id + ".csv")
        for sub in SUBDIRS
    ]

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

    for table, shape, path in zip(
        tables,
        [
            (14, 47),
            (14, 14),
            (14, 232),
        ],
        paths,
    ):
        if table.shape != shape:
            raise ValueError(
                f"{path}形状{table.shape}，"
                f"期望{shape}"
            )

    others = np.setdiff1d(
        np.arange(1, 247),
        np.arange(175, 189),
    )

    if list(
        tables[2].index.astype(str)
    ) != [
        str(i)
        for i in range(175, 189)
    ]:
        raise ValueError(
            f"{subject_id}"
            "外部网络行标签异常。"
        )

    if list(
        tables[2].columns.astype(str)
    ) != [
        str(i)
        for i in others
    ]:
        raise ValueError(
            f"{subject_id}"
            "外部网络列标签异常。"
        )

    names = {
        key: []
        for key in KEYS
    }

    for i in range(14):
        hemi = (
            "L"
            if i % 2 == 0
            else "R"
        )
        region = i // 2 + 1

        names["rad"].extend(
            f"Rad_R{region}_{hemi}_{column}"
            for column in tables[0].columns
        )

        for j in range(i + 1, 14):
            target_hemi = (
                "L"
                if j % 2 == 0
                else "R"
            )

            names["intra"].append(
                f"Intra_R{region}{hemi}-"
                f"R{j // 2 + 1}{target_hemi}"
            )

        names["inter"].extend(
            f"Inter_R{region}{hemi}_{column}"
            for column in tables[2].columns
        )

    for key in KEYS:
        if (
            names[key]
            != list(expected_names[key])
        ):
            raise ValueError(
                f"{subject_id}/{key}"
                "特征名称或顺序不一致。"
            )

    values = [
        table.to_numpy(
            dtype=float,
            copy=True,
        )
        for table in tables
    ]

    return [
        clean_array(
            values[0].flatten()
        ),
        clean_array(
            values[1][
                np.triu_indices(
                    14,
                    k=1,
                )
            ]
        ),
        clean_array(
            values[2].flatten()
        ),
    ]


def load_mcad(expected_names):
    df = pd.read_excel(
        EXCEL_PATH,
        sheet_name=SHEET_NAME,
        dtype=str,
        keep_default_na=False,
    )

    df.columns = (
        df.columns
        .astype(str)
        .str.strip()
    )

    required = [
        "sub",
        "Group",
        "Age",
        "Gender",
    ]

    if not set(required).issubset(
        df.columns
    ):
        raise ValueError(
            "量表缺列："
            f"{set(required) - set(df.columns)}"
        )

    for column in required:
        df[column] = (
            df[column].str.strip()
        )

    df["subject_id"] = (
        df["sub"].str.replace(
            r"(?i)\.csv$",
            "",
            regex=True,
        )
    )

    if (
        df["subject_id"].eq("").any()
        or df["subject_id"].str.contains(
            r'[<>:"/\\|?*]',
            regex=True,
        ).any()
    ):
        raise ValueError(
            "sub存在空值或不合法字符。"
        )

    duplicate = (
        df["subject_id"]
        .str.casefold()
        .duplicated(False)
    )

    if duplicate.any():
        save_csv(
            df.loc[duplicate],
            OUTPUT_DIR / "重复sub.csv",
        )
        raise ValueError(
            "sub重复，已导出，请核实。"
        )

    group = pd.to_numeric(
        df["Group"],
        errors="coerce",
    )

    df["diagnosis"] = group.map({
        1: "NC",
        2: "MCI",
        3: "AD",
    })

    if df["diagnosis"].isna().any():
        raise ValueError(
            "Group应为1/2/3，不能缺失。"
        )

    age = pd.to_numeric(
        df["Age"],
        errors="coerce",
    )

    if (
        df["Age"].ne("")
        & ~np.isfinite(age)
    ).any():
        raise ValueError(
            "Age存在非数值内容。"
        )

    sex = pd.to_numeric(
        df["Gender"],
        errors="coerce",
    )

    if (
        df["Gender"].ne("")
        & ~sex.isin([1, 2])
    ).any():
        raise ValueError(
            "Gender应为男1、女2。"
        )

    df["age"] = age
    df["sex"] = sex.map({
        1: 1.0,
        2: 0.0,
    })

    df["label"] = (
        df["diagnosis"].map({
            "NC": 0,
            "MCI": 1,
            "AD": 2,
        })
    )

    arrays = [[], [], []]
    accepted = []
    missing = []
    errors = []
    missing_values = []

    for row in df.itertuples(
        index=False
    ):
        absent = [
            str(
                MCAD_FEATURE_ROOT
                / sub
                / (row.subject_id + ".csv")
            )
            for sub in SUBDIRS
            if not (
                MCAD_FEATURE_ROOT
                / sub
                / (row.subject_id + ".csv")
            ).is_file()
        ]

        if absent:
            missing.append({
                "subject_id": row.subject_id,
                "diagnosis": row.diagnosis,
                "missing_paths": "；".join(absent),
            })
            continue

        try:
            features = read_features(
                MCAD_FEATURE_ROOT,
                row.subject_id,
                expected_names,
            )

        except (
            ValueError,
            TypeError,
            OSError,
        ) as exc:
            errors.append({
                "subject_id": row.subject_id,
                "reason": str(exc),
            })
            continue

        for destination, feature in zip(
            arrays,
            features,
        ):
            destination.append(feature)

        accepted.append({
            "subject_id": row.subject_id,
            "diagnosis": row.diagnosis,
            "label": row.label,
            "age": row.age,
            "sex": row.sex,
        })

        missing_values.append({
            "subject_id": row.subject_id,
            **{
                key + "_missing": int(
                    np.isnan(feature).sum()
                )
                for key, feature in zip(
                    KEYS,
                    features,
                )
            },
            "age_missing": bool(
                pd.isna(row.age)
            ),
            "sex_missing": bool(
                pd.isna(row.sex)
            ),
        })

    save_csv(
        pd.DataFrame(
            missing,
            columns=[
                "subject_id",
                "diagnosis",
                "missing_paths",
            ],
        ),
        OUTPUT_DIR / "缺少特征文件.csv",
    )

    save_csv(
        pd.DataFrame(
            errors,
            columns=[
                "subject_id",
                "reason",
            ],
        ),
        OUTPUT_DIR / "特征异常.csv",
    )

    if errors:
        raise ValueError(
            "特征格式异常，已停止，"
            "请查看特征异常.csv。"
        )

    if not accepted:
        raise ValueError(
            "没有三模态完整的MCAD患者。"
        )

    info = pd.DataFrame(accepted)

    if set(
        info["diagnosis"]
    ) != {"NC", "MCI", "AD"}:
        raise ValueError(
            "纳入队列未包含完整的"
            "NC/MCI/AD三类。"
        )

    X = [
        np.asarray(a, dtype=float)
        for a in arrays
    ]

    cov = clean_array(
        info[["age", "sex"]].to_numpy()
    )

    save_csv(
        info,
        OUTPUT_DIR / "外部验证纳入队列.csv",
    )

    save_csv(
        pd.DataFrame(missing_values),
        OUTPUT_DIR / "缺失值报告.csv",
    )

    log(f"\n量表人数：{len(df)}")
    log(f"缺少文件跳过：{len(missing)}")
    log(f"最终纳入：{len(info)}")
    log(
        info["diagnosis"]
        .value_counts()
        .to_string()
    )

    return info, X, cov


# ============================================================
# 5. 性能指标与置信区间
# ============================================================

def calculate_metrics(
    y,
    probability,
    threshold,
):
    predicted = probability >= threshold

    tn = int(np.sum(
        (y == 0) & ~predicted
    ))
    fp = int(np.sum(
        (y == 0) & predicted
    ))
    fn = int(np.sum(
        (y == 1) & ~predicted
    ))
    tp = int(np.sum(
        (y == 1) & predicted
    ))

    def divide(a, b):
        return (
            float(a / b)
            if b
            else np.nan
        )

    return {
        "N": len(y),
        "N_positive": int((y == 1).sum()),
        "N_negative": int((y == 0).sum()),
        "AUC": float(
            roc_auc_score(y, probability)
        ),
        "ACC": divide(tp + tn, len(y)),
        "SEN": divide(tp, tp + fn),
        "SPE": divide(tn, tn + fp),
        "PPV": divide(tp, tp + fp),
        "NPV": divide(tn, tn + fn),
        "F1": divide(
            2 * tp,
            2 * tp + fp + fn,
        ),
        "Brier": float(
            np.mean((probability - y) ** 2)
        ),
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
    }


def bootstrap_ci(
    y,
    probability,
    threshold,
    seed,
):
    rng = np.random.default_rng(seed)

    groups = [
        np.flatnonzero(y == v)
        for v in [0, 1]
    ]

    keys = [
        "AUC",
        "ACC",
        "SEN",
        "SPE",
        "PPV",
        "NPV",
        "F1",
        "Brier",
    ]

    samples = {
        key: []
        for key in keys
    }

    for _ in range(BOOTSTRAPS):
        index = np.concatenate([
            rng.choice(
                group,
                len(group),
                replace=True,
            )
            for group in groups
        ])

        result = calculate_metrics(
            y[index],
            probability[index],
            threshold,
        )

        for key in keys:
            samples[key].append(
                result[key]
            )

    result = {}

    for key, values in samples.items():
        values = np.asarray(values)
        values = values[
            np.isfinite(values)
        ]

        low, high = (
            np.percentile(
                values,
                [2.5, 97.5],
            )
            if len(values)
            else [np.nan, np.nan]
        )

        result[key + "_CI_low"] = float(low)
        result[key + "_CI_high"] = float(high)
        result[key + "_CI_valid"] = len(values)

    return result


# ============================================================
# 6. 分类绘图
# 与第二份代码保持相同布局和颜色
# ============================================================

def plot_classification(packs):
    fig, axes = plt.subplots(
        2,
        3,
        figsize=(16, 9),
    )

    for col, pack in enumerate(packs):
        y = pack["y"]
        probability = (
            pack["probabilities"]["stacking"]
        )
        met = pack["metrics"]["stacking"]

        ax = axes[0, col]

        fpr, tpr, _ = roc_curve(
            y,
            probability,
        )

        ax.plot(
            fpr,
            tpr,
            color="#e74c3c",
            lw=2.5,
            label=(
                f"AUC={met['AUC']:.3f}\n"
                f"95% CI: {met['AUC_CI_low']:.3f}"
                f"–{met['AUC_CI_high']:.3f}"
            ),
        )

        ax.plot(
            [0, 1],
            [0, 1],
            "--",
            color="gray",
            lw=1,
        )

        ax.set(
            xlim=(0, 1),
            ylim=(0, 1.02),
            xlabel="False Positive Rate",
            ylabel="True Positive Rate",
            title=f"{pack['title']} (N={len(y)})",
        )

        ax.legend(
            loc="lower right",
            frameon=False,
            fontsize=9,
        )
        ax.grid(alpha=0.15)

        ax = axes[1, col]

        cm = np.array([
            [met["TN"], met["FP"]],
            [met["FN"], met["TP"]],
        ])

        image = ax.imshow(
            cm,
            cmap="Blues",
            vmin=0,
        )

        cb = fig.colorbar(
            image,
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

        labels = [
            pack["negative_name"],
            pack["positive_name"],
        ]

        ax.set_xticks(
            [0, 1],
            labels=labels,
        )
        ax.set_yticks(
            [0, 1],
            labels=labels,
        )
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

        ax.set_title(
            f"ACC={met['ACC']:.3f}  "
            f"SEN={met['SEN']:.3f}  "
            f"SPE={met['SPE']:.3f}"
        )

    fig.suptitle(
        "Cingulate Cortex Stacking\n"
        "MCAD External Validation",
        fontsize=17,
    )

    fig.tight_layout(
        rect=[0, 0, 1, 0.92],
        h_pad=3,
    )

    save_figure(
        fig,
        OUTPUT_DIR / "figures" / "classification",
    )

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(19, 5.8),
    )

    for ax, pack in zip(axes, packs):
        for key in [*KEYS, "stacking"]:
            met = pack["metrics"][key]

            fpr, tpr, _ = roc_curve(
                pack["y"],
                pack["probabilities"][key],
            )

            ax.plot(
                fpr,
                tpr,
                color=COLORS[key],
                lw=(
                    2.6
                    if key == "stacking"
                    else 1.9
                ),
                ls=(
                    "--"
                    if key == "stacking"
                    else "-"
                ),
                label=(
                    f"{MODEL_NAMES[key]}: "
                    f"{met['AUC']:.3f} "
                    f"[{met['AUC_CI_low']:.3f}, "
                    f"{met['AUC_CI_high']:.3f}]"
                ),
            )

        ax.plot(
            [0, 1],
            [0, 1],
            "--",
            color="0.65",
            lw=1,
        )

        ax.set(
            xlim=(0, 1),
            ylim=(0, 1.02),
            xlabel="1 - Specificity",
            ylabel="Sensitivity",
            title=pack["title"],
        )

        ax.legend(
            loc="lower right",
            fontsize=8,
            frameon=False,
        )

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(alpha=0.12)

    fig.suptitle(
        "MCAD: Single-source SVMs and Stacking",
        fontsize=16,
    )

    fig.tight_layout(
        rect=[0, 0, 1, 0.93]
    )

    save_figure(
        fig,
        OUTPUT_DIR / "figures" / "model_comparison",
    )


# ============================================================
# 7. 特征到扣带回亚区的分配
# ============================================================

def feature_region_allocation(
    modality,
    feature_index,
):
    if modality == "rad":
        return [
            (feature_index // 47, 1.0)
        ]

    if modality == "inter":
        return [
            (feature_index // 232, 1.0)
        ]

    rows, cols = np.triu_indices(
        14,
        k=1,
    )

    return [
        (int(rows[feature_index]), 0.5),
        (int(cols[feature_index]), 0.5),
    ]


# ============================================================
# 8. 脑区百分比绘图
# ============================================================

def plot_region_percent(
    regions,
    title,
    output_stem,
    dataset,
):
    from matplotlib.ticker import PercentFormatter

    table = regions.copy()

    required = {
        "region",
        "contribution",
    }

    if not required.issubset(table.columns):
        raise ValueError(
            "脑区表缺少列："
            f"{required - set(table.columns)}"
        )

    table["region"] = (
        table["region"]
        .astype(str)
        .str.strip()
    )

    expected_regions = {
        f"R{number}_{hemisphere}"
        for number in range(1, 8)
        for hemisphere in ["L", "R"]
    }

    if (
        len(table) != 14
        or table["region"].duplicated().any()
        or set(table["region"]) != expected_regions
    ):
        raise ValueError(
            "脑区编码应完整且唯一："
            "R1_L、R1_R……R7_L、R7_R。"
        )

    contribution = pd.to_numeric(
        table["contribution"],
        errors="coerce",
    ).to_numpy(dtype=float)

    if (
        not np.isfinite(contribution).all()
        or (contribution < 0).any()
    ):
        raise ValueError(
            "脑区贡献存在缺失、非数值或负值。"
        )

    total = float(contribution.sum())

    if total <= 0:
        raise ValueError(
            "脑区总贡献为0，"
            "无法计算有意义的百分比。"
        )

    table["percent"] = (
        contribution / total * 100.0
    )

    table = table.sort_values(
        "percent",
        ascending=False,
        kind="stable",
    ).reset_index(drop=True)

    table = table.drop(
        columns=["rank"],
        errors="ignore",
    )

    table.insert(
        0,
        "rank",
        np.arange(1, 15),
    )

    bna_map = {
        f"R{i // 2 + 1}_{'L' if i % 2 == 0 else 'R'}":
            175 + i
        for i in range(14)
    }

    table["BNA_ID"] = (
        table["region"].map(bna_map)
    )

    if not np.isclose(
        table["percent"].sum(),
        100.0,
    ):
        raise AssertionError(
            "脑区百分比合计不为100%。"
        )

    output_stem = Path(output_stem)
    output_stem.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    save_csv(
        table,
        output_stem.with_suffix(".csv"),
    )

    fig, ax = plt.subplots(
        figsize=(11, 8)
    )

    positions = np.arange(14)
    percentages = table["percent"].to_numpy()

    region_color = (
        "#440154"
        if dataset == "Original internal test data"
        else "#FDE725"
    )

    ax.barh(
        positions,
        percentages,
        color=region_color,
        height=0.72,
    )

    ax.set_yticks(
        positions,
        labels=table["region"].tolist(),
    )
    ax.invert_yaxis()

    maximum = float(
        percentages.max()
    )
    text_offset = maximum * 0.015

    for position, percentage in zip(
        positions,
        percentages,
    ):
        ax.text(
            percentage + text_offset,
            position,
            f"{percentage:.1f}%",
            ha="left",
            va="center",
            fontsize=11,
        )

    ax.set_xlim(
        0,
        maximum * 1.22,
    )
    ax.xaxis.set_major_formatter(
        PercentFormatter(
            xmax=100,
            decimals=0,
        )
    )

    ax.set_xlabel(
        "Regional contribution (%)",
        fontsize=13,
    )
    ax.set_ylabel(
        "Cingulate region",
        fontsize=13,
    )
    ax.set_title(
        "Cingulate region contribution ranking: "
        f"{title}\n{dataset}",
        fontsize=15,
    )

    ax.grid(
        axis="x",
        alpha=0.15,
    )
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.text(
        0.5,
        0.015,
        "All final-selected imaging features; "
        "covariates excluded; "
        "total across 14 regions = 100%",
        ha="center",
        fontsize=9,
    )

    fig.tight_layout(
        rect=[0, 0.045, 1, 1]
    )

    save_figure(
        fig,
        output_stem,
    )

    log(
        f"\n{dataset}：{title}脑区百分比"
    )
    log(
        table[
            ["rank", "region", "BNA_ID", "percent"]
        ].to_string(
            index=False,
            formatters={
                "percent": lambda x: f"{x:.2f}%"
            },
        )
    )

    return table


# ============================================================
# 9. SHAP绘图
# ============================================================

def plot_shap_outputs(
    folder,
    title,
    values,
    raw_values,
    feature_names,
    n_imaging,
    feature_table,
    reference_logit,
    predicted_logits,
    subject_ids,
    y,
    probabilities,
):
    importance = np.abs(
        values
    ).mean(axis=0)

    order = np.argsort(
        -importance[:n_imaging],
        kind="stable",
    )
    top = order[:SHAP_TOP_N]

    # 特征重要性条形图。
    fig, ax = plt.subplots(
        figsize=(
            13,
            max(5, 0.36 * len(top) + 1.5),
        )
    )

    ax.barh(
        np.arange(len(top)),
        importance[top],
        color="#72CC50",
    )

    ax.set_yticks(
        np.arange(len(top)),
        labels=[
            feature_names[j]
            for j in top
        ],
    )
    ax.invert_yaxis()
    ax.set_xlabel(
        "Mean |SHAP| (final-model log-odds)"
    )
    ax.set_title(
        f"{title}: selected imaging features"
    )

    fig.tight_layout()
    save_figure(
        fig,
        folder / "SHAP_feature_importance",
    )

    # SHAP汇总散点图。
    fig, ax = plt.subplots(
        figsize=(
            13,
            max(5, 0.36 * len(top) + 1.5),
        )
    )

    rng = np.random.default_rng(
        SHAP_SEED
    )

    for position, j in enumerate(
        top[::-1]
    ):
        lo = (
            feature_table.iloc[j]["training_p05"]
        )
        hi = (
            feature_table.iloc[j]["training_p95"]
        )

        if not np.isfinite(lo):
            lo = 0.0

        if (
            not np.isfinite(hi)
            or hi <= lo
        ):
            hi = lo + 1.0

        color_values = raw_values[:, j]

        color_values = np.where(
            np.isfinite(color_values),
            np.clip(
                (color_values - lo) / (hi - lo),
                0,
                1,
            ),
            0.5,
        )

        ax.scatter(
            values[:, j],
            position + rng.normal(
                0,
                0.08,
                len(values),
            ),
            c=color_values,
            cmap="coolwarm",
            vmin=0,
            vmax=1,
            s=13,
            alpha=0.7,
            linewidths=0,
        )

    ax.axvline(
        0,
        color="gray",
        lw=1,
    )

    ax.set_yticks(
        np.arange(len(top)),
        labels=[
            feature_names[j]
            for j in top[::-1]
        ],
    )
    ax.set_xlabel(
        "SHAP value (final-model log-odds)"
    )
    ax.set_title(
        f"{title}: SHAP summary"
    )

    scalar = plt.cm.ScalarMappable(
        norm=plt.Normalize(0, 1),
        cmap="coolwarm",
    )

    cb = fig.colorbar(
        scalar,
        ax=ax,
        fraction=0.025,
        pad=0.02,
    )
    cb.set_ticks(
        [0, 1],
        labels=["Low", "High"],
    )
    cb.set_label(
        "Feature value relative to training range"
    )

    fig.tight_layout()
    save_figure(
        fig,
        folder / "SHAP_summary",
    )

    # 14个扣带回亚区贡献。
    region_scores = np.zeros(14)
    feature_counts = np.zeros(
        14,
        dtype=int,
    )

    for j, row in feature_table.iterrows():
        assignments = feature_region_allocation(
            row["modality"],
            int(row["feature_index"]),
        )

        for region, weight in assignments:
            region_scores[region] += (
                importance[j] * weight
            )
            feature_counts[region] += 1

    total = float(
        region_scores.sum()
    )

    regions = pd.DataFrame({
        "BNA_ID": np.arange(175, 189),
        "region": [
            f"R{i // 2 + 1}_{'L' if i % 2 == 0 else 'R'}"
            for i in range(14)
        ],
        "hemisphere": [
            "L" if i % 2 == 0 else "R"
            for i in range(14)
        ],
        "contribution": region_scores,
        "percent": (
            100 * region_scores / total
            if total > 0
            else np.zeros(14)
        ),
        "selected_features_touching_region":
            feature_counts,
    }).sort_values(
        "contribution",
        ascending=False,
        kind="stable",
    ).reset_index(drop=True)

    regions.insert(
        0,
        "rank",
        np.arange(1, 15),
    )

    save_csv(
        regions,
        folder / "cingulate_14_region_contribution.csv",
    )

    log(
        f"\n{title}：扣带回14亚区贡献排名"
    )
    log(regions.to_string(index=False))
    log(
        "脑区贡献：特征mean(|SHAP|)"
        "按归属分配后的总和。"
        "内部边两端各50%；"
        "外部边全部归扣带回端。"
    )

    regions = plot_region_percent(
        regions,
        title,
        folder / "SHAP_cingulate_regions_percent",
        "MCAD external validation",
    )

    # 个体解释：
    # 优先选正确阳性，概率最接近组内中位数者。
    threshold = float(
        feature_table.attrs["threshold"]
    )

    candidates = np.flatnonzero(
        (y == 1)
        & (probabilities >= threshold)
    )

    if not len(candidates):
        candidates = np.arange(len(y))

    median_probability = np.median(
        probabilities[candidates]
    )

    person = candidates[
        np.argmin(
            np.abs(
                probabilities[candidates]
                - median_probability
            )
        )
    ]

    local = values[person]

    local_order = np.argsort(
        -np.abs(local),
        kind="stable",
    )

    top_local = local_order[:SHAP_TOP_N]
    remaining = local_order[SHAP_TOP_N:]

    labels = [
        feature_names[j]
        for j in top_local
    ]
    contributions = (
        local[top_local].tolist()
    )

    if len(remaining):
        labels.append(
            "Remaining contributions (net)"
        )
        contributions.append(
            float(local[remaining].sum())
        )

    contributions = np.asarray(
        contributions
    )

    fig, ax = plt.subplots(
        figsize=(
            13,
            max(5, len(labels) * 0.35 + 2),
        )
    )

    ax.barh(
        np.arange(len(labels)),
        contributions,
        color=np.where(
            contributions >= 0,
            "#d95f5f",
            "#3182bd",
        ),
    )

    ax.set_yticks(
        np.arange(len(labels)),
        labels=labels,
    )
    ax.invert_yaxis()
    ax.axvline(
        0,
        color="gray",
        lw=1,
    )
    ax.set_xlabel(
        "Contribution to final-model log-odds"
    )
    ax.set_title(
        f"{title}: {subject_ids[person]}\n"
        f"Probability={probabilities[person]:.3f}; "
        f"baseline log-odds={reference_logit:.3f}; "
        f"predicted log-odds={predicted_logits[person]:.3f}"
    )

    fig.tight_layout()
    save_figure(
        fig,
        folder / "SHAP_individual",
    )

    save_csv(
        pd.DataFrame({
            "feature": feature_names,
            "SHAP": local,
            "abs_SHAP": np.abs(local),
        }).sort_values(
            "abs_SHAP",
            ascending=False,
        ),
        folder / "SHAP_individual_all_contributions.csv",
    )

    return regions


# ============================================================
# 10. 官方PermutationExplainer
# 解释new_day完整预测链，使用原训练集参考
# ============================================================

def explain_task(
    pack,
    r,
    model_hash,
):
    import shap
    class StrictIndependentMasker(shap.maskers.Independent):
        """
        只有完全相等才认为特征未变化。
        避免把接近参考值的特征直接跳过。
        """
        def invariants(self, x):
            x = np.asarray(x, dtype=float)

            if x.shape != self.data.shape[1:]:
                raise ValueError(
                    "SHAP输入与参考向量维数不一致。"
                )

            return (
                np.equal(self.data, x)
                | (
                    np.isnan(self.data)
                    & np.isnan(x)
                )
            )

    folder = (
        OUTPUT_DIR
        / pack["task"]
        / "shap"
    )
    checkpoints = folder / "checkpoints"

    checkpoints.mkdir(
        parents=True,
        exist_ok=True,
    )

    locations = [
        np.flatnonzero(s)
        for s in r["supports"]
    ]

    cuts = np.r_[
        0,
        np.cumsum([
            len(a)
            for a in locations
        ]),
    ]

    nimg = int(cuts[-1])

    if nimg == 0:
        raise ValueError(
            "三个来源均无入选影像特征，"
            "无法绘制影像贡献排名。"
        )

    names = [
        f"{key}: {r['names'][m][j]}"
        for m, key in enumerate(KEYS)
        for j in locations[m]
    ] + [
        "Covariate: Age",
        "Covariate: Sex",
    ]

    refs = [
        median_vector(X)
        for X in r["Xtrain"]
    ]

    reference = np.concatenate(
        [
            refs[m][locations[m]]
            for m in range(3)
        ] + [
            median_vector(r["cov_train"])
        ]
    )

    raw = np.column_stack(
        [
            pack["X"][m][:, locations[m]]
            for m in range(3)
        ] + [
            pack["cov"]
        ]
    )

    def predict_logit(Z):
        Z = np.atleast_2d(Z)
        output = []

        for start in range(
            0,
            len(Z),
            SHAP_BATCH_SIZE,
        ):
            block = Z[
                start:start + SHAP_BATCH_SIZE
            ]

            full = []

            for m in range(3):
                X = np.tile(
                    refs[m],
                    (len(block), 1),
                )

                X[:, locations[m]] = block[
                    :,
                    cuts[m]:cuts[m + 1],
                ]

                full.append(X)

            output.append(
                predict_system(
                    r,
                    full,
                    block[:, nimg:],
                )[2]
            )

        return np.concatenate(output)

    logits = pack["score"]

    if not np.allclose(
        predict_logit(raw),
        logits,
        atol=1e-7,
        rtol=1e-7,
    ):
        raise AssertionError(
            "SHAP封装不能重现实际外部评分。"
        )

    baseline = float(
        predict_logit(
            reference[None, :]
        )[0]
    )

    signature = fingerprint(
        "new_day_MCAD_official_SHAP_v1",
        model_hash,
        shap.__version__,
        reference,
        raw,
        names,
        pack["info"]["subject_id"].tolist(),
        SHAP_PERMUTATIONS,
        SHAP_BATCH_SIZE,
        SHAP_SEED,
    )

    d = len(names)

    values = np.empty(
        (len(raw), d)
    )
    bases = np.empty(len(raw))
    audit = []

    log(
        f"\n{pack['title']} SHAP："
        f"{nimg}项影像特征，"
        f"{len(raw)}人。"
    )

    for i, x in enumerate(raw):
        sid = str(
            pack["info"]
            .iloc[i]["subject_id"]
        )

        path = checkpoints / (
            hashlib.sha256(
                sid.encode()
            ).hexdigest()[:20]
            + ".npz"
        )

        tolerance = (
            SHAP_ADDITIVITY_ATOL
            + SHAP_ADDITIVITY_RTOL
            * abs(logits[i])
        )

        phi = None
        base = None

        if SHAP_RESUME and path.is_file():
            try:
                with np.load(
                    path,
                    allow_pickle=False,
                ) as old:
                    v = old["phi"]
                    b = float(old["base"])

                    valid = (
                        str(old["signature"])
                        == signature
                        and v.shape == (d,)
                        and np.isfinite(v).all()
                        and np.isfinite(b)
                        and abs(b - baseline)
                        <= tolerance
                        and abs(
                            b + v.sum() - logits[i]
                        ) <= tolerance
                    )

                    if valid:
                        phi = v.copy()
                        base = b

            except (
                ValueError,
                OSError,
                EOFError,
                KeyError,
            ):
                pass

        if phi is None:
            target_score = float(logits[i])

            if not np.isfinite(target_score):
                raise ValueError(
                    f"{sid}模型实际评分不是有限值。"
                )

            # 检查哪些值会被默认的近似相等判断跳过。
            close_only = (
                    np.isclose(
                        x,
                        reference,
                        equal_nan=True,
                    )
                    & ~(
                    np.equal(x, reference)
                    | (
                            np.isnan(x)
                            & np.isnan(reference)
                    )
            )
            )

            accepted = False
            last_details = ""

            for masker_mode in ["default", "exact"]:
                if masker_mode == "default":
                    masker = reference[None, :]

                else:
                    log(
                        f"{sid}：默认SHAP重建未通过，"
                        "改用完全相等判断重新计算。"
                    )

                    # 估计近似相等判断对预测终点的影响。
                    probe = x.copy()
                    probe[close_only] = reference[close_only]

                    probe_score = float(
                        predict_logit(
                            probe[None, :]
                        )[0]
                    )

                    log(
                        f"  接近但不完全相等的特征数："
                        f"{int(close_only.sum())}；"
                        "替换这些特征后的评分差："
                        f"{abs(probe_score - target_score):.8g}"
                    )

                    masker = StrictIndependentMasker(
                        reference[None, :],
                        max_samples=1,
                    )

                explainer = shap.PermutationExplainer(
                    predict_logit,
                    masker,
                    feature_names=names,
                    seed=SHAP_SEED + i,
                )

                explanation = explainer(
                    x[None, :],
                    max_evals=(
                            SHAP_PERMUTATIONS
                            * (2 * d + 1)
                    ),
                    batch_size=SHAP_BATCH_SIZE,
                    silent=True,
                )

                candidate_phi = np.asarray(
                    explanation.values,
                    dtype=float,
                ).reshape(-1)

                candidate_base = float(
                    np.asarray(
                        explanation.base_values
                    ).ravel()[0]
                )

                error = abs(
                    candidate_base
                    + candidate_phi.sum()
                    - target_score
                )

                base_error = abs(
                    candidate_base - baseline
                )

                valid = (
                        candidate_phi.shape == (d,)
                        and np.isfinite(candidate_phi).all()
                        and np.isfinite(candidate_base)
                        and np.isfinite(error)
                        and np.isfinite(base_error)
                        and error <= tolerance
                        and base_error <= tolerance
                )

                last_details = (
                    f"模式={masker_mode}，"
                    f"重建误差={error:.8g}，"
                    f"基线误差={base_error:.8g}，"
                    f"容差={tolerance:.8g}"
                )

                if valid:
                    phi = candidate_phi
                    base = candidate_base
                    accepted = True

                    if masker_mode == "exact":
                        log(
                            f"{sid}：完全相等模式通过；"
                            f"重建误差={error:.8g}"
                        )

                    break

            if not accepted:
                raise AssertionError(
                    f"{sid} SHAP两种模式均重建失败："
                    f"{last_details}。"
                    "请检查预测函数的重复调用一致性"
                    "及SHAP封装。"
                )

            # 通过检查后才保存，不修改SHAP贡献值。
            temporary = path.with_suffix(
                ".tmp.npz"
            )

            np.savez_compressed(
                temporary,
                signature=signature,
                phi=phi,
                base=base,
                masker_mode=masker_mode,
            )

            temporary.replace(path)

        error = abs(
            base
            + phi.sum()
            - logits[i]
        )

        if error > SHAP_ADDITIVITY_WARN:
            warnings.warn(
                f"{sid} SHAP小幅重建误差："
                f"{error:.8g}；保留原贡献。"
            )

        values[i] = phi
        bases[i] = base

        audit.append({
            "subject_id": sid,
            "baseline_log_odds": base,
            "predicted_log_odds": float(
                logits[i]
            ),
            "sum_SHAP": float(
                phi.sum()
            ),
            "reconstruction_error": float(
                error
            ),
        })

        if (
            i == 0
            or (i + 1) % 5 == 0
            or i + 1 == len(raw)
        ):
            log(
                f"  {pack['title']} SHAP "
                f"{i + 1}/{len(raw)}"
            )

    manifest = []

    for m, key in enumerate(KEYS):
        for j in locations[m]:
            train = clean_array(
                r["Xtrain"][m][:, j]
            )
            train = train[
                np.isfinite(train)
            ]

            lo, hi = (
                np.percentile(
                    train,
                    [5, 95],
                )
                if len(train)
                else (0.0, 1.0)
            )

            manifest.append({
                "feature": (
                    f"{key}: "
                    f"{r['names'][m][j]}"
                ),
                "modality": key,
                "feature_index": int(j),
                "training_p05": float(lo),
                "training_p95": float(hi),
            })

    feature_table = pd.DataFrame(
        manifest
    )
    feature_table.attrs[
        "threshold"
    ] = THRESHOLD

    importance = pd.DataFrame({
        "feature": names,
        "mean_abs_SHAP": (
            np.abs(values).mean(axis=0)
        ),
        "mean_signed_SHAP": (
            values.mean(axis=0)
        ),
    })

    save_csv(
        importance.sort_values(
            "mean_abs_SHAP",
            ascending=False,
        ),
        folder / "SHAP_all_contribution_importance.csv",
    )

    ranking = (
        importance.iloc[:nimg]
        .sort_values(
            "mean_abs_SHAP",
            ascending=False,
        )
        .reset_index(drop=True)
    )

    ranking.insert(
        0,
        "rank",
        np.arange(
            1,
            len(ranking) + 1,
        ),
    )

    save_csv(
        ranking,
        folder / "SHAP_selected_imaging_feature_ranking.csv",
    )

    save_csv(
        importance.iloc[nimg:],
        folder / "covariate_SHAP.csv",
    )

    save_csv(
        feature_table,
        folder / "selected_feature_manifest.csv",
    )

    save_csv(
        pd.DataFrame(audit),
        folder / "SHAP_additivity_check.csv",
    )

    identity = (
        pack["info"]
        .reset_index(drop=True)
    )

    save_csv(
        pd.concat([
            identity,
            pd.DataFrame(
                values,
                columns=names,
            ),
        ], axis=1),
        folder / "SHAP_values_by_subject.csv",
    )

    save_csv(
        pd.concat([
            identity[["subject_id"]],
            pd.DataFrame(
                raw,
                columns=names,
            ),
        ], axis=1),
        folder / "SHAP_feature_values.csv",
    )

    save_json(
        {
            "explainer": (
                "shap.PermutationExplainer"
            ),
            "output": "full_model_log_odds",
            "reference": (
                "original_training_column_medians"
            ),
            "prediction": (
                "five_fold_mean_probabilities"
                "_then_original_LR"
            ),
            "permutations": SHAP_PERMUTATIONS,
            "seed": SHAP_SEED,
            "n_imaging_features": nimg,
            "n_external": len(raw),
            "model_sha256": model_hash,
            "shap_version": shap.__version__,
            "signature": signature,
            "max_additivity_error": max(
                row["reconstruction_error"]
                for row in audit
            ),
            "dependency": (
                "fixed_reference_replacement; "
                "no conditional dependence model"
            ),
        },
        folder / "SHAP_method.json",
    )

    return plot_shap_outputs(
        folder,
        pack["title"],
        values,
        raw,
        names,
        nimg,
        feature_table,
        baseline,
        logits,
        identity["subject_id"].tolist(),
        pack["y"],
        pack["probabilities"]["stacking"],
    )


# ============================================================
# 11. 原内部测试集脑区贡献补图
# 仅读取已有贡献表，不重新计算原数据SHAP
# ============================================================

def export_original_region_percent():
    for task, title, *_ in TASKS:
        source = (
            MODEL_ROOT
            / task
            / "shap"
            / "cingulate_14_region_contribution_ranking.csv"
        )

        if not source.is_file():
            log(
                "跳过原数据脑区补图："
                f"尚无 {source}"
            )
            continue

        table = pd.read_csv(source)

        # new_day采用R1L，
        # 第二份图中采用R1_L。
        table["region"] = (
            table["region"].str.replace(
                r"^(R\d+)_?([LR])$",
                r"\1_\2",
                regex=True,
            )
        )

        stem = (
            OUTPUT_DIR
            / "original_data_region_percent"
            / task
            / "original_cingulate_region_percent"
        )

        plot_region_percent(
            table,
            title,
            stem,
            "Original internal test data",
        )

        stem.parent.joinpath(
            "source.txt"
        ).write_text(
            str(source),
            encoding="utf-8",
        )


# ============================================================
# 12. 主程序
# ============================================================

def main():
    if (
        BOOTSTRAPS < 1
        or SHAP_PERMUTATIONS < 1
        or SHAP_BATCH_SIZE < 1
    ):
        raise ValueError(
            "bootstrap次数、SHAP轮数"
            "和批次大小必须大于0。"
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    if SHAP_ENABLED:
        import shap

    bundles, hashes = load_models()

    first = bundles[TASKS[0][0]]

    expected_names = {
        key: first["names"][m]
        for m, key in enumerate(KEYS)
    }

    # 同一套模型和配置允许继续运行。
    # 不同模型、量表或主要配置要求使用新目录。
    run_signature = fingerprint(
        hashes,
        EXCEL_PATH.read_bytes(),
        str(MCAD_FEATURE_ROOT.resolve()),
        THRESHOLD,
        BOOTSTRAPS,
        RANDOM_STATE,
        sklearn.__version__,
    )

    guard = OUTPUT_DIR / "run_identity.json"

    if guard.is_file():
        previous = json.loads(
            guard.read_text(
                encoding="utf-8"
            )
        )

        if (
            previous["signature"]
            != run_signature
        ):
            raise ValueError(
                "输出目录属于另一套模型"
                "或配置，请修改OUTPUT_DIR"
                "为新目录。"
            )

    elif any(OUTPUT_DIR.iterdir()):
        raise ValueError(
            "输出目录非空且没有运行标识，"
            "请使用新目录。"
        )

    save_json(
        {
            "signature": run_signature,
            "model_sha256": hashes,
        },
        guard,
    )

    info, X, cov = load_mcad(
        expected_names
    )

    # 编号交集为辅助检查，
    # 不能代替跨队列真实患者身份核对。
    development_ids = set()

    for r in bundles.values():
        for key in [
            "train_info",
            "test_info",
        ]:
            development_ids.update(
                r[key]["subject_id"]
                .astype(str)
                .str.casefold()
            )

    overlap = (
        info["subject_id"]
        .str.casefold()
        .isin(development_ids)
    )

    if overlap.any():
        save_csv(
            info.loc[overlap],
            OUTPUT_DIR / "potential_patient_overlap.csv",
        )

        raise ValueError(
            "MCAD编号与开发队列重合，"
            "请先核实"
            "potential_patient_overlap.csv。"
        )

    log(
        "编号交集检查通过；"
        "不同编号不能证明患者身份独立。"
    )

    summary = []
    packs = []

    for ti, config in enumerate(TASKS):
        (
            task,
            title,
            pos,
            neg,
            pos_name,
            neg_name,
        ) = config

        mask = (
            info["label"]
            .isin([pos, neg])
            .to_numpy()
        )

        current = (
            info.loc[mask]
            .reset_index(drop=True)
        )

        y = (
            current["label"].to_numpy()
            == pos
        ).astype(int)

        if np.unique(y).size != 2:
            raise ValueError(
                f"{task}外部数据不足两类。"
            )

        task_X = [
            a[mask]
            for a in X
        ]
        task_cov = cov[mask]

        base, p, score = predict_system(
            bundles[task],
            task_X,
            task_cov,
        )

        probs = {
            key: base[:, m]
            for m, key in enumerate(KEYS)
        }
        probs["stacking"] = p

        folder = OUTPUT_DIR / task
        folder.mkdir(exist_ok=True)

        out = current.copy()

        out["y_true"] = y
        out["y_pred"] = (
            p >= THRESHOLD
        ).astype(int)

        out["positive_diagnosis"] = pos_name
        out["negative_diagnosis"] = neg_name

        out["stacking_probability"] = p
        out["stacking_score_log_odds"] = score

        out["classification"] = np.select(
            [
                (y == 1) & (p >= THRESHOLD),
                (y == 0) & (p < THRESHOLD),
                (y == 0) & (p >= THRESHOLD),
            ],
            ["TP", "TN", "FP"],
            default="FN",
        )

        for key in KEYS:
            out[
                key + "_mean_probability"
            ] = probs[key]

        save_csv(
            out,
            folder / "external_predictions.csv",
        )

        task_metrics = {}

        for mi, key in enumerate([
            *KEYS,
            "stacking",
        ]):
            met = {
                "task": task,
                "model": key,
                "threshold": THRESHOLD,
                **calculate_metrics(
                    y,
                    probs[key],
                    THRESHOLD,
                ),
                **bootstrap_ci(
                    y,
                    probs[key],
                    THRESHOLD,
                    RANDOM_STATE
                    + ti * 100
                    + mi,
                ),
            }

            task_metrics[key] = met
            summary.append(met)

            fpr, tpr, thresholds = roc_curve(
                y,
                probs[key],
            )

            save_csv(
                pd.DataFrame({
                    "FPR": fpr,
                    "TPR": tpr,
                    "threshold": thresholds,
                }),
                folder / f"{key}_ROC_points.csv",
            )

            log(
                f"{title} / {MODEL_NAMES[key]}："
                f"AUC={met['AUC']:.4f}，"
                f"ACC={met['ACC']:.4f}，"
                f"SEN={met['SEN']:.4f}，"
                f"SPE={met['SPE']:.4f}"
            )

        save_csv(
            pd.DataFrame(
                task_metrics.values()
            ),
            folder / "external_metrics.csv",
        )

        packs.append({
            "task": task,
            "title": title,
            "positive_name": pos_name,
            "negative_name": neg_name,
            "info": current,
            "y": y,
            "X": task_X,
            "cov": task_cov,
            "score": score,
            "probabilities": probs,
            "metrics": task_metrics,
        })

    # 分类和性能图先保存，
    # 后面再运行耗时SHAP。
    save_csv(
        pd.DataFrame(summary),
        OUTPUT_DIR / "all_tasks_external_metrics.csv",
    )

    plot_classification(packs)

    save_json(
        {
            "model_root": str(MODEL_ROOT),
            "model_sha256": hashes,
            "clinical_file": str(EXCEL_PATH),
            "feature_root": str(MCAD_FEATURE_ROOT),
            "threshold": THRESHOLD,
            "bootstrap_repeats": BOOTSTRAPS,
            "sklearn_version": sklearn.__version__,
            "fitting_on_MCAD": False,
            "SHAP_enabled": SHAP_ENABLED,
            "SHAP_permutations": SHAP_PERMUTATIONS,
            "group_mapping": {
                "1": "NC",
                "2": "MCI",
                "3": "AD",
            },
            "gender_mapping": {
                "1": "male -> 1",
                "2": "female -> 0",
            },
        },
        OUTPUT_DIR / "运行配置.json",
    )

    failures = []
    all_regions = []

    try:
        export_original_region_percent()

    except Exception:
        (
            OUTPUT_DIR
            / "original_region_plot_error.log"
        ).write_text(
            traceback.format_exc(),
            encoding="utf-8",
        )

        failures.append({
            "task": "original",
            "module": "region_plot",
        })

    if SHAP_ENABLED:
        for pack in packs:
            try:
                regions = explain_task(
                    pack,
                    bundles[pack["task"]],
                    hashes[pack["task"]],
                )

                regions.insert(
                    0,
                    "task",
                    pack["task"],
                )

                all_regions.append(
                    regions
                )

            except Exception:
                path = (
                    OUTPUT_DIR
                    / pack["task"]
                    / "SHAP_error.log"
                )

                path.write_text(
                    traceback.format_exc(),
                    encoding="utf-8",
                )

                log(
                    f"{pack['title']} SHAP失败，"
                    f"查看：{path}"
                )

                failures.append({
                    "task": pack["task"],
                    "module": "SHAP",
                })

    if all_regions:
        save_csv(
            pd.concat(
                all_regions,
                ignore_index=True,
            ),
            OUTPUT_DIR / "all_tasks_cingulate_region_contribution.csv",
        )

    save_csv(
        pd.DataFrame(
            failures,
            columns=[
                "task",
                "module",
            ],
        ),
        OUTPUT_DIR / "module_failures.csv",
    )

    if failures:
        raise RuntimeError(
            "部分附加分析失败，"
            "分类结果已保存；查看"
            "module_failures.csv"
            "及对应日志。"
        )

    log(
        f"\n全部完成。结果：{OUTPUT_DIR}"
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
            / "运行错误.log"
        ).write_text(
            traceback.format_exc(),
            encoding="utf-8",
        )

        raise

    finally:
        if (
            OUTPUT_DIR.is_dir()
            and TEXT_LOG
        ):
            (
                OUTPUT_DIR
                / "控制台结果.txt"
            ).write_text(
                "\n".join(TEXT_LOG),
                encoding="utf-8",
            )