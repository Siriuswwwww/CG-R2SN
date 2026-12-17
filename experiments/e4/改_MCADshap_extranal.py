# -*- coding: utf-8 -*-
"""
MCAD完整外部验证 + SHAP解释

依赖：
numpy pandas openpyxl scikit-learn joblib matplotlib

输入：
1. 原训练模型 stacking_bundle.joblib
2. 原训练患者划分 patient_split.csv
3. 原训练三类特征（仅用于SHAP参考）
4. MCAD量表及三类特征

不依赖任何既往外部验证输出。
不重新训练、筛选特征、拟合标准化器或调整分类阈值。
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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from sklearn.metrics import roc_auc_score, roc_curve


# ==================== 1. 配置 ====================

MODEL_ROOT = Path(
    r"example/project\result\e3\10.23"
    r"\result_1_full_SHAP_20261023"
)

# 原训练数据：
# 例如 DATA_ROOT/T2/T2_CG/radiomics/site2_sub001.csv
DEVELOPMENT_FEATURE_ROOT = Path(
    r"example/data\data_clean\R2SN"
)

EXCEL_PATH = Path(
    r"example/data\data_nii\MCAD_info_809_fmriprep_withTIV.xlsx"
)
SHEET_NAME = "Sheet1"

MCAD_FEATURE_ROOT = Path(
    r"example/data\data_clean\MCAD\CG"
)

# 使用新目录或空目录。
OUTPUT_DIR = Path(
    r"example/project\result\e4\MCAD_external_result_6"
)

BOOTSTRAPS = 2000
RANDOM_STATE = 42

SHAP_ENABLED = True

# 每轮正、反两条置换路径。
# 这是解释精度参数，不是模型调参。
SHAP_PERMUTATIONS = 10
SHAP_BATCH_SIZE = 128
SHAP_TOP_N = 10
SHAP_SEED = 2026

# 确认MCAD患者与原开发队列没有重叠后，再设为True。
PATIENT_INDEPENDENCE_CONFIRMED = False

KEYS = ["rad", "intra", "inter"]
SUBDIRS = ["radiomics", "CG_R2SN", "other_R2SN"]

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

# BNA 175–188，按原训练数据的行序。
REGION_CODES = [
    "A23d", "A24rv", "A32p", "A23v",
    "A24cd", "A23c", "A32sg",
]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 11,
    "axes.unicode_minus": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

TEXT_LOG = []


def log(text=""):
    text = str(text)
    print(text, flush=True)
    TEXT_LOG.append(text)


def save_csv(df, path):
    df.to_csv(path, index=False, encoding="utf-8-sig")


def save_figure(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    for extension in ["png", "pdf"]:
        fig.savefig(
            path.with_suffix("." + extension),
            dpi=300,
            bbox_inches="tight",
            facecolor="white",
        )
    plt.close(fig)


def clean_array(values):
    values = np.array(values, dtype=float, copy=True)
    values[~np.isfinite(values)] = np.nan
    return values


def positive_probability(model, X):
    columns = np.flatnonzero(
        np.asarray(model.classes_) == 1
    )
    if len(columns) != 1:
        raise ValueError("模型阳性类别1不明确。")

    probability = model.predict_proba(X)[:, columns[0]]

    if (
        not np.isfinite(probability).all()
        or ((probability < 0) | (probability > 1)).any()
    ):
        raise ValueError("模型概率异常。")

    return probability


# ==================== 2. 冻结模型 ====================

def load_models():
    bundles, fingerprints = {}, {}

    required = {
        "base_pipelines", "meta_pipeline",
        "modality_keys", "feature_names",
        "use_covariates", "covariate_names",
        "positive_label", "negative_label",
        "decision_threshold", "sklearn_version",
    }

    for task, _, positive, negative, _, _ in TASKS:
        path = (
            MODEL_ROOT / task
            / "models" / "stacking_bundle.joblib"
        )
        if not path.is_file():
            raise FileNotFoundError(f"缺少原模型：{path}")

        # 只加载自己训练、来源可信的模型。
        bundle = joblib.load(path)

        if not required.issubset(bundle):
            raise ValueError(f"{task}模型包字段不完整。")

        if bundle["sklearn_version"] != sklearn.__version__:
            raise RuntimeError(
                f"训练sklearn={bundle['sklearn_version']}，"
                f"当前={sklearn.__version__}，请使用相同环境。"
            )

        if list(bundle["modality_keys"]) != KEYS:
            raise ValueError(f"{task}模态顺序异常。")

        if (
            bundle["positive_label"],
            bundle["negative_label"],
        ) != (positive, negative):
            raise ValueError(f"{task}类别方向异常。")

        expected_covariates = (
            ["age", "sex"]
            if bundle["use_covariates"] else []
        )
        if list(bundle["covariate_names"]) != expected_covariates:
            raise ValueError(f"{task}协变量定义异常。")

        for key, dimension in zip(KEYS, [658, 91, 3248]):
            if len(bundle["feature_names"][key]) != dimension:
                raise ValueError(f"{task}/{key}特征数量异常。")

        if not 0 < float(bundle["decision_threshold"]) < 1:
            raise ValueError(f"{task}阈值异常。")

        bundles[task] = bundle
        fingerprints[task] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()

        counts = {
            key: int(
                bundle["base_pipelines"][key]
                .named_steps["select"]
                .get_support().sum()
            )
            for key in KEYS
        }
        log(
            f"{task}：入选特征={counts}，"
            f"年龄性别={bundle['use_covariates']}"
        )

    reference = bundles[TASKS[0][0]]["feature_names"]
    for task, bundle in bundles.items():
        for key in KEYS:
            if list(bundle["feature_names"][key]) != list(reference[key]):
                raise ValueError(
                    f"{task}/{key}原始特征顺序不一致。"
                )

    return bundles, fingerprints


# ==================== 3. 通用特征读取 ====================

def read_features(root, subject_id, expected_names):
    paths = [
        root / sub / (subject_id + ".csv")
        for sub in SUBDIRS
    ]

    tables = [
        pd.read_csv(paths[0]),
        pd.read_csv(paths[1], header=None),
        pd.read_csv(paths[2], index_col=0),
    ]

    for table, shape, path in zip(
        tables,
        [(14, 47), (14, 14), (14, 232)],
        paths,
    ):
        if table.shape != shape:
            raise ValueError(
                f"{path}形状{table.shape}，期望{shape}"
            )

    others = np.setdiff1d(
        np.arange(1, 247), np.arange(175, 189)
    )
    if list(tables[2].index.astype(str)) != [
        str(i) for i in range(175, 189)
    ]:
        raise ValueError(f"{subject_id}外部网络行标签异常。")

    if list(tables[2].columns.astype(str)) != [
        str(i) for i in others
    ]:
        raise ValueError(f"{subject_id}外部网络列标签异常。")

    names = {key: [] for key in KEYS}
    for i in range(14):
        hemi = "L" if i % 2 == 0 else "R"
        region = i // 2 + 1

        names["rad"].extend(
            f"Rad_R{region}_{hemi}_{column}"
            for column in tables[0].columns
        )

        for j in range(i + 1, 14):
            target_hemi = "L" if j % 2 == 0 else "R"
            names["intra"].append(
                f"Intra_R{region}{hemi}-"
                f"R{j // 2 + 1}{target_hemi}"
            )

        names["inter"].extend(
            f"Inter_R{region}{hemi}_{column}"
            for column in tables[2].columns
        )

    for key in KEYS:
        if names[key] != list(expected_names[key]):
            raise ValueError(
                f"{subject_id}/{key}特征名称或顺序不一致。"
            )

    values = [
        table.to_numpy(dtype=float, copy=True)
        for table in tables
    ]
    return [
        clean_array(values[0].flatten()),
        clean_array(values[1][np.triu_indices(14, k=1)]),
        clean_array(values[2].flatten()),
    ]


# ==================== 4. MCAD数据 ====================

def load_mcad(expected_names):
    df = pd.read_excel(
        EXCEL_PATH,
        sheet_name=SHEET_NAME,
        dtype=str,
        keep_default_na=False,
    )
    df.columns = df.columns.astype(str).str.strip()

    required = ["sub", "Group", "Age", "Gender"]
    if not set(required).issubset(df.columns):
        raise ValueError(
            f"量表缺列：{set(required) - set(df.columns)}"
        )

    for column in required:
        df[column] = df[column].str.strip()

    df["subject_id"] = df["sub"].str.replace(
        r"(?i)\.csv$", "", regex=True
    )

    if (
        df["subject_id"].eq("").any()
        or df["subject_id"].str.contains(
            r'[<>:"/\\|?*]', regex=True
        ).any()
    ):
        raise ValueError("sub存在空值或不合法字符。")

    duplicate = df["subject_id"].str.casefold().duplicated(False)
    if duplicate.any():
        save_csv(df.loc[duplicate], OUTPUT_DIR / "重复sub.csv")
        raise ValueError("sub重复，已导出，请核实。")

    group = pd.to_numeric(df["Group"], errors="coerce")
    df["diagnosis"] = group.map({1: "NC", 2: "MCI", 3: "AD"})
    if df["diagnosis"].isna().any():
        raise ValueError("Group应为1/2/3，不能缺失。")

    age = pd.to_numeric(df["Age"], errors="coerce")
    if (df["Age"].ne("") & ~np.isfinite(age)).any():
        raise ValueError("Age存在非数值内容。")

    sex = pd.to_numeric(df["Gender"], errors="coerce")
    if (
        df["Gender"].ne("") & ~sex.isin([1, 2])
    ).any():
        raise ValueError("Gender应为男1、女2。")

    df["age"] = age
    df["sex"] = sex.map({1: 1.0, 2: 0.0})
    df["label"] = df["diagnosis"].map(
        {"NC": 0, "MCI": 1, "AD": 2}
    )

    arrays = [[], [], []]
    accepted, missing, errors, missing_values = [], [], [], []

    for row in df.itertuples(index=False):
        absent = [
            str(MCAD_FEATURE_ROOT / sub / (row.subject_id + ".csv"))
            for sub in SUBDIRS
            if not (
                MCAD_FEATURE_ROOT / sub / (row.subject_id + ".csv")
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
        except (ValueError, TypeError, OSError) as exc:
            errors.append({
                "subject_id": row.subject_id,
                "reason": str(exc),
            })
            continue

        for destination, feature in zip(arrays, features):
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
                key + "_missing": int(np.isnan(feature).sum())
                for key, feature in zip(KEYS, features)
            },
            "age_missing": bool(pd.isna(row.age)),
            "sex_missing": bool(pd.isna(row.sex)),
        })

    save_csv(
        pd.DataFrame(
            missing,
            columns=["subject_id", "diagnosis", "missing_paths"],
        ),
        OUTPUT_DIR / "缺少特征文件.csv",
    )
    save_csv(
        pd.DataFrame(errors, columns=["subject_id", "reason"]),
        OUTPUT_DIR / "特征异常.csv",
    )

    if errors:
        raise ValueError("特征格式异常，已停止，请查看特征异常.csv。")
    if not accepted:
        raise ValueError("没有三模态完整的MCAD患者。")

    info = pd.DataFrame(accepted)
    if set(info["diagnosis"]) != {"NC", "MCI", "AD"}:
        raise ValueError("纳入队列未包含完整的NC/MCI/AD三类。")

    X = [np.asarray(a, dtype=float) for a in arrays]
    cov = clean_array(info[["age", "sex"]].to_numpy())

    save_csv(info, OUTPUT_DIR / "外部验证纳入队列.csv")
    save_csv(
        pd.DataFrame(missing_values),
        OUTPUT_DIR / "缺失值报告.csv",
    )

    log(f"\n量表人数：{len(df)}")
    log(f"缺少文件跳过：{len(missing)}")
    log(f"最终纳入：{len(info)}")
    log(info["diagnosis"].value_counts().to_string())

    return info, X, cov


# ==================== 5. 指标 ====================

def calculate_metrics(y, probability, threshold):
    predicted = probability >= threshold
    tn = int(np.sum((y == 0) & ~predicted))
    fp = int(np.sum((y == 0) & predicted))
    fn = int(np.sum((y == 1) & ~predicted))
    tp = int(np.sum((y == 1) & predicted))

    def divide(a, b):
        return float(a / b) if b else np.nan

    return {
        "N": len(y),
        "N_positive": int((y == 1).sum()),
        "N_negative": int((y == 0).sum()),
        "AUC": float(roc_auc_score(y, probability)),
        "ACC": divide(tp + tn, len(y)),
        "SEN": divide(tp, tp + fn),
        "SPE": divide(tn, tn + fp),
        "PPV": divide(tp, tp + fp),
        "NPV": divide(tn, tn + fn),
        "F1": divide(2 * tp, 2 * tp + fp + fn),
        "Brier": float(np.mean((probability - y) ** 2)),
        "TN": tn, "FP": fp, "FN": fn, "TP": tp,
    }


def bootstrap_ci(y, probability, threshold, seed):
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(y == v) for v in [0, 1]]
    keys = ["AUC", "ACC", "SEN", "SPE", "PPV", "NPV", "F1", "Brier"]
    samples = {key: [] for key in keys}

    for _ in range(BOOTSTRAPS):
        index = np.concatenate([
            rng.choice(group, len(group), replace=True)
            for group in groups
        ])
        result = calculate_metrics(
            y[index], probability[index], threshold
        )
        for key in keys:
            samples[key].append(result[key])

    result = {}
    for key, values in samples.items():
        values = np.asarray(values)
        values = values[np.isfinite(values)]
        low, high = (
            np.percentile(values, [2.5, 97.5])
            if len(values) else [np.nan, np.nan]
        )
        result[key + "_CI_low"] = float(low)
        result[key + "_CI_high"] = float(high)
        result[key + "_CI_valid"] = len(values)
    return result


def print_metrics(row):
    log(f"\n【{MODEL_NAMES[row['model']]}】")
    log(
        f"人数={row['N']}，阳性={row['N_positive']}，"
        f"阴性={row['N_negative']}，阈值={row['threshold']:g}"
    )
    names = {
        "AUC": "AUC", "ACC": "准确率",
        "SEN": "敏感度", "SPE": "特异度",
        "PPV": "阳性预测值", "NPV": "阴性预测值",
        "F1": "F1", "Brier": "Brier评分",
    }
    for key, name in names.items():
        percentage = key in {"ACC", "SEN", "SPE", "PPV", "NPV"}

        def fmt(v):
            if pd.isna(v):
                return "不可用"
            return f"{v:.2%}" if percentage else f"{v:.3f}"

        log(
            f"{name}：{fmt(row[key])} "
            f"[95% CI：{fmt(row[key + '_CI_low'])}, "
            f"{fmt(row[key + '_CI_high'])}]"
        )
    log(
        f"TN={row['TN']}，FP={row['FP']}，"
        f"FN={row['FN']}，TP={row['TP']}"
    )


# ==================== 6. 分类图 ====================

def plot_classification(packs):
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))

    for col, pack in enumerate(packs):
        y = pack["y"]
        probability = pack["probabilities"]["stacking"]
        met = pack["metrics"]["stacking"]

        ax = axes[0, col]
        fpr, tpr, _ = roc_curve(y, probability)
        ax.plot(
            fpr, tpr, color="#e74c3c", lw=2.5,
            label=(
                f"AUC={met['AUC']:.3f}\n"
                f"95% CI: {met['AUC_CI_low']:.3f}"
                f"–{met['AUC_CI_high']:.3f}"
            ),
        )
        ax.plot([0, 1], [0, 1], "--", color="gray", lw=1)
        ax.set(
            xlim=(0, 1), ylim=(0, 1.02),
            xlabel="False Positive Rate",
            ylabel="True Positive Rate",
            title=f"{pack['title']} (N={len(y)})",
        )
        ax.legend(loc="lower right", frameon=False, fontsize=9)
        ax.grid(alpha=0.15)

        ax = axes[1, col]
        cm = np.array([
            [met["TN"], met["FP"]],
            [met["FN"], met["TP"]],
        ])
        image = ax.imshow(cm, cmap="Blues", vmin=0)
        cb = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
        cb.set_label("Number of patients")
        cb.locator = MaxNLocator(nbins=5, integer=True)
        cb.update_ticks()

        labels = [pack["negative_name"], pack["positive_name"]]
        ax.set_xticks([0, 1], labels=labels)
        ax.set_yticks([0, 1], labels=labels)
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("True label")

        for i in range(2):
            for j in range(2):
                ax.text(
                    j, i, str(cm[i, j]),
                    ha="center", va="center", fontsize=18,
                    color="white" if cm[i, j] > cm.max() / 2 else "black",
                )
        ax.set_title(
            f"ACC={met['ACC']:.3f}  "
            f"SEN={met['SEN']:.3f}  SPE={met['SPE']:.3f}"
        )

    fig.suptitle(
        "Cingulate Cortex Stacking\nMCAD External Validation",
        fontsize=17,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.92], h_pad=3)
    save_figure(fig, OUTPUT_DIR / "figures" / "classification")

    fig, axes = plt.subplots(1, 3, figsize=(19, 5.8))
    for ax, pack in zip(axes, packs):
        for key in [*KEYS, "stacking"]:
            met = pack["metrics"][key]
            fpr, tpr, _ = roc_curve(
                pack["y"], pack["probabilities"][key]
            )
            ax.plot(
                fpr, tpr, color=COLORS[key],
                lw=2.6 if key == "stacking" else 1.9,
                ls="--" if key == "stacking" else "-",
                label=(
                    f"{MODEL_NAMES[key]}: {met['AUC']:.3f} "
                    f"[{met['AUC_CI_low']:.3f}, "
                    f"{met['AUC_CI_high']:.3f}]"
                ),
            )
        ax.plot([0, 1], [0, 1], "--", color="0.65", lw=1)
        ax.set(
            xlim=(0, 1), ylim=(0, 1.02),
            xlabel="1 - Specificity", ylabel="Sensitivity",
            title=pack["title"],
        )
        ax.legend(loc="lower right", fontsize=8, frameon=False)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(alpha=0.12)

    fig.suptitle("MCAD: Single-source SVMs and Stacking", fontsize=16)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    save_figure(fig, OUTPUT_DIR / "figures" / "model_comparison")


# ==================== 7. 原训练参考数据 ====================

def load_training_reference(task, expected_names):
    path = MODEL_ROOT / task / "patient_split.csv"
    if not path.is_file():
        raise FileNotFoundError(
            f"SHAP需要原训练划分记录：{path}"
        )

    split = pd.read_csv(
        path, dtype=str, keep_default_na=False
    )
    required = {"subject_id", "center", "subset", "age", "sex"}
    if not required.issubset(split.columns):
        raise ValueError(f"{path}缺少训练参考字段。")

    train = split.loc[split["subset"].eq("train")].copy()
    if train.empty or train["subject_id"].duplicated().any():
        raise ValueError("原训练参考患者为空或重复。")

    arrays = [[], [], []]

    for row in train.itertuples(index=False):
        if row.center not in {"T2", "T3", "T4"}:
            raise ValueError(
                f"未知开发中心：{row.center}，请核实路径配置。"
            )

        root = (
            DEVELOPMENT_FEATURE_ROOT
            / row.center / f"{row.center}_CG"
        )
        features = read_features(
            root, row.subject_id, expected_names
        )
        for destination, feature in zip(arrays, features):
            destination.append(feature)

    Xtrain = [np.asarray(a, dtype=float) for a in arrays]
    cov_train = clean_array(
        train[["age", "sex"]]
        .apply(pd.to_numeric, errors="coerce")
        .to_numpy()
    )
    return Xtrain, cov_train, train["subject_id"].tolist()


def column_median(X):
    # 全缺失列用0作合成参考；仍经过原训练预处理器。
    values = pd.DataFrame(X).median(axis=0, skipna=True)
    return values.fillna(0).to_numpy(dtype=float)


# ==================== 8. 置换近似Shapley ====================

def permutation_shap(predict, reference, patient, rng):
    """
    对单个SVM概率计算置换Shapley：
    每轮正向和反向两条路径，解释全部入选特征。
    """
    reference = np.asarray(reference, dtype=float)
    patient = np.asarray(patient, dtype=float)

    if not (
        np.isfinite(reference).all()
        and np.isfinite(patient).all()
    ):
        raise ValueError("预处理后的SHAP输入仍有非有限值。")

    n_features = len(reference)
    active = np.flatnonzero(reference != patient)

    if len(active) == 0:
        return np.zeros(n_features), np.zeros(n_features)

    samples = np.zeros((SHAP_PERMUTATIONS, n_features))

    for repeat in range(SHAP_PERMUTATIONS):
        order = rng.permutation(active)

        for sequence in [order, order[::-1]]:
            states = np.tile(reference, (len(sequence) + 1, 1))
            state = reference.copy()

            for step, feature in enumerate(sequence, 1):
                state[feature] = patient[feature]
                states[step] = state

            predicted = np.concatenate([
                predict(states[start:start + SHAP_BATCH_SIZE])
                for start in range(0, len(states), SHAP_BATCH_SIZE)
            ])

            samples[repeat, sequence] += (
                np.diff(predicted) / 2
            )

    phi = samples.mean(axis=0)
    se = (
        samples.std(axis=0, ddof=1)
        / np.sqrt(SHAP_PERMUTATIONS)
    )
    return phi, se


def feature_region_allocation(modality, feature_index):
    """
    用原始特征下标定位脑区。
    Radiomics：全部归所属扣带回亚区。
    内部边：两个扣带回端点各50%。
    外部边：全部归扣带回端，用于扣带回内部排名。
    """
    if modality == "rad":
        return [(feature_index // 47, 1.0)]

    if modality == "inter":
        return [(feature_index // 232, 1.0)]

    rows, cols = np.triu_indices(14, k=1)
    return [
        (int(rows[feature_index]), 0.5),
        (int(cols[feature_index]), 0.5),
    ]


# ==================== 9. SHAP图及脑区图 ====================

def plot_shap_outputs(
    folder, title, values, raw_values, feature_names,
    n_imaging, feature_table, reference_logit,
    predicted_logits, subject_ids, y, probabilities,
):
    importance = np.abs(values).mean(axis=0)
    order = np.argsort(-importance[:n_imaging], kind="stable")
    top = order[:SHAP_TOP_N]

    # 逐特征重要性条形图。
    fig, ax = plt.subplots(
        figsize=(13, max(5, 0.36 * len(top) + 1.5))
    )
    ax.barh(
        np.arange(len(top)), importance[top],
        color="#72CC50",
    )
    ax.set_yticks(
        np.arange(len(top)),
        labels=[feature_names[j] for j in top],
    )
    ax.invert_yaxis()
    ax.set_xlabel("Mean |SHAP| (final-model log-odds)")
    ax.set_title(f"{title}: selected imaging features")
    fig.tight_layout()
    save_figure(fig, folder / "SHAP_feature_importance")

    # SHAP汇总散点图：颜色由本任务原训练特征分位数定义。
    fig, ax = plt.subplots(
        figsize=(13, max(5, 0.36 * len(top) + 1.5))
    )
    rng = np.random.default_rng(SHAP_SEED)

    for position, j in enumerate(top[::-1]):
        lo = feature_table.iloc[j]["training_p05"]
        hi = feature_table.iloc[j]["training_p95"]
        if not np.isfinite(lo):
            lo = 0.0
        if not np.isfinite(hi) or hi <= lo:
            hi = lo + 1.0

        color_values = raw_values[:, j]
        color_values = np.where(
            np.isfinite(color_values),
            np.clip((color_values - lo) / (hi - lo), 0, 1),
            0.5,
        )

        ax.scatter(
            values[:, j],
            position + rng.normal(0, 0.08, len(values)),
            c=color_values, cmap="coolwarm",
            vmin=0, vmax=1, s=13, alpha=0.7,
            linewidths=0,
        )

    ax.axvline(0, color="gray", lw=1)
    ax.set_yticks(
        np.arange(len(top)),
        labels=[feature_names[j] for j in top[::-1]],
    )
    ax.set_xlabel("SHAP value (final-model log-odds)")
    ax.set_title(f"{title}: SHAP summary")
    scalar = plt.cm.ScalarMappable(
        norm=plt.Normalize(0, 1), cmap="coolwarm"
    )
    cb = fig.colorbar(scalar, ax=ax, fraction=0.025, pad=0.02)
    cb.set_ticks([0, 1], labels=["Low", "High"])
    cb.set_label("Feature value relative to training range")
    fig.tight_layout()
    save_figure(fig, folder / "SHAP_summary")

    # 14个扣带回亚区贡献。
    region_scores = np.zeros(14)
    feature_counts = np.zeros(14, dtype=int)

    for j, row in feature_table.iterrows():
        for region, weight in feature_region_allocation(
            row["modality"], int(row["feature_index"])
        ):
            region_scores[region] += importance[j] * weight
            feature_counts[region] += 1

    total = float(region_scores.sum())

    regions = pd.DataFrame({
        "BNA_ID": np.arange(175, 189),
        "region": [
            f"R{i // 2 + 1}_{'L' if i % 2 == 0 else 'R'}"
            for i in range(14)
        ],
        "anatomical_code": [
            REGION_CODES[i // 2] for i in range(14)
        ],
        "hemisphere": [
            "L" if i % 2 == 0 else "R"
            for i in range(14)
        ],
        "contribution": region_scores,
        "percent": (
            100 * region_scores / total
            if total > 0 else np.zeros(14)
        ),
        "selected_features_touching_region": feature_counts,
    }).sort_values(
        "contribution", ascending=False, kind="stable"
    ).reset_index(drop=True)

    regions.insert(0, "rank", np.arange(1, 15))
    save_csv(
        regions, folder / "cingulate_14_region_contribution.csv"
    )

    log(f"\n{title}：扣带回14亚区贡献排名")
    log(regions.to_string(index=False))
    log(
        "脑区贡献：特征mean(|SHAP|)按归属分配后的总和。"
        "内部边两端各50%；外部边全部归扣带回端。"
    )

    regions = plot_region_percent(
        regions=regions,
        title=title,
        output_stem=folder / "SHAP_cingulate_regions_percent",
        dataset="MCAD external validation",
    )

    # 个体解释：优先选正确阳性、概率最接近该组中位数者。
    threshold = float(feature_table.attrs["threshold"])
    candidates = np.flatnonzero(
        (y == 1) & (probabilities >= threshold)
    )
    if not len(candidates):
        candidates = np.arange(len(y))

    median_probability = np.median(probabilities[candidates])
    person = candidates[
        np.argmin(
            np.abs(probabilities[candidates] - median_probability)
        )
    ]

    local = values[person]
    local_order = np.argsort(-np.abs(local), kind="stable")
    top_local = local_order[:SHAP_TOP_N]
    remaining = local_order[SHAP_TOP_N:]

    labels = [feature_names[j] for j in top_local]
    contributions = local[top_local].tolist()

    # 保留其余项净贡献，使局部解释仍完整。
    if len(remaining):
        labels.append("Remaining contributions (net)")
        contributions.append(float(local[remaining].sum()))

    contributions = np.asarray(contributions)

    fig, ax = plt.subplots(
        figsize=(13, max(5, len(labels) * 0.35 + 2))
    )
    ax.barh(
        np.arange(len(labels)), contributions,
        color=np.where(contributions >= 0, "#d95f5f", "#3182bd"),
    )
    ax.set_yticks(np.arange(len(labels)), labels=labels)
    ax.invert_yaxis()
    ax.axvline(0, color="gray", lw=1)
    ax.set_xlabel("Contribution to final-model log-odds")
    ax.set_title(
        f"{title}: {subject_ids[person]}\n"
        f"Probability={probabilities[person]:.3f}; "
        f"baseline log-odds={reference_logit:.3f}; "
        f"predicted log-odds={predicted_logits[person]:.3f}"
    )
    fig.tight_layout()
    save_figure(fig, folder / "SHAP_individual")

    save_csv(
        pd.DataFrame({
            "feature": feature_names,
            "SHAP": local,
            "abs_SHAP": np.abs(local),
        }).sort_values("abs_SHAP", ascending=False),
        folder / "SHAP_individual_all_contributions.csv",
    )

    return regions


# ==================== 10. 完整Stacking的SHAP ====================

def explain_task(pack, bundle):
    task = pack["task"]
    title = pack["title"]
    folder = OUTPUT_DIR / task / "shap"
    folder.mkdir(parents=True, exist_ok=True)

    log(f"\n开始SHAP：{title}，解释全部{len(pack['y'])}名患者。")
    log("读取原训练集作为参考，不使用MCAD均值或中位数作参考。")

    Xtrain, cov_train, training_ids = load_training_reference(
        task, bundle["feature_names"]
    )

    reference_raw = [column_median(x) for x in Xtrain]
    reference_cov = column_median(cov_train)

    selected_external = []
    selected_reference = []
    support_indices = []
    feature_records = []

    for m, key in enumerate(KEYS):
        pipeline = bundle["base_pipelines"][key]
        support = pipeline.named_steps["select"].get_support()
        indices = np.flatnonzero(support)
        support_indices.append(indices)

        # 使用原训练预处理器transform，不重新fit。
        selected = np.asarray(
            pipeline[:-1].transform(pack["X"][m]), dtype=float
        )
        reference = np.asarray(
            pipeline[:-1].transform(reference_raw[m][None, :]),
            dtype=float,
        )[0]

        if selected.shape[1] != len(indices):
            raise ValueError(f"{task}/{key}筛选后的特征维度异常。")

        # 验证直接调用最终SVM与完整Pipeline输出一致。
        reconstructed = positive_probability(
            pipeline.named_steps["svm"], selected
        )
        if not np.allclose(
            reconstructed, pack["probabilities"][key],
            atol=1e-8, rtol=1e-8,
        ):
            raise AssertionError(f"{task}/{key}预测链重建失败。")

        selected_external.append(selected)
        selected_reference.append(reference)

        for index in indices:
            finite_train = Xtrain[m][:, index]
            finite_train = finite_train[np.isfinite(finite_train)]
            if len(finite_train):
                p05, p95 = np.percentile(finite_train, [5, 95])
            else:
                p05, p95 = np.nan, np.nan

            feature_records.append({
                "modality": key,
                "feature_index": int(index),
                "feature": (
                    key + ": "
                    + str(bundle["feature_names"][key][index])
                ),
                "training_p05": p05,
                "training_p95": p95,
            })

    feature_table = pd.DataFrame(
        feature_records,
        columns=[
            "modality", "feature_index", "feature",
            "training_p05", "training_p95",
        ],
    )
    n_imaging = len(feature_table)

    if n_imaging == 0:
        raise ValueError(
            f"{task}没有入选影像特征，无法绘制影像及脑区SHAP图。"
        )

    names = feature_table["feature"].tolist()
    if bundle["use_covariates"]:
        names += ["Covariate: Age", "Covariate: Sex"]

    model = bundle["meta_pipeline"]
    reference_probability = np.array([
        positive_probability(
            bundle["base_pipelines"][key].named_steps["svm"],
            selected_reference[m][None, :],
        )[0]
        for m, key in enumerate(KEYS)
    ])

    reference_input = (
        np.r_[reference_probability, reference_cov][None, :]
        if bundle["use_covariates"]
        else reference_probability[None, :]
    )

    external_input = pack["meta_input"]

    transformed_reference = np.asarray(
        model.named_steps["preprocess"].transform(reference_input),
        dtype=float,
    )[0]
    transformed_external = np.asarray(
        model.named_steps["preprocess"].transform(external_input),
        dtype=float,
    )

    beta = np.asarray(
        model.named_steps["lr"].coef_, dtype=float
    )
    expected_dimension = 5 if bundle["use_covariates"] else 3

    if beta.shape != (1, expected_dimension):
        raise ValueError("SHAP要求原模型为三个概率加可选年龄性别的二分类LR。")
    beta = beta[0]

    if not np.allclose(
        transformed_external[:, :3],
        external_input[:, :3],
        atol=1e-10, rtol=1e-10,
    ):
        raise ValueError("元模型概率列被额外转换，不能使用当前分解。")
    if not np.allclose(
        transformed_reference[:3], reference_probability,
        atol=1e-10, rtol=1e-10,
    ):
        raise ValueError("参考概率列被额外转换。")

    logits = np.asarray(
        model.decision_function(external_input)
    ).ravel()
    reference_logit = float(
        model.decision_function(reference_input)[0]
    )

    # 确认LR确为预期线性log-odds。
    reconstructed_logits = (
        float(model.named_steps["lr"].intercept_[0])
        + transformed_external @ beta
    )
    if not np.allclose(logits, reconstructed_logits):
        raise AssertionError("LR线性预测链验证失败。")

    n = len(pack["y"])
    values = np.zeros((n, len(names)))
    standard_errors = np.zeros_like(values)

    # 原始特征值用于输出及颜色显示。
    raw_values = np.column_stack([
        pack["X"][m][:, support_indices[m]]
        for m in range(3)
    ])
    if bundle["use_covariates"]:
        raw_values = np.column_stack([raw_values, pack["cov"]])

    offsets = np.cumsum(
        [0] + [len(indices) for indices in support_indices]
    )

    # 元层输入的精确线性归因，单独保存。
    meta_shap = (
        transformed_external - transformed_reference
    ) * beta

    for i in range(n):
        for m, key in enumerate(KEYS):
            svm = bundle["base_pipelines"][key].named_steps["svm"]

            def predict_selected(X, fitted_model=svm):
                return positive_probability(fitted_model, X)

            phi, se = permutation_shap(
                predict_selected,
                selected_reference[m],
                selected_external[m][i],
                np.random.default_rng(
                    SHAP_SEED + i * 997 + m * 100003
                ),
            )

            start, end = offsets[m], offsets[m + 1]

            # Shapley线性性：
            # 最终LR log-odds贡献 = SVM概率贡献 × 原LR系数。
            values[i, start:end] = beta[m] * phi
            standard_errors[i, start:end] = abs(beta[m]) * se

        if bundle["use_covariates"]:
            values[i, n_imaging:] = meta_shap[i, 3:]

        error = abs(reference_logit + values[i].sum() - logits[i])
        if not np.isfinite(error) or error > 1e-6:
            raise AssertionError(
                f"{task}/{pack['info'].iloc[i]['subject_id']}"
                f"SHAP可加性验证失败：{error}"
            )

        if i == 0 or (i + 1) % 10 == 0 or i + 1 == n:
            log(f"{title} SHAP进度：{i + 1}/{n}")

    ids = pack["info"]["subject_id"].tolist()
    identity = pack["info"].reset_index(drop=True).copy()

    save_csv(
        pd.concat([
            identity,
            pd.DataFrame(values, columns=names),
        ], axis=1),
        folder / "SHAP_values_by_subject.csv",
    )
    save_csv(
        pd.concat([
            identity[["subject_id"]],
            pd.DataFrame(standard_errors, columns=names),
        ], axis=1),
        folder / "SHAP_MC_standard_errors.csv",
    )
    save_csv(
        pd.concat([
            identity[["subject_id"]],
            pd.DataFrame(raw_values, columns=names),
        ], axis=1),
        folder / "SHAP_feature_values.csv",
    )

    importance = pd.DataFrame({
        "feature": names,
        "mean_abs_SHAP": np.abs(values).mean(axis=0),
        "mean_signed_SHAP": values.mean(axis=0),
    })
    save_csv(
        importance.sort_values("mean_abs_SHAP", ascending=False),
        folder / "SHAP_all_contribution_importance.csv",
    )

    imaging_ranking = importance.iloc[:n_imaging].sort_values(
        "mean_abs_SHAP", ascending=False
    ).reset_index(drop=True)
    imaging_ranking.insert(0, "rank", np.arange(1, n_imaging + 1))
    save_csv(
        imaging_ranking,
        folder / "SHAP_selected_imaging_feature_ranking.csv",
    )
    save_csv(feature_table, folder / "selected_feature_manifest.csv")

    meta_names = ["rad_probability", "intra_probability", "inter_probability"]
    if bundle["use_covariates"]:
        meta_names += ["age", "sex"]
    save_csv(
        pd.DataFrame({
            "meta_input": meta_names,
            "mean_abs_SHAP": np.abs(meta_shap).mean(axis=0),
            "mean_signed_SHAP": meta_shap.mean(axis=0),
        }),
        folder / "SHAP_meta_input_importance.csv",
    )

    errors = np.abs(reference_logit + values.sum(axis=1) - logits)
    save_csv(
        pd.DataFrame({
            "subject_id": ids,
            "baseline_log_odds": reference_logit,
            "predicted_log_odds": logits,
            "sum_SHAP": values.sum(axis=1),
            "reconstruction_error": errors,
        }),
        folder / "SHAP_additivity_check.csv",
    )

    feature_table.attrs["threshold"] = float(
        bundle["decision_threshold"]
    )
    regions = plot_shap_outputs(
        folder, title, values, raw_values, names,
        n_imaging, feature_table, reference_logit,
        logits, ids, pack["y"],
        pack["probabilities"]["stacking"],
    )

    method = {
        "task": task,
        "explained_output": "final Stacking log-odds",
        "reference": (
            "single synthetic vector of original training-column medians"
        ),
        "training_reference_patients": training_ids,
        "external_patients_explained": n,
        "selected_imaging_features": n_imaging,
        "permutation_pairs": SHAP_PERMUTATIONS,
        "maximum_additivity_error": float(errors.max()),
        "uncertainty": (
            "MC standard errors describe permutation sampling, "
            "not population confidence intervals"
        ),
        "dependency_assumption": (
            "fixed-reference replacement; feature dependencies not modeled"
        ),
        "regional_allocation": (
            "radiomics: owning CG region; intra edge: 50% each end; "
            "inter edge: 100% to CG end; age/sex excluded"
        ),
        "interpretation": (
            "model attribution, not causal effects; "
            "regional totals can reflect number of selected features"
        ),
    }
    (folder / "SHAP_method.json").write_text(
        json.dumps(method, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    log(f"{title} SHAP完成，最大重建误差={errors.max():.3g}")
    return regions

def plot_region_percent(regions, title, output_stem, dataset):
    """
    绘制14个扣带回亚区的百分比贡献图。

    分母：
    本任务、本数据集14个扣带回亚区的影像归因总和。
    不包含年龄、性别。
    """
    from matplotlib.ticker import PercentFormatter

    table = regions.copy()

    required = {"region", "contribution"}
    if not required.issubset(table.columns):
        raise ValueError(
            f"脑区表缺少列：{required - set(table.columns)}"
        )

    table["region"] = table["region"].astype(str).str.strip()

    # 编码与图片一致，不使用A23d等名称替代。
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
        table["contribution"], errors="coerce"
    ).to_numpy(dtype=float)

    if (
        not np.isfinite(contribution).all()
        or (contribution < 0).any()
    ):
        raise ValueError("脑区贡献存在缺失、非数值或负值。")

    total = float(contribution.sum())
    if total <= 0:
        raise ValueError(
            "脑区总贡献为0，无法计算有意义的百分比。"
        )

    # 重新计算百分比，避免误用其他分母得到的percent列。
    table["percent"] = contribution / total * 100.0

    table = table.sort_values(
        "percent",
        ascending=False,
        kind="stable",
    ).reset_index(drop=True)

    table = table.drop(columns=["rank"], errors="ignore")
    table.insert(0, "rank", np.arange(1, 15))

    # 补充BNA对应关系，图中仍只显示R1_L等编码。
    bna_map = {
        f"R{i // 2 + 1}_{'L' if i % 2 == 0 else 'R'}": 175 + i
        for i in range(14)
    }
    table["BNA_ID"] = table["region"].map(bna_map)

    if not np.isclose(table["percent"].sum(), 100.0):
        raise AssertionError("脑区百分比合计不为100%。")

    output_stem = Path(output_stem)
    output_stem.parent.mkdir(parents=True, exist_ok=True)

    table.to_csv(
        output_stem.with_suffix(".csv"),
        index=False,
        encoding="utf-8-sig",
    )

    fig, ax = plt.subplots(figsize=(11, 8))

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

    maximum = float(percentages.max())
    text_offset = maximum * 0.015

    for position, percentage in zip(positions, percentages):
        ax.text(
            percentage + text_offset,
            position,
            f"{percentage:.1f}%",
            ha="left",
            va="center",
            fontsize=11,
        )

    ax.set_xlim(0, maximum * 1.22)
    ax.xaxis.set_major_formatter(
        PercentFormatter(xmax=100, decimals=0)
    )

    ax.set_xlabel("Regional contribution (%)", fontsize=13)
    ax.set_ylabel("Cingulate region", fontsize=13)
    ax.set_title(
        f"Cingulate region contribution ranking: {title}\n"
        f"{dataset}",
        fontsize=15,
    )

    ax.grid(axis="x", alpha=0.15)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.text(
        0.5,
        0.015,
        "All final-selected imaging features; "
        "covariates excluded; total across 14 regions = 100%",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=[0, 0.045, 1, 1])

    # 独立保存，不依赖其他save_figure函数的参数形式。
    for extension in ["png", "pdf"]:
        fig.savefig(
            output_stem.with_suffix("." + extension),
            dpi=300,
            bbox_inches="tight",
            facecolor="white",
        )
    plt.close(fig)

    log(f"\n{dataset}：{title}脑区百分比")
    log(
        table[["rank", "region", "BNA_ID", "percent"]]
        .to_string(
            index=False,
            formatters={"percent": lambda x: f"{x:.2f}%"},
        )
    )

    return table


def export_original_region_percent():
    """
    原始数据只补画脑区百分比图。

    读取原训练流程已保存的脑区贡献表，
    不重新训练、不重新计算SHAP、不输出其他原数据图。
    """
    original_output = (
        OUTPUT_DIR / "original_data_region_percent"
    )

    # 先检查三个任务的原表是否齐全。
    source_tables = []

    for task, title, *_ in TASKS:
        source = (
            MODEL_ROOT
            / task
            / "shap"
            / "cingulate_14_region_contribution_ranking.csv"
        )

        if not source.is_file():
            raise FileNotFoundError(
                f"缺少原始数据脑区贡献表：{source}"
            )

        source_tables.append(
            (task, title, source, pd.read_csv(source))
        )

    for task, title, source, table in source_tables:
        output_stem = (
            original_output
            / task
            / "original_cingulate_region_percent"
        )

        plot_region_percent(
            regions=table,
            title=title,
            output_stem=output_stem,
            dataset="Original internal test data",
        )

        # 记录来源，避免与MCAD外部数据混淆。
        output_stem.parent.joinpath(
            "source.txt"
        ).write_text(
            f"Source: {source}\n"
            "Existing regional SHAP contributions were "
            "normalized to percentages and replotted.\n"
            "No model fitting or SHAP recomputation.\n",
            encoding="utf-8",
        )


# ==================== 11. 一次完成分类、图像和SHAP ====================

def main():
    if BOOTSTRAPS < 1:
        raise ValueError("BOOTSTRAPS必须大于0。")
    if SHAP_PERMUTATIONS < 2 or SHAP_BATCH_SIZE < 1:
        raise ValueError("SHAP置换轮数至少2，批次大小至少1。")

    if OUTPUT_DIR.exists():
        if not OUTPUT_DIR.is_dir() or any(OUTPUT_DIR.iterdir()):
            raise FileExistsError(
                f"输出目录非空：{OUTPUT_DIR}\n"
                "请修改为一个新目录，避免新旧结果混合。"
            )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not PATIENT_INDEPENDENCE_CONFIRMED:
        warnings.warn(
            "患者独立性未确认：请核实MCAD与原开发队列无患者重叠。"
        )

    bundles, fingerprints = load_models()
    expected_names = bundles[TASKS[0][0]]["feature_names"]

    # SHAP参考文件提前检查，避免分类完成后才发现缺少文件。
    if SHAP_ENABLED:
        for task, *_ in TASKS:
            path = MODEL_ROOT / task / "patient_split.csv"
            if not path.is_file():
                raise FileNotFoundError(path)
        if not DEVELOPMENT_FEATURE_ROOT.is_dir():
            raise NotADirectoryError(DEVELOPMENT_FEATURE_ROOT)

    info, X, cov = load_mcad(expected_names)

    summary, packs = [], []

    for task_index, config in enumerate(TASKS):
        task, title, positive, negative, pos_name, neg_name = config
        bundle = bundles[task]

        mask = info["label"].isin([positive, negative]).to_numpy()
        task_info = info.loc[mask].reset_index(drop=True)
        y = (task_info["label"].to_numpy() == positive).astype(int)
        task_X = [x[mask] for x in X]
        task_cov = cov[mask]

        base = np.column_stack([
            positive_probability(
                bundle["base_pipelines"][key], task_X[m]
            )
            for m, key in enumerate(KEYS)
        ])
        meta_input = (
            np.column_stack([base, task_cov])
            if bundle["use_covariates"] else base
        )
        probability = positive_probability(
            bundle["meta_pipeline"], meta_input
        )
        threshold = float(bundle["decision_threshold"])

        probabilities = {
            key: base[:, m] for m, key in enumerate(KEYS)
        }
        probabilities["stacking"] = probability

        folder = OUTPUT_DIR / task
        folder.mkdir(exist_ok=True)

        prediction = task_info.copy()
        prediction["y_true"] = y
        prediction["positive_diagnosis"] = pos_name
        prediction["negative_diagnosis"] = neg_name
        for key in KEYS:
            prediction[key + "_final_probability"] = probabilities[key]
        prediction["stacking_probability"] = probability
        prediction["stacking_score_log_odds"] = np.asarray(
            bundle["meta_pipeline"].decision_function(meta_input)
        ).ravel()
        prediction["y_pred"] = (probability >= threshold).astype(int)
        save_csv(prediction, folder / "external_predictions.csv")

        log("\n" + "=" * 65)
        log(f"任务：{title}")

        task_metrics = {}
        for model_index, key in enumerate([*KEYS, "stacking"]):
            cutoff = threshold if key == "stacking" else 0.5
            result = {
                "task": task,
                "model": key,
                "threshold": cutoff,
                "model_sha256": fingerprints[task],
                "patient_independence_confirmed": PATIENT_INDEPENDENCE_CONFIRMED,
                **calculate_metrics(y, probabilities[key], cutoff),
                **bootstrap_ci(
                    y, probabilities[key], cutoff,
                    RANDOM_STATE + task_index * 100 + model_index,
                ),
            }
            task_metrics[key] = result
            summary.append(result)
            print_metrics(result)

            fpr, tpr, thresholds = roc_curve(y, probabilities[key])
            save_csv(
                pd.DataFrame({
                    "FPR": fpr, "TPR": tpr,
                    "threshold": thresholds,
                }),
                folder / (key + "_ROC_points.csv"),
            )

        save_csv(
            pd.DataFrame(task_metrics.values()),
            folder / "external_metrics.csv",
        )
        packs.append({
            "task": task, "title": title,
            "positive_name": pos_name, "negative_name": neg_name,
            "info": task_info, "y": y,
            "X": task_X, "cov": task_cov,
            "meta_input": meta_input,
            "probabilities": probabilities,
            "metrics": task_metrics,
        })

    save_csv(
        pd.DataFrame(summary),
        OUTPUT_DIR / "all_tasks_external_metrics.csv",
    )
    plot_classification(packs)

    # 分类结果先保存完成，再运行耗时的SHAP。
    if SHAP_ENABLED:
        all_regions = []
        for pack in packs:
            regions = explain_task(
                pack, bundles[pack["task"]]
            )
            regions.insert(0, "task", pack["task"])
            all_regions.append(regions)

        save_csv(
            pd.concat(all_regions, ignore_index=True),
            OUTPUT_DIR / "all_tasks_cingulate_region_contribution.csv",
        )

    settings = {
        "clinical_file": str(EXCEL_PATH),
        "MCAD_feature_root": str(MCAD_FEATURE_ROOT),
        "model_root": str(MODEL_ROOT),
        "development_feature_root": str(DEVELOPMENT_FEATURE_ROOT),
        "patients": len(info),
        "group_mapping": {"1": "NC", "2": "MCI", "3": "AD"},
        "sex_mapping": {"1": "male -> 1", "2": "female -> 0"},
        "feature_dimensions": [658, 91, 3248],
        "threshold": "original saved threshold; no external tuning",
        "bootstrap_repeats": BOOTSTRAPS,
        "SHAP_enabled": SHAP_ENABLED,
        "SHAP_permutation_pairs": SHAP_PERMUTATIONS,
        "SHAP_output_scale": "final-model log-odds",
        "model_sha256": fingerprints,
        "sklearn_version": sklearn.__version__,
        "patient_independence_confirmed": PATIENT_INDEPENDENCE_CONFIRMED,
        "fitting_on_MCAD": False,
    }
    (OUTPUT_DIR / "运行配置.json").write_text(
        json.dumps(settings, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    export_original_region_percent()
    log("\n全部完成。")
    log(f"完整结果：{OUTPUT_DIR}")
    log("AD vs NC、AD vs MCI：AD为阳性；MCI vs NC：MCI为阳性。")
    log("SHAP正值推动阳性预测，负值推动阴性预测。")
    log("脑区排名反映模型归因，不是因果效应。")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        if OUTPUT_DIR.is_dir():
            (OUTPUT_DIR / "运行错误.log").write_text(
                traceback.format_exc(), encoding="utf-8"
            )
        raise
    finally:
        if OUTPUT_DIR.is_dir() and TEXT_LOG:
            (OUTPUT_DIR / "控制台结果.txt").write_text(
                "\n".join(TEXT_LOG), encoding="utf-8"
            )