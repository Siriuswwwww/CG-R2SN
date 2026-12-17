# -*- coding: utf-8 -*-
"""
MCAD完整外部验证：
量表 + 三类特征 + 已训练模型
    → 预测
    → 控制台文字
    → 指标和预测CSV
    → ROC、混淆矩阵、模型比较图
    → PNG和PDF

不依赖任何前次外部验证输出。
不重新训练、筛选特征或拟合预处理。
"""

from pathlib import Path
import hashlib
import json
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

EXCEL_PATH = Path(
    r"example/data\data_nii\MCAD_info_809_fmriprep_withTIV.xlsx"
)
SHEET_NAME = "Sheet1"

FEATURE_ROOT = Path(r"example/data\data_clean\MCAD\CG")

# 全部文字、表格和图像放在这一个总文件夹。
# 请使用尚不存在或为空的目录。
OUTPUT_DIR = Path(
    r"example/project\result\e4\MCAD_external_result_2"
)

ID_COLUMN = "sub"
GROUP_COLUMN = "Group"
AGE_COLUMN = "Age"
SEX_COLUMN = "Gender"

BOOTSTRAPS = 2000
RANDOM_STATE = 42

# 只有确认MCAD患者未参与原模型开发后，才改为True。
PATIENT_INDEPENDENCE_CONFIRMED = False

KEYS = ["rad", "intra", "inter"]
SUBDIRS = ["radiomics", "CG_R2SN", "other_R2SN"]

TASKS = [
    ("AD_vs_NC", "AD vs NC", 2, 0, "AD", "NC"),
    ("MCI_vs_NC", "MCI vs NC", 1, 0, "MCI", "NC"),
    ("AD_vs_MCI", "AD vs MCI", 2, 1, "AD", "MCI"),
]

MODEL_LABELS = {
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

GROUP_MAP = {1: "NC", 2: "MCI", 3: "AD"}
LABEL_MAP = {"NC": 0, "MCI": 1, "AD": 2}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "axes.unicode_minus": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


# ==================== 2. 通用函数 ====================

TEXT_LOG = []


def log(text=""):
    text = str(text)
    print(text, flush=True)
    TEXT_LOG.append(text)


def save_csv(df, path):
    df.to_csv(path, index=False, encoding="utf-8-sig")


def save_figure(fig, filename):
    folder = OUTPUT_DIR / "figures"
    folder.mkdir(exist_ok=True)

    for extension in ["png", "pdf"]:
        path = folder / f"{filename}.{extension}"
        fig.savefig(
            path,
            dpi=300,
            bbox_inches="tight",
            facecolor="white",
        )
        log(f"图像已保存：{path}")

    plt.close(fig)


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
        raise ValueError("预测概率存在异常。")

    return probability


# ==================== 3. 读取冻结模型 ====================

def load_models():
    bundles = {}
    fingerprints = {}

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
            raise FileNotFoundError(
                f"缺少原训练模型：{path}\n"
                "请修改MODEL_ROOT；不能用MCAD数据重训来替代。"
            )

        # 仅加载自己训练、来源可信的joblib文件。
        bundle = joblib.load(path)

        if not required.issubset(bundle):
            raise ValueError(
                f"{task}模型包缺少字段："
                f"{required - set(bundle)}"
            )

        if bundle["sklearn_version"] != sklearn.__version__:
            raise RuntimeError(
                f"训练scikit-learn版本："
                f"{bundle['sklearn_version']}；"
                f"当前版本：{sklearn.__version__}。"
                "请使用相同训练环境。"
            )

        if list(bundle["modality_keys"]) != KEYS:
            raise ValueError(f"{task}模态顺序不一致。")

        if (
            bundle["positive_label"],
            bundle["negative_label"],
        ) != (positive, negative):
            raise ValueError(f"{task}类别方向不一致。")

        expected_covariates = (
            ["age", "sex"]
            if bundle["use_covariates"] else []
        )
        if list(bundle["covariate_names"]) != expected_covariates:
            raise ValueError(f"{task}协变量顺序不一致。")

        for key, dimension in zip(KEYS, [658, 91, 3248]):
            if len(bundle["feature_names"][key]) != dimension:
                raise ValueError(
                    f"{task}/{key}原始特征数量异常。"
                )

        if not 0 < float(bundle["decision_threshold"]) < 1:
            raise ValueError(f"{task}模型分类阈值异常。")

        bundles[task] = bundle
        fingerprints[task] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()

        counts = {
            key: int(
                bundle["base_pipelines"][key]
                .named_steps["select"]
                .get_support()
                .sum()
            )
            for key in KEYS
        }

        log(
            f"{task}：原入选特征数={counts}，"
            f"使用年龄性别={bundle['use_covariates']}"
        )

    reference = bundles[TASKS[0][0]]["feature_names"]

    for task, bundle in bundles.items():
        for key in KEYS:
            if list(bundle["feature_names"][key]) != list(reference[key]):
                raise ValueError(
                    f"{task}/{key}原始特征顺序与其他任务不一致。"
                )

    return bundles, fingerprints


# ==================== 4. 读取量表 ====================

def load_clinical():
    df = pd.read_excel(
        EXCEL_PATH,
        sheet_name=SHEET_NAME,
        dtype=str,
        keep_default_na=False,
    )
    df.columns = df.columns.astype(str).str.strip()

    required = [
        ID_COLUMN, GROUP_COLUMN,
        AGE_COLUMN, SEX_COLUMN,
    ]
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"量表缺少列：{sorted(missing)}")

    for column in required:
        df[column] = df[column].str.strip()

    df["subject_id"] = df[ID_COLUMN].str.replace(
        r"(?i)\.csv$", "", regex=True
    )

    if (
        df["subject_id"].eq("").any()
        or df["subject_id"].str.contains(
            r'[<>:"/\\|?*]', regex=True
        ).any()
    ):
        raise ValueError("sub存在空值或不合法文件名字符。")

    duplicate = (
        df["subject_id"].str.casefold().duplicated(False)
    )
    if duplicate.any():
        save_csv(
            df.loc[duplicate],
            OUTPUT_DIR / "重复sub记录.csv",
        )
        raise ValueError(
            "sub存在重复。请核实，不能把同一文件重复作为患者。"
        )

    group = pd.to_numeric(
        df[GROUP_COLUMN], errors="coerce"
    )
    df["diagnosis"] = group.map(GROUP_MAP)

    if df["diagnosis"].isna().any():
        save_csv(
            df.loc[df["diagnosis"].isna()],
            OUTPUT_DIR / "Group异常记录.csv",
        )
        raise ValueError("Group存在缺失或非1/2/3值。")

    age = pd.to_numeric(
        df[AGE_COLUMN], errors="coerce"
    )
    invalid_age = df[AGE_COLUMN].ne("") & (
        age.isna() | ~np.isfinite(age)
    )
    if invalid_age.any():
        raise ValueError("Age存在无法识别的非空值。")

    raw_sex = pd.to_numeric(
        df[SEX_COLUMN], errors="coerce"
    )
    invalid_sex = (
        df[SEX_COLUMN].ne("")
        & ~raw_sex.isin([1, 2])
    )
    if invalid_sex.any():
        raise ValueError("Gender应为男1、女2。")

    df["age"] = age

    # 原训练模型：男1，女0。
    df["sex"] = raw_sex.map({1: 1.0, 2: 0.0})
    df["label"] = df["diagnosis"].map(LABEL_MAP)

    return df[
        ["subject_id", "diagnosis", "label", "age", "sex"]
    ].copy()


# ==================== 5. 特征读取及顺序检查 ====================

def load_features(subject_id, expected_names):
    name = subject_id + ".csv"

    paths = [
        FEATURE_ROOT / sub / name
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
                f"{path}形状为{table.shape}，期望{shape}。"
            )

    other_rois = np.setdiff1d(
        np.arange(1, 247),
        np.arange(175, 189),
    )

    if list(tables[2].index.astype(str)) != [
        str(i) for i in range(175, 189)
    ]:
        raise ValueError("外部网络行顺序必须为175–188。")

    if list(tables[2].columns.astype(str)) != [
        str(i) for i in other_rois
    ]:
        raise ValueError("外部网络列编号或顺序不一致。")

    names = {key: [] for key in KEYS}

    for i in range(14):
        hemisphere = "L" if i % 2 == 0 else "R"
        region = i // 2 + 1

        names["rad"].extend(
            f"Rad_R{region}_{hemisphere}_{column}"
            for column in tables[0].columns
        )

        for j in range(i + 1, 14):
            target_hemi = "L" if j % 2 == 0 else "R"
            names["intra"].append(
                f"Intra_R{region}{hemisphere}-"
                f"R{j // 2 + 1}{target_hemi}"
            )

        names["inter"].extend(
            f"Inter_R{region}{hemisphere}_{column}"
            for column in tables[2].columns
        )

    for key in KEYS:
        if names[key] != list(expected_names[key]):
            raise ValueError(
                f"{subject_id}/{key}特征名称或顺序"
                "与原模型不一致。"
            )

    values = [
        table.to_numpy(dtype=float, copy=True)
        for table in tables
    ]

    features = [
        values[0].flatten(),
        # 与原训练代码一致：严格上三角91条边。
        values[1][np.triu_indices(14, k=1)],
        values[2].flatten(),
    ]

    for feature in features:
        feature[~np.isfinite(feature)] = np.nan

    return features


def prepare_data(clinical, expected_names):
    arrays = [[], [], []]
    accepted = []
    missing_files = []
    errors = []
    missing_values = []

    for row in clinical.itertuples(index=False):
        paths = [
            FEATURE_ROOT / sub / (row.subject_id + ".csv")
            for sub in SUBDIRS
        ]
        absent = [
            str(path) for path in paths
            if not path.is_file()
        ]

        if absent:
            missing_files.append({
                "subject_id": row.subject_id,
                "diagnosis": row.diagnosis,
                "missing_paths": "；".join(absent),
            })
            continue

        try:
            features = load_features(
                row.subject_id, expected_names
            )
        except (ValueError, TypeError, OSError) as exc:
            errors.append({
                "subject_id": row.subject_id,
                "reason": str(exc),
            })
            continue

        for destination, values in zip(arrays, features):
            destination.append(values)

        accepted.append(row._asdict())

        missing_values.append({
            "subject_id": row.subject_id,
            **{
                f"{key}_missing": int(np.isnan(values).sum())
                for key, values in zip(KEYS, features)
            },
            "age_missing": bool(pd.isna(row.age)),
            "sex_missing": bool(pd.isna(row.sex)),
        })

    save_csv(
        pd.DataFrame(
            missing_files,
            columns=[
                "subject_id", "diagnosis", "missing_paths"
            ],
        ),
        OUTPUT_DIR / "缺少特征文件的患者.csv",
    )
    save_csv(
        pd.DataFrame(
            errors, columns=["subject_id", "reason"]
        ),
        OUTPUT_DIR / "特征读取异常.csv",
    )

    if errors:
        raise ValueError(
            "特征格式或顺序异常，已停止。"
            "请查看特征读取异常.csv。"
        )

    if not accepted:
        raise ValueError("没有三类特征完整的患者。")

    info = pd.DataFrame(accepted)

    if set(info["diagnosis"]) != {"NC", "MCI", "AD"}:
        raise ValueError(
            "最终纳入队列未包含全部NC/MCI/AD三类，"
            "无法完整评价三个任务。"
        )

    X = [
        np.asarray(values, dtype=float)
        for values in arrays
    ]

    cov = info[["age", "sex"]].to_numpy(
        dtype=float, copy=True
    )
    cov[~np.isfinite(cov)] = np.nan

    save_csv(
        info, OUTPUT_DIR / "外部验证纳入队列.csv"
    )
    save_csv(
        pd.DataFrame(missing_values),
        OUTPUT_DIR / "缺失值报告.csv",
    )

    log(f"\n量表人数：{len(clinical)}")
    log(f"文件缺失跳过：{len(missing_files)}")
    log(f"最终纳入：{len(info)}")
    log(info["diagnosis"].value_counts().to_string())
    log("\n年龄、性别缺失数：")
    log(info[["age", "sex"]].isna().sum().to_string())

    return info, X, cov


# ==================== 6. 指标与Bootstrap ====================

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
    groups = [
        np.flatnonzero(y == 0),
        np.flatnonzero(y == 1),
    ]

    keys = [
        "AUC", "ACC", "SEN", "SPE",
        "PPV", "NPV", "F1", "Brier",
    ]
    samples = {key: [] for key in keys}

    for _ in range(BOOTSTRAPS):
        index = np.concatenate([
            rng.choice(group, len(group), replace=True)
            for group in groups
        ])

        metrics = calculate_metrics(
            y[index], probability[index], threshold
        )

        for key in keys:
            samples[key].append(metrics[key])

    result = {}

    for key, values in samples.items():
        values = np.asarray(values, dtype=float)
        values = values[np.isfinite(values)]

        if len(values):
            low, high = np.percentile(
                values, [2.5, 97.5]
            )
        else:
            low, high = np.nan, np.nan

        result[f"{key}_CI_low"] = float(low)
        result[f"{key}_CI_high"] = float(high)
        result[f"{key}_CI_valid"] = len(values)

    return result


def print_metrics(row):
    labels = {
        "AUC": "AUC",
        "ACC": "准确率",
        "SEN": "敏感度",
        "SPE": "特异度",
        "PPV": "阳性预测值",
        "NPV": "阴性预测值",
        "F1": "F1",
        "Brier": "Brier评分",
    }
    percentages = {"ACC", "SEN", "SPE", "PPV", "NPV"}

    log(f"\n【{MODEL_LABELS[row['model']]}】")
    log(
        f"人数={row['N']}；阳性={row['N_positive']}；"
        f"阴性={row['N_negative']}；"
        f"阈值={row['threshold']:g}"
    )

    for key, label in labels.items():
        def fmt(value):
            if pd.isna(value):
                return "不可用"
            if key in percentages:
                return f"{value:.2%}"
            return f"{value:.3f}"

        log(
            f"{label}：{fmt(row[key])}"
            f"（95% CI："
            f"{fmt(row[key + '_CI_low'])}–"
            f"{fmt(row[key + '_CI_high'])}）"
        )

    log(
        f"TN={row['TN']}，FP={row['FP']}，"
        f"FN={row['FN']}，TP={row['TP']}"
    )


# ==================== 7. 原图风格：ROC和混淆矩阵 ====================

def plot_evaluation(packs):
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))

    for column, pack in enumerate(packs):
        y = pack["y"]
        probability = pack["probabilities"]["stacking"]
        metrics = pack["metrics"]["stacking"]

        ax = axes[0, column]
        fpr, tpr, _ = roc_curve(y, probability)

        ax.plot(
            fpr, tpr,
            color="#e74c3c", linewidth=2.5,
            label=(
                f"AUC = {metrics['AUC']:.3f}\n"
                f"95% CI: {metrics['AUC_CI_low']:.3f}"
                f"–{metrics['AUC_CI_high']:.3f}"
            ),
        )
        ax.plot(
            [0, 1], [0, 1],
            "--", color="gray", linewidth=1,
        )
        ax.set(
            xlim=(0, 1), ylim=(0, 1.02),
            xlabel="False Positive Rate",
            ylabel="True Positive Rate",
            title=f"{pack['title']} (N={len(y)})",
        )
        ax.legend(loc="lower right", frameon=False)
        ax.grid(alpha=0.15)

        ax = axes[1, column]
        matrix = np.array([
            [metrics["TN"], metrics["FP"]],
            [metrics["FN"], metrics["TP"]],
        ])

        image = ax.imshow(
            matrix, cmap="Blues", vmin=0
        )
        colorbar = fig.colorbar(
            image, ax=ax,
            fraction=0.046, pad=0.04,
        )
        colorbar.set_label("Number of patients")
        colorbar.locator = MaxNLocator(
            nbins=5, integer=True
        )
        colorbar.update_ticks()

        labels = [
            pack["negative_name"],
            pack["positive_name"],
        ]
        ax.set_xticks([0, 1], labels=labels)
        ax.set_yticks([0, 1], labels=labels)
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("True label")

        for i in range(2):
            for j in range(2):
                ax.text(
                    j, i, str(matrix[i, j]),
                    ha="center", va="center",
                    fontsize=18,
                    color=(
                        "white"
                        if matrix[i, j] > matrix.max() / 2
                        else "black"
                    ),
                )

        ax.set_title(
            f"ACC={metrics['ACC']:.3f}  "
            f"SEN={metrics['SEN']:.3f}  "
            f"SPE={metrics['SPE']:.3f}"
        )

    fig.suptitle(
        "Cingulate Cortex Stacking\n"
        "MCAD External Validation",
        fontsize=17,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.92], h_pad=3)
    save_figure(fig, "MCAD_stacking_evaluation")


# ==================== 8. 单模态与集成ROC对比 ====================

def plot_comparison(packs):
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.8))

    for ax, pack in zip(axes, packs):
        for key in [*KEYS, "stacking"]:
            probability = pack["probabilities"][key]
            metrics = pack["metrics"][key]
            fpr, tpr, _ = roc_curve(
                pack["y"], probability
            )

            ax.plot(
                fpr, tpr,
                color=COLORS[key],
                linewidth=2.6 if key == "stacking" else 1.9,
                linestyle="--" if key == "stacking" else "-",
                label=(
                    f"{MODEL_LABELS[key]}: "
                    f"{metrics['AUC']:.3f} "
                    f"[{metrics['AUC_CI_low']:.3f}, "
                    f"{metrics['AUC_CI_high']:.3f}]"
                ),
            )

        ax.plot(
            [0, 1], [0, 1],
            "--", color="0.65", linewidth=1,
        )
        ax.set(
            xlim=(0, 1), ylim=(0, 1.02),
            xlabel="1 - Specificity",
            ylabel="Sensitivity",
            title=pack["title"],
        )
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(
            loc="lower right",
            fontsize=8, frameon=False,
        )
        ax.grid(alpha=0.12)

    fig.suptitle(
        "MCAD External Validation\n"
        "Single-source SVMs and Stacking",
        fontsize=16,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.88])
    save_figure(fig, "MCAD_model_ROC_comparison")


# ==================== 9. 完整运行入口 ====================

def main():
    if BOOTSTRAPS < 1:
        raise ValueError("BOOTSTRAPS必须大于0。")

    if OUTPUT_DIR.exists():
        if not OUTPUT_DIR.is_dir() or any(OUTPUT_DIR.iterdir()):
            raise FileExistsError(
                f"输出目录非空或不是文件夹：{OUTPUT_DIR}\n"
                "请将OUTPUT_DIR改为一个新的目录，防止混入旧结果。"
            )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not PATIENT_INDEPENDENCE_CONFIRMED:
        warnings.warn(
            "尚未确认MCAD患者与原开发队列无重叠。"
            "这不阻止预测，但最终需核实患者独立性。"
        )

    log("开始MCAD完整外部验证。")
    log("模型保持冻结，MCAD不参与任何拟合。")

    bundles, fingerprints = load_models()
    clinical = load_clinical()

    reference_names = bundles[
        TASKS[0][0]
    ]["feature_names"]

    info, X, cov = prepare_data(
        clinical, reference_names
    )

    summary = []
    packs = []

    for task_index, task_config in enumerate(TASKS):
        (
            task, title, positive, negative,
            positive_name, negative_name,
        ) = task_config

        bundle = bundles[task]

        mask = info["label"].isin(
            [positive, negative]
        ).to_numpy()

        task_info = info.loc[mask].reset_index(drop=True)
        y = (
            task_info["label"].to_numpy() == positive
        ).astype(int)

        # 三个原基模型：内部已包含训练好的预处理和筛选器。
        base_probability = np.column_stack([
            positive_probability(
                bundle["base_pipelines"][key],
                X[m][mask],
            )
            for m, key in enumerate(KEYS)
        ])

        # 原元层输入：三个概率，以及可选的年龄、性别。
        meta_input = (
            np.column_stack([
                base_probability, cov[mask]
            ])
            if bundle["use_covariates"]
            else base_probability
        )

        stacking_probability = positive_probability(
            bundle["meta_pipeline"], meta_input
        )

        threshold = float(
            bundle["decision_threshold"]
        )

        probabilities = {
            key: base_probability[:, m]
            for m, key in enumerate(KEYS)
        }
        probabilities["stacking"] = stacking_probability

        folder = OUTPUT_DIR / task
        folder.mkdir(exist_ok=True)

        predictions = task_info.copy()
        predictions["y_true"] = y
        predictions["positive_diagnosis"] = positive_name
        predictions["negative_diagnosis"] = negative_name

        for key in KEYS:
            predictions[
                f"{key}_final_probability"
            ] = probabilities[key]

        predictions[
            "stacking_probability"
        ] = stacking_probability

        predictions[
            "stacking_score_log_odds"
        ] = np.asarray(
            bundle["meta_pipeline"].decision_function(
                meta_input
            )
        ).ravel()

        predictions["y_pred"] = (
            stacking_probability >= threshold
        ).astype(int)

        save_csv(
            predictions,
            folder / "external_predictions.csv",
        )

        log("\n" + "=" * 65)
        log(f"任务：{title}")

        task_metrics = {}

        for model_index, key in enumerate(
            [*KEYS, "stacking"]
        ):
            cutoff = (
                threshold if key == "stacking" else 0.5
            )
            probability = probabilities[key]

            result = {
                "task": task,
                "model": key,
                "threshold": cutoff,
                "model_sha256": fingerprints[task],
                "patient_independence_confirmed": (
                    PATIENT_INDEPENDENCE_CONFIRMED
                ),
                **calculate_metrics(
                    y, probability, cutoff
                ),
                **bootstrap_ci(
                    y, probability, cutoff,
                    RANDOM_STATE
                    + task_index * 100
                    + model_index,
                ),
            }

            task_metrics[key] = result
            summary.append(result)
            print_metrics(result)

            fpr, tpr, roc_thresholds = roc_curve(
                y, probability
            )
            save_csv(
                pd.DataFrame({
                    "FPR": fpr,
                    "TPR": tpr,
                    "threshold": roc_thresholds,
                }),
                folder / f"{key}_ROC_points.csv",
            )

        save_csv(
            pd.DataFrame(task_metrics.values()),
            folder / "external_metrics.csv",
        )

        packs.append({
            "task": task,
            "title": title,
            "positive_name": positive_name,
            "negative_name": negative_name,
            "y": y,
            "probabilities": probabilities,
            "metrics": task_metrics,
        })

    save_csv(
        pd.DataFrame(summary),
        OUTPUT_DIR / "all_tasks_external_metrics.csv",
    )

    plot_evaluation(packs)
    plot_comparison(packs)

    settings = {
        "clinical_file": str(EXCEL_PATH),
        "sheet_name": SHEET_NAME,
        "feature_root": str(FEATURE_ROOT),
        "model_root": str(MODEL_ROOT),
        "patients": len(info),
        "group_mapping": {
            "1": "NC", "2": "MCI", "3": "AD"
        },
        "gender_mapping": {
            "1": "Male -> model 1",
            "2": "Female -> model 0",
        },
        "age_column": AGE_COLUMN,
        "feature_dimensions": {
            "rad": 658,
            "intra": 91,
            "inter": 3248,
        },
        "intra_representation": (
            "14x14 strict upper triangle, k=1"
        ),
        "bootstrap_repeats": BOOTSTRAPS,
        "bootstrap_method": (
            "patient-level class-stratified "
            "percentile 95% CI; frozen models"
        ),
        "patient_independence_confirmed": (
            PATIENT_INDEPENDENCE_CONFIRMED
        ),
        "sklearn_version": sklearn.__version__,
        "model_sha256": fingerprints,
        "fitting_on_MCAD": False,
    }

    (OUTPUT_DIR / "运行配置.json").write_text(
        json.dumps(
            settings, ensure_ascii=False, indent=2
        ),
        encoding="utf-8",
    )

    log("\n全部完成。")
    log("AD vs NC、AD vs MCI：AD为阳性。")
    log("MCI vs NC：MCI为阳性。")
    log(f"完整结果保存于：{OUTPUT_DIR}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback

        # 保存已产生的运行信息和错误，便于排查。
        if OUTPUT_DIR.is_dir():
            (OUTPUT_DIR / "运行错误.log").write_text(
                traceback.format_exc(),
                encoding="utf-8",
            )
        raise
    finally:
        if OUTPUT_DIR.is_dir() and TEXT_LOG:
            (OUTPUT_DIR / "控制台结果.txt").write_text(
                "\n".join(TEXT_LOG),
                encoding="utf-8",
            )