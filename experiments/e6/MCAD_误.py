import os
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from packaging.version import Version
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import ParameterGrid, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


# ==================== 1. 原始数据路径 ====================
INTERNAL_EXCEL = Path(os.environ.get("CG_INTERNAL_EXCEL", r"example/data\data_nii\特征汇总.xlsx"))
INTERNAL_ROOT = Path(os.environ.get("CG_INTERNAL_ROOT", r"example/data\data_clean\R2SN"))

CENTERS = ("T2", "T3", "T4")
CG_DIRS = {
    center: INTERNAL_ROOT / center / f"{center}_CG"
    for center in CENTERS
}
H_DIRS = {
    center: INTERNAL_ROOT / center / f"{center}_H"
    for center in CENTERS
}

MCAD_EXCEL = Path(os.environ.get("CG_MCAD_EXCEL", r"example/data\data_nii\MCAD_info_809_fmriprep_withTIV.xlsx"))
MCAD_ROOT = Path(os.environ.get("CG_MCAD_ROOT", r"example/data\data_clean\MCAD"))

SAVE_ROOT = Path(os.environ.get("CG_SAVE_ROOT", r"example/project\result\e6\result2_误分类"))

SEED = 42
N_SPLITS = 5
THRESHOLD = 0.5

TASKS = [
    ("AD_vs_NC", "AD", "NC"),
    ("MCI_vs_NC", "MCI", "NC"),
    ("AD_vs_MCI", "AD", "MCI"),
]

ROI_IDS = {
    "CG": np.arange(175, 189),
    "H": np.array([215, 216, 217, 218]),
}

SOURCE_NAMES = ("radiomics", "intra", "inter")
GRID = {
    "C": [0.1, 1.0, 10.0],
    "gamma": ["scale", 0.001, 0.01],
}

GROUPS = {
    (True, False): "扣带回正确_海马错误",
    (False, True): "海马正确_扣带回错误",
    (False, False): "两者都错误",
    (True, True): "两者都正确",
}
OUTCOMES = {(0, 0): "TN", (0, 1): "FP", (1, 0): "FN", (1, 1): "TP"}


# ==================== 2. 读取量表和原始特征 ====================
def save_csv(table, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, encoding="utf-8-sig")


def numeric_array(values):
    array = np.array(values, dtype=float, copy=True)
    array[~np.isfinite(array)] = np.nan
    return array


def internal_sex(value):
    value = str(value).strip().lower()
    if "男" in value or value in {"male", "m", "1", "1.0"}:
        return 1.0
    if "女" in value or value in {"female", "f", "0", "0.0"}:
        return 0.0
    return np.nan


def load_clinical(external):
    if external:
        raw = pd.read_excel(
            MCAD_EXCEL, sheet_name="Sheet1", dtype=str, keep_default_na=False
        )
        raw.columns = raw.columns.astype(str).str.strip()
        ids = raw["sub"].str.strip().str.replace(r"(?i)\.csv$", "", regex=True)
        diagnosis = pd.to_numeric(raw["Group"], errors="coerce").map({
            1: "NC", 2: "MCI", 3: "AD"
        })
        age = pd.to_numeric(raw["Age"], errors="coerce")
        gender = pd.to_numeric(raw["Gender"], errors="coerce")
        if (raw["Age"].str.strip().ne("") & ~np.isfinite(age)).any():
            raise ValueError("MCAD 量表的 Age 含有无效数值。")
        if (raw["Gender"].str.strip().ne("") & ~gender.isin([1, 2])).any():
            raise ValueError("MCAD 量表的 Gender 应为男 1、女 2，或留空。")
        sex = gender.map({1: 1.0, 2: 0.0})
        if diagnosis.isna().any():
            raise ValueError("MCAD 量表的 Group 应为 1=NC、2=MCI、3=AD。")
    else:
        raw = pd.read_excel(INTERNAL_EXCEL)
        raw = raw.loc[raw["临床诊断"].isin(["NC", "MCI", "AD"])].copy()
        ids = raw["subject_id"].astype("string").str.strip()
        diagnosis = raw["临床诊断"]
        age = pd.to_numeric(raw["年龄"], errors="coerce")
        sex = raw["性别"].map(internal_sex)

    if (
        ids.isna().any()
        or ids.eq("").any()
        or ids.str.casefold().duplicated().any()
        or ids.str.contains(r'[<>:"/\\|?*]', regex=True, na=False).any()
    ):
        raise ValueError("量表有空白、重复或不能作为文件名的受试者 ID。")

    info = pd.DataFrame({
        "subject_id": ids,
        "diagnosis": diagnosis,
        "age": age,
        "sex": sex,
    })
    if external and "MMSE" in raw.columns:
        mmse = pd.to_numeric(raw["MMSE"], errors="coerce")
        info["MMSE"] = mmse.where(mmse.between(0, 30))
    return info.reset_index(drop=True)


def find_files(subject_id, region, external):
    subdirs = ("radiomics", f"{region}_R2SN", "other_R2SN")
    if external:
        bases = {None: MCAD_ROOT / region}
    else:
        bases = CG_DIRS if region == "CG" else H_DIRS

    matches = []
    for center, base in bases.items():
        paths = [base / subdir / f"{subject_id}.csv" for subdir in subdirs]
        if all(path.is_file() for path in paths):
            matches.append((center, paths))

    if len(matches) > 1:
        raise ValueError(f"{region}/{subject_id} 在多个内部中心都有完整特征。")
    return matches[0] if matches else (None, None)


def read_features(paths, region, external):
    rad = pd.read_csv(paths[0])
    intra = pd.read_csv(paths[1], header=None)
    inter = pd.read_csv(paths[2], index_col=0)

    rois = ROI_IDS[region]
    n = len(rois)
    others = np.setdiff1d(np.arange(1, 247), rois)
    expected = [(n, 47), (n, n), (n, len(others))]
    actual = [rad.shape, intra.shape, inter.shape]
    if actual != expected:
        raise ValueError(f"{paths[0].stem}/{region} 形状为 {actual}，期望 {expected}。")

    inter_rows = tuple(inter.index.astype(str))
    inter_cols = tuple(inter.columns.astype(str))
    if external:
        if inter_rows != tuple(rois.astype(str)):
            raise ValueError(f"{paths[2]} 的外部连接行顺序与 BNA ROI 不一致。")
        if inter_cols != tuple(others.astype(str)):
            raise ValueError(f"{paths[2]} 的外部连接列顺序与 BNA ROI 不一致。")

    # 内部连接只读取严格上三角。海马文件的对角线 1 不参与建模。
    edges = np.triu_indices(n, k=1)
    vectors = [
        numeric_array(rad).ravel(),
        numeric_array(intra)[edges],
        numeric_array(inter).ravel(),
    ]
    schema = (tuple(rad.columns.astype(str)), inter_rows, inter_cols)
    return vectors, schema


def load_region(info, region, external, training_schema=None):
    cohort = "MCAD" if external else "内部"
    rows, centers, features, missing = [], [], [], []
    reference = None

    for row in info.itertuples(index=False):
        center, paths = find_files(row.subject_id, region, external)
        if paths is None:
            missing.append({"subject_id": row.subject_id, "diagnosis": row.diagnosis})
            continue

        vectors, schema = read_features(paths, region, external)
        if reference is None:
            reference = schema
        elif schema != reference:
            raise ValueError(f"{cohort}/{region}/{row.subject_id} 的特征表头或行列顺序不一致。")

        if training_schema is not None:
            # 影像组学表头和外部目标 ROI 的列号必须与训练数据逐项一致。
            if schema[0] != training_schema[0] or schema[2] != training_schema[2]:
                raise ValueError(
                    f"{region}/{row.subject_id} 的 MCAD 特征列与内部训练数据不一致。"
                )

        rows.append(row.subject_id)
        centers.append(center)
        features.append(vectors)

    save_csv(
        pd.DataFrame(missing, columns=["subject_id", "diagnosis"]),
        SAVE_ROOT / f"{cohort}_{region}_缺少完整特征.csv",
    )
    if not rows:
        raise ValueError(f"{cohort}/{region} 找不到三类特征都齐全的受试者。")

    indexed = info.set_index("subject_id").loc[rows].copy()
    indexed["center"] = centers
    matrices = [np.vstack(source) for source in zip(*features)]
    print(f"{cohort} {region}：纳入 {len(rows)} 人，三类维数 {[x.shape[1] for x in matrices]}")
    return indexed, matrices, reference


# ==================== 3. 沿用原来的 Stacking 方法 ====================
def positive_probability(model, x):
    columns = np.flatnonzero(model.classes_ == 1)
    if len(columns) != 1:
        raise ValueError("模型缺少唯一的阳性类别 1。")
    probability = model.predict_proba(x)[:, columns[0]]
    if not np.isfinite(probability).all():
        raise ValueError("模型产生了无效概率。")
    return probability


def make_selector(seed):
    params = {
        "C": 0.5,
        "l1_ratio": 0.5,
        "solver": "saga",
        "class_weight": "balanced",
        "max_iter": 20000,
        "tol": 1e-4,
        "random_state": seed,
    }
    if Version(sklearn.__version__) < Version("1.8"):
        params["penalty"] = "elasticnet"

    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scaler", StandardScaler()),
        ("select", SelectFromModel(LogisticRegression(**params), threshold=1e-8)),
    ])


def fit_source(x_train, y, x_mcad, folds, seed):
    prep = make_selector(seed)
    train = prep.fit_transform(x_train, y)
    external = prep.transform(x_mcad)

    best_auc = -np.inf
    for params in ParameterGrid(GRID):
        oof = np.empty(len(y), dtype=float)
        models, scores = [], []

        for fold_number, (fit_rows, val_rows) in enumerate(folds, start=1):
            if train.shape[1]:
                model = SVC(
                    **params, kernel="rbf", probability=True,
                    class_weight="balanced", random_state=seed + fold_number,
                    cache_size=256,
                )
            else:
                model = DummyClassifier(strategy="prior")

            model.fit(train[fit_rows], y[fit_rows])
            oof[val_rows] = positive_probability(model, train[val_rows])
            scores.append(roc_auc_score(y[val_rows], oof[val_rows]))
            models.append(model)

        auc = float(np.mean(scores))
        if auc > best_auc:
            best_auc = auc
            best_oof = oof
            best_models = models
            best_params = params

    probability = np.column_stack([
        positive_probability(model, external) for model in best_models
    ]).mean(axis=1)
    return best_oof, probability, best_params, best_auc, train.shape[1]


def make_meta():
    covariates = Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scaler", StandardScaler()),
    ])
    preprocess = ColumnTransformer([
        ("probabilities", "passthrough", [0, 1, 2]),
        ("covariates", covariates, [3, 4]),
    ])

    penalty = (
        {"l1_ratio": 0.0}
        if Version(sklearn.__version__) >= Version("1.8")
        else {"penalty": "l2"}
    )
    lr = LogisticRegression(
        C=1.0, solver="lbfgs", class_weight="balanced",
        max_iter=3000, random_state=SEED, **penalty,
    )
    return Pipeline([("preprocess", preprocess), ("lr", lr)])


def fit_and_predict(train_x, y, train_cov, mcad_x, mcad_cov, folds, region):
    oof_columns, mcad_columns, tuning = [], [], []

    for m, source in enumerate(SOURCE_NAMES):
        oof, mcad_p, params, auc, selected = fit_source(
            train_x[m], y, mcad_x[m], folds, SEED + 100 + m * 1000
        )
        oof_columns.append(oof)
        mcad_columns.append(mcad_p)
        tuning.append({
            "脑区": region, "特征来源": source, "入选特征数": selected,
            "C": params["C"], "gamma": params["gamma"], "五折平均AUC": auc,
        })
        print(f"  {region}/{source}：入选 {selected} 项，五折 AUC={auc:.4f}")

    meta_train = np.column_stack([*oof_columns, train_cov])
    meta_mcad = np.column_stack([*mcad_columns, mcad_cov])
    meta = make_meta().fit(meta_train, y)
    return positive_probability(meta, meta_mcad), tuning


# ==================== 4. 分类、配对和误分类记录 ====================
def take_rows(region_data, ids):
    info, matrices, _ = region_data
    positions = info.index.get_indexer(ids)
    if (positions < 0).any():
        raise ValueError("存在无法对应到特征矩阵的受试者。")
    return [matrix[positions] for matrix in matrices]


def add_prediction(table, region, probability, positive, negative):
    predicted = (probability >= THRESHOLD).astype(int)
    actual = table["y_true"].to_numpy()
    table[f"{region}_阳性概率"] = probability
    table[f"{region}_预测诊断"] = np.where(predicted == 1, positive, negative)
    table[f"{region}_是否正确"] = predicted == actual
    table[f"{region}_分类结果"] = [
        OUTCOMES[pair] for pair in zip(actual, predicted)
    ]


def main():
    if Version(sklearn.__version__) < Version("1.2"):
        raise RuntimeError("需要 scikit-learn >= 1.2。")

    internal_info = load_clinical(external=False)
    mcad_info = load_clinical(external=True)

    internal = {
        region: load_region(internal_info, region, external=False)
        for region in ROI_IDS
    }
    external = {
        region: load_region(
            mcad_info, region, external=True, training_schema=internal[region][2]
        )
        for region in ROI_IDS
    }

    cg_internal = internal["CG"][0]
    h_internal = internal["H"][0]
    common_internal = cg_internal.index.intersection(h_internal.index, sort=False)
    if not cg_internal.loc[common_internal, "center"].equals(
        h_internal.loc[common_internal, "center"]
    ):
        raise ValueError("内部数据中，同一 ID 的扣带回和海马中心不一致。")

    # 原脚本先在全部可用的内部 CG 样本上划分，再取有海马特征的交集。
    train_rows, _ = train_test_split(
        np.arange(len(cg_internal)), test_size=0.20,
        stratify=cg_internal["diagnosis"], random_state=SEED,
    )
    split = cg_internal.reset_index()
    split["内部划分"] = "内部留出"
    split.loc[train_rows, "内部划分"] = "训练"
    split["有海马特征"] = split["subject_id"].isin(h_internal.index)
    save_csv(split, SAVE_ROOT / "内部受试者划分.csv")

    train_ids = cg_internal.index[
        split["内部划分"].eq("训练") & split["有海马特征"]
    ]
    development = cg_internal.loc[train_ids]

    cg_external = external["CG"][0]
    h_external = external["H"][0]
    all_mcad_ids = cg_external.index.union(h_external.index, sort=False)
    paired_ids = cg_external.index.intersection(h_external.index, sort=False)

    internal_ids_folded = set(internal_info["subject_id"].str.casefold())
    overlap = [sid for sid in all_mcad_ids if sid.casefold() in internal_ids_folded]
    if overlap:
        save_csv(pd.DataFrame({"subject_id": overlap}), SAVE_ROOT / "疑似跨队列编号重叠.csv")
        raise ValueError("内部与 MCAD 有相同 ID，请先核实重叠报告。")

    unpaired = all_mcad_ids.difference(paired_ids, sort=False)
    save_csv(pd.DataFrame({
        "subject_id": unpaired,
        "有扣带回特征": unpaired.isin(cg_external.index),
        "有海马特征": unpaired.isin(h_external.index),
    }), SAVE_ROOT / "MCAD未配对受试者.csv")

    mcad_paired = cg_external.loc[paired_ids]
    print(f"\n内部共同训练 {len(development)} 人，MCAD 共同配对 {len(mcad_paired)} 人。")

    summary = []
    for task, positive, negative in TASKS:
        train = development.loc[development["diagnosis"].isin([positive, negative])]
        test = mcad_paired.loc[mcad_paired["diagnosis"].isin([positive, negative])]
        y = train["diagnosis"].eq(positive).to_numpy(dtype=int)

        if np.bincount(y, minlength=2).min() < N_SPLITS:
            raise ValueError(f"{task} 的内部共同训练集有一类少于 5 人。")
        if test["diagnosis"].nunique() != 2:
            raise ValueError(f"{task} 的 MCAD 配对样本缺少一个诊断组。")

        folds = list(StratifiedKFold(
            n_splits=N_SPLITS, shuffle=True, random_state=SEED
        ).split(np.zeros(len(y)), y))
        train_cov = numeric_array(train[["age", "sex"]])
        test_cov = numeric_array(test[["age", "sex"]])

        table = test.drop(columns="center").reset_index()
        table.insert(0, "task", task)
        table["y_true"] = table["diagnosis"].eq(positive).astype(int)

        print(f"\n{task}：内部训练 {len(train)} 人，MCAD 配对测试 {len(test)} 人。")
        tuning = []
        for region in ROI_IDS:
            probability, details = fit_and_predict(
                take_rows(internal[region], train.index),
                y, train_cov,
                take_rows(external[region], test.index),
                test_cov, folds, region,
            )
            add_prediction(table, region, probability, positive, negative)
            tuning.extend(details)

        table["误分类分组"] = [
            GROUPS[pair] for pair in zip(table["CG_是否正确"], table["H_是否正确"])
        ]
        folder = SAVE_ROOT / task
        save_csv(table, folder / "全部配对预测.csv")
        save_csv(pd.DataFrame(tuning), folder / "训练参数.csv")

        counts = []
        for group in GROUPS.values():
            members = table.loc[table["误分类分组"].eq(group)]
            save_csv(members, folder / f"{group}.csv")
            counts.append({
                "任务": task,
                "分组": group,
                "人数": len(members),
                "配对总人数": len(table),
                "占比": len(members) / len(table),
                "阳性诊断": positive,
                "真实阳性人数": int(members["diagnosis"].eq(positive).sum()),
                "阴性诊断": negative,
                "真实阴性人数": int(members["diagnosis"].eq(negative).sum()),
            })
        summary.extend(counts)
        save_csv(pd.DataFrame(counts), folder / "分组人数汇总.csv")
        print(pd.DataFrame(counts)[["分组", "人数", "配对总人数"]].to_string(index=False))

    save_csv(pd.DataFrame(summary), SAVE_ROOT / "三个任务分组汇总.csv")
    print(f"\n完成，结果目录 {SAVE_ROOT}")


if __name__ == '__main__':
    main()
