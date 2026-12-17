from pathlib import Path

import pandas as pd


# 原脚本的结果目录和临床总表
RESULT_DIR = Path(r"example/project\result\e5\result_3")
CLINICAL_FILE = Path(r"example/data\data_nii\特征汇总.xlsx")

# 本次误分类结果的保存目录
SAVE_DIR = Path(r"example/project\result\e6\result1_误分类")
THRESHOLD = 0.5

# 保持与原脚本一致的阳性、阴性定义
TASKS = [
    ("AD vs NC", "AD", "NC"),
    ("MCI vs NC", "MCI", "NC"),
    ("AD vs MCI", "AD", "MCI"),
]

GROUPS = {
    (True, True): "两者都正确",
    (True, False): "扣带回正确_海马错误",
    (False, True): "海马正确_扣带回错误",
    (False, False): "两者都错误",
}


def load_mmse():
    if not CLINICAL_FILE.is_file():
        print("未找到临床总表，本次名单省略 MMSE。")
        return None

    clinical = pd.read_excel(
        CLINICAL_FILE,
        dtype={"subject_id": "string"},
    )
    if not {"subject_id", "MMSE"}.issubset(clinical.columns):
        print("临床总表缺少 subject_id 或 MMSE，本次名单省略 MMSE。")
        return None

    clinical = clinical[["subject_id", "MMSE"]].copy()
    clinical["subject_id"] = clinical["subject_id"].str.strip()
    clinical = clinical.dropna(subset=["subject_id"])
    clinical = clinical.loc[clinical["subject_id"].ne("")].copy()

    if clinical["subject_id"].duplicated().any():
        print("临床总表有重复 subject_id，本次名单省略 MMSE。")
        return None

    mmse = pd.to_numeric(clinical["MMSE"], errors="coerce")
    clinical["MMSE"] = mmse.where(mmse.between(0, 30))
    return clinical.set_index("subject_id")["MMSE"]


def analyze_task(task, positive, negative, source, mmse):
    df = pd.read_csv(
        source,
        dtype={"subject_id": "string"},
        keep_default_na=False,
    )

    required = {"subject_id", "diagnosis", "y_true", "CG", "H"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{task} 的配对表缺少列 {sorted(missing)}")
    if df.empty:
        raise ValueError(f"{task} 的配对表没有测试受试者")

    df["subject_id"] = df["subject_id"].str.strip()
    if df["subject_id"].eq("").any() or df["subject_id"].duplicated().any():
        raise ValueError(f"{task} 的 subject_id 为空或重复")

    df["y_true"] = pd.to_numeric(df["y_true"], errors="coerce")
    expected = df["diagnosis"].map({negative: 0, positive: 1})
    if expected.isna().any() or not df["y_true"].eq(expected).all():
        raise ValueError(f"{task} 的临床诊断与二分类标签不一致")

    df = df.rename(columns={"CG": "CG_probability", "H": "H_probability"})
    df.insert(0, "task", task)
    df["positive_class"] = positive

    if mmse is not None:
        df["MMSE"] = df["subject_id"].map(mmse)

    for model in ("CG", "H"):
        probability_column = f"{model}_probability"
        probability = pd.to_numeric(df[probability_column], errors="coerce")
        if not probability.between(0, 1).all():
            raise ValueError(f"{task} 的 {model} 概率缺失或超出 0–1")

        df[probability_column] = probability
        predicted = probability.ge(THRESHOLD).astype(int)
        df[f"{model}_y_pred"] = predicted
        df[f"{model}_预测诊断"] = predicted.map({0: negative, 1: positive})
        df[f"{model}_是否正确"] = predicted.eq(df["y_true"])

        # (真实标签, 预测标签) 对应原二分类任务的混淆矩阵类别
        outcome = {(0, 0): "TN", (0, 1): "FP", (1, 0): "FN", (1, 1): "TP"}
        df[f"{model}_分类结果"] = [
            outcome[pair] for pair in zip(df["y_true"], predicted)
        ]

    df["误分类组"] = [
        GROUPS[pair]
        for pair in zip(df["CG_是否正确"], df["H_是否正确"])
    ]

    folder = SAVE_DIR / task.replace(" ", "_")
    folder.mkdir(parents=True, exist_ok=True)

    df.to_csv(folder / "全部配对测试受试者.csv", index=False, encoding="utf-8-sig")

    rows = []
    for group in GROUPS.values():
        selected = df.loc[df["误分类组"].eq(group)]
        selected.to_csv(folder / f"{group}.csv", index=False, encoding="utf-8-sig")
        rows.append({
            "任务": task,
            "分组": group,
            "人数": len(selected),
            "占配对测试集比例": len(selected) / len(df),
        })

    summary = pd.DataFrame(rows)
    summary.to_csv(folder / "分组人数汇总.csv", index=False, encoding="utf-8-sig")
    return summary


mmse = load_mmse()
summaries = []
missing_tasks = []

for task, positive, negative in TASKS:
    source = (
        RESULT_DIR
        / "hippocampus_comparison"
        / task.replace(" ", "_")
        / "test_model_probabilities.csv"
    )

    if not source.is_file():
        missing_tasks.append(task)
        print(f"缺少 {task} 的配对预测表：{source}")
        continue

    summaries.append(analyze_task(task, positive, negative, source, mmse))

if summaries:
    summary = pd.concat(summaries, ignore_index=True)
    # 文件名列出实际处理的任务，便于区分完整汇总和部分汇总。
    completed = "_".join(
        table["任务"].iat[0].replace(" ", "_") for table in summaries
    )
    summary.to_csv(
        SAVE_DIR / f"分组汇总_{completed}.csv",
        index=False,
        encoding="utf-8-sig",
    )
    print(summary.to_string(index=False, formatters={
        "占配对测试集比例": "{:.1%}".format,
    }))
    print(f"\n结果已保存至 {SAVE_DIR}")

if missing_tasks:
    print("\n缺少配对预测的任务：" + "、".join(missing_tasks))