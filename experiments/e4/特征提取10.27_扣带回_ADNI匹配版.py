# -*- coding: utf-8 -*-
"""按 ADNI_{VISCODE}_{PTID}.csv 匹配，沿用原代码的三类扣带回提取方法。
依赖：pip install numpy pandas openpyxl
先填写下面的路径，再运行。本程序不修改输入文件。
"""
from pathlib import Path
import re
import numpy as np
import pandas as pd

# ======================== 路径设置 ========================
ATLAS_EXCEL = r"example/user\.codex\attachments\18744ba3-1ccb-4402-8153-31aec752a563\BNA_subregions.xlsx"
SUBJECT_EXCEL = r"example/data\data_nii\ADNIMERGE_06May2025.csv"
SUBJECT_SHEET = 0
R2SN_INPUT_DIR = r"example/data\exter_data\ADNI_v\R2SN"
RADIOMICS_INPUT_DIR = r"example/data\exter_data\ADNI_v\radiomics"
OUTPUT_DIR = r"example/data\data_clean\ADNI\CG"
# 沿用原代码：R2SN 无表头、无行列索引；radiomics 有表头。
R2SN_READ_OPTIONS = {"header": None}
RADIOMICS_READ_OPTIONS = {}


def load_rois(atlas_path):
    atlas = pd.read_excel(atlas_path)
    required = ["Left and Right Hemisphere", "Label ID.L", "Label ID.R"]
    if not set(required).issubset(atlas.columns):
        raise ValueError(f"脑区表缺少列：{required}")
    mask = atlas[required[0]].astype(str).str.strip().str.startswith("CG_")
    cg_values = atlas.loc[mask, required[1:]].to_numpy().ravel()
    all_values = atlas[required[1:]].to_numpy().ravel()
    cg_rois = np.sort(np.unique(pd.to_numeric(cg_values, errors="raise").astype(int)))
    all_rois = np.sort(np.unique(pd.to_numeric(all_values, errors="raise").astype(int)))
    if not np.array_equal(all_rois, np.arange(1, 247)):
        raise ValueError("脑区表应包含完整的1–246编号。")
    if not np.array_equal(cg_rois, np.arange(175, 189)):
        raise ValueError(f"扣带回编号与已核实的175–188不一致：{cg_rois}")
    return cg_rois, np.setdiff1d(all_rois, cg_rois)


def load_subjects(path, sheet=0):
    # 按文本读取，保留 PTID 中的前导0与下划线，不拆分文件名。
    subjects = (pd.read_csv(path, dtype=str, keep_default_na=False, low_memory=False)
                if Path(path).suffix.lower() == ".csv" else
                pd.read_excel(path, sheet_name=sheet, dtype=str, keep_default_na=False))
    subjects.columns = subjects.columns.astype(str).str.strip()
    if subjects.columns.duplicated().any():
        raise ValueError("受试者表存在重复列名。")
    if not {"VISCODE", "PTID"}.issubset(subjects.columns):
        raise ValueError("受试者表必须包含 VISCODE、PTID 两列。")
    for col in ["VISCODE", "PTID"]:
        subjects[col] = subjects[col].str.strip()
    empty = subjects[["VISCODE", "PTID"]].eq("").any(axis=1)
    if empty.any():
        raise ValueError(f"VISCODE/PTID为空，Excel行号：{(subjects.index[empty] + 2).tolist()}")
    subjects["csv_file"] = "ADNI_" + subjects["VISCODE"] + "_" + subjects["PTID"] + ".csv"
    if subjects["csv_file"].str.contains(r'[<>:"/\\|?*]', regex=True).any():
        raise ValueError("VISCODE/PTID包含不能用于文件名的字符。")
    # 同一访视的重复行只处理一次，不会串访视，也不按PTID单独匹配。
    return subjects[["VISCODE", "PTID", "csv_file"]].drop_duplicates().reset_index(drop=True)


def extract_r2sn(path, cg_rois, other_rois):
    matrix = pd.read_csv(path, **R2SN_READ_OPTIONS).to_numpy()
    if matrix.shape != (246, 246):
        raise ValueError(f"R2SN应为246×246，实际为{matrix.shape}，请检查表头/索引设置。")
    matrix = matrix.astype(float)
    if not np.isfinite(matrix).all():
        raise ValueError("R2SN含空值或无穷值。")
    cg_idx, other_idx = cg_rois - 1, other_rois - 1
    # 原逻辑1：14×232，保留脑区编号作为行列名。
    other = pd.DataFrame(matrix[np.ix_(cg_idx, other_idx)], index=cg_rois, columns=other_rois)
    # 原逻辑2：含主对角线的上三角，下三角置0，不展开为向量。
    # 原代码[174:187]漏掉188号；按Excel编号提取完整14×14。
    internal = pd.DataFrame(np.triu(matrix[np.ix_(cg_idx, cg_idx)]))
    return other, internal


def extract_radiomics(path, cg_rois):
    df = pd.read_csv(path, **RADIOMICS_READ_OPTIONS)
    if len(df) != 246:
        raise ValueError(f"radiomics应按1–246号顺序逐行排列，共246行，实际{len(df)}行。")
    # 原逻辑3：按行位置提取，不改变特征列，不进行重新计算。
    return df.iloc[cg_rois - 1]


def main():
    settings = {"SUBJECT_EXCEL": SUBJECT_EXCEL, "R2SN_INPUT_DIR": R2SN_INPUT_DIR,
                "RADIOMICS_INPUT_DIR": RADIOMICS_INPUT_DIR, "OUTPUT_DIR": OUTPUT_DIR}
    missing = [key for key, value in settings.items() if not value.strip()]
    if missing:
        raise ValueError("请先填写路径设置：" + ", ".join(missing))
    for value in [ATLAS_EXCEL, SUBJECT_EXCEL]:
        if not Path(value).is_file():
            raise FileNotFoundError(value)
    for value in [R2SN_INPUT_DIR, RADIOMICS_INPUT_DIR]:
        if not Path(value).is_dir():
            raise NotADirectoryError(value)
    root = Path(OUTPUT_DIR).resolve()
    for value in [R2SN_INPUT_DIR, RADIOMICS_INPUT_DIR]:
        source = Path(value).resolve()
        if root == source or root in source.parents or source in root.parents:
            raise ValueError("输出目录请与输入目录分开，不能相同或互相包含。")
    cg_rois, other_rois = load_rois(ATLAS_EXCEL)
    subjects = load_subjects(SUBJECT_EXCEL, SUBJECT_SHEET)
    if subjects.empty:
        raise ValueError("受试者表没有数据。")
    # 逐个实际文件按 VISCODE + PTID 联合匹配，兼容实际存在的三种前缀。
    lookup = {(r.VISCODE, r.PTID) for r in subjects.itertuples()}
    names = sorted({p.name for directory in [R2SN_INPUT_DIR, RADIOMICS_INPUT_DIR]
                    for p in Path(directory).glob("*.csv")})
    matched, unmatched = [], []
    pattern = re.compile(r"^(ADNI|ADNI2|ADNI3)_(?P<VISCODE>[^_]+)_(?P<PTID>.+)\.csv$")
    for name in names:
        match = pattern.fullmatch(name)
        if match and (match["VISCODE"], match["PTID"]) in lookup:
            matched.append({"VISCODE": match["VISCODE"], "PTID": match["PTID"], "csv_file": name})
        else:
            unmatched.append({"csv_file": name, "reason": "文件名不符合规则或VISCODE+PTID未在受试者表中找到"})
    root.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(unmatched, columns=["csv_file", "reason"]).to_csv(
        root / "未匹配到受试者表的CSV.csv", index=False, encoding="utf-8-sig")
    present_keys = {(r["VISCODE"], r["PTID"]) for r in matched}
    absent = subjects.loc[[ (r.VISCODE, r.PTID) not in present_keys for r in subjects.itertuples() ]]
    absent.to_csv(root / "受试者表中无对应输入文件的访视.csv", index=False, encoding="utf-8-sig")
    if not matched:
        raise ValueError("没有文件匹配到受试者表，请检查命名及VISCODE/PTID。")
    subjects = pd.DataFrame(matched)
    print(f"匹配文件名 {len(matched)}；未匹配文件名 {len(unmatched)}；无输入访视 {len(absent)}")
    destinations = {key: root / key for key in ["other_R2SN", "CG_R2SN", "radiomics"]}
    for folder in destinations.values():
        folder.mkdir(parents=True, exist_ok=True)
    records = []
    for row in subjects.to_dict("records"):
        name = row["csv_file"]
        record = dict(row)
        r2sn_path = Path(R2SN_INPUT_DIR) / name
        rad_path = Path(RADIOMICS_INPUT_DIR) / name
        record["R2SN_input"] = str(r2sn_path)
        record["radiomics_input"] = str(rad_path)
        for field in ["other_R2SN", "CG_R2SN", "radiomics"]:
            record[field + "_status"] = "missing"
            record[field + "_error"] = ""
        if r2sn_path.is_file():
            try:
                other, internal = extract_r2sn(r2sn_path, cg_rois, other_rois)
                for key, frame, options in [
                    ("other_R2SN", other, {}),
                    ("CG_R2SN", internal, {"index": False, "header": False})]:
                    try:
                        frame.to_csv(destinations[key] / name, **options)
                        record[key + "_status"] = "success"
                    except Exception as exc:
                        record[key + "_status"] = "error"
                        record[key + "_error"] = str(exc)
            except Exception as exc:
                for key in ["other_R2SN", "CG_R2SN"]:
                    record[key + "_status"] = "error"
                    record[key + "_error"] = str(exc)
        if rad_path.is_file():
            try:
                extracted = extract_radiomics(rad_path, cg_rois)
                extracted.to_csv(destinations["radiomics"] / name, index=False)
                record["radiomics_status"] = "success"
            except Exception as exc:
                record["radiomics_status"] = "error"
                record["radiomics_error"] = str(exc)
        records.append(record)
        print(name, *(f"{key}={record[key + '_status']}" for key in destinations))
    report = pd.DataFrame(records)
    report.to_csv(root / "匹配与提取报告.csv", index=False, encoding="utf-8-sig")
    for key in destinations:
        counts = report[key + "_status"].value_counts().to_dict()
        print(f"{key}: {counts}")
    print(f"处理结束，请查看匹配与提取报告：{root}")
    if unmatched:
        print("存在未匹配输入文件，详见未匹配报告。")
    if not report[[key + "_status" for key in destinations]].eq("success").all().all():
        raise SystemExit("部分文件缺失或提取失败，详见报告，不能视为全部完成。")


if __name__ == "__main__":
    main()
