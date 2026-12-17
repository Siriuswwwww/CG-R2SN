# -*- coding: utf-8 -*-
from pathlib import Path
import re

import numpy as np
import pandas as pd

# ==================== 1. 路径及筛选范围 ====================
EXCEL_PATH = Path(
    r"example/data\data_nii\MCAD_info_809_fmriprep_withTIV.xlsx"
)
SHEET_NAME = "Sheet1"

RADIOMICS_INPUT = Path(
    r"example/data\exter_data\MCAD\S07\radiomics"
)
R2SN_INPUT = Path(
    r"example/data\exter_data\MCAD\S07\R2SN"
)

OUTPUT_ROOT = Path(r"example/data\data_clean\MCAD\CG")
RADIOMICS_OUTPUT = OUTPUT_ROOT / "radiomics"
INTRA_OUTPUT = OUTPUT_ROOT / "CG_R2SN"
INTER_OUTPUT = OUTPUT_ROOT / "other_R2SN"

START_ID = 689
END_ID = 808

# BNA_subregions.xlsx中确认的扣带回编号：175–188。
CG_ROIS = np.arange(175, 189)
ALL_ROIS = np.arange(1, 247)
OTHER_ROIS = np.setdiff1d(ALL_ROIS, CG_ROIS)

CG_IDX = CG_ROIS - 1
OTHER_IDX = OTHER_ROIS - 1


def csv_name(value):
    """支持表格中存储不带扩展名或带.csv的文件名。"""
    name = str(value).strip()

    if not name:
        raise ValueError("Subj_t1或sub存在空值。")

    # 仅允许文件名，避免把路径误当作文件名。
    if re.search(r'[<>:"/\\|?*]', name):
        raise ValueError(f"名称含不合法字符：{name}")

    return name if name.lower().endswith(".csv") else name + ".csv"


def main():
    # ==================== 2. 读取量表并按第一列筛选 ====================
    df = pd.read_excel(
        EXCEL_PATH,
        sheet_name=SHEET_NAME,
        dtype=str,
        keep_default_na=False,
    )
    df.columns = df.columns.astype(str).str.strip()

    required = {"Subj_t1", "sub"}
    missing_columns = required - set(df.columns)
    if missing_columns:
        raise ValueError(f"量表缺少列：{sorted(missing_columns)}")

    first_column = df.columns[0]
    ids = pd.to_numeric(df.iloc[:, 0], errors="coerce")

    selected = df.loc[
        ids.between(START_ID, END_ID),
        [first_column, "Subj_t1", "sub"],
    ].copy()

    selected["source_id"] = ids.loc[selected.index].astype(int)

    expected_ids = set(range(START_ID, END_ID + 1))
    actual_ids = set(selected["source_id"])

    if actual_ids != expected_ids:
        raise ValueError(
            f"第一列编号不完整，缺少：{sorted(expected_ids - actual_ids)}"
        )

    if selected["source_id"].duplicated().any():
        raise ValueError("第一列0–118范围内存在重复编号。")

    selected["input_name"] = selected["Subj_t1"].map(csv_name)
    selected["output_name"] = selected["sub"].map(csv_name)

    # Windows文件名大小写不敏感，按此检查重复。
    for column in ["input_name", "output_name"]:
        duplicate = selected[column].str.casefold().duplicated(False)
        if duplicate.any():
            raise ValueError(
                f"{column}存在重复："
                f"{selected.loc[duplicate, column].tolist()}"
            )

    selected = selected.sort_values("source_id")

    print(f"筛选编号：{START_ID}–{END_ID}")
    print(f"计划处理：{len(selected)}人")

    # ==================== 3. 提前检查输入及覆盖风险 ====================
    destinations = [
        RADIOMICS_OUTPUT,
        INTRA_OUTPUT,
        INTER_OUTPUT,
    ]

    problems = []
    missing_records = []
    valid_indices = []

    for index, row in selected.iterrows():
        missing_paths = []

        for folder in [RADIOMICS_INPUT, R2SN_INPUT]:
            path = folder / row["input_name"]
            if not path.is_file():
                missing_paths.append(str(path))

        # 任意一类输入缺失，该患者三类特征全部跳过。
        if missing_paths:
            missing_records.append({
                "量表第一列编号": row["source_id"],
                "Subj_t1": row["Subj_t1"],
                "sub": row["sub"],
                "缺少输入": "；".join(missing_paths),
            })
            print(f'跳过缺失患者：{row["input_name"]}')
            continue

        valid_indices.append(index)

        # 仍禁止覆盖已有提取结果。
        for folder in destinations:
            path = folder / row["output_name"]
            if path.exists():
                problems.append(f"同名输出已存在：{path}")

    report_path = (
            OUTPUT_ROOT
            / f"{RADIOMICS_INPUT.parent.name}_"
              f"{START_ID}-{END_ID}_文件匹配报告.csv"
    )

    missing_report_path = (
            OUTPUT_ROOT
            / f"{RADIOMICS_INPUT.parent.name}_"
              f"{START_ID}-{END_ID}_缺失患者报告.csv"
    )

    for path in [report_path, missing_report_path]:
        if path.exists():
            problems.append(f"报告已存在：{path}")

    if problems:
        raise RuntimeError(
            "检查未通过，尚未写入提取结果：\n"
            + "\n".join(problems)
        )

    selected = selected.loc[valid_indices].copy()

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    if missing_records:
        pd.DataFrame(missing_records).to_csv(
            missing_report_path,
            index=False,
            encoding="utf-8-sig",
            mode="x",
        )
        print(f"缺失患者报告：{missing_report_path}")

    print(f"跳过缺失患者：{len(missing_records)}人")
    print(f"实际准备提取：{len(selected)}人")

    if selected.empty:
        raise ValueError("没有输入完整的患者，停止提取。")

    # ==================== 4. 读取、检查并准备三类特征 ====================
    # 所有文件检查通过后才开始保存，避免格式错误导致部分输出。
    prepared = []

    for row in selected.itertuples(index=False):
        rad_path = RADIOMICS_INPUT / row.input_name
        net_path = R2SN_INPUT / row.input_name

        # 与原代码一致：
        # radiomics有表头，R2SN无表头、无索引。
        rad = pd.read_csv(rad_path)
        matrix = pd.read_csv(net_path, header=None).to_numpy(
            dtype=float, copy=True
        )

        if rad.shape != (246, 47):
            raise ValueError(
                f"{rad_path}\n"
                f"radiomics形状为{rad.shape}，期望(246, 47)。"
            )

        if matrix.shape != (246, 246):
            raise ValueError(
                f"{net_path}\n"
                f"R2SN形状为{matrix.shape}，期望(246, 246)。"
            )

        # 检查特征能否转成数值，不改变原特征值。
        rad.to_numpy(dtype=float)

        # 第一类：扣带回radiomics，保留全部特征列及原表头。
        rad_cg = rad.iloc[CG_IDX].copy()

        # 第二类：扣带回内部连接，14×14。
        # 保留原代码方法：上三角含主对角线，下三角置0。
        intra = pd.DataFrame(
            np.triu(matrix[np.ix_(CG_IDX, CG_IDX)])
        )

        # 第三类：扣带回与其他脑区的连接，14×232。
        # 保留原代码的脑区编号行列标签。
        inter = pd.DataFrame(
            matrix[np.ix_(CG_IDX, OTHER_IDX)],
            index=CG_ROIS,
            columns=OTHER_ROIS,
        )

        prepared.append((row, rad_cg, intra, inter))

    # ==================== 5. 按sub重命名并保存 ====================
    for folder in destinations:
        folder.mkdir(parents=True, exist_ok=True)

    records = []

    for row, rad_cg, intra, inter in prepared:
        rad_out = RADIOMICS_OUTPUT / row.output_name
        intra_out = INTRA_OUTPUT / row.output_name
        inter_out = INTER_OUTPUT / row.output_name

        # 使用x模式：即使保存期间出现同名文件，也不会覆盖。
        rad_cg.to_csv(
            rad_out, index=False, mode="x"
        )
        intra.to_csv(
            intra_out, index=False, header=False, mode="x"
        )
        inter.to_csv(
            inter_out, mode="x"
        )

        records.append({
            "量表第一列编号": row.source_id,
            "Subj_t1": row.Subj_t1,
            "sub": row.sub,
            "原文件名": row.input_name,
            "输出文件名": row.output_name,
            "radiomics输出": str(rad_out),
            "内部网络输出": str(intra_out),
            "外部网络输出": str(inter_out),
        })

        print(
            f"[{row.source_id}] "
            f"{row.input_name} → {row.output_name}"
        )

    pd.DataFrame(records).to_csv(
        report_path,
        index=False,
        encoding="utf-8-sig",
        mode="x",
    )

    print(f"\n完成：{len(records)}人，每人三类特征。")
    print("radiomics：14×47，有表头，无索引")
    print("内部网络：14×14，无表头、无索引")
    print("外部网络：14×232，保留脑区编号行列标签")
    print(f"文件匹配报告：{report_path}")


if __name__ == "__main__":
    main()