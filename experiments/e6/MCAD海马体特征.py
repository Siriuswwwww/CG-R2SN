# from pathlib import Path
# import re
#
# import numpy as np
# import pandas as pd
#
#
# # ==================== 路径及筛选范围 ====================
# EXCEL_PATH = Path(r"example/data\data_nii\MCAD_info_809_fmriprep_withTIV.xlsx")
# SHEET_NAME = "Sheet1"
#
# RADIOMICS_INPUT = Path(r"example/data\exter_data\MCAD\S07\radiomics")
# R2SN_INPUT = Path(r"example/data\exter_data\MCAD\S07\R2SN")
# OUTPUT_ROOT = Path(r"example/data\data_clean\MCAD\H")
#
# START_ID = 689
# END_ID = 808
#
# # BNA_subregions.xlsx：左吻侧、右吻侧、左尾侧、右尾侧
# H_ROIS = np.array([215, 216, 217, 218])
# ALL_ROIS = np.arange(1, 247)
# OTHER_ROIS = np.setdiff1d(ALL_ROIS, H_ROIS)
#
# # BNA 编号从 1 开始，数组位置从 0 开始
# H_IDX = H_ROIS - 1
# OTHER_IDX = OTHER_ROIS - 1
#
#
# def csv_name(value):
#     name = str(value).strip()
#     if not name or re.search(r'[<>:"/\\|?*]', name):
#         raise ValueError(f"Subj_t1 或 sub 含有无效文件名：{name!r}")
#     return name if name.lower().endswith(".csv") else name + ".csv"
#
#
# def extract_hippocampus():
#     clinical = pd.read_excel(
#         EXCEL_PATH,
#         sheet_name=SHEET_NAME,
#         dtype=str,
#         keep_default_na=False,
#     )
#     clinical.columns = clinical.columns.astype(str).str.strip()
#     missing_columns = {"Subj_t1", "sub"} - set(clinical.columns)
#     if missing_columns:
#         raise ValueError(f"量表缺少列：{sorted(missing_columns)}")
#
#     source_ids = pd.to_numeric(clinical.iloc[:, 0], errors="coerce")
#     in_range = source_ids.between(START_ID, END_ID)
#     selected = clinical.loc[in_range, ["Subj_t1", "sub"]].copy()
#     selected.insert(0, "source_id", source_ids.loc[in_range])
#
#     if selected["source_id"].mod(1).ne(0).any():
#         raise ValueError("量表第一列在指定范围内存在非整数编号。")
#     selected["source_id"] = selected["source_id"].astype(int)
#
#     expected_ids = set(range(START_ID, END_ID + 1))
#     missing_ids = expected_ids - set(selected["source_id"])
#     if missing_ids:
#         raise ValueError(f"量表第一列缺少编号：{sorted(missing_ids)}")
#     if selected["source_id"].duplicated().any():
#         raise ValueError(f"量表第一列 {START_ID}–{END_ID} 范围内存在重复编号。")
#
#     selected["input_name"] = selected["Subj_t1"].map(csv_name)
#     selected["output_name"] = selected["sub"].map(csv_name)
#     for column in ("input_name", "output_name"):
#         duplicate = selected[column].str.casefold().duplicated(keep=False)
#         if duplicate.any():
#             raise ValueError(f"{column} 存在重复：{selected.loc[duplicate, column].tolist()}")
#
#     folders = [
#         OUTPUT_ROOT / "radiomics",
#         OUTPUT_ROOT / "H_R2SN",
#         OUTPUT_ROOT / "other_R2SN",
#     ]
#     report_prefix = f"{RADIOMICS_INPUT.parent.name}_{START_ID}-{END_ID}"
#     report_path = OUTPUT_ROOT / f"{report_prefix}_文件匹配报告.csv"
#     missing_path = OUTPUT_ROOT / f"{report_prefix}_缺失患者报告.csv"
#
#     conflicts = [path for path in (report_path, missing_path) if path.exists()]
#     missing_records = []
#     ready = []
#
#     for row in selected.sort_values("source_id").itertuples(index=False):
#         rad_path = RADIOMICS_INPUT / row.input_name
#         net_path = R2SN_INPUT / row.input_name
#         absent = [str(path) for path in (rad_path, net_path) if not path.is_file()]
#
#         if absent:
#             missing_records.append({
#                 "量表第一列编号": row.source_id,
#                 "Subj_t1": row.Subj_t1,
#                 "sub": row.sub,
#                 "缺少输入": "；".join(absent),
#             })
#             continue
#
#         outputs = [folder / row.output_name for folder in folders]
#         conflicts.extend(path for path in outputs if path.exists())
#         ready.append((row, rad_path, net_path, outputs))
#
#     if conflicts:
#         raise FileExistsError("发现已有输出，请检查以下文件：\n" + "\n".join(map(str, conflicts)))
#
#     print(f"计划处理 {len(selected)} 人，缺少输入 {len(missing_records)} 人。")
#
#     if not ready:
#         OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
#         pd.DataFrame(missing_records).to_csv(
#             missing_path, index=False, encoding="utf-8-sig", mode="x"
#         )
#         raise ValueError(f"没有输入完整的受试者。缺失报告见 {missing_path}")
#
#     # 先检查本批所有可用输入的格式，再写特征文件
#     prepared = []
#     for row, rad_path, net_path, outputs in ready:
#         rad = pd.read_csv(rad_path)
#         matrix = pd.read_csv(net_path, header=None).to_numpy(dtype=float)
#
#         if rad.shape != (246, 47):
#             raise ValueError(f"{rad_path} 的形状为 {rad.shape}，期望 (246, 47)。")
#         if matrix.shape != (246, 246):
#             raise ValueError(f"{net_path} 的形状为 {matrix.shape}，期望 (246, 246)。")
#         rad.to_numpy(dtype=float)  # 检查原影像组学列能否转成数值
#
#         # 1. 海马影像组学
#         rad_h = rad.iloc[H_IDX].copy()
#
#         # 2. 海马内部连接：保留严格上三角的 6 条边，主对角线设为 1
#         intra_matrix = np.triu(matrix[np.ix_(H_IDX, H_IDX)], k=1)
#         np.fill_diagonal(intra_matrix, 1.0)
#         intra_h = pd.DataFrame(intra_matrix)
#
#         # 3. 海马与非海马脑区的连接
#         inter_h = pd.DataFrame(
#             matrix[np.ix_(H_IDX, OTHER_IDX)],
#             index=H_ROIS,
#             columns=OTHER_ROIS,
#         )
#         prepared.append((row, outputs, rad_h, intra_h, inter_h))
#
#     for folder in folders:
#         folder.mkdir(parents=True, exist_ok=True)
#
#     if missing_records:
#         pd.DataFrame(missing_records).to_csv(
#             missing_path, index=False, encoding="utf-8-sig", mode="x"
#         )
#
#     records = []
#     for row, outputs, rad_h, intra_h, inter_h in prepared:
#         rad_out, intra_out, inter_out = outputs
#         rad_h.to_csv(rad_out, index=False, mode="x")
#         intra_h.to_csv(intra_out, index=False, header=False, mode="x")
#         inter_h.to_csv(inter_out, mode="x")
#
#         records.append({
#             "量表第一列编号": row.source_id,
#             "Subj_t1": row.Subj_t1,
#             "sub": row.sub,
#             "原文件名": row.input_name,
#             "输出文件名": row.output_name,
#             "radiomics输出": str(rad_out),
#             "内部网络输出": str(intra_out),
#             "外部网络输出": str(inter_out),
#         })
#
#     pd.DataFrame(records).to_csv(
#         report_path, index=False, encoding="utf-8-sig", mode="x"
#     )
#     print(f"完成 {len(records)} 人，每人三类海马特征。")
#     print(f"输出目录 {OUTPUT_ROOT}")
#     print(f"文件匹配报告 {report_path}")
#
#
# extract_hippocampus()


import csv
from pathlib import Path
from tempfile import NamedTemporaryFile


def repair_hippocampus_diagonal():
    folder = Path(r"example/data\data_clean\MCAD\H\H_R2SN")
    if not folder.is_dir():
        raise FileNotFoundError(f"找不到目录：{folder}")

    files = sorted(
        path for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() == ".csv"
    )
    if not files:
        raise FileNotFoundError(f"目录下没有 CSV 文件：{folder}")

    # 先检查整批文件，格式有问题时在写入前停止。
    pending = []
    for path in files:
        with path.open("r", encoding="utf-8-sig", newline="") as source:
            rows = list(csv.reader(source))

        if len(rows) != 4 or any(len(row) != 4 for row in rows):
            raise ValueError(f"{path.name} 不是无表头的 4×4 矩阵。")

        try:
            # 原提取代码会将缺失值保存为空白，检查时允许空白。
            for row in rows:
                for value in row:
                    if value.strip():
                        float(value)
        except ValueError as exc:
            raise ValueError(f"{path.name} 含有非数值内容，请先检查。") from exc

        if all(rows[i][i].strip() and float(rows[i][i]) == 1 for i in range(4)):
            continue

        for i in range(4):
            rows[i][i] = "1"
        pending.append((path, rows))

    # 每个文件先写到同目录的临时文件，再替换原文件。
    for path, rows in pending:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=folder,
            suffix=".tmp",
            delete=False,
        ) as target:
            temp_path = Path(target.name)
            try:
                csv.writer(target).writerows(rows)
            except Exception:
                target.close()
                temp_path.unlink(missing_ok=True)
                raise

        try:
            temp_path.replace(path)
        finally:
            temp_path.unlink(missing_ok=True)

    print(f"共检查 {len(files)} 个 CSV，修复 {len(pending)} 个。")
    print(f"已有正确对角线，跳过 {len(files) - len(pending)} 个。")


repair_hippocampus_diagonal()