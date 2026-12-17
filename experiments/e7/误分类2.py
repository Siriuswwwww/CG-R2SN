# import os
from pathlib import Path
# from itertools import combinations
#
# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt
# from matplotlib.patches import Patch
#
#
# # ==================== 1. 输入与输出 ====================
# PRED_ROOT = Path(
#     r"example/project\result\e6\result2_误分类"
# )
#
# OUT = Path(
#     r"example/project\result\e7\result_8"
# )
#
# THRESHOLD = 0.5
#
# TASKS = [
#     ("AD_vs_NC", "AD", "NC"),
#     ("MCI_vs_NC", "MCI", "NC"),
#     ("AD_vs_MCI", "AD", "MCI"),
# ]
#
# H_ERROR = "仅海马判错"
# CG_ERROR = "仅扣带回判错"
# ERROR_GROUPS = [H_ERROR, CG_ERROR]
#
# # 共同出现、仅任务A出现、仅任务B出现
# PIE_COLORS = ["#6A3474", "#FCEA60", "#5593A3"]
#
# plt.rcParams["font.sans-serif"] = [
#     "Microsoft YaHei", "SimHei", "DejaVu Sans"
# ]
# plt.rcParams["axes.unicode_minus"] = False
#
#
# def save_csv(table, path):
#     path.parent.mkdir(parents=True, exist_ok=True)
#     table.to_csv(path, index=False, encoding="utf-8-sig")
#
#
# def percentage(numerator, denominator):
#     return 100 * numerator / denominator if denominator else np.nan
#
#
# def save_figure(fig, filename):
#     OUT.mkdir(parents=True, exist_ok=True)
#     fig.savefig(
#         OUT / f"{filename}.png",
#         dpi=300,
#         bbox_inches="tight",
#     )
#     fig.savefig(
#         OUT / f"{filename}.pdf",
#         bbox_inches="tight",
#     )
#     plt.close(fig)
#
#
# # ==================== 2. 根据预测概率重新判断对错 ====================
# def read_task(task, positive, negative):
#     path = PRED_ROOT / task / "全部配对预测.csv"
#
#     table = pd.read_csv(
#         path,
#         dtype={"subject_id": "string"},
#         float_precision="round_trip",
#     )
#
#     required = {
#         "subject_id", "diagnosis",
#         "H_阳性概率", "CG_阳性概率",
#     }
#     missing = required - set(table.columns)
#     if missing:
#         raise ValueError(f"{task} 缺少列 {sorted(missing)}")
#     if table.empty:
#         raise ValueError(f"{task} 没有受试者记录")
#
#     table["subject_id"] = table["subject_id"].str.strip()
#     table["id_key"] = (
#         table["subject_id"]
#         .str.replace(r"(?i)\.csv$", "", regex=True)
#         .str.casefold()
#     )
#
#     ids = table["id_key"]
#     if ids.isna().any() or ids.eq("").any() or ids.duplicated().any():
#         raise ValueError(f"{task} 存在空白或重复受试者ID")
#
#     table["diagnosis"] = (
#         table["diagnosis"].astype("string").str.strip()
#     )
#     if (
#         table["diagnosis"].isna().any()
#         or not table["diagnosis"].isin([positive, negative]).all()
#     ):
#         raise ValueError(f"{task} 的真实诊断异常")
#
#     actual = table["diagnosis"].eq(positive)
#
#     for model in ("H", "CG"):
#         column = f"{model}_阳性概率"
#         probability = pd.to_numeric(table[column], errors="coerce")
#
#         if not probability.between(0, 1).all():
#             raise ValueError(f"{task} 的 {column} 缺失或超出0–1")
#
#         predicted = probability.ge(THRESHOLD)
#         table[column] = probability
#         table[f"{model}_正确"] = predicted.eq(actual)
#         table[f"{model}_预测诊断"] = np.where(
#             predicted, positive, negative
#         )
#
#     h_correct = table["H_正确"]
#     cg_correct = table["CG_正确"]
#
#     table["分类组"] = np.select(
#         [
#             ~h_correct & cg_correct,
#             h_correct & ~cg_correct,
#             h_correct & cg_correct,
#         ],
#         [H_ERROR, CG_ERROR, "双对"],
#         default="双错",
#     )
#     table["任务"] = task
#
#     return table[
#         [
#             "id_key", "subject_id", "diagnosis", "任务",
#             "分类组", "H_预测诊断", "CG_预测诊断",
#             "H_阳性概率", "CG_阳性概率",
#         ]
#     ].copy()
#
#
# # ==================== 3. 计算两个名单的重合 ====================
# def overlap_statistics(part, task_a, task_b, group_a, group_b):
#     in_a = part["分类组_A"].eq(group_a)
#     in_b = part["分类组_B"].eq(group_b)
#
#     intersection = int((in_a & in_b).sum())
#     union = int((in_a | in_b).sum())
#     count_a = int(in_a.sum())
#     count_b = int(in_b.sum())
#
#     row = {
#         "任务A": task_a,
#         "任务B": task_b,
#         "共同受试者人数": len(part),
#         "任务A人群": group_a,
#         "任务B人群": group_b,
#         "任务A人数": count_a,
#         "任务B人数": count_b,
#         "交集人数": intersection,
#         "仅任务A人数": count_a - intersection,
#         "仅任务B人数": count_b - intersection,
#         "并集人数": union,
#         "Jaccard_百分比": percentage(intersection, union),
#         "占任务A该组_百分比": percentage(intersection, count_a),
#         "占任务B该组_百分比": percentage(intersection, count_b),
#     }
#
#     return row, part.loc[in_a & in_b].copy()
#
#
# # ==================== 4. 同类错误的饼图 ====================
# def plot_same_error_pies(summary, task_pairs):
#     fig, axes = plt.subplots(
#         2, len(task_pairs),
#         figsize=(15, 9),
#         squeeze=False,
#     )
#
#     for row_index, group in enumerate(ERROR_GROUPS):
#         for column_index, (task_a, task_b) in enumerate(task_pairs):
#             ax = axes[row_index, column_index]
#             selected = summary.loc[
#                 summary["任务A"].eq(task_a)
#                 & summary["任务B"].eq(task_b)
#                 & summary["任务A人群"].eq(group)
#             ]
#             ax.set_title(
#                 f"{group}\n"
#                 f"A  {task_a.replace('_', ' ')}\n"
#                 f"B  {task_b.replace('_', ' ')}",
#                 fontsize=10,
#                 pad=12,
#             )
#
#             if selected.empty:
#                 ax.text(
#                     0.5, 0.5, "无共同受试者",
#                     transform=ax.transAxes,
#                     ha="center", va="center",
#                 )
#                 ax.set_axis_off()
#                 continue
#
#             row = selected.iloc[0]
#             sizes = [
#                 int(row["交集人数"]),
#                 int(row["仅任务A人数"]),
#                 int(row["仅任务B人数"]),
#             ]
#             total = sum(sizes)
#
#             if total == 0:
#                 ax.text(
#                     0.5, 0.5, "两份名单均为空",
#                     transform=ax.transAxes,
#                     ha="center", va="center",
#                 )
#                 ax.set_axis_off()
#                 continue
#
#             def slice_label(percent):
#                 count = int(round(percent * total / 100))
#                 return f"{percent:.1f}%\n{count}人" if count else ""
#
#             _, _, texts = ax.pie(
#                 sizes,
#                 colors=PIE_COLORS,
#                 startangle=90,
#                 counterclock=False,
#                 autopct=slice_label,
#                 pctdistance=0.68,
#                 wedgeprops={
#                     "edgecolor": "white",
#                     "linewidth": 1.5,
#                 },
#                 textprops={"fontsize": 10},
#             )
#
#             for index, text in enumerate(texts):
#                 text.set_color("white" if index == 0 else "#222222")
#
#             ax.set_xlabel(
#                 f"并集 {total}人 · 重合率 "
#                 f"{row['Jaccard_百分比']:.1f}%",
#                 fontsize=10,
#             )
#
#     fig.suptitle(
#         "同一种单模型错误是否跨任务重复出现",
#         fontsize=16,
#         y=0.98,
#     )
#     fig.legend(
#         handles=[
#             Patch(facecolor=PIE_COLORS[0], label="两个任务均属于该组"),
#             Patch(facecolor=PIE_COLORS[1], label="仅任务A属于该组"),
#             Patch(facecolor=PIE_COLORS[2], label="仅任务B属于该组"),
#         ],
#         loc="lower center",
#         bbox_to_anchor=(0.5, 0.045),
#         ncol=3,
#         frameon=False,
#     )
#     fig.text(
#         0.5, 0.015,
#         "每对任务仅比较共同受试者；每个饼以对应两份名单的并集为分母。",
#         ha="center",
#         fontsize=9,
#         color="#555555",
#     )
#     fig.tight_layout(rect=[0, 0.10, 1, 0.94])
#     save_figure(fig, "01_同类错误跨任务重合_饼图")
#
#
# # ==================== 5. 相反错误方向的柱状图 ====================
# def plot_error_switches(summary, task_pairs):
#     directions = [
#         (H_ERROR, CG_ERROR, "A仅海马错 → B仅扣带回错", "#6A3474"),
#         (CG_ERROR, H_ERROR, "A仅扣带回错 → B仅海马错", "#5593A3"),
#     ]
#
#     fig, ax = plt.subplots(figsize=(12, 5.5))
#     width = 0.32
#
#     for position, (task_a, task_b) in enumerate(task_pairs):
#         for index, (group_a, group_b, label, color) in enumerate(directions):
#             selected = summary.loc[
#                 summary["任务A"].eq(task_a)
#                 & summary["任务B"].eq(task_b)
#                 & summary["任务A人群"].eq(group_a)
#                 & summary["任务B人群"].eq(group_b)
#             ]
#             bar_x = position + (index - 0.5) * width
#
#             if selected.empty:
#                 annotation = "无共同受试者"
#                 height = 0
#             else:
#                 row = selected.iloc[0]
#                 value = row["Jaccard_百分比"]
#                 height = value if pd.notna(value) else 0
#                 annotation = (
#                     f"{value:.1f}%\n"
#                     f"{int(row['交集人数'])}/{int(row['并集人数'])}"
#                     if pd.notna(value)
#                     else "并集为0\n未计算"
#                 )
#                 if pd.notna(value):
#                     ax.bar(
#                         bar_x, height,
#                         width=width, color=color,
#                     )
#
#             ax.text(
#                 bar_x, height + 2,
#                 annotation,
#                 ha="center", va="bottom", fontsize=9,
#             )
#
#     ax.set_xticks(
#         range(len(task_pairs)),
#         [
#             f"A {task_a.replace('_', ' ')}\n"
#             f"B {task_b.replace('_', ' ')}"
#             for task_a, task_b in task_pairs
#         ],
#         fontsize=9,
#     )
#     ax.set_ylim(0, 115)
#     ax.set_yticks(np.arange(0, 101, 20))
#     ax.set_ylabel("交叉重合率 Jaccard (%)")
#     ax.set_title("跨任务判错模型发生转换的样本")
#     ax.legend(
#         handles=[
#             Patch(facecolor=color, label=label)
#             for _, _, label, color in directions
#         ],
#         loc="upper center",
#         ncol=2,
#         frameon=False,
#         fontsize=9,
#     )
#     ax.grid(axis="y", alpha=0.2)
#     ax.set_axisbelow(True)
#     ax.spines[["top", "right"]].set_visible(False)
#
#     fig.text(
#         0.5, 0.025,
#         "标注为交集／并集人数；箭头表示任务A到任务B。",
#         ha="center",
#         fontsize=9,
#         color="#555555",
#     )
#     fig.tight_layout(rect=[0, 0.07, 1, 1])
#     save_figure(fig, "02_相反错误方向跨任务重合_柱状图")
#
#
# # ==================== 6. 主程序 ====================
# def main():
#     OUT.mkdir(parents=True, exist_ok=True)
#
#     data = {
#         task: read_task(task, positive, negative)
#         for task, positive, negative in TASKS
#     }
#     task_pairs = list(combinations(data, 2))
#     all_records = pd.concat(data.values(), ignore_index=True)
#
#     # 核对同一ID在三个任务中的真实诊断。
#     diagnosis_counts = (
#         all_records.groupby("id_key")["diagnosis"].nunique()
#     )
#     inconsistent_ids = diagnosis_counts.index[diagnosis_counts.gt(1)]
#
#     if len(inconsistent_ids):
#         save_csv(
#             all_records.loc[
#                 all_records["id_key"].isin(inconsistent_ids)
#             ],
#             OUT / "跨任务诊断不一致.csv",
#         )
#         raise ValueError("同一ID跨任务诊断不一致，请检查报告")
#
#     # 各任务的两类名单及人数。
#     task_counts = []
#     for task, table in data.items():
#         for group in ERROR_GROUPS:
#             members = table.loc[table["分类组"].eq(group)].copy()
#             save_csv(
#                 members,
#                 OUT / "各任务名单" / task / f"{group}.csv",
#             )
#             task_counts.append({
#                 "任务": task,
#                 "人群": group,
#                 "人数": len(members),
#                 "该任务总人数": len(table),
#             })
#
#     save_csv(
#         pd.DataFrame(task_counts),
#         OUT / "各任务两类错误人数.csv",
#     )
#
#     # 两类错误各自的去重总名单和跨任务重复名单。
#     for group in ERROR_GROUPS:
#         selected = all_records.loc[
#             all_records["分类组"].eq(group)
#         ]
#         individuals = (
#             selected.groupby("id_key", sort=False)
#             .agg(
#                 subject_id=("subject_id", "first"),
#                 diagnosis=("diagnosis", "first"),
#                 符合条件的任务=("任务", lambda values: "；".join(values)),
#                 出现任务数=("任务", "nunique"),
#             )
#             .reset_index()
#             .sort_values(
#                 ["出现任务数", "subject_id"],
#                 ascending=[False, True],
#             )
#         )
#
#         save_csv(individuals, OUT / f"{group}_去重总名单.csv")
#         save_csv(
#             individuals.loc[individuals["出现任务数"].ge(2)],
#             OUT / f"{group}_跨任务重复名单.csv",
#         )
#
#     same_rows = []
#     switch_rows = []
#
#     for task_a, task_b in task_pairs:
#         paired = data[task_a].merge(
#             data[task_b],
#             on="id_key",
#             suffixes=("_A", "_B"),
#             validate="one_to_one",
#         )
#         if paired.empty:
#             print(f"{task_a} 与 {task_b} 没有共同受试者")
#             continue
#
#         pair_folder = OUT / "跨任务名单" / f"{task_a}__{task_b}"
#
#         save_csv(
#             paired,
#             pair_folder / "全部共同受试者及两任务分组.csv",
#         )
#
#         # 同类错误：仅海马错对仅海马错，或仅扣带回错对仅扣带回错。
#         for group in ERROR_GROUPS:
#             row, members = overlap_statistics(
#                 paired, task_a, task_b, group, group
#             )
#             same_rows.append(row)
#             save_csv(
#                 members,
#                 pair_folder / f"两个任务均{group}.csv",
#             )
#
#         # 相反错误：从仅海马错变成仅扣带回错，及反方向。
#         for group_a, group_b in [
#             (H_ERROR, CG_ERROR),
#             (CG_ERROR, H_ERROR),
#         ]:
#             row, members = overlap_statistics(
#                 paired, task_a, task_b, group_a, group_b
#             )
#             switch_rows.append(row)
#             save_csv(
#                 members,
#                 pair_folder / f"A{group_a}__B{group_b}_转换名单.csv",
#             )
#
#     if not same_rows:
#         raise ValueError("任务之间没有共同受试者，无法计算重合度")
#
#     same_summary = pd.DataFrame(same_rows)
#     switch_summary = pd.DataFrame(switch_rows)
#
#     save_csv(
#         same_summary,
#         OUT / "同类错误_跨任务重合汇总.csv",
#     )
#     save_csv(
#         switch_summary,
#         OUT / "相反错误方向_跨任务重合汇总.csv",
#     )
#
#     display_columns = [
#         "任务A", "任务B", "任务A人群", "任务B人群",
#         "任务A人数", "任务B人数",
#         "交集人数", "并集人数", "Jaccard_百分比",
#     ]
#
#     print("\n同一种错误是否跨任务重复出现")
#     print(
#         same_summary[display_columns].to_string(
#             index=False,
#             float_format=lambda value: f"{value:.2f}",
#         )
#     )
#
#     print("\n跨任务判错模型发生转换的情况")
#     print(
#         switch_summary[display_columns].to_string(
#             index=False,
#             float_format=lambda value: f"{value:.2f}",
#         )
#     )
#
#     plot_same_error_pies(same_summary, task_pairs)
#     plot_error_switches(switch_summary, task_pairs)
#
#     print(f"\n全部结果保存在 {OUT}")
#
#
# main()


from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


# ==================== 输入与输出 ====================
PRED_ROOT = Path(os.environ.get("CG_PRED_ROOT", r"example/project\result\e6\result2_误分类"))

OUT = Path(os.environ.get("CG_OUT", r"example/project\result\e7\result_9"))

THRESHOLD = 0.5

TASKS = [
    ("AD_vs_NC", "AD", "NC"),
    ("MCI_vs_NC", "MCI", "NC"),
    ("AD_vs_MCI", "AD", "MCI"),
]

H_ONLY = "海马对_扣带回错"
CG_ONLY = "扣带回对_海马错"

plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei", "SimHei", "DejaVu Sans"
]
plt.rcParams["axes.unicode_minus"] = False


def save_csv(table, filename):
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(
        OUT / filename,
        index=False,
        encoding="utf-8-sig",
    )


def percentage(numerator, denominator):
    return 100 * numerator / denominator if denominator else np.nan


# ==================== 读取三个任务的预测 ====================
def read_task(task, positive, negative):
    path = PRED_ROOT / task / "全部配对预测.csv"

    table = pd.read_csv(
        path,
        dtype={"subject_id": "string"},
        float_precision="round_trip",
    )

    required = {
        "subject_id",
        "diagnosis",
        "H_阳性概率",
        "CG_阳性概率",
    }
    missing = required - set(table.columns)
    if missing:
        raise ValueError(f"{task} 缺少列 {sorted(missing)}")
    if table.empty:
        raise ValueError(f"{task} 没有预测记录")

    table["subject_id"] = table["subject_id"].str.strip()

    # ID统一后用于跨任务去重，原始ID保留在结果中。
    table["id_key"] = (
        table["subject_id"]
        .str.replace(r"(?i)\.csv$", "", regex=True)
        .str.casefold()
    )

    ids = table["id_key"]
    if (
        ids.isna().any()
        or ids.eq("").any()
        or ids.duplicated().any()
    ):
        raise ValueError(f"{task} 有空白或重复的受试者ID")

    table["diagnosis"] = (
        table["diagnosis"].astype("string").str.strip()
    )
    if (
        table["diagnosis"].isna().any()
        or not table["diagnosis"].isin([positive, negative]).all()
    ):
        raise ValueError(f"{task} 的真实诊断异常")

    actual = table["diagnosis"].eq(positive)

    for model in ("H", "CG"):
        column = f"{model}_阳性概率"
        probability = pd.to_numeric(
            table[column], errors="coerce"
        )

        if not probability.between(0, 1).all():
            raise ValueError(f"{task} 的 {column} 缺失或超出0–1")

        predicted = probability.ge(THRESHOLD)
        table[column] = probability
        table[f"{model}_正确"] = predicted.eq(actual)
        table[f"{model}_预测诊断"] = np.where(
            predicted, positive, negative
        )

    h_correct = table["H_正确"]
    cg_correct = table["CG_正确"]

    table["分类组"] = "双错"
    table.loc[h_correct & cg_correct, "分类组"] = "双对"
    table.loc[h_correct & ~cg_correct, "分类组"] = H_ONLY
    table.loc[~h_correct & cg_correct, "分类组"] = CG_ONLY
    table["任务"] = task

    return table[
        [
            "id_key", "subject_id", "diagnosis", "任务",
            "分类组", "H_预测诊断", "CG_预测诊断",
            "H_阳性概率", "CG_阳性概率",
        ]
    ].copy()


# ==================== 总体重合饼图 ====================
def plot_overlap(h_only_count, intersection_count, cg_only_count):
    sizes = [
        h_only_count,
        intersection_count,
        cg_only_count,
    ]
    total = sum(sizes)

    colors = ["#5593A3", "#6A3474", "#FCEA60"]
    names = [
        "仅海马判对",
        "重合名单",
        "仅扣带回独判对",
    ]

    fig, ax = plt.subplots(figsize=(9, 7))

    if total == 0:
        ax.text(
            0.5, 0.5,
            "三个任务中均无符合条件的受试者",
            transform=ax.transAxes,
            ha="center", va="center",
        )
        ax.set_axis_off()
    else:
        # 零人数部分保留在图例中。
        active = [
            (count, color)
            for count, color in zip(sizes, colors)
            if count > 0
        ]
        active_sizes = [item[0] for item in active]
        active_colors = [item[1] for item in active]

        def slice_label(percent):
            count = int(round(percent * total / 100))
            return f"{percent:.1f}%\n{count}人"

        _, _, texts = ax.pie(
            active_sizes,
            colors=active_colors,
            startangle=90,
            counterclock=False,
            autopct=slice_label,
            pctdistance=0.72,
            wedgeprops={
                "edgecolor": "white",
                "linewidth": 1.5,
            },
            textprops={"fontsize": 12},
        )

        for text, color in zip(texts, active_colors):
            text.set_color(
                "white" if color == "#6A3474" else "#222222"
            )

        ax.set_aspect("equal")

        overlap = 100 * intersection_count / total
        ax.set_title(
            "两类独自判对人群的总体重合度\n"
            f"交集 {intersection_count}人 / 并集 {total}人"
            f" · Jaccard {overlap:.2f}%",
            fontsize=14,
            pad=20,
        )

        fig.legend(
            handles=[
                Patch(
                    facecolor=color,
                    label=f"{name}，{count}人",
                )
                for name, count, color in zip(names, sizes, colors)
            ],
            loc="lower center",
            bbox_to_anchor=(0.5, 0.04),
            frameon=False,
            fontsize=10,
        )

    fig.text(
        0.5, 0.015,
        "汇总三个任务后按受试者ID去重，每人计一次。",
        ha="center",
        fontsize=9,
        color="#555555",
    )
    fig.tight_layout(rect=[0, 0.17, 1, 1])

    fig.savefig(
        OUT / "两类人群总体重合_饼图.png",
        dpi=300,
        bbox_inches="tight",
    )
    fig.savefig(
        OUT / "两类人群总体重合_饼图.pdf",
        bbox_inches="tight",
    )
    plt.show()
    plt.close(fig)


# ==================== 主程序 ====================
def main():
    data = {
        task: read_task(task, positive, negative)
        for task, positive, negative in TASKS
    }
    all_records = pd.concat(data.values(), ignore_index=True)

    # 核对同一受试者的跨任务诊断。
    diagnosis_counts = (
        all_records.groupby("id_key")["diagnosis"].nunique()
    )
    bad_ids = diagnosis_counts.index[diagnosis_counts.gt(1)]

    if len(bad_ids):
        save_csv(
            all_records.loc[all_records["id_key"].isin(bad_ids)],
            "跨任务诊断不一致.csv",
        )
        raise ValueError("同一ID跨任务诊断不一致，请查看报告")

    # 在任一任务中符合条件，就进入对应总名单。
    h_ids = set(
        all_records.loc[
            all_records["分类组"].eq(H_ONLY), "id_key"
        ]
    )
    cg_ids = set(
        all_records.loc[
            all_records["分类组"].eq(CG_ONLY), "id_key"
        ]
    )

    intersection_ids = h_ids & cg_ids
    union_ids = h_ids | cg_ids
    only_h_ids = h_ids - cg_ids
    only_cg_ids = cg_ids - h_ids

    # 每位受试者一行，记录两个总名单的成员身份。
    individuals = (
        all_records.loc[
            all_records["id_key"].isin(union_ids),
            ["id_key", "subject_id", "diagnosis"],
        ]
        .drop_duplicates("id_key")
        .copy()
    )

    individuals["进入海马独自判对总名单"] = (
        individuals["id_key"].isin(h_ids)
    )
    individuals["进入扣带回独自判对总名单"] = (
        individuals["id_key"].isin(cg_ids)
    )

    for group, prefix in [
        (H_ONLY, "海马独自判对"),
        (CG_ONLY, "扣带回独自判对"),
    ]:
        selected = all_records.loc[
            all_records["分类组"].eq(group)
        ]
        task_lists = selected.groupby("id_key")["任务"].agg(list)

        individuals[f"{prefix}_任务"] = (
            individuals["id_key"].map(task_lists)
            .map(lambda value: "；".join(value) if isinstance(value, list) else "")
        )
        individuals[f"{prefix}_任务数"] = (
            individuals["id_key"].map(task_lists)
            .map(lambda value: len(value) if isinstance(value, list) else 0)
        )

    # 同时保留各任务的具体分组和预测诊断。
    for task, table in data.items():
        columns = [
            "分类组", "H_预测诊断", "CG_预测诊断",
            "H_阳性概率", "CG_阳性概率",
        ]
        details = table[["id_key", *columns]].rename(
            columns={column: f"{task}_{column}" for column in columns}
        )
        individuals = individuals.merge(
            details,
            on="id_key",
            how="left",
            validate="one_to_one",
        )
        individuals[f"{task}_分类组"] = (
            individuals[f"{task}_分类组"]
            .fillna("该任务无预测记录")
        )

    individuals = individuals.sort_values("subject_id")

    save_csv(individuals, "总名单_每人一行.csv")
    save_csv(
        individuals.loc[individuals["id_key"].isin(h_ids)],
        "海马独自判对_去重总名单.csv",
    )
    save_csv(
        individuals.loc[individuals["id_key"].isin(cg_ids)],
        "扣带回独自判对_去重总名单.csv",
    )
    save_csv(
        individuals.loc[individuals["id_key"].isin(intersection_ids)],
        "两份总名单的交集_受试者.csv",
    )

    # 交集中的人，在各任务里的全部预测记录。
    save_csv(
        all_records.loc[
            all_records["id_key"].isin(intersection_ids)
        ].sort_values(["id_key", "任务"]),
        "交集受试者_逐任务预测明细.csv",
    )

    summary = pd.DataFrame([{
        "三个任务参与的去重总人数": all_records["id_key"].nunique(),
        "海马独自判对总名单人数": len(h_ids),
        "扣带回独自判对总名单人数": len(cg_ids),
        "交集人数": len(intersection_ids),
        "并集人数": len(union_ids),
        "仅进入海马总名单人数": len(only_h_ids),
        "仅进入扣带回总名单人数": len(only_cg_ids),
        "总体Jaccard重合率_百分比": percentage(
            len(intersection_ids), len(union_ids)
        ),
        "交集占海马总名单_百分比": percentage(
            len(intersection_ids), len(h_ids)
        ),
        "交集占扣带回总名单_百分比": percentage(
            len(intersection_ids), len(cg_ids)
        ),
    }])
    save_csv(summary, "总体重合统计.csv")

    print("\n三个任务汇总去重后的结果")
    print(f"海马独自判对总名单：{len(h_ids)}人")
    print(f"扣带回独自判对总名单：{len(cg_ids)}人")
    print(f"交集：{len(intersection_ids)}人")
    print(f"并集：{len(union_ids)}人")

    overlap = percentage(len(intersection_ids), len(union_ids))
    if pd.notna(overlap):
        print(f"总体Jaccard重合率：{overlap:.2f}%")
    else:
        print("两份总名单均为空，重合率未计算")

    if intersection_ids:
        print("\n同时进入两份总名单的受试者")
        print(
            individuals.loc[
                individuals["id_key"].isin(intersection_ids),
                [
                    "subject_id",
                    "海马独自判对_任务",
                    "扣带回独自判对_任务",
                ],
            ].to_string(index=False)
        )

    plot_overlap(
        len(only_h_ids),
        len(intersection_ids),
        len(only_cg_ids),
    )
    print(f"\n结果保存在 {OUT}")


if __name__ == '__main__':
    main()
