# -*- coding: utf-8 -*-
"""ADNI独立外部验证：只推理，不拟合/调参/筛选/改变阈值。
依赖（建议与训练环境版本一致）：numpy pandas scipy scikit-learn joblib matplotlib
运行：python ADNI_独立外部验证.py
输入为已经提取好的三类扣带回CSV，本脚本不提取全脑数据。
"""
import json
import hashlib
import re
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import (roc_auc_score, roc_curve, confusion_matrix,
                             accuracy_score, brier_score_loss)

# ==================== 修改路径及预先确定的分析设置 ====================
MODEL_ROOT = Path(r"example/project\result\e3\10.23\result_1_full_SHAP_20261023")
CLINICAL_CSV = Path(r'example/data\data_nii\ADNIMERGE_06May2025.csv')
FEATURE_ROOT = Path(r'example/data\data_clean\ADNI\CG')
OUTPUT_ROOT = Path(r'example/project\result\e4\CG_external_result_4')
# 默认基线，每位PTID只纳入一次；不把重复访视当作独立患者。
# 可在看结果之前改成 earliest_available，按VISCODE月份选择最早的完整访视。
COHORT_POLICY = 'baseline_only'  # 'baseline_only' 或 'earliest_available'
# 文件名Y1等不自动等同于m12。仅在确认数据定义后填写，例如 {'Y1': 'm12'}。
VISCODE_ALIASES = {}
# 训练与外部环境版本不同默认终止，避免序列化模型跨版本行为发生变化。
REQUIRE_SAME_SKLEARN_VERSION = True
BOOTSTRAPS = 2000
RANDOM_STATE = 42
# 如训练集用匿名site编号，无法仅靠编号证明无患者重叠。
# 可提供完整开发队列(训练+内部测试)的ADNI PTID映射CSV，其中必须包含PTID列。
DEVELOPMENT_PTID_CSV = None
# 只有已核实开发队列不含ADNI患者时，才可改成True；否则指标标记独立性未核实。
DEVELOPMENT_COHORT_CONFIRMED_NO_ADNI = False

KEYS = ['rad', 'intra', 'inter']
SUBDIRS = ['radiomics', 'CG_R2SN', 'other_R2SN']
TASKS = [('AD_vs_NC', 2, 0), ('MCI_vs_NC', 1, 0), ('AD_vs_MCI', 2, 1)]
LABELS = {'NC': 0, 'MCI': 1, 'AD': 2}
DX_MAP = {'CN': 'NC', 'NC': 'NC', 'MCI': 'MCI', 'Dementia': 'AD', 'AD': 'AD'}
PATTERN = re.compile(r'^(ADNI|ADNI2|ADNI3)_(?P<vis>[^_]+)_(?P<ptid>\d{3}_S_\d{4})\.csv$')


def save_csv(frame, path):
    frame.to_csv(path, index=False, encoding='utf-8-sig')


def numeric(value):
    return pd.to_numeric(value, errors='coerce')


def encode_sex(value):
    text = str(value).strip().lower()
    if text in ['male', 'm', '1', '1.0', '男']:
        return 1.0
    if text in ['female', 'f', '0', '0.0', '女']:
        return 0.0
    return np.nan


def visit_month(vis):
    if vis == 'bl':
        return 0
    match = re.fullmatch(r'm(\d+)', vis)
    return int(match[1]) if match else None


def load_clinical():
    df = pd.read_csv(
        CLINICAL_CSV,
        dtype=str,
        keep_default_na=False,
        low_memory=False,
    )

    required = [
        'PTID', 'VISCODE', 'DX', 'DX_bl', 'AGE', 'PTGENDER'
    ]
    missing = sorted(set(required) - set(df.columns))
    if missing:
        raise ValueError(f'临床表缺少列：{missing}')

    for col in required:
        df[col] = df[col].str.strip()

    # 实际数据为SMC，同时兼容你提到的SMCI。
    excluded_labels = {'SMC', 'SMCI'}
    exclusion_mask = df['DX_bl'].str.upper().isin(excluded_labels)

    # 按患者排除，避免同一患者的其他记录再次进入。
    excluded_ptids = set(
        df.loc[exclusion_mask, 'PTID'].loc[lambda x: x.ne('')]
    )
    excluded = df.loc[df['PTID'].isin(excluded_ptids)].copy()

    save_csv(
        excluded,
        OUTPUT_ROOT / 'DX_bl为SMC或SMCI的排除记录.csv',
    )

    excluded_baseline = excluded.loc[
        excluded['VISCODE'].eq('bl')
    ]

    print('\n========== 临床数据筛选 ==========')
    print(f"排除标签：{sorted(excluded_labels)}")
    print(f"排除患者数：{len(excluded_ptids)}")
    print(f"其中基线临床记录数：{len(excluded_baseline)}")

    df = df.loc[
        ~df['PTID'].isin(excluded_ptids)
        & df['VISCODE'].eq('bl')
    ].copy()

    if df.empty:
        raise ValueError('排除SMC/SMCI后，没有可用的bl临床记录。')

    # DX_bl仅用于上述排除。
    # 分类仍采用该次访视的DX，不用DX_bl覆盖DX。
    diagnosis_map = {
        'AD': 'AD',
        'DEMENTIA': 'AD',
        'CN': 'NC',
        'NC': 'NC',
        'MCI': 'MCI',
        'EMCI': 'MCI',
        'LMCI': 'MCI',
    }
    df['diagnosis'] = (
        df['DX'].str.upper().map(diagnosis_map)
    )

    df['sex'] = df['PTGENDER'].map(encode_sex)

    # 本版只纳入bl，因此直接使用基线年龄。
    df['age'] = pd.to_numeric(df['AGE'], errors='coerce')

    blank = df['PTID'].eq('') | df['VISCODE'].eq('')
    if blank.any():
        raise ValueError('临床表PTID或VISCODE有空值。')

    duplicate = df.duplicated(
        ['PTID', 'VISCODE'], keep=False
    )
    if duplicate.any():
        save_csv(
            df.loc[duplicate],
            OUTPUT_ROOT / '临床重复键.csv',
        )
        raise ValueError(
            '临床表存在重复PTID+VISCODE，已导出，请核实。'
        )

    print('排除后、匹配影像前的基线诊断人数：')
    print(
        df['diagnosis']
        .fillna('DX缺失或无法识别')
        .value_counts()
        .to_string()
    )
    print('注意：最终人数还取决于三类影像文件是否完整。')

    return df.set_index(
        ['PTID', 'VISCODE'], drop=False
    )

def development_audit():
    """排除开发队列与外部队列患者重叠；匿名编号时明确记录局限。"""
    ids = set()
    sources = []
    split = MODEL_ROOT / 'global_patient_split.csv'
    if not split.is_file():
        raise FileNotFoundError(f'缺少开发队列划分记录：{split}')
    table = pd.read_csv(split, dtype=str, keep_default_na=False)
    for col in ['subject_id', 'PTID']:
        if col in table:
            for value in table[col]:
                found = re.findall(r'\d{3}_S_\d{4}', value)
                ids.update(found)
    sources.append(str(split))
    if DEVELOPMENT_PTID_CSV is not None:
        mapped = pd.read_csv(DEVELOPMENT_PTID_CSV, dtype=str, keep_default_na=False)
        if 'PTID' not in mapped or mapped.PTID.str.strip().eq('').any():
            raise ValueError('开发队列映射表必须含非空PTID列，并覆盖完整开发队列。')
        ids.update(mapped.PTID.str.strip())
        sources.append(str(DEVELOPMENT_PTID_CSV))
    status = ('user_confirmed_disjoint' if DEVELOPMENT_COHORT_CONFIRMED_NO_ADNI else
              'PTID_mapping_provided_completeness_requires_confirmation' if DEVELOPMENT_PTID_CSV else
              'ID_check_only_independence_not_confirmed')
    return ids, {'independence_status': status, 'sources': sources,
                 'recognized_development_PTIDs': len(ids),
                 'note': '编号不重叠不能证明匿名数据无患者重叠；必须核实完整开发队列来源或PTID映射。'}


def build_cohort(clinical, dev_ids):
    files = sorted({p.name for sub in SUBDIRS for p in (FEATURE_ROOT/sub).glob('*.csv')})
    if not files:
        raise ValueError('没有找到已提取的三类特征CSV。请先运行特征提取脚本。')
    accepted, audit = [], []
    for name in files:
        record = {'csv_file': name, 'status': '', 'reason': ''}
        match = PATTERN.fullmatch(name)
        if not match:
            record.update(status='excluded', reason='文件名格式无法识别')
            audit.append(record)
            continue
        ptid, raw_vis = match['ptid'], match['vis']
        vis = VISCODE_ALIASES.get(raw_vis, raw_vis)
        month = visit_month(vis)
        record.update(PTID=ptid, raw_VISCODE=raw_vis, VISCODE=vis)
        reason = None
        if ptid in dev_ids:
            reason = '与开发队列PTID重叠'
        elif month is None:
            reason = '访视代码未定义，未自动换算'
        elif COHORT_POLICY == 'baseline_only' and vis != 'bl':
            reason = '预设仅纳入基线'
        elif (ptid, vis) not in clinical.index:
            reason = 'PTID+VISCODE无法精确匹配临床表'
        elif not all((FEATURE_ROOT/sub/name).is_file() for sub in SUBDIRS):
            reason = '三类特征文件不完整'
        if reason:
            record.update(status='excluded', reason=reason)
            audit.append(record)
            continue
        row = clinical.loc[(ptid, vis)]
        if pd.isna(row.diagnosis):
            record.update(status='excluded', reason='当前DX缺失或不属于CN/MCI/Dementia')
            audit.append(record)
            continue
        record.update(status='candidate', reason='')
        audit.append(record)
        accepted.append(dict(csv_file=name, PTID=ptid, VISCODE=vis, visit_month=month,
                             diagnosis=row.diagnosis, label=LABELS[row.diagnosis],
                             age=float(row.age), sex=float(row.sex),
                             EXAMDATE=row.get('EXAMDATE', ''), subject_id=name[:-4]))
    cohort = pd.DataFrame(accepted)
    audit = pd.DataFrame(audit)
    if cohort.empty:
        save_csv(audit, OUTPUT_ROOT/'纳入排除报告.csv')
        raise ValueError('没有可纳入患者，请查看纳入排除报告。')
    # 同一患者同一规范化访视有多个前缀/文件时，不任意挑选。
    ambiguous = cohort.duplicated(['PTID', 'VISCODE'], keep=False)
    duplicate_names = set(cohort.loc[ambiguous, 'csv_file'])
    cohort = cohort.loc[~ambiguous].sort_values(['PTID', 'visit_month', 'csv_file'])
    later = cohort.duplicated('PTID', keep='first')
    later_names = set(cohort.loc[later, 'csv_file'])
    cohort = cohort.loc[~later].reset_index(drop=True)
    for names, reason in [(duplicate_names, '同一PTID+VISCODE有多个文件，无法确定唯一输入'),
                          (later_names, '每位患者仅纳入最早的合格访视')]:
        mask = audit.csv_file.isin(names)
        audit.loc[mask, ['status', 'reason']] = ['excluded', reason]
    audit.loc[audit.csv_file.isin(cohort.csv_file), 'status'] = 'included'
    save_csv(audit, OUTPUT_ROOT/'纳入排除报告.csv')
    if cohort.empty:
        raise ValueError('排除重复访视后无患者。')
    if cohort.PTID.duplicated().any():
        raise AssertionError('队列中仍存在重复患者。')
    return cohort


def load_features(row, expected_names):
    paths = [FEATURE_ROOT/sub/row.csv_file for sub in SUBDIRS]
    tables = [pd.read_csv(paths[0]), pd.read_csv(paths[1], header=None), pd.read_csv(paths[2], index_col=0)]
    for table, shape, path in zip(tables, [(14,47), (14,14), (14,232)], paths):
        if table.shape != shape:
            raise ValueError(f'{path}形状{table.shape}，期望{shape}。')
    if tables[0].columns.duplicated().any():
        raise ValueError('radiomics存在重复特征列。')
    others = np.setdiff1d(np.arange(1,247), np.arange(175,189))
    if list(tables[2].index.astype(str)) != list(map(str,range(175,189))):
        raise ValueError('other_R2SN行标签必须按175–188排序。')
    if list(tables[2].columns.astype(str)) != list(map(str,others)):
        raise ValueError('other_R2SN列标签必须按非扣带回1–246编号排序。')
    # 完整重现训练脚本的原始特征名称和展开顺序。
    names = [[], [], []]
    for i in range(14):
        hemi, region = ('L' if i%2 == 0 else 'R'), i//2+1
        names[0].extend(f'Rad_R{region}_{hemi}_{col}' for col in tables[0].columns)
        for j in range(i+1,14):
            th = 'L' if j%2 == 0 else 'R'
            names[1].append(f'Intra_R{region}{hemi}-R{j//2+1}{th}')
        names[2].extend(f'Inter_R{region}{hemi}_{col}' for col in tables[2].columns)
    for key, actual in zip(KEYS,names):
        if actual != list(expected_names[key]):
            raise ValueError(f'{row.csv_file}/{key}特征名称或顺序与训练模型不一致。')
    values = [t.to_numpy(dtype=float) for t in tables]
    # 严格上三角91条边；与训练代码一致，不含主对角线。
    values = [values[0].flatten(), values[1][np.triu_indices(14,k=1)], values[2].flatten()]
    for value in values:
        value[~np.isfinite(value)] = np.nan  # 缺失值仅交给原训练插补器transform
    return values


def positive_probability(model, X):
    classes = np.asarray(model.classes_)
    where = np.flatnonzero(classes == 1)
    if len(where) != 1:
        raise ValueError('模型缺少阳性类别1。')
    prob = model.predict_proba(X)[:,where[0]]
    if not np.isfinite(prob).all() or ((prob<0)|(prob>1)).any():
        raise ValueError('模型输出概率异常。')
    return prob


def metrics(y, prob, threshold):
    pred = (prob>=threshold).astype(int)
    tn,fp,fn,tp = confusion_matrix(y,pred,labels=[0,1]).ravel()
    ratio = lambda a,b: float(a/b) if b else np.nan
    return {'N':len(y),'N_positive':int(y.sum()),'N_negative':int((y==0).sum()),
            'AUC':float(roc_auc_score(y,prob)) if len(np.unique(y))==2 else np.nan,
            'ACC':float(accuracy_score(y,pred)), 'SEN':ratio(tp,tp+fn), 'SPE':ratio(tn,tn+fp),
            'PPV':ratio(tp,tp+fp),'NPV':ratio(tn,tn+fn),
            'F1':ratio(2*tp,2*tp+fp+fn),'Brier':float(brier_score_loss(y,prob)),
            'TN':int(tn),'FP':int(fp),'FN':int(fn),'TP':int(tp)}


def bootstrap_ci(y, prob, threshold, seed):
    # 每位患者只有一条记录；按类别分层重采样，不重训模型。
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(y==value) for value in [0,1]]
    if any(len(g)==0 for g in groups):
        return {}, 0
    samples = {key:[] for key in ['AUC','ACC','SEN','SPE','PPV','NPV','F1','Brier']}
    for _ in range(BOOTSTRAPS):
        idx = np.concatenate([rng.choice(g,len(g),replace=True) for g in groups])
        current = metrics(y[idx],prob[idx],threshold)
        for key in samples:
            samples[key].append(current[key])
    result = {}
    for key, values in samples.items():
        valid = np.asarray(values); valid = valid[np.isfinite(valid)]
        lo,hi = np.percentile(valid,[2.5,97.5]) if len(valid) else (np.nan,np.nan)
        result.update({key+'_CI_low':float(lo),key+'_CI_high':float(hi),key+'_CI_valid':len(valid)})
    return result, BOOTSTRAPS


def plot_task(y, prob, threshold, path, title):
    fig,axes = plt.subplots(1,2,figsize=(10,4))
    if len(np.unique(y))==2:
        fpr,tpr,_ = roc_curve(y,prob)
        axes[0].plot(fpr,tpr,label=f'AUC = {roc_auc_score(y,prob):.3f}')
        axes[0].legend(loc='lower right')
    axes[0].plot([0,1],[0,1],'--',color='gray')
    axes[0].set(xlabel='False positive rate',ylabel='True positive rate',title=title)
    cm = confusion_matrix(y,prob>=threshold,labels=[0,1])
    image=axes[1].imshow(cm,cmap='Blues')
    for i in range(2):
        for j in range(2):
            axes[1].text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else 'black')
    axes[1].set(xticks=[0,1],yticks=[0,1],xlabel='Predicted',ylabel='Actual',title=f'Threshold = {threshold:g}')
    fig.colorbar(image,ax=axes[1]); fig.tight_layout(); fig.savefig(path,dpi=200);plt.close(fig)


def load_bundles():
    bundles = {}
    for task,pos,neg in TASKS:
        path = MODEL_ROOT/task/'models'/'stacking_bundle.joblib'
        if not path.is_file():
            raise FileNotFoundError(f'缺少已训练推理包：{path}。请先用原训练代码保存，不能在ADNI上重训替代。')
        # 只加载自己训练、可信来源的joblib文件。
        bundle = joblib.load(path)
        required = {'base_pipelines','meta_pipeline','modality_keys','feature_names','covariate_names',
                    'use_covariates','positive_label','negative_label','decision_threshold','sklearn_version'}
        if not required.issubset(bundle):
            raise ValueError(f'{task}推理包缺字段：{required-set(bundle)}')
        if list(bundle['modality_keys']) != KEYS or (bundle['positive_label'],bundle['negative_label']) != (pos,neg):
            raise ValueError(f'{task}类别方向或模态顺序不一致。')
        if REQUIRE_SAME_SKLEARN_VERSION and bundle['sklearn_version'] != sklearn.__version__:
            raise RuntimeError(f"{task}训练sklearn={bundle['sklearn_version']}，当前={sklearn.__version__}，请使用相同环境。")
        if bundle['covariate_names'] != (['age','sex'] if bundle['use_covariates'] else []):
            raise ValueError('协变量定义与训练代码不一致。')
        if not 0<float(bundle['decision_threshold'])<1:
            raise ValueError('推理包阈值异常。')
        for key in KEYS:
            if len(bundle['feature_names'][key]) != {'rad':658,'intra':91,'inter':3248}[key]:
                raise ValueError(f'{task}/{key}原始特征数异常。')
        bundles[task] = (bundle,hashlib.sha256(path.read_bytes()).hexdigest())
    first = bundles[TASKS[0][0]][0]['feature_names']
    if any(bundle['feature_names']!=first for bundle,_ in bundles.values()):
        raise ValueError('三个任务的原始特征顺序不同，必须先核实训练推理包。')
    return bundles

def print_task_metrics(task, task_rows):
    model_names = {
        'rad': '影像组学 SVM',
        'intra': '内部网络 SVM',
        'inter': '外部网络 SVM',
        'stacking': 'Stacking 集成',
    }

    metric_names = {
        'AUC': 'AUC',
        'ACC': '准确率',
        'SEN': '敏感度',
        'SPE': '特异度',
        'PPV': '阳性预测值',
        'NPV': '阴性预测值',
        'F1': 'F1',
        'Brier': 'Brier评分',
    }

    percentage_keys = {
        'ACC', 'SEN', 'SPE', 'PPV', 'NPV'
    }

    def format_value(value, key):
        if pd.isna(value):
            return '不可用'
        if key in percentage_keys:
            return f'{value:.2%}'
        return f'{value:.3f}'

    print('\n' + '=' * 70)
    print(f"任务：{task.replace('_', ' ')}")

    for row in task_rows:
        model = model_names.get(row['model'], row['model'])

        print(f'\n【{model}】')
        print(
            f"人数：{row['N']}，"
            f"阳性：{row['N_positive']}，"
            f"阴性：{row['N_negative']}"
        )
        print(f"分类阈值：{row['threshold']:.3f}")

        for key, name in metric_names.items():
            value = format_value(row.get(key), key)

            low = row.get(f'{key}_CI_low')
            high = row.get(f'{key}_CI_high')

            if pd.notna(low) and pd.notna(high):
                value += (
                    f'（95% CI：'
                    f'{format_value(low, key)}–'
                    f'{format_value(high, key)}）'
                )

            print(f'{name}：{value}')

        matrix = pd.DataFrame(
            [
                [row['TN'], row['FP']],
                [row['FN'], row['TP']],
            ],
            index=['实际阴性', '实际阳性'],
            columns=['预测阴性', '预测阳性'],
        )

        print('混淆矩阵：')
        print(matrix.to_string())

    print('\n阳性类别为任务名称前面的类别。')
    print('Brier评分越低越好。')

def plot_combined_adni_figures():
    """按参考图绘制：上排三个ROC，下排三个混淆矩阵。"""
    from matplotlib.ticker import MaxNLocator

    figure_dir = OUTPUT_ROOT / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)

    task_configs = [
        ("AD_vs_NC", "AD vs NC", "NC", "AD"),
        ("MCI_vs_NC", "MCI vs NC", "NC", "MCI"),
        ("AD_vs_MCI", "AD vs MCI", "MCI", "AD"),
    ]

    with plt.rc_context({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.linewidth": 0.8,
        "pdf.fonttype": 42,
    }):
        fig, axes = plt.subplots(
            2, 3,
            figsize=(15, 9),
            gridspec_kw={"height_ratios": [1, 1]},
        )

        for col, (task, title, negative, positive) in enumerate(
            task_configs
        ):
            folder = OUTPUT_ROOT / task
            prediction_path = folder / "external_predictions.csv"
            metrics_path = folder / "external_metrics.csv"

            if not prediction_path.is_file():
                raise FileNotFoundError(prediction_path)
            if not metrics_path.is_file():
                raise FileNotFoundError(metrics_path)

            predictions = pd.read_csv(prediction_path)
            metric_table = pd.read_csv(metrics_path)

            stacking_rows = metric_table.loc[
                metric_table["model"].eq("stacking")
            ]
            if len(stacking_rows) != 1:
                raise ValueError(
                    f"{task}必须有且仅有一条Stacking指标记录。"
                )

            met = stacking_rows.iloc[0]
            y = predictions["y_true"].to_numpy(dtype=int)
            probability = predictions[
                "stacking_probability"
            ].to_numpy(dtype=float)

            if len(y) != int(met["N"]):
                raise ValueError(f"{task}预测人数与指标人数不一致。")

            if (
                not np.isfinite(probability).all()
                or ((probability < 0) | (probability > 1)).any()
            ):
                raise ValueError(f"{task}预测概率异常。")

            # ================= 上排：ROC =================
            ax = axes[0, col]

            ax.plot(
                [0, 1], [0, 1],
                color="#999999",
                linestyle="--",
                linewidth=1,
                zorder=1,
            )

            if len(np.unique(y)) == 2:
                fpr, tpr, _ = roc_curve(y, probability)

                auc = float(met["AUC"])
                low = met.get("AUC_CI_low", np.nan)
                high = met.get("AUC_CI_high", np.nan)

                legend_text = f"AUC={auc:.3f}"
                if pd.notna(low) and pd.notna(high):
                    legend_text += (
                        f"\n95% CI: {low:.3f}–{high:.3f}"
                    )

                ax.plot(
                    fpr,
                    tpr,
                    color="#FF493D",
                    linewidth=2.2,
                    label=legend_text,
                    zorder=3,
                )

                ax.legend(
                    loc="lower right",
                    frameon=False,
                    fontsize=8,
                    handlelength=1.8,
                    handletextpad=0.6,
                    borderaxespad=0.7,
                )
            else:
                ax.text(
                    0.5, 0.5,
                    "ROC unavailable:\nonly one outcome class",
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                )

            ax.set(
                xlim=(0, 1),
                ylim=(0, 1.02),
                xlabel="False Positive Rate",
                ylabel="True Positive Rate",
                title=f"{title} (N={len(y)})",
            )

            ticks = np.linspace(0, 1, 6)
            ax.set_xticks(ticks)
            ax.set_yticks(ticks)
            ax.set_axisbelow(True)
            ax.grid(
                True,
                color="#E8E8E8",
                linewidth=0.7,
                alpha=0.6,
            )

            for spine in ax.spines.values():
                spine.set_color("#777777")

            # ============== 下排：混淆矩阵 ==============
            ax = axes[1, col]

            threshold = float(met["threshold"])
            predicted = (probability >= threshold).astype(int)

            # 按保存的原模型阈值计算，不调整阈值。
            cm = confusion_matrix(
                y, predicted, labels=[0, 1]
            )

            saved_cm = np.array([
                [met["TN"], met["FP"]],
                [met["FN"], met["TP"]],
            ], dtype=int)

            if not np.array_equal(cm, saved_cm):
                raise ValueError(
                    f"{task}混淆矩阵与保存指标不一致，"
                    "请检查是否混用了不同运行结果。"
                )

            image = ax.imshow(
                cm,
                cmap="Blues",
                vmin=0,
                interpolation="nearest",
                aspect="equal",
            )

            colorbar = fig.colorbar(
                image,
                ax=ax,
                fraction=0.046,
                pad=0.04,
            )
            colorbar.set_label("Number of patients")
            colorbar.locator = MaxNLocator(
                nbins=5, integer=True
            )
            colorbar.update_ticks()

            labels = [negative, positive]
            ax.set_xticks([0, 1])
            ax.set_xticklabels(labels)
            ax.set_yticks([0, 1])
            ax.set_yticklabels(labels)

            ax.set_xlabel("Predicted label")
            ax.set_ylabel("True label")

            ax.set_title(
                f"ACC={met['ACC']:.3f}  "
                f"SEN={met['SEN']:.3f}  "
                f"SPE={met['SPE']:.3f}",
                pad=10,
            )

            for i in range(2):
                for j in range(2):
                    ax.text(
                        j, i,
                        str(cm[i, j]),
                        ha="center",
                        va="center",
                        fontsize=17,
                        color=(
                            "white"
                            if cm[i, j] > cm.max() / 2
                            else "black"
                        ),
                    )

            ax.grid(False)

        fig.subplots_adjust(
            left=0.06,
            right=0.97,
            bottom=0.08,
            top=0.95,
            wspace=0.35,
            hspace=0.42,
        )

        for extension in ["png", "pdf"]:
            path = (
                figure_dir
                / f"ADNI_ROC_confusion_three_tasks.{extension}"
            )
            fig.savefig(
                path,
                dpi=300,
                bbox_inches="tight",
                facecolor="white",
            )
            print(f"已保存组合图：{path}")

        plt.close(fig)

def main():
    if COHORT_POLICY not in ['baseline_only','earliest_available']:
        raise ValueError('COHORT_POLICY配置不合法。')
    if BOOTSTRAPS<1:
        raise ValueError('BOOTSTRAPS必须为正整数。')
    # 不覆盖既往验证结果，避免失败重跑后混入旧的结果。
    if OUTPUT_ROOT.exists() and any(OUTPUT_ROOT.iterdir()):
        raise FileExistsError(f'输出目录非空，请更换OUTPUT_ROOT或手动整理：{OUTPUT_ROOT}')
    OUTPUT_ROOT.mkdir(parents=True,exist_ok=True)
    bundles = load_bundles()
    clinical = load_clinical()
    dev_ids,audit = development_audit()
    if audit['independence_status']!='user_confirmed_disjoint':
        warnings.warn('患者独立性尚未充分核实，请查看运行说明中的independence字段。')
    cohort = build_cohort(clinical,dev_ids)
    arrays, valid, errors = [[],[],[]],[],[]
    missing_rows = []
    for row in cohort.itertuples():
        try:
            values = load_features(row,bundles[TASKS[0][0]][0]['feature_names'])
            missing_rows.append({'subject_id':row.subject_id,
                                 **{key+'_missing':int(np.isnan(v).sum()) for key,v in zip(KEYS,values)},
                                 'age_missing':bool(pd.isna(row.age)),'sex_missing':bool(pd.isna(row.sex))})
            for destination,value in zip(arrays,values):
                destination.append(value)
            valid.append(row._asdict())
        except (ValueError,TypeError,OSError) as exc:
            errors.append({'subject_id':row.subject_id,'reason':str(exc)})
    save_csv(pd.DataFrame(errors,columns=['subject_id','reason']),OUTPUT_ROOT/'特征读取失败.csv')

    if errors:
        raise ValueError('存在特征形状、名称或读取异常。为避免静默改变分析人群，已停止；请查看特征读取失败.csv。')
    if not valid:
        raise ValueError('无可验证患者。')
    info = pd.DataFrame(valid).drop(columns=['Index'],errors='ignore')
    save_csv(info,OUTPUT_ROOT/'外部验证纳入队列.csv')
    save_csv(pd.DataFrame(missing_rows),OUTPUT_ROOT/'缺失值报告.csv')
    X = [np.asarray(a,dtype=float) for a in arrays]
    cov = info[['age', 'sex']].to_numpy(dtype=float, copy=True)
    cov[~np.isfinite(cov)] = np.nan
    summary = []
    for ti,(task,pos,neg) in enumerate(TASKS):
        bundle,digest = bundles[task]
        mask = info.label.isin([pos,neg]).to_numpy()
        if not mask.any():
            summary.append({'task':task,'status':'no_eligible_subjects'})
            continue
        y = (info.loc[mask,'label'].to_numpy()==pos).astype(int)
        folder = OUTPUT_ROOT/task;folder.mkdir(exist_ok=True)
        base = np.column_stack([positive_probability(bundle['base_pipelines'][key],X[m][mask]) for m,key in enumerate(KEYS)])
        z = np.column_stack([base,cov[mask]]) if bundle['use_covariates'] else base
        model = bundle['meta_pipeline']
        prob = positive_probability(model,z)
        threshold = float(bundle['decision_threshold'])
        pred = info.loc[mask].reset_index(drop=True).copy()
        pred['y_true']=y
        for m,key in enumerate(KEYS):
            pred[key+'_final_probability']=base[:,m]
        pred['stacking_probability']=prob
        pred['stacking_score_log_odds']=np.asarray(model.decision_function(z)).ravel()
        pred['y_pred']=(prob>=threshold).astype(int)
        pred['positive_diagnosis']={2:'AD',1:'MCI',0:'NC'}[pos]
        pred['negative_diagnosis']={2:'AD',1:'MCI',0:'NC'}[neg]
        save_csv(pred,folder/'external_predictions.csv')
        task_rows=[]
        for mi,(name,p) in enumerate([('rad',base[:,0]),('intra',base[:,1]),('inter',base[:,2]),('stacking',prob)]):
            # 元模型使用原保存阈值，单模态沿用训练代码中的0.5。
            cutoff = threshold if name=='stacking' else 0.5
            ci,n_boot = bootstrap_ci(y,p,cutoff,RANDOM_STATE+ti*100+mi)
            result=dict(task=task,model=name,status='evaluated' if len(np.unique(y))==2 else 'single_class_AUC_unavailable',
                        threshold=cutoff,model_sha256=digest,**metrics(y,p,cutoff),**ci,
                        bootstraps=n_boot,independence_status=audit['independence_status'])
            task_rows.append(result);summary.append(result)
        save_csv(pd.DataFrame(task_rows),folder/'external_metrics.csv')
        plot_task(y,prob,threshold,folder/'external_ROC_confusion.png',task.replace('_',' '))
        if len(np.unique(y))==2:
            fpr,tpr,thresholds=roc_curve(y,prob)
            save_csv(pd.DataFrame({'FPR':fpr,'TPR':tpr,'threshold':thresholds}),folder/'ROC_points.csv')
        print_task_metrics(task, task_rows)
    save_csv(pd.DataFrame(summary),OUTPUT_ROOT/'all_tasks_external_metrics.csv')
    plot_combined_adni_figures()
    notes={'clinical_source':str(CLINICAL_CSV),'feature_root':str(FEATURE_ROOT),'model_root':str(MODEL_ROOT),
           'cohort_policy':COHORT_POLICY,'VISCODE_aliases':VISCODE_ALIASES,'patients':len(info),
           'diagnosis_source':'contemporaneous DX; CN->NC, MCI->MCI, Dementia->AD; never DX_bl fallback',
           'age':'AGE + Years_bl (Month/12 fallback); baseline increment 0; missing uses saved training imputer',
           'pipeline':'original fitted imputer/scaler/selector/SVM -> three probabilities -> original fitted LR',
           'feature_dimensions':[658,91,3248],'intra':'strict upper triangle k=1; 91 edges',
           'threshold':'saved model decision_threshold; no external tuning',
           'bootstrap':'patient-level class-stratified percentile 95% CI, conditional on frozen models',
           'sklearn_version':sklearn.__version__,'independence':audit,
           'anatomical_order_limitation':'unlabelled radiomics/intra rows must retain BNA 175–188 order, as training assumed',
           'scope':'three source SVMs and original stacking model; no new clinical-only model, no external fit or SHAP retraining'}
    (OUTPUT_ROOT/'运行说明.json').write_text(json.dumps(notes,ensure_ascii=False,indent=2),encoding='utf-8')
    print('完成：',OUTPUT_ROOT)


if __name__=='__main__':
    main()

