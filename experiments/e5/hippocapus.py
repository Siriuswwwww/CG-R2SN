
# -*- coding: utf-8 -*-
"""
海马 vs 扣带回：整体三模态 Stacking 对比

研究目的：
比较海马与扣带回在三个二分类任务中的整体分类能力。

每个脑区：
Radiomics SVM
Intra SVM
Inter SVM
       ↓
三个基学习器输出 OOF 概率
       ↓
拼接年龄、性别
       ↓
Logistic Regression 元学习器
       ↓
最终分类结果

不进行模态消融，不进行单模态组合对比。

评价：
1. AD vs NC
2. MCI vs NC
3. AD vs MCI

输出：
1. ROC曲线（三个任务）
2. 海马与扣带回整体AUC对比图
3. AUC的95% Bootstrap置信区间
4. ACC、SEN、SPE等分类指标
5. 患者预测概率及特征筛选记录

"""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn

from packaging.version import Version

from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectFromModel
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import (
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    accuracy_score
)


# ============================================================
# 1. 路径及参数
# ============================================================

EXCEL_PATH = Path(r'example/data\data_nii\特征汇总.xlsx')

DATA_ROOT = Path(r'example/data\data_clean\R2SN')

HIPPO_EXTRA_ROOT = Path(r'example/data\data_nii\Hippocampus')

OUTPUT_DIR = Path(
    r'example/project\result\e5\海马_扣带回_总体对比'
)

CENTERS = ['T2', 'T3', 'T4']

LABEL_COLUMN = '临床诊断'

HIPPO_BASE_DIRS = {}
CG_BASE_DIRS = {}

REGIONS = {

    'Hippocampus': dict(
        n_roi=4,
        roots=[DATA_ROOT, HIPPO_EXTRA_ROOT],
        folder_suffixes=['H', 'Hipp', 'Hippocampus'],
        subfolders=['radiomics', 'H_R2SN', 'other_R2SN'],
        overrides=HIPPO_BASE_DIRS
    ),

    'Cingulate': dict(
        n_roi=14,
        roots=[DATA_ROOT],
        folder_suffixes=['CG'],
        subfolders=['radiomics', 'CG_R2SN', 'other_R2SN'],
        overrides=CG_BASE_DIRS
    )

}


# 保持附件原来的内部网络处理方式
# full：保留全部矩阵元素
# upper：仅保留无对角线的上三角连接
INTRA_MODE = 'full'


# 数据划分
EVALUATION_MODE = 'holdout'

TEST_SIZE = 0.20

OUTER_SPLITS = 5

OOF_SPLITS = 5

RANDOM_STATE = 42


# 年龄、性别是否加入元学习器
USE_COVARIATES = True


# 分类阈值
DECISION_THRESHOLD = 0.5


# Elastic Net
C_SELECTOR = 0.5

L1_RATIO = 0.5

SELECT_THRESHOLD = 1e-8

SELECTOR_MAX_ITER = 20000


# SVM
C_SVM = 1.0

GAMMA_SVM = 'scale'


# Logistic Regression
C_META = 1.0


# Bootstrap
BOOTSTRAP_REPEATS = 1000


# 绘图
SHOW_PLOTS = True

HIPPO_COLOR = '#CB9475'

CG_COLOR = '#3E608D'

LINE_COLOR = '#909291'


plt.rcParams['font.sans-serif'] = [
    'SimHei',
    'Microsoft YaHei',
    'DejaVu Sans'
]

plt.rcParams['axes.unicode_minus'] = False


TASKS = [
    ('AD vs NC', 'AD', 'NC'),
    ('MCI vs NC', 'MCI', 'NC'),
    ('AD vs MCI', 'AD', 'MCI')
]


MODALITIES = ['rad', 'intra', 'inter']


if Version(sklearn.__version__) < Version('1.2'):
    raise RuntimeError('请安装 scikit-learn >= 1.2')


# ============================================================
# 2. 基础工具
# ============================================================

def save_csv(df, path):

    path = Path(path)

    path.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(
        path,
        index=False,
        encoding='utf-8-sig'
    )


def numeric_array(table, path):

    try:

        arr = table.to_numpy(dtype=float)

    except (TypeError, ValueError) as exc:

        raise ValueError(
            f'发现非数值特征：{path}'
        ) from exc

    arr[~np.isfinite(arr)] = np.nan

    return arr


def encode_sex(v):

    if pd.isna(v):
        return np.nan

    s = str(v).strip().lower()

    if s in ['男', 'male', 'm', '1', '1.0']:
        return 1.

    if s in ['女', 'female', 'f', '0', '0.0']:
        return 0.

    raise ValueError(f'无法识别性别编码：{v}')


# ============================================================
# 3. 定位海马与扣带回数据
# ============================================================

def locate_files(region, center, sid):

    cfg = REGIONS[region]

    if center in cfg['overrides']:

        bases = [Path(cfg['overrides'][center])]

    else:

        bases = []

        for root in cfg['roots']:

            for suffix in cfg['folder_suffixes']:

                bases.extend([
                    Path(root) / center / f'{center}_{suffix}',
                    Path(root) / f'{center}_{suffix}'
                ])

            bases.append(Path(root) / center)

    found = {}

    for base in bases:

        paths = tuple(
            base / sub / f'{sid}.csv'
            for sub in cfg['subfolders']
        )

        if all(p.is_file() for p in paths):

            found[tuple(str(p.resolve()) for p in paths)] = paths

    if len(found) > 1:

        raise ValueError(
            f'{region}/{center}/{sid}匹配多个目录，请检查路径。'
        )

    return next(iter(found.values())) if found else None


# ============================================================
# 4. 读取单个脑区的三模态特征
# ============================================================

def read_region_files(paths, region):

    n = REGIONS[region]['n_roi']

    rad = pd.read_csv(paths[0])

    intra = pd.read_csv(
        paths[1],
        header=None
    )

    inter = pd.read_csv(
        paths[2],
        index_col=0
    )

    expected = [
        (n, 47),
        (n, n),
        (n, 246 - n)
    ]

    for table, shape, path in zip(
        [rad, intra, inter],
        expected,
        paths
    ):

        if table.shape != shape:

            raise ValueError(
                f'{region}文件形状错误：{path}\n'
                f'当前：{table.shape}，预期：{shape}'
            )

    row_ids = tuple(
        inter.index.astype(str)
    )

    cols = tuple(
        inter.columns.astype(str)
    )

    if len(set(row_ids)) != n:

        raise ValueError('ROI编号重复。')

    if not inter.columns.is_unique:

        raise ValueError('Inter特征列存在重复。')

    if not rad.columns.is_unique:

        raise ValueError('Radiomics特征列存在重复。')

    if region == 'Hippocampus':

        if row_ids != ('215', '216', '217', '218'):

            raise ValueError(
                f'海马ROI顺序错误：{row_ids}'
            )

    # 验证全脑外部ROI编号
    if all(v.isdigit() for v in row_ids + cols):

        expected_cols = (
            set(range(1, 247))
            - set(map(int, row_ids))
        )

        if set(map(int, cols)) != expected_cols:

            raise ValueError(
                f'{region}外部ROI编号不符合预期。'
            )

    a, matrix, c = [
        numeric_array(t, p)
        for t, p in zip(
            [rad, intra, inter],
            paths
        )
    ]

    # 内部网络
    if INTRA_MODE == 'full':

        b = matrix.ravel()

        pairs = [
            (i, j)
            for i in range(n)
            for j in range(n)
        ]

    elif INTRA_MODE == 'upper':

        lower = matrix[np.tril_indices(n, -1)]

        lower_finite = lower[np.isfinite(lower)]

        triangular = (
            len(lower_finite) == 0
            or np.allclose(
                lower_finite,
                0,
                atol=1e-7
            )
        )

        symmetric = np.allclose(
            matrix,
            matrix.T,
            atol=1e-7,
            equal_nan=True
        )

        if not (triangular or symmetric):

            raise ValueError(
                f'{region}内部网络不是对称矩阵或上三角存储。'
            )

        ii, jj = np.triu_indices(n, k=1)

        b = matrix[ii, jj]

        pairs = list(zip(ii, jj))

    else:

        raise ValueError(
            'INTRA_MODE只能设置为full或upper。'
        )

    # 特征名称
    names = [

        np.array([
            f'{region}_Rad_ROI{roi}_{col}'
            for roi in row_ids
            for col in rad.columns
        ]),

        np.array([
            f'{region}_Intra_ROI{row_ids[i]}-ROI{row_ids[j]}'
            for i, j in pairs
        ]),

        np.array([
            f'{region}_Inter_ROI{roi}-ROI{col}'
            for roi in row_ids
            for col in cols
        ])

    ]

    schema = (
        tuple(rad.columns.astype(str)),
        row_ids,
        cols
    )

    return [
        a.ravel(),
        b,
        c.ravel()
    ], names, schema


# ============================================================
# 5. 构建海马和扣带回的共同患者队列
# ============================================================

def load_matched_cohort():

    if not EXCEL_PATH.is_file():

        raise FileNotFoundError(EXCEL_PATH)

    df = pd.read_excel(EXCEL_PATH)

    required = [
        'subject_id',
        LABEL_COLUMN
    ]

    if USE_COVARIATES:

        required += ['年龄', '性别']

    if any(c not in df.columns for c in required):

        raise ValueError(
            f'Excel缺少必要列：{required}'
        )

    df = df[
        df[LABEL_COLUMN].isin(['NC', 'MCI', 'AD'])
    ].copy()

    if df.subject_id.isna().any():

        raise ValueError('subject_id存在缺失。')

    df['subject_id'] = (
        df.subject_id.astype(str).str.strip()
    )

    if (
        df.subject_id.eq('').any()
        or df.subject_id.duplicated().any()
    ):

        raise ValueError(
            'subject_id为空或重复，请检查患者记录。'
        )

    arrays = {
        region: [[], [], []]
        for region in REGIONS
    }

    feature_names = {}

    schemas = {}

    records = []

    skipped = []

    file_audit = []

    for _, row in df.iterrows():

        sid = row.subject_id

        matches = {

            region: [
                (center, paths)
                for center in CENTERS
                if (
                    paths := locate_files(
                        region,
                        center,
                        sid
                    )
                ) is not None
            ]

            for region in REGIONS
        }

        if any(len(v) > 1 for v in matches.values()):

            raise ValueError(
                f'{sid}在多个中心存在重复数据。'
            )

        if any(not v for v in matches.values()):

            skipped.append({
                'subject_id': sid,
                'reason': '缺少海马或扣带回完整特征'
            })

            continue

        centers_found = {
            v[0][0]
            for v in matches.values()
        }

        if len(centers_found) != 1:

            raise ValueError(
                f'{sid}海马与扣带回中心不一致。'
            )

        center = next(iter(centers_found))

        for region in REGIONS:

            paths = matches[region][0][1]

            values, names, schema = read_region_files(
                paths,
                region
            )

            if region not in schemas:

                schemas[region] = schema

                feature_names[region] = names

            elif schemas[region] != schema:

                raise ValueError(
                    f'{region}/{sid}特征结构不一致。'
                )

            for m in range(3):

                arrays[region][m].append(
                    values[m]
                )

                file_audit.append({

                    'subject_id': sid,
                    'center': center,
                    'region': region,
                    'modality': MODALITIES[m],
                    'path': str(paths[m])

                })

        age = pd.to_numeric(
            row.get('年龄', np.nan),
            errors='coerce'
        )

        sex = (
            encode_sex(row.get('性别', np.nan))
            if USE_COVARIATES
            else np.nan
        )

        records.append({

            'subject_id': sid,
            'center': center,
            'diagnosis': row[LABEL_COLUMN],
            'age': age,
            'sex': sex

        })

    save_csv(
        pd.DataFrame(skipped),
        OUTPUT_DIR / 'skipped_patients.csv'
    )

    if not records:

        raise ValueError(
            '没有海马和扣带回六份文件均完整的患者。'
        )

    metadata = pd.DataFrame(records)

    X = {

        region: [
            np.asarray(a, dtype=float)
            for a in matrices
        ]

        for region, matrices in arrays.items()

    }

    covariates = metadata[
        ['age', 'sex']
    ].to_numpy(float)

    save_csv(
        metadata,
        OUTPUT_DIR / 'matched_cohort.csv'
    )

    save_csv(
        pd.DataFrame(file_audit),
        OUTPUT_DIR / 'matched_input_files.csv'
    )

    for region in REGIONS:

        for m in range(3):

            save_csv(

                pd.DataFrame({
                    'feature': feature_names[region][m]
                }),

                OUTPUT_DIR /
                f'{region}_{MODALITIES[m]}_feature_names.csv'

            )

    print('\n共同患者数量：', len(metadata))

    print('\n各中心诊断分布：')

    print(
        metadata.groupby(
            ['center', 'diagnosis']
        ).size().unstack(fill_value=0)
    )

    print('\n特征维度：')

    for region in REGIONS:

        for m, modality in enumerate(MODALITIES):

            print(
                region,
                modality,
                X[region][m].shape
            )

    return (
        X,
        covariates,
        metadata,
        feature_names
    )


# ============================================================
# 6. 基学习器：SVM
# ============================================================

class SVMOrPrior(ClassifierMixin, BaseEstimator):

    def __init__(
        self,
        C=1.0,
        gamma='scale',
        random_state=42
    ):

        self.C = C
        self.gamma = gamma
        self.random_state = random_state

    def fit(self, X, y):

        X = np.asarray(X)

        y = np.asarray(y, dtype=int)

        if set(np.unique(y)) != {0, 1}:

            raise ValueError(
                'SVM训练部分必须包含两个类别。'
            )

        self.classes_ = np.array([0, 1])

        self.n_features_in_ = X.shape[1]

        self.prior_ = float(y.mean())

        self.model_ = None

        if X.shape[1]:

            self.model_ = SVC(

                C=self.C,
                gamma=self.gamma,
                kernel='rbf',
                probability=True,
                class_weight='balanced',
                random_state=self.random_state,
                cache_size=256

            ).fit(X, y)

        return self

    def predict_proba(self, X):

        X = np.asarray(X)

        if X.shape[1] != self.n_features_in_:

            raise ValueError('特征数量不一致。')

        if self.model_ is None:

            return np.tile(
                [1 - self.prior_, self.prior_],
                (len(X), 1)
            )

        return self.model_.predict_proba(X)

    def predict(self, X):

        return (
            self.predict_proba(X)[:, 1] >= 0.5
        ).astype(int)


# ============================================================
# 7. 基学习器 Pipeline
# ============================================================

def make_base_pipeline(seed):

    kw = dict(

        C=C_SELECTOR,
        l1_ratio=L1_RATIO,
        solver='saga',
        class_weight='balanced',
        max_iter=SELECTOR_MAX_ITER,
        tol=1e-4,
        random_state=seed

    )

    if Version(sklearn.__version__) < Version('1.8'):

        kw['penalty'] = 'elasticnet'

    return Pipeline([

        (
            'imputer',
            SimpleImputer(
                strategy='median',
                keep_empty_features=True
            )
        ),

        (
            'scaler',
            StandardScaler()
        ),

        (
            'select',
            SelectFromModel(

                LogisticRegression(**kw),

                threshold=SELECT_THRESHOLD

            )
        ),

        (
            'svm',
            SVMOrPrior(

                C=C_SVM,
                gamma=GAMMA_SVM,
                random_state=seed

            )
        )

    ])


# ============================================================
# 8. 元学习器：LR
# ============================================================

def make_meta_pipeline(seed):

    transforms = [

        (
            'probabilities',
            'passthrough',
            [0, 1, 2]
        )

    ]

    if USE_COVARIATES:

        transforms.append(

            (
                'covariates',

                Pipeline([

                    (
                        'imputer',
                        SimpleImputer(
                            strategy='median',
                            keep_empty_features=True
                        )
                    ),

                    (
                        'scaler',
                        StandardScaler()
                    )

                ]),

                [3, 4]

            )

        )

    kw = dict(

        C=C_META,
        solver='lbfgs',
        class_weight='balanced',
        max_iter=3000,
        random_state=seed

    )

    if Version(sklearn.__version__) >= Version('1.8'):

        kw['l1_ratio'] = 0.0

    else:

        kw['penalty'] = 'l2'

    return Pipeline([

        (
            'preprocess',
            ColumnTransformer(
                transforms,
                remainder='drop'
            )
        ),

        (
            'lr',
            LogisticRegression(**kw)
        )

    ])


def meta_input(probabilities, covariates):

    if USE_COVARIATES:

        return np.column_stack([
            probabilities,
            covariates
        ])

    return probabilities.copy()


def positive_probability(model, X):

    column = np.flatnonzero(
        np.asarray(model.classes_) == 1
    )

    if len(column) != 1:

        raise ValueError('没有找到阳性类别。')

    return model.predict_proba(X)[:, column[0]]


# ============================================================
# 9. 分类性能指标
# ============================================================

def metrics(y, probability):

    pred = (
        probability >= DECISION_THRESHOLD
    )

    tn, fp, fn, tp = confusion_matrix(
        y,
        pred,
        labels=[0, 1]
    ).ravel()

    return {

        'AUC': float(
            roc_auc_score(y, probability)
        ),

        'ACC': float(
            accuracy_score(y, pred)
        ),

        'SEN': float(
            tp / (tp + fn)
        ),

        'SPE': float(
            tn / (tn + fp)
        ),

        'TN': int(tn),
        'FP': int(fp),
        'FN': int(fn),
        'TP': int(tp)

    }


# ============================================================
# 10. 整体模型训练
# ============================================================

def run_task(
    task,
    positive,
    negative,
    X_all,
    cov_all,
    info_all,
    feature_names,
    seed
):

    folder = OUTPUT_DIR / task.replace(' ', '_')

    folder.mkdir(
        parents=True,
        exist_ok=True
    )

    # 仅保留当前任务的患者
    idx = np.flatnonzero(

        info_all.diagnosis.isin(
            [positive, negative]
        ).to_numpy()

    )

    info = (
        info_all.iloc[idx]
        .reset_index(drop=True)
        .copy()
    )

    y = info.diagnosis.eq(
        positive
    ).to_numpy(int)

    cov = cov_all[idx]

    X = {

        region: [
            a[idx]
            for a in matrices
        ]

        for region, matrices in X_all.items()

    }

    # 同一任务只进行一次患者划分
    if EVALUATION_MODE == 'holdout':

        tr, te = train_test_split(

            np.arange(len(y)),

            test_size=TEST_SIZE,

            stratify=y,

            random_state=seed

        )

        outer = [(tr, te)]

    elif EVALUATION_MODE == 'outer5':

        if np.bincount(
            y,
            minlength=2
        ).min() < OUTER_SPLITS:

            raise ValueError(
                '外层五折类别人数不足。'
            )

        outer = list(

            StratifiedKFold(

                OUTER_SPLITS,
                shuffle=True,
                random_state=seed

            ).split(
                np.zeros(len(y)),
                y
            )

        )

    else:

        raise ValueError(
            'EVALUATION_MODE必须是holdout或outer5。'
        )

    # 只保留两个整体模型
    predictions = {

        region: np.full(
            len(y),
            np.nan
        )

        for region in REGIONS

    }

    coverage = np.zeros(len(y), dtype=int)

    heldout_fold = np.zeros(len(y), dtype=int)

    counts = []

    selected_features = []

    parameters = []

    meta_coefficients = []

    fold_metrics = []

    split_records = []

    base_records = []

    # 外层训练/测试
    for outer_f, (tr, te) in enumerate(outer, 1):

        if set(info.subject_id.iloc[tr]) & set(
            info.subject_id.iloc[te]
        ):

            raise AssertionError(
                '训练集与测试集患者重叠。'
            )

        if np.bincount(
            y[tr],
            minlength=2
        ).min() < OOF_SPLITS:

            raise ValueError(
                '训练集类别人数不足以进行OOF五折。'
            )

        if len(np.unique(y[te])) != 2:

            raise ValueError(
                '测试集必须同时包含两个类别。'
            )

        # 训练集内部五折
        cv = list(

            StratifiedKFold(

                OOF_SPLITS,
                shuffle=True,
                random_state=seed + outer_f - 1

            ).split(
                np.zeros(len(tr)),
                y[tr]
            )

        )

        assignment = np.zeros(
            len(tr),
            dtype=int
        )

        seen = np.zeros(
            len(tr),
            dtype=int
        )

        for f, (a, b) in enumerate(cv, 1):

            assignment[b] = f

            seen[b] += 1

        assert np.all(seen == 1)

        for local, j in enumerate(tr):

            split_records.append({

                'subject_id': info.subject_id.iloc[j],
                'outer_fold': outer_f,
                'subset': 'train',
                'oof_fold': int(assignment[local]),
                'y_true': int(y[j])

            })

        for j in te:

            split_records.append({

                'subject_id': info.subject_id.iloc[j],
                'outer_fold': outer_f,
                'subset': 'test',
                'oof_fold': 0,
                'y_true': int(y[j])

            })

        coverage[te] += 1

        heldout_fold[te] = outer_f

        print(
            f'\n{task} 外层{outer_f}：'
            f'训练{len(tr)}，测试{len(te)}'
        )

        # ====================================================
        # 分别训练海马和扣带回
        # ====================================================

        for region in REGIONS:

            # 三个模态的OOF概率
            oof = np.full(
                (len(tr), 3),
                np.nan
            )

            # 测试集三个模态的概率
            test_base = np.zeros(
                (len(te), 3)
            )

            # 每个模态分别训练SVM
            for m, modality in enumerate(MODALITIES):

                fold_test = []

                for f, (a, b) in enumerate(cv, 1):

                    fit_seed = (
                        seed
                        + (outer_f - 1) * 1000
                        + m * 100
                        + f
                    )

                    model = make_base_pipeline(
                        fit_seed
                    )

                    # 仅使用当前折训练数据
                    model.fit(
                        X[region][m][tr[a]],
                        y[tr[a]]
                    )

                    # OOF预测
                    oof[b, m] = positive_probability(

                        model,

                        X[region][m][tr[b]]

                    )

                    # 同一个模型预测外层测试集
                    fold_test.append(

                        positive_probability(

                            model,

                            X[region][m][te]

                        )

                    )

                    # 特征筛选记录
                    select = model.named_steps['select']

                    support = select.get_support()

                    iterations = int(
                        select.estimator_.n_iter_.max()
                    )

                    converged = (
                        iterations < SELECTOR_MAX_ITER
                    )

                    if not converged:

                        warnings.warn(
                            f'{region}/{modality}/OOF{f} '
                            'Elastic Net达到迭代上限。'
                        )

                    counts.append({

                        'task': task,
                        'region': region,
                        'modality': modality,
                        'outer_fold': outer_f,
                        'oof_fold': f,
                        'fit_samples': len(a),
                        'selected_features': int(
                            support.sum()
                        ),
                        'original_features': len(support),
                        'selector_iterations': iterations,
                        'selector_converged': converged,
                        'prior_only': (
                            model.named_steps['svm'].model_
                            is None
                        )

                    })

                    parameters.append({

                        'task': task,
                        'region': region,
                        'modality': modality,
                        'outer_fold': outer_f,
                        'oof_fold': f,
                        'C_selector': C_SELECTOR,
                        'l1_ratio': L1_RATIO,
                        'C_svm': C_SVM,
                        'gamma_svm': GAMMA_SVM

                    })

                    for j in np.flatnonzero(support):

                        selected_features.append({

                            'task': task,
                            'region': region,
                            'modality': modality,
                            'outer_fold': outer_f,
                            'oof_fold': f,
                            'feature': feature_names[
                                region
                            ][m][j],

                            'EN_coefficient': float(
                                select.estimator_.coef_[0, j]
                            )

                        })

                    print(
                        f'  {region}/{modality} '
                        f'OOF{f}：'
                        f'{int(support.sum())}/{len(support)} '
                        '特征'
                    )

                # 测试集五个模型概率取平均
                test_base[:, m] = np.mean(
                    fold_test,
                    axis=0
                )

            assert np.isfinite(oof).all()

            assert np.isfinite(test_base).all()

            # =================================================
            # 保存三个基模型的概率
            # =================================================

            for subset, ids, probs in [

                ('train_oof', tr, oof),

                ('test_mean', te, test_base)

            ]:

                for local, j in enumerate(ids):

                    base_records.append({

                        'subject_id': info.subject_id.iloc[j],

                        'region': region,

                        'outer_fold': outer_f,

                        'subset': subset,

                        'rad_probability': float(
                            probs[local, 0]
                        ),

                        'intra_probability': float(
                            probs[local, 1]
                        ),

                        'inter_probability': float(
                            probs[local, 2]
                        )

                    })

            # =================================================
            # 第二层：LR
            # =================================================

            ztrain = meta_input(
                oof,
                cov[tr]
            )

            ztest = meta_input(
                test_base,
                cov[te]
            )

            meta = make_meta_pipeline(
                seed + outer_f - 1
            )

            meta.fit(
                ztrain,
                y[tr]
            )

            probability = positive_probability(
                meta,
                ztest
            )

            predictions[region][te] = probability

            # 测试集性能
            mm = metrics(
                y[te],
                probability
            )

            fold_metrics.append({

                'task': task,
                'region': region,
                'outer_fold': outer_f,
                **mm

            })

            # 保存元学习器系数
            input_names = [

                'rad_probability',
                'intra_probability',
                'inter_probability'

            ]

            if USE_COVARIATES:

                input_names += [
                    'age_standardized',
                    'sex_standardized'
                ]

            coefficients = (
                meta.named_steps['lr'].coef_[0]
            )

            for name, coef in zip(
                input_names,
                coefficients
            ):

                meta_coefficients.append({

                    'task': task,
                    'region': region,
                    'outer_fold': outer_f,
                    'meta_feature': name,
                    'coefficient': float(coef)

                })

            print(
                f'  {region} 整体模型：'
                f'AUC={mm["AUC"]:.4f} '
                f'ACC={mm["ACC"]:.4f}'
            )

    # ========================================================
    # 汇总留出预测
    # ========================================================

    evaluation = coverage > 0

    if EVALUATION_MODE == 'outer5':

        if not np.all(coverage == 1):

            raise AssertionError(
                '外层五折中每位患者必须恰好被预测一次。'
            )

    if np.any(coverage[evaluation] != 1):

        raise AssertionError(
            '患者测试预测次数不正确。'
        )

    result_info = (
        info.loc[evaluation]
        .reset_index(drop=True)
    )

    result_y = y[evaluation]

    probs = {

        region: values[evaluation]

        for region, values in predictions.items()

    }

    # 每位测试患者分别保存海马和扣带回概率
    rows = []

    for region in REGIONS:

        for i, p in enumerate(probs[region]):

            rows.append({

                'task': task,

                'subject_id': result_info.subject_id.iloc[i],

                'center': result_info.center.iloc[i],

                'diagnosis': result_info.diagnosis.iloc[i],

                'y_true': int(result_y[i]),

                'y_pred': int(
                    p >= DECISION_THRESHOLD
                ),

                'outer_fold': int(
                    heldout_fold[evaluation][i]
                ),

                'region': region,

                'probability': float(p)

            })

    save_csv(
        pd.DataFrame(rows),
        folder / 'heldout_predictions.csv'
    )

    # 保存训练过程记录
    save_csv(
        pd.DataFrame(split_records),
        folder / 'patient_splits.csv'
    )

    save_csv(
        pd.DataFrame(counts),
        folder / 'feature_counts.csv'
    )

    save_csv(
        pd.DataFrame(selected_features),
        folder / 'selected_features_by_fold.csv'
    )

    save_csv(
        pd.DataFrame(parameters),
        folder / 'base_parameters.csv'
    )

    save_csv(
        pd.DataFrame(meta_coefficients),
        folder / 'meta_coefficients.csv'
    )

    save_csv(
        pd.DataFrame(fold_metrics),
        folder / 'fold_metrics.csv'
    )

    save_csv(
        pd.DataFrame(base_records),
        folder / 'base_probabilities.csv'
    )

    return {

        'task': task,

        'y': result_y,

        'probabilities': probs,

        'metadata': result_info

    }


# ============================================================
# 11. Bootstrap置信区间与海马-扣带回配对比较
# ============================================================

def auc_bootstrap(result, seed):

    y = result['y']

    probs = result['probabilities']

    regions = list(REGIONS.keys())

    scores = {

        region: roc_auc_score(
            y,
            probs[region]
        )

        for region in regions

    }

    rng = np.random.default_rng(seed)

    groups = [

        np.flatnonzero(y == label)

        for label in (0, 1)

    ]

    if min(map(len, groups)) == 0:

        raise ValueError(
            'Bootstrap要求测试集同时包含两个类别。'
        )

    boot = np.zeros(
        (BOOTSTRAP_REPEATS, 2)
    )

    for b in range(BOOTSTRAP_REPEATS):

        sampled = np.concatenate([

            rng.choice(
                group,
                size=len(group),
                replace=True
            )

            for group in groups

        ])

        for j, region in enumerate(regions):

            boot[b, j] = roc_auc_score(

                y[sampled],

                probs[region][sampled]

            )

    lo, hi = np.quantile(
        boot,
        [0.025, 0.975],
        axis=0
    )

    summaries = []

    for j, region in enumerate(regions):

        summaries.append({

            'task': result['task'],

            'region': region,

            'n_test': len(y),

            'n_negative': int(
                (y == 0).sum()
            ),

            'n_positive': int(
                (y == 1).sum()
            ),

            'evaluation_mode': EVALUATION_MODE,

            'AUC': float(scores[region]),

            'AUC_CI_low': float(lo[j]),

            'AUC_CI_high': float(hi[j]),

            **metrics(
                y,
                probs[region]
            )

        })

    # 配对Bootstrap：同一批患者同步重抽样
    delta = boot[:, 1] - boot[:, 0]

    delta_ci = np.quantile(
        delta,
        [0.025, 0.975]
    )

    comparison = {

        'task': result['task'],

        'n_test': len(y),

        'Hippocampus_AUC': float(
            scores['Hippocampus']
        ),

        'Cingulate_AUC': float(
            scores['Cingulate']
        ),

        'delta_AUC_CG_minus_Hipp': float(
            scores['Cingulate']
            - scores['Hippocampus']
        ),

        'delta_CI_low': float(
            delta_ci[0]
        ),

        'delta_CI_high': float(
            delta_ci[1]
        )

    }

    return summaries, comparison


# ============================================================
# 12. 绘图
# ============================================================

def finish_figure(fig, filename):

    fig.tight_layout(
        rect=(
            0, 0, 1, 0.92
        ) if fig.legends else None
    )

    for ext in ['png', 'pdf']:

        fig.savefig(

            OUTPUT_DIR / f'{filename}.{ext}',

            dpi=300,

            bbox_inches='tight'

        )

    if SHOW_PLOTS:

        plt.show()

    plt.close(fig)


# ------------------------------------------------------------
# 图1：三个任务的ROC曲线
# ------------------------------------------------------------

def plot_roc(results):

    fig, axes = plt.subplots(

        1,
        3,
        figsize=(16, 5)

    )

    for ax, result in zip(
        axes,
        results
    ):

        y = result['y']

        for region, color in [

            ('Hippocampus', HIPPO_COLOR),

            ('Cingulate', CG_COLOR)

        ]:

            p = result['probabilities'][region]

            fpr, tpr, _ = roc_curve(
                y,
                p
            )

            auc = roc_auc_score(
                y,
                p
            )

            ax.plot(

                fpr,
                tpr,

                color=color,

                lw=2.5,

                label=f'{region} AUC={auc:.3f}'

            )

        ax.plot(

            [0, 1],
            [0, 1],

            '--',

            color=LINE_COLOR,

            lw=1.2

        )

        ax.set(

            xlim=(0, 1),

            ylim=(0, 1.02),

            xlabel='False positive rate',

            ylabel='Sensitivity',

            title=result['task']

        )

        ax.legend(
            loc='lower right',
            fontsize=10
        )

        ax.grid(
            alpha=0.15
        )

    finish_figure(
        fig,
        '01_Overall_ROC_Comparison'
    )


# ------------------------------------------------------------
# 图2：海马与扣带回整体AUC对比
# ------------------------------------------------------------

def plot_auc_comparison(summary, comparison):

    fig, axes = plt.subplots(

        1,
        3,

        figsize=(16, 5)

    )

    for ax, task in zip(
        axes,
        [t[0] for t in TASKS]
    ):

        frame = summary[
            summary.task == task
        ]

        h = frame[
            frame.region == 'Hippocampus'
        ].iloc[0]

        c = frame[
            frame.region == 'Cingulate'
        ].iloc[0]

        comp = comparison[
            comparison.task == task
        ].iloc[0]

        # 两个脑区AUC点之间的连接
        ax.plot(

            [h.AUC, c.AUC],

            [1, 0],

            color=LINE_COLOR,

            lw=1.5,

            zorder=1

        )

        # 海马
        ax.plot(

            [h.AUC_CI_low, h.AUC_CI_high],

            [1, 1],

            color=HIPPO_COLOR,

            lw=2.5

        )

        ax.scatter(

            h.AUC,

            1,

            color=HIPPO_COLOR,

            s=90,

            label='Hippocampus',

            zorder=3

        )

        # 扣带回
        ax.plot(

            [c.AUC_CI_low, c.AUC_CI_high],

            [0, 0],

            color=CG_COLOR,

            lw=2.5

        )

        ax.scatter(

            c.AUC,

            0,

            color=CG_COLOR,

            s=90,

            label='Cingulate',

            zorder=3

        )

        # AUC差值
        delta = comp.delta_AUC_CG_minus_Hipp

        ax.text(

            0.5,

            0.12,

            f'ΔAUC (CG-H) = {delta:+.3f}',

            transform=ax.transAxes,

            ha='center',

            fontsize=11,

            weight='bold'

        )

        ax.text(

            0.5,

            0.04,

            f'95% CI [{comp.delta_CI_low:.3f}, '
            f'{comp.delta_CI_high:.3f}]',

            transform=ax.transAxes,

            ha='center',

            fontsize=9

        )

        ax.axvline(

            0.5,

            ls='--',

            color=LINE_COLOR,

            lw=1

        )

        ax.set(

            xlim=(0, 1.05),

            ylim=(-0.45, 1.45),

            yticks=[0, 1],

            yticklabels=[
                'Cingulate',
                'Hippocampus'
            ],

            xlabel='AUC',

            title=task

        )

        ax.grid(
            axis='x',
            alpha=0.15
        )

    fig.legend(

        *axes[0].get_legend_handles_labels(),

        loc='upper center',

        ncol=2,

        fontsize=11

    )

    finish_figure(
        fig,
        '02_Overall_AUC_Comparison'
    )


# ============================================================
# 13. 主程序
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # 保存实验配置
    config = {

        'excel': str(EXCEL_PATH),

        'data_root': str(DATA_ROOT),

        'hippo_extra_root': str(HIPPO_EXTRA_ROOT),

        'centers': CENTERS,

        'evaluation_mode': EVALUATION_MODE,

        'test_size': TEST_SIZE,

        'outer_splits': OUTER_SPLITS,

        'oof_splits': OOF_SPLITS,

        'intra_mode': INTRA_MODE,

        'use_covariates': USE_COVARIATES,

        'C_selector': C_SELECTOR,

        'l1_ratio': L1_RATIO,

        'C_svm': C_SVM,

        'gamma_svm': GAMMA_SVM,

        'C_meta': C_META,

        'bootstrap_repeats': BOOTSTRAP_REPEATS,

        'random_state': RANDOM_STATE,

        'sklearn_version': sklearn.__version__

    }

    (
        OUTPUT_DIR / 'config.json'
    ).write_text(

        json.dumps(
            config,
            ensure_ascii=False,
            indent=2
        ),

        encoding='utf-8'

    )

    # 读取共同患者队列
    X, cov, info, names = load_matched_cohort()

    results = []

    summaries = []

    comparisons = []

    # 三个任务
    for i, (
        task,
        positive,
        negative
    ) in enumerate(TASKS):

        print('\n' + '=' * 65)

        print('开始任务：', task)

        print('=' * 65)

        result = run_task(

            task,

            positive,

            negative,

            X,

            cov,

            info,

            names,

            RANDOM_STATE + i

        )

        a, b = auc_bootstrap(

            result,

            RANDOM_STATE + 10000 + i

        )

        results.append(result)

        summaries.extend(a)

        comparisons.append(b)

    # 汇总结果
    summary = pd.DataFrame(summaries)

    region_table = pd.DataFrame(comparisons)

    save_csv(

        summary,

        OUTPUT_DIR / 'overall_model_performance.csv'

    )

    save_csv(

        region_table,

        OUTPUT_DIR / 'hippocampus_vs_cingulate.csv'

    )

    # 控制台输出
    print('\n\n')

    print('=' * 70)

    print('海马与扣带回整体模型性能')

    print('=' * 70)

    print(

        summary[

            [

                'task',

                'region',

                'n_test',

                'AUC',

                'AUC_CI_low',

                'AUC_CI_high',

                'ACC',

                'SEN',

                'SPE',

                'TN',

                'FP',

                'FN',

                'TP'

            ]

        ].to_string(index=False)

    )

    print('\n')

    print('=' * 70)

    print('海马 vs 扣带回：配对AUC比较')

    print('=' * 70)

    print(
        region_table.to_string(index=False)
    )

    print('\n结果解释：')

    print(
        'delta_AUC_CG_minus_Hipp > 0：扣带回AUC较高。'
    )

    print(
        'delta_AUC_CG_minus_Hipp < 0：海马AUC较高。'
    )

    print(
        '配对Bootstrap置信区间跨0时，'
        '不能仅凭AUC点估计认定存在稳定优势。'
    )

    print('\n开始绘制结果图...')

    # 图1：ROC
    plot_roc(results)

    # 图2：整体AUC比较
    plot_auc_comparison(
        summary,
        region_table
    )

    print('\n全部实验完成！')

    print('结果保存目录：')

    print(OUTPUT_DIR)


if __name__ == '__main__':

    main()
