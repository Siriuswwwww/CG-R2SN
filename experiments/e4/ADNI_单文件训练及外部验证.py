# -*- coding: utf-8 -*-
"""单文件：原开发数据训练 + ADNI外部验证。
不需要预先存在stacking_bundle，也不需要同目录放原训练脚本。
运行后会先训练并保存本次模型，再立即验证ADNI。
依赖：numpy pandas scipy scikit-learn>=1.2 joblib matplotlib openpyxl packaging
建议使用原训练环境。训练过程可能较长，不自动下载任何数据。
"""
from pathlib import Path
from datetime import datetime
import json
import traceback
import matplotlib
matplotlib.use('Agg')

# =================== 你需要检查的配置 ===================
# 原开发数据：保持原训练代码的数据来源，ADNI绝不进入模型开发。
DEVELOPMENT_EXCEL = Path(r'example/data\data_nii\特征汇总.xlsx')
DEVELOPMENT_ROOT = Path(r'example/data\data_clean\R2SN')
DEVELOPMENT_CENTERS = ['T2', 'T3', 'T4']
# ADNI：使用此前提取的三类扣带回CSV。
ADNI_CLINICAL = Path(r'example/data\data_nii\ADNIMERGE_06May2025.csv')
ADNI_FEATURE_ROOT = Path(r'example/data\data_clean\ADNI\CG')
RESULTS_PARENT = Path(r'example/project\result\ADNI_单文件训练与外部验证')
# 每次运行使用新目录，保留既往结果。
RUN_DIRECTORY = RESULTS_PARENT / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
EXTERNAL_POLICY = 'baseline_only'  # 或 earliest_available；请在看结果之前确定
EXTERNAL_VISCODE_ALIASES = {}      # 不自动把Y1转换为m12
EXTERNAL_BOOTSTRAPS = 2000
# 如确认原开发队列完全不包含ADNI患者，再改成True。
CONFIRMED_DEVELOPMENT_HAS_NO_ADNI = False
# 如开发队列含ADNI原始患者编号，请提供覆盖全开发队列的PTID映射CSV。
DEVELOPMENT_ORIGINAL_PTID_CSV = None


def train_development(output_directory):
    """下面内置完整原训练实现，不读取外部训练脚本。"""
    # -*- coding: utf-8 -*-
    """扣带回三特征组Stacking：Elastic Net筛选，完整独立脚本。
    运行：python stacking_full_feature_shap_retrain.py
    依赖：pip install "scikit-learn>=1.2" numpy pandas matplotlib openpyxl packaging scipy statsmodels

    全部NC/MCI/AD先统一80/20患者级分层划分一次；三个任务只筛选对应类别，不再重新划分。
    内部网络输入CSV为无表头14×14矩阵，只提取严格上三角91条边（不含对角线和下三角）。
    阶段0：仅在完整训练集搜索Elastic Net参数并固定特征及预处理规则。
    阶段1：固定特征，每模态仅一轮五折SVM调参，保存每组参数的全部验证概率；最佳组五折概率拼接后训练LR。
    阶段2：直接用已选最佳参数在完整训练集各拟合一次SVM，保存3个最终Pipeline；不再次搜索。
    阶段3：测试集通过已保存Pipeline和LR预测；SHAP解释相同预测链，逐项覆盖全部最终入选特征。
    方法学限制：完整训练集先筛选，同一轮五折又用于调参及生成LR输入，因此非严格嵌套OOF；CV分数可能乐观。
    独立测试集不参与任何拟合、筛选或参数选择。
    阈值固定0.5。追加全部入选特征的逐项置换近似SHAP；协变量不参与影像排名，仍保留其解释量。
    首次运行请确认下面路径和固定的脑区行顺序与实际数据一致。
    """
    import json
    import joblib
    import warnings
    from pathlib import Path

    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import sklearn
    from scipy.stats import spearmanr, rankdata
    from matplotlib.ticker import MaxNLocator
    from matplotlib.colors import LinearSegmentedColormap
    from packaging.version import Version
    from sklearn.base import BaseEstimator, ClassifierMixin
    from sklearn.pipeline import Pipeline
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.feature_selection import SelectFromModel
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, ParameterGrid
    from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix, accuracy_score

    # ==================== 1. 全局配置 ====================
    USE_SEARCH = True  # 筛选、SVM和LR均进行参数搜索。
    RANDOM_STATE = 42
    TEST_SIZE = 0.20
    OOF_SPLITS = 5
    USE_COVARIATES = True
    DECISION_THRESHOLD = 0.5

    # 相较上一版L1(C=0.1)，这里改为混合惩罚并减弱整体惩罚。
    # C越大正则化越弱；l1_ratio越小L1惩罚占比越小。
    C_SELECTOR = 0.5
    L1_RATIO = 0.5
    SELECT_THRESHOLD = 1e-8
    SELECTOR_MAX_ITER = 20000
    C_SVM = 1.0
    GAMMA_SVM = 'scale'
    C_META = 1.0

    # 第一阶段：Elastic Net自身五折AUC选参数，然后在完整训练集固定特征。
    SEARCH_SPLITS = 5
    SEARCH_N_JOBS = 2
    SELECTOR_SEARCH_GRID = {
        'elasticnet__C': [0.05, 0.1, 0.5, 1.0],
        'elasticnet__l1_ratio': [0.3, 0.5, 0.8],
    }
    # 特征固定以后，SVM单独五折搜索；这里不再放筛选参数。
    SEARCH_GRID = {
        'C': [0.1, 1.0, 10.0],
        'gamma': ['scale', 0.001, 0.01],
    }
    META_SEARCH_GRID = {'lr__C': [0.01, 0.1, 0.5, 1.0]}

    target_classes = ['NC', 'MCI', 'AD']
    label_map = {'NC': 0, 'MCI': 1, 'AD': 2}
    inv_label_map = {0: 'NC', 1: 'MCI', 2: 'AD'}
    label_name = '临床诊断'
    excel_path = r'example/data\data_nii\特征汇总.xlsx'
    centers = ['T2', 'T3', 'T4']
    DATA_ROOT = Path(r'example/data\data_clean\R2SN')
    OUTPUT_DIR = Path(r'example/project\result\10.23\result_1')

    # 新版完整重训结果写入单独目录。
    OUTPUT_DIR = OUTPUT_DIR.parent / (OUTPUT_DIR.name + '_full_SHAP_20261023')

    MODALITY_NAMES = ['扣带回影像组学', '扣带回内部网络', '扣带回外部网络']
    MODALITY_KEYS = ['rad', 'intra', 'inter']
    TASKS = [('AD vs NC', 2, 0), ('MCI vs NC', 1, 0), ('AD vs MCI', 2, 1)]
    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

    # 本次绘图修改：混淆矩阵人数色条、贡献条形图统一蓝绿色。
    CONTRIBUTION_BAR_COLOR = '#2A788E'
    PAPER_PALETTE = ['#440154', '#414487', '#2A788E', '#22A884', '#7AD151', '#FDE725']
    COMPARISON_ENABLED = True
    COMPARISON_ONLY = False  # True：从已有train_oof_probabilities.csv和test_predictions.csv补算比较；不重训SVM或SHAP。
    COMPARISON_BOOTSTRAPS = 5000  # 受试者分层配对Bootstrap；条件于已训练模型，不包含重训不确定性。
    COMPARISON_MODEL_KEYS = ['clinical', 'rad', 'intra', 'inter', 'imaging', 'combined']
    COMPARISON_LABELS = {
        'clinical': 'Age + sex', 'rad': 'Radiomics SVM',
        'intra': 'Intra-CG SVM', 'inter': 'Inter-CG SVM',
        'imaging': 'Three-source stacking', 'combined': 'Stacking + age/sex',
        'rad_intra': 'Radiomics + intra-CG', 'rad_inter': 'Radiomics + inter-CG',
        'intra_inter': 'Intra-CG + inter-CG'}
    COMPARISON_COLORS = dict(zip(COMPARISON_MODEL_KEYS, PAPER_PALETTE))
    # 预先固定比较，不根据测试集最佳单模态临时选择参照。
    COMPARISON_PAIRS = [('imaging', 'rad'), ('imaging', 'intra'), ('imaging', 'inter'),
                        ('combined', 'imaging'), ('combined', 'clinical')]

    REDRAW_ONLY = False  # True：只读取已保存结果重绘测试评价图及B/D图，不重新训练。

    # ==================== 新增：MMSE相关分析设置 ====================
    # MMSE不进入分类模型；只在三个任务当前运行的SHAP计算完成后关联。
    MMSE_ENABLED = True
    MMSE_CLINICAL_FILE = Path(excel_path)
    MMSE_ID_COLUMN = 'subject_id'
    MMSE_COLUMN = 'MMSE'
    MMSE_TOP_N = 1                 # 每任务排名第1；改3则每任务前三
    MMSE_N_PERMUTATIONS = 9999
    MMSE_N_BOOTSTRAP = 1000
    MMSE_RANDOM_STATE = 2026
    MMSE_SHOW_FIGURES = False      # 默认保存新图；True会逐图弹窗，需要关闭后继续
    MMSE_SAVE_FIGURES = True
    MMSE_GROUP_COLORS = {'NC': '#440154', 'MCI': '#2A788E', 'AD': '#FDE725'}
    MMSE_LINE_COLOR = '#414487'
    MMSE_BAND_COLOR = '#7AD151'
    MMSE_EDGE_COLOR = '#22A884'

    # 新增完整模型评分关联，不更改原Top1相关分析或模型训练。
    SCORE_MMSE_ENABLED = True
    SCORE_MMSE_ONLY = False  # True：仅用已有测试结果新增整体评分相关，不重新训练。

    if Version(sklearn.__version__) < Version('1.2'):
        raise RuntimeError('请先安装scikit-learn >= 1.2。')


    def save_csv(df, path):
        df.to_csv(path, index=False, encoding='utf-8-sig')


    def clean_numeric(X):
        X = np.asarray(X, dtype=float).copy()
        X[~np.isfinite(X)] = np.nan
        return X


    def encode_sex(v):
        if pd.isna(v):
            return np.nan
        s = str(v).strip().lower()
        if'男' in s or s in ['male', 'm', '1', '1.0']:
            return 1.0
        if '女' in s or s in ['female', 'f', '0', '0.0']:
            return 0.0
        return np.nan


    # ==================== 2. 数据加载 ====================
    def extract_intra_upper_triangle(matrix):
        """无表头14×14矩阵 -> 行优先严格上三角91条边；不修改原文件。"""
        matrix = np.asarray(matrix, dtype=float)
        if matrix.shape != (14, 14):
            raise ValueError(f'内部网络原始矩阵必须14×14，当前{matrix.shape}。')
        row, col = np.triu_indices(14, k=1)
        return matrix[row, col].copy()


    def load_data():
        """保留数据路径；内部网络仅展开严格上三角，其他模态读取规则不变。"""
        df = pd.read_excel(excel_path)
        required = ['subject_id', label_name, '年龄', '性别']
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f'主Excel缺少列：{missing}')
        df = df[df[label_name].isin(target_classes)].copy()
        if df['subject_id'].isna().any():
            raise ValueError('subject_id存在缺失。')
        df['subject_id'] = df['subject_id'].astype(str).str.strip()
        if df['subject_id'].eq('').any():
            raise ValueError('subject_id存在空值。')
        duplicates = df.loc[df['subject_id'].duplicated(False), 'subject_id'].unique()
        if len(duplicates):
            raise ValueError(
                f'重复subject_id：{duplicates[:20].tolist()}。当前文件按ID命名，'
                '会重复加载同一文件。请核实重复记录；多访视需独立记录ID及患者分组。'
            )
        arrays = [[], [], []]
        cov, y, rows, skipped = [], [], [], []
        names = None
        reference_columns = [None, None, None]
        reference_rows = None
        expected = [(14, 47), (14, 14), (14, 232)]
        for _, r in df.iterrows():
            sid = r['subject_id']
            matches = []
            for c in centers:
                base = DATA_ROOT / c / f'{c}_CG'
                paths = [base / sub / f'{sid}.csv'
                         for sub in ['radiomics', 'CG_R2SN', 'other_R2SN']]
                if all(p.exists() for p in paths):
                    matches.append((c, paths))
            if not matches:
                skipped.append(sid)
                continue
            if len(matches) > 1:
                raise ValueError(f'{sid}在多个中心均有完整文件，请核实ID是否唯一。')
            c, paths = matches[0]
            tables = [pd.read_csv(paths[0]), pd.read_csv(paths[1], header=None),
                      pd.read_csv(paths[2], index_col=0)]
            for m, table in enumerate(tables):
                if table.shape != expected[m]:
                    raise ValueError(
                        f'[形状异常]{MODALITY_NAMES[m]} {sid} {paths[m]}：'
                        f'当前{table.shape}，期望{expected[m]}'
                    )
                cols = tuple(table.columns.astype(str))
                if reference_columns[m] is None:
                    reference_columns[m] = cols
                elif reference_columns[m] != cols:
                    raise ValueError(f'列名或顺序不一致：{paths[m]}')
                try:
                    values = table.to_numpy(dtype=float)
                    arrays[m].append(extract_intra_upper_triangle(values) if m == 1 else values.flatten())
                except (ValueError, TypeError) as exc:
                    raise ValueError(f'存在非数值特征：{paths[m]}') from exc
            current_rows = tuple(tables[2].index.astype(str))
            if reference_rows is None:
                reference_rows = current_rows
            elif current_rows != reference_rows:
                raise ValueError(f'外部网络行顺序不一致：{paths[2]}')
            age = pd.to_numeric(r['年龄'], errors='coerce')
            sex = encode_sex(r['性别'])
            cov.append([age, sex])
            y.append(label_map[r[label_name]])
            rows.append(dict(subject_id=sid, center=c, diagnosis=r[label_name], age=age, sex=sex))
            if names is None:
                # 与前版相同：行序R1_L,R1_R,...,R7_L,R7_R。
                # 无行标签的文件不能自动验证解剖行序，请自行确认。
                rad_names, intra_names, inter_names = [], [], []
                for i in range(14):
                    hemi = 'L' if i % 2 == 0 else 'R'
                    sub = i // 2 + 1
                    rad_names.extend(f'Rad_R{sub}_{hemi}_{col}' for col in tables[0].columns)
                    for j in range(i+1, 14):  # 与np.triu_indices(14, k=1)顺序完全一致
                        th = 'L' if j % 2 == 0 else 'R'
                        intra_names.append(f'Intra_R{sub}{hemi}-R{j // 2 + 1}{th}')
                    inter_names.extend(f'Inter_R{sub}{hemi}_{col}' for col in tables[2].columns)
                names = [np.asarray(v, dtype=str) for v in [rad_names, intra_names, inter_names]]
        if not rows:
            raise ValueError('没有找到三个模态完整的患者。')
        print(f'成功加载{len(rows)}人；文件不完整跳过{len(skipped)}人。')
        if skipped:
            print('前20个跳过ID：', skipped[:20])
        return (*[clean_numeric(v) for v in arrays], clean_numeric(cov),
                np.asarray(y, dtype=int), pd.DataFrame(rows), *names)


    # ==================== 3. 基模型Pipeline ====================
    class SVMOrPrior(ClassifierMixin, BaseEstimator):
        """零特征时明确退回该折训练阳性比例，不人为强塞特征。"""
        def __init__(self, C=1.0, gamma='scale', random_state=42):
            self.C = C
            self.gamma = gamma
            self.random_state = random_state

        def fit(self, X, y):
            X, y = np.asarray(X), np.asarray(y, dtype=int)
            if set(np.unique(y)) != {0, 1}:
                raise ValueError('SVM训练部分必须包含两个类别。')
            self.classes_ = np.array([0, 1])
            self.n_features_in_ = X.shape[1]
            self.prior_ = float(y.mean())
            self.model_ = None
            if X.shape[1]:
                self.model_ = SVC(C=self.C, gamma=self.gamma, kernel='rbf',
                                  probability=True, class_weight='balanced',
                                  random_state=self.random_state, cache_size=256).fit(X, y)
            return self

        def predict_proba(self, X):
            if X.shape[1] != self.n_features_in_:
                raise ValueError('筛选后的特征数不一致。')
            if self.model_ is None:
                return np.tile([1-self.prior_, self.prior_], (len(X), 1))
            return self.model_.predict_proba(X)

        def predict(self, X):
            return (self.predict_proba(X)[:, 1] >= .5).astype(int)


    def make_selector(seed):
        kw = dict(C=C_SELECTOR, l1_ratio=L1_RATIO, solver='saga',
                  class_weight='balanced', max_iter=SELECTOR_MAX_ITER,
                  tol=1e-4, random_state=seed)
        if Version(sklearn.__version__) < Version('1.8'):
            kw['penalty'] = 'elasticnet'
        return LogisticRegression(**kw)


    def make_base_pipeline(seed):
        return Pipeline([
            ('imputer', SimpleImputer(strategy='median', keep_empty_features=True)),
            ('scaler', StandardScaler()),
            ('select', SelectFromModel(make_selector(seed), threshold=SELECT_THRESHOLD)),
            ('svm', SVMOrPrior(C=C_SVM, gamma=GAMMA_SVM, random_state=seed)),
        ])


    def make_meta_pipeline(seed):
        transforms = [('probabilities', 'passthrough', [0, 1, 2])]
        if USE_COVARIATES:
            transforms.append(('covariates', Pipeline([
                ('imputer', SimpleImputer(strategy='median', keep_empty_features=True)),
                ('scaler', StandardScaler()),
            ]), [3, 4]))
        kw = dict(C=C_META, solver='lbfgs', class_weight='balanced', max_iter=3000,
                  random_state=seed)
        if Version(sklearn.__version__) >= Version('1.8'):
            kw['l1_ratio'] = 0.0
        else:
            kw['penalty'] = 'l2'
        return Pipeline([('preprocess', ColumnTransformer(transforms, remainder='drop')),
                         ('lr', LogisticRegression(**kw))])


    def positive_probability(model, X):
        col = np.flatnonzero(np.asarray(model.classes_) == 1)
        if len(col) != 1:
            raise RuntimeError('模型缺少阳性类别1。')
        return model.predict_proba(X)[:, col[0]]


    def combine_meta(prob, cov):
        return np.column_stack([prob, cov]) if USE_COVARIATES else prob.copy()


    def save_search_results(search, path):
        table = pd.DataFrame(search.cv_results_)
        table['is_selected'] = np.arange(len(table)) == search.best_index_
        save_csv(table.sort_values('rank_test_score'), path)


    def search_feature_selector(X_fit, y_fit, seed, task, key, folder):
        """只在完整训练集搜索筛选参数；与后续SVM搜索分开。"""
        if np.bincount(y_fit, minlength=2).min() < SEARCH_SPLITS:
            raise ValueError('筛选搜索的训练集中每类至少需要5人。')
        estimator = Pipeline([
            ('imputer', SimpleImputer(strategy='median', keep_empty_features=True)),
            ('scaler', StandardScaler()),
            ('elasticnet', make_selector(seed)),
        ])
        search = GridSearchCV(
            estimator, SELECTOR_SEARCH_GRID, scoring='roc_auc',
            cv=StratifiedKFold(SEARCH_SPLITS, shuffle=True, random_state=seed),
            refit=True, n_jobs=SEARCH_N_JOBS, pre_dispatch=SEARCH_N_JOBS,
            error_score='raise', return_train_score=False)
        print(f'  [筛选搜索] {key}：仅使用完整训练集{len(y_fit)}人。', flush=True)
        search.fit(X_fit, y_fit)
        best = search.best_estimator_
        # prefit=True：直接复用最佳Elastic Net，不再次训练，不重复选择参数。
        select = SelectFromModel(best.named_steps['elasticnet'], prefit=True,
                                 threshold=SELECT_THRESHOLD)
        select.fit(best[:-1].transform(X_fit), y_fit)
        preprocessing = Pipeline(best.steps[:-1] + [('select', select)])
        support = select.get_support()
        row = dict(task=task, modality=key, fit_samples=len(y_fit),
                   C_selector=search.best_params_['elasticnet__C'],
                   l1_ratio=search.best_params_['elasticnet__l1_ratio'],
                   selected_features=int(support.sum()), original_features=len(support),
                   mean_search_auc=float(search.best_score_),
                   selection_scope='full_training_before_SVM_CV')
        save_search_results(search, folder / f'{key}_selector_search.csv')
        print('  [筛选最佳参数及固定特征数]', row, flush=True)
        n_iter = int(np.max(select.estimator_.n_iter_))
        if n_iter >= SELECTOR_MAX_ITER:
            warnings.warn(f'{key} Elastic Net达到迭代上限，请检查收敛。')
        return preprocessing, row


    def search_svm_with_fold_probabilities(X_fit, y_fit, preprocessing, folds,
                                           subject_ids, seed, task, key, folder):
        """仅一轮五折搜索；各参数候选的全部验证概率均保存，不再次运行OOF。"""
        if not USE_SEARCH or len(folds) != 5:
            raise ValueError('本流程要求开启搜索，使用相同的五个验证折。')
        selected = preprocessing.transform(X_fit)  # 不重新fit预处理或筛选器。
        candidates = list(ParameterGrid(SEARCH_GRID))
        if not candidates:
            raise ValueError('SVM参数网格不能为空。')
        n = len(y_fit)
        all_probabilities = np.full((n, len(candidates)), np.nan)
        fold_ids = np.zeros(n, dtype=int)
        coverage = np.zeros(n, dtype=int)
        for fold, (train_idx, valid_idx) in enumerate(folds, 1):
            if set(train_idx) & set(valid_idx):
                raise ValueError('SVM训练折与验证折重叠。')
            fold_ids[valid_idx] = fold
            coverage[valid_idx] += 1
        if not np.all(coverage == 1):
            raise ValueError('五折验证必须覆盖每位训练患者且恰好一次。')
        summaries, scores = [], []
        print(f'[SVM五折搜索] {key}：{len(candidates)}组参数，固定{selected.shape[1]}个特征；同步保存验证概率。', flush=True)
        for ci, params in enumerate(candidates):
            fold_aucs = []
            for fold, (train_idx, valid_idx) in enumerate(folds, 1):
                svm = SVMOrPrior(random_state=seed+fold, **params)
                svm.fit(selected[train_idx], y_fit[train_idx])
                probabilities = positive_probability(svm, selected[valid_idx])
                all_probabilities[valid_idx, ci] = probabilities
                score = float(roc_auc_score(y_fit[valid_idx], probabilities))
                fold_aucs.append(score)
                scores.append(dict(task=task, modality=key, candidate=ci+1, fold=fold,
                                   C=params['C'], gamma=params['gamma'],
                                   fit_samples=len(train_idx), validation_samples=len(valid_idx),
                                   validation_AUC=score))
            summaries.append(dict(task=task, modality=key, candidate=ci+1,
                                  C=params['C'], gamma=params['gamma'],
                                  mean_test_score=float(np.mean(fold_aucs)),
                                  std_test_score=float(np.std(fold_aucs))))
            print(f'  参数组{ci+1}/{len(candidates)}：{params}，五折平均AUC={np.mean(fold_aucs):.4f}', flush=True)
        if not np.isfinite(all_probabilities).all():
            raise RuntimeError('参数搜索的验证概率存在缺失或非有限值。')
        summary = pd.DataFrame(summaries)
        best_index = int(np.argmax(summary.mean_test_score.to_numpy()))
        summary['rank_test_score'] = summary.mean_test_score.rank(method='min', ascending=False).astype(int)
        summary['is_selected'] = np.arange(len(summary)) == best_index
        save_csv(summary.sort_values(['rank_test_score', 'candidate']), folder / f'{key}_SVM_search.csv')
        save_csv(pd.DataFrame(scores), folder / f'{key}_SVM_fold_scores.csv')
        probability_table = pd.DataFrame(dict(subject_id=np.asarray(subject_ids, dtype=str),
                                              y_true=y_fit, oof_fold=fold_ids))
        for ci in range(len(candidates)):
            probability_table[f'candidate_{ci+1:03d}_probability'] = all_probabilities[:, ci]
        probability_table['best_candidate'] = best_index+1
        probability_table['best_validation_probability'] = all_probabilities[:, best_index]
        save_csv(probability_table, folder / f'{key}_all_candidate_validation_probabilities.csv')
        selector_params = preprocessing.named_steps['select'].estimator_.get_params()
        best_params = candidates[best_index]
        row = dict(task=task, stage='single_five_fold_search', modality=key,
                   candidate=best_index+1, fit_samples=n, search_splits=5,
                   C_selector=selector_params['C'], l1_ratio=selector_params['l1_ratio'],
                   C_svm=best_params['C'], gamma_svm=best_params['gamma'],
                   mean_search_auc=float(summary.iloc[best_index].mean_test_score),
                   selection_scope='full_training_before_SVM_CV',
                   probability_source='all_five_validation_folds_of_selected_candidate')
        print('[SVM最佳参数，保留该参数组全部五折验证概率]', row, flush=True)
        return all_probabilities[:, best_index].copy(), row


    def search_meta(Ztrain, yt, seed, task, folder):
        search = GridSearchCV(
            make_meta_pipeline(seed), META_SEARCH_GRID, scoring='roc_auc',
            cv=StratifiedKFold(SEARCH_SPLITS, shuffle=True, random_state=seed+5000),
            refit=True, n_jobs=SEARCH_N_JOBS, pre_dispatch=SEARCH_N_JOBS,
            error_score='raise', return_train_score=False)
        search.fit(Ztrain, yt)
        save_search_results(search, folder / 'meta_LR_search.csv')
        row = dict(task=task, C_meta=search.best_params_['lr__C'],
                   mean_search_auc=float(search.best_score_), fit_samples=len(yt))
        save_csv(pd.DataFrame([row]), folder / 'meta_LR_best_parameters.csv')
        print('[LR最佳参数]', row, flush=True)
        return search.best_estimator_


    def save_portable_pipeline(pipe, y_fit, path):
        """保存标准sklearn Pipeline，去除自定义SVM包装器的反序列化依赖。"""
        from sklearn.dummy import DummyClassifier
        wrapper = pipe.named_steps['svm']
        fitted_svm = wrapper.model_
        if fitted_svm is None:
            fitted_svm = DummyClassifier(strategy='prior').fit(
                np.empty((len(y_fit), 0)), y_fit)
        # 前三步保留已经拟合的缺失值处理、标准化和特征选择对象。
        portable = Pipeline(pipe.steps[:-1] + [('svm', fitted_svm)])
        joblib.dump(portable, path)
        return portable


    # ==================== 4. 一个二分类任务 ====================
    def calculate_metrics(y, prob):
        pred = (prob >= DECISION_THRESHOLD).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        return dict(ACC=float(accuracy_score(y, pred)), SEN=float(tp/(tp+fn)),
                    SPE=float(tn/(tn+fp)), AUC=float(roc_auc_score(y, prob)),
                    TN=int(tn), FP=int(fp), FN=int(fn), TP=int(tp))


    def make_global_patient_split(y_all, metadata, seed=RANDOM_STATE):
        """对全部成功加载的NC/MCI/AD患者只划分一次；标签用于分层，不受随机种子改变。"""
        if len(metadata) != len(y_all) or metadata.subject_id.duplicated().any():
            raise ValueError('统一划分要求每名患者一行且与标签一一对应。')
        train_idx, test_idx = train_test_split(np.arange(len(y_all)), test_size=TEST_SIZE,
                                              stratify=y_all, random_state=seed)
        return train_idx, test_idx


    def validate_global_patient_split(train_idx, test_idx, n_patients):
        train_idx, test_idx = np.asarray(train_idx), np.asarray(test_idx)
        if not np.issubdtype(train_idx.dtype, np.integer) or not np.issubdtype(test_idx.dtype, np.integer):
            raise ValueError('统一训练/测试索引必须是整数。')
        combined = np.r_[train_idx, test_idx]
        if len(combined) != n_patients or not np.array_equal(np.sort(combined), np.arange(n_patients)):
            raise ValueError('统一训练/测试索引必须无重复、无重叠且覆盖全部患者。')


    def run_task(task, pos, neg, X_all, cov_all, y_all, metadata, names, seed,
                 global_train_idx, global_test_idx):
        folder = OUTPUT_DIR / task.replace(' ', '_')
        folder.mkdir(parents=True, exist_ok=True)
        idx = np.flatnonzero(np.isin(y_all, [pos, neg]))
        X = [a[idx] for a in X_all]
        cov = cov_all[idx]
        y = (y_all[idx] == pos).astype(int)
        info = metadata.iloc[idx].reset_index(drop=True).copy()
        # idx是当前二分类任务在全体患者中的位置。只继承统一划分，不重新随机分配。
        validate_global_patient_split(global_train_idx, global_test_idx, len(y_all))
        tr = np.flatnonzero(np.isin(idx, global_train_idx))
        te = np.flatnonzero(np.isin(idx, global_test_idx))
        if len(tr) == 0 or len(te) == 0:
            raise ValueError(f'{task}统一划分后训练集或测试集为空。')
        if set(info.iloc[tr].subject_id) & set(info.iloc[te].subject_id):
            raise RuntimeError('患者在训练和测试集中重叠。')
        yt = y[tr]
        if np.bincount(yt, minlength=2).min() < OOF_SPLITS or len(np.unique(y[te])) != 2:
            raise ValueError('类别样本数不足，请检查样本数量。')
        folds = list(StratifiedKFold(OOF_SPLITS, shuffle=True, random_state=seed)
                     .split(np.zeros((len(tr), 1)), yt))
        assignment = np.zeros(len(tr), dtype=int)
        coverage = np.zeros(len(tr), dtype=int)
        for f, (a, b) in enumerate(folds, 1):
            assert not set(a) & set(b)
            assignment[b] = f
            coverage[b] += 1
        if not np.all(coverage == 1):
            raise RuntimeError('OOF必须每人恰好预测一次。')
        split = info.copy()
        split['binary_label'] = y
        split['subset'] = 'test'
        split['oof_fold'] = 0
        split.loc[tr, 'subset'] = 'train'
        split.loc[tr, 'oof_fold'] = assignment
        save_csv(split, folder / 'patient_split.csv')
        print(f'\n{task}：训练{len(tr)}人，测试{len(te)}人。', flush=True)
        oof = np.full((len(tr), 3), np.nan)
        models = {}  # 这里只存3个最终Pipeline；OOF模型只用于生成训练概率。
        print('[阶段0] 三个模态先在完整训练集搜索筛选参数，并固定特征。', flush=True)
        print('说明：后续交叉预测不是全流程严格OOF，内部CV分数仅用于调参；最终评价使用独立测试集。')
        preprocessors, selector_rows = {}, []
        for m, key in enumerate(MODALITY_KEYS):
            prep, selection_row = search_feature_selector(
                X[m][tr], yt, seed+2000+m, task, key, folder)
            preprocessors[key] = prep
            selector_rows.append(selection_row)
        save_csv(pd.DataFrame(selector_rows), folder / 'selector_best_parameters.csv')
        (folder / 'validation_scope.json').write_text(json.dumps(dict(
            patient_split='inherited_from_one_global_train_test_split',
            feature_selection='full_training_before_SVM_CV',
            cross_fitted_probabilities='not_strict_full_pipeline_OOF',
            internal_cv_scores='for_parameter_selection_only',
            SVM_search='one_five_fold_search_reusing_validation_probabilities',
            independent_evaluation='held_out_test_set'), ensure_ascii=False, indent=2), encoding='utf-8')
        print('[阶段1] 每模态仅一轮SVM五折调参，同时保存全部验证概率；随后训练LR。', flush=True)
        counts, details, stability, parameter_rows = [], [], [], []
        best_svm_parameters = {}
        for m, key in enumerate(MODALITY_KEYS):
            Xtrain = X[m][tr]
            freq = np.zeros(Xtrain.shape[1], dtype=int)
            oof[:, m], param = search_svm_with_fold_probabilities(
                Xtrain, yt, preprocessors[key], folds, info.iloc[tr].subject_id.to_numpy(),
                seed+m*100, task, key, folder)
            best_svm_parameters[key] = param
            parameter_rows.append(param)
            # 只记录各折共用的固定特征；这里不再训练SVM。
            selector = preprocessors[key].named_steps['select']
            support = selector.get_support()
            coef = selector.estimator_.coef_[0]
            n_iter = int(np.max(selector.estimator_.n_iter_))
            count = int(support.sum())
            for f, (a, b) in enumerate(folds, 1):
                freq += support.astype(int)
                counts.append(dict(task=task, modality=MODALITY_NAMES[m], fold=f,
                                   fit_samples=len(a), validation_samples=len(b),
                                   original_features=Xtrain.shape[1], selected_features=count,
                                   selected_fraction=count/Xtrain.shape[1],
                                   selector_iterations=n_iter, selector_converged=n_iter < SELECTOR_MAX_ITER,
                                   prior_only=count == 0))
                for j in np.flatnonzero(support):
                    details.append(dict(task=task, modality=MODALITY_NAMES[m], fold=f,
                                        feature=names[m][j], EN_coefficient=float(coef[j])))
            for j, name in enumerate(names[m]):
                stability.append(dict(task=task, modality=MODALITY_NAMES[m], feature=name,
                                      selected_folds=int(freq[j]), selection_fraction=freq[j]/OOF_SPLITS,
                                      selection_scope='fixed_once_on_full_training',
                                      is_stability_selection=False))
        if not np.isfinite(oof).all():
            raise RuntimeError('OOF概率存在未填充项。')
        Ztrain = combine_meta(oof, cov[tr])
        meta = search_meta(Ztrain, yt, seed, task, folder)

        print('[阶段1完成] LR已用三列OOF概率+年龄、性别训练。', flush=True)
        model_folder = folder / 'models'
        model_folder.mkdir(parents=True, exist_ok=True)
        joblib.dump(meta, model_folder / 'meta_LR.joblib')

        print('[阶段2] 不再搜索：使用已选参数，在完整训练集各拟合一次最终SVM。', flush=True)
        final_rows, final_features = [], []
        for m, key in enumerate(MODALITY_KEYS):
            params = dict(best_svm_parameters[key], stage='final_fit_no_new_search')
            final_svm = SVMOrPrior(C=params['C_svm'], gamma=params['gamma_svm'],
                                   random_state=seed+1000+m)
            final_svm.fit(preprocessors[key].transform(X[m][tr]), yt)
            final = Pipeline(preprocessors[key].steps + [('svm', final_svm)])
            parameter_rows.append(params)
            support = final.named_steps['select'].get_support()
            coef = final.named_steps['select'].estimator_.coef_[0]
            n_iter = int(np.max(final.named_steps['select'].estimator_.n_iter_))
            final_rows.append(dict(**params, selected_features=int(support.sum()),
                                   original_features=len(support), selector_iterations=n_iter,
                                   selector_converged=n_iter < SELECTOR_MAX_ITER,
                                   prior_only=final.named_steps['svm'].model_ is None))
            if n_iter >= SELECTOR_MAX_ITER:
                warnings.warn(f'{key}最终Elastic Net达到迭代上限，请检查收敛。')
            for j in np.flatnonzero(support):
                final_features.append(dict(task=task, modality=key, feature_index=int(j),
                                           feature=str(names[m][j]), EN_coefficient=float(coef[j])))
            models[key] = save_portable_pipeline(final, yt, model_folder / f'{key}_final_pipeline.joblib')
            print(f'  {key}最终Pipeline：入选{support.sum()}/{len(support)}个特征。', flush=True)
        save_csv(pd.DataFrame(final_rows), folder / 'final_base_parameters.csv')
        save_csv(pd.DataFrame(final_features, columns=[
            'task', 'modality', 'feature_index', 'feature', 'EN_coefficient']),
            folder / 'final_selected_features.csv')
        # 完整推理包包含特征列顺序和协变量顺序，供后续新患者预测。
        joblib.dump(dict(base_pipelines=models, meta_pipeline=meta,
                         modality_keys=MODALITY_KEYS,
                         feature_names={key: list(map(str, names[m]))
                                        for m, key in enumerate(MODALITY_KEYS)},
                         covariate_names=['age', 'sex'] if USE_COVARIATES else [],
                         use_covariates=USE_COVARIATES,
                         decision_threshold=DECISION_THRESHOLD,
                         positive_label=pos, negative_label=neg,
                         sklearn_version=sklearn.__version__), model_folder / 'stacking_bundle.joblib')

        print('[阶段3] 独立测试集仅通过3个最终Pipeline和已训练LR预测。', flush=True)
        test_base = np.column_stack([
            positive_probability(models[key], X[m][te])
            for m, key in enumerate(MODALITY_KEYS)])
        base_table = info.iloc[te].reset_index(drop=True).copy()
        for m, key in enumerate(MODALITY_KEYS):
            base_table[f'{key}_final_probability'] = test_base[:, m]
        Ztest = combine_meta(test_base, cov[te])
        prob = positive_probability(meta, Ztest)
        metrics = calculate_metrics(y[te], prob)
        if COMPARISON_ENABLED:
            run_comparison_extension(task, oof, yt, cov[tr], test_base, y[te], cov[te],
                                     prob, info.iloc[te].reset_index(drop=True), folder, seed)
        print('测试指标：', metrics)
        train_table = info.iloc[tr].reset_index(drop=True).copy()
        train_table['y_true'], train_table['oof_fold'] = yt, assignment
        test_table = info.iloc[te].reset_index(drop=True).copy()
        test_table['y_true'] = y[te]
        for m, key in enumerate(MODALITY_KEYS):
            train_table[f'{key}_oof_probability'] = oof[:, m]
            test_table[f'{key}_final_probability'] = test_base[:, m]
        test_table['stacking_probability'] = prob
        # 仅保存原元模型的连续输出，不重新拟合，也不改变预测概率。
        test_table['stacking_score_log_odds'] = np.asarray(meta.decision_function(Ztest), dtype=float).ravel()
        test_table['y_pred'] = (prob >= DECISION_THRESHOLD).astype(int)
        save_csv(train_table, folder / 'train_oof_probabilities.csv')
        save_csv(test_table, folder / 'test_predictions.csv')
        save_csv(base_table, folder / 'test_final_pipeline_probabilities.csv')
        save_csv(pd.DataFrame(counts), folder / 'feature_counts.csv')
        save_csv(pd.DataFrame(details, columns=['task', 'modality', 'fold', 'feature', 'EN_coefficient']),
                 folder / 'selected_features_by_fold.csv')
        freq_table = pd.DataFrame(stability).sort_values(
            ['modality', 'selected_folds', 'feature'], ascending=[True, False, True])
        save_csv(freq_table, folder / 'feature_selection_frequency.csv')
        save_csv(pd.DataFrame(parameter_rows), folder / 'base_parameters.csv')
        meta_names = [f'{k}_probability' for k in MODALITY_KEYS]
        if USE_COVARIATES:
            meta_names += ['age_standardized', 'sex_standardized']
        save_csv(pd.DataFrame({'meta_feature': meta_names, 'coefficient': meta.named_steps['lr'].coef_[0]}),
                 folder / 'LR_coefficients.csv')
        save_csv(pd.DataFrame([dict(task=task, n_train=len(tr), n_test=len(te), **metrics)]),
                 folder / 'test_metrics.csv')
        for modality in MODALITY_NAMES:
            top = freq_table[(freq_table.modality == modality) & (freq_table.selected_folds > 0)].head(10)
            print(f'\n{modality}固定特征在各折使用情况（不代表筛选稳定性）前10项：\n{top.to_string(index=False)}')
        # === 新增功能入口：只在原训练和原独立测试评估完成后解释已训练的模型 ===
        if SHAP_ENABLED:
            run_shap_extension(task=task, models=models, meta=meta,
                               Xtrain=[a[tr] for a in X], cov_train=cov[tr],
                               Xtest=[a[te] for a in X], cov_test=cov[te],
                               ytest=y[te], test_metadata=info.iloc[te].reset_index(drop=True),
                               feature_names=names, test_probs=prob, seed=seed, outfolder=folder)
        return dict(task=task, positive_name=inv_label_map[pos], negative_name=inv_label_map[neg],
                    y_test=y[te], probability=prob, metrics=metrics, n_train=len(tr), n_test=len(te))


    # ==================== PDF参考：单模态、融合和消融比较 ====================
    def comparison_meta_pipeline(n_prob, include_cov, seed):
        transforms = []
        if n_prob:
            transforms.append(('probabilities', 'passthrough', list(range(n_prob))))
        if include_cov:
            transforms.append(('covariates', Pipeline([
                ('imputer', SimpleImputer(strategy='median', keep_empty_features=True)),
                ('scaler', StandardScaler()),
            ]), [n_prob, n_prob+1]))
        kw = dict(C=C_META, solver='lbfgs', class_weight='balanced', max_iter=3000,
                  random_state=seed)
        if Version(sklearn.__version__) >= Version('1.8'):
            kw['l1_ratio'] = 0.0
        else:
            kw['penalty'] = 'l2'
        return Pipeline([('preprocess', ColumnTransformer(transforms, remainder='drop')),
                         ('lr', LogisticRegression(**kw))])


    def comparison_fit_meta(train_prob, yt, train_cov, test_prob, test_cov,
                            include_cov, name, folder, seed):
        n_prob = train_prob.shape[1]
        ztrain = np.column_stack([train_prob, train_cov]) if include_cov else train_prob
        ztest = np.column_stack([test_prob, test_cov]) if include_cov else test_prob
        search = GridSearchCV(comparison_meta_pipeline(n_prob, include_cov, seed),
            META_SEARCH_GRID, scoring='roc_auc',
            cv=StratifiedKFold(SEARCH_SPLITS, shuffle=True, random_state=seed+5000),
            refit=True, n_jobs=SEARCH_N_JOBS, pre_dispatch=SEARCH_N_JOBS,
            error_score='raise', return_train_score=False)
        search.fit(ztrain, yt)
        save_search_results(search, folder / f'{name}_LR_search.csv')
        joblib.dump(search.best_estimator_, folder / f'{name}_LR.joblib')
        return positive_probability(search.best_estimator_, ztest)


    def paired_test_bootstrap(y, probability_matrix, repetitions, seed):
        """同一测试患者重采样索引用于全部模型；按类别分层，避免单类重采样。"""
        y = np.asarray(y, dtype=int)
        values = np.asarray(probability_matrix, dtype=float)
        if set(np.unique(y)) != {0, 1} or not np.isfinite(values).all():
            raise ValueError('Bootstrap要求双类别和有限概率。')
        if repetitions < 100:
            raise ValueError('COMPARISON_BOOTSTRAPS至少100；正式分析建议5000。')
        pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        rng = np.random.default_rng(seed)
        output = np.empty((repetitions, values.shape[1]))
        for start in range(0, repetitions, 200):
            size = min(200, repetitions-start)
            indices = np.column_stack([rng.choice(pos, (size, len(pos)), replace=True),
                                       rng.choice(neg, (size, len(neg)), replace=True)])
            ranks = rankdata(values[indices], method='average', axis=1)
            output[start:start+size] = (ranks[:, :len(pos)].sum(axis=1)
                -len(pos)*(len(pos)+1)/2)/(len(pos)*len(neg))
        return output


    def run_comparison_extension(task, oof, yt, cov_train, test_base, ytest, cov_test,
                                 combined_prob, test_metadata, folder, seed):
        """复用原SVM，不重筛特征；新增融合模型均只使用训练集的交叉预测概率。"""
        out = folder / 'model_comparison'
        out.mkdir(parents=True, exist_ok=True)
        print(f'[模型比较] {task}：单模态、影像融合、协变量参照及去模态消融。', flush=True)
        predictions = {key: test_base[:, i].copy() for i, key in enumerate(MODALITY_KEYS)}
        predictions['combined'] = np.asarray(combined_prob).copy()
        variants = [('clinical', [], True), ('imaging', [0, 1, 2], False),
                    ('rad_intra', [0, 1], False), ('rad_inter', [0, 2], False),
                    ('intra_inter', [1, 2], False)]
        for name, cols, with_cov in variants:
            predictions[name] = comparison_fit_meta(
                oof[:, cols], yt, cov_train, test_base[:, cols], cov_test,
                with_cov, name, out, seed)
        table = test_metadata.copy()
        table['y_true'] = ytest
        for name in COMPARISON_MODEL_KEYS + ['rad_intra', 'rad_inter', 'intra_inter']:
            table[name] = predictions[name]
        save_csv(table, out / 'test_model_probabilities.csv')
        (out / 'analysis_notes.json').write_text(json.dumps(dict(
            evaluation='same held-out test patients for every model within task',
            single_source='original selected-feature SVM without covariates',
            imaging='LR on three cross-fitted SVM probabilities without covariates',
            combined='original trained LR on three probabilities plus age and sex',
            ablation='new LR on each pair of source probabilities, no covariates',
            bootstrap='stratified paired test-patient resampling; conditional on fitted models',
            limitations='full-training preselection makes training cross-predictions non-strict OOF; '
                        'same five folds select SVM parameters and supply LR inputs; CI excludes training uncertainty; '
                        'center subgroup is not leave-center-out validation',
            terminology='three T1-derived feature sources, not three acquisition modalities'),
            ensure_ascii=False, indent=2), encoding='utf-8')


    def comparison_save_figure(fig, destination):
        fig.savefig(destination.with_suffix('.png'), dpi=300, bbox_inches='tight')
        fig.savefig(destination.with_suffix('.pdf'), bbox_inches='tight')
        plt.close(fig)


    def run_saved_comparisons():
        """读取原有训练交叉预测和独立测试预测，只训练新增参照LR。"""
        for ti, (task, _, _) in enumerate(TASKS):
            folder = OUTPUT_DIR / task.replace(' ', '_')
            train = pd.read_csv(folder / 'train_oof_probabilities.csv')
            test = pd.read_csv(folder / 'test_predictions.csv')
            train_columns = [f'{key}_oof_probability' for key in MODALITY_KEYS]
            test_columns = []
            for key in MODALITY_KEYS:
                column = f'{key}_final_probability'
                if column not in test:
                    raise ValueError(f'{task}缺少最终Pipeline概率{column}；不能混用旧五折平均预测。')
                test_columns.append(column)
            if set(train.subject_id) & set(test.subject_id):
                raise ValueError(f'{task}训练与测试患者有重叠。')
            run_comparison_extension(task, train[train_columns].to_numpy(float),
                train.y_true.to_numpy(int), train[['age', 'sex']].to_numpy(float),
                test[test_columns].to_numpy(float), test.y_true.to_numpy(int),
                test[['age', 'sex']].to_numpy(float), test.stacking_probability.to_numpy(float),
                test.drop(columns=test_columns+['stacking_probability']), folder, RANDOM_STATE)
        finalize_comparisons()


    def finalize_comparisons():
        """可从保存的真实测试概率重绘；不需要重新训练或运行SHAP。"""
        packs, all_metrics, all_deltas, all_centers = [], [], [], []
        all_keys = COMPARISON_MODEL_KEYS + ['rad_intra', 'rad_inter', 'intra_inter']
        for ti, (task, _, _) in enumerate(TASKS):
            folder = OUTPUT_DIR / task.replace(' ', '_') / 'model_comparison'
            source = folder / 'test_model_probabilities.csv'
            if not source.exists():
                continue
            data = pd.read_csv(source)
            if data.subject_id.duplicated().any():
                raise ValueError(f'{task}模型比较出现重复患者ID。')
            y = data.y_true.to_numpy(int)
            boot = paired_test_bootstrap(y, data[all_keys].to_numpy(),
                                         COMPARISON_BOOTSTRAPS, RANDOM_STATE+7000+ti)
            rows = []
            for j, key in enumerate(all_keys):
                met = calculate_metrics(y, data[key].to_numpy())
                low, high = np.quantile(boot[:, j], [.025, .975])
                row = dict(task=task, model=key, model_label=COMPARISON_LABELS[key],
                           n=len(y), n_positive=int(y.sum()), CI_low=float(low),
                           CI_high=float(high), **met)
                rows.append(row); all_metrics.append(row)
            metrics = pd.DataFrame(rows)
            save_csv(metrics, folder / 'test_model_metrics_with_CI.csv')
            delta_rows = []
            for alternative, reference in COMPARISON_PAIRS:
                ia, ib = all_keys.index(alternative), all_keys.index(reference)
                observed = float(metrics.set_index('model').loc[alternative, 'AUC']
                               - metrics.set_index('model').loc[reference, 'AUC'])
                delta = boot[:, ia]-boot[:, ib]
                low, high = np.quantile(delta, [.025, .975])
                # 以delta* - delta_hat近似零假设分布，双侧中心化Bootstrap检验。
                # 这是近似检验；主要解释应结合配对差值CI，不宣称是精确检验。
                p = (1+np.count_nonzero(np.abs(delta-observed) >= abs(observed)))/(len(delta)+1)
                row = dict(task=task, alternative=alternative, reference=reference,
                           delta_AUC=observed, CI_low=float(low), CI_high=float(high),
                           p_bootstrap_centered=float(p), n_bootstrap=len(delta))
                delta_rows.append(row); all_deltas.append(row)
            pack = dict(task=task, data=data, metrics=metrics,
                        deltas=pd.DataFrame(delta_rows), folder=folder)
            packs.append(pack)
            if 'center' in data:
                center_rows = []
                for center, group in data.groupby('center', sort=True):
                    row = dict(task=task, center=center, n=len(group),
                               n_positive=int(group.y_true.sum()), AUC=np.nan)
                    if group.y_true.nunique() == 2:
                        row['AUC'] = float(roc_auc_score(group.y_true, group.combined))
                    center_rows.append(row); all_centers.append(row)
                save_csv(pd.DataFrame(center_rows), folder / 'test_center_subgroup_metrics.csv')
        if not packs:
            print('[模型比较] 尚无保存的比较预测；需先运行一次完整训练。')
            return
        summary = OUTPUT_DIR / 'Model_comparison_summary'
        summary.mkdir(parents=True, exist_ok=True)
        save_csv(pd.DataFrame(all_metrics), summary / 'all_tasks_model_metrics.csv')
        delta_table = pd.DataFrame(all_deltas)
        delta_table['q_BH_FDR'] = mmse_bh_fdr(delta_table.p_bootstrap_centered.to_numpy())
        save_csv(delta_table, summary / 'all_tasks_paired_AUC_comparisons.csv')
        if all_centers:
            save_csv(pd.DataFrame(all_centers), summary / 'all_tasks_test_center_subgroups.csv')
        for pack in packs:
            delta = delta_table[delta_table.task == pack['task']].reset_index(drop=True)
            pack['deltas'] = delta
            save_csv(delta, pack['folder'] / 'paired_AUC_comparisons_FDR.csv')
        n = len(packs)
        fig, axes = plt.subplots(1, n, figsize=(6.4*n, 5.8), squeeze=False)
        for ax, pack in zip(axes[0], packs):
            data = pack['data']; metrics = pack['metrics'].set_index('model')
            for key in COMPARISON_MODEL_KEYS:
                fpr, tpr, _ = roc_curve(data.y_true, data[key])
                row = metrics.loc[key]
                ax.plot(fpr, tpr, color=COMPARISON_COLORS[key], lw=2.2,
                        linestyle='--' if key == 'combined' else '-',
                        label=f'{COMPARISON_LABELS[key]}: {row.AUC:.3f} [{row.CI_low:.3f}, {row.CI_high:.3f}]')
            ax.plot([0, 1], [0, 1], '--', color='.65', lw=1)
            ax.set(xlim=(0, 1), ylim=(0, 1.02), xlabel='1 - specificity', ylabel='Sensitivity', title=pack['task'])
            ax.legend(loc='lower right', fontsize=8, frameon=False)
            ax.spines[['top', 'right']].set_visible(False)
        fig.suptitle('Single-source and combined models | Same independent test patients', fontsize=15)
        fig.tight_layout(rect=[0, 0, 1, .94]); comparison_save_figure(fig, summary / 'figure_1_model_ROC')
        # AUC森林图及三种去模态消融：与参考PDF图3相同的点+置信区间形式。
        for filename, order, title in [
            ('figure_2_model_AUC_forest', COMPARISON_MODEL_KEYS, 'Model performance'),
            ('figure_3_source_ablation', ['imaging', 'intra_inter', 'rad_inter', 'rad_intra'], 'Feature-source ablation (no covariates)')]:
            fig, axes = plt.subplots(1, n, figsize=(6.2*n, 5.0), squeeze=False)
            for ax, pack in zip(axes[0], packs):
                met = pack['metrics'].set_index('model')
                for i, key in enumerate(order):
                    row = met.loc[key]; color = COMPARISON_COLORS.get(key, PAPER_PALETTE[i])
                    ax.errorbar(row.AUC, i, xerr=[[max(0, row.AUC-row.CI_low)], [max(0, row.CI_high-row.AUC)]],
                                fmt='o', color=color, capsize=4, lw=1.7, markersize=7)
                    ax.annotate(f'{row.AUC:.3f}', (row.AUC, i), xytext=(0, 9), textcoords='offset points', ha='center', fontsize=9)
                ax.set_yticks(range(len(order)), [COMPARISON_LABELS[k] for k in order]); ax.invert_yaxis()
                ax.axvline(.5, color='.7', ls='--', lw=1)
                ax.set(xlim=(.35, 1.02), ylim=(len(order)-.5, -.6), xlabel='Test AUC (95% bootstrap CI)', title=pack['task'])
                ax.spines[['top', 'right']].set_visible(False); ax.grid(axis='x', alpha=.12)
            fig.suptitle(title, fontsize=15); fig.tight_layout(rect=[0, 0, 1, .93])
            comparison_save_figure(fig, summary / filename)
        fig, axes = plt.subplots(1, n, figsize=(6.5*n, 5.0), squeeze=False)
        for ax, pack in zip(axes[0], packs):
            delta = pack['deltas']; labels = []
            for i, row in enumerate(delta.itertuples()):
                ax.plot([row.CI_low, row.CI_high], [i, i], color=PAPER_PALETTE[i], lw=1.8)
                ax.scatter(row.delta_AUC, i, color=PAPER_PALETTE[i], s=45, zorder=3)
                labels.append(COMPARISON_LABELS[row.alternative]+'\nvs '+COMPARISON_LABELS[row.reference])
                ax.annotate(f'{row.delta_AUC:+.3f}; q={row.q_BH_FDR:.3f}', (row.delta_AUC, i),
                            xytext=(0, 11), textcoords='offset points', ha='center', fontsize=8)
            ax.set_yticks(range(len(delta)), labels, fontsize=9); ax.invert_yaxis()
            ax.axvline(0, color='.5', ls='--'); ax.set(xlabel='Paired change in test AUC (95% CI)', title=pack['task'])
            ax.margins(x=.25, y=.17); ax.spines[['top', 'right']].set_visible(False)
        fig.suptitle('Prespecified incremental comparisons | BH-FDR across all tasks', fontsize=15)
        fig.tight_layout(rect=[0, 0, 1, .93]); comparison_save_figure(fig, summary / 'figure_4_paired_AUC_gain')
        print('[模型比较] ROC、AUC森林图、去模态消融及配对增益图已保存：', summary)


    # ==================== 5. 绘图与主程序 ====================
    def plot_results(results):
        fig, axes = plt.subplots(2, 3, figsize=(16, 9))
        for col, (r, color) in enumerate(zip(results, ['#e74c3c'] * 3)):
            ax = axes[0, col]
            fpr, tpr, _ = roc_curve(r['y_test'], r['probability'])
            ax.plot(fpr, tpr, color=color, linewidth=2.5, label=f"AUC = {r['metrics']['AUC']:.3f}")
            ax.plot([0, 1], [0, 1], '--', color='gray', linewidth=1)
            ax.set(xlim=(0, 1), ylim=(0, 1.02), xlabel='False Positive Rate',
                   ylabel='True Positive Rate', title=r['task'])
            ax.legend(loc='lower right')
            ax.grid(alpha=.15)
            cm = confusion_matrix(r['y_test'], r['probability'] >= DECISION_THRESHOLD, labels=[0, 1])
            ax = axes[1, col]
            im = ax.imshow(cm, cmap='Blues', vmin=0)
            colorbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            colorbar.set_label('Number of patients', fontsize=12)
            colorbar.ax.tick_params(labelsize=11)
            colorbar.locator = MaxNLocator(nbins=5, integer=True)
            colorbar.update_ticks()
            labels = [r['negative_name'], r['positive_name']]
            ax.set_xticks([0, 1], labels=labels)
            ax.set_yticks([0, 1], labels=labels)
            ax.set_xlabel('Predicted label')
            ax.set_ylabel('True label')
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, str(cm[i, j]), ha='center', va='center', fontsize=18,
                            color='white' if cm[i, j] > cm.max()/2 else 'black')
            met = r['metrics']
            ax.set_title(f"ACC={met['ACC']:.3f}  SEN={met['SEN']:.3f}  SPE={met['SPE']:.3f}")
        fig.suptitle('Cingulate Cortex Stacking\nIndependent 20% Test Set', fontsize=17)
        fig.tight_layout(rect=[0, 0, 1, .93])
        fig.savefig(OUTPUT_DIR / 'test_evaluation.png', dpi=300, bbox_inches='tight')
        fig.savefig(OUTPUT_DIR / 'test_evaluation.pdf', bbox_inches='tight')
        plt.show()


    def main():
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        if COMPARISON_ENABLED and not USE_COVARIATES:
            raise ValueError('当前六模型比较包含Stacking+age/sex，请保持USE_COVARIATES=True。')
        if COMPARISON_ONLY:
            run_saved_comparisons()
            return
        if SCORE_MMSE_ONLY:
            run_score_mmse_analysis(mmse_load_mmse())
            return
        if REDRAW_ONLY:
            redraw_saved_figures()
            return
        # 先验证MMSE文件，避免训练全部跑完才发现临床表缺少评分。
        if MMSE_ENABLED and not SHAP_ENABLED:
            raise ValueError('MMSE相关分析需要SHAP_ENABLED=True，防止误读旧SHAP文件。')
        if SCORE_MMSE_ENABLED:
            score_mmse_require_statsmodels()
        mmse_clinical = mmse_load_mmse() if (MMSE_ENABLED or SCORE_MMSE_ENABLED) else None
        mmse_previous_files = {}
        if MMSE_ENABLED:
            for task, _, _ in TASKS:
                for filename in ('shap_feature_importance.csv', 'shap_values_by_subject.csv'):
                    path = OUTPUT_DIR / task.replace(' ', '_') / 'shap' / filename
                    mmse_previous_files[path] = path.stat().st_mtime_ns if path.is_file() else None
        rad, intra, inter, cov, y, info, nr, ni, ne = load_data()
        X, names = [rad, intra, inter], [nr, ni, ne]
        for data, nn, modality in zip(X, names, MODALITY_NAMES):
            if data.shape != (len(y), len(nn)) or len(set(nn)) != len(nn):
                raise ValueError(f'{modality}数据行列或名称未对齐。')
            print(modality, data.shape)
        save_csv(info, OUTPUT_DIR / 'loaded_patients.csv')
        global_train_idx, global_test_idx = make_global_patient_split(y, info, RANDOM_STATE)
        validate_global_patient_split(global_train_idx, global_test_idx, len(y))
        global_split = info.copy()
        global_split['label'] = y
        global_split['subset'] = 'test'
        global_split.loc[global_train_idx, 'subset'] = 'train'
        save_csv(global_split, OUTPUT_DIR / 'global_patient_split.csv')
        print('全体患者只划分一次，三个任务共用；按诊断及训练/测试人数：')
        print(pd.crosstab(global_split.diagnosis, global_split.subset).to_string())
        config = dict(use_search=USE_SEARCH, random_state=RANDOM_STATE, test_size=TEST_SIZE,
                      split_strategy='one_global_stratified_patient_split_then_filter_tasks',
                      intra_feature_representation='strict_upper_triangle_14x14_k1_91_edges',
                      intra_features=91,
                      oof_splits=OOF_SPLITS, selector='ElasticNet LogisticRegression',
                      C_selector=C_SELECTOR, l1_ratio=L1_RATIO, threshold=SELECT_THRESHOLD,
                      C_svm=C_SVM, gamma_svm=GAMMA_SVM, C_meta=C_META,
                      search_grid=SEARCH_GRID if USE_SEARCH else None,
                      search_splits=SEARCH_SPLITS if USE_SEARCH else None,
                      sklearn_version=sklearn.__version__, use_covariates=USE_COVARIATES,
                      decision_threshold=DECISION_THRESHOLD,
                      selector_search_grid=SELECTOR_SEARCH_GRID,
                      meta_search_grid=META_SEARCH_GRID,
                      feature_selection_scope='full_training_before_SVM_CV',
                      strict_full_pipeline_OOF=False,
                      comparison_enabled=COMPARISON_ENABLED,
                      comparison_bootstraps=COMPARISON_BOOTSTRAPS,
                      comparison_pairs=COMPARISON_PAIRS,
                      paper_palette=PAPER_PALETTE,
                      test_prediction='three_full_train_refit_pipelines',
                      training_flow='selector_freeze_single_SVM_5fold_search_reuse_probs_LR_then_final_SVM_fit',
                      shap_model='final_pipelines_plus_fitted_LR',
                      shap_scope='all_independent_test_subjects_all_final_selected_features',
                      shap_permutation_pairs=SHAP_PERMUTATIONS, shap_reference='single_training_median_vector',
                      mmse_enabled=MMSE_ENABLED, mmse_top_n=MMSE_TOP_N,
                      mmse_clinical_file=str(MMSE_CLINICAL_FILE),
                      mmse_permutations=MMSE_N_PERMUTATIONS, mmse_bootstrap=MMSE_N_BOOTSTRAP)
        (OUTPUT_DIR / 'config.json').write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding='utf-8')
        print('运行设置：', config)
        results = [run_task(task, pos, neg, X, cov, y, info, names, RANDOM_STATE,
                            global_train_idx, global_test_idx)
                   for task, pos, neg in TASKS]
        summary = pd.DataFrame([dict(task=r['task'], n_train=r['n_train'], n_test=r['n_test'],
                                     **r['metrics']) for r in results])
        save_csv(summary, OUTPUT_DIR / 'all_tasks_test_metrics.csv')
        print('\n三个任务独立测试指标：\n', summary.to_string(index=False))
        if COMPARISON_ENABLED:
            finalize_comparisons()
        print('输出目录：', OUTPUT_DIR)
        # 只读取本次三任务新生成的排名/SHAP结果，保留原模型不变。
        if MMSE_ENABLED:
            for path, previous_time in mmse_previous_files.items():
                if not path.is_file() or path.stat().st_mtime_ns == previous_time:
                    raise RuntimeError(f'本次运行未生成新的SHAP文件：{path}。不能使用旧结果做MMSE分析。')
            run_mmse_analysis(mmse_clinical)
        if SCORE_MMSE_ENABLED:
            run_score_mmse_analysis(mmse_clinical)
        plot_results(results)



    # ============================================================================
    # 全部入选特征的逐项置换SHAP：解释最终Stacking log-odds
    # 不替换、重拟合或改动原先任何模型；仅在每个任务训练结束、测试预测完成后执行。
    # 每个任务的全部最终入选特征分别计算，不按Elastic Net系数再预选，不合并其余特征。
    # 使用单训练中位数参考和置换近似；未被筛选器保留的原始列不是分类器输入。
    # 局部图保持源代码条形图样式，病例规则与全局随机解释样本独立。
    # ============================================================================
    SHAP_ENABLED = True
    # 全部入选特征参与解释；没有每模态候选数量上限。
    # SHAP解释该任务全部独立测试患者，不设置人数上限，不抽样。
    SHAP_PERMUTATIONS = 10  # 每轮正/逆两条路径；Monte Carlo近似，另存逐项标准误
    SHAP_BATCH_SIZE = 64  # 限制路径预测的内存占用
    SHAP_RESUME = True  # 仅复用模型、数据和参数指纹全部相同的患者SHAP检查点
    SHAP_ADDITIVITY_WARN = 1e-6
    SHAP_ADDITIVITY_ERROR = 1e-3  # 超过此值仍中止，不强行分配残差
    SHAP_BEE_TOP_N = 10
    # 局部图的病例选择规则；仅用于展示，不用于训练或评价模型优劣。
    # representative_tp：正确阳性病例中最接近该组预测概率中位数的人。
    # highest_tp：正确阳性病例中预测概率最高的人（极端高置信度示例）。
    SHAP_LOCAL_POLICY = 'representative_tp'
    SHAP_LOCAL_SUBJECT_IDS = {}  # 可指定，例如 {'AD vs NC': 'site2_sub002'}，必须属于该任务测试集。
    SHAP_LOCAL_PERMUTATIONS = 20  # 仅局部个体增加置换次数；仍为近似解释。
    SHAP_LOCAL_TOP_N = 10
    SHAP_SEED = 2026
    SHAP_MISSING_SENTINEL = -1e30

    def beautify_shap_axes(ax):
        """统一放大SHAP图字号，仅影响当前图。"""

        # 横纵坐标标题
        ax.xaxis.label.set_size(16)
        ax.yaxis.label.set_size(16)

        # 横坐标刻度
        ax.tick_params(
            axis="x",
            labelsize=14,
            length=5,
            width=1.1
        )

        # 纵坐标特征名称
        ax.tick_params(
            axis="y",
            labelsize=14,
            length=4,
            width=1.0
        )

        # 图标题
        ax.title.set_fontsize(17)
        ax.title.set_fontweight("bold")

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    def shap_col_median(arr):
        """训练集列中位数；全缺失列用0作为可显式预测的参考值。"""
        a = np.asarray(arr, dtype=float)
        median = pd.DataFrame(a).median(axis=0, skipna=True).to_numpy(dtype=float)
        return np.where(np.isfinite(median), median, 0.0)




    def shap_group_label(feature, modality_index):
        """根据本代码原有命名规则将解释量汇总到脑区；连接边的贡献各分50%。"""
        s = str(feature)
        if modality_index == 0 and s.startswith('Rad_'):
            parts = s.split('_')
            if len(parts) >= 4:
                return [(f'CG {parts[1]}{parts[2]}', 1.0)]
        if modality_index == 1 and s.startswith('Intra_'):
            parts = s[len('Intra_'):].split('-', 1)
            if len(parts) == 2:
                return [(f'CG {parts[0]}', .5), (f'CG {parts[1]}', .5)]
        if modality_index == 2 and s.startswith('Inter_'):
            parts = s[len('Inter_'):].split('_', 1)
            if len(parts) == 2:
                return [(f'CG {parts[0]}', .5), (parts[1], .5)]
        return [(s, 1.0)]


    def shap_print_cingulate_ranking(values, candidate, task, folder):
        """汇总候选特征贡献，输出14脑区排名并保存柱状图。"""
        values = np.asarray(values, dtype=float)
        if values.ndim != 2 or not len(values) or values.shape[1] < len(candidate):
            raise ValueError('脑区贡献排名需要有效的SHAP矩阵。')
        regions = [f'R{i}{hemi}' for i in range(1, 8) for hemi in ('L', 'R')]
        scores = {region: 0.0 for region in regions}
        counts = {region: 0 for region in regions}
        feature_importance = np.abs(values[:, :len(candidate)]).mean(axis=0)
        for k, feat in enumerate(candidate):
            m = feat['modality_index']
            raw_name = feat['raw_name']
            # 只排名扣带回：外部连接全部记到其扣带回端。
            if m == 2 and raw_name.startswith('Inter_'):
                assignments = [(raw_name[len('Inter_'):].split('_', 1)[0], 1.0)]
            else:
                assignments = [(label[3:] if label.startswith('CG ') else label, weight)
                               for label, weight in shap_group_label(raw_name, m)]
            if any(region not in scores for region, _ in assignments):
                raise ValueError(f'无法解析扣带回脑区：{raw_name}')
            touched = set()
            for region, weight in assignments:
                scores[region] += float(feature_importance[k]) * weight
                touched.add(region)
            for region in touched:
                counts[region] += 1
        total = sum(scores.values())
        table = pd.DataFrame({
            'region': [f'R{i}_{hemi}' for i in range(1, 8) for hemi in ('L', 'R')],
            'contribution': [scores[region] for region in regions],
            'percent': [100 * scores[region] / total if total > 0 else 0.0
                        for region in regions],
            'candidate_features': [counts[region] for region in regions]
        }).sort_values('contribution', ascending=False, kind='stable').reset_index(drop=True)
        table.insert(0, 'rank', np.arange(1, 15))
        print(f'\n[扣带回14脑区贡献排名] {task}', flush=True)
        print('贡献度 = 分配至脑区的特征mean(|SHAP|)之和；单位：log-odds。')
        print('内部连接两端各50%；外部连接100%归属扣带回端；不包含协变量和Other合并组。')
        print('汇总全部最终入选影像特征；贡献为模型归因，不是因果效应。')
        print(table.to_string(index=False, formatters={
            'contribution': lambda x: f'{x:.8f}',
            'percent': lambda x: f'{x:.2f}%'
        }), flush=True)
        print('percent为这14个脑区影像归因绝对量之和中的占比，不含协变量。\n')
        save_csv(table, folder / 'cingulate_14_region_contribution_ranking.csv')

        fig, ax = plt.subplots(figsize=(11, 8))
        positions = np.arange(len(table))
        contributions = table['contribution'].to_numpy()
        ax.barh(positions, contributions, color=CONTRIBUTION_BAR_COLOR, height=0.72)
        ax.set_yticks(positions)
        ax.set_yticklabels(table['region'].tolist())
        ax.invert_yaxis()
        ax.set_xlabel('Regional contribution: sum of allocated mean |SHAP| (log-odds)')
        ax.set_ylabel('Cingulate region')
        ax.set_title(f'Cingulate region contribution ranking: {task}')
        maximum = float(contributions.max())
        scale = maximum if maximum > 0 else 1.0
        ax.set_xlim(0, scale * 1.40)
        for row, value, percent in zip(positions, contributions, table['percent']):
            ax.text(value + scale * 0.015, row,
                    f'{value:.4g} ({percent:.1f}%)', va='center', fontsize=12)
        ax.grid(axis='x', alpha=0.15)
        ax.set_axisbelow(True)
        beautify_shap_axes(ax)
        fig.text(0.5, 0.015, 'All final-selected imaging features; covariates excluded from regional aggregation.',
                 ha='center', fontsize=11)
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        for suffix in ('png', 'pdf'):
            fig.savefig(folder / f'figure_D_cingulate_14_region_ranking.{suffix}',
                        dpi=300, bbox_inches='tight')
        plt.close(fig)


    def shap_is_individual_imaging_feature(label):
        """只保留单独的影像特征，排除协变量和剩余特征合并组。"""
        label = str(label)

        return not (
            label.startswith("Covariate:")
            or label.startswith("Other imaging features")
            or label.startswith("Other image features")
        )


    def shap_imaging_order(scores, labels, top_n=None):
        """按贡献大小排序，但只允许单独的影像特征参与。"""
        scores = np.asarray(scores, dtype=float)

        eligible = np.array(
            [
                i for i, label in enumerate(labels)
                if shap_is_individual_imaging_feature(label)
            ],
            dtype=int
        )

        order = eligible[
            np.argsort(-scores[eligible], kind="stable")
        ]

        if top_n is not None:
            order = order[:top_n]

        return order

    def shap_plot_swarm(shap_values, feature_vals, labels, train_vals, out, title):
        """近似论文示例的SHAP蜂群图；未筛特征组合色是灰色而非虚构高低值。"""
        from matplotlib.colors import Normalize
        from matplotlib.cm import ScalarMappable
        import matplotlib
        mean_abs = np.abs(shap_values).mean(axis=0)
        order = shap_imaging_order(mean_abs, labels, SHAP_BEE_TOP_N)
        rng = np.random.default_rng(SHAP_SEED)
        n = len(order)
        fig, ax = plt.subplots(figsize=(13, 7.5))
        cmap = LinearSegmentedColormap.from_list('paper_shap', PAPER_PALETTE)
        for yi, col in enumerate(order[::-1]):
            vals = shap_values[:, col]
            offsets = rng.normal(0, .10, size=len(vals))
            if labels[col] == 'Other imaging features (pooled)':
                ax.scatter(vals, yi+offsets, color='#7A7A7A', s=17, alpha=.65, linewidths=0)
            else:
                finite_tr = train_vals[col][np.isfinite(train_vals[col])]
                if len(finite_tr):
                    lo, hi = np.percentile(finite_tr, [5, 95])
                    if hi <= lo:
                        lo, hi = float(np.min(finite_tr)), float(np.max(finite_tr))
                    if hi <= lo:
                        hi = lo + 1.0
                else:
                    lo, hi = 0.0, 1.0
                xx = feature_vals[:, col]
                color_num = np.where(np.isfinite(xx), (xx-lo)/(hi-lo), .5)
                ax.scatter(vals, yi+offsets, c=np.clip(color_num, 0, 1),
                           cmap=cmap, vmin=0, vmax=1, s=17, alpha=.78, linewidths=0)
        ax.axvline(0, color='#777777', lw=1)
        ax.set_yticks(np.arange(n))
        ax.set_yticklabels([labels[j] for j in order[::-1]], fontsize=9)
        ax.set_xlabel('SHAP value (final-model log-odds)')
        ax.set_title(f'SHAP summary: {title}', fontsize=13, weight='bold')
        ax.grid(axis='x', alpha=.12)
        ax.set_axisbelow(True)
        cb = fig.colorbar(ScalarMappable(norm=Normalize(0, 1), cmap=cmap), ax=ax, fraction=.025, pad=.025)
        cb.set_label('Feature value (low → high)')
        cb.ax.tick_params(labelsize=13)
        cb.set_ticks([0, .5, 1]); cb.set_ticklabels(['Low', 'Mid', 'High'])
        beautify_shap_axes(ax)
        fig.tight_layout()
        for suffix in ['png', 'pdf']:
            fig.savefig(out.with_suffix('.' + suffix), dpi=300, bbox_inches='tight')
        plt.close(fig)


    def shap_plot_regions(values, candidate, labels, out, title):
        """
        单个影像特征SHAP重要性条形图。

        与蜂群图统一：
        1. 使用相同的特征名称。
        2. 按mean(|SHAP|)从大到小排序。
        3. 使用SHAP_BEE_TOP_N控制显示数量。
        4. 排除年龄、性别和Other合并项。
        5. 不进行脑区汇总或连接端点贡献分摊。

        保留原函数签名，原调用代码无需修改。
        """
        values = np.asarray(values, dtype=float)

        if values.ndim != 2 or values.shape[1] != len(labels):
            raise ValueError("SHAP矩阵列数与特征名称数量不一致。")

        mean_abs = np.abs(values).mean(axis=0)

        # 只保留三个模态中单独的影像特征。
        eligible = np.array(
            [
                j for j, name in enumerate(labels)
                if not (
                    str(name).startswith("Covariate:")
                    or str(name).startswith("Other imaging features")
                    or str(name).startswith("Other image features")
                )
            ],
            dtype=int
        )

        if len(eligible) == 0:
            print(f"[SHAP] {title}：没有可绘制的单独影像特征。")
            return

        # 与上一条回复中的蜂群图排序规则一致。
        order = eligible[
            np.argsort(-mean_abs[eligible], kind="stable")
        ]

        # 完整排名表：保留原始特征名称，不转换成CG脑区标签。
        table = pd.DataFrame({
            "rank": np.arange(1, len(order) + 1),
            "feature": [labels[j] for j in order],
            "mean_abs_SHAP": mean_abs[order]
        })

        # 为兼容原调用，保留原输出文件路径。
        save_csv(table, out.with_suffix(".csv"))

        # 和蜂群图显示相同数量的特征。
        shown = table.head(SHAP_BEE_TOP_N).iloc[::-1]

        fig, ax = plt.subplots(figsize=(13, 7.5))

        positions = np.arange(len(shown))

        ax.barh(
            positions,
            shown["mean_abs_SHAP"].to_numpy(),
            color=CONTRIBUTION_BAR_COLOR,
            height=0.72
        )

        ax.set_yticks(positions)
        ax.set_yticklabels(
            shown["feature"].tolist(),
            fontsize=9
        )

        ax.set_xlabel(
            "Mean |SHAP value| (positive-class log-odds units)"
        )

        ax.set_title(
            f"Individual imaging feature importance: {title}",
            fontsize=13,
            weight="bold"
        )

        ax.set_xlim(left=0)
        ax.grid(axis="x", alpha=0.14)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        beautify_shap_axes(ax)
        fig.tight_layout()

        for suffix in ["png", "pdf"]:
            fig.savefig(
                out.with_suffix("." + suffix),
                dpi=300,
                bbox_inches="tight"
            )

        plt.close(fig)


    def shap_select_local_person(task, ytest, test_probs, test_metadata):
        """依据明确、可复现规则选择独立测试病例，并保存选择依据。"""
        ytest, test_probs = np.asarray(ytest), np.asarray(test_probs)
        ids = test_metadata['subject_id'].astype(str).to_numpy()
        tp = np.flatnonzero((ytest == 1) & (test_probs >= DECISION_THRESHOLD))
        requested = SHAP_LOCAL_SUBJECT_IDS.get(task)
        fallback = False
        if requested is not None:
            found = np.flatnonzero(ids == str(requested))
            if len(found) != 1:
                raise ValueError(f'{task}: 指定病例{requested}必须唯一存在于该任务独立测试集中。')
            selected = int(found[0])
            policy = 'specified_test_subject'
            candidates = found
            target = None
        else:
            if SHAP_LOCAL_POLICY not in ('representative_tp', 'highest_tp'):
                raise ValueError('SHAP_LOCAL_POLICY必须为representative_tp或highest_tp。')
            candidates = tp
            if not len(candidates):
                candidates = np.flatnonzero(ytest == 1)
                fallback = True
            if not len(candidates):
                raise ValueError(f'{task}: 测试集没有阳性病例，不能生成阳性个体示例。')
            policy = SHAP_LOCAL_POLICY
            target = float(np.median(test_probs[candidates])) if policy == 'representative_tp' else float(np.max(test_probs[candidates]))
            # 概率距离相同，按subject_id选择，避免依赖测试表的偶然行顺序。
            order = sorted(candidates.tolist(), key=lambda i: (abs(test_probs[i]-target), ids[i]))
            selected = int(order[0])
        positive = task.split(' vs ')[0]
        negative = task.split(' vs ')[1]
        ypred = int(test_probs[selected] >= DECISION_THRESHOLD)
        audit = dict(task=task, positive_class=positive, negative_class=negative,
                     subject_id=ids[selected], original_test_index=selected,
                     true_class=positive if ytest[selected] else negative,
                     predicted_class=positive if ypred else negative,
                     y_true=int(ytest[selected]), y_pred=ypred,
                     positive_probability=float(test_probs[selected]),
                     selection_policy=policy, eligible_subjects=int(len(candidates)),
                     target_probability=target, no_correct_positive_fallback=fallback,
                     threshold=DECISION_THRESHOLD,
                     interpretation='Cross-sectional positive-class prediction; not future progression risk')
        if fallback:
            warnings.warn(f'{task}: 无正确阳性病例，回退到真实阳性组；图中明确标示预测类别。')
        return selected, audit


    def shap_local_components(sv, labels, feature_values, train_vals, baseline_logit):
        """Top影像单列，其余单列影像求有符号和；协变量与Other组完整保留。"""
        sv = np.asarray(sv, dtype=float)
        order = shap_imaging_order(np.abs(sv), labels, SHAP_LOCAL_TOP_N)
        rows = []
        for j in order:
            raw = float(feature_values[j])
            raw = raw if np.isfinite(raw) and raw != SHAP_MISSING_SENTINEL else np.nan
            tr = np.asarray(train_vals[j], dtype=float)
            tr = tr[np.isfinite(tr)]
            percentile = float(100*(np.count_nonzero(tr < raw)+.5*np.count_nonzero(tr == raw))/len(tr)) if len(tr) and np.isfinite(raw) else np.nan
            rows.append(dict(feature=labels[j], group='individual_imaging',
                             shap_value=float(sv[j]), raw_feature_value=raw,
                             training_percentile=percentile))
        other_candidates = [j for j, label in enumerate(labels)
                            if shap_is_individual_imaging_feature(label) and j not in set(order)]
        if other_candidates:
            rows.append(dict(feature=f'Remaining {len(other_candidates)} imaging features (signed sum)',
                             group='remaining_candidates', shap_value=float(sv[other_candidates].sum()),
                             raw_feature_value=np.nan, training_percentile=np.nan))
        for j, label in enumerate(labels):
            if not shap_is_individual_imaging_feature(label):
                raw = float(feature_values[j]) if label.startswith('Covariate:') else np.nan
                if raw == SHAP_MISSING_SENTINEL:
                    raw = np.nan
                rows.append(dict(feature=label, group='covariate' if label.startswith('Covariate:') else 'pooled_imaging',
                                 shap_value=float(sv[j]), raw_feature_value=raw,
                                 training_percentile=np.nan))
        table = pd.DataFrame(rows)
        table.insert(0, 'display_order', np.arange(1, len(table)+1))
        starts = baseline_logit + np.r_[0., np.cumsum(table.shap_value.to_numpy())[:-1]]
        table['start_log_odds'] = starts
        table['end_log_odds'] = starts + table.shap_value.to_numpy()
        if not np.allclose(table.shap_value.sum(), sv.sum(), atol=1e-10):
            raise AssertionError('局部显示项必须覆盖全部解释贡献。')
        return table


    def shap_plot_local(sv, labels, out, title, baseline_logit, actual_logit, sid, proba):
        """单个高预测概率阳性病例，正值提高阳性log odds，负值降低。"""
        order = shap_imaging_order(np.abs(sv), labels, SHAP_LOCAL_TOP_N)[::-1]
        fig, ax = plt.subplots(figsize=(13, 7.5))
        selected = sv[order]
        ax.barh(
            range(len(order)),
            selected,
            color=np.where(
                selected >= 0,
                "#FDE725",  # 正贡献：黄色，提高阳性类别的预测倾向
                "#440154"  # 负贡献：深蓝紫色，降低阳性类别的预测倾向
            ),
            height=0.73
        )
        ax.axvline(0, color='#555555', linewidth=.9)
        ax.set_yticks(range(len(order))); ax.set_yticklabels([labels[j] for j in order], fontsize=9)
        ax.set_xlabel('Grouped SHAP contribution to positive-class log odds')
        ax.set_title(f'{title}\nsubject={sid} | Predicted positive P={proba:.3f} | '
                     f'log odds={actual_logit:.3f} (ref={baseline_logit:.3f})', fontsize=11, weight='bold')
        cov_sum = sum(float(sv[j]) for j, label in enumerate(labels) if label.startswith('Covariate:'))
        ax.text(0, -.16, f'Covariates excluded from ranking; combined contribution = {cov_sum:+.3f}',
                transform=ax.transAxes, fontsize=9)
        ax.grid(axis='x', alpha=.13); ax.set_axisbelow(True)
        beautify_shap_axes(ax)
        fig.tight_layout()
        for suffix in ['png', 'pdf']:
            fig.savefig(out.with_suffix('.' + suffix), dpi=300, bbox_inches='tight')
        plt.close(fig)




    # ==================== 新增：MMSE相关分析完整功能 ====================
    def mmse_read_table(path):
        if not path.is_file():
            raise FileNotFoundError(f'找不到文件：{path}')
        if path.suffix.lower() in ['.xlsx', '.xls']:
            return pd.read_excel(path)
        return pd.read_csv(path, encoding='utf-8-sig')

    def mmse_check_ids(df, col, source):
        if col not in df:
            raise ValueError(f'{source}缺少ID列：{col}')
        if df[col].isna().any():
            raise ValueError(f'{source}存在缺失ID。')
        df = df.copy()
        df[col] = df[col].astype(str).str.strip()
        if df[col].eq('').any() or df[col].duplicated().any():
            raise ValueError(f'{source}存在空ID或重复ID，请核对多访视记录；不能自动取第一条。')
        return df

    def mmse_load_mmse():
        clinical = mmse_check_ids(mmse_read_table(MMSE_CLINICAL_FILE), MMSE_ID_COLUMN, '临床表')
        column = MMSE_COLUMN
        if column not in clinical:
            aliases = ['MMSE', 'mmse', 'MMSE总分', 'MMSE评分']
            found = [c for c in aliases if c in clinical]
            if len(found) != 1:
                raise ValueError(f'临床表找不到唯一MMSE列。当前列：{clinical.columns.tolist()}。请设置CLINICAL_FILE和MMSE_COLUMN。')
            column = found[0]
        clinical = clinical[[MMSE_ID_COLUMN, column]].rename(columns={MMSE_ID_COLUMN: 'subject_id', column: 'MMSE'}).copy()
        clinical['MMSE'] = pd.to_numeric(clinical['MMSE'], errors='coerce')
        invalid = ~np.isfinite(clinical.MMSE) | ~clinical.MMSE.between(0, 30)
        print(f'临床表{len(clinical)}人；MMSE缺失或超出0–30范围{int(invalid.sum())}人。')
        clinical.loc[invalid, 'MMSE'] = np.nan
        return clinical

    def mmse_spearman_test(x, y, seed):
        """相关系数为Spearman rho；小样本/并列值采用双侧Monte Carlo置换P。"""
        x, y = (np.asarray(x, float), np.asarray(y, float))
        if len(x) < 3 or np.unique(x).size < 2 or np.unique(y).size < 2:
            return (np.nan, np.nan, 'too_few_samples_or_constant')
        rho = float(spearmanr(x, y).statistic)
        a, b = (rankdata(x), rankdata(y))
        a, b = (a - a.mean(), b - b.mean())
        scale = np.linalg.norm(a) * np.linalg.norm(b)
        rng = np.random.default_rng(seed)
        observed = abs(np.dot(a, b) / scale)
        extreme = 0
        for _ in range(MMSE_N_PERMUTATIONS):
            permuted = abs(np.dot(a, rng.permutation(b)) / scale)
            extreme += permuted >= observed - 1e-12
        return (rho, (extreme + 1) / (MMSE_N_PERMUTATIONS + 1), 'two_sided_permutation')

    def mmse_bh_fdr(values):
        """Benjamini-Hochberg FDR，仅对有效P值校正。"""
        p = np.asarray(values, float)
        q = np.full(p.shape, np.nan)
        valid = np.flatnonzero(np.isfinite(p))
        if not len(valid):
            return q
        order = valid[np.argsort(p[valid], kind='stable')]
        adjusted = p[order] * len(order) / np.arange(1, len(order) + 1)
        q[order] = np.minimum(1, np.minimum.accumulate(adjusted[::-1])[::-1])
        return q

    def mmse_prepare_task(task, positive, negative, clinical):
        folder = OUTPUT_DIR / task.replace(' ', '_')
        ranking = mmse_read_table(folder / 'shap' / 'shap_feature_importance.csv')
        shap_df = mmse_check_ids(mmse_read_table(folder / 'shap' / 'shap_values_by_subject.csv'), 'subject_id', f'{task} SHAP表')
        split = mmse_check_ids(mmse_read_table(folder / 'patient_split.csv'), 'subject_id', f'{task}患者划分表')
        if 'feature' not in ranking or 'rank' not in ranking:
            raise ValueError(f'{task}排名表需包含feature和rank列，请使用当前代码的输出。')
        ranking = ranking.copy()
        ranking['rank'] = pd.to_numeric(ranking['rank'], errors='raise')
        if ranking['feature'].duplicated().any() or ranking['rank'].duplicated().any():
            raise ValueError(f'{task}排名表存在重复特征或排名。')
        ranking = ranking.sort_values('rank', kind='stable').head(MMSE_TOP_N)
        if ranking.empty:
            raise ValueError(f'{task}没有可分析的排名特征。')
        features = ranking.feature.astype(str).tolist()
        for feature in features:
            if feature.startswith(('Covariate:', 'Other imaging features')):
                raise ValueError('相关分析只选单项影像特征，不选协变量或Other组。')
            if feature not in shap_df:
                raise ValueError(f'{task} SHAP表缺少排名特征：{feature}')
        if not {'subset', 'diagnosis'}.issubset(split.columns):
            raise ValueError(f'{task}患者划分表需包含subset和diagnosis。')
        linked = shap_df[['subject_id'] + features].merge(split[['subject_id', 'subset', 'diagnosis']], on='subject_id', how='left', validate='one_to_one', indicator=True)
        if not linked['_merge'].eq('both').all():
            raise ValueError(f'{task} SHAP患者未全部对应到原划分表，可能混用了不同运行结果。')
        if not linked['subset'].eq('test').all():
            raise ValueError(f'{task}包含训练患者，不能当成当前独立测试解释样本。')
        if not linked.diagnosis.isin([positive, negative]).all():
            raise ValueError(f'{task}诊断标签不匹配。')
        linked = linked.drop(columns=['_merge']).merge(clinical, on='subject_id', how='left', validate='one_to_one')
        output = folder / 'shap' / 'MMSE_correlation'
        output.mkdir(parents=True, exist_ok=True)
        jobs = []
        for rank, feature in zip(ranking['rank'], features):
            data = linked[['subject_id', 'diagnosis', 'MMSE', feature]].rename(columns={feature: 'SHAP_value'}).copy()
            data['SHAP_value'] = pd.to_numeric(data.SHAP_value, errors='coerce')
            valid = np.isfinite(data.MMSE) & np.isfinite(data.SHAP_value)
            excluded = data.loc[~valid].copy()
            data = data.loc[valid].copy()
            data.to_csv(output / f'rank_{int(rank):02d}_scatter_data.csv', index=False, encoding='utf-8-sig')
            excluded.to_csv(output / f'rank_{int(rank):02d}_excluded.csv', index=False, encoding='utf-8-sig')
            jobs.append(dict(task=task, positive=positive, negative=negative, rank=int(rank), feature=feature, data=data, output=output, n_shap_subjects=len(linked), n_excluded=len(excluded)))
        return jobs

    def mmse_linear_fit_band(data, seed):
        """全体有效点的描述性直线+bootstrap均值拟合95%带，不是Spearman模型。"""
        x, y = (data.MMSE.to_numpy(float), data.SHAP_value.to_numpy(float))
        if len(x) < 3 or np.unique(x).size < 2:
            return None
        grid = np.linspace(x.min(), x.max(), 150)
        fit = np.polyval(np.polyfit(x, y, 1), grid)
        rng = np.random.default_rng(seed)
        predictions = []
        for _ in range(MMSE_N_BOOTSTRAP):
            ids = rng.integers(0, len(x), len(x))
            if np.unique(x[ids]).size >= 2:
                predictions.append(np.polyval(np.polyfit(x[ids], y[ids], 1), grid))
        if len(predictions) < 20:
            return (grid, fit, None, None)
        lo, hi = np.quantile(predictions, [0.025, 0.975], axis=0)
        return (grid, fit, lo, hi)

    def mmse_fmt_p(p):
        if not np.isfinite(p):
            return 'NA'
        return f'{p:.2e}' if p < 0.001 else f'{p:.4f}'

    def mmse_plot_scatter(job, row, seed):
        data = job['data']
        fig, ax = plt.subplots(figsize=(9.5, 7.5))
        for diagnosis in ['NC', 'MCI', 'AD']:
            group = data[data.diagnosis.eq(diagnosis)]
            if len(group):
                ax.scatter(group.MMSE, group.SHAP_value, s=52, alpha=0.78, color=MMSE_GROUP_COLORS[diagnosis], edgecolors=MMSE_EDGE_COLOR, linewidths=0.25, label=f'{diagnosis} (n={len(group)})', zorder=3)
        band = mmse_linear_fit_band(data, seed)
        if band is not None:
            x, fit, lo, hi = band
            if lo is not None:
                ax.fill_between(x, lo, hi, color=MMSE_BAND_COLOR, alpha=0.2, linewidth=0, zorder=1)
            ax.plot(x, fit, color=MMSE_LINE_COLOR, linewidth=2.3, zorder=2)
        if not len(data):
            ax.text(0.5, 0.5, 'No valid MMSE–SHAP pairs', transform=ax.transAxes, ha='center')
        ax.axhline(0, color='#909291', linewidth=0.8, linestyle='--', alpha=0.65)
        text = f"n = {row['n']}\nSpearman ρ = {row['rho']:.3f}\nP = {mmse_fmt_p(row['p'])}\nFDR q = {mmse_fmt_p(row['q'])}"
        if not np.isfinite(row['rho']):
            text = f"n = {row['n']}\nCorrelation unavailable"
        ax.text(0.03, 0.97, text, transform=ax.transAxes, ha='left', va='top', fontsize=13, bbox=dict(facecolor='white', edgecolor='none', alpha=0.85), zorder=5)
        ax.set_xlabel('MMSE', fontsize=16)
        ax.set_ylabel('SHAP value (positive-class log odds)', fontsize=16)
        ax.set_title(f"{job['task']}: SHAP rank {job['rank']}\n{job['feature']}", fontsize=14, weight='bold')
        ax.tick_params(axis='both', labelsize=13)
        if len(data):
            ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=12, frameon=False)
        ax.grid(alpha=0.12)
        ax.spines[['top', 'right']].set_visible(False)
        fig.tight_layout()
        if MMSE_SAVE_FIGURES:
            for suffix in ['png', 'pdf']:
                fig.savefig(job['output'] / f"rank_{job['rank']:02d}_SHAP_MMSE.{suffix}", dpi=300, bbox_inches='tight')
        if MMSE_SHOW_FIGURES:
            plt.show()
        plt.close(fig)

    def run_mmse_analysis(clinical):
        if MMSE_TOP_N < 1 or MMSE_N_PERMUTATIONS < 1 or MMSE_N_BOOTSTRAP < 20:
            raise ValueError('TOP_N>=1，N_PERMUTATIONS>=1，N_BOOTSTRAP>=20。')
        jobs = []
        for task, pos, neg in TASKS:
            jobs.extend(mmse_prepare_task(task, inv_label_map[pos], inv_label_map[neg], clinical))
        overall, within = ([], [])
        for i, job in enumerate(jobs):
            data = job['data']
            rho, p, status = mmse_spearman_test(data.MMSE, data.SHAP_value, MMSE_RANDOM_STATE + i)
            overall.append(dict(task=job['task'], rank=job['rank'], feature=job['feature'], n=len(data), n_shap_subjects=job['n_shap_subjects'], n_excluded=job['n_excluded'], rho=rho, p=p, status=status))
            for diagnosis in [job['negative'], job['positive']]:
                group = data[data.diagnosis.eq(diagnosis)]
                rho, p, status = mmse_spearman_test(group.MMSE, group.SHAP_value, MMSE_RANDOM_STATE + 1000 + i * 10 + ['NC', 'MCI', 'AD'].index(diagnosis))
                within.append(dict(task=job['task'], rank=job['rank'], feature=job['feature'], diagnosis=diagnosis, n=len(group), rho=rho, p=p, status=status))
        overall = pd.DataFrame(overall)
        within = pd.DataFrame(within)
        overall['q'] = mmse_bh_fdr(overall['p'])
        within['q'] = mmse_bh_fdr(within['p'])
        output = OUTPUT_DIR / 'SHAP_MMSE_summary'
        output.mkdir(parents=True, exist_ok=True)
        overall.to_csv(output / 'pooled_correlations.csv', index=False, encoding='utf-8-sig')
        within.to_csv(output / 'within_diagnosis_correlations.csv', index=False, encoding='utf-8-sig')
        print('\n===== 三任务：排名靠前特征的有符号SHAP与MMSE =====')
        print(overall.to_string(index=False))
        print('\n===== 同一诊断组内相关（探索性） =====')
        print(within.to_string(index=False))
        for i, job in enumerate(jobs):
            mmse_plot_scatter(job, overall.iloc[i].to_dict(), MMSE_RANDOM_STATE + 2000 + i)
        print('\n分析完成。默认每任务1张散点图，共3张；原有图像不覆盖。')
        print('总体相关可能包含诊断组间差异；组内样本少/评分范围窄时rho可能不稳定。')
        print('相关为探索性临床一致性分析，不代表因果或未来认知下降预测。')
        print('输出目录：', output)

    def redraw_saved_figures():
        """只读取已有结果重绘：测试评价图、特征重要性B图、14脑区贡献D图。"""
        results = []
        for task, pos, neg in TASKS:
            folder = OUTPUT_DIR / task.replace(' ', '_')
            prediction = pd.read_csv(folder / 'test_predictions.csv')
            y = prediction['y_true'].to_numpy(dtype=int)
            probability = prediction['stacking_probability'].to_numpy(dtype=float)
            results.append(dict(task=task, positive_name=inv_label_map[pos],
                                negative_name=inv_label_map[neg], y_test=y,
                                probability=probability,
                                metrics=calculate_metrics(y, probability)))
            shap_folder = folder / 'shap'
            candidate_table = pd.read_csv(shap_folder / 'shap_candidate_features.csv')
            subject_values = pd.read_csv(shap_folder / 'shap_values_by_subject.csv')
            candidate = []
            labels = []
            for row in candidate_table.itertuples(index=False):
                if row.modality not in MODALITY_KEYS:
                    raise ValueError(f'无法识别模态：{row.modality}')
                label = f'{row.modality}: {row.feature}'
                if label not in subject_values.columns:
                    raise ValueError(f'{task}保存的SHAP表缺少特征：{label}')
                candidate.append(dict(modality_index=MODALITY_KEYS.index(row.modality),
                                      raw_name=str(row.feature)))
                labels.append(label)
            values = subject_values[labels].to_numpy(dtype=float)
            shap_print_cingulate_ranking(values, candidate, task, shap_folder)
            shap_plot_regions(values, candidate, labels,
                              shap_folder / 'figure_B_regional_SHAP', task)
        if COMPARISON_ENABLED:
            finalize_comparisons()
        print('已更新原图及有已保存预测的模型比较图。')
        plot_results(results)


    # ==================== 新增：完整Stacking评分与MMSE ====================
    def score_mmse_require_statsmodels():
        try:
            import statsmodels.api as sm
        except ImportError as exc:
            raise ImportError('新增HC3回归需要statsmodels，请运行：pip install statsmodels') from exc
        return sm


    def score_mmse_prepare(task, pos, neg, clinical):
        """读取全部独立测试患者；评分为LR完整输出，不是某项SHAP或Top10之和。"""
        from scipy.special import expit
        folder = OUTPUT_DIR / task.replace(' ', '_')
        prediction = mmse_check_ids(mmse_read_table(folder / 'test_predictions.csv'), 'subject_id', task+'测试预测表')
        required = ['diagnosis', 'stacking_probability']
        if any(c not in prediction for c in required):
            raise ValueError(f'{task}测试预测表缺少：{required}')
        if not prediction.diagnosis.isin([inv_label_map[pos], inv_label_map[neg]]).all():
            raise ValueError(f'{task}预测表的诊断不符合任务。')
        probability = pd.to_numeric(prediction.stacking_probability, errors='raise').to_numpy(float)
        if not np.isfinite(probability).all() or np.any((probability < 0) | (probability > 1)):
            raise ValueError(f'{task}测试概率无效。')
        source = 'meta.decision_function'
        if 'stacking_score_log_odds' in prediction:
            score = pd.to_numeric(prediction.stacking_score_log_odds, errors='raise').to_numpy(float)
        else:
            # 兼容本次上传代码以前生成的结果，优先恢复未截断的原LR log-odds。
            shap_path = folder / 'shap' / 'shap_values_by_subject.csv'
            score = None
            if shap_path.is_file():
                old = mmse_check_ids(mmse_read_table(shap_path), 'subject_id', task+'既有SHAP表')
                if 'prediction_log_odds' in old:
                    linked = prediction[['subject_id']].merge(old[['subject_id','prediction_log_odds']],
                        on='subject_id', how='left', validate='one_to_one')
                    recovered = pd.to_numeric(linked.prediction_log_odds, errors='coerce').to_numpy(float)
                    if np.isfinite(recovered).all():
                        score, source = recovered, 'saved prediction_log_odds'
            if score is None:
                if np.any((probability <= 0) | (probability >= 1)):
                    raise ValueError(f'{task}旧概率含0/1且无法恢复全部原LR评分，请完整重新运行；不人为截断评分。')
                score = np.log(probability)-np.log1p(-probability)
                source = 'logit of saved stacking probability'
        if not np.isfinite(score).all() or not np.allclose(expit(score), probability, atol=1e-7, rtol=1e-7):
            raise ValueError(f'{task}完整评分与原测试概率不一致，可能混用了不同运行的文件。')
        prediction['stacking_score'] = score
        # 验证这些记录确实属于该任务原划分的独立测试集。
        split = mmse_check_ids(mmse_read_table(folder/'patient_split.csv'), 'subject_id', task+'患者划分表')
        check = prediction[['subject_id']].merge(split[['subject_id','subset']], on='subject_id',
            how='left', validate='one_to_one')
        if not check['subset'].eq('test').all():
            raise ValueError(f'{task}含非独立测试患者或无法匹配到原划分表。')
        merged = prediction.merge(clinical, on='subject_id', how='left', validate='one_to_one')
        valid = np.isfinite(merged.MMSE) & np.isfinite(merged.stacking_score)
        output = folder/'score_MMSE'
        output.mkdir(parents=True, exist_ok=True)
        save_csv(merged.loc[~valid], output/'excluded_pairs.csv')
        data = merged.loc[valid].copy()
        save_csv(data, output/'whole_model_score_MMSE_data.csv')
        return dict(task=task, pos=pos, neg=neg, data=data, output=output,
                    n_test=len(prediction), n_excluded=int((~valid).sum()), score_source=source)


    def score_mmse_fit_hc3(data, task, level, diagnostic_group='all'):
        """标准化MMSE ~ 标准化评分 + 协变量；中心/诊断均作为分类变量。"""
        sm = score_mmse_require_statsmodels()
        covariates = [] if level == 'unadjusted' else ['age','sex','center']
        if level == 'diagnosis_adjusted':
            covariates += ['diagnosis']
        row = dict(task=task, level=level, diagnostic_group=diagnostic_group,
                   n_input=len(data), n=0, n_excluded_covariates=0,
                   beta_standardized=np.nan, SE_HC3=np.nan, CI_low=np.nan, CI_high=np.nan,
                   p=np.nan, status='not_fitted', requested_covariates=','.join(covariates))
        missing = [c for c in ['MMSE','stacking_score']+covariates if c not in data]
        if missing:
            row['status'] = 'missing_columns:'+','.join(missing)
            return row
        frame = data[['subject_id','MMSE','stacking_score']+covariates].copy()
        numeric_cols = ['MMSE','stacking_score']+[c for c in ['age','sex'] if c in covariates]
        for col in numeric_cols:
            frame[col] = pd.to_numeric(frame[col], errors='coerce')
            frame.loc[~np.isfinite(frame[col]),col] = np.nan
        if 'sex' in covariates:
            frame.loc[~frame.sex.isin([0,1]),'sex'] = np.nan
        for col in ['center','diagnosis']:
            if col in covariates:
                frame[col] = frame[col].astype('string').str.strip().replace('',pd.NA)
        frame = frame.dropna().reset_index(drop=True)
        row['n'],row['n_excluded_covariates'] = len(frame),len(data)-len(frame)
        if len(frame)<5 or frame.MMSE.nunique()<2 or frame.stacking_score.nunique()<2:
            row['status']='too_few_samples_or_constant'
            return row
        y = (frame.MMSE-frame.MMSE.mean())/frame.MMSE.std(ddof=0)
        design = pd.DataFrame({'const':np.ones(len(frame)),
            'score_z':(frame.stacking_score-frame.stacking_score.mean())/frame.stacking_score.std(ddof=0)})
        for col in ['age','sex']:
            if col in covariates and frame[col].nunique()>1:
                design[col]=(frame[col]-frame[col].mean())/frame[col].std(ddof=0)
        for col in ['center','diagnosis']:
            if col in covariates and frame[col].nunique()>1:
                dummy = pd.get_dummies(frame[col], prefix=col, drop_first=True, dtype=float)
                design = pd.concat([design,dummy],axis=1)
        row['design_columns']=','.join(design.columns)
        if len(frame)<=design.shape[1]+2:
            row['status']='insufficient_residual_degrees_of_freedom'
            return row
        if np.linalg.matrix_rank(design.to_numpy(float))<design.shape[1]:
            row['status']='rank_deficient_design'
            return row
        fit = sm.OLS(y,design).fit(cov_type='HC3',use_t=True)
        if not np.isfinite(fit.bse['score_z']) or not np.isfinite(fit.pvalues['score_z']):
            row['status']='HC3_inference_unavailable'
            return row
        ci = fit.conf_int().loc['score_z']
        row.update(beta_standardized=float(fit.params['score_z']),SE_HC3=float(fit.bse['score_z']),
            CI_low=float(ci.iloc[0]),CI_high=float(ci.iloc[1]),p=float(fit.pvalues['score_z']),
            status='ok',covariance='HC3',use_t=True)
        return row


    def score_mmse_plot(job, row, seed):
        data = job['data']
        fig,ax=plt.subplots(figsize=(9.5,7.5))
        for diagnosis in ['NC','MCI','AD']:
            group=data[data.diagnosis.eq(diagnosis)]
            if len(group):
                ax.scatter(group.MMSE,group.stacking_score,s=52,alpha=.78,
                    color=MMSE_GROUP_COLORS[diagnosis],edgecolors=MMSE_EDGE_COLOR,linewidths=.25,
                    label=f'{diagnosis} (n={len(group)})',zorder=3)
        # 仅复用原描述性拟合带计算；此处纵轴是真实完整模型评分。
        band=mmse_linear_fit_band(data.rename(columns={'stacking_score':'SHAP_value'}),seed)
        if band is not None:
            x,fit,lo,hi=band
            if lo is not None:
                ax.fill_between(x,lo,hi,color=MMSE_BAND_COLOR,alpha=.20,linewidth=0,zorder=1)
            ax.plot(x,fit,color=MMSE_LINE_COLOR,linewidth=2.3,zorder=2)
        text=(f'n = {row["n"]}\nSpearman ρ = {row["rho"]:.3f}\n'
              f'P = {mmse_fmt_p(row["p"])}\nFDR q = {mmse_fmt_p(row["q"])}')
        if not np.isfinite(row['rho']):
            text=f'n = {row["n"]}\nCorrelation unavailable'
        # 标注放在上方较空的一侧，减少遮挡真实散点。
        anchor,align=.03,'left'
        if len(data):
            xx=data.MMSE.to_numpy(float); yy=data.stacking_score.to_numpy(float)
            nx=(xx-xx.min())/max(float(np.ptp(xx)),1e-12)
            ny=(yy-yy.min())/max(float(np.ptp(yy)),1e-12)
            if np.count_nonzero((nx>.60)&(ny>.65))<np.count_nonzero((nx<.40)&(ny>.65)):
                anchor,align=.97,'right'
        ax.text(anchor,.97,text,transform=ax.transAxes,ha=align,va='top',fontsize=13,
            bbox=dict(facecolor='white',edgecolor='none',alpha=.85),zorder=5)
        ax.set_xlabel('MMSE',fontsize=16)
        ax.set_ylabel('Whole-model Stacking score (log odds)',fontsize=16)
        ax.set_title(f'{job["task"]}: whole-model score vs MMSE',fontsize=14,weight='bold')
        ax.tick_params(axis='both',labelsize=13)
        if len(data):
            ax.legend(loc='upper center',bbox_to_anchor=(.5,-.16),ncol=2,fontsize=12,frameon=False)
        ax.grid(alpha=.12)
        ax.spines['top'].set_visible(False);ax.spines['right'].set_visible(False)
        fig.tight_layout()
        if MMSE_SAVE_FIGURES:
            for suffix in ['png','pdf']:
                fig.savefig(job['output']/f'whole_model_score_MMSE.{suffix}',dpi=300,bbox_inches='tight')
        if MMSE_SHOW_FIGURES:
            plt.show()
        plt.close(fig)


    def run_score_mmse_analysis(clinical):
        """保留Top1分析，另行新增完整评分的总体/组内相关和HC3调整结果。"""
        score_mmse_require_statsmodels()
        jobs=[score_mmse_prepare(task,pos,neg,clinical) for task,pos,neg in TASKS]
        pooled,within,regressions=[],[],[]
        for i,job in enumerate(jobs):
            data=job['data']
            rho,p,status=mmse_spearman_test(data.MMSE,data.stacking_score,MMSE_RANDOM_STATE+5000+i)
            pooled.append(dict(task=job['task'],n=len(data),n_test=job['n_test'],
                n_excluded=job['n_excluded'],rho=rho,p=p,status=status,score_source=job['score_source']))
            for diagnosis in [inv_label_map[job['neg']],inv_label_map[job['pos']]]:
                group=data[data.diagnosis.eq(diagnosis)]
                rho,p,status=mmse_spearman_test(group.MMSE,group.stacking_score,
                    MMSE_RANDOM_STATE+6000+i*10+['NC','MCI','AD'].index(diagnosis))
                within.append(dict(task=job['task'],diagnosis=diagnosis,n=len(group),rho=rho,p=p,status=status))
            for level in ['unadjusted','age_sex_center','diagnosis_adjusted']:
                regressions.append(score_mmse_fit_hc3(data,job['task'],level))
            if data.diagnosis.eq('MCI').any():
                regressions.append(score_mmse_fit_hc3(data[data.diagnosis.eq('MCI')],
                    job['task'],'age_sex_center',diagnostic_group='MCI'))
        pooled,within,regressions=pd.DataFrame(pooled),pd.DataFrame(within),pd.DataFrame(regressions)
        pooled['q']=mmse_bh_fdr(pooled['p'])
        within['q']=mmse_bh_fdr(within['p'])
        regressions['q']=np.nan
        # 每个分析层级一个检验族，不与原Top1检验混在一起。
        for _,positions in regressions.groupby(['level','diagnostic_group'],sort=False).groups.items():
            regressions.loc[positions,'q']=mmse_bh_fdr(regressions.loc[positions,'p'])
        output=OUTPUT_DIR/'Stacking_score_MMSE_summary'
        output.mkdir(parents=True,exist_ok=True)
        save_csv(pooled,output/'whole_score_pooled_correlations.csv')
        save_csv(within,output/'whole_score_within_diagnosis_correlations.csv')
        save_csv(regressions,output/'whole_score_HC3_adjusted_regressions.csv')
        training_config=OUTPUT_DIR/'config.json'
        use_covariates=USE_COVARIATES
        if training_config.is_file():
            use_covariates=json.loads(training_config.read_text(encoding='utf-8')).get('use_covariates',use_covariates)
        description='multimodal plus age/sex composite score' if use_covariates else 'multimodal imaging-only score'
        (output/'score_analysis_config.json').write_text(json.dumps(dict(
            score_definition=description,sample_scope='all independent test patients with valid MMSE',
            dependent_variable='z(MMSE)',main_predictor='z(full LR log-odds)',
            adjusted_covariates=['age','sex','center'],further_adjustment='diagnosis',
            covariance='HC3',use_t=True,notes='No outer CV added; separate task scores are not pooled.',
            fdr_families='pooled Spearman; within-diagnosis Spearman; each regression level separately'),
            ensure_ascii=False,indent=2),encoding='utf-8')
        print('\n===== 完整Stacking评分与MMSE：总体Spearman =====')
        print(pooled.to_string(index=False))
        print('\n===== 完整Stacking评分与MMSE：诊断组内Spearman =====')
        print(within.to_string(index=False))
        print('\n===== 完整评分与MMSE：标准化回归、HC3稳健标准误 =====')
        print(regressions.to_string(index=False))
        print('评分定义：',description)
        print('散点图为未经调整的描述性关系；协变量调整后的beta/CI/P/q另见回归表。')
        for i,job in enumerate(jobs):
            score_mmse_plot(job,pooled.iloc[i].to_dict(),MMSE_RANDOM_STATE+7000+i)
        print('新增完整评分相关分析输出：',output)


    def shap_rank_candidates(models, feature_names):
        """返回最终模型的全部入选影像列，保持原始列序，不按筛选系数截断。"""
        candidates, audit = [], []
        for m, key in enumerate(MODALITY_KEYS):
            selector = models[key].named_steps['select']
            support = np.asarray(selector.get_support(), dtype=bool)
            if len(support) != len(feature_names[m]):
                raise ValueError(f'{key}筛选掩码与原始特征名称不一致。')
            coef = np.abs(selector.estimator_.coef_[0])
            for j in np.flatnonzero(support):
                candidates.append(dict(modality_index=m, feature_index=int(j),
                    name=f'{key}: {feature_names[m][j]}', raw_name=str(feature_names[m][j]),
                    selected_folds=1, selected_in_final=True))
                audit.append(dict(modality=key, feature=str(feature_names[m][j]),
                    feature_index=int(j), selected_in_final=True,
                    selection_source='all_final_selected_features_no_coefficient_ranking',
                    elasticnet_abs_coefficient_for_audit_only=float(coef[j])))
        return candidates, pd.DataFrame(audit)


    def permutation_shap_paths(predict, reference, patient, permutations, seed):
        """单参考、逐特征的Monte Carlo Shapley估计；每轮包含正向和逆向路径。

        不使用isclose决定特征是否变化，避免微小但有效变化被跳过。
        每条完整路径的边际贡献望远镜相消；采样近似影响分配精度，不应破坏可加性。
        predict接收二维数组，返回一维模型输出。
        """
        reference = np.asarray(reference, dtype=float)
        patient = np.asarray(patient, dtype=float)
        if reference.shape != patient.shape or reference.ndim != 1:
            raise ValueError('参考与患者特征向量形状不匹配。')
        if permutations < 1:
            raise ValueError('置换轮数必须为正整数。')
        same = (reference == patient) | (np.isnan(reference) & np.isnan(patient))
        active = np.flatnonzero(~same)
        endpoints = np.asarray(predict(np.stack([reference, patient])), dtype=float)
        if endpoints.shape != (2,) or not np.isfinite(endpoints).all():
            raise ValueError('SHAP预测函数端点输出异常。')
        samples = np.zeros((permutations, len(reference)), dtype=float)
        rng = np.random.default_rng(seed)
        for repeat in range(permutations):
            order = rng.permutation(active)
            for path in (order, order[::-1]):
                state = reference.copy()
                previous = endpoints[0]
                for first in range(0, len(path), SHAP_BATCH_SIZE):
                    indices = path[first:first + SHAP_BATCH_SIZE]
                    states = np.empty((len(indices), len(reference)), dtype=float)
                    for k, column in enumerate(indices):
                        state[column] = patient[column]
                        states[k] = state
                    predictions = np.asarray(predict(states), dtype=float).reshape(-1)
                    if len(predictions) != len(indices) or not np.isfinite(predictions).all():
                        raise ValueError('SHAP路径预测异常。')
                    samples[repeat, indices] += np.diff(np.r_[previous, predictions]) / 2
                    previous = predictions[-1]
        phi = samples.mean(axis=0)
        se = samples.std(axis=0, ddof=1) / np.sqrt(permutations) if permutations > 1 else np.full(len(phi), np.nan)
        error = abs(endpoints[0] + phi.sum() - endpoints[1])
        return phi, se, float(endpoints[0]), float(endpoints[1]), float(error)


    def run_shap_extension(task, models, meta, Xtrain, cov_train, Xtest, cov_test,
                           ytest, test_metadata, feature_names, test_probs, seed, outfolder):
        """全部入选特征对完整Stacking log-odds的逐项置换SHAP。

        本模型的LR logit = 截距 + sum(beta_m * SVM_m概率) + 协变量项。
        单参考替换下，Shapley线性性保证：某影像特征的完整模型SHAP
        等于其所属SVM概率SHAP乘以元LR的对应系数。这是同一预测函数的
        精确代数分解，而非用筛选系数替代SHAP；不同模态没有logit交互项。
        """
        from scipy.special import expit
        import hashlib
        folder = Path(outfolder) / 'shap'
        folder.mkdir(parents=True, exist_ok=True)
        checkpoints = folder / 'individual_shap_checkpoints'
        checkpoints.mkdir(exist_ok=True)
        if SHAP_BATCH_SIZE < 1 or SHAP_PERMUTATIONS < 1:
            raise ValueError('SHAP_BATCH_SIZE和SHAP_PERMUTATIONS必须>=1。')
        candidates, candidate_table = shap_rank_candidates(models, feature_names)
        save_csv(candidate_table, folder / 'shap_candidate_features.csv')
        names = [q['name'] for q in candidates]
        n_image = len(names)
        if USE_COVARIATES:
            names += ['Covariate: Age', 'Covariate: Sex']
        if not names:
            raise ValueError(f'{task}模型没有可解释的输入。')
        reference_raw = [shap_col_median(x) for x in Xtrain]
        reference_cov = shap_col_median(cov_train)
        locations = [np.array([q['feature_index'] for q in candidates if q['modality_index'] == m], dtype=int)
                     for m in range(3)]
        positions = [np.array([j for j, q in enumerate(candidates) if q['modality_index'] == m], dtype=int)
                     for m in range(3)]
        feature_values = np.empty((len(ytest), len(names)), dtype=float)
        train_values = []
        for j, q in enumerate(candidates):
            m, k = q['modality_index'], q['feature_index']
            feature_values[:, j] = Xtest[m][:, k]
            train_values.append(np.asarray(Xtrain[m][:, k], dtype=float))
        if USE_COVARIATES:
            feature_values[:, n_image:] = cov_test
            train_values += [cov_train[:, 0], cov_train[:, 1]]
        if len(test_metadata) != len(ytest) or len(test_probs) != len(ytest):
            raise ValueError('患者、标签、预测概率人数不一致。')
        if test_metadata.subject_id.astype(str).duplicated().any():
            raise ValueError('SHAP测试患者编号重复。')
        lr = meta.named_steps['lr']
        beta = np.asarray(lr.coef_, float)
        if beta.shape != (1, 5 if USE_COVARIATES else 3):
            raise ValueError('此SHAP实现要求二分类LR，输入为三个概率及可选的年龄、性别。')
        beta = beta[0]
        meta_pre = meta.named_steps['preprocess']
        ref_prob = np.array([positive_probability(models[key], reference_raw[m][None, :])[0]
                             for m, key in enumerate(MODALITY_KEYS)])
        ref_z = combine_meta(ref_prob[None, :], reference_cov[None, :])
        ref_transformed = np.asarray(meta_pre.transform(ref_z), float)[0]
        test_base = np.column_stack([positive_probability(models[key], Xtest[m])
                                    for m, key in enumerate(MODALITY_KEYS)])
        ztest = combine_meta(test_base, cov_test)
        transformed = np.asarray(meta_pre.transform(ztest), float)
        # 必须确认概率列未被混合或转换，协变量转换保持原代码的逐列仿射处理。
        if not np.allclose(ref_transformed[:3], ref_prob, atol=1e-12, rtol=0) or not np.allclose(
                transformed[:, :3], test_base, atol=1e-12, rtol=0):
            raise ValueError('元模型预处理改变了概率列，不能使用当前SHAP代数分解。')
        actual = np.asarray(meta.decision_function(ztest), float).reshape(-1)
        reference_logit = float(meta.decision_function(ref_z)[0])
        additive = float(lr.intercept_[0]) + transformed @ beta
        if not np.allclose(actual, additive, atol=1e-10, rtol=1e-10):
            raise AssertionError('元LR不是预期的线性log-odds预测函数。')
        if not np.allclose(expit(actual), test_probs, atol=1e-7, rtol=1e-7):
            raise AssertionError('SHAP使用的模型与本次测试预测不一致。')
        # 第二层五个输入本身的精确线性SHAP，与原始影像特征的逐项SHAP分别报告。
        meta_values = (transformed - ref_transformed) * beta
        meta_names = [f'{key}_probability' for key in MODALITY_KEYS]
        if USE_COVARIATES:
            meta_names += ['age', 'sex']
        meta_table = pd.DataFrame(dict(feature=meta_names,
            mean_abs_shap=np.abs(meta_values).mean(axis=0), mean_signed_shap=meta_values.mean(axis=0)))
        meta_table = meta_table.sort_values('mean_abs_shap', ascending=False, kind='stable').reset_index(drop=True)
        meta_table.insert(0, 'rank', np.arange(1, len(meta_table)+1))
        save_csv(meta_table, folder / 'meta_input_SHAP_importance.csv')
        save_csv(pd.concat([test_metadata[['subject_id']].reset_index(drop=True),
            pd.DataFrame(meta_values, columns=meta_names)], axis=1), folder / 'meta_input_SHAP_by_subject.csv')

        def modality_predictor(m):
            def predict(selected):
                selected = np.atleast_2d(np.asarray(selected, float))
                output = []
                for first in range(0, len(selected), SHAP_BATCH_SIZE):
                    block = selected[first:first+SHAP_BATCH_SIZE]
                    raw = np.tile(reference_raw[m], (len(block), 1))
                    raw[:, locations[m]] = block
                    output.append(positive_probability(models[MODALITY_KEYS[m]], raw))
                return np.concatenate(output) if output else np.empty(0)
            return predict
        predictors = [modality_predictor(m) for m in range(3)]
        # 全部入选列恢复后必须重建所有患者的SVM输出，而非只抽查几个患者。
        for m in range(3):
            rebuilt = predictors[m](feature_values[:, positions[m]])
            if not np.allclose(rebuilt, test_base[:, m], atol=1e-7, rtol=1e-7):
                raise AssertionError(f'{task}/{MODALITY_KEYS[m]}全部入选列未能重建原SVM预测。')
        version = 'full_feature_exact_equality_antithetic_v1'
        def canonical(value):
            # 对重载前后的对象采用同一数值表示，避免pickle的共享引用影响指纹。
            if isinstance(value, np.ndarray):
                if value.dtype.hasobject:
                    return ['object_array', list(value.shape), canonical(value.tolist())]
                array = np.ascontiguousarray(value)
                return ['array', array.dtype.str, list(array.shape), hashlib.sha256(array.tobytes()).hexdigest()]
            if isinstance(value, np.generic):
                return canonical(value.item())
            if isinstance(value, dict):
                return {str(k): canonical(v) for k, v in sorted(value.items(), key=lambda item:str(item[0]))}
            if isinstance(value, (list, tuple)):
                return [canonical(v) for v in value]
            if isinstance(value, (str, int, float, bool)) or value is None:
                return value
            if hasattr(value, '__dict__'):
                return {'class': type(value).__module__+'.'+type(value).__qualname__, 'state': canonical(vars(value))}
            return str(value)
        signature = canonical((version, models, meta, reference_raw, reference_cov,
            feature_values, names, test_metadata.subject_id.astype(str).tolist(),
            SHAP_PERMUTATIONS, SHAP_SEED, seed, sklearn.__version__))
        fingerprint = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
        metadata = dict(task=task, algorithm=version, fingerprint=fingerprint,
            explanation='all final-selected original imaging features -> three SVMs -> fitted LR log-odds',
            scope='all independent test subjects; no feature cap or coefficient pre-ranking',
            reference='single synthetic training-column median vector; not a healthy-person reference',
            estimation='Monte Carlo permutation Shapley with forward/reverse pairs; every feature separately',
            decomposition='Shapley linearity: final image SHAP = fitted meta LR probability coefficient * SVM probability SHAP',
            n_imaging_features=n_image, n_covariates=2 if USE_COVARIATES else 0,
            n_test=len(ytest), selected_by_modality={k:len(locations[m]) for m,k in enumerate(MODALITY_KEYS)},
            permutation_pairs=SHAP_PERMUTATIONS, tolerance_warning=SHAP_ADDITIVITY_WARN,
            tolerance_error=SHAP_ADDITIVITY_ERROR, covariance_handling='fixed-reference replacement; dependencies not modeled',
            stage_rankings='SVM probability rankings, final stacking imaging rankings, and five meta-input rankings are separate')
        (folder/'full_SHAP_method.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
        print(f'\n[全部入选特征SHAP] {task}: {n_image}项影像特征，{len(ytest)}位测试患者；无候选截断。', flush=True)
        for m, key in enumerate(MODALITY_KEYS):
            print(f'  {key}: {len(locations[m])}项；元LR概率系数={beta[m]:.6g}', flush=True)

        def explain_one(i, permutations, random_seed):
            phi, phi_se, stage_phi = np.zeros(len(names)), np.zeros(len(names)), np.zeros(n_image)
            for m in range(3):
                base_selected = reference_raw[m][locations[m]]
                patient_selected = feature_values[i, positions[m]]
                p, se, base, target, error = permutation_shap_paths(
                    predictors[m], base_selected, patient_selected, permutations, random_seed+m*100003)
                if error > SHAP_ADDITIVITY_ERROR or not np.isfinite(error):
                    raise AssertionError(f'{task}患者{i}/{MODALITY_KEYS[m]}路径重建异常：{error:.6g}')
                stage_phi[positions[m]] = p
                phi[positions[m]] = beta[m] * p
                phi_se[positions[m]] = abs(beta[m]) * se
            if USE_COVARIATES:
                phi[n_image:] = meta_values[i, 3:]
            error = abs(reference_logit + phi.sum() - actual[i])
            if not np.isfinite(phi).all() or not np.isfinite(error) or error > SHAP_ADDITIVITY_ERROR:
                raise AssertionError(f'{task}患者{i}完整模型SHAP重建异常：{error:.6g}；不保存伪造贡献。')
            if error > SHAP_ADDITIVITY_WARN:
                warnings.warn(f'{task}患者{i}SHAP数值重建误差{error:.6g}，已记录，未修正贡献值。')
            return phi, phi_se, stage_phi, error

        values, errors, stage_values, records = [], [], [], []
        for i in range(len(ytest)):
            sid = str(test_metadata.iloc[i]['subject_id'])
            checkpoint = checkpoints / (hashlib.sha256(sid.encode()).hexdigest()[:20] + '.npz')
            cached = False
            if SHAP_RESUME and checkpoint.is_file():
                with np.load(checkpoint, allow_pickle=False) as c:
                    if str(c['fingerprint']) == fingerprint and str(c['subject_id']) == sid:
                        phi, se, stage_phi = c['shap_values'], c['shap_se'], c['svm_probability_shap']
                        error = abs(reference_logit + phi.sum() - actual[i])
                        cached = (phi.shape == (len(names),) and se.shape == (len(names),)
                            and stage_phi.shape == (n_image,) and np.isfinite(phi).all()
                            and np.isfinite(stage_phi).all() and error <= SHAP_ADDITIVITY_ERROR)
            if not cached:
                phi, se, stage_phi, error = explain_one(i, SHAP_PERMUTATIONS, SHAP_SEED+seed+i*997)
                temp = checkpoint.with_suffix('.tmp.npz')
                np.savez_compressed(temp, fingerprint=fingerprint, subject_id=sid,
                    features=np.asarray(names, dtype=str), shap_values=phi, shap_se=se,
                    svm_probability_shap=stage_phi, reference=reference_logit,
                    prediction=actual[i], error=error)
                temp.replace(checkpoint)
            values.append(phi); errors.append(se); stage_values.append(stage_phi)
            records.append(dict(subject_id=sid, original_test_index=i, y_true=int(ytest[i]),
                positive_probability=float(test_probs[i]), baseline_log_odds=reference_logit,
                prediction_log_odds=float(actual[i]), reconstruction_error=error,
                checkpoint_reused=cached))
            if i == 0 or (i+1)%5 == 0 or i+1 == len(ytest):
                print(f'  {task}: {i+1}/{len(ytest)}；重建误差={error:.3g}', flush=True)
        values, errors, stage_values = np.asarray(values), np.asarray(errors), np.asarray(stage_values)
        subjects = pd.DataFrame(records)
        save_csv(subjects, folder/'shap_explained_subjects.csv')
        save_csv(pd.concat([subjects, pd.DataFrame(values, columns=names)], axis=1), folder/'shap_values_by_subject.csv')
        save_csv(pd.concat([subjects[['subject_id']], pd.DataFrame(errors, columns=names)], axis=1), folder/'shap_MC_standard_errors_by_subject.csv')
        importance = pd.DataFrame(dict(feature=names, mean_abs_shap=np.abs(values).mean(axis=0), mean_signed_shap=values.mean(axis=0)))
        mask = importance.feature.map(shap_is_individual_imaging_feature)
        ranking = importance.loc[mask].sort_values('mean_abs_shap', ascending=False, kind='stable').reset_index(drop=True)
        ranking.insert(0, 'rank', np.arange(1, len(ranking)+1))
        if len(ranking) != n_image or set(ranking.feature) != set(names[:n_image]):
            raise AssertionError('全部入选影像特征未完整进入最终排名。')
        save_csv(ranking, folder/'shap_feature_importance.csv')
        save_csv(importance, folder/'shap_all_contributions_unranked.csv')
        save_csv(importance.loc[~mask], folder/'shap_excluded_contributions_unranked.csv')
        for m, key in enumerate(MODALITY_KEYS):
            final_rank = ranking[ranking.feature.str.startswith(key+': ')].copy().reset_index(drop=True)
            final_rank['global_rank'] = final_rank['rank']
            final_rank['rank'] = np.arange(1, len(final_rank)+1)
            save_csv(final_rank, folder/f'{key}_final_model_feature_importance.csv')
            modal = pd.DataFrame(dict(feature=[names[j] for j in positions[m]],
                mean_abs_shap=np.abs(stage_values[:, positions[m]]).mean(axis=0),
                mean_signed_shap=stage_values[:, positions[m]].mean(axis=0)))
            modal = modal.sort_values('mean_abs_shap', ascending=False, kind='stable').reset_index(drop=True)
            modal.insert(0, 'rank', np.arange(1, len(modal)+1))
            save_csv(modal, folder/f'{key}_SVM_probability_feature_importance.csv')
        shap_plot_swarm(values, feature_values, names, train_values, folder/'figure_A_SHAP_beeswarm', task)
        shap_plot_regions(values, candidates, names, folder/'figure_B_regional_SHAP', task)
        shap_print_cingulate_ranking(values, candidates, task, folder)
        person, audit = shap_select_local_person(task, ytest, test_probs, test_metadata)
        phi, _, _, error = explain_one(person, SHAP_LOCAL_PERMUTATIONS, SHAP_SEED+seed+10000)
        sid = str(test_metadata.iloc[person]['subject_id'])
        audit.update(baseline_log_odds=reference_logit, baseline_probability=float(expit(reference_logit)),
            prediction_log_odds=float(actual[person]), sum_shap=float(phi.sum()), reconstruction_error=error,
            permutations=SHAP_LOCAL_PERMUTATIONS, n_individually_explained_imaging_features=n_image,
            reference=metadata['reference'], model='Three final pipelines -> fitted LR; all selected features')
        local = pd.DataFrame(dict(feature=names, shap_value=phi, abs_shap=np.abs(phi)))
        save_csv(local, folder/'shap_local_all_contributions.csv')
        local_rank = local.loc[local.feature.map(shap_is_individual_imaging_feature)].sort_values('abs_shap', ascending=False, kind='stable').reset_index(drop=True)
        local_rank.insert(0, 'rank', np.arange(1,len(local_rank)+1))
        save_csv(local_rank, folder/'shap_local_imaging_rank.csv')
        save_csv(pd.DataFrame([audit]), folder/'shap_local_case.csv')
        (folder/'shap_local_case.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding='utf-8')
        components = shap_local_components(phi, names, feature_values[person], train_values, reference_logit)
        save_csv(components, folder/'shap_local_contribution_accounting.csv')
        title = 'Representative positive prediction' if not audit['no_correct_positive_fallback'] else 'Individual prediction explanation'
        shap_plot_local(phi, names, folder/'figure_C_high_risk_patient', f'{title}: {task}',
            reference_logit, actual[person], sid, test_probs[person])
        print(f'[SHAP完成] {task}: 全部{n_image}项影像特征已排名；同时保存SVM阶段和LR输入排名。', flush=True)




    # 仅覆盖数据/输出路径和附加分析开关；保持原模型训练逻辑和参数网格。
    excel_path = str(DEVELOPMENT_EXCEL)
    DATA_ROOT = DEVELOPMENT_ROOT
    centers = list(DEVELOPMENT_CENTERS)
    OUTPUT_DIR = output_directory
    SHAP_ENABLED = False
    MMSE_ENABLED = False
    SCORE_MMSE_ENABLED = False
    SCORE_MMSE_ONLY = False
    COMPARISON_ENABLED = False
    COMPARISON_ONLY = False
    REDRAW_ONLY = False
    main()


def validate_adni(training_directory, output_directory):
    """下面内置外部验证实现；仅加载本次训练刚刚生成的模型。"""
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
    MODEL_ROOT = Path(r'example/project\result\10.23\result_1_full_SHAP_20261023')
    CLINICAL_CSV = Path(r'example/data\data_nii\ADNIMERGE_06May2025.csv')
    FEATURE_ROOT = Path(r'example/data\data_clean\ADNI\CG')
    OUTPUT_ROOT = Path(r'example/project\result\e4\CG_external_result')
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
        df = pd.read_csv(CLINICAL_CSV, dtype=str, keep_default_na=False, low_memory=False)
        required = ['PTID', 'VISCODE', 'DX', 'AGE', 'PTGENDER']
        if not set(required).issubset(df.columns):
            raise ValueError(f'临床表缺少列：{sorted(set(required)-set(df.columns))}')
        for col in required:
            df[col] = df[col].str.strip()
        # DX为当前访视诊断，不能用DX_bl替代随访诊断。
        df['diagnosis'] = df.DX.map(DX_MAP)
        df['sex'] = df.PTGENDER.map(encode_sex)
        # ADNIMERGE的AGE为基线年龄，随访用Years_bl累加；没有则使用Month。
        age = numeric(df.AGE)
        years = numeric(df['Years_bl']) if 'Years_bl' in df else pd.Series(np.nan, index=df.index)
        if 'Month' in df:
            years = years.fillna(numeric(df['Month']) / 12)
        years = years.mask(df.VISCODE.eq('bl'), 0.0)
        df['age'] = age + years
        blank = df.PTID.eq('') | df.VISCODE.eq('')
        if blank.any():
            raise ValueError('临床表PTID或VISCODE有空值，请先核实。')
        duplicate = df.duplicated(['PTID', 'VISCODE'], keep=False)
        if duplicate.any():
            save_csv(df.loc[duplicate], OUTPUT_ROOT / '临床重复键.csv')
            raise ValueError('临床表存在重复PTID+VISCODE，已导出，不能任意保留第一条。')
        return df.set_index(['PTID', 'VISCODE'], drop=False)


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
        cov = info[['age','sex']].to_numpy(dtype=float); cov[~np.isfinite(cov)] = np.nan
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
            print(task,'patients=',len(y),'AUC=',task_rows[-1]['AUC'])
        save_csv(pd.DataFrame(summary),OUTPUT_ROOT/'all_tasks_external_metrics.csv')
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



    MODEL_ROOT = training_directory
    CLINICAL_CSV = ADNI_CLINICAL
    FEATURE_ROOT = ADNI_FEATURE_ROOT
    OUTPUT_ROOT = output_directory
    COHORT_POLICY = EXTERNAL_POLICY
    VISCODE_ALIASES = dict(EXTERNAL_VISCODE_ALIASES)
    BOOTSTRAPS = EXTERNAL_BOOTSTRAPS
    DEVELOPMENT_COHORT_CONFIRMED_NO_ADNI = CONFIRMED_DEVELOPMENT_HAS_NO_ADNI
    DEVELOPMENT_PTID_CSV = DEVELOPMENT_ORIGINAL_PTID_CSV
    main()


def run_all():
    # 在训练前检查原始数据路径；没有要求任何预先训练的模型。
    for path in [DEVELOPMENT_EXCEL, ADNI_CLINICAL]:
        if not path.is_file():
            raise FileNotFoundError(f'缺少输入临床表，请修改顶部路径：{path}')
    if not DEVELOPMENT_ROOT.is_dir():
        raise NotADirectoryError(f'缺少原开发数据目录：{DEVELOPMENT_ROOT}')
    for sub in ['radiomics', 'CG_R2SN', 'other_R2SN']:
        path = ADNI_FEATURE_ROOT / sub
        if not path.is_dir() or not next(path.glob('*.csv'), None):
            raise FileNotFoundError(f'缺少ADNI已提取特征：{path}')
    RUN_DIRECTORY.mkdir(parents=True, exist_ok=False)
    settings = dict(development_excel=str(DEVELOPMENT_EXCEL),
                    development_root=str(DEVELOPMENT_ROOT),
                    development_centers=DEVELOPMENT_CENTERS,
                    ADNI_clinical=str(ADNI_CLINICAL), ADNI_features=str(ADNI_FEATURE_ROOT),
                    external_policy=EXTERNAL_POLICY,
                    note='从原开发队列重新训练模型后冻结验证ADNI；不是恢复某次既往模型。外部数据不参与训练或参数选择。')
    (RUN_DIRECTORY/'本次运行配置.json').write_text(json.dumps(settings,ensure_ascii=False,indent=2),encoding='utf-8')
    print('阶段1/2：按原代码在原开发队列重新训练；ADNI不参与。', flush=True)
    training_directory = RUN_DIRECTORY/'development_training'
    train_development(training_directory)
    print('阶段2/2：冻结本次模型，验证ADNI。', flush=True)
    validate_adni(training_directory, RUN_DIRECTORY/'ADNI_external_validation')
    print('全部完成，结果保存于：', RUN_DIRECTORY, flush=True)


if __name__ == '__main__':
    try:
        run_all()
    except Exception:
        if RUN_DIRECTORY.is_dir():
            (RUN_DIRECTORY/'运行错误.log').write_text(traceback.format_exc(),encoding='utf-8')
        raise
