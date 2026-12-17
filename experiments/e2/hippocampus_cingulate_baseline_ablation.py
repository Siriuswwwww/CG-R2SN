# -*- coding: utf-8 -*-
"""海马体 vs 扣带回：同患者、同划分、同算法的baseline与三模态消融。

安装：pip install "scikit-learn>=1.2" numpy pandas matplotlib openpyxl packaging
运行：python hippocampus_cingulate_baseline_ablation.py
先修改第1节路径；无需原Stacking脚本或SHAP。

对应附件：海马radiomics=4×47，H_R2SN=4×4（无表头），other_R2SN=4×242
（首列为ROI索引，第一行为表头）；四个海马ROI编号215–218。
不要把上传时自动生成的(1)/(2)后缀放入真实数据目录里的患者ID。

默认沿用原脚本80/20独立测试、训练内5折OOF、五个折SVM测试概率平均。
EVALUATION_MODE='outer5'可改为外层5折；此时每个外层测试患者预测恰好一次。
每任务、每脑区：Rad、Intra、Inter、Rad+Intra、Rad+Inter、Intra+Inter、All。
全部组合共用该训练部分生成的三个OOF概率，各自重新拟合LR；不从测试选组合。
默认年龄/性别加入所有组合，另输出Clinical-only以便判断协变量贡献。

公平比较在六份影像文件均完整的交集患者上进行。不同ROI数意味着维度不同，
因此结果是两种区域特征系统的整体比较，不是严格等维度的解剖因果实验。
INTRA_MODE默认full，与原CG代码一致；可统一改upper，只取无对角线上三角。
上传海马4×4矩阵为上三角存储，full有16列，upper有6列；CG分别196/91列。
Bootstrap区间在同一组留出预测上按标签分层重抽样，配对比较同步抽患者。
它描述固定留出预测的抽样不确定性，不包含整个训练过程的重拟合不确定性。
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
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix, accuracy_score

# ==================== 1. 需要核对的路径与配置 ====================
EXCEL_PATH = Path(r'example/data\data_nii\特征汇总.xlsx')
DATA_ROOT = Path(r'example/data\data_clean\R2SN')
HIPPO_EXTRA_ROOT = Path(r'example/data\data_nii\Hippocampus')
OUTPUT_DIR = Path(r'example/project\result\10.20\海马_扣带回_baseline_消融')
CENTERS = ['T2', 'T3', 'T4']  # 如果T5两脑区数据均齐全，可加入'T5'
LABEL_COLUMN = '临床诊断'

# 默认优先找DATA_ROOT/T4/T4_H和DATA_ROOT/T4/T4_CG。
# 实际目录不同：在这里直接填写每个中心的基目录，下面三个子文件夹仍按统一配置。
# 例如 HIPPO_BASE_DIRS={'T4': Path(r'example/local\T4_H')}
HIPPO_BASE_DIRS = {}
CG_BASE_DIRS = {}
REGIONS = {
    'Hippocampus': dict(n_roi=4, roots=[DATA_ROOT, HIPPO_EXTRA_ROOT],
                       folder_suffixes=['H', 'Hipp', 'Hippocampus'],
                       subfolders=['radiomics', 'H_R2SN', 'other_R2SN'],
                       overrides=HIPPO_BASE_DIRS),
    'Cingulate': dict(n_roi=14, roots=[DATA_ROOT], folder_suffixes=['CG'],
                     subfolders=['radiomics', 'CG_R2SN', 'other_R2SN'],
                     overrides=CG_BASE_DIRS),
}
INTRA_MODE = 'full'   # 'full'沿用原源代码；'upper'两脑区均去对角线与重复/零下三角
EVALUATION_MODE = 'holdout'  # 'holdout' 或 'outer5'
TEST_SIZE = 0.20
OUTER_SPLITS = 5
OOF_SPLITS = 5
RANDOM_STATE = 42
USE_COVARIATES = True
DECISION_THRESHOLD = 0.5

# 与本次扣带回源代码的固定参数保持一致。
C_SELECTOR = 0.5
L1_RATIO = 0.5
SELECT_THRESHOLD = 1e-8
SELECTOR_MAX_ITER = 20000
C_SVM = 1.0
GAMMA_SVM = 'scale'
C_META = 1.0
USE_SEARCH = False  # True时仅各OOF训练部分内部搜索；两脑区使用完全相同网格
SEARCH_SPLITS = 3
SEARCH_N_JOBS = 2
SEARCH_GRID = {'select__estimator__C': [0.1, 0.5],
               'select__estimator__l1_ratio': [0.3, 0.5],
               'svm__C': [1.0, 10.0]}
BOOTSTRAP_REPEATS = 1000
SHOW_PLOTS = True
HIPPO_COLOR = '#CB9475'
CG_COLOR = '#3E608D'
LINE_COLOR = '#909291'
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
TASKS = [('AD vs NC', 'AD', 'NC'), ('MCI vs NC', 'MCI', 'NC'), ('AD vs MCI', 'AD', 'MCI')]
MODALITIES = ['rad', 'intra', 'inter']
ABLATIONS = {
    'Rad': (0,), 'Intra': (1,), 'Inter': (2,),
    'Rad+Intra': (0, 1), 'Rad+Inter': (0, 2), 'Intra+Inter': (1, 2),
    'All': (0, 1, 2),
}
if Version(sklearn.__version__) < Version('1.2'):
    raise RuntimeError('请安装scikit-learn>=1.2。')


def save_csv(df, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding='utf-8-sig')


def numeric_array(table, path):
    try:
        a = table.to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'非数值影像特征：{path}') from exc
    a[~np.isfinite(a)] = np.nan
    return a


def encode_sex(v):
    if pd.isna(v):
        return np.nan
    s = str(v).strip().lower()
    if s in ['男', 'male', 'm', '1', '1.0']:
        return 1.
    if s in ['女', 'female', 'f', '0', '0.0']:
        return 0.
    raise ValueError(f'无法识别性别编码：{v}，请在encode_sex中明确映射。')


def locate_files(region, center, sid):
    cfg = REGIONS[region]
    if center in cfg['overrides']:
        bases = [Path(cfg['overrides'][center])]
    else:
        bases = []
        for root in cfg['roots']:
            for suffix in cfg['folder_suffixes']:
                bases += [Path(root)/center/f'{center}_{suffix}', Path(root)/f'{center}_{suffix}']
            bases.append(Path(root)/center)
    found = {}
    for base in bases:
        paths = tuple(base/sub/f'{sid}.csv' for sub in cfg['subfolders'])
        if all(p.is_file() for p in paths):
            found[tuple(str(p.resolve()) for p in paths)] = paths
    if len(found) > 1:
        raise ValueError(f'{region}/{center}/{sid}匹配多个数据目录，请用BASE_DIRS指定：{list(found)}')
    return next(iter(found.values())) if found else None


def read_region_files(paths, region):
    n = REGIONS[region]['n_roi']
    rad = pd.read_csv(paths[0])
    intra = pd.read_csv(paths[1], header=None)
    inter = pd.read_csv(paths[2], index_col=0)
    expected = [(n, 47), (n, n), (n, 246-n)]
    for table, shape, path in zip([rad, intra, inter], expected, paths):
        if table.shape != shape:
            raise ValueError(f'{region}文件形状错误：{path}，当前{table.shape}，应为{shape}。检查表头/索引列。')
    row_ids = tuple(inter.index.astype(str))
    if len(set(row_ids)) != n or not inter.columns.is_unique or not rad.columns.is_unique:
        raise ValueError(f'重复ROI标签/特征列：{paths}')
    if region == 'Hippocampus' and row_ids != ('215', '216', '217', '218'):
        raise ValueError(f'海马行顺序应215,216,217,218；当前{row_ids}。请先确认四份ROI行序。')
    cols = tuple(inter.columns.astype(str))
    # 数字标签时严格验证外部ROI是246全脑扣除本脑区，而不只是检查列数。
    if all(v.isdigit() for v in row_ids+cols):
        if set(map(int, cols)) != set(range(1, 247))-set(map(int, row_ids)):
            raise ValueError(f'外部网络列不等于全脑246ROI扣除本区域：{paths[2]}')
    a, matrix, c = [numeric_array(t, p) for t, p in zip([rad, intra, inter], paths)]
    if INTRA_MODE == 'full':
        b = matrix.ravel()
        pairs = [(i, j) for i in range(n) for j in range(n)]
    elif INTRA_MODE == 'upper':
        lower = matrix[np.tril_indices(n, -1)]
        triangular = np.allclose(lower[np.isfinite(lower)], 0, atol=1e-7)
        symmetric = np.allclose(matrix, matrix.T, atol=1e-7, equal_nan=True)
        if not (triangular or symmetric):
            raise ValueError(f'内部网络既非对称矩阵也非上三角存储：{paths[1]}')
        ii, jj = np.triu_indices(n, k=1)
        b = matrix[ii, jj]
        pairs = list(zip(ii, jj))
    else:
        raise ValueError('INTRA_MODE必须full或upper。')
    names = [np.array([f'{region}_Rad_ROI{roi}_{col}' for roi in row_ids for col in rad.columns]),
             np.array([f'{region}_Intra_ROI{row_ids[i]}-ROI{row_ids[j]}' for i, j in pairs]),
             np.array([f'{region}_Inter_ROI{roi}-ROI{col}' for roi in row_ids for col in cols])]
    schema = (tuple(rad.columns.astype(str)), row_ids, cols)
    # 无标签radiomics/intra的行序无法从CSV自身证明，必须与带标签inter行序对应。
    return [a.ravel(), b, c.ravel()], names, schema


def load_matched_cohort():
    if not EXCEL_PATH.is_file():
        raise FileNotFoundError(f'主Excel不存在：{EXCEL_PATH}。请修改第1节路径。')
    df = pd.read_excel(EXCEL_PATH)
    required = ['subject_id', LABEL_COLUMN] + (['年龄', '性别'] if USE_COVARIATES else [])
    if any(c not in df for c in required):
        raise ValueError(f'主Excel需包含：{required}')
    df = df[df[LABEL_COLUMN].isin(['NC', 'MCI', 'AD'])].copy()
    if df.subject_id.isna().any():
        raise ValueError('subject_id缺失。')
    df['subject_id'] = df.subject_id.astype(str).str.strip()
    if df.subject_id.eq('').any() or df.subject_id.duplicated().any():
        raise ValueError('subject_id为空或重复；此脚本只允许每患者一条记录。多访视需分组设计。')
    arrays = {region: [[], [], []] for region in REGIONS}
    feature_names, schemas = {}, {}
    records, skipped, file_audit = [], [], []
    for _, row in df.iterrows():
        sid = row.subject_id
        matches = {region: [(center, paths) for center in CENTERS
                    if (paths := locate_files(region, center, sid)) is not None] for region in REGIONS}
        if any(len(v) > 1 for v in matches.values()):
            raise ValueError(f'{sid}在多个中心出现，请确认ID唯一。')
        if any(not v for v in matches.values()):
            skipped.append(dict(subject_id=sid, reason='; '.join(region+' incomplete' for region,v in matches.items() if not v)))
            continue
        centers_found = {v[0][0] for v in matches.values()}
        if len(centers_found) != 1:
            raise ValueError(f'{sid}海马/扣带回中心不一致：{matches}')
        center = next(iter(centers_found))
        for region, match in matches.items():
            paths = match[0][1]
            values, names, schema = read_region_files(paths, region)
            if region not in schemas:
                schemas[region], feature_names[region] = schema, names
            elif schemas[region] != schema:
                raise ValueError(f'{region}/{sid}特征列或ROI行顺序与前面患者不一致。')
            for m in range(3):
                arrays[region][m].append(values[m])
                file_audit.append(dict(subject_id=sid, center=center, region=region,
                                       modality=MODALITIES[m], path=str(paths[m])))
        age = pd.to_numeric(row.get('年龄', np.nan), errors='coerce')
        sex = encode_sex(row.get('性别', np.nan)) if USE_COVARIATES else np.nan
        if not np.isfinite(age):
            age = np.nan
        records.append(dict(subject_id=sid, center=center, diagnosis=row[LABEL_COLUMN], age=age, sex=sex))
    save_csv(pd.DataFrame(skipped, columns=['subject_id','reason']), OUTPUT_DIR/'skipped_patients.csv')
    if not records:
        raise ValueError('无六份文件完整的匹配患者。请核对REGIONS路径与子文件夹名称；海马内部文件夹应为H_R2SN。')
    metadata = pd.DataFrame(records)
    X = {region: [np.asarray(a, dtype=float) for a in matrices] for region, matrices in arrays.items()}
    save_csv(metadata, OUTPUT_DIR/'matched_cohort.csv')
    save_csv(pd.DataFrame(file_audit), OUTPUT_DIR/'matched_input_files.csv')
    for region in REGIONS:
        for m in range(3):
            save_csv(pd.DataFrame({'feature':feature_names[region][m]}), OUTPUT_DIR/f'{region}_{MODALITIES[m]}_feature_names.csv')
    print(f'匹配患者{len(metadata)}，不完整排除{len(skipped)}。')
    print(metadata.groupby(['center','diagnosis']).size().unstack(fill_value=0).to_string())
    print('注意：radiomics及内部矩阵无ROI标签，必须由你确认其行序对应外部网络索引。')
    for region in REGIONS:
        print(region, {key: X[region][m].shape for m,key in enumerate(MODALITIES)})
    return X, metadata[['age','sex']].to_numpy(float), metadata, feature_names


# ==================== 2. 与原代码相同的折内筛选/SVM ====================
class SVMOrPrior(ClassifierMixin, BaseEstimator):
    def __init__(self, C=1.0, gamma='scale', random_state=42):
        self.C, self.gamma, self.random_state = C, gamma, random_state

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y, dtype=int)
        if set(np.unique(y)) != {0, 1}:
            raise ValueError('SVM训练部分必须有两个类别。')
        self.classes_ = np.array([0, 1])
        self.n_features_in_, self.prior_ = X.shape[1], float(y.mean())
        self.model_ = None
        if X.shape[1]:
            self.model_ = SVC(C=self.C, gamma=self.gamma, kernel='rbf', probability=True,
                class_weight='balanced', random_state=self.random_state, cache_size=256).fit(X,y)
        return self

    def predict_proba(self, X):
        if X.shape[1] != self.n_features_in_:
            raise ValueError('特征数量不一致。')
        return self.model_.predict_proba(X) if self.model_ is not None else np.tile([1-self.prior_, self.prior_],(len(X),1))

    def predict(self, X):
        return (self.predict_proba(X)[:,1] >= .5).astype(int)


def make_base_pipeline(seed):
    kw = dict(C=C_SELECTOR, l1_ratio=L1_RATIO, solver='saga', class_weight='balanced',
              max_iter=SELECTOR_MAX_ITER, tol=1e-4, random_state=seed)
    if Version(sklearn.__version__) < Version('1.8'):
        kw['penalty'] = 'elasticnet'
    return Pipeline([('imputer', SimpleImputer(strategy='median', keep_empty_features=True)),
                     ('scaler', StandardScaler()),
                     ('select', SelectFromModel(LogisticRegression(**kw), threshold=SELECT_THRESHOLD)),
                     ('svm', SVMOrPrior(C=C_SVM, gamma=GAMMA_SVM, random_state=seed))])


def make_meta_pipeline(n_probabilities, seed):
    transforms = []
    if n_probabilities:
        transforms.append(('probabilities','passthrough',list(range(n_probabilities))))
    if USE_COVARIATES:
        transforms.append(('covariates', Pipeline([
            ('imputer',SimpleImputer(strategy='median',keep_empty_features=True)),
            ('scaler',StandardScaler())]), [n_probabilities, n_probabilities+1]))
    if not transforms:
        raise ValueError('LR没有输入。')
    kw = dict(C=C_META, solver='lbfgs', class_weight='balanced', max_iter=3000, random_state=seed)
    kw['l1_ratio' if Version(sklearn.__version__) >= Version('1.8') else 'penalty'] = 0.0 if Version(sklearn.__version__) >= Version('1.8') else 'l2'
    return Pipeline([('preprocess',ColumnTransformer(transforms,remainder='drop')),
                     ('lr',LogisticRegression(**kw))])


def positive_probability(model, X):
    column = np.flatnonzero(np.asarray(model.classes_) == 1)
    if len(column) != 1:
        raise ValueError('缺少阳性类别。')
    return model.predict_proba(X)[:,column[0]]


def meta_input(probabilities, covariates):
    return np.column_stack([probabilities,covariates]) if USE_COVARIATES else probabilities.copy()


def fit_base(X, y, seed, folder, key):
    pipe = make_base_pipeline(seed)
    score = np.nan
    if USE_SEARCH:
        if np.bincount(y,minlength=2).min() < SEARCH_SPLITS:
            raise ValueError('OOF训练部分类别人数不足以做内部参数搜索。')
        search = GridSearchCV(pipe, SEARCH_GRID, scoring='roc_auc',
            cv=StratifiedKFold(SEARCH_SPLITS,shuffle=True,random_state=seed), refit=True,
            n_jobs=SEARCH_N_JOBS, pre_dispatch=SEARCH_N_JOBS, error_score='raise')
        search.fit(X,y)
        pipe, score = search.best_estimator_, float(search.best_score_)
        save_csv(pd.DataFrame(search.cv_results_),folder/f'{key}_search.csv')
    else:
        pipe.fit(X,y)
    params = pipe.get_params()
    return pipe, dict(C_selector=params['select__estimator__C'],l1_ratio=params['select__estimator__l1_ratio'],
        C_svm=params['svm__C'], gamma_svm=params['svm__gamma'], inner_search_auc=score)


def metrics(y, prob):
    tn,fp,fn,tp = confusion_matrix(y,prob >= DECISION_THRESHOLD,labels=[0,1]).ravel()
    return dict(AUC=float(roc_auc_score(y,prob)),ACC=float(accuracy_score(y,prob>=DECISION_THRESHOLD)),
        SEN=float(tp/(tp+fn)),SPE=float(tn/(tn+fp)),TN=int(tn),FP=int(fp),FN=int(fn),TP=int(tp))


# ==================== 3. 统一划分、生成OOF、全部消融组合 ====================
def run_task(task, positive, negative, X_all, cov_all, info_all, feature_names, seed):
    folder = OUTPUT_DIR/task.replace(' ','_')
    folder.mkdir(parents=True,exist_ok=True)
    idx = np.flatnonzero(info_all.diagnosis.isin([positive,negative]).to_numpy())
    info = info_all.iloc[idx].reset_index(drop=True).copy()
    y = info.diagnosis.eq(positive).to_numpy(int)
    cov = cov_all[idx]
    X = {region:[a[idx] for a in mats] for region,mats in X_all.items()}
    if EVALUATION_MODE == 'holdout':
        tr,te = train_test_split(np.arange(len(y)),test_size=TEST_SIZE,stratify=y,random_state=seed)
        outer = [(tr,te)]
    elif EVALUATION_MODE == 'outer5':
        if np.bincount(y,minlength=2).min() < OUTER_SPLITS:
            raise ValueError('外层五折类别样本不足。')
        outer = list(StratifiedKFold(OUTER_SPLITS,shuffle=True,random_state=seed).split(np.zeros(len(y)),y))
    else:
        raise ValueError('EVALUATION_MODE必须holdout或outer5。')
    keys = [(region,combination) for region in REGIONS for combination in ABLATIONS]
    if USE_COVARIATES:
        keys.append(('Clinical','Clinical'))
    predictions = {key:np.full(len(y),np.nan) for key in keys}
    coverage = np.zeros(len(y),int)
    heldout_fold = np.zeros(len(y),int)
    counts, chosen, params, meta_coefficients, fold_metrics, split_records, base_records = [],[],[],[],[],[],[]
    for outer_f,(tr,te) in enumerate(outer,1):
        if set(info.iloc[tr].subject_id) & set(info.iloc[te].subject_id):
            raise AssertionError('患者训练/测试重叠。')
        if np.bincount(y[tr],minlength=2).min() < OOF_SPLITS or len(np.unique(y[te])) != 2:
            raise ValueError('训练类人数不足以做OOF五折或测试集缺少某类。')
        cv = list(StratifiedKFold(OOF_SPLITS,shuffle=True,random_state=seed+outer_f-1).split(np.zeros(len(tr)),y[tr]))
        assignment = np.zeros(len(tr),int)
        seen = np.zeros(len(tr),int)
        for f,(a,b) in enumerate(cv,1):
            assignment[b] = f
            seen[b] += 1
            assert not set(a)&set(b)
        assert np.all(seen==1)
        for local,j in enumerate(tr):
            split_records.append(dict(subject_id=info.subject_id.iloc[j],outer_fold=outer_f,subset='train',oof_fold=int(assignment[local]),y_true=int(y[j])))
        for j in te:
            split_records.append(dict(subject_id=info.subject_id.iloc[j],outer_fold=outer_f,subset='test',oof_fold=0,y_true=int(y[j])))
        coverage[te] += 1
        heldout_fold[te] = outer_f
        print(f'\n{task} 外层{outer_f}：训练{len(tr)}，测试{len(te)}。',flush=True)
        for region in REGIONS:
            oof = np.full((len(tr),3),np.nan)
            test_base = np.zeros((len(te),3))
            for m,modality in enumerate(MODALITIES):
                fold_test = []
                for f,(a,b) in enumerate(cv,1):
                    # 两脑区同模态/同折使用同随机种子；训练数据仍然各自独立。
                    fit_seed = seed+(outer_f-1)*1000+m*100+f
                    key = f'{region}_{modality}_outer{outer_f}_oof{f}'
                    model, parameter = fit_base(X[region][m][tr[a]],y[tr[a]],fit_seed,folder,key)
                    oof[b,m] = positive_probability(model,X[region][m][tr[b]])
                    fold_test.append(positive_probability(model,X[region][m][te]))
                    select = model.named_steps['select']
                    support = select.get_support()
                    iterations = int(select.estimator_.n_iter_.max())
                    converged = iterations < SELECTOR_MAX_ITER
                    if not converged:
                        warnings.warn(f'{key}: Elastic Net达到迭代上限。')
                    counts.append(dict(task=task,region=region,modality=modality,outer_fold=outer_f,oof_fold=f,
                        fit_samples=len(a),validation_samples=len(b),original_features=len(support),
                        selected_features=int(support.sum()),selector_iterations=iterations,selector_converged=converged,
                        prior_only=model.named_steps['svm'].model_ is None))
                    params.append(dict(task=task,region=region,modality=modality,outer_fold=outer_f,oof_fold=f,**parameter))
                    chosen.extend(dict(task=task,region=region,modality=modality,outer_fold=outer_f,oof_fold=f,
                        feature=feature_names[region][m][j],EN_coefficient=float(select.estimator_.coef_[0,j])) for j in np.flatnonzero(support))
                    print(f'  {region}/{modality} OOF{f}：{int(support.sum())}/{len(support)}特征。',flush=True)
                test_base[:,m] = np.mean(fold_test,axis=0)
            assert np.isfinite(oof).all()
            for subset,ids,p3 in [('train_oof',tr,oof),('test_mean',te,test_base)]:
                for local,j in enumerate(ids):
                    base_records.append(dict(subject_id=info.subject_id.iloc[j],region=region,outer_fold=outer_f,
                        subset=subset,rad_probability=float(p3[local,0]),intra_probability=float(p3[local,1]),inter_probability=float(p3[local,2])))
            for combination,cols in ABLATIONS.items():
                cols = list(cols)
                ztrain,ztest = meta_input(oof[:,cols],cov[tr]),meta_input(test_base[:,cols],cov[te])
                meta = make_meta_pipeline(len(cols),seed+outer_f-1).fit(ztrain,y[tr])
                probability = positive_probability(meta,ztest)
                predictions[(region,combination)][te] = probability
                mm = metrics(y[te],probability)
                fold_metrics.append(dict(task=task,region=region,combination=combination,outer_fold=outer_f,**mm))
                input_names = [MODALITIES[c]+'_probability' for c in cols]+(['age_standardized','sex_standardized'] if USE_COVARIATES else [])
                meta_coefficients.extend(dict(task=task,region=region,combination=combination,outer_fold=outer_f,
                    meta_feature=name,coefficient=float(coef)) for name,coef in zip(input_names,meta.named_steps['lr'].coef_[0]))
                print(f'    {region:12} {combination:10} AUC={mm["AUC"]:.4f} ACC={mm["ACC"]:.4f}',flush=True)
        if USE_COVARIATES:
            clinical = make_meta_pipeline(0,seed+outer_f-1).fit(cov[tr],y[tr])
            predictions[('Clinical','Clinical')][te] = positive_probability(clinical,cov[te])
            fold_metrics.append(dict(task=task,region='Clinical',combination='Clinical',outer_fold=outer_f,
                **metrics(y[te],predictions[('Clinical','Clinical')][te])))
    evaluation = coverage > 0
    if EVALUATION_MODE == 'outer5' and not np.all(coverage==1):
        raise AssertionError('每患者应仅有一次外层留出预测。')
    if np.any(coverage[evaluation]!=1):
        raise AssertionError('测试预测重复。')
    result_info = info.loc[evaluation].reset_index(drop=True)
    result_y = y[evaluation]
    probs = {key:vals[evaluation] for key,vals in predictions.items()}
    rows = []
    for key,prob in probs.items():
        if not np.isfinite(prob).all():
            raise AssertionError('留出概率未填齐。')
        for i,p in enumerate(prob):
            rows.append(dict(task=task,subject_id=result_info.subject_id.iloc[i],center=result_info.center.iloc[i],
                diagnosis=result_info.diagnosis.iloc[i],y_true=int(result_y[i]),y_pred=int(p>=DECISION_THRESHOLD),
                outer_fold=int(heldout_fold[evaluation][i]),region=key[0],combination=key[1],probability=float(p)))
    save_csv(pd.DataFrame(rows),folder/'heldout_predictions.csv')
    for filename,records in [('patient_splits.csv',split_records),('feature_counts.csv',counts),
            ('selected_features_by_fold.csv',chosen),('best_base_parameters.csv',params),
            ('meta_coefficients.csv',meta_coefficients),('fold_metrics.csv',fold_metrics),('base_probabilities.csv',base_records)]:
        save_csv(pd.DataFrame(records),folder/filename)
    return dict(task=task,y=result_y,probabilities=probs,metadata=result_info,
                dimensions={region:[len(v) for v in feature_names[region]] for region in REGIONS})


# ==================== 4. 配对bootstrap、性能差与消融增量 ====================
def auc_bootstrap(result, seed):
    y,probs = result['y'],result['probabilities']
    keys = list(probs)
    score = np.array([roc_auc_score(y,probs[k]) for k in keys])
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(y==label) for label in (0,1)]
    if BOOTSTRAP_REPEATS < 100:
        warnings.warn('正式结果建议BOOTSTRAP_REPEATS>=1000；当前轮数用于快速核验。')
    boot = np.zeros((BOOTSTRAP_REPEATS,len(keys)))
    for b in range(BOOTSTRAP_REPEATS):
        sampled = np.concatenate([rng.choice(g,size=len(g),replace=True) for g in groups])
        for j,k in enumerate(keys):
            boot[b,j] = roc_auc_score(y[sampled],probs[k][sampled])
    lookup = {k:j for j,k in enumerate(keys)}
    lo,hi = np.quantile(boot,[.025,.975],axis=0)
    summaries = []
    for j,key in enumerate(keys):
        region,combination = key
        dims = result['dimensions'][region] if region in REGIONS else [0,0,0]
        nraw = sum(dims[m] for m in ABLATIONS[combination]) if combination in ABLATIONS else 0
        summaries.append(dict(task=result['task'],region=region,combination=combination,n_test=len(y),
            n_negative=int((y==0).sum()),n_positive=int((y==1).sum()),n_raw_imaging_features=nraw,
            n_covariates=2 if USE_COVARIATES else 0,evaluation_mode=EVALUATION_MODE,
            AUC_CI_low=float(lo[j]),AUC_CI_high=float(hi[j]),**metrics(y,probs[key])))
    comparisons = []
    for combination in ABLATIONS:
        a,b = lookup[('Cingulate',combination)],lookup[('Hippocampus',combination)]
        delta = boot[:,a]-boot[:,b]
        q = np.quantile(delta,[.025,.975])
        comparisons.append(dict(task=result['task'],combination=combination,
            Hippocampus_AUC=float(score[b]),Cingulate_AUC=float(score[a]),
            delta_AUC_CG_minus_Hipp=float(score[a]-score[b]),delta_CI_low=float(q[0]),delta_CI_high=float(q[1])))
    increments = []
    for region in REGIONS:
        full = lookup[(region,'All')]
        for reduced in ABLATIONS:
            if reduced=='All':
                continue
            j = lookup[(region,reduced)]
            delta = boot[:,full]-boot[:,j]
            q = np.quantile(delta,[.025,.975])
            increments.append(dict(task=result['task'],region=region,reduced=reduced,
                AUC_all=float(score[full]),AUC_reduced=float(score[j]),delta_AUC_all_minus_reduced=float(score[full]-score[j]),
                delta_CI_low=float(q[0]),delta_CI_high=float(q[1])))
        if USE_COVARIATES:
            j = lookup[('Clinical','Clinical')]
            delta = boot[:,full]-boot[:,j]
            q = np.quantile(delta,[.025,.975])
            increments.append(dict(task=result['task'],region=region,reduced='Clinical-only',
                AUC_all=float(score[full]),AUC_reduced=float(score[j]),delta_AUC_all_minus_reduced=float(score[full]-score[j]),
                delta_CI_low=float(q[0]),delta_CI_high=float(q[1])))
    return summaries,comparisons,increments


# ==================== 5. 新baseline脚本的比较图；不改原脚本任何图 ====================
def finish_figure(fig, filename):
    fig.tight_layout(rect=(0, 0, 1, .93) if fig.legends else None)
    for ext in ['png','pdf']:
        fig.savefig(OUTPUT_DIR/f'{filename}.{ext}',dpi=300,bbox_inches='tight')
    if SHOW_PLOTS:
        plt.show()
    plt.close(fig)


def plot_comparison(results, summary):
    # 三模态融合主要baseline对照，三任务合并一张。
    fig,axes = plt.subplots(1,3,figsize=(16,5))
    for ax,result in zip(axes,results):
        for region,color in [('Hippocampus',HIPPO_COLOR),('Cingulate',CG_COLOR)]:
            p = result['probabilities'][(region,'All')]
            fpr,tpr,_ = roc_curve(result['y'],p)
            ax.plot(fpr,tpr,color=color,lw=2.5,label=f'{region} AUC={roc_auc_score(result["y"],p):.3f}')
        ax.plot([0,1],[0,1],'--',color=LINE_COLOR,lw=1)
        ax.set(xlim=(0,1),ylim=(0,1.02),xlabel='False positive rate',ylabel='Sensitivity',title=result['task'])
        ax.legend(loc='lower right',fontsize=11)
        ax.grid(alpha=.15)
    finish_figure(fig,'baseline_ROC_all_modalities')
    # 七组模态消融同时在两脑区进行，点与95%区间。
    fig,axes = plt.subplots(1,3,figsize=(17,7))
    for ax,result in zip(axes,results):
        frame = summary[summary.task.eq(result['task'])]
        for region,color,offset in [('Hippocampus',HIPPO_COLOR,-.12),('Cingulate',CG_COLOR,.12)]:
            for j,combination in enumerate(ABLATIONS):
                row = frame[(frame.region==region)&(frame.combination==combination)].iloc[0]
                # Percentile bootstrap CI不保证包含点估计，直接画区间端点避免负xerr。
                ax.plot([row.AUC_CI_low,row.AUC_CI_high],[j+offset,j+offset],color=color,lw=1.5)
                ax.scatter(row.AUC,j+offset,color=color,s=40,label=region if j==0 else None,zorder=3)
        ax.set_yticks(range(len(ABLATIONS)),list(ABLATIONS))
        ax.invert_yaxis()
        ax.set(xlim=(0,1.02),xlabel='AUC (95% paired-sample bootstrap CI)',title=result['task'])
        ax.axvline(.5,ls='--',color=LINE_COLOR,lw=1)
        ax.grid(axis='x',alpha=.15)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', ncol=2, fontsize=11)
    finish_figure(fig,'modality_ablation_AUC')
    # 相同特征组合的海马→扣带回端点和AUC差。
    fig,axes = plt.subplots(1,3,figsize=(17,7))
    for ax,result in zip(axes,results):
        for j,combination in enumerate(ABLATIONS):
            frame = summary[(summary.task==result['task'])&(summary.combination==combination)]
            h = float(frame.loc[frame.region=='Hippocampus','AUC'].iloc[0])
            c = float(frame.loc[frame.region=='Cingulate','AUC'].iloc[0])
            ax.plot([h,c],[j,j],color=LINE_COLOR,lw=2)
            ax.scatter(h,j,color=HIPPO_COLOR,s=55,label='Hippocampus' if j==0 else None,zorder=3)
            ax.scatter(c,j,color=CG_COLOR,s=55,label='Cingulate' if j==0 else None,zorder=3)
            ax.text(max(h,c)+.015,j,f'{c-h:+.3f}',va='center',fontsize=11,color='black',weight='bold')
        ax.set_yticks(range(len(ABLATIONS)),list(ABLATIONS));ax.invert_yaxis()
        ax.set(xlim=(0,1.13),xlabel='AUC; label = Cingulate - Hippocampus',title=result['task'])
        ax.grid(axis='x',alpha=.15)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', ncol=2, fontsize=11)
    finish_figure(fig,'region_comparison_delta_AUC')


def main():
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    config = dict(excel=str(EXCEL_PATH),data_root=str(DATA_ROOT),hippo_extra_root=str(HIPPO_EXTRA_ROOT),
        centers=CENTERS,evaluation_mode=EVALUATION_MODE,test_size=TEST_SIZE,outer_splits=OUTER_SPLITS,
        oof_splits=OOF_SPLITS,intra_mode=INTRA_MODE,use_covariates=USE_COVARIATES,
        use_search=USE_SEARCH,search_grid=SEARCH_GRID if USE_SEARCH else None,
        C_selector=C_SELECTOR,l1_ratio=L1_RATIO,C_svm=C_SVM,gamma=GAMMA_SVM,C_meta=C_META,
        bootstrap_repeats=BOOTSTRAP_REPEATS,random_state=RANDOM_STATE,sklearn_version=sklearn.__version__,
        region_configs={k:dict(n_roi=v['n_roi'],roots=[str(p) for p in v['roots']],
            folder_suffixes=v['folder_suffixes'],subfolders=v['subfolders'],
            overrides={c:str(p) for c,p in v['overrides'].items()}) for k,v in REGIONS.items()})
    (OUTPUT_DIR/'config.json').write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding='utf-8')
    X,cov,info,names = load_matched_cohort()
    results,summaries,comparisons,increments = [],[],[],[]
    for i,(task,positive,negative) in enumerate(TASKS):
        result = run_task(task,positive,negative,X,cov,info,names,RANDOM_STATE+i)
        a,b,c = auc_bootstrap(result,RANDOM_STATE+10000+i)
        results.append(result);summaries.extend(a);comparisons.extend(b);increments.extend(c)
    summary = pd.DataFrame(summaries)
    region_table = pd.DataFrame(comparisons)
    increment_table = pd.DataFrame(increments)
    save_csv(summary,OUTPUT_DIR/'all_models_performance.csv')
    save_csv(region_table,OUTPUT_DIR/'paired_region_comparison.csv')
    save_csv(increment_table,OUTPUT_DIR/'ablation_increment_vs_all.csv')
    print('\n===== 同患者全部模型性能 =====')
    print(summary[['task','region','combination','n_test','AUC','AUC_CI_low','AUC_CI_high','ACC','SEN','SPE']].to_string(index=False))
    print('\n===== 海马 vs 扣带回：正差值表示扣带回AUC更高 =====')
    print(region_table.to_string(index=False))
    print('\n===== 三模态融合减去删减组合：正差值表示融合AUC更高 =====')
    print(increment_table.to_string(index=False))
    print('\n同患者配对CI跨0时，勿仅凭AUC点估计宣称稳定优势。未进行多重比较校正，不输出显著性结论。')
    print('当前数据交集和验证协议与旧实验可能不同，不能直接把新海马结果与旧扣带回AUC相减。')
    print('输出目录：',OUTPUT_DIR)
    plot_comparison(results,summary)


if __name__ == '__main__':
    main()
