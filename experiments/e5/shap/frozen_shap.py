"""冻结的 e5 集成模型。只读原始模型与数据，不训练、选参或修改旧结果。"""
from pathlib import Path
import hashlib
import json
import os
import warnings

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.exceptions import InconsistentVersionWarning

ROOT = Path(r'example/project')
MODEL = ROOT / 'result/e5/result_4'
EXTERNAL = ROOT / 'result/e5/MCAD_external_result_4'
KEYS = ('rad', 'intra', 'inter')
COV = ['Covariate: Age', 'Covariate: Sex']
BATCH = 128
SEED = 42


def read_indexed(path):
    df = pd.read_csv(path, dtype={'subject_id': str}, float_precision='round_trip')
    if df.subject_id.isna().any() or df.subject_id.duplicated().any():
        raise ValueError(f'受试者编号缺失或重复: {path}')
    return df.set_index('subject_id')


def align(table, ids):
    if set(table.index) != set(ids) or len(table) != len(ids):
        raise ValueError('受试者名单不一致，请检查结果版本。')
    return table.loc[ids]


def median(x):
    v = pd.DataFrame(x).median(skipna=True).to_numpy(float)
    return np.where(np.isfinite(v), v, 0.)


class ExactMasker(shap.maskers.Independent):
    """与 MCAD.py 的重试逻辑一致，防止近似相等特征被忽略。"""
    def invariants(self, x):
        return (self.data == x) | (np.isnan(self.data) & np.isnan(x))


class Task:
    def __init__(self, key, external, from_raw=False):
        self.key = key
        self.external = external
        self.source = (EXTERNAL if external else MODEL) / key
        self.model_file = MODEL / key / 'system.joblib'
        with warnings.catch_warnings():
            warnings.simplefilter('error', InconsistentVersionWarning)
            r = self.r = joblib.load(self.model_file)
        if r['task'].replace(' ', '_') != key or any(len(ms) != 5 for ms in r['models']):
            raise ValueError(f'任务或模型折数不符: {key}, {r["task"]}')
        self.locations = [np.flatnonzero(mask) for mask in r['supports']]
        self.cuts = np.cumsum([0]+[len(idx) for idx in self.locations])
        self.names = [f'{k}: {r["names"][m][j]}' for m,k in enumerate(KEYS)
                      for j in self.locations[m]] + COV
        self.refs = [median(x) for x in r['Xtrain']]
        self.ref = np.concatenate([self.refs[m][idx] for m,idx in enumerate(self.locations)]
                                  + [median(r['cov_train'])])
        pred = read_indexed(self.source / ('external_predictions.csv' if external else 'test_predictions.csv'))
        self.ids = pred.index
        self.scores = pred.stacking_score_log_odds.to_numpy(float)
        self.folder = self.source / 'shap'
        if not external:
            ids = r['test_info']['subject_id'].astype(str)
            raw = np.column_stack([r['Xtest'][m][:,idx] for m,idx in enumerate(self.locations)]
                                  + [r['cov_test']])
            self.x = align(pd.DataFrame(raw,index=ids), self.ids).to_numpy(float)
        elif not from_raw and (self.folder/'SHAP_feature_values.csv').exists():
            features = align(read_indexed(self.folder/'SHAP_feature_values.csv'), self.ids)
            if set(features.columns) != set(self.names):
                raise ValueError('MCAD 入选特征名单有变化')
            self.x = features[self.names].to_numpy(float)
        else:
            # 也支持不依赖旧 SHAP 文件，使用原 MCAD.py 的只读特征读取函数。
            import importlib.util
            spec = importlib.util.spec_from_file_location('e5_mcad', ROOT/'程序/e5/MCAD.py')
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            expected = dict(zip(KEYS, r['names']))
            def row(sid):
                xs = mod.read_features(mod.MCAD_FEATURE_ROOT, sid, expected)
                return np.concatenate([x[idx] for x,idx in zip(xs,self.locations)])
            self.x = np.column_stack([np.stack([row(s) for s in self.ids]),pred[['age','sex']]])
        if len(set(self.names)) != len(self.names) or self.x.shape != (len(pred),len(self.names)):
            raise ValueError('特征重复或维度不一致')
        np.testing.assert_allclose(self.x[:,-2:],pred[['age','sex']].to_numpy(float),equal_nan=True)
        if not np.isfinite(self.scores).all():
            raise ValueError('预测评分非有限值')
        np.testing.assert_allclose(self.predict(self.x), self.scores,atol=1e-7,rtol=1e-7)
        self.base = float(self.predict(self.ref)[0])

    def predict(self, z):
        """输入原始入选列与年龄性别，返回最终阳性类别的 log-odds。"""
        z = np.atleast_2d(z)
        out = []
        for i in range(0,len(z),BATCH):
            block = z[i:i+BATCH]
            prob = []
            for m,idx in enumerate(self.locations):
                x = np.tile(self.refs[m],(len(block),1))
                x[:,idx] = block[:,self.cuts[m]:self.cuts[m+1]]
                x = self.r['preps'][m].transform(x)
                probs = [svm.predict_proba(x)[:,list(svm.classes_).index(1)]
                         for svm in self.r['models'][m]]
                prob.append(np.column_stack(probs).mean(axis=1))
            out.append(self.r['meta'].decision_function(np.column_stack(prob+[block[:,-2:]])))
        return np.concatenate(out)

    def validate(self, phi, indices):
        if phi.shape != (len(indices), len(self.names)) or not np.isfinite(phi).all():
            raise ValueError('SHAP 非有限值或维度错误')
        scores = self.scores[indices]
        errors = np.abs(self.base + phi.sum(axis=1) - scores)
        if not np.isfinite(errors).all() or (errors > 1e-4 + 1e-6*np.abs(scores)).any():
            raise ValueError(f'SHAP 加和检查失败 {self.key}, 最大误差 {errors.max():.8g}')
        return errors

    def previous(self):
        cfg = json.loads((self.folder/'SHAP_method.json').read_text(encoding='utf-8-sig'))
        if (cfg['output']!='full_model_log_odds' or cfg['explainer']!='shap.PermutationExplainer'
                or cfg.get('permutations',cfg.get('permutation_budget')) != 30
                or cfg['n_imaging_features'] != len(self.names)-2):
            raise ValueError('旧结果的模型解释配置不符')
        f = 'SHAP_values_by_subject.csv' if self.external else 'shap_values_by_subject.csv'
        vals = align(read_indexed(self.folder/f),self.ids)
        if set(c for c in vals if c.startswith(('rad:', 'intra:', 'inter:', 'Covariate:'))) != set(self.names):
            raise ValueError('SHAP 与冻结模型特征不一致')
        phi = vals[self.names].to_numpy(float)
        self.validate(phi, np.arange(len(phi)))
        return phi

    def explain_one(self,i,permutations):
        for strict in [False,True]:
            masker = ExactMasker(self.ref[None,:]) if strict else self.ref[None,:]
            explainer = shap.PermutationExplainer(self.predict,masker,feature_names=self.names,seed=SEED+i)
            result = explainer(self.x[i:i+1],max_evals=permutations*(2*len(self.names)+1),
                               batch_size=BATCH,silent=True)
            phi = np.asarray(result.values).reshape(1,-1)
            try:
                if not np.isclose(np.asarray(result.base_values).item(), self.base, atol=1e-7,rtol=1e-7):
                    raise ValueError('解释基准值与冻结模型不匹配')
                self.validate(phi,[i])
                return phi[0]
            except ValueError:
                if strict:
                    raise

    def recompute(self, folder, permutations):
        """新计算使用独立的断点缓存，与旧 SHAP 文件隔离。"""
        signature = joblib.hash((hashlib.sha256(self.model_file.read_bytes()).hexdigest(),
                                 self.names,self.ids.tolist(),self.x,self.ref,permutations,
                                 SEED,shap.__version__,'e5_new_v1'))
        cache = folder / 'checkpoints' / self.key / signature
        cache.mkdir(exist_ok=True,parents=True)
        phi = np.empty_like(self.x)
        for i in range(len(phi)):
            path = cache / f'{i:04d}.npy'
            if path.exists():
                try:
                    a = np.load(path,allow_pickle=False)
                    self.validate(a[None,:],[i])
                    phi[i] = a
                    continue
                except (ValueError, OSError, EOFError):
                    pass
            phi[i] = self.explain_one(i,permutations)
            temp = path.with_suffix('.tmp')
            with temp.open('wb') as f:
                np.save(f,phi[i],allow_pickle=False)
            os.replace(temp,path)
            print(f'{self.key} SHAP {i+1}/{len(phi)}',flush=True)
        return phi
