"""内部留出与 MCAD 外部推断。每个任务的同一对冻结模型用于两个队列。"""
import hashlib
import warnings
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import InconsistentVersionWarning
from config import REFERENCE, EXTERNAL, TASKS, PRED, TABLES, COHORTS, model_file, save
from mcad_features import cohort_matrix
from e5_classifier import mean_source, probability, KEYS, THRESHOLD

def read(path):
    df=pd.read_csv(path,dtype={'subject_id':str},float_precision='round_trip')
    if df.subject_id.isna().any() or not df.subject_id.is_unique:
        raise ValueError(f'编号缺失或重复 {path}')
    return df

def check(ok,msg):
    if not ok:
        raise ValueError(msg)

def evaluate(model,xx,cov):
    branch=np.column_stack([mean_source(p,ms,x) for p,ms,x in zip(model['preps'],model['models'],xx)])
    z=np.column_stack([branch,cov])
    return branch,probability(model['meta'],z),model['meta'].decision_function(z)

def run():
    split=read(REFERENCE/'global_patient_split.csv')
    external=read(EXTERNAL/'外部验证纳入队列.csv')
    check(split.subset.value_counts().to_dict()=={'train':738,'test':185} and len(external)==808,'队列人数发生变化')
    models={}
    params=[]
    provenance=[]
    for key,title,neg,pos in TASKS:
        for reg in ('CG','H'):
            path=model_file(key,reg)
            with warnings.catch_warnings():
                warnings.simplefilter('error',InconsistentVersionWarning)
                m=joblib.load(path)
            models[key,reg]=m
            check((m['region'],m['negative'],m['positive'])==(reg,neg,pos) and m['task'].replace(' ','_')==key,'模型任务不匹配')
            for part in ('train','test'):
                ids=split.loc[(split.subset==part)&split.diagnosis.isin([neg,pos]),'subject_id']
                actual=m[part+'_info']
                check(ids.tolist()==actual.subject_id.tolist(),key+' '+part+' 受试者次序不一致')
                wanted=split.set_index('subject_id').loc[ids]
                np.testing.assert_array_equal(m['y'+part],wanted.diagnosis.eq(pos).astype(int))
                np.testing.assert_allclose(m['cov_'+part],wanted[['age','sex']].to_numpy(float),equal_nan=True)
            oof=read(path.parent/'train_validation_probabilities.csv')
            check(oof.subject_id.tolist()==m['train_info'].subject_id.tolist(),'折外概率编号错误')
            np.testing.assert_array_equal(oof.y_true,m['ytrain'])
            np.testing.assert_allclose(oof[['age','sex']],m['cov_train'],equal_nan=True)
            np.testing.assert_allclose(oof[[f'{k}_validation_probability' for k in KEYS]],m['train_p'],atol=1e-12,rtol=0)
            check(oof.validation_fold.nunique()==5,'五折验证不完整')
            if reg=='CG':
                save(oof,PRED/'Train'/key/'oof.csv')
            for k,mask,folds in zip(KEYS,m['supports'],m['models']):
                check(len(folds)==5,'折模型数不符')
                par=json.loads((path.parent/f'{k}_best_parameters.json').read_text(encoding='utf-8-sig'))
                check(int(np.sum(mask))==par['selected_features'],'筛选数量不符')
                params.append(dict(task=key,region=reg,branch=k,positive=pos,n_train=len(oof),
                    n_test=len(m['ytest']),n_original=len(mask),n_selected=int(np.sum(mask)),
                    **par['SVM_params'],cv_auc=par['SVM_CV_AUC']))
            provenance.append(dict(task=key,region=reg,model=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    matrices={}
    for reg in ('CG','H'):
        names=models[TASKS[0][0],reg]['names']
        for key,*_ in TASKS:
            check([list(a) for a in names]==[list(a) for a in models[key,reg]['names']],'任务特征序列不同')
        matrices[reg]=cohort_matrix(reg,external.subject_id,names)
    checks=[]
    for key,title,neg,pos in TASKS:
        for cohort in COHORTS:
            ext=cohort=='MCAD'
            original=read(EXTERNAL/key/'external_predictions.csv' if ext else REFERENCE/key/'test_predictions.csv')
            target=external if ext else split[split.subset=='test']
            target=target[target.diagnosis.isin([neg,pos])].set_index('subject_id')
            check(set(original.subject_id)==set(target.index),'预测受试者与队列名单不符')
            wanted=target.loc[original.subject_id]
            np.testing.assert_array_equal(original.diagnosis,wanted.diagnosis)
            np.testing.assert_allclose(original[['age','sex']],wanted[['age','sex']],equal_nan=True)
            np.testing.assert_array_equal(original.y_true,original.diagnosis.eq(pos).astype(int))
            data=original[['subject_id','diagnosis','age','sex','y_true']].copy()
            if 'center' in original: data['center']=original.center
            for reg in ('CG','H'):
                m=models[key,reg]
                if ext:
                    ix=pd.Index(external.subject_id).get_indexer(original.subject_id)
                    xx=[x[ix] for x in matrices[reg]]
                else:
                    check(original.subject_id.tolist()==m['test_info'].subject_id.tolist(),'内部预测次序不符')
                    xx=m['Xtest']
                branch,p,s=evaluate(m,xx,data[['age','sex']].to_numpy(float))
                if not ext:
                    np.testing.assert_allclose(p,m['probability'],rtol=0,atol=1e-9)
                    np.testing.assert_allclose(branch,m['test_p'],rtol=0,atol=1e-9)
                if reg=='CG':
                    np.testing.assert_allclose(p,original.stacking_probability,atol=1e-9,rtol=0)
                    np.testing.assert_allclose(s,original.stacking_score_log_odds,atol=1e-8,rtol=0)
                    np.testing.assert_array_equal(p>=THRESHOLD,original.y_pred)
                    np.testing.assert_allclose(branch,original[[k+'_mean_probability' for k in KEYS]],atol=1e-9,rtol=0)
                    checks.append(dict(cohort=cohort,task=key,n=len(p),max_abs_error=float(abs(p-original.stacking_probability).max())))
                for j,k in enumerate(KEYS):
                    data[reg+'_'+k+'_mean_probability']=branch[:,j]
                data[reg+'_probability']=p
                data[reg+'_score']=s
                data[reg+'_pred']=(p>=THRESHOLD).astype(int)
                data[reg+'_diagnosis']=np.where(p>=THRESHOLD,pos,neg)
            save(data,PRED/cohort/key/'paired.csv')
            print(cohort,key,len(data),'OK',flush=True)
    save(pd.DataFrame(params),TABLES/'S1_parameters.csv')
    save(pd.DataFrame(provenance),TABLES/'model_sources.csv')
    save(pd.DataFrame(checks),TABLES/'prediction_check.csv')
    save(split,PRED/'global_patient_split.csv')
    save(external,PRED/'MCAD_cohort.csv')

if __name__=='__main__':
    run()
