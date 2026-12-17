"""可选复跑。只使用 e5 原有的训练集，独立保存拟合结果并与原模型核对。"""
import joblib
import numpy as np
import pandas as pd
import e5_classifier as e5
from config import REFERENCE, model_file, save

def prepare():
    split=pd.read_csv(REFERENCE/'global_patient_split.csv',dtype={'subject_id':str})
    if split.subject_id.duplicated().any():
        raise ValueError('原始划分存在重复编号')
    clinical=e5.clinical_load()
    data={}
    for region in ('CG','H'):
        d=e5.load_region(clinical,region)
        idx=pd.Index(d['info'].subject_id).get_indexer(split.subject_id)
        if (idx<0).any():
            raise ValueError(f'{region} 缺少原 e5 队列中的受试者，终止复现')
        d['info']=d['info'].iloc[idx].reset_index(drop=True)
        d['X']=[a[idx] for a in d['X']]
        pd.testing.assert_frame_equal(d['info'][list(split.columns.drop('subset'))],
            split.drop(columns='subset'),check_dtype=False)
        data[region]=d
    train,_=e5.train_test_split(np.arange(len(split)),test_size=e5.TEST_SIZE,
                               stratify=split.label,random_state=e5.SEED)
    np.testing.assert_array_equal(np.sort(train),np.flatnonzero(split.subset=='train'))
    save(split,e5.OUTPUT_DIR/'global_patient_split.csv')
    return split.set_index('subject_id').subset.to_dict(),data

def run():
    splitmap,data=prepare()
    rows=[]
    for task,pos,neg in e5.TASKS:
        key=task.replace(' ','_')
        for region in ('CG','H'):
            m=e5.fit_system(task,pos,neg,data[region],splitmap,model_file(key,region,e5.OUTPUT_DIR).parent)
            old=joblib.load(model_file(key,region,REFERENCE))
            for k in ('train_info','test_info'):
                pd.testing.assert_frame_equal(m[k],old[k],check_dtype=False)
            for k in ('train_p','test_p','probability','score'):
                np.testing.assert_allclose(m[k],old[k],atol=1e-9,rtol=0)
            for a,b in zip(m['supports'],old['supports']):
                np.testing.assert_array_equal(a,b)
            rows.append(dict(task=key,region=region,train_n=len(m['ytrain']),test_n=len(m['ytest']),
                **{k+'_max_error':float(np.max(np.abs(m[k]-old[k]))) for k in ('train_p','test_p','probability','score')},
                identical_support=True))
            save(pd.DataFrame(rows),e5.OUTPUT_DIR/'reproduction_check.csv')
            print('e5 reproduction OK',key,region,flush=True)

if __name__=='__main__':
    run()
