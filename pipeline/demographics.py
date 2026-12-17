"""观察值人口学汇总。计数的分母为该项有记录的人数，缺失人数单列。"""
import numpy as np
import pandas as pd
from scipy.stats import kruskal, chi2_contingency
from config import REFERENCE, EXTERNAL, CLINICAL, TABLES, COHORTS, save
from e5_classifier import clinical_load
from mmse import read_mcad_clinical
from predict import read

def run():
    groups=['NC','MCI','AD']
    for cohort in COHORTS:
        if cohort=='Internal':
            d=read(REFERENCE/'global_patient_split.csv')
            clinical=clinical_load()
            mm=clinical.set_index('subject_id').MMSE
            d['MMSE']=mm.loc[d.subject_id].to_numpy()
        else:
            d=read(EXTERNAL/'外部验证纳入队列.csv')
            clinical=read_mcad_clinical(CLINICAL).set_index('_match_id').loc[d.subject_id.str.casefold()]
            np.testing.assert_array_equal(clinical.clinical_diagnosis,d.diagnosis)
            d['center']=clinical.center.to_numpy()
            d['MMSE']=clinical.MMSE.to_numpy()
        d.loc[~d.MMSE.between(0,30),'MMSE']=np.nan
        rows=[]
        def add(item,values,p=np.nan,test=''):
            rows.append(dict(variable=item,**dict(zip(groups,values)),p=p,test=test))
        g=[d[d.diagnosis==k] for k in groups]
        add('N',list(map(len,g)))
        if 'subset' in d:
            for part in ['train','test']:
                add(part,[int(x.subset.eq(part).sum()) for x in g])
        for col in ['age','MMSE']:
            valid=[x[col].dropna() for x in g]
            formatted=[]
            for s in valid:
                a,b,c=s.quantile([.25,.5,.75])
                formatted.append(f'{b:.1f} ({a:.1f}–{c:.1f})')
            add(col+' median (IQR)',formatted,kruskal(*valid).pvalue,'Kruskal-Wallis')
            add(col+' missing',[int(x[col].isna().sum()) for x in g])
        counts=pd.crosstab(d.diagnosis,d.sex).loc[groups,[0,1]]
        add('Sex, available',counts.sum(axis=1).tolist(),chi2_contingency(counts).pvalue,'Pearson chi-square')
        for code,label in [(0,'Female'),(1,'Male')]:
            add(label+' n (%)',[f'{int(v)} ({100*v/n:.1f})' for v,n in zip(counts[code],counts.sum(axis=1))])
        add('Sex missing',[int(x.sex.isna().sum()) for x in g])
        save(pd.DataFrame(rows),TABLES/f'Table1_{cohort}.csv')
        save(d.groupby(['center','diagnosis'],dropna=False).size().rename('n').reset_index(),
             TABLES/f'centers_{cohort}.csv')

if __name__=='__main__':
    run()
