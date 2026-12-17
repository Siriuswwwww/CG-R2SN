"""分类阈值沿用 e5 的 0.5。按同一任务、同一受试者比较两模型。"""
import numpy as np
import pandas as pd
from config import PRED, TASKS, TABLES, COHORTS, save
from predict import read

def run():
    counts=[]
    labels=['both_correct','CG_only_correct','H_only_correct','both_wrong']
    for cohort in COHORTS:
        for key,_,neg,pos in TASKS:
            folder=PRED/cohort/key
            d=read(folder/'paired.csv')
            a=d.CG_pred.eq(d.y_true)
            b=d.H_pred.eq(d.y_true)
            d['outcome']=np.select([a&b,a&~b,~a&b],labels[:3],default=labels[3])
            for region in ('CG','H'):
                d[region+'_class']=np.where(d[region+'_pred']==1,np.where(d.y_true==1,'TP','FP'),
                                            np.where(d.y_true==0,'TN','FN'))
            save(d,folder/'outcomes.csv')
            for label in labels:
                save(d[d.outcome==label],folder/(label+'.csv'))
            for name in ['All',neg,pos]:
                g=d if name=='All' else d[d.diagnosis==name]
                counts.append(dict(cohort=cohort,task=key,diagnosis=name,n=len(g),
                    **g.outcome.value_counts().reindex(labels,fill_value=0).to_dict()))
    save(pd.DataFrame(counts),TABLES/'agreement_counts.csv')

if __name__=='__main__':
    run()
