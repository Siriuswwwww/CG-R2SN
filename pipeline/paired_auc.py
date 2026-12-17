"""CG 减 H 的配对差。分队列对三项比较做 BH-FDR。"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve
from config import TASKS, COHORTS, PRED, TABLES, REFERENCE, save
from predict import read,check
from statistics_auc import boot_auc,fdr
from e5_classifier import metrics

def run():
    import plot_roc, plot_confusion, plot_hippocampus
    data,results,totals,comparisons={},{},[],[]
    for cohort in COHORTS:
        records=results[cohort]=[]
        rows=[]
        for key,title,negative,positive in TASKS:
            d=read(PRED/cohort/key/'paired.csv')
            y=d.y_true.to_numpy(int)
            check(set(d.diagnosis)=={negative,positive},'任务标签异常')
            np.testing.assert_array_equal(y,d.diagnosis.eq(positive).astype(int))
            probs=d[['CG_probability','H_probability']].to_numpy(float)
            bs=boot_auc(y,probs,7042)
            auc=[]
            for j,region in enumerate(('CG','H')):
                p=probs[:,j]
                point=metrics(y,p)
                auc.append(point['AUC'])
                lo,hi=np.quantile(bs[:,j],[.025,.975])
                records.append(dict(task=title,model=region,n=len(d),auc=auc[-1],low=lo,high=hi))
                totals.append(dict(cohort=cohort,task=key,positive=positive,model=region,n=len(y),
                                   **point,CI_low=lo,CI_high=hi))
                if region=='CG':
                    cm=np.array([[point['TN'],point['FP']],[point['FN'],point['TP']]])
                    fpr,tpr,_=roc_curve(y,p,drop_intermediate=False)
                    data[cohort=='MCAD',key]=dict(cm=cm,classes=[negative,positive],
                                                  auc=auc[-1],ci=(lo,hi),fpr=fpr,tpr=tpr)
            diff=bs[:,0]-bs[:,1]
            obs=auc[0]-auc[1]
            lo,hi=np.quantile(diff,[.025,.975])
            p=(1+np.count_nonzero(np.abs(diff-obs)>=abs(obs)))/(len(diff)+1)
            rows.append(dict(cohort=cohort,task=key,n=len(y),CG_auc=auc[0],H_auc=auc[1],
                delta_AUC=obs,CI_low=lo,CI_high=hi,p=p))
        table=pd.DataFrame(rows)
        table['q_BH_FDR']=fdr(table.p)
        if cohort=='Internal':
            old=pd.read_csv(REFERENCE/'CG_H_paired_AUC_summary.csv').set_index('task')
            fields=['delta_AUC','CI_low','CI_high','p','q_BH_FDR']
            np.testing.assert_allclose(table[fields],old.loc[table.task.str.replace('_',' '),fields],atol=1e-12,rtol=0)
        comparisons.append(table)
    save(pd.DataFrame(totals),TABLES/'performance.csv')
    combined=pd.concat(comparisons,ignore_index=True)
    save(combined,TABLES/'CG_vs_H.csv')
    print(combined.round(5).to_string(index=False),flush=True)
    plot_roc.run(data)
    plot_confusion.run(data)
    plot_hippocampus.run(results)

if __name__=='__main__':
    run()
