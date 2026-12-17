"""检查发布的表格、预测记录、归因总量与 20 张图片，输出机器可读记录。"""
import sys
import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import roc_auc_score
from config import OUT, MODEL, TABLES, FIG, PRED, SHAP_DIR, COHORTS, TASKS, model_file

def require(ok,why):
    if not ok:
        raise ValueError(why)

def run(budget=0):
    def table(name,n):
        df=pd.read_csv(TABLES/(name+'.csv'),float_precision='round_trip')
        require(len(df)==n,name+' 行数异常')
        return df
    for name,n in [('S1_parameters',18),('score_MMSE',6),('add_covariates',6),('add_imaging',6),('agreement_counts',18)]:
        table(name,n)
    for r in table('model_sources',6).itertuples():
        require(hashlib.sha256(model_file(r.task,r.region).read_bytes()).hexdigest()==r.sha256,'模型文件指纹不匹配')
    checks=table('prediction_check',6)
    require(checks.max_abs_error.max()<=1e-9,'预测复核未通过')
    metrics=table('performance',12).set_index(['cohort','task','model'])
    paired=table('CG_vs_H',6).set_index(['cohort','task'])
    ablation=table('ablation',36).set_index(['cohort','task','model'])
    # 每组独立复算 658 个 BH 校正值，复核导出的热图数值与计数。
    from statsmodels.stats.multitest import multipletests
    heat=table('Internal_radiomics_BH_FDR',1974)
    counts=table('Internal_radiomics_BH_FDR_summary',3).set_index('task')
    require(set(heat.task)==set(counts.index)=={'AD_vs_NC','MCI_vs_NC','AD_vs_MCI'},'热图任务不符')
    for task,g in heat.groupby('task'):
        require(len(g)==658 and g.BNA_ID.nunique()==14 and g.feature.nunique()==47
                and not g.duplicated(['BNA_ID','feature']).any(),'热图行列重复或缺失')
        q=multipletests(g.p_raw.to_numpy(),method='fdr_bh')[1]
        np.testing.assert_allclose(q,g.q_BH_FDR,rtol=1e-10,atol=0)
        np.testing.assert_allclose(-np.log10(q),g.neg_log10_q,atol=1e-12)
        np.testing.assert_array_equal(q<0.05,g['q_lt_0.05'])
        require((q<0.05).sum()==counts.loc[task,'q_lt_0_05'],'热图显著项计数不符')
    files=[FIG/name for name in ('Internal_radiomics_heatmap.png','roc.png','confusion.png','05_AUC_Cingulate_vs_Hippocampus.png',
          'Internal_score_MMSE.png','MCAD_score_MMSE.png','08_原始队列_协变量消融_AUC.png','09_MCAD_协变量消融_AUC.png')]
    errors=[]
    warnings=0
    for cohort,folder,expected in zip(COHORTS,('01_原始队列','02_MCAD'),((101,142,127),(513,551,552))):
        table('Table1_'+cohort,9 if cohort=='MCAD' else 11)
        table(cohort+'_MMSE_within',6)
        table(cohort+'_MMSE_HC3',11)
        root=SHAP_DIR/folder
        if budget:
            root=root/f'recomputed_{budget}'
        meta=json.loads((root/'tables/method.json').read_text(encoding='utf8'))
        require([row['n'] for row in meta['tasks']]==list(expected),'SHAP 人数异常')
        errors.extend(row['max_error'] for row in meta['tasks'])
        roi=pd.read_csv(root/'tables/BNA14.csv')
        groups=pd.read_csv(root/'tables/R_I_E_C.csv').set_index('task')
        np.testing.assert_allclose(groups[[x+'_pct_full' for x in 'RIEC']].sum(axis=1),100)
        files.extend(root/name for name in ('A_connections.png','B_regions_full.png','B_regions_imaging.png'))
        for i,(key,title,_,_) in enumerate(TASKS):
            files.append(root/f"{i+1:02d}_{title.replace(' ','_')}_beeswarm.png")
            d=pd.read_csv(PRED/cohort/key/'outcomes.csv',float_precision='round_trip')
            require(len(d)==expected[i] and d.subject_id.is_unique,'配对人数异常')
            sub=roi[roi.task==key]
            require(set(sub.BNA_ID)==set(range(175,189)) and len(sub)==14,'亚区编号异常')
            np.testing.assert_allclose([sub.pct_imaging.sum(),sub.pct_full.sum()+groups.loc[key,'C_pct_full']],[100,100])
            audit=pd.read_csv(root/'tables'/f'{key}_additivity.csv',dtype={'subject_id':str},float_precision='round_trip')
            require(len(audit)==len(d) and audit.subject_id.is_unique and (audit.abs_error<=audit.tolerance).all(),'SHAP 加和复核失败')
            audit=audit.set_index('subject_id').loc[d.subject_id.astype(str)]
            np.testing.assert_allclose(audit.model_log_odds,d.CG_score,atol=1e-8,rtol=0)
            np.testing.assert_allclose(abs(audit.base_log_odds+audit.shap_sum-audit.model_log_odds),audit.abs_error,atol=1e-12)
            warnings+=int(audit.above_warning.sum())
            feat=pd.read_csv(root/'tables'/f'{key}_features.csv')
            require(feat.beeswarm.sum()==10 and (feat.group=='C').sum()==2,'SHAP 排名异常')
            for region in ('CG','H'):
                auc=roc_auc_score(d.y_true,d[region+'_probability'])
                np.testing.assert_allclose(auc,metrics.loc[(cohort,key,region),'AUC'],atol=1e-12)
                np.testing.assert_allclose(auc,paired.loc[(cohort,key),region+'_auc'],atol=1e-12)
            np.testing.assert_allclose(ablation.loc[(cohort,key,'R+I+E+C'),'AUC'],paired.loc[(cohort,key),'CG_auc'],atol=1e-12)
    for file in files:
        with Image.open(file) as im:
            im.verify()
        with Image.open(file) as im:
            require(im.convert('L').getextrema()[0]<200,'空白图 '+file.name)
    report={'status':'verified','model_root':str(MODEL),'CG_max_probability_error':float(checks.max_abs_error.max()),
            'max_shap_additivity_error':max(errors),'shap_mode':'recomputed' if budget else 'verified_previous',
            'warnings_above_1e_5':warnings,'permutations':budget or 30,'images':[str(x.relative_to(OUT)) for x in files]}
    report['code_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(__file__).parent.glob('*.py'))}
    (OUT/'verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    print('Verified',len(files),'PNG | CG max error',report['CG_max_probability_error'],'| SHAP max error',max(errors))

if __name__=='__main__':
    run(int(sys.argv[1]) if len(sys.argv)>1 else 0)
