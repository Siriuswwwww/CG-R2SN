"""SHAP 归因、双分母汇总及绘图。参数见两个队列入口的 --help。"""
from pathlib import Path
import argparse
import json
import re

import numpy as np
import pandas as pd
import shap
from frozen_shap import Task, SEED
from shap_figures import atlas, TASKS, beeswarm, chord, brain_maps

from config import SHAP_DIR as OUTPUT
GROUPS = {'rad':'R', 'intra':'I', 'inter':'E', 'Covariate':'C'}


def roi(code):
    m = re.fullmatch(r'R([1-7])_?([LR])',code)
    if not m:
        raise ValueError(f'无效亚区: {code}')
    return 175 + 2*(int(m[1])-1) + int(m[2]=='R')


def endpoints(name):
    group, value = name.split(': ',1)
    if group=='rad':
        return roi(''.join(value.split('_')[1:3])), None
    if group=='intra':
        a,b = value.removeprefix('Intra_').split('-')
        return roi(a),roi(b)
    if group=='inter':
        a,b = value.removeprefix('Inter_').split('_')
        if int(b) not in range(1,247) or 175<=int(b)<=188:
            raise ValueError(name)
        return roi(a),int(b)
    if group=='Covariate':
        return None,None
    raise ValueError(name)


def summarize(t, phi, info, edge_data):
    # 先逐特征计算 mean(|SHAP|)，再累加，不能先加有符号的 SHAP。
    scores = np.abs(phi).mean(axis=0)
    groups = [GROUPS[n.split(':')[0]] for n in t.names]
    total, image = scores.sum(), scores[:-2].sum()
    if image<=0:
        raise ValueError('影像贡献总和为零')
    table = pd.DataFrame(dict(feature=t.names,group=groups,mean_abs_shap=scores,
                              mean_signed_shap=phi.mean(axis=0),pct_full=scores*100/total))
    table['pct_imaging'] = np.where(table.group=='C',np.nan,scores*100/image)
    table = table.sort_values('mean_abs_shap',ascending=False,kind='stable').reset_index(drop=True)
    table.insert(0,'rank_all',table.index+1)
    table['rank_imaging'] = table.group.ne('C').cumsum().where(table.group!='C').astype('Int64')
    table['rank_group'] = table.groupby('group').cumcount()+1
    table['beeswarm'] = table.rank_all.le(10)
    table['chord'] = ((table.group=='I') & (table.rank_group<=20)) | ((table.group=='E') & (table.rank_group<=30))
    regions = np.zeros((14,3))
    pairs = []
    for network in ['intra','inter']:
        edge_data[t.key,network]=[]
    for row in table.itertuples(index=False):
        u,v = endpoints(row.feature)
        pairs.append((u,v))
        weight = row.mean_abs_shap
        if row.group=='R':
            regions[u-175,0] += weight
        elif row.group=='I':
            regions[u-175,1] += weight/2
            regions[v-175,1] += weight/2
            edge_data[t.key,'intra'].append((u,v,weight))
        elif row.group=='E':
            regions[u-175,2] += weight
            edge_data[t.key,'inter'].append((u,v,weight))
    table[['BNA_1','BNA_2']] = pd.DataFrame(pairs,dtype='Int64')
    for col in ['BNA_1','BNA_2']:
        table[col+'_name'] = table[col].map({k:v[1] for k,v in info.items()})
    totals = table.groupby('group').mean_abs_shap.sum().loc[['R','I','E','C']]
    np.testing.assert_allclose(regions.sum(axis=0),totals.values[:3],rtol=1e-9)
    ids = np.arange(175,189)
    by_roi = pd.DataFrame(dict(BNA_ID=ids,region=[info[i][1] for i in ids],
                               R=regions[:,0],I=regions[:,1],E=regions[:,2],
                               contribution=regions.sum(axis=1)))
    by_roi['pct_full'] = 100*by_roi.contribution/total
    by_roi['pct_imaging'] = 100*by_roi.contribution/image
    by_roi['rank'] = by_roi.contribution.rank(method='min',ascending=False).astype(int)
    summary = dict(task=t.key,positive=t.r['positive'],n=len(phi))
    for g,value in totals.items():
        summary[f'{g}_sum'] = value
        summary[f'{g}_pct_full'] = value*100/total
        if g!='C':
            summary[f'{g}_pct_imaging'] = value*100/image
    summary.update(age_pct_full=100*scores[-2]/total,sex_pct_full=100*scores[-1]/total,
                   sum_full=total,sum_imaging=image)
    np.testing.assert_allclose([by_roi.pct_imaging.sum(),by_roi.pct_full.sum()+summary['C_pct_full']],[100,100])
    return summary,by_roi,table


def main(external):
    name = '02_MCAD' if external else '01_原始队列'
    parser = argparse.ArgumentParser(description='冻结 e5 分类模型，生成 '+name+' 的三项任务结果。')
    parser.add_argument('--output-dir',type=Path,default=OUTPUT,help='输出根目录，自动按队列区分')
    parser.add_argument('--dpi',type=int,default=300)
    parser.add_argument('--recompute',action='store_true',help='重算 SHAP，按人断点续算，输出到独立子目录')
    parser.add_argument('--permutations',type=int,default=30,help='仅重算模式有效，默认30')
    parser.add_argument('--raw-mcad',action='store_true',help='从 MCAD 原始特征 CSV 读取输入')
    parser.add_argument('--tables-only',action='store_true',help='只汇总数值，不出图')
    args = parser.parse_args()
    if args.dpi<=0 or args.permutations<=0 or (not args.recompute and args.permutations!=30):
        parser.error('DPI 和置换预算必须为正，改变预算请同时使用 --recompute')
    if args.raw_mcad and not external:
        parser.error('--raw-mcad 用于外部队列')
    out = args.output_dir/name
    if args.recompute:
        out = out/f'recomputed_{args.permutations}'
    tables = out/'tables'
    tables.mkdir(parents=True,exist_ok=True)
    info = atlas()
    summary,regions,edges,run_info = [],[],{},[]
    def save(df, filename):
        df.to_csv(tables/filename,index=False,encoding='utf-8-sig')
    for i,(key,title) in enumerate(TASKS):
        print(f'{name} | {title} | 校验冻结模型',flush=True)
        t = Task(key,external,args.raw_mcad)
        phi = t.recompute(out,args.permutations) if args.recompute else t.previous()
        err = t.validate(phi,np.arange(len(phi)))
        audit=pd.DataFrame(dict(subject_id=t.ids,model_log_odds=t.scores,base_log_odds=t.base,
            shap_sum=phi.sum(axis=1),abs_error=err,above_warning=err>1e-5,
            tolerance=1e-4+1e-6*np.abs(t.scores)))
        save(audit,f'{key}_additivity.csv')
        if args.recompute:
            df = pd.DataFrame(phi,columns=t.names,index=t.ids)
            df.to_csv(tables/f'{key}_shap_values_by_subject.csv.gz',compression='gzip')
        s,roi_table,feat = summarize(t,phi,info,edges)
        summary.append(s)
        regions.append(roi_table.assign(task=key))
        save(feat,f'{key}_features.csv')
        run_info.append(dict(task=key,positive=s['positive'],n=len(phi),model=str(t.model_file),
                             source=str(t.source),n_imaging=len(t.names)-2,base_log_odds=t.base,
                             max_error=float(err.max()),warnings_above_1e_5=int((err>1e-5).sum())))
        print('  R/I/E/C (%):',*[f"{s[g+'_pct_full']:.4f}" for g in 'RIEC'],flush=True)
        if not args.tables_only:
            beeswarm(t.x,phi,t.names,title,out/f'{i+1:02d}_{title.replace(" ","_")}_beeswarm.png',args.dpi,SEED+i)
    save(pd.DataFrame(summary),'R_I_E_C.csv')
    save(pd.concat(regions,ignore_index=True),'BNA14.csv')
    meta = dict(cohort=name,mode='recompute' if args.recompute else 'verified_previous',
                explainer='PermutationExplainer',installed_shap=shap.__version__,permutations=args.permutations,
                reference='original training medians by task',output='positive-class log-odds',
                aggregation='sum of individual feature mean absolute SHAP values',
                pct_full='R + I + E + age + sex',pct_imaging='R + I + E',
                roi='R: own region, I: 50% per endpoint, E: cingulate endpoint only',
                beeswarm='Top 10 by mean absolute SHAP across all selected imaging features, age and sex',
                chord='top 20 I and top 30 E by mean absolute SHAP; within-panel scaling for I, common square-root scaling for E',
                tasks=run_info)
    (tables/'method.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
    if not args.tables_only:
        chord(edges,info,out/'A_connections.png',args.dpi)
        maps = {f'B_regions_{k}.png':np.stack([r['pct_'+k].values for r in regions])
                for k in ['full','imaging']}
        brain_maps(maps,out,args.dpi)
    print(f'完成: {out}',flush=True)

if __name__ == "__main__":
    import sys
    cohort=sys.argv.pop(1) if len(sys.argv)>1 else ''
    if cohort not in ('Internal','MCAD'):
        raise SystemExit("shap_analysis.py Internal|MCAD [--recompute] [--tables-only]")
    main(cohort=='MCAD')
