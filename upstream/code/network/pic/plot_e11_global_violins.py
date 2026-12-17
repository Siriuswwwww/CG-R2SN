# -*- coding: utf-8 -*-
# Adjusted NC/MCI/AD global metrics at density 10%; run this file directly.
from pathlib import Path
import json, hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, ScalarFormatter
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

root=Path(r'example/project\result\e11\network')
out=Path(r'example/project\result\e11\figure')
paths=[root/'05_topology/individual_metrics.csv',root/'06_small_world/small_world_metrics.csv',Path(r'example/data\data_nii\MCAD_info_809_fmriprep_withTIV.xlsx')]
def hashes(): return [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]
before=hashes()
a=pd.read_csv(paths[0]);s=pd.read_csv(paths[1]);m=pd.read_excel(paths[2])
assert a.subject.is_unique and s.subject.is_unique
assert np.allclose(a.density,.1) and np.allclose(s.density,.1)
a['center']=a.subject.str.extract(r'AD_S0(\d)/')[0].astype(int)
a['Subj_t1']=a.subject.str.split('/').str[-1].str[4:]
d=a.merge(m[['sub','Subj_t1','Group','center','Age','Gender','TIV']],on=['center','Subj_t1'],how='left',validate='one_to_one',indicator=True)
assert (d['_merge']=='both').all()
d=d.drop(columns='_merge').merge(s[['subject','gamma','lambda_ratio','sigma']],on='subject',validate='one_to_one',how='left')
assert len(d)>0 and d[['Age','Gender','center','TIV','Group']].notna().all().all()
groups=['NC','MCI','AD'];colors=['#0C79B7','#8FBADD','#E07D84']
d['group_label']=pd.Categorical(d.Group.map({1:'NC',2:'MCI',3:'AD'}),categories=groups)
for col in ['Gender','center']: d[col]=d[col].astype(int).astype(str)
for col in ['Age','TIV']: d[col+'_z']=(d[col]-d[col].mean())/d[col].std(ddof=1)
metrics=[('mean_clustering',r'$C_p$'),('transitivity',r'$T$'),('global_efficiency',r'$E_{\mathrm{glob}}$'),('characteristic_path_length',r'$L_p$'),('sigma',r'$\sigma$'),('gamma',r'$\gamma$'),('lambda_ratio',r'$\lambda$'),('mean_local_efficiency',r'$E_{\mathrm{loc}}$')]
pairs=[('NC','MCI'),('MCI','AD'),('NC','AD')]
alltests=[];frames={}
for key,label in metrics:
    x=d.loc[np.isfinite(d[key])].copy()
    fit=smf.ols(f'{key} ~ C(group_label) + Age_z + C(Gender) + C(center) + TIV_z',data=x).fit(cov_type='HC3',use_t=True)
    assert np.linalg.matrix_rank(fit.model.exog)==fit.model.exog.shape[1]
    assert np.isfinite(fit.cov_params()).all().all()
    names=fit.model.exog_names;refs={}
    x['adjusted_value']=np.nan
    for group in groups:
        ref=fit.model.exog.mean(axis=0).copy()
        for g in groups[1:]: ref[names.index(f'C(group_label)[T.{g}]')]=float(group==g)
        refs[group]=ref
        pred=float(ref@fit.params.to_numpy());mask=x.group_label==group
        x.loc[mask,'adjusted_value']=fit.resid.loc[mask]+pred
        assert np.isclose(x.loc[mask,'adjusted_value'].mean(),pred,atol=1e-9,rtol=0)
    for left,right in pairs:
        test=fit.t_test(refs[right]-refs[left])
        alltests.append(dict(metric=key,pair=f'{left}-{right}',n=len(x),p=float(np.asarray(test.pvalue).item()),difference=float(np.asarray(test.effect).item())))
    frames[key]=x
q=multipletests([t['p'] for t in alltests],method='fdr_bh')[1]
for t,v in zip(alltests,q): t['q']=float(v);t['stars']='***' if v<.001 else '**' if v<.01 else '*' if v<.05 else 'ns'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelsize':12,'axes.linewidth':.8,'xtick.labelsize':10,'ytick.labelsize':9,'savefig.facecolor':'white'})
fig,axes=plt.subplots(2,4,figsize=(13.6,7.2))
fig.subplots_adjust(left=.065,right=.985,bottom=.075,top=.985,wspace=.64,hspace=.36)
for idx,((key,label),ax) in enumerate(zip(metrics,axes.flat)):
    x=frames[key];vals=[x.loc[x.group_label==g,'adjusted_value'].to_numpy() for g in groups]
    vp=ax.violinplot(vals,positions=[0,1,2],widths=.63,showextrema=False,points=180,bw_method='scott')
    for body,color in zip(vp['bodies'],colors): body.set_facecolor(color);body.set_edgecolor('#333333');body.set_alpha(1);body.set_linewidth(.85)
    bp=ax.boxplot(vals,positions=[0,1,2],widths=.18,patch_artist=True,showfliers=False,manage_ticks=False,zorder=3,boxprops={'facecolor':'white','edgecolor':'#333333','linewidth':.85},medianprops={'color':'#111111','linewidth':1.15},whiskerprops={'color':'#333333','linewidth':.85},capprops={'color':'#333333','linewidth':.85})
    rng=np.random.default_rng(2026+idx)
    for j,v in enumerate(vals): ax.scatter(j+rng.uniform(-.055,.055,len(v)),v,s=2,color='#454545',alpha=.55,edgecolors='none',zorder=5)
    for line in bp['medians']: line.set_zorder(6)
    lo=min(v.min() for v in vals);hi=max(v.max() for v in vals);span=hi-lo
    for tier,(left,right) in enumerate(pairs):
        p1=groups.index(left);p2=groups.index(right);y=hi+(.10+.17*tier)*span;h=.035*span
        ax.plot([p1,p1,p2,p2],[y-h,y,y,y-h],color='#333333',lw=.8)
        star=next(t['stars'] for t in alltests if t['metric']==key and t['pair']==f'{left}-{right}')
        ax.text((p1+p2)/2,y+.014*span,star,ha='center',va='bottom',fontsize=10)
    ax.set_ylim(lo-.08*span,hi+.60*span);ax.set_xlim(-.55,2.55)
    ax.set_xticks([0,1,2],groups);ax.set_ylabel(label)
    ax.spines[['top','right']].set_visible(False)
    ax.yaxis.set_major_locator(MaxNLocator(4))
    fmt=ScalarFormatter(useOffset=False);fmt.set_scientific(False);ax.yaxis.set_major_formatter(fmt)
out.mkdir(parents=True,exist_ok=True)
image=out/'NC_MCI_AD_8global_adjusted.png'
fig.savefig(image,dpi=300,bbox_inches='tight',pad_inches=.08)
fig.savefig(out/'NC_MCI_AD_8global_adjusted.pdf',bbox_inches='tight',pad_inches=.08)
pd.DataFrame(alltests).to_csv(out/'pairwise_comparisons_BH_FDR.csv',index=False,encoding='utf-8-sig')
adjusted=pd.concat([x[['subject','sub','group_label','Age','Gender','center','TIV',key,'adjusted_value']].rename(columns={key:'raw_value'}).assign(metric=key) for key,x in frames.items()],ignore_index=True)
adjusted.to_csv(out/'adjusted_individual_values.csv',index=False,encoding='utf-8-sig')
d.groupby('group_label',observed=True).size().rename('n').to_csv(out/'group_counts.csv',encoding='utf-8-sig')
with (out/'analysis_settings.json').open('w',encoding='utf-8') as f:
    json.dump({'input_files':[str(p) for p in paths],'source_sha256':before,'density':0.1,'formula':'metric ~ C(group_label) + Age_z + C(Gender) + C(center) + TIV_z','covariance':'HC3','use_t':True,'multiple_testing':'BH-FDR across all 24 comparisons','colors':dict(zip(groups,colors)),'missing_values':'Excluded separately per metric; no imputation','plot_values':'OLS residual plus group adjusted mean at pooled covariate distribution'},f,ensure_ascii=False,indent=2)
plt.close(fig)
assert hashes()==before
print(json.dumps({'image':str(image),'group_counts':d.group_label.value_counts().to_dict(),'tests':alltests,'missing':{key:int(d[key].isna().sum()) for key,_ in metrics},'source_files_unchanged':True},ensure_ascii=False,indent=2))
