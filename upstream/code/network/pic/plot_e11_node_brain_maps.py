# -*- coding: utf-8 -*-
"""Run directly in PyCharm. Input paths and output directory are defined below.
Dependencies: numpy pandas scipy statsmodels matplotlib openpyxl nibabel vtk.
Requires node_brain_renderer.py and node_three_row_assets beside this file.
"""
from pathlib import Path
import json, hashlib
import numpy as np
import pandas as pd
import scipy.stats as st
from statsmodels.stats.multitest import multipletests
import statsmodels.api as sm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT=Path(r'example/project\result\e11\network')
OUT=Path(r'example/project\result\e11\figure')
BASE=Path(__file__).resolve().parent
MASTER=Path(r'example/data\data_nii\MCAD_info_809_fmriprep_withTIV.xlsx')
OUT.mkdir(parents=True,exist_ok=True)
keys=['degree','clustering','nodal_efficiency','betweenness_normalized','average_neighbor_degree','local_efficiency']
labels=['Degree','Nodal clustering','Nodal efficiency','Betweenness centrality','Average neighbor degree','Local efficiency']
a=pd.read_csv(ROOT/'05_topology/individual_metrics.csv')
a['center']=a.subject.str.extract(r'AD_S0(\d)/')[0].astype(int)
a['Subj_t1']=a.subject.str.split('/').str[-1].str[4:]
m=pd.read_excel(MASTER)
d=a.merge(m[['sub','Subj_t1','Group','center','Age','Gender','TIV']],on=['center','Subj_t1'],validate='one_to_one',how='left')
assert d[['sub','Group','Age','Gender','TIV']].notna().all().all()
assert d.subject.is_unique and np.allclose(d.density,.1)
n=int(d.nodes.iloc[0]);assert (d.nodes==n).all()
cache=OUT/'e11_node_statistics.npz'
source_paths=[ROOT/'05_topology/individual_metrics.csv',ROOT/'05_topology/node_metrics.csv',ROOT/'09_node_maps/common_node_support.nii.gz',MASTER]
for path in source_paths:
    if not path.is_file(): raise FileNotFoundError(path)
signature={'version':'e11-node-hc3-sixmetrics-2contrasts-v1','sources':{str(path.resolve()):{'bytes':path.stat().st_size,'mtime_ns':path.stat().st_mtime_ns} for path in source_paths},'subjects':d.subject.tolist(),'metrics':keys,'density':0.1,'fdr':'BH across all nodes, six metrics, two contrasts'}
signature_path=OUT/'node_statistics_input_signature.json'
valid_cache=cache.exists() and signature_path.exists() and json.loads(signature_path.read_text(encoding='utf-8'))==signature
if valid_cache:
    z=np.load(cache);xyz=z['xyz'];beta=z['beta'];q=z['q'];p=z['p']
    assert xyz.shape==(n,3) and beta.shape==(2,n,6)
    print('[cache] current e11 node statistics loaded',flush=True)
else:
    Y=np.full((len(d),n,len(keys)),np.nan)
    seen=set();subject_index={s:i for i,s in enumerate(d.subject)};xyz=None
    for k,chunk in enumerate(pd.read_csv(ROOT/'05_topology/node_metrics.csv',usecols=['subject','node','x','y','z']+keys,chunksize=n)):
        assert len(chunk)==n and chunk.subject.nunique()==1
        subject=chunk.subject.iloc[0];assert subject not in seen;seen.add(subject)
        chunk=chunk.sort_values('node');assert np.array_equal(chunk.node,np.arange(n))
        this_xyz=chunk[['x','y','z']].to_numpy()
        if xyz is None: xyz=this_xyz.copy()
        else: assert np.array_equal(xyz,this_xyz)
        Y[subject_index[subject]]=chunk[keys].to_numpy()
        if k%80==0: print(f'[read] {k+1}/{len(d)} subjects',flush=True)
    assert seen==set(d.subject) and np.isfinite(Y).all()
    design=pd.DataFrame({'const':1.,'MCI':(d.Group==2).astype(float),'AD':(d.Group==3).astype(float),'Age':(d.Age-d.Age.mean())/d.Age.std(),'TIV':(d.TIV-d.TIV.mean())/d.TIV.std()})
    design=pd.concat([design,pd.get_dummies(d.Gender.astype(int).astype(str),prefix='sex',drop_first=True,dtype=float),pd.get_dummies(d.center.astype(int).astype(str),prefix='center',drop_first=True,dtype=float)],axis=1)
    X=design.to_numpy(dtype=float);assert np.linalg.matrix_rank(X)==X.shape[1]
    P=np.linalg.pinv(X);h=np.einsum('ij,ji->i',X,P);df=len(X)-X.shape[1]
    beta=np.zeros((2,n,6));p=np.ones_like(beta)
    for mi,key in enumerate(keys):
        B=P@Y[:,:,mi];resid=Y[:,:,mi]-X@B
        scaled=resid/(1-h[:,None])
        for ci,term in enumerate(['AD','MCI']):
            ix=design.columns.get_loc(term);v=np.sum((P[ix,:,None]*scaled)**2,axis=0)
            b=B[ix];se=np.sqrt(v);t=np.divide(b,se,out=np.zeros_like(b),where=se>0)
            beta[ci,:,mi]=b;p[ci,:,mi]=2*st.t.sf(np.abs(t),df)
            for ni in [0,n//2,n-1]:
                check=sm.OLS(Y[:,ni,mi],X).fit(cov_type='HC3',use_t=True)
                assert np.isclose(check.params[ix],b[ni],rtol=1e-6,atol=1e-9)
                assert np.isclose(check.pvalues[ix],p[ci,ni,mi],rtol=1e-6,atol=1e-9)
        print(f'[stats] {key}: all {n} nodes, OLS HC3',flush=True)
    q=multipletests(p.ravel(),method='fdr_bh')[1].reshape(p.shape)
    np.savez_compressed(cache,xyz=xyz,beta=beta,p=p,q=q)
    signature_path.write_text(json.dumps(signature,ensure_ascii=False,indent=2),encoding='utf-8')
    summary={'subjects':len(d),'nodes':n,'tests':p.size,'groups':d.Group.map({1:'NC',2:'MCI',3:'AD'}).value_counts().to_dict(),'model':'OLS HC3 with t reference; diagnosis + age + sex + TIV + center','FDR':'BH jointly across all nodes, six metrics, two contrasts','results':[]}
    for ci,contrast in enumerate(['AD - NC','MCI - NC']):
        for mi,key in enumerate(keys):
            sig=q[ci,:,mi]<.05
            summary['results'].append({'contrast':contrast,'metric':key,'higher':int(np.sum(sig&(beta[ci,:,mi]>0))),'lower':int(np.sum(sig&(beta[ci,:,mi]<0)))})
    (OUT/'node_statistics_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False),flush=True)

# Companion renderer and anatomical assets are stored beside this file.
import node_brain_renderer as brain
ns=vars(brain)
data=brain.PlotData(cache,ROOT/'09_node_maps/common_node_support.nii.gz',BASE/'node_three_row_assets')
records=[]
for ci,contrast in enumerate(['AD - NC','MCI - NC']):
    for mi,key in enumerate(keys):
        records.append(pd.DataFrame({'contrast':contrast,'metric':key,'node':np.arange(n),'x':xyz[:,0],'y':xyz[:,1],'z':xyz[:,2],'beta':beta[ci,:,mi],'p':p[ci,:,mi],'q':q[ci,:,mi],'significant':q[ci,:,mi]<.05}))
pd.concat(records,ignore_index=True).to_csv(OUT/'node_pairwise_statistics.csv',index=False,encoding='utf-8-sig')
d[['subject','sub','Group','center','Age','Gender','TIV']].to_csv(OUT/'node_subject_matching.csv',index=False,encoding='utf-8-sig')
settings={'model':'OLS HC3 with t reference; group + age + sex + TIV + center','contrasts':['AD - NC','MCI - NC'],'metrics':keys,'density':0.1,'FDR':'BH jointly across all nodes, six metrics and two contrasts','fdr_threshold':0.05,'template':'BN274 anatomy + fsLR 32k surfaces','mapping':'Original 6mm nodes; first anatomically valid nearest-voxel sample; no p/q interpolation or ROI averaging','display':'Lateral, medial, transparent cortex plus deep structures; no cerebellar models','limitation':'Partial surface visualization; not every significant node is guaranteed visible','colors':{'higher':brain.HIGHER_COLOR,'lower':brain.LOWER_COLOR},'input_signature':signature}
(OUT/'node_brain_plot_settings.json').write_text(json.dumps(settings,ensure_ascii=False,indent=2),encoding='utf-8')
renderer=ns['Renderer']();plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})
try:
    for ci,contrast in enumerate(['AD - NC','MCI - NC']):
        for page,start in enumerate([0,3]):
            fig=plt.figure(figsize=(15.6,8.8),facecolor='white')
            outer=fig.add_gridspec(1,3,left=.027,right=.99,bottom=.065,top=.895,wspace=.04)
            for col,mi in enumerate(range(start,start+3)):
                cortical={h:data.actor(*data.cortex[h],ci,mi,cortex=True) for h in ('L','R')}
                deep={h:[data.actor(poly,ids,ci,mi) for poly,ids in data.deep[h]] for h in ('L','R')}
                inner=outer[col].subgridspec(3,2,wspace=-.075,hspace=-.06)
                for row in range(3):
                    for side,hemi in enumerate(('L','R')):
                        ax=fig.add_subplot(inner[row,side]);ax.imshow(renderer.render(cortical[hemi],deep[hemi],hemi,row));ax.axis('off')
                        ax.text(.1 if side==0 else .9,.93,hemi,ha='left' if side==0 else 'right',transform=ax.transAxes,fontweight='bold')
                bounds=outer[col].get_position(fig)
                fig.text((bounds.x0+bounds.x1)/2,.926,labels[mi],ha='center',fontsize=14,fontweight='bold')
                print(f'[render] {contrast} / {keys[mi]}',flush=True)
            for label,y in zip(ns['ROW_NAMES'],(.76,.48,.20)):fig.text(.009,y,label,rotation=90,ha='center',va='center',fontsize=10,color='#555555')
            fig.text(.018,.99,contrast,va='top',fontsize=19,fontweight='bold')
            fig.legend(handles=[Patch(facecolor=ns['HIGHER_COLOR'],label='Higher than NC'),Patch(facecolor=ns['LOWER_COLOR'],label='Lower than NC')],loc='lower center',ncol=2,frameon=False,bbox_to_anchor=(.5,.01),fontsize=11)
            target=OUT/f'{contrast.replace(" - ","_vs_")}_nodes_{page+1}.png'
            fig.savefig(target,dpi=300,facecolor='white')
            fig.savefig(target.with_suffix('.pdf'),facecolor='white')
            plt.close(fig)
            print(f'[saved] {target}',flush=True)
finally:renderer.close()
