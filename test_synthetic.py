from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent/'pipeline'))
import numpy as np
from plot_radiomics_heatmap import significance
x=np.random.default_rng(42).normal(size=(60,14,47))
y=np.repeat(['AD','MCI','NC'],20)
x[:20,0,0]+=6
m,detail,summary=significance(x,y,list(range(47)))
assert m.shape==(3,14,47) and len(detail)==1974
assert (summary.n_tests==658).all() and detail.q_BH_FDR.between(0,1).all()
assert (m[[0,2],0,0]>-np.log10(.05)).all()
print('PASS: 3 x 658, BH-FDR, planted effect')
import tempfile
from sklearn.model_selection import StratifiedKFold
from e5_classifier import fit_source,metrics
from statistics_auc import fdr
from scipy.stats import false_discovery_control
import shap
labels=(y[:40]=='AD').astype(int)
folds=list(StratifiedKFold(5,shuffle=True,random_state=42).split(x[:40],labels))
with tempfile.TemporaryDirectory() as folder:
 z=x[:,0,:6]
 prep,models,support,oof,probs,_=fit_source(z[:40],labels,z[40:],[f'f{k}' for k in range(6)],folds,Path(folder),'rad',42)
 assert probs.shape==(20,5) and np.isfinite(probs).all() and metrics(labels,oof)['AUC']>.8
 model=lambda a:np.mean([m.predict_proba(prep.transform(a))[:,1] for m in models],axis=0)
 sh=shap.PermutationExplainer(model,np.median(z[:40],axis=0,keepdims=True),seed=42)(z[40:42],max_evals=30)
 assert np.allclose(sh.base_values+sh.values.sum(axis=1),model(z[40:42]))
 v=[.005,.7,.05]
 assert np.allclose(fdr(v),false_discovery_control(v))
 print('PASS: elastic net, five-fold SVM, AUC, SHAP additivity, BH')

