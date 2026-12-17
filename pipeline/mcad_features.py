"""按 e5 训练列序读取 MCAD 的 R、I、E。"""
import numpy as np
import pandas as pd
from config import RAW

def read_subject(region,sid,expected):
    rois = {'CG':np.arange(175,189),'H':np.arange(215,219)}[region]
    n = len(rois)
    root = RAW/region
    other = np.setdiff1d(np.arange(1,247),rois)
    rad = pd.read_csv(root/'radiomics'/(sid+'.csv'))
    intra = pd.read_csv(root/(region+'_R2SN')/(sid+'.csv'),header=None)
    inter = pd.read_csv(root/'other_R2SN'/(sid+'.csv'),index_col=0)
    if rad.shape != (n,47) or intra.shape != (n,n):
        raise ValueError(f'{region}/{sid} 的 R 或 I 维数有误')
    np.testing.assert_array_equal(inter.index.to_numpy(int),rois)
    np.testing.assert_array_equal(inter.columns.to_numpy(int),other)
    codes = [f"R{i//2+1}{'LR'[i%2]}" for i in range(n)]
    tri = np.triu_indices(n,1)
    names = [[f'Rad_{c[:-1]}_{c[-1]}_{a}' for c in codes for a in rad.columns],
             [f'Intra_{codes[i]}-{codes[j]}' for i,j in zip(*tri)],
             [f'Inter_{c}_{j}' for c in codes for j in other]]
    if names != [list(v) for v in expected]:
        raise ValueError(f'{region}/{sid} 特征名或顺序与训练模型不匹配')
    xs = [rad.to_numpy(float).ravel(),intra.to_numpy(float)[tri],inter.to_numpy(float).ravel()]
    return [np.where(np.isfinite(x),x,np.nan) for x in xs]

def cohort_matrix(region, ids, names):
    print(f'MCAD {region} | 读取 {len(ids)} 人原始特征',flush=True)
    return [np.vstack(a) for a in zip(*(read_subject(region,s,names) for s in ids))]
