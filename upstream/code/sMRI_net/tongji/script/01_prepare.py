"""Validate original results, align ALL common nodes and cache analysis arrays."""
from stats_common import *


def main():
    p=parser('01: QC, common-node alignment and reusable cache; no thresholding')
    p.add_argument('--sample-edges',type=int,default=50000)
    p.add_argument('--preview-nodes',type=int,default=512)
    p.add_argument('--seed',type=int,default=42)
    args=p.parse_args()
    if min(args.sample_edges,args.preview_nodes)<1:
        raise ValueError('sampling parameters must be positive')
    source,out=roots(args)
    dest=stage(out,'01_prepare')
    records,excluded=discover(source,out)
    csv_write(dest/'excluded_subjects.csv',excluded)
    if len(records)<3:
        raise ValueError('至少需要3例可用被试；查看excluded_subjects.csv')
    if len({r['subject'] for r in records}) != len(records):
        raise ValueError('同一目录发现多个网络；请每个被试使用独立结果子目录')
    keys=set(records[0]['keys'])
    for r in records[1:]:
        keys.intersection_update(r['keys'])
    keys=sorted(keys)
    n=len(keys)
    if n<3:
        raise ValueError('共同节点不足3；检查空间、网格及配准')
    available_affines=[r['affine'] for r in records if r['affine'] is not None]
    for affine in available_affines:
        if affine.shape!=(4,4) or not np.allclose(available_affines[0],affine,atol=1e-4,rtol=0):
            raise ValueError('源1mm网格affine不同；请先核对空间和分块网格')
    xyz=np.asarray(keys,dtype=float)/1000
    np.save(dest/'common_xyz.npy',xyz)
    rng=np.random.default_rng(args.seed)
    preview=np.sort(rng.choice(n,min(n,args.preview_nodes),replace=False))
    if n*(n-1)//2 <= args.sample_edges:
        ii,jj=np.triu_indices(n,1)
        sampling='all_unique_upper_triangle_edges'
    else:
        a=rng.integers(0,n,args.sample_edges)
        b=rng.integers(0,n-1,args.sample_edges)
        b+=b>=a
        ii,jj=np.minimum(a,b),np.maximum(a,b)
        sampling='uniform_undirected_edges_with_replacement'
    np.savez(dest/'shared_samples.npz',edge_i=ii,edge_j=jj,preview_indices=preview,
             edge_distance=np.linalg.norm(xyz[ii]-xyz[jj],axis=1))
    subjects=[]
    qc=[]
    for index,r in enumerate(records):
        log(f"prepare {index+1}/{len(records)}: {r['subject']}; common nodes={n:,}")
        cache=dest/f'subject_{index:03d}'
        cache.mkdir()
        lookup={k:i for i,k in enumerate(r['keys'])}
        mapping=np.array([lookup[k] for k in keys],dtype=np.int64)
        with np.load(r['feature_path'],allow_pickle=False) as f:
            features=np.asarray(f['features'],dtype=np.float32)
        z=factors(features)[mapping]
        x=features.astype(np.float64)
        sd=x.std(axis=0,ddof=1);sd[sd==0]=1
        standardized=((x-x.mean(axis=0))/sd).astype(np.float32)[mapping]
        rmat=np.load(r['matrix_path'],mmap_mode='r')
        rows=np.sort(rng.choice(n,min(n,16),replace=False))
        cols=np.sort(rng.choice(n,min(n,128),replace=False))
        actual=np.array([np.array(rmat[int(mapping[i])],copy=True)[mapping[cols]] for i in rows])
        transpose=np.array([np.array(rmat[int(mapping[i])],copy=True)[mapping[rows]] for i in cols]).T
        factor_error=float(np.max(np.abs(actual-z[rows]@z[cols].T)))
        symmetry_error=float(np.max(np.abs(actual-transpose)))
        if not np.isfinite(actual).all() or not np.isfinite(transpose).all() or max(factor_error,symmetry_error)>1e-3:
            raise ValueError(f"矩阵抽查未通过：{r['subject']}")
        del rmat
        np.save(cache/'mapping.npy',mapping)
        np.save(cache/'normalized_features.npy',z)
        np.save(cache/'standardized_features.npy',standardized)
        np.save(cache/'intensity.npy',features[mapping,38])
        row=dict(index=index,subject=r['subject'],original_nodes=len(features),common_nodes=n,
                 common_coverage=n/len(features),completion_record=r['completion'],
                 sampled_factor_max_error=factor_error,sampled_symmetry_max_error=symmetry_error,
                 zero_feature_rows=int(np.sum(np.linalg.norm(z,axis=1)==0)),
                 affine_available=r['affine'] is not None,matrix_GB=r['matrix_bytes']/1e9)
        qc.append(row)
        subjects.append(dict(**row,cache_dir=cache.name,feature_file=fingerprint(r['feature_path']),
                             matrix_file=fingerprint(r['matrix_path'])))
    manifest=dict(schema=1,input_root=str(source),subjects=subjects,common_nodes=n,
                  seed=args.seed,edge_sampling=sampling,edge_observations=len(ii),preview_nodes=len(preview),
                  normalization='standardize over ORIGINAL nodes, then intersect; reproduce step03 float32 order',
                  node_alignment='intersection of world xyz rounded to .001mm; this does not perform registration',
                  caveat='sampled checks do not certify a fully written matrix; anatomical alignment needs visual QC')
    manifest['dataset_id']=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
    json_write(dest/'manifest.json',manifest)
    csv_write(dest/'subject_qc.csv',qc)
    csv_write(dest/'subject_order.csv',[dict(index=r['index'],subject=r['subject']) for r in subjects])
    finish(dest,manifest)


if __name__=='__main__': run(main)
