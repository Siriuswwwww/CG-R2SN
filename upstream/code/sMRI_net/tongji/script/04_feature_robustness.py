"""Feature sensitivity; optionally repeat random feature-subset reconstructions."""
from stats_common import *


def row_normalize(x):
    x=np.asarray(x,dtype=np.float32)
    x=x-x.mean(axis=1,keepdims=True)
    scale=np.sqrt((x*x).sum(axis=1,keepdims=True));scale[scale==0]=1
    return x/scale


def main():
    p=parser('04: feature-block sensitivity; optional random feature subsets')
    p.add_argument('--random-repeats',type=int,default=0,help='0 skips random repeats; e.g. 1000 enables them')
    p.add_argument('--keep-features',type=int,default=31,help='Keep this many of the original 39 features per repeat')
    p.add_argument('--seed',type=int,default=43)
    args=p.parse_args()
    if args.random_repeats<0 or not 2<=args.keep_features<39: raise ValueError('Invalid repetition count / retained features')
    source,out=roots(args);prep,m=prepared(source,out)
    group=require_stage(out,'02_group_distribution',m)
    dest=stage(out,'04_feature_robustness')
    full=np.load(group/'edge_weights.npy')
    with np.load(prep/'shared_samples.npz') as f: ii,jj=f['edge_i'],f['edge_j']
    rows=[];patch=[];descriptors=[]
    for s,r in enumerate(m['subjects']):
        x=cache_array(prep,r,'standardized_features')
        a=edges_from(row_normalize(x[:,:27]),ii,jj)
        b=edges_from(row_normalize(x[:,27:]),ii,jj)
        patch.append(a);descriptors.append(b)
        rows.append(dict(subject=r['subject'],corr_full_vs_patch=pearson(full[s],a),corr_full_vs_descriptors=pearson(full[s],b)))
    csv_write(dest/'feature_block_sensitivity.csv',rows)
    np.savez_compressed(dest/'feature_block_edges.npz',patch=patch,descriptors=descriptors)
    fig,ax=plt.subplots(figsize=(9,5));positions=np.arange(len(rows))
    ax.plot(positions,[r['corr_full_vs_patch'] for r in rows],'o-',label='Full vs patch 27')
    ax.plot(positions,[r['corr_full_vs_descriptors'] for r in rows],'o-',label='Full vs descriptors 12')
    ax.set_xticks(positions,[r['subject'] for r in rows],rotation=90,fontsize=6)
    ax.set(ylabel='Sampled-edge Pearson r',title='Feature sensitivity, not a superiority test');ax.legend()
    figure_save(fig,dest,'feature_block_sensitivity')
    rng=np.random.default_rng(args.seed);random_rows=[]
    for repeat in range(args.random_repeats):
        selected=np.sort(rng.choice(39,args.keep_features,replace=False))
        mean=np.zeros(len(ii))
        for r in m['subjects']:
            x=cache_array(prep,r,'standardized_features')
            mean+=edges_from(row_normalize(x[:,selected]),ii,jj)/len(m['subjects'])
        random_rows.append(dict(iteration=repeat+1,feature_indices=','.join(map(str,selected)),
                                pearson_r=pearson(full.mean(axis=0),mean)))
        if repeat%10==0 or repeat+1==args.random_repeats: log(f'random feature repeats {repeat+1}/{args.random_repeats}')
    csv_write(dest/'random_feature_subsets.csv',random_rows)
    if random_rows:
        fig,ax=plt.subplots(figsize=(8,5));v=np.array([r['pearson_r'] for r in random_rows]);v=v[np.isfinite(v)]
        if len(v):ax.hist(v,bins=30)
        ax.set(xlabel='Correlation with full-feature group mean',ylabel='Repeated subsets',title=f'Random {args.keep_features}/39 features')
        figure_save(fig,dest,'random_feature_robustness')
    finish(dest,m,random_repeats=args.random_repeats,keep_features=args.keep_features,seed=args.seed,
           scope='shared sampled edges, weighted networks; normalization of each original feature fixed over original subject nodes',
           interpretation='custom 39-feature model; not a numerical replication of the paper 25-to-20 design')


if __name__=='__main__': run(main)
