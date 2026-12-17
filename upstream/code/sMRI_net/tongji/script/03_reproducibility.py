"""Subject similarity, leave-one-out and repeated split-half of weighted networks."""
from stats_common import *


def main():
    p=parser('03: exploratory consistency; no test-retest ICC')
    p.add_argument('--repeats',type=int,default=1000)
    p.add_argument('--seed',type=int,default=2026)
    args=p.parse_args()
    if args.repeats<1: raise ValueError('--repeats must be positive')
    source,out=roots(args);prep,m=prepared(source,out)
    group=require_stage(out,'02_group_distribution',m)
    dest=stage(out,'03_reproducibility')
    edges=np.load(group/'edge_weights.npy')
    names=[r['subject'] for r in m['subjects']];count=len(names)
    corr=np.array([[pearson(a,b) for b in edges] for a in edges])
    csv_write(dest/'subject_similarity.csv',[dict(subject=name,**{f'subject_{j:03d}':corr[i,j] for j in range(count)}) for i,name in enumerate(names)])
    csv_write(dest/'leave_one_out.csv',[dict(subject=names[s],correlation_to_others_mean=pearson(edges[s],np.delete(edges,s,axis=0).mean(axis=0))) for s in range(count)])
    rng=np.random.default_rng(args.seed);splits=[];seen=set()
    for repeat in range(args.repeats):
        a=np.sort(rng.choice(count,count//2,replace=False));b=np.setdiff1d(np.arange(count),a)
        key=tuple(a)
        if len(a)==len(b): key=min(key,tuple(b))
        seen.add(key)
        splits.append(dict(iteration=repeat+1,group_a=','.join(map(str,a)),group_b=','.join(map(str,b)),
                           pearson_r=pearson(edges[a].mean(axis=0),edges[b].mean(axis=0))))
    csv_write(dest/'split_half.csv',splits)
    values=np.array([r['pearson_r'] for r in splits]);values=values[np.isfinite(values)]
    json_write(dest/'split_summary.json',dict(iterations=args.repeats,unique_partitions=len(seen),seed=args.seed,
        median=float(np.median(values)) if len(values) else None,
        percentiles_2p5_97p5=np.percentile(values,[2.5,97.5]) if len(values) else None,
        scope='same sampled edges for all subjects; no binary threshold',
        interpretation='split distribution, NOT population CI; repeated splits are not independent subjects; no ICC'))
    matrix_plot(corr,dest,'subject_similarity','Subject similarity: shared sampled edges',labels=names,limits=(-1,1))
    fig,ax=plt.subplots(figsize=(8,5))
    if len(values): ax.hist(values,bins=30)
    ax.set(xlabel='Correlation of split mean networks',ylabel='Repeated splits',title=f'Split-half: {len(seen)} distinct partitions')
    figure_save(fig,dest,'split_half')
    finish(dest,m)


if __name__=='__main__': run(main)
