"""Repeated random splits of subjects; correlate the two group-mean weighted networks."""
from analysis_common import *


def main():
    args=parser(__doc__).parse_args()
    source,out=roots(args)
    prep,m=prepared(source,out)
    previous=require(out,"03")
    dest,done=stage(out,"04",m,dict(repeats=args.split_repeats,seed=args.seed))
    if done:
        return
    centered=np.load(previous/"centered_edge_gram.npy")
    s=len(m["subjects"]);half=s//2;rng=np.random.default_rng(args.seed)
    rows=[];seen=set()
    last=0.
    for repeat in range(args.split_repeats):
        first=np.sort(rng.choice(s,half,replace=False));second=np.setdiff1d(np.arange(s),first)
        key=tuple(first.tolist())
        if len(first)==len(second):
            key=min(key,tuple(second.tolist()))
        seen.add(key)
        a=np.zeros(s);b=np.zeros(s);a[first]=1/len(first);b[second]=1/len(second)
        rows.append(dict(repeat=repeat,group_a_indices=";".join(map(str,first)),
                         group_b_indices=";".join(map(str,second)),
                         group_mean_edge_r=correlation_from_gram(centered,a,b)))
        last=report_progress('04拆分稳定性',repeat+1,args.split_repeats,last)
    csv_write(dest/"split_correlations.csv",rows)
    values=np.asarray([r["group_mean_edge_r"] for r in rows]);finite=values[np.isfinite(values)]
    result=describe(values)
    result.update(unique_splits=len(seen),repeats=args.split_repeats,group_sizes=[half,s-half],
        percentile_2p5=float(np.percentile(finite,2.5)) if len(finite) else None,
        percentile_97p5=float(np.percentile(finite,97.5)) if len(finite) else None,
        interpretation="repeated-split variability, NOT independent-sample confidence interval or test-retest ICC")
    json_write(dest/"split_summary.json",result)
    fig,ax=plt.subplots(figsize=(9,5))
    ax.hist(finite,bins=min(40,max(5,len(seen))),color="#568a83",edgecolor="white")
    if len(finite):
        ax.axvline(np.median(finite),color="black",linestyle="--",label="Median")
        ax.legend()
    ax.set(xlabel="Correlation of two group-mean networks",ylabel="Repeated splits",
           title=f"Group stability: {half} vs {s-half} subjects; ALL common edges")
    fig_save(fig,dest,"split_stability")
    finish(dest,**result)


if __name__=="__main__":
    run(main)
