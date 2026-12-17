"""All-edge sensitivity to 27 patch / 12 descriptor channels; optional random feature subsets."""
from analysis_common import *


def compare(full,subset,edges):
    sa,qa,_=dot_summary(full)
    sb,qb,_=dot_summary(subset)
    return correlation_from_moments(edge_dot(full,subset),sa,sb,qa,qb,edges)


def main():
    args=parser(__doc__).parse_args()
    source,out=roots(args);prep,m=prepared(source,out)
    dest,done=stage(out,"08",m,dict(repeats=args.feature_repeats,keep=args.keep_features,seed=args.seed))
    if done:
        return
    rows=[]
    for r in m["subjects"]:
        full=cache(prep,r,"normalized")
        x=cache(prep,r,"standardized")
        patch=row_norm(x[:,:27]);descriptors=row_norm(x[:,27:])
        rows.append(dict(subject=r["subject"],full_vs_patch27_r=compare(full,patch,m["common_edges"]),
                         full_vs_descriptors12_r=compare(full,descriptors,m["common_edges"])))
        log(f"完整共同节点和全部边的特征敏感性：{r['subject']}")
    csv_write(dest/"feature_block_correlations.csv",rows)
    fig,ax=plt.subplots(figsize=(8,5));rng=np.random.default_rng(args.seed)
    for index,key in enumerate(("full_vs_patch27_r","full_vs_descriptors12_r")):
        values=np.asarray([r[key] for r in rows]);good=values[np.isfinite(values)]
        if len(good):
            ax.boxplot([good],positions=[index],widths=.3,showfliers=False)
            ax.scatter(index+rng.uniform(-.1,.1,len(good)),good,s=12,alpha=.7)
    ax.set_xticks([0,1],["Full vs patch 27","Full vs descriptors 12"])
    ax.set(ylabel="All-edge Pearson r",title="Feature sensitivity, not a feature superiority test")
    fig_save(fig,dest,"feature_block_sensitivity")
    random_rows=[]
    for repeat in range(args.feature_repeats):
        columns=np.sort(rng.choice(39,args.keep_features,replace=False))
        for r in m["subjects"]:
            subset=row_norm(cache(prep,r,"standardized")[:,columns])
            value=compare(cache(prep,r,"normalized"),subset,m["common_edges"])
            random_rows.append(dict(repeat=repeat,subject=r["subject"],kept_features=args.keep_features,
                columns_0_based=";".join(map(str,columns)),full_vs_subset_r=value))
        csv_write(dest/"random_feature_correlations.csv",random_rows)
        log(f"随机特征子集 {repeat+1}/{args.feature_repeats}")
    finish(dest,random_feature_repeats=args.feature_repeats,
        scope="all common nodes and all unique edges via low-rank moment identities",
        normalization="original subject-node column standardization preserved; selected channels row-centered and L2-normalized",
        caution="27 and 12 channel subsets overlap the 39 channel reference and have unequal dimensions; larger correlation is not superiority",
        distinction="per-subject network correlations, not the paper's correlation between two group-average networks")


if __name__=="__main__":
    run(main)
