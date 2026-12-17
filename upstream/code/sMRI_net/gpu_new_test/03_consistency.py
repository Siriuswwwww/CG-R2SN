"""All-edge subject Pearson similarities from exact low-rank edge moments (no edge sampling)."""
from analysis_common import *


def main():
    args=parser(__doc__).parse_args()
    source,out=roots(args)
    prep,m=prepared(source,out)
    dest,done=stage(out,"03",m,{})
    if done:
        return
    subjects=m["subjects"];s=len(subjects);edges=m["common_edges"]
    totals=np.zeros(s);squares=np.zeros(s);dots=np.zeros((s,s))
    for i,r in enumerate(subjects):
        log(f"[03读取] 被试 {i+1}/{len(subjects)}：{r['subject']}")
        z=cache(prep,r,"normalized")
        totals[i],squares[i],_=dot_summary(z)
        dots[i,i]=squares[i]
    for i,r in enumerate(subjects):
        z=cache(prep,r,"normalized")
        for j in range(i+1,s):
            value=edge_dot(z,cache(prep,subjects[j],"normalized"))
            dots[i,j]=dots[j,i]=value
        log(f"全连接被试间矩：{i+1}/{s}，所有共同节点，无边抽样")
    centered=dots-np.outer(totals,totals)/edges
    variance=np.maximum(np.diag(centered),0)
    denominator=np.sqrt(np.outer(variance,variance))
    similarity=np.divide(centered,denominator,out=np.full_like(centered,np.nan),where=denominator>1e-18)
    similarity=np.clip(similarity,-1,1)
    npy_write(dest/"subject_similarity.npy",similarity)
    npy_write(dest/"centered_edge_gram.npy",centered)
    npz_write(dest/"edge_moments.npz",sum=totals,square_sum=squares,edge_dot=dots,edges=np.array(edges))
    labels=[r["subject"] for r in subjects]
    matrix_picture(similarity,dest,"subject_similarity_full","Subject similarity: ALL common edges",(-1,1),labels=labels)
    pairs=[dict(subject_a=labels[i],subject_b=labels[j],pearson_r=similarity[i,j]) for i in range(s) for j in range(i+1,s)]
    csv_write(dest/"subject_pair_similarity.csv",pairs)
    rows=[]
    for i,r in enumerate(subjects):
        a=np.zeros(s);a[i]=1
        b=np.ones(s)/(s-1);b[i]=0
        values=np.delete(similarity[i],i)
        rows.append(dict(subject=r["subject"],mean_similarity_to_others=float(np.nanmean(values)),
                         leave_one_out_group_r=correlation_from_gram(centered,a,b)))
    csv_write(dest/"subject_similarity_summary.csv",rows)
    values=np.asarray([r["pearson_r"] for r in pairs]);finite=values[np.isfinite(values)]
    fig,ax=plt.subplots(figsize=(9,5))
    ax.hist(finite,bins=min(40,max(5,len(finite)//3)),color="#6f9fc5",edgecolor="white")
    ax.set(xlabel="Between-subject edge-pattern Pearson r",ylabel="Subject pairs",title="Pairwise subject similarity (descriptive)")
    fig_save(fig,dest,"pair_similarity_distribution")
    json_write(dest/"similarity_statistics.json",describe(values))
    finish(dest,scope="ALL unique off-diagonal edges using low-rank moment identities; no node/edge samples",
        precision="reconstructs original float32 normalized features; differs from stored float32 matrix rounding at about machine precision",
        inference="descriptive r only; no independent-edge p-values; not test-retest reliability")


if __name__=="__main__":
    run(main)
