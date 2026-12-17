"""Small-world comparison against repeated shared same-N, same-edge-count G(n,m) graphs."""
from analysis_common import *
from graph_analysis import null_reference


def main():
    args=parser(__doc__).parse_args()
    source,out=roots(args);prep,m=prepared(source,out)
    previous=require(out,"05")
    state=read_json(previous/"STATE.json")
    if state["parameters"]["density"]!=args.density:
        raise ValueError("主密度与05不一致")
    dest,done=stage(out,"06",m,dict(density=args.density,random_graphs=args.random_graphs,
                                  seed=args.seed,block_rows=args.block_rows,null_model="G(n,m)"))
    if done:
        return
    references=null_reference(m,out,args.density,args)
    csv_write(dest/"random_graph_metrics.csv",references)
    with (previous/"individual_metrics.csv").open(encoding="utf-8-sig",newline="") as stream:
        real=list(csv.DictReader(stream))
    random_c=np.asarray([r["mean_clustering"] for r in references],dtype=float)
    random_l=np.asarray([r["characteristic_path_length"] for r in references],dtype=float)
    cmean=float(random_c.mean())
    # Full-network path comparison is undefined when any reference is disconnected.
    lmean=float(random_l.mean()) if np.isfinite(random_l).all() else float("nan")
    rows=[]
    for case_index,r in enumerate(real,start=1):
        c=float(r["mean_clustering"])
        l=float(r["characteristic_path_length"]) if r["characteristic_path_length"] else float("nan")
        gamma=c/cmean if cmean>0 else float("nan")
        lam=l/lmean if np.isfinite(lmean) and lmean>0 else float("nan")
        sigma=gamma/lam if np.isfinite(lam) and lam>0 else float("nan")
        rows.append(dict(subject=r["subject"],density=args.density,real_clustering=c,real_path_length=l,
                         random_clustering_mean=cmean,random_path_mean=lmean,gamma=gamma,lambda_ratio=lam,sigma=sigma))
        log(f"[06小世界指标] 已完成 {case_index}/{len(real)}：{r['subject']}")
    csv_write(dest/"small_world_metrics.csv",rows)
    json_write(dest/"random_reference_summary.json",dict(model="G(n,m), not degree-preserving or spatially constrained",
        graphs=args.random_graphs,shared_across_subjects=True,
        why_shared="All subjects have the same common node count and exactly the same retained edge count",
        clustering=describe(random_c),path_length=describe(random_l),
        monte_carlo_note="20 is an exploratory default, not a universal publication standard; assess stability and increase as resources allow"))
    log('[06绘图] 开始输出小世界指标及真实/随机网络对比图')
    fig,axes=plt.subplots(1,3,figsize=(12,4))
    for ax,key in zip(axes,("gamma","lambda_ratio","sigma")):
        values=np.asarray([r[key] for r in rows]);good=values[np.isfinite(values)]
        ax.scatter(np.arange(len(values)),values,s=18,color="#276f8f")
        ax.axhline(1,color="gray",linestyle="--")
        if not len(good):
            ax.text(.5,.5,"Undefined: disconnected full graphs",transform=ax.transAxes,ha="center",fontsize=9)
        ax.set(title=key,xlabel="Subject index",ylabel="Ratio")
    fig_save(fig,dest,"small_world_ratios")
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    rng=np.random.default_rng(args.seed)
    for ax,real_key,random_values,label in ((axes[0],"real_clustering",random_c,"Clustering"),
                                           (axes[1],"real_path_length",random_l,"Path length")):
        real_values=np.asarray([r[real_key] for r in rows],dtype=float)
        for x,values,color in ((0,real_values,"#276f8f"),(1,random_values,"#9a775e")):
            finite=values[np.isfinite(values)]
            if len(finite):
                ax.boxplot([finite],positions=[x],widths=.3,showfliers=False)
                ax.scatter(x+rng.uniform(-.12,.12,len(finite)),finite,s=12,alpha=.6,color=color)
            else:
                ax.text(.15,.5,"Undefined\n(disconnected)",transform=ax.transAxes,ha="center",fontsize=9)
        ax.set_xticks([0,1],["Subjects","Random realizations"]);ax.set_title(label)
    fig_save(fig,dest,"real_vs_random")
    finish(dest,scope="full common-node real and random graphs; no sampled topology estimators",
        interpretation="descriptive topology relative to the stated null; sigma>1 alone is not proof of biological meaning",
        disconnected="gamma remains available; lambda/sigma undefined for disconnected real or reference full graphs")


if __name__=="__main__":
    run(main)
