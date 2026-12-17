"""Exact full-node topology across predeclared densities; no selection by significance."""
from analysis_common import *
from graph_analysis import graph_case


def main():
    args=parser(__doc__).parse_args()
    source,out=roots(args);prep,m=prepared(source,out)
    densities=sorted(set(args.densities+[args.density]))
    dest,done=stage(out,"07",m,dict(densities=densities,primary=args.density,block_rows=args.block_rows))
    if done:
        return
    rows=[]
    for density in densities:
        log(f"[07多密度] 开始密度{density:.0%}；共{len(m['subjects'])}例")
        for case_index,r in enumerate(m["subjects"],start=1):
            metrics,_,_=graph_case(prep,m,out,r,density,args,keep_graph=(density==args.density))
            rows.append(metrics)
            csv_write(dest/"density_subject_metrics.csv",rows)
            log(f"[07多密度] 密度{density:.0%}完成 {case_index}/{len(m['subjects'])}；全部任务{len(rows)}/{len(densities)*len(m['subjects'])}")
    names=("mean_clustering","global_efficiency","characteristic_path_length","largest_component_fraction")
    summary=[]
    for density in densities:
        selected=[r for r in rows if r["density"]==density]
        for metric in names:
            summary.append(dict(density=density,metric=metric,**describe([r[metric] for r in selected])))
    csv_write(dest/"density_group_summary.csv",summary)
    fig,axes=plt.subplots(2,2,figsize=(11,8))
    for ax,metric in zip(axes.flat,names):
        array=np.asarray([[next(r[metric] for r in rows if r["subject"]==subject["subject"] and r["density"]==d)
                           for d in densities] for subject in m["subjects"]],dtype=float)
        for row in array:
            ax.plot(densities,row,color="#7798ae",alpha=.15,lw=.7)
        mean=np.full(len(densities),np.nan);lo=mean.copy();hi=mean.copy()
        for i in range(len(densities)):
            finite=array[np.isfinite(array[:,i]),i]
            if len(finite):
                mean[i]=finite.mean();lo[i],hi[i]=np.percentile(finite,[25,75])
        if not np.isfinite(array).any():
            ax.text(.5,.5,"Undefined for disconnected full graphs",transform=ax.transAxes,ha="center",fontsize=9)
        ax.plot(densities,mean,"o-",color="#125b85",label="Subject mean")
        ax.fill_between(densities,lo,hi,color="#125b85",alpha=.15,label="Subject IQR")
        ax.axvline(args.density,color="gray",linestyle="--")
        ax.set(title=metric,xlabel="Retained edge density",ylabel="Value")
    axes[0,0].legend(fontsize=8)
    fig_save(fig,dest,"density_sensitivity")
    finish(dest,densities=densities,scope="all common nodes; exact triangles and all-source BFS at every density",
        random_references="small-world random comparison is only computed at primary density in module06",
        storage="non-primary binary graphs deleted only after per-case metric checkpoints; original weighted inputs untouched")


if __name__=="__main__":
    run(main)
