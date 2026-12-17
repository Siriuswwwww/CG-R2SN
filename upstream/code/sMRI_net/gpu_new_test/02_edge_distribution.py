"""All-edge group mean/SD; full native-resolution heatmaps; histogram + Gaussian density."""
from analysis_common import *
from scipy.ndimage import gaussian_filter1d


def main():
    args = parser(__doc__).parse_args()
    source,out = roots(args)
    prep,m = prepared(source,out)
    dest,done = stage(out,"02",m,dict(bandwidth=args.kde_bandwidth,fine_bins=2000,display_bins=80))
    if done:
        return
    n,subjects = m["common_nodes"],m["subjects"]
    s = len(subjects)
    edges = m["common_edges"]
    # Two full float32 matrices plus bounded float64 working blocks.
    import shutil
    needed = 2*n*n*4 + 512*1024**2
    if shutil.disk_usage(dest).free < needed:
        raise RuntimeError(f"完整均值/SD矩阵至少需约{needed/1e9:.2f}GB可用空间，PNG另需空间")
    mean = np.lib.format.open_memmap(dest/"mean_weighted.npy", mode="w+", dtype=np.float32, shape=(n,n))
    sd = np.lib.format.open_memmap(dest/"sd_weighted.npy", mode="w+", dtype=np.float32, shape=(n,n))
    fine_edges = np.linspace(-1,1,2001)
    hist = np.zeros((s,2000),dtype=np.int64)
    sums=np.zeros(s);squares=np.zeros(s);negative=np.zeros(s,dtype=np.int64);counts=np.zeros(s,dtype=np.int64)
    # Ordinary small arrays avoid holding one open memmap/file descriptor per subject.
    maps=[np.load(prep/r["cache"]/"mapping.npy",allow_pickle=False) for r in subjects]
    if cuda_enabled():
        from cuda_weighted import accumulate
        hist,sums,squares,negative,counts=accumulate(subjects,maps,n,args.block_rows,fine_edges,
            mean,sd,saved_rows,log)
    else:
        for begin in range(0,n,args.block_rows):
            end=min(n,begin+args.block_rows)
            mu=np.zeros((end-begin,n));m2=np.zeros_like(mu)
            for subject_index,r in enumerate(subjects):
                block=saved_rows(r,maps[subject_index],begin,end).astype(np.float64)
                if not np.isfinite(block).all() or np.max(np.abs(block))>1.0001:
                    raise ValueError(f"存在无效相关值：{r['subject']}, row {begin}")
                delta=block-mu
                mu+=delta/(subject_index+1)
                m2+=delta*(block-mu)
                for local,i in enumerate(range(begin,end)):
                    values=block[local,i+1:]
                    sums[subject_index]+=values.sum()
                    squares[subject_index]+=np.square(values).sum()
                    negative[subject_index]+=np.count_nonzero(values<0)
                    counts[subject_index]+=len(values)
                    hist[subject_index]+=np.histogram(np.clip(values,-1,1),bins=fine_edges)[0]
            mean[begin:end]=mu
            sd[begin:end]=np.sqrt(np.maximum(m2/(s-1),0))
            log(f"全部节点/边均值与SD：rows {end:,}/{n:,}")
    mean.flush();sd.flush()
    if not np.all(counts==edges) or not np.all(hist.sum(axis=1)==edges):
        raise RuntimeError("全上三角边数检查失败")
    means=sums/edges
    variance=np.maximum((squares-sums*sums/edges)/(edges-1),0)
    csv_write(dest/"subject_edge_summary.csv",[dict(subject=r["subject"],nodes=n,edges=edges,
        mean_weight=means[i],within_subject_edge_sd=np.sqrt(variance[i]),
        negative_fraction=negative[i]/edges,scope="all unique off-diagonal edges") for i,r in enumerate(subjects)])
    width=fine_edges[1]-fine_edges[0]
    density=hist/edges/width
    # Binned Gaussian KDE: ALL edges enter the fine histogram; no sampled-edge KDE.
    curves=gaussian_filter1d(density,args.kde_bandwidth/width,axis=1,mode="reflect")
    curves/=curves.sum(axis=1,keepdims=True)*width
    centers=(fine_edges[1:]+fine_edges[:-1])/2
    coarse=hist.reshape(s,80,25).sum(axis=2)/edges/(2/80)
    coarse_centers=np.linspace(-1+1/80,1-1/80,80)
    fig,ax=plt.subplots(figsize=(10,6))
    ax.bar(coarse_centers,coarse.mean(axis=0),width=2/80,color="#d9dfe5",alpha=.8,label="Mean normalized histogram")
    ax.plot(centers,curves.mean(axis=0),color="#155a8a",lw=2,label="Mean binned Gaussian KDE")
    lower,upper=np.percentile(curves,[25,75],axis=0)
    ax.fill_between(centers,lower,upper,color="#155a8a",alpha=.18,label="Between-subject 25-75% range (not CI)")
    ax.set(xlabel="Weighted similarity (Pearson r)",ylabel="Probability density",xlim=(-1,1),
           title=f"Group edge distribution: {s} subjects, ALL {edges:,} common edges")
    ax.legend(fontsize=8)
    fig_save(fig,dest,"group_edge_distribution")
    npz_write(dest/"edge_density_curves.npz",x=centers,curves=curves,histogram_counts=hist,
              histogram_edges=fine_edges,subjects=np.asarray([r["subject"] for r in subjects],dtype=str))
    xyz=np.load(prep/"common_xyz.npy")
    matrix_picture(mean,dest,"mean_weighted_full","Mean weighted network: ALL common nodes",(-1,1),coords=xyz)
    max_sd=0.
    sd_hist=np.zeros(1000,dtype=np.int64)
    sd_bins=np.linspace(0,2,1001)
    for begin in range(0,n,args.block_rows):
        end=min(n,begin+args.block_rows)
        for local,i in enumerate(range(begin,end)):
            values=np.asarray(sd[begin+local,i+1:])
            if len(values):
                max_sd=max(max_sd,float(values.max()))
                sd_hist+=np.histogram(values,bins=sd_bins)[0]
    matrix_picture(sd,dest,"sd_weighted_full","Between-subject SD: ALL common nodes",(0,max(max_sd,.001)),coords=xyz,cmap="viridis")
    fig,ax=plt.subplots(figsize=(9,5))
    ax.bar((sd_bins[:-1]+sd_bins[1:])/2,sd_hist,width=.002,color="#4b8c83")
    ax.set(xlim=(0,max(max_sd,.01)),xlabel="Between-subject edge SD",ylabel="Unique edges",title="SD of ALL corresponding edges")
    fig_save(fig,dest,"between_subject_edge_sd_distribution")
    del mean,sd
    finish(dest,scope="all common nodes and ALL unique edges; full NxN mean/SD PNG+NPY",
        kde="Gaussian smoothing of 2000-bin all-edge histogram; reflecting boundaries; normalized within [-1,1]",
        variability_band="between-subject 25-75 percentiles, not a confidence interval",diagnostic_labels_used=False)


if __name__=="__main__":
    run(main)
