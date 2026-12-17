"""Resumable per-subject exact graph analysis and shared G(n,m) references."""
from analysis_common import *
from packed_graph import packed_proportional, packed_binary_metrics


def graph_case(prep,m,out,subject,density,args,keep_graph=True):
    case=out/"graph_cache"/density_key(density)/f"subject_{subject['index']:04d}"
    case.mkdir(parents=True,exist_ok=True)
    state=dict(version=VERSION,dataset_id=m["dataset_id"],subject=subject["subject"],density=density,
               exact=True,positive_only=True,block_rows=args.block_rows,execution=execution_state())
    old=case/"STATE.json"
    if old.exists() and read_json(old)!=plain(state):
        raise ValueError("图缓存参数与本次不同，请换新输出目录")
    json_write(old,state)
    node_file=case/"node_metrics.npz";done=case/"DONE.json";graph=case/"binary_packbits.npy"
    if done.is_file():
        record=read_json(done)
        if node_file.is_file() and fingerprint(node_file)==record["node_file"]:
            log(f"跳过已完成病例：density={density:.0%}, {subject['subject']}")
            return record["metrics"],node_file,record["selection"]
        raise ValueError(f"已有完成记录但节点数据改变：{case}")
    graph_info=case/"graph_selection.json"
    if graph_info.is_file():
        saved=read_json(graph_info)
        if saved["state"]!=plain(state) or fingerprint(graph)!=saved["file"]:
            raise ValueError(f"二值图缓存改变：{graph}")
        selection=saved["selection"]
        packed=np.load(graph,mmap_mode="r")
    else:
        log(f"全共同节点精确筛选：{subject['subject']}, density={density:.0%}")
        packed,selection=packed_proportional(subject["matrix"]["path"],cache(prep,subject,"mapping"),
            graph,density=density,block_rows=args.block_rows,report=log)
        del packed
        json_write(graph_info,dict(state=state,selection=selection,file=fingerprint(graph)))
        packed=np.load(graph,mmap_mode="r")
    log(f"精确拓扑：{subject['subject']}，完整三角形计数和全部节点BFS")
    metrics,degree,clustering,efficiency=packed_binary_metrics(packed,m["common_nodes"],args.block_rows,report=log)
    del packed
    if metrics["undirected_edges"]!=selection["retained_undirected_edges"]:
        raise ValueError("图边数与筛选记录不一致")
    # Save the expensive per-node results BEFORE building large combined CSVs.
    npz_write(node_file,degree=degree,clustering=clustering,nodal_efficiency=efficiency)
    metrics=dict(subject=subject["subject"],density=density,**metrics,boundary_weight=selection["boundary_weight"])
    record=dict(state=state,metrics=metrics,selection=selection,node_file=fingerprint(node_file))
    json_write(done,record)
    if not keep_graph:
        # Only remove this program's generated temporary sensitivity graph, never inputs.
        graph.unlink()
        graph_info.unlink()
    return plain(metrics),node_file,selection


def graph_case_extended(prep,m,out,subject,density,args):
    """Keep original graph/topology; add checkpointed metrics only for real cases."""
    from cuda_node_extra import compute_extra,EXTRA_VERSION
    if not cuda_enabled():
        raise ValueError("新增三项正式指标只支持CUDA；CPU参考请运行node_extra_reference.py")
    metrics,node_file,selection=graph_case(prep,m,out,subject,density,args,keep_graph=True)
    case=node_file.parent
    packed_path=case/"binary_packbits.npy"
    if not packed_path.is_file():
        raise FileNotFoundError("新增指标需要该病例的二值图；请使用新版独立输出目录，不能直接复用已删图的旧缓存")
    began=time.monotonic()
    packed=np.load(packed_path,mmap_mode="r",allow_pickle=False)
    extra=compute_extra(packed,m["common_nodes"],args.block_rows,args.extra_batch_sources,
                        folder=case/"node_extra",report=log)
    del packed
    with np.load(node_file,allow_pickle=False) as data:
        arrays={key:np.array(data[key],copy=True) for key in data.files}
    arrays.update(extra)
    extended=case/"node_metrics_extended.npz"
    npz_write(extended,**arrays)
    metrics=dict(metrics,
        mean_betweenness_raw=float(extra["betweenness_raw"].mean()),
        mean_betweenness_normalized=float(extra["betweenness_normalized"].mean()),
        mean_average_neighbor_degree=float(extra["average_neighbor_degree"].mean()),
        mean_local_efficiency=float(extra["local_efficiency"].mean()))
    json_write(case/"EXTRA_DONE.json",dict(version=EXTRA_VERSION,metrics=metrics,
        node_file=fingerprint(extended),elapsed_this_call_seconds=time.monotonic()-began))
    return metrics,extended,selection


def generate_gnm(path,n,k,seed):
    """Uniform simple undirected G(n,m), exactly k unique edges, no loops."""
    rng=np.random.default_rng(seed)
    possible=n*(n-1)//2
    selected=rng.choice(possible,size=k,replace=False)
    starts=np.arange(n,dtype=np.int64)
    starts=starts*(2*n-starts-1)//2
    packed=np.lib.format.open_memmap(path,mode="w+",dtype=np.uint8,shape=(n,(n+7)//8))
    packed[:]=0
    for begin in range(0,k,500000):
        flat=selected[begin:begin+500000]
        i=np.searchsorted(starts,flat,side="right")-1
        j=flat-starts[i]+i+1
        np.bitwise_or.at(packed,(i,j//8),(1 << (7-j%8)).astype(np.uint8))
        np.bitwise_or.at(packed,(j,i//8),(1 << (7-i%8)).astype(np.uint8))
    packed.flush()
    return packed


def null_reference(m,out,density,args):
    folder=out/"random_reference_cache"/density_key(density)
    folder.mkdir(parents=True,exist_ok=True)
    state=dict(dataset_id=m["dataset_id"],version=VERSION,density=density,seed=args.seed,
               model="uniform G(n,m), same nodes and edges; NOT degree-preserving",block_rows=args.block_rows,
               execution=execution_state())
    state_file=folder/"STATE.json"
    if state_file.exists() and read_json(state_file)!=plain(state):
        raise ValueError("随机参照设置改变，请使用新输出目录")
    json_write(state_file,state)
    n=m["common_nodes"];k=int(np.floor(density*n*(n-1)/2+.5))
    rows=[]
    for repeat in range(args.random_graphs):
        repeat_started=time.monotonic()
        log(f"[06随机网络] 开始 {repeat+1}/{args.random_graphs}")
        record_path=folder/f"random_{repeat:04d}.json"
        if record_path.is_file():
            record=read_json(record_path)
            if record["state"]!=plain(state):
                raise ValueError("随机参照病例状态不一致")
            rows.append(record["metrics"])
            log(f"[06随机网络] 已完成 {repeat+1}/{args.random_graphs}：复用已有结果")
            continue
        seed=int(np.random.SeedSequence([args.seed,repeat,int(round(density*1e8))]).generate_state(1)[0])
        log(f"G(n,m)随机参照 {repeat+1}/{args.random_graphs}：全部 {n:,} 节点和 {k:,} 条边")
        temporary=folder/f"random_{repeat:04d}_temporary.npy"
        graph=generate_gnm(temporary,n,k,seed)
        metrics,*_=packed_binary_metrics(graph,n,args.block_rows,report=log)
        del graph
        if metrics["undirected_edges"]!=k:
            raise ValueError("随机网络生成边数错误")
        metrics=dict(repeat=repeat,seed=seed,**metrics)
        json_write(record_path,dict(state=state,metrics=metrics))
        temporary.unlink()
        rows.append(plain(metrics))
        log(f"[06随机网络] 已完成 {repeat+1}/{args.random_graphs} ({(repeat+1)/args.random_graphs:.1%})；本个{time.monotonic()-repeat_started:.1f}秒")
    return rows


def comparison_plots(rows,dest,name,title):
    metrics=("mean_clustering","global_efficiency","characteristic_path_length","largest_component_fraction")
    fig,axes=plt.subplots(2,2,figsize=(11,8))
    rng=np.random.default_rng(42)
    for ax,metric in zip(axes.flat,metrics):
        values=np.asarray([r[metric] for r in rows],dtype=float)
        finite=values[np.isfinite(values)]
        if len(finite):
            ax.boxplot([finite],positions=[1],widths=.25,showfliers=False)
            ax.scatter(1+rng.uniform(-.12,.12,len(finite)),finite,s=12,alpha=.65,color="#266e96")
        else:
            ax.text(.5,.5,"Undefined for disconnected full graphs",transform=ax.transAxes,
                    ha="center",va="center",fontsize=10,wrap=True)
        ax.set_xlim(.6,1.4)
        ax.set_xticks([1],["Subjects"])
        ax.set_title(metric)
        ax.set_ylabel("Value")
    fig.suptitle(title)
    fig_save(fig,dest,name)
