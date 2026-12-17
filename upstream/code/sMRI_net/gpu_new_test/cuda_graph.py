"""CuPy + custom CUDA bitsets; exact full graph triangles and all-source BFS."""
from __future__ import annotations
import shutil
import time
import os
import numpy as np
from gpu_runtime import get_runtime


def progress(name,done,total,last,report):
    now=time.monotonic()
    if done==total or now-last>=float(os.environ.get('SMRI_PROGRESS_SECONDS','2')):
        report(f"[CUDA] {name}: {done:,}/{total:,} ({done/total:.1%})")
        return now
    return last


def memory_check(required):
    runtime=get_runtime();cp=runtime.cp
    cp.get_default_memory_pool().free_all_blocks()
    free,total=cp.cuda.runtime.memGetInfo()
    if required+64*1024**2>free:
        raise RuntimeError(f"CUDA显存不足：本步骤至少需约{(required+64*1024**2)/1e9:.3f}GB，当前可用{free/1e9:.3f}GB。请释放/申请GPU资源；不改用节点抽样。")


def load_words(packed,n,block_rows):
    runtime=get_runtime();cp=runtime.cp
    words=(n+31)//32;row_bytes=(n+7)//8
    if packed.shape!=(n,row_bytes) or packed.dtype!=np.uint8:
        raise ValueError("按位图需为uint8、shape=(N,ceil(N/8))")
    if n%8 and np.any(np.asarray(packed[:,-1])&((1<<(8-n%8))-1)):
        raise ValueError("按位图末尾填充位非零")
    memory_check(n*words*4+max(1,block_rows)*row_bytes)
    graph=cp.empty((n,words),dtype=cp.uint32)
    kernel=runtime.kernel("bytes_to_words")
    for begin in range(0,n,block_rows):
        end=min(n,begin+block_rows);count=end-begin
        data=cp.asarray(np.asarray(packed[begin:end]),blocking=True)
        kernel(((count*words+255)//256,),(256,),
               (data,graph[begin:end],np.int32(count),np.int32(n),np.int32(row_bytes),np.int32(words)))
    return graph


def graph_arrays(packed,n,block_rows,report):
    runtime=get_runtime();cp=runtime.cp
    runtime.clear_cache()
    graph=load_words(packed,n,block_rows);words=(n+31)//32
    degree=cp.empty(n,dtype=cp.uint64);closed=cp.empty(n,dtype=cp.uint64)
    report(f"[CUDA] 三角形计数开始：0/{n:,}")
    runtime.kernel("degrees")((n,),(128,),(graph,degree,np.int32(n),np.int32(words)))
    chunk=max(64,block_rows*4);last=time.monotonic()
    for begin in range(0,n,chunk):
        end=min(n,begin+chunk)
        runtime.kernel("closed_triplets")((end-begin,),(128,),
            (graph,closed,np.int32(n),np.int32(words),np.int32(begin),np.int32(end)))
        cp.cuda.get_current_stream().synchronize()
        last=progress("exact triangles, ALL nodes",end,n,last,report)
    degree_host=cp.asnumpy(degree).astype(np.int64)
    closed_host=cp.asnumpy(closed).astype(np.int64)
    distances=np.zeros(n,dtype=np.uint64);inverses=np.zeros(n);representatives=np.empty(n,dtype=np.int32)
    reached_host=np.empty(n,dtype=np.uint64)
    batch=min(n,runtime.settings["batch_sources"])
    # Three per-batch bitsets plus scalar accumulators; no NxN distance array.
    memory_check(batch*words*4*3+batch*64)
    last=time.monotonic()
    report(f"[CUDA] 全起点最短路径开始：0/{n:,}")
    for begin in range(0,n,batch):
        end=min(n,begin+batch);count=end-begin
        visited=cp.zeros((count,words),dtype=cp.uint32)
        frontier=cp.zeros_like(visited);following=cp.zeros_like(visited)
        reached=cp.ones(count,dtype=cp.uint64)
        distance_sum=cp.zeros(count,dtype=cp.uint64);inverse_sum=cp.zeros(count,dtype=cp.float64)
        counts=cp.ones(count,dtype=cp.uint32);reps=cp.empty(count,dtype=cp.int32)
        runtime.kernel("initialize_bfs")(((count+127)//128,),(128,),
            (visited,frontier,np.int32(count),np.int32(words),np.int32(begin)))
        for level in range(1,n+1):
            runtime.kernel("expand_bfs")(((words+127)//128,count),(128,),
                (graph,visited,frontier,following,counts,np.int32(n),np.int32(words)))
            runtime.kernel("commit_bfs")((count,),(128,),
                (visited,frontier,following,reached,distance_sum,inverse_sum,counts,np.int32(words),np.int32(level)))
            count_values=cp.asnumpy(counts);reach_values=cp.asnumpy(reached)
            if not np.any((count_values>0)&(reach_values<n)):
                break
        else:
            raise RuntimeError("CUDA BFS未在N步内收敛")
        runtime.kernel("component_representative")((count,),(128,),
            (visited,reps,np.int32(n),np.int32(words)))
        distances[begin:end]=cp.asnumpy(distance_sum)
        inverses[begin:end]=cp.asnumpy(inverse_sum)
        representatives[begin:end]=cp.asnumpy(reps)
        reached_host[begin:end]=reach_values
        last=progress("exact BFS sources, ALL nodes",end,n,last,report)
        del visited,frontier,following,reached,distance_sum,inverse_sum,counts,reps
    del graph,degree,closed
    return degree_host,closed_host,distances,inverses,representatives,reached_host


def automatic_kernel_check(report):
    runtime=get_runtime()
    if runtime.graph_smoke_checked:
        return
    report('[CUDA CHECK] 开始基础三角形/BFS真机自检')
    from packed_graph import _cpu_packed_binary_metrics
    # Includes padding across multiple 32-bit words, disconnected nodes and a path.
    examples=[]
    graph=np.zeros((7,7),dtype=np.uint8)
    for i,j in ((0,1),(1,2),(2,0),(2,3),(4,5)):
        graph[i,j]=graph[j,i]=1
    examples.append(graph)
    rng=np.random.default_rng(246)
    graph=np.triu((rng.random((65,65))<.12).astype(np.uint8),1);graph+=graph.T
    examples.append(graph)
    graph=np.zeros((33,33),dtype=np.uint8)
    for i in range(32):
        graph[i,i+1]=graph[i+1,i]=1
    examples.append(graph)
    for a in examples:
        packed=np.packbits(a,axis=1,bitorder="big");n=len(a)
        cpu,degree,clustering,efficiency=_cpu_packed_binary_metrics(packed,n,16,report=lambda message:None)
        values=graph_arrays(packed,n,16,lambda message:None)
        gpu,gd,gc,ge=assemble_metrics(values,n)
        np.testing.assert_array_equal(degree,gd)
        np.testing.assert_allclose(clustering,gc,rtol=0,atol=1e-12)
        np.testing.assert_allclose(efficiency,ge,rtol=0,atol=1e-12)
        for key in cpu:
            np.testing.assert_allclose(cpu[key],gpu[key],rtol=1e-12,atol=1e-12,equal_nan=True)
    runtime.graph_smoke_checked=True
    report("[CUDA] 真机内核自检通过：三角形、全部起点BFS、断连/孤立节点及32位边界填充均与CPU一致")


def assemble_metrics(values,n):
    degree,closed,distance_sum,inverse_sum,reps,reached=values
    _,labels,sizes=np.unique(reps,return_inverse=True,return_counts=True)
    if not np.array_equal(reached,sizes[labels]):
        raise RuntimeError("CUDA连通分量大小与每个起点可达数不一致")
    largest=int(np.argmax(sizes));largest_size=int(sizes[largest])
    possible=degree*(degree-1)
    clustering=np.divide(closed,possible,out=np.zeros(n),where=possible>0)
    efficiency=inverse_sum/(n-1)
    path_total=int(distance_sum.sum(dtype=np.uint64))
    largest_path=int(distance_sum[labels==largest].sum(dtype=np.uint64))
    metrics=dict(nodes=n,undirected_edges=int(degree.sum()//2),
        actual_density=float(degree.sum()/(n*(n-1))),mean_degree=float(degree.mean()),
        mean_clustering=float(clustering.mean()),transitivity=float(closed.sum()/possible.sum()) if possible.sum() else 0.,
        global_efficiency=float(efficiency.mean()),connected_components=len(sizes),
        isolates=int(np.count_nonzero(degree==0)),largest_component_fraction=largest_size/n,
        characteristic_path_length=path_total/(n*(n-1)) if len(sizes)==1 else float("nan"),
        largest_component_path_length=largest_path/(largest_size*(largest_size-1)) if largest_size>1 else float("nan"),
        reachable_pair_fraction=float(np.sum(sizes*(sizes-1))/(n*(n-1))))
    return metrics,degree,clustering,efficiency


def binary_metrics(packed,n,block_rows=128,report=print):
    if n<3 or block_rows<1:
        raise ValueError("节点数或分块大小无效")
    automatic_kernel_check(report)
    report(f"[CUDA] 全图精确计算：N={n:,}；所有节点保留；无采样")
    return assemble_metrics(graph_arrays(packed,n,block_rows,report),n)


def find_cutoff(upper,kth,report):
    runtime=get_runtime();cp=runtime.cp
    runtime.clear_cache()
    free,_=cp.cuda.runtime.memGetInfo()
    data=partitioned=None
    if free>=upper.nbytes*6+256*1024**2:
        try:
            report(f"[CUDA] 精确阈值：将全部{len(upper):,}条上三角边送入GPU选择")
            data=cp.asarray(upper,blocking=True)
            partitioned=cp.partition(data,kth)
            cutoff=float(partitioned[kth].item())
            above=int(cp.count_nonzero(data>cutoff).item())
            ties=int(cp.count_nonzero(data==cutoff).item())
            return cutoff,above,ties
        except cp.cuda.memory.OutOfMemoryError:
            report("[CUDA] 阈值排序工作区显存不足，本项改用CPU精确partition；图拓扑仍使用CUDA，不改变筛选规则")
        finally:
            del data,partitioned
            cp.get_default_memory_pool().free_all_blocks()
    else:
        report("[CUDA] 阈值排序工作区预计超出空闲显存，本项采用CPU精确partition；图拓扑仍使用CUDA")
    upper.partition(kth);cutoff=float(upper[kth]);above=ties=0
    for begin in range(0,len(upper),4_000_000):
        values=upper[begin:begin+4_000_000]
        above+=int(np.count_nonzero(values>cutoff));ties+=int(np.count_nonzero(values==cutoff))
    return cutoff,above,ties


def proportional(matrix_path,mapping,output_path,density=.20,block_rows=128,report=print):
    runtime=get_runtime();cp=runtime.cp
    matrix=np.load(matrix_path,mmap_mode="r")
    mapping=np.asarray(mapping,dtype=np.int64);n=len(mapping);row_bytes=(n+7)//8;words=(n+31)//32
    if n<3 or len(np.unique(mapping))!=n or not 0<density<1 or block_rows<1:
        raise ValueError("无效节点映射或密度")
    if matrix.ndim!=2 or matrix.shape[0]!=matrix.shape[1] or mapping.min()<0 or mapping.max()>=len(matrix):
        raise ValueError("网络矩阵尺寸/映射无效")
    if matrix.dtype not in (np.dtype("float32"),np.dtype("float64")):
        raise ValueError("CUDA筛选支持float32/float64相关矩阵")
    m=n*(n-1)//2;k=int(np.floor(density*m+.5))
    if not 0<k<m:
        raise ValueError("候选边数不足")
    scratch=output_path.with_name(output_path.stem+"_upper_scratch.dat")
    required=m*matrix.dtype.itemsize+n*row_bytes+512*1024**2
    if shutil.disk_usage(output_path.parent).free<required:
        raise RuntimeError(f"临时上三角和按位图至少需约{required/1e9:.2f}GB可用磁盘空间")
    upper=None
    try:
        upper=np.memmap(scratch,mode="w+",dtype=matrix.dtype,shape=(m,))
        offset=0;last=time.monotonic()
        for i in range(n-1):
            row=np.array(matrix[int(mapping[i])],copy=True)
            values=row[mapping[i+1:]]
            if not np.isfinite(values).all():
                raise ValueError("上三角包含非有限连接值")
            upper[offset:offset+len(values)]=values;offset+=len(values)
            last=progress("read all upper-triangle weights",i+1,n-1,last,report)
        upper.flush()
        cutoff,above,ties=find_cutoff(upper,m-k,report)
        if cutoff<=0:
            raise ValueError("正相关不足目标密度：不自动补入零边或负边")
        need=k-above;remaining=need;tie_end=(-1,-1)
        if need:
            for i in range(n-1):
                row=np.array(matrix[int(mapping[i])],copy=True)
                positions=np.flatnonzero(row[mapping[i+1:]]==cutoff)
                if remaining<=len(positions):
                    tie_end=(i,i+1+int(positions[remaining-1]));break
                remaining-=len(positions)
            if tie_end[0]<0:
                raise RuntimeError("未找到确定性的边界并列位置")
        del upper;upper=None;scratch.unlink()
        report(f"[CUDA] threshold r={cutoff:.9g}; above={above:,}; boundary ties={need:,}/{ties:,}")
        memory_check(n*words*4+block_rows*n*matrix.dtype.itemsize)
        graph=cp.zeros((n,words),dtype=cp.uint32)
        select=runtime.kernel("select_upper_f32" if matrix.dtype==np.float32 else "select_upper_f64")
        last=time.monotonic()
        for begin in range(0,n,block_rows):
            end=min(n,begin+block_rows);count=end-begin
            host=np.stack([np.array(matrix[int(i)],copy=True)[mapping] for i in mapping[begin:end]])
            device=cp.asarray(host,blocking=True)
            select(((count*n+255)//256,),(256,),
                (device,graph,np.int32(n),np.int32(words),np.int32(begin),np.int32(count),np.float64(cutoff),
                 np.int32(tie_end[0]),np.int32(tie_end[1]),np.int32(bool(need))))
            cp.cuda.get_current_stream().synchronize()
            last=progress("select and mirror ALL edges",end,n,last,report)
        degree=cp.empty(n,dtype=cp.uint64)
        runtime.kernel("degrees")((n,),(128,),(graph,degree,np.int32(n),np.int32(words)))
        if int(degree.sum().item())!=2*k:
            raise RuntimeError("GPU筛选的精确边数不一致")
        error=cp.zeros(1,dtype=cp.uint32)
        runtime.kernel("validate_graph")(((n*n+255)//256,),(256,),
            (graph,np.int32(n),np.int32(words),error))
        if int(error[0].item()):
            raise RuntimeError("GPU生成的全图未通过对称性/无自连接检查")
        packed=np.lib.format.open_memmap(output_path,mode="w+",dtype=np.uint8,shape=(n,row_bytes))
        convert=runtime.kernel("words_to_bytes")
        for begin in range(0,n,block_rows):
            end=min(n,begin+block_rows);count=end-begin
            data=cp.empty((count,row_bytes),dtype=cp.uint8)
            convert(((count*row_bytes+255)//256,),(256,),
                (graph[begin:end],data,np.int32(count),np.int32(row_bytes),np.int32(words)))
            packed[begin:end]=cp.asnumpy(data)
        packed.flush();del graph,degree,error,device,data
        info=dict(target_density=density,actual_density=k/m,nodes=n,candidate_undirected_edges=m,
            retained_undirected_edges=k,boundary_weight=cutoff,boundary_ties=ties,boundary_ties_selected=need,
            retained_negative_edges=0,retained_zero_edges=0,
            rule="largest signed stored COMMON-NODE UPPER TRIANGLE r; selected bits mirrored; not absolute r; diagonal excluded",
            tie_rule="ascending shared-node upper-triangle index",rounding_rule="nearest integer edge count, half rounded up",
            packed_bitorder="big",packed_shape=list(packed.shape),packed_file_bytes=output_path.stat().st_size,
            scope="all selected nodes and all candidate edges; no sampling")
        return packed,info
    finally:
        if upper is not None:
            del upper
        if scratch.exists():
            scratch.unlink()
        del matrix
