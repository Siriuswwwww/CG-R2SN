"""Full-source float64 Brandes, mean neighbor degree, induced local efficiency.

No node/source sampling. Distances are exact integers; path-count arithmetic and
dependencies use float64 (as in standard numerical Brandes implementations).
"""
from pathlib import Path
import hashlib
import json
import time
import numpy as np
from gpu_runtime import get_runtime
from cuda_graph import load_words, memory_check, progress

EXTRA_VERSION = 'full-node-extra-cuda-1.0'
_MODULE = None
_CHECKED = False


def kernel(name):
    global _MODULE
    if _MODULE is None:
        cp = get_runtime().cp
        _MODULE = cp.RawModule(code=Path(__file__).with_name('node_extra_kernels.cu').read_text(encoding='utf-8'),
                              options=('--std=c++17',), backend='nvrtc')
    return _MODULE.get_function(name)


def atomic_npz(path, **arrays):
    path = Path(path)
    temp = path.with_name(path.name + '.tmp')
    with temp.open('wb') as stream:
        np.savez_compressed(stream, **arrays)
    temp.replace(path)


def checkpoint(path, state):
    if path is None or not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as source:
        if str(source['state'].item()) != state:
            raise ValueError(f'新增节点指标缓存与图或算法不一致：{path}')
        return {name:source[name].copy() for name in source.files}


def csr(graph, n):
    cp = get_runtime().cp
    words = graph.shape[1]
    counts = cp.empty(graph.shape, dtype=cp.uint32)
    kernel('extra_word_counts')(((n*words+255)//256,), (256,), (graph, counts, np.int64(n*words)))
    prefix = cp.cumsum(counts, axis=1, dtype=cp.int64)
    degree = prefix[:, -1].astype(cp.uint64)
    ptr = cp.empty(n+1, dtype=cp.int64)
    ptr[0] = 0
    ptr[1:] = cp.cumsum(degree, dtype=cp.int64)
    edge_entries = int(ptr[-1].item())
    memory_check(edge_entries*4 + n*64)
    cols = cp.empty(edge_entries, dtype=cp.int32)
    kernel('extra_csr')(((n*words+255)//256,), (256,),
                        (graph, prefix, ptr, cols, np.int32(n), np.int32(words)))
    cp.cuda.get_current_stream().synchronize()
    return ptr, cols, degree


def brandes(ptr, cols, n, batch, path, state, report):
    cp = get_runtime().cp
    saved = checkpoint(path, state)
    total = np.zeros(n, dtype=np.float64) if saved is None else saved['ordered_dependency_sum']
    start = 0 if saved is None else int(saved['next_source'])
    elapsed_before = 0. if saved is None else float(saved['elapsed_seconds'])
    if total.shape != (n,) or not 0 <= start <= n:
        raise ValueError('介数断点形状或进度无效')
    report(f'[extra] Brandes全部起点：从{start}/{n}继续；不做起点抽样')
    began = time.monotonic()
    last = began
    warned = False
    for begin in range(start, n, batch):
        stop = min(n, begin+batch); count = stop-begin
        memory_check(count*n*20 + n*16)
        dist = cp.full((count,n), -1, dtype=cp.int32)
        sigma = cp.zeros((count,n), dtype=cp.float64)
        dependency = cp.zeros_like(sigma)
        found = cp.zeros(count, dtype=cp.uint32)
        error = cp.zeros(1, dtype=cp.int32)
        kernel('brandes_init')(((count+127)//128,), (128,),
                               (dist, sigma, np.int32(n), np.int32(count), np.int32(begin)))
        max_depth = 0
        for level in range(n):
            found.fill(0)
            kernel('brandes_forward')((n,count), (128,),
                (ptr, cols, dist, sigma, found, error, np.int32(n), np.int32(level)))
            if int(error[0].item()):
                raise FloatingPointError('最短路径条数溢出float64，不能报告该介数结果')
            if not bool(cp.any(found).item()):
                break
            max_depth = level+1
        else:
            raise RuntimeError('Brandes BFS未在N轮内结束')
        if not warned and float(cp.max(sigma).item()) > 2**53:
            report('[extra] 提示：路径数超过2^53；仍为全起点Brandes，但路径数以float64表示，不声称任意大整数精确')
            warned = True
        # Terminal level contributes zero. Skip level0: source is not an intermediary.
        for level in range(max_depth-1, 0, -1):
            kernel('brandes_reverse')((n,count), (128,),
                (ptr, cols, dist, sigma, dependency, np.int32(n), np.int32(level)))
        values = cp.asnumpy(dependency.sum(axis=0, dtype=cp.float64))
        if not np.isfinite(values).all():
            raise FloatingPointError('Brandes路径依赖出现非有限值')
        total += values
        elapsed = elapsed_before + time.monotonic()-began
        if path is not None:
            atomic_npz(path, state=np.array(state), ordered_dependency_sum=total,
                       next_source=np.int64(stop), elapsed_seconds=np.float64(elapsed))
        last = progress('Brandes ALL sources (float64)', stop, n, last, report)
        del dist, sigma, dependency, found, error
    return total/2., total/((n-1)*(n-2)), elapsed_before + time.monotonic()-began


def local_efficiency(graph, ptr, cols, degrees, n, path, state, report):
    runtime = get_runtime(); cp = runtime.cp
    saved = checkpoint(path, state)
    result = np.zeros(n, dtype=np.float64) if saved is None else saved['local_efficiency']
    start = 0 if saved is None else int(saved['next_node'])
    elapsed_before = 0. if saved is None else float(saved['elapsed_seconds'])
    if result.shape != (n,) or not 0 <= start <= n:
        raise ValueError('局部效率断点形状或进度无效')
    report(f'[extra] 局部效率：从{start}/{n}继续；每个邻居诱导子图内部全起点BFS')
    host_ptr = cp.asnumpy(ptr)
    began = time.monotonic(); last = began; last_save = began
    for center in range(start, n):
        k = int(degrees[center]); stop = center+1
        if k >= 2:
            words = (k+31)//32
            memory_check(k*words*4*4 + k*80)
            neighbors = cols[int(host_ptr[center]):int(host_ptr[center+1])]
            induced = cp.empty((k,words), dtype=cp.uint32)
            kernel('extra_induced')(((k*words+255)//256,), (256,),
                (graph, neighbors, induced, np.int32(k), np.int32(words), np.int32(graph.shape[1])))
            # All k neighbor sources are evaluated concurrently. No outside node
            # (including the removed center) is present in this graph.
            visited = cp.zeros((k,words), dtype=cp.uint32)
            frontier = cp.zeros_like(visited); following = cp.zeros_like(visited)
            reached = cp.ones(k, dtype=cp.uint64)
            distance_sum = cp.zeros(k, dtype=cp.uint64)
            inverse_sum = cp.zeros(k, dtype=cp.float64)
            counts = cp.ones(k, dtype=cp.uint32)
            runtime.kernel('initialize_bfs')(((k+127)//128,), (128,),
                (visited, frontier, np.int32(k), np.int32(words), np.int32(0)))
            for level in range(1,k+1):
                runtime.kernel('expand_bfs')(((words+127)//128,k), (128,),
                    (induced, visited, frontier, following, counts, np.int32(k), np.int32(words)))
                runtime.kernel('commit_bfs')((k,), (128,),
                    (visited, frontier, following, reached, distance_sum, inverse_sum, counts, np.int32(words), np.int32(level)))
                if not bool(cp.any((counts>0)&(reached<k)).item()):
                    break
            else:
                raise RuntimeError('邻居诱导子图BFS未在k轮内结束')
            result[center] = float(inverse_sum.sum(dtype=cp.float64).item())/(k*(k-1))
            del induced, visited, frontier, following, reached, distance_sum, inverse_sum, counts
        else:
            result[center] = 0.
        now = time.monotonic()
        if path is not None and (stop%16 == 0 or stop == n or now-last_save >= 15):
            atomic_npz(path, state=np.array(state), local_efficiency=result, next_node=np.int64(stop),
                       elapsed_seconds=np.float64(elapsed_before+now-began))
            last_save = now
        last = progress('induced local efficiency ALL nodes', stop, n, last, report)
    if not np.isfinite(result).all() or np.any(result < -1e-12) or np.any(result > 1+1e-12):
        raise RuntimeError('局部效率超出有效数值范围')
    return result, elapsed_before + time.monotonic()-began


def compute_extra(packed, n, block_rows=64, batch_sources=8, folder=None, report=print, check=True):
    if n < 3 or n > 60000 or not 1 <= batch_sources <= 65535:
        raise ValueError('新增CUDA实现要求3<=N<=60000，1<=extra-batch-sources<=65535')
    if check:
        automatic_extra_check(report)
    began = time.monotonic()
    digest = hashlib.sha256(np.asarray(packed).tobytes()).hexdigest()
    state = json.dumps(dict(version=EXTRA_VERSION,n=n,packed_sha256=digest,
        betweenness='full-source float64 Brandes; endpoints false; undirected',
        local='induced-neighbor unweighted efficiency; k<2=0; unreachable=0',
        neighbor='mean adjacent degree; isolate=0'),sort_keys=True)
    if folder is not None:
        folder = Path(folder); folder.mkdir(parents=True,exist_ok=True)
    done_path = folder/'node_extra_complete.npz' if folder is not None else None
    saved = checkpoint(done_path, state)
    names = ['betweenness_raw','betweenness_normalized','average_neighbor_degree','local_efficiency']
    if saved is not None:
        values = {name:saved[name] for name in names}
        if any(v.shape != (n,) or not np.isfinite(v).all() for v in values.values()):
            raise ValueError('新增指标完成文件内容无效')
        report('[extra] 新增节点指标已完成，复用缓存')
        return values
    report(f'[extra] 开始加载二值图：{n:,}个节点')
    graph = load_words(packed,n,block_rows)
    report('[extra] 图已加载；正在构建CUDA CSR邻接表')
    ptr,cols,degree = csr(graph,n)
    cp = get_runtime().cp
    neighbor = cp.empty(n,dtype=cp.float64)
    kernel('extra_neighbor_degree')((n,), (128,), (ptr,cols,degree,neighbor,np.int32(n)))
    neighbor_host = cp.asnumpy(neighbor);degree_host = cp.asnumpy(degree)
    report('[extra] 平均邻居度已完成；开始介数中心性')
    bc_path = folder/'betweenness_checkpoint.npz' if folder is not None else None
    raw,normalized,brandes_seconds = brandes(ptr,cols,n,batch_sources,bc_path,state,report)
    local_path = folder/'local_efficiency_checkpoint.npz' if folder is not None else None
    local,local_seconds = local_efficiency(graph,ptr,cols,degree_host,n,local_path,state,report)
    del graph,ptr,cols,degree,neighbor
    values=dict(betweenness_raw=raw,betweenness_normalized=normalized,
                average_neighbor_degree=neighbor_host,local_efficiency=local)
    if any(not np.isfinite(v).all() for v in values.values()):
        raise RuntimeError('新增指标有非有限值')
    if done_path is not None:
        atomic_npz(done_path,state=np.array(state),**values,
                   brandes_seconds=np.float64(brandes_seconds),local_efficiency_seconds=np.float64(local_seconds))
        method=dict(version=EXTRA_VERSION,graph_sha256=digest,full_sources=True,
                    float_arithmetic='float64 path counts/dependencies, not arbitrary-precision integers',
                    normalized_betweenness='raw / ((N-1)*(N-2)/2), endpoints excluded',
                    isolated_node_conventions='neighbor degree=0; local efficiency=0',
                    elapsed_this_call_seconds=time.monotonic()-began,
                    brandes_seconds=brandes_seconds,local_efficiency_seconds=local_seconds)
        p=folder/'node_extra_timing.json';temp=p.with_name(p.name+'.tmp')
        temp.write_text(json.dumps(method,ensure_ascii=False,indent=2),encoding='utf-8');temp.replace(p)
    report(f'[extra] 三项新增指标完成，本轮耗时{time.monotonic()-began:.1f}秒')
    return values


def automatic_extra_check(report=print):
    global _CHECKED
    if _CHECKED:
        return
    report('[CUDA CHECK] 开始新增三项节点指标自检：已知小图、填充位及断点续算')
    from node_extra_reference import fixtures, reference, ordered_dependencies
    for name,a in fixtures():
        report(f'[CUDA CHECK] 正在验证：{name}，N={len(a)}')
        expected=reference(a)
        actual=compute_extra(np.packbits(a,axis=1,bitorder='big'),len(a),batch_sources=4,report=lambda _:None,check=False)
        for key in expected:
            np.testing.assert_allclose(actual[key],expected[key],rtol=2e-10,atol=2e-11,err_msg=f'{name}: {key}')
    # Exercise completed-stage resume and a genuinely partial local checkpoint.
    import tempfile
    with tempfile.TemporaryDirectory(prefix='extra_cuda_resume_') as tmp:
        folder=Path(tmp);a=dict(fixtures())['random_padding_65'];n=len(a)
        expected=reference(a);packed=np.packbits(a,axis=1,bitorder='big')
        compute_extra(packed,n,batch_sources=5,folder=folder,report=lambda _:None,check=False)
        with np.load(folder/'node_extra_complete.npz',allow_pickle=False) as saved:
            state=str(saved['state'].item())
        (folder/'node_extra_complete.npz').unlink()
        atomic_npz(folder/'betweenness_checkpoint.npz',state=np.array(state),
                   ordered_dependency_sum=ordered_dependencies(a,range(8)),
                   next_source=np.int64(8),elapsed_seconds=np.float64(0))
        partial=np.zeros(n);partial[:16]=expected['local_efficiency'][:16]
        atomic_npz(folder/'local_efficiency_checkpoint.npz',state=np.array(state),
                   local_efficiency=partial,next_node=np.int64(16),elapsed_seconds=np.float64(0))
        actual=compute_extra(packed,n,batch_sources=7,folder=folder,report=lambda _:None,check=False)
        for key in expected:
            np.testing.assert_allclose(actual[key],expected[key],rtol=2e-10,atol=2e-11)
        actual=compute_extra(packed,n,folder=folder,report=lambda _:None,check=False)
        for key in expected:
            np.testing.assert_allclose(actual[key],expected[key],rtol=2e-10,atol=2e-11)
    _CHECKED=True
    report('[CUDA CHECK] 新增指标真机校验通过：全起点Brandes/平均邻居度/诱导子图局部效率与独立CPU参考一致；断点续算通过')
