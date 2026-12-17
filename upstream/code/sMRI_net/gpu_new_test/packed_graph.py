"""Full-node, exact proportional thresholding and binary graph statistics.

The packed representation changes storage, not graph scope or metric definitions.
No sampled nodes, edges, triangles, or source paths are used here.
"""
import time
import shutil
import numpy as np

_POPCOUNT = np.array([int(i).bit_count() for i in range(256)], dtype=np.uint8)


def _progress(stage, done, total, last, report):
    now = time.monotonic()
    if done == total or now - last > 15:
        report(f"{stage}: {done:,}/{total:,} ({done/total:.1%})")
        return now
    return last


def packed_proportional(matrix_path, mapping, output_path, density=0.20,
                        block_rows=128, report=print):
    """Rank EVERY unique off-diagonal edge of the saved common-node matrix.

    Scratch upper-triangle values live on disk. ndarray.partition acts in place
    on the memmap; the original input matrix is opened read-only throughout.
    """
    r = np.load(matrix_path, mmap_mode="r")
    mapping = np.asarray(mapping, dtype=np.int64)
    n = len(mapping)
    if n < 3 or len(np.unique(mapping)) != n or not 0 < density < 1:
        raise ValueError("Invalid node mapping or density")
    if r.ndim != 2 or r.shape[0] != r.shape[1] or mapping.min() < 0 or mapping.max() >= len(r):
        raise ValueError("Invalid input matrix shape / mapping")
    if r.dtype.kind != "f":
        raise ValueError("Expected floating point input matrix")
    m = n * (n - 1) // 2
    k = int(np.floor(density * m + 0.5))
    if not 0 < k < m:
        raise ValueError("Too few candidate edges")
    scratch = output_path.with_name(output_path.stem + "_upper_scratch.dat")
    required = m * r.dtype.itemsize + n * ((n + 7) // 8) + 512 * 1024**2
    free = shutil.disk_usage(output_path.parent).free
    if free < required:
        raise RuntimeError(f"临时文件和二值网络预计需{required/1e9:.2f} GB可用空间，当前{free/1e9:.2f} GB")
    report(f"full graph: nodes={n:,}; candidate edges={m:,}; retain={k:,}; "
           f"scratch={m*r.dtype.itemsize/1e9:.3f} GB; packed={n*((n+7)//8)/1e9:.3f} GB")
    upper = None
    packed = None
    try:
        upper = np.memmap(scratch, mode="w+", dtype=r.dtype, shape=(m,))
        offset = 0
        last = time.monotonic()
        for i in range(n - 1):
            # Sequential source row read, then select common nodes in RAM.
            row = np.array(r[int(mapping[i])], copy=True)
            values = row[mapping[i+1:]]
            if not np.isfinite(values).all():
                raise ValueError(f"Nonfinite input weights in common-node row {i}")
            upper[offset:offset+len(values)] = values
            offset += len(values)
            last = _progress("read all upper-triangle weights", i+1, n-1, last, report)
        upper.flush()
        report("exact threshold: partition disk-backed upper triangle in place; this step can take time")
        upper.partition(m-k)
        cutoff = float(upper[m-k])
        if cutoff <= 0:
            raise ValueError("正相关边不足以达到目标密度：本版不自动补入零边或负边；请检查输入或调整密度")
        # Scan bounded chunks rather than creating billion-element masks.
        above = ties = negative = zero = 0
        chunk = 4_000_000
        for begin in range(0, m, chunk):
            values = upper[begin:begin+chunk]
            above += int(np.count_nonzero(values > cutoff))
            ties += int(np.count_nonzero(values == cutoff))
        for begin in range(m-k, m, chunk):
            values = upper[begin:min(begin+chunk,m)]
            negative += int(np.count_nonzero(values < 0))
            zero += int(np.count_nonzero(values == 0))
        need = k - above
        # Shared lexicographic upper-triangle order resolves the boundary ties.
        remaining = need
        tie_end = (-1, -1)
        if remaining:
            for i in range(n-1):
                row = np.array(r[int(mapping[i])], copy=True)
                positions = np.flatnonzero(row[mapping[i+1:]] == cutoff)
                if remaining <= len(positions):
                    tie_end = (i, i+1+int(positions[remaining-1]))
                    break
                remaining -= len(positions)
            if tie_end[0] < 0:
                raise RuntimeError("Could not locate exact threshold ties")
        report(f"threshold r={cutoff:.9g}; above={above:,}; boundary ties selected={need:,}/{ties:,}")
        # Close and remove the scratch before allocating the packed graph.
        del values
        del upper
        upper = None
        scratch.unlink()
        packed = np.lib.format.open_memmap(output_path, mode="w+", dtype=np.uint8,
                                           shape=(n, (n+7)//8))
        packed[:] = 0
        j = np.arange(n)
        last = time.monotonic()
        edge_count = 0
        for i in range(n):
            # Rank each undirected edge ONCE by its common-node upper triangle.
            # Mirror the selected bit, so float32 rounding asymmetry in the
            # source matrix cannot create a directed one-bit boundary artifact.
            row = np.array(r[int(mapping[i])], copy=True)[mapping]
            a = (row > cutoff) & (j > i)
            if need:
                chosen_tie = (j > i) & ((i < tie_end[0]) | ((i == tie_end[0]) & (j <= tie_end[1])))
                a |= (row == cutoff) & chosen_tie
            a[i] = False
            packed[i] |= np.packbits(a, bitorder="big")
            selected = np.flatnonzero(a)
            packed[selected, i//8] |= np.uint8(1 << (7-i%8))
            edge_count += len(selected)
            last = _progress("write full packed binary network", i+1, n, last, report)
        packed.flush()
        if edge_count != k:
            raise RuntimeError(f"Retained edge count mismatch: {edge_count} != {k}")
        # Full symmetry check; sampled input QC alone is insufficient here.
        for begin in range(0,n,block_rows):
            end = min(n,begin+block_rows)
            rows = np.unpackbits(packed[begin:end], axis=1, count=n, bitorder="big")
            cols = (packed[:, (np.arange(begin,end)//8)] >>
                    (7-np.arange(begin,end)%8)[None,:]) & 1
            if not np.array_equal(rows.T,cols):
                raise ValueError("Common-node binary graph is asymmetric; inspect the saved weighted matrix")
        info = dict(target_density=density,actual_density=k/m,nodes=n,
                    candidate_undirected_edges=m,retained_undirected_edges=k,
                    boundary_weight=cutoff,boundary_ties=ties,boundary_ties_selected=need,
                    retained_negative_edges=negative,retained_zero_edges=zero,
                    rule="largest signed stored COMMON-NODE UPPER TRIANGLE r; selected bits mirrored; not absolute r; diagonal excluded",
                    tie_rule="ascending shared-node upper-triangle index",
                    rounding_rule="nearest integer edge count, half rounded up",
                    packed_bitorder="big",packed_shape=list(packed.shape),
                    packed_file_bytes=output_path.stat().st_size,
                    scope="all selected nodes and all candidate edges; no sampling")
        return packed, info
    finally:
        values = None
        if upper is not None:
            del upper
        if scratch.exists():
            scratch.unlink()
        del r


def _bfs(packed, n, source, block_rows, target=None):
    """Exact unweighted BFS; OR bitsets replace dense distance matrices."""
    visited = np.zeros(n,dtype=bool)
    visited[source] = True
    frontier = np.array([source],dtype=np.int64)
    target = np.ones(n,dtype=bool) if target is None else target
    target_count = int(target.sum())
    reached = 1
    distance = 0
    distance_sum = 0
    inverse_sum = 0.0
    while len(frontier) and reached < target_count:
        merged = np.zeros(packed.shape[1],dtype=np.uint8)
        remaining = np.packbits(target & ~visited,bitorder="big")
        for begin in range(0,len(frontier),block_rows):
            merged |= np.bitwise_or.reduce(packed[frontier[begin:begin+block_rows]],axis=0)
            if np.all((merged & remaining) == remaining):
                break
        hits = np.unpackbits(merged,count=n,bitorder="big").astype(bool) & ~visited
        frontier = np.flatnonzero(hits)
        distance += 1
        count = len(frontier)
        distance_sum += distance * count
        inverse_sum += count / distance
        reached += count
        visited |= hits
    return visited, distance_sum, inverse_sum


def packed_binary_metrics(packed, n, block_rows=128, report=print):
    """Exact full-node clustering, components, efficiency and path lengths.

    All triangle counts and all source BFS traversals are enumerated. Runtime
    can be substantial for dense voxel networks; there is no silent estimator.
    """
    if block_rows < 1 or packed.shape != (n,(n+7)//8):
        raise ValueError("Invalid packed shape / block size")
    # Bound the lookup-table temporary instead of making a second packed graph.
    degree = np.empty(n,dtype=np.int64)
    for begin in range(0,n,block_rows):
        degree[begin:begin+block_rows] = _POPCOUNT[packed[begin:begin+block_rows]].sum(axis=1,dtype=np.int64)
    labels = np.full(n,-1,dtype=np.int64)
    sizes = []
    for source in range(n):
        if labels[source] >= 0:
            continue
        reached, _, _ = _bfs(packed,n,source,block_rows)
        labels[reached] = len(sizes)
        sizes.append(int(reached.sum()))
    sizes = np.asarray(sizes)
    largest_label = int(np.argmax(sizes))
    largest_size = int(sizes[largest_label])
    report(f"components={len(sizes):,}; largest={largest_size:,}/{n:,}; calculating EXACT full-node triangle counts")
    closed = np.zeros(n,dtype=np.int64)
    last = time.monotonic()
    for i in range(n):
        neighbors = np.flatnonzero(np.unpackbits(packed[i],count=n,bitorder="big"))
        neighbors = neighbors[neighbors > i]
        for begin in range(0,len(neighbors),block_rows):
            js = neighbors[begin:begin+block_rows]
            counts = _POPCOUNT[np.bitwise_and(packed[js],packed[i])].sum(axis=1,dtype=np.int64)
            closed[i] += counts.sum()
            closed[js] += counts
        last = _progress("exact triangles, all nodes",i+1,n,last,report)
    possible = degree*(degree-1)
    clustering = np.divide(closed,possible,out=np.zeros(n),where=possible>0)
    efficiency = np.zeros(n)
    path_sum = 0
    largest_path_sum = 0
    report("calculating EXACT shortest paths from EVERY node on the full graph")
    last = time.monotonic()
    for source in range(n):
        _, distance_sum, inverse_sum = _bfs(packed,n,source,block_rows,labels == labels[source])
        efficiency[source] = inverse_sum/(n-1)
        path_sum += distance_sum
        if labels[source] == largest_label:
            largest_path_sum += distance_sum
        last = _progress("exact BFS sources, full graph",source+1,n,last,report)
    metrics = dict(nodes=n,undirected_edges=int(degree.sum()//2),
                   actual_density=float(degree.sum()/(n*(n-1))),mean_degree=float(degree.mean()),
                   mean_clustering=float(clustering.mean()),
                   transitivity=float(closed.sum()/possible.sum()) if possible.sum() else 0.0,
                   global_efficiency=float(efficiency.mean()),connected_components=len(sizes),
                   isolates=int(np.count_nonzero(degree == 0)),largest_component_fraction=largest_size/n,
                   characteristic_path_length=float(path_sum/(n*(n-1))) if len(sizes)==1 else float("nan"),
                   largest_component_path_length=float(largest_path_sum/(largest_size*(largest_size-1))) if largest_size>1 else float("nan"),
                   reachable_pair_fraction=float(np.sum(sizes*(sizes-1))/(n*(n-1))))
    return metrics,degree,clustering,efficiency


# Keep the CPU functions available as an explicit verification reference.
_cpu_packed_proportional=packed_proportional
_cpu_packed_binary_metrics=packed_binary_metrics


def packed_proportional(matrix_path,mapping,output_path,density=.20,block_rows=128,report=print):
    from gpu_runtime import enabled
    if enabled():
        from cuda_graph import proportional
        return proportional(matrix_path,mapping,output_path,density,block_rows,report)
    return _cpu_packed_proportional(matrix_path,mapping,output_path,density,block_rows,report)


def packed_binary_metrics(packed,n,block_rows=128,report=print):
    from gpu_runtime import enabled
    if enabled():
        from cuda_graph import binary_metrics
        return binary_metrics(packed,n,block_rows,report)
    return _cpu_packed_binary_metrics(packed,n,block_rows,report)
