"""Independent small-graph CPU oracle; never a silent production fallback."""
import numpy as np
from scipy.sparse.csgraph import shortest_path


def reference(a):
    a=np.asarray(a,dtype=np.uint8);n=len(a)
    if a.shape!=(n,n) or not np.array_equal(a,a.T) or np.any(np.diag(a)):
        raise ValueError('需要对称、无自连接的二值邻接矩阵')
    degree=a.sum(axis=1,dtype=np.int64)
    neighbor=np.divide(a.astype(float)@degree,degree,out=np.zeros(n),where=degree>0)
    dist=shortest_path(a,directed=False,unweighted=True,method='FW')
    # Number of length-d walks equals the number of shortest paths for pairs
    # whose shortest distance is exactly d. This oracle does NOT use Brandes.
    sigma=np.zeros((n,n));walks=np.eye(n)
    max_dist=int(dist[np.isfinite(dist)].max())
    for depth in range(1,max_dist+1):
        walks=walks@a
        mask=dist==depth;sigma[mask]=walks[mask]
    bc=np.zeros(n)
    for v in range(n):
        for s in range(n):
            if s==v:continue
            for t in range(s+1,n):
                if t==v or not np.isfinite(dist[s,t]):continue
                if dist[s,v]+dist[v,t]==dist[s,t]:
                    bc[v]+=sigma[s,v]*sigma[v,t]/sigma[s,t]
    local=np.zeros(n)
    for v in range(n):
        ids=np.flatnonzero(a[v]);k=len(ids)
        if k<2:continue
        sub=shortest_path(a[np.ix_(ids,ids)],directed=False,unweighted=True,method='FW')
        inverse=np.divide(1.,sub,out=np.zeros_like(sub),where=(sub>0)&np.isfinite(sub))
        local[v]=inverse.sum()/(k*(k-1))
    return dict(betweenness_raw=bc,betweenness_normalized=bc/((n-1)*(n-2)/2),
                average_neighbor_degree=neighbor,local_efficiency=local)


def fixtures():
    for name,n,edges in [
        ('path',5,[(i,i+1) for i in range(4)]),
        ('star',6,[(0,i) for i in range(1,6)]),
        ('diamond_tied_paths',4,[(0,1),(0,2),(1,3),(2,3)]),
        ('triangle_tail_disconnected',8,[(0,1),(1,2),(2,0),(2,3),(4,5)]),
        ('empty',7,[]),
        ('clique',6,[(i,j) for i in range(6) for j in range(i+1,6)]),
        ('path_padding_33',33,[(i,i+1) for i in range(32)]),
    ]:
        a=np.zeros((n,n),dtype=np.uint8)
        for i,j in edges:a[i,j]=a[j,i]=1
        yield name,a
    rng=np.random.default_rng(981)
    a=np.triu((rng.random((65,65))<.12).astype(np.uint8),1);a+=a.T
    yield 'random_padding_65',a


def ordered_dependencies(a,sources):
    """Independent shortest-walk-count oracle for a prefix of Brandes sources."""
    a=np.asarray(a);n=len(a)
    dist=shortest_path(a,directed=False,unweighted=True,method='FW')
    sigma=np.zeros((n,n));walks=np.eye(n)
    for depth in range(1,int(dist[np.isfinite(dist)].max())+1):
        walks=walks@a;mask=dist==depth;sigma[mask]=walks[mask]
    total=np.zeros(n)
    for s in sources:
        for v in range(n):
            if s==v:continue
            for t in range(n):
                if t==v or t==s or not np.isfinite(dist[s,t]):continue
                if dist[s,v]+dist[v,t]==dist[s,t]:
                    total[v]+=sigma[s,v]*sigma[v,t]/sigma[s,t]
    return total


def check_cpu():
    graphs=dict(fixtures())
    p=reference(graphs['path'])
    np.testing.assert_allclose(p['betweenness_raw'],[0,3,4,3,0])
    np.testing.assert_allclose(p['local_efficiency'],0)
    s=reference(graphs['star'])
    np.testing.assert_allclose(s['betweenness_raw'],[10,0,0,0,0,0])
    np.testing.assert_allclose(s['average_neighbor_degree'],[1,5,5,5,5,5])
    c=reference(graphs['clique'])
    np.testing.assert_allclose(c['betweenness_raw'],0)
    np.testing.assert_allclose(c['local_efficiency'],1)
    np.testing.assert_allclose(reference(graphs['diamond_tied_paths'])['betweenness_raw'],.5)
    for _,a in fixtures():
        r=reference(a)
        assert all(np.isfinite(v).all() for v in r.values())
        assert (r['local_efficiency']>=0).all() and (r['local_efficiency']<=1+1e-12).all()
    np.testing.assert_allclose(ordered_dependencies(graphs['diamond_tied_paths'],range(4)),
                               2*reference(graphs['diamond_tied_paths'])['betweenness_raw'])
    print('[CPU REFERENCE] known path/star/clique/tied-path cases passed; CUDA execution still requires server check_cuda.py')


if __name__=='__main__':check_cpu()
