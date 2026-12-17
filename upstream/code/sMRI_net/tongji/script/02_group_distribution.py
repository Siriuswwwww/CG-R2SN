"""Weighted group mean representation, SD previews and full-node strengths."""
from stats_common import *


def main():
    source,out=roots(parser('02: weighted group distribution, before thresholding').parse_args())
    prep,m=prepared(source,out)
    dest=stage(out,'02_group_distribution')
    n=m['common_nodes']; subjects=m['subjects']; count=len(subjects)
    xyz=np.load(prep/'common_xyz.npy')
    with np.load(prep/'shared_samples.npz') as f:
        ii,jj,preview=f['edge_i'],f['edge_j'],f['preview_indices']
    mean=np.zeros((len(preview),len(preview)))
    m2=np.zeros_like(mean)
    # Exact complete mean via low rank factors, without an NxN output matrix.
    group=np.lib.format.open_memmap(dest/'group_mean_factors.npy',mode='w+',dtype='float32',shape=(n,count*39))
    strengths=[]; edges=[]; summaries=[]
    for s,r in enumerate(subjects):
        log(f"group {s+1}/{count}: {r['subject']}")
        z=cache_array(prep,r,'normalized_features')
        group[:,s*39:(s+1)*39]=z/np.sqrt(count)
        zd=z.astype(float)
        strengths.append((zd@zd.sum(axis=0)-(zd*zd).sum(axis=1))/(n-1))
        w=zd[preview]@zd[preview].T
        delta=w-mean;mean+=delta/(s+1);m2+=delta*(w-mean)
        e=edges_from(z,ii,jj);edges.append(e)
        eigenvalues=np.maximum(np.linalg.eigvalsh(zd.T@zd),0)
        pr=eigenvalues.sum()**2/np.sum(eigenvalues**2) if np.any(eigenvalues) else 0
        summaries.append(dict(subject=r['subject'],sampled_edge_mean=e.mean(),sampled_edge_sd=e.std(ddof=1),
                              sampled_negative_fraction=np.mean(e<0),common_graph_participation_ratio=pr))
    group.flush();del group
    strengths=np.asarray(strengths);edges=np.asarray(edges)
    sd=np.sqrt(m2/(count-1))
    np.save(dest/'edge_weights.npy',edges)
    np.save(dest/'subject_node_strengths.npy',strengths)
    np.save(dest/'preview_mean.npy',mean)
    np.save(dest/'preview_sd.npy',sd)
    np.savez(dest/'sampled_edge_group_statistics.npz',edge_i=ii,edge_j=jj,mean=edges.mean(axis=0),sd=edges.std(axis=0,ddof=1))
    csv_write(dest/'subject_weight_summary.csv',summaries)
    csv_write(dest/'common_node_strength.csv',[dict(node=i,x_mm=xyz[i,0],y_mm=xyz[i,1],z_mm=xyz[i,2],
        mean_strength=strengths[:,i].mean(),sd_strength=strengths[:,i].std(ddof=1)) for i in range(n)])
    matrix_plot(mean,dest,'mean_weighted_preview','Mean weighted network: shared node SUBSET',limits=(-1,1))
    matrix_plot(sd,dest,'sd_weighted_preview','Between-subject SD: shared node SUBSET',cmap='viridis',limits=(0,float(sd.max()) or 1))
    fig,ax=plt.subplots(figsize=(8,5))
    for r,e in zip(subjects,edges): ax.hist(e,bins=np.linspace(-1,1,81),density=True,histtype='step',label=r['subject'])
    ax.set(xlabel='Weighted similarity',ylabel='Probability density',title='Shared sampled-edge distributions')
    if count<=20: ax.legend(fontsize=6)
    figure_save(fig,dest,'edge_distributions')
    finish(dest,m,mean='arithmetic r; SD ddof=1',full_mean='F@F.T from group_mean_factors.npy; rows follow 01 common_xyz',
           sd_scope='preview and sampled edges only; full NxN SD is NOT saved',strength_scope='all common nodes, exact under R=ZZ.T')


if __name__=='__main__': run(main)
