"""Descriptive spatial/intensity dependence of the weighted network."""
from stats_common import *


def main():
    source,out=roots(parser('07: descriptive distance/intensity effects, not a spatial-null test').parse_args())
    prep,m=prepared(source,out);group=require_stage(out,'02_group_distribution',m)
    dest=stage(out,'07_distance_intensity')
    edges=np.load(group/'edge_weights.npy')
    with np.load(prep/'shared_samples.npz') as f:ii,jj,dist=f['edge_i'],f['edge_j'],f['edge_distance']
    bins=np.array([0,3,6,12,24,48,96,192,np.inf]);rows=[];distance_rows=[];residual=[]
    for s,r in enumerate(m['subjects']):
        intensity=cache_array(prep,r,'intensity').astype(float)
        diff=np.abs(intensity[ii]-intensity[jj])
        design=np.column_stack([np.ones(len(ii)),np.log1p(dist),diff])
        beta=np.linalg.lstsq(design,edges[s],rcond=None)[0]
        residual.append(edges[s]-design@beta)
        rows.append(dict(subject=r['subject'],spearman_edge_vs_distance=spearman(edges[s],dist),
            spearman_edge_vs_intensity_difference=spearman(edges[s],diff),
            residual_intercept=beta[0],residual_log_distance_coefficient=beta[1],residual_intensity_coefficient=beta[2]))
        for lo,hi in zip(bins[:-1],bins[1:]):
            mask=(dist>=lo)&(dist<hi)
            distance_rows.append(dict(subject=r['subject'],distance_min_mm=lo,distance_max_mm=hi,
                sampled_pairs=int(mask.sum()),mean_similarity=float(edges[s][mask].mean()) if mask.any() else np.nan))
    residual=np.asarray(residual);np.save(dest/'residual_edge_weights.npy',residual)
    corr=np.array([[pearson(a,b) for b in residual] for a in residual])
    names=[r['subject'] for r in m['subjects']]
    csv_write(dest/'distance_intensity_associations.csv',rows)
    csv_write(dest/'distance_bins.csv',distance_rows)
    csv_write(dest/'residual_subject_similarity.csv',[dict(subject=name,**{f'subject_{j:03d}':corr[i,j] for j in range(len(names))}) for i,name in enumerate(names)])
    matrix_plot(corr,dest,'residual_subject_similarity','Residual similarity: descriptive distance/intensity model',labels=names,limits=(-1,1))
    fig,ax=plt.subplots(figsize=(9,5))
    for name in names:
        values=[r['mean_similarity'] for r in distance_rows if r['subject']==name]
        ax.plot(range(len(values)),values,'.-',label=name)
    ax.set_xticks(range(len(bins)-1),[f'{a:g}-{b:g}' for a,b in zip(bins[:-1],bins[1:])],rotation=40)
    ax.set(xlabel='Distance bin (mm); near bins can have few sampled edges',ylabel='Mean similarity',title='Sampled-edge distance dependence')
    if len(names)<=20:ax.legend(fontsize=6)
    figure_save(fig,dest,'distance_dependence')
    finish(dest,m,scope='shared sampled weighted edges; no p-values',
           limitation='linear residualization on log1p(distance) and absolute intensity difference; NOT a spatial null or causal correction')


if __name__=='__main__':run(main)
