"""Exact full common-node graph metrics from the previously saved binary graphs."""
from stats_common import *
from packed_topology import packed_binary_metrics


METRICS=('mean_clustering','transitivity','global_efficiency','mean_degree',
         'characteristic_path_length','largest_component_path_length','largest_component_fraction',
         'connected_components','isolates','reachable_pair_fraction')


def main():
    p=parser('06: EXACT full-node binary topology; all triangle counts and all-source BFS')
    p.add_argument('--block-rows',type=int,default=128)
    args=p.parse_args()
    if args.block_rows<1: raise ValueError('--block-rows must be positive')
    source,out=roots(args);prep,m=prepared(source,out)
    binary=require_stage(out,'05_sparsify_density20',m)
    graph_manifest=json.loads((binary/'graphs.json').read_text(encoding='utf-8'))
    if graph_manifest['dataset_id']!=m['dataset_id']:raise ValueError('Binary graph dataset mismatch')
    dest=stage(out,'06_topology_metrics');rows=[];n=m['common_nodes']
    fields=['subject','common_node','degree','clustering','nodal_efficiency']
    with (dest/'node_metrics.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for graph in graph_manifest['graphs']:
            log(f"EXACT full-node metrics: {graph['subject']}; nodes={n:,}; computation can take time")
            packed=np.load(binary/graph['file'],mmap_mode='r')
            stats,degree,clustering,efficiency=packed_binary_metrics(packed,n,args.block_rows,report=log)
            if stats['undirected_edges']!=graph['retained_undirected_edges']:
                raise ValueError('Binary edge count changed since step05')
            rows.append(dict(subject=graph['subject'],**stats,boundary_weight=graph['boundary_weight']))
            csv_write(dest/'individual_metrics.csv',rows)
            for j in range(n):writer.writerow(dict(subject=graph['subject'],common_node=j,degree=int(degree[j]),
                clustering=float(clustering[j]),nodal_efficiency=float(efficiency[j])))
            f.flush();del packed
    summaries=[]
    for metric in METRICS:
        values=np.array([r[metric] for r in rows]);values=values[np.isfinite(values)]
        summaries.append(dict(metric=metric,finite_subjects=len(values),mean=values.mean() if len(values) else np.nan,
                             sample_sd=values.std(ddof=1) if len(values)>1 else np.nan))
    csv_write(dest/'group_metric_summary.csv',summaries)
    fig,axes=plt.subplots(2,3,figsize=(14,8))
    for ax,metric in zip(axes.flat,('mean_clustering','global_efficiency','transitivity',
                                   'largest_component_path_length','largest_component_fraction','isolates')):
        values=np.array([r[metric] for r in rows]);finite=values[np.isfinite(values)]
        ax.plot(range(len(rows)),values,'o')
        if len(finite):ax.axhline(finite.mean(),linestyle='--',color='gray')
        ax.set_xticks(range(len(rows)),[r['subject'] for r in rows],rotation=90,fontsize=6)
        ax.set_title(metric)
    fig.suptitle(f'ALL {n:,} common nodes; individual 20% density graphs')
    figure_save(fig,dest,'individual_metrics')
    finish(dest,m,exact=True,scope='all common nodes, all triangles and all BFS sources; no sampled estimators',
           disconnected='full characteristic path NaN if disconnected; unreachable pairs contribute zero to efficiency',
           small_world='no random reference graphs; sigma, gamma and lambda are not computed')


if __name__=='__main__': run(main)
