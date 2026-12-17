"""Exactly retain the strongest 20% of edges for each full common-node graph."""
from stats_common import *
from packed_topology import packed_proportional


def main():
    p=parser('05: per-subject 20% proportional binary threshold; all common nodes')
    p.add_argument('--block-rows',type=int,default=128)
    args=p.parse_args()
    if args.block_rows<1: raise ValueError('--block-rows must be positive')
    source,out=roots(args);prep,m=prepared(source,out)
    dest=stage(out,'05_sparsify_density20')
    graphs=[]
    for r in m['subjects']:
        log(f"binarize {r['index']+1}/{len(m['subjects'])}: {r['subject']}")
        path=dest/f"subject_{r['index']:03d}_binary_packbits.npy"
        mapping=cache_array(prep,r,'mapping')
        packed,selection=packed_proportional(r['matrix_file']['path'],mapping,path,
            density=.20,block_rows=args.block_rows,report=log)
        del packed
        info=dict(subject=r['subject'],index=r['index'],file=path.name,**selection)
        graphs.append(info)
        # Per-subject metadata is useful even if a later subject fails.
        json_write(path.with_suffix('.json'),info)
        json_write(dest/'graphs_in_progress.json',dict(dataset_id=m['dataset_id'],graphs=graphs))
        log(f"wrote {path.name}: {path.stat().st_size/1e6:.2f} MB; actual density={selection['actual_density']:.6%}")
    json_write(dest/'graphs.json',dict(dataset_id=m['dataset_id'],graphs=graphs,
        storage='uint8 rows, np.packbits bitorder=big; unpackbits(...,axis=1,count=nodes,bitorder=big)',
        scope='ALL common nodes; each subject independently ranks all upper-triangle edges; fixed density .20'))
    csv_write(dest/'thresholds_and_storage.csv',[{key:g[key] for key in ('subject','nodes','retained_undirected_edges',
        'boundary_weight','actual_density','boundary_ties','boundary_ties_selected','retained_negative_edges',
        'retained_zero_edges','packed_file_bytes')} for g in graphs])
    finish(dest,m,density=.20,scope='all common nodes',input_matrices_modified=False)


if __name__=='__main__': run(main)
