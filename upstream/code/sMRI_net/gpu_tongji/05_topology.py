"""Per-subject exact proportional threshold and full-node binary metrics; default density 10%."""
from analysis_common import *
from graph_analysis import graph_case,comparison_plots


def main():
    args=parser(__doc__).parse_args()
    source,out=roots(args);prep,m=prepared(source,out)
    dest,done=stage(out,"05",m,dict(density=args.density,block_rows=args.block_rows))
    if done:
        return
    rows=[];selection_rows=[];n=m["common_nodes"]
    # Per-case NPZ checkpoints already exist when this combined CSV is written.
    csv_temp=dest/"node_metrics.csv.tmp"
    xyz=np.load(prep/"common_xyz.npy")
    with csv_temp.open("w",encoding="utf-8-sig",newline="") as stream:
        fields=["subject","node","x","y","z","degree","clustering","nodal_efficiency"]
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for index,r in enumerate(m["subjects"]):
            log(f"主密度拓扑 {index+1}/{len(m['subjects'])}：{r['subject']}")
            metrics,node_file,selection=graph_case(prep,m,out,r,args.density,args)
            rows.append(metrics)
            selection_rows.append(dict(subject=r["subject"],nodes=n,
                target_density=args.density,actual_density=selection["actual_density"],
                retained_edges=selection["retained_undirected_edges"],boundary_weight=selection["boundary_weight"],
                retained_negative_edges=selection["retained_negative_edges"],retained_zero_edges=selection["retained_zero_edges"],
                packed_file_bytes=selection["packed_file_bytes"]))
            csv_write(dest/"individual_metrics.csv",rows)
            csv_write(dest/"thresholds_and_storage.csv",selection_rows)
            with np.load(node_file,allow_pickle=False) as data:
                for i in range(n):
                    writer.writerow(dict(subject=r["subject"],node=i,x=xyz[i,0],y=xyz[i,1],z=xyz[i,2],
                        degree=int(data["degree"][i]),clustering=float(data["clustering"][i]),
                        nodal_efficiency=float(data["nodal_efficiency"][i])))
            stream.flush()
    csv_temp.replace(dest/"node_metrics.csv")
    names=("mean_degree","mean_clustering","transitivity","global_efficiency","characteristic_path_length",
           "largest_component_path_length","connected_components","isolates","largest_component_fraction","reachable_pair_fraction")
    csv_write(dest/"group_metric_summary.csv",[dict(metric=name,**describe([r[name] for r in rows])) for name in names])
    comparison_plots(rows,dest,"group_topology",f"Full common-node topology; density={args.density:.0%}")
    finish(dest,density=args.density,scope="all common nodes; exact all triangles and all-source BFS",
        disconnected="full characteristic path undefined if disconnected; LCC path reported separately; unreachable pairs contribute 0 to efficiency",
        degree="mean degree fixed by common N and retained edge count; do not treat it as a biological result",
        checkpoint="individual graph_cache NPZ+JSON is saved before combined CSV; rerun reuses completed cases")


if __name__=="__main__":
    run(main)
