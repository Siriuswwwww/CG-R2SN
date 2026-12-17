"""Per-subject exact proportional threshold and full-node binary metrics; default density 10%."""
from analysis_common import *
from graph_analysis import graph_case_extended,comparison_plots
from cuda_node_extra import EXTRA_VERSION


def main():
    args=parser(__doc__).parse_args()
    source,out=roots(args);prep,m=prepared(source,out)
    dest,done=stage(out,"05",m,dict(density=args.density,block_rows=args.block_rows,extra_version=EXTRA_VERSION))
    if done:
        return
    rows=[];selection_rows=[];n=m["common_nodes"]
    # Per-case NPZ checkpoints already exist when this combined CSV is written.
    csv_temp=dest/"node_metrics.csv.tmp"
    xyz=np.load(prep/"common_xyz.npy")
    with csv_temp.open("w",encoding="utf-8-sig",newline="") as stream:
        fields=["subject","node","x","y","z","degree","clustering","nodal_efficiency",
                "betweenness_raw","betweenness_normalized","average_neighbor_degree","local_efficiency"]
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for index,r in enumerate(m["subjects"]):
            case_started=time.monotonic()
            log(f"主密度拓扑 {index+1}/{len(m['subjects'])}：{r['subject']}")
            metrics,node_file,selection=graph_case_extended(prep,m,out,r,args.density,args)
            rows.append(metrics)
            selection_rows.append(dict(subject=r["subject"],nodes=n,
                target_density=args.density,actual_density=selection["actual_density"],
                retained_edges=selection["retained_undirected_edges"],boundary_weight=selection["boundary_weight"],
                retained_negative_edges=selection["retained_negative_edges"],retained_zero_edges=selection["retained_zero_edges"],
                packed_file_bytes=selection["packed_file_bytes"]))
            csv_write(dest/"individual_metrics.csv",rows)
            csv_write(dest/"thresholds_and_storage.csv",selection_rows)
            with np.load(node_file,allow_pickle=False) as data:
                arrays={key:np.array(data[key],copy=True) for key in data.files}
            log(f"[05写盘] {r['subject']}：节点表0/{n:,}")
            last=0.
            for i in range(n):
                record=dict(subject=r["subject"],node=i,x=xyz[i,0],y=xyz[i,1],z=xyz[i,2],
                    degree=int(arrays["degree"][i]),clustering=float(arrays["clustering"][i]),
                    nodal_efficiency=float(arrays["nodal_efficiency"][i]))
                record.update({key:float(arrays[key][i]) for key in
                    ("betweenness_raw","betweenness_normalized","average_neighbor_degree","local_efficiency")})
                writer.writerow(record)
                if (i+1)%256==0 or i+1==n:
                    last=report_progress('05节点表写盘',i+1,n,last)
            stream.flush()
            log(f"[05病例] 已完成 {index+1}/{len(m['subjects'])} ({(index+1)/len(m['subjects']):.1%})：{r['subject']}；本例{time.monotonic()-case_started:.1f}秒")
    csv_temp.replace(dest/"node_metrics.csv")
    names=("mean_degree","mean_clustering","transitivity","global_efficiency","characteristic_path_length",
           "largest_component_path_length","connected_components","isolates","largest_component_fraction","reachable_pair_fraction",
           "mean_betweenness_raw","mean_betweenness_normalized","mean_average_neighbor_degree","mean_local_efficiency")
    csv_write(dest/"group_metric_summary.csv",[dict(metric=name,**describe([r[name] for r in rows])) for name in names])
    comparison_plots(rows,dest,"group_topology",f"Full common-node topology; density={args.density:.0%}")
    finish(dest,density=args.density,scope="all common nodes; exact triangles/BFS; full-source float64 Brandes; induced local efficiency",
        disconnected="full characteristic path undefined if disconnected; LCC path reported separately; unreachable pairs contribute 0 to efficiency",
        degree="mean degree fixed by common N and retained edge count; do not treat it as a biological result",
        extra_metrics="Brandes endpoints excluded; raw and normalized; mean neighbor degree; induced-neighbor local efficiency",
        checkpoint="base graph per-case; Brandes per-batch; local efficiency every16 nodes or15s; no source sampling")


if __name__=="__main__":
    run(main)
