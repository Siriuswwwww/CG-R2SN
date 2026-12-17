"""Group mean/SD of every common node, coordinate projections and reference-grid NIfTI maps."""
from analysis_common import *
import nibabel as nib


def main():
    args=parser(__doc__).parse_args()
    source,out=roots(args);prep,m=prepared(source,out)
    previous=require(out,"05")
    if read_json(previous/"STATE.json")["parameters"]["density"]!=args.density:
        raise ValueError("节点图密度必须与05一致")
    dest,done=stage(out,"09",m,dict(density=args.density))
    if done:
        return
    xyz=np.load(prep/"common_xyz.npy");n=len(xyz)
    metrics=("degree","clustering","nodal_efficiency")
    mean=np.zeros((3,n));m2=np.zeros_like(mean)
    for count,r in enumerate(m["subjects"],start=1):
        node_path=out/"graph_cache"/density_key(args.density)/f"subject_{r['index']:04d}"/"node_metrics.npz"
        with np.load(node_path,allow_pickle=False) as data:
            values=np.stack([data[key] for key in metrics]).astype(float)
        if values.shape!=(3,n):
            raise ValueError("节点指标尺寸不匹配")
        delta=values-mean;mean+=delta/count;m2+=delta*(values-mean)
        log(f"[09节点汇总] 已完成 {count}/{len(m['subjects'])}：{r['subject']}")
    sd=np.sqrt(np.maximum(m2/(len(m["subjects"])-1),0))
    rows=[]
    for i in range(n):
        row=dict(node=i,x=xyz[i,0],y=xyz[i,1],z=xyz[i,2])
        for k,key in enumerate(metrics):
            row[key+"_mean"]=mean[k,i];row[key+"_sd"]=sd[k,i]
        rows.append(row)
    csv_write(dest/"node_group_metrics.csv",rows)
    npz_write(dest/"group_node_metrics.npz",xyz=xyz,mean=mean,sd=sd,metrics=np.asarray(metrics,dtype=str))
    first=m["subjects"][0]
    shape=tuple(m["reference_shape"]);affine=np.asarray(m["reference_affine"])
    with np.load(first["original"]["path"],allow_pickle=False) as data:
        voxel_ijk=np.asarray(data["ijk"],dtype=np.int64)
    pooled_ijk=np.asarray(cache(prep,first,"pooled_ijk"),dtype=np.int64)
    grid=tuple((v+5)//6 for v in shape)
    lookup=np.full(np.prod(grid),-1,dtype=np.int32)
    node_flat=np.ravel_multi_index((pooled_ijk//6).T,grid)
    if len(np.unique(node_flat))!=n:
        raise ValueError("参考网格中多个共同节点落到同一块")
    lookup[node_flat]=np.arange(n)
    voxel_nodes=lookup[np.ravel_multi_index((voxel_ijk//6).T,grid)]
    keep=voxel_nodes>=0
    valid_ijk=voxel_ijk[keep];valid_nodes=voxel_nodes[keep]
    if len(np.unique(valid_nodes))!=n:
        raise ValueError("空间输出未覆盖全部共同节点")
    support=np.zeros(shape,dtype=np.uint8);support[tuple(valid_ijk.T)]=1
    img=nib.Nifti1Image(support,affine);img.header.set_xyzt_units("mm")
    nib.save(img,dest/"common_node_support.nii.gz")
    for k,key in enumerate(metrics):
        for statistic,array in (("mean",mean[k]),("sd",sd[k])):
            volume=np.zeros(shape,dtype=np.float32)
            volume[tuple(valid_ijk.T)]=array[valid_nodes]
            img=nib.Nifti1Image(volume,affine);img.header.set_xyzt_units("mm")
            nib.save(img,dest/f"{key}_{statistic}.nii.gz")
            fig,axes=plt.subplots(1,3,figsize=(13,4))
            for ax,(a,b) in zip(axes,((0,1),(0,2),(1,2))):
                scatter=ax.scatter(xyz[:,a],xyz[:,b],c=array,s=5,marker="s",cmap="viridis",rasterized=True)
                ax.set(xlabel="xyz"[a]+" (mm)",ylabel="xyz"[b]+" (mm)",aspect="equal")
                fig.colorbar(scatter,ax=ax,shrink=.65)
            fig.suptitle(f"{key} {statistic}: ALL {n:,} common nodes (coordinate projections; overlaps possible)")
            fig_save(fig,dest,f"{key}_{statistic}_projections")
            log(f"全部节点空间输出：{key} {statistic}")
    json_write(dest/"spatial_map_description.json",dict(reference_subject=first["subject"],
        shape=shape,affine=affine,nodes=n,
        meaning="each common 6mm node value is assigned to its originally selected 1mm voxels in the FIRST subject's reference grid",
        background="0 outside support; use common_node_support.nii.gz to distinguish valid zeros",
        caution="visual display only; no new image registration, network resampling or atlas aggregation; anatomical overlap must be checked",
        coordinate_projections="all nodes are plotted; projection can occlude different depths; inspect volumetric maps for anatomical location"))
    finish(dest,nodes=n,density=args.density,scope="all common nodes; group sample SD; no atlas labels needed")


if __name__=="__main__":
    run(main)
