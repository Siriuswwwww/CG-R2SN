#!/usr/bin/env python
"""Run on the allocated GPU server: actual CUDA execution checks, not merely device discovery."""
import argparse
import json
from pathlib import Path
import tempfile
import numpy as np
from gpu_runtime import configure,get_runtime


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu-id",type=int,default=0)
    p.add_argument("--gpu-batch-sources",type=int,default=8)
    p.add_argument("--gpu-cache-mb",type=int,default=128)
    p.add_argument("--output",help="可选：保存真机检查记录的JSON文件路径")
    args=p.parse_args();args.device="cuda"
    with tempfile.TemporaryDirectory(prefix="gpu_tongji_check_") as folder:
        folder=Path(folder)
        configure(args,folder)
        runtime=get_runtime()
        from cuda_graph import automatic_kernel_check,proportional
        from packed_graph import _cpu_packed_proportional
        automatic_kernel_check(print)
        from cuda_node_extra import automatic_extra_check
        automatic_extra_check(print)
        rng=np.random.default_rng(2026)
        for dtype in (np.float32,np.float64):
            matrix=np.full((65,65),.4,dtype=dtype);np.fill_diagonal(matrix,1)
            matrix[1,0]=.40000004
            mapping=rng.permutation(65)
            source=folder/f"source_{np.dtype(dtype).name}.npy";np.save(source,matrix)
            original=source.read_bytes()
            cpu,cpu_info=_cpu_packed_proportional(str(source),mapping,folder/"cpu.npy",.1,16,report=lambda text:None)
            gpu,gpu_info=proportional(str(source),mapping,folder/"gpu.npy",.1,16,report=print)
            np.testing.assert_array_equal(cpu,gpu)
            for key in ("boundary_weight","boundary_ties_selected","retained_undirected_edges","actual_density"):
                assert cpu_info[key]==gpu_info[key],key
            assert source.read_bytes()==original
            del cpu,gpu
        print("[CUDA CHECK] 精确阈值、并列边、镜像及按位格式与CPU逐位一致")
        # Check statistics and the GPU all-edge Welford/histogram implementation.
        z=rng.normal(size=(65,39)).astype(np.float32)
        z=z-z.mean(axis=1,keepdims=True);z/=np.sqrt(np.square(z).sum(axis=1,keepdims=True))
        y=z+rng.normal(size=z.shape).astype(np.float32)*.05
        x=z.astype(float);b=y.astype(float)
        da=np.square(x).sum(axis=1);db=np.square(b).sum(axis=1)
        expected_sum=(np.square(x.sum(axis=0)).sum()-da.sum())/2
        expected_square=(np.square(x.T@x).sum()-np.square(da).sum())/2
        total,squares,_=runtime.dot_summary(z)
        np.testing.assert_allclose([total,squares],[expected_sum,expected_square],rtol=1e-10,atol=1e-9)
        expected_dot=(np.square(x.T@b).sum()-np.dot(da,db))/2
        np.testing.assert_allclose(runtime.edge_dot(z,y),expected_dot,rtol=1e-10,atol=1e-9)
        group=rng.normal(size=(3,20));centered=group@group.T
        a=np.array([1.,0.,0.]);bb=np.array([0.,.5,.5])
        expected=(a@centered@bb)/np.sqrt((a@centered@a)*(bb@centered@bb))
        np.testing.assert_allclose(runtime.gram_correlation(centered,a,bb),expected,atol=1e-10)
        from cuda_weighted import accumulate
        matrices=[]
        for index in range(3):
            v=rng.normal(size=(65,39)).astype(np.float32)
            v-=v.mean(axis=1,keepdims=True);v/=np.sqrt(np.square(v).sum(axis=1,keepdims=True))
            matrices.append(v@v.T)
        records=[dict(subject=f"synthetic_{i}",index=i) for i in range(3)]
        def reader(r,mapping,start,end):
            return matrices[r["index"]][start:end][:,mapping]
        mean=np.empty((65,65),dtype=np.float32);sd=np.empty_like(mean)
        bins=np.linspace(-1,1,2001)
        hist,_,_,negative,counts=accumulate(records,[np.arange(65)]*3,65,16,bins,mean,sd,reader,print)
        np.testing.assert_allclose(mean,np.mean(np.asarray(matrices,dtype=float),axis=0),atol=2e-7)
        np.testing.assert_allclose(sd,np.std(np.asarray(matrices,dtype=float),axis=0,ddof=1),atol=2e-7)
        ii,jj=np.triu_indices(65,1)
        for i,matrix in enumerate(matrices):
            np.testing.assert_array_equal(hist[i],np.histogram(np.clip(matrix[ii,jj].astype(float),-1,1),bins=bins)[0])
            assert counts[i]==len(ii) and negative[i]==np.count_nonzero(matrix[ii,jj]<0)
        print("[CUDA CHECK] float64矩、全部边均值/SD/直方图与CPU一致")
        record=dict(status="passed",actual_cuda_execution=True,device=runtime.info,
            checks=["exact all-source BFS","exact all-node triangles","disconnected/isolated nodes",
                    "32-bit padding","float32/64 exact threshold ties and mappings","read-only inputs",
                    "all-edge float64 moments","all-edge Welford mean/SD and histogram",
                    "full-source float64 Brandes vs independent shortest-walk oracle",
                    "mean neighbor degree","induced neighbor local efficiency",
                    "partial Brandes and local-efficiency checkpoint resume"])
        if args.output:
            path=Path(args.output);path.parent.mkdir(parents=True,exist_ok=True)
            path.write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding="utf-8")
        print("[CUDA CHECK] 全部真机自检通过，可以运行run_all.py")
    return 0


if __name__=="__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"[CUDA CHECK] FAILED: {error}",flush=True)
        raise SystemExit(1)
