"""GPU Welford mean/SD and all-upper-edge histograms; original disk matrices read on CPU."""
import time
import os
import numpy as np
from gpu_runtime import get_runtime


def accumulate(subjects,mappings,n,block_rows,fine_edges,mean_output,sd_output,read_rows,report):
    runtime=get_runtime();cp=runtime.cp
    s=len(subjects);bins=len(fine_edges)-1
    histogram=cp.zeros((s,bins),dtype=cp.int64)
    sums=cp.zeros(s,dtype=cp.float64);squares=cp.zeros(s,dtype=cp.float64)
    negative=cp.zeros(s,dtype=cp.int64);counts=cp.zeros(s,dtype=cp.int64)
    device_edges=cp.asarray(fine_edges,dtype=cp.float64,blocking=True)
    columns=cp.arange(n)[None,:]
    last=time.monotonic()
    for begin in range(0,n,block_rows):
        end=min(n,begin+block_rows)
        mu=cp.zeros((end-begin,n),dtype=cp.float64);m2=cp.zeros_like(mu)
        upper_mask=columns>cp.arange(begin,end)[:,None]
        for index,record in enumerate(subjects):
            host=read_rows(record,mappings[index],begin,end)
            block=cp.asarray(host,dtype=cp.float64,blocking=True)
            if not bool(cp.isfinite(block).all().item()) or float(cp.max(cp.abs(block)).item())>1.0001:
                raise ValueError(f"存在无效相关值：{record['subject']}, row {begin}")
            delta=block-mu;mu+=delta/(index+1);m2+=delta*(block-mu)
            values=block[upper_mask]
            sums[index]+=values.sum();squares[index]+=cp.square(values).sum()
            negative[index]+=cp.count_nonzero(values<0)
            counts[index]+=values.size
            histogram[index]+=cp.histogram(cp.clip(values,-1,1),bins=device_edges)[0]
            now=time.monotonic()
            if now-last>=float(os.environ.get('SMRI_PROGRESS_SECONDS','2')):
                report(f"[CUDA] 边统计：已完成行 {begin:,}/{n:,}；当前行块 {begin:,}-{end:,}，被试 {index+1}/{s}")
                last=now
        mean_output[begin:end]=cp.asnumpy(mu).astype(np.float32)
        sd_output[begin:end]=cp.asnumpy(cp.sqrt(cp.maximum(m2/(s-1),0))).astype(np.float32)
        now=time.monotonic()
        if end==n or now-last>=float(os.environ.get('SMRI_PROGRESS_SECONDS','2')):
            report(f"[CUDA] 全部节点/边均值、SD和直方图：rows {end:,}/{n:,}")
            last=now
    return tuple(cp.asnumpy(array) for array in (histogram,sums,squares,negative,counts))
