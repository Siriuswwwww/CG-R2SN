"""Explicit CuPy/CUDA runtime. No silent fallback of the whole analysis to CPU."""
from __future__ import annotations

from collections import OrderedDict
import json
import os
from pathlib import Path
import numpy as np

_runtime=None
_settings={"device":os.environ.get("SMRI_ANALYSIS_DEVICE","cuda"),
           "gpu_id":int(os.environ.get("SMRI_ANALYSIS_GPU_ID","0")),
           "batch_sources":int(os.environ.get("SMRI_GPU_BATCH_SOURCES","32")),
           "cache_mb":int(os.environ.get("SMRI_GPU_CACHE_MB","0"))}


def enabled():
    return _settings["device"]=="cuda"


def execution_state():
    return {"backend":_settings["device"],"precision":"float64 statistics; integer exact full-graph bitset metrics"}


def configure(args,out):
    global _runtime
    settings=dict(device=args.device,gpu_id=args.gpu_id,batch_sources=args.gpu_batch_sources,cache_mb=args.gpu_cache_mb)
    if settings["batch_sources"]<1 or settings["cache_mb"]<0 or settings["gpu_id"]<0:
        raise ValueError("GPU编号/缓存不得为负，GPU BFS批次数需为正")
    if _runtime is not None and settings!=_settings:
        raise ValueError("不能在同一进程中修改已初始化的CUDA设置")
    _settings.update(settings)
    for key,value in (("SMRI_ANALYSIS_DEVICE",args.device),("SMRI_ANALYSIS_GPU_ID",args.gpu_id),
                      ("SMRI_GPU_BATCH_SOURCES",args.gpu_batch_sources),("SMRI_GPU_CACHE_MB",args.gpu_cache_mb)):
        os.environ[key]=str(value)
    if enabled():
        runtime=get_runtime()
        info=runtime.info
        print(f"[cuda] 已启用：逻辑GPU {args.gpu_id}, {info['name']}；统计float64，图指标完整精确计算",flush=True)
    else:
        info=dict(backend="cpu",purpose="explicit reference/verification mode; no CUDA claimed")
        print("[cuda] 显式CPU参考模式（--device cpu）",flush=True)
    path=Path(out)/"cuda_runtime.json"
    if path.is_file():
        old=json.loads(path.read_text(encoding="utf-8"))
        if old.get("backend")!=info["backend"]:
            raise ValueError("该输出目录已有另一计算后端结果，请换新输出目录")
    else:
        # Unique temporary filename avoids metadata collisions before the main lock.
        temporary=path.with_name(path.name+f".{os.getpid()}.tmp")
        temporary.write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding="utf-8")
        temporary.replace(path)


def get_runtime():
    global _runtime
    if not enabled():
        raise RuntimeError("CUDA被显式禁用")
    if _runtime is None:
        _runtime=CudaRuntime(_settings)
    return _runtime


class CudaRuntime:
    def __init__(self,settings):
        try:
            import cupy as cp
        except ImportError as error:
            raise RuntimeError('GPU版需要CuPy；请在GPU环境安装 python -m pip install "cupy-cuda12x[ctk]>=14,<15"。仅核对CPU流程可显式加 --device cpu。') from error
        self.cp=cp
        self.settings=dict(settings)
        try:
            count=cp.cuda.runtime.getDeviceCount()
            if settings["gpu_id"]>=count:
                raise RuntimeError(f"当前只可见{count}张GPU，gpu-id={settings['gpu_id']}无效")
            cp.cuda.Device(settings["gpu_id"]).use()
            free,total=cp.cuda.runtime.memGetInfo()
            probe=cp.asarray([1.,2.,3.],dtype=cp.float64)
            if float((probe@probe).item())!=14.:
                raise RuntimeError("CUDA float64矩阵运算自检失败")
            del probe
            properties=cp.cuda.runtime.getDeviceProperties(settings["gpu_id"])
        except Exception as error:
            raise RuntimeError(f"无法使用CUDA设备：{error}。请在已分配GPU的节点/环境运行并检查nvidia-smi；程序没有自动退回CPU。") from error
        name=properties["name"]
        if isinstance(name,bytes):
            name=name.decode(errors="replace")
        requested=settings["cache_mb"]*1024**2
        self.cache_limit=int(min(requested,free*.35) if requested else min(4*1024**3,free*.25))
        self.cache=OrderedDict();self.cache_bytes=0;self.module=None;self.kernels={}
        self.graph_smoke_checked=False
        self.info=dict(backend="cuda",cupy_version=cp.__version__,name=name,logical_device=settings["gpu_id"],
            CUDA_VISIBLE_DEVICES=os.environ.get("CUDA_VISIBLE_DEVICES"),driver_version=cp.cuda.runtime.driverGetVersion(),
            runtime_version=cp.cuda.runtime.runtimeGetVersion(),free_bytes_at_start=int(free),total_bytes=int(total),
            factor_cache_limit_bytes=self.cache_limit,bfs_batch_sources=settings["batch_sources"],
            precision="float64 sums/matrix moments; uint32 packed graph with uint64 counts; no TF32/half precision",
            cpu_parts="original-node feature standardization, input and output, plotting, shared NumPy RNG, Gaussian curve smoothing",
            threshold="GPU exact value selection if memory permits; explicitly logged CPU exact partition if GPU memory insufficient")

    def clear_cache(self):
        self.cache.clear();self.cache_bytes=0
        self.cp.get_default_memory_pool().free_all_blocks()

    def array(self,value,dtype=None,cache=True):
        cp=self.cp
        dtype=cp.float64 if dtype is None else dtype
        array=np.asanyarray(value)
        root=array
        while isinstance(getattr(root,"base",None),np.ndarray):
            root=root.base
        if isinstance(root,np.memmap):
            offset=int(root.offset+array.ctypes.data-root.ctypes.data)
            key=(str(root.filename),offset,array.shape,array.strides,array.dtype.str,str(dtype))
            owner=None  # Do not keep hundreds of host memmap file descriptors open.
        else:
            key=("array",id(value),array.shape,array.strides,array.dtype.str,str(dtype))
            owner=value  # Prevent Python id reuse for ordinary cached arrays.
        if cache and key in self.cache:
            owner,result=self.cache.pop(key);self.cache[key]=(owner,result)
            return result
        result=cp.asarray(array,dtype=dtype,order="C",blocking=True)
        if cache and result.nbytes<=self.cache_limit:
            while self.cache and self.cache_bytes+result.nbytes>self.cache_limit:
                _,(_,old)=self.cache.popitem(last=False);self.cache_bytes-=old.nbytes
            self.cache[key]=(owner,result);self.cache_bytes+=result.nbytes
        return result

    def dot_summary(self,z):
        cp=self.cp;x=self.array(z)
        diagonal=cp.einsum("ij,ij->i",x,x)
        gram=x.T@x;column_sum=x.sum(axis=0)
        total=(cp.dot(column_sum,column_sum)-diagonal.sum())/2
        squares=(cp.square(gram).sum()-cp.square(diagonal).sum())/2
        return float(total.item()),float(squares.item()),cp.asnumpy(diagonal)

    def edge_dot(self,a,b):
        cp=self.cp;a=self.array(a);b=self.array(b)
        da=cp.einsum("ij,ij->i",a,a);db=cp.einsum("ij,ij->i",b,b)
        return float(((cp.square(a.T@b).sum()-cp.dot(da,db))/2).item())

    def gram_correlation(self,centered,a,b):
        cp=self.cp;g=self.array(centered);a=self.array(a,cache=False);b=self.array(b,cache=False)
        ga=g@a;gb=g@b
        va=float((a@ga).item());vb=float((b@gb).item())
        if va<=1e-18 or vb<=1e-18:
            return float("nan")
        return float(np.clip(float((a@gb).item())/np.sqrt(va*vb),-1,1))

    def kernel(self,name):
        if self.module is None:
            source=Path(__file__).with_name("graph_kernels.cu").read_text(encoding="utf-8")
            self.module=self.cp.RawModule(code=source,options=("--std=c++17",),backend="nvrtc")
        if name not in self.kernels:
            self.kernels[name]=self.module.get_function(name)
        return self.kernels[name]
