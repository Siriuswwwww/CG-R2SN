#!/usr/bin/env python
"""Unified entry: input/output paths supplied at runtime; all numbered modules remain independent."""
from analysis_common import *
import subprocess

FILES={
    "01":"01_prepare.py","02":"02_edge_distribution.py","03":"03_consistency.py",
    "04":"04_split_stability.py","05":"05_topology.py","06":"06_small_world.py",
    "07":"07_density_sensitivity.py","08":"08_feature_sensitivity.py",
    "09":"09_node_maps.py","10":"10_report.py",
}


def main():
    p=parser(__doc__)
    p.add_argument("--steps",nargs="+",choices=tuple(FILES),default=["01","05","06"],
                   help="新版默认01、05、06；05新增三项节点指标，其余模块仍保留")
    args=p.parse_args()
    source,out=roots(args)
    root=Path(__file__).resolve().parent
    env=os.environ.copy();env["PYTHONIOENCODING"]="utf-8"
    for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
        env.setdefault(key,"4")
    common=["--input",str(source),"--output",str(out),"--density",str(args.density),
            "--random-graphs",str(args.random_graphs),"--split-repeats",str(args.split_repeats),
            "--seed",str(args.seed),"--block-rows",str(args.block_rows),
            "--kde-bandwidth",str(args.kde_bandwidth),"--feature-repeats",str(args.feature_repeats),
            "--keep-features",str(args.keep_features),"--device",args.device,"--gpu-id",str(args.gpu_id),
            "--gpu-batch-sources",str(args.gpu_batch_sources),"--gpu-cache-mb",str(args.gpu_cache_mb),
            "--extra-batch-sources",str(args.extra_batch_sources),
            "--progress-seconds",str(args.progress_seconds),
            "--densities",*[str(d) for d in args.densities]]
    log("完整共同节点；原始加权描述与逐人固定密度拓扑分开；不使用诊断标签")
    log(f"主密度={args.density:.0%}；随机参照={args.random_graphs}；步骤={','.join(args.steps)}；进度刷新={args.progress_seconds}秒")
    if '04' in args.steps:
        log(f"拆分次数={args.split_repeats}")
    log("全部节点精确三角形/BFS及多密度/随机分析可能耗时较长；逐模块和逐病例保存完成记录")
    with OutputLock(out/".run_all.lock"):
        steps=sorted(set(args.steps))
        overall_started=time.monotonic()
        for step_index,key in enumerate(steps,start=1):
            began=time.monotonic()
            log(f"模块 {step_index}/{len(steps)}：启动 {FILES[key]}")
            result=subprocess.run([sys.executable,"-u",str(root/FILES[key]),*common],cwd=root,env=env)
            if result.returncode:
                log(f"{FILES[key]}失败，停止后续模块；修复后用同参数重启可复用已完成模块/病例")
                return result.returncode
            log(f"模块 {step_index}/{len(steps)} 完成：{FILES[key]}；本模块{time.monotonic()-began:.1f}秒；本轮累计{time.monotonic()-overall_started:.1f}秒")
    log(f"本轮指定模块完成。结果目录：{out}")
    return 0


if __name__=="__main__":
    run(main)
