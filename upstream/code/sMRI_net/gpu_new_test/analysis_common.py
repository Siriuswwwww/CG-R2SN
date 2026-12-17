"""Shared I/O, provenance, exact all-edge moments and plotting utilities."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import time
import threading
import zlib

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from gpu_runtime import enabled as cuda_enabled, get_runtime, configure as configure_cuda, execution_state

VERSION = "6mm-full-node-cuda-extra-1.0"
STAGES = {
    "01": "01_prepare", "02": "02_edge_distribution", "03": "03_consistency",
    "04": "04_split_stability", "05": "05_topology", "06": "06_small_world",
    "07": "07_density_sensitivity", "08": "08_feature_sensitivity",
    "09": "09_node_maps", "10": "10_report",
}


class OutputLock:
    """Nonblocking advisory lock; automatically released if the process exits."""
    def __init__(self,path):
        self.path=Path(path)
        self.stream=None

    def __enter__(self):
        self.stream=self.path.open("a+b")
        if self.path.stat().st_size==0:
            self.stream.write(b"0");self.stream.flush()
        self.stream.seek(0)
        try:
            if os.name=="nt":
                import msvcrt
                msvcrt.locking(self.stream.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(self.stream.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError:
            self.stream.close()
            raise RuntimeError("同一输出目录已有总体入口正在运行，请勿重复启动")
        return self

    def __exit__(self,*args):
        if self.stream is not None:
            self.stream.seek(0)
            if os.name=="nt":
                import msvcrt
                msvcrt.locking(self.stream.fileno(),msvcrt.LK_UNLCK,1)
            else:
                import fcntl
                fcntl.flock(self.stream.fileno(),fcntl.LOCK_UN)
            self.stream.close()


_LAST_LOG_TEXT = '进程初始化'
_LAST_LOG_TIME = time.monotonic()
_STAGE_STARTED = {}


def log(message):
    global _LAST_LOG_TEXT, _LAST_LOG_TIME
    _LAST_LOG_TEXT = str(message)
    _LAST_LOG_TIME = time.monotonic()
    print(f"[analysis] [{time.strftime('%H:%M:%S')}] {message}", flush=True)


def report_progress(name, done, total, last=0., force=False):
    now = time.monotonic()
    interval = float(os.environ.get('SMRI_PROGRESS_SECONDS', '2'))
    if force or done == total or now-last >= interval:
        log(f"[{name}] {done:,}/{total:,} ({done/max(total,1):.1%})")
        return now
    return last


def parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--input", help="01-04生成的6mm网络根目录；可包含AD_S01等多级子目录")
    p.add_argument("--output", help="新的统计输出根目录，各模块使用相同路径")
    p.add_argument("--density", type=float, default=.10)
    p.add_argument("--densities", type=float, nargs="+", default=[.05, .10, .15, .20])
    p.add_argument("--random-graphs", type=int, default=20,
                   help="同N同边数G(n,m)随机参照数量；20为探索默认值，可增加")
    p.add_argument("--split-repeats", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--block-rows", type=int, default=64)
    p.add_argument("--kde-bandwidth", type=float, default=.03,
                   help="群体密度曲线的固定高斯核带宽，相关系数单位")
    p.add_argument("--feature-repeats", type=int, default=0,
                   help="可选随机减特征重复次数；默认0，只比较39/27/12维")
    p.add_argument("--keep-features", type=int, default=31)
    p.add_argument("--device",choices=("cuda","cpu"),default=os.environ.get("SMRI_ANALYSIS_DEVICE","cuda"),
                   help="默认cuda，要求真实CUDA；cpu仅为显式参考验证模式")
    p.add_argument("--gpu-id",type=int,default=int(os.environ.get("SMRI_ANALYSIS_GPU_ID","0")),
                   help="当前CUDA_VISIBLE_DEVICES内的逻辑编号，默认0；不覆盖Slurm分配")
    p.add_argument("--gpu-batch-sources",type=int,default=int(os.environ.get("SMRI_GPU_BATCH_SOURCES","32")),
                   help="同时处理的BFS起点数，所有起点仍完整计算")
    p.add_argument("--gpu-cache-mb",type=int,default=int(os.environ.get("SMRI_GPU_CACHE_MB","0")),
                   help="特征GPU缓存上限，0=自动（最多4GB）；不改变分析范围")
    p.add_argument("--extra-batch-sources",type=int,default=8,
                   help="新增Brandes介数的并行起点数；仍计算全部起点，可减小以降低显存")
    p.add_argument("--progress-seconds",type=float,default=float(os.environ.get('SMRI_PROGRESS_SECONDS','2')),
                   help="CUDA/循环进度最短刷新秒数；0=每个完成的批次或节点都打印；病例始终逐例打印")
    return p


def roots(args):
    source = Path((args.input or input("输入6mm网络根目录：")).strip().strip('\"').strip("'")).expanduser().resolve()
    out = Path((args.output or input("输入新的统计输出目录：")).strip().strip('\"').strip("'")).expanduser().resolve()
    if not source.is_dir() or source == out or out in source.parents:
        raise ValueError("输入目录不存在，或输出等于输入/输入的上级目录")
    if args.block_rows < 1 or not 0 < args.density < 1:
        raise ValueError("block-rows需为正数，density需位于0和1之间")
    if any(not 0 < d < 1 for d in args.densities):
        raise ValueError("所有连接密度需位于0和1之间")
    if args.random_graphs < 2 or args.split_repeats < 1 or args.seed < 0:
        raise ValueError("random-graphs至少2，split-repeats至少1，seed非负")
    if not 1 <= args.extra_batch_sources <= 65535:
        raise ValueError("extra-batch-sources需位于1和65535之间")
    if not np.isfinite(args.progress_seconds) or args.progress_seconds < 0:
        raise ValueError("progress-seconds需为非负有限数")
    os.environ['SMRI_PROGRESS_SECONDS'] = str(args.progress_seconds)
    if not 0 < args.kde_bandwidth < 1 or args.feature_repeats < 0 or not 2 <= args.keep_features < 39:
        raise ValueError("密度曲线带宽、随机特征数或重复次数无效")
    out.mkdir(parents=True, exist_ok=True)
    previous_state=out/STAGES["01"]/"STATE.json"
    if previous_state.is_file() and read_json(previous_state).get("version")!=VERSION:
        raise ValueError("输出目录已有原CPU版本的统计，请为CUDA版本选择新的输出目录，例如6mm_tongji_gpu")
    configure_cuda(args,out)
    return source, out


def plain(value):
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, Path):
        return str(value)
    return value


def json_write(path, data):
    path = Path(path)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(plain(data), ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def csv_write(path, rows, fields=None):
    path = Path(path)
    if fields is None:
        fields = list(dict.fromkeys(k for row in rows for k in row))
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def npy_write(path, array):
    path = Path(path)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("wb") as stream:
        np.save(stream, array, allow_pickle=False)
    temp.replace(path)


def npz_write(path, **arrays):
    path = Path(path)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temp.replace(path)


def fingerprint(path):
    path = Path(path).resolve()
    stat = path.stat()
    return dict(path=str(path), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)


def digest(record):
    return hashlib.sha256(json.dumps(plain(record), sort_keys=True).encode()).hexdigest()


def stage(out, key, manifest, params, refresh=False):
    dest = out / STAGES[key]
    dest.mkdir(parents=True, exist_ok=True)
    _STAGE_STARTED[str(dest)] = time.monotonic()
    state = dict(version=VERSION, dataset_id=manifest["dataset_id"], parameters=params,execution=execution_state())
    state_path = dest / "STATE.json"
    if state_path.exists() and read_json(state_path) != plain(state):
        raise ValueError(f"{dest}已有其他数据/参数结果，请换新输出目录")
    json_write(state_path, state)
    if (dest / "DONE.json").is_file() and not refresh:
        if read_json(dest / "DONE.json")["state"] != plain(state):
            raise ValueError("完成记录与当前设置不一致")
        log(f"已完成，跳过：{dest.name}")
        return dest, True
    return dest, False


def finish(dest, **extra):
    if str(dest) in _STAGE_STARTED:
        extra.setdefault('elapsed_this_run_seconds', time.monotonic()-_STAGE_STARTED[str(dest)])
    json_write(dest / "DONE.json", dict(state=read_json(dest / "STATE.json"), **extra))
    log(f"完成：{dest}；本轮用时{extra.get('elapsed_this_run_seconds',0):.1f}秒")


def prepared(source, out):
    prep = out / STAGES["01"]
    if not (prep / "DONE.json").is_file():
        raise FileNotFoundError("请先完成01_prepare.py")
    m = read_json(prep / "manifest.json")
    if str(source) != m["input_root"]:
        raise ValueError("输入根目录与01准备阶段不同")
    for r in m["subjects"]:
        for name in ("features", "matrix", "original", "validation"):
            old = r[name]
            if fingerprint(old["path"]) != old:
                raise ValueError(f"输入文件已改变，不能混用旧统计缓存：{old['path']}")
    return prep, m


def require(out, key):
    dest = out / STAGES[key]
    if not (dest / "DONE.json").is_file():
        raise FileNotFoundError(f"请先完成{STAGES[key]}对应脚本")
    return dest


def cache(prep, subject, name):
    return np.load(prep / subject["cache"] / (name + ".npy"), mmap_mode="r", allow_pickle=False)


def standardize(features):
    x = np.asarray(features, dtype=np.float32).astype(np.float64)
    sd = x.std(axis=0, ddof=1)
    sd[sd == 0] = 1.
    return ((x - x.mean(axis=0)) / sd).astype(np.float32)


def row_norm(x):
    x = np.asarray(x, dtype=np.float32)
    x = x - x.mean(axis=1, keepdims=True)
    norm = np.sqrt((x * x).sum(axis=1, keepdims=True))
    norm[norm == 0] = 1.
    return x / norm


def saved_rows(record, mapping, start, end):
    """Read a bounded number of full source rows, then choose common columns."""
    matrix = np.load(record["matrix"]["path"], mmap_mode="r", allow_pickle=False)
    data = np.stack([np.array(matrix[int(i)], copy=True)[mapping] for i in mapping[start:end]])
    del matrix
    return data


def fig_save(fig, dest, name):
    fig.tight_layout()
    fig.savefig(dest / (name + ".png"), dpi=180, bbox_inches="tight")
    fig.savefig(dest / (name + ".svg"), bbox_inches="tight")
    plt.close(fig)


def describe(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return dict(n=0, mean=None, sd=None, median=None, minimum=None, maximum=None)
    return dict(n=len(values), mean=values.mean(), sd=values.std(ddof=1) if len(values)>1 else None,
                median=np.median(values), minimum=values.min(), maximum=values.max())


def dot_summary(z):
    """All unique off-diagonal edges: sum and sum of squares from rank<=39 factors."""
    if cuda_enabled():
        return get_runtime().dot_summary(z)
    x = np.asarray(z, dtype=np.float64)
    diag = np.einsum("ij,ij->i", x, x)
    gram = x.T @ x
    total = (np.dot(x.sum(axis=0), x.sum(axis=0)) - diag.sum()) / 2
    squares = (np.square(gram).sum() - np.square(diag).sum()) / 2
    return float(total), float(squares), diag


def edge_dot(z1, z2):
    if cuda_enabled():
        return get_runtime().edge_dot(z1,z2)
    a = np.asarray(z1, dtype=np.float64)
    b = np.asarray(z2, dtype=np.float64)
    da = np.einsum("ij,ij->i", a, a)
    db = np.einsum("ij,ij->i", b, b)
    return float((np.square(a.T @ b).sum() - np.dot(da, db)) / 2)


def correlation_from_moments(dot, sum_a, sum_b, square_a, square_b, edges):
    va = square_a - sum_a * sum_a / edges
    vb = square_b - sum_b * sum_b / edges
    if va <= 1e-18 or vb <= 1e-18:
        return float("nan")
    return float(np.clip((dot - sum_a * sum_b / edges) / np.sqrt(va * vb), -1, 1))


def correlation_from_gram(centered, a, b):
    if cuda_enabled():
        return get_runtime().gram_correlation(centered,a,b)
    va = float(a @ centered @ a)
    vb = float(b @ centered @ b)
    if va <= 1e-18 or vb <= 1e-18:
        return float("nan")
    return float(np.clip((a @ centered @ b) / np.sqrt(va * vb), -1, 1))


def density_key(density):
    return f"density_{density:.6f}".replace(".", "p")


def matrix_picture(matrix, dest, name, title, limits, coords=None, labels=None, cmap="coolwarm"):
    """Native-resolution PNG: exactly one source matrix cell per PNG pixel.

    Stream PNG scanlines; never resize, subsample nodes or allocate an N*N RGB image.
    A separate legend and HTML viewer add scales without sacrificing matrix pixels.
    """
    n, columns = matrix.shape
    lo, hi = limits
    if not hi > lo:
        hi = lo + 1.
    lut = (plt.get_cmap(cmap)(np.linspace(0, 1, 256))[:, :3] * 255).round().astype(np.uint8)
    path = dest / (name + ".png")
    temporary = path.with_name(path.name + ".tmp")
    def png_chunk(stream, kind, data):
        stream.write(struct.pack("!I", len(data)))
        stream.write(kind)
        stream.write(data)
        stream.write(struct.pack("!I", zlib.crc32(kind + data) & 0xffffffff))
    with temporary.open("wb") as stream:
        stream.write(b"\x89PNG\r\n\x1a\n")
        png_chunk(stream, b"IHDR", struct.pack("!2I5B", columns, n, 8, 2, 0, 0, 0))
        compressor = zlib.compressobj(3)
        for i in range(n):
            row = np.asarray(matrix[i], dtype=float)
            valid = np.isfinite(row)
            index = np.clip(np.nan_to_num((row - lo) / (hi - lo), nan=0), 0, 1)
            rgb = lut[np.rint(index * 255).astype(np.uint8)]
            rgb[~valid] = [160, 160, 160]
            encoded = compressor.compress(b"\0" + rgb.tobytes())
            if encoded:
                png_chunk(stream, b"IDAT", encoded)
            if i == n-1 or (i+1) % 1000 == 0:
                log(f"full heatmap {name}: {i+1:,}/{n:,} rows; {n:,}x{columns:,}, no subset")
        tail = compressor.flush()
        if tail:
            png_chunk(stream, b"IDAT", tail)
        png_chunk(stream, b"IEND", b"")
    temporary.replace(path)
    fig, ax = plt.subplots(figsize=(7, 1.5))
    fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(lo, hi), cmap=cmap),
                 cax=ax, orientation="horizontal", label=title)
    fig_save(fig, dest, name + "_legend")
    import html
    metadata = coords.tolist() if coords is not None else labels
    payload = json.dumps(metadata, ensure_ascii=False).replace("<", "\\u003c")
    html_text = r'''<!doctype html><meta charset="utf-8"><title>TITLE</title>
<style>body{font:15px sans-serif;margin:16px}#viewport{overflow:auto;width:97vw;height:75vh;border:1px solid #aaa}img#matrix{image-rendering:pixelated;max-width:none}button{margin:4px}#info{white-space:pre-wrap}</style>
<h2>TITLE</h2><p>完整矩阵：ROWS × COLS，每个节点均保留。100%时每个矩阵单元格对应1个图像像素；浏览器缩小时只改变屏幕显示，不改变源PNG和NPY。</p>
<button onclick="zoom(.1)">10%</button><button onclick="zoom(.25)">25%</button><button onclick="zoom(.5)">50%</button><button onclick="zoom(1)">100%</button><button onclick="zoom(2)">200%</button>
<p id="info">移动到图像上查看行、列节点编号及坐标/被试名。精确数值保存在对应.npy矩阵。</p>
<div id="viewport"><img id="matrix" src="IMAGE"></div><img src="LEGEND" style="max-width:95vw">
<script>const rows=ROWS, cols=COLS, meta=PAYLOAD, im=document.getElementById('matrix');
function zoom(v){im.style.width=(cols*v)+'px';im.style.height=(rows*v)+'px'}zoom(Math.min(1,900/cols));
im.onmousemove=e=>{const r=im.getBoundingClientRect(),j=Math.min(cols-1,Math.floor((e.clientX-r.left)/r.width*cols)),i=Math.min(rows-1,Math.floor((e.clientY-r.top)/r.height*rows));document.getElementById('info').textContent='row='+i+'  col='+j+(meta?'\nrow: '+JSON.stringify(meta[i])+'\ncol: '+JSON.stringify(meta[j]):'')};</script>'''
    replacements = {"TITLE": html.escape(title), "ROWS": str(n), "COLS": str(columns),
                    "IMAGE": name + ".png", "LEGEND": name + "_legend.png", "PAYLOAD": payload}
    for key, value in replacements.items():
        html_text = html_text.replace(key, value)
    (dest / (name + ".html")).write_text(html_text, encoding="utf-8")
    json_write(dest / (name + "_scope.json"), dict(rows=n, columns=columns,
        scope="all common nodes; one matrix cell per source PNG pixel; no node subset or numerical downsampling",
        color_limits=[lo, hi], nan_color="gray", title=title))


def run(main):
    began = time.monotonic()
    stop = threading.Event()
    def heartbeat():
        last_heartbeat = began
        while not stop.wait(10):
            now = time.monotonic()
            if now-_LAST_LOG_TIME >= 30 and now-last_heartbeat >= 30:
                print(f"[analysis] [运行中] 已运行{now-began:.0f}秒；尚无新的完成计数；上次事件：{_LAST_LOG_TEXT}", flush=True)
                last_heartbeat = now
    thread = None
    if Path(sys.argv[0]).name not in ('run_all.py','run_one.py'):
        thread = threading.Thread(target=heartbeat,daemon=True)
        thread.start()
    try:
        result = main()
        raise SystemExit(result or 0)
    except KeyboardInterrupt:
        log("已中断。已完成模块/病例保留；下次同参数启动会跳过已完成项。")
        raise SystemExit(130)
    except Exception as error:
        log(f"ERROR: {error}")
        raise SystemExit(1)
    finally:
        stop.set()
        if thread is not None:
            thread.join(timeout=1)
        log(f"进程结束：{Path(sys.argv[0]).name}；本轮总用时{time.monotonic()-began:.1f}秒")
