"""Shared utilities for the numbered analysis scripts. Keep this file beside them."""
import argparse
import csv
import json
import hashlib
import sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument('--input', help='Original network root; same for all numbered scripts')
    p.add_argument('--output', help='Analysis root; same for all numbered scripts')
    return p


def roots(args):
    source = Path((args.input or input('输入原始网络结果根目录：\n> ')).strip().strip('"').strip("'")).expanduser().resolve()
    out = Path((args.output or input('输入统计结果总目录：\n> ')).strip().strip('"').strip("'")).expanduser().resolve()
    if not source.is_dir() or out == source or out in source.parents:
        raise ValueError('输入不存在，或输出等于输入/输入上级目录')
    out.mkdir(parents=True, exist_ok=True)
    return source,out


def stage(out,name):
    path = out/name
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f'{path} 非空；为避免混合参数或覆盖，请使用新的统计总目录，或自行移走这个阶段目录后重跑本阶段')
    path.mkdir(parents=True,exist_ok=True)
    return path


def fingerprint(path):
    path = Path(path)
    s = path.stat()
    return dict(path=str(path.resolve()),size=s.st_size,mtime_ns=s.st_mtime_ns)


def prepared(source,out):
    path=out/'01_prepare'
    if not (path/'DONE.json').is_file():
        raise FileNotFoundError('请先成功运行01_prepare.py，不能使用未完成的缓存')
    manifest=json.loads((path/'manifest.json').read_text(encoding='utf-8'))
    if manifest['input_root'] != str(source):
        raise ValueError('输入根目录与01缓存不同；请使用相同路径或新输出目录重新准备')
    for record in manifest['subjects']:
        for name in ('feature_file','matrix_file'):
            old=record[name]
            if fingerprint(old['path']) != old:
                raise ValueError(f"源文件自01后改变：{old['path']}；不能混用旧缓存")
    return path,manifest


def require_stage(out,name,manifest):
    path=out/name
    done=path/'DONE.json'
    if not done.is_file():
        raise FileNotFoundError(f'请先完成{name}对应脚本')
    if json.loads(done.read_text(encoding='utf-8'))['dataset_id'] != manifest['dataset_id']:
        raise ValueError(f'{name}来自不同缓存')
    return path


def finish(path,manifest,**extra):
    json_write(path/'DONE.json',dict(dataset_id=manifest['dataset_id'],**extra))
    log(f'DONE: {path}')


def run(main):
    try:
        main()
    except KeyboardInterrupt:
        log('Interrupted: this stage may be incomplete; no DONE marker was written')
        sys.exit(130)
    except Exception as error:
        log(f'ERROR: {error}')
        sys.exit(1)


def cache_array(prep,record,name):
    return np.load(prep/record['cache_dir']/(name+'.npy'),mmap_mode='r',allow_pickle=False)

def log(text):
    print(f"[stats] {text}", flush=True)

def csv_write(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def json_write(path, data):
    def convert(value):
        if isinstance(value, dict):
            return {k: convert(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [convert(v) for v in value]
        if isinstance(value, np.ndarray):
            return convert(value.tolist())
        if isinstance(value, (float, np.floating)):
            return float(value) if np.isfinite(value) else None
        if isinstance(value, np.integer):
            return int(value)
        return value
    path.write_text(json.dumps(convert(data), ensure_ascii=False, indent=2), encoding="utf-8")

def factors(features):
    # Reproduce brain2net.network.standardize and _row_norm (float32 order).
    x = np.asarray(features, dtype=np.float32).astype(np.float64)
    sd = x.std(axis=0, ddof=1)
    sd[sd == 0] = 1
    z = ((x - x.mean(axis=0)) / sd).astype(np.float32)
    z = z - z.mean(axis=1, keepdims=True)
    norm = np.sqrt((z * z).sum(axis=1, keepdims=True))
    norm[norm == 0] = 1
    return z / norm

def pearson(a, b):
    keep = np.isfinite(a) & np.isfinite(b)
    if keep.sum() < 3 or np.std(a[keep]) == 0 or np.std(b[keep]) == 0:
        return float("nan")
    return float(np.corrcoef(a[keep], b[keep])[0, 1])

def spearman(a, b):
    keep = np.isfinite(a) & np.isfinite(b)
    if keep.sum() < 3 or np.std(a[keep]) == 0 or np.std(b[keep]) == 0:
        return float("nan")
    # Deliberately discard p-values: edges are not independent observations.
    return float(spearmanr(a[keep], b[keep]).statistic)

def edges_from(z, ii, jj):
    return np.einsum("ij,ij->i", z[ii], z[jj], optimize=True).astype(np.float64)

def figure_save(fig, out, name):
    fig.tight_layout()
    fig.savefig(out / f"{name}.png", dpi=180, bbox_inches="tight")
    fig.savefig(out / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)

def matrix_plot(a, out, name, title, labels=None, cmap="coolwarm", limits=None):
    fig, ax = plt.subplots(figsize=(8, 7))
    kwargs = {} if limits is None else dict(vmin=limits[0], vmax=limits[1])
    image = ax.imshow(a, cmap=cmap, **kwargs)
    ax.set_title(title)
    if labels is not None:
        ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=7)
        ax.set_yticks(range(len(labels)), labels, fontsize=7)
    else:
        ax.set_xlabel("Shared preview node index (not atlas regions)")
        ax.set_ylabel("Shared preview node index (not atlas regions)")
    fig.colorbar(image, ax=ax, shrink=.8)
    figure_save(fig, out, name)

def discover(root, output):
    records = []
    excluded = []
    for path in sorted(root.rglob("*feat39_3mm_nz.npz")):
        if output == path.parent or output in path.parents:
            continue
        suffix = "feat39_3mm_nz.npz"
        prefix = path.name[:-len(suffix)]
        matrix = path.parent / (prefix + "corr_3mm.npy")
        subject = str(path.parent.relative_to(root)) or path.parent.name
        if subject == ".":
            subject = root.name
        if not matrix.is_file():
            excluded.append(dict(subject=subject, reason="missing corr_3mm.npy", file=str(path)))
            continue
        try:
            with np.load(path, allow_pickle=False) as f:
                x = np.asarray(f["features"], dtype=np.float32)
                xyz = np.asarray(f["xyz"], dtype=np.float64)
            if x.ndim != 2 or x.shape[0] < 3 or x.shape[1] != 39:
                raise ValueError("expected at least 3 nodes and exactly 39 features")
            if xyz.shape != (len(x), 3) or not np.isfinite(xyz).all() or not np.isfinite(x).all():
                raise ValueError("invalid coordinates/features")
            keys = [tuple(v) for v in np.rint(xyz * 1000).astype(np.int64)]
            if len(set(keys)) != len(keys):
                raise ValueError("duplicate coordinates after 0.001mm rounding")
            r = np.load(matrix, mmap_mode="r", allow_pickle=False)
            if r.shape != (len(x), len(x)) or not np.issubdtype(r.dtype, np.floating):
                raise ValueError("matrix shape/type inconsistent with features")
            if matrix.stat().st_size != r.offset + r.nbytes:
                raise ValueError("matrix file length inconsistent with header")
            validation = path.parent / (prefix + "validate.json")
            state = path.parent / "batch_state.json"
            status = "not_certified"
            if state.is_file():
                completion = json.loads(state.read_text(encoding="utf-8"))
                if 3 not in completion.get("completed_steps", []):
                    raise ValueError("batch_state does not record successful step03")
                status = "step03_recorded"
            elif validation.is_file():
                vr = json.loads(validation.read_text(encoding="utf-8"))
                if "matrix_spectrum" in vr:
                    status = "matrix_validation_recorded"
            if status == "not_certified":
                log(f"WARNING {subject}: no successful step03/complete04 record; sampled checks only")
            # Inspect affine metadata without loading the large 1mm feature array.
            source_npz = path.parent / (prefix + "feat39_nz.npz")
            affine = None
            if source_npz.is_file():
                with np.load(source_npz, allow_pickle=False) as f:
                    if "affine" in f:
                        affine = np.asarray(f["affine"], dtype=float)
            records.append(dict(subject=subject, feature_path=path, matrix_path=matrix,
                                xyz=xyz, keys=keys, affine=affine, completion=status,
                                n_nodes=len(x), matrix_bytes=matrix.stat().st_size))
            del r, x
        except Exception as error:
            excluded.append(dict(subject=subject, reason=str(error), file=str(path)))
    return records, excluded
