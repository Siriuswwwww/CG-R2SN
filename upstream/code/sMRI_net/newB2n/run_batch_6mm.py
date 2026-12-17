#!/usr/bin/env python
"""按 AD_S01-AD_S07 / 输入文件名，顺序调用现有 run_6mm.py（01-04）。"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time


GROUPS = tuple(f"AD_S{i:02d}" for i in range(1, 8))
OUTPUTS = (
    "feat39_nz.npz", "feat39_meta.json", "feat39_6mm_nz.npz",
    "feat39_6mm_meta.json", "corr_6mm.npy", "validate.json",
)
FIELDS = (
    "group", "subject", "status", "nodes", "matrix_MB", "case_directory_MB",
    "elapsed_seconds", "input", "output", "message",
)


def input_record(image: Path) -> dict:
    stat = image.stat()
    return {"path": str(image), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def find_cases(root: Path, groups: list[str], pattern: str) -> list[tuple[str, str, Path]]:
    cases = []
    problems = []
    for group in groups:
        folder = root / group / "mri"
        if not folder.is_dir():
            problems.append(f"不存在目录：{folder}")
            continue
        images = sorted(
            (p.resolve() for p in folder.glob(pattern)
             if p.is_file() and p.name.lower().endswith((".nii", ".nii.gz"))),
            key=lambda p: p.name,
        )
        if not images:
            problems.append(f"未找到符合 {pattern} 的 NIfTI：{folder}")
            continue
        seen = set()
        for image in images:
            name = image.name[:-7] if image.name.lower().endswith(".nii.gz") else image.name[:-4]
            if name in seen:
                problems.append(f"同一组中存在输出同名输入（如 .nii 和 .nii.gz）：{folder / name}")
            seen.add(name)
            cases.append((group, name, image))
        print(f"[batch] {group}: {len(images)} 张灰质图", flush=True)
    if problems:
        raise ValueError("\n".join(problems))
    return cases


def completed_record(output: Path, source: dict) -> dict | None:
    marker = output / "batch_done.json"
    if not marker.is_file():
        return None
    try:
        record = json.loads(marker.read_text(encoding="utf-8"))
        if record["input"] != source or record["block"] != 6:
            return None
        for name in OUTPUTS:
            path = output / name
            if not path.is_file() or path.stat().st_size != record["files"][name]:
                return None
        return record
    except (OSError, ValueError, KeyError, TypeError):
        return None


def atomic_json(path: Path, record: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def write_summary(path: Path, rows: list[dict]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", required=True, help="包含 AD_S01-AD_S07 的 MCAD_T1 目录")
    parser.add_argument("--output-root", required=True, help="批处理结果根目录")
    parser.add_argument("--groups", nargs="+", choices=GROUPS, default=list(GROUPS))
    parser.add_argument("--pattern", default="mwp1*.nii*", help="默认只处理 mwp1 开头的 .nii/.nii.gz 灰质图")
    parser.add_argument("--dry-run", action="store_true", help="只列出输入和输出，不运行计算")
    args = parser.parse_args()
    input_root = Path(args.input_root).expanduser().resolve()
    output_root = Path(args.output_root).expanduser().resolve()
    if len(args.groups) != len(set(args.groups)):
        parser.error("--groups 不能重复指定同一组")
    root = Path(__file__).resolve().parent
    runner = root / "run_6mm.py"
    required = (
        runner, root / "brain2net" / "__init__.py",
        *(root / "scripts" / name for name in (
            "01_features.py", "02_pool6mm.py", "03_network.py", "04_validate.py",
        )),
    )
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f"缺少程序文件，请完整上传 newB2n：{path}")
    cases = find_cases(input_root, args.groups, args.pattern)
    print(f"[batch] 共 {len(cases)} 例；逐例运行 01-04；block=6；不指定外部 mask", flush=True)
    print(f"[batch] 输出根目录：{output_root}", flush=True)
    if args.dry_run:
        for group, name, image in cases:
            print(f"[plan] {image} -> {output_root / group / name}", flush=True)
        return 0

    import numpy as np

    output_root.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    # 与单例试跑一致，默认限制为4个数值库线程；已有环境设置则沿用。
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env.setdefault(key, "4")
    rows = []
    failures = 0
    for index, (group, name, image) in enumerate(cases, start=1):
        output = output_root / group / name
        row = {field: "" for field in FIELDS}
        row.update(group=group, subject=name, input=str(image), output=str(output))
        start = time.perf_counter()
        print(f"\n[batch] {index}/{len(cases)} {group}/{name}", flush=True)
        try:
            source = input_record(image)
            record = completed_record(output, source)
            if record is not None:
                row.update(status="skipped_completed", nodes=record["nodes"],
                           matrix_MB=f'{record["files"]["corr_6mm.npy"] / 1e6:.2f}')
                print("[batch] 已有匹配的完整处理记录，跳过", flush=True)
            else:
                conflicts = [name for name in OUTPUTS if (output / name).exists()]
                if conflicts or (output / "batch_done.json").exists():
                    row.update(status="blocked_existing", message="已有输出但无匹配的完成记录，不覆盖；请检查此目录或指定新的输出根目录")
                    failures += 1
                    print(f"[batch] {row['message']}：{output}", flush=True)
                else:
                    output.mkdir(parents=True, exist_ok=True)
                    log_path = output / "run_6mm.log"
                    print(f"[batch] 开始01-04；详细进度：{log_path}", flush=True)
                    with log_path.open("a", encoding="utf-8") as log:
                        log.write(f"\n[batch] start: {datetime.now(timezone.utc).isoformat()}\n")
                        log.flush()
                        result = subprocess.run(
                            [sys.executable, "-u", str(runner), "--input", str(image), "--output", str(output)],
                            cwd=str(root), env=env, stdout=log, stderr=subprocess.STDOUT,
                        )
                    if result.returncode != 0:
                        raise RuntimeError(f"01-04 返回码 {result.returncode}；详情见 {log_path}")
                    # 完成标记只在原流程正常结束、文件可读后写入。
                    matrix = np.load(output / "corr_6mm.npy", mmap_mode="r")
                    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
                        raise ValueError("最终矩阵不是方阵")
                    nodes = int(matrix.shape[0])
                    del matrix
                    json.loads((output / "validate.json").read_text(encoding="utf-8"))
                    sizes = {name: (output / name).stat().st_size for name in OUTPUTS}
                    record = {"input": source, "block": 6, "nodes": nodes, "files": sizes,
                              "completed_utc": datetime.now(timezone.utc).isoformat()}
                    atomic_json(output / "batch_done.json", record)
                    row.update(status="completed", nodes=nodes, matrix_MB=f'{sizes["corr_6mm.npy"] / 1e6:.2f}')
                    print(f"[batch] 完成：{nodes:,} 节点；网络 {sizes['corr_6mm.npy'] / 1e6:.2f} MB", flush=True)
        except (OSError, ValueError, RuntimeError, KeyError) as exc:
            failures += 1
            row.update(status="failed", message=str(exc))
            print(f"[batch] ERROR: {exc}", flush=True)
        row["elapsed_seconds"] = f"{time.perf_counter() - start:.1f}"
        if output.is_dir():
            row["case_directory_MB"] = f"{sum(p.stat().st_size for p in output.iterdir() if p.is_file()) / 1e6:.2f}"
        rows.append(row)
        write_summary(output_root / "batch_summary.csv", rows)
    completed = sum(row["status"] == "completed" for row in rows)
    skipped = sum(row["status"] == "skipped_completed" for row in rows)
    print(f"\n[batch] 本轮结束：新完成 {completed}；已完成跳过 {skipped}；失败或需检查 {failures}", flush=True)
    print(f"[batch] 每例节点数、网络大小和状态：{output_root / 'batch_summary.csv'}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\n[batch] 已中断。下次启动会跳过有完整完成记录的病例；未完成输出保留供检查。", file=sys.stderr)
        raise SystemExit(130)
    except (OSError, ValueError, ImportError) as exc:
        print(f"[batch] ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
