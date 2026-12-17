import argparse
import json
from pathlib import Path

import numpy as np


def log(message):
    print(f"[05] {message}", flush=True)


def automatic_threshold(matrix):
    """连续读取抽样行，在内存中抽取连接，再计算 Otsu 阈值。"""
    n = matrix.shape[0]
    rng = np.random.default_rng(42)

    row_count = min(128, n)
    target_samples = 500_000

    # 按磁盘行号排序，减少来回跳转。
    rows = np.sort(
        rng.choice(n, size=row_count, replace=False)
    )
    base_count, remainder = divmod(target_samples, row_count)

    samples = []
    log(
        f"sampling: reading {row_count} rows; "
        f"target up to {target_samples:,} connections"
    )

    for index, row_id in enumerate(rows):
        # 强制将整行连续读取到内存。
        row = np.array(
            matrix[int(row_id), :],
            dtype=np.float64,
            copy=True,
        )

        count = min(
            base_count + int(index < remainder),
            n - 1,
        )

        # 从 n-1 个非对角线位置抽样，不重复选择。
        columns = rng.choice(n - 1, size=count, replace=False)
        columns += columns >= row_id

        values = row[columns]
        samples.append(values[np.isfinite(values)])

        if (index + 1) % 16 == 0 or index + 1 == row_count:
            log(f"sampling rows {index + 1}/{row_count}")

    values = np.concatenate(samples)

    if values.size == 0:
        raise ValueError("抽样中没有有效的相似度")

    low = float(values.min())
    high = float(values.max())

    if low == high:
        raise ValueError("抽样相似度全部相同，无法自动计算阈值")

    log(
        f"valid samples: {values.size:,}; "
        f"range: [{low:.6f}, {high:.6f}]"
    )

    # Otsu：寻找类间方差最大的切分位置。
    hist, edges = np.histogram(
        values,
        bins=1024,
        range=(low, high),
    )
    centers = (edges[:-1] + edges[1:]) / 2

    counts = np.cumsum(hist).astype(np.float64)
    moments = np.cumsum(hist * centers)
    total = counts[-1]

    denominator = counts * (total - counts)
    valid = denominator > 0

    scores = np.full(hist.size, -np.inf)
    scores[valid] = (
        moments[-1] * counts[valid]
        - moments[valid] * total
    ) ** 2 / denominator[valid]

    if not np.any(valid):
        raise ValueError("相似度分布无法划分为两个非空组")

    threshold = float(
        edges[int(np.argmax(scores)) + 1]
    )

    sampling_info = {
        "strategy": "random_rows_then_random_columns",
        "seed": 42,
        "sampled_rows": row_count,
        "target_samples": target_samples,
        "valid_samples": int(values.size),
        "histogram_bins": 1024,
    }

    return threshold, sampling_info


def main():
    parser = argparse.ArgumentParser(
        description="自动二值化网络并比较存储空间"
    )
    parser.add_argument("--matrix", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    source = Path(args.matrix).resolve()
    out = Path(args.out_dir).resolve()

    if not source.is_file():
        raise FileNotFoundError(f"找不到输入矩阵：{source}")

    log(f"opening {source}")

    matrix = np.load(
        source,
        mmap_mode="r",
        allow_pickle=False,
    )

    if (
        matrix.ndim != 2
        or matrix.shape[0] != matrix.shape[1]
        or matrix.shape[0] < 2
    ):
        raise ValueError("输入必须是至少包含两个节点的方阵")

    if not np.issubdtype(matrix.dtype, np.floating):
        raise ValueError("输入必须是浮点型加权矩阵")

    n = matrix.shape[0]
    input_bytes = source.stat().st_size

    log(f"nodes: {n:,}; dtype: {matrix.dtype}")
    log(
        f"input storage: {input_bytes / 1e6:.2f} MB "
        f"({input_bytes / 1e9:.4f} GB)"
    )

    out.mkdir(parents=True, exist_ok=True)
    bool_path = out / "binary_bool.npy"
    packed_path = out / "binary_packbits.npy"
    report_path = out / "binary_report.json"

    # 防止覆盖已有结果。
    for path in (bool_path, packed_path, report_path):
        if path.exists():
            raise FileExistsError(
                f"输出已存在，请使用新的输出目录：{path}"
            )

    log("estimating automatic Otsu threshold")
    threshold, sampling_info = automatic_threshold(matrix)

    log(f"automatic threshold: {threshold:.6f}")
    log("rule: finite(r) and r > threshold; diagonal=0")
    log(
        "estimated additional matrix storage: "
        f"{(n * n + n * ((n + 7) // 8)) / 1e9:.4f} GB"
    )

    binary = np.lib.format.open_memmap(
        bool_path,
        mode="w+",
        dtype=np.bool_,
        shape=(n, n),
    )
    packed = np.lib.format.open_memmap(
        packed_path,
        mode="w+",
        dtype=np.uint8,
        shape=(n, (n + 7) // 8),
    )

    kept_entries = 0
    invalid_entries = 0
    block_rows = 256

    log("binarizing and writing outputs")

    for start in range(0, n, block_rows):
        stop = min(start + block_rows, n)
        values = matrix[start:stop]

        finite = np.isfinite(values)
        invalid_entries += int((~finite).sum())

        block = finite & (values > threshold)

        # 去掉当前块对应的对角线。
        block[
            np.arange(stop - start),
            np.arange(start, stop),
        ] = False

        binary[start:stop] = block
        packed[start:stop] = np.packbits(
            block,
            axis=1,
            bitorder="big",
        )

        kept_entries += int(block.sum())

        log(
            f"rows {stop}/{n} "
            f"({100 * stop / n:.1f}%)"
        )

    log("flushing output files")
    binary.flush()
    packed.flush()
    del binary, packed

    # 检查首尾行的打包、解包结果。
    log("checking packed first and last rows")

    binary_check = np.load(bool_path, mmap_mode="r")
    packed_check = np.load(packed_path, mmap_mode="r")

    for row_id in (0, n - 1):
        restored = np.unpackbits(
            packed_check[row_id],
            count=n,
            bitorder="big",
        )
        if not np.array_equal(
            restored,
            binary_check[row_id],
        ):
            raise RuntimeError("按位压缩解码检查失败")

    del binary_check, packed_check

    sizes = {
        "weighted": input_bytes,
        "bool": bool_path.stat().st_size,
        "packbits": packed_path.stat().st_size,
    }

    density = kept_entries / (n * (n - 1))

    report = {
        "source_matrix": str(source),
        "source_dtype": str(matrix.dtype),
        "n_nodes": n,
        "threshold_method": "row_sampled_otsu",
        "sampling": sampling_info,
        "threshold": threshold,
        "rule": "finite(r) and r > threshold",
        "diagonal_zero": True,
        "bitorder": "big",
        "packing_axis": 1,
        "density_excluding_diagonal": density,
        "invalid_entries_set_to_zero": invalid_entries,
        "sizes_bytes": sizes,
        "reduction_percent": {
            name: 100 * (1 - sizes[name] / input_bytes)
            for name in ("bool", "packbits")
        },
        "roundtrip_check": "first_and_last_rows_passed",
        "note": (
            "Engineering storage test; "
            "Otsu is not a statistical significance test."
        ),
    }

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            ensure_ascii=False,
            indent=2,
        )

    log(f"density: {density:.4%}")
    log(
        f"input {source}  "
        f"{input_bytes / 1e6:.2f} MB "
        f"({input_bytes / 1e9:.4f} GB)"
    )

    for name, path in (
        ("bool", bool_path),
        ("packbits", packed_path),
    ):
        size = sizes[name]
        saved = input_bytes - size
        reduction = report["reduction_percent"][name]

        log(
            f"wrote {path}  "
            f"{size / 1e6:.2f} MB "
            f"({size / 1e9:.4f} GB)"
        )
        log(
            f"{name} storage saved: "
            f"{saved / 1e6:.2f} MB "
            f"({reduction:.2f}%)"
        )

    report_bytes = report_path.stat().st_size
    added_bytes = (
        sizes["bool"]
        + sizes["packbits"]
        + report_bytes
    )

    log(
        f"wrote {report_path}  "
        f"{report_bytes / 1e6:.4f} MB"
    )
    log(
        f"additional output storage: "
        f"{added_bytes / 1e6:.2f} MB"
    )
    log("done; original matrix retained")
    log("storage sizes are file bytes, not RAM usage")


if __name__ == "__main__":
    main()