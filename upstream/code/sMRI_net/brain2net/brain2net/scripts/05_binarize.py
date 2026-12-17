import argparse
import json
from pathlib import Path

import numpy as np


def automatic_threshold(matrix):
    """抽样非对角元素，用 Otsu 方法自动估计阈值。"""
    n = matrix.shape[0]
    rng = np.random.default_rng(42)

    i = rng.integers(0, n, size=500_000)
    j = rng.integers(0, n, size=500_000)
    keep = i != j

    values = np.asarray(
        matrix[i[keep], j[keep]], dtype=np.float64
    )
    values = values[np.isfinite(values)]

    if values.size == 0:
        raise ValueError("没有有效的相似度可用于估计阈值")

    low, high = float(values.min()), float(values.max())
    if low == high:
        raise ValueError("抽样相似度全部相同，无法自动划分")

    hist, edges = np.histogram(
        values, bins=1024, range=(low, high)
    )
    centers = (edges[:-1] + edges[1:]) / 2

    counts = np.cumsum(hist).astype(np.float64)
    moments = np.cumsum(hist * centers)
    total = counts[-1]
    denominator = counts * (total - counts)

    score = np.full(hist.size, -np.inf)
    valid = denominator > 0
    score[valid] = (
        moments[-1] * counts[valid]
        - moments[valid] * total
    ) ** 2 / denominator[valid]

    return float(edges[int(np.argmax(score)) + 1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--matrix", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    source = Path(args.matrix).resolve()
    out = Path(args.out_dir).resolve()

    # 磁盘映射：不一次性将完整矩阵加载到内存。
    matrix = np.load(source, mmap_mode="r", allow_pickle=False)
    if (
        matrix.ndim != 2
        or matrix.shape[0] != matrix.shape[1]
        or matrix.shape[0] < 2
    ):
        raise ValueError("输入必须是至少含两个节点的方阵")
    if not np.issubdtype(matrix.dtype, np.floating):
        raise ValueError("输入应为浮点型加权相似度矩阵")

    out.mkdir(parents=True, exist_ok=True)
    bool_path = out / "binary_bool.npy"
    packed_path = out / "binary_packbits.npy"
    report_path = out / "binary_report.json"

    for path in (bool_path, packed_path, report_path):
        if path.exists():
            raise FileExistsError(
                f"输出已存在，请换一个输出目录：{path}"
            )

    n = matrix.shape[0]
    threshold = automatic_threshold(matrix)
    print(f"节点数：{n}", flush=True)
    print(f"自动阈值：{threshold:.6f}", flush=True)
    print("规则：r > threshold；对角线置零", flush=True)

    binary = np.lib.format.open_memmap(
        bool_path, mode="w+", dtype=np.bool_, shape=(n, n)
    )
    packed = np.lib.format.open_memmap(
        packed_path,
        mode="w+",
        dtype=np.uint8,
        shape=(n, (n + 7) // 8),
    )

    kept_entries = 0
    invalid_entries = 0

    for start in range(0, n, 256):
        stop = min(start + 256, n)
        values = matrix[start:stop]
        finite = np.isfinite(values)
        invalid_entries += int((~finite).sum())

        block = finite & (values > threshold)

        # 删除节点与自身的连接。
        block[
            np.arange(stop - start),
            np.arange(start, stop),
        ] = False

        binary[start:stop] = block
        packed[start:stop] = np.packbits(
            block, axis=1, bitorder="big"
        )
        kept_entries += int(block.sum())

        print(f"已处理 {stop}/{n} 行", flush=True)

    binary.flush()
    packed.flush()
    del binary, packed

    # 检查首尾行能否正确解码。
    binary_check = np.load(bool_path, mmap_mode="r")
    packed_check = np.load(packed_path, mmap_mode="r")
    for row in (0, n - 1):
        restored = np.unpackbits(
            packed_check[row], count=n, bitorder="big"
        )
        if not np.array_equal(restored, binary_check[row]):
            raise RuntimeError("按位压缩解码检查失败")
    del binary_check, packed_check

    sizes = {
        "weighted": source.stat().st_size,
        "bool": bool_path.stat().st_size,
        "packbits": packed_path.stat().st_size,
    }

    report = {
        "source_matrix": str(source),
        "source_dtype": str(matrix.dtype),
        "n_nodes": n,
        "threshold_method": "sampled_otsu",
        "random_seed": 42,
        "sample_attempts": 500000,
        "histogram_bins": 1024,
        "threshold": threshold,
        "rule": "finite(r) and r > threshold",
        "diagonal_zero": True,
        "bitorder": "big",
        "packing_axis": 1,
        "density_excluding_diagonal": (
            kept_entries / (n * (n - 1))
        ),
        "invalid_entries_set_to_zero": invalid_entries,
        "sizes_bytes": sizes,
        "reduction_percent": {
            name: 100 * (1 - sizes[name] / sizes["weighted"])
            for name in ("bool", "packbits")
        },
        "roundtrip_check": "first_and_last_rows_passed",
    }

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)

    print("\n完成")
    print(
        "连接密度："
        f"{report['density_excluding_diagonal']:.4%}"
    )
    for name, size in sizes.items():
        print(f"{name}: {size / 1e9:.4f} GB")
    print(
        f"[05] density: "
        f"{report['density_excluding_diagonal']:.4%}",
        flush=True,
    )

    print(
        f"[05] input {source}  "
        f"{sizes['weighted'] / 1e6:.2f} MB",
        flush=True,
    )

    for name, path in (
            ("bool", bool_path),
            ("packbits", packed_path),
    ):
        size = sizes[name]
        saved = sizes["weighted"] - size
        reduction = report["reduction_percent"][name]

        print(
            f"[05] wrote {path}  "
            f"{size / 1e6:.2f} MB "
            f"({size / 1e9:.4f} GB)",
            flush=True,
        )
        print(
            f"[05] {name} storage saved: "
            f"{saved / 1e6:.2f} MB "
            f"({reduction:.2f}%)",
            flush=True,
        )

    print(
        f"[05] wrote {report_path}  "
        f"{report_path.stat().st_size / 1e6:.4f} MB",
        flush=True,
    )

    added = (
            sizes["bool"]
            + sizes["packbits"]
            + report_path.stat().st_size
    )
    print(
        f"[05] additional output storage: "
        f"{added / 1e6:.2f} MB",
        flush=True,
    )
    print("[05] done; original matrix retained", flush=True)


if __name__ == "__main__":
    main()