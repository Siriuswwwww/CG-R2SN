#!/usr/bin/env python
"""原 brain2net 的 01-04 流程；仅将第二步块边长从 3 改为 6。

PyCharm：填写下面的路径后，右键运行本文件。路径留空时在控制台输入。
服务器：python -u run_6mm.py --input /path/mwp1_subject.nii --output /path/result
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time


# ==================== 在 PyCharm 中只需要修改这里 ====================
# 输入一张灰质 NIfTI 图像，必须是 1 x 1 x 1 mm 网格。
# 例如：INPUT_NIFTI = r"example/local\实验组\结构梯度\test\mwp11_NC001.nii"
INPUT_NIFTI = r""

# 每例使用一个单独的、新的结果目录。
# 例如：OUTPUT_DIR = r"example/project\result\e9\6mm\mwp11_NC001"
OUTPUT_DIR = r""

# 方法2：直接使用 CAT12 的 mwp1 灰质图时，保持空字符串，与原流程一致。
# 如果原来使用了 mask，就在这里填写同一张、与输入图像网格一致的 mask。
MASK_NIFTI = r""
# ====================================================================


def clean_path(value: str) -> Path:
    return Path(value.strip().strip('"').strip("'")).expanduser().resolve()


def main() -> int:
    parser = argparse.ArgumentParser(description="brain2net 6mm：执行原 01-04，只改变块平均尺度")
    parser.add_argument("--input", default=INPUT_NIFTI, help="一张 1mm 灰质 NIfTI 图像")
    parser.add_argument("--output", default=OUTPUT_DIR, help="本例结果目录")
    parser.add_argument("--mask", default=MASK_NIFTI, help="可选；沿用原来使用的 mask")
    args = parser.parse_args()

    input_text = args.input.strip() or input("请输入灰质图像完整路径：").strip()
    output_text = args.output.strip() or input("请输入结果目录完整路径：").strip()
    if not input_text or not output_text:
        parser.error("输入文件和结果目录都必须填写。")
    image_path = clean_path(input_text)
    output_dir = clean_path(output_text)
    mask_path = clean_path(args.mask) if args.mask.strip() else None
    if not image_path.is_file():
        raise FileNotFoundError(f"找不到输入图像：{image_path}")
    if mask_path is not None and not mask_path.is_file():
        raise FileNotFoundError(f"找不到 mask：{mask_path}")

    import nibabel as nib
    import numpy as np

    image = nib.load(str(image_path))
    if len(image.shape) != 3:
        raise ValueError(f"输入必须是三维图像，当前尺寸为 {image.shape}")
    voxel_sizes = nib.affines.voxel_sizes(image.affine)
    if not np.allclose(voxel_sizes, (1.0, 1.0, 1.0), rtol=0, atol=1e-4):
        raise ValueError(
            f"当前体素大小为 {tuple(voxel_sizes)}，不是 1mm。"
            "本版保持原算法，只把 block 从 3 改为 6；只有 1mm 输入才对应 6mm。"
        )
    if mask_path is not None:
        mask = nib.load(str(mask_path))
        if mask.shape != image.shape or not np.allclose(
            mask.affine, image.affine, rtol=0, atol=1e-4
        ):
            raise ValueError("mask 与输入图像尺寸或 affine 不一致，请沿用与本输入网格一致的 mask。")

    expected_names = (
        "feat39_nz.npz", "feat39_meta.json", "feat39_6mm_nz.npz",
        "feat39_6mm_meta.json", "corr_6mm.npy", "validate.json",
    )
    existing = [name for name in expected_names if (output_dir / name).exists()]
    if existing:
        raise FileExistsError(
            "结果目录已有同名文件，请为此次运行选择新的目录：" + ", ".join(existing)
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parent
    scripts = root / "scripts"
    original_features = output_dir / "feat39_nz.npz"
    pooled_features = output_dir / "feat39_6mm_nz.npz"
    matrix = output_dir / "corr_6mm.npy"

    # 原 01：39 维特征计算参数不变；与之前一样不写额外 4D 特征图。
    command_01 = [
        "01_features.py", "--t1", str(image_path),
        "--out-dir", str(output_dir), "--no-4d",
    ]
    if mask_path is not None:
        command_01 += ["--mask", str(mask_path)]
    commands = [
        ("01 / 04 原分辨率特征提取", command_01),
        ("02 / 04 6mm 块平均", [
            "02_pool6mm.py", "--npz", str(original_features),
            "--out-dir", str(output_dir), "--block", "6",
            "--min-count", "1", "--reduce", "mean",
        ]),
        ("03 / 04 特征标准化及 Pearson 相似度网络", [
            "03_network.py", "--npz", str(pooled_features),
            "--out", str(matrix), "--block-rows", "2048",
        ]),
        ("04 / 04 原网络验证", [
            "04_validate.py", "--npz", str(pooled_features),
            "--matrix", str(matrix), "--out", str(output_dir / "validate.json"),
        ]),
    ]
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    print(f"[run] Python: {sys.executable}", flush=True)
    print(f"[run] input: {image_path}", flush=True)
    print(f"[run] output: {output_dir}", flush=True)
    print(f"[run] mask: {mask_path if mask_path else '未指定；沿用输入 != 0'}", flush=True)
    print("[run] block: 6 x 6 x 6；reduce: mean；min-count: 1", flush=True)
    start = time.perf_counter()
    for title, command in commands:
        print(f"\n[run] {title}", flush=True)
        subprocess.run(
            [sys.executable, "-u", str(scripts / command[0]), *command[1:]],
            check=True, cwd=str(root), env=env,
        )
    print(f"\n[run] 01-04 已完成，用时 {time.perf_counter() - start:.1f} 秒。", flush=True)
    for name in expected_names:
        path = output_dir / name
        print(f"[run] wrote {path}  {path.stat().st_size / 1e6:.2f} MB", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except subprocess.CalledProcessError as exc:
        print(f"[run] 某一步失败，流程已停止，返回码：{exc.returncode}", file=sys.stderr)
        raise SystemExit(exc.returncode)
    except (OSError, ValueError, ImportError) as exc:
        print(f"[run] ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
