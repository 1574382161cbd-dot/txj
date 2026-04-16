"""从扁平 train 图 + gt_train_trucks_only.csv 生成分类文件夹数据集（不再用划分 CSV 训练）。

输出目录结构（默认 data/image_dataset/）：
  train/<类别名>/*.jpg
  val/<类别名>/*.jpg
  test/<类别名>/*.jpg

之后训练：python -m truck_cls.train --data-root data/image_dataset
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

from tqdm import tqdm

from truck_cls.config import (
    DEFAULT_IMAGE_ROOT,
    GT_CSV,
    IMAGE_DATASET_ROOT,
    SPLIT_SEED,
    TEST_RATIO,
    TRAIN_RATIO,
    VAL_RATIO,
)
from truck_cls.dataset import build_image_id_index
from truck_cls.split_logic import load_gt_dataframe, stratified_train_val_test


def _place_file(
    src: Path,
    dest: Path,
    hardlink: bool,
    force: bool,
) -> str:
    """返回 'ok' | 'skip' | 'fail'。"""
    if dest.exists() and not force:
        return "skip"
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        if dest.exists() and force:
            dest.unlink()
        if hardlink:
            try:
                os.link(src, dest)
            except OSError:
                shutil.copy2(src, dest)
        else:
            shutil.copy2(src, dest)
        return "ok"
    except OSError:
        return "fail"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source-root",
        type=Path,
        default=DEFAULT_IMAGE_ROOT,
        help="原始扁平图像目录（8 位 id 文件名）",
    )
    parser.add_argument("--csv", type=Path, default=GT_CSV)
    parser.add_argument("--out-dir", type=Path, default=IMAGE_DATASET_ROOT)
    parser.add_argument("--seed", type=int, default=SPLIT_SEED)
    parser.add_argument(
        "--hardlink",
        action="store_true",
        help="优先硬链接（同盘省空间）；失败则回退为复制",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="覆盖已存在的目标文件",
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    df = load_gt_dataframe(args.csv)
    train_df, val_df, test_df = stratified_train_val_test(df, seed=args.seed)

    print("正在索引源图像（递归扫描）…")
    id_index = build_image_id_index(args.source_root)
    print(f"已索引 {len(id_index)} 个图像文件。")

    stats = {
        "source_root": str(args.source_root.resolve()),
        "gt_csv": str(args.csv.resolve()),
        "out_dir": str(args.out_dir.resolve()),
        "seed": args.seed,
        "ratios": {"train": TRAIN_RATIO, "val": VAL_RATIO, "test": TEST_RATIO},
        "hardlink": args.hardlink,
        "splits": {"train": {}, "val": {}, "test": {}},
        "missing_source": 0,
        "failed": 0,
        "skipped": 0,
        "copied": 0,
    }

    splits = [("train", train_df), ("val", val_df), ("test", test_df)]

    for split_name, sub_df in splits:
        for _, row in tqdm(sub_df.iterrows(), total=len(sub_df), desc=split_name):
            iid = row["image_id"]
            label = row["label"]
            src = id_index.get(iid)
            if src is None:
                stats["missing_source"] += 1
                continue
            dest = args.out_dir / split_name / label / f"{iid}{src.suffix.lower()}"
            r = _place_file(src, dest, args.hardlink, args.force)
            if r == "ok":
                stats["copied"] += 1
                stats["splits"][split_name][label] = stats["splits"][split_name].get(label, 0) + 1
            elif r == "skip":
                stats["skipped"] += 1
                stats["splits"][split_name][label] = stats["splits"][split_name].get(label, 0) + 1
            else:
                stats["failed"] += 1

    manifest_path = args.out_dir / "dataset_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print(
        f"完成: 写入 {stats['copied']} 个文件, "
        f"跳过 {stats['skipped']}, 源缺失 {stats['missing_source']}, 失败 {stats['failed']}"
    )
    print(f"输出: {args.out_dir}")
    print(f"清单: {manifest_path}")


if __name__ == "__main__":
    main()
