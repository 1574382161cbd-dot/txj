"""将 gt_train_trucks_only.csv 分层划分为训练集 / 验证集 / 测试集（默认 70% / 15% / 15%）。

输出（默认在 data/splits/）：
  - train.csv, val.csv, test.csv — 每行 image_id,label（无表头）
  - split_manifest.json — 比例、随机种子、各集规模与各类别样本数（便于论文与复现）
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from truck_cls.config import (
    GT_CSV,
    SPLITS_DIR,
    SPLIT_SEED,
    TEST_RATIO,
    TRAIN_RATIO,
    VAL_RATIO,
)
from truck_cls.split_logic import load_gt_dataframe, stratified_train_val_test


def _class_counts(df: pd.DataFrame) -> dict[str, int]:
    return df["label"].value_counts().sort_index().to_dict()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=GT_CSV)
    parser.add_argument("--out-dir", type=Path, default=SPLITS_DIR)
    parser.add_argument("--seed", type=int, default=SPLIT_SEED)
    args = parser.parse_args()

    df = load_gt_dataframe(args.csv)
    train_df, val_df, test_df = stratified_train_val_test(df, seed=args.seed)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(args.out_dir / "train.csv", index=False, header=False)
    val_df.to_csv(args.out_dir / "val.csv", index=False, header=False)
    test_df.to_csv(args.out_dir / "test.csv", index=False, header=False)

    n = len(df)
    manifest = {
        "source_csv": str(args.csv.resolve()),
        "out_dir": str(args.out_dir.resolve()),
        "split_seed": args.seed,
        "ratios": {
            "train": TRAIN_RATIO,
            "val": VAL_RATIO,
            "test": TEST_RATIO,
        },
        "counts": {
            "all": n,
            "train": len(train_df),
            "val": len(val_df),
            "test": len(test_df),
        },
        "stratify_column": "label",
        "per_class": {
            "train": _class_counts(train_df),
            "val": _class_counts(val_df),
            "test": _class_counts(test_df),
            "all": _class_counts(df),
        },
    }
    manifest_path = args.out_dir / "split_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(f"训练集: {len(train_df)}  验证集: {len(val_df)}  测试集: {len(test_df)}  合计: {n}")
    print("各类别（训练 / 验证 / 测试）：")
    for c in sorted(df["label"].unique()):
        print(
            f"  {c}: {manifest['per_class']['train'].get(c, 0)} / "
            f"{manifest['per_class']['val'].get(c, 0)} / "
            f"{manifest['per_class']['test'].get(c, 0)}"
        )
    print(f"已写入: {args.out_dir}")
    print(f"清单: {manifest_path}")


if __name__ == "__main__":
    main()
