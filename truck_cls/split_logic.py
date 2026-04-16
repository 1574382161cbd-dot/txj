"""读取 GT CSV 并做分层 train/val/test 划分（与 split_data、materialize 共用）。"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from truck_cls.config import (
    GT_CSV,
    SPLIT_SEED,
    TEST_RATIO,
    TRAIN_RATIO,
    VAL_RATIO,
)


def load_gt_dataframe(csv_path: Path | None = None) -> pd.DataFrame:
    path = csv_path or GT_CSV
    df = pd.read_csv(
        path,
        names=["image_id", "label"],
        dtype=str,
        keep_default_na=False,
    )
    df["image_id"] = df["image_id"].astype(str).str.strip()
    df["label"] = df["label"].astype(str).str.strip()
    return df


def stratified_train_val_test(
    df: pd.DataFrame, seed: int = SPLIT_SEED
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    assert abs(TRAIN_RATIO + VAL_RATIO + TEST_RATIO - 1.0) < 1e-6, "比例之和须为 1"
    test_size = VAL_RATIO + TEST_RATIO
    train_df, temp_df = train_test_split(
        df,
        test_size=test_size,
        stratify=df["label"],
        random_state=seed,
    )
    val_fraction_of_temp = VAL_RATIO / test_size
    val_df, test_df = train_test_split(
        temp_df,
        test_size=(1 - val_fraction_of_temp),
        stratify=temp_df["label"],
        random_state=seed,
    )
    return train_df, val_df, test_df
