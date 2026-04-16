"""路径与类别等默认配置。图像根目录请指向 MIO-TCD 官方 train 文件夹（内含 8 位 id 图像）。"""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

GT_CSV = PROJECT_ROOT / "MIO-TCD_trucks" / "gt_train_trucks_only.csv"
SPLITS_DIR = PROJECT_ROOT / "data" / "splits"
# 由 materialize_image_dataset 生成的 ImageFolder 结构（train/val/test/类别名/图）
IMAGE_DATASET_ROOT = PROJECT_ROOT / "data" / "image_dataset"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
DB_PATH = PROJECT_ROOT / "data" / "recognition.db"

# 环境变量 MIO_TCD_TRAIN_DIR 可覆盖；默认为本项目下的 MIO-TCD_trucks/train
DEFAULT_IMAGE_ROOT = Path(
    os.environ.get(
        "MIO_TCD_TRAIN_DIR",
        str(PROJECT_ROOT / "MIO-TCD_trucks" / "train"),
    )
)

IMG_SIZE = 224
NUM_CLASSES = 3
CLASS_NAMES = ("articulated_truck", "pickup_truck", "single_unit_truck")

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
SPLIT_SEED = 42
