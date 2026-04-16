from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


def build_transforms(img_size: int, train: bool) -> transforms.Compose:
    if train:
        return transforms.Compose(
            [
                transforms.Resize((img_size, img_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(0.2, 0.2, 0.2, 0.1),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
            ),
        ]
    )


_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def resolve_image_path(image_root: Path, image_id: str) -> Path | None:
    stem = str(image_id).strip()
    for ext in (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"):
        p = image_root / f"{stem}{ext}"
        if p.is_file():
            return p
    return None


def build_image_id_index(image_root: Path) -> dict[str, Path]:
    """递归扫描 image_root，以文件名（不含扩展名）为 id，适配子文件夹存放的 MIO-TCD。"""
    root = Path(image_root)
    index: dict[str, Path] = {}
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        if p.suffix.lower() not in _IMAGE_EXTS:
            continue
        index[p.stem.strip()] = p
    return index


class TruckCsvDataset(Dataset):
    """根据 CSV（image_id, label）与图像根目录加载样本。"""

    def __init__(
        self,
        csv_path: Path,
        image_root: Path,
        class_to_idx: dict[str, int],
        img_size: int,
        train: bool,
    ):
        self.image_root = Path(image_root)
        self.class_to_idx = class_to_idx
        self.transform = build_transforms(img_size, train=train)
        df = pd.read_csv(
            csv_path,
            names=["image_id", "label"],
            dtype=str,
            keep_default_na=False,
        )
        df["image_id"] = df["image_id"].astype(str).str.strip()
        df["label"] = df["label"].astype(str).str.strip()
        rows = []
        missing = 0
        for _, r in df.iterrows():
            path = resolve_image_path(self.image_root, r["image_id"])
            if path is None:
                missing += 1
                continue
            if r["label"] not in class_to_idx:
                continue
            rows.append((path, class_to_idx[r["label"]]))
        self.samples = rows
        self.missing_count = missing

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int):
        path, y = self.samples[i]
        img = Image.open(path).convert("RGB")
        return self.transform(img), torch.tensor(y, dtype=torch.long)


def class_to_idx_from_names(names: tuple[str, ...]) -> dict[str, int]:
    return {n: i for i, n in enumerate(names)}
