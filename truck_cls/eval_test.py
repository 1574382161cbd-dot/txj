"""在 test.csv 上评估已保存的 best.pt。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from truck_cls.config import CHECKPOINTS_DIR, IMAGE_DATASET_ROOT, IMG_SIZE
from truck_cls.dataset import build_transforms
from truck_cls.inference import _torch_load_checkpoint
from truck_cls.model import ResNet18TruckClassifier
from truck_cls.train import evaluate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=CHECKPOINTS_DIR / "best.pt",
        help="默认 checkpoints/best.pt",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=IMAGE_DATASET_ROOT,
        help=f"含 test/ 子目录的 ImageFolder 根（默认: {IMAGE_DATASET_ROOT}）",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = _torch_load_checkpoint(args.checkpoint, device)
    names = tuple(ckpt["class_names"])
    use_cbam = ckpt.get("use_cbam", False)
    img_size = int(ckpt.get("img_size", IMG_SIZE))
    n_cls = len(names)

    test_dir = args.data_root / "test"
    if not test_dir.is_dir():
        raise SystemExit(f"未找到测试集目录: {test_dir}，请先运行 materialize_image_dataset。")
    test_ds = ImageFolder(
        test_dir, transform=build_transforms(img_size, train=False)
    )
    if len(test_ds) == 0:
        raise SystemExit("测试集为空。")
    if list(test_ds.classes) != list(names):
        raise SystemExit(
            f"test/ 下类别与模型不一致。\n  磁盘: {test_ds.classes}\n  模型: {list(names)}"
        )

    loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    model = ResNet18TruckClassifier(
        num_classes=n_cls, use_cbam=use_cbam, pretrained=False
    ).to(device)
    model.load_state_dict(ckpt["model"])
    acc, macro_f1, p, r, f1, sup, _, _ = evaluate(model, loader, device, n_cls)
    out = {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "per_class": {
            names[i]: {
                "precision": float(p[i]),
                "recall": float(r[i]),
                "f1": float(f1[i]),
                "support": int(sup[i]),
            }
            for i in range(n_cls)
        },
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
