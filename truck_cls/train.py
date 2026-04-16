"""CNN（ResNet-18 ± CBAM）训练脚本。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision.datasets import ImageFolder
from tqdm import tqdm

from truck_cls.config import CHECKPOINTS_DIR, IMG_SIZE, IMAGE_DATASET_ROOT
from truck_cls.dataset import build_transforms
from truck_cls.inference import _torch_load_checkpoint
from truck_cls.model import ResNet18TruckClassifier


def make_sampler_weights(labels: list[int], num_classes: int) -> torch.Tensor:
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    w_per_class = 1.0 / counts
    return torch.tensor([w_per_class[y] for y in labels], dtype=torch.double)


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    num_classes: int,
):
    model.eval()
    ys, preds = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            logits = model(x)
            pred = logits.argmax(dim=1).cpu().numpy()
            ys.extend(y.numpy().tolist())
            preds.extend(pred.tolist())
    acc = accuracy_score(ys, preds)
    macro_f1 = f1_score(ys, preds, average="macro", zero_division=0)
    p, r, f1, sup = precision_recall_fscore_support(
        ys, preds, labels=list(range(num_classes)), zero_division=0
    )
    return acc, macro_f1, p, r, f1, sup, ys, preds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-root",
        type=Path,
        default=IMAGE_DATASET_ROOT,
        help=f"ImageFolder 根目录，含 train/ 与 val/ 子文件夹（默认: {IMAGE_DATASET_ROOT}）",
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--use-cbam", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--patience", type=int, default=8, help="早停：验证宏 F1 不提升的 epoch 数")
    parser.add_argument("--out-dir", type=Path, default=CHECKPOINTS_DIR)
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="从已有 checkpoints（如 best.pt）加载权重继续训练",
    )
    parser.add_argument(
        "--resume-lr",
        type=float,
        default=None,
        help="续训学习率；不设时若 --resume 则默认 3e-5，否则用 --lr",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_dir = args.data_root / "train"
    val_dir = args.data_root / "val"
    if not train_dir.is_dir() or not val_dir.is_dir():
        raise SystemExit(
            f"未找到 {train_dir} 或 {val_dir}。请先运行：\n"
            "  python -m truck_cls.materialize_image_dataset\n"
            "（从 MIO-TCD_trucks/train 与 gt CSV 生成分类文件夹数据集）"
        )

    train_ds = ImageFolder(train_dir, transform=build_transforms(IMG_SIZE, train=True))
    val_ds = ImageFolder(val_dir, transform=build_transforms(IMG_SIZE, train=False))

    if len(train_ds) == 0:
        raise SystemExit("训练集为空，请检查 data-root/train 下是否有类别子文件夹及图像。")

    class_names = list(train_ds.classes)
    class_to_idx = train_ds.class_to_idx
    num_classes = len(class_names)

    labels = [y for _, y in train_ds.samples]
    sample_w = make_sampler_weights(labels, num_classes)
    sampler = WeightedRandomSampler(sample_w, num_samples=len(sample_w), replacement=True)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    use_cbam = args.use_cbam
    resume_ckpt = None
    if args.resume is not None:
        if not args.resume.is_file():
            raise SystemExit(f"找不到续训权重: {args.resume}")
        resume_ckpt = _torch_load_checkpoint(args.resume, device)
        ckpt_names = list(resume_ckpt["class_names"])
        if ckpt_names != class_names:
            raise SystemExit(
                f"续训权重类别与当前数据不一致:\n  权重: {ckpt_names}\n  数据: {class_names}"
            )
        use_cbam = bool(resume_ckpt.get("use_cbam", False))
        if args.use_cbam != use_cbam:
            print(f"续训: 按权重文件 use_cbam={use_cbam} 构建模型（与当前命令行一致化）")

    pretrained_backbone = not args.no_pretrained and args.resume is None
    model = ResNet18TruckClassifier(
        num_classes=num_classes,
        use_cbam=use_cbam,
        pretrained=pretrained_backbone,
    ).to(device)
    if resume_ckpt is not None:
        model.load_state_dict(resume_ckpt["model"], strict=True)
        print(f"已加载续训权重: {args.resume.resolve()}")

    lr = (
        args.resume_lr
        if args.resume_lr is not None
        else (3e-5 if args.resume is not None else args.lr)
    )
    if args.resume is not None:
        print(f"续训学习率: {lr}")

    counts = np.bincount(labels, minlength=num_classes).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    class_weights = (len(labels) / (num_classes * counts)).astype(np.float32)
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(class_weights, device=device)
    )
    optim = torch.optim.AdamW(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=args.epochs)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    best_f1 = (
        float(resume_ckpt.get("val_macro_f1", -1.0))
        if resume_ckpt is not None
        else -1.0
    )
    stale = 0
    best_path = args.out_dir / "best.pt"

    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for x, y in tqdm(train_loader, desc=f"epoch {epoch}/{args.epochs}"):
            x, y = x.to(device), y.to(device)
            optim.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optim.step()
            losses.append(loss.item())
        sched.step()

        acc, macro_f1, p, r, f1, sup, _, _ = evaluate(
            model, val_loader, device, num_classes
        )
        print(
            f"epoch {epoch} loss={np.mean(losses):.4f} val_acc={acc:.4f} val_macro_f1={macro_f1:.4f}"
        )
        for i, name in enumerate(class_names):
            print(f"  {name}: P={p[i]:.3f} R={r[i]:.3f} F1={f1[i]:.3f} n={sup[i]}")

        if macro_f1 > best_f1:
            best_f1 = macro_f1
            stale = 0
            payload = {
                "model": model.state_dict(),
                "class_names": class_names,
                "class_to_idx": dict(class_to_idx),
                "use_cbam": use_cbam,
                "img_size": IMG_SIZE,
                "val_macro_f1": macro_f1,
                "val_acc": acc,
            }
            torch.save(payload, best_path)
            with open(args.out_dir / "metrics_val.json", "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "accuracy": acc,
                        "macro_f1": macro_f1,
                        "per_class": {
                            class_names[i]: {
                                "precision": float(p[i]),
                                "recall": float(r[i]),
                                "f1": float(f1[i]),
                                "support": int(sup[i]),
                            }
                            for i in range(num_classes)
                        },
                    },
                    f,
                    ensure_ascii=False,
                    indent=2,
                )
        else:
            stale += 1
            if stale >= args.patience:
                print(f"早停于 epoch {epoch}，最佳 val_macro_f1={best_f1:.4f}")
                break

    print(f"最佳模型: {best_path}")


if __name__ == "__main__":
    main()
