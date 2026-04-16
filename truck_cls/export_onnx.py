"""将 checkpoints/best.pt 导出为 ONNX + 元数据（需本机可正常 import torch 时运行一次）。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from truck_cls.config import CHECKPOINTS_DIR, IMG_SIZE
from truck_cls.inference import _torch_load_checkpoint
from truck_cls.model import ResNet18TruckClassifier


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINTS_DIR / "best.pt")
    parser.add_argument("--opset", type=int, default=18)
    args = parser.parse_args()

    device = torch.device("cpu")
    ckpt = _torch_load_checkpoint(args.checkpoint, device)
    names = tuple(ckpt["class_names"])
    use_cbam = ckpt.get("use_cbam", False)
    img_size = int(ckpt.get("img_size", IMG_SIZE))

    model = ResNet18TruckClassifier(
        num_classes=len(names), use_cbam=use_cbam, pretrained=False
    )
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()

    dummy = torch.randn(1, 3, img_size, img_size)
    out_onnx = args.checkpoint.parent / f"{args.checkpoint.stem}.onnx"
    meta_path = args.checkpoint.parent / f"{args.checkpoint.stem}.onnx.meta.json"

    torch.onnx.export(
        model,
        dummy,
        str(out_onnx),
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=args.opset,
    )

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(
            {"class_names": list(names), "img_size": img_size, "use_cbam": use_cbam},
            f,
            ensure_ascii=False,
            indent=2,
        )

    print(f"ONNX: {out_onnx}")
    print(f"元数据: {meta_path}")


if __name__ == "__main__":
    main()
