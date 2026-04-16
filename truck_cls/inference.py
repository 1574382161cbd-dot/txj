from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from truck_cls.model import ResNet18TruckClassifier


def build_eval_transform(img_size: int) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
            ),
        ]
    )


def _torch_load_checkpoint(path: Path, map_location):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def load_classifier(checkpoint_path: Path, device: torch.device | None = None):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = _torch_load_checkpoint(checkpoint_path, device)
    names = tuple(ckpt["class_names"])
    use_cbam = ckpt.get("use_cbam", False)
    img_size = int(ckpt.get("img_size", 224))
    model = ResNet18TruckClassifier(
        num_classes=len(names), use_cbam=use_cbam, pretrained=False
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    transform = build_eval_transform(img_size)
    return model, transform, names, device


def _softmax_predict(
    model, transform, names, device, image_path: Path
) -> tuple[str, float, list[tuple[str, float]]]:
    img = Image.open(image_path).convert("RGB")
    x = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(x)
        prob = F.softmax(logits, dim=1)[0].cpu()
    conf, idx = prob.max(dim=0)
    pairs = [(names[i], float(prob[i])) for i in range(len(names))]
    pairs.sort(key=lambda t: t[1], reverse=True)
    return names[int(idx)], float(conf), pairs


def predict_image(
    image_path: Path,
    checkpoint_path: Path,
    device: torch.device | None = None,
) -> tuple[str, float, list[tuple[str, float]]]:
    """返回 (top1 类别, top1 概率, 各类别概率列表)。"""
    model, transform, names, dev = load_classifier(checkpoint_path, device)
    return _softmax_predict(model, transform, names, dev, image_path)


def predict_image_preloaded(
    bundle: tuple,
    image_path: Path,
) -> tuple[str, float, list[tuple[str, float]]]:
    """bundle 为 load_classifier 的返回值 (model, transform, names, device)。"""
    model, transform, names, device = bundle
    return _softmax_predict(model, transform, names, device, image_path)
