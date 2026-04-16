"""无需 PyTorch 的 ONNX 推理（供界面在 c10.dll 异常时使用）。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

def _preprocess(path: Path, img_size: int) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    img = img.resize((img_size, img_size), Image.BILINEAR)
    x = np.asarray(img, dtype=np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)
    x = (x - mean) / std
    x = np.transpose(x, (2, 0, 1))
    return np.expand_dims(x, axis=0)


def _softmax(logits: np.ndarray) -> np.ndarray:
    x = logits - np.max(logits, axis=-1, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=-1, keepdims=True)


class OnnxPredictor:
    def __init__(self, onnx_path: Path, meta_path: Path):
        try:
            import onnxruntime as ort
        except ImportError as e:
            raise ImportError("请安装: pip install onnxruntime") from e
        meta_path = Path(meta_path)
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        self.names = tuple(meta["class_names"])
        self.img_size = int(meta["img_size"])
        self.session = ort.InferenceSession(
            str(onnx_path),
            providers=["CPUExecutionProvider"],
        )

    def predict(self, image_path: Path) -> tuple[str, float, list[tuple[str, float]]]:
        x = _preprocess(image_path, self.img_size)
        inp = self.session.get_inputs()[0].name
        logits = self.session.run(None, {inp: x})[0]
        prob = _softmax(logits)[0]
        idx = int(np.argmax(prob))
        conf = float(prob[idx])
        pairs = [(self.names[i], float(prob[i])) for i in range(len(self.names))]
        pairs.sort(key=lambda t: t[1], reverse=True)
        return self.names[idx], conf, pairs


def _paths_from_pt(checkpoint_pt: Path) -> tuple[Path, Path]:
    p = Path(checkpoint_pt)
    return p.parent / f"{p.stem}.onnx", p.parent / f"{p.stem}.onnx.meta.json"


def try_load_onnx_files(
    onnx_path: Path, meta_path: Path
) -> tuple[OnnxPredictor | None, str | None]:
    """成功返回 (predictor, None)，失败返回 (None, 错误说明)。"""
    if not onnx_path.is_file():
        return None, f"缺少文件: {onnx_path}"
    if not meta_path.is_file():
        return None, f"缺少文件: {meta_path}"
    try:
        return OnnxPredictor(onnx_path, meta_path), None
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"


def try_load_onnx(checkpoint_pt: Path) -> tuple[OnnxPredictor | None, str | None]:
    onnx_p, meta_p = _paths_from_pt(checkpoint_pt)
    return try_load_onnx_files(onnx_p, meta_p)


def discover_onnx_in_dir(directory: Path) -> tuple[Path, Path] | None:
    """在无 best.pt 时，在目录中查找 *.onnx 与配对的 *.onnx.meta.json。"""
    directory = Path(directory)
    if not directory.is_dir():
        return None
    for stem in ("best", "model"):
        onnx_p = directory / f"{stem}.onnx"
        meta_p = directory / f"{stem}.onnx.meta.json"
        if onnx_p.is_file() and meta_p.is_file():
            return onnx_p, meta_p
    for onnx_p in sorted(directory.glob("*.onnx")):
        meta_p = directory / f"{onnx_p.stem}.onnx.meta.json"
        if meta_p.is_file():
            return onnx_p, meta_p
    return None
