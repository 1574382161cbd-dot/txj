"""货车车型识别系统：PyQt5 图形界面 + SQLite 记录。

仅使用 ONNX 模型进行推理，避免 PyTorch 的 DLL 问题。
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

# 确保onnxruntime被正确导入
try:
    import onnxruntime as ort
except ImportError as e:
    print(f"错误：无法导入onnxruntime，请安装: pip install onnxruntime")
    sys.exit(1)

# 确保numpy和PIL被正确导入
try:
    import numpy as np
    from PIL import Image
except ImportError as e:
    print(f"错误：无法导入必要的库，请安装: pip install numpy Pillow")
    sys.exit(1)


def _ensure_qt_plugins() -> None:
    """Windows 下避免 “no Qt platform plugin could be initialized”。"""
    spec = importlib.util.find_spec("PyQt5")
    if not spec or not spec.origin:
        return
    base = Path(spec.origin).resolve().parent
    for plugins in (base / "Qt5" / "plugins", base / "Qt" / "plugins"):
        if not plugins.is_dir():
            continue
        os.environ.setdefault("QT_PLUGIN_PATH", str(plugins))
        plat = plugins / "platforms"
        if plat.is_dir():
            os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = str(plat)
        if sys.platform == "win32":
            for bin_dir in (base / "Qt5" / "bin", base / "Qt" / "bin"):
                if bin_dir.is_dir():
                    try:
                        os.add_dll_directory(str(bin_dir))
                    except (AttributeError, OSError):
                        pass
                    break
        break


_ensure_qt_plugins()

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QPixmap
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from truck_cls.config import CHECKPOINTS_DIR, DB_PATH

# 英文类名 -> 界面展示用中文
LABEL_ZH = {
    "articulated_truck": "铰接式货车",
    "pickup_truck": "皮卡",
    "single_unit_truck": "单体式货车",
}


def label_display(name: str) -> str:
    return f"{LABEL_ZH.get(name, name)} ({name})"


def init_db(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS recognition (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            image_path TEXT NOT NULL,
            pred_label TEXT NOT NULL,
            confidence REAL NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )
    conn.commit()
    conn.close()


def insert_record(path: Path, label: str, conf: float) -> None:
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "INSERT INTO recognition (image_path, pred_label, confidence, created_at) VALUES (?,?,?,?)",
        (str(path.resolve()), label, conf, datetime.now().isoformat(timespec="seconds")),
    )
    conn.commit()
    conn.close()


def fetch_records(limit: int = 2000) -> list[tuple[int, str, str, float, str]]:
    conn = sqlite3.connect(DB_PATH)
    cur = conn.execute(
        """
        SELECT id, image_path, pred_label, confidence, created_at
        FROM recognition
        ORDER BY id DESC
        LIMIT ?
        """,
        (limit,),
    )
    rows = list(cur.fetchall())
    conn.close()
    return rows


def delete_record_ids(ids: list[int]) -> int:
    if not ids:
        return 0
    conn = sqlite3.connect(DB_PATH)
    q = f"DELETE FROM recognition WHERE id IN ({','.join('?' * len(ids))})"
    cur = conn.execute(q, ids)
    n = cur.rowcount
    conn.commit()
    conn.close()
    return n


def clear_all_records() -> None:
    conn = sqlite3.connect(DB_PATH)
    conn.execute("DELETE FROM recognition")
    conn.commit()
    conn.close()


def stats_by_label() -> tuple[int, dict[str, int]]:
    conn = sqlite3.connect(DB_PATH)
    cur = conn.execute(
        "SELECT pred_label, COUNT(*) FROM recognition GROUP BY pred_label"
    )
    counts: dict[str, int] = {row[0]: row[1] for row in cur.fetchall()}
    cur = conn.execute("SELECT COUNT(*) FROM recognition")
    total = int(cur.fetchone()[0])
    conn.close()
    return total, counts


def export_records_csv(out_path: Path) -> int:
    rows = fetch_records(limit=100000)
    with open(out_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["id", "created_at", "pred_label", "confidence", "image_path"])
        for rid, ipath, plab, conf, cat in rows:
            w.writerow([rid, cat, plab, conf, ipath])
    return len(rows)


class OnnxPredictor:
    def __init__(self, onnx_path: Path, meta_path: Path):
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
        img = Image.open(image_path).convert("RGB")
        img = img.resize((self.img_size, self.img_size), Image.BILINEAR)
        x = np.asarray(img, dtype=np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)
        x = (x - mean) / std
        x = np.transpose(x, (2, 0, 1))
        x = np.expand_dims(x, axis=0)
        inp = self.session.get_inputs()[0].name
        logits = self.session.run(None, {inp: x})[0]
        # 确保logits是二维数组 (batch_size, num_classes)
        if len(logits.shape) == 1:
            logits = logits.reshape(1, -1)
        # 计算softmax
        x = logits - np.max(logits, axis=1, keepdims=True)
        e = np.exp(x)
        prob = e / np.sum(e, axis=1, keepdims=True)
        # 取第一个样本的概率
        prob = prob[0]
        idx = int(np.argmax(prob))
        conf = float(prob[idx])
        pairs = [(self.names[i], float(prob[i])) for i in range(len(self.names))]
        pairs.sort(key=lambda t: t[1], reverse=True)
        return self.names[idx], conf, pairs


def discover_onnx_in_dir(directory: Path) -> tuple[Path, Path] | None:
    """在目录中查找 *.onnx 与配对的 *.onnx.meta.json。"""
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


class MainWindow(QMainWindow):
    def __init__(self, checkpoint: Path):
        super().__init__()
        self.checkpoint = checkpoint
        self.current_image: Path | None = None
        self.setWindowTitle("货车车型识别系统")
        self.resize(960, 700)

        central = QWidget()
        self.setCentralWidget(central)
        outer = QVBoxLayout(central)

        self.tabs = QTabWidget()
        outer.addWidget(self.tabs)

        # —— 单张识别 ——
        tab_single = QWidget()
        single_layout = QVBoxLayout(tab_single)

        row = QHBoxLayout()
        self.btn_open = QPushButton("选择图像")
        self.btn_open.clicked.connect(self.on_open)
        self.btn_run = QPushButton("识别")
        self.btn_run.clicked.connect(self.on_predict)
        row.addWidget(self.btn_open)
        row.addWidget(self.btn_run)
        single_layout.addLayout(row)

        self.status_label = QLabel()
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet("padding:6px; background:#2a2a2a; color:#ccc;")
        single_layout.addWidget(self.status_label)

        self.path_edit = QLineEdit()
        self.path_edit.setReadOnly(True)
        self.path_edit.setPlaceholderText("未选择文件")
        single_layout.addWidget(self.path_edit)

        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setMinimumHeight(360)
        self.image_label.setStyleSheet("background:#222; color:#888;")
        self.image_label.setText("预览区域")
        single_layout.addWidget(self.image_label)

        self.result_text = QTextEdit()
        self.result_text.setReadOnly(True)
        self.result_text.setMaximumHeight(140)
        single_layout.addWidget(self.result_text)

        self.tabs.addTab(tab_single, "单张识别")

        # —— 历史记录 ——
        tab_hist = QWidget()
        hist_layout = QVBoxLayout(tab_hist)
        self.stats_label = QLabel("统计：加载中…")
        self.stats_label.setWordWrap(True)
        self.stats_label.setStyleSheet("padding:6px; background:#2a2a2a; color:#aaa;")
        hist_layout.addWidget(self.stats_label)

        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["ID", "时间", "预测类别", "置信度", "图像路径"])
        self.table.horizontalHeader().setSectionResizeMode(4, QHeaderView.Stretch)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        hist_layout.addWidget(self.table)

        hrow = QHBoxLayout()
        self.btn_refresh = QPushButton("刷新")
        self.btn_refresh.clicked.connect(self.refresh_history)
        self.btn_del = QPushButton("删除选中")
        self.btn_del.clicked.connect(self.on_delete_selected)
        self.btn_export = QPushButton("导出 CSV…")
        self.btn_export.clicked.connect(self.on_export_csv)
        self.btn_clear = QPushButton("清空全部记录")
        self.btn_clear.clicked.connect(self.on_clear_all)
        hrow.addWidget(self.btn_refresh)
        hrow.addWidget(self.btn_del)
        hrow.addWidget(self.btn_export)
        hrow.addWidget(self.btn_clear)
        hist_layout.addLayout(hrow)

        self.tabs.addTab(tab_hist, "历史记录")

        # —— 批量识别 ——
        tab_batch = QWidget()
        batch_layout = QVBoxLayout(tab_batch)
        brow = QHBoxLayout()
        self.batch_path_edit = QLineEdit()
        self.batch_path_edit.setPlaceholderText("选择包含图像的文件夹（不递归子目录）")
        self.btn_batch_browse = QPushButton("浏览…")
        self.btn_batch_browse.clicked.connect(self.on_batch_browse)
        self.btn_batch_run = QPushButton("开始批量识别")
        self.btn_batch_run.clicked.connect(self.on_batch_run)
        brow.addWidget(self.batch_path_edit)
        brow.addWidget(self.btn_batch_browse)
        brow.addWidget(self.btn_batch_run)
        batch_layout.addLayout(brow)
        self.batch_log = QTextEdit()
        self.batch_log.setReadOnly(True)
        self.batch_log.setPlaceholderText("批量结果将显示在此，并写入历史记录。")
        batch_layout.addWidget(self.batch_log)

        self.tabs.addTab(tab_batch, "批量识别")

        self.onnx_predictor = None
        onnx_err: str | None = None

        def _set_status_ready(backend: str) -> None:
            self.status_label.setText(f"模型已就绪（{backend}）")
            self.status_label.setStyleSheet(
                "padding:6px; background:#1e3d2a; color:#b8f0c8;"
            )

        def _set_status_fail(msg: str) -> None:
            self.status_label.setText(msg)
            self.status_label.setStyleSheet(
                "padding:6px; background:#3d1e1e; color:#f0b8b8;"
            )

        # 尝试加载ONNX模型
        print("尝试加载ONNX模型")
        onnx_files = discover_onnx_in_dir(CHECKPOINTS_DIR)
        if onnx_files:
            try:
                self.onnx_predictor = OnnxPredictor(onnx_files[0], onnx_files[1])
                print(f"成功加载ONNX模型: {onnx_files[0]}")
                _set_status_ready("ONNX")
            except Exception as e:
                onnx_err = str(e)
                print(f"ONNX模型加载失败: {e}")
                _set_status_fail(f"ONNX模型加载失败: {onnx_err}")
        else:
            _set_status_fail("未找到ONNX模型文件，请确保checkpoints目录中有best.onnx和best.onnx.meta.json文件")

        self.refresh_history()

    def _model_ready(self) -> bool:
        return self.onnx_predictor is not None

    def _predict_path(self, image_path: Path) -> tuple[str, float, list[tuple[str, float]]]:
        return self.onnx_predictor.predict(image_path)

    def refresh_history(self) -> None:
        total, counts = stats_by_label()
        parts = [f"共 {total} 条记录。"]
        for k in sorted(counts.keys()):
            parts.append(f"{label_display(k)}：{counts[k]}")
        self.stats_label.setText(" ".join(parts) if parts else "暂无记录。")

        rows = fetch_records()
        self.table.setRowCount(len(rows))
        for r, (rid, ipath, plab, conf, cat) in enumerate(rows):
            self.table.setItem(r, 0, QTableWidgetItem(str(rid)))
            self.table.setItem(r, 1, QTableWidgetItem(cat))
            self.table.setItem(r, 2, QTableWidgetItem(label_display(plab)))
            self.table.setItem(r, 3, QTableWidgetItem(f"{conf:.4f}"))
            ip_item = QTableWidgetItem(ipath)
            ip_item.setToolTip(ipath)
            self.table.setItem(r, 4, ip_item)

    def on_delete_selected(self) -> None:
        sel = self.table.selectionModel().selectedRows()
        if not sel:
            QMessageBox.information(self, "提示", "请先选中要删除的行。")
            return
        ids = []
        for idx in sel:
            item = self.table.item(idx.row(), 0)
            if item:
                ids.append(int(item.text()))
        if not ids:
            return
        if (
            QMessageBox.question(
                self,
                "确认删除",
                f"确定删除选中的 {len(ids)} 条记录？",
                QMessageBox.Yes | QMessageBox.No,
            )
            != QMessageBox.Yes
        ):
            return
        delete_record_ids(ids)
        self.refresh_history()

    def on_export_csv(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self,
            "导出 CSV",
            "recognition_export.csv",
            "CSV (*.csv);;All (*.*)",
        )
        if not path:
            return
        try:
            n = export_records_csv(Path(path))
        except OSError as e:
            QMessageBox.critical(self, "导出失败", str(e))
            return
        QMessageBox.information(self, "完成", f"已导出 {n} 条到：\n{path}")

    def on_clear_all(self) -> None:
        total, _ = stats_by_label()
        if total == 0:
            QMessageBox.information(self, "提示", "当前没有记录。")
            return
        if (
            QMessageBox.question(
                self,
                "确认清空",
                f"将删除全部 {total} 条识别记录，且不可恢复。是否继续？",
                QMessageBox.Yes | QMessageBox.No,
            )
            != QMessageBox.Yes
        ):
            return
        clear_all_records()
        self.refresh_history()

    def on_batch_browse(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "选择文件夹")
        if d:
            self.batch_path_edit.setText(d)

    def on_batch_run(self) -> None:
        if not self._model_ready():
            QMessageBox.warning(self, "错误", "模型未加载，无法识别。")
            return
        root = Path(self.batch_path_edit.text().strip())
        if not root.is_dir():
            QMessageBox.warning(self, "提示", "请选择有效的文件夹。")
            return
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        files = sorted(
            p for p in root.iterdir() if p.is_file() and p.suffix.lower() in exts
        )
        if not files:
            QMessageBox.information(self, "提示", "该文件夹下没有支持的图像文件。")
            return
        self.batch_log.clear()
        self.batch_log.append(f"共 {len(files)} 张，开始处理…\n")
        ok = 0
        app = QApplication.instance()
        for i, p in enumerate(files, 1):
            try:
                top, conf, pairs = self._predict_path(p)
                insert_record(p, top, conf)
                ok += 1
                self.batch_log.append(
                    f"[{i}/{len(files)}] {p.name} → {label_display(top)}  {conf:.4f}"
                )
            except Exception as e:
                self.batch_log.append(f"[{i}/{len(files)}] {p.name} 失败：{e}")
            if app:
                app.processEvents()
        self.batch_log.append(f"\n完成：成功 {ok}/{len(files)}，已写入历史记录。")
        self.refresh_history()
        self.tabs.setCurrentIndex(1)

    def on_open(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择图像",
            "",
            "Images (*.png *.jpg *.jpeg *.bmp);;All (*.*)",
        )
        if not path:
            return
        self.current_image = Path(path)
        self.path_edit.setText(str(self.current_image))
        pix = QPixmap(str(self.current_image))
        if not pix.isNull():
            self.image_label.setPixmap(
                pix.scaled(
                    self.image_label.size(),
                    Qt.KeepAspectRatio,
                    Qt.SmoothTransformation,
                )
            )
        self.result_text.clear()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.current_image and self.image_label.pixmap():
            pix = QPixmap(str(self.current_image))
            if not pix.isNull():
                self.image_label.setPixmap(
                    pix.scaled(
                        self.image_label.size(),
                        Qt.KeepAspectRatio,
                        Qt.SmoothTransformation,
                    )
                )

    def on_predict(self):
        if not self.current_image or not self.current_image.is_file():
            QMessageBox.information(self, "提示", "请先选择一张图像。")
            return
        if not self._model_ready():
            QMessageBox.warning(self, "错误", "模型未加载，无法识别。")
            return
        try:
            top, conf, pairs = self._predict_path(self.current_image)
        except Exception as e:
            QMessageBox.critical(self, "推理失败", str(e))
            return
        lines = [
            f"预测类别：{label_display(top)}",
            f"置信度：{conf:.4f}",
            "",
            "各类别概率：",
        ]
        for name, p in pairs:
            lines.append(f"  {label_display(name)}: {p:.4f}")
        self.result_text.setPlainText("\n".join(lines))
        insert_record(self.current_image, top, conf)
        self.refresh_history()


def main():
    try:
        _main_inner()
    except Exception:
        import traceback

        log = Path(__file__).resolve().parent.parent / "gui_crash.log"
        try:
            log.write_text(traceback.format_exc(), encoding="utf-8")
        except OSError:
            pass
        raise


def _main_inner():
    init_db(DB_PATH)
    parser = argparse.ArgumentParser(description="货车车型识别界面")
    parser.add_argument(
        "checkpoint",
        nargs="?",
        type=Path,
        default=CHECKPOINTS_DIR / "best.pt",
        help="best.pt 路径（用于定位同目录的 ONNX）",
    )
    args, qt_argv = parser.parse_known_args()
    app = QApplication([sys.argv[0], *qt_argv])
    w = MainWindow(Path(args.checkpoint))
    w.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
