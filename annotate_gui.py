"""
SAM3 标注工具 — 基于原版 gui.py 改造
新增功能：
  - 缺陷类型输入框
  - 导出标注为 annotations.json（供 build_templates.py 使用）
  - 支持多张图片连续标注
  - 加载已有标注继续编辑
"""
import sys
import os
import json
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw

from PyQt5.QtCore import Qt, QRectF, QPointF, QTimer, pyqtSignal, QObject, QThread
from PyQt5.QtGui import QPainter, QPixmap, QImage, QPen, QColor
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QFileDialog, QMessageBox,
    QHBoxLayout, QVBoxLayout, QPushButton, QLabel, QLineEdit,
    QRadioButton, QButtonGroup, QListWidget, QListWidgetItem,
    QGraphicsView, QGraphicsScene, QGraphicsPixmapItem, QGraphicsRectItem,
    QSplitter, QFrame, QComboBox
)

SAM3_ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "code", "sam", "sam3")
if os.path.isdir(SAM3_ROOT):
    sys.path.insert(0, os.path.abspath(SAM3_ROOT))
else:
    SAM3_ROOT = "E:/code/sam/sam3"
    sys.path.insert(0, SAM3_ROOT)

build_sam3_image_model = None
Sam3Processor = None


# =============================
# Data structure for boxes
# =============================
@dataclass
class BoxItem:
    x1: float
    y1: float
    x2: float
    y2: float
    label: str  # "positive" or "negative"

    def to_cxcywh_norm(self, img_w: int, img_h: int) -> List[float]:
        x1, y1, x2, y2 = self.normalized_xyxy()
        cx = (x1 + x2) / 2.0 / img_w
        cy = (y1 + y2) / 2.0 / img_h
        bw = (x2 - x1) / img_w
        bh = (y2 - y1) / img_h
        return [
            max(0.0, min(1.0, cx)),
            max(0.0, min(1.0, cy)),
            max(0.0, min(1.0, bw)),
            max(0.0, min(1.0, bh)),
        ]

    def normalized_xyxy(self) -> Tuple[float, float, float, float]:
        x1, x2 = sorted([self.x1, self.x2])
        y1, y2 = sorted([self.y1, self.y2])
        return x1, y1, x2, y2


# =============================
# Utility
# =============================
def pil_to_qpix(img: Image.Image) -> QPixmap:
    img = img.convert("RGBA")
    arr = np.array(img)
    h, w, _ = arr.shape
    qimg = QImage(arr.data, w, h, QImage.Format_RGBA8888).copy()
    return QPixmap.fromImage(qimg)


def overlay_result_simple(image, state, score_thresh=0.5):
    out_img = image.copy().convert("RGBA")
    draw = ImageDraw.Draw(out_img)
    boxes = state.get("boxes", None)
    scores = state.get("scores", None)
    masks = state.get("masks", None)

    if boxes is not None and scores is not None:
        try:
            boxes_np = boxes.detach().float().cpu().numpy()
            scores_np = scores.detach().float().cpu().numpy()
            keep = scores_np > score_thresh
            for (x1, y1, x2, y2), sc in zip(boxes_np[keep], scores_np[keep]):
                draw.rectangle([x1, y1, x2, y2], outline=(0, 255, 0, 255), width=2)
                draw.text((x1 + 3, max(0, y1 - 14)), f"{float(sc):.2f}", fill=(0, 255, 0, 255))
        except Exception:
            pass

    if masks is not None:
        try:
            m = masks.detach().cpu()
            if m.ndim == 4:
                m = m[:, 0]
            if scores is not None:
                s = scores.detach().float().cpu().numpy()
                m = m[s > score_thresh]
            if m.numel() > 0:
                mask_acc = torch.zeros_like(m[0], dtype=torch.uint8)
                for i in range(m.shape[0]):
                    mask_acc |= m[i].to(torch.uint8)
                mask_np = (mask_acc.numpy() * 120).astype(np.uint8)
                overlay = Image.fromarray(
                    np.dstack([np.zeros_like(mask_np), np.full_like(mask_np, 255),
                               np.zeros_like(mask_np), mask_np]),
                    mode="RGBA"
                )
                out_img = Image.alpha_composite(out_img, overlay)
        except Exception:
            pass
    return out_img


# =============================
# Canvas
# =============================
class ImageCanvas(QGraphicsView):
    boxChanged = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        self.setMouseTracking(True)
        self.setFrameShape(QFrame.NoFrame)
        self.setDragMode(QGraphicsView.NoDrag)
        self.setInteractive(True)

        self.scene = QGraphicsScene(self)
        self.setScene(self.scene)

        self.pixmap_item: Optional[QGraphicsPixmapItem] = None
        self.image_size: Optional[Tuple[int, int]] = None

        self.current_label = "positive"
        self.box_items: List[BoxItem] = []
        self.rect_graphics: List[QGraphicsRectItem] = []

        self._drawing = False
        self._start_pos: Optional[QPointF] = None
        self._temp_rect: Optional[QGraphicsRectItem] = None

        self.pos_pen = QPen(QColor(0, 200, 0), 2)
        self.neg_pen = QPen(QColor(220, 0, 0), 2)
        self.temp_pen = QPen(QColor(255, 255, 0), 1, Qt.DashLine)

    def set_image(self, qpix: QPixmap):
        self.scene.clear()
        self.pixmap_item = QGraphicsPixmapItem(qpix)
        self.scene.addItem(self.pixmap_item)
        self.image_size = (qpix.width(), qpix.height())
        self.box_items.clear()
        self.rect_graphics.clear()
        self.scene.setSceneRect(QRectF(0, 0, qpix.width(), qpix.height()))
        self.fitInView(self.scene.sceneRect(), Qt.KeepAspectRatio)
        QTimer.singleShot(0, self.boxChanged.emit)

    def set_label_mode(self, label: str):
        self.current_label = label

    def clear_boxes(self):
        for r in self.rect_graphics:
            self.scene.removeItem(r)
        self.rect_graphics.clear()
        self.box_items.clear()
        QTimer.singleShot(0, self.boxChanged.emit)

    def delete_box_at_index(self, idx: int):
        if 0 <= idx < len(self.box_items):
            self.box_items.pop(idx)
            rect_item = self.rect_graphics.pop(idx)
            self.scene.removeItem(rect_item)
            QTimer.singleShot(0, self.boxChanged.emit)

    def redraw_boxes(self):
        for r in self.rect_graphics:
            self.scene.removeItem(r)
        self.rect_graphics.clear()
        for b in self.box_items:
            x1, y1, x2, y2 = b.normalized_xyxy()
            rect = QRectF(QPointF(x1, y1), QPointF(x2, y2))
            g_rect = QGraphicsRectItem(rect)
            g_rect.setPen(self.pos_pen if b.label == "positive" else self.neg_pen)
            g_rect.setFlag(QGraphicsRectItem.ItemIsSelectable, True)
            self.scene.addItem(g_rect)
            self.rect_graphics.append(g_rect)

    def load_boxes(self, boxes: List[BoxItem]):
        """从外部加载框"""
        self.box_items = boxes
        self.redraw_boxes()
        QTimer.singleShot(0, self.boxChanged.emit)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.pixmap_item is not None:
            self.fitInView(self.scene.sceneRect(), Qt.KeepAspectRatio)

    def mousePressEvent(self, event):
        if self.pixmap_item is None:
            super().mousePressEvent(event)
            return
        if event.button() == Qt.LeftButton:
            self._drawing = True
            self._start_pos = self.mapToScene(event.pos())
            self._temp_rect = QGraphicsRectItem()
            self._temp_rect.setPen(self.temp_pen)
            self.scene.addItem(self._temp_rect)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._drawing and self._start_pos is not None and self._temp_rect is not None:
            cur_pos = self.mapToScene(event.pos())
            rect = QRectF(self._start_pos, cur_pos).normalized()
            self._temp_rect.setRect(rect)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self.pixmap_item is None:
            super().mouseReleaseEvent(event)
            return
        if self._drawing and event.button() == Qt.LeftButton:
            self._drawing = False
            if self._start_pos is None or self._temp_rect is None:
                event.accept()
                return
            end_pos = self.mapToScene(event.pos())
            rect = QRectF(self._start_pos, end_pos).normalized()
            self.scene.removeItem(self._temp_rect)
            self._temp_rect = None
            if rect.width() < 4 or rect.height() < 4:
                self._start_pos = None
                event.accept()
                return
            label = self.current_label
            x1, y1, x2, y2 = rect.left(), rect.top(), rect.right(), rect.bottom()
            g_rect = QGraphicsRectItem(rect)
            g_rect.setPen(self.pos_pen if label == "positive" else self.neg_pen)
            g_rect.setFlag(QGraphicsRectItem.ItemIsSelectable, True)
            self.scene.addItem(g_rect)
            self.rect_graphics.append(g_rect)
            self.box_items.append(BoxItem(x1=x1, y1=y1, x2=x2, y2=y2, label=label))
            self._start_pos = None
            QTimer.singleShot(0, self.boxChanged.emit)
            event.accept()
            return
        super().mouseReleaseEvent(event)


# =============================
# Worker
# =============================
class Sam3Worker(QObject):
    finished = pyqtSignal(dict, str)
    failed = pyqtSignal(str)

    def __init__(self, checkpoint_path, bpe_path, device, image, text_prompt, boxes, model_cache):
        super().__init__()
        self.checkpoint_path = checkpoint_path
        self.bpe_path = bpe_path
        self.device = device
        self.image = image
        self.text_prompt = text_prompt
        self.boxes = boxes
        self.model_cache = model_cache

    def _lazy_import_sam3(self):
        global build_sam3_image_model, Sam3Processor
        if build_sam3_image_model is not None and Sam3Processor is not None:
            return
        from sam3.model_builder import build_sam3_image_model as _build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor as _Sam3Processor
        build_sam3_image_model = _build_sam3_image_model
        Sam3Processor = _Sam3Processor

    def run(self):
        try:
            self._lazy_import_sam3()
            if self.model_cache.get("model") is None:
                model = build_sam3_image_model(
                    checkpoint_path=str(self.checkpoint_path),
                    bpe_path=str(self.bpe_path),
                    device=self.device,
                    eval_mode=True,
                    load_from_HF=False,
                    enable_segmentation=True,
                    enable_inst_interactivity=False,
                    compile=False,
                )
                processor = Sam3Processor(model, device=self.device)
                self.model_cache["model"] = model
                self.model_cache["processor"] = processor
            else:
                processor = self.model_cache["processor"]

            state = processor.set_image(self.image)
            processor.reset_all_prompts(state)
            state = processor.set_text_prompt(prompt=self.text_prompt, state=state)

            img_w, img_h = self.image.size
            pos_cnt = neg_cnt = 0
            for b in self.boxes:
                cxcywh = b.to_cxcywh_norm(img_w, img_h)
                label_bool = b.label == "positive"
                state = processor.add_geometric_prompt(state=state, box=cxcywh, label=label_bool)
                if label_bool:
                    pos_cnt += 1
                else:
                    neg_cnt += 1

            msg = f"Done | prompt='{self.text_prompt}' | +{pos_cnt} -{neg_cnt}"
            self.finished.emit(state, msg)
        except Exception as e:
            self.failed.emit(repr(e))


# =============================
# Main Window
# =============================
class AnnotationGui(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("SAM3 标注工具 — 缺陷标注 + 导出")
        self.resize(1400, 850)

        self.checkpoint_path = os.path.join(SAM3_ROOT, "sam3.pt")
        self.bpe_path = os.path.join(SAM3_ROOT, "assets", "bpe_simple_vocab_16e6.txt.gz")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.current_image: Optional[Image.Image] = None
        self.current_image_path: Optional[str] = None
        self.current_state: Optional[dict] = None
        self.model_cache = {"model": None, "processor": None}

        # 所有标注数据: [{image, defect_type, boxes: [{x1,y1,x2,y2}]}]
        self.all_annotations: List[dict] = []

        self._build_ui()
        self._thread: Optional[QThread] = None
        self._worker: Optional[Sam3Worker] = None

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QHBoxLayout(central)

        splitter = QSplitter(Qt.Horizontal)
        root_layout.addWidget(splitter)

        # Left: canvas
        self.canvas = ImageCanvas(parent=self)
        self.canvas.boxChanged.connect(self.refresh_box_list)
        splitter.addWidget(self.canvas)

        # Right: panel
        right_panel = QWidget()
        splitter.addWidget(right_panel)
        splitter.setStretchFactor(0, 4)
        splitter.setStretchFactor(1, 1)

        rp = QVBoxLayout(right_panel)

        # Load image
        self.btn_load = QPushButton("📂 加载图片")
        self.btn_load.clicked.connect(self.on_load_image)
        rp.addWidget(self.btn_load)

        # Defect type
        rp.addWidget(QLabel("缺陷类型:"))
        self.edit_defect_type = QLineEdit()
        self.edit_defect_type.setPlaceholderText("例: scratch, crack, bubble...")
        rp.addWidget(self.edit_defect_type)

        # Text prompt (for SAM3 preview)
        rp.addWidget(QLabel("文本提示词 (预览用):"))
        self.edit_prompt = QLineEdit()
        self.edit_prompt.setPlaceholderText("例: defect, scratch...")
        rp.addWidget(self.edit_prompt)

        # Label mode
        rp.addWidget(QLabel("框标签模式:"))
        self.rb_pos = QRadioButton("正样本 (Positive)")
        self.rb_neg = QRadioButton("负样本 (Negative)")
        self.rb_pos.setChecked(True)
        self.lbl_group = QButtonGroup()
        self.lbl_group.addButton(self.rb_pos)
        self.lbl_group.addButton(self.rb_neg)
        self.rb_pos.toggled.connect(self.on_label_mode_changed)
        rp.addWidget(self.rb_pos)
        rp.addWidget(self.rb_neg)

        # Box list
        rp.addWidget(QLabel("当前图片的框:"))
        self.list_boxes = QListWidget()
        rp.addWidget(self.list_boxes)

        # Box operations
        btn_row = QHBoxLayout()
        self.btn_delete = QPushButton("删除选中")
        self.btn_delete.clicked.connect(self.on_delete_selected)
        btn_row.addWidget(self.btn_delete)
        self.btn_clear = QPushButton("清空所有框")
        self.btn_clear.clicked.connect(self.on_clear_boxes)
        btn_row.addWidget(self.btn_clear)
        rp.addLayout(btn_row)

        # Save current image annotation
        self.btn_save_current = QPushButton("💾 保存当前图片标注")
        self.btn_save_current.clicked.connect(self.on_save_current)
        self.btn_save_current.setStyleSheet("background-color: #4CAF50; color: white; font-weight: bold;")
        rp.addWidget(self.btn_save_current)

        # Annotation count
        self.lbl_ann_count = QLabel("已标注: 0 张图片")
        rp.addWidget(self.lbl_ann_count)

        # Export
        self.btn_export = QPushButton("📤 导出 annotations.json")
        self.btn_export.clicked.connect(self.on_export)
        self.btn_export.setStyleSheet("background-color: #2196F3; color: white; font-weight: bold;")
        rp.addWidget(self.btn_export)

        # Load existing annotations
        self.btn_load_ann = QPushButton("📥 加载已有标注")
        self.btn_load_ann.clicked.connect(self.on_load_annotations)
        rp.addWidget(self.btn_load_ann)

        # Separator
        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        rp.addWidget(line)

        # SAM3 preview
        self.btn_run = QPushButton("▶ 运行 SAM3 预览")
        self.btn_run.clicked.connect(self.on_run)
        rp.addWidget(self.btn_run)

        btn_row2 = QHBoxLayout()
        self.btn_show_raw = QPushButton("原图")
        self.btn_show_raw.clicked.connect(self.on_show_raw)
        btn_row2.addWidget(self.btn_show_raw)
        self.btn_show_result = QPushButton("结果")
        self.btn_show_result.clicked.connect(self.on_show_result)
        btn_row2.addWidget(self.btn_show_result)
        rp.addLayout(btn_row2)

        rp.addStretch(1)

        self.status_label = QLabel(f"设备: {self.device}")
        rp.addWidget(self.status_label)

    # ---- UI helpers ----
    def refresh_box_list(self):
        self.list_boxes.clear()
        for i, b in enumerate(self.canvas.box_items):
            x1, y1, x2, y2 = b.normalized_xyxy()
            tag = "+" if b.label == "positive" else "-"
            self.list_boxes.addItem(f"[{i}] {tag} ({x1:.0f},{y1:.0f})-({x2:.0f},{y2:.0f})")

    def on_label_mode_changed(self):
        self.canvas.set_label_mode("positive" if self.rb_pos.isChecked() else "negative")

    def on_delete_selected(self):
        row = self.list_boxes.currentRow()
        if row >= 0:
            self.canvas.delete_box_at_index(row)

    def on_clear_boxes(self):
        self.canvas.clear_boxes()

    # ---- Load image ----
    def on_load_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择图片", "", "Images (*.png *.jpg *.jpeg *.bmp)"
        )
        if not path:
            return
        try:
            img = Image.open(path).convert("RGB")
            self.current_image = img
            self.current_image_path = path
            qpix = QPixmap(path)
            if qpix.isNull():
                qpix = pil_to_qpix(img)
            self.canvas.set_image(qpix)
            self.current_state = None

            # 检查是否已有该图片的标注，如果有则加载
            existing = self._find_annotation(path)
            if existing:
                self.edit_defect_type.setText(existing["defect_type"])
                boxes = []
                for b in existing["boxes"]:
                    boxes.append(BoxItem(
                        x1=b["x1"], y1=b["y1"], x2=b["x2"], y2=b["y2"],
                        label=b.get("label", "positive")
                    ))
                self.canvas.load_boxes(boxes)

            self.status_label.setText(f"已加载: {os.path.basename(path)} | {img.size}")
        except Exception as e:
            QMessageBox.critical(self, "加载失败", repr(e))

    def _find_annotation(self, image_path: str) -> Optional[dict]:
        norm_path = os.path.normpath(image_path)
        for ann in self.all_annotations:
            if os.path.normpath(ann["image"]) == norm_path:
                return ann
        return None

    # ---- Save current ----
    def on_save_current(self):
        if self.current_image is None or self.current_image_path is None:
            QMessageBox.information(self, "提示", "请先加载图片")
            return

        defect_type = self.edit_defect_type.text().strip()
        if not defect_type:
            QMessageBox.information(self, "提示", "请输入缺陷类型")
            return

        if not self.canvas.box_items:
            QMessageBox.information(self, "提示", "请至少画一个框")
            return

        boxes = []
        for b in self.canvas.box_items:
            x1, y1, x2, y2 = b.normalized_xyxy()
            boxes.append({
                "x1": round(x1, 1),
                "y1": round(y1, 1),
                "x2": round(x2, 1),
                "y2": round(y2, 1),
                "label": b.label,
            })

        ann = {
            "image": self.current_image_path,
            "defect_type": defect_type,
            "boxes": boxes,
        }

        # 更新或新增
        existing = self._find_annotation(self.current_image_path)
        if existing:
            idx = self.all_annotations.index(existing)
            self.all_annotations[idx] = ann
        else:
            self.all_annotations.append(ann)

        self.lbl_ann_count.setText(f"已标注: {len(self.all_annotations)} 张图片")
        self.status_label.setText(f"已保存: {os.path.basename(self.current_image_path)} ({len(boxes)} 个框)")

    # ---- Export ----
    def on_export(self):
        if not self.all_annotations:
            QMessageBox.information(self, "提示", "没有标注数据可导出")
            return

        path, _ = QFileDialog.getSaveFileName(
            self, "导出标注", "annotations.json", "JSON (*.json)"
        )
        if not path:
            return

        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.all_annotations, f, ensure_ascii=False, indent=2)

        self.status_label.setText(f"已导出 {len(self.all_annotations)} 条标注到 {path}")
        QMessageBox.information(self, "导出成功", f"已保存到:\n{path}")

    # ---- Load existing annotations ----
    def on_load_annotations(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "加载标注文件", "", "JSON (*.json)"
        )
        if not path:
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.all_annotations = data
            self.lbl_ann_count.setText(f"已标注: {len(self.all_annotations)} 张图片")
            self.status_label.setText(f"已加载 {len(data)} 条标注")
        except Exception as e:
            QMessageBox.critical(self, "加载失败", repr(e))

    # ---- Show raw/result ----
    def on_show_raw(self):
        if self.current_image is None:
            return
        qpix = pil_to_qpix(self.current_image)
        saved = list(self.canvas.box_items)
        self.canvas.set_image(qpix)
        self.canvas.box_items = saved
        self.canvas.redraw_boxes()
        QTimer.singleShot(0, self.canvas.boxChanged.emit)

    def on_show_result(self):
        if self.current_state is None or self.current_image is None:
            return
        try:
            vis = overlay_result_simple(self.current_image, self.current_state)
            self.canvas.set_image(pil_to_qpix(vis))
        except Exception as e:
            QMessageBox.warning(self, "显示失败", repr(e))

    # ---- Run SAM3 preview ----
    def on_run(self):
        if self.current_image is None:
            QMessageBox.information(self, "提示", "请先加载图片")
            return
        text_prompt = self.edit_prompt.text().strip()
        if not text_prompt:
            QMessageBox.information(self, "提示", "请输入文本提示词")
            return

        self.btn_run.setEnabled(False)
        self.btn_load.setEnabled(False)

        self._thread = QThread()
        self._worker = Sam3Worker(
            checkpoint_path=self.checkpoint_path,
            bpe_path=self.bpe_path,
            device=self.device,
            image=self.current_image,
            text_prompt=text_prompt,
            boxes=list(self.canvas.box_items),
            model_cache=self.model_cache,
        )
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.finished.connect(self.on_run_finished)
        self._worker.failed.connect(self.on_run_failed)
        self._worker.finished.connect(self._thread.quit)
        self._worker.failed.connect(self._thread.quit)
        self._thread.finished.connect(self._thread.deleteLater)
        self._thread.finished.connect(self._reset_buttons)
        self._thread.start()
        self.status_label.setText("运行中...")

    def _reset_buttons(self):
        self.btn_run.setEnabled(True)
        self.btn_load.setEnabled(True)

    def on_run_finished(self, state, msg):
        self.current_state = state
        try:
            vis = overlay_result_simple(self.current_image, state)
            self.canvas.set_image(pil_to_qpix(vis))
        except Exception:
            pass
        self.status_label.setText(msg)

    def on_run_failed(self, err):
        QMessageBox.critical(
            self,
            "运行失败",
            "SAM3 预览加载/运行失败，但不影响标注与导出。\n\n" + err,
        )
        self.status_label.setText("SAM3 预览失败（标注功能仍可用）")


def main():
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    app = QApplication(sys.argv)
    win = AnnotationGui()
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
