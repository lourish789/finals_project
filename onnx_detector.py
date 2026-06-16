"""
OnnxFingerlingDetector
======================
Lightweight ONNX Runtime inference wrapper for the YOLOv8-based catfish
fingerling detection model. Designed for Render free tier (512 MB RAM)
where the full PyTorch / ultralytics stack is too heavy.

RAM at runtime: ~80-120 MB (vs ~900 MB for torch + ultralytics).

Export your trained model once with:
    from ultralytics import YOLO
    model = YOLO("runs/fingerling_detector/weights/best.pt")
    model.export(format="onnx", imgsz=640, simplify=True)
"""

from __future__ import annotations

import cv2
import numpy as np
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import onnxruntime as ort
    _ONNX_AVAILABLE = True
except ImportError:
    _ONNX_AVAILABLE = False


# ── Class metadata ────────────────────────────────────────────────────────────

CLASS_NAMES: List[str] = ["fingerling", "post_fingerling", "juvenile"]

CLASS_COLORS: Dict[str, Tuple[int, int, int]] = {
    "fingerling":      (0,   255,  0),
    "post_fingerling": (255, 191,  0),
    "juvenile":        (0,   140, 255),
    "unknown":         (160, 160, 160),
}

CLASS_DISPLAY: Dict[str, str] = {
    "fingerling":      "Fingerling",
    "post_fingerling": "Post-Fingerling",
    "juvenile":        "Juvenile",
    "unknown":         "Unknown",
}


# ── Detector ──────────────────────────────────────────────────────────────────

class OnnxFingerlingDetector:
    """
    YOLOv8 ONNX Runtime detector for catfish fingerlings.

    Inputs
    ------
    model_path          : Path to .onnx file exported from ultralytics.
    confidence_threshold: Minimum class score to keep a detection.
    iou_threshold       : IOU threshold for non-maximum suppression.
    input_size          : Square side length expected by the model (default 640).
    """

    def __init__(
        self,
        model_path: str = "models/best.onnx",
        confidence_threshold: float = 0.35,
        iou_threshold: float = 0.45,
        input_size: int = 640,
    ) -> None:
        if not _ONNX_AVAILABLE:
            raise ImportError(
                "onnxruntime is not installed.\n"
                "  pip install onnxruntime"
            )

        model_path = str(model_path)
        if not Path(model_path).exists():
            raise FileNotFoundError(
                f"ONNX model not found at '{model_path}'.\n"
                "Export it with: model.export(format='onnx', imgsz=640, simplify=True)"
            )

        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.input_size = input_size
        self.class_names = CLASS_NAMES

        self._session = ort.InferenceSession(
            model_path,
            providers=["CPUExecutionProvider"],
        )
        self._input_name  = self._session.get_inputs()[0].name
        self._output_name = self._session.get_outputs()[0].name

    # ── Public API ────────────────────────────────────────────────────────────

    def detect(self, image: np.ndarray) -> List[Dict[str, Any]]:
        """
        Run detection on a BGR image (OpenCV format).

        Returns a list of detection dicts compatible with the existing
        FingerlingDetector contract:
            bbox, confidence, class_id, class_name, class_display_name,
            class_color, center, width, height, area
        """
        orig_h, orig_w = image.shape[:2]
        blob, scale, pad_left, pad_top = self._preprocess(image)
        raw = self._session.run([self._output_name], {self._input_name: blob})[0]
        return self._postprocess(raw, scale, pad_left, pad_top, orig_w, orig_h)

    def get_class_keys(self) -> List[str]:
        return list(self.class_names)

    # ── Pre / Post-processing ─────────────────────────────────────────────────

    def _preprocess(
        self, image: np.ndarray
    ) -> Tuple[np.ndarray, float, int, int]:
        """
        Letterbox-resize to (input_size × input_size), convert to float32 blob.

        Returns
        -------
        blob      : [1, 3, H, W] float32 in [0, 1]
        scale     : single scale factor (same x/y because image is square-padded)
        pad_left  : horizontal padding added
        pad_top   : vertical padding added
        """
        h, w = image.shape[:2]
        scale = self.input_size / max(h, w)
        new_w, new_h = int(w * scale), int(h * scale)

        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        canvas = np.full((self.input_size, self.input_size, 3), 114, dtype=np.uint8)
        pad_top  = (self.input_size - new_h) // 2
        pad_left = (self.input_size - new_w) // 2
        canvas[pad_top : pad_top + new_h, pad_left : pad_left + new_w] = resized

        # BGR → RGB, HWC → CHW, uint8 → float32
        blob = canvas[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
        blob = blob[np.newaxis]          # add batch dim → [1, 3, 640, 640]

        return blob, scale, pad_left, pad_top

    def _postprocess(
        self,
        output: np.ndarray,
        scale: float,
        pad_left: int,
        pad_top: int,
        orig_w: int,
        orig_h: int,
    ) -> List[Dict[str, Any]]:
        """
        Decode YOLOv8 output tensor.

        YOLOv8 ONNX shape: [1, 4 + num_classes, 8400]
        Each column is one anchor: cx, cy, w, h, class_score_0, ..., class_score_N
        (No separate objectness score — class confidence IS the object score.)
        """
        preds = output[0].T          # → [8400, 4 + nc]

        boxes   = preds[:, :4]       # cx, cy, w, h (in padded 640×640 space)
        scores  = preds[:, 4:]       # class scores

        class_ids    = np.argmax(scores, axis=1)
        confidences  = scores[np.arange(len(scores)), class_ids]

        mask = confidences >= self.confidence_threshold
        if not mask.any():
            return []

        boxes       = boxes[mask]
        confidences = confidences[mask]
        class_ids   = class_ids[mask]

        # cx,cy,w,h → x1,y1,x2,y2 (still in padded space)
        x1 = boxes[:, 0] - boxes[:, 2] / 2
        y1 = boxes[:, 1] - boxes[:, 3] / 2
        x2 = boxes[:, 0] + boxes[:, 2] / 2
        y2 = boxes[:, 1] + boxes[:, 3] / 2

        # Remove padding and undo scale → original pixel coords
        x1 = np.clip((x1 - pad_left) / scale, 0, orig_w).astype(int)
        y1 = np.clip((y1 - pad_top)  / scale, 0, orig_h).astype(int)
        x2 = np.clip((x2 - pad_left) / scale, 0, orig_w).astype(int)
        y2 = np.clip((y2 - pad_top)  / scale, 0, orig_h).astype(int)

        # Non-maximum suppression via OpenCV
        bboxes_for_nms = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1).tolist()
        nms_indices = cv2.dnn.NMSBoxes(
            bboxes_for_nms,
            confidences.tolist(),
            self.confidence_threshold,
            self.iou_threshold,
        )

        if len(nms_indices) == 0:
            return []

        detections: List[Dict[str, Any]] = []
        for idx in nms_indices.flatten():
            bx1, by1, bx2, by2 = int(x1[idx]), int(y1[idx]), int(x2[idx]), int(y2[idx])
            cls_id = int(class_ids[idx])
            cls_key = (
                CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else "unknown"
            )
            cx, cy = (bx1 + bx2) // 2, (by1 + by2) // 2

            detections.append(
                {
                    "bbox":               [bx1, by1, bx2, by2],
                    "confidence":         float(confidences[idx]),
                    "class_id":           cls_id,
                    "class_name":         cls_key,
                    "class_display_name": CLASS_DISPLAY.get(cls_key, cls_key),
                    "class_color":        CLASS_COLORS.get(cls_key, CLASS_COLORS["unknown"]),
                    "center":             (cx, cy),
                    "width":              bx2 - bx1,
                    "height":             by2 - by1,
                    "area":               (bx2 - bx1) * (by2 - by1),
                }
            )

        return detections
