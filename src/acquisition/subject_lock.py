"""Primary-subject bounding gate using YOLO11n with IoU keyframe tracking."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from config import (
    SUBJECT_CROP_PAD_RATIO,
    YOLO_CONF_THRESHOLD,
    YOLO_KEYFRAME_INTERVAL,
    YOLO_MODEL_PATH,
)
from src.utils.model_loader import ensure_model_file

logger = logging.getLogger(__name__)


@dataclass
class SubjectROI:
    """Locked subject bounding box and padded crop coordinates."""

    raw_box: Tuple[int, int, int, int]       # (x1, y1, x2, y2)
    padded_box: Tuple[int, int, int, int]    # (px1, py1, px2, py2)
    confidence: float
    bystanders_rejected: int
    used_yolo_keyframe: bool
    fallback_full_frame: bool


def compute_iou(box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]) -> float:
    """Compute Intersection-over-Union between two (x1, y1, x2, y2) boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = float(iw * ih)
    if inter <= 0.0:
        return 0.0
    area_a = float(max(1, (ax2 - ax1) * (ay2 - ay1)))
    area_b = float(max(1, (bx2 - bx1) * (by2 - by1)))
    return inter / (area_a + area_b - inter + 1e-6)


def pad_box(
    box: Tuple[int, int, int, int],
    frame_w: int,
    frame_h: int,
    pad_ratio: float = SUBJECT_CROP_PAD_RATIO,
) -> Tuple[int, int, int, int]:
    """Expand bounding box by `pad_ratio` on all sides, clamped to frame size."""
    x1, y1, x2, y2 = box
    w = max(1, x2 - x1)
    h = max(1, y2 - y1)
    pad_x = int(round(w * pad_ratio))
    pad_y = int(round(h * pad_ratio))
    px1 = max(0, x1 - pad_x)
    py1 = max(0, y1 - pad_y)
    px2 = min(frame_w, x2 + pad_x)
    py2 = min(frame_h, y2 + pad_y)
    return (px1, py1, max(px1 + 2, px2), max(py1 + 2, py2))


class SubjectLockGate:
    """Detects persons every N frames and locks onto argmax(w * h * conf)."""

    def __init__(
        self,
        model_path: Path = YOLO_MODEL_PATH,
        keyframe_interval: int = YOLO_KEYFRAME_INTERVAL,
        conf_threshold: float = YOLO_CONF_THRESHOLD,
        pad_ratio: float = SUBJECT_CROP_PAD_RATIO,
        enabled: bool = True,
    ) -> None:
        self.model_path = model_path
        self.keyframe_interval = max(1, int(keyframe_interval))
        self.conf_threshold = conf_threshold
        self.pad_ratio = pad_ratio
        self.enabled = enabled

        self._model = None
        self._device = "cpu"
        self.model_ready: bool = False
        self.status_message: str = "YOLO11n not initialized."

        self._frame_idx: int = 0
        self._locked_roi: Optional[SubjectROI] = None
        self._miss_streak: int = 0

        if self.enabled:
            self._init_model()

    def _init_model(self) -> None:
        path, ok, msg = ensure_model_file(self.model_path.name)
        if not ok:
            self.model_ready = False
            self.status_message = msg
            return

        try:
            import torch
            from ultralytics import YOLO

            self._device = "cuda:0" if torch.cuda.is_available() else "cpu"
            self._model = YOLO(str(path))
            self.model_ready = True
            self.status_message = f"YOLO11n active on {self._device}."
        except Exception as exc:  # noqa: BLE001
            self.model_ready = False
            self.status_message = f"YOLO11n disabled (fallback active): {exc}"
            logger.warning(self.status_message)

    def select_primary_subject(
        self,
        candidates: List[Tuple[int, int, int, int, float]],
        frame_w: int,
        frame_h: int,
    ) -> Optional[SubjectROI]:
        """Select ROI* = argmax_i (w_i * h_i * c_i) with IoU continuity."""
        if not candidates:
            return None

        scores: List[float] = []
        for x1, y1, x2, y2, conf in candidates:
            w = max(1, x2 - x1)
            h = max(1, y2 - y1)
            score = float(w) * float(h) * float(conf)
            if self._locked_roi is not None:
                iou = compute_iou((x1, y1, x2, y2), self._locked_roi.raw_box)
                # Mild continuity tie-breaker when two subjects have near-identical score
                score *= 1.0 + 0.15 * iou
            scores.append(score)

        best_idx = int(np.argmax(scores))
        bx1, by1, bx2, by2, bconf = candidates[best_idx]
        raw = (
            max(0, min(frame_w - 2, bx1)),
            max(0, min(frame_h - 2, by1)),
            max(2, min(frame_w, bx2)),
            max(2, min(frame_h, by2)),
        )
        padded = pad_box(raw, frame_w, frame_h, self.pad_ratio)
        return SubjectROI(
            raw_box=raw,
            padded_box=padded,
            confidence=float(bconf),
            bystanders_rejected=max(0, len(candidates) - 1),
            used_yolo_keyframe=True,
            fallback_full_frame=False,
        )

    def update(self, frame_bgr: np.ndarray) -> Tuple[np.ndarray, SubjectROI]:
        """Return (cropped_frame_bgr, SubjectROI) for MediaPipe inference."""
        h, w = frame_bgr.shape[:2]
        self._frame_idx += 1

        if not self.enabled or not self.model_ready or self._model is None:
            full = (0, 0, w, h)
            roi = SubjectROI(full, full, 1.0, 0, False, True)
            return frame_bgr, roi

        run_keyframe = (
            self._locked_roi is None
            or self._locked_roi.fallback_full_frame
            or (self._frame_idx % self.keyframe_interval == 1)
        )

        if run_keyframe:
            candidates: List[Tuple[int, int, int, int, float]] = []
            try:
                results = self._model.predict(
                    frame_bgr,
                    classes=[0],
                    conf=self.conf_threshold,
                    imgsz=480,
                    verbose=False,
                    device=self._device,
                )
                if results and results[0].boxes is not None and len(results[0].boxes) > 0:
                    boxes_xyxy = results[0].boxes.xyxy.cpu().numpy()
                    confs = results[0].boxes.conf.cpu().numpy()
                    for box, conf in zip(boxes_xyxy, confs):
                        candidates.append(
                            (int(box[0]), int(box[1]), int(box[2]), int(box[3]), float(conf))
                        )
            except Exception as exc:  # noqa: BLE001
                logger.debug("YOLO inference error: %s", exc)

            selected = self.select_primary_subject(candidates, w, h)
            if selected is not None:
                self._locked_roi = selected
                self._miss_streak = 0
            else:
                self._miss_streak += 1
                if self._miss_streak >= 3 or self._locked_roi is None:
                    full = (0, 0, w, h)
                    self._locked_roi = SubjectROI(full, full, 0.0, 0, True, True)
        else:
            assert self._locked_roi is not None
            self._locked_roi = SubjectROI(
                raw_box=self._locked_roi.raw_box,
                padded_box=self._locked_roi.padded_box,
                confidence=self._locked_roi.confidence,
                bystanders_rejected=self._locked_roi.bystanders_rejected,
                used_yolo_keyframe=False,
                fallback_full_frame=self._locked_roi.fallback_full_frame,
            )

        px1, py1, px2, py2 = self._locked_roi.padded_box
        crop = frame_bgr[py1:py2, px1:px2]
        if crop.size == 0:
            full = (0, 0, w, h)
            roi = SubjectROI(full, full, 0.0, 0, False, True)
            return frame_bgr, roi
        return crop, self._locked_roi

    def reset(self) -> None:
        """Clear tracked subject state."""
        self._frame_idx = 0
        self._locked_roi = None
        self._miss_streak = 0
