"""Contactless inter-set rPPG using FaceMesh skin ROIs and POS chrominance extraction."""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Deque, List, Optional, Tuple

import cv2
import numpy as np
from scipy.signal import butter, filtfilt, welch

from config import (
    FACE_TASK_PATH,
    RPPG_BANDPASS_HIGH_HZ,
    RPPG_BANDPASS_LOW_HZ,
    RPPG_BUFFER_SECONDS,
    RPPG_FILTER_ORDER,
    RPPG_MIN_SECONDS,
)
from src.utils.model_loader import ensure_model_file

logger = logging.getLogger(__name__)

# Canonical MediaPipe FaceMesh indices (468/478 topology)
FOREHEAD_ROI_IDX: Tuple[int, ...] = (109, 10, 338, 337, 151, 108)
LEFT_CHEEK_ROI_IDX: Tuple[int, ...] = (50, 101, 118, 119, 100, 126, 205)
RIGHT_CHEEK_ROI_IDX: Tuple[int, ...] = (280, 330, 347, 348, 329, 355, 425)


@dataclass
class RPPGResult:
    """Contactless pulse and heart rate recovery telemetry."""

    face_detected: bool
    bpm: float
    hrr_delta_bpm: float
    peak_recovery_bpm: float
    snr_db: float
    buffer_fill_pct: float
    bvp_waveform: List[float] = field(default_factory=list)
    bvp_times_s: List[float] = field(default_factory=list)
    freqs_bpm: List[float] = field(default_factory=list)
    psd_values: List[float] = field(default_factory=list)
    roi_polygons: List[np.ndarray] = field(default_factory=list)


def compute_pos_bpm(
    rgb_series: np.ndarray,
    fps: float,
    low_hz: float = RPPG_BANDPASS_LOW_HZ,
    high_hz: float = RPPG_BANDPASS_HIGH_HZ,
    order: int = RPPG_FILTER_ORDER,
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray, float]:
    """Run POS chrominance projection, 4th-order Butterworth bandpass, and Welch PSD peak.

    Args:
        rgb_series: Array of shape (N, 3) with [R, G, B] spatial means.
        fps: Sampling frequency in Hz.

    Returns:
        (bpm, bvp_filtered, freqs_bpm, psd, snr_db)
    """
    arr = np.asarray(rgb_series, dtype=np.float64)
    n = len(arr)
    fs = float(max(fps, 5.0))
    if n < max(int(fs * 2.0), 32):
        return 0.0, np.zeros(n, dtype=np.float64), np.array([]), np.array([]), 0.0

    # Temporal normalization by channel mean
    means = np.mean(arr, axis=0)
    means = np.where(np.abs(means) < 1e-6, 1.0, means)
    norm_rgb = arr / means
    rn, gn, bn = norm_rgb[:, 0], norm_rgb[:, 1], norm_rgb[:, 2]

    # POS projection
    s1 = gn - bn
    s2 = gn + bn - 2.0 * rn
    std_s1 = float(np.std(s1))
    std_s2 = float(np.std(s2))
    alpha = std_s1 / max(std_s2, 1e-8)
    h_raw = s1 + alpha * s2
    h_raw = h_raw - np.mean(h_raw)

    # Zero-phase 4th-order Butterworth bandpass [0.7, 3.5] Hz
    nyq = 0.5 * fs
    low = max(0.05, min(low_hz / nyq, 0.90))
    high = max(low + 0.05, min(high_hz / nyq, 0.95))
    b, a = butter(order, [low, high], btype="bandpass")
    padlen = min(3 * max(len(a), len(b)), max(n - 1, 0))
    if n > padlen + 1:
        bvp = filtfilt(b, a, h_raw)
    else:
        bvp = h_raw

    # Welch PSD with zero-padding for fine BPM resolution
    nperseg = min(n, max(64, int(fs * 6.0)))
    nfft = max(2048, nperseg * 4)
    freqs_hz, psd = welch(
        bvp,
        fs=fs,
        window="hann",
        nperseg=nperseg,
        noverlap=nperseg // 2,
        nfft=nfft,
    )

    band_mask = (freqs_hz >= low_hz) & (freqs_hz <= high_hz)
    if not np.any(band_mask):
        return 0.0, bvp, freqs_hz * 60.0, psd, 0.0

    band_freqs = freqs_hz[band_mask]
    band_psd = psd[band_mask]
    peak_idx = int(np.argmax(band_psd))
    peak_hz = float(band_freqs[peak_idx])
    bpm = peak_hz * 60.0

    # Spectral SNR (peak neighborhood +/- 0.15 Hz vs remaining band)
    sig_mask = np.abs(band_freqs - peak_hz) <= 0.15
    sig_power = float(np.sum(band_psd[sig_mask]))
    noise_power = float(np.sum(band_psd[~sig_mask])) + 1e-12
    snr_db = 10.0 * float(np.log10(max(sig_power / noise_power, 1e-6)))

    return float(bpm), bvp, band_freqs * 60.0, band_psd, snr_db


class ContactlessRPPGMonitor:
    """FaceMesh skin-ROI extractor + rolling POS heart rate and HRR monitor."""

    def __init__(
        self,
        model_path: Path = FACE_TASK_PATH,
        buffer_seconds: float = RPPG_BUFFER_SECONDS,
    ) -> None:
        self.model_path = model_path
        self.buffer_seconds = float(buffer_seconds)
        self.landmarker = None
        self.model_ready: bool = False
        self.status_message: str = "FaceLandmarker not initialized."

        self._rgb_buffer: Deque[np.ndarray] = deque()
        self._time_buffer: Deque[float] = deque()
        self._bpm_history: Deque[float] = deque(maxlen=40)
        self._peak_recovery_bpm: float = 0.0
        self._last_bpm: float = 0.0

        self._init_landmarker()

    def _init_landmarker(self) -> None:
        path, ok, msg = ensure_model_file(self.model_path.name)
        if not ok:
            self.model_ready = False
            self.status_message = msg
            return

        try:
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision

            base_options = mp_python.BaseOptions(model_asset_path=str(path))
            options = vision.FaceLandmarkerOptions(
                base_options=base_options,
                running_mode=vision.RunningMode.IMAGE,
                num_faces=1,
                min_face_detection_confidence=0.45,
                min_face_presence_confidence=0.45,
                min_tracking_confidence=0.45,
                output_face_blendshapes=False,
                output_facial_transformation_matrixes=False,
            )
            self.landmarker = vision.FaceLandmarker.create_from_options(options)
            self.model_ready = True
            self.status_message = "MediaPipe FaceLandmarker active."
        except Exception as exc:  # noqa: BLE001
            self.model_ready = False
            self.status_message = f"FaceLandmarker init failed: {exc}"
            logger.warning(self.status_message)

    def reset(self) -> None:
        """Clear rolling rPPG buffer and recovery baseline."""
        self._rgb_buffer.clear()
        self._time_buffer.clear()
        self._bpm_history.clear()
        self._peak_recovery_bpm = 0.0
        self._last_bpm = 0.0

    def _extract_skin_roi_rgb(
        self,
        frame_rgb: np.ndarray,
    ) -> Tuple[bool, Optional[np.ndarray], List[np.ndarray]]:
        if not self.model_ready or self.landmarker is None:
            return False, None, []

        try:
            import mediapipe as mp

            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
            res = self.landmarker.detect(mp_image)
        except Exception as exc:  # noqa: BLE001
            logger.debug("FaceLandmarker error: %s", exc)
            return False, None, []

        if not res.face_landmarks:
            return False, None, []

        h, w = frame_rgb.shape[:2]
        lm = res.face_landmarks[0]
        mask = np.zeros((h, w), dtype=np.uint8)
        polygons: List[np.ndarray] = []

        for idx_tuple in (FOREHEAD_ROI_IDX, LEFT_CHEEK_ROI_IDX, RIGHT_CHEEK_ROI_IDX):
            pts = np.array(
                [
                    [
                        int(np.clip(lm[idx].x * w, 0, w - 1)),
                        int(np.clip(lm[idx].y * h, 0, h - 1)),
                    ]
                    for idx in idx_tuple
                    if idx < len(lm)
                ],
                dtype=np.int32,
            )
            if len(pts) >= 3:
                hull = cv2.convexHull(pts)
                polygons.append(hull)
                cv2.fillConvexPoly(mask, hull, 255)

        pixel_count = int(np.count_nonzero(mask))
        if pixel_count < 25:
            return False, None, polygons

        mean_bgr_or_rgb = cv2.mean(frame_rgb, mask=mask)[:3]
        return True, np.array(mean_bgr_or_rgb, dtype=np.float64), polygons

    def update(
        self,
        frame_bgr: np.ndarray,
        timestamp_s: float,
        measured_fps: float = 30.0,
    ) -> RPPGResult:
        """Process a frame in Inter-Set Recovery mode and update live BPM + HRR."""
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        face_ok, mean_rgb, polygons = self._extract_skin_roi_rgb(frame_rgb)

        if face_ok and mean_rgb is not None:
            self._rgb_buffer.append(mean_rgb)
            self._time_buffer.append(float(timestamp_s))

        # Prune samples older than rolling window
        while self._time_buffer and (timestamp_s - self._time_buffer[0]) > self.buffer_seconds:
            self._time_buffer.popleft()
            self._rgb_buffer.popleft()

        n = len(self._rgb_buffer)
        elapsed = (
            float(self._time_buffer[-1] - self._time_buffer[0]) if n >= 2 else 0.0
        )
        fill_pct = float(np.clip((elapsed / max(self.buffer_seconds, 1.0)) * 100.0, 0.0, 100.0))

        if n < 20 or elapsed < RPPG_MIN_SECONDS:
            return RPPGResult(
                face_detected=face_ok,
                bpm=self._last_bpm,
                hrr_delta_bpm=0.0,
                peak_recovery_bpm=self._peak_recovery_bpm,
                snr_db=0.0,
                buffer_fill_pct=fill_pct,
                roi_polygons=polygons,
            )

        effective_fps = (n - 1) / max(elapsed, 1e-3)
        effective_fps = float(np.clip(effective_fps, 8.0, 60.0))
        if abs(effective_fps - measured_fps) > 15.0:
            effective_fps = float(np.clip(measured_fps, 10.0, 60.0))

        rgb_arr = np.vstack(self._rgb_buffer)
        raw_bpm, bvp, freqs_bpm, psd, snr_db = compute_pos_bpm(rgb_arr, effective_fps)

        if 42.0 <= raw_bpm <= 210.0:
            self._bpm_history.append(raw_bpm)
            smoothed_bpm = float(np.median(list(self._bpm_history)[-8:]))
            self._last_bpm = smoothed_bpm
            if self._peak_recovery_bpm <= 0.0 or smoothed_bpm > self._peak_recovery_bpm:
                self._peak_recovery_bpm = smoothed_bpm

        hrr_delta = max(0.0, self._peak_recovery_bpm - self._last_bpm)
        times_rel = (np.array(self._time_buffer, dtype=np.float64) - self._time_buffer[0]).tolist()

        return RPPGResult(
            face_detected=face_ok,
            bpm=round(self._last_bpm, 1),
            hrr_delta_bpm=round(hrr_delta, 1),
            peak_recovery_bpm=round(self._peak_recovery_bpm, 1),
            snr_db=round(snr_db, 2),
            buffer_fill_pct=round(fill_pct, 1),
            bvp_waveform=bvp.tolist(),
            bvp_times_s=times_rel,
            freqs_bpm=freqs_bpm.tolist(),
            psd_values=psd.tolist(),
            roi_polygons=polygons,
        )

    def close(self) -> None:
        """Release FaceLandmarker resources."""
        if self.landmarker is not None:
            try:
                self.landmarker.close()
            except Exception:  # noqa: BLE001
                pass
            self.landmarker = None
