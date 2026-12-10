"""MediaPipe Tasks 3D Pose Landmarker with One-Euro smoothing and 3D vector angles."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from config import EXERCISE_SPECS, ONE_EURO_BETA, ONE_EURO_MIN_CUTOFF, POSE_TASK_PATH
from src.kinematics.filters import OneEuroFilter
from src.utils.model_loader import ensure_model_file

logger = logging.getLogger(__name__)


# Standard anatomical connections among MediaPipe 33 pose landmarks
POSE_CONNECTIONS: Tuple[Tuple[int, int], ...] = (
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
    (11, 23),
    (12, 24),
    (23, 24),
    (23, 25),
    (25, 27),
    (27, 29),
    (29, 31),
    (24, 26),
    (26, 28),
    (28, 30),
    (30, 32),
)


@dataclass
class PoseFrameData:
    """Structured 2D and 3D kinematic output for one frame."""

    detected: bool
    landmarks_2d_px: np.ndarray        # (33, 2) in full-frame pixel coords
    landmarks_3d_world: np.ndarray     # (33, 3) in meters (One-Euro smoothed)
    visibility: np.ndarray             # (33,) confidence [0, 1]
    joint_angles_deg: Dict[str, float]
    primary_left_deg: float
    primary_right_deg: float
    primary_mean_deg: float
    trunk_lean_deg: float
    timestamp_s: float


def compute_angle_3d(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Compute interior 3D angle (degrees) at vertex `b` between vectors ba and bc."""
    u = a - b
    v = c - b
    norm_u = float(np.linalg.norm(u))
    norm_v = float(np.linalg.norm(v))
    if norm_u < 1e-6 or norm_v < 1e-6:
        return 180.0
    cos_theta = float(np.dot(u, v) / (norm_u * norm_v))
    cos_theta = max(-1.0, min(1.0, cos_theta))
    return math.degrees(math.acos(cos_theta))


def compute_trunk_lean_3d(world_pts: np.ndarray) -> float:
    """Compute forward/lateral trunk inclination angle relative to world vertical."""
    mid_shoulder = 0.5 * (world_pts[11] + world_pts[12])
    mid_hip = 0.5 * (world_pts[23] + world_pts[24])
    trunk_vec = mid_shoulder - mid_hip
    norm_t = float(np.linalg.norm(trunk_vec))
    if norm_t < 1e-6:
        return 0.0
    # MediaPipe world Y points downward; upward vertical vector is (0, -1, 0)
    vertical_up = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    cos_theta = float(np.dot(trunk_vec, vertical_up) / norm_t)
    cos_theta = max(-1.0, min(1.0, cos_theta))
    return math.degrees(math.acos(cos_theta))


class Pose3DEstimator:
    """MediaPipe Tasks PoseLandmarker wrapper with One-Euro 3D landmark filtering."""

    def __init__(
        self,
        model_path: Path = POSE_TASK_PATH,
        min_cutoff: float = ONE_EURO_MIN_CUTOFF,
        beta: float = ONE_EURO_BETA,
    ) -> None:
        self.model_path = model_path
        self.landmarker = None
        self.model_ready: bool = False
        self.status_message: str = "PoseLandmarker not initialized."

        self._filter_3d = OneEuroFilter(min_cutoff=min_cutoff, beta=beta)
        self._filter_2d = OneEuroFilter(min_cutoff=min_cutoff, beta=beta)
        self._last_pose: Optional[PoseFrameData] = None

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
            options = vision.PoseLandmarkerOptions(
                base_options=base_options,
                running_mode=vision.RunningMode.IMAGE,
                num_poses=1,
                min_pose_detection_confidence=0.45,
                min_pose_presence_confidence=0.45,
                min_tracking_confidence=0.45,
                output_segmentation_masks=False,
            )
            self.landmarker = vision.PoseLandmarker.create_from_options(options)
            self.model_ready = True
            self.status_message = "MediaPipe PoseLandmarker (full) active."
        except Exception as exc:  # noqa: BLE001
            self.model_ready = False
            self.status_message = f"PoseLandmarker init failed: {exc}"
            logger.warning(self.status_message)

    def reset_filters(self) -> None:
        """Reset One-Euro smoothing state between sets or video switches."""
        self._filter_3d.reset()
        self._filter_2d.reset()
        self._last_pose = None

    def extract_from_landmarks(
        self,
        raw_2d_px: np.ndarray,
        raw_3d_world: np.ndarray,
        visibility: np.ndarray,
        timestamp_s: float,
        exercise_name: str = "Squat",
    ) -> PoseFrameData:
        """Apply One-Euro filter and compute 3D joint angles from landmark arrays.

        Exposed publicly so unit tests and synthetic benchmark streams can drive
        the exact same kinematic pipeline without requiring a live webcam.
        """
        pts_3d = self._filter_3d(raw_3d_world, timestamp_s)
        pts_2d = self._filter_2d(raw_2d_px, timestamp_s)

        angles = {
            "left_knee": compute_angle_3d(pts_3d[23], pts_3d[25], pts_3d[27]),
            "right_knee": compute_angle_3d(pts_3d[24], pts_3d[26], pts_3d[28]),
            "left_hip": compute_angle_3d(pts_3d[11], pts_3d[23], pts_3d[25]),
            "right_hip": compute_angle_3d(pts_3d[12], pts_3d[24], pts_3d[26]),
            "left_elbow": compute_angle_3d(pts_3d[11], pts_3d[13], pts_3d[15]),
            "right_elbow": compute_angle_3d(pts_3d[12], pts_3d[14], pts_3d[16]),
            "left_shoulder": compute_angle_3d(pts_3d[23], pts_3d[11], pts_3d[13]),
            "right_shoulder": compute_angle_3d(pts_3d[24], pts_3d[12], pts_3d[14]),
        }

        spec = EXERCISE_SPECS.get(exercise_name, EXERCISE_SPECS["Squat"])
        la, lb, lc = spec.left_triplet
        ra, rb, rc = spec.right_triplet
        primary_left = compute_angle_3d(pts_3d[la], pts_3d[lb], pts_3d[lc])
        primary_right = compute_angle_3d(pts_3d[ra], pts_3d[rb], pts_3d[rc])
        if exercise_name == "Lunge":
            # For lunges, track lead/deepest knee flexion alongside bilateral asymmetry
            primary_mean = min(primary_left, primary_right)
        else:
            primary_mean = 0.5 * (primary_left + primary_right)

        trunk_lean = compute_trunk_lean_3d(pts_3d)
        pose_data = PoseFrameData(
            detected=True,
            landmarks_2d_px=pts_2d,
            landmarks_3d_world=pts_3d,
            visibility=visibility,
            joint_angles_deg=angles,
            primary_left_deg=float(primary_left),
            primary_right_deg=float(primary_right),
            primary_mean_deg=float(primary_mean),
            trunk_lean_deg=float(trunk_lean),
            timestamp_s=float(timestamp_s),
        )
        self._last_pose = pose_data
        return pose_data

    def process(
        self,
        crop_bgr: np.ndarray,
        padded_box: Tuple[int, int, int, int],
        timestamp_s: float,
        exercise_name: str = "Squat",
    ) -> PoseFrameData:
        """Run MediaPipe PoseLandmarker on cropped ROI and map back to full frame."""
        if not self.model_ready or self.landmarker is None or crop_bgr.size == 0:
            return self._empty_pose(timestamp_s)

        try:
            import mediapipe as mp

            ch, cw = crop_bgr.shape[:2]
            max_dim = max(ch, cw)
            if max_dim > 384:
                scale = 384.0 / float(max_dim)
                infer_bgr = cv2.resize(
                    crop_bgr,
                    (max(2, int(cw * scale)), max(2, int(ch * scale))),
                    interpolation=cv2.INTER_AREA,
                )
            else:
                infer_bgr = crop_bgr

            crop_rgb = cv2.cvtColor(infer_bgr, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=crop_rgb)
            result = self.landmarker.detect(mp_image)
        except Exception as exc:  # noqa: BLE001
            logger.debug("PoseLandmarker inference error: %s", exc)
            return self._empty_pose(timestamp_s)

        if not result.pose_landmarks or not result.pose_world_landmarks:
            return self._empty_pose(timestamp_s)

        lm_2d = result.pose_landmarks[0]
        lm_3d = result.pose_world_landmarks[0]

        px1, py1, px2, py2 = padded_box
        crop_w = float(max(1, px2 - px1))
        crop_h = float(max(1, py2 - py1))

        raw_2d = np.array(
            [[px1 + p.x * crop_w, py1 + p.y * crop_h] for p in lm_2d],
            dtype=np.float64,
        )
        raw_3d = np.array([[p.x, p.y, p.z] for p in lm_3d], dtype=np.float64)
        vis = np.array(
            [float(getattr(p, "visibility", 1.0) or 1.0) for p in lm_2d],
            dtype=np.float64,
        )

        return self.extract_from_landmarks(
            raw_2d_px=raw_2d,
            raw_3d_world=raw_3d,
            visibility=vis,
            timestamp_s=timestamp_s,
            exercise_name=exercise_name,
        )

    def _empty_pose(self, timestamp_s: float) -> PoseFrameData:
        return PoseFrameData(
            detected=False,
            landmarks_2d_px=np.zeros((33, 2), dtype=np.float64),
            landmarks_3d_world=np.zeros((33, 3), dtype=np.float64),
            visibility=np.zeros(33, dtype=np.float64),
            joint_angles_deg={},
            primary_left_deg=180.0,
            primary_right_deg=180.0,
            primary_mean_deg=180.0,
            trunk_lean_deg=0.0,
            timestamp_s=float(timestamp_s),
        )

    def close(self) -> None:
        """Release MediaPipe task resources."""
        if self.landmarker is not None:
            try:
                self.landmarker.close()
            except Exception:  # noqa: BLE001
                pass
            self.landmarker = None
