"""Central configuration for KineSense-AI.

Defines filesystem paths, model download URLs, biomechanical exercise specs,
Winter's anthropometric constants, signal-processing parameters, and UI theme tokens.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

# ---------------------------------------------------------------------------
# Filesystem Paths
# ---------------------------------------------------------------------------
BASE_DIR: Path = Path(__file__).resolve().parent
MODELS_DIR: Path = BASE_DIR / "models"
DATA_DIR: Path = BASE_DIR / "data"
EXPORTS_DIR: Path = BASE_DIR / "exports"

for _dir in (MODELS_DIR, DATA_DIR, EXPORTS_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

YOLO_MODEL_PATH: Path = MODELS_DIR / "yolo11n.pt"
POSE_TASK_PATH: Path = MODELS_DIR / "pose_landmarker_full.task"
FACE_TASK_PATH: Path = MODELS_DIR / "face_landmarker.task"
SAMPLE_VIDEO_PATH: Path = DATA_DIR / "sample_squat_demo.mp4"
AQA_ONNX_PATH: Path = MODELS_DIR / "aqa_scorer.onnx"

MODEL_URLS: Dict[str, str] = {
    "yolo11n.pt": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt",
    "pose_landmarker_full.task": (
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        "pose_landmarker_full/float16/latest/pose_landmarker_full.task"
    ),
    "face_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
        "face_landmarker/float16/latest/face_landmarker.task"
    ),
}

# ---------------------------------------------------------------------------
# Acquisition & Subject Lock Gate
# ---------------------------------------------------------------------------
TARGET_WIDTH: int = 960
TARGET_HEIGHT: int = 540
TARGET_FPS: float = 30.0
CAPTURE_QUEUE_SIZE: int = 2
YOLO_KEYFRAME_INTERVAL: int = 5
YOLO_CONF_THRESHOLD: float = 0.35
SUBJECT_CROP_PAD_RATIO: float = 0.15

# ---------------------------------------------------------------------------
# Signal Filtering & Kinematics
# ---------------------------------------------------------------------------
ONE_EURO_MIN_CUTOFF: float = 1.0
ONE_EURO_BETA: float = 0.05
ONE_EURO_D_CUTOFF: float = 1.0

SAVGOL_WINDOW: int = 11
SAVGOL_POLYORDER: int = 3

# ---------------------------------------------------------------------------
# VBT Fatigue & Symmetry Thresholds
# ---------------------------------------------------------------------------
VL_WARNING_PCT: float = 15.0
VL_CRITICAL_PCT: float = 25.0
DTW_DRIFT_WARNING: float = 18.0
DTW_DRIFT_CRITICAL: float = 28.0
BSI_WARNING_PCT: float = 10.0
BSI_CRITICAL_PCT: float = 20.0

# ---------------------------------------------------------------------------
# Winter's Anthropometric Segment Constants (David A. Winter, Biomechanics)
# ---------------------------------------------------------------------------
GRAVITY: float = 9.81
DEFAULT_BODY_MASS_KG: float = 75.0
DEFAULT_STATURE_M: float = 1.75


@dataclass(frozen=True)
class SegmentParams:
    """Anthropometric ratios relative to total body mass and segment length."""

    mass_fraction: float
    com_proximal_ratio: float
    gyration_radius_ratio: float
    typical_length_m: float
    max_reference_torque_nm: float


WINTER_SEGMENTS: Dict[str, SegmentParams] = {
    "thigh": SegmentParams(0.100, 0.433, 0.323, 0.43, 180.0),
    "shank": SegmentParams(0.0465, 0.433, 0.302, 0.41, 110.0),
    "trunk": SegmentParams(0.497, 0.500, 0.496, 0.52, 240.0),
    "upper_arm": SegmentParams(0.028, 0.436, 0.322, 0.31, 65.0),
    "forearm": SegmentParams(0.016, 0.430, 0.303, 0.27, 45.0),
}

# Stress normalization thresholds for thermal skeleton rendering
STRESS_LOW_THRESHOLD: float = 0.45
STRESS_HIGH_THRESHOLD: float = 0.75

# ---------------------------------------------------------------------------
# Exercise Specifications (MediaPipe 33-Landmark Indices)
# ---------------------------------------------------------------------------
# MediaPipe Pose indices:
# 11: L_SHOULDER, 12: R_SHOULDER, 13: L_ELBOW, 14: R_ELBOW,
# 15: L_WRIST, 16: R_WRIST, 23: L_HIP, 24: R_HIP,
# 25: L_KNEE, 26: R_KNEE, 27: L_ANKLE, 28: R_ANKLE
@dataclass(frozen=True)
class ExerciseSpec:
    """Kinematic landmarks and FSM thresholds for a supported movement."""

    name: str
    left_triplet: Tuple[int, int, int]
    right_triplet: Tuple[int, int, int]
    flexion_decreases_angle: bool
    standing_angle_deg: float
    eccentric_enter_deg: float
    bottom_peak_deg: float
    concentric_exit_deg: float
    min_rom_deg: float
    ideal_rom_deg: float
    min_rep_duration_s: float
    max_rep_duration_s: float
    primary_joint_label: str


EXERCISE_SPECS: Dict[str, ExerciseSpec] = {
    "Squat": ExerciseSpec(
        name="Squat",
        left_triplet=(23, 25, 27),
        right_triplet=(24, 26, 28),
        flexion_decreases_angle=True,
        standing_angle_deg=168.0,
        eccentric_enter_deg=150.0,
        bottom_peak_deg=105.0,
        concentric_exit_deg=155.0,
        min_rom_deg=40.0,
        ideal_rom_deg=75.0,
        min_rep_duration_s=0.7,
        max_rep_duration_s=8.0,
        primary_joint_label="Knee Flexion",
    ),
    "Push-up": ExerciseSpec(
        name="Push-up",
        left_triplet=(11, 13, 15),
        right_triplet=(12, 14, 16),
        flexion_decreases_angle=True,
        standing_angle_deg=165.0,
        eccentric_enter_deg=148.0,
        bottom_peak_deg=95.0,
        concentric_exit_deg=150.0,
        min_rom_deg=40.0,
        ideal_rom_deg=75.0,
        min_rep_duration_s=0.6,
        max_rep_duration_s=7.0,
        primary_joint_label="Elbow Flexion",
    ),
    "Bicep Curl": ExerciseSpec(
        name="Bicep Curl",
        left_triplet=(11, 13, 15),
        right_triplet=(12, 14, 16),
        flexion_decreases_angle=True,
        standing_angle_deg=158.0,
        eccentric_enter_deg=140.0,
        bottom_peak_deg=55.0,
        concentric_exit_deg=142.0,
        min_rom_deg=55.0,
        ideal_rom_deg=105.0,
        min_rep_duration_s=0.6,
        max_rep_duration_s=7.0,
        primary_joint_label="Elbow Flexion",
    ),
    "Lunge": ExerciseSpec(
        name="Lunge",
        left_triplet=(23, 25, 27),
        right_triplet=(24, 26, 28),
        flexion_decreases_angle=True,
        standing_angle_deg=168.0,
        eccentric_enter_deg=150.0,
        bottom_peak_deg=105.0,
        concentric_exit_deg=155.0,
        min_rom_deg=40.0,
        ideal_rom_deg=75.0,
        min_rep_duration_s=0.8,
        max_rep_duration_s=8.5,
        primary_joint_label="Lead/Trail Knee",
    ),
}

# ---------------------------------------------------------------------------
# rPPG (Plane-Orthogonal-to-Skin) Configuration
# ---------------------------------------------------------------------------
RPPG_BUFFER_SECONDS: float = 10.0
RPPG_MIN_SECONDS: float = 4.0
RPPG_BANDPASS_LOW_HZ: float = 0.7   # 42 BPM
RPPG_BANDPASS_HIGH_HZ: float = 3.5  # 210 BPM
RPPG_FILTER_ORDER: int = 4

# ---------------------------------------------------------------------------
# Local SLM Coaching & Voice Feedback
# ---------------------------------------------------------------------------
OLLAMA_URL: str = "http://localhost:11434/api/generate"
OLLAMA_MODEL: str = "qwen2.5:3b"
OLLAMA_TIMEOUT_S: float = 4.0
AUDIO_COOLDOWN_S: float = 4.5

# ---------------------------------------------------------------------------
# Dark Glassmorphism UI Theme Tokens
# ---------------------------------------------------------------------------
THEME = {
    "bg_primary": "#0E1318",
    "bg_card": "rgba(22, 28, 36, 0.72)",
    "border_glow": "rgba(45, 212, 191, 0.25)",
    "cyan": "#2DD4BF",
    "emerald": "#10B981",
    "amber": "#F59E0B",
    "crimson": "#EF4444",
    "text_primary": "#F1F5F9",
    "text_muted": "#94A3B8",
}

# BGR colors for OpenCV HUD rendering
BGR_EMERALD: Tuple[int, int, int] = (129, 185, 16)
BGR_AMBER: Tuple[int, int, int] = (11, 158, 245)
BGR_CRIMSON: Tuple[int, int, int] = (68, 68, 239)
BGR_CYAN: Tuple[int, int, int] = (191, 212, 45)
BGR_TEXT: Tuple[int, int, int] = (249, 245, 241)
BGR_DARK_PANEL: Tuple[int, int, int] = (24, 19, 14)
