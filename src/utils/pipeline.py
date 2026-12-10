"""Decoupled multi-threaded real-time inference pipeline for KineSense-AI."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from config import DEFAULT_BODY_MASS_KG, EXPORTS_DIR, SAMPLE_VIDEO_PATH
from src.acquisition.camera_stream import (
    ThreadedVideoStream,
    encode_browser_playable_video,
    ensure_sample_demo_video,
)
from src.acquisition.subject_lock import SubjectLockGate, SubjectROI
from src.analytics.aqa_engine import AQAAssessment, NeuroSymbolicAQAEngine, compute_bsi_pct
from src.analytics.fatigue_vbt import FatigueVBTTracker, RepTelemetry, VBTState
from src.analytics.rppg_pos import ContactlessRPPGMonitor, RPPGResult
from src.coaching.audio_cues import NonBlockingAudioCoach
from src.kinematics.pose_3d import Pose3DEstimator, PoseFrameData
from src.kinematics.torque_proxy import InverseDynamicsTorqueProxy, JointTorqueResult
from src.utils.benchmark import LatencyProfiler
from src.visualization.hud_renderer import render_hud_frame

logger = logging.getLogger(__name__)


@dataclass
class EngineSnapshot:
    """Immutable UI-safe snapshot of latest frame and multi-modal telemetry."""

    frame_rgb: Optional[np.ndarray] = None
    mode: str = "Active Set"
    exercise_name: str = "Squat"
    source_label: str = "Sample Demo"
    stream_status: str = "Idle"
    fallback_notice: str = ""
    is_running: bool = False
    is_recording: bool = False
    recorded_frame_count: int = 0

    rep_count: int = 0
    phase: str = "IDLE"
    aqa_score: float = 100.0
    vl_pct: float = 0.0
    bsi_pct: float = 0.0
    dtw_drift_deg: float = 0.0
    rppg_bpm: float = 0.0
    hrr_delta_bpm: float = 0.0
    readiness_score: float = 90.0
    peak_joint_stress: float = 0.0
    stress_zone: str = "EMERALD"
    fatigue_alert: str = "OPTIMAL"
    alert_reason: str = "Baseline readiness nominal."
    faults: List[str] = field(default_factory=list)

    latency_ms: float = 0.0
    kinematic_ms: float = 0.0
    fps: float = 30.0
    subject_lock_status: str = ""
    pose_status: str = ""
    face_status: str = ""

    vbt_state: Optional[VBTState] = None
    rppg_result: Optional[RPPGResult] = None
    current_skeleton_3d: Optional[np.ndarray] = None
    golden_skeleton_3d: Optional[np.ndarray] = None
    completed_reps: List[RepTelemetry] = field(default_factory=list)
    aqa_backend: str = "neuro-symbolic-rules"

    def to_telemetry_dict(self) -> Dict[str, Any]:
        """Build JSON-serializable summary dict for coaching & PDF export."""
        return {
            "exercise": self.exercise_name,
            "mode": self.mode,
            "rep_count": self.rep_count,
            "aqa_score": self.aqa_score,
            "vl_pct": round(self.vl_pct, 2),
            "bsi_pct": round(self.bsi_pct, 2),
            "dtw_drift_deg": round(self.dtw_drift_deg, 2),
            "rppg_bpm": self.rppg_bpm,
            "hrr_delta_bpm": self.hrr_delta_bpm,
            "readiness_score": self.readiness_score,
            "peak_joint_stress": round(self.peak_joint_stress, 3),
            "fatigue_alert": self.fatigue_alert,
            "faults": list(self.faults),
            "latency_ms": self.latency_ms,
            "kinematic_ms": self.kinematic_ms,
            "fps": self.fps,
            "aqa_backend": self.aqa_backend,
        }


class KineSenseEngine:
    """Thread-safe real-time multi-modal orchestration engine."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._worker: Optional[threading.Thread] = None

        self.mode: str = "Active Set"
        self.exercise_name: str = "Squat"
        self.yolo_enabled: bool = True
        self.audio_enabled: bool = False
        self.body_mass_kg: float = DEFAULT_BODY_MASS_KG

        self.stream: Optional[ThreadedVideoStream] = None
        self.subject_lock = SubjectLockGate(enabled=True)
        self.pose_estimator = Pose3DEstimator()
        self.torque_proxy = InverseDynamicsTorqueProxy(body_mass_kg=self.body_mass_kg)
        self.vbt_tracker = FatigueVBTTracker(exercise_name=self.exercise_name)
        self.aqa_engine = NeuroSymbolicAQAEngine()
        self.rppg_monitor = ContactlessRPPGMonitor()
        self.audio_coach = NonBlockingAudioCoach(enabled=False)
        self.profiler = LatencyProfiler(window=60)

        self._snapshot = EngineSnapshot(
            subject_lock_status=self.subject_lock.status_message,
            pose_status=self.pose_estimator.status_message,
            face_status=self.rppg_monitor.status_message,
            aqa_backend=self.aqa_engine.backend_label,
        )

        self._recording: bool = False
        self._recorded_frames_bgr: List[np.ndarray] = []
        self._last_alert_spoken: str = "OPTIMAL"
        self._last_frame_idx: int = -1

    def configure(
        self,
        mode: Optional[str] = None,
        exercise_name: Optional[str] = None,
        yolo_enabled: Optional[bool] = None,
        audio_enabled: Optional[bool] = None,
        body_mass_kg: Optional[float] = None,
    ) -> None:
        """Update runtime parameters safely without restarting capture."""
        with self._lock:
            if mode is not None and mode != self.mode:
                self.mode = mode
                if mode != "Active Set":
                    self.rppg_monitor.reset()

            if exercise_name is not None and exercise_name != self.exercise_name:
                self.exercise_name = exercise_name
                self.vbt_tracker.reset(exercise_name)
                self.pose_estimator.reset_filters()

            if yolo_enabled is not None:
                self.yolo_enabled = yolo_enabled
                self.subject_lock.enabled = yolo_enabled

            if audio_enabled is not None:
                self.audio_enabled = audio_enabled
                self.audio_coach.enabled = audio_enabled

            if body_mass_kg is not None:
                self.body_mass_kg = float(body_mass_kg)
                self.torque_proxy.body_mass_kg = float(body_mass_kg)

    def start_source(self, source: int | str | Path) -> Tuple[bool, str]:
        """Start or switch video source with automatic sample-video fallback."""
        self.stop_stream()
        fallback_notice = ""

        stream = ThreadedVideoStream(source=source)
        ok, status = stream.start()
        if not ok and isinstance(source, int):
            sample_path = ensure_sample_demo_video(SAMPLE_VIDEO_PATH)
            fallback_notice = (
                f"Webcam {source} unavailable ({status}). Automatically switched to bundled demo video."
            )
            stream = ThreadedVideoStream(source=sample_path)
            ok, status = stream.start()

        if not ok:
            with self._lock:
                self._snapshot.is_running = False
                self._snapshot.stream_status = status
                self._snapshot.fallback_notice = fallback_notice
            return False, status

        self.stream = stream
        self._last_frame_idx = -1
        self.vbt_tracker.reset(self.exercise_name)
        self.pose_estimator.reset_filters()
        self.rppg_monitor.reset()
        self.subject_lock.reset()

        with self._lock:
            self._snapshot.is_running = True
            self._snapshot.stream_status = status
            self._snapshot.fallback_notice = fallback_notice

        self._stop_event.clear()
        self._worker = threading.Thread(target=self._inference_loop, daemon=True)
        self._worker.start()
        return True, status

    def reset_session(self) -> None:
        """Reset repetition FSM, VBT baseline, filters, and rPPG buffer."""
        with self._lock:
            self.vbt_tracker.reset(self.exercise_name)
            self.pose_estimator.reset_filters()
            self.rppg_monitor.reset()
            self.subject_lock.reset()
            self._last_alert_spoken = "OPTIMAL"

    def set_recording(self, enabled: bool) -> None:
        """Enable or disable annotated frame buffering for H.264 export."""
        with self._lock:
            if enabled and not self._recording:
                self._recorded_frames_bgr = []
            self._recording = enabled

    def export_recorded_video(self) -> Tuple[Optional[Path], bool, str]:
        """Encode recorded annotated frames into a browser-playable H.264 MP4."""
        with self._lock:
            frames = list(self._recorded_frames_bgr)
        if not frames:
            return None, False, "No recorded frames buffered yet. Enable Recording first."
        out_path = EXPORTS_DIR / f"KineSense_Annotated_{int(time.time())}.mp4"
        path, ok, msg = encode_browser_playable_video(frames, out_path, fps=30.0)
        return (path if ok else None), ok, msg

    def get_snapshot(self) -> EngineSnapshot:
        """Return latest UI-safe telemetry snapshot."""
        with self._lock:
            return self._snapshot

    def _inference_loop(self) -> None:
        last_rppg: Optional[RPPGResult] = None
        last_vbt: Optional[VBTState] = None
        last_aqa: Optional[AQAAssessment] = None
        last_torque: Optional[JointTorqueResult] = None

        while not self._stop_event.is_set() and self.stream is not None:
            pkt = self.stream.read(timeout_s=0.05)
            if pkt is None or pkt.frame_index == self._last_frame_idx:
                time.sleep(0.005)
                continue
            self._last_frame_idx = pkt.frame_index

            t_frame_start = time.perf_counter()
            frame_bgr = pkt.frame_bgr

            with self._lock:
                mode = self.mode
                exercise = self.exercise_name

            # 1. Subject Lock Gate
            t0 = time.perf_counter()
            crop_bgr, roi = self.subject_lock.update(frame_bgr)
            subject_lock_ms = (time.perf_counter() - t0) * 1000.0

            pose_3d_ms = 0.0
            analytics_ms = 0.0
            pose_data: Optional[PoseFrameData] = None

            if mode == "Active Set":
                # 2. 3D World Pose + One-Euro Filter
                t1 = time.perf_counter()
                pose_data = self.pose_estimator.process(
                    crop_bgr, roi.padded_box, pkt.timestamp_s, exercise_name=exercise
                )
                pose_3d_ms = (time.perf_counter() - t1) * 1000.0

                # 3. Torque Proxy + VBT FSM + Neuro-Symbolic AQA
                t2 = time.perf_counter()
                if pose_data.detected:
                    bsi_pct = compute_bsi_pct(pose_data.primary_left_deg, pose_data.primary_right_deg)
                    last_vbt, rep_completed = self.vbt_tracker.update(
                        angle_deg=pose_data.primary_mean_deg,
                        timestamp_s=pkt.timestamp_s,
                        bsi_pct=bsi_pct,
                        trunk_lean_deg=pose_data.trunk_lean_deg,
                        skeleton_3d=pose_data.landmarks_3d_world,
                    )
                    alpha_map = {
                        "left_knee": last_vbt.current_alpha_deg_s2,
                        "right_knee": last_vbt.current_alpha_deg_s2,
                        "left_elbow": last_vbt.current_alpha_deg_s2,
                        "right_elbow": last_vbt.current_alpha_deg_s2,
                    }
                    last_torque = self.torque_proxy.estimate(
                        pose_data.landmarks_3d_world, alpha_map
                    )
                    latest_rep = (
                        last_vbt.completed_reps[-1] if last_vbt.completed_reps else None
                    )
                    hrr_val = last_rppg.hrr_delta_bpm if last_rppg else 0.0
                    bpm_val = last_rppg.bpm if last_rppg else 0.0
                    last_aqa = self.aqa_engine.evaluate_live_frame(
                        exercise_name=exercise,
                        theta_left=pose_data.primary_left_deg,
                        theta_right=pose_data.primary_right_deg,
                        trunk_lean_deg=pose_data.trunk_lean_deg,
                        vl_pct=last_vbt.vl_pct,
                        latest_rep=latest_rep,
                        hrr_delta_bpm=hrr_val,
                        live_bpm=bpm_val,
                    )

                    if rep_completed is not None and self.audio_enabled:
                        if rep_completed.fatigue_alert == "CRITICAL":
                            self.audio_coach.speak(
                                f"Critical fatigue. Velocity loss {rep_completed.vl_pct:.0f} percent. End set.",
                                force=True,
                            )
                        elif rep_completed.fatigue_alert == "WARNING":
                            self.audio_coach.speak(
                                f"Warning. Velocity loss {rep_completed.vl_pct:.0f} percent."
                            )
                        else:
                            self.audio_coach.speak(f"Rep {rep_completed.rep_index}")
                analytics_ms = (time.perf_counter() - t2) * 1000.0
            else:
                # Inter-Set Recovery / rPPG Mode
                t1 = time.perf_counter()
                last_rppg = self.rppg_monitor.update(
                    crop_bgr, pkt.timestamp_s, measured_fps=pkt.measured_fps
                )
                analytics_ms = (time.perf_counter() - t1) * 1000.0

            # 4. HUD Render
            t3 = time.perf_counter()
            bsi_val = last_aqa.bsi_pct if last_aqa else 0.0
            aqa_val = last_aqa.aqa_score if last_aqa else 100.0
            prev_summary = self.profiler.summary()
            hud_bgr = render_hud_frame(
                frame_bgr=frame_bgr,
                mode=mode,
                exercise_name=exercise,
                roi=roi,
                pose=pose_data,
                torque=last_torque,
                vbt=last_vbt,
                rppg=last_rppg,
                bsi_pct=bsi_val,
                aqa_score=aqa_val,
                latency_ms=prev_summary["mean_kinematic_ms"],
                fps=pkt.measured_fps,
            )
            render_ms = (time.perf_counter() - t3) * 1000.0
            total_ms = (time.perf_counter() - t_frame_start) * 1000.0
            breakdown = self.profiler.record(
                subject_lock_ms, pose_3d_ms, analytics_ms, render_ms, total_ms
            )
            hud_rgb = cv2.cvtColor(hud_bgr, cv2.COLOR_BGR2RGB)

            with self._lock:
                if self._recording and len(self._recorded_frames_bgr) < 900:
                    self._recorded_frames_bgr.append(hud_bgr)

                self._snapshot = EngineSnapshot(
                    frame_rgb=hud_rgb,
                    mode=mode,
                    exercise_name=exercise,
                    source_label=pkt.source_label,
                    stream_status=self.stream.status_message if self.stream else "",
                    fallback_notice=self._snapshot.fallback_notice,
                    is_running=True,
                    is_recording=self._recording,
                    recorded_frame_count=len(self._recorded_frames_bgr),
                    rep_count=last_vbt.rep_count if last_vbt else 0,
                    phase=last_vbt.phase if last_vbt else "IDLE",
                    aqa_score=aqa_val,
                    vl_pct=last_vbt.vl_pct if last_vbt else 0.0,
                    bsi_pct=bsi_val,
                    dtw_drift_deg=last_vbt.dtw_drift_deg if last_vbt else 0.0,
                    rppg_bpm=last_rppg.bpm if last_rppg else 0.0,
                    hrr_delta_bpm=last_rppg.hrr_delta_bpm if last_rppg else 0.0,
                    readiness_score=last_aqa.readiness_score if last_aqa else 90.0,
                    peak_joint_stress=last_torque.peak_stress if last_torque else 0.0,
                    stress_zone=last_torque.stress_zone if last_torque else "EMERALD",
                    fatigue_alert=last_vbt.fatigue_alert if last_vbt else "OPTIMAL",
                    alert_reason=last_vbt.alert_reason if last_vbt else "Baseline readiness nominal.",
                    faults=list(last_aqa.faults) if last_aqa else [],
                    latency_ms=round(breakdown.pose_3d_ms + breakdown.analytics_ms, 2),
                    kinematic_ms=round(breakdown.pose_3d_ms + breakdown.analytics_ms, 2),
                    fps=round(pkt.measured_fps, 1),
                    subject_lock_status=self.subject_lock.status_message,
                    pose_status=self.pose_estimator.status_message,
                    face_status=self.rppg_monitor.status_message,
                    vbt_state=last_vbt,
                    rppg_result=last_rppg,
                    current_skeleton_3d=(
                        pose_data.landmarks_3d_world.copy()
                        if (pose_data is not None and pose_data.detected)
                        else (last_vbt.latest_rep_skeleton_3d if last_vbt else None)
                    ),
                    golden_skeleton_3d=last_vbt.rep1_skeleton_3d if last_vbt else None,
                    completed_reps=list(last_vbt.completed_reps) if last_vbt else [],
                    aqa_backend=self.aqa_engine.backend_label,
                )

    def stop_stream(self) -> None:
        """Stop inference thread and release video capture cleanly."""
        self._stop_event.set()
        if self._worker is not None and self._worker.is_alive():
            self._worker.join(timeout=1.5)
        self._worker = None
        if self.stream is not None:
            self.stream.stop()
            self.stream = None
        with self._lock:
            self._snapshot.is_running = False

    def shutdown(self) -> None:
        """Full resource cleanup."""
        self.stop_stream()
        self.pose_estimator.close()
        self.rppg_monitor.close()
        self.audio_coach.stop()
