"""OpenCV Thermal-Stress Skeleton & Tactical Command HUD Overlay Renderer."""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from config import (
    BGR_AMBER,
    BGR_CRIMSON,
    BGR_CYAN,
    BGR_DARK_PANEL,
    BGR_EMERALD,
    BGR_TEXT,
    STRESS_HIGH_THRESHOLD,
    STRESS_LOW_THRESHOLD,
)
from src.acquisition.subject_lock import SubjectROI
from src.analytics.fatigue_vbt import VBTState
from src.analytics.rppg_pos import RPPGResult
from src.kinematics.pose_3d import POSE_CONNECTIONS, PoseFrameData
from src.kinematics.torque_proxy import JointTorqueResult


def stress_to_bgr(stress: float) -> tuple[int, int, int]:
    """Map normalized joint stress [0, 1] to Emerald -> Amber -> Crimson BGR."""
    if stress < STRESS_LOW_THRESHOLD:
        return BGR_EMERALD
    if stress <= STRESS_HIGH_THRESHOLD:
        return BGR_AMBER
    return BGR_CRIMSON


def render_hud_frame(
    frame_bgr: np.ndarray,
    mode: str,
    exercise_name: str,
    roi: Optional[SubjectROI],
    pose: Optional[PoseFrameData],
    torque: Optional[JointTorqueResult],
    vbt: Optional[VBTState],
    rppg: Optional[RPPGResult],
    bsi_pct: float,
    aqa_score: float,
    latency_ms: float,
    fps: float,
) -> np.ndarray:
    """Render thermal-stress skeleton, subject-lock gate, and translucent telemetry HUD."""
    canvas = frame_bgr.copy()
    h, w = canvas.shape[:2]

    # 1. Subject Lock Gate bounding box
    if roi is not None and not roi.fallback_full_frame:
        x1, y1, x2, y2 = roi.raw_box
        cv2.rectangle(canvas, (x1, y1), (x2, y2), BGR_CYAN, 2, cv2.LINE_AA)
        lock_label = f"SUBJECT LOCK ({roi.confidence:.2f})"
        if roi.bystanders_rejected > 0:
            lock_label += f" | -{roi.bystanders_rejected} BYSTANDER"
        cv2.putText(
            canvas,
            lock_label,
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            BGR_CYAN,
            1,
            cv2.LINE_AA,
        )

    # 2. Active Set: Thermal-Stress Skeleton
    if mode == "Active Set" and pose is not None and pose.detected:
        pts_2d = pose.landmarks_2d_px
        vis = pose.visibility
        lm_stress = torque.landmark_stress if torque is not None else {}

        # Draw limb segments colored by worst endpoint stress
        for i_a, i_b in POSE_CONNECTIONS:
            if vis[i_a] < 0.25 or vis[i_b] < 0.25:
                continue
            pa = (int(pts_2d[i_a, 0]), int(pts_2d[i_a, 1]))
            pb = (int(pts_2d[i_b, 0]), int(pts_2d[i_b, 1]))
            seg_stress = max(lm_stress.get(i_a, 0.2), lm_stress.get(i_b, 0.2))
            color = stress_to_bgr(seg_stress)
            cv2.line(canvas, pa, pb, color, 4, cv2.LINE_AA)

        # Draw joints with glowing thermal ring
        for idx in (11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28):
            if vis[idx] < 0.25:
                continue
            pt = (int(pts_2d[idx, 0]), int(pts_2d[idx, 1]))
            j_stress = lm_stress.get(idx, 0.2)
            color = stress_to_bgr(j_stress)
            cv2.circle(canvas, pt, 8, color, -1, cv2.LINE_AA)
            cv2.circle(canvas, pt, 10, BGR_TEXT, 1, cv2.LINE_AA)

        # Joint angle badge near primary knee/elbow
        badge_idx = 25 if exercise_name in ("Squat", "Lunge") else 13
        if vis[badge_idx] >= 0.25 and vbt is not None:
            bx = int(pts_2d[badge_idx, 0]) + 14
            by = int(pts_2d[badge_idx, 1]) - 8
            cv2.putText(
                canvas,
                f"{vbt.current_angle_deg:.0f} deg",
                (min(bx, w - 95), max(24, by)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                BGR_CYAN,
                2,
                cv2.LINE_AA,
            )

    # 3. Inter-Set Recovery Mode: FaceMesh Skin ROIs + Pulse HUD
    if mode != "Active Set" and rppg is not None:
        for poly in rppg.roi_polygons:
            cv2.polylines(canvas, [poly], True, BGR_CYAN, 2, cv2.LINE_AA)
        pulse_color = BGR_EMERALD if rppg.face_detected else BGR_AMBER
        bpm_txt = f"rPPG BPM: {rppg.bpm:.1f}" if rppg.bpm > 0 else f"CALIBRATING ({rppg.buffer_fill_pct:.0f}%)"
        cv2.putText(
            canvas,
            bpm_txt,
            (18, h - 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            pulse_color,
            2,
            cv2.LINE_AA,
        )

    # 4. Top Translucent Glass Strip HUD
    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (w, 46), BGR_DARK_PANEL, -1)
    cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0, canvas)
    cv2.line(canvas, (0, 46), (w, 46), BGR_CYAN, 1)

    rep_cnt = vbt.rep_count if vbt else 0
    phase = vbt.phase if vbt else "IDLE"
    vl_pct = vbt.vl_pct if vbt else 0.0
    alert = vbt.fatigue_alert if vbt else "OPTIMAL"
    alert_bgr = (
        BGR_CRIMSON if alert == "CRITICAL" else (BGR_AMBER if alert == "WARNING" else BGR_EMERALD)
    )

    hud_left = f"KINESENSE-AI | {exercise_name.upper()} | {mode.upper()}"
    hud_mid = f"REPS: {rep_cnt} [{phase}] | VL: {vl_pct:.1f}% | BSI: {bsi_pct:.1f}% | AQA: {aqa_score:.0f}"
    hud_right = f"{fps:.1f} FPS | {latency_ms:.1f} ms"

    cv2.putText(canvas, hud_left, (12, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, BGR_CYAN, 1, cv2.LINE_AA)
    cv2.putText(canvas, hud_mid, (12, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.48, alert_bgr, 1, cv2.LINE_AA)
    cv2.putText(
        canvas,
        hud_right,
        (max(12, w - 185), 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        BGR_TEXT,
        1,
        cv2.LINE_AA,
    )

    if alert in ("WARNING", "CRITICAL") and mode == "Active Set":
        banner_txt = (
            "CRITICAL: MECHANICAL FAILURE RISK - END SET"
            if alert == "CRITICAL"
            else "FATIGUE WARNING: VELOCITY LOSS >= 15%"
        )
        cv2.rectangle(canvas, (10, h - 42), (w - 10, h - 10), BGR_DARK_PANEL, -1)
        cv2.rectangle(canvas, (10, h - 42), (w - 10, h - 10), alert_bgr, 2)
        cv2.putText(
            canvas,
            banner_txt,
            (22, h - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            alert_bgr,
            2,
            cv2.LINE_AA,
        )

    return canvas
