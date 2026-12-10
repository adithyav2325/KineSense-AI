"""Repetition FSM, Velocity-Based Training (VBT) fatigue, and DTW drift analytics."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from config import (
    DTW_DRIFT_CRITICAL,
    DTW_DRIFT_WARNING,
    EXERCISE_SPECS,
    VL_CRITICAL_PCT,
    VL_WARNING_PCT,
    ExerciseSpec,
)
from src.kinematics.filters import compute_kinematic_derivatives, normalized_jerk_score


@dataclass
class RepTelemetry:
    """Complete biomechanical summary for one completed repetition."""

    rep_index: int
    exercise_name: str
    duration_s: float
    rom_deg: float
    min_angle_deg: float
    max_angle_deg: float
    peak_concentric_vel_deg_s: float
    mean_concentric_vel_deg_s: float
    peak_accel_deg_s2: float
    normalized_jerk: float
    vl_pct: float
    dtw_drift_deg: float
    mean_bsi_pct: float
    mean_trunk_lean_deg: float
    fatigue_alert: str  # "OPTIMAL", "WARNING", "CRITICAL"
    angle_trace: List[float] = field(default_factory=list)
    omega_trace: List[float] = field(default_factory=list)
    golden_skeleton_3d: Optional[np.ndarray] = None  # (33, 3) at bottom/peak flexion


@dataclass
class VBTState:
    """Live frame-by-frame VBT and FSM telemetry snapshot."""

    rep_count: int
    phase: str  # "IDLE", "ECCENTRIC", "BOTTOM", "CONCENTRIC"
    current_angle_deg: float
    current_omega_deg_s: float
    current_alpha_deg_s2: float
    current_jerk: float
    w_peak_1: float
    latest_w_peak: float
    vl_pct: float
    dtw_drift_deg: float
    fatigue_alert: str  # "OPTIMAL", "WARNING", "CRITICAL"
    alert_reason: str
    current_rep_angles: List[float]
    current_rep_omegas: List[float]
    rep1_angles: List[float]
    rep1_omegas: List[float]
    rep1_skeleton_3d: Optional[np.ndarray]
    latest_rep_skeleton_3d: Optional[np.ndarray]
    completed_reps: List[RepTelemetry]


def compute_dtw_distance(seq_a: np.ndarray, seq_b: np.ndarray) -> float:
    """Compute length-normalized Dynamic Time Warping distance (degrees) between 1D traces."""
    a = np.asarray(seq_a, dtype=np.float64)
    b = np.asarray(seq_b, dtype=np.float64)
    n, m = len(a), len(b)
    if n < 2 or m < 2:
        return 0.0

    # Resample long sequences to <= 60 points for guaranteed sub-millisecond speed
    if n > 60:
        a = np.interp(np.linspace(0, n - 1, 60), np.arange(n), a)
        n = 60
    if m > 60:
        b = np.interp(np.linspace(0, m - 1, 60), np.arange(m), b)
        m = 60

    dp = np.full((n + 1, m + 1), np.inf, dtype=np.float64)
    dp[0, 0] = 0.0
    for i in range(1, n + 1):
        ai = a[i - 1]
        for j in range(1, m + 1):
            cost = abs(ai - b[j - 1])
            dp[i, j] = cost + min(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])

    return float(dp[n, m] / max(n + m, 1) * 2.0)


class FatigueVBTTracker:
    """Finite-state machine repetition detector with VBT Velocity Loss and DTW drift."""

    def __init__(self, exercise_name: str = "Squat") -> None:
        self.exercise_name = exercise_name
        self.spec: ExerciseSpec = EXERCISE_SPECS.get(exercise_name, EXERCISE_SPECS["Squat"])
        self.reset(exercise_name)

    def reset(self, exercise_name: Optional[str] = None) -> None:
        """Reset all set telemetry and rep buffers."""
        if exercise_name is not None:
            self.exercise_name = exercise_name
            self.spec = EXERCISE_SPECS.get(exercise_name, EXERCISE_SPECS["Squat"])

        self.phase: str = "IDLE"
        self.rep_count: int = 0
        self.completed_reps: List[RepTelemetry] = []

        self.w_peak_1: float = 0.0
        self.latest_w_peak: float = 0.0
        self.vl_pct: float = 0.0
        self.dtw_drift_deg: float = 0.0
        self.fatigue_alert: str = "OPTIMAL"
        self.alert_reason: str = "Baseline readiness nominal."

        self._rep1_angles: List[float] = []
        self._rep1_omegas: List[float] = []
        self._rep1_skeleton_3d: Optional[np.ndarray] = None
        self._latest_rep_skeleton_3d: Optional[np.ndarray] = None

        # Active rolling buffer for real-time Savitzky-Golay derivatives
        self._live_angles: List[float] = []
        self._live_times: List[float] = []

        # Active rep buffer
        self._rep_angles: List[float] = []
        self._rep_times: List[float] = []
        self._rep_bsis: List[float] = []
        self._rep_trunks: List[float] = []
        self._rep_skeletons: List[Optional[np.ndarray]] = []
        self._rep_start_time: Optional[float] = None
        self._bottom_angle: float = self.spec.standing_angle_deg
        self._concentric_start_idx: int = 0

    def update(
        self,
        angle_deg: float,
        timestamp_s: float,
        bsi_pct: float = 0.0,
        trunk_lean_deg: float = 0.0,
        skeleton_3d: Optional[np.ndarray] = None,
    ) -> Tuple[VBTState, Optional[RepTelemetry]]:
        """Process one kinematic frame and advance the Repetition FSM."""
        self._live_angles.append(float(angle_deg))
        self._live_times.append(float(timestamp_s))
        if len(self._live_angles) > 240:
            self._live_angles.pop(0)
            self._live_times.pop(0)

        dt_est = 1.0 / 30.0
        if len(self._live_times) >= 2:
            dt_est = max(
                (self._live_times[-1] - self._live_times[0]) / max(len(self._live_times) - 1, 1),
                1e-3,
            )

        theta_s, omega_s, alpha_s, jerk_s = compute_kinematic_derivatives(
            self._live_angles, dt_est
        )
        cur_theta = float(theta_s[-1])
        cur_omega = float(omega_s[-1])
        cur_alpha = float(alpha_s[-1])
        cur_jerk = float(jerk_s[-1])

        completed_rep: Optional[RepTelemetry] = None
        spec = self.spec

        if self.phase == "IDLE":
            if cur_theta <= spec.eccentric_enter_deg:
                self.phase = "ECCENTRIC"
                self._rep_start_time = timestamp_s
                self._rep_angles = [cur_theta]
                self._rep_times = [timestamp_s]
                self._rep_bsis = [bsi_pct]
                self._rep_trunks = [trunk_lean_deg]
                self._rep_skeletons = [None if skeleton_3d is None else skeleton_3d.copy()]
                self._bottom_angle = cur_theta
                self._concentric_start_idx = 0

        elif self.phase in ("ECCENTRIC", "BOTTOM", "CONCENTRIC"):
            self._rep_angles.append(cur_theta)
            self._rep_times.append(timestamp_s)
            self._rep_bsis.append(bsi_pct)
            self._rep_trunks.append(trunk_lean_deg)
            self._rep_skeletons.append(None if skeleton_3d is None else skeleton_3d.copy())

            if cur_theta < self._bottom_angle:
                self._bottom_angle = cur_theta
                self._concentric_start_idx = len(self._rep_angles) - 1

            if self.phase == "ECCENTRIC" and cur_theta <= spec.bottom_peak_deg:
                self.phase = "BOTTOM"
            elif self.phase == "BOTTOM" and cur_omega > 8.0:
                self.phase = "CONCENTRIC"
            elif self.phase == "ECCENTRIC" and (cur_theta - self._bottom_angle) > 10.0 and cur_omega > 12.0:
                # Handles partial/shallow reps cleanly
                self.phase = "CONCENTRIC"

            # Check rep completion
            if self.phase in ("BOTTOM", "CONCENTRIC") and cur_theta >= spec.concentric_exit_deg:
                duration_s = float(timestamp_s - (self._rep_start_time or timestamp_s))
                max_ang = float(max(self._rep_angles))
                min_ang = float(min(self._rep_angles))
                rom = max_ang - min_ang
                if rom >= spec.min_rom_deg and spec.min_rep_duration_s <= duration_s <= spec.max_rep_duration_s:
                    completed_rep = self._finalize_rep(duration_s, rom, min_ang, max_ang)
                self.phase = "IDLE"
            elif self._rep_start_time is not None and (timestamp_s - self._rep_start_time) > spec.max_rep_duration_s:
                self.phase = "IDLE"

        # Build live rep phase-portrait arrays
        if self.phase != "IDLE" and len(self._rep_angles) >= 2:
            rep_dt = max(
                (self._rep_times[-1] - self._rep_times[0]) / max(len(self._rep_times) - 1, 1),
                1e-3,
            )
            r_th, r_om, _, _ = compute_kinematic_derivatives(self._rep_angles, rep_dt)
            cur_rep_angles = r_th.tolist()
            cur_rep_omegas = r_om.tolist()
        elif self.completed_reps:
            cur_rep_angles = list(self.completed_reps[-1].angle_trace)
            cur_rep_omegas = list(self.completed_reps[-1].omega_trace)
        else:
            cur_rep_angles = list(theta_s[-60:])
            cur_rep_omegas = list(omega_s[-60:])

        state = VBTState(
            rep_count=self.rep_count,
            phase=self.phase,
            current_angle_deg=cur_theta,
            current_omega_deg_s=cur_omega,
            current_alpha_deg_s2=cur_alpha,
            current_jerk=cur_jerk,
            w_peak_1=self.w_peak_1,
            latest_w_peak=self.latest_w_peak,
            vl_pct=self.vl_pct,
            dtw_drift_deg=self.dtw_drift_deg,
            fatigue_alert=self.fatigue_alert,
            alert_reason=self.alert_reason,
            current_rep_angles=cur_rep_angles,
            current_rep_omegas=cur_rep_omegas,
            rep1_angles=list(self._rep1_angles),
            rep1_omegas=list(self._rep1_omegas),
            rep1_skeleton_3d=self._rep1_skeleton_3d,
            latest_rep_skeleton_3d=self._latest_rep_skeleton_3d,
            completed_reps=list(self.completed_reps),
        )
        return state, completed_rep

    def _finalize_rep(
        self,
        duration_s: float,
        rom_deg: float,
        min_angle_deg: float,
        max_angle_deg: float,
    ) -> RepTelemetry:
        n = len(self._rep_angles)
        dt = max(duration_s / max(n - 1, 1), 1e-3)
        th_s, om_s, al_s, jk_s = compute_kinematic_derivatives(self._rep_angles, dt)

        conc_start = min(max(self._concentric_start_idx, 0), max(n - 2, 0))
        conc_omegas = om_s[conc_start:]
        pos_conc = conc_omegas[conc_omegas > 0.0]
        if len(pos_conc) > 0:
            w_peak = float(np.max(pos_conc))
            w_mean = float(np.mean(pos_conc))
        else:
            w_peak = float(np.max(np.abs(conc_omegas))) if len(conc_omegas) > 0 else 0.0
            w_mean = float(np.mean(np.abs(conc_omegas))) if len(conc_omegas) > 0 else 0.0

        peak_accel = float(np.max(np.abs(al_s))) if len(al_s) > 0 else 0.0
        nj_score = normalized_jerk_score(jk_s, duration_s, rom_deg)

        self.rep_count += 1
        bottom_skel = self._rep_skeletons[conc_start] if conc_start < len(self._rep_skeletons) else None
        if bottom_skel is not None:
            self._latest_rep_skeleton_3d = bottom_skel.copy()

        if self.rep_count == 1:
            self.w_peak_1 = max(w_peak, 1e-5)
            self._rep1_angles = th_s.tolist()
            self._rep1_omegas = om_s.tolist()
            if bottom_skel is not None:
                self._rep1_skeleton_3d = bottom_skel.copy()
            vl_pct = 0.0
            dtw_drift = 0.0
        else:
            vl_pct = ((self.w_peak_1 - w_peak) / max(self.w_peak_1, 1e-5)) * 100.0
            dtw_drift = compute_dtw_distance(np.asarray(self._rep1_angles), th_s)

        self.latest_w_peak = w_peak
        self.vl_pct = float(vl_pct)
        self.dtw_drift_deg = float(dtw_drift)

        if vl_pct >= VL_CRITICAL_PCT or dtw_drift >= DTW_DRIFT_CRITICAL:
            alert = "CRITICAL"
            reasons = []
            if vl_pct >= VL_CRITICAL_PCT:
                reasons.append(f"VL={vl_pct:.1f}% >= {VL_CRITICAL_PCT:.0f}%")
            if dtw_drift >= DTW_DRIFT_CRITICAL:
                reasons.append(f"DTW drift={dtw_drift:.1f}deg")
            self.alert_reason = "Mechanical Failure Risk: " + " & ".join(reasons)
        elif vl_pct >= VL_WARNING_PCT or dtw_drift >= DTW_DRIFT_WARNING:
            alert = "WARNING"
            self.alert_reason = f"Predictive Fatigue Warning: VL={vl_pct:.1f}%, DTW={dtw_drift:.1f}deg"
        else:
            alert = "OPTIMAL"
            self.alert_reason = f"Velocity preserved (VL={vl_pct:.1f}%)."
        self.fatigue_alert = alert

        rep = RepTelemetry(
            rep_index=self.rep_count,
            exercise_name=self.exercise_name,
            duration_s=duration_s,
            rom_deg=rom_deg,
            min_angle_deg=min_angle_deg,
            max_angle_deg=max_angle_deg,
            peak_concentric_vel_deg_s=w_peak,
            mean_concentric_vel_deg_s=w_mean,
            peak_accel_deg_s2=peak_accel,
            normalized_jerk=nj_score,
            vl_pct=float(vl_pct),
            dtw_drift_deg=float(dtw_drift),
            mean_bsi_pct=float(np.mean(self._rep_bsis)) if self._rep_bsis else 0.0,
            mean_trunk_lean_deg=float(np.mean(self._rep_trunks)) if self._rep_trunks else 0.0,
            fatigue_alert=alert,
            angle_trace=th_s.tolist(),
            omega_trace=om_s.tolist(),
            golden_skeleton_3d=None if bottom_skel is None else bottom_skel.copy(),
        )
        self.completed_reps.append(rep)
        return rep
