"""Winter's segment-mass Inverse-Dynamics joint torque & thermal-stress proxy."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

from config import (
    DEFAULT_BODY_MASS_KG,
    GRAVITY,
    STRESS_HIGH_THRESHOLD,
    STRESS_LOW_THRESHOLD,
    WINTER_SEGMENTS,
    SegmentParams,
)


@dataclass
class JointTorqueResult:
    """Normalized [0, 1] mechanical joint stress and estimated torque (N*m)."""

    torque_nm: Dict[str, float]
    stress_norm: Dict[str, float]
    landmark_stress: Dict[int, float]
    peak_stress: float
    stress_zone: str  # "EMERALD", "AMBER", or "CRIMSON"


def stress_zone_label(stress: float) -> str:
    """Classify normalized stress [0, 1] into Emerald / Amber / Crimson zones."""
    if stress < STRESS_LOW_THRESHOLD:
        return "EMERALD"
    if stress <= STRESS_HIGH_THRESHOLD:
        return "AMBER"
    return "CRIMSON"


class InverseDynamicsTorqueProxy:
    """Estimates normalized joint stress via Winter's anthropometric segment model.

    tau_j(t) ~= I_j * |alpha_j(t)| + || r_j x (m_j * g) ||
    """

    def __init__(self, body_mass_kg: float = DEFAULT_BODY_MASS_KG) -> None:
        self.body_mass_kg = float(body_mass_kg)
        self._g_vec = np.array([0.0, GRAVITY, 0.0], dtype=np.float64)

    def _segment_torque(
        self,
        proximal_3d: np.ndarray,
        distal_3d: np.ndarray,
        seg: SegmentParams,
        alpha_rad_s2: float,
    ) -> Tuple[float, float]:
        seg_vec = distal_3d - proximal_3d
        seg_len = float(np.linalg.norm(seg_vec))
        if seg_len < 0.05 or seg_len > 1.2:
            seg_len = seg.typical_length_m

        m_seg = self.body_mass_kg * seg.mass_fraction
        r_com_mag = seg.com_proximal_ratio * seg_len
        r_vec = seg.com_proximal_ratio * seg_vec

        # Parallel-axis moment of inertia about proximal joint: I = m * ((k*L)^2 + r_com^2)
        k_g = seg.gyration_radius_ratio * seg_len
        inertia_j = m_seg * (k_g ** 2 + r_com_mag ** 2)

        inertial_torque = inertia_j * abs(alpha_rad_s2)
        gravitational_torque = float(np.linalg.norm(np.cross(r_vec, m_seg * self._g_vec)))
        total_torque = inertial_torque + gravitational_torque
        norm_stress = float(np.clip(total_torque / max(seg.max_reference_torque_nm, 1.0), 0.0, 1.0))
        return total_torque, norm_stress

    def estimate(
        self,
        world_pts: np.ndarray,
        joint_alpha_deg_s2: Dict[str, float] | None = None,
    ) -> JointTorqueResult:
        """Compute instantaneous normalized joint stress across major joints."""
        alpha_map = joint_alpha_deg_s2 or {}

        def alpha_rad(key: str) -> float:
            return math.radians(float(alpha_map.get(key, 0.0)))

        # Knee torque driven by shank + thigh inertial/gravitational moment
        lk_tau, lk_s = self._segment_torque(
            world_pts[25], world_pts[27], WINTER_SEGMENTS["shank"], alpha_rad("left_knee")
        )
        rk_tau, rk_s = self._segment_torque(
            world_pts[26], world_pts[28], WINTER_SEGMENTS["shank"], alpha_rad("right_knee")
        )

        # Hip torque driven by thigh + trunk load
        lh_tau, lh_s = self._segment_torque(
            world_pts[23], world_pts[25], WINTER_SEGMENTS["thigh"], alpha_rad("left_hip")
        )
        rh_tau, rh_s = self._segment_torque(
            world_pts[24], world_pts[26], WINTER_SEGMENTS["thigh"], alpha_rad("right_hip")
        )

        # Lumbar / trunk torque from mid-hip to mid-shoulder
        mid_hip = 0.5 * (world_pts[23] + world_pts[24])
        mid_sh = 0.5 * (world_pts[11] + world_pts[12])
        lumbar_tau, lumbar_s = self._segment_torque(
            mid_hip, mid_sh, WINTER_SEGMENTS["trunk"], alpha_rad("trunk")
        )

        # Elbow & shoulder torque for push-ups / bicep curls
        le_tau, le_s = self._segment_torque(
            world_pts[13], world_pts[15], WINTER_SEGMENTS["forearm"], alpha_rad("left_elbow")
        )
        re_tau, re_s = self._segment_torque(
            world_pts[14], world_pts[16], WINTER_SEGMENTS["forearm"], alpha_rad("right_elbow")
        )
        ls_tau, ls_s = self._segment_torque(
            world_pts[11], world_pts[13], WINTER_SEGMENTS["upper_arm"], alpha_rad("left_shoulder")
        )
        rs_tau, rs_s = self._segment_torque(
            world_pts[12], world_pts[14], WINTER_SEGMENTS["upper_arm"], alpha_rad("right_shoulder")
        )

        torque_nm = {
            "left_knee": lk_tau,
            "right_knee": rk_tau,
            "left_hip": lh_tau,
            "right_hip": rh_tau,
            "lumbar": lumbar_tau,
            "left_elbow": le_tau,
            "right_elbow": re_tau,
            "left_shoulder": ls_tau,
            "right_shoulder": rs_tau,
        }
        stress_norm = {
            "left_knee": lk_s,
            "right_knee": rk_s,
            "left_hip": lh_s,
            "right_hip": rh_s,
            "lumbar": lumbar_s,
            "left_elbow": le_s,
            "right_elbow": re_s,
            "left_shoulder": ls_s,
            "right_shoulder": rs_s,
        }

        landmark_stress = {
            25: lk_s,
            26: rk_s,
            23: max(lh_s, lumbar_s * 0.85),
            24: max(rh_s, lumbar_s * 0.85),
            13: le_s,
            14: re_s,
            11: max(ls_s, lumbar_s * 0.65),
            12: max(rs_s, lumbar_s * 0.65),
            27: lk_s * 0.7,
            28: rk_s * 0.7,
            15: le_s * 0.6,
            16: re_s * 0.6,
        }
        peak_stress = float(max(stress_norm.values()))
        return JointTorqueResult(
            torque_nm=torque_nm,
            stress_norm=stress_norm,
            landmark_stress=landmark_stress,
            peak_stress=peak_stress,
            stress_zone=stress_zone_label(peak_stress),
        )
