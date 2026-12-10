"""Neuro-Symbolic Action Quality Assessment (AQA), BSI%, and Readiness Index."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from config import (
    AQA_ONNX_PATH,
    BSI_CRITICAL_PCT,
    BSI_WARNING_PCT,
    EXERCISE_SPECS,
    VL_CRITICAL_PCT,
)
from src.analytics.fatigue_vbt import RepTelemetry

logger = logging.getLogger(__name__)


def compute_bsi_pct(theta_left: float, theta_right: float) -> float:
    """Compute Bilateral Symmetry Index (%): |L - R| / (0.5*(L + R) + 1e-5) * 100."""
    return float(
        abs(theta_left - theta_right)
        / (0.5 * (theta_left + theta_right) + 1e-5)
        * 100.0
    )


def compute_readiness_score(
    aqa_score: float,
    vl_pct: float,
    bsi_pct: float,
    hrr_delta_bpm: float = 0.0,
    resting_or_live_bpm: float = 0.0,
) -> float:
    """Fuse AQA form score, VL%, BSI%, and rPPG HRR into Readiness Index (0-100)."""
    aqa_term = float(np.clip(aqa_score, 0.0, 100.0)) * 0.45
    vl_health = max(0.0, 100.0 - max(0.0, vl_pct) * (100.0 / max(VL_CRITICAL_PCT * 1.4, 1.0)))
    vl_term = vl_health * 0.25
    bsi_health = max(0.0, 100.0 - max(0.0, bsi_pct) * 3.5)
    bsi_term = bsi_health * 0.15

    # Cardio recovery term: reward rapid HRR drop or controlled sub-135 BPM recovery
    if resting_or_live_bpm > 0:
        hrr_bonus = min(100.0, 60.0 + hrr_delta_bpm * 2.5)
        if resting_or_live_bpm > 155.0:
            hrr_bonus -= (resting_or_live_bpm - 155.0) * 0.6
        cardio_term = float(np.clip(hrr_bonus, 20.0, 100.0)) * 0.15
    else:
        cardio_term = 80.0 * 0.15

    return float(np.clip(aqa_term + vl_term + bsi_term + cardio_term, 0.0, 100.0))


@dataclass
class AQAAssessment:
    """Neuro-symbolic quality evaluation and biomechanical fault diagnostics."""

    aqa_score: float
    bsi_pct: float
    readiness_score: float
    faults: List[str] = field(default_factory=list)
    sub_scores: Dict[str, float] = field(default_factory=dict)
    scorer_backend: str = "neuro-symbolic-rules"


class NeuroSymbolicAQAEngine:
    """Combines symbolic kinematic bounds with optional ONNX quality regression."""

    def __init__(self, onnx_path: Path = AQA_ONNX_PATH) -> None:
        self.onnx_path = onnx_path
        self._onnx_session = None
        self.backend_label = "neuro-symbolic-rules"
        self._try_load_onnx()

    def _try_load_onnx(self) -> None:
        if not self.onnx_path.exists():
            return
        try:
            import onnxruntime as ort  # type: ignore

            self._onnx_session = ort.InferenceSession(
                str(self.onnx_path),
                providers=["CPUExecutionProvider"],
            )
            self.backend_label = "onnx+symbolic-hybrid"
        except Exception as exc:  # noqa: BLE001
            logger.debug("Optional ONNX AQA model skipped (%s); using symbolic engine.", exc)

    def evaluate_live_frame(
        self,
        exercise_name: str,
        theta_left: float,
        theta_right: float,
        trunk_lean_deg: float,
        vl_pct: float,
        latest_rep: Optional[RepTelemetry],
        hrr_delta_bpm: float = 0.0,
        live_bpm: float = 0.0,
    ) -> AQAAssessment:
        """Compute instantaneous BSI% and AQA form + readiness estimate."""
        bsi = compute_bsi_pct(theta_left, theta_right)
        if latest_rep is not None:
            rep_eval = self.evaluate_completed_rep(
                latest_rep,
                hrr_delta_bpm=hrr_delta_bpm,
                live_bpm=live_bpm,
            )
            # Blend live symmetry & trunk stability into active score
            live_penalty = 0.0
            faults = list(rep_eval.faults)
            if bsi > BSI_CRITICAL_PCT:
                live_penalty += 12.0
                if "SEVERE_ASYMMETRY" not in faults:
                    faults.append("SEVERE_ASYMMETRY")
            elif bsi > BSI_WARNING_PCT:
                live_penalty += 5.0
                if "MILD_ASYMMETRY" not in faults:
                    faults.append("MILD_ASYMMETRY")
            if exercise_name in ("Squat", "Lunge") and trunk_lean_deg > 42.0:
                live_penalty += 8.0
                if "EXCESSIVE_TRUNK_LEAN" not in faults:
                    faults.append("EXCESSIVE_TRUNK_LEAN")

            score = float(np.clip(rep_eval.aqa_score - 0.35 * live_penalty, 0.0, 100.0))
            readiness = compute_readiness_score(score, vl_pct, bsi, hrr_delta_bpm, live_bpm)
            return AQAAssessment(
                aqa_score=round(score, 1),
                bsi_pct=round(bsi, 1),
                readiness_score=round(readiness, 1),
                faults=faults,
                sub_scores=rep_eval.sub_scores,
                scorer_backend=self.backend_label,
            )

        # Pre-rep 1 baseline frame scoring
        sym_score = float(np.clip(100.0 - bsi * 2.5, 40.0, 100.0))
        posture_penalty = max(0.0, trunk_lean_deg - 35.0) * 1.1 if exercise_name in ("Squat", "Lunge") else 0.0
        live_score = float(np.clip(sym_score - posture_penalty, 35.0, 100.0))
        faults = []
        if bsi > BSI_WARNING_PCT:
            faults.append("ASYMMETRY_DETECTED")
        if posture_penalty > 5.0:
            faults.append("EXCESSIVE_TRUNK_LEAN")

        readiness = compute_readiness_score(live_score, vl_pct, bsi, hrr_delta_bpm, live_bpm)
        return AQAAssessment(
            aqa_score=round(live_score, 1),
            bsi_pct=round(bsi, 1),
            readiness_score=round(readiness, 1),
            faults=faults,
            sub_scores={"symmetry": round(sym_score, 1)},
            scorer_backend=self.backend_label,
        )

    def evaluate_completed_rep(
        self,
        rep: RepTelemetry,
        hrr_delta_bpm: float = 0.0,
        live_bpm: float = 0.0,
    ) -> AQAAssessment:
        """Score a completed repetition across ROM, Symmetry, Stability, Smoothness, VBT."""
        spec = EXERCISE_SPECS.get(rep.exercise_name, EXERCISE_SPECS["Squat"])
        faults: List[str] = []

        # 1. ROM sub-score (0-100)
        rom_ratio = rep.rom_deg / max(spec.ideal_rom_deg, 1.0)
        rom_score = float(np.clip(rom_ratio * 100.0, 20.0, 100.0))
        if rep.rom_deg < spec.min_rom_deg * 1.1:
            faults.append("SHALLOW_ROM")

        # 2. Bilateral Symmetry sub-score (0-100)
        sym_score = float(np.clip(100.0 - rep.mean_bsi_pct * 2.8, 15.0, 100.0))
        if rep.mean_bsi_pct >= BSI_CRITICAL_PCT:
            faults.append("SEVERE_ASYMMETRY")
        elif rep.mean_bsi_pct >= BSI_WARNING_PCT:
            faults.append("MILD_ASYMMETRY")

        # 3. Trunk / Postural Stability sub-score
        if rep.exercise_name in ("Squat", "Lunge"):
            trunk_excess = max(0.0, rep.mean_trunk_lean_deg - 32.0)
            posture_score = float(np.clip(100.0 - trunk_excess * 2.0, 25.0, 100.0))
            if trunk_excess > 10.0:
                faults.append("EXCESSIVE_TRUNK_LEAN")
        else:
            posture_score = 92.0

        # 4. Kinematic Smoothness (normalized jerk)
        smooth_score = float(np.clip(100.0 - max(0.0, rep.normalized_jerk - 15.0) * 0.45, 30.0, 100.0))
        if rep.normalized_jerk > 85.0:
            faults.append("HIGH_JERK_TREMOR")

        # 5. Velocity & Trajectory Consistency
        vbt_score = float(np.clip(100.0 - max(0.0, rep.vl_pct) * 1.8 - rep.dtw_drift_deg * 0.7, 20.0, 100.0))
        if rep.vl_pct >= VL_CRITICAL_PCT:
            faults.append("CRITICAL_VELOCITY_LOSS")

        symbolic_score = (
            0.30 * rom_score
            + 0.25 * sym_score
            + 0.20 * posture_score
            + 0.10 * smooth_score
            + 0.15 * vbt_score
        )

        # Optional ONNX neural residual blend
        if self._onnx_session is not None:
            try:
                feat = np.array(
                    [[rom_score, sym_score, posture_score, smooth_score, vbt_score]],
                    dtype=np.float32,
                )
                in_name = self._onnx_session.get_inputs()[0].name
                onnx_pred = float(np.asarray(self._onnx_session.run(None, {in_name: feat})[0]).ravel()[0])
                symbolic_score = 0.65 * symbolic_score + 0.35 * float(np.clip(onnx_pred, 0.0, 100.0))
            except Exception:  # noqa: BLE001
                pass

        aqa_score = float(np.clip(symbolic_score, 0.0, 100.0))
        readiness = compute_readiness_score(
            aqa_score, rep.vl_pct, rep.mean_bsi_pct, hrr_delta_bpm, live_bpm
        )
        return AQAAssessment(
            aqa_score=round(aqa_score, 1),
            bsi_pct=round(rep.mean_bsi_pct, 1),
            readiness_score=round(readiness, 1),
            faults=faults,
            sub_scores={
                "ROM": round(rom_score, 1),
                "Symmetry": round(sym_score, 1),
                "Posture": round(posture_score, 1),
                "Smoothness": round(smooth_score, 1),
                "VBT_Retention": round(vbt_score, 1),
            },
            scorer_backend=self.backend_label,
        )
