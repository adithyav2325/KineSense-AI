"""Local Ollama (qwen2.5:3b) JSON-to-Prescription engine with deterministic fallback."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any, Dict, List

import requests

from config import (
    BSI_CRITICAL_PCT,
    BSI_WARNING_PCT,
    OLLAMA_MODEL,
    OLLAMA_TIMEOUT_S,
    OLLAMA_URL,
    VL_CRITICAL_PCT,
    VL_WARNING_PCT,
)

logger = logging.getLogger(__name__)


@dataclass
class CoachingPrescription:
    """Structured clinical telemetry prescription returned to the HUD and PDF exporter."""

    source_engine: str  # "Ollama (qwen2.5:3b)" or "Clinical Telemetry Engine (Offline Fallback)"
    status_badge: str   # "OPTIMAL", "CAUTION", "STOP_SET"
    headline: str
    biomechanical_summary: str
    corrective_cues: List[str]
    next_set_prescription: str
    raw_json: Dict[str, Any]


def generate_deterministic_prescription(telemetry: Dict[str, Any]) -> CoachingPrescription:
    """Rule-backed Clinical Telemetry Prescription Generator (zero-cloud, always available)."""
    exercise = str(telemetry.get("exercise", "Squat"))
    reps = int(telemetry.get("rep_count", 0))
    aqa = float(telemetry.get("aqa_score", 85.0))
    vl = float(telemetry.get("vl_pct", 0.0))
    bsi = float(telemetry.get("bsi_pct", 0.0))
    dtw = float(telemetry.get("dtw_drift_deg", 0.0))
    bpm = float(telemetry.get("rppg_bpm", 0.0))
    hrr = float(telemetry.get("hrr_delta_bpm", 0.0))
    readiness = float(telemetry.get("readiness_score", 80.0))
    peak_stress = float(telemetry.get("peak_joint_stress", 0.35))
    faults = [str(f) for f in telemetry.get("faults", [])]

    cues: List[str] = []

    if vl >= VL_CRITICAL_PCT:
        status = "STOP_SET"
        headline = f"Mechanical Failure Risk Detected ({vl:.1f}% Velocity Loss)"
        next_set = (
            f"Terminate active {exercise} set immediately. Rest 120-180 s until rPPG HR "
            "recovers by >= 18 BPM, or reduce working load by 10-15%."
        )
        cues.append("Halt concentric grinding reps to prevent acute lumbar/knee shear.")
    elif vl >= VL_WARNING_PCT:
        status = "CAUTION"
        headline = f"Predictive Fatigue Threshold Reached ({vl:.1f}% VL)"
        next_set = (
            f"Cap {exercise} set within 1-2 reps in reserve (RIR). Maintain current load "
            "and extend inter-set recovery to 90-120 s."
        )
        cues.append("Drive explosively out of the bottom transition to restore concentric velocity.")
    else:
        status = "OPTIMAL"
        headline = f"Neuromuscular Output Optimal (VL {vl:.1f}% | AQA {aqa:.0f}/100)"
        next_set = (
            f"Continue {exercise} progression. Target 90 s inter-set recovery before next set."
        )

    if bsi >= BSI_CRITICAL_PCT:
        cues.append(
            f"Severe bilateral asymmetry (BSI={bsi:.1f}%): shift center of pressure evenly across both feet/hands."
        )
    elif bsi >= BSI_WARNING_PCT:
        cues.append(
            f"Mild lateral load drift (BSI={bsi:.1f}%): cue symmetric bracing before descent."
        )

    if "SHALLOW_ROM" in faults:
        cues.append("Increase eccentric depth smoothly until target joint flexion angle is reached.")
    if "EXCESSIVE_TRUNK_LEAN" in faults:
        cues.append("Brace anterior core and keep chest proud to reduce lumbar torque moment.")
    if "HIGH_JERK_TREMOR" in faults or dtw >= 18.0:
        cues.append(
            f"Stabilize eccentric tempo (DTW drift {dtw:.1f} deg); avoid bottom bounce."
        )
    if peak_stress > 0.75:
        cues.append("Peak inverse-dynamics joint stress exceeded 0.75; prioritize controlled deceleration.")

    if not cues:
        cues.append("Maintain current cadence, depth, and bilateral alignment.")
        cues.append("Track rPPG heart rate recovery during the 90 s inter-set window.")

    cardio_note = (
        f"Contactless rPPG: {bpm:.1f} BPM (HRR delta {hrr:.1f} BPM)."
        if bpm > 0
        else "Switch to Inter-Set rPPG Mode after set completion to measure HRR."
    )
    summary = (
        f"Completed {reps} reps of {exercise} with AQA {aqa:.1f}/100, Readiness {readiness:.1f}/100, "
        f"VL {vl:.1f}%, BSI {bsi:.1f}%, and peak normalized joint stress {peak_stress:.2f}. {cardio_note}"
    )

    return CoachingPrescription(
        source_engine="Clinical Telemetry Engine (Offline Fallback)",
        status_badge=status,
        headline=headline,
        biomechanical_summary=summary,
        corrective_cues=cues[:4],
        next_set_prescription=next_set,
        raw_json=telemetry,
    )


class LocalSLMCoach:
    """Zero-cloud coaching engine calling local Ollama qwen2.5:3b with seamless fallback."""

    def __init__(
        self,
        url: str = OLLAMA_URL,
        model: str = OLLAMA_MODEL,
        timeout_s: float = OLLAMA_TIMEOUT_S,
    ) -> None:
        self.url = url
        self.model = model
        self.timeout_s = timeout_s

    def generate_prescription(
        self,
        telemetry: Dict[str, Any],
        use_ollama: bool = True,
    ) -> CoachingPrescription:
        """Query local Ollama model and fall back deterministically if offline."""
        fallback = generate_deterministic_prescription(telemetry)
        if not use_ollama:
            return fallback

        prompt = (
            "You are a clinical sports biomechanist. Given this JSON telemetry from a live workout set, "
            "return ONLY valid JSON with keys: status_badge (OPTIMAL|CAUTION|STOP_SET), headline, "
            "biomechanical_summary, corrective_cues (list of max 3 short strings), next_set_prescription.\n"
            f"Telemetry JSON:\n{json.dumps(telemetry, indent=2)}"
        )
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.2, "num_predict": 260},
        }
        try:
            resp = requests.post(self.url, json=payload, timeout=self.timeout_s)
            resp.raise_for_status()
            data = resp.json()
            raw_text = str(data.get("response", "")).strip()
            parsed = json.loads(raw_text)
            cues = parsed.get("corrective_cues") or fallback.corrective_cues
            if not isinstance(cues, list):
                cues = [str(cues)]
            return CoachingPrescription(
                source_engine=f"Ollama ({self.model})",
                status_badge=str(parsed.get("status_badge", fallback.status_badge)),
                headline=str(parsed.get("headline", fallback.headline)),
                biomechanical_summary=str(
                    parsed.get("biomechanical_summary", fallback.biomechanical_summary)
                ),
                corrective_cues=[str(c) for c in cues[:4]],
                next_set_prescription=str(
                    parsed.get("next_set_prescription", fallback.next_set_prescription)
                ),
                raw_json=telemetry,
            )
        except Exception as exc:  # noqa: BLE001
            logger.debug("Ollama offline or timed out (%s); using deterministic clinical generator.", exc)
            return fallback
