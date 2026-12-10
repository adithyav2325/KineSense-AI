"""Dark Glassmorphism Plotly visualization suite for KineSense-AI."""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from config import THEME, VL_CRITICAL_PCT, VL_WARNING_PCT
from src.analytics.fatigue_vbt import RepTelemetry, VBTState
from src.analytics.rppg_pos import RPPGResult
from src.kinematics.pose_3d import POSE_CONNECTIONS


def _apply_glass_layout(fig: go.Figure, title: str, height: int = 360) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(color=THEME["text_primary"], size=15)),
        paper_bgcolor="rgba(14, 19, 24, 0.0)",
        plot_bgcolor="rgba(22, 28, 36, 0.55)",
        font=dict(color=THEME["text_primary"], family="Inter, Segoe UI, sans-serif", size=12),
        height=height,
        margin=dict(l=42, r=20, t=44, b=36),
        legend=dict(
            bgcolor="rgba(14, 19, 24, 0.65)",
            bordercolor=THEME["border_glow"],
            borderwidth=1,
        ),
    )
    return fig


def build_phase_portrait_fig(vbt: Optional[VBTState]) -> go.Figure:
    """Tab 1A: Angle-Velocity Phase Portrait (theta vs omega) Rep-1 vs Current Rep."""
    fig = go.Figure()

    if vbt is not None and len(vbt.rep1_angles) >= 2:
        fig.add_trace(
            go.Scatter(
                x=vbt.rep1_angles,
                y=vbt.rep1_omegas,
                mode="lines",
                name="Rep 1 (Golden Baseline)",
                line=dict(color=THEME["cyan"], width=3, dash="dot"),
            )
        )

    if vbt is not None and len(vbt.current_rep_angles) >= 2:
        cur_color = (
            THEME["crimson"]
            if vbt.fatigue_alert == "CRITICAL"
            else (THEME["amber"] if vbt.fatigue_alert == "WARNING" else THEME["emerald"])
        )
        fig.add_trace(
            go.Scatter(
                x=vbt.current_rep_angles,
                y=vbt.current_rep_omegas,
                mode="lines+markers",
                name=f"Active / Rep {max(1, vbt.rep_count)}",
                line=dict(color=cur_color, width=2.5),
                marker=dict(size=4),
            )
        )
    else:
        fig.add_annotation(
            text="Awaiting repetition trajectory...",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(color=THEME["text_muted"], size=13),
        )

    fig.add_hline(y=0, line_color="rgba(148, 163, 184, 0.3)", line_width=1)
    fig.update_xaxes(title_text="Joint Angle theta (deg)", gridcolor="rgba(148,163,184,0.12)")
    fig.update_yaxes(title_text="Angular Velocity omega (deg/s)", gridcolor="rgba(148,163,184,0.12)")
    return _apply_glass_layout(fig, "Angle-Velocity Phase Portrait (Rep 1 vs Current)", height=320)


def build_velocity_loss_fig(reps: List[RepTelemetry]) -> go.Figure:
    """Tab 1B: Rep-by-Rep Concentric Velocity Loss (VL%) & Predictive Fatigue Thresholds."""
    fig = go.Figure()

    if reps:
        x_reps = [r.rep_index for r in reps]
        vl_vals = [r.vl_pct for r in reps]
        colors = [
            THEME["crimson"]
            if v >= VL_CRITICAL_PCT
            else (THEME["amber"] if v >= VL_WARNING_PCT else THEME["cyan"])
            for v in vl_vals
        ]
        fig.add_trace(
            go.Bar(
                x=x_reps,
                y=vl_vals,
                marker_color=colors,
                name="Velocity Loss (%)",
                text=[f"{v:.1f}%" for v in vl_vals],
                textposition="outside",
            )
        )
    else:
        fig.add_annotation(
            text="Complete Rep 1 to establish VBT velocity baseline.",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(color=THEME["text_muted"], size=13),
        )

    fig.add_hline(
        y=VL_WARNING_PCT,
        line_dash="dash",
        line_color=THEME["amber"],
        annotation_text="15% Fatigue Warning",
        annotation_font_color=THEME["amber"],
    )
    fig.add_hline(
        y=VL_CRITICAL_PCT,
        line_dash="dash",
        line_color=THEME["crimson"],
        annotation_text="25% Failure Risk",
        annotation_font_color=THEME["crimson"],
    )
    fig.update_xaxes(title_text="Repetition #", dtick=1, gridcolor="rgba(148,163,184,0.12)")
    fig.update_yaxes(title_text="Velocity Loss VL (%)", gridcolor="rgba(148,163,184,0.12)")
    return _apply_glass_layout(fig, "Concentric Velocity Loss (VL%) Progression", height=270)


def _skeleton_segments_xyz(pts_3d: np.ndarray) -> tuple[list, list, list]:
    """Convert (33, 3) MediaPipe world points to upright (x, z, -y) line segments."""
    xs, ys, zs = [], [], []
    for a, b in POSE_CONNECTIONS:
        pa, pb = pts_3d[a], pts_3d[b]
        xs.extend([float(pa[0]), float(pb[0]), None])
        ys.extend([float(pa[2]), float(pb[2]), None])
        zs.extend([float(-pa[1]), float(-pb[1]), None])
    return xs, ys, zs


def build_golden_ghost_3d_fig(
    golden_3d: Optional[np.ndarray],
    current_3d: Optional[np.ndarray],
    fatigue_alert: str = "OPTIMAL",
) -> go.Figure:
    """Tab 2: 3D 'Golden-Rep Ghost' Digital Twin skeleton overlay."""
    fig = go.Figure()

    if golden_3d is not None and golden_3d.shape == (33, 3):
        gx, gy, gz = _skeleton_segments_xyz(golden_3d)
        fig.add_trace(
            go.Scatter3d(
                x=gx,
                y=gy,
                z=gz,
                mode="lines+markers",
                name="Rep-1 Golden Ghost",
                line=dict(color=THEME["cyan"], width=6),
                marker=dict(size=4, color=THEME["cyan"], opacity=0.55),
                opacity=0.55,
            )
        )

    if current_3d is not None and current_3d.shape == (33, 3):
        cur_color = (
            THEME["crimson"]
            if fatigue_alert == "CRITICAL"
            else (THEME["amber"] if fatigue_alert == "WARNING" else THEME["emerald"])
        )
        cx, cy, cz = _skeleton_segments_xyz(current_3d)
        fig.add_trace(
            go.Scatter3d(
                x=cx,
                y=cy,
                z=cz,
                mode="lines+markers",
                name="Current Rep Posture",
                line=dict(color=cur_color, width=7),
                marker=dict(size=5, color=cur_color),
            )
        )

    if not fig.data:
        fig.add_annotation(
            text="Awaiting 3D world pose coordinates...",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(color=THEME["text_muted"], size=13),
        )

    fig.update_layout(
        scene=dict(
            bgcolor="rgba(14, 19, 24, 0.85)",
            xaxis=dict(title="X (m)", range=[-0.9, 0.9], gridcolor="rgba(148,163,184,0.18)"),
            yaxis=dict(title="Depth Z (m)", range=[-0.9, 0.9], gridcolor="rgba(148,163,184,0.18)"),
            zaxis=dict(title="Height -Y (m)", range=[-1.0, 1.0], gridcolor="rgba(148,163,184,0.18)"),
            aspectmode="cube",
            camera=dict(eye=dict(x=1.45, y=1.35, z=0.65)),
        )
    )
    return _apply_glass_layout(fig, '3D "Golden-Rep Ghost" Digital Twin', height=470)


def build_rppg_pulse_fig(rppg: Optional[RPPGResult]) -> go.Figure:
    """Tab 3: Scrolling BVP waveform + Welch PSD FFT spectrum."""
    fig = make_subplots(
        rows=2,
        cols=1,
        subplot_titles=("POS Blood Volume Pulse (BVP) Waveform", "Welch Cardiac PSD Spectrum (BPM)"),
        vertical_spacing=0.18,
    )

    if rppg is not None and len(rppg.bvp_waveform) >= 10:
        fig.add_trace(
            go.Scatter(
                x=rppg.bvp_times_s,
                y=rppg.bvp_waveform,
                mode="lines",
                name="BVP Signal",
                line=dict(color=THEME["cyan"], width=2),
            ),
            row=1,
            col=1,
        )

    if rppg is not None and len(rppg.freqs_bpm) >= 4:
        fig.add_trace(
            go.Scatter(
                x=rppg.freqs_bpm,
                y=rppg.psd_values,
                mode="lines",
                fill="tozeroy",
                name="Welch PSD",
                line=dict(color=THEME["emerald"], width=2),
                fillcolor="rgba(16, 185, 129, 0.22)",
            ),
            row=2,
            col=1,
        )
        if rppg.bpm > 0:
            fig.add_vline(
                x=rppg.bpm,
                line_dash="dash",
                line_color=THEME["amber"],
                annotation_text=f"Peak {rppg.bpm:.1f} BPM",
                row=2,
                col=1,
            )

    fig.update_xaxes(title_text="Window Time (s)", row=1, col=1, gridcolor="rgba(148,163,184,0.12)")
    fig.update_yaxes(title_text="BVP (a.u.)", row=1, col=1, gridcolor="rgba(148,163,184,0.12)")
    fig.update_xaxes(title_text="Heart Rate (BPM)", range=[42, 200], row=2, col=1, gridcolor="rgba(148,163,184,0.12)")
    fig.update_yaxes(title_text="Power", row=2, col=1, gridcolor="rgba(148,163,184,0.12)")
    return _apply_glass_layout(fig, "Contactless POS rPPG Cardiac Telemetry", height=440)


def build_readiness_gauge_fig(readiness_score: float) -> go.Figure:
    """Tab 3B: Cardio-Kinematic Readiness Index (0-100) executive gauge."""
    bar_color = (
        THEME["emerald"]
        if readiness_score >= 75
        else (THEME["amber"] if readiness_score >= 50 else THEME["crimson"])
    )
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=float(np.clip(readiness_score, 0.0, 100.0)),
            title={"text": "Cardio-Kinematic Readiness Index", "font": {"color": THEME["text_primary"], "size": 14}},
            number={"font": {"color": bar_color, "size": 34}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": THEME["text_muted"]},
                "bar": {"color": bar_color},
                "bgcolor": "rgba(22, 28, 36, 0.8)",
                "steps": [
                    {"range": [0, 50], "color": "rgba(239, 68, 68, 0.18)"},
                    {"range": [50, 75], "color": "rgba(245, 158, 11, 0.18)"},
                    {"range": [75, 100], "color": "rgba(16, 185, 129, 0.18)"},
                ],
            },
        )
    )
    return _apply_glass_layout(fig, "", height=220)
