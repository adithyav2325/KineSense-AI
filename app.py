"""KineSense-AI: Dark Glassmorphic Multi-Modal Biomechanics & rPPG Command HUD."""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

import streamlit as st

from config import (
    DEFAULT_BODY_MASS_KG,
    EXERCISE_SPECS,
    SAMPLE_VIDEO_PATH,
    THEME,
    VL_CRITICAL_PCT,
    VL_WARNING_PCT,
)
from src.acquisition.camera_stream import ensure_sample_demo_video
from src.coaching.slm_coach import LocalSLMCoach
from src.utils.benchmark import run_ablation_benchmark, save_session_json
from src.utils.pipeline import EngineSnapshot, KineSenseEngine
from src.visualization.charts import (
    build_golden_ghost_3d_fig,
    build_phase_portrait_fig,
    build_readiness_gauge_fig,
    build_rppg_pulse_fig,
    build_velocity_loss_fig,
)
from src.visualization.pdf_report import generate_clinical_pdf

st.set_page_config(
    page_title="KineSense-AI | Biomechanics & rPPG HUD",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Dark Glassmorphism CSS Injection
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <style>
    .stApp {{
        background: radial-gradient(circle at 12% 10%, #14202B 0%, {THEME["bg_primary"]} 55%);
        color: {THEME["text_primary"]};
    }}
    section[data-testid="stSidebar"] {{
        background: rgba(14, 19, 24, 0.92);
        border-right: 1px solid {THEME["border_glow"]};
    }}
    .glass-card {{
        background: {THEME["bg_card"]};
        border: 1px solid {THEME["border_glow"]};
        border-radius: 14px;
        padding: 14px 16px;
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        box-shadow: 0 8px 28px rgba(0, 0, 0, 0.35);
    }}
    .kpi-label {{
        font-size: 0.74rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: {THEME["text_muted"]};
        margin-bottom: 4px;
    }}
    .kpi-value {{
        font-size: 1.55rem;
        font-weight: 700;
        line-height: 1.15;
    }}
    .kpi-sub {{
        font-size: 0.76rem;
        color: {THEME["text_muted"]};
        margin-top: 3px;
    }}
    .status-pill {{
        display: inline-block;
        padding: 4px 10px;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        border: 1px solid {THEME["border_glow"]};
        background: rgba(45, 212, 191, 0.12);
        color: {THEME["cyan"]};
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


def _get_engine() -> KineSenseEngine:
    if "kinesense_engine" not in st.session_state:
        st.session_state.kinesense_engine = KineSenseEngine()
    return st.session_state.kinesense_engine


def _init_ui_state() -> None:
    defaults = {
        "ui_mode": "Active Set",
        "ui_exercise": "Squat",
        "ui_source_type": "Sample Demo Video",
        "ui_last_chart_ts": 0.0,
        "ui_prescription": None,
        "ui_pdf_bytes": None,
        "ui_pdf_name": "",
        "ui_exported_video": None,
        "ui_ablation_csv": None,
        "ui_uploaded_path": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


_init_ui_state()
engine = _get_engine()
coach = LocalSLMCoach()

# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### KineSense-AI Controls")
    st.caption("Zero-Cloud Edge Biomechanics & Contactless rPPG")

    selected_mode = st.radio(
        "Operational Mode",
        options=["Active Set", "Inter-Set Recovery / rPPG"],
        index=0 if st.session_state.ui_mode == "Active Set" else 1,
        horizontal=False,
    )
    st.session_state.ui_mode = selected_mode

    selected_exercise = st.selectbox(
        "Target Exercise",
        options=list(EXERCISE_SPECS.keys()),
        index=list(EXERCISE_SPECS.keys()).index(st.session_state.ui_exercise),
    )
    st.session_state.ui_exercise = selected_exercise

    source_type = st.selectbox(
        "Video Acquisition Source",
        options=["Sample Demo Video", "Webcam (Index 0)", "Upload MP4 / AVI"],
        index=["Sample Demo Video", "Webcam (Index 0)", "Upload MP4 / AVI"].index(
            st.session_state.ui_source_type
        ),
    )
    st.session_state.ui_source_type = source_type

    uploaded_file = None
    if source_type == "Upload MP4 / AVI":
        uploaded_file = st.file_uploader(
            "Upload Workout Video",
            type=["mp4", "avi", "mov", "mkv"],
        )
        if uploaded_file is not None:
            tmp_dir = Path(tempfile.gettempdir()) / "kinesense_uploads"
            tmp_dir.mkdir(parents=True, exist_ok=True)
            dst = tmp_dir / uploaded_file.name
            dst.write_bytes(uploaded_file.getbuffer())
            st.session_state.ui_uploaded_path = str(dst)

    st.markdown("---")
    yolo_gate = st.toggle("YOLO11n Subject-Lock Gate", value=True)
    voice_cues = st.toggle("Offline Voice Coaching (pyttsx3)", value=False)
    use_ollama = st.toggle("Local Ollama SLM (qwen2.5:3b)", value=True)
    body_mass = st.slider("Athlete Mass (kg)", min_value=45, max_value=135, value=int(DEFAULT_BODY_MASS_KG))

    engine.configure(
        mode=selected_mode,
        exercise_name=selected_exercise,
        yolo_enabled=yolo_gate,
        audio_enabled=voice_cues,
        body_mass_kg=float(body_mass),
    )

    col_start, col_stop = st.columns(2)
    with col_start:
        if st.button("Start Stream", type="primary", width="stretch"):
            if source_type == "Webcam (Index 0)":
                src: int | str | Path = 0
            elif source_type == "Upload MP4 / AVI" and st.session_state.ui_uploaded_path:
                src = st.session_state.ui_uploaded_path
            else:
                src = ensure_sample_demo_video(SAMPLE_VIDEO_PATH)
            engine.start_source(src)
            st.rerun()

    with col_stop:
        if st.button("Stop Stream", width="stretch"):
            engine.stop_stream()
            st.rerun()

    col_rst, col_rec = st.columns(2)
    with col_rst:
        if st.button("Reset Set", width="stretch"):
            engine.reset_session()
    with col_rec:
        rec_on = st.toggle("Record HUD", value=False)
        engine.set_recording(rec_on)

    if st.button("Export Annotated Video (H.264)", width="stretch"):
        out_vid, ok, msg = engine.export_recorded_video()
        if ok and out_vid is not None:
            st.session_state.ui_exported_video = str(out_vid)
            st.success(msg)
        else:
            st.warning(msg)

    snap_status = engine.get_snapshot()
    st.markdown("---")
    st.caption(f"Subject Lock: {snap_status.subject_lock_status}")
    st.caption(f"Pose 3D: {snap_status.pose_status}")
    st.caption(f"Face rPPG: {snap_status.face_status}")

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px;">
        <div>
            <h2 style="margin:0; letter-spacing:0.02em;">KineSense-AI <span style="color:#2DD4BF;">Command HUD</span></h2>
            <span style="color:#94A3B8; font-size:0.86rem;">
                Multi-Modal Edge Biomechanics, VBT Neuromuscular Fatigue &amp; Contactless POS rPPG
            </span>
        </div>
        <div class="status-pill">ZERO-CLOUD EDGE EXECUTION</div>
    </div>
    """,
    unsafe_allow_html=True,
)


def _render_kpi_card(label: str, value: str, sub: str, accent: str) -> str:
    return (
        f'<div class="glass-card">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value" style="color:{accent};">{value}</div>'
        f'<div class="kpi-sub">{sub}</div>'
        f"</div>"
    )


def _render_kpi_bar(snap: EngineSnapshot) -> None:
    vl_color = (
        THEME["crimson"]
        if snap.vl_pct >= VL_CRITICAL_PCT
        else (THEME["amber"] if snap.vl_pct >= VL_WARNING_PCT else THEME["cyan"])
    )
    bsi_color = (
        THEME["crimson"]
        if snap.bsi_pct >= 20.0
        else (THEME["amber"] if snap.bsi_pct >= 10.0 else THEME["emerald"])
    )
    aqa_color = (
        THEME["emerald"]
        if snap.aqa_score >= 80.0
        else (THEME["amber"] if snap.aqa_score >= 60.0 else THEME["crimson"])
    )
    lat_color = THEME["emerald"] if snap.latency_ms < 15.0 else THEME["amber"]
    bpm_str = f"{snap.rppg_bpm:.1f}" if snap.rppg_bpm > 0 else "--"

    cols = st.columns(6)
    cards = [
        ("Rep Count", f"{snap.rep_count}", f"Phase: {snap.phase}", THEME["cyan"]),
        ("AQA Form", f"{snap.aqa_score:.0f}/100", f"Readiness: {snap.readiness_score:.0f}", aqa_color),
        ("Velocity Loss", f"{snap.vl_pct:.1f}%", f"Alert: {snap.fatigue_alert}", vl_color),
        ("Symmetry BSI", f"{snap.bsi_pct:.1f}%", f"Stress: {snap.stress_zone}", bsi_color),
        ("rPPG Pulse", f"{bpm_str} BPM", f"HRR: -{snap.hrr_delta_bpm:.1f} BPM", THEME["emerald"]),
        ("Kin. Latency", f"{snap.latency_ms:.1f} ms", f"{snap.fps:.1f} FPS", lat_color),
    ]
    for col, (lbl, val, sub, acc) in zip(cols, cards):
        with col:
            st.markdown(_render_kpi_card(lbl, val, sub, acc), unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Live Fragment (Decoupled from Inference Thread)
# ---------------------------------------------------------------------------
run_interval = 0.05 if engine.get_snapshot().is_running else None


@st.fragment(run_every=run_interval)
def render_live_dashboard() -> None:
    snap = engine.get_snapshot()

    if snap.fallback_notice:
        st.info(snap.fallback_notice)

    _render_kpi_bar(snap)
    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)

    left_col, right_col = st.columns([1.08, 1.12], gap="medium")

    with left_col:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown(
            f"**Live Thermal-Stress Feed** &nbsp;|&nbsp; `{snap.source_label}` &nbsp;|&nbsp; `{snap.mode}`"
        )
        if snap.frame_rgb is not None:
            st.image(snap.frame_rgb, channels="RGB", width="stretch")
        else:
            st.info(
                "Click **Start Stream** in the sidebar to begin real-time webcam or demo video analysis."
            )

        if snap.faults:
            st.warning("Active Faults: " + ", ".join(snap.faults))
        else:
            st.caption(f"Status: {snap.alert_reason}")

        if st.session_state.ui_exported_video and Path(st.session_state.ui_exported_video).exists():
            st.markdown("**Exported Annotated Replay (H.264)**")
            st.video(st.session_state.ui_exported_video)
        st.markdown("</div>", unsafe_allow_html=True)

    with right_col:
        tab1, tab2, tab3, tab4 = st.tabs(
            [
                "Phase Portrait & VL%",
                '3D "Golden-Rep Ghost"',
                "rPPG Pulse & Readiness",
                "AI Coach & PDF Export",
            ]
        )

        with tab1:
            st.plotly_chart(
                build_phase_portrait_fig(snap.vbt_state),
                width="stretch",
                key="chart_phase_portrait",
            )
            st.plotly_chart(
                build_velocity_loss_fig(snap.completed_reps),
                width="stretch",
                key="chart_vl_bars",
            )

        with tab2:
            st.plotly_chart(
                build_golden_ghost_3d_fig(
                    snap.golden_skeleton_3d,
                    snap.current_skeleton_3d,
                    fatigue_alert=snap.fatigue_alert,
                ),
                width="stretch",
                key="chart_golden_ghost_3d",
            )
            st.caption(
                "Translucent Cyan = Rep-1 Golden Baseline | Active Skeleton = Current Rep (Emerald/Amber/Crimson)"
            )

        with tab3:
            st.plotly_chart(
                build_rppg_pulse_fig(snap.rppg_result),
                width="stretch",
                key="chart_rppg_pulse",
            )
            st.plotly_chart(
                build_readiness_gauge_fig(snap.readiness_score),
                width="stretch",
                key="chart_readiness_gauge",
            )

        with tab4:
            telemetry = snap.to_telemetry_dict()
            c_btn1, c_btn2, c_btn3 = st.columns(3)
            with c_btn1:
                if st.button("Generate Prescription", width="stretch", key="btn_gen_rx"):
                    st.session_state.ui_prescription = coach.generate_prescription(
                        telemetry, use_ollama=use_ollama
                    )
            with c_btn2:
                if st.button("Build Clinical PDF", width="stretch", key="btn_gen_pdf"):
                    rx = st.session_state.ui_prescription or coach.generate_prescription(
                        telemetry, use_ollama=use_ollama
                    )
                    st.session_state.ui_prescription = rx
                    pdf_path = generate_clinical_pdf(None, telemetry, snap.completed_reps, rx)
                    st.session_state.ui_pdf_bytes = pdf_path.read_bytes()
                    st.session_state.ui_pdf_name = pdf_path.name
            with c_btn3:
                if st.button("Save JSON & Benchmark", width="stretch", key="btn_save_bench"):
                    json_path = save_session_json(telemetry, snap.completed_reps)
                    csv_path = run_ablation_benchmark()
                    st.session_state.ui_ablation_csv = str(csv_path)
                    st.success(f"Saved {json_path.name} & {csv_path.name}")

            rx = st.session_state.ui_prescription or coach.generate_prescription(
                telemetry, use_ollama=False
            )
            st.markdown(
                f"""
                <div class="glass-card" style="margin-top:8px;">
                    <div class="kpi-label">ENGINE: {rx.source_engine} | STATUS: {rx.status_badge}</div>
                    <h4 style="margin:4px 0 6px 0; color:#2DD4BF;">{rx.headline}</h4>
                    <p style="font-size:0.88rem; color:#E2E8F0;">{rx.biomechanical_summary}</p>
                    <p style="font-size:0.86rem; color:#F59E0B;"><b>Protocol:</b> {rx.next_set_prescription}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            for cue in rx.corrective_cues:
                st.markdown(f"- {cue}")

            if st.session_state.ui_pdf_bytes:
                st.download_button(
                    label=f"Download {st.session_state.ui_pdf_name}",
                    data=st.session_state.ui_pdf_bytes,
                    file_name=st.session_state.ui_pdf_name,
                    mime="application/pdf",
                    width="stretch",
                )

            with st.expander("Live Telemetry JSON Payload"):
                st.code(json.dumps(telemetry, indent=2), language="json")


render_live_dashboard()
