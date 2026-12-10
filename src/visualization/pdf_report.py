"""1-click ReportLab clinical biomechanical diagnostic PDF report generator."""

from __future__ import annotations

import io
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from config import EXPORTS_DIR, VL_CRITICAL_PCT, VL_WARNING_PCT
from src.analytics.fatigue_vbt import RepTelemetry
from src.coaching.slm_coach import CoachingPrescription


def _render_vl_chart_png(reps: List[RepTelemetry]) -> Optional[io.BytesIO]:
    """Render a publication-grade VL% and Peak Velocity summary figure in memory."""
    if not reps:
        return None
    fig, ax1 = plt.subplots(figsize=(6.8, 2.5), dpi=160)
    fig.patch.set_facecolor("#0E1318")
    ax1.set_facecolor("#161C24")

    rep_ids = [r.rep_index for r in reps]
    vl_vals = [r.vl_pct for r in reps]
    w_vals = [r.peak_concentric_vel_deg_s for r in reps]

    bar_colors = [
        "#EF4444" if v >= VL_CRITICAL_PCT else ("#F59E0B" if v >= VL_WARNING_PCT else "#2DD4BF")
        for v in vl_vals
    ]
    ax1.bar(rep_ids, vl_vals, color=bar_colors, alpha=0.85, label="Velocity Loss (%)")
    ax1.axhline(VL_WARNING_PCT, color="#F59E0B", linestyle="--", linewidth=1.0, label="15% Warning")
    ax1.axhline(VL_CRITICAL_PCT, color="#EF4444", linestyle="--", linewidth=1.0, label="25% Failure")
    ax1.set_xlabel("Repetition #", color="#E2E8F0", fontsize=9)
    ax1.set_ylabel("Velocity Loss (%)", color="#2DD4BF", fontsize=9)
    ax1.tick_params(colors="#CBD5E1", labelsize=8)
    ax1.grid(axis="y", color="#334155", alpha=0.35, linewidth=0.6)

    ax2 = ax1.twinx()
    ax2.plot(rep_ids, w_vals, color="#10B981", marker="o", linewidth=1.8, label="Peak Omega (deg/s)")
    ax2.set_ylabel("Peak Omega (deg/s)", color="#10B981", fontsize=9)
    ax2.tick_params(colors="#10B981", labelsize=8)

    ax1.set_title("Concentric Velocity Loss (VL%) & Peak Angular Velocity", color="#F1F5F9", fontsize=10)
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return buf


def generate_clinical_pdf(
    output_path: Optional[Path],
    summary: Dict[str, Any],
    reps: List[RepTelemetry],
    prescription: CoachingPrescription,
) -> Path:
    """Create a multi-section clinical biomechanical diagnostic PDF."""
    if output_path is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = EXPORTS_DIR / f"KineSense_Clinical_Report_{stamp}.pdf"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=letter,
        rightMargin=0.6 * inch,
        leftMargin=0.6 * inch,
        topMargin=0.6 * inch,
        bottomMargin=0.6 * inch,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "KineTitle",
        parent=styles["Heading1"],
        fontSize=18,
        textColor=colors.HexColor("#0F172A"),
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "KineSub",
        parent=styles["Normal"],
        fontSize=9.5,
        textColor=colors.HexColor("#475569"),
        spaceAfter=12,
    )
    section_style = ParagraphStyle(
        "KineSection",
        parent=styles["Heading2"],
        fontSize=12.5,
        textColor=colors.HexColor("#0F766E"),
        spaceBefore=10,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "KineBody",
        parent=styles["Normal"],
        fontSize=9.5,
        leading=13.5,
        textColor=colors.HexColor("#1E293B"),
    )

    story: list = []
    exercise = str(summary.get("exercise", "Squat"))
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    story.append(Paragraph("KineSense-AI | Clinical Biomechanical Diagnostic Report", title_style))
    story.append(
        Paragraph(
            f"Movement: <b>{exercise}</b> &nbsp;|&nbsp; Generated: {generated_at} &nbsp;|&nbsp; "
            f"AQA Backend: {summary.get('aqa_backend', 'neuro-symbolic-rules')}",
            subtitle_style,
        )
    )

    # 1. Executive KPI Summary Table
    story.append(Paragraph("1. Executive Cardio-Kinematic Telemetry", section_style))
    kpi_rows = [
        ["Metric", "Measured Value", "Clinical Reference / Status"],
        ["Completed Repetitions", f"{summary.get('rep_count', len(reps))}", "FSM Verified"],
        ["AQA Form Score", f"{float(summary.get('aqa_score', 0.0)):.1f} / 100", "Neuro-Symbolic Score"],
        [
            "Velocity Loss (VL%)",
            f"{float(summary.get('vl_pct', 0.0)):.1f}%",
            "Warn >= 15% | Critical >= 25%",
        ],
        [
            "Bilateral Symmetry (BSI%)",
            f"{float(summary.get('bsi_pct', 0.0)):.1f}%",
            "Optimal < 10% | Alert >= 10%",
        ],
        [
            "Peak Joint Stress Proxy",
            f"{float(summary.get('peak_joint_stress', 0.0)):.2f} [0-1]",
            "Emerald <0.45 | Amber 0.45-0.75 | Crimson >0.75",
        ],
        [
            "Contactless rPPG Pulse / HRR",
            f"{float(summary.get('rppg_bpm', 0.0)):.1f} BPM (HRR -{float(summary.get('hrr_delta_bpm', 0.0)):.1f})",
            "POS Chrominance + Butterworth FFT",
        ],
        [
            "Cardio-Kinematic Readiness",
            f"{float(summary.get('readiness_score', 0.0)):.1f} / 100",
            prescription.status_badge,
        ],
    ]
    kpi_table = Table(kpi_rows, colWidths=[2.2 * inch, 1.9 * inch, 3.1 * inch])
    kpi_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#2DD4BF")),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.8),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(kpi_table)

    # 2. Embedded VBT Chart
    chart_buf = _render_vl_chart_png(reps)
    if chart_buf is not None:
        story.append(Spacer(1, 0.14 * inch))
        story.append(RLImage(chart_buf, width=6.9 * inch, height=2.5 * inch))

    # 3. Rep-by-Rep Breakdown
    story.append(Paragraph("2. Repetition-by-Repetition Kinematic Log", section_style))
    if reps:
        rep_rows = [["Rep", "Dur (s)", "ROM (deg)", "Peak w (deg/s)", "VL%", "DTW (deg)", "BSI%", "Alert"]]
        for r in reps:
            rep_rows.append(
                [
                    str(r.rep_index),
                    f"{r.duration_s:.2f}",
                    f"{r.rom_deg:.1f}",
                    f"{r.peak_concentric_vel_deg_s:.1f}",
                    f"{r.vl_pct:.1f}%",
                    f"{r.dtw_drift_deg:.1f}",
                    f"{r.mean_bsi_pct:.1f}%",
                    r.fatigue_alert,
                ]
            )
        rep_table = Table(
            rep_rows,
            colWidths=[0.5 * inch, 0.8 * inch, 0.9 * inch, 1.2 * inch, 0.8 * inch, 0.9 * inch, 0.8 * inch, 1.3 * inch],
        )
        rep_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E293B")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8.2),
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F1F5F9")]),
                    ("PADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(rep_table)
    else:
        story.append(Paragraph("No completed repetitions recorded in this session.", body_style))

    # 4. Coaching Prescription
    story.append(Paragraph(f"3. Automated Clinical Prescription ({prescription.source_engine})", section_style))
    story.append(Paragraph(f"<b>{prescription.headline}</b>", body_style))
    story.append(Spacer(1, 0.05 * inch))
    story.append(Paragraph(prescription.biomechanical_summary, body_style))
    story.append(Spacer(1, 0.06 * inch))
    for cue in prescription.corrective_cues:
        story.append(Paragraph(f"&bull; {cue}", body_style))
    story.append(Spacer(1, 0.06 * inch))
    story.append(Paragraph(f"<b>Next-Set Protocol:</b> {prescription.next_set_prescription}", body_style))

    doc.build(story)
    return output_path
