# KineSense-AI

Zero-cloud, real-time multi-modal biomechanics, contactless rPPG, and predictive neuromuscular fatigue desktop application.

## Architecture

- **Acquisition & Subject Lock (`src/acquisition/`):** Threaded Windows `CAP_DSHOW` camera capture (`Queue(maxsize=2)`) with automatic sample-video fallback and YOLO11n primary-subject bounding gate (`argmax(w * h * conf)` + 15% padded crop).
- **3D Kinematics & Torque (`src/kinematics/`):** MediaPipe Tasks `PoseLandmarker` (`pose_landmarker_full.task`) with adaptive One-Euro filtering (`min_cutoff=1.0`, `beta=0.05`), Savitzky-Golay derivatives ($\omega, \alpha$, Jerk), and Winter's anthropometric inverse-dynamics joint stress proxy.
- **VBT Fatigue, AQA & rPPG (`src/analytics/`):** Repetition FSM for Squat, Push-up, Bicep Curl, and Lunge; Concentric Velocity Loss (`VL%`) and DTW trajectory drift; Neuro-Symbolic AQA + Bilateral Symmetry Index (`BSI%`); FaceMesh skin-ROI Plane-Orthogonal-to-Skin (POS) contactless BPM & Heart Rate Recovery ($\Delta\text{HRR}$).
- **Coaching & Clinical Reporting (`src/coaching/`, `src/visualization/`):** Local Ollama (`qwen2.5:3b`) JSON-to-Prescription engine with deterministic clinical fallback, non-blocking `pyttsx3` voice cues, Dark Glassmorphism Plotly suite, browser-playable H.264 video export, and 1-click ReportLab PDF reports.

## Quick Start

```powershell
pip install -r requirements.txt
streamlit run app.py
```

On first launch, missing model weights (`yolo11n.pt`, `pose_landmarker_full.task`, `face_landmarker.task`) are automatically downloaded into `./models/`.
