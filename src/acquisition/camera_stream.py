"""Threaded video acquisition with Windows CAP_DSHOW safety and browser-playable export."""

from __future__ import annotations

import logging
import queue
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

from config import (
    CAPTURE_QUEUE_SIZE,
    SAMPLE_VIDEO_PATH,
    TARGET_FPS,
    TARGET_HEIGHT,
    TARGET_WIDTH,
)

logger = logging.getLogger(__name__)


@dataclass
class FramePacket:
    """Thread-safe container for an acquired video frame and timing metadata."""

    frame_bgr: np.ndarray
    timestamp_s: float
    measured_fps: float
    frame_index: int
    source_label: str


def _get_ffmpeg_exe() -> Optional[str]:
    """Return path to bundled ffmpeg executable from imageio-ffmpeg if available."""
    try:
        import imageio_ffmpeg  # type: ignore

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # noqa: BLE001
        return None


def encode_browser_playable_video(
    frames_bgr: list[np.ndarray],
    output_path: Path,
    fps: float = 30.0,
) -> Tuple[Path, bool, str]:
    """Write BGR frames into a browser-playable H.264 MP4 file for st.video()."""
    if not frames_bgr:
        return output_path, False, "No frames available to export."

    output_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames_bgr[0].shape[:2]
    # H.264 / yuv420p requires even width and height
    even_w = w - (w % 2)
    even_h = h - (h % 2)

    ffmpeg_exe = _get_ffmpeg_exe()
    if ffmpeg_exe is not None:
        cmd = [
            ffmpeg_exe,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-s",
            f"{even_w}x{even_h}",
            "-pix_fmt",
            "bgr24",
            "-r",
            f"{fps:.2f}",
            "-i",
            "-",
            "-an",
            "-vcodec",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "fast",
            "-movflags",
            "+faststart",
            str(output_path),
        ]
        proc = None
        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            assert proc.stdin is not None
            for frame in frames_bgr:
                resized = frame[:even_h, :even_w]
                proc.stdin.write(resized.tobytes())
            proc.stdin.close()
            ret = proc.wait(timeout=30)
            if ret == 0 and output_path.exists() and output_path.stat().st_size > 0:
                return output_path, True, "Encoded H.264 (yuv420p) via imageio-ffmpeg."
        except Exception as exc:  # noqa: BLE001
            if proc is not None and proc.poll() is None:
                proc.kill()
            logger.warning("ffmpeg pipe encode failed (%s), falling back to OpenCV.", exc)

    # Fallback: OpenCV avc1 -> mp4v + optional ffmpeg transcode
    for fourcc_str in ("avc1", "H264", "mp4v"):
        tmp_path = output_path.with_suffix(f".{fourcc_str}.mp4")
        writer = cv2.VideoWriter(
            str(tmp_path),
            cv2.VideoWriter_fourcc(*fourcc_str),
            fps,
            (even_w, even_h),
        )
        if writer.isOpened():
            for frame in frames_bgr:
                writer.write(frame[:even_h, :even_w])
            writer.release()
            if tmp_path.exists() and tmp_path.stat().st_size > 0:
                if fourcc_str in ("avc1", "H264"):
                    tmp_path.replace(output_path)
                    return output_path, True, f"Encoded via OpenCV {fourcc_str}."
                if ffmpeg_exe is not None:
                    try:
                        subprocess.run(
                            [
                                ffmpeg_exe,
                                "-y",
                                "-i",
                                str(tmp_path),
                                "-vcodec",
                                "libx264",
                                "-pix_fmt",
                                "yuv420p",
                                "-movflags",
                                "+faststart",
                                str(output_path),
                            ],
                            check=True,
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            timeout=30,
                        )
                        tmp_path.unlink(missing_ok=True)
                        return output_path, True, "Transcoded mp4v -> H.264."
                    except Exception:  # noqa: BLE001
                        pass
                tmp_path.replace(output_path)
                return output_path, True, f"Encoded via OpenCV {fourcc_str} fallback."
        writer.release()

    return output_path, False, "Failed to encode video with available codecs."


def ensure_sample_demo_video(output_path: Path = SAMPLE_VIDEO_PATH) -> Path:
    """Generate a bundled synthetic squat-demo MP4 if no sample video exists."""
    if output_path.exists() and output_path.stat().st_size > 10_000:
        return output_path

    w, h = 640, 480
    fps = 30.0
    total_frames = 180  # 6 seconds (3 squat cycles)
    frames: list[np.ndarray] = []

    for i in range(total_frames):
        t = i / fps
        # Smooth squat cycle: 0 -> standing, 1 -> bottom squat
        phase = 0.5 * (1.0 - np.cos(2.0 * np.pi * 0.5 * t))
        img = np.full((h, w, 3), (24, 19, 14), dtype=np.uint8)

        # Subtle reference floor grid
        cv2.line(img, (80, 430), (560, 430), (60, 75, 85), 2)

        # Stick-athlete geometry (anatomically proportioned silhouette)
        ankle_l = (290, 420)
        ankle_r = (350, 420)
        knee_drop = int(45 * phase)
        knee_out = int(16 * phase)
        knee_l = (285 - knee_out, 325 + knee_drop // 3)
        knee_r = (355 + knee_out, 325 + knee_drop // 3)
        hip_y = 235 + int(85 * phase)
        hip_l = (295, hip_y)
        hip_r = (345, hip_y)
        torso_lean = int(18 * phase)
        sh_y = hip_y - 115 + torso_lean
        sh_l = (285, sh_y)
        sh_r = (355, sh_y)
        head_c = (320, sh_y - 36)

        # Draw filled limb capsules so person detector & pose landmarker track cleanly
        limb_color = (210, 215, 225)
        joint_color = (191, 212, 45)
        # Torso polygon
        torso_pts = np.array([sh_l, sh_r, hip_r, hip_l], dtype=np.int32)
        cv2.fillPoly(img, [torso_pts], (170, 180, 195))
        # Head (with skin-toned face ellipse for rPPG demo fallback)
        cv2.circle(img, head_c, 26, (165, 190, 225), -1)
        # Limbs
        for p1, p2, thick in (
            (hip_l, knee_l, 22),
            (knee_l, ankle_l, 16),
            (hip_r, knee_r, 22),
            (knee_r, ankle_r, 16),
            (sh_l, (250 - int(15 * phase), sh_y + 45), 14),
            (sh_r, (390 + int(15 * phase), sh_y + 45), 14),
        ):
            cv2.line(img, p1, p2, limb_color, thick, cv2.LINE_AA)
        for pt in (hip_l, hip_r, knee_l, knee_r, ankle_l, ankle_r, sh_l, sh_r):
            cv2.circle(img, pt, 8, joint_color, -1, cv2.LINE_AA)

        cv2.putText(
            img,
            f"SYNTHETIC DEMO SQUAT | t={t:.2f}s",
            (18, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (191, 212, 45),
            2,
            cv2.LINE_AA,
        )
        frames.append(img)

    encode_browser_playable_video(frames, output_path, fps=fps)
    return output_path


class ThreadedVideoStream:
    """Decoupled background frame grabber with non-blocking latest-frame queue."""

    def __init__(
        self,
        source: int | str | Path = 0,
        target_width: int = TARGET_WIDTH,
        target_height: int = TARGET_HEIGHT,
        target_fps: float = TARGET_FPS,
        loop_file: bool = True,
    ) -> None:
        self.source = source
        self.target_width = target_width
        self.target_height = target_height
        self.target_fps = target_fps
        self.loop_file = loop_file

        self._queue: queue.Queue[FramePacket] = queue.Queue(maxsize=CAPTURE_QUEUE_SIZE)
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._cap: Optional[cv2.VideoCapture] = None

        self.is_file_source: bool = not isinstance(source, int)
        self.is_opened: bool = False
        self.status_message: str = "Initializing stream..."
        self.source_fps: float = target_fps
        self._frame_count: int = 0
        self._latest_packet: Optional[FramePacket] = None

    def _open_capture(self) -> Optional[cv2.VideoCapture]:
        if isinstance(self.source, int):
            if sys.platform.startswith("win"):
                cap = cv2.VideoCapture(self.source, cv2.CAP_DSHOW)
                if cap.isOpened():
                    self.status_message = f"Webcam {self.source} opened (CAP_DSHOW)."
                    return cap
                cap.release()
            cap = cv2.VideoCapture(self.source)
            if cap.isOpened():
                self.status_message = f"Webcam {self.source} opened (default backend)."
                return cap
            cap.release()
            return None

        path_str = str(self.source)
        cap = cv2.VideoCapture(path_str)
        if cap.isOpened():
            self.status_message = f"Video file opened: {Path(path_str).name}"
            return cap
        cap.release()
        return None

    def start(self) -> Tuple[bool, str]:
        """Start background acquisition thread. Returns (success, status_message)."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return True, self.status_message

            self._cap = self._open_capture()
            if self._cap is None:
                self.is_opened = False
                self.status_message = (
                    f"Unable to open source '{self.source}'. Switching to fallback recommended."
                )
                return False, self.status_message

            if not self.is_file_source:
                self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.target_width))
                self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.target_height))
                self._cap.set(cv2.CAP_PROP_FPS, float(self.target_fps))
                self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            reported_fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 0.0)
            self.source_fps = reported_fps if 5.0 <= reported_fps <= 120.0 else self.target_fps
            self.is_opened = True
            self._stop_event.clear()

            self._thread = threading.Thread(target=self._capture_loop, daemon=True)
            self._thread.start()
            return True, self.status_message

    def _capture_loop(self) -> None:
        assert self._cap is not None
        frame_interval = 1.0 / max(self.source_fps, 1.0)
        last_t = time.perf_counter()
        ema_fps = self.source_fps
        source_label = f"Cam {self.source}" if isinstance(self.source, int) else Path(str(self.source)).name

        while not self._stop_event.is_set():
            loop_start = time.perf_counter()
            ok, frame = self._cap.read()
            if not ok or frame is None:
                if self.is_file_source and self.loop_file:
                    self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                time.sleep(0.01)
                continue

            if frame.shape[1] != self.target_width or frame.shape[0] != self.target_height:
                frame = cv2.resize(
                    frame,
                    (self.target_width, self.target_height),
                    interpolation=cv2.INTER_LINEAR,
                )

            now = time.perf_counter()
            dt = max(now - last_t, 1e-4)
            last_t = now
            ema_fps = 0.85 * ema_fps + 0.15 * (1.0 / dt)
            self._frame_count += 1

            packet = FramePacket(
                frame_bgr=frame,
                timestamp_s=now,
                measured_fps=float(np.clip(ema_fps, 5.0, 120.0)),
                frame_index=self._frame_count,
                source_label=source_label,
            )

            with self._lock:
                self._latest_packet = packet

            # Keep queue fresh (drop oldest frame to avoid latency buildup)
            if self._queue.full():
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    pass
            try:
                self._queue.put_nowait(packet)
            except queue.Full:
                pass

            if self.is_file_source:
                elapsed = time.perf_counter() - loop_start
                sleep_s = frame_interval - elapsed
                if sleep_s > 0.001:
                    time.sleep(sleep_s)

    def read(self, timeout_s: float = 0.05) -> Optional[FramePacket]:
        """Retrieve the freshest frame packet without blocking the UI."""
        try:
            pkt = self._queue.get(timeout=timeout_s)
            while not self._queue.empty():
                try:
                    pkt = self._queue.get_nowait()
                except queue.Empty:
                    break
            return pkt
        except queue.Empty:
            with self._lock:
                return self._latest_packet

    def stop(self) -> None:
        """Cleanly terminate the background thread and release VideoCapture."""
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        with self._lock:
            if self._cap is not None:
                self._cap.release()
                self._cap = None
            self.is_opened = False
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
