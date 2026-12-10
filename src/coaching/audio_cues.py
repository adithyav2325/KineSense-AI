"""Non-blocking offline voice coaching queue via pyttsx3."""

from __future__ import annotations

import logging
import queue
import threading
import time
from typing import Optional

from config import AUDIO_COOLDOWN_S

logger = logging.getLogger(__name__)


class NonBlockingAudioCoach:
    """Background-thread TTS queue with cooldown rate-limiting and zero UI blocking."""

    def __init__(self, cooldown_s: float = AUDIO_COOLDOWN_S, enabled: bool = True) -> None:
        self.cooldown_s = float(cooldown_s)
        self.enabled = enabled
        self._queue: queue.Queue[str] = queue.Queue(maxsize=4)
        self._stop_event = threading.Event()
        self._last_spoken_t: float = 0.0
        self._last_phrase: str = ""
        self._worker: Optional[threading.Thread] = None
        self.tts_available: bool = False

        if self.enabled:
            self._start_worker()

    def _start_worker(self) -> None:
        self._worker = threading.Thread(target=self._run_loop, daemon=True)
        self._worker.start()

    def _run_loop(self) -> None:
        engine = None
        try:
            import pyttsx3  # type: ignore

            engine = pyttsx3.init()
            engine.setProperty("rate", 175)
            self.tts_available = True
        except Exception as exc:  # noqa: BLE001
            logger.debug("pyttsx3 unavailable (%s); audio cues muted.", exc)
            self.tts_available = False
            return

        while not self._stop_event.is_set():
            try:
                text = self._queue.get(timeout=0.25)
            except queue.Empty:
                continue
            if not self.enabled:
                continue
            try:
                engine.say(text)
                engine.runAndWait()
            except Exception as exc:  # noqa: BLE001
                logger.debug("TTS playback error: %s", exc)

    def speak(self, text: str, force: bool = False) -> bool:
        """Enqueue a short coaching cue if enabled and outside cooldown window."""
        if not self.enabled or not text.strip():
            return False

        now = time.monotonic()
        if not force:
            if (now - self._last_spoken_t) < self.cooldown_s:
                return False
            if text == self._last_phrase and (now - self._last_spoken_t) < self.cooldown_s * 2.0:
                return False

        self._last_spoken_t = now
        self._last_phrase = text
        if self._queue.full():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
        try:
            self._queue.put_nowait(text.strip())
            return True
        except queue.Full:
            return False

    def stop(self) -> None:
        """Terminate background TTS worker cleanly."""
        self._stop_event.set()
        if self._worker is not None and self._worker.is_alive():
            self._worker.join(timeout=1.0)
