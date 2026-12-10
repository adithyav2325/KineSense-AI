"""Model asset verification and auto-download utility for KineSense-AI."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Tuple

import requests

from config import MODEL_URLS, MODELS_DIR

logger = logging.getLogger(__name__)


def ensure_model_file(filename: str, timeout_s: float = 60.0) -> Tuple[Path, bool, str]:
    """Ensure a model file exists in `./models/`, downloading if absent.

    Returns:
        Tuple of (model_path, available, status_message).
    """
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    target = MODELS_DIR / filename
    if target.exists() and target.stat().st_size > 10_000:
        return target, True, f"Ready: {target.name}"

    url = MODEL_URLS.get(filename)
    if not url:
        return target, False, f"No download URL registered for {filename}"

    tmp_path = target.with_suffix(target.suffix + ".part")
    try:
        logger.info("Downloading %s from %s ...", filename, url)
        with requests.get(url, stream=True, timeout=timeout_s) as resp:
            resp.raise_for_status()
            with open(tmp_path, "wb") as fh:
                for chunk in resp.iter_content(chunk_size=1024 * 128):
                    if chunk:
                        fh.write(chunk)
        if tmp_path.stat().st_size < 10_000:
            tmp_path.unlink(missing_ok=True)
            return target, False, f"Downloaded file {filename} was unexpectedly small."
        tmp_path.replace(target)
        return target, True, f"Downloaded: {filename}"
    except Exception as exc:  # noqa: BLE001
        tmp_path.unlink(missing_ok=True)
        cmd_hint = f'curl -L "{url}" -o "{target}"'
        return target, False, f"Auto-download failed ({exc}). Manual command: {cmd_hint}"


def ensure_all_models() -> Dict[str, Tuple[Path, bool, str]]:
    """Verify or download all core vision model assets."""
    return {name: ensure_model_file(name) for name in MODEL_URLS}
