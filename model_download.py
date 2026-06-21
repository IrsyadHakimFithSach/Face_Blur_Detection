"""
model_download.py
-----------------
Locate (and if needed, download once) the YuNet face-detection ONNX model.
"""

from __future__ import annotations

import logging
import os
import urllib.request
from typing import Optional

logger = logging.getLogger(__name__)

MODEL_FILENAME = "face_detection_yunet_2023mar.onnx"
MODEL_URL = (
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/"
    "models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
_MIN_VALID_BYTES = 100_000  # real model ~227 KB; an LFS pointer is ~131 B


def ensure_yunet_model(models_dir: str = "models") -> Optional[str]:
    """
    Return an absolute path to the YuNet model, downloading it once if missing.

    Returns None if the model cannot be obtained (e.g. offline) so callers can
    fall back to another detector.
    """
    os.makedirs(models_dir, exist_ok=True)
    dest = os.path.abspath(os.path.join(models_dir, MODEL_FILENAME))

    if os.path.exists(dest) and os.path.getsize(dest) >= _MIN_VALID_BYTES:
        return dest

    tmp = dest + ".part"
    try:
        logger.info("Downloading YuNet model -> %s", dest)
        urllib.request.urlretrieve(MODEL_URL, tmp)
        if os.path.getsize(tmp) < _MIN_VALID_BYTES:
            logger.warning("Downloaded file too small (LFS pointer or error page); discarding.")
            return None
        os.replace(tmp, dest)  # atomic; tmp no longer exists afterwards
        logger.info("YuNet model ready (%d bytes).", os.path.getsize(dest))
        return dest
    except Exception as exc:  # noqa: BLE001 — any failure => fall back to caller's default
        logger.warning("Could not download YuNet model: %s", exc)
        return None
    finally:
        # Single cleanup point: remove the temp file on the too-small or error
        # paths (on success os.replace already moved it, so this is a no-op).
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
