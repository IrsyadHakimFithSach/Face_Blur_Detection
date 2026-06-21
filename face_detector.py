"""
face_detector.py
----------------
FaceDetector: detect faces (YuNet DNN primary, Haar Cascade fallback) and
apply a feathered-ellipse Gaussian blur or debug bounding boxes.
"""

from __future__ import annotations

import logging
from typing import List, Tuple

import cv2
import numpy as np

from model_download import ensure_yunet_model

logger = logging.getLogger(__name__)

Box = Tuple[int, int, int, int]


class FaceDetector:
    """
    Detect faces and obscure them.

    Tries the pre-trained YuNet DNN first (robust to angles, gives a confidence
    score). If the model can't be loaded (e.g. offline), falls back to the
    classic Haar cascade so the app still runs. The active backend is exposed as
    ``self.backend`` ("YuNet" or "Haar").
    """

    def __init__(self, score_threshold: float = 0.8) -> None:
        self.score_threshold = score_threshold
        self.backend = "Haar"
        self._yunet = None
        self._yunet_size: Tuple[int, int] = (0, 0)
        self._classifier = None  # set on the Haar path; keeps the attr set predictable

        model_path = ensure_yunet_model()
        if model_path is not None:
            try:
                self._yunet = cv2.FaceDetectorYN.create(
                    model_path,
                    "",
                    (320, 320),
                    score_threshold,
                    0.3,    # nms_threshold
                    5000,   # top_k
                )
                self.backend = "YuNet"
                logger.info("Face detector backend: YuNet")
            except Exception as exc:  # noqa: BLE001
                logger.warning("YuNet init failed (%s); using Haar.", exc)
                self._yunet = None

        if self._yunet is None:
            cascade_path = (
                cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            )
            self._classifier = cv2.CascadeClassifier(cascade_path)
            if self._classifier.empty():
                raise RuntimeError(f"Failed to load Haar Cascade from: {cascade_path}")
            self.backend = "Haar"
            logger.info("Face detector backend: Haar")

    # ------------------------------------------------------------------
    # Detection
    # ------------------------------------------------------------------

    def detect_faces(self, frame: np.ndarray) -> List[Box]:
        """Return [(x, y, w, h), ...]; empty list when no faces / no frame."""
        if frame is None or frame.size == 0:
            return []
        if self._yunet is not None:
            return self._detect_yunet(frame)
        return self._detect_haar(frame)

    def _detect_yunet(self, frame: np.ndarray) -> List[Box]:
        h, w = frame.shape[:2]
        if (w, h) != self._yunet_size:
            self._yunet.setInputSize((w, h))
            self._yunet_size = (w, h)
        _, faces = self._yunet.detect(frame)
        if faces is None:
            return []
        result: List[Box] = []
        for row in faces:
            fx, fy, fw, fh = row[0], row[1], row[2], row[3]
            x1 = max(0, int(round(fx)))
            y1 = max(0, int(round(fy)))
            x2 = min(w, int(round(fx + fw)))
            y2 = min(h, int(round(fy + fh)))
            if x2 > x1 and y2 > y1:
                result.append((x1, y1, x2 - x1, y2 - y1))
        return result

    def _detect_haar(self, frame: np.ndarray) -> List[Box]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        faces = self._classifier.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30),
            flags=cv2.CASCADE_SCALE_IMAGE,
        )
        if len(faces) == 0:
            return []
        return [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in faces]

    # ------------------------------------------------------------------
    # Obscuring
    # ------------------------------------------------------------------

    def blur_faces(
        self,
        frame: np.ndarray,
        face_rects: List[Box],
        blur_strength: int = 51,
    ) -> np.ndarray:
        """
        Blur each face inside a soft-edged (feathered) ellipse.

        A blurred copy of an expanded region is composited over the original
        through a Gaussian-feathered elliptical alpha mask, so there is no hard
        oval boundary.
        """
        if frame is None or frame.size == 0:
            return frame

        output = frame.copy()
        k = self._ensure_odd_kernel(blur_strength)
        H, W = frame.shape[:2]

        for (x, y, w, h) in face_rects:
            if w <= 0 or h <= 0:
                continue

            # Feather kernel scales with face size (always odd, >= 7).
            fk = self._ensure_odd_kernel(max(7, int(0.18 * min(w, h))))

            # Ellipse geometry (slightly taller to cover chin/forehead).
            cx_full = x + w / 2.0
            cy_full = y + h / 2.0
            ax = max(1, int(round(w / 2.0)))
            ay = max(1, int(round(h / 2.0 * 1.15)))

            # ROI = ellipse bbox + feather margin, clipped to the frame.
            rx1 = max(0, int(cx_full - ax - fk))
            ry1 = max(0, int(cy_full - ay - fk))
            rx2 = min(W, int(cx_full + ax + fk) + 1)
            ry2 = min(H, int(cy_full + ay + fk) + 1)
            if rx2 <= rx1 or ry2 <= ry1:
                continue

            # Read from the running `output`: overlapping faces each get the
            # full blur effect (a second rect blurs the already-blurred patch).
            roi = output[ry1:ry2, rx1:rx2]
            blurred = cv2.GaussianBlur(roi, (k, k), 0)

            mask = np.zeros(roi.shape[:2], dtype=np.uint8)
            cx = int(round(cx_full - rx1))
            cy = int(round(cy_full - ry1))
            cv2.ellipse(mask, (cx, cy), (ax, ay), 0, 0, 360, 255, thickness=-1)
            mask = cv2.GaussianBlur(mask, (fk, fk), 0)

            alpha = (mask.astype(np.float32) / 255.0)[:, :, np.newaxis]
            roi_out = (
                roi.astype(np.float32) * (1.0 - alpha)
                + blurred.astype(np.float32) * alpha
            )
            output[ry1:ry2, rx1:rx2] = roi_out.astype(np.uint8)

        return output

    def draw_boxes(self, frame: np.ndarray, face_rects: List[Box]) -> np.ndarray:
        """Draw green debug rectangles around detected faces."""
        if frame is None or frame.size == 0:
            return frame
        output = frame.copy()
        for (x, y, w, h) in face_rects:
            cv2.rectangle(output, (x, y), (x + w, y + h), (0, 255, 0), 2)
        return output

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _ensure_odd_kernel(value: int) -> int:
        """Odd kernel size clamped to [5, 99] (GaussianBlur needs odd)."""
        value = max(5, min(99, int(value)))
        if value % 2 == 0:
            value -= 1
        return value
