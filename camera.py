"""
camera.py
---------
CameraManager: thread-safe webcam capture with graceful start/stop lifecycle.
"""

import threading
import time
import logging
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class CameraManager:
    """
    Manages a webcam capture loop running in a background thread.

    The capture loop reads frames as fast as the camera allows and
    stores the latest frame in memory. Consumers call :meth:`get_frame`
    at any rate without blocking the camera thread.

    Usage
    -----
    >>> cam = CameraManager()
    >>> cam.start(camera_index=0)
    >>> frame = cam.get_frame()   # returns np.ndarray or None
    >>> cam.stop()
    """

    def __init__(self) -> None:
        self._cap: Optional[cv2.VideoCapture] = None
        self._frame: Optional[np.ndarray] = None
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._camera_index: int = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def start(self, camera_index: int = 0) -> bool:
        """
        Open the webcam at *camera_index* and begin capture.

        Parameters
        ----------
        camera_index : int
            Index of the capture device (0 = default webcam).

        Returns
        -------
        bool
            True if the camera opened successfully, False otherwise.
        """
        if self._running:
            self.stop()

        self._camera_index = camera_index
        cap = cv2.VideoCapture(camera_index)

        if not cap.isOpened():
            logger.error("Cannot open camera at index %d", camera_index)
            cap.release()
            return False

        # Optional: request a reasonable resolution
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        self._cap = cap
        self._running = True

        self._thread = threading.Thread(
            target=self._capture_loop,
            name="CameraCapture",
            daemon=True,   # thread dies automatically when the main thread exits
        )
        self._thread.start()
        logger.info("Camera %d started.", camera_index)
        return True

    def stop(self) -> None:
        """
        Stop the capture loop and release the camera device.

        Safe to call even when the camera is not running.
        """
        self._running = False

        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
            self._thread = None

        if self._cap is not None:
            self._cap.release()
            self._cap = None

        with self._lock:
            self._frame = None

        logger.info("Camera stopped.")

    def is_running(self) -> bool:
        """Return True while the capture loop is active."""
        return self._running

    def get_frame(self) -> Optional[np.ndarray]:
        """
        Return the most recently captured frame, or None if unavailable.

        Thread-safe: may be called from any thread.

        Returns
        -------
        np.ndarray or None
            BGR image as a NumPy array, or None if no frame is ready yet.
        """
        with self._lock:
            if self._frame is None:
                return None
            # Return a copy so the caller can modify it safely
            return self._frame.copy()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _capture_loop(self) -> None:
        """
        Background thread: continuously read frames from the camera.

        Exits when :attr:`_running` becomes False or the camera
        reports an error / disconnection.
        """
        consecutive_failures = 0
        max_failures = 30  # ~1 second of failed reads at 30 fps

        while self._running:
            if self._cap is None or not self._cap.isOpened():
                logger.warning("Camera disconnected; stopping capture loop.")
                break

            ret, frame = self._cap.read()

            if not ret or frame is None:
                consecutive_failures += 1
                logger.debug("Frame read failed (%d/%d)", consecutive_failures, max_failures)

                if consecutive_failures >= max_failures:
                    logger.error("Too many consecutive read failures; stopping camera.")
                    break

                # Brief pause before retrying so we don't busy-spin on a dead device
                time.sleep(0.033)
                continue

            consecutive_failures = 0

            with self._lock:
                self._frame = frame

        # Ensure flag is cleared even if we exited due to an error
        self._running = False
        logger.info("Capture loop exited.")
