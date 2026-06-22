"""Time-based gradual Gaussian blur controller."""
import time


class BlurController:
    def __init__(self, ramp_up_duration=1.25, ramp_down_duration=1.25,
                 max_kernel_size=51):
        self._up = ramp_up_duration
        self._down = ramp_down_duration
        self._max = max_kernel_size | 1   # force odd
        self._level = 0.0
        self._last = time.time()

    def update(self, peace_detected, now=None):
        """Ramp blur toward 1.0 (peace) or 0.0, by elapsed time not frames.

        `now` is injectable for tests; defaults to wall clock.
        """
        now = time.time() if now is None else now
        delta = now - self._last
        if peace_detected:
            self._level = min(1.0, self._level + delta / self._up)
        else:
            self._level = max(0.0, self._level - delta / self._down)
        self._last = now

    def apply(self, frame):
        if self._level <= 0.001:
            return frame
        k = int(self._level * self._max) | 1   # odd kernel, no branch
        if k < 3:
            return frame                        # blur too small to see
        import cv2
        return cv2.GaussianBlur(frame, (k, k), 0)

    @property
    def blur_percentage(self):
        return int(self._level * 100)


if __name__ == "__main__":
    bc = BlurController(ramp_up_duration=1.25, ramp_down_duration=1.25)
    bc._last = 0.0
    bc.update(True, now=1.25)                    # full ramp in exactly the window
    assert bc._level == 1.0 and bc.blur_percentage == 100, bc._level
    bc.update(False, now=1.25 + 0.625)           # half ramp-down
    assert abs(bc._level - 0.5) < 1e-9, bc._level
    bc.update(False, now=100)                    # clamps at 0, never negative
    assert bc._level == 0.0
    print("blur_controller self-check ok")
