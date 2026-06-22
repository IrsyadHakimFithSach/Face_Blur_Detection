"""Peace-sign detection via MediaPipe Hands (Tasks API).

mediapipe 0.10.35 dropped the legacy mp.solutions API, so this uses
mp.tasks.vision.HandLandmarker. The 21 landmark indices are identical.
"""
import os
import urllib.request

# Landmark IDs (MediaPipe 21-point model)
INDEX_TIP, INDEX_PIP = 8, 6
MIDDLE_TIP, MIDDLE_PIP = 12, 10
RING_TIP, RING_PIP = 16, 14
PINKY_TIP, PINKY_PIP = 20, 18

_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
              "hand_landmarker/float16/1/hand_landmarker.task")
_MODEL_PATH = os.path.join(os.path.dirname(__file__), "hand_landmarker.task")

# Canonical 21-point hand skeleton edges (drawing only).
_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]


def is_peace(lm):
    """True if one hand's 21 landmarks form a peace sign.

    lm: sequence of 21 objects with .y (normalized, 0=top, 1=bottom).
    Index+middle raised (tip above pip), ring+pinky folded.
    """
    # ponytail: thumb check skipped; the 4-finger pattern alone is enough for peace.
    return (
        lm[INDEX_TIP].y < lm[INDEX_PIP].y
        and lm[MIDDLE_TIP].y < lm[MIDDLE_PIP].y
        and lm[RING_TIP].y > lm[RING_PIP].y
        and lm[PINKY_TIP].y > lm[PINKY_PIP].y
    )


def _ensure_model(path):
    if not os.path.exists(path):
        print("Downloading hand_landmarker.task (~7MB) ...")
        urllib.request.urlretrieve(_MODEL_URL, path)
    return path


class HandDetector:
    def __init__(self, max_num_hands=2, min_detection_confidence=0.7,
                 min_tracking_confidence=0.6, model_path=None):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
        self._mp = mp
        path = _ensure_model(model_path or _MODEL_PATH)
        opts = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=path),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=max_num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(opts)
        self._t = 0  # VIDEO mode needs a strictly increasing timestamp (ms)

    def detect(self, frame, draw=True):
        """Return (peace_detected, annotated_frame, hands_count)."""
        import cv2
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  # MediaPipe wants RGB
        mp_img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        self._t += 33  # ~30fps; only needs to be monotonically increasing
        result = self._landmarker.detect_for_video(mp_img, self._t)
        peace = False
        hands = result.hand_landmarks or []
        for lm in hands:
            if is_peace(lm):
                peace = True
            if draw:
                _draw_hand(frame, lm)
        return peace, frame, len(hands)

    def close(self):
        self._landmarker.close()


def _draw_hand(frame, lm):
    import cv2
    h, w = frame.shape[:2]
    pts = [(int(p.x * w), int(p.y * h)) for p in lm]
    for a, b in _CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (255, 255, 255), 2)
    for x, y in pts:
        cv2.circle(frame, (x, y), 4, (0, 0, 255), -1)


if __name__ == "__main__":
    class L:
        def __init__(self, y): self.y = y

    def hand(peace):
        ys = [0.5] * 21
        pairs = [(INDEX_TIP, INDEX_PIP), (MIDDLE_TIP, MIDDLE_PIP),
                 (RING_TIP, RING_PIP), (PINKY_TIP, PINKY_PIP)]
        for tip, pip in pairs:                 # folded: tip below pip
            ys[tip], ys[pip] = 0.6, 0.4
        if peace:                              # raise index + middle
            ys[INDEX_TIP] = ys[MIDDLE_TIP] = 0.2
        return [L(y) for y in ys]

    assert is_peace(hand(True))
    assert not is_peace(hand(False))
    print("hand_detector self-check ok")
