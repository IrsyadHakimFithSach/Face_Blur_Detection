"""
tracker.py
----------
FaceTracker: turn per-frame raw face detections into temporally stable boxes.

Reduces flicker by (1) persisting a face for a few frames when it is briefly
lost, and (2) smoothing box positions with an exponential moving average (EMA).
Pure logic — no OpenCV — so it is trivial to unit test.
"""

from __future__ import annotations

import itertools
import math
from typing import List, Tuple

Box = Tuple[int, int, int, int]  # (x, y, w, h)


class _Track:
    __slots__ = ("id", "x", "y", "w", "h", "misses", "hits")

    def __init__(self, tid: int, box: Tuple[float, float, float, float]) -> None:
        self.id = tid
        self.x, self.y, self.w, self.h = box
        self.misses = 0
        self.hits = 1

    def center(self) -> Tuple[float, float]:
        return self.x + self.w / 2.0, self.y + self.h / 2.0

    def mean_side(self) -> float:
        return (self.w + self.h) / 2.0

    def as_box(self) -> Box:
        return (
            int(round(self.x)),
            int(round(self.y)),
            int(round(self.w)),
            int(round(self.h)),
        )


class FaceTracker:
    """
    Match faces across frames, persist briefly-lost faces, smooth positions.

    Parameters
    ----------
    max_misses : int
        Consecutive undetected frames a track may survive before being dropped.
        Higher = more persistence (less flicker), slower to forget.
    ema_alpha : float
        Smoothing weight in [0, 1]. new = alpha*detection + (1-alpha)*old.
        Higher = snappier; lower = smoother.
    match_dist_frac : float
        A detection matches a track if their centers are closer than
        match_dist_frac * track.mean_side().
    """

    def __init__(
        self,
        max_misses: int = 6,
        ema_alpha: float = 0.5,
        match_dist_frac: float = 0.6,
    ) -> None:
        self.max_misses = max_misses
        self.ema_alpha = ema_alpha
        self.match_dist_frac = match_dist_frac
        self._tracks: List[_Track] = []
        self._ids = itertools.count(1)

    def reset(self) -> None:
        """Forget all tracks (e.g. when the camera stops)."""
        self._tracks = []

    def update(self, detections: List[Box]) -> List[Box]:
        """Consume this frame's raw detections; return stable boxes."""
        dets = [
            (float(x), float(y), float(w), float(h)) for (x, y, w, h) in detections
        ]
        unmatched_tracks = set(range(len(self._tracks)))
        unmatched_dets = set(range(len(dets)))

        # Build candidate pairs within match distance, then assign greedily
        # nearest-first so each track/detection is used at most once.
        pairs = []
        for ti, tr in enumerate(self._tracks):
            tcx, tcy = tr.center()
            limit = self.match_dist_frac * tr.mean_side()
            for di, (dx, dy, dw, dh) in enumerate(dets):
                dcx, dcy = dx + dw / 2.0, dy + dh / 2.0
                dist = math.hypot(tcx - dcx, tcy - dcy)
                if dist <= limit:
                    pairs.append((dist, ti, di))
        pairs.sort(key=lambda p: p[0])
        for _dist, ti, di in pairs:
            if ti in unmatched_tracks and di in unmatched_dets:
                self._apply_match(self._tracks[ti], dets[di])
                unmatched_tracks.discard(ti)
                unmatched_dets.discard(di)

        # Age unmatched tracks.
        for ti in unmatched_tracks:
            self._tracks[ti].misses += 1

        # Spawn tracks for unmatched detections.
        for di in unmatched_dets:
            self._tracks.append(_Track(next(self._ids), dets[di]))

        # Drop expired tracks.
        self._tracks = [t for t in self._tracks if t.misses <= self.max_misses]

        return [t.as_box() for t in self._tracks]

    def _apply_match(
        self, tr: _Track, det: Tuple[float, float, float, float]
    ) -> None:
        a = self.ema_alpha
        dx, dy, dw, dh = det
        tr.x = a * dx + (1 - a) * tr.x
        tr.y = a * dy + (1 - a) * tr.y
        tr.w = a * dw + (1 - a) * tr.w
        tr.h = a * dh + (1 - a) * tr.h
        tr.misses = 0
        tr.hits += 1
