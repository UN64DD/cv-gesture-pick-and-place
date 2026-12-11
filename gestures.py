"""Hand landmark classification, hold tracking, and smoothing."""
from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class HandSample:
    palm: tuple[float, float]
    gesture: str = "none"
    landmarks: list = field(default_factory=list)
    pinch: float = 1.0


# Landmark triples: (mcp, pip, tip) for index, middle, ring, pinky.
FINGERS = ((5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20))


def _distance(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def classify(landmarks, aspect=1.0, pinch_ratio=0.32):
    """Return (gesture, pinch) from 21 normalized (x, y) landmarks."""
    if len(landmarks) < 21:
        return "none", 1.0
    # Stretch x by the frame aspect so distances are isotropic.
    points = [(point[0] * aspect, point[1]) for point in landmarks]
    wrist = points[0]
    palm_length = _distance(wrist, points[9]) or 1e-6
    extended = [
        _distance(points[tip], wrist) > _distance(points[pip], wrist) * 1.08
        for _, pip, tip in FINGERS
    ]
    pinch = _distance(points[4], points[8]) / palm_length
    if extended[0] and pinch < pinch_ratio:
        return "pinch", pinch
    if sum(extended) <= 1:
        return "fist", pinch
    if sum(extended) >= 4:
        return "palm", pinch
    return "none", pinch


class GestureTracker:
    """Fires one event per continuous hold, bridging short hand loss."""

    def __init__(self, fist_hold_ms, palm_hold_ms, grace_ms):
        self.holds = {"fist": fist_hold_ms, "palm": palm_hold_ms}
        self.grace_ms = grace_ms
        self.state = "none"
        self.since = 0
        self.last_seen = 0
        self.fired = False

    def update(self, gesture, now_ms):
        if gesture in self.holds:
            if gesture != self.state:
                self.state = gesture
                self.since = now_ms
                self.fired = False
            self.last_seen = now_ms
        elif self.state != "none" and now_ms - self.last_seen > self.grace_ms:
            self.state = "none"
            self.fired = False
        if self.state in self.holds and not self.fired:
            if now_ms - self.since >= self.holds[self.state]:
                self.fired = True
                return [self.state]
        return []

    def progress(self, now_ms):
        if self.state not in self.holds:
            return 0.0
        need = self.holds[self.state]
        return min(1.0, max(0.0, (now_ms - self.since) / need))

    def reset(self):
        self.state = "none"
        self.fired = False


class Ema:
    """Exponential moving average; smoothing 0 = raw, 0.95 = very heavy."""

    def __init__(self, smoothing):
        self.alpha = 1.0 - min(max(smoothing, 0.0), 0.95)
        self.value = None

    def update(self, point):
        if self.value is None:
            self.value = (float(point[0]), float(point[1]))
        else:
            self.value = (
                self.value[0] + (point[0] - self.value[0]) * self.alpha,
                self.value[1] + (point[1] - self.value[1]) * self.alpha,
            )
        return self.value

    def reset(self):
        self.value = None
