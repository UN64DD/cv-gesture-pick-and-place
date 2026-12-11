"""OpenCV rendering: camera panel, simulation panel, controls strip."""
from __future__ import annotations

import cv2
import numpy as np

CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)

BACKGROUND = (28, 30, 34)
BENCH = (90, 90, 96)
ARM_COLOR = (230, 230, 235)
JOINT_COLOR = (120, 200, 255)
CUBE_COLOR = (60, 60, 230)
BIN_COLOR = (200, 130, 40)
TEXT = (245, 245, 245)
MUTED = (170, 175, 185)
ALERT = (60, 60, 255)
GOOD = (90, 220, 120)

WORLD_SPAN_X = 1.20
WORLD_SPAN_Y = 0.94


def _text(image, text, org, scale=0.55, color=TEXT, thickness=1):
    cv2.putText(
        image, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA
    )


class _View:
    """World metres -> panel pixels (y up)."""

    def __init__(self, width, height):
        self.width = width
        self.height = height
        self.scale = min(width / WORLD_SPAN_X, height / WORLD_SPAN_Y)
        self.offset_x = 0.02
        self.offset_y = 0.02

    def point(self, x, y):
        return (
            int((x - self.offset_x) * self.scale),
            int(self.height - (y - self.offset_y) * self.scale),
        )


def render(frame, hand, session, cfg):
    width = cfg.ui.panel_width
    height = cfg.ui.panel_height
    left = _camera_panel(frame, hand, session, cfg, width, height)
    right = _sim_panel(session, cfg, width, height)
    strip = _controls_strip(width * 2, 96, session)
    return np.vstack((np.hstack((left, right)), strip))


def _camera_panel(frame, hand, session, cfg, width, height):
    panel = np.full((height, width, 3), BACKGROUND, dtype=np.uint8)
    if frame is not None:
        panel[:] = cv2.resize(frame, (width, height))
    if hand is not None and cfg.ui.show_landmarks and len(hand.landmarks) >= 21:
        points = [(int(x * width), int(y * height)) for x, y in hand.landmarks]
        for a, b in CONNECTIONS:
            cv2.line(panel, points[a], points[b], (0, 255, 180), 1)
        for point in points:
            cv2.circle(panel, point, 3, (0, 200, 255), -1)

    label = hand.gesture.upper() if hand is not None else "NO HAND"
    _text(panel, label, (16, 30), 0.7, GOOD if hand is not None else MUTED, 2)
    if hand is not None and hand.gesture in ("fist", "palm"):
        progress = session.tracker.progress(session.now_ms)
        _text(panel, "HOLD", (16, 62), 0.5, TEXT)
        cv2.rectangle(panel, (76, 49), (276, 63), (80, 80, 86), -1)
        cv2.rectangle(panel, (76, 49), (76 + int(200 * progress), 63), GOOD, -1)

    mode = session.mode if session.stage == "idle" else f"{session.mode} / {session.stage}"
    _text(panel, mode, (16, height - 44), 0.6, TEXT, 2)
    _text(panel, session.status, (16, height - 16), 0.5, MUTED)

    if session.estop or session.paused:
        message = "EMERGENCY STOP" if session.estop else "PAUSED"
        top = int(height * 0.5) - 40
        cv2.rectangle(panel, (0, top), (width, top + 60), (0, 0, 0), -1)
        _text(panel, message, (int(width * 0.5) - 130, top + 42), 0.9, ALERT, 2)
    return panel


def _sim_panel(session, cfg, width, height):
    panel = np.full((height, width, 3), BACKGROUND, dtype=np.uint8)
    view = _View(width, height)
    world = cfg.world
    arm = session.arm
    base, elbow, wrist, hold = arm.forward()

    _text(panel, "SIM", (14, 26), 0.6, MUTED, 2)
    cv2.line(
        panel,
        view.point(0.0, world.table_height),
        view.point(WORLD_SPAN_X, world.table_height),
        BENCH,
        6,
    )

    bin_left = view.point(world.bin_center - world.bin_half_width, world.table_height)
    bin_top = view.point(world.bin_center + world.bin_half_width, world.bin_rim)
    cv2.rectangle(
        panel, (bin_left[0], bin_top[1]), (bin_top[0], bin_left[1]), BIN_COLOR, 2
    )
    _text(panel, "BIN", (bin_left[0] + 8, bin_top[1] + 20), 0.45, BIN_COLOR)

    half = world.cube_size / 2.0
    cv2.rectangle(
        panel,
        view.point(arm.cube[0] - half, arm.cube[1] + half),
        view.point(arm.cube[0] + half, arm.cube[1] - half),
        CUBE_COLOR,
        -1,
    )

    cv2.line(
        panel,
        view.point(base[0], world.table_height),
        view.point(base[0], base[1]),
        (70, 74, 82),
        8,
    )
    cv2.line(panel, view.point(*base), view.point(*elbow), ARM_COLOR, 7)
    cv2.line(panel, view.point(*elbow), view.point(*wrist), ARM_COLOR, 5)
    for point, radius in ((base, 7), (elbow, 5), (wrist, 4)):
        cv2.circle(panel, view.point(*point), radius, JOINT_COLOR, -1)

    jaw = 0.012 + 0.020 * arm.gripper
    for sign in (-1, 1):
        cv2.line(
            panel,
            view.point(hold[0] + sign * jaw * 0.25, hold[1]),
            view.point(hold[0] + sign * jaw, hold[1] - 0.035),
            ARM_COLOR,
            2,
        )

    cv2.drawMarker(
        panel,
        view.point(*arm.target_hold()),
        (120, 200, 255),
        cv2.MARKER_CROSS,
        12,
        1,
    )
    return panel


def _controls_strip(width, height, session):
    strip = np.full((height, width, 3), (18, 20, 23), dtype=np.uint8)
    _text(
        strip,
        "KEYS  C calibrate   R reset   P pause   E emergency stop   +/- sensitivity   Q quit",
        (16, 28),
        0.52,
        TEXT,
    )
    _text(
        strip,
        "GESTURES  fist = pick + place   palm = drop + home   pinch = gripper   open hand = steer"
        f"   (sensitivity {session.sensitivity:.2f})",
        (16, 56),
        0.52,
        MUTED,
    )
    _text(
        strip,
        "AUTO  approach > reach > grip > lift > carry > wait for palm > release > home",
        (16, 82),
        0.48,
        MUTED,
    )
    return strip
