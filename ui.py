"""OpenCV composite: 3D viewport, webcam panel, status panel, controls strip."""
from __future__ import annotations

import math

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
PANEL = (18, 20, 23)
TEXT = (245, 245, 245)
MUTED = (170, 175, 185)
ALERT = (60, 60, 255)
GOOD = (90, 220, 120)
ACCENT = (255, 200, 120)
LABEL = (120, 200, 255)


def _text(image, text, org, scale=0.55, color=TEXT, thickness=1):
    cv2.putText(
        image, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA
    )


def render(frame, hand, session, cfg, scene=None):
    width = cfg.ui.viewport_width
    height = cfg.ui.viewport_height
    view = _viewport(session, cfg, scene, width, height)
    camera = _camera_panel(frame, hand, session, cfg)
    status = _status_panel(session, cfg)
    right = np.vstack((camera, status))
    strip = _controls_strip(width + cfg.ui.camera_width, cfg.ui.strip_height, session)
    return np.vstack((np.hstack((view, right)), strip))


def _viewport(session, cfg, scene, width, height):
    if scene is None:
        panel = np.full((height, width, 3), BACKGROUND, dtype=np.uint8)
        message = "3D renderer unavailable - check the VTK install"
        _text(panel, message, (40, height // 2), 0.7, ALERT, 2)
        return panel
    image = scene.render(session.arm)
    if image.shape[:2] != (height, width):
        image = cv2.resize(image, (width, height))

    mode = session.mode if session.stage == "idle" else f"{session.mode} / {session.stage}"
    _text(image, "3D VIEW", (16, 28), 0.6, MUTED, 2)
    _text(image, mode, (16, height - 40), 0.6, TEXT, 2)
    _text(image, session.status, (16, height - 14), 0.5, MUTED)
    _text(image, "drag = orbit   wheel = zoom", (width - 300, 28), 0.45, MUTED)

    if session.estop or session.paused:
        label = "EMERGENCY STOP" if session.estop else "PAUSED"
        top = height // 2 - 40
        cv2.rectangle(image, (0, top), (width, top + 60), (0, 0, 0), -1)
        _text(image, label, (width // 2 - 130, top + 42), 0.9, ALERT, 2)
    return image


def _camera_panel(frame, hand, session, cfg):
    width, height = cfg.ui.camera_width, cfg.ui.camera_height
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
    _text(panel, "WEBCAM / TRACKING", (16, height - 16), 0.45, MUTED)
    return panel


def _status_line(panel, y, label, value, color=TEXT):
    _text(panel, label, (16, y), 0.42, LABEL)
    _text(panel, value, (150, y), 0.5, color)


def _status_panel(session, cfg):
    width = cfg.ui.camera_width
    height = cfg.ui.viewport_height - cfg.ui.camera_height
    panel = np.full((height, width, 3), PANEL, dtype=np.uint8)
    arm = session.arm

    gesture = session.last_hand.gesture.upper() if session.last_hand else "NONE"
    _text(panel, "ROBOT STATUS", (16, 26), 0.5, MUTED, 2)
    y = 58
    _status_line(panel, y, "GESTURE", gesture, GOOD if gesture != "NONE" else MUTED)
    y += 30
    _status_line(panel, y, "CALIB", "yes" if session.cal_center else "no",
                 GOOD if session.cal_center else MUTED)
    y += 30
    grip = "CLOSED" if arm.gripper < 0.5 else "OPEN"
    extra = " held" if arm.held else " delivered" if arm.delivered else ""
    _status_line(panel, y, "GRIPPER", f"{grip} {arm.gripper:.2f}{extra}",
                 GOOD if arm.held else TEXT)
    y += 30
    _status_line(panel, y, "SENS", f"{session.sensitivity:.2f}")
    y += 34

    hx, hy, hz = arm.hold_point()
    _text(panel, "TOOL XYZ (m)", (16, y), 0.42, LABEL)
    y += 26
    _text(panel, f"x {hx:+.2f}   y {hy:+.2f}   z {hz:+.2f}", (16, y), 0.5, TEXT)
    y += 32

    yaw, j1, j2, j3 = (math.degrees(a) for a in arm.joints)
    _text(panel, "JOINTS (deg)", (16, y), 0.42, LABEL)
    y += 26
    _text(panel, f"yaw {yaw:+.0f}  shoulder {j1:+.0f}", (16, y), 0.48, TEXT)
    y += 24
    _text(panel, f"elbow {j2:+.0f}  wrist {j3:+.0f}", (16, y), 0.48, TEXT)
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
        "GESTURES  open hand = steer yaw + height   pinch = gripper   fist = auto pick + place"
        f"   palm = drop   (sensitivity {session.sensitivity:.2f})",
        (16, 56),
        0.52,
        MUTED,
    )
    _text(
        strip,
        "AUTO  approach > reach > grip > lift > carry > wait for palm > release > home",
        (16, 82),
        0.48,
        ACCENT,
    )
    return strip
