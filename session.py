"""Interaction state machine: manual 3D steering, auto pick-and-place, keys."""
from __future__ import annotations

import math

from gestures import Ema, GestureTracker
from robot import RobotArm

MODE_MANUAL = "MANUAL"
MODE_AUTO = "AUTO"
TRAVEL_Z = 0.32
APPROACH_CLEARANCE = 0.12
MANUAL_RADIUS = 0.50


def _clamp(value, low, high):
    return low if value < low else high if value > high else value


class Session:
    def __init__(self, config):
        self.cfg = config
        self.arm = RobotArm(config.arm, config.world)
        self.ema = Ema(config.gesture.smoothing)
        self.tracker = GestureTracker(
            config.gesture.fist_hold_ms,
            config.gesture.palm_hold_ms,
            config.gesture.hand_lost_grace_ms,
        )
        self.sensitivity = config.gesture.sensitivity
        self.mode = MODE_MANUAL
        self.stage = "idle"
        self.paused = False
        self.estop = False
        self.cal_center = None
        self.last_hand = None
        self.now_ms = 0
        self.status = "Show an open hand, then hold a fist to pick the cube."

    # -- per-frame update -------------------------------------------------
    def update(self, dt, hand, now_ms):
        self.now_ms = now_ms
        self.last_hand = hand
        if self.estop or self.paused:
            return
        gesture = hand.gesture if hand is not None else "none"
        if hand is not None:
            self.ema.update(hand.palm)
            if self.cal_center is None:
                self.calibrate(hand.palm)
        events = self.tracker.update(gesture, now_ms)
        if self.mode == MODE_MANUAL:
            if "fist" in events:
                self.start_auto()
            else:
                self._manual(hand, gesture)
        else:
            self._advance_auto(events)
        self.arm.tick(dt)

    def _manual(self, hand, gesture):
        if hand is not None and self.ema.value is not None and self.cal_center is not None:
            self.steer(self._map(self.ema.value))
        self.arm.target_gripper = 0.0 if gesture == "pinch" else 1.0

    def steer(self, hold):
        self.arm.target_joints = list(self.arm.ik_to_hold(hold))

    def _map(self, palm):
        """Palm x steers base yaw, palm y steers tool height on a fixed radius."""
        arm = self.cfg.arm
        cx, cy = self.cal_center
        bx, by, _ = self.arm.base_point()
        yaw = _clamp((palm[0] - cx) * 2.2 * self.sensitivity, *arm.yaw_limits)
        low, high = arm.height_limits
        z = _clamp((low + high) / 2.0 - (palm[1] - cy) * 2.0 * self.sensitivity, low, high)
        return (
            bx + MANUAL_RADIUS * math.cos(yaw),
            by + MANUAL_RADIUS * math.sin(yaw),
            z,
        )

    # -- auto cycle -------------------------------------------------------
    def start_auto(self):
        if self.arm.delivered:
            self.status = "Cube already placed. Press R to reset."
            return
        if self.arm.held:
            self.status = "Cube in gripper - show a palm to drop it, R to reset."
            return
        self.mode = MODE_AUTO
        self.stage = "approach"
        self.arm.target_gripper = 1.0
        self.tracker.reset()
        self.status = "Auto: picking the cube."

    def _advance_auto(self, events):
        cube_x, cube_y, cube_z = self.arm.cube
        if self.stage == "approach":
            self.arm.target_gripper = 1.0
            self.steer((cube_x, cube_y, cube_z + APPROACH_CLEARANCE))
            if self.arm.at_target(0.03):
                self.stage = "reach"
        elif self.stage == "reach":
            self.steer((cube_x, cube_y, cube_z))
            if self.arm.at_target(0.015):
                self.stage = "grip"
        elif self.stage == "grip":
            self.arm.target_gripper = 0.0
            if self.arm.held:
                self.stage = "lift"
                self.status = "Auto: lifting the cube."
            elif self.arm.gripper <= 0.01:
                self.status = "Auto: missed the cube. Going home."
                self.stage = "home"
        elif self.stage == "lift":
            self.steer((cube_x, cube_y, TRAVEL_Z))
            if self.arm.at_target(0.03):
                self.stage = "carry"
        elif self.stage == "carry":
            bin_x, bin_y = self.cfg.world.bin_center
            self.steer((bin_x, bin_y, TRAVEL_Z))
            if self.arm.at_target(0.03):
                self.stage = "wait_drop"
                self.status = "Show an open palm to drop the cube."
        elif self.stage == "wait_drop":
            if "palm" in events:
                self.stage = "release"
        elif self.stage == "release":
            self.arm.target_gripper = 1.0
            if not self.arm.held:
                self.stage = "home"
                self.status = "Auto: going home."
        elif self.stage == "home":
            self.arm.target_joints = list(self.arm.home_joints())
            if self.arm.at_target(0.02):
                self.mode = MODE_MANUAL
                self.stage = "idle"
                self.tracker.reset()
                self.status = (
                    "Cube placed in the bin. Press R to run again."
                    if self.arm.delivered
                    else "Home. Hold a fist to pick the cube."
                )

    # -- operator actions -------------------------------------------------
    def calibrate(self, palm=None):
        if palm is None:
            if self.last_hand is not None:
                palm = self.last_hand.palm
            elif self.ema.value is not None:
                palm = self.ema.value
        if palm is None:
            self.status = "No hand seen - show your open hand to calibrate."
            return
        self.cal_center = (float(palm[0]), float(palm[1]))
        self.ema.reset()
        self.status = "Calibrated. Move your hand to steer the arm."

    def reset(self):
        self.arm.reset()
        self.tracker.reset()
        self.ema.reset()
        self.mode = MODE_MANUAL
        self.stage = "idle"
        self.paused = False
        self.estop = False
        self.status = "Reset. Hold a fist to pick the cube."

    def toggle_pause(self):
        self.paused = not self.paused
        self.tracker.reset()
        self.ema.reset()
        self.status = "Paused - press P to resume." if self.paused else "Resumed."

    def estop_now(self):
        self.estop = True
        self.paused = False
        self.arm.stop()
        self.mode = MODE_MANUAL
        self.stage = "idle"
        self.tracker.reset()
        self.status = "EMERGENCY STOP - press R to reset."

    def change_sensitivity(self, delta):
        self.sensitivity = _clamp(round(self.sensitivity + delta, 2), 0.25, 3.0)
        self.status = f"Sensitivity {self.sensitivity:.2f}"

    def handle_key(self, key):
        """Apply a keyboard command; return True to quit."""
        if key in ("q", "Q", "\x1b"):
            return True
        if key in ("c", "C"):
            self.calibrate()
        elif key in ("r", "R"):
            self.reset()
        elif key in ("p", "P"):
            self.toggle_pause()
        elif key in ("e", "E"):
            self.estop_now()
        elif key in ("+", "="):
            self.change_sensitivity(0.25)
        elif key in ("-", "_"):
            self.change_sensitivity(-0.25)
        return False
