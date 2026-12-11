"""Headless checks for kinematics, physics, gestures, and the auto cycle."""
from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

from config import Config, load_config
from gestures import GestureTracker, HandSample, classify
from robot import RobotArm
from session import Session

WRIST = (0.50, 0.78)
FINGER_BASES = ((0.46, 0.64), (0.50, 0.62), (0.54, 0.64), (0.58, 0.66))
STEP = 1.0 / 30.0


def make_landmarks(extended=(True, True, True, True), thumb_tip=(0.33, 0.60)):
    """21 normalized landmarks; y grows downward like MediaPipe."""
    landmarks = [(0.0, 0.0)] * 21
    landmarks[0] = WRIST
    landmarks[1:4] = [(0.42, 0.72), (0.38, 0.68), (0.35, 0.64)]
    landmarks[4] = thumb_tip
    for index, (start, is_extended) in enumerate(zip(FINGER_BASES, extended)):
        x, y = start
        if is_extended:
            chain = ((x, y - 0.06), (x, y - 0.11), (x, y - 0.16))
        else:
            chain = ((x, y - 0.06), (x, y - 0.04), (x, y - 0.02))
        base = 5 + 4 * index
        landmarks[base] = start
        landmarks[base + 1] = chain[0]
        landmarks[base + 2] = chain[1]
        landmarks[base + 3] = chain[2]
    return landmarks


def hand(gesture, palm=(0.50, 0.50)):
    return HandSample(palm=palm, gesture=gesture)


class KinematicsTests(unittest.TestCase):
    def setUp(self):
        cfg = Config()
        self.arm = RobotArm(cfg.arm, cfg.world)

    def test_ik_round_trip(self):
        for hold in ((0.45, 0.18), (0.45, 0.30), (0.55, 0.62), (0.86, 0.58)):
            joints = self.arm.ik_to_hold(hold)
            _, _, _, reached = self.arm.forward(joints)
            self.assertAlmostEqual(reached[0], hold[0], places=6)
            self.assertAlmostEqual(reached[1], hold[1], places=6)

    def test_joint_speed_limit(self):
        self.arm.target_joints = list(self.arm.ik_to_hold((0.45, 0.18)))
        before = list(self.arm.joints)
        self.arm.tick(STEP)
        limit = math.radians(Config().arm.speed_deg_per_s) * STEP + 1e-9
        for old, new in zip(before, self.arm.joints):
            self.assertLessEqual(abs(new - old), limit)
            self.assertGreater(abs(new - old), 0.0)

    def test_released_cube_lands_in_bin(self):
        joints = list(self.arm.ik_to_hold((0.86, 0.58)))
        self.arm.joints = list(joints)
        self.arm.target_joints = list(joints)
        self.arm.held = True
        self.arm.gripper = 0.9
        self.arm.target_gripper = 1.0
        for _ in range(60):
            self.arm.tick(STEP)
        self.assertFalse(self.arm.held)
        self.assertTrue(self.arm.delivered)

    def test_cube_away_from_bin_is_not_delivered(self):
        self.arm.held = True
        self.arm.cube = [0.40, 0.58]
        self.arm.gripper = 1.0
        for _ in range(60):
            self.arm.tick(STEP)
        self.assertFalse(self.arm.delivered)
        self.assertLessEqual(self.arm.cube[1], 0.18 + 1e-9)


class GestureTests(unittest.TestCase):
    def test_open_palm(self):
        gesture, pinch = classify(make_landmarks())
        self.assertEqual(gesture, "palm")
        self.assertGreater(pinch, 0.32)

    def test_fist(self):
        gesture, _ = classify(make_landmarks((False, False, False, False), (0.46, 0.62)))
        self.assertEqual(gesture, "fist")

    def test_pinch(self):
        gesture, pinch = classify(make_landmarks(thumb_tip=(0.46, 0.48)))
        self.assertEqual(gesture, "pinch")
        self.assertLess(pinch, 0.32)

    def test_hold_timer_fires_once(self):
        tracker = GestureTracker(600, 250, 300)
        self.assertEqual(tracker.update("fist", 0), [])
        self.assertEqual(tracker.update("fist", 500), [])
        self.assertEqual(tracker.update("fist", 610), ["fist"])
        self.assertEqual(tracker.update("fist", 900), [])
        self.assertGreaterEqual(tracker.progress(900), 1.0)
        self.assertEqual(tracker.update("palm", 1000), [])
        self.assertEqual(tracker.update("palm", 1260), ["palm"])

    def test_hold_spans_short_dropout(self):
        tracker = GestureTracker(600, 250, 300)
        tracker.update("fist", 0)
        tracker.update("none", 100)
        self.assertEqual(tracker.update("fist", 700), ["fist"])

    def test_long_dropout_cancels_hold(self):
        tracker = GestureTracker(600, 250, 300)
        tracker.update("fist", 0)
        tracker.update("none", 400)
        self.assertEqual(tracker.update("none", 1000), [])
        self.assertEqual(tracker.update("fist", 1100), [])


class SessionTests(unittest.TestCase):
    def test_manual_pinch_closes_gripper(self):
        session = Session(Config())
        session.update(STEP, hand("palm"), 0)
        for frame in range(60):
            session.update(STEP, hand("pinch"), int((frame + 1) * 33))
        self.assertLess(session.arm.gripper, 0.5)
        self.assertLess(session.arm.target_gripper, 0.01)

    def test_auto_cycle_places_cube(self):
        session = Session(Config())
        now = 0
        for _ in range(60):
            now += int(STEP * 1000)
            session.update(STEP, hand("fist"), now)
        self.assertEqual(session.mode, "AUTO")

        for _ in range(600):
            now += int(STEP * 1000)
            session.update(STEP, hand("none"), now)
            if session.stage == "wait_drop":
                break
        self.assertEqual(session.stage, "wait_drop")
        self.assertTrue(session.arm.held)

        for _ in range(30):
            now += int(STEP * 1000)
            session.update(STEP, hand("palm"), now)
        self.assertTrue(session.arm.delivered)

        for _ in range(240):
            now += int(STEP * 1000)
            session.update(STEP, hand("none"), now)
        self.assertEqual(session.mode, "MANUAL")
        self.assertTrue(session.arm.delivered)

    def test_reset_restores_state(self):
        session = Session(Config())
        session.arm.delivered = True
        session.estop = True
        session.mode = "AUTO"
        session.reset()
        self.assertEqual(session.mode, "MANUAL")
        self.assertFalse(session.estop)
        self.assertFalse(session.arm.delivered)
        self.assertFalse(session.arm.held)

    def test_estop_freezes_target(self):
        session = Session(Config())
        session.update(STEP, hand("palm", (0.62, 0.40)), 0)
        before = list(session.arm.target_joints)
        session.estop_now()
        session.update(STEP, hand("palm", (0.30, 0.70)), 100)
        self.assertEqual(before, session.arm.target_joints)


class ConfigTests(unittest.TestCase):
    def test_partial_config_keeps_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cfg.toml"
            path.write_text("[arm]\nlength_1 = 0.6\n", encoding="utf-8")
            cfg = load_config(path)
            self.assertEqual(cfg.arm.length_1, 0.6)
            self.assertEqual(cfg.arm.base, (0.12, 0.46))

    def test_missing_explicit_path_raises(self):
        with self.assertRaises(FileNotFoundError):
            load_config("does-not-exist.toml")

    def test_unknown_key_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cfg.toml"
            path.write_text("[arm]\nlength_9 = 1.0\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_config(path)


if __name__ == "__main__":
    unittest.main()
