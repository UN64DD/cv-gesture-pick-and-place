"""Planar 3-joint arm, analytic IK, and cube physics."""
from __future__ import annotations

import math

HALF_PI = math.pi / 2.0
EPS = 1e-6
GRAB_GRIPPER = 0.15
RELEASE_GRIPPER = 0.55


def _clamp(value, low, high):
    return low if value < low else high if value > high else value


def _distance(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _approach(current, target, step):
    if current < target:
        return min(current + step, target)
    return max(current - step, target)


class RobotArm:
    def __init__(self, arm, world):
        self.arm = arm
        self.world = world
        self.joints = [0.0, 0.0, 0.0]
        self.target_joints = [0.0, 0.0, 0.0]
        self.gripper = 0.0
        self.target_gripper = 0.0
        self.held = False
        self.delivered = False
        self.cube = [float(world.cube_start[0]), float(world.cube_start[1])]
        self.cube_v = 0.0
        self.reset()

    # -- geometry ---------------------------------------------------------
    def forward(self, joints=None):
        joints = self.joints if joints is None else joints
        j1, j2, j3 = joints
        base = (self.arm.base[0], self.arm.base[1])
        elbow = (
            base[0] + self.arm.length_1 * math.cos(j1),
            base[1] + self.arm.length_1 * math.sin(j1),
        )
        wrist = (
            elbow[0] + self.arm.length_2 * math.cos(j1 + j2),
            elbow[1] + self.arm.length_2 * math.sin(j1 + j2),
        )
        # j3 is relative to the forearm; IK sets it so the gripper points down.
        angle = j1 + j2 + j3
        hold = (
            wrist[0] + self.arm.wrist_length * math.cos(angle),
            wrist[1] + self.arm.wrist_length * math.sin(angle),
        )
        return base, elbow, wrist, hold

    def ik_to_hold(self, hold):
        """Elbow-up two-link IK; wrist is placed so the gripper points down."""
        target_x, target_y = hold[0], hold[1] + self.arm.wrist_length
        dx = target_x - self.arm.base[0]
        dy = target_y - self.arm.base[1]
        l1, l2 = self.arm.length_1, self.arm.length_2
        d = _clamp(math.hypot(dx, dy), abs(l1 - l2) + EPS, l1 + l2 - EPS)
        cos2 = _clamp((d * d - l1 * l1 - l2 * l2) / (2 * l1 * l2), -1.0, 1.0)
        j2 = -math.acos(cos2)
        j1 = math.atan2(dy, dx) - math.atan2(
            l2 * math.sin(j2), l1 + l2 * math.cos(j2)
        )
        j1 = _clamp(j1, *self.arm.joint_1_limits)
        j2 = _clamp(j2, *self.arm.joint_2_limits)
        j3 = -HALF_PI - (j1 + j2)
        return (j1, j2, j3)

    def hold_point(self):
        return self.forward()[3]

    def target_hold(self):
        return self.forward(self.target_joints)[3]

    def home_joints(self):
        return self.ik_to_hold(self.arm.home)

    def at_target(self, tol=0.02):
        return _distance(self.hold_point(), self.target_hold()) <= tol

    # -- motion -----------------------------------------------------------
    def steer(self, hold):
        self.target_joints = list(self.ik_to_hold(hold))

    def tick(self, dt):
        dt = max(dt, 0.0)
        step = math.radians(self.arm.speed_deg_per_s) * dt
        for index in range(3):
            self.joints[index] = _approach(
                self.joints[index], self.target_joints[index], step
            )
        self.gripper = _approach(
            self.gripper, self.target_gripper, self.arm.gripper_speed * dt
        )
        self._try_grab()
        self._update_cube(dt)

    def stop(self):
        self.target_joints = list(self.joints)
        self.target_gripper = self.gripper

    def reset(self):
        home = list(self.home_joints())
        self.joints = list(home)
        self.target_joints = list(home)
        self.gripper = 0.0
        self.target_gripper = 0.0
        self.held = False
        self.delivered = False
        self.cube = [float(self.world.cube_start[0]), float(self.world.cube_start[1])]
        self.cube_v = 0.0

    # -- cube -------------------------------------------------------------
    def _try_grab(self):
        if self.held or self.delivered or self.gripper >= GRAB_GRIPPER:
            return
        if _distance(self.hold_point(), self.cube) <= self.world.cube_size * 0.9:
            self.held = True
            self.cube_v = 0.0

    def _update_cube(self, dt):
        if self.delivered:
            return
        if self.held:
            self.cube = list(self.hold_point())
            if self.gripper > RELEASE_GRIPPER:
                self.held = False
                self.cube_v = 0.0
            return
        self.cube_v -= self.world.gravity * dt
        self.cube[1] += self.cube_v * dt
        floor = self.world.table_height + self.world.cube_size / 2.0
        if self.cube[1] <= floor:
            self.cube[1] = floor
            self.cube_v = 0.0
            if abs(self.cube[0] - self.world.bin_center) <= self.world.bin_half_width:
                self.delivered = True
