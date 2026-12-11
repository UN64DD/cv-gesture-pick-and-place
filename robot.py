"""3D articulated arm (yaw + 3 pitch joints), analytic IK, and cube physics."""
from __future__ import annotations

import math

HALF_PI = math.pi / 2.0
EPS = 1e-6
GRAB_GRIPPER = 0.15
RELEASE_GRIPPER = 0.55


def _clamp(value, low, high):
    return low if value < low else high if value > high else value


def _distance(a, b):
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(3)))


def _approach(current, target, step):
    if current < target:
        return min(current + step, target)
    return max(current - step, target)


class RobotArm:
    """Base yaw plus shoulder/elbow/wrist pitch; the gripper points straight down."""

    def __init__(self, arm, world):
        self.arm = arm
        self.world = world
        # joints = [yaw, shoulder, elbow, wrist] in radians
        self.joints = [0.0, 0.0, 0.0, 0.0]
        self.target_joints = [0.0, 0.0, 0.0, 0.0]
        self.gripper = 0.0
        self.target_gripper = 0.0
        self.held = False
        self.delivered = False
        self.cube = [0.0, 0.0, 0.0]
        self.cube_v = 0.0
        self.reset()

    # -- geometry ---------------------------------------------------------
    def base_point(self):
        return (
            self.arm.base[0],
            self.arm.base[1],
            self.world.table_height,
        )

    def forward(self, joints=None):
        """Return (base, elbow, wrist, hold) as 3D points."""
        yaw, j1, j2, j3 = self.joints if joints is None else joints
        bx, by, bz = self.base_point()
        l1, l2, wl = self.arm.length_1, self.arm.length_2, self.arm.wrist_length
        cy, sy = math.cos(yaw), math.sin(yaw)
        c1, s1 = math.cos(j1), math.sin(j1)
        radial = l1 * c1
        elbow = (bx + radial * cy, by + radial * sy, bz + l1 * s1)
        radial += l2 * math.cos(j1 + j2)
        wrist = (bx + radial * cy, by + radial * sy, bz + l1 * s1 + l2 * math.sin(j1 + j2))
        # j3 is chosen so the tool axis stays vertical; the direction follows it.
        angle = j1 + j2 + j3
        grip = (math.cos(angle) * cy, math.cos(angle) * sy, math.sin(angle))
        hold = (wrist[0] + wl * grip[0], wrist[1] + wl * grip[1], wrist[2] + wl * grip[2])
        return (bx, by, bz), elbow, wrist, hold

    def clamp_hold(self, x, y, z):
        """Keep a target hold point inside the cylindrical workspace."""
        bx, by, bz = self.base_point()
        yaw = _clamp(math.atan2(y - by, x - bx), *self.arm.yaw_limits)
        radius = _clamp(math.hypot(x - bx, y - by), *self.arm.reach_limits)
        height = _clamp(z, *self.arm.height_limits)
        return (bx + radius * math.cos(yaw), by + radius * math.sin(yaw), height)

    def ik_to_hold(self, hold):
        """Elbow-up two-link IK in the arm plane, then place the wrist vertically."""
        hx, hy, hz = self.clamp_hold(*hold)
        bx, by, bz = self.base_point()
        l1, l2 = self.arm.length_1, self.arm.length_2
        yaw = math.atan2(hy - by, hx - bx)
        d = math.hypot(hx - bx, hy - by)
        dz = hz + self.arm.wrist_length - bz
        reach = _clamp(math.hypot(d, dz), abs(l1 - l2) + EPS, l1 + l2 - EPS)
        cos2 = _clamp((reach * reach - l1 * l1 - l2 * l2) / (2 * l1 * l2), -1.0, 1.0)
        j2 = -math.acos(cos2)
        j1 = math.atan2(dz, d) - math.atan2(l2 * math.sin(j2), l1 + l2 * math.cos(j2))
        j1 = _clamp(j1, *self.arm.joint_1_limits)
        j2 = _clamp(j2, *self.arm.joint_2_limits)
        j3 = -HALF_PI - (j1 + j2)
        return (yaw, j1, j2, j3)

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
        for index in range(4):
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
        self.cube = [
            float(self.world.cube_start[0]),
            float(self.world.cube_start[1]),
            self.world.table_height + self.world.cube_size / 2.0,
        ]
        self.cube_v = 0.0

    # -- cube -------------------------------------------------------------
    def _cube_floor(self):
        return self.world.table_height + self.world.cube_size / 2.0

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
        self.cube[2] += self.cube_v * dt
        floor = self._cube_floor()
        if self.cube[2] <= floor:
            self.cube[2] = floor
            self.cube_v = 0.0
            if (
                math.hypot(
                    self.cube[0] - self.world.bin_center[0],
                    self.cube[1] - self.world.bin_center[1],
                )
                <= self.world.bin_half_width
            ):
                self.delivered = True
