"""Offscreen VTK 3D scene: articulated arm, cube, bin, ground grid, orbit camera."""
from __future__ import annotations

import math

import numpy as np

# Link/actor colours (linear RGB, 0..1).
GROUND = (0.30, 0.32, 0.35)
GRID = (0.42, 0.45, 0.50)
LINK = (0.82, 0.84, 0.88)
JOINT = (0.30, 0.62, 0.95)
PEDESTAL = (0.20, 0.22, 0.26)
CUBE = (0.85, 0.14, 0.12)
BIN = (0.14, 0.34, 0.85)
BIN_INNER = (0.05, 0.07, 0.12)


def _clamp(value, low, high):
    return low if value < low else high if value > high else value


class Scene3D:
    """Renders the world into a BGR numpy image via an offscreen VTK window."""

    def __init__(self, arm_cfg, world, width=800, height=600):
        import vtk

        self.vtk = vtk
        self.width = int(width)
        self.height = int(height)
        self.arm_cfg = arm_cfg
        self.world = world

        self._yaw = math.radians(-55.0)
        self._pitch = math.radians(28.0)
        self._distance = 1.85
        self._focus = (0.08, 0.22, 0.26)

        self.renderer = vtk.vtkRenderer()
        self.renderer.SetBackground(0.09, 0.10, 0.12)
        self.renderer.GradientBackgroundOn()
        self.renderer.SetBackground2(0.18, 0.20, 0.24)
        self.renderer.SetUseShadows(1)

        self._build_lights()
        self._build_ground()
        self._build_static_objects()
        self._build_arm()

        self.window = vtk.vtkRenderWindow()
        self.window.SetOffScreenRendering(1)
        self.window.SetSize(self.width, self.height)
        self.window.AddRenderer(self.renderer)
        self.window.Render()

        self.grab = vtk.vtkWindowToImageFilter()
        self.grab.SetInput(self.window)
        self.grab.SetInputBufferTypeToRGB()
        self.grab.ReadFrontBufferOff()
        self._update_camera()

    # -- construction -----------------------------------------------------
    def _actor(self, source, color, specular=0.25, opacity=1.0):
        mapper = self.vtk.vtkPolyDataMapper()
        mapper.SetInputConnection(source.GetOutputPort())
        actor = self.vtk.vtkActor()
        actor.SetMapper(mapper)
        prop = actor.GetProperty()
        prop.SetColor(*color)
        prop.SetSpecular(specular)
        prop.SetSpecularPower(30.0)
        prop.SetOpacity(opacity)
        self.renderer.AddActor(actor)
        return actor

    def _build_lights(self):
        key = self.vtk.vtkLight()
        key.SetPosition(1.6, -1.3, 2.4)
        key.SetFocalPoint(0.0, 0.1, 0.15)
        key.SetIntensity(1.05)
        self.renderer.AddLight(key)
        fill = self.vtk.vtkLight()
        fill.SetPosition(-1.7, 0.9, 1.5)
        fill.SetFocalPoint(0.0, 0.1, 0.15)
        fill.SetIntensity(0.38)
        self.renderer.AddLight(fill)

    def _build_ground(self):
        vtk = self.vtk
        plane = vtk.vtkPlaneSource()
        plane.SetOrigin(-0.95, -0.95, 0.0)
        plane.SetPoint1(0.95, -0.95, 0.0)
        plane.SetPoint2(-0.95, 0.95, 0.0)
        self._actor(plane, GROUND, specular=0.08)

        points = vtk.vtkPoints()
        lines = vtk.vtkCellArray()
        half, step = 0.9, 0.15
        count = int(round(2 * half / step))
        index = 0
        for i in range(count + 1):
            v = -half + i * step
            for a, b in (((-half, v), (half, v)), ((v, -half), (v, half))):
                points.InsertNextPoint(a[0], a[1], 0.001)
                points.InsertNextPoint(b[0], b[1], 0.001)
                lines.InsertNextCell(2)
                lines.InsertCellPoint(index)
                lines.InsertCellPoint(index + 1)
                index += 2
        grid = vtk.vtkPolyData()
        grid.SetPoints(points)
        grid.SetLines(lines)
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(grid)
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        actor.GetProperty().SetColor(*GRID)
        actor.GetProperty().SetOpacity(0.55)
        actor.GetProperty().SetLighting(0)
        self.renderer.AddActor(actor)

    def _build_static_objects(self):
        vtk = self.vtk
        world = self.world
        bx, by = self.arm_cfg.base
        self.pedestal = vtk.vtkCylinderSource()
        self.pedestal.SetRadius(0.075)
        self.pedestal.SetHeight(0.05)
        self.pedestal.SetResolution(24)
        actor = self._actor(self.pedestal, PEDESTAL, specular=0.4)
        actor.SetPosition(bx, by, 0.025)

        half = world.bin_half_width
        bx, by = world.bin_center
        outer = vtk.vtkCubeSource()
        outer.SetXLength(2 * half)
        outer.SetYLength(2 * half)
        outer.SetZLength(world.bin_rim)
        actor = self._actor(outer, BIN, specular=0.3)
        actor.SetPosition(bx, by, world.table_height + world.bin_rim / 2.0)

        inner = vtk.vtkCubeSource()
        inner.SetXLength(2 * half * 0.78)
        inner.SetYLength(2 * half * 0.78)
        inner.SetZLength(0.01)
        actor = self._actor(inner, BIN_INNER, specular=0.0)
        actor.SetPosition(
            bx, by, world.table_height + world.bin_rim - 0.004
        )

        cube = vtk.vtkCubeSource()
        cube.SetXLength(world.cube_size)
        cube.SetYLength(world.cube_size)
        cube.SetZLength(world.cube_size)
        self.cube_actor = self._actor(cube, CUBE, specular=0.35)

    def _build_arm(self):
        vtk = self.vtk
        self.links = []
        for radius in (0.032, 0.028, 0.022):
            cylinder = vtk.vtkCylinderSource()
            cylinder.SetRadius(radius)
            cylinder.SetHeight(0.1)
            cylinder.SetResolution(20)
            actor = self._actor(cylinder, LINK, specular=0.6)
            self.links.append((cylinder, actor))

        self.joints = []
        for radius in (0.05, 0.04):
            sphere = vtk.vtkSphereSource()
            sphere.SetRadius(radius)
            sphere.SetThetaResolution(18)
            sphere.SetPhiResolution(18)
            self.joints.append(self._actor(sphere, JOINT, specular=0.7))

        self.jaws = []
        for _ in range(2):
            box = vtk.vtkCubeSource()
            box.SetXLength(0.014)
            box.SetYLength(0.022)
            box.SetZLength(0.055)
            self.jaws.append(self._actor(box, LINK, specular=0.5))

    # -- transforms -------------------------------------------------------
    def _apply(self, actor, rotation, translation):
        matrix = np.eye(4, dtype=float)
        matrix[:3, :3] = rotation
        matrix[:3, 3] = translation
        vtk_matrix = self.vtk.vtkMatrix4x4()
        for row in range(4):
            for col in range(4):
                vtk_matrix.SetElement(row, col, float(matrix[row, col]))
        actor.SetUserMatrix(vtk_matrix)

    @staticmethod
    def _rotation_to_y(direction):
        """Rotation matrix that maps +Y onto the unit vector direction."""
        b = np.asarray(direction, dtype=float)
        norm = np.linalg.norm(b)
        if norm < 1e-9:
            return np.eye(3)
        b /= norm
        cross = np.array([b[2], 0.0, -b[0]])
        c = b[1]
        if 1.0 + c < 1e-9:  # direction is -Y: rotate 180 degrees about X
            return np.diag([1.0, -1.0, -1.0])
        skew = np.array(
            [[0.0, -cross[2], cross[1]],
             [cross[2], 0.0, -cross[0]],
             [-cross[1], cross[0], 0.0]]
        )
        return np.eye(3) + skew + skew @ skew / (1.0 + c)

    def _place_link(self, index, p0, p1):
        cylinder, actor = self.links[index]
        start = np.asarray(p0, dtype=float)
        end = np.asarray(p1, dtype=float)
        delta = end - start
        length = float(np.linalg.norm(delta))
        cylinder.SetHeight(max(length, 1e-3))
        self._apply(
            actor,
            self._rotation_to_y(delta),
            (start + end) / 2.0,
        )

    # -- camera -----------------------------------------------------------
    def _update_camera(self):
        cam = self.renderer.GetActiveCamera()
        cos_pitch = math.cos(self._pitch)
        fx, fy, fz = self._focus
        cam.SetPosition(
            fx + self._distance * cos_pitch * math.cos(self._yaw),
            fy + self._distance * cos_pitch * math.sin(self._yaw),
            fz + self._distance * math.sin(self._pitch),
        )
        cam.SetFocalPoint(fx, fy, fz)
        cam.SetViewUp(0.0, 0.0, 1.0)
        cam.SetViewAngle(40.0)
        self.renderer.ResetCameraClippingRange()

    def orbit(self, dx, dy):
        self._yaw -= dx * 0.01
        self._pitch = _clamp(self._pitch + dy * 0.01, math.radians(8), math.radians(78))
        self._update_camera()

    def zoom(self, steps):
        self._distance = _clamp(self._distance * (0.9 ** steps), 0.9, 4.0)
        self._update_camera()

    def reset_view(self):
        self._yaw = math.radians(-55.0)
        self._pitch = math.radians(28.0)
        self._distance = 1.85
        self._update_camera()

    # -- per-frame draw ---------------------------------------------------
    def _update_arm(self, arm):
        base, elbow, wrist, hold = arm.forward()
        self._place_link(0, base, elbow)
        self._place_link(1, elbow, wrist)
        self._place_link(2, wrist, hold)
        for sphere, point in zip(self.joints, (elbow, wrist)):
            sphere.SetPosition(*point)

        yaw = arm.joints[0]
        lateral = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
        spread = 0.016 + 0.028 * arm.gripper
        rotation = np.array(
            [[math.cos(yaw), -math.sin(yaw), 0.0],
             [math.sin(yaw), math.cos(yaw), 0.0],
             [0.0, 0.0, 1.0]]
        )
        hold_v = np.asarray(hold, dtype=float)
        for jaw, sign in zip(self.jaws, (-1.0, 1.0)):
            self._apply(jaw, rotation, hold_v + sign * spread * lateral + (0.0, 0.0, 0.03))

        cube = arm.cube
        self.cube_actor.SetPosition(cube[0], cube[1], cube[2])

    def render(self, arm):
        self._update_arm(arm)
        self.window.Render()
        self.grab.Modified()
        self.grab.Update()
        scalars = self.grab.GetOutput().GetPointData().GetScalars()
        from vtk.util.numpy_support import vtk_to_numpy

        array = vtk_to_numpy(scalars).reshape(self.height, self.width, 3)
        # VTK reads bottom-up; flip to row-0-at-top and convert RGB -> BGR.
        return np.ascontiguousarray(array[::-1, :, ::-1])

    def close(self):
        self.window.Finalize()
