# Gesture Pick and Place

Control a simulated 3D robot arm with hand gestures seen by a normal webcam.
Hold a fist to auto-pick the red cube and carry it over the blue bin, show an open
palm to drop it and send the arm home, pinch to close the gripper, and move an open
hand to steer the arm manually.

The world is rendered with VTK: a real 3D scene with perspective, depth, lighting,
shadows, an orbiting camera, a ground plane and a coordinate grid. The arm has a
yawing base plus shoulder, elbow and wrist joints; targets are solved with 3D IK.

## Requirements

- Windows with a webcam (the camera path uses DirectShow)
- Python 3.11+ (uses the stdlib `tomllib`)
- `mediapipe` (pulls in `opencv-contrib-python` and `numpy`)
- `vtk` for the 3D renderer (offscreen, no extra window)

## Install

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The hand model (`models/hand_landmarker.task`, about 8 MB) downloads automatically
on first run.

## Run

```powershell
.\.venv\Scripts\python.exe app.py
```

Useful flags:

```powershell
python app.py --camera 1        # second camera
python app.py --config my.toml  # alternate config
python app.py --render-test     # no camera; save one 3D frame to render_test.png
python app.py --self-test       # no camera; runs kinematics/gesture/physics tests
```

Everything appears in one OpenCV window: the 3D viewport on the left, the webcam
and tracking panel on the upper right, the robot/tool/joint status below it, and a
controls strip along the bottom. Drag in the viewport to orbit, scroll to zoom,
double-click to reset the camera.

## Gestures

| Gesture | Effect |
| --- | --- |
| Open hand | Steer the arm: palm x turns the base, palm y sets tool height; also calibrates on first sight |
| Pinch (thumb + index) | Close the gripper; release to open it |
| Fist held ~0.6 s | Start the automatic pick-and-place cycle |
| Open palm held ~0.25 s | During auto, drop the cube and send the arm home |

The auto cycle is `approach -> reach -> grip -> lift -> carry -> wait for palm ->
release -> home`. While it runs, the arm ignores manual steering; a palm is what
triggers the drop.

## Keys

| Key | Action |
| --- | --- |
| `C` | Calibrate the hand centre (use if steering feels offset) |
| `R` | Reset arm, cube, and mode |
| `P` | Pause / resume the simulation (camera keeps running) |
| `E` | Emergency stop (freeze; `R` to reset) |
| `+` / `-` | Sensitivity, 0.25 steps within 0.25 - 3.0 |
| `Q` / `Esc` | Quit |

## Configuration

Edit `config.toml`. Every key is optional; delete one to use its default.

- `[camera]` camera index, resolution, horizontal flip, model path
- `[gesture]` hold times, dropout grace, pinch threshold, smoothing, sensitivity
- `[arm]` link lengths, base, speed, gripper speed, 3D home, yaw/reach/height bounds, joint limits
- `[world]` table height, cube start (x, y) and size, bin centre/width/rim, gravity
- `[ui]` window title, viewport and camera panel sizes, landmark overlay

Distances are metres and angles are radians in the config file. Unknown keys and
sections are rejected with a clear error so typos do not silently do nothing.

## How it works

- `vision.py` runs MediaPipe `HandLandmarker` in video mode and turns landmarks
  into a palm position and a gesture (`gestures.classify`).
- `gestures.py` also holds the per-gesture hold timer and the EMA smoother.
- `robot.py` is a 4-DOF arm (yaw + shoulder/elbow/wrist pitch) with analytic
  elbow-up IK in the arm's vertical plane, joint speed limiting, cylindrical
  workspace clamping, and cube physics (grab, release, gravity, bin detection).
- `scene3d.py` builds the VTK scene, draws links between computed joint points,
  animates the jaws and cube, and renders offscreen to a BGR frame with an
  orbit/zoom camera.
- `session.py` is the state machine: manual 3D steering, the auto cycle, and keys.
- `ui.py` composes the 3D viewport, webcam/tracking panel, status panel, controls.
- `app.py` wires it together, handles mouse orbit/zoom, and runs the headless tests.

## Notes

- Fist detection is "at most one extended finger", so a pointing hand also counts.
- If steering hits a wall, press `C` with your hand near the middle of the frame.
- The gripper opens whenever you are not pinching; releasing a pinch drops the cube.
- If VTK fails to initialise, the app still runs and shows a placeholder instead of
  the 3D viewport; `--self-test` skips the render test in that case.
