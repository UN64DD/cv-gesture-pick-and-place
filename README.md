# Gesture Pick and Place

Control a simulated 3-joint robot arm with hand gestures seen by a normal webcam.
Hold a fist to auto-pick the red cube and carry it over the blue bin, show an open
palm to drop it and send the arm home, pinch to close the gripper, and move an open
hand to steer the arm manually.

## Requirements

- Windows with a webcam (the camera path uses DirectShow)
- Python 3.11+ (uses the stdlib `tomllib`)
- `mediapipe` (pulls in `opencv-contrib-python` and `numpy`)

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
python app.py --self-test       # no camera; runs kinematics/gesture/physics tests
```

## Gestures

| Gesture | Effect |
| --- | --- |
| Open hand | Steer the arm; also calibrates on first sight |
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
- `[arm]` link lengths, base position, speed, gripper speed, home pose, joint limits
- `[world]` table height, cube start and size, bin position, gravity, workspace bounds
- `[ui]` window title, panel size, landmark overlay

Distances are metres and angles are radians in the config file. Unknown keys and
sections are rejected with a clear error so typos do not silently do nothing.

## How it works

- `vision.py` runs MediaPipe `HandLandmarker` in video mode and turns landmarks
  into a palm position and a gesture (`gestures.classify`).
- `gestures.py` also holds the per-gesture hold timer and the EMA smoother.
- `robot.py` is a planar 3-joint arm with analytic elbow-up IK, joint speed
  limiting, and simple cube physics (grab, release, gravity, bin detection).
- `session.py` is the state machine: manual steering, the auto cycle, and keys.
- `ui.py` draws the camera panel, the simulation panel, and the controls strip.
- `app.py` wires it together and runs the headless self-test.

## Notes

- Fist detection is "at most one extended finger", so a pointing hand also counts.
- If steering hits a wall, press `C` with your hand near the middle of the frame.
- The gripper opens whenever you are not pinching; releasing a pinch drops the cube.
