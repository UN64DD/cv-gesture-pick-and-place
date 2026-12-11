"""Webcam + MediaPipe hand tracking. Imports cv2/mediapipe lazily."""
from __future__ import annotations

import shutil
import sys
import time
import urllib.request
from pathlib import Path

from gestures import HandSample, classify

MODEL_URL = (
    "https://huggingface.co/litert-community/MediaPipe-HandLandmarker-Full"
    "/resolve/main/hand_landmarker.task"
)


def ensure_model(path):
    """Download the hand landmarker model once; reuse it afterwards."""
    model = Path(path)
    if model.is_file() and model.stat().st_size > 1_000_000:
        return model
    model.parent.mkdir(parents=True, exist_ok=True)
    part = model.with_suffix(model.suffix + ".part")
    print(f"Downloading hand model to {model} ...")
    with urllib.request.urlopen(MODEL_URL, timeout=60) as response, part.open("wb") as fh:
        shutil.copyfileobj(response, fh)
    if part.stat().st_size <= 1_000_000:
        raise RuntimeError("Hand model download looks incomplete; delete it and retry.")
    part.replace(model)
    return model


class Camera:
    def __init__(self, cfg, pinch_ratio):
        import cv2
        import mediapipe as mp

        self.cv2 = cv2
        self.mp = mp
        self.cfg = cfg
        self.pinch_ratio = pinch_ratio
        self.last_ts = 0
        self.cap = cv2.VideoCapture(
            cfg.index, cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
        )
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open camera {cfg.index}")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.height)
        self.cap.set(cv2.CAP_PROP_FPS, cfg.fps)
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path=str(ensure_model(cfg.model_path))
            ),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)

    def read(self):
        """Return (bgr_frame, HandSample | None)."""
        ok, frame = self.cap.read()
        if not ok:
            return None, None
        if self.cfg.flip_horizontal:
            frame = self.cv2.flip(frame, 1)
        timestamp = max(int(time.monotonic() * 1000), self.last_ts + 1)
        self.last_ts = timestamp
        rgb = self.cv2.cvtColor(frame, self.cv2.COLOR_BGR2RGB)
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        result = self.landmarker.detect_for_video(image, timestamp)
        hand = None
        if result.hand_landmarks:
            points = [(lm.x, lm.y) for lm in result.hand_landmarks[0]]
            aspect = frame.shape[1] / max(frame.shape[0], 1)
            gesture, pinch = classify(points, aspect, self.pinch_ratio)
            palm = (
                sum(points[i][0] for i in (0, 5, 17)) / 3.0,
                sum(points[i][1] for i in (0, 5, 17)) / 3.0,
            )
            hand = HandSample(palm=palm, gesture=gesture, landmarks=points, pinch=pinch)
        return frame, hand

    def close(self):
        self.cap.release()
        self.landmarker.close()
