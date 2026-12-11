"""Entry point: camera tracking loop, or headless self-test."""
from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

from config import load_config

ROOT = Path(__file__).resolve().parent


def run_self_test():
    import unittest

    sys.path.insert(0, str(ROOT))
    suite = unittest.TestLoader().discover(str(ROOT / "tests"), top_level_dir=str(ROOT))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    ok = result.wasSuccessful()
    print("SELF TEST: " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


def run_camera(cfg):
    import cv2

    from session import Session
    from ui import render
    from vision import Camera

    session = Session(cfg)
    camera = Camera(cfg.camera, cfg.gesture.pinch_ratio)
    previous = time.monotonic()
    try:
        while True:
            frame, hand = camera.read()
            now = time.monotonic()
            dt = min(now - previous, 0.1)
            previous = now
            if frame is None:
                print("Camera frame read failed - is another app using the camera?")
                return 1
            session.update(dt, hand, int(now * 1000))
            cv2.imshow(cfg.ui.window, render(frame, hand, session, cfg))
            key = cv2.waitKey(1) & 0xFF
            if key == 255:
                continue
            if key == 27 or session.handle_key(chr(key)):
                return 0
    finally:
        camera.close()
        cv2.destroyAllWindows()


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Gesture-controlled pick-and-place with a simulated robot arm."
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="run the kinematics/gesture/physics tests without a camera",
    )
    parser.add_argument(
        "--camera", type=int, default=None, help="camera index (overrides config)"
    )
    parser.add_argument(
        "--config", default="config.toml", help="path to the TOML config file"
    )
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    cfg = load_config(args.config)
    if args.camera is not None:
        cfg = replace(cfg, camera=replace(cfg.camera, index=args.camera))
    try:
        return run_camera(cfg)
    except (RuntimeError, OSError) as exc:
        print(f"ERROR: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
