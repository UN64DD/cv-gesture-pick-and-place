"""Entry point: camera + 3D scene loop, offscreen render test, or headless self-test."""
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


def build_scene(cfg):
    from scene3d import Scene3D

    return Scene3D(
        cfg.arm, cfg.world, cfg.ui.viewport_width, cfg.ui.viewport_height
    )


def run_render_test(cfg, output):
    """Render one frame offscreen with no camera; proves VTK works here."""
    import cv2

    from session import Session

    scene = build_scene(cfg)
    session = Session(cfg)
    for _ in range(30):
        session.update(1 / 30.0, None, session.now_ms + 33)
    image = scene.render(session.arm)
    cv2.imwrite(output, image)
    scene.close()
    print(
        f"Wrote {output} ({image.shape[1]}x{image.shape[0]}, mean {image.mean():.1f})"
    )
    return 0


def run_camera(cfg):
    import cv2

    from session import Session
    from ui import render
    from vision import Camera

    scene = None
    try:
        scene = build_scene(cfg)
    except Exception as exc:  # noqa: BLE001 - renderer is optional at runtime
        print(f"WARNING: 3D renderer unavailable ({exc}); showing a placeholder.")

    session = Session(cfg)
    camera = Camera(cfg.camera, cfg.gesture.pinch_ratio)
    window = cfg.ui.window
    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)

    drag = {"pos": None}

    def on_mouse(event, x, y, flags, _param):
        if scene is None or x >= cfg.ui.viewport_width or y >= cfg.ui.viewport_height:
            return
        if event == cv2.EVENT_LBUTTONDOWN:
            drag["pos"] = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and drag["pos"] is not None:
            dx, dy = x - drag["pos"][0], y - drag["pos"][1]
            drag["pos"] = (x, y)
            scene.orbit(dx, dy)
        elif event == cv2.EVENT_LBUTTONUP:
            drag["pos"] = None
        elif event == cv2.EVENT_LBUTTONDBLCLK:
            scene.reset_view()
        elif event == cv2.EVENT_MOUSEWHEEL:
            scene.zoom(1 if flags > 0 else -1)

    cv2.setMouseCallback(window, on_mouse)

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
            cv2.imshow(window, render(frame, hand, session, cfg, scene))
            key = cv2.waitKey(1) & 0xFF
            if key == 255:
                continue
            if key == 27 or session.handle_key(chr(key)):
                return 0
    finally:
        camera.close()
        if scene is not None:
            scene.close()
        cv2.destroyAllWindows()


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Gesture-controlled 3D pick-and-place robot arm simulation."
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="run the kinematics/gesture/physics tests without a camera",
    )
    parser.add_argument(
        "--render-test",
        action="store_true",
        help="render one 3D frame offscreen and save it, without a camera",
    )
    parser.add_argument(
        "--render-output",
        default="render_test.png",
        help="output PNG for --render-test",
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
        if args.render_test:
            return run_render_test(cfg, args.render_output)
        return run_camera(cfg)
    except (RuntimeError, OSError) as exc:
        print(f"ERROR: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
