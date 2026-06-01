"""
main.py
=======
Projection Mapping main loop.

Workflow
--------
1. Read config.yaml.
2. Initialise camera, chessboard tracker, and OpenGL renderer.
3. Every ~33 ms:
     a. Trigger / grab a camera frame.
     b. Detect chessboard → solve board-to-camera pose.
     c. If pose found → render Bunny from projector viewpoint.
        If pose lost  → send all-black frame to projector.
     d. Show debug overlays in a cv2 window (press 'q' to quit).

Coordinate conventions are documented in each sub-module.
"""

from __future__ import annotations

import sys
import time
import traceback

import cv2
import numpy as np
import yaml

from camera_trigger import CameraCapture
from chessboard_tracker import ChessboardTracker
from projection_renderer import ProjectionRenderer


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_config(path: str = "config.yaml") -> dict:
    """Load and return the YAML configuration file."""
    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    return cfg


def _black_frame(W: int, H: int) -> np.ndarray:
    """Return an all-black BGR frame of the projector resolution."""
    return np.zeros((H, W, 3), dtype=np.uint8)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    # ------------------------------------------------------------------
    # 1. Configuration
    # ------------------------------------------------------------------
    try:
        cfg = load_config("config.yaml")
    except FileNotFoundError:
        print("[ERROR] config.yaml not found. Exiting.")
        sys.exit(1)

    proj_w: int = cfg["projector_width"]
    proj_h: int = cfg["projector_height"]
    frame_ms: int = cfg.get("frame_interval_ms", 33)

    # ------------------------------------------------------------------
    # 2. Module initialisation
    # ------------------------------------------------------------------
    camera   = CameraCapture(cfg)
    tracker  = ChessboardTracker(cfg)

    try:
        renderer = ProjectionRenderer(cfg)
    except Exception as exc:
        print(f"[ERROR] Failed to initialise renderer: {exc}")
        traceback.print_exc()
        sys.exit(1)

    camera.start()
    print("[INFO] Camera started. Press 'q' in the camera window to quit.")

    cv2.namedWindow("Camera Debug", cv2.WINDOW_NORMAL)

    # ------------------------------------------------------------------
    # 3. Main loop
    # ------------------------------------------------------------------
    proj_frame = _black_frame(proj_w, proj_h)
    last_trigger = time.perf_counter()

    try:
        while True:
            # ----- Timing / trigger ----------------------------------------
            now = time.perf_counter()
            elapsed_ms = (now - last_trigger) * 1000.0
            if elapsed_ms < frame_ms:
                time.sleep((frame_ms - elapsed_ms) / 1000.0)
            last_trigger = time.perf_counter()

            camera.trigger()   # no-op in "usb" mode

            # ----- Frame acquisition ----------------------------------------
            frame = camera.get_frame(timeout=0.5)
            if frame is None:
                print("[WARN] No frame received — skipping.")
                continue

            debug_frame = frame.copy()

            # ----- Chessboard detection & pose estimation -------------------
            success, rvec, tvec, corners = tracker.detect(frame)

            if success:
                # Visualise corners on debug view
                cv2.drawChessboardCorners(
                    debug_frame,
                    tuple(cfg["board_size"]),
                    corners,
                    success,
                )

                # Render Bunny from projector viewpoint
                try:
                    proj_frame = renderer.render_frame(rvec, tvec)
                except Exception as exc:
                    print(f"[WARN] Render error: {exc}")
                    traceback.print_exc()
                    proj_frame = _black_frame(proj_w, proj_h)

                # Overlay pose info on debug view
                _draw_pose_info(debug_frame, rvec, tvec)

            else:
                # Lost tracking — black-out the projector
                proj_frame = _black_frame(proj_w, proj_h)
                cv2.putText(
                    debug_frame, "Chessboard NOT detected",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                    1.0, (0, 0, 255), 2,
                )

            # ----- Display --------------------------------------------------
            cv2.imshow("Camera Debug", debug_frame)

            # The projector output is rendered inside ProjectionRenderer's
            # pygame window; we also show a small preview here.
            preview = cv2.resize(proj_frame, (proj_w // 2, proj_h // 2))
            cv2.imshow("Projector Preview", preview)

            # ----- Exit condition -------------------------------------------
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                print("[INFO] 'q' pressed — exiting.")
                break

    except KeyboardInterrupt:
        print("[INFO] Interrupted by user.")

    finally:
        camera.stop()
        renderer.close()
        cv2.destroyAllWindows()
        print("[INFO] Resources released.")


# ---------------------------------------------------------------------------
# Debug overlay helper
# ---------------------------------------------------------------------------

def _draw_pose_info(
    frame: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
) -> None:
    """
    Overlay translation and rotation magnitude on the debug frame (in-place).
    """
    t = tvec.ravel()
    r_deg = float(np.linalg.norm(rvec) * 180.0 / np.pi)
    text = (
        f"t=[{t[0]:+.3f}, {t[1]:+.3f}, {t[2]:+.3f}] m  "
        f"|r|={r_deg:.1f} deg"
    )
    cv2.putText(
        frame, text,
        (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
        0.65, (0, 255, 0), 2,
    )


if __name__ == "__main__":
    main()
