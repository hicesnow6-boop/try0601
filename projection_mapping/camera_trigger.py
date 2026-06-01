"""
camera_trigger.py
=================
Camera capture module supporting two acquisition modes:

  - "usb"     : standard OpenCV VideoCapture, grab at fixed interval
  - "trigger" : software-triggered mode (simulated via threading.Event);
                a background thread waits for trigger() calls and grabs
                exactly one frame per trigger.

Public API
----------
    cam = CameraCapture(config)
    cam.start()
    cam.trigger()          # only needed in "trigger" mode
    frame = cam.get_frame(timeout=1.0)   # returns BGR np.ndarray or None
    cam.stop()
"""

import queue
import threading
import time
import cv2
import numpy as np


class CameraCapture:
    """
    Thread-safe camera capture wrapper.

    Parameters
    ----------
    config : dict
        Parsed config.yaml content. Relevant keys:
          - camera_index  (int)
          - capture_mode  ("usb" | "trigger")
    """

    def __init__(self, config: dict):
        self._index: int = config.get("camera_index", 0)
        self._mode: str = config.get("capture_mode", "usb")
        self._cap: cv2.VideoCapture | None = None
        self._frame_queue: queue.Queue = queue.Queue(maxsize=2)
        self._stop_event = threading.Event()
        self._trigger_event = threading.Event()
        self._thread: threading.Thread | None = None

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Open the camera and start the background acquisition thread."""
        self._cap = cv2.VideoCapture(self._index)
        if not self._cap.isOpened():
            raise RuntimeError(f"Cannot open camera at index {self._index}")

        self._stop_event.clear()
        if self._mode == "trigger":
            self._thread = threading.Thread(target=self._trigger_loop, daemon=True)
        else:
            self._thread = threading.Thread(target=self._continuous_loop, daemon=True)
        self._thread.start()

    def trigger(self) -> None:
        """
        Fire a software trigger (only meaningful in "trigger" mode).
        Signals the background thread to capture one frame.
        """
        if self._mode == "trigger":
            self._trigger_event.set()

    def get_frame(self, timeout: float = 1.0) -> np.ndarray | None:
        """
        Retrieve the most recent frame from the queue.

        Returns
        -------
        np.ndarray (BGR) or None if no frame arrived within `timeout` seconds.
        """
        try:
            # Drain stale frames, keep only the newest
            frame = None
            while True:
                frame = self._frame_queue.get_nowait()
        except queue.Empty:
            pass

        if frame is not None:
            return frame

        # Wait for a fresh frame
        try:
            return self._frame_queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def stop(self) -> None:
        """Stop acquisition and release camera resources."""
        self._stop_event.set()
        self._trigger_event.set()   # unblock waiting thread
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self._cap is not None:
            self._cap.release()

    # ------------------------------------------------------------------
    # Background threads
    # ------------------------------------------------------------------

    def _continuous_loop(self) -> None:
        """Continuously grab frames; drop oldest when queue is full."""
        while not self._stop_event.is_set():
            ret, frame = self._cap.read()
            if not ret:
                time.sleep(0.005)
                continue
            self._enqueue(frame)

    def _trigger_loop(self) -> None:
        """Wait for trigger event, then grab exactly one frame."""
        while not self._stop_event.is_set():
            fired = self._trigger_event.wait(timeout=0.1)
            if not fired:
                continue
            self._trigger_event.clear()
            if self._stop_event.is_set():
                break
            ret, frame = self._cap.read()
            if ret:
                self._enqueue(frame)

    def _enqueue(self, frame: np.ndarray) -> None:
        """Put frame into queue, discarding oldest if full."""
        if self._frame_queue.full():
            try:
                self._frame_queue.get_nowait()
            except queue.Empty:
                pass
        self._frame_queue.put_nowait(frame)
