"""Threaded webcam reader that always hands out the newest frame (no lag)."""
import sys
import threading
import time

import cv2


class Camera:
    def __init__(self, index=0, width=1280, height=720, fps=30, lock_exposure=False):
        backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
        self.cap = cv2.VideoCapture(index, backend)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open camera {index}. Try --camera 1")
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if lock_exposure:
            # Auto-exposure changes brightness and looks like movement.
            # 0.25 = manual on DirectShow, 1 = manual on V4L2.
            self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25 if sys.platform == "win32" else 1)
            self.cap.set(cv2.CAP_PROP_AUTO_WB, 0)
        self.lock = threading.Lock()
        self.frame = None
        self.stamp = 0.0
        self.count = 0
        self.running = True
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t.start()
        t0 = time.perf_counter()
        while self.frame is None and time.perf_counter() - t0 < 5:
            time.sleep(0.02)
        if self.frame is None:
            raise RuntimeError(f"Camera {index} opened but returned no frames")

    @property
    def size(self):
        h, w = self.frame.shape[:2]
        return w, h

    def _loop(self):
        while self.running:
            ok, f = self.cap.read()
            if ok:
                with self.lock:
                    self.frame = f
                    self.stamp = time.perf_counter()
                    self.count += 1
            else:
                time.sleep(0.01)

    def read(self):
        """Return (frame_copy, capture_time, frame_number)."""
        with self.lock:
            if self.frame is None:
                return None, 0.0, 0
            return self.frame.copy(), self.stamp, self.count

    def measure_fps(self, seconds=1.0):
        c0 = self.count
        time.sleep(seconds)
        return max(1.0, (self.count - c0) / seconds)

    def release(self):
        self.running = False
        self._t.join(timeout=1)
        self.cap.release()


class VideoCamera(Camera):
    """Plays a video file in real time through the Camera interface, so the
    game and detector can be tested on recorded multi-person footage."""

    def __init__(self, path, loop=True):
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open video {path}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.loop = loop
        self.lock = threading.Lock()
        self.frame, self.stamp, self.count = None, 0.0, 0
        self.running = True
        self.ended = False
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t.start()
        t0 = time.perf_counter()
        while self.frame is None and time.perf_counter() - t0 < 5:
            time.sleep(0.02)
        if self.frame is None:
            raise RuntimeError(f"Video {path} has no frames")

    def _loop(self):
        period = 1.0 / self.fps
        nxt = time.perf_counter()
        while self.running:
            ok, f = self.cap.read()
            if not ok:
                if self.loop:
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                self.ended = True
                break
            nxt += period
            time.sleep(max(0.0, nxt - time.perf_counter()))
            with self.lock:
                self.frame, self.stamp = f, time.perf_counter()
                self.count += 1
