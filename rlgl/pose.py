"""Multi-person pose estimation + tracking (Ultralytics YOLO pose, COCO-17).

The 13 landmarks from the dataset specification are a subset of COCO-17,
so the same names are used everywhere (game, dataset, classifier).
"""
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

COCO_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]
IDX = {n: i for i, n in enumerate(COCO_NAMES)}

# Dataset-spec landmark set (Section 8 of the documentation).
LANDMARKS = [
    "nose", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]
LANDMARK_IDX = [IDX[n] for n in LANDMARKS]
UPPER = [IDX[n] for n in ("nose", "left_shoulder", "right_shoulder", "left_elbow",
                          "right_elbow", "left_wrist", "right_wrist")]
LOWER = [IDX[n] for n in ("left_hip", "right_hip", "left_knee", "right_knee",
                          "left_ankle", "right_ankle")]

SKELETON = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12),
            (11, 13), (13, 15), (12, 14), (14, 16), (0, 1), (0, 2), (1, 3), (2, 4)]

KP_CONF = 0.35


@dataclass
class Person:
    track_id: int
    box: np.ndarray            # x1, y1, x2, y2 (pixels)
    kpts: np.ndarray           # (17, 2) pixels
    conf: np.ndarray           # (17,)
    score: float = 1.0
    extra: dict = field(default_factory=dict)

    @property
    def center(self):
        return np.array([(self.box[0] + self.box[2]) / 2, (self.box[1] + self.box[3]) / 2])

    @property
    def height(self):
        return float(self.box[3] - self.box[1])

    @property
    def area(self):
        return float((self.box[2] - self.box[0]) * (self.box[3] - self.box[1]))


def torso_px(kpts, conf, box=None):
    """Mid-shoulder to mid-hip distance in pixels (body size reference)."""
    if min(conf[5], conf[6], conf[11], conf[12]) >= KP_CONF:
        s = float(np.linalg.norm((kpts[5] + kpts[6]) / 2 - (kpts[11] + kpts[12]) / 2))
        if s > 10:
            return s
    if box is not None:
        return max(20.0, 0.30 * float(box[3] - box[1]))
    return 100.0


def iou_matrix(a, b):
    """Pairwise IoU between (N,4) and (M,4) xyxy boxes."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-6)


class SimpleTracker:
    """IoU + keypoint-distance tracker with Hungarian matching.

    Self-contained (no `lap` dependency) and good enough for a game where
    players are few and spread out. Lost tracks are kept for `max_age`
    frames so a briefly occluded player keeps the same ID.
    """

    def __init__(self, max_age=45, min_iou=0.1):
        self.max_age = max_age
        self.min_iou = min_iou
        self.tracks = {}       # id -> dict(box, kpts, conf, age)
        self.next_id = 1

    def reset(self):
        self.tracks.clear()
        self.next_id = 1

    def update(self, people):
        from scipy.optimize import linear_sum_assignment

        ids = list(self.tracks)
        tb = np.array([self.tracks[i]["box"] for i in ids], np.float32).reshape(-1, 4)
        db = np.array([p.box for p in people], np.float32).reshape(-1, 4)
        iou = iou_matrix(tb, db)
        cost = 1.0 - iou
        for r, tid in enumerate(ids):        # keypoint similarity tie-breaker
            t = self.tracks[tid]
            for c, p in enumerate(people):
                ok = (t["conf"] > KP_CONF) & (p.conf > KP_CONF)
                if ok.sum() >= 3:
                    d = np.linalg.norm(t["kpts"][ok] - p.kpts[ok], axis=1).mean()
                    cost[r, c] += 0.5 * min(1.0, d / max(1.0, p.height))
        assigned = set()
        if len(ids) and len(people):
            rows, cols = linear_sum_assignment(cost)
            for r, c in zip(rows, cols):
                if iou[r, c] >= self.min_iou:
                    people[c].track_id = ids[r]
                    assigned.add(c)
                    self.tracks[ids[r]].update(box=people[c].box, kpts=people[c].kpts,
                                               conf=people[c].conf, age=0)
        for c, p in enumerate(people):
            if c not in assigned:
                p.track_id = self.next_id
                self.tracks[self.next_id] = dict(box=p.box, kpts=p.kpts, conf=p.conf, age=0)
                self.next_id += 1
        live = {p.track_id for p in people}
        for tid in list(self.tracks):
            if tid not in live:
                self.tracks[tid]["age"] += 1
                if self.tracks[tid]["age"] > self.max_age:
                    del self.tracks[tid]
        return people


class PoseEstimator:
    def __init__(self, model_path, imgsz=640, conf=0.35, device=None, track=True):
        from ultralytics import YOLO

        path = Path(model_path)
        self.model = YOLO(str(path) if path.exists() else model_path)
        self.imgsz = imgsz
        self.conf = conf
        self.device = device
        self.track = track
        self.tracker = SimpleTracker()
        self.model.predict(np.zeros((480, 640, 3), np.uint8), imgsz=imgsz,
                           device=device, verbose=False)

    def reset_tracker(self):
        """Forget all track IDs (call between independent video clips)."""
        self.tracker.reset()

    def __call__(self, frame):
        res = self.model.predict(frame, imgsz=self.imgsz, conf=self.conf, device=self.device,
                                 verbose=False)[0]
        out = []
        if res.boxes is None or len(res.boxes) == 0 or res.keypoints is None:
            return self.tracker.update(out) if self.track else out
        xyxy = res.boxes.xyxy.cpu().numpy()
        scores = res.boxes.conf.cpu().numpy()
        kp = res.keypoints.xy.cpu().numpy()
        kc = res.keypoints.conf
        kc = kc.cpu().numpy() if kc is not None else np.ones(kp.shape[:2], np.float32)
        for i, (box, k, c, s) in enumerate(zip(xyxy, kp, kc, scores)):
            out.append(Person(-(i + 1), box.astype(np.float32), k.astype(np.float32),
                              c.astype(np.float32), float(s)))
        return self.tracker.update(out) if self.track else out


class PoseWorker:
    """Runs pose estimation in a background thread on the newest camera
    frame, so the game loop (and the pixel channel) can run at full camera
    frame rate while pose updates as fast as the CPU/GPU allows."""

    def __init__(self, estimator, camera):
        import threading

        self.est = estimator
        self.cam = camera
        self.lock = threading.Lock()
        self.people = []
        self.seq = 0
        self.frame_n = 0
        self.ms = 0.0
        self.running = True
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t.start()

    def _loop(self):
        import time

        last = -1
        while self.running:
            frame, _, n = self.cam.read()
            if frame is None or n == last:
                time.sleep(0.003)
                continue
            last = n
            t0 = time.perf_counter()
            people = self.est(frame)
            dt = (time.perf_counter() - t0) * 1000
            with self.lock:
                self.people, self.frame_n = people, n
                self.seq += 1
                self.ms = 0.8 * self.ms + 0.2 * dt if self.ms else dt

    def latest(self):
        """(people, sequence number) - sequence changes on every new result."""
        with self.lock:
            return list(self.people), self.seq

    def stop(self):
        self.running = False
        self._t.join(timeout=2)


def largest_person(people):
    return max(people, key=lambda p: p.area) if people else None


def draw_skeleton(img, kpts, conf, color, thickness=2):
    for a, b in SKELETON:
        if conf[a] > KP_CONF and conf[b] > KP_CONF:
            cv2.line(img, tuple(int(v) for v in kpts[a]), tuple(int(v) for v in kpts[b]),
                     color, thickness, cv2.LINE_AA)
    for i in range(len(kpts)):
        if conf[i] > KP_CONF:
            cv2.circle(img, tuple(int(v) for v in kpts[i]), thickness + 1, color, -1, cv2.LINE_AA)
