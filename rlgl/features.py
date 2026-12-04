"""Per-frame movement features, shared by extract_features.py (offline,
from recorded clips) and the live classifier (webcam). Using one code path
for both avoids train/serve skew.

All motion values are in torso-lengths per second, so they do not depend on
the camera distance or the frame rate.
"""
from collections import deque

import numpy as np

from .pose import IDX, KP_CONF, LANDMARKS, LOWER, UPPER, torso_px

WINDOWS = {"w05": 0.5, "w15": 1.5}       # seconds


def feature_columns():
    cols = []
    for n in LANDMARKS:
        cols += [f"{n}_x", f"{n}_y", f"{n}_visibility", f"{n}_rx", f"{n}_ry", f"{n}_delta"]
    cols += ["mean_landmark_displacement", "upper_body_displacement", "lower_body_displacement",
             "hand_displacement", "head_displacement", "foot_displacement",
             "hip_speed", "hip_dy", "box_height_change", "pixel_motion"]
    for w in WINDOWS:
        cols += [f"{w}_mean_disp_mean", f"{w}_mean_disp_max", f"{w}_upper_mean", f"{w}_lower_mean",
                 f"{w}_hand_max", f"{w}_head_max", f"{w}_foot_max", f"{w}_hip_speed_mean",
                 f"{w}_hip_travel", f"{w}_hip_dy_std", f"{w}_ankle_gap_std", f"{w}_pixel_mean"]
    return cols


# Absolute image position says *where* someone stood, not *how* they moved;
# keep it in the CSV (spec compatibility) but do not train on it.
TRAIN_EXCLUDE = {f"{n}_{a}" for n in LANDMARKS for a in ("x", "y")}


def train_columns():
    return [c for c in feature_columns() if c not in TRAIN_EXCLUDE]


class FeatureBuilder:
    """Feed one person's pose frame by frame; returns a feature dict."""

    def __init__(self):
        self.prev = None
        self.hist = deque()          # (t, dict of per-frame motion values)

    def reset(self):
        self.prev = None
        self.hist.clear()

    def update(self, kpts, conf, box, frame_w, frame_h, t, pixel_motion=0.0):
        s = torso_px(kpts, conf, box)
        ok = conf > KP_CONF
        hip = (kpts[IDX["left_hip"]] + kpts[IDX["right_hip"]]) / 2
        f = {}
        for n in LANDMARKS:
            i = IDX[n]
            f[f"{n}_x"] = float(kpts[i][0] / frame_w)
            f[f"{n}_y"] = float(kpts[i][1] / frame_h)
            f[f"{n}_visibility"] = float(conf[i])
            f[f"{n}_rx"] = float((kpts[i][0] - hip[0]) / s)
            f[f"{n}_ry"] = float((kpts[i][1] - hip[1]) / s)

        speed = np.zeros(17, np.float32)
        hip_speed = hip_dy = box_change = 0.0
        if self.prev is not None:
            pk, pc, ph, pbox, pt, ps = self.prev
            dt = max(1e-3, t - pt)
            both = ok & (pc > KP_CONF)
            # local (body-relative) motion, so walking does not dominate every joint
            rel_now = (kpts - hip) / s
            rel_prev = (pk - ph) / ps
            speed = np.where(both, np.linalg.norm(rel_now - rel_prev, axis=1) / dt, 0.0)
            hip_speed = float(np.linalg.norm(hip - ph) / s / dt)
            hip_dy = float((hip[1] - ph[1]) / s / dt)
            box_change = float(((box[3] - box[1]) - (pbox[3] - pbox[1])) / s / dt)
        self.prev = (kpts.copy(), conf.copy(), hip.copy(), box.copy(), t, s)

        for n in LANDMARKS:
            f[f"{n}_delta"] = float(speed[IDX[n]])
        sel = lambda ids: float(np.mean(speed[ids])) if len(ids) else 0.0
        lm = [IDX[n] for n in LANDMARKS]
        f["mean_landmark_displacement"] = sel(lm)
        f["upper_body_displacement"] = sel(UPPER)
        f["lower_body_displacement"] = sel(LOWER)
        f["hand_displacement"] = float(max(speed[9], speed[10]))
        f["head_displacement"] = float(speed[0])
        f["foot_displacement"] = float(max(speed[15], speed[16]))
        f["hip_speed"] = hip_speed
        f["hip_dy"] = hip_dy
        f["box_height_change"] = box_change
        f["pixel_motion"] = float(pixel_motion)

        ankle_gap = float((kpts[15][0] - kpts[16][0]) / s) if ok[15] and ok[16] else 0.0
        self.hist.append((t, f["mean_landmark_displacement"], f["upper_body_displacement"],
                          f["lower_body_displacement"], f["hand_displacement"],
                          f["head_displacement"], f["foot_displacement"], hip_speed,
                          hip.copy() / s, hip_dy, ankle_gap, pixel_motion))
        while self.hist and t - self.hist[0][0] > max(WINDOWS.values()):
            self.hist.popleft()
        for w, sec in WINDOWS.items():
            h = [x for x in self.hist if t - x[0] <= sec]
            col = lambda j: np.array([x[j] for x in h], np.float32)
            f[f"{w}_mean_disp_mean"] = float(col(1).mean())
            f[f"{w}_mean_disp_max"] = float(col(1).max())
            f[f"{w}_upper_mean"] = float(col(2).mean())
            f[f"{w}_lower_mean"] = float(col(3).mean())
            f[f"{w}_hand_max"] = float(col(4).max())
            f[f"{w}_head_max"] = float(col(5).max())
            f[f"{w}_foot_max"] = float(col(6).max())
            f[f"{w}_hip_speed_mean"] = float(col(7).mean())
            f[f"{w}_hip_travel"] = float(np.linalg.norm(h[-1][8] - h[0][8]))
            f[f"{w}_hip_dy_std"] = float(col(9).std())
            f[f"{w}_ankle_gap_std"] = float(col(10).std())
            f[f"{w}_pixel_mean"] = float(col(11).mean())
        return f


def pixel_motion_energy(prev_gray, gray, box):
    """Fraction of pixels in the person box whose brightness changed
    noticeably since the previous frame (cheap motion-energy cue)."""
    if prev_gray is None:
        return 0.0
    h, w = gray.shape
    x1, y1, x2, y2 = [int(v) for v in box]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return 0.0
    d = np.abs(gray[y1:y2, x1:x2].astype(np.int16) - prev_gray[y1:y2, x1:x2].astype(np.int16))
    return float((d > 12).mean())
