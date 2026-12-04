"""Precise freeze-violation detector.

Two independent channels judge every player during RED LIGHT:

1. POSE channel - keypoint displacement from the frozen reference pose,
   normalised by body size and by each player's own measured keypoint
   jitter (from the calibration freeze). Robust to lighting; catches large
   and medium movements (steps, arm swings, leaning).

2. PIXEL channel - brightness change versus the reference frame, inside the
   player's own body silhouette (built from the skeleton), in units of the
   camera's measured noise. Gain/offset drift (auto-exposure) is removed by
   fitting the background. A morphological opening sized in centimetres
   removes sub-threshold edge shimmer and natural sway, so what survives is
   a real displacement of at least `min_move_cm`. Catches very small
   movements: a hand twitch, a head turn, shifting a foot.

A player is flagged when either channel stays above its threshold for
`confirm_s` seconds (and at least two samples). Every threshold is defined in centimetres
(config.Sensitivity) and converted per player, so distance to the camera
does not change the rule.
"""
import time
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

from .config import TORSO_CM, Sensitivity
from .pose import COCO_NAMES, KP_CONF, SKELETON, torso_px

BODY_EDGES = [e for e in SKELETON if e[0] >= 5 or e[1] >= 5] + [(0, 5), (0, 6)]
JUDGED_KP = [0, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
DEFAULT_KP_NOISE = 0.012          # torso units, used if no calibration
REGION_NAMES = {
    0: "head", 1: "head", 2: "head", 3: "head", 4: "head",
    5: "left shoulder", 6: "right shoulder", 7: "left arm", 8: "right arm",
    9: "left hand", 10: "right hand", 11: "hips", 12: "hips",
    13: "left leg", 14: "right leg", 15: "left foot", 16: "right foot",
}


def prep_gray(frame):
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(g, (5, 5), 1.2).astype(np.float32)


def _odd(n):
    n = int(round(n))
    return n if n % 2 == 1 else n + 1


def expand_box(box, frac, w, h):
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    return (int(max(0, x1 - frac * bw)), int(max(0, y1 - frac * bh)),
            int(min(w, x2 + frac * bw)), int(min(h, y2 + frac * bh)))


def body_mask(roi, kpts, conf, box, torso, dilate=0.10):
    """Silhouette prior drawn from the skeleton, in ROI coordinates."""
    x0, y0, x1, y1 = roi
    m = np.zeros((max(1, y1 - y0), max(1, x1 - x0)), np.uint8)
    k = (kpts - np.array([x0, y0], np.float32))
    ok = conf > KP_CONF
    pt = lambda i: (int(k[i][0]), int(k[i][1]))
    if ok.sum() < 5:
        bx1, by1, bx2, by2 = box - np.array([x0, y0, x0, y0], np.float32)
        cv2.ellipse(m, (int((bx1 + bx2) / 2), int((by1 + by2) / 2)),
                    (int((bx2 - bx1) / 2), int((by2 - by1) / 2)), 0, 0, 360, 255, -1)
        return m
    th = max(3, int(0.30 * torso))
    for a, b in BODY_EDGES:
        if ok[a] and ok[b]:
            cv2.line(m, pt(a), pt(b), 255, th)
    if ok[[5, 6, 11, 12]].all():
        cv2.fillPoly(m, [np.array([pt(5), pt(6), pt(12), pt(11)], np.int32)], 255)
    head = [i for i in (0, 1, 2, 3, 4) if ok[i]]
    if head:
        c = k[head].mean(axis=0)
        cv2.circle(m, (int(c[0]), int(c[1])), int(0.32 * torso), 255, -1)
    for w_, e_ in ((9, 7), (10, 8)):           # hands extend past the wrist
        if ok[w_]:
            c = k[w_] + (0.25 * (k[w_] - k[e_]) if ok[e_] else 0)
            cv2.circle(m, (int(c[0]), int(c[1])), int(0.32 * torso), 255, -1)
    for a in (15, 16):                          # feet
        if ok[a]:
            cv2.circle(m, pt(a), int(0.24 * torso), 255, -1)
    d = _odd(max(3, dilate * torso))
    return cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d)))


@dataclass
class MotionResult:
    score: float = 0.0          # max of both channels, 1.0 = threshold
    pose_score: float = 0.0
    pixel_score: float = 0.0
    streak: int = 0
    triggered: bool = False
    reason: str = ""
    move_cm: float = 0.0        # approx. largest keypoint displacement
    area_cm2: float = 0.0       # approx. largest changed area
    roi: tuple = (0, 0, 1, 1)
    moving_mask: np.ndarray = None   # uint8 in ROI coordinates
    body_mask: np.ndarray = None


@dataclass
class _Track:
    kp_noise: np.ndarray = field(default_factory=lambda: np.full(17, DEFAULT_KP_NOISE, np.float32))
    calib: list = field(default_factory=list)
    hist: deque = field(default_factory=lambda: deque(maxlen=3))
    base_kpts: np.ndarray = None
    base_conf: np.ndarray = None
    base_box: np.ndarray = None
    torso: float = 100.0
    roi: tuple = None
    base_mask: np.ndarray = None
    ema: np.ndarray = None
    pose_n: int = 0
    pose_t0: float = 0.0
    px_n: int = 0
    px_t0: float = 0.0
    last: MotionResult = field(default_factory=MotionResult)


class MotionJudge:
    """Owns reference frames and per-player state across a RED phase."""

    def __init__(self, sens: Sensitivity):
        self.sens = sens
        self.tracks = {}
        self.cam_sigma = 1.5          # blurred-grey noise, refined by calibration
        self.sigma = 1.5
        self.gain = (1.0, 0.0)
        self.scene_ok = True
        self._unstable = 0
        self._frames = deque(maxlen=3)
        self._prev = None
        self._calib_sig = []
        self.base = None
        self.base_others = []
        self.frozen = False
        self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)

    def track(self, pid):
        if pid not in self.tracks:
            self.tracks[pid] = _Track()
        return self.tracks[pid]

    def forget(self, pid):
        self.tracks.pop(pid, None)

    # ----------------------------------------------------------- calibration
    def calibrate_update(self, gray, players, pose_fresh=True):
        """Call each frame while everyone deliberately stands still."""
        if self._prev is not None and self._prev.shape == gray.shape:
            d = np.abs(gray[::4, ::4] - self._prev[::4, ::4])
            self._calib_sig.append(1.4826 * float(np.median(d)) / np.sqrt(2))
        self._prev = gray
        for pid, p in players.items():
            if p is None or not pose_fresh:
                continue
            t = self.track(pid)
            s = torso_px(p.kpts, p.conf, p.box)
            t.calib.append((p.kpts / s, p.conf.copy()))

    def calibrate_finish(self):
        if self._calib_sig:
            self.cam_sigma = float(np.clip(np.median(self._calib_sig), 0.4, 10.0))
        self._calib_sig, self._prev = [], None
        report = {}
        for pid, t in self.tracks.items():
            if len(t.calib) >= 5:
                k = np.stack([c[0] for c in t.calib])            # (T,17,2)
                c = np.stack([c[1] for c in t.calib])
                d = np.linalg.norm(np.diff(k, axis=0), axis=2)   # (T-1,17)
                good = (c[1:] > KP_CONF) & (c[:-1] > KP_CONF)
                noise = np.full(17, DEFAULT_KP_NOISE, np.float32)
                for i in range(17):
                    if good[:, i].sum() >= 3:
                        noise[i] = 1.4826 * np.median(d[good[:, i], i]) / np.sqrt(2) * 1.4
                t.kp_noise = np.clip(noise, 0.004, 0.05).astype(np.float32)
                report[pid] = float(np.median(t.kp_noise) * TORSO_CM)
            t.calib = []
        return {"camera_noise": self.cam_sigma, "pose_jitter_cm": report}

    # ----------------------------------------------------------- red phase
    def begin_red(self):
        self.frozen = False
        self.base = None
        self.base_others = []
        self._frames.clear()
        self._unstable = 0
        self.scene_ok = True
        for t in self.tracks.values():
            t.hist.clear()
            t.base_kpts = None
            t.roi = None
            t.pose_n = t.px_n = 0
            t.ema = None
            t.last = MotionResult()

    def settle(self, gray, players, pose_fresh=True, others=None):
        """Grace period: keep refreshing the reference while people settle.
        others: every detected person (remembered so that someone walking
        AWAY from a frozen player does not count as that player moving)."""
        self._frames.append(gray)
        if others is not None:
            self.base_others = list(others)
        for pid, p in players.items():
            if p is not None and (pose_fresh or not self.track(pid).hist):
                self.track(pid).hist.append((p.kpts.copy(), p.conf.copy(), p.box.copy()))

    def _freeze(self, gray, players):
        frames = list(self._frames) or [gray]
        self.base = np.mean(frames, axis=0).astype(np.float32)
        self.frozen = True
        for pid, p in players.items():
            self._freeze_player(pid, p, gray.shape)

    def _freeze_player(self, pid, p, shape):
        t = self.track(pid)
        if not t.hist and p is None:
            return
        if not t.hist:
            t.hist.append((p.kpts.copy(), p.conf.copy(), p.box.copy()))
        h, w = shape
        t.base_kpts = np.mean([x[0] for x in t.hist], axis=0)
        t.base_conf = np.min([x[1] for x in t.hist], axis=0)
        t.base_box = np.mean([x[2] for x in t.hist], axis=0)
        t.torso = torso_px(t.base_kpts, t.base_conf, t.base_box)
        t.roi = expand_box(t.base_box, 0.15, w, h)
        t.base_mask = body_mask(t.roi, t.base_kpts, t.base_conf, t.base_box, t.torso)
        t.ema = t.base_kpts.copy()
        t.pose_n = t.px_n = 0

    def rebase(self, gray):
        """Re-lock the reference frame after a scene disturbance."""
        self.base = gray.copy()

    # ----------------------------------------------------------- judging
    def _photometric(self, gray, people):
        """Fit gray ~ a*base + b on background, return residual and noise."""
        h, w = gray.shape
        bg = np.ones((h, w), bool)
        for p in people:
            x0, y0, x1, y1 = expand_box(p.box, 0.10, w, h)
            bg[y0:y1, x0:x1] = False
        s = (slice(None, None, 4), slice(None, None, 4))
        bgs = bg[s]
        g, b = gray[s][bgs], self.base[s][bgs]
        a, off = 1.0, 0.0
        if g.size > 2000:
            A = np.vstack([b, np.ones_like(b)]).T
            a, off = np.linalg.lstsq(A, g, rcond=None)[0]
            r = g - (a * b + off)
            keep = np.abs(r - np.median(r)) < 3 * 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-3
            if keep.sum() > 1000:
                a, off = np.linalg.lstsq(A[keep], g[keep], rcond=None)[0]
            r = g - (a * b + off)
            sig = 1.4826 * float(np.median(np.abs(r)))
            outlier = float(np.mean(np.abs(r) > 6 * max(self.cam_sigma, 0.8)))
        else:
            off = float(np.median(gray[s] - self.base[s]))
            sig, outlier = self.cam_sigma, 0.0
        self.gain = (float(a), float(off))
        self.sigma = float(np.clip(sig, 0.7 * self.cam_sigma, 6 * self.cam_sigma))
        stable = outlier < 0.12 and 0.85 < a < 1.18
        return stable

    def judge(self, gray, players, others, t=None, pose_fresh=True):
        """players: {pid: Person or None}; others: every detected Person.
        t: capture time (s). pose_fresh: False when `players` are the same
        pose results as last call (pose runs slower than the camera).

        Returns {pid: MotionResult}.
        """
        now = time.perf_counter() if t is None else t
        if not self.frozen:
            self._freeze(gray, players)
        stable = self._photometric(gray, others)
        if not stable:
            self._unstable += 1
            self.scene_ok = False
        elif self._unstable:
            # scene just recovered (camera bumped / lights changed): re-lock
            self._unstable = 0
            self.rebase(gray)
            self.scene_ok = True
        else:
            self.scene_ok = True

        out = {}
        for pid, p in players.items():
            tr = self.track(pid)
            if tr.base_kpts is None:
                self._freeze_player(pid, p, gray.shape)
                if tr.base_kpts is None:
                    continue
            r = self._judge_player(tr, p, gray, others, now, pose_fresh, use_pixels=self.scene_ok)
            tr.last = r
            out[pid] = r
        return out

    def _judge_player(self, t, p, gray, others, now, pose_fresh=True, use_pixels=True):
        s = self.sens
        px_per_cm = t.torso / TORSO_CM
        res = MotionResult(roi=t.roi)
        names = []

        # ---------------- pose channel (only on a new pose result)
        if p is not None and not pose_fresh:
            res.pose_score, res.move_cm = t.last.pose_score, t.last.move_cm
            if res.pose_score >= 1 and t.last.reason:
                names.append(t.last.reason.split(" + ")[0])
        elif p is not None:
            t.ema = 0.5 * t.ema + 0.5 * p.kpts
            d = np.linalg.norm(t.ema - t.base_kpts, axis=1) / t.torso
            ok = (t.base_conf > 0.5) & (p.conf > 0.5)
            idx = [i for i in JUDGED_KP if ok[i]]
            if len(idx) >= 3:
                thr = np.maximum(s.pose_z * t.kp_noise[idx], s.pose_cm / TORSO_CM)
                ratio = d[idx] / thr
                order = np.argsort(ratio)[::-1]
                res.pose_score = float(ratio[order[1]])        # 2nd largest
                res.move_cm = float(d[idx][order[0]] * TORSO_CM)
                if res.pose_score >= 1:
                    names.append(REGION_NAMES[idx[order[0]]])

        # ---------------- pixel channel
        if use_pixels and self.base is not None:
            x0, y0, x1, y1 = t.roi
            a, off = self.gain
            ref = a * self.base[y0:y1, x0:x1] + off
            cur = gray[y0:y1, x0:x1]
            diff = np.abs(cur - ref)
            changed = diff > s.pixel_k * self.sigma
            # Brightness change alone also fires when patterned clothing sways
            # by a pixel. Optical flow measures the actual displacement, so a
            # pixel only counts if it really travelled >= min_move_cm.
            # 0.8: flow slightly under-reads motion at object edges
            min_px = max(1.0, 0.8 * s.min_move_cm * px_per_cm)
            if changed.any():
                flow = self.dis.calc(np.clip(ref, 0, 255).astype(np.uint8),
                                     np.clip(cur, 0, 255).astype(np.uint8), None)
                mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
                changed &= mag >= min_px
            moving = changed.astype(np.uint8) * 255
            mask = t.base_mask
            if p is not None:
                cur = body_mask(t.roi, p.kpts, p.conf, p.box, t.torso)
                mask = cv2.bitwise_or(mask, cur)
            mask = self._exclude_others(mask, t, p, list(others) + self.base_others)
            moving = cv2.bitwise_and(moving, mask)
            ks = 3
            moving = cv2.morphologyEx(moving, cv2.MORPH_OPEN,
                                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ks, ks)))
            n, lab, stats, cents = cv2.connectedComponentsWithStats(moving, connectivity=8)
            area_thr = max(s.blob_cm2 * px_per_cm ** 2, 2.0 * ks * ks)
            if n > 1:
                j = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
                area = float(stats[j, cv2.CC_STAT_AREA])
                res.pixel_score = area / area_thr
                res.area_cm2 = area / px_per_cm ** 2
                if res.pixel_score >= 1:
                    names.append(self._region(t, p, cents[j]))
            res.moving_mask = moving
            res.body_mask = mask

        res.score = max(res.pose_score, res.pixel_score)
        # a channel must stay over threshold for confirm_s and >= 2 samples
        if pose_fresh:
            if res.pose_score >= 1:
                t.pose_t0 = now if t.pose_n == 0 else t.pose_t0
                t.pose_n += 1
            else:
                t.pose_n = 0
        if res.pixel_score >= 1:
            t.px_t0 = now if t.px_n == 0 else t.px_t0
            t.px_n += 1
        else:
            t.px_n = 0
        res.streak = max(t.pose_n, t.px_n)
        res.triggered = ((t.pose_n >= 2 and now - t.pose_t0 >= s.confirm_s * 0.5) or
                         (t.px_n >= 2 and now - t.px_t0 >= s.confirm_s))
        if names:
            res.reason = " + ".join(dict.fromkeys(names))
        return res

    def _region(self, t, p, centroid):
        x0, y0 = t.roi[:2]
        c = np.array([centroid[0] + x0, centroid[1] + y0])
        k = p.kpts if p is not None else t.base_kpts
        cf = p.conf if p is not None else t.base_conf
        best, bd = 11, 1e9
        for i in range(17):
            if cf[i] > KP_CONF:
                dd = float(np.linalg.norm(k[i] - c))
                if dd < bd:
                    best, bd = i, dd
        return REGION_NAMES[best]

    @staticmethod
    def _exclude_others(mask, t, p, others):
        """Remove pixels that belong to other people (neighbours, people
        standing in front, eliminated players walking off).

        Someone nearer the camera (lower feet) who overlaps me is an
        occluder: all their pixels are removed. For side-by-side people a
        pixel stays mine only if it is closer to my skeleton than to theirs.
        """
        x0, y0, x1, y1 = t.roi
        my_bottom = t.base_box[3]
        my_c = np.array([(t.base_box[0] + t.base_box[2]) / 2, (t.base_box[1] + t.base_box[3]) / 2])
        my_d = None
        for q in others:
            if p is not None and q is p:
                continue
            if np.linalg.norm(q.center - my_c) < 0.25 * t.torso:   # that is me (at freeze)
                continue
            if q.box[2] < x0 or q.box[0] > x1 or q.box[3] < y0 or q.box[1] > y1:
                continue
            qs = torso_px(q.kpts, q.conf, q.box)
            has_skel = (q.conf > KP_CONF).sum() >= 5
            if not has_skel:                     # no usable skeleton: whole box
                qm = np.zeros_like(mask)
                bx = (q.box - np.array([x0, y0, x0, y0], np.float32)).astype(int)
                cv2.rectangle(qm, (bx[0], bx[1]), (bx[2], bx[3]), 255, -1)
            else:
                qm = body_mask(t.roi, q.kpts, q.conf, q.box, qs, dilate=0.15)
            if q.box[3] > my_bottom + 0.15 * t.torso or not has_skel:
                mask = cv2.bitwise_and(mask, cv2.bitwise_not(qm))   # occluder
                continue
            if my_d is None:
                k = p.kpts if p is not None else t.base_kpts
                c = p.conf if p is not None else t.base_conf
                my_d = skeleton_distance(t.roi, k, c)
                base_d = skeleton_distance(t.roi, t.base_kpts, t.base_conf)
                my_d = np.minimum(my_d, base_d)
            q_d = skeleton_distance(t.roi, q.kpts, q.conf)
            theirs = (qm > 0) & (q_d < my_d)
            mask = mask.copy()
            mask[theirs] = 0
        return mask


def skeleton_distance(roi, kpts, conf):
    """Distance (px) from every ROI pixel to the person's skeleton lines."""
    x0, y0, x1, y1 = roi
    m = np.full((max(1, y1 - y0), max(1, x1 - x0)), 255, np.uint8)
    k = kpts - np.array([x0, y0], np.float32)
    ok = conf > KP_CONF
    for a, b in BODY_EDGES:
        if ok[a] and ok[b]:
            cv2.line(m, (int(k[a][0]), int(k[a][1])), (int(k[b][0]), int(k[b][1])), 0, 2)
    for i in range(len(k)):
        if ok[i]:
            cv2.circle(m, (int(k[i][0]), int(k[i][1])), 2, 0, -1)
    if m.min() > 0:
        return np.full(m.shape, 1e6, np.float32)
    return cv2.distanceTransform(m, cv2.DIST_L2, 3)

def evidence_image(frame, res: MotionResult, color=(0, 0, 255)):
    """Crop of the player with the moving pixels painted red."""
    x0, y0, x1, y1 = res.roi
    crop = frame[y0:y1, x0:x1].copy()
    if res.moving_mask is not None and res.moving_mask.shape[:2] == crop.shape[:2]:
        overlay = crop.copy()
        overlay[res.moving_mask > 0] = color
        crop = cv2.addWeighted(overlay, 0.6, crop, 0.4, 0)
        cnts, _ = cv2.findContours(res.moving_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(crop, cnts, -1, (0, 255, 255), 1, cv2.LINE_AA)
    return crop
