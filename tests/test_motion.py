"""Synthetic tests for the precise motion judge (no camera, no model needed).

A textured stick-figure "player" is rendered onto a textured background
with real-looking sensor noise, then specific movements are applied.

Run:  python tests/test_motion.py
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rlgl.config import PRESETS, TORSO_CM, preset  # noqa: E402
from rlgl.motion import MotionJudge, prep_gray       # noqa: E402
from rlgl.pose import Person                         # noqa: E402

W, H = 1280, 720
RNG = np.random.default_rng(7)
BG = cv2.GaussianBlur(RNG.integers(40, 200, (H, W, 3), dtype=np.uint8), (0, 0), 3)
TEX = cv2.GaussianBlur(RNG.integers(0, 255, (H, W, 3), dtype=np.uint8), (0, 0), 1.5)

# Person ~ 520 px tall, torso 150 px  ->  3 px per cm
BASE_KP = np.array([
    [640, 150], [630, 140], [650, 140], [620, 145], [660, 145],     # head
    [590, 210], [690, 210], [570, 290], [710, 290], [560, 360],      # shoulders, elbows, l wrist
    [720, 360], [605, 360], [675, 360], [600, 470], [680, 470],      # r wrist, hips, knees
    [600, 580], [680, 580],                                         # ankles
], np.float32)
SKEL = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12),
        (11, 13), (13, 15), (12, 14), (14, 16)]
PX_PER_CM = 150 / TORSO_CM


def render(kp, hand_shift=(0, 0), finger_shift=(0, 0), brightness=1.0, other_x=None):
    img = BG.copy()
    m = np.zeros((H, W), np.uint8)
    for a, b in SKEL:
        cv2.line(m, tuple(int(v) for v in kp[a]), tuple(int(v) for v in kp[b]), 255, 34)
    cv2.fillPoly(m, [kp[[5, 6, 12, 11]].astype(np.int32)], 255)
    cv2.circle(m, tuple(int(v) for v in kp[0]), 40, 255, -1)
    shifted = np.roll(np.roll(TEX, int(kp[0][0] - BASE_KP[0][0]), 1), int(kp[0][1] - BASE_KP[0][1]), 0)
    img[m > 0] = shifted[m > 0]
    # right hand: 8 cm patch with its own texture
    hx, hy = (kp[10] + np.array(hand_shift)).astype(int)
    hs = int(8 * PX_PER_CM / 2)
    img[hy - hs:hy + hs, hx - hs:hx + hs] = (30, 60, 200)
    cv2.rectangle(img, (hx - hs, hy - hs), (hx + hs, hy + hs), (240, 240, 240), 2)
    # left index finger: 1.5 cm x 6 cm
    fx, fy = (kp[9] + np.array([0, 18]) + np.array(finger_shift)).astype(int)
    fw, fh = int(1.5 * PX_PER_CM / 2), int(6 * PX_PER_CM)
    img[fy:fy + fh, fx - fw:fx + fw] = (200, 220, 240)
    if other_x is not None:   # a second person walking past on the right
        cv2.rectangle(img, (other_x, 120), (other_x + 140, 600), (80, 140, 90), -1)
    img = img.astype(np.float32) * brightness
    img += RNG.normal(0, 3.0, img.shape)          # sensor noise
    return np.clip(img, 0, 255).astype(np.uint8)


def person(kp, tid=1):
    box = np.array([kp[:, 0].min() - 40, kp[:, 1].min() - 50, kp[:, 0].max() + 40, kp[:, 1].max() + 20],
                   np.float32)
    return Person(tid, box, kp.copy(), np.full(17, 0.95, np.float32))


def jitter(kp, px=1.0):
    return kp + RNG.normal(0, px, kp.shape).astype(np.float32)


def run(sens_name, scenario, frames=12):
    judge = MotionJudge(preset(sens_name))
    for _ in range(15):          # calibration freeze
        img = render(BASE_KP)
        judge.calibrate_update(prep_gray(img), {1: person(jitter(BASE_KP))})
    judge.calibrate_finish()
    judge.begin_red()
    for _ in range(4):
        img = render(BASE_KP)
        judge.settle(prep_gray(img), {1: person(jitter(BASE_KP))})
    caught, best = False, 0.0
    for f in range(frames):
        kp, kw = BASE_KP, {}
        others = []
        if scenario == "hand_2cm":
            kw["hand_shift"] = (0, 2 * PX_PER_CM) if f >= 3 else (0, 0)
        elif scenario == "hand_1cm":
            kw["hand_shift"] = (0, 1 * PX_PER_CM) if f >= 3 else (0, 0)
        elif scenario == "finger_1cm":
            kw["finger_shift"] = (1.0 * PX_PER_CM, 0) if f >= 3 else (0, 0)
        elif scenario == "step":
            kp = BASE_KP + np.array([25, 0], np.float32) * min(1, f / 3)
        elif scenario == "sway":     # natural 0.3 cm sway of whole body
            kp = BASE_KP + np.array([0.3 * PX_PER_CM * np.sin(f), 0], np.float32)
        elif scenario == "lights":   # auto-exposure brightens the image 8%
            kw["brightness"] = 1.0 + 0.08 * min(1, f / 4)
        elif scenario == "passerby":
            kw["other_x"] = 760 + 25 * f
            others.append(Person(2, np.array([760 + 25 * f, 120, 900 + 25 * f, 600], np.float32),
                                 np.zeros((17, 2), np.float32), np.zeros(17, np.float32)))
        img = render(np.round(kp), **kw)
        p = person(jitter(kp))
        r = judge.judge(prep_gray(img), {1: p}, [p] + others, t=f / 15.0)[1]
        best = max(best, r.score)
        caught |= r.triggered
    return caught, best


EXPECT = {
    # scenario: set of presets that MUST catch it (others must not), None = nobody
    "still": set(),
    "sway": set(),
    "lights": set(),
    "passerby": set(),
    "step": {"relaxed", "normal", "strict", "extreme"},
    "hand_2cm": {"normal", "strict", "extreme"},
    "hand_1cm": {"strict", "extreme"},
    "finger_1cm": {"extreme"},
}


def main():
    failures = 0
    names = [p.name for p in PRESETS]
    print(f"{'scenario':<12}" + "".join(f"{n:>18}" for n in names))
    for scen, must in EXPECT.items():
        row = f"{scen:<12}"
        for n in names:
            caught, best = run(n, scen)
            want = n in must
            ok = caught == want or (not want and scen.startswith(("hand", "finger")))
            failures += not ok
            row += f"{('CAUGHT' if caught else 'ok'):>9} {best:5.2f}{'' if ok else ' X':>3}"
        print(row)
    print("\nFAILURES:", failures)
    return failures


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
