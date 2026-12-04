"""Multi-player isolation tests: one player's movement must never get a
neighbour (or someone they walk in front of) flagged.

Run:  python tests/test_multiplayer.py
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rlgl.config import TORSO_CM, preset  # noqa: E402
from rlgl.motion import MotionJudge, prep_gray  # noqa: E402
from rlgl.pose import Person  # noqa: E402

W, H = 1280, 720
RNG = np.random.default_rng(3)
BG = cv2.GaussianBlur(RNG.integers(40, 200, (H, W, 3), dtype=np.uint8), (0, 0), 3)
SKEL = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12),
        (11, 13), (13, 15), (12, 14), (14, 16)]
# template skeleton centred on x=0, torso 120 px
T = np.array([[0, 120], [-8, 112], [8, 112], [-16, 116], [16, 116], [-40, 170], [40, 170],
              [-56, 235], [56, 235], [-62, 290], [62, 290], [-30, 290], [30, 290],
              [-32, 380], [32, 380], [-32, 470], [32, 470]], np.float32)
TORSO = 120.0
PX_PER_CM = TORSO / TORSO_CM


class Figure:
    def __init__(self, x, y=0, scale=1.0, seed=0):
        self.kp = T * scale + np.array([x, y], np.float32)
        self.tex = cv2.GaussianBlur(np.random.default_rng(seed).integers(0, 255, (H, W, 3), dtype=np.uint8),
                                    (0, 0), 1.5)
        self.hand = np.zeros(2, np.float32)

    def draw(self, img):
        m = np.zeros((H, W), np.uint8)
        kp = self.kp.copy()
        kp[10] += self.hand
        kp[8] += self.hand * 0.5
        for a, b in SKEL:
            cv2.line(m, tuple(int(v) for v in kp[a]), tuple(int(v) for v in kp[b]), 255, 28)
        cv2.fillPoly(m, [kp[[5, 6, 12, 11]].astype(np.int32)], 255)
        cv2.circle(m, tuple(int(v) for v in kp[0]), 34, 255, -1)
        off = (int(self.kp[0][0] - T[0][0]), int(self.kp[0][1] - T[0][1]))
        tex = np.roll(np.roll(self.tex, off[0], 1), off[1], 0)
        img[m > 0] = tex[m > 0]
        # right forearm + hand carry their own texture, so it moves with them
        fm = np.zeros((H, W), np.uint8)
        cv2.line(fm, tuple(int(v) for v in kp[8]), tuple(int(v) for v in kp[10]), 255, 28)
        cv2.circle(fm, tuple(int(v) for v in kp[10]), 18, 255, -1)
        ht = np.roll(np.roll(tex, int(self.hand[0]), 1), int(round(self.hand[1])), 0)
        img[fm > 0] = ht[fm > 0]
        self._drawn = kp

    def person(self, tid):
        kp = self._drawn + RNG.normal(0, 1.0, self._drawn.shape).astype(np.float32)
        box = np.array([kp[:, 0].min() - 35, kp[:, 1].min() - 45, kp[:, 0].max() + 35,
                        kp[:, 1].max() + 15], np.float32)
        return Person(tid, box, kp, np.full(17, 0.95, np.float32))


def frame(figs):
    img = BG.copy()
    for f in sorted(figs, key=lambda f: f.kp[:, 1].max()):   # far first, near last
        f.draw(img)
    img = img.astype(np.float32) + RNG.normal(0, 3.0, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def run(scenario, sens="strict", frames=14):
    figs = {1: Figure(380, seed=1), 2: Figure(560, seed=2), 3: Figure(740, seed=3)}
    walker = None
    judge = MotionJudge(preset(sens))
    for _ in range(12):
        img = frame(figs.values())
        judge.calibrate_update(prep_gray(img), {k: f.person(k) for k, f in figs.items()})
    judge.calibrate_finish()
    judge.begin_red()
    for _ in range(4):
        img = frame(figs.values())
        ppl = {k: f.person(k) for k, f in figs.items()}
        judge.settle(prep_gray(img), ppl, others=list(ppl.values()))
    if scenario == "occluder":    # eliminated player walks out IN FRONT of P1 and P2
        walker = Figure(250, y=60, scale=1.12, seed=9)
    caught = set()
    for i in range(frames):
        if scenario == "hand" and i >= 3:
            figs[2].hand = np.array([0, 3 * PX_PER_CM], np.float32)        # P2 hand 3 cm
        if scenario == "neighbour_walks":
            figs[3].kp += np.array([18, 0], np.float32)                     # P3 walks right
        if walker is not None:
            walker.kp += np.array([45, 0], np.float32)
        allf = list(figs.values()) + ([walker] if walker else [])
        img = frame(allf)
        people = {k: f.person(k) for k, f in figs.items()}
        others = list(people.values()) + ([walker.person(99)] if walker else [])
        judged = {k: v for k, v in people.items() if not (scenario == "neighbour_walks" and k == 3)}
        res = judge.judge(prep_gray(img), judged, others, t=i / 15)
        caught |= {k for k, r in res.items() if r.triggered}
    return caught


EXPECT = {"still": set(), "hand": {2}, "neighbour_walks": set(), "occluder": set()}


def main():
    fails = 0
    for scen, want in EXPECT.items():
        got = run(scen)
        ok = got == want
        fails += not ok
        print(f"{scen:<16} flagged={sorted(got)}  expected={sorted(want)}  {'ok' if ok else 'FAIL'}")
    print("FAILURES:", fails)
    return fails


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
