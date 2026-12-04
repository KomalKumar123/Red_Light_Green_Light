#!/usr/bin/env python3
"""
Red Light / Green Light (Squid Game style) movement detector.

- YOLO pose model detects up to N players (full body, webcam).
- GREEN light: music plays, players may move.
- RED light: music stops instantly, every tracked player's pose is
  compared against the pose at the stop moment. Move -> OUT.
- Two modes: MANUAL (you press SPACE) and AUTO (random timings).

Run:  python main.py            (manual mode)
      python main.py --auto     (start in auto mode)
"""
import argparse
import math
import os
import random
import struct
import threading
import time
import wave

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(HERE, "assets")
SNAPS = os.path.join(HERE, "snapshots")

WIN = "Red Light / Green Light"
LOBBY, GREEN, RED, OVER = "LOBBY", "GREEN", "RED", "OVER"

# COCO-17 keypoint indices
HEAD_IDX = [0, 3, 4]            # nose, left ear, right ear
BODY_IDX = list(range(5, 17))   # shoulders, elbows, wrists, hips, knees, ankles
SKELETON = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12),
            (11, 13), (13, 15), (12, 14), (14, 16), (0, 1), (0, 2), (1, 3), (2, 4)]

C_GREEN = (0, 200, 0)
C_RED = (0, 0, 230)
C_WHITE = (255, 255, 255)
C_GRAY = (150, 150, 150)
C_YELLOW = (0, 220, 255)


# --------------------------------------------------------------------------
# Audio
# --------------------------------------------------------------------------
def make_music(path, rate=22050):
    """Write a simple built-in tune (used only if you don't supply your own)."""
    melody = [(392, .3), (392, .3), (440, .3), (392, .3), (523, .6), (494, .6),
              (392, .3), (392, .3), (440, .3), (392, .3), (587, .6), (523, .6),
              (392, .3), (392, .3), (784, .4), (659, .4), (523, .3), (494, .3), (440, .6),
              (698, .3), (698, .3), (659, .4), (523, .3), (587, .3), (523, .8)]
    samples = []
    for freq, dur in melody:
        n = int(rate * dur)
        for i in range(n):
            t = i / rate
            env = max(0.0, min(1.0, i / (0.02 * rate), (n - i) / (0.05 * rate)))
            v = 0.5 * math.sin(2 * math.pi * freq * t) + 0.2 * math.sin(4 * math.pi * freq * t)
            samples.append(int(32767 * 0.4 * env * v))
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(struct.pack("<%dh" % len(samples), *samples))


class Audio:
    def __init__(self, path=None):
        self.ok = False
        self.pg = None
        try:
            import pygame
            pygame.mixer.init()
            if path is None:
                for name in ("music.mp3", "music.ogg", "music.wav"):
                    cand = os.path.join(ASSETS, name)
                    if os.path.exists(cand):
                        path = cand
                        break
            if path is None:
                path = os.path.join(ASSETS, "music.wav")
                make_music(path)
            pygame.mixer.music.load(path)
            self.pg = pygame
            self.ok = True
        except Exception as e:  # game still works silently
            print(f"[audio] disabled: {e}")

    def play(self):
        if self.ok:
            self.pg.mixer.music.play(-1)

    def stop(self):
        if self.ok:
            self.pg.mixer.music.stop()


# --------------------------------------------------------------------------
# Camera: reads in a background thread, always keeps only the newest frame
# so there is no buffered-frame lag at the stop moment.
# --------------------------------------------------------------------------
class Camera:
    def __init__(self, index, width, height):
        self.cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open camera {index}. Try --camera 1")
        self.lock = threading.Lock()
        self.frame = None
        self.stamp = 0.0
        self.running = True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while self.running:
            ok, f = self.cap.read()
            if ok:
                with self.lock:
                    self.frame = f
                    self.stamp = time.perf_counter()
            else:
                time.sleep(0.01)

    def read(self):
        with self.lock:
            if self.frame is None:
                return None, 0.0
            return self.frame.copy(), self.stamp

    def release(self):
        self.running = False
        time.sleep(0.05)
        self.cap.release()


# --------------------------------------------------------------------------
# Movement maths
# --------------------------------------------------------------------------
def torso_scale(k, c, box, min_conf=0.5):
    """Body size in pixels, so near/far players are judged fairly."""
    if min(c[5], c[6], c[11], c[12]) >= min_conf:
        s = float(np.linalg.norm((k[5] + k[6]) / 2 - (k[11] + k[12]) / 2))
    else:
        s = 0.35 * float(box[3] - box[1])
    return max(s, 30.0)


def motion_score(base, base_c, cur, cur_c, scale, idx, min_conf=0.5):
    """Second-largest keypoint displacement / body size.

    Using the 2nd largest (not the largest) means one jittery keypoint
    can't eliminate someone alone; a real movement shifts several points.
    """
    d = []
    for i in idx:
        if base_c[i] >= min_conf and cur_c[i] >= min_conf:
            d.append(float(np.linalg.norm(cur[i] - base[i])))
    if len(d) < 3:
        return 0.0
    d.sort(reverse=True)
    return d[1] / scale


def parse_dets(result):
    out = []
    b = result.boxes
    if b is None or b.xyxy is None or result.keypoints is None:
        return out
    xyxy = b.xyxy.cpu().numpy()
    kp = result.keypoints.xy.cpu().numpy()
    kc = result.keypoints.conf
    kc = kc.cpu().numpy() if kc is not None else np.ones(kp.shape[:2], dtype=np.float32)
    for idx_det, (box, k, c) in enumerate(zip(xyxy, kp, kc), 1):
        area = float((box[2] - box[0]) * (box[3] - box[1]))
        out.append(dict(tid=idx_det, box=box, kpts=k, conf=c, area=area))
    return out


def center(box):
    return np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])


# --------------------------------------------------------------------------
# Game
# --------------------------------------------------------------------------
class Player:
    def __init__(self, pid):
        self.pid = pid
        self.alive = True
        self.visible = False
        self.box = None
        self.kpts = None
        self.conf = None
        self.baseline = None
        self.base_conf = None
        self.scale = 100.0
        self.score = 0.0
        self.streak = 0


class Game:
    def __init__(self, args, audio):
        self.a = args
        self.audio = audio
        self.state = LOBBY
        self.mode = "auto" if args.auto else "manual"
        self.players = {}
        self.lobby_dets = []
        self.red_start = 0.0
        self.next_switch = 0.0
        self.relink_dist = 200.0
        self.debug = False
        self.idx = BODY_IDX if args.no_head else BODY_IDX + HEAD_IDX
        os.makedirs(SNAPS, exist_ok=True)

    # ---- state changes ---------------------------------------------------
    def start_game(self, frame_w):
        dets = sorted(self.lobby_dets, key=lambda d: -d["area"])[: self.a.players]
        if not dets:
            print("[game] nobody detected - cannot start")
            return
        dets.sort(key=lambda d: center(d["box"])[0])  # P1 = leftmost
        self.players = {}
        for i, d in enumerate(dets, 1):
            p = Player(i)
            self.players[i] = p
            self._assign(p, d)
        self.relink_dist = 0.25 * frame_w
        print(f"[game] started with {len(self.players)} players, mode={self.mode}")
        self.go_green()

    def go_green(self):
        self.state = GREEN
        self.audio.play()
        self._schedule()

    def go_red(self):
        # stop the sound first, then timestamp: that instant is "the moment".
        self.audio.stop()
        self.red_start = time.perf_counter()
        self.state = RED
        for p in self.players.values():
            p.score, p.streak = 0.0, 0
            if p.alive and p.kpts is not None:
                self._set_baseline(p)   # pose from the last frame before stop
            else:
                p.baseline = None
        self._schedule()

    def toggle(self):
        if self.state == GREEN:
            self.go_red()
        elif self.state == RED:
            self.go_green()

    def to_lobby(self):
        self.audio.stop()
        self.state = LOBBY
        self.players = {}

    def toggle_mode(self):
        self.mode = "manual" if self.mode == "auto" else "auto"
        if self.state in (GREEN, RED):
            self._schedule()
        print(f"[game] mode -> {self.mode}")

    def _schedule(self):
        if self.mode != "auto":
            return
        a = self.a
        if self.state == GREEN:
            dur = random.uniform(a.green_min, a.green_max)
        else:
            dur = random.uniform(a.red_min, a.red_max)
        self.next_switch = time.perf_counter() + dur

    # ---- per-frame update -------------------------------------------------
    def update(self, dets, frame, stamp):
        now = time.perf_counter()
        if self.mode == "auto" and self.state in (GREEN, RED) and now >= self.next_switch:
            self.toggle()
        if self.state == LOBBY:
            self.lobby_dets = dets
            return
        self._associate(dets)
        if self.state == RED:
            self._check_motion(now, stamp, frame)

    def _assign(self, p, d):
        p.visible = True
        p.box, p.kpts, p.conf = d["box"], d["kpts"], d["conf"]

    def _associate(self, dets):
        for p in self.players.values():
            p.visible = False
        # Match each detection greedily to the closest player within relink_dist.
        pairs = []
        for di, d in enumerate(dets):
            c = center(d["box"])
            for p in self.players.values():
                if p.box is None:
                    continue
                dist = float(np.linalg.norm(center(p.box) - c))
                if dist < self.relink_dist:
                    pairs.append((dist, di, p.pid))
        pairs.sort(key=lambda item: item[0])
        used_dets = set()
        used_pids = set()
        for _, di, pid in pairs:
            if di in used_dets or pid in used_pids:
                continue
            self._assign(self.players[pid], dets[di])
            used_dets.add(di)
            used_pids.add(pid)

    def _set_baseline(self, p):
        p.baseline = p.kpts.copy()
        p.base_conf = p.conf.copy()
        p.scale = torso_scale(p.kpts, p.conf, p.box)

    def _check_motion(self, now, stamp, frame):
        in_grace = (now - self.red_start) < self.a.grace
        for p in self.players.values():
            if not p.alive or not p.visible:
                continue
            if in_grace or p.baseline is None:
                self._set_baseline(p)   # let people settle, re-baseline
                p.score, p.streak = 0.0, 0
                continue
            if stamp < self.red_start:  # frame captured before the stop
                continue
            p.score = motion_score(p.baseline, p.base_conf, p.kpts, p.conf, p.scale, self.idx)
            if p.score > self.a.sensitivity:
                p.streak += 1
            else:
                p.streak = 0
            if p.streak >= self.a.confirm_frames:
                self._eliminate(p, frame)

    def _eliminate(self, p, frame):
        p.alive = False
        name = time.strftime("%H%M%S") + f"_P{p.pid}.jpg"
        cv2.imwrite(os.path.join(SNAPS, name), frame)
        print(f"[game] P{p.pid} is OUT (score {p.score:.2f}) -> snapshots/{name}")
        if not any(q.alive for q in self.players.values()):
            self.audio.stop()
            self.state = OVER

    # ---- input -------------------------------------------------------------
    def handle_key(self, key, frame_w):
        if key in (ord("q"), 27):
            return False
        if key == ord("s") and self.state in (LOBBY, OVER):
            if self.state == OVER:
                self.to_lobby()
            else:
                self.start_game(frame_w)
        elif key == ord(" "):
            self.toggle()
        elif key == ord("m"):
            self.toggle_mode()
        elif key == ord("l"):
            self.to_lobby()
        elif key == ord("d"):
            self.debug = not self.debug
        return True

    # ---- drawing -----------------------------------------------------------
    def _person(self, frame, box, k, c, color, label):
        x1, y1, x2, y2 = [int(v) for v in box]
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        for a, b in SKELETON:
            if c[a] > 0.4 and c[b] > 0.4:
                cv2.line(frame, tuple(int(v) for v in k[a]), tuple(int(v) for v in k[b]), color, 2)
        cv2.putText(frame, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    def _banner(self, frame, text, color):
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 54), color, -1)
        cv2.putText(frame, text, (14, 38), cv2.FONT_HERSHEY_SIMPLEX, 1.0, C_WHITE, 2)

    def draw(self, frame):
        h, w = frame.shape[:2]
        if self.state == LOBBY:
            for _, d in enumerate(self.lobby_dets, 1):
                self._person(frame, d["box"], d["kpts"], d["conf"], C_WHITE, "")
            self._banner(frame, f"LOBBY: {len(self.lobby_dets)} seen (max {self.a.players}) - press S to start",
                         (90, 90, 90))
        else:
            for p in self.players.values():
                if p.box is None:
                    continue
                if not p.alive:
                    self._person(frame, p.box, p.kpts, p.conf, C_RED, f"P{p.pid} OUT")
                elif p.visible:
                    lab = f"P{p.pid}"
                    if self.debug and self.state == RED:
                        lab += f" {p.score:.2f}/{self.a.sensitivity:.2f}"
                    self._person(frame, p.box, p.kpts, p.conf, C_GREEN, lab)
                else:
                    self._person(frame, p.box, p.kpts, p.conf, C_GRAY, f"P{p.pid} (lost)")
            alive = sum(q.alive for q in self.players.values())
            if self.state == GREEN:
                self._banner(frame, f"GREEN LIGHT   alive {alive}/{len(self.players)}", (0, 140, 0))
            elif self.state == RED:
                self._banner(frame, f"RED LIGHT   alive {alive}/{len(self.players)}", (0, 0, 200))
                cv2.rectangle(frame, (0, 0), (w - 1, h - 1), C_RED, 12)
            else:
                self._banner(frame, "ALL PLAYERS OUT - press S for lobby", (60, 60, 60))
        cv2.putText(frame, f"mode: {self.mode.upper()}", (w - 230, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.8, C_YELLOW, 2)
        hint = "S start | SPACE green/red | M auto/manual | D debug | L lobby | Q quit"
        cv2.putText(frame, hint, (12, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, C_WHITE, 1)


# --------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Squid Game red light / green light detector")
    p.add_argument("--camera", type=int, default=0, help="webcam index (try 1 if 0 fails)")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--model", default="yolov8s-pose.pt", help="use yolov8n-pose.pt if too slow")
    p.add_argument("--device", default=None, help="e.g. 0 for GPU, cpu, mps")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--players", type=int, default=5)
    p.add_argument("--auto", action="store_true", help="start in automatic mode")
    p.add_argument("--green-min", type=float, default=2.0)
    p.add_argument("--green-max", type=float, default=6.0)
    p.add_argument("--red-min", type=float, default=2.0)
    p.add_argument("--red-max", type=float, default=5.0)
    p.add_argument("--sensitivity", type=float, default=0.12,
                   help="movement threshold as a fraction of torso size (lower = stricter)")
    p.add_argument("--grace", type=float, default=0.3,
                   help="seconds after STOP in which people may still settle (0 = strict)")
    p.add_argument("--confirm-frames", type=int, default=2,
                   help="consecutive frames over threshold before OUT")
    p.add_argument("--no-head", action="store_true", help="ignore nose/ears")
    p.add_argument("--music", default=None, help="path to your own music file")
    p.add_argument("--fullscreen", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    from ultralytics import YOLO  # imported here so the file stays testable

    print("[init] loading model (first run downloads it)...")
    model = YOLO(args.model)
    model.predict(np.zeros((480, 640, 3), np.uint8), verbose=False, device=args.device)

    cam = Camera(args.camera, args.width, args.height)
    game = Game(args, Audio(args.music))
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    if args.fullscreen:
        cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    last = 0.0
    try:
        while True:
            frame, stamp = cam.read()
            if frame is None or stamp == last:
                if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                    break
                continue
            last = stamp
            res = model(frame, conf=0.4, imgsz=args.imgsz, device=args.device, verbose=False)
            game.update(parse_dets(res[0]), frame, stamp)
            game.draw(frame)
            cv2.imshow(WIN, frame)
            if not game.handle_key(cv2.waitKey(1) & 0xFF, frame.shape[1]):
                break
    finally:
        game.audio.stop()
        cam.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()