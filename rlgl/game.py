"""Game state machine, player registry, rendering."""
import random
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import ui
from .config import PRESETS, SNAPSHOTS
from .motion import MotionJudge, MotionResult, evidence_image, prep_gray
from .features import pixel_motion_energy
from .pose import draw_skeleton, torso_px

LOBBY, CALIBRATE, COUNTDOWN, GREEN, RED, OVER = (
    "LOBBY", "CALIBRATE", "COUNTDOWN", "GREEN", "RED", "OVER")
ALIVE, FLAGGED, OUT, FINISHED = "alive", "flagged", "out", "finished"
PANEL_W = 400


@dataclass
class Player:
    pid: int
    color: tuple
    track_id: int
    person: object = None
    last_box: np.ndarray = None
    last_seen: float = 0.0
    status: str = ALIVE
    result: MotionResult = field(default_factory=MotionResult)
    reason: str = ""
    evidence: np.ndarray = None
    evidence_path: str = ""
    reds_survived: int = 0
    ml_label: str = ""

    @property
    def in_play(self):
        return self.status in (ALIVE, FLAGGED)


class Game:
    def __init__(self, args, audio, classifier=None):
        self.a = args
        self.audio = audio
        self.classifier = classifier
        self.sens_i = [p.name for p in PRESETS].index(args.sensitivity)
        self.judge = MotionJudge(PRESETS[self.sens_i])
        self.phase = LOBBY
        self.phase_t = time.perf_counter()
        self.mode = args.mode            # manual | random | smart
        self.activity = 0.0              # how fast players move (torso/s)
        self._act_prev = {}
        self._last_update = time.perf_counter()
        self.review = not args.no_review
        self.players = {}
        self.lobby_people = []
        self.selected = None
        self.debug = False
        self.show_help = True
        self.next_switch = 0.0
        self.red_start = 0.0
        self.round = 0
        self.game_start = 0.0
        self.message = ""
        self.message_t = 0.0
        self.calib_report = None
        self.session = time.strftime("%Y%m%d_%H%M%S")
        self.frame_shape = (720, 1280)
        self.fps = 0.0
        self.pose_fps = 0.0
        self.pose_fresh = True
        self._ml_prev = None
        self.start_at = None             # pending delayed start (solo testing)

    # ------------------------------------------------------------ helpers
    @property
    def sens(self):
        return PRESETS[self.sens_i]

    def say(self, msg):
        print(f"[game] {msg}")
        self.message, self.message_t = msg, time.perf_counter()

    def set_phase(self, phase):
        self.phase = phase
        self.phase_t = time.perf_counter()

    def elapsed(self):
        return time.perf_counter() - self.phase_t

    # ------------------------------------------------------------ flow
    def start(self):
        if not self.lobby_people:
            self.say("Nobody detected - stand in view, full body visible")
            return
        people = sorted(self.lobby_people, key=lambda p: -p.area)[: self.a.players]
        people.sort(key=lambda p: p.center[0])                    # P1 = leftmost
        self.players = {}
        self.judge = MotionJudge(self.sens)
        for i, p in enumerate(people, 1):
            self.players[i] = Player(i, ui.PLAYER_COLORS[(i - 1) % len(ui.PLAYER_COLORS)],
                                     p.track_id, p, p.box.copy(), time.perf_counter())
        self.round = 0
        n = len(self.players)
        self.say(f"{n} player{'s' if n != 1 else ''} registered")
        if self.a.calibrate > 0:
            self.set_phase(CALIBRATE)
        else:
            self.set_phase(COUNTDOWN)
            self.audio.sfx("beep")

    def go_green(self):
        self.set_phase(GREEN)
        if self.round == 0:
            self.game_start = time.perf_counter()
        self.audio.sfx("green")
        self.audio.music(True)
        self._schedule()

    def go_red(self):
        self.audio.music(False)          # pauses: GREEN resumes the same spot
        self.audio.sfx("red")
        self.red_start = time.perf_counter()
        self.round += 1
        self.set_phase(RED)
        self.judge.begin_red()
        for p in self.players.values():
            p.result = MotionResult()
        self._schedule()

    def end_red(self):
        for p in self.players.values():
            if p.status == ALIVE:
                p.reds_survived += 1
        self.go_green()

    def toggle(self):
        if self.phase == GREEN:
            self.go_red()
        elif self.phase == RED:
            self.end_red()

    def game_over(self, why=""):
        self.audio.stop()
        self.set_phase(OVER)
        winners = [p for p in self.players.values() if p.status in (ALIVE, FINISHED)]
        if winners:
            self.audio.sfx("win")
        self.say(why or "Game over")

    def to_lobby(self):
        self.audio.stop()
        self.players = {}
        self.set_phase(LOBBY)

    def _schedule(self):
        """RANDOM: pick both phase lengths. SMART: pick RED length only;
        GREEN ends via _smart_stop()."""
        if self.mode == "manual":
            return
        lo, hi = ((self.a.green_min, self.a.green_max) if self.phase == GREEN
                  else (self.a.red_min, self.a.red_max))
        self.next_switch = time.perf_counter() + random.uniform(lo, hi)

    def _track_activity(self, dt):
        """Median body speed of players in play (torso lengths / s)."""
        speeds = []
        for p in self.players.values():
            q = p.person
            if q is None or not p.in_play:
                continue
            pts = [11, 12, 9, 10, 15, 16]
            prev = self._act_prev.get(p.pid)
            s = torso_px(q.kpts, q.conf, q.box)
            if prev is not None and self.pose_fresh:
                pk, pt = prev
                ok = q.conf[pts] > 0.4
                if ok.any() and self._now - pt > 1e-3:
                    d = np.linalg.norm(q.kpts[pts][ok] - pk[pts][ok], axis=1).mean() / s
                    speeds.append(d / (self._now - pt))
            if self.pose_fresh:
                self._act_prev[p.pid] = (q.kpts.copy(), self._now)
        if speeds:
            self.activity = 0.7 * self.activity + 0.3 * float(np.median(speeds))

    def _smart_stop(self, dt):
        """AI caller: stops are likelier while players are moving fast, so
        people get caught mid-stride; still random so nobody can predict it."""
        e = self.elapsed()
        if e >= self.a.green_max:
            return True
        if e < self.a.green_min:
            return False
        hazard = 0.2 + 1.6 * float(np.clip(self.activity / 0.8, 0, 1))   # stops per second
        return random.random() < 1 - np.exp(-hazard * dt)

    # ------------------------------------------------------------ per frame
    def update(self, frame, people, stamp, pose_fresh=True):
        now = time.perf_counter()
        dt, self._last_update = now - self._last_update, now
        self._now = now
        self.pose_fresh = pose_fresh
        self.audio.tick()
        self.frame_shape = frame.shape[:2]
        if self.phase == LOBBY:
            self.lobby_people = people
            if self.start_at is not None and now >= self.start_at:
                self.start_at = None
                self.start()
            return
        self._associate(people, now)
        if self.classifier is not None:
            # pixel motion between consecutive camera frames, as in training
            g8 = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            for p in self.players.values():
                if p.person is not None:
                    pm = pixel_motion_energy(self._ml_prev, g8, p.person.box)
                    if pose_fresh:
                        p.ml_label = self.classifier.update(p.pid, p.person, frame.shape, stamp, pm)
            self._ml_prev = g8

        if self.phase == CALIBRATE:
            self.judge.calibrate_update(prep_gray(frame),
                                        {pid: p.person for pid, p in self.players.items()},
                                        pose_fresh)
            if self.elapsed() >= self.a.calibrate:
                self.calib_report = self.judge.calibrate_finish()
                cr = self.calib_report
                jit = cr["pose_jitter_cm"]
                self.say(f"Calibrated: camera noise {cr['camera_noise']:.2f}, "
                         f"pose jitter {np.median(list(jit.values())) if jit else 0:.1f} cm")
                self.set_phase(COUNTDOWN)
                self.audio.sfx("beep")
        elif self.phase == COUNTDOWN:
            if self.elapsed() >= 3.0:
                self.go_green()
        elif self.phase in (GREEN, RED):
            if self.a.time_limit and now - self.game_start > self.a.time_limit and self.round:
                for p in self.players.values():
                    if p.in_play:
                        p.status, p.reason = OUT, "time up"
                self.game_over("Time is up!")
                return
            self._track_activity(dt)
            if self.mode == "smart" and self.phase == GREEN:
                if self._smart_stop(dt):
                    self.go_red()
            elif self.mode != "manual" and now >= self.next_switch:
                self.toggle()
            if self.phase == RED and stamp > self.red_start:
                self._judge(frame, people, now)
            if not any(p.in_play for p in self.players.values()):
                self.game_over("No players left in the game")

    def _associate(self, people, now):
        free = list(people)
        for p in self.players.values():
            p.person = None
        for p in self.players.values():           # same tracker ID
            for q in free:
                if q.track_id == p.track_id:
                    p.person = q
                    free.remove(q)
                    break
        h, w = self.frame_shape
        lost = [p for p in self.players.values() if p.person is None and p.last_box is not None]
        pairs = []
        for p in lost:                             # re-link by position
            c = np.array([(p.last_box[0] + p.last_box[2]) / 2, (p.last_box[1] + p.last_box[3]) / 2])
            for q in free:
                d = float(np.linalg.norm(q.center - c))
                if d < 0.15 * w:
                    pairs.append((d, p.pid, q))
        used = set()
        for d, pid, q in sorted(pairs, key=lambda x: x[0]):
            p = self.players[pid]
            if p.person is None and id(q) not in used:
                p.person, p.track_id = q, q.track_id
                used.add(id(q))
        for p in self.players.values():
            if p.person is not None:
                p.last_box = p.person.box.copy()
                p.last_seen = now

    def _judge(self, frame, people, now):
        judged = {pid: p.person for pid, p in self.players.items() if p.status == ALIVE}
        gray = prep_gray(frame)
        if now - self.red_start < self.sens.grace:
            self.judge.settle(gray, judged, self.pose_fresh, others=people)
            return
        results = self.judge.judge(gray, judged, people, t=now, pose_fresh=self.pose_fresh)
        for pid, r in results.items():
            p = self.players[pid]
            p.result = r
            if r.triggered and p.status == ALIVE:
                self._flag(p, frame, r)

    def _flag(self, p, frame, r):
        why = r.reason or "movement"
        if r.pose_score >= r.pixel_score:
            detail = f"{why} moved ~{r.move_cm:.1f} cm"
        else:
            detail = f"{why} moved (area ~{r.area_cm2:.0f} sq cm)"
        p.reason = detail
        p.evidence = evidence_image(frame, r)
        p.evidence_path = self._save_evidence(p, frame, r)
        if self.review:
            p.status = FLAGGED
            self.audio.sfx("beep")
            self.say(f"P{p.pid} flagged: {detail} - Y confirm / N forgive")
        else:
            self._eliminate(p)

    def _eliminate(self, p):
        p.status = OUT
        self.audio.sfx("out")
        self.say(f"P{p.pid} is OUT - {p.reason}")

    def _save_evidence(self, p, frame, r):
        folder = SNAPSHOTS / self.session
        folder.mkdir(parents=True, exist_ok=True)
        img = frame.copy()
        x0, y0, x1, y1 = r.roi
        ev = evidence_image(frame, r)
        img[y0:y1, x0:x1] = ev
        cv2.rectangle(img, (x0, y0), (x1, y1), (0, 0, 255), 3)
        cv2.putText(img, f"P{p.pid} round {self.round}: {p.reason}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2, cv2.LINE_AA)
        path = folder / f"{time.strftime('%H%M%S')}_P{p.pid}_round{self.round}.jpg"
        cv2.imwrite(str(path), img)
        return str(path)

    # ------------------------------------------------------------ input
    def pending_review(self):
        flagged = [p for p in self.players.values() if p.status == FLAGGED]
        return flagged[0] if flagged else None

    def handle_key(self, key):
        if key < 0 or key == 255:
            return True
        ch = chr(key).lower() if key < 256 else ""
        if key == 27 or ch == "q":
            return False
        if ch == "s":
            if self.phase == LOBBY and self.a.start_delay > 0:
                self.start_at = time.perf_counter() + self.a.start_delay
                self.say(f"Get into position: starting in {self.a.start_delay:.0f}s")
            elif self.phase == LOBBY:
                self.start()
            elif self.phase == OVER:
                self.to_lobby()
        elif ch == " ":
            self.toggle()
        elif ch == "a":
            modes = ["manual", "random", "smart"]
            self.mode = modes[(modes.index(self.mode) + 1) % 3]
            self._schedule()
            self.say(f"Stop caller: {self.mode.upper()}")
        elif ch == "m":
            self.audio.next_track()
            self.say(f"Music: {self.audio.track_name}")
        elif ch in "[]":
            self.sens_i = max(0, min(len(PRESETS) - 1, self.sens_i + (1 if ch == "]" else -1)))
            self.judge.sens = self.sens
            self.say(f"Sensitivity: {self.sens.name.upper()}")
        elif ch == "r":
            self.review = not self.review
            self.say(f"Operator review {'ON' if self.review else 'OFF'}")
        elif ch == "d":
            self.debug = not self.debug
        elif ch == "h":
            self.show_help = not self.show_help
        elif ch == "l":
            self.to_lobby()
        elif ch == "c" and self.phase in (GREEN, COUNTDOWN):
            self.audio.music(False)
            self.set_phase(CALIBRATE)
        elif ch == "g" and self.phase in (GREEN, RED):
            self.game_over("Game ended by operator")
        elif ch == "y":
            p = self.pending_review()
            if p:
                self._eliminate(p)
        elif ch == "n":
            p = self.pending_review()
            if p:
                p.status = ALIVE
                self.say(f"P{p.pid} forgiven")
        elif ch.isdigit() and ch != "0":
            pid = int(ch)
            self.selected = pid if pid in self.players and self.selected != pid else None
        elif ch == "e" and self.selected in self.players:
            p = self.players[self.selected]
            p.reason = p.reason or "operator decision"
            self._eliminate(p)
        elif ch == "v" and self.selected in self.players:
            self.players[self.selected].status = ALIVE
            self.say(f"P{self.selected} revived")
        elif ch == "f" and self.selected in self.players:
            p = self.players[self.selected]
            p.status = FINISHED
            self.audio.sfx("win")
            self.say(f"P{p.pid} reached the finish line!")
        return True

    # ------------------------------------------------------------ drawing
    def draw(self, frame):
        h, w = frame.shape[:2]
        txt = ui.Text()
        view = frame.copy()
        if self.phase == LOBBY:
            for q in self.lobby_people:
                draw_skeleton(view, q.kpts, q.conf, ui.WHITE, 2)
                x1, y1, x2, y2 = q.box.astype(int)
                cv2.rectangle(view, (x1, y1), (x2, y2), ui.WHITE, 1)
        else:
            for p in self.players.values():
                self._draw_player(view, txt, p)
        if self.phase == RED:
            cv2.rectangle(view, (0, 0), (w - 1, h - 1), ui.RED, 10)
        self._draw_banner(view, txt)
        panel = np.full((h, PANEL_W, 3), ui.PANEL_BG, np.uint8)
        self._draw_panel(panel, txt, w)
        canvas = np.hstack([view, panel])
        return txt.render(canvas)

    def _draw_player(self, img, txt, p):
        box = p.person.box if p.person is not None else p.last_box
        if box is None:
            return
        x1, y1, x2, y2 = box.astype(int)
        col = {ALIVE: p.color, FLAGGED: ui.AMBER, OUT: ui.RED, FINISHED: ui.GREEN}[p.status]
        if p.person is None:
            col = ui.DIM
        if self.debug and self.phase == RED and p.result.moving_mask is not None:
            rx0, ry0, rx1, ry1 = p.result.roi
            sub = img[ry0:ry1, rx0:rx1]
            if sub.shape[:2] == p.result.moving_mask.shape:
                sub[p.result.moving_mask > 0] = (0, 0, 255)
                cnts, _ = cv2.findContours(p.result.body_mask, cv2.RETR_EXTERNAL,
                                           cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(sub, cnts, -1, (255, 255, 0), 1)
        if p.person is not None and p.status != OUT:
            draw_skeleton(img, p.person.kpts, p.person.conf, col, 2)
        thick = 4 if self.selected == p.pid else 2
        cv2.rectangle(img, (x1, y1), (x2, y2), col, thick, cv2.LINE_AA)
        if p.status == OUT:
            cv2.line(img, (x1, y1), (x2, y2), ui.RED, 3, cv2.LINE_AA)
            cv2.line(img, (x2, y1), (x1, y2), ui.RED, 3, cv2.LINE_AA)
        tag = f"P{p.pid}"
        if p.status != ALIVE:
            tag += f"  {p.status.upper()}"
        if p.ml_label:
            tag += f"  [{p.ml_label}]"
        tw, th = txt.size(tag, 22, "bold")
        ty = max(0, y1 - 34)
        ui.rounded_rect(img, (x1, ty), (x1 + tw + 16, ty + 30), col, 8)
        txt.add(tag, (x1 + 8, ty + 3), 22, (20, 20, 20), "bold")
        if self.phase == RED and p.status == ALIVE:
            ui.meter(img, x1, y2 + 8, max(80, x2 - x1), 12, p.result.score)

    def _draw_banner(self, img, txt):
        h, w = img.shape[:2]
        now = time.perf_counter()
        title, sub, col = "", "", ui.DIM
        if self.phase == LOBBY:
            n = len(self.lobby_people)
            title, col = "LOBBY", (90, 90, 90)
            sub = f"{n} {'person' if n == 1 else 'people'} in view - press S to register players"
            if self.start_at is not None:
                title, col = f"GET IN POSITION  {max(0, self.start_at - now):.0f}", ui.AMBER
                sub = "Step back so your whole body is visible"
        elif self.phase == CALIBRATE:
            left = max(0, self.a.calibrate - self.elapsed())
            title, col = "STAND STILL", ui.BLUE
            sub = f"Calibrating to your camera and bodies... {left:0.1f}s"
        elif self.phase == COUNTDOWN:
            title, col = f"GET READY  {max(1, 3 - int(self.elapsed()))}", ui.AMBER
            sub = "Game starts on GREEN LIGHT"
        elif self.phase == GREEN:
            title, col, sub = "GREEN LIGHT", ui.GREEN, "Move!"
        elif self.phase == RED:
            judging = now - self.red_start >= self.sens.grace
            title, col = "RED LIGHT", ui.RED
            sub = "FREEZE!" if judging else "stop..."
            if judging and not self.judge.scene_ok:
                sub = "scene changed (camera/light) - re-locking"
        elif self.phase == OVER:
            title, col = "GAME OVER", (90, 90, 90)
            sub = "Press S for a new game"
        ui.blend_rect(img, (0, 0), (w, 86), (15, 15, 15), 0.55)
        cv2.circle(img, (48, 43), 28, col, -1, cv2.LINE_AA)
        cv2.circle(img, (48, 43), 28, ui.WHITE, 2, cv2.LINE_AA)
        txt.add(title, (92, 8), 42, ui.WHITE, "bold")
        txt.add(sub, (94, 56), 20, ui.GREY)
        if self.message and now - self.message_t < 4:
            mw, _ = txt.size(self.message, 22, "bold")
            ui.blend_rect(img, (w // 2 - mw // 2 - 16, h - 64), (w // 2 + mw // 2 + 16, h - 24),
                          (20, 20, 20), 0.75)
            txt.add(self.message, (w // 2, h - 44), 22, ui.WHITE, "bold", "mm")

    def _draw_panel(self, pan, txt, view_w):
        x0 = view_w + 20
        y = 18
        txt.add("RED LIGHT / GREEN LIGHT", (x0, y), 20, ui.WHITE, "bold")
        y += 28
        txt.add("GITAM Shore Fest", (x0, y), 16, ui.GREY)
        y += 30
        info = [("Stop caller", self.mode.upper()),
                ("Music", (self.audio.track_name or "-")[:18]),
                ("Sensitivity", self.sens.name.upper()),
                ("Review", "ON" if self.review else "OFF"),
                ("Round", str(self.round)),
                ("FPS cam/pose", f"{self.fps:.0f} / {self.pose_fps:.0f}")]
        if self.a.time_limit and self.phase in (GREEN, RED):
            left = max(0, self.a.time_limit - (time.perf_counter() - self.game_start))
            info.append(("Time left", f"{int(left // 60)}:{int(left % 60):02d}"))
        for k, v in info:
            txt.add(k, (x0, y), 17, ui.GREY)
            txt.add(v, (x0 + 140, y), 17, ui.WHITE, "bold")
            y += 24
        y += 10
        rows = list(self.players.values())
        for p in rows:
            if y > pan.shape[0] - 250:
                break
            px0 = 12
            ui.rounded_rect(pan, (px0, y), (PANEL_W - 12, y + 46), ui.CARD_BG, 8)
            if self.selected == p.pid:
                ui.rounded_rect(pan, (px0, y), (PANEL_W - 12, y + 46), ui.WHITE, 8, 2)
            cv2.circle(pan, (px0 + 22, y + 23), 10, p.color, -1, cv2.LINE_AA)
            txt.add(f"P{p.pid}", (x0 + 30, y + 6), 20, ui.WHITE, "bold")
            scol = {ALIVE: ui.GREEN, FLAGGED: ui.AMBER, OUT: ui.RED, FINISHED: ui.BLUE}[p.status]
            txt.add(p.status.upper(), (x0 + 80, y + 7), 17, scol, "bold")
            if p.status == ALIVE and self.phase == RED:
                ui.meter(pan, 230, y + 17, 140, 12, p.result.score)
            elif p.reason and p.status != ALIVE:
                txt.add(p.reason[:30], (x0 + 80, y + 27), 13, ui.GREY)
            else:
                txt.add(f"survived {p.reds_survived} red", (x0 + 200, y + 9), 14, ui.GREY)
            y += 52
        pend = self.pending_review()
        if pend is not None and pend.evidence is not None:
            y = max(y + 6, pan.shape[0] - 240)
            txt.add(f"REVIEW P{pend.pid}: Y = out   N = forgive", (x0, y), 17, ui.AMBER, "bold")
            ev = pend.evidence
            eh = pan.shape[0] - y - 40
            sc = min((PANEL_W - 24) / ev.shape[1], eh / ev.shape[0])
            ev = cv2.resize(ev, (max(1, int(ev.shape[1] * sc)), max(1, int(ev.shape[0] * sc))))
            yy = y + 28
            pan[yy:yy + ev.shape[0], 12:12 + ev.shape[1]] = ev
            txt.add(pend.reason[:44], (x0, yy + ev.shape[0] + 4), 14, ui.WHITE)
        elif self.show_help:
            keys = ["S start / new game   SPACE red<->green",
                    "A caller manual/random/smart   M next song",
                    "[ ] sensitivity",
                    "1-9 select player: E out  V revive  F finish",
                    "Y / N confirm or forgive a flag",
                    "R review on/off   C recalibrate",
                    "D debug view   G end game   L lobby",
                    "H hide help   Q quit"]
            y = pan.shape[0] - 24 * len(keys) - 12
            for k in keys:
                txt.add(k, (x0, y), 14, ui.DIM)
                y += 24
