"""Game state machine, player registry, rendering."""
import random
import time
from dataclasses import dataclass, field
from pathlib import Path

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
        self.show_help = True             # big controls card; S closes it
        self.show_panel = False           # TAB: details panel
        self.remote_url = ""             # phone remote, set by play.py
        self.remote_pin = ""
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
            self.audio.sfx("ready", "beep")

    def go_green(self):
        self.set_phase(GREEN)
        if self.round == 0:
            self.game_start = time.perf_counter()
        self.audio.sfx("green")
        self.audio.set_speed(min(1.4, 1.0 + getattr(self.a, "speedup", 0.0) * self.round))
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
                self.audio.sfx("ready", "beep")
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
            self.audio.sfx(f"flag_{p.pid}", "beep")
            self.say(f"P{p.pid} flagged: {detail} - Y confirm / N forgive")
        else:
            self._eliminate(p)

    def _eliminate(self, p):
        p.status = OUT
        self.audio.sfx(f"out_{p.pid}", "out")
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
            self.show_help = False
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
        elif ch and ch in "[]":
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
        elif key == 9:                       # TAB
            self.show_panel = not self.show_panel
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
                p.status, p.reason = ALIVE, ""
                self.say(f"P{p.pid} let off")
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

    @property
    def remote_info(self):
        return f"{self.remote_url}   PIN {self.remote_pin}" if self.remote_url else ""

    # ------------------------------------------------------------ shared actions
    COMMANDS = {"start": "s", "toggle": " ", "mode": "a", "music": "m", "sens_down": "[",
                "sens_up": "]", "review": "r", "confirm": "y", "forgive": "n", "debug": "d",
                "end": "g", "lobby": "l", "recalibrate": "c", "help": "h"}
    PLAYER_COMMANDS = {"eliminate": "e", "revive": "v", "finish": "f"}

    def command(self, cmd, pid=None, value=None):
        """One entry point for keyboard-equivalent actions (used by the phone
        remote). Returns False only for an unknown command."""
        if cmd == "set_mode" and value in ("manual", "random", "smart"):
            self.mode = value
            self._schedule()
            self.say(f"Stop caller: {self.mode.upper()}")
            return True
        if cmd == "set_sensitivity" and value in [p.name for p in PRESETS]:
            self.sens_i = [p.name for p in PRESETS].index(value)
            self.judge.sens = self.sens
            self.say(f"Sensitivity: {self.sens.name.upper()}")
            return True
        if cmd == "set_track" and isinstance(value, int) and 0 <= value < len(self.audio.tracks):
            self.audio.play_track(value)
            self.say(f"Music: {self.audio.track_name}")
            return True
        if cmd in self.PLAYER_COMMANDS and pid in self.players:
            prev, self.selected = self.selected, pid
            self.handle_key(ord(self.PLAYER_COMMANDS[cmd]))
            self.selected = prev
            return True
        if cmd in self.COMMANDS:
            self.handle_key(ord(self.COMMANDS[cmd]))
            return True
        return False

    def state(self):
        """Snapshot for the phone remote (JSON-serialisable)."""
        now = time.perf_counter()
        pend = self.pending_review()
        bgr = lambda c: "#%02x%02x%02x" % (c[2], c[1], c[0])
        return {
            "phase": self.phase, "mode": self.mode, "sensitivity": self.sens.name,
            "sensitivities": [p.name for p in PRESETS], "review": self.review,
            "round": self.round, "music": self.audio.track_name,
            "tracks": self.audio.track_names, "track_i": self.audio.track_i,
            "message": self.message if now - self.message_t < 4 else "",
            "fps": round(self.fps), "pose_fps": round(self.pose_fps),
            "in_view": len(self.lobby_people),
            "start_in": None if self.start_at is None else max(0.0, round(self.start_at - now, 1)),
            "players": [{"pid": p.pid, "status": p.status, "reason": p.reason,
                         "score": round(float(p.result.score), 2), "visible": p.person is not None,
                         "color": bgr(p.color), "survived": p.reds_survived}
                        for p in self.players.values()],
            "pending": None if pend is None else {"pid": pend.pid, "reason": pend.reason,
                                                  "key": f"{pend.pid}-{Path(pend.evidence_path).name}"},
        }

    def evidence_jpeg(self):
        pend = self.pending_review()
        if pend is None or pend.evidence is None:
            return None
        ok, buf = cv2.imencode(".jpg", pend.evidence, [cv2.IMWRITE_JPEG_QUALITY, 80])
        return buf.tobytes() if ok else None

    # ------------------------------------------------------------ drawing
    BANNER_H = 96
    STRIP_H = 72
    STATE = {ALIVE: "ok", FLAGGED: "flagged", OUT: "out", FINISHED: "finished"}

    def draw(self, frame):
        """Camera fills the canvas (16:9, so fullscreen has no black bars);
        everything else is drawn on top, signage style."""
        h0, w0 = frame.shape[:2]
        self._vs = vs = 1280.0 / w0 if w0 < 1280 else 1.0
        view = cv2.resize(frame, (int(w0 * vs), int(h0 * vs))) if vs != 1.0 else frame.copy()
        h, w = view.shape[:2]
        txt = ui.Text()
        if self.phase == LOBBY:
            for q in self.lobby_people:
                draw_skeleton(view, q.kpts * vs, q.conf, ui.WHITE, 2)
                ui.corners(view, q.box * vs, ui.WHITE, 2)
        else:
            for p in self.players.values():
                self._draw_player(view, txt, p)
        if self.phase == RED:
            cv2.rectangle(view, (0, 0), (w - 1, h - 1), ui.RED, 14)
        elif self.phase == GREEN:
            cv2.rectangle(view, (0, 0), (w - 1, h - 1), ui.GREEN, 6)
        self._draw_banner(view, txt)
        if self.players:
            self._draw_strip(view, txt)
        if self.show_panel:
            self._draw_panel(view, txt)
        pend = self.pending_review()
        if pend is not None and pend.evidence is not None:
            self._draw_review(view, txt, pend)
        self._draw_toast(view, txt)
        if self.show_help:
            self._draw_help(view, txt)
        return txt.render(view)

    def _draw_player(self, img, txt, p):
        vs = self._vs
        box = p.person.box if p.person is not None else p.last_box
        if box is None:
            return
        x1, y1, x2, y2 = (box * vs).astype(int)
        col = {ALIVE: p.color, FLAGGED: ui.YELLOW, OUT: ui.RED, FINISHED: ui.GREEN}[p.status]
        if p.person is None:
            col = ui.DIM
        if self.debug and self.phase == RED and p.result.moving_mask is not None:
            rx0, ry0, rx1, ry1 = (np.array(p.result.roi) * vs).astype(int)
            sub = img[ry0:ry1, rx0:rx1]
            if sub.size:
                mm = cv2.resize(p.result.moving_mask, (sub.shape[1], sub.shape[0]),
                                interpolation=cv2.INTER_NEAREST)
                bm = cv2.resize(p.result.body_mask, (sub.shape[1], sub.shape[0]),
                                interpolation=cv2.INTER_NEAREST)
                sub[mm > 0] = (0, 0, 255)
                cnts, _ = cv2.findContours(bm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(sub, cnts, -1, (255, 255, 0), 1)
        if p.person is not None and p.status != OUT:
            draw_skeleton(img, p.person.kpts * vs, p.person.conf, col, 2)
        ui.corners(img, (x1, y1, x2, y2), col, 5 if self.selected == p.pid else 3)
        if self.selected == p.pid:
            cv2.rectangle(img, (x1, y1), (x2, y2), col, 1)
        if p.status == OUT:
            cv2.line(img, (x1, y1), (x2, y2), ui.RED, 4, cv2.LINE_AA)
            cv2.line(img, (x2, y1), (x1, y2), ui.RED, 4, cv2.LINE_AA)
        by = max(self.BANNER_H + 6, y1 - 58)
        ui.bib(img, txt, x1, by, p.pid, p.color, state=self.STATE[p.status])
        label = {FLAGGED: "CHECK", OUT: "OUT", FINISHED: "SAFE"}.get(p.status, "")
        if p.ml_label:
            label = (label + "  " if label else "") + p.ml_label
        if label:
            lw, _ = txt.size(label, 22, "display")
            cv2.rectangle(img, (x1 + 58, by + 14), (x1 + 58 + lw + 16, by + 44), ui.INK, -1)
            txt.add(label, (x1 + 66 + lw // 2, by + 29), 22, col, "display", "mm")
        if self.phase == RED and p.status == ALIVE:
            my = min(y2 + 10, img.shape[0] - self.STRIP_H - 20)
            ui.meter(img, x1, my, max(100, x2 - x1), 12, p.result.score)

    def _phase_text(self):
        """(title, subtitle, lit lamp, blink)."""
        now = time.perf_counter()
        blink = int(now * 2) % 2 == 0
        if self.phase == LOBBY:
            n = len(self.lobby_people)
            if self.start_at is not None:
                return (f"GET IN POSITION  {max(0, self.start_at - now):.0f}",
                        "Step back until your whole body is in the frame", "amber", blink)
            return ("LOBBY", f"{n} {'person' if n == 1 else 'people'} in frame  /  S to start",
                    "amber", blink)
        if self.phase == CALIBRATE:
            left = max(0, self.a.calibrate - self.elapsed())
            return "HOLD STILL", f"Reading the camera and your bodies  {left:0.1f}s", "amber", False
        if self.phase == COUNTDOWN:
            return f"GET READY  {max(1, 3 - int(self.elapsed()))}", "First call is GREEN", "amber", False
        if self.phase == GREEN:
            return "GREEN LIGHT", "Move", "green", False
        if self.phase == RED:
            judging = now - self.red_start >= self.sens.grace
            sub = "Freeze. Watching for movement" if judging else "Stop..."
            if judging and not self.judge.scene_ok:
                sub = "Camera or lights changed - re-locking"
            return "RED LIGHT", sub, "red", False
        return "GAME OVER", "S for a new game", None, False

    def _draw_banner(self, img, txt):
        h, w = img.shape[:2]
        title, sub, lit, blink = self._phase_text()
        ui.blend_rect(img, (0, 0), (w, self.BANNER_H), ui.INK, 0.78)
        stripe = {"red": ui.RED, "green": ui.GREEN}.get(lit, ui.YELLOW)
        cv2.rectangle(img, (0, self.BANNER_H - 4), (w, self.BANNER_H), stripe, -1)
        sw = ui.signal(img, 22, 18, lit, lamp=20, blink=blink)
        tx = 22 + sw + 18
        txt.add(title, (tx, 6), 56, ui.WHITE, "display")
        txt.add(sub, (tx + 2, 62), 21, ui.GREY)
        # spec plate, top right
        items = [("CALLER", self.mode.upper()), ("LEVEL", self.sens.name.upper()), ("ROUND", str(self.round))]
        x = w - 22
        for label, val in reversed(items):
            vw, _ = txt.size(val, 26, "display")
            lw, _ = txt.size(label, 14, "bold")
            cw = max(vw, lw)
            txt.add(val, (x, 30), 26, ui.WHITE, "display", "ra")
            txt.add(label, (x, 12), 14, ui.DIM, "bold", "ra")
            x -= cw + 26
        music = self.audio.track_name.replace("_", " ") if self.audio.track_name else ""
        foot = (f"MUSIC  {music[:24]}" if music else "") + f"    {self.fps:.0f} / {self.pose_fps:.0f} FPS"
        txt.add(foot.upper(), (w - 22 - 46 - 70, 66), 15, ui.DIM, "bold", "ra")
        kx = w - 22 - 34 - 70
        kw = ui.keycap(img, txt, kx, 58, "H", 18)
        txt.add("CLOSE" if self.show_help else "KEYS", (kx + kw + 8, 62), 18, ui.YELLOW, "display")

    def _draw_strip(self, img, txt):
        h, w = img.shape[:2]
        y0 = h - self.STRIP_H
        ui.blend_rect(img, (0, y0), (w, h), ui.INK, 0.78)
        ps = list(self.players.values())
        cw = min(250, (w - 20) // max(1, len(ps)))
        for i, p in enumerate(ps):
            x = 14 + i * cw
            ui.bib(img, txt, x, y0 + 9, p.pid, p.color, w=50, h=54, state=self.STATE[p.status])
            scol = {ALIVE: ui.WHITE, FLAGGED: ui.YELLOW, OUT: ui.RED, FINISHED: ui.GREEN}[p.status]
            word = {ALIVE: "IN", FLAGGED: "CHECK", OUT: "OUT", FINISHED: "SAFE"}[p.status]
            if p.person is None and p.in_play:
                word, scol = "LOST", ui.DIM
            txt.add(word, (x + 62, y0 + 10), 26, scol, "display")
            if p.status == ALIVE and self.phase == RED:
                ui.meter(img, x + 62, y0 + 46, cw - 84, 10, p.result.score)
            else:
                txt.add(f"{p.reds_survived} red survived", (x + 62, y0 + 42), 15, ui.GREY)
            if self.selected == p.pid:
                cv2.rectangle(img, (x - 6, y0 + 4), (x + cw - 14, h - 4), ui.YELLOW, 2)

    def _draw_toast(self, img, txt):
        if not self.message or time.perf_counter() - self.message_t >= 4:
            return
        h, w = img.shape[:2]
        y = h - (self.STRIP_H if self.players else 0) - 44
        mw, _ = txt.size(self.message, 24, "bold")
        cv2.rectangle(img, (w // 2 - mw // 2 - 18, y - 22), (w // 2 + mw // 2 + 18, y + 22), ui.YELLOW, -1)
        txt.add(self.message, (w // 2, y), 24, ui.INK, "bold", "mm")

    def _draw_review(self, img, txt, pend):
        h, w = img.shape[:2]
        cw = 360
        x0, y0 = w - cw - 18 - (400 if self.show_panel else 0), self.BANNER_H + 16
        ev = pend.evidence
        sc = min((cw - 24) / ev.shape[1], 250 / ev.shape[0])
        ev = cv2.resize(ev, (max(1, int(ev.shape[1] * sc)), max(1, int(ev.shape[0] * sc))))
        ch = 64 + ev.shape[0] + 96
        cv2.rectangle(img, (x0, y0), (x0 + cw, y0 + ch), ui.INK, -1)
        ui.hazard(img, (x0, y0), (x0 + cw, y0 + 12))
        ui.hazard(img, (x0, y0 + ch - 6), (x0 + cw, y0 + ch))
        txt.add(f"CHECK PLAYER {pend.pid}", (x0 + 14, y0 + 20), 30, ui.YELLOW, "display")
        ex = x0 + (cw - ev.shape[1]) // 2
        img[y0 + 60:y0 + 60 + ev.shape[0], ex:ex + ev.shape[1]] = ev
        yy = y0 + 66 + ev.shape[0]
        txt.add(pend.reason[:40], (x0 + 14, yy), 19, ui.WHITE)
        kw = ui.keycap(img, txt, x0 + 14, yy + 32, "Y", 22, ui.WHITE, ui.RED)
        txt.add("OUT", (x0 + 14 + kw + 10, yy + 36), 24, ui.WHITE, "display")
        kw = ui.keycap(img, txt, x0 + 170, yy + 32, "N", 22, ui.INK, ui.GREEN)
        txt.add("LET OFF", (x0 + 170 + kw + 10, yy + 36), 24, ui.WHITE, "display")

    HELP = [
        ("GAME", [("S", "Start / new game"), ("SPACE", "Red / green"), ("A", "Caller: manual, random, smart"),
                  ("C", "Recalibrate"), ("G", "End game"), ("L", "Back to lobby")]),
        ("JUDGING", [("Y", "Flag: out"), ("N", "Flag: let off"), ("1-9", "Pick a player"),
                     ("E V F", "Out / revive / safe"), ("[  ]", "Level down / up"), ("R", "Review on / off")]),
        ("SCREEN", [("M", "Next song"), ("W", "Fullscreen"), ("TAB", "Details"), ("D", "Debug view"),
                    ("H", "Hide keys"), ("Q", "Quit")]),
    ]

    def _draw_help(self, img, txt):
        h, w = img.shape[:2]
        cw = 1120
        chh = 430 + (78 if self.remote_url else 0)
        x0, y0 = (w - cw) // 2, max(self.BANNER_H + 12, (h - chh) // 2)
        ui.blend_rect(img, (x0, y0), (x0 + cw, y0 + chh), ui.INK, 0.93)
        cv2.rectangle(img, (x0, y0), (x0 + cw, y0 + 6), ui.YELLOW, -1)
        txt.add("OPERATOR KEYS", (x0 + 28, y0 + 22), 34, ui.WHITE, "display")
        txt.add("press H to hide", (x0 + cw - 28, y0 + 34), 18, ui.DIM, "regular", "ra")
        colw = (cw - 56) // 3
        for c, (head, rows) in enumerate(self.HELP):
            cx = x0 + 28 + c * colw
            y = y0 + 84
            txt.add(head, (cx, y), 16, ui.YELLOW, "bold")
            cv2.line(img, (cx, y + 24), (cx + colw - 30, y + 24), (60, 60, 60), 1)
            y += 38
            for key, label in rows:
                ui.keycap(img, txt, cx, y, key, 20)
                txt.add(label, (cx + 92, y + 5), 21, ui.WHITE)
                y += 44
        if self.remote_url:
            yb = y0 + chh - 74
            cv2.line(img, (x0 + 28, yb - 10), (x0 + cw - 28, yb - 10), (60, 60, 60), 1)
            txt.add("PHONE REMOTE", (x0 + 28, yb + 4), 16, ui.YELLOW, "bold")
            txt.add("same Wi-Fi, open in the browser:", (x0 + 28, yb + 30), 18, ui.GREY)
            txt.add(self.remote_url.replace("http://", ""), (x0 + 300, yb + 6), 40, ui.WHITE, "display")
            txt.add("PIN", (x0 + cw - 210, yb + 4), 16, ui.YELLOW, "bold")
            txt.add(self.remote_pin, (x0 + cw - 210, yb + 18), 44, ui.WHITE, "display")

    def _draw_panel(self, img, txt):
        h, w = img.shape[:2]
        pw = 400
        x0, y0, y1 = w - pw, self.BANNER_H, h - (self.STRIP_H if self.players else 0)
        ui.blend_rect(img, (x0, y0), (w, y1), ui.INK, 0.9)
        cv2.line(img, (x0, y0), (x0, y1), ui.YELLOW, 3)
        x, y = x0 + 22, y0 + 16
        txt.add("DETAILS", (x, y), 16, ui.YELLOW, "bold")
        y += 30
        info = [("Caller", self.mode), ("Level", self.sens.name), ("Review", "on" if self.review else "off"),
                ("Round", str(self.round)), ("Music", (self.audio.track_name or "-").replace("_", " ")[:22]),
                ("Camera / pose", f"{self.fps:.0f} / {self.pose_fps:.0f} fps")]
        if self.a.time_limit and self.phase in (GREEN, RED):
            left = max(0, self.a.time_limit - (time.perf_counter() - self.game_start))
            info.append(("Time left", f"{int(left // 60)}:{int(left % 60):02d}"))
        if self.calib_report:
            info.append(("Camera noise", f"{self.calib_report['camera_noise']:.2f}"))
        if self.remote_url:
            info.append(("Phone", self.remote_url.replace("http://", "")))
            info.append(("Phone PIN", self.remote_pin))
        for k, v in info:
            txt.add(k, (x, y), 19, ui.GREY)
            txt.add(v, (x + 150, y), 19, ui.WHITE, "bold")
            y += 29
        y += 14
        for p in self.players.values():
            if y > y1 - 40:
                break
            scol = {ALIVE: ui.WHITE, FLAGGED: ui.YELLOW, OUT: ui.RED, FINISHED: ui.GREEN}[p.status]
            txt.add(f"P{p.pid}", (x, y), 20, scol, "display")
            txt.add(p.reason[:36] if p.reason else f"{p.reds_survived} red survived", (x + 44, y + 2), 17, ui.GREY)
            y += 28
